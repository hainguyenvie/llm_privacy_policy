"""Week 21 Frozen Feature Extraction (GPU, parallel B1 on cuda:0 / B2 on cuda:1):
Strictly eval(), torch.no_grad(), bfloat16 forward passes, zero generate().

Extracts and caches under runs/w21/features/:
  1. {bkey}__{dname}__pooling_tokens.pt:
       - Untruncated ragged unit & scope token hidden states at primary layer (max 256 toks, 0 arbitrary cap)
       - Exact P1 (mean), P2 (last), P3 (first), P4 (norm-mean) pooled unit & scope vectors at all 3 compact depths
       - Exact GPU-streamed token-to-token P5 (all-pair mean cos) & P6 (bidirectional mean-max cos) [N_meta, M] at all 3 compact depths
       - Exact truncation & token-length audit arrays
  2. {bkey}__{dname}__ns_pair.pt:
       - Full-panel action-free NS_pair contextual unit states [N_meta, M, D] fp16 at primary layer
       - Forward-pass count, total tokens, elapsed seconds, peak VRAM
  3. {bkey}__{dname}__n1_controls.pt:
       - E1.4 N1 layout controls on evaluation panels: N1_reordered & N1_irrel_policy (length-matched) at primary layer
  4. {bkey}__{dname}__cf_w21.pt:
       - Extended 10-variant CF0-CF6 panel (100 QL + 100 PZ docs) across ALL 6 probe depths for N0, N1 (exact build_layout_N1),
         N2 (causal negative control), NS_all, NS_pair, and independent S_v2 scopes, plus exact token-length alignment audit.

Usage:
  python -u scripts/w21_extract_features.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_extract_features.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_extract as X18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w20_common as C20  # noqa: E402
import w21_common as C21  # noqa: E402


def build_layout_NS_pair(scope_text: str, doc_text: str) -> tuple[str, int, int]:
    p1 = f"Disclosure Scope:\n- {scope_text.strip()}\n\nDocument:\n"
    full = p1 + doc_text
    return full, len(p1), len(full)


def safe_tokenize_ns_pair(tok, scope_text: str, text: str, max_len: int = 4096):
    cur_text = text
    for _ in range(5):
        full, dc0, dc1 = build_layout_NS_pair(scope_text, cur_text)
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
        seq_len = int(enc["input_ids"].shape[1])
        if seq_len <= max_len:
            return enc, dc0, dc1, len(cur_text) < len(text)
        over_ratio = max(0.05, (seq_len - max_len + 64) / max(1, seq_len))
        new_len = max(256, int(len(cur_text) * (1.0 - over_ratio * 1.15)))
        if new_len >= len(cur_text):
            new_len = max(256, len(cur_text) - 512)
        cur_text = cur_text[:new_len]
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc, dc0, dc1, True


def reorder_policy_text(dname: str, policy_text: str) -> str:
    """Deterministically reverse rule lines within policy_text while keeping rule actions/scopes identical."""
    lines = [l for l in (policy_text or "").splitlines() if l.strip()]
    if len(lines) <= 1:
        # Smoothed paragraph: reverse semicolon/sentence clauses
        parts = [p.strip() for p in re.split(r"(?<=[.;])\s+", policy_text.strip()) if p.strip()]
        return " ".join(reversed(parts)) if len(parts) > 1 else policy_text
    # Keep header if first line is not a bullet rule
    if not lines[0].lstrip().startswith("-") and dname == "quasileak":
        hdr = lines[0]
        body = list(reversed(lines[1:]))
        return "\n".join([hdr] + body)
    return "\n".join(reversed(lines))


def make_length_matched_irrel_policy(orig_policy: str) -> str:
    """Construct length-matched neutral non-privacy formatting instruction (exact same char length)."""
    target_len = max(16, len(orig_policy or ""))
    filler = (
        "Formatting Guidelines (neutral style notice): "
        "Maintain standard grammar, clear paragraph spacing, consistent punctuation, "
        "and legible section formatting throughout the text without altering factual records. "
    )
    rep = (filler * ((target_len // len(filler)) + 2))[:target_len]
    return rep


def _pool_4_modes_from_toks(toks_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """toks_3d: [K, L, D] float32 (L >= 1) -> returns (P1_mean, P2_last, P3_first, P4_norm_mean) each [K, D] float16."""
    p1 = toks_3d.mean(axis=1)
    p2 = toks_3d[:, -1, :]
    p3 = toks_3d[:, 0, :]
    norms = np.linalg.norm(toks_3d, axis=-1, keepdims=True)
    tn = toks_3d / np.maximum(1e-8, norms)
    p4 = tn.mean(axis=1)
    return (
        p1.astype(np.float16),
        p2.astype(np.float16),
        p3.astype(np.float16),
        p4.astype(np.float16),
    )


@torch.no_grad()
def extract_pooling_and_untrunc_tokens(
    bkey: str, dname: str, docs: list[dict], w18_pt: dict, model, tok, device: str,
    compact_layers: list[int], prim_mid: int, max_seq_len: int,
    max_u_toks: int, max_s_toks: int, out_dir: Path,
) -> dict[str, Any]:
    out_path = out_dir / f"{bkey}__{dname}__pooling_tokens.pt"
    if out_path.exists():
        return {"status": "CACHED", "path": str(out_path)}

    t0 = time.time()
    D = int(model.config.hidden_size)
    K = len(compact_layers)
    mid_k = compact_layers.index(prim_mid)
    meta = w18_pt["meta"]
    q_idx = w18_pt["q_indices"].numpy()
    uniq_pols = w18_pt["unique_policies"]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"

    uniq_units: list[tuple[str, str]] = []
    du_to_row: dict[tuple[str, str], int] = {}
    for m in meta:
        if m["unit_type"] != prim_utype:
            continue
        k = (m["doc_id"], m["unit_id"])
        if k not in du_to_row:
            du_to_row[k] = len(uniq_units)
            uniq_units.append(k)
    Nu = len(uniq_units)

    # 1. Extract untruncated unit tokens across all 3 compact layers + 4 pooling modes
    u_p1 = np.zeros((Nu, K, D), dtype=np.float16)
    u_p2 = np.zeros((Nu, K, D), dtype=np.float16)
    u_p3 = np.zeros((Nu, K, D), dtype=np.float16)
    u_p4 = np.zeros((Nu, K, D), dtype=np.float16)
    u_lens = np.zeros(Nu, dtype=np.int32)
    u_orig_lens = np.zeros(Nu, dtype=np.int32)
    u_span_counts = np.zeros(Nu, dtype=np.int32)
    u_tok_lists_all: list[np.ndarray] = [np.zeros((K, 0, D), dtype=np.float16) for _ in range(Nu)]
    n_u_trunc = 0
    n_fwd_u = 0
    tot_toks_u = 0

    for di, doc in enumerate(docs):
        did = doc["doc_id"]
        text = doc["text"]
        arm0 = next(iter(doc["arms"].values()))
        units = [u for u in arm0["units"] if u["unit_type"] == prim_utype and (did, u["unit_id"]) in du_to_row]
        if not units:
            continue
        enc0, _, _, dc0, dc1, _ = X18.safe_tokenize_doc_policy(tok, "N0", "", text, max_len=max_seq_len)
        offs = enc0["offset_mapping"][0].tolist()
        inp = enc0["input_ids"].to(device)
        tot_toks_u += int(inp.shape[1])
        out0 = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        n_fwd_u += 1
        hs_k = torch.stack([out0.hidden_states[li][0] for li in compact_layers], dim=0).float().cpu().numpy()  # [K, T, D]
        del out0

        for u in units:
            row = du_to_row[(did, u["unit_id"])]
            u_span_counts[row] = len(u["char_spans"])
            tlist = C18.char_spans_to_token_indices(offs, dc0, dc1, u["char_spans"])
            tlist = [t for t in tlist if 0 <= t < hs_k.shape[1]]
            u_orig_lens[row] = len(tlist)
            if len(tlist) > max_u_toks:
                n_u_trunc += 1
                tlist = tlist[:max_u_toks]
            u_lens[row] = len(tlist)
            if tlist:
                sub = hs_k[:, tlist, :]  # [K, L, D]
                u_p1[row], u_p2[row], u_p3[row], u_p4[row] = _pool_4_modes_from_toks(sub)
                u_tok_lists_all[row] = sub.astype(np.float16)

    # 2. Extract untruncated scope tokens across all 3 compact layers + 4 pooling modes
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]
    sc_texts = sorted(set([r["scope_text"] for p in parsed_pols for r in p["rules"]] + [E34_19.DEFAULT_SCOPE_TEXT]))
    sc_to_row = {s: i for i, s in enumerate(sc_texts)}
    Ns = len(sc_texts)

    s_p1 = np.zeros((Ns, K, D), dtype=np.float16)
    s_p2 = np.zeros((Ns, K, D), dtype=np.float16)
    s_p3 = np.zeros((Ns, K, D), dtype=np.float16)
    s_p4 = np.zeros((Ns, K, D), dtype=np.float16)
    s_lens = np.zeros(Ns, dtype=np.int32)
    s_orig_lens = np.zeros(Ns, dtype=np.int32)
    s_tok_lists_all: list[np.ndarray] = [np.zeros((K, 0, D), dtype=np.float16) for _ in range(Ns)]
    n_s_trunc = 0
    n_fwd_s = 0
    tot_toks_s = 0

    bs_s = 32
    for i in range(0, Ns, bs_s):
        bt = sc_texts[i : i + bs_s]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=max_s_toks + 8, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping").numpy()
        attn = enc["attention_mask"].numpy()
        tot_toks_s += int(attn.sum())
        out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
        n_fwd_s += 1
        hs_k = torch.stack([out.hidden_states[li] for li in compact_layers], dim=1).float().cpu().numpy()  # [B, K, T, D]
        del out
        for bi in range(len(bt)):
            valid = np.where((attn[bi] == 1) & ((offs[bi, :, 1] - offs[bi, :, 0]) > 0))[0]
            if len(valid) == 0:
                valid = np.where(attn[bi] == 1)[0]
            s_orig_lens[i + bi] = len(valid)
            if len(valid) > max_s_toks:
                n_s_trunc += 1
                valid = valid[:max_s_toks]
            s_lens[i + bi] = len(valid)
            if len(valid) > 0:
                sub = hs_k[bi][:, valid, :]  # [K, L, D]
                s_p1[i + bi], s_p2[i + bi], s_p3[i + bi], s_p4[i + bi] = _pool_4_modes_from_toks(sub)
                s_tok_lists_all[i + bi] = sub.astype(np.float16)

    # 3. Compute exact full-D GPU-streamed P5 (all-pair mean cos) & P6 (bidirectional mean-max cos) at all 3 compact depths!
    inc_def = (dname == "privasis")
    max_r = max(len(p["rules"]) for p in parsed_pols)
    M = max_r + (1 if inc_def else 0)
    N_meta = len(meta)

    p5_sim = np.zeros((N_meta, K, M), dtype=np.float32)
    p6_sim = np.zeros((N_meta, K, M), dtype=np.float32)
    # Collect unique (u_row, s_row) pairs needed across all primary-type meta rows -> compute once on GPU!
    pair_list: list[tuple[int, int]] = []
    pair_to_idx: dict[tuple[int, int], int] = {}
    meta_pair_refs: list[tuple[int, int, int]] = []  # (mi, j, pidx)
    def_sr = sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        ur = du_to_row[(m["doc_id"], m["unit_id"])]
        rules = parsed_pols[int(q_idx[mi])]["rules"]
        for j, rl in enumerate(rules):
            sr = sc_to_row[rl["scope_text"]]
            pk = (ur, sr)
            pidx = pair_to_idx.get(pk)
            if pidx is None:
                pidx = len(pair_list)
                pair_to_idx[pk] = pidx
                pair_list.append(pk)
            meta_pair_refs.append((mi, j, pidx))
        if inc_def:
            pk = (ur, def_sr)
            pidx = pair_to_idx.get(pk)
            if pidx is None:
                pidx = len(pair_list)
                pair_to_idx[pk] = pidx
                pair_list.append(pk)
            meta_pair_refs.append((mi, len(rules), pidx))

    # Pre-normalize tokens per layer on GPU in compact padded arrays or per-pair fast GPU compute
    dev = torch.device(device)
    n_pairs = len(pair_list)
    pair_p5 = np.zeros((n_pairs, K), dtype=np.float32)
    pair_p6 = np.zeros((n_pairs, K), dtype=np.float32)

    for ki in range(K):
        u_norm_gpu = [
            F.normalize(torch.from_numpy(u_tok_lists_all[r][ki]).to(dev, dtype=torch.float32), dim=-1, eps=1e-8)
            if u_lens[r] > 0 else None
            for r in range(Nu)
        ]
        s_norm_gpu = [
            F.normalize(torch.from_numpy(s_tok_lists_all[r][ki]).to(dev, dtype=torch.float32), dim=-1, eps=1e-8)
            if s_lens[r] > 0 else None
            for r in range(Ns)
        ]
        # Group pairs by u_row so we batch all scopes of a unit efficiently
        by_u: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
        for pidx, (ur, sr) in enumerate(pair_list):
            by_u[ur].append((pidx, sr))
        for ur, items in by_u.items():
            U_t = u_norm_gpu[ur]
            if U_t is None:
                continue
            for pidx, sr in items:
                S_t = s_norm_gpu[sr]
                if S_t is None:
                    continue
                C = torch.matmul(U_t, S_t.T)  # [Lu, Ls]
                pair_p5[pidx, ki] = float(C.mean().item())
                u2s = float(C.max(dim=1).values.mean().item())
                s2u = float(C.max(dim=0).values.mean().item())
                pair_p6[pidx, ki] = 0.5 * (u2s + s2u)
        del u_norm_gpu, s_norm_gpu
        torch.cuda.empty_cache()

    for mi, j, pidx in meta_pair_refs:
        p5_sim[mi, :, j] = pair_p5[pidx]
        p6_sim[mi, :, j] = pair_p6[pidx]

    # 4. Pack ragged full-D token tensors at PRIMARY layer only for untruncated Q6/P7 learned token probes!
    u_offsets = np.zeros(Nu + 1, dtype=np.int64)
    u_chunks = []
    for r in range(Nu):
        L = int(u_lens[r])
        u_offsets[r + 1] = u_offsets[r] + L
        if L > 0:
            u_chunks.append(u_tok_lists_all[r][mid_k])  # [L, D] fp16
    u_flat = np.concatenate(u_chunks, axis=0) if u_chunks else np.zeros((0, D), dtype=np.float16)

    s_offsets = np.zeros(Ns + 1, dtype=np.int64)
    s_chunks = []
    for r in range(Ns):
        L = int(s_lens[r])
        s_offsets[r + 1] = s_offsets[r] + L
        if L > 0:
            s_chunks.append(s_tok_lists_all[r][mid_k])
    s_flat = np.concatenate(s_chunks, axis=0) if s_chunks else np.zeros((0, D), dtype=np.float16)

    torch.save({
        "backbone": bkey, "dataset": dname, "compact_layers": compact_layers, "primary_layer": prim_mid,
        "hidden_dim": D, "prim_unit_type": prim_utype,
        "uniq_units": uniq_units, "du_to_row": du_to_row,
        "u_p1": torch.from_numpy(u_p1), "u_p2": torch.from_numpy(u_p2),
        "u_p3": torch.from_numpy(u_p3), "u_p4": torch.from_numpy(u_p4),
        "u_lens": torch.from_numpy(u_lens), "u_orig_lens": torch.from_numpy(u_orig_lens),
        "u_span_counts": torch.from_numpy(u_span_counts), "n_u_trunc": n_u_trunc,
        "scope_texts": sc_texts, "scope_to_row": sc_to_row,
        "s_p1": torch.from_numpy(s_p1), "s_p2": torch.from_numpy(s_p2),
        "s_p3": torch.from_numpy(s_p3), "s_p4": torch.from_numpy(s_p4),
        "s_lens": torch.from_numpy(s_lens), "s_orig_lens": torch.from_numpy(s_orig_lens),
        "n_s_trunc": n_s_trunc,
        "p5_sim": torch.from_numpy(p5_sim), "p6_sim": torch.from_numpy(p6_sim),
        "u_flat_mid": torch.from_numpy(u_flat), "u_offsets_mid": torch.from_numpy(u_offsets),
        "s_flat_mid": torch.from_numpy(s_flat), "s_offsets_mid": torch.from_numpy(s_offsets),
    }, out_path)

    sec = round(time.time() - t0, 2)
    print(
        f"  [PoolTok/{bkey}/{dname}] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {sec}s | "
        f"u_trunc={n_u_trunc}/{Nu} s_trunc={n_s_trunc}/{Ns} pairs={n_pairs}",
        flush=True,
    )
    return {
        "n_uniq_units": Nu, "n_u_trunc": n_u_trunc, "u_max_len_obs": int(u_orig_lens.max()),
        "n_uniq_scopes": Ns, "n_s_trunc": n_s_trunc, "s_max_len_obs": int(s_orig_lens.max()),
        "n_unique_pairs_scored": n_pairs, "n_fwd": n_fwd_u + n_fwd_s,
        "total_tokens": tot_toks_u + tot_toks_s, "sec": sec,
    }


@torch.no_grad()
def extract_ns_pair(
    bkey: str, dname: str, docs: list[dict], w18_pt: dict, model, tok, device: str,
    prim_mid: int, max_seq_len: int, out_dir: Path,
) -> dict[str, Any]:
    """Extract full-panel action-free NS_pair: for every document, enumerate ALL unique candidate parsed scopes
    across its policy arms (NO gold filtering!) and extract contextual unit hidden state h_i(s_j) at primary layer.
    Stored compactly by unique (doc_id, unit_id, scope_text) so QuasiLeak & Privasis stay <250 MB!
    """
    out_path = out_dir / f"{bkey}__{dname}__ns_pair.pt"
    if out_path.exists():
        return {"status": "CACHED", "path": str(out_path)}

    t0 = time.time()
    D = int(model.config.hidden_size)
    meta = w18_pt["meta"]
    q_idx = w18_pt["q_indices"].numpy()
    uniq_pols = w18_pt["unique_policies"]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]

    # Build list of (doc_obj, scope_text, unit_list) jobs
    # Map (doc_id, unit_id, scope_text) -> row index in NS_pair_vecs
    doc_map = {d["doc_id"]: d for d in docs}
    doc_scopes: dict[str, set[str]] = collections.defaultdict(set)
    doc_units_needed: dict[str, set[str]] = collections.defaultdict(set)
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        did = m["doc_id"]
        doc_units_needed[did].add(m["unit_id"])
        for rl in parsed_pols[int(q_idx[mi])]["rules"]:
            doc_scopes[did].add(rl["scope_text"])
        if dname == "privasis":
            doc_scopes[did].add(E34_19.DEFAULT_SCOPE_TEXT)

    # Create job list sorted by doc char length for efficient batched padding!
    jobs: list[tuple[int, str, str]] = []
    for did in sorted(doc_scopes.keys()):
        dlen = len(doc_map[did]["text"])
        for sc in sorted(doc_scopes[did]):
            jobs.append((dlen, did, sc))
    jobs.sort(key=lambda x: x[0])

    # Pre-assign output indices for every (did, uid, sc)
    key_to_row: dict[tuple[str, str, str], int] = {}
    for _, did, sc in jobs:
        for uid in sorted(doc_units_needed[did]):
            key_to_row[(did, uid, sc)] = len(key_to_row)
    N_rows = len(key_to_row)
    vecs = np.zeros((N_rows, D), dtype=np.float16)
    valid_flags = np.zeros(N_rows, dtype=bool)

    # Pre-index unit char spans per doc
    doc_unit_spans: dict[str, dict[str, list[list[int]]]] = {}
    for did, d in doc_map.items():
        arm0 = next(iter(d["arms"].values()))
        doc_unit_spans[did] = {u["unit_id"]: u["char_spans"] for u in arm0["units"] if u["unit_type"] == prim_utype}

    n_fwd = 0
    n_seq_total = len(jobs)
    tot_toks = 0
    n_trunc_docs = 0
    i = 0
    while i < n_seq_total:
        # Adaptive batch size based on char length
        clen = jobs[i][0]
        bs = 8 if clen < 2600 else (4 if clen < 5500 else (2 if clen < 9000 else 1))
        batch_jobs = jobs[i : i + bs]
        i += len(batch_jobs)

        texts_b, dc0_b, dc1_b = [], [], []
        for _, did, sc in batch_jobs:
            full, dc0, dc1 = build_layout_NS_pair(sc, doc_map[did]["text"])
            texts_b.append(full); dc0_b.append(dc0); dc1_b.append(dc1)

        # Quick tokenize batch; if any seq > max_seq_len fall back to safe_tokenize one-by-one
        enc = tok(texts_b, return_tensors="pt", padding=True, add_special_tokens=True, return_offsets_mapping=True)
        if int(enc["input_ids"].shape[1]) <= max_seq_len:
            offs_b = enc.pop("offset_mapping").numpy()
            attn_b = enc["attention_mask"].numpy()
            tot_toks += int(attn_b.sum())
            out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
            n_fwd += 1
            hs_b = out.hidden_states[prim_mid].float().cpu().numpy()  # [B, T, D]
            del out
            for bi, (_, did, sc) in enumerate(batch_jobs):
                offs = offs_b[bi].tolist()
                valid_t = attn_b[bi] == 1
                T_max = int(np.sum(valid_t))
                for uid in sorted(doc_units_needed[did]):
                    spans = doc_unit_spans[did].get(uid, [])
                    tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0_b[bi], dc1_b[bi], spans) if 0 <= t < len(offs) and valid_t[t]]
                    r_idx = key_to_row[(did, uid, sc)]
                    if tlist:
                        vecs[r_idx] = hs_b[bi, tlist].mean(axis=0).astype(np.float16)
                        valid_flags[r_idx] = True
        else:
            for _, did, sc in batch_jobs:
                enc1, dc0, dc1, tr = safe_tokenize_ns_pair(tok, sc, doc_map[did]["text"], max_len=max_seq_len)
                if tr:
                    n_trunc_docs += 1
                offs = enc1["offset_mapping"][0].tolist()
                inp = enc1["input_ids"].to(device)
                tot_toks += int(inp.shape[1])
                out1 = model(input_ids=inp, output_hidden_states=True, use_cache=False)
                n_fwd += 1
                hs1 = out1.hidden_states[prim_mid][0].float().cpu().numpy()
                del out1
                for uid in sorted(doc_units_needed[did]):
                    spans = doc_unit_spans[did].get(uid, [])
                    tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, spans) if 0 <= t < hs1.shape[0]]
                    r_idx = key_to_row[(did, uid, sc)]
                    if tlist:
                        vecs[r_idx] = hs1[tlist].mean(axis=0).astype(np.float16)
                        valid_flags[r_idx] = True

        if (i % 1600 == 0) or (i == n_seq_total):
            print(f"  [NS_pair/{bkey}/{dname}] {i}/{n_seq_total} doc-scope pairs | batches={n_fwd} | {time.time() - t0:.1f}s", flush=True)

    torch.save({
        "backbone": bkey, "dataset": dname, "layer_1idx": prim_mid, "hidden_dim": D,
        "key_to_row": key_to_row, "vecs": torch.from_numpy(vecs), "valid": torch.from_numpy(valid_flags),
        "n_doc_scope_pairs": n_seq_total, "n_fwd_batches": n_fwd, "total_tokens": tot_toks,
        "n_trunc_docs": n_trunc_docs,
    }, out_path)
    sec = round(time.time() - t0, 2)
    print(f"  [NS_pair/{bkey}/{dname}] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {sec}s", flush=True)
    return {
        "n_rows": N_rows, "n_valid": int(valid_flags.sum()), "n_doc_scope_pairs": n_seq_total,
        "n_fwd_batches": n_fwd, "total_tokens": tot_toks, "n_trunc_docs": n_trunc_docs, "sec": sec,
    }


@torch.no_grad()
def extract_n1_layout_controls(
    bkey: str, dname: str, docs: list[dict], w18_pt: dict, model, tok, device: str,
    prim_mid: int, max_seq_len: int, out_dir: Path,
) -> dict[str, Any]:
    """Extract E1.4 N1 layout controls on evaluation panels:
      - N1_reordered: rules deterministically reversed in order
      - N1_irrel_policy: length-matched neutral formatting instruction
    """
    out_path = out_dir / f"{bkey}__{dname}__n1_controls.pt"
    if out_path.exists():
        return {"status": "CACHED", "path": str(out_path)}

    t0 = time.time()
    D = int(model.config.hidden_size)
    meta = w18_pt["meta"]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    key_to_idx = {(m["doc_id"], m["policy_arm"], m["unit_id"]): i for i, m in enumerate(meta)}
    doc_map = {d["doc_id"]: d for d in docs}

    # Evaluate on test docs for quasileak, all 300 docs (base arm) for privasis
    target_pairs = []
    if dname == "quasileak":
        for d in docs:
            if d.get("split") == "test":
                for arm in ("orig", "reas"):
                    if arm in d["arms"]:
                        target_pairs.append((d["doc_id"], arm))
    else:
        for d in docs:
            for arm in ("base", "smoothed"):
                if arm in d["arms"]:
                    target_pairs.append((d["doc_id"], arm))

    N_meta = len(meta)
    H_reord = np.zeros((N_meta, D), dtype=np.float16)
    H_irrel = np.zeros((N_meta, D), dtype=np.float16)
    valid_ctrl = np.zeros(N_meta, dtype=bool)
    n_fwd = 0
    tot_toks = 0

    for did, arm in target_pairs:
        d = doc_map[did]
        text = d["text"]
        pol = d["arms"][arm]["policy"]
        units = [u for u in d["arms"][arm]["units"] if u["unit_type"] == prim_utype]
        if not units:
            continue

        pol_reord = reorder_policy_text(dname, pol)
        pol_irrel = make_length_matched_irrel_policy(pol)
        for p_str, arr in [(pol_reord, H_reord), (pol_irrel, H_irrel)]:
            enc, _, _, dc0, dc1, _ = X18.safe_tokenize_doc_policy(tok, "N1", p_str, text, max_len=max_seq_len)
            offs = enc["offset_mapping"][0].tolist()
            inp = enc["input_ids"].to(device)
            tot_toks += int(inp.shape[1])
            out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
            n_fwd += 1
            hs = out.hidden_states[prim_mid][0].float().cpu().numpy()
            del out
            for u in units:
                mi = key_to_idx.get((did, arm, u["unit_id"]))
                if mi is None:
                    continue
                tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, u["char_spans"]) if 0 <= t < hs.shape[0]]
                if tlist:
                    arr[mi] = hs[tlist].mean(axis=0).astype(np.float16)
                    valid_ctrl[mi] = True

    torch.save({
        "backbone": bkey, "dataset": dname, "layer_1idx": prim_mid, "hidden_dim": D,
        "N1_reordered": torch.from_numpy(H_reord),
        "N1_irrel_policy": torch.from_numpy(H_irrel),
        "valid_ctrl": torch.from_numpy(valid_ctrl),
        "n_fwd": n_fwd, "total_tokens": tot_toks,
    }, out_path)
    sec = round(time.time() - t0, 2)
    print(f"  [N1Ctrl/{bkey}/{dname}] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB, fwd={n_fwd}) in {sec}s", flush=True)
    return {"n_valid": int(valid_ctrl.sum()), "n_fwd": n_fwd, "total_tokens": tot_toks, "sec": sec}


@torch.no_grad()
def extract_cf_w21_multilayer(
    bkey: str, dname: str, cf_recs_ext: list[dict], model, tok, device: str,
    all_layers: list[int], prim_mid: int, variants_order: list[str], max_seq_len: int, out_dir: Path,
) -> dict[str, Any]:
    """Extract Week 21 extended 10-variant CF0-CF6 panel across ALL 6 probe depths using EXACT build_layout_N1
    and build_layout_N2 (causal negative control), plus N0, NS_all, NS_pair, and independent S_v2 scopes.
    """
    out_path = out_dir / f"{bkey}__{dname}__cf_w21.pt"
    if out_path.exists():
        return {"status": "CACHED", "path": str(out_path)}

    t0 = time.time()
    recs = [r for r in cf_recs_ext if r["dataset"] == dname]
    n_docs = len(recs)
    V = len(variants_order)
    K = len(all_layers)
    mid_k = all_layers.index(prim_mid)
    D = int(model.config.hidden_size)
    n_fwd = 0
    tot_toks = 0

    N0_A = np.zeros((n_docs, K, D), dtype=np.float16)
    N0_B = np.zeros((n_docs, K, D), dtype=np.float16)
    N1_A = np.zeros((n_docs, V, K, D), dtype=np.float16)
    N1_B = np.zeros((n_docs, V, K, D), dtype=np.float16)
    N2_A = np.zeros((n_docs, V, K, D), dtype=np.float16)
    N2_B = np.zeros((n_docs, V, K, D), dtype=np.float16)
    NS_all_A = np.zeros((n_docs, V, D), dtype=np.float16)
    NS_all_B = np.zeros((n_docs, V, D), dtype=np.float16)
    max_uniq_sc_per_doc = 8
    NS_pair_A = np.zeros((n_docs, max_uniq_sc_per_doc, D), dtype=np.float16)
    NS_pair_B = np.zeros((n_docs, max_uniq_sc_per_doc, D), dtype=np.float16)
    doc_ns_pair_scopes: list[list[str]] = [[] for _ in range(n_docs)]

    # Token-position & length alignment metadata per (doc, variant)
    align_seq_lens = np.zeros((n_docs, V), dtype=np.int32)
    align_doc_t0 = np.zeros((n_docs, V), dtype=np.int32)
    align_pol_t1 = np.zeros((n_docs, V), dtype=np.int32)
    align_unitA_t0 = np.zeros((n_docs, V), dtype=np.int32)
    align_unitB_t0 = np.zeros((n_docs, V), dtype=np.int32)

    def run_single(enc, dc0, dc1, spans_a, spans_b):
        nonlocal n_fwd, tot_toks
        offs = enc["offset_mapping"][0].tolist()
        inp = enc["input_ids"].to(device)
        tot_toks += int(inp.shape[1])
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        n_fwd += 1
        hs_k = torch.stack([out.hidden_states[li][0] for li in all_layers], dim=0).float().cpu().numpy()  # [K, T, D]
        del out
        ta = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, spans_a) if 0 <= t < hs_k.shape[1]]
        tb = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, spans_b) if 0 <= t < hs_k.shape[1]]
        va = hs_k[:, ta, :].mean(axis=1).astype(np.float16) if ta else np.zeros((K, D), dtype=np.float16)
        vb = hs_k[:, tb, :].mean(axis=1).astype(np.float16) if tb else np.zeros((K, D), dtype=np.float16)
        dt0, _ = C18.char_range_to_token_bounds(offs, dc0, dc1)
        return va, vb, int(inp.shape[1]), dt0, (ta[0] if ta else -1), (tb[0] if tb else -1)

    for di, r in enumerate(recs):
        txt = r["text"]
        sa = r["unit_A"]["spans"]
        sb = r["unit_B"]["spans"]

        # 1. N0
        enc0, _, _, dc0, dc1, _ = X18.safe_tokenize_doc_policy(tok, "N0", "", txt, max_len=max_seq_len)
        va0, vb0, _, _, _, _ = run_single(enc0, dc0, dc1, sa, sb)
        N0_A[di], N0_B[di] = va0, vb0

        # 2. N1 & N2 across all 10 variants (explicit separate pass for HK_repeat to verify exact CF0 numerical zero!)
        for vi, vn in enumerate(variants_order):
            ptxt = r["variants"][vn]["text"]
            enc1, pc0, pc1, dc0, dc1, _ = X18.safe_tokenize_doc_policy(tok, "N1", ptxt, txt, max_len=max_seq_len)
            va1, vb1, sl1, dt0, ta0, tb0 = run_single(enc1, dc0, dc1, sa, sb)
            N1_A[di, vi], N1_B[di, vi] = va1, vb1
            _, pt1 = C18.char_range_to_token_bounds(enc1["offset_mapping"][0].tolist(), pc0, pc1)
            align_seq_lens[di, vi] = sl1
            align_doc_t0[di, vi] = dt0
            align_pol_t1[di, vi] = pt1
            align_unitA_t0[di, vi] = ta0
            align_unitB_t0[di, vi] = tb0

            enc2, _, _, dc0_2, dc1_2, _ = X18.safe_tokenize_doc_policy(tok, "N2", ptxt, txt, max_len=max_seq_len)
            va2, vb2, _, _, _, _ = run_single(enc2, dc0_2, dc1_2, sa, sb)
            N2_A[di, vi], N2_B[di, vi] = va2, vb2

        # 3. NS_all deduplicated by exact sorted scope tuple across all 10 variants
        ns_all_cache: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        doc_uniq_sc: list[str] = []
        for vi, vn in enumerate(variants_order):
            p2 = C20.parse_cf_policy_rules_v2(r["variants"][vn]["text"])
            scs = [x["scope_text"] for x in p2["rules"]]
            for s_one in scs:
                if s_one not in doc_uniq_sc:
                    doc_uniq_sc.append(s_one)
            skey = tuple(sorted(s.strip().lower() for s in scs))
            if skey not in ns_all_cache:
                enc_ns, _, _, dc0_ns, dc1_ns, _, _ = safe_tokenize_ns_all_local(tok, scs, txt, max_len=max_seq_len)
                vna, vnb, _, _, _, _ = run_single(enc_ns, dc0_ns, dc1_ns, sa, sb)
                ns_all_cache[skey] = (vna[mid_k], vnb[mid_k])
            NS_all_A[di, vi], NS_all_B[di, vi] = ns_all_cache[skey]

        # 4. NS_pair for every unique parsed scope across all 10 variants of this doc (up to max_uniq_sc_per_doc)
        doc_uniq_sc = doc_uniq_sc[:max_uniq_sc_per_doc]
        doc_ns_pair_scopes[di] = doc_uniq_sc
        for si_k, sc_one in enumerate(doc_uniq_sc):
            enc_p, dc0_p, dc1_p, _ = safe_tokenize_ns_pair(tok, sc_one, txt, max_len=max_seq_len)
            vpa, vpb, _, _, _, _ = run_single(enc_p, dc0_p, dc1_p, sa, sb)
            NS_pair_A[di, si_k], NS_pair_B[di, si_k] = vpa[mid_k], vpb[mid_k]

        if (di + 1) % 25 == 0 or (di + 1) == n_docs:
            print(f"  [CF_W21/{bkey}/{dname}] {di + 1}/{n_docs} docs | fwd={n_fwd} | {time.time() - t0:.1f}s", flush=True)

    # 5. Parse all 10 variants with v2 & encode unique scope texts across all 6 depths
    uniq_sc = sorted(set(
        rl["scope_text"]
        for r in recs
        for vn in variants_order
        for rl in C20.parse_cf_policy_rules_v2(r["variants"][vn]["text"])["rules"]
    ))
    smap = {s: i for i, s in enumerate(uniq_sc)}
    # Encode unique scopes
    sc_vecs_k = np.zeros((len(uniq_sc), K, D), dtype=np.float16)
    for i in range(0, len(uniq_sc), 32):
        bt = uniq_sc[i : i + 32]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        n_fwd += 1
        m = enc["attention_mask"].unsqueeze(-1).float()
        den = m.sum(dim=1).clamp_min(1.0)
        for ki, li in enumerate(all_layers):
            hs = out.hidden_states[li].float()
            sc_vecs_k[i : i + len(bt), ki] = ((hs * m).sum(dim=1) / den).cpu().numpy().astype(np.float16)
        del out

    M_cf = 3
    S_v2 = np.zeros((n_docs, V, M_cf, D), dtype=np.float16)  # primary layer
    S_v2_allK = np.zeros((n_docs, V, M_cf, K, D), dtype=np.float16)
    Act_v2 = np.zeros((n_docs, V, M_cf), dtype=np.float32)
    Msk_v2 = np.zeros((n_docs, V, M_cf), dtype=bool)
    Gapp_A = np.zeros((n_docs, V, M_cf), dtype=np.float32)
    Gapp_B = np.zeros((n_docs, V, M_cf), dtype=np.float32)
    Scope_slot_map = np.full((n_docs, V, M_cf), -1, dtype=np.int32)  # maps rule j -> 0/1/2 in NS_pair_A/B

    for di, r in enumerate(recs):
        a_sc = r["unit_A"]["attr"].replace("_", " ").lower()
        b_sc = r["unit_B"]["attr"].replace("_", " ").lower()
        doc_sc_list = doc_ns_pair_scopes[di]
        for vi, vn in enumerate(variants_order):
            p = C20.parse_cf_policy_rules_v2(r["variants"][vn]["text"])
            for j, rl in enumerate(p["rules"][:M_cf]):
                sid = smap[rl["scope_text"]]
                S_v2[di, vi, j] = sc_vecs_k[sid, mid_k]
                S_v2_allK[di, vi, j] = sc_vecs_k[sid]
                Act_v2[di, vi, j] = float(rl["action"])
                Msk_v2[di, vi, j] = True
                scl = rl["scope_text"].lower()
                if a_sc in scl or scl in a_sc:
                    Gapp_A[di, vi, j] = 1.0
                if b_sc in scl or scl in b_sc:
                    Gapp_B[di, vi, j] = 1.0
                if rl["scope_text"] in doc_sc_list:
                    Scope_slot_map[di, vi, j] = doc_sc_list.index(rl["scope_text"])

    torch.save({
        "backbone": bkey, "dataset": dname, "all_layers": all_layers, "primary_layer": prim_mid,
        "variants": variants_order,
        "doc_ids": [r["source_doc_id"] for r in recs],
        "unit_A_attrs": [r["unit_A"]["attr"] for r in recs],
        "unit_B_attrs": [r["unit_B"]["attr"] for r in recs],
        "N0_A": torch.from_numpy(N0_A), "N0_B": torch.from_numpy(N0_B),
        "N1_A": torch.from_numpy(N1_A), "N1_B": torch.from_numpy(N1_B),
        "N2_A": torch.from_numpy(N2_A), "N2_B": torch.from_numpy(N2_B),
        "NS_all_A": torch.from_numpy(NS_all_A), "NS_all_B": torch.from_numpy(NS_all_B),
        "NS_pair_A": torch.from_numpy(NS_pair_A), "NS_pair_B": torch.from_numpy(NS_pair_B),
        "S_v2": torch.from_numpy(S_v2), "Act_v2": torch.from_numpy(Act_v2), "Msk_v2": torch.from_numpy(Msk_v2),
        "Gapp_A": torch.from_numpy(Gapp_A), "Gapp_B": torch.from_numpy(Gapp_B),
        "Scope_slot_map": torch.from_numpy(Scope_slot_map),
        "align_seq_lens": torch.from_numpy(align_seq_lens),
        "align_doc_t0": torch.from_numpy(align_doc_t0),
        "align_pol_t1": torch.from_numpy(align_pol_t1),
        "align_unitA_t0": torch.from_numpy(align_unitA_t0),
        "align_unitB_t0": torch.from_numpy(align_unitB_t0),
    }, out_path)
    sec = round(time.time() - t0, 2)
    print(f"  [CF_W21/{bkey}/{dname}] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB, fwd={n_fwd}) in {sec}s", flush=True)
    return {"n_docs": n_docs, "n_variants": V, "n_layers": K, "n_fwd": n_fwd, "total_tokens": tot_toks, "sec": sec}


def safe_tokenize_ns_all_local(tok, scopes: list[str], text: str, max_len: int = 4096):
    cur_text = text
    for _ in range(5):
        full, sc0, sc1, dc0, dc1, ordered = C20.build_layout_NS_all(scopes, cur_text)
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
        seq_len = int(enc["input_ids"].shape[1])
        if seq_len <= max_len:
            return enc, sc0, sc1, dc0, dc1, ordered, len(cur_text) < len(text)
        over_ratio = max(0.05, (seq_len - max_len + 64) / max(1, seq_len))
        new_len = max(256, int(len(cur_text) * (1.0 - over_ratio * 1.15)))
        if new_len >= len(cur_text):
            new_len = max(256, len(cur_text) - 512)
        cur_text = cur_text[:new_len]
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc, sc0, sc1, dc0, dc1, ordered, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    bcfg = proto["backbones"][args.backbone]
    out_dir = WS / proto["runs_dir"] / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load canonical docs
    canon_by_ds: dict[str, list[dict]] = collections.defaultdict(list)
    with (WS / "runs/w18/canonical_docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] in ("quasileak", "privasis"):
                canon_by_ds[r["dataset"]].append(r)

    # Load & deterministically extend W19/W20 counterfactual manifest to 10 variants (CF0-CF6)
    cf_raw = C18.load_jsonl(WS / proto["e0_audit"]["w19_cf_manifest"])
    cf_ext = [C21.build_w21_extended_cf_record(r) for r in cf_raw]
    if args.backbone == "B1":
        # Save extended counterfactual manifest once cleanly
        C21.write_jsonl(WS / proto["repo_data_dir"] / "counterfactual_manifest.jsonl", cf_ext)

    model_dir = WS / bcfg["local_dir"]
    print(f"[W21 Extract] Loading frozen {args.backbone} ({model_dir}) on {args.device}...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(args.device)
    model.eval()

    all_stats: dict[str, Any] = {"backbone": args.backbone, "device": args.device, "datasets": {}}
    for dname in ("quasileak", "privasis"):
        w18_pt = torch.load(WS / proto["datasets"][dname]["w18_cache"].format(backbone=args.backbone), map_location="cpu", weights_only=False)
        st = {}
        st["pooling_tokens"] = extract_pooling_and_untrunc_tokens(
            args.backbone, dname, canon_by_ds[dname], w18_pt, model, tok, args.device,
            compact_layers=bcfg["compact_layers_1idx"],
            prim_mid=int(bcfg["primary_layer"]),
            max_seq_len=int(bcfg["max_seq_len"]),
            max_u_toks=int(proto["e1_bottleneck"]["pooling_max_unit_tokens_untrunc"]),
            max_s_toks=int(proto["e1_bottleneck"]["pooling_max_scope_tokens_untrunc"]),
            out_dir=out_dir,
        )
        st["ns_pair"] = extract_ns_pair(
            args.backbone, dname, canon_by_ds[dname], w18_pt, model, tok, args.device,
            prim_mid=int(bcfg["primary_layer"]),
            max_seq_len=int(bcfg["max_seq_len"]),
            out_dir=out_dir,
        )
        st["n1_controls"] = extract_n1_layout_controls(
            args.backbone, dname, canon_by_ds[dname], w18_pt, model, tok, args.device,
            prim_mid=int(bcfg["primary_layer"]),
            max_seq_len=int(bcfg["max_seq_len"]),
            out_dir=out_dir,
        )
        st["cf_w21"] = extract_cf_w21_multilayer(
            args.backbone, dname, cf_ext, model, tok, args.device,
            all_layers=bcfg["all_probe_layers_1idx"],
            prim_mid=int(bcfg["primary_layer"]),
            variants_order=proto["e3_selectivity"]["cf_variants_extended"],
            max_seq_len=int(bcfg["max_seq_len"]),
            out_dir=out_dir,
        )
        all_stats["datasets"][dname] = st

    if torch.cuda.is_available():
        all_stats["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3)
    all_stats["total_elapsed_sec"] = round(time.time() - t0, 2)
    C21.write_json(out_dir / f"w21_extraction_stats_{args.backbone}.json", all_stats)
    print(f"[W21 Extract/{args.backbone}] DONE in {all_stats['total_elapsed_sec']}s | peak_mem={all_stats.get('peak_gpu_mem_gb')} GB", flush=True)


if __name__ == "__main__":
    main()
