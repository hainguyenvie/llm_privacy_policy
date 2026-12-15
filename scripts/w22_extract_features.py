"""Week 22 GPU Feature Extraction (Parallel: B1 on cuda:0, B2 on cuda:1).

Strictly frozen weights, eval(), torch.no_grad(), bfloat16 forward passes, fp32 pooled/delta statistics,
zero generate(). Extracts and caches under runs/w22/features/:
  1. {bkey}__{dname}__c0_c1_c2.pt:
       - C0 (no scope), C1 (exact token-length-matched neutral references v1, v2, v3),
         C2 (actual candidate action-free scope) across ALL 3 compact layers [early, primary, late]
       - Primary-layer norm-mean pooling & on-the-fly GPU FP32 token-wise D7 displacement norms
       - Exact per-pair token/position alignment flags & truncation counts
  2. {bkey}__{dname}__controls_c3_c4_c6.pt:
       - C3 (length-matched shuffled/mismatched scope), C4 (causal suffix scope), C6 (action-included full rule)
         across compact layers on evaluation panels + standalone untruncated S scope embeddings
  3. {bkey}__{dname}__yesno.pt:
       - Teacher-forced log P(" Yes" | prompt) - log P(" No" | prompt) under frozen yesno_v1 (all eval pairs)
         and yesno_v2 (deterministic 200-unit sensitivity subset)
  4. {bkey}__e4_hn_and_e5_fresh.pt:
       - Complete C0, C1(v1-v3), C2, C3, C4, S, D7, and YesNo features for ALL 60 controlled E4 CF2/CF3 cases
         and ALL 120 frozen E5 fresh synthetic diagnostic documents!

Usage:
  python -u scripts/w22_extract_features.py --protocol configs/w22_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w22_extract_features.py --protocol configs/w22_protocol.yaml --backbone B2 --device cuda:1
"""
from __future__ import annotations

import argparse
import collections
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
import w19_common as C19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w22_common as C22  # noqa: E402


def _safe_tok_prefix(tok, full_builder, text: str, max_len: int):
    """Tokenize full string with right-trim of document text only if > max_len."""
    cur = text
    for _ in range(5):
        out = full_builder(cur)
        full, dc0, dc1 = out[0], out[-2], out[-1]
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
        slen = int(enc["input_ids"].shape[1])
        if slen <= max_len:
            return enc, dc0, dc1, len(cur) < len(text)
        ratio = max(0.05, (slen - max_len + 64) / max(1, slen))
        nlen = max(256, int(len(cur) * (1.0 - ratio * 1.15)))
        if nlen >= len(cur):
            nlen = max(256, len(cur) - 512)
        cur = cur[:nlen]
    out = full_builder(cur)
    full, dc0, dc1 = out[0], out[-2], out[-1]
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc, dc0, dc1, True


def _pool_mean_and_normmean(hs_k_toks: torch.Tensor, mid_k: int) -> tuple[np.ndarray, np.ndarray]:
    """hs_k_toks: [K, L, D] fp32 on GPU -> (mean [K, D] fp16, norm_mean_mid [D] fp16)."""
    mean_k = hs_k_toks.mean(dim=1).cpu().numpy().astype(np.float16)
    mid_t = hs_k_toks[mid_k]  # [L, D]
    nm = F.normalize(mid_t, dim=-1, eps=1e-8).mean(dim=0).cpu().numpy().astype(np.float16)
    return mean_k, nm


def _compute_d7_tok_metrics(u_ctx: torch.Tensor, u_ref: torch.Tensor) -> tuple[float, float, float, float, float]:
    """On-the-fly GPU FP32 D7 token-wise displacement norms before pooling on aligned unit tokens [L, D]."""
    L = min(u_ctx.shape[0], u_ref.shape[0])
    if L == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    uc, ur = u_ctx[:L], u_ref[:L]
    dh = uc - ur
    dn = torch.linalg.norm(dh, dim=-1)
    rn = torch.linalg.norm(ur, dim=-1).clamp_min(1e-8)
    rel = dn / rn
    # Normalized-token difference
    d_nt = torch.linalg.norm(F.normalize(uc, dim=-1, eps=1e-8) - F.normalize(ur, dim=-1, eps=1e-8), dim=-1)
    return (
        float(dn.mean().item()), float(dn.max().item()),
        float(rel.mean().item()), float(rel.max().item()),
        float(d_nt.mean().item()),
    )


@torch.no_grad()
def _run_batched_doc_prompts(
    model, tok, device: str, compact_layers: list[int], mid_k: int, max_seq_len: int,
    jobs: list[dict[str, Any]],  # each: {text, builder_fn, units: [(key, spans)]}
    need_mid_tokens: bool = False,
) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray], dict[Any, torch.Tensor], dict[Any, tuple[int, int]], int, int, int]:
    """Run batched forward passes over doc-context jobs sorted by char length.
    Returns (mean_map [K,D], normmean_map [D], mid_tok_map (optional CPU fp16 [L,D]), pos_info_map (doc_t0, u_t0), n_fwd, tot_toks, n_trunc).
    """
    jobs_s = sorted(jobs, key=lambda x: len(x["text"]))
    mean_map: dict[Any, np.ndarray] = {}
    nm_map: dict[Any, np.ndarray] = {}
    tok_map: dict[Any, torch.Tensor] = {}
    pos_map: dict[Any, tuple[int, int]] = {}
    n_fwd, tot_toks, n_trunc = 0, 0, 0

    i = 0
    N = len(jobs_s)
    while i < N:
        clen = len(jobs_s[i]["text"])
        bs = 8 if clen < 2600 else (4 if clen < 5200 else (2 if clen < 8500 else 1))
        batch = jobs_s[i : i + bs]
        i += len(batch)

        fulls, dc0s, dc1s = [], [], []
        for jb in batch:
            o = jb["builder_fn"](jb["text"])
            fulls.append(o[0]); dc0s.append(o[-2]); dc1s.append(o[-1])

        enc = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=True, return_offsets_mapping=True)
        if int(enc["input_ids"].shape[1]) <= max_seq_len:
            offs_b = enc.pop("offset_mapping").numpy()
            attn_b = enc["attention_mask"].numpy()
            tot_toks += int(attn_b.sum())
            out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
            n_fwd += 1
            # Stack compact layers on GPU: [B, K, T, D] fp32
            hs_bk = torch.stack([out.hidden_states[li].float() for li in compact_layers], dim=1)
            del out
            for bi, jb in enumerate(batch):
                offs = offs_b[bi].tolist()
                valid_t = attn_b[bi] == 1
                dt0, _ = C18.char_range_to_token_bounds(offs, dc0s[bi], dc1s[bi])
                for ukey, spans in jb["units"]:
                    tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0s[bi], dc1s[bi], spans) if 0 <= t < len(offs) and valid_t[t]]
                    if tlist:
                        sub = hs_bk[bi, :, tlist, :]  # [K, L, D] on GPU
                        mk, nm = _pool_mean_and_normmean(sub, mid_k)
                        mean_map[ukey] = mk
                        nm_map[ukey] = nm
                        if need_mid_tokens:
                            tok_map[ukey] = sub[mid_k].to(torch.float16).cpu()
                        pos_map[ukey] = (dt0, tlist[0])
            del hs_bk
        else:
            for jb in batch:
                enc1, dc0, dc1, tr = _safe_tok_prefix(tok, jb["builder_fn"], jb["text"], max_seq_len)
                if tr:
                    n_trunc += 1
                offs = enc1["offset_mapping"][0].tolist()
                inp = enc1["input_ids"].to(device)
                tot_toks += int(inp.shape[1])
                out1 = model(input_ids=inp, output_hidden_states=True, use_cache=False)
                n_fwd += 1
                hs_k = torch.stack([out1.hidden_states[li][0].float() for li in compact_layers], dim=0)
                del out1
                dt0, _ = C18.char_range_to_token_bounds(offs, dc0, dc1)
                for ukey, spans in jb["units"]:
                    tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, spans) if 0 <= t < hs_k.shape[1]]
                    if tlist:
                        sub = hs_k[:, tlist, :]
                        mk, nm = _pool_mean_and_normmean(sub, mid_k)
                        mean_map[ukey] = mk
                        nm_map[ukey] = nm
                        if need_mid_tokens:
                            tok_map[ukey] = sub[mid_k].to(torch.float16).cpu()
                        pos_map[ukey] = (dt0, tlist[0])
                del hs_k
    return mean_map, nm_map, tok_map, pos_map, n_fwd, tot_toks, n_trunc


@torch.no_grad()
def score_yesno_prompts_batched(
    model, tok, device: str, prompts: list[str], max_len: int = 3840, batch_size: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact teacher-forced log P(" Yes" | prompt) - log P(" No" | prompt) accounting for tokenizer segmentation.
    Zero generate(), exact multi-token sum if Yes/No ever splits into >1 token.
    """
    yes_ids = tok(" Yes", add_special_tokens=False)["input_ids"]
    no_ids = tok(" No", add_special_tokens=False)["input_ids"]
    if not yes_ids:
        yes_ids = tok("Yes", add_special_tokens=False)["input_ids"]
    if not no_ids:
        no_ids = tok("No", add_special_tokens=False)["input_ids"]
    single_tok = (len(yes_ids) == 1 and len(no_ids) == 1)

    scores = np.zeros(len(prompts), dtype=np.float32)
    n_fwd, tot_toks = 0, 0
    t0 = time.time()

    # Sort by char length for minimal padding waste
    order = np.argsort([len(p) for p in prompts])
    i = 0
    N = len(order)
    while i < N:
        clen = len(prompts[int(order[i])])
        bs = min(batch_size, 8 if clen < 2200 else (4 if clen < 4500 else (2 if clen < 7500 else 1)))
        b_idx = order[i : i + bs]
        i += len(b_idx)
        bt = [prompts[int(k)] for k in b_idx]

        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=True)
        attn = enc["attention_mask"]
        tot_toks += int(attn.sum().item())
        if single_tok:
            out = model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)
            n_fwd += 1
            last_pos = (attn.sum(dim=1) - 1).to(device)  # [B]
            logits_last = out.logits[torch.arange(len(b_idx), device=device), last_pos, :].float()  # [B, V]
            lprobs = F.log_softmax(logits_last, dim=-1)
            diff = (lprobs[:, yes_ids[0]] - lprobs[:, no_ids[0]]).cpu().numpy()
            del out
            for bi, orig_k in enumerate(b_idx):
                scores[int(orig_k)] = float(diff[bi])
        else:
            # Multi-token fallback: sum exact log-probs across answer tokens
            for orig_k, ptxt in zip(b_idx, bt):
                p_ids = tok(ptxt, truncation=True, max_length=max_len - 8, add_special_tokens=True)["input_ids"]
                def _seq_lp(ans_ids):
                    nonlocal n_fwd
                    full = torch.tensor([p_ids + ans_ids], dtype=torch.long, device=device)
                    out = model(input_ids=full, use_cache=False)
                    n_fwd += 1
                    lp = F.log_softmax(out.logits[0].float(), dim=-1)
                    s_lp = sum(float(lp[len(p_ids) - 1 + t, ans_ids[t]].item()) for t in range(len(ans_ids)))
                    del out
                    return s_lp
                scores[int(orig_k)] = _seq_lp(yes_ids) - _seq_lp(no_ids)

    return scores, {
        "n_pairs": len(prompts), "yes_ids": yes_ids, "no_ids": no_ids,
        "single_tok_fastpath": single_tok, "n_fwd": n_fwd, "total_tokens": tot_toks,
        "sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def encode_standalone_scopes(model, tok, device: str, compact_layers: list[int], mid_k: int, scopes: list[str]) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Encode standalone untruncated scopes across all 3 compact layers (mean + norm-mean at primary)."""
    K = len(compact_layers)
    D = int(model.config.hidden_size)
    Ns = len(scopes)
    s_mean = np.zeros((Ns, K, D), dtype=np.float16)
    s_nm = np.zeros((Ns, D), dtype=np.float16)
    n_fwd, tot_toks = 0, 0
    for i in range(0, Ns, 32):
        bt = scopes[i : i + 32]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping").numpy()
        attn = enc["attention_mask"].numpy()
        tot_toks += int(attn.sum())
        out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
        n_fwd += 1
        hs_bk = torch.stack([out.hidden_states[li].float() for li in compact_layers], dim=1)
        del out
        for bi in range(len(bt)):
            valid = np.where((attn[bi] == 1) & ((offs[bi, :, 1] - offs[bi, :, 0]) > 0))[0]
            if len(valid) == 0:
                valid = np.where(attn[bi] == 1)[0]
            sub = hs_bk[bi, :, valid.tolist(), :]
            s_mean[i + bi], s_nm[i + bi] = _pool_mean_and_normmean(sub, mid_k)
        del hs_bk
    return s_mean, s_nm, n_fwd, tot_toks


def _make_shuffled_scope(dname: str, sc: str, all_scopes: list[str], idx_sc: int) -> str:
    """Deterministic mismatched/shuffled scope text control (C3)."""
    if dname == "quasileak":
        # Cyclic derangement across the 8 canonical scopes (strictly != sc)
        return all_scopes[(idx_sc + 1) % len(all_scopes)]
    # Privasis: reverse words if >=3 words, else cyclic derangement to another scope of closest char length
    ws = sc.split()
    if len(ws) >= 3:
        # Cyclic swap with a different scope of similar length so semantics truly change!
        return all_scopes[(idx_sc + max(1, len(all_scopes) // 7)) % len(all_scopes)]
    return all_scopes[(idx_sc + 1) % len(all_scopes)]


def extract_dataset_all_conditions(
    bkey: str, dname: str, docs: list[dict], w18_pt: dict, model, tok, nb: C22.ExactTokenLengthNeutralBuilder,
    device: str, compact_layers: list[int], prim_l: int, max_seq_len: int, proto: dict, out_dir: Path,
) -> dict[str, Any]:
    K = len(compact_layers)
    mid_k = compact_layers.index(prim_l)
    D = int(model.config.hidden_size)
    meta = w18_pt["meta"]
    q_idx = w18_pt["q_indices"].numpy()
    uniq_pols = w18_pt["unique_policies"]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]
    doc_map = {d["doc_id"]: d for d in docs}

    # Enumerate ALL candidate scopes per doc (zero gold filtering!) & unit spans per doc
    doc_scopes: dict[str, set[str]] = collections.defaultdict(set)
    doc_units_needed: dict[str, set[str]] = collections.defaultdict(set)
    doc_scope_actions: dict[tuple[str, str], str] = {}  # for C6 full-rule control on eval docs
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        did = m["doc_id"]
        doc_units_needed[did].add(m["unit_id"])
        for rl in parsed_pols[int(q_idx[mi])]["rules"]:
            doc_scopes[did].add(rl["scope_text"])
            act_l = "HIDE" if rl["action"] > 0 else ("KEEP" if rl["action"] < 0 else "NEUTRAL")
            doc_scope_actions.setdefault((did, rl["scope_text"]), act_l)
        if dname == "privasis":
            doc_scopes[did].add(E34_19.DEFAULT_SCOPE_TEXT)
            doc_scope_actions.setdefault((did, E34_19.DEFAULT_SCOPE_TEXT), "KEEP")

    doc_unit_spans: dict[str, list[tuple[str, list[list[int]]]]] = {}
    for did in sorted(doc_scopes.keys()):
        arm0 = next(iter(doc_map[did]["arms"].values()))
        doc_unit_spans[did] = [
            (u["unit_id"], u["char_spans"])
            for u in arm0["units"]
            if u["unit_type"] == prim_utype and u["unit_id"] in doc_units_needed[did]
        ]

    # Precompute prefix token lengths for every unique scope
    all_uniq_scopes = sorted({sc for scs in doc_scopes.values() for sc in scs})
    sc_pref_len = {sc: nb.prefix_token_len(sc) for sc in all_uniq_scopes}
    sc_to_idx = {sc: i for i, sc in enumerate(all_uniq_scopes)}

    stats: dict[str, Any] = {}

    # ---------------- 1. C0, C1 (v1, v2, v3), C2 + GPU D7 -> {bkey}__{dname}__c0_c1_c2.pt ----------------
    p_c012 = out_dir / f"{bkey}__{dname}__c0_c1_c2.pt"
    if not p_c012.exists():
        t0 = time.time()
        # 1a. C0 (no scope)
        jobs_c0 = [
            {"text": doc_map[did]["text"], "builder_fn": C22.build_c0_prompt,
             "units": [((did, uid), sp) for uid, sp in doc_unit_spans[did]]}
            for did in sorted(doc_scopes.keys())
        ]
        c0_mean, c0_nm, _, c0_pos, nf0, tt0, tr0 = _run_batched_doc_prompts(
            model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c0, need_mid_tokens=False
        )
        print(f"  [C0/{bkey}/{dname}] {len(jobs_c0)} docs | fwd={nf0} | {time.time() - t0:.1f}s", flush=True)

        # 1b. C1 (exact length-matched neutral references v1, v2, v3) — deduplicated per (doc_id, target_pref_len)!
        doc_pref_lens: dict[str, set[int]] = {did: {sc_pref_len[sc] for sc in scs} for did, scs in doc_scopes.items()}
        c1_maps: dict[str, tuple[dict, dict, dict, dict]] = {}
        nf1_tot, tt1_tot, tr1_tot = 0, 0, 0
        for vk in ("v1", "v2", "v3"):
            jobs_c1 = []
            for did in sorted(doc_pref_lens.keys()):
                for plen in sorted(doc_pref_lens[did]):
                    ntxt, _, _ = nb.get_neutral_for_target_prefix_len(vk, plen)
                    jobs_c1.append({
                        "text": doc_map[did]["text"],
                        "builder_fn": (lambda t, ns=ntxt: C22.build_c2_prefix_prompt(ns, t)),
                        "units": [((did, uid, plen), sp) for uid, sp in doc_unit_spans[did]],
                    })
            m1, nm1, tk1, pos1, nf1, tt1, tr1 = _run_batched_doc_prompts(
                model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c1, need_mid_tokens=(vk == "v1")
            )
            c1_maps[vk] = (m1, nm1, tk1, pos1)
            nf1_tot += nf1; tt1_tot += tt1; tr1_tot += tr1
            print(f"  [C1_{vk}/{bkey}/{dname}] {len(jobs_c1)} doc-len pairs | fwd={nf1} | {time.time() - t0:.1f}s", flush=True)

        # 1c. C2 (actual candidate action-free scope) + on-the-fly GPU D7 token displacement vs C1_v1!
        jobs_c2 = []
        for did in sorted(doc_scopes.keys()):
            for sc in sorted(doc_scopes[did]):
                jobs_c2.append({
                    "text": doc_map[did]["text"],
                    "builder_fn": (lambda t, s=sc: C22.build_c2_prefix_prompt(s, t)),
                    "units": [((did, uid, sc), sp) for uid, sp in doc_unit_spans[did]],
                })
        c2_mean, c2_nm, c2_tok, c2_pos, nf2, tt2, tr2 = _run_batched_doc_prompts(
            model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c2, need_mid_tokens=True
        )
        print(f"  [C2/{bkey}/{dname}] {len(jobs_c2)} doc-scope pairs | fwd={nf2} | {time.time() - t0:.1f}s", flush=True)

        # Assemble compact arrays & compute exact GPU D7 + exact alignment masks
        uniq_u = sorted(c0_mean.keys())
        u_to_row = {u: i for i, u in enumerate(uniq_u)}
        H0_arr = np.stack([c0_mean[u] for u in uniq_u], axis=0)          # [Nu, K, D] fp16
        H0_nm = np.stack([c0_nm[u] for u in uniq_u], axis=0)             # [Nu, D] fp16

        pair_keys = sorted(c2_mean.keys())
        pk_to_row = {k: i for i, k in enumerate(pair_keys)}
        Np = len(pair_keys)
        Hctx_arr = np.zeros((Np, K, D), dtype=np.float16)
        Hctx_nm = np.zeros((Np, D), dtype=np.float16)
        Href_v1 = np.zeros((Np, K, D), dtype=np.float16)
        Href_v1_nm = np.zeros((Np, D), dtype=np.float16)
        Href_avg = np.zeros((Np, K, D), dtype=np.float16)
        D7_arr = np.zeros((Np, 5), dtype=np.float32)  # [tok_l2_mean, tok_l2_max, tok_rel_mean, tok_rel_max, normtok_l2_mean]
        exact_pos_ok = np.zeros(Np, dtype=bool)
        pref_len_arr = np.zeros(Np, dtype=np.int32)

        c1_v1_m, c1_v1_nm, c1_v1_tk, c1_v1_pos = c1_maps["v1"]
        c1_v2_m = c1_maps["v2"][0]
        c1_v3_m = c1_maps["v3"][0]

        for pi, (did, uid, sc) in enumerate(pair_keys):
            plen = sc_pref_len[sc]
            pref_len_arr[pi] = plen
            Hctx_arr[pi] = c2_mean[(did, uid, sc)]
            Hctx_nm[pi] = c2_nm[(did, uid, sc)]
            rk = (did, uid, plen)
            if rk in c1_v1_m:
                v1 = c1_v1_m[rk]
                v2 = c1_v2_m.get(rk, v1)
                v3 = c1_v3_m.get(rk, v1)
                Href_v1[pi] = v1
                Href_v1_nm[pi] = c1_v1_nm[rk]
                Href_avg[pi] = ((v1.astype(np.float32) + v2.astype(np.float32) + v3.astype(np.float32)) / 3.0).astype(np.float16)
                exact_pos_ok[pi] = (c2_pos.get((did, uid, sc)) == c1_v1_pos.get(rk))
                if (did, uid, sc) in c2_tok and rk in c1_v1_tk:
                    D7_arr[pi] = _compute_d7_tok_metrics(
                        c2_tok[(did, uid, sc)].to(device, dtype=torch.float32),
                        c1_v1_tk[rk].to(device, dtype=torch.float32),
                    )
        del c2_tok, c1_maps

        torch.save({
            "backbone": bkey, "dataset": dname, "compact_layers": compact_layers, "primary_layer": prim_l,
            "uniq_units": uniq_u, "u_to_row": u_to_row,
            "H0": torch.from_numpy(H0_arr), "H0_nm": torch.from_numpy(H0_nm),
            "pair_keys": pair_keys, "pk_to_row": pk_to_row,
            "Hctx": torch.from_numpy(Hctx_arr), "Hctx_nm": torch.from_numpy(Hctx_nm),
            "Href_v1": torch.from_numpy(Href_v1), "Href_v1_nm": torch.from_numpy(Href_v1_nm),
            "Href_avg": torch.from_numpy(Href_avg),
            "D7_tok": torch.from_numpy(D7_arr),
            "exact_pos_ok": torch.from_numpy(exact_pos_ok),
            "pref_len": torch.from_numpy(pref_len_arr),
        }, p_c012)
        sec012 = round(time.time() - t0, 2)
        stats["c0_c1_c2"] = {
            "n_units": len(uniq_u), "n_pairs": Np, "exact_pos_match_frac": round(float(exact_pos_ok.mean()), 6),
            "n_fwd": nf0 + nf1_tot + nf2, "total_tokens": tt0 + tt1_tot + tt2, "n_trunc": tr0 + tr1_tot + tr2,
            "sec": sec012, "mb": round(p_c012.stat().st_size / 1e6, 1),
        }
        print(f"  [C012/{bkey}/{dname}] Saved {p_c012.name} ({stats['c0_c1_c2']['mb']} MB) in {sec012}s | exact_pos={stats['c0_c1_c2']['exact_pos_match_frac']}", flush=True)
    else:
        stats["c0_c1_c2"] = {"status": "CACHED"}

    # ---------------- 2. C3 (shuffled), C4 (causal suffix), C6 (full rule w/ action), S (standalone) ----------------
    p_ctrl = out_dir / f"{bkey}__{dname}__controls_c3_c4_c6.pt"
    eval_docs = sorted(
        {m["doc_id"] for m in meta if m["unit_type"] == prim_utype and (dname == "privasis" or m.get("split") == "test")}
    )
    if not p_ctrl.exists():
        t0 = time.time()
        jobs_c3, jobs_c4, jobs_c6 = [], [], []
        c3_map_scope: dict[str, str] = {}
        for sc in all_uniq_scopes:
            c3_map_scope[sc] = _make_shuffled_scope(dname, sc, all_uniq_scopes, sc_to_idx[sc])

        for did in eval_docs:
            txt = doc_map[did]["text"]
            for sc in sorted(doc_scopes[did]):
                sc_sh = c3_map_scope[sc]
                act_l = doc_scope_actions.get((did, sc), "KEEP")
                ul = [((did, uid, sc), sp) for uid, sp in doc_unit_spans[did]]
                jobs_c3.append({"text": txt, "builder_fn": (lambda t, s=sc_sh: C22.build_c2_prefix_prompt(s, t)), "units": ul})
                jobs_c4.append({"text": txt, "builder_fn": (lambda t, s=sc: C22.build_c4_suffix_prompt(s, t)), "units": ul})
                jobs_c6.append({"text": txt, "builder_fn": (lambda t, a=act_l, s=sc: C22.build_c6_full_rule_prompt(a, s, t)), "units": ul})

        c3_m, _, _, _, nf3, tt3, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c3)
        c4_m, _, _, _, nf4, tt4, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c4)
        c6_m, _, _, _, nf6, tt6, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, jobs_c6)
        s_mean, s_nm, nfs, tts = encode_standalone_scopes(model, tok, device, compact_layers, mid_k, all_uniq_scopes)

        ekeys = sorted(c3_m.keys())
        ek_to_row = {k: i for i, k in enumerate(ekeys)}
        H_c3 = np.stack([c3_m[k] for k in ekeys], axis=0)
        H_c4 = np.stack([c4_m.get(k, np.zeros((K, D), dtype=np.float16)) for k in ekeys], axis=0)
        H_c6 = np.stack([c6_m.get(k, np.zeros((K, D), dtype=np.float16)) for k in ekeys], axis=0)

        torch.save({
            "backbone": bkey, "dataset": dname, "compact_layers": compact_layers, "primary_layer": prim_l,
            "eval_keys": ekeys, "ek_to_row": ek_to_row,
            "H_c3": torch.from_numpy(H_c3), "H_c4": torch.from_numpy(H_c4), "H_c6": torch.from_numpy(H_c6),
            "c3_scope_map": c3_map_scope,
            "scope_texts": all_uniq_scopes, "sc_to_idx": sc_to_idx,
            "S_mean": torch.from_numpy(s_mean), "S_nm": torch.from_numpy(s_nm),
        }, p_ctrl)
        sec_c = round(time.time() - t0, 2)
        stats["controls_c3_c4_c6"] = {
            "n_eval_pairs": len(ekeys), "n_scopes": len(all_uniq_scopes),
            "n_fwd": nf3 + nf4 + nf6 + nfs, "total_tokens": tt3 + tt4 + tt6 + tts, "sec": sec_c,
        }
        print(f"  [Ctrl/{bkey}/{dname}] Saved {p_ctrl.name} ({p_ctrl.stat().st_size / 1e6:.1f} MB) in {sec_c}s", flush=True)
    else:
        stats["controls_c3_c4_c6"] = {"status": "CACHED"}

    # ---------------- 3. Frozen Native Yes/No Teacher-Forced Reference (v1 full eval + v2 200-unit subset) ----------------
    p_yn = out_dir / f"{bkey}__{dname}__yesno.pt"
    if not p_yn.exists():
        tpl1 = proto["prompt_templates"]["yesno_v1"]
        tpl2 = proto["prompt_templates"]["yesno_v2"]
        yn_keys, yn_prompts = [], []
        eval_unit_list = []
        for did in eval_docs:
            txt = doc_map[did]["text"]
            for uid, spans in doc_unit_spans[did]:
                eval_unit_list.append((did, uid))
                for sc in sorted(doc_scopes[did]):
                    yn_keys.append((did, uid, sc))
                    yn_prompts.append(C22.build_yesno_prompt(tpl1, sc, txt, spans))
        sc_v1, st_v1 = score_yesno_prompts_batched(model, tok, device, yn_prompts, max_len=min(max_seq_len, 3840), batch_size=4)

        # Prompt sensitivity v2 on deterministic first 200 eval units
        sub_u = set(eval_unit_list[: int(proto["e2_readouts"]["yesno_v2_subset_n_units"])])
        yn2_keys, yn2_prompts = [], []
        for did in eval_docs:
            txt = doc_map[did]["text"]
            for uid, spans in doc_unit_spans[did]:
                if (did, uid) not in sub_u:
                    continue
                for sc in sorted(doc_scopes[did]):
                    yn2_keys.append((did, uid, sc))
                    yn2_prompts.append(C22.build_yesno_prompt(tpl2, sc, txt, spans))
        sc_v2, st_v2 = score_yesno_prompts_batched(model, tok, device, yn2_prompts, max_len=min(max_seq_len, 3840), batch_size=4)

        torch.save({
            "backbone": bkey, "dataset": dname,
            "yn_keys": yn_keys, "yn_key_to_row": {k: i for i, k in enumerate(yn_keys)},
            "scores_v1": torch.from_numpy(sc_v1), "stats_v1": st_v1,
            "yn2_keys": yn2_keys, "yn2_key_to_row": {k: i for i, k in enumerate(yn2_keys)},
            "scores_v2": torch.from_numpy(sc_v2), "stats_v2": st_v2,
        }, p_yn)
        stats["yesno"] = {"v1": st_v1, "v2": st_v2}
        print(f"  [YesNo/{bkey}/{dname}] v1={len(yn_keys)} pairs ({st_v1['sec']}s), v2={len(yn2_keys)} pairs ({st_v2['sec']}s)", flush=True)
    else:
        stats["yesno"] = {"status": "CACHED"}

    return stats


def extract_e4_hn_and_e5_fresh(
    bkey: str, model, tok, nb: C22.ExactTokenLengthNeutralBuilder, device: str,
    compact_layers: list[int], prim_l: int, max_seq_len: int, proto: dict, ws: Path, out_dir: Path,
) -> dict[str, Any]:
    """Extract full C0, C1(v1-v3), C2, C3, C4, S, D7, and YesNo features for ALL 60 controlled E4 CF2/CF3
    hard-negative cases AND ALL 120 frozen E5 fresh synthetic diagnostic documents!
    """
    out_p = out_dir / f"{bkey}__e4_hn_and_e5_fresh.pt"
    if out_p.exists():
        return {"status": "CACHED"}

    t0 = time.time()
    mid_k = compact_layers.index(prim_l)
    K = len(compact_layers)
    D = int(model.config.hidden_size)
    hn_cases = C18.load_jsonl(ws / proto["repo_data_dir"] / "manifests/cf_hard_neg.jsonl")
    fresh_docs = C18.load_jsonl(ws / proto["repo_data_dir"] / "manifests/fresh_panel.jsonl")
    tpl1 = proto["prompt_templates"]["yesno_v1"]

    def _extract_bundle(records: list[dict], is_hn: bool) -> dict[str, Any]:
        # Standardize record format -> (doc_id, text, units=[(uid, spans)], scopes=[sc_str])
        norm = []
        all_sc = set()
        for r in records:
            if is_hn:
                units = [(r["unit_A"]["unit_id"], r["unit_A"]["char_spans"]), (r["unit_B"]["unit_id"], r["unit_B"]["char_spans"])]
                scs = [s["scope_text"] for s in r["scopes"]]
            else:
                units = [(u["unit_id"], u["char_spans"]) for u in r["units"]]
                scs = [cr["scope_text"] for cr in r["candidate_rules"]]
            for s in scs:
                all_sc.add(s)
            norm.append((r["doc_id"], r["text"], units, scs))

        uniq_sc = sorted(all_sc)
        sc_idx = {s: i for i, s in enumerate(uniq_sc)}
        sc_plen = {s: nb.prefix_token_len(s) for s in uniq_sc}
        S_mean, S_nm, _, _ = encode_standalone_scopes(model, tok, device, compact_layers, mid_k, uniq_sc)

        # C0
        j0 = [{"text": txt, "builder_fn": C22.build_c0_prompt, "units": [((did, uid), sp) for uid, sp in ul]} for did, txt, ul, _ in norm]
        c0_m, c0_nm, _, _, nf0, tt0, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, j0)

        # C1 v1, v2, v3
        c1_maps = {}
        nf1, tt1 = 0, 0
        for vk in ("v1", "v2", "v3"):
            j1 = []
            for did, txt, ul, scs in norm:
                for pl in sorted({sc_plen[s] for s in scs}):
                    nt, _, _ = nb.get_neutral_for_target_prefix_len(vk, pl)
                    j1.append({"text": txt, "builder_fn": (lambda t, ns=nt: C22.build_c2_prefix_prompt(ns, t)), "units": [((did, uid, pl), sp) for uid, sp in ul]})
            m1, nm1, tk1, pos1, nf, tt, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, j1, need_mid_tokens=(vk == "v1"))
            c1_maps[vk] = (m1, nm1, tk1, pos1)
            nf1 += nf; tt1 += tt

        # C2, C3 (shifted scope from another doc), C4 (suffix)
        j2, j3, j4 = [], [], []
        yn_keys, yn_prompts = [], []
        for did, txt, ul, scs in norm:
            for sc in scs:
                sc_sh = uniq_sc[(sc_idx[sc] + max(1, len(uniq_sc) // 5)) % len(uniq_sc)]
                u_l = [((did, uid, sc), sp) for uid, sp in ul]
                j2.append({"text": txt, "builder_fn": (lambda t, s=sc: C22.build_c2_prefix_prompt(s, t)), "units": u_l})
                j3.append({"text": txt, "builder_fn": (lambda t, s=sc_sh: C22.build_c2_prefix_prompt(s, t)), "units": u_l})
                j4.append({"text": txt, "builder_fn": (lambda t, s=sc: C22.build_c4_suffix_prompt(s, t)), "units": u_l})
            for uid, sp in ul:
                for sc in scs:
                    yn_keys.append((did, uid, sc))
                    yn_prompts.append(C22.build_yesno_prompt(tpl1, sc, txt, sp))

        c2_m, c2_nm, c2_tk, c2_pos, nf2, tt2, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, j2, need_mid_tokens=True)
        c3_m, _, _, _, nf3, tt3, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, j3)
        c4_m, _, _, _, nf4, tt4, _ = _run_batched_doc_prompts(model, tok, device, compact_layers, mid_k, max_seq_len, j4)
        yn_sc, yn_st = score_yesno_prompts_batched(model, tok, device, yn_prompts, max_len=2048, batch_size=8)

        # Pack pair arrays aligned with yn_keys!
        Np = len(yn_keys)
        H0_p = np.zeros((Np, K, D), dtype=np.float16)
        Hctx_p = np.zeros((Np, K, D), dtype=np.float16)
        Href1_p = np.zeros((Np, K, D), dtype=np.float16)
        HrefA_p = np.zeros((Np, K, D), dtype=np.float16)
        Hc3_p = np.zeros((Np, K, D), dtype=np.float16)
        Hc4_p = np.zeros((Np, K, D), dtype=np.float16)
        S_p = np.zeros((Np, K, D), dtype=np.float16)
        D7_p = np.zeros((Np, 5), dtype=np.float32)
        ex_pos = np.zeros(Np, dtype=bool)

        for pi, (did, uid, sc) in enumerate(yn_keys):
            pl = sc_plen[sc]
            H0_p[pi] = c0_m[(did, uid)]
            Hctx_p[pi] = c2_m[(did, uid, sc)]
            Hc3_p[pi] = c3_m[(did, uid, sc)]
            Hc4_p[pi] = c4_m[(did, uid, sc)]
            S_p[pi] = S_mean[sc_idx[sc]]
            v1 = c1_maps["v1"][0][(did, uid, pl)]
            v2 = c1_maps["v2"][0][(did, uid, pl)]
            v3 = c1_maps["v3"][0][(did, uid, pl)]
            Href1_p[pi] = v1
            HrefA_p[pi] = ((v1.astype(np.float32) + v2.astype(np.float32) + v3.astype(np.float32)) / 3.0).astype(np.float16)
            ex_pos[pi] = (c2_pos[(did, uid, sc)] == c1_maps["v1"][3][(did, uid, pl)])
            D7_p[pi] = _compute_d7_tok_metrics(
                c2_tk[(did, uid, sc)].to(device, dtype=torch.float32),
                c1_maps["v1"][2][(did, uid, pl)].to(device, dtype=torch.float32),
            )

        return {
            "pair_keys": yn_keys, "pk_to_row": {k: i for i, k in enumerate(yn_keys)},
            "H0": torch.from_numpy(H0_p), "Hctx": torch.from_numpy(Hctx_p),
            "Href_v1": torch.from_numpy(Href1_p), "Href_avg": torch.from_numpy(HrefA_p),
            "H_c3": torch.from_numpy(Hc3_p), "H_c4": torch.from_numpy(Hc4_p),
            "S": torch.from_numpy(S_p), "D7_tok": torch.from_numpy(D7_p),
            "exact_pos_ok": torch.from_numpy(ex_pos), "yesno_v1": torch.from_numpy(yn_sc),
            "n_fwd": nf0 + nf1 + nf2 + nf3 + nf4 + yn_st["n_fwd"],
            "total_tokens": tt0 + tt1 + tt2 + tt3 + tt4 + yn_st["total_tokens"],
        }

    b_hn = _extract_bundle(hn_cases, is_hn=True)
    b_fr = _extract_bundle(fresh_docs, is_hn=False)
    torch.save({"backbone": bkey, "compact_layers": compact_layers, "primary_layer": prim_l, "e4_hn": b_hn, "e5_fresh": b_fr}, out_p)
    sec = round(time.time() - t0, 2)
    print(f"  [E4_HN+E5_Fresh/{bkey}] Saved {out_p.name} ({out_p.stat().st_size / 1e6:.1f} MB) in {sec}s", flush=True)
    return {
        "e4_hn_pairs": len(b_hn["pair_keys"]), "e5_fresh_pairs": len(b_fr["pair_keys"]),
        "n_fwd": b_hn["n_fwd"] + b_fr["n_fwd"], "total_tokens": b_hn["total_tokens"] + b_fr["total_tokens"], "sec": sec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w22_protocol.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    bcfg = proto["backbones"][args.backbone]
    out_dir = WS / proto["runs_dir"] / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    canon_by_ds: dict[str, list[dict]] = collections.defaultdict(list)
    with (WS / "runs/w18/canonical_docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] in ("quasileak", "privasis"):
                canon_by_ds[r["dataset"]].append(r)

    model_dir = WS / bcfg["local_dir"]
    print(f"[W22 Extract] Loading frozen {args.backbone} ({model_dir}) on {args.device}...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    nb = C22.ExactTokenLengthNeutralBuilder(tok, proto["prompt_templates"]["neutral_reference_pools"])
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(args.device)
    model.eval()

    all_stats: dict[str, Any] = {"backbone": args.backbone, "device": args.device, "datasets": {}}
    for dname in ("quasileak", "privasis"):
        w18_pt = torch.load(WS / proto["datasets"][dname]["w18_cache"].format(backbone=args.backbone), map_location="cpu", weights_only=False)
        all_stats["datasets"][dname] = extract_dataset_all_conditions(
            args.backbone, dname, canon_by_ds[dname], w18_pt, model, tok, nb, args.device,
            compact_layers=bcfg["compact_layers_1idx"], prim_l=int(bcfg["primary_layer"]),
            max_seq_len=int(bcfg["max_seq_len"]), proto=proto, out_dir=out_dir,
        )

    all_stats["e4_hn_and_e5_fresh"] = extract_e4_hn_and_e5_fresh(
        args.backbone, model, tok, nb, args.device,
        compact_layers=bcfg["compact_layers_1idx"], prim_l=int(bcfg["primary_layer"]),
        max_seq_len=int(bcfg["max_seq_len"]), proto=proto, ws=WS, out_dir=out_dir,
    )

    if torch.cuda.is_available():
        all_stats["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3)
    all_stats["total_elapsed_sec"] = round(time.time() - t0, 2)
    C22.write_json(out_dir / f"w22_extraction_stats_{args.backbone}.json", all_stats)
    print(f"[W22 Extract/{args.backbone}] DONE in {all_stats['total_elapsed_sec']}s | peak_mem={all_stats.get('peak_gpu_mem_gb')} GB", flush=True)


if __name__ == "__main__":
    main()
