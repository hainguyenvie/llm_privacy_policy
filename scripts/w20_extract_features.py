"""Week 20 Frozen Feature Extraction (GPU):
Extracts strictly zero-decoding (eval(), torch.no_grad(), bfloat16) features for B1 and B2:
  1. NS-all action-free contextual unit states at 3 depths (25%, mid, 85%) -> runs/w20/features/{bkey}__{dname}__ns_all.pt
  2. Multi-layer independent scope embeddings (3 depths + training-only deterministic paraphrases) -> runs/w20/features/{bkey}__{dname}__ml_scopes.pt
  3. Token-level unit states (N0, max 32 toks) & scope token states (S_ind, max 16 toks) at primary mid layer -> runs/w20/features/{bkey}__{dname}__tokens.pt
  4. Synthetic counterfactual panel (100 QL + 100 PZ x 7 variants): N0, N1, NS-all, Q, plus BOTH v1 & v2 parsed rule/scope embeddings -> runs/w20/features/{bkey}__{dname}__cf_panel.pt

Usage (run in parallel on 2x L40S):
  python -u scripts/w20_extract_features.py --backbone B1 --device cuda:0
  python -u scripts/w20_extract_features.py --backbone B2 --device cuda:1
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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


def safe_tokenize_ns_all(tok, scopes: list[str], text: str, max_len: int = 4096):
    """Trim document cleanly from right if [Scopes]+[Doc] exceeds max_len so scopes are NEVER truncated."""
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


@torch.no_grad()
def encode_texts_multilayer(
    model, tok, texts: list[str], layers_1idx: list[int], device: str, batch_size: int = 48, max_len: int = 256
) -> tuple[np.ndarray, int]:
    """Return [N, K, D] float16 array and number of forward batches."""
    D = int(model.config.hidden_size)
    K = len(layers_1idx)
    if not texts:
        return np.zeros((0, K, D), dtype=np.float16), 0
    chunks = []
    n_fwd = 0
    for i in range(0, len(texts), batch_size):
        bt = texts[i : i + batch_size]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        n_fwd += 1
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        lay_vecs = []
        for li in layers_1idx:
            hs = out.hidden_states[li].float()
            pooled = (hs * mask).sum(dim=1) / denom
            lay_vecs.append(pooled.cpu().numpy().astype(np.float16))
        chunks.append(np.stack(lay_vecs, axis=1))  # [B, K, D]
    return np.concatenate(chunks, axis=0), n_fwd


@torch.no_grad()
def encode_texts_tokens(
    model, tok, texts: list[str], layer_1idx: int, device: str, max_toks: int = 16, batch_size: int = 48
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return (tok_vecs [N, max_toks, D] fp16, lengths [N] int32, n_trunc, n_fwd)."""
    D = int(model.config.hidden_size)
    N = len(texts)
    out_arr = np.zeros((N, max_toks, D), dtype=np.float16)
    lens = np.zeros(N, dtype=np.int32)
    n_trunc = 0
    n_fwd = 0
    for i in range(0, N, batch_size):
        bt = texts[i : i + batch_size]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping").numpy()
        attn = enc["attention_mask"].numpy()
        out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
        n_fwd += 1
        hs = out.hidden_states[layer_1idx].float().cpu().numpy()
        for bi in range(len(bt)):
            valid = np.where((attn[bi] == 1) & ((offs[bi, :, 1] - offs[bi, :, 0]) > 0))[0]
            if len(valid) == 0:
                valid = np.where(attn[bi] == 1)[0]
            if len(valid) > max_toks:
                n_trunc += 1
                valid = valid[:max_toks]
            L = len(valid)
            lens[i + bi] = L
            if L > 0:
                out_arr[i + bi, :L] = hs[bi, valid].astype(np.float16)
    return out_arr, lens, n_trunc, n_fwd


@torch.no_grad()
def extract_ns_all_and_tokens(
    bkey: str, dname: str, docs: list[dict], w18_pt: dict, model, tok, device: str,
    headroom_layers: list[int], prim_mid: int, max_seq_len: int,
    max_unit_toks: int, max_scope_toks: int, out_dir: Path,
) -> dict[str, Any]:
    stats: dict[str, Any] = {"backbone": bkey, "dataset": dname}
    D = int(model.config.hidden_size)
    K = len(headroom_layers)
    meta = w18_pt["meta"]
    N_meta = len(meta)

    # Map (doc_id, policy_arm, unit_id) -> row index in meta
    key_to_idx: dict[tuple[str, str, str], int] = {}
    for i, m in enumerate(meta):
        key_to_idx[(m["doc_id"], m["policy_arm"], m["unit_id"])] = i

    # --- 1. Multi-layer independent scopes + training-only paraphrases ---
    ml_path = out_dir / f"{bkey}__{dname}__ml_scopes.pt"
    if not ml_path.exists():
        t0 = time.time()
        uniq_pols = w18_pt["unique_policies"]
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
        parsed_pols = [parser(p) for p in uniq_pols]
        base_scopes = sorted(set([r["scope_text"] for p in parsed_pols for r in p["rules"]] + [E34_19.DEFAULT_SCOPE_TEXT]))
        para1_scopes = [C20.make_scope_paraphrase(s, dname, 1) for s in base_scopes]
        para2_scopes = [C20.make_scope_paraphrase(s, dname, 2) for s in base_scopes]

        all_sc_texts = sorted(set(base_scopes + para1_scopes + para2_scopes))
        sc_to_id = {s: i for i, s in enumerate(all_sc_texts)}
        sc_vecs, nf_sc = encode_texts_multilayer(model, tok, all_sc_texts, headroom_layers, device)
        torch.save({
            "backbone": bkey, "dataset": dname, "layers_1idx": headroom_layers, "hidden_dim": D,
            "scope_texts": all_sc_texts, "scope_to_id": sc_to_id,
            "base_scopes": base_scopes,
            "vecs": torch.from_numpy(sc_vecs),  # [S, K, D] fp16
        }, ml_path)
        stats["ml_scopes"] = {"n_scopes": len(all_sc_texts), "n_fwd": nf_sc, "sec": round(time.time() - t0, 2)}
        print(f"  [{bkey}/{dname}] Saved {ml_path.name}: {len(all_sc_texts)} scopes x {K} layers in {stats['ml_scopes']['sec']}s", flush=True)
    else:
        stats["ml_scopes"] = {"status": "CACHED"}

    # --- 2. NS-all contextual unit states at 3 depths ---
    ns_path = out_dir / f"{bkey}__{dname}__ns_all.pt"
    if not ns_path.exists():
        t0 = time.time()
        NS_all = torch.zeros((N_meta, K, D), dtype=torch.float16)
        valid_ns = np.zeros(N_meta, dtype=bool)
        n_fwd = 0
        n_trunc_docs = 0
        n_trunc_units = 0
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))

        for di, doc in enumerate(docs):
            text = doc["text"]
            did = doc["doc_id"]
            # Deduplicate identical ordered action-free scope lists across arms of the same document!
            # (On QuasiLeak, orig and reas ALWAYS share the exact same 8 scopes -> 1 forward pass per doc!)
            arm_cache: dict[tuple[str, ...], tuple[dict[str, tuple[torch.Tensor, bool]], bool]] = {}
            for arm_name, arm_obj in doc["arms"].items():
                units = arm_obj["units"]
                if not units:
                    continue
                parsed = parser(arm_obj["policy"])
                scopes = [r["scope_text"] for r in parsed["rules"]]
                ordered_key = tuple(sorted(set(s.strip() for s in scopes if s and s.strip()), key=lambda x: x.lower()))
                if ordered_key not in arm_cache:
                    enc, _, _, dc0, dc1, _, tr = safe_tokenize_ns_all(tok, list(ordered_key), text, max_len=max_seq_len)
                    if tr:
                        n_trunc_docs += 1
                    offs = enc["offset_mapping"][0].tolist()
                    u_toks = [C18.char_spans_to_token_indices(offs, dc0, dc1, u["char_spans"]) for u in units]
                    out = model(input_ids=enc["input_ids"].to(device), output_hidden_states=True, use_cache=False)
                    n_fwd += 1
                    hs = torch.stack([out.hidden_states[li][0] for li in headroom_layers], dim=0)
                    pooled, val_flags = X18.pool_unit_hidden(hs, u_toks)
                    del out, hs
                    arm_cache[ordered_key] = ({u["unit_id"]: (pooled[i], val_flags[i]) for i, u in enumerate(units)}, tr)

                uid_map, _ = arm_cache[ordered_key]
                for u in units:
                    idx = key_to_idx.get((did, arm_name, u["unit_id"]))
                    if idx is not None and u["unit_id"] in uid_map:
                        vec, ok = uid_map[u["unit_id"]]
                        NS_all[idx] = vec
                        valid_ns[idx] = ok
                        if not ok:
                            n_trunc_units += 1

            if (di + 1) % 300 == 0 or (di + 1) == len(docs):
                print(f"  [{bkey}/{dname}] NS-all {di + 1}/{len(docs)} docs | fwd={n_fwd} | {time.time() - t0:.1f}s", flush=True)

        torch.save({
            "backbone": bkey, "dataset": dname, "layers_1idx": headroom_layers, "hidden_dim": D,
            "NS_all": NS_all, "valid_ns_all": torch.from_numpy(valid_ns),
            "n_fwd": n_fwd, "n_trunc_docs": n_trunc_docs, "n_trunc_units": n_trunc_units,
        }, ns_path)
        stats["ns_all"] = {
            "n_units": N_meta, "n_valid": int(valid_ns.sum()), "n_fwd": n_fwd,
            "n_trunc_docs": n_trunc_docs, "n_trunc_units": n_trunc_units, "sec": round(time.time() - t0, 2),
        }
        print(f"  [{bkey}/{dname}] Saved {ns_path.name} ({ns_path.stat().st_size / 1e6:.1f} MB) in {stats['ns_all']['sec']}s", flush=True)
    else:
        stats["ns_all"] = {"status": "CACHED"}

    # --- 3. Token-level unit states (N0, primary mid layer) & scope token states (S_ind) ---
    tok_path = out_dir / f"{bkey}__{dname}__tokens.pt"
    if not tok_path.exists():
        t0 = time.time()
        # Only extract unique (doc_id, unit_id) for primary unit_type (group for QL, attribute_occurrence for PZ)
        prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
        uniq_units: list[tuple[str, str]] = []
        du_to_row: dict[tuple[str, str], int] = {}
        for m in meta:
            if m["unit_type"] != prim_utype:
                continue
            key = (m["doc_id"], m["unit_id"])
            if key not in du_to_row:
                du_to_row[key] = len(uniq_units)
                uniq_units.append(key)

        Nu = len(uniq_units)
        unit_toks = np.zeros((Nu, max_unit_toks, D), dtype=np.float16)
        unit_lens = np.zeros(Nu, dtype=np.int32)
        n_unit_trunc = 0
        n_fwd_u = 0

        for di, doc in enumerate(docs):
            did = doc["doc_id"]
            text = doc["text"]
            arm0 = next(iter(doc["arms"].values()))
            units = [u for u in arm0["units"] if u["unit_type"] == prim_utype and (did, u["unit_id"]) in du_to_row]
            if not units:
                continue
            enc0, _, _, dc0, dc1, _ = X18.safe_tokenize_doc_policy(tok, "N0", "", text, max_len=max_seq_len)
            offs = enc0["offset_mapping"][0].tolist()
            out0 = model(input_ids=enc0["input_ids"].to(device), output_hidden_states=True, use_cache=False)
            n_fwd_u += 1
            hs = out0.hidden_states[prim_mid][0].float().cpu().numpy()  # [T, D]
            del out0
            for u in units:
                row = du_to_row[(did, u["unit_id"])]
                tlist = C18.char_spans_to_token_indices(offs, dc0, dc1, u["char_spans"])
                tlist = [t for t in tlist if 0 <= t < hs.shape[0]]
                if len(tlist) > max_unit_toks:
                    n_unit_trunc += 1
                    tlist = tlist[:max_unit_toks]
                unit_lens[row] = len(tlist)
                if tlist:
                    unit_toks[row, : len(tlist)] = hs[tlist].astype(np.float16)

        # Scope token states for all unique parsed scopes
        uniq_pols = w18_pt["unique_policies"]
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
        parsed_pols = [parser(p) for p in uniq_pols]
        sc_texts = sorted(set([r["scope_text"] for p in parsed_pols for r in p["rules"]] + [E34_19.DEFAULT_SCOPE_TEXT]))
        sc_toks, sc_lens, n_sc_trunc, n_fwd_s = encode_texts_tokens(model, tok, sc_texts, prim_mid, device, max_toks=max_scope_toks)

        torch.save({
            "backbone": bkey, "dataset": dname, "layer_1idx": prim_mid, "hidden_dim": D,
            "prim_unit_type": prim_utype,
            "uniq_units": uniq_units, "du_to_row": du_to_row,
            "unit_toks": torch.from_numpy(unit_toks), "unit_lens": torch.from_numpy(unit_lens),
            "n_unit_trunc": n_unit_trunc,
            "scope_texts": sc_texts, "scope_to_row": {s: i for i, s in enumerate(sc_texts)},
            "scope_toks": torch.from_numpy(sc_toks), "scope_lens": torch.from_numpy(sc_lens),
            "n_scope_trunc": n_sc_trunc,
        }, tok_path)
        stats["tokens"] = {
            "n_uniq_units": Nu, "unit_mean_len": round(float(unit_lens.mean()), 2), "n_unit_trunc": n_unit_trunc,
            "n_uniq_scopes": len(sc_texts), "scope_mean_len": round(float(sc_lens.mean()), 2), "n_scope_trunc": n_sc_trunc,
            "n_fwd": n_fwd_u + n_fwd_s, "sec": round(time.time() - t0, 2),
        }
        print(f"  [{bkey}/{dname}] Saved {tok_path.name} ({tok_path.stat().st_size / 1e6:.1f} MB) in {stats['tokens']['sec']}s", flush=True)
    else:
        stats["tokens"] = {"status": "CACHED"}

    return stats


@torch.no_grad()
def extract_cf_panel(
    bkey: str, dname: str, cf_recs: list[dict], model, tok, device: str,
    prim_mid: int, variants_order: list[str], out_dir: Path,
) -> dict[str, Any]:
    cp = out_dir / f"{bkey}__{dname}__cf_panel.pt"
    if cp.exists():
        return {"status": "CACHED"}
    t0 = time.time()
    recs = [r for r in cf_recs if r["dataset"] == dname]
    n_docs = len(recs)
    V = len(variants_order)
    D = int(model.config.hidden_size)
    n_fwd = 0

    def pool_ab(prompts: list[str], sp_a: list[list[tuple[int, int]]], sp_b: list[list[tuple[int, int]]], bs: int = 4):
        nonlocal n_fwd
        A_l, B_l = [], []
        for i in range(0, len(prompts), bs):
            bt = prompts[i : i + bs]
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=3584, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping").numpy()
            attn = enc["attention_mask"].numpy()
            out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
            n_fwd += 1
            hs = out.hidden_states[prim_mid].float().cpu().numpy()
            for bi in range(len(bt)):
                valid = (attn[bi] == 1) & ((offs[bi, :, 1] - offs[bi, :, 0]) > 0)
                def _p(spans):
                    m = np.zeros(len(offs[bi]), dtype=bool)
                    for s0, s1 in spans:
                        m |= valid & (offs[bi, :, 1] > s0) & (offs[bi, :, 0] < s1)
                    return hs[bi, m].mean(axis=0) if np.any(m) else np.zeros(D, dtype=np.float32)
                A_l.append(_p(sp_a[i + bi]))
                B_l.append(_p(sp_b[i + bi]))
        return np.stack(A_l, axis=0), np.stack(B_l, axis=0)

    # 1. N0
    n0_p = [f"Document:\n{r['text']}" for r in recs]
    off0 = len("Document:\n")
    N0_A, N0_B = pool_ab(n0_p, [[(a + off0, b + off0) for a, b in r["unit_A"]["spans"]] for r in recs],
                         [[(a + off0, b + off0) for a, b in r["unit_B"]["spans"]] for r in recs], bs=4)

    # 2. N1 ([Policy]+[Doc])
    n1_p, sa1, sb1, q_txts = [], [], [], []
    for r in recs:
        for vn in variants_order:
            ptxt = r["variants"][vn]["text"]
            pref = f"Policy:\n{ptxt}\n\nDocument:\n"
            n1_p.append(pref + r["text"])
            o1 = len(pref)
            sa1.append([(a + o1, b + o1) for a, b in r["unit_A"]["spans"]])
            sb1.append([(a + o1, b + o1) for a, b in r["unit_B"]["spans"]])
            q_txts.append(ptxt)
    N1_A_f, N1_B_f = pool_ab(n1_p, sa1, sb1, bs=4)
    N1_A, N1_B = N1_A_f.reshape(n_docs, V, D), N1_B_f.reshape(n_docs, V, D)

    # 3. NS-all (2-scope for HH/HK/KH/KK/HK_para/KH_para; 3-scope for HK_irrel -> only 2 passes per doc!)
    ns2_p, sa_ns2, sb_ns2 = [], [], []
    ns3_p, sa_ns3, sb_ns3 = [], [], []
    for r in recs:
        p2_hk = C20.parse_cf_policy_rules_v2(r["variants"]["HK"]["text"])
        p2_ir = C20.parse_cf_policy_rules_v2(r["variants"]["HK_irrel"]["text"])
        f2, _, _, dc0_2, _, _ = C20.build_layout_NS_all([x["scope_text"] for x in p2_hk["rules"]], r["text"])
        f3, _, _, dc0_3, _, _ = C20.build_layout_NS_all([x["scope_text"] for x in p2_ir["rules"]], r["text"])
        ns2_p.append(f2); sa_ns2.append([(a + dc0_2, b + dc0_2) for a, b in r["unit_A"]["spans"]]); sb_ns2.append([(a + dc0_2, b + dc0_2) for a, b in r["unit_B"]["spans"]])
        ns3_p.append(f3); sa_ns3.append([(a + dc0_3, b + dc0_3) for a, b in r["unit_A"]["spans"]]); sb_ns3.append([(a + dc0_3, b + dc0_3) for a, b in r["unit_B"]["spans"]])
    NS2_A, NS2_B = pool_ab(ns2_p, sa_ns2, sb_ns2, bs=4)
    NS3_A, NS3_B = pool_ab(ns3_p, sa_ns3, sb_ns3, bs=4)
    NS_A = np.zeros((n_docs, V, D), dtype=np.float32)
    NS_B = np.zeros((n_docs, V, D), dtype=np.float32)
    for vi, vn in enumerate(variants_order):
        if vn == "HK_irrel":
            NS_A[:, vi], NS_B[:, vi] = NS3_A, NS3_B
        else:
            NS_A[:, vi], NS_B[:, vi] = NS2_A, NS2_B

    # 4. Standalone Q + BOTH v2 (clean) and v1 (W19 audit) rule/scope embeddings
    uniq_q = sorted(set(q_txts))
    q_map = {s: i for i, s in enumerate(uniq_q)}
    Q_u, nf_q = encode_texts_multilayer(model, tok, uniq_q, [prim_mid], device, batch_size=32, max_len=512)
    n_fwd += nf_q
    Q_cf = np.stack([Q_u[q_map[s], 0] for s in q_txts], axis=0).reshape(n_docs, V, D)

    def pack_parsed(parser_fn):
        nonlocal n_fwd
        parsed_q = [parser_fn(s) for s in uniq_q]
        urt = sorted(set(x["rule_text"] for p in parsed_q for x in p["rules"]))
        ust = sorted(set(x["scope_text"] for p in parsed_q for x in p["rules"]))
        rmap, smap = {s: i for i, s in enumerate(urt)}, {s: i for i, s in enumerate(ust)}
        Ru, nfr = encode_texts_multilayer(model, tok, urt, [prim_mid], device, batch_size=48, max_len=128)
        Su, nfs = encode_texts_multilayer(model, tok, ust, [prim_mid], device, batch_size=48, max_len=128)
        n_fwd += nfr + nfs
        M_cf = 3
        R_arr = np.zeros((n_docs, V, M_cf, D), dtype=np.float16)
        S_arr = np.zeros((n_docs, V, M_cf, D), dtype=np.float16)
        Act_arr = np.zeros((n_docs, V, M_cf), dtype=np.float32)
        Msk_arr = np.zeros((n_docs, V, M_cf), dtype=bool)
        Gapp_A = np.zeros((n_docs, V, M_cf), dtype=np.float32)
        Gapp_B = np.zeros((n_docs, V, M_cf), dtype=np.float32)
        for di, r in enumerate(recs):
            a_sc = r["unit_A"]["attr"].replace("_", " ").lower()
            b_sc = r["unit_B"]["attr"].replace("_", " ").lower()
            for vi, vn in enumerate(variants_order):
                p = parsed_q[q_map[r["variants"][vn]["text"]]]
                for j, rl in enumerate(p["rules"][:M_cf]):
                    R_arr[di, vi, j] = Ru[rmap[rl["rule_text"]], 0]
                    S_arr[di, vi, j] = Su[smap[rl["scope_text"]], 0]
                    Act_arr[di, vi, j] = float(rl["action"])
                    Msk_arr[di, vi, j] = True
                    scl = rl["scope_text"].lower()
                    if a_sc in scl or scl in a_sc:
                        Gapp_A[di, vi, j] = 1.0
                    if b_sc in scl or scl in b_sc:
                        Gapp_B[di, vi, j] = 1.0
        return R_arr, S_arr, Act_arr, Msk_arr, Gapp_A, Gapp_B

    R_v2, S_v2, Act_v2, Msk_v2, GaA_v2, GaB_v2 = pack_parsed(C20.parse_cf_policy_rules_v2)
    R_v1, S_v1, Act_v1, Msk_v1, _, _ = pack_parsed(C19.parse_quasileak_policy_rules)

    torch.save({
        "backbone": bkey, "dataset": dname, "layer_1idx": prim_mid, "variants": variants_order,
        "doc_ids": [r["source_doc_id"] for r in recs],
        "unit_A_attrs": [r["unit_A"]["attr"] for r in recs],
        "unit_B_attrs": [r["unit_B"]["attr"] for r in recs],
        "N0_A": torch.from_numpy(N0_A.astype(np.float16)),
        "N0_B": torch.from_numpy(N0_B.astype(np.float16)),
        "N1_A": torch.from_numpy(N1_A.astype(np.float16)),
        "N1_B": torch.from_numpy(N1_B.astype(np.float16)),
        "NS_A": torch.from_numpy(NS_A.astype(np.float16)),
        "NS_B": torch.from_numpy(NS_B.astype(np.float16)),
        "Q_cf": torch.from_numpy(Q_cf.astype(np.float16)),
        "R_v2": torch.from_numpy(R_v2), "S_v2": torch.from_numpy(S_v2),
        "Act_v2": torch.from_numpy(Act_v2), "Msk_v2": torch.from_numpy(Msk_v2),
        "Gapp_A_v2": torch.from_numpy(GaA_v2), "Gapp_B_v2": torch.from_numpy(GaB_v2),
        "R_v1": torch.from_numpy(R_v1), "S_v1": torch.from_numpy(S_v1),
        "Act_v1": torch.from_numpy(Act_v1), "Msk_v1": torch.from_numpy(Msk_v1),
    }, cp)
    sec = round(time.time() - t0, 2)
    print(f"  [{bkey}/{dname}] Saved {cp.name} ({cp.stat().st_size / 1e6:.1f} MB, n_fwd={n_fwd}) in {sec}s", flush=True)
    return {"n_docs": n_docs, "n_variants": V, "n_fwd": n_fwd, "sec": sec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    bcfg = manifest["backbones"][args.backbone]
    out_dir = WS / manifest["runs_dir"] / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load canonical docs grouped by dataset
    canon_by_ds: dict[str, list[dict]] = collections.defaultdict(list)
    with (WS / "runs/w18/canonical_docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] in ("quasileak", "privasis"):
                canon_by_ds[r["dataset"]].append(r)

    cf_recs = C18.load_jsonl(WS / manifest["extraction"]["cf_manifest_path"])

    model_dir = WS / bcfg["local_dir"]
    print(f"[W20 Extract] Loading frozen {args.backbone} ({model_dir}) on {args.device}...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(args.device)
    model.eval()

    all_stats: dict[str, Any] = {"backbone": args.backbone, "device": args.device, "datasets": {}}
    for dname in ("quasileak", "privasis"):
        w18_pt = torch.load(WS / f"runs/w18/features/{args.backbone}__{dname}.pt", map_location="cpu", weights_only=False)
        st = extract_ns_all_and_tokens(
            args.backbone, dname, canon_by_ds[dname], w18_pt, model, tok, args.device,
            headroom_layers=bcfg["headroom_layers_1idx"],
            prim_mid=int(bcfg["primary_middle_layer"]),
            max_seq_len=int(bcfg["max_seq_len"]),
            max_unit_toks=int(manifest["extraction"]["max_unit_tokens"]),
            max_scope_toks=int(manifest["extraction"]["max_scope_tokens"]),
            out_dir=out_dir,
        )
        st["cf_panel"] = extract_cf_panel(
            args.backbone, dname, cf_recs, model, tok, args.device,
            prim_mid=int(bcfg["primary_middle_layer"]),
            variants_order=manifest["extraction"]["cf_variants"],
            out_dir=out_dir,
        )
        all_stats["datasets"][dname] = st

    if torch.cuda.is_available():
        all_stats["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3)
    all_stats["total_elapsed_sec"] = round(time.time() - t0, 2)
    C20.write_json(out_dir / f"extraction_stats_{args.backbone}.json", all_stats)
    print(f"[W20 Extract/{args.backbone}] DONE in {all_stats['total_elapsed_sec']}s | peak_mem={all_stats.get('peak_gpu_mem_gb')} GB", flush=True)


if __name__ == "__main__":
    main()
