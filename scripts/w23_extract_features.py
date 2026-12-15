"""Week 23 GPU Feature Extraction (Runs in Parallel: B1 on session 1, B2 on session 2).

Strictly frozen weights, eval(), torch.no_grad(), bfloat16 forward, fp32 pooled/delta stats,
use_cache=False, ZERO generate() calls. Extracts & caches incrementally under runs/w23/features/{backbone}/:
  1. singlepass_quasileak.pt  (L1, L2, N1, L1_reord, L1_irrel; gold cues + gold groups + test auto-cands)
  2. teacher_quasileak.pt     (C0, C1 v1..v3 exact len-matched, C2 all 8 scopes, C3/C4 controls, D7, YesNo_v1)
  3. singlepass_privasis.pt   (L1, L2, N1, L1_reord, L1_irrel; base + smoothed; gold attrs + auto-cands)
  4. teacher_privasis.pt      (C0, C1 v1..v3, C2 all candidate scopes, C3/C4 controls, D7, YesNo_v1)
  5. singlepass_redacbench.pt (L1, N1; deterministic clauses + all active policy scopes)
  6. singlepass_peep.pt       (L1, N1; fit/val/tdev gold spans + tdev auto-cands + parsed scopes)
  7. diagnostics_cf_fresh.pt  (L1 + teacher C0/C1/C2/D7/YesNo on 60 CF2/CF3 cases + 120 fresh docs)
  8. extraction_stats.json    (exact forward/token/truncation/timing/VRAM/alignment audit)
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
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w22_common as C22  # noqa: E402
import w23_common as C23  # noqa: E402

IRRELEVANT_SCOPES = [
    "office building fire exit inspection schedule",
    "quarterly cafeteria menu rotation calendar",
    "parking garage lighting maintenance log",
]


def _safe_tok_layout(tok, builder_fn, doc_text: str, max_len: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Tokenize layout dict {'full', 'scope_spans', 'doc_c0', 'doc_c1'}, right-trimming ONLY doc_text if > max_len."""
    cur = doc_text
    for _ in range(6):
        lo = builder_fn(cur)
        enc = tok(lo["full"], return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
        slen = int(enc["input_ids"].shape[1])
        if slen <= max_len:
            return enc, lo, len(cur) < len(doc_text)
        ratio = max(0.06, (slen - max_len + 64) / max(1, slen))
        nlen = max(256, int(len(cur) * (1.0 - ratio * 1.15)))
        if nlen >= len(cur):
            nlen = max(256, len(cur) - 512)
        cur = cur[:nlen]
    lo = builder_fn(cur)
    enc = tok(lo["full"], return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc, lo, True


def _compute_d7_gpu(u_ctx: torch.Tensor, u_ref: torch.Tensor) -> np.ndarray:
    """On-the-fly GPU FP32 5-dim token displacement profile [mean_dn, max_dn, mean_rel, max_rel, mean_normdiff]."""
    L = min(u_ctx.shape[0], u_ref.shape[0])
    if L == 0:
        return np.zeros(5, dtype=np.float32)
    uc, ur = u_ctx[:L], u_ref[:L]
    dh = uc - ur
    dn = torch.linalg.norm(dh, dim=-1)
    rn = torch.linalg.norm(ur, dim=-1).clamp_min(1e-8)
    rel = dn / rn
    nd = torch.linalg.norm(F.normalize(uc, dim=-1, eps=1e-8) - F.normalize(ur, dim=-1, eps=1e-8), dim=-1)
    return np.array([
        float(dn.mean().item()), float(dn.max().item()),
        float(rel.mean().item()), float(rel.max().item()),
        float(nd.mean().item()),
    ], dtype=np.float32)


class _EarlyLayerStop(Exception):
    pass


@torch.no_grad()
def _forward_layer_hs(model, enc_tensors: dict[str, torch.Tensor], device: str, layer_idx: int) -> torch.Tensor:
    """Bit-for-bit identical to model(**enc, output_hidden_states=True).hidden_states[layer_idx].float(),
    without computing layers > layer_idx, unused hidden-state copies, or lm_head [B, T, V] logits."""
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach())
        raise _EarlyLayerStop()

    handle = model.model.layers[layer_idx - 1].register_forward_hook(_hook)
    try:
        model.model(**{k: v.to(device) for k, v in enc_tensors.items()}, use_cache=False)
    except _EarlyLayerStop:
        pass
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError(f"Early-stop hook did not fire for layer_idx={layer_idx}")
    return captured[0].float()


def _verify_early_stop_exact(model, tok, device: str, layer_idx: int) -> None:
    """Sanity check: verify _forward_layer_hs matches full model output_hidden_states[layer_idx] exactly."""
    enc = tok(["Policy scope verification test sentence."], return_tensors="pt", add_special_tokens=True)
    with torch.no_grad():
        ref = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False).hidden_states[layer_idx].float()
        got = _forward_layer_hs(model, enc, device, layer_idx)
        max_diff = float((ref - got).abs().max().item())
    if max_diff > 1e-5:
        raise RuntimeError(f"Early-stop layer hook mismatch: max_diff={max_diff}")
    print(f"  [Layer-{layer_idx} early-stop hook verified] max_abs_diff={max_diff:.2e}", flush=True)


def _auto_batch_size(char_len: int, vram_gb: float, is_8b: bool) -> int:
    scale = 3 if vram_gb >= 70.0 else (2 if vram_gb >= 35.0 else 1)
    if is_8b:
        base = 10 if char_len < 1600 else (6 if char_len < 3200 else (4 if char_len < 6000 else 1))
    else:
        base = 16 if char_len < 1600 else (10 if char_len < 3200 else (6 if char_len < 6000 else 2))
    return max(1, min(48, base * scale))


@torch.no_grad()
def run_batched_singlepass(
    model,
    tok,
    device: str,
    layer_idx: int,
    max_seq_len: int,
    vram_gb: float,
    is_8b: bool,
    jobs: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Run batched single-pass extraction returning per-job pooled unit embeddings [U, D],
    scope embeddings [M, D], and optional extra_unit_groups (e.g. auto_cands / gold_groups) in fp16!
    Each job: {'key', 'text', 'builder_fn', 'units': [char_spans_list], 'extra_units': {name: [char_spans_list]}}.
    """
    jobs_s = sorted(jobs, key=lambda x: len(x["text"]))
    out_map: dict[str, dict[str, Any]] = {}
    stats = {"n_forwards": 0, "n_docs": len(jobs), "total_tokens": 0, "n_trunc_docs": 0, "n_missing_units": 0}
    D = int(model.config.hidden_size)

    def _extract_one(h_t: torch.Tensor, offs: list[list[int]], valid_t: np.ndarray, lo: dict[str, Any], jb: dict[str, Any]):
        dc0, dc1 = lo["doc_c0"], lo["doc_c1"]
        # Scope embeddings [M, D]
        sc_vecs = []
        for s0, s1 in lo["scope_spans"]:
            t0, t1 = C18.char_range_to_token_bounds(offs, s0, s1)
            tlist = [t for t in range(max(0, t0), min(len(offs), t1)) if valid_t[t]]
            if tlist:
                sc_vecs.append(h_t[tlist].mean(dim=0).cpu().numpy().astype(np.float16))
            else:
                sc_vecs.append(np.zeros(D, dtype=np.float16))
        v_arr = np.stack(sc_vecs, axis=0) if sc_vecs else np.zeros((0, D), dtype=np.float16)

        def _pool_list(u_spans_list: list[list[list[int]]]) -> tuple[np.ndarray, np.ndarray]:
            vecs = np.zeros((len(u_spans_list), D), dtype=np.float16)
            valid = np.zeros((len(u_spans_list),), dtype=bool)
            for ui, cspans in enumerate(u_spans_list):
                tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, cspans) if 0 <= t < len(offs) and valid_t[t]]
                if tlist:
                    vecs[ui] = h_t[tlist].mean(dim=0).cpu().numpy().astype(np.float16)
                    valid[ui] = True
                else:
                    stats["n_missing_units"] += 1
            return vecs, valid

        h_u, v_u = _pool_list(jb["units"])
        extra_out = {}
        for ek, esp in (jb.get("extra_units") or {}).items():
            eh, ev = _pool_list(esp)
            extra_out[ek] = {"H": eh, "valid": ev}

        out_map[jb["key"]] = {
            "H": h_u,
            "valid": v_u,
            "V": v_arr,
            "extra": extra_out,
            "seq_len": int(valid_t.sum()),
        }

    i, N = 0, len(jobs_s)
    t_loop = time.time()
    last_log = t_loop
    while i < N:
        bs = _auto_batch_size(len(jobs_s[i]["text"]), vram_gb, is_8b)
        batch = jobs_s[i : i + bs]
        i += len(batch)

        los = [jb["builder_fn"](jb["text"]) for jb in batch]
        fulls = [lo["full"] for lo in los]
        enc = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=True, return_offsets_mapping=True)
        if int(enc["input_ids"].shape[1]) <= max_seq_len:
            offs_b = enc.pop("offset_mapping").numpy()
            attn_b = enc["attention_mask"].numpy()
            stats["total_tokens"] += int(attn_b.sum())
            out_hs = _forward_layer_hs(model, enc, device, layer_idx).cpu()  # [B, T, D] single sync!
            stats["n_forwards"] += 1
            for bi, jb in enumerate(batch):
                _extract_one(out_hs[bi], offs_b[bi].tolist(), attn_b[bi] == 1, los[bi], jb)
            del out_hs
        else:
            for jb in batch:
                enc1, lo1, tr = _safe_tok_layout(tok, jb["builder_fn"], jb["text"], max_seq_len)
                if tr:
                    stats["n_trunc_docs"] += 1
                offs1 = enc1.pop("offset_mapping")[0].numpy().tolist()
                attn1 = enc1["attention_mask"][0].numpy()
                stats["total_tokens"] += int(attn1.sum())
                hs1 = _forward_layer_hs(model, enc1, device, layer_idx)[0].cpu()
                stats["n_forwards"] += 1
                _extract_one(hs1, offs1, attn1 == 1, lo1, jb)
                del hs1
        now = time.time()
        if N >= 200 and (now - last_log >= 90.0 or i == N):
            rate = i / max(1e-3, now - t_loop)
            print(f"    [sp] {i}/{N} ({100.0*i/N:.0f}%, {rate:.1f} docs/s, ETA {(N-i)/max(1e-3,rate)/60:.1f}m)", flush=True)
            last_log = now

    return out_map, stats


@torch.no_grad()
def run_batched_teacher_pass(
    model,
    tok,
    device: str,
    layer_idx: int,
    max_seq_len: int,
    vram_gb: float,
    is_8b: bool,
    jobs: list[dict[str, Any]],  # {'key', 'text', 'builder_fn', 'units': [char_spans], 'need_tokens': bool}
) -> tuple[dict[str, np.ndarray], dict[str, list[torch.Tensor]], dict[str, int]]:
    """Run batched teacher forward pass returning pooled unit means [U, D] fp16 and optional per-unit token states [L, D] fp16 on CPU."""
    jobs_s = sorted(jobs, key=lambda x: len(x["text"]))
    mean_map: dict[str, np.ndarray] = {}
    tok_map: dict[str, list[torch.Tensor]] = {}
    stats = {"n_forwards": 0, "n_docs": len(jobs), "total_tokens": 0, "n_trunc_docs": 0}
    D = int(model.config.hidden_size)

    def _extract(h_t: torch.Tensor, offs: list[list[int]], valid_t: np.ndarray, dc0: int, dc1: int, jb: dict[str, Any]):
        U = len(jb["units"])
        vecs = np.zeros((U, D), dtype=np.float16)
        tlist_out: list[torch.Tensor] = []
        for ui, cspans in enumerate(jb["units"]):
            tlist = [t for t in C18.char_spans_to_token_indices(offs, dc0, dc1, cspans) if 0 <= t < len(offs) and valid_t[t]]
            if tlist:
                sub = h_t[tlist]
                vecs[ui] = sub.mean(dim=0).cpu().numpy().astype(np.float16)
                if jb.get("need_tokens"):
                    tlist_out.append(sub.to(torch.float16).cpu())
            else:
                if jb.get("need_tokens"):
                    tlist_out.append(torch.zeros((0, D), dtype=torch.float16))
        mean_map[jb["key"]] = vecs
        if jb.get("need_tokens"):
            tok_map[jb["key"]] = tlist_out

    i, N = 0, len(jobs_s)
    t_loop = time.time()
    last_log = t_loop
    while i < N:
        bs = _auto_batch_size(len(jobs_s[i]["text"]), vram_gb, is_8b)
        batch = jobs_s[i : i + bs]
        i += len(batch)
        outs = [jb["builder_fn"](jb["text"]) for jb in batch]
        fulls = [o[0] for o in outs]
        dc0s = [o[-2] for o in outs]
        dc1s = [o[-1] for o in outs]
        enc = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=True, return_offsets_mapping=True)
        if int(enc["input_ids"].shape[1]) <= max_seq_len:
            offs_b = enc.pop("offset_mapping").numpy()
            attn_b = enc["attention_mask"].numpy()
            stats["total_tokens"] += int(attn_b.sum())
            hs = _forward_layer_hs(model, enc, device, layer_idx).cpu()
            stats["n_forwards"] += 1
            for bi, jb in enumerate(batch):
                _extract(hs[bi], offs_b[bi].tolist(), attn_b[bi] == 1, dc0s[bi], dc1s[bi], jb)
            del hs
        else:
            for jb in batch:
                def _wrap(cur_t, fn=jb["builder_fn"]):
                    o = fn(cur_t)
                    return {"full": o[0], "scope_spans": [], "doc_c0": o[-2], "doc_c1": o[-1]}
                enc1, lo1, tr = _safe_tok_layout(tok, _wrap, jb["text"], max_seq_len)
                if tr:
                    stats["n_trunc_docs"] += 1
                offs1 = enc1.pop("offset_mapping")[0].numpy().tolist()
                attn1 = enc1["attention_mask"][0].numpy()
                stats["total_tokens"] += int(attn1.sum())
                hs1 = _forward_layer_hs(model, enc1, device, layer_idx)[0].cpu()
                stats["n_forwards"] += 1
                _extract(hs1, offs1, attn1 == 1, lo1["doc_c0"], lo1["doc_c1"], jb)
                del hs1
        now = time.time()
        if N >= 200 and (now - last_log >= 90.0 or i == N):
            rate = i / max(1e-3, now - t_loop)
            print(f"    [tc] {i}/{N} ({100.0*i/N:.0f}%, {rate:.1f} docs/s, ETA {(N-i)/max(1e-3,rate)/60:.1f}m)", flush=True)
            last_log = now
    return mean_map, tok_map, stats


@torch.no_grad()
def run_batched_yesno(
    model,
    tok,
    device: str,
    max_seq_len: int,
    vram_gb: float,
    is_8b: bool,
    prompts: list[str],
) -> tuple[np.ndarray, dict[str, int]]:
    """Teacher-forced log P(' Yes') - log P(' No') under frozen YesNo prompt (ZERO generate()!)."""
    yes_ids = tok(" Yes", add_special_tokens=False)["input_ids"]
    no_ids = tok(" No", add_special_tokens=False)["input_ids"]
    y_tok = int(yes_ids[0]) if yes_ids else int(tok("Yes", add_special_tokens=False)["input_ids"][0])
    n_tok = int(no_ids[0]) if no_ids else int(tok("No", add_special_tokens=False)["input_ids"][0])

    # Sort by length for tight padding
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    scores = np.zeros(len(prompts), dtype=np.float32)
    stats = {"n_forwards": 0, "n_prompts": len(prompts), "total_tokens": 0}

    i, N = 0, len(order)
    t_loop = time.time()
    last_log = t_loop
    while i < N:
        bs = min(24 if not is_8b else 12, max(1, _auto_batch_size(len(prompts[order[i]]), vram_gb, is_8b)))
        idxs = order[i : i + bs]
        i += len(idxs)
        batch_p = [prompts[k] for k in idxs]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len, add_special_tokens=True)
        attn = enc["attention_mask"]
        stats["total_tokens"] += int(attn.sum().item())
        last_pos = attn.sum(dim=1) - 1  # [B]
        base_out = model.model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)
        stats["n_forwards"] += 1
        h_last = base_out.last_hidden_state  # [B, T, D]
        b_idx = torch.arange(len(idxs), device=h_last.device)
        last_h = h_last[b_idx, last_pos.to(h_last.device), :]  # [B, D]
        last_logits = model.lm_head(last_h).float()  # [B, V]
        lsm = F.log_softmax(last_logits, dim=-1)
        diff = (lsm[:, y_tok] - lsm[:, n_tok]).cpu().numpy()
        for k, val in zip(idxs, diff):
            scores[k] = float(val)
        del base_out, h_last, last_h, last_logits, lsm
        now = time.time()
        if N >= 200 and (now - last_log >= 90.0 or i == N):
            rate = i / max(1e-3, now - t_loop)
            print(f"    [yn] {i}/{N} ({100.0*i/N:.0f}%, {rate:.1f} pr/s, ETA {(N-i)/max(1e-3,rate)/60:.1f}m)", flush=True)
            last_log = now
    return scores, stats


def extract_quasileak(model, tok, device: str, layer_idx: int, max_seq_len: int, vram_gb: float, is_8b: bool, ql_splits: dict, proto: dict, out_dir: Path) -> dict[str, Any]:
    sp_fp = out_dir / "singlepass_quasileak.pt"
    tc_fp = out_dir / "teacher_quasileak.pt"
    st_out: dict[str, Any] = {}

    all_docs = ql_splits["train"] + ql_splits["val"] + ql_splits["test"]
    # Prepare canonical parsed rules & units per doc
    doc_records = []
    for r in all_docs:
        po = C23.parse_policy_for_benchmark("quasileak", r["instruction_original"])
        pr = C23.parse_policy_for_benchmark("quasileak", r["instruction_reassigned"])
        # Canonical sorted action-free scope list (8 attributes) + per-arm actions
        act_o = {x["scope_text"].lower(): int(x["action"]) for x in po["rules"]}
        act_r = {x["scope_text"].lower(): int(x["action"]) for x in pr["rules"]}
        canon_scopes = sorted(set(act_o.keys()) | set(act_r.keys()))
        # Also keep policy-order scope list for orig & reas
        po_scopes = [x["scope_text"] for x in po["rules"]]
        pr_scopes = [x["scope_text"] for x in pr["rules"]]

        u_o = C23.build_units_for_doc("quasileak", r, "orig")
        u_r = C23.build_units_for_doc("quasileak", r, "reas")
        # Group-level spans (union of cue spans per group)
        grp_spans: list[list[list[int]]] = []
        grp_meta: list[dict[str, Any]] = []
        span_by_id = {s["span_id"]: s for s in (r.get("gold_spans") or [])}
        for g in r.get("gold_groups") or []:
            cs = []
            for cid in g.get("cue_ids") or []:
                sp = span_by_id.get(cid)
                if sp and isinstance(sp.get("start"), int):
                    cs.append([sp["start"], sp["end"]])
            if cs:
                grp_spans.append(cs)
                attr = g["attribute"].lower()
                grp_meta.append({
                    "group_id": g["group_id"], "family": attr,
                    "n_cues": len(cs),
                    "y_orig": 1 if attr in set((r["policy_original"] or {}).get("hide") or []) else 0,
                    "y_reas": 1 if attr in set((r["policy_reassigned"] or {}).get("hide") or []) else 0,
                    "is_neutral_orig": attr in set((r["policy_original"] or {}).get("neutral") or []),
                    "is_neutral_reas": attr in set((r["policy_reassigned"] or {}).get("neutral") or []),
                })

        auto_cands = C23.extract_auto_candidates("quasileak", r["text"]) if r["split"] in ("val", "test") else []
        doc_records.append({
            "id": r["id"], "profile_id": r["profile_id"], "split": r["split"], "text": r["text"],
            "canon_scopes": canon_scopes,
            "po_scopes": po_scopes, "pr_scopes": pr_scopes,
            "actions_orig": [act_o.get(sc, 0) for sc in canon_scopes],
            "actions_reas": [act_r.get(sc, 0) for sc in canon_scopes],
            "instruction_original": r["instruction_original"],
            "instruction_reassigned": r["instruction_reassigned"],
            "units_orig": u_o, "units_reas": u_r,
            "grp_spans": grp_spans, "grp_meta": grp_meta,
            "auto_cands": auto_cands,
        })

    if not sp_fp.exists():
        t0 = time.time()
        jobs_l1, jobs_l2, jobs_n1, jobs_reord, jobs_irrel = [], [], [], [], []
        for dr in doc_records:
            u_spans = [u["char_spans"] for u in dr["units_orig"]]
            extra = {"groups": dr["grp_spans"]}
            if dr["auto_cands"]:
                extra["auto_cands"] = [c["char_spans"] for c in dr["auto_cands"]]
            sc_c = dr["canon_scopes"]
            jobs_l1.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, sc=sc_c: C23.build_layout_L1(sc, t), "units": u_spans, "extra_units": extra})
            jobs_l2.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, sc=sc_c: C23.build_layout_L2(sc, t), "units": u_spans, "extra_units": extra})
            jobs_n1.append({"key": f"{dr['id']}__orig", "text": dr["text"], "builder_fn": lambda t, p=dr["instruction_original"]: C23.build_layout_N1(p, t), "units": u_spans, "extra_units": {"groups": dr["grp_spans"]}})
            jobs_n1.append({"key": f"{dr['id']}__reas", "text": dr["text"], "builder_fn": lambda t, p=dr["instruction_reassigned"]: C23.build_layout_N1(p, t), "units": u_spans, "extra_units": {"groups": dr["grp_spans"]}})
            # Reordered scopes + irrelevant rule addition views (train/val/test for E3 & E8!)
            sc_rev = list(reversed(sc_c))
            sc_irr = sc_c + [IRRELEVANT_SCOPES[0]]
            jobs_reord.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, sc=sc_rev: C23.build_layout_L1(sc, t), "units": u_spans, "extra_units": {}})
            jobs_irrel.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, sc=sc_irr: C23.build_layout_L1(sc, t), "units": u_spans, "extra_units": {}})

        print(f"  [QL singlepass] L1({len(jobs_l1)}), L2({len(jobs_l2)}), N1({len(jobs_n1)}), reord({len(jobs_reord)}), irrel({len(jobs_irrel)})...", flush=True)
        m_l1, s_l1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l1)
        m_l2, s_l2 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l2)
        m_n1, s_n1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_n1)
        m_ro, s_ro = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_reord)
        m_ir, s_ir = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_irrel)

        # Strip raw text from stored metadata (keep pseudonymous IDs + offsets/labels only)
        meta_slim = []
        for dr in doc_records:
            meta_slim.append({
                "id": dr["id"], "profile_id": dr["profile_id"], "split": dr["split"],
                "canon_scopes": dr["canon_scopes"],
                "actions_orig": dr["actions_orig"], "actions_reas": dr["actions_reas"],
                "units": [
                    {k: u[k] for k in ("unit_id", "base_unit_id", "group_id", "cue_id", "family", "start", "end", "char_spans", "label", "is_neutral", "evidence_type", "is_verified_conjunctive")}
                    for u in dr["units_orig"]
                ],
                "y_reas": [int(u["label"]) for u in dr["units_reas"]],
                "is_neutral_reas": [bool(u["is_neutral"]) for u in dr["units_reas"]],
                "grp_meta": dr["grp_meta"],
                "auto_cands": [{"cand_id": c["cand_id"], "start": c["start"], "end": c["end"], "char_spans": c["char_spans"], "cand_type": c["cand_type"]} for c in dr["auto_cands"]],
            })

        torch.save({"meta": meta_slim, "L1": m_l1, "L2": m_l2, "N1": m_n1, "L1_reord": m_ro, "L1_irrel": m_ir}, sp_fp)
        st_out["singlepass"] = {"L1": s_l1, "L2": s_l2, "N1": s_n1, "L1_reord": s_ro, "L1_irrel": s_ir, "elapsed_s": round(time.time() - t0, 2)}
        print(f"  [QL singlepass] SAVED {sp_fp.name} in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"  [QL singlepass] cached -> skip", flush=True)

    if not tc_fp.exists():
        t0 = time.time()
        pools = proto["prompt_templates"]["neutral_reference_pools"]
        nb = C22.ExactTokenLengthNeutralBuilder(tok, pools)

        # All QuasiLeak docs use the 8 canonical scopes -> find exact unique prefix token lengths!
        all_scopes = sorted({sc for dr in doc_records for sc in dr["canon_scopes"]})
        sc_plen = {sc: nb.prefix_token_len(sc) for sc in all_scopes}
        uniq_plens = sorted(set(sc_plen.values()))
        neut_str = {}
        exact_hits, tot_n = 0, 0
        for pl in uniq_plens:
            for vk in ("v1", "v2", "v3"):
                ns, _, ex_ok = nb.get_neutral_for_target_prefix_len(vk, pl)
                neut_str[(vk, pl)] = ns
                exact_hits += int(ex_ok); tot_n += 1

        # C0 jobs
        jobs_c0 = [{"key": dr["id"], "text": dr["text"], "builder_fn": C22.build_c0_prompt, "units": [u["char_spans"] for u in dr["units_orig"]], "need_tokens": False} for dr in doc_records]
        m_c0, _, s_c0 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c0)

        # C1 jobs (3 neutral refs x unique prefix lengths; need_tokens=True ONLY for v1 to compute D7!)
        jobs_c1 = []
        for dr in doc_records:
            u_sp = [u["char_spans"] for u in dr["units_orig"]]
            doc_plens = sorted({sc_plen[sc] for sc in dr["canon_scopes"]})
            for pl in doc_plens:
                for vk in ("v1", "v2", "v3"):
                    ns = neut_str[(vk, pl)]
                    jobs_c1.append({
                        "key": f"{dr['id']}__{vk}__{pl}",
                        "text": dr["text"],
                        "builder_fn": lambda t, s=ns: C22.build_c2_prefix_prompt(s, t),
                        "units": u_sp,
                        "need_tokens": (vk == "v1"),
                    })
        print(f"  [QL teacher] C0({len(jobs_c0)}), C1({len(jobs_c1)}, exact_neut={exact_hits}/{tot_n})...", flush=True)
        m_c1, tok_c1, s_c1 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c1)

        # C2 jobs (all 8 candidate scopes per doc) -> compute mean [U, M, D] AND D7 [U, M, 5] on the fly!
        jobs_c2 = []
        for dr in doc_records:
            u_sp = [u["char_spans"] for u in dr["units_orig"]]
            for j, sc in enumerate(dr["canon_scopes"]):
                jobs_c2.append({
                    "key": f"{dr['id']}__{j}",
                    "text": dr["text"],
                    "builder_fn": lambda t, s=sc: C22.build_c2_prefix_prompt(s, t),
                    "units": u_sp,
                    "need_tokens": True,
                })
        print(f"  [QL teacher] C2({len(jobs_c2)})...", flush=True)
        m_c2, tok_c2, s_c2 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c2)

        # C3 (shuffled scope = exact cyclic reuse of C2!) & C4 (causal suffix = 1 pass/doc, invariant to suffix text!)
        jobs_c4 = []
        for dr in doc_records:
            if dr["split"] not in ("val", "test"):
                continue
            u_sp = [u["char_spans"] for u in dr["units_orig"]]
            jobs_c4.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, s=dr["canon_scopes"][0]: C22.build_c4_suffix_prompt(s, t), "units": u_sp, "need_tokens": False})
        print(f"  [QL teacher] C3(reused exact cyclic C2), C4({len(jobs_c4)} docs)...", flush=True)
        s_c3 = {"n_forwards": 0, "n_docs": len(jobs_c4) * 8, "reused_from_C2_exact": True}
        m_c4, _, s_c4 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c4)

        # Assemble compact per-doc teacher arrays + D7 GPU calculation
        D = int(model.config.hidden_size)
        dev_t = torch.device(device)
        c0_out, c1_v1_out, c1_avg_out, c2_out, d7_out, c3_out, c4_out = {}, {}, {}, {}, {}, {}, {}
        for dr in doc_records:
            did = dr["id"]
            U = len(dr["units_orig"])
            M = len(dr["canon_scopes"])
            c0_out[did] = m_c0[did]  # [U, D] fp16
            a_v1 = np.zeros((U, M, D), dtype=np.float16)
            a_avg = np.zeros((U, M, D), dtype=np.float16)
            a_c2 = np.zeros((U, M, D), dtype=np.float16)
            a_d7 = np.zeros((U, M, 5), dtype=np.float32)
            for j, sc in enumerate(dr["canon_scopes"]):
                pl = sc_plen[sc]
                v1 = m_c1[f"{did}__v1__{pl}"].astype(np.float32)
                v2 = m_c1[f"{did}__v2__{pl}"].astype(np.float32)
                v3 = m_c1[f"{did}__v3__{pl}"].astype(np.float32)
                a_v1[:, j, :] = v1.astype(np.float16)
                a_avg[:, j, :] = ((v1 + v2 + v3) / 3.0).astype(np.float16)
                a_c2[:, j, :] = m_c2[f"{did}__{j}"]
                rtoks = tok_c1[f"{did}__v1__{pl}"]
                ctoks = tok_c2[f"{did}__{j}"]
                for ui in range(U):
                    if ctoks[ui].shape[0] > 0 and rtoks[ui].shape[0] > 0:
                        a_d7[ui, j] = _compute_d7_gpu(ctoks[ui].to(dev_t, dtype=torch.float32), rtoks[ui].to(dev_t, dtype=torch.float32))
            c1_v1_out[did] = a_v1
            c1_avg_out[did] = a_avg
            c2_out[did] = a_c2
            d7_out[did] = a_d7
            if dr["split"] in ("val", "test"):
                c3_out[did] = np.stack([m_c2[f"{did}__{(j + 1) % M}"] for j in range(M)], axis=1)
                c4_out[did] = np.repeat(m_c4[did][:, None, :], M, axis=1)
        del tok_c1, tok_c2, m_c1, m_c2, m_c4

        # YesNo_v1 logits (group-level marking -> mapped to each cue in the group)
        yn_tpl = proto["prompt_templates"]["yesno_v1"]
        yn_prompts, yn_index = [], []
        for dr in doc_records:
            did = dr["id"]
            gid_to_spans = collections.defaultdict(list)
            for u in dr["units_orig"]:
                gid_to_spans[u["group_id"]].extend(u["char_spans"])
            for gid, csp in gid_to_spans.items():
                for j, sc in enumerate(dr["canon_scopes"]):
                    yn_prompts.append(C22.build_yesno_prompt(yn_tpl, sc, dr["text"], csp))
                    yn_index.append((did, gid, j))
        print(f"  [QL teacher] YesNo_v1({len(yn_prompts)} prompts)...", flush=True)
        yn_scores, s_yn = run_batched_yesno(model, tok, device, max_seq_len, vram_gb, is_8b, yn_prompts)
        yn_by_dg: dict[tuple[str, str], dict[int, float]] = collections.defaultdict(dict)
        for (did, gid, j), val in zip(yn_index, yn_scores):
            yn_by_dg[(did, gid)][j] = float(val)
        yesno_out = {}
        for dr in doc_records:
            did = dr["id"]
            U, M = len(dr["units_orig"]), len(dr["canon_scopes"])
            arr = np.zeros((U, M), dtype=np.float32)
            for ui, u in enumerate(dr["units_orig"]):
                mp = yn_by_dg.get((did, u["group_id"]), {})
                for j in range(M):
                    arr[ui, j] = mp.get(j, 0.0)
            yesno_out[did] = arr

        torch.save({
            "C0": c0_out, "C1_v1": c1_v1_out, "C1_avg": c1_avg_out, "C2": c2_out,
            "D7": d7_out, "C3": c3_out, "C4": c4_out, "yesno": yesno_out,
            "exact_neutral_matches": f"{exact_hits}/{tot_n}",
        }, tc_fp)
        st_out["teacher"] = {"C0": s_c0, "C1": s_c1, "C2": s_c2, "C3": s_c3, "C4": s_c4, "yesno": s_yn, "elapsed_s": round(time.time() - t0, 2)}
        print(f"  [QL teacher] SAVED {tc_fp.name} in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"  [QL teacher] cached -> skip", flush=True)

    return st_out


def extract_privasis(model, tok, device: str, layer_idx: int, max_seq_len: int, vram_gb: float, is_8b: bool, pz_rows: list[dict], proto: dict, out_dir: Path) -> dict[str, Any]:
    sp_fp = out_dir / "singlepass_privasis.pt"
    tc_fp = out_dir / "teacher_privasis.pt"
    st_out: dict[str, Any] = {}

    doc_records = []
    for r in pz_rows:
        pb = C23.parse_policy_for_benchmark("privasis", r["base_instruction"], is_bulleted=True)
        ps = C23.parse_policy_for_benchmark("privasis", r["smoothed_instruction"], is_bulleted=False)
        units = C23.build_units_for_doc("privasis", r, "base")
        auto_cands = C23.extract_auto_candidates("privasis", r["text"])
        app_b, kn_b, app_s, kn_s = [], [], [], []
        for u in units:
            gb, kb = C23.match_gold_applicability("privasis", u, pb["rules"])
            gs, ks = C23.match_gold_applicability("privasis", u, ps["rules"])
            app_b.append(gb); kn_b.append(kb)
            app_s.append(gs); kn_s.append(ks)
        doc_records.append({
            "id": r["id"], "fold": int(r["fold"]), "split_orig": r.get("split", ""), "text": r["text"],
            "base_instruction": r["base_instruction"], "smoothed_instruction": r["smoothed_instruction"],
            "rules_base": pb["rules"], "rules_smoothed": ps["rules"],
            "scopes_base": [x["scope_text"] for x in pb["rules"]] or ["general attribute"],
            "scopes_smoothed": [x["scope_text"] for x in ps["rules"]] or ["general attribute"],
            "actions_base": [int(x["action"]) for x in pb["rules"]] or [0],
            "actions_smoothed": [int(x["action"]) for x in ps["rules"]] or [0],
            "units": units, "auto_cands": auto_cands,
            "app_base": app_b, "known_base": kn_b, "app_smoothed": app_s, "known_smoothed": kn_s,
        })

    if not sp_fp.exists():
        t0 = time.time()
        jobs_l1, jobs_l2, jobs_n1, jobs_reord, jobs_irrel = [], [], [], [], []
        for dr in doc_records:
            u_sp = [u["char_spans"] for u in dr["units"]]
            ac_sp = [c["char_spans"] for c in dr["auto_cands"]]
            for arm, sc_key, pol_key in [("base", "scopes_base", "base_instruction"), ("smoothed", "scopes_smoothed", "smoothed_instruction")]:
                k = f"{dr['id']}__{arm}"
                sc = dr[sc_key]
                jobs_l1.append({"key": k, "text": dr["text"], "builder_fn": lambda t, s=sc: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {"auto_cands": ac_sp}})
                jobs_l2.append({"key": k, "text": dr["text"], "builder_fn": lambda t, s=sc: C23.build_layout_L2(s, t), "units": u_sp, "extra_units": {"auto_cands": ac_sp}})
                jobs_n1.append({"key": k, "text": dr["text"], "builder_fn": lambda t, p=dr[pol_key]: C23.build_layout_N1(p, t), "units": u_sp, "extra_units": {}})
            # Reordered & irrelevant rule on base
            sc_b = dr["scopes_base"]
            jobs_reord.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, s=list(reversed(sc_b)): C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {}})
            jobs_irrel.append({"key": dr["id"], "text": dr["text"], "builder_fn": lambda t, s=sc_b + [IRRELEVANT_SCOPES[1]]: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {}})

        print(f"  [PZ singlepass] L1({len(jobs_l1)}), L2({len(jobs_l2)}), N1({len(jobs_n1)}), reord/irrel({len(jobs_reord)})...", flush=True)
        m_l1, s_l1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l1)
        m_l2, s_l2 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l2)
        m_n1, s_n1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_n1)
        m_ro, s_ro = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_reord)
        m_ir, s_ir = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_irrel)

        meta_slim = []
        for dr in doc_records:
            meta_slim.append({
                "id": dr["id"], "fold": dr["fold"], "split_orig": dr["split_orig"],
                "scopes_base": dr["scopes_base"], "scopes_smoothed": dr["scopes_smoothed"],
                "actions_base": dr["actions_base"], "actions_smoothed": dr["actions_smoothed"],
                "app_base": dr["app_base"], "known_base": dr["known_base"],
                "app_smoothed": dr["app_smoothed"], "known_smoothed": dr["known_smoothed"],
                "units": [
                    {k: u[k] for k in ("unit_id", "base_unit_id", "family", "privasis_kind", "start", "end", "char_spans", "label", "evidence_type")}
                    for u in dr["units"]
                ],
                "auto_cands": [{"cand_id": c["cand_id"], "start": c["start"], "end": c["end"], "char_spans": c["char_spans"], "cand_type": c["cand_type"]} for c in dr["auto_cands"]],
            })
        torch.save({"meta": meta_slim, "L1": m_l1, "L2": m_l2, "N1": m_n1, "L1_reord": m_ro, "L1_irrel": m_ir}, sp_fp)
        st_out["singlepass"] = {"L1": s_l1, "L2": s_l2, "N1": s_n1, "L1_reord": s_ro, "L1_irrel": s_ir, "elapsed_s": round(time.time() - t0, 2)}
        print(f"  [PZ singlepass] SAVED {sp_fp.name} in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"  [PZ singlepass] cached -> skip", flush=True)

    if not tc_fp.exists():
        t0 = time.time()
        pools = proto["prompt_templates"]["neutral_reference_pools"]
        nb = C22.ExactTokenLengthNeutralBuilder(tok, pools)
        jobs_c0 = [{"key": dr["id"], "text": dr["text"], "builder_fn": C22.build_c0_prompt, "units": [u["char_spans"] for u in dr["units"]], "need_tokens": False} for dr in doc_records]
        m_c0, _, s_c0 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c0)

        # Unique (doc, scope_text) across base + smoothed
        doc_scope_plen: dict[tuple[str, str], int] = {}
        jobs_c1, jobs_c2, jobs_c3, jobs_c4 = [], [], [], []
        seen_c1 = set()
        exact_hits, tot_n = 0, 0
        for dr in doc_records:
            did = dr["id"]
            u_sp = [u["char_spans"] for u in dr["units"]]
            for arm, sc_key in [("base", "scopes_base"), ("smoothed", "scopes_smoothed")]:
                scs = dr[sc_key]
                M = len(scs)
                for j, sc in enumerate(scs):
                    pl = nb.prefix_token_len(sc)
                    doc_scope_plen[(f"{did}__{arm}", str(j))] = pl
                    for vk in ("v1", "v2", "v3"):
                        ck = (did, vk, pl)
                        if ck not in seen_c1:
                            seen_c1.add(ck)
                            ns, _, ex_ok = nb.get_neutral_for_target_prefix_len(vk, pl)
                            exact_hits += int(ex_ok); tot_n += 1
                            jobs_c1.append({"key": f"{did}__{vk}__{pl}", "text": dr["text"], "builder_fn": lambda t, s=ns: C22.build_c2_prefix_prompt(s, t), "units": u_sp, "need_tokens": (vk == "v1")})
                    jobs_c2.append({"key": f"{did}__{arm}__{j}", "text": dr["text"], "builder_fn": lambda t, s=sc: C22.build_c2_prefix_prompt(s, t), "units": u_sp, "need_tokens": True})
                    if arm == "base":
                        if M <= 1:
                            jobs_c3.append({"key": f"{did}__base__{j}", "text": dr["text"], "builder_fn": lambda t, s=IRRELEVANT_SCOPES[0]: C22.build_c2_prefix_prompt(s, t), "units": u_sp, "need_tokens": False})
                        if j == 0:
                            jobs_c4.append({"key": f"{did}__base", "text": dr["text"], "builder_fn": lambda t, s=sc: C22.build_c4_suffix_prompt(s, t), "units": u_sp, "need_tokens": False})

        print(f"  [PZ teacher] C0({len(jobs_c0)}), C1({len(jobs_c1)}, exact={exact_hits}/{tot_n}), C2({len(jobs_c2)}), C3_extra({len(jobs_c3)}), C4({len(jobs_c4)})...", flush=True)
        m_c1, tok_c1, s_c1 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c1)
        m_c2, tok_c2, s_c2 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c2)
        m_c3, _, s_c3 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c3) if jobs_c3 else ({}, {}, {"n_forwards": 0, "reused_from_C2_exact": True})
        m_c4, _, s_c4 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c4)

        D = int(model.config.hidden_size)
        dev_t = torch.device(device)
        c0_out, c1_v1_out, c1_avg_out, c2_out, d7_out, c3_out, c4_out = {}, {}, {}, {}, {}, {}, {}
        for dr in doc_records:
            did = dr["id"]
            U = len(dr["units"])
            c0_out[did] = m_c0[did]
            for arm, sc_key in [("base", "scopes_base"), ("smoothed", "scopes_smoothed")]:
                ak = f"{did}__{arm}"
                M = len(dr[sc_key])
                a_v1 = np.zeros((U, M, D), dtype=np.float16)
                a_avg = np.zeros((U, M, D), dtype=np.float16)
                a_c2 = np.zeros((U, M, D), dtype=np.float16)
                a_d7 = np.zeros((U, M, 5), dtype=np.float32)
                for j in range(M):
                    pl = doc_scope_plen[(ak, str(j))]
                    v1 = m_c1[f"{did}__v1__{pl}"].astype(np.float32)
                    v2 = m_c1[f"{did}__v2__{pl}"].astype(np.float32)
                    v3 = m_c1[f"{did}__v3__{pl}"].astype(np.float32)
                    a_v1[:, j, :] = v1.astype(np.float16)
                    a_avg[:, j, :] = ((v1 + v2 + v3) / 3.0).astype(np.float16)
                    a_c2[:, j, :] = m_c2[f"{ak}__{j}"]
                    rtoks = tok_c1[f"{did}__v1__{pl}"]
                    ctoks = tok_c2[f"{ak}__{j}"]
                    for ui in range(U):
                        if ctoks[ui].shape[0] > 0 and rtoks[ui].shape[0] > 0:
                            a_d7[ui, j] = _compute_d7_gpu(ctoks[ui].to(dev_t, dtype=torch.float32), rtoks[ui].to(dev_t, dtype=torch.float32))
                c1_v1_out[ak] = a_v1
                c1_avg_out[ak] = a_avg
                c2_out[ak] = a_c2
                d7_out[ak] = a_d7
                if arm == "base":
                    if M > 1:
                        c3_out[ak] = np.stack([m_c2[f"{ak}__{(j + 1) % M}"] for j in range(M)], axis=1)
                    else:
                        c3_out[ak] = np.stack([m_c3[f"{ak}__{j}"] for j in range(M)], axis=1)
                    c4_out[ak] = np.repeat(m_c4[ak][:, None, :], M, axis=1)
        del tok_c1, tok_c2, m_c1, m_c2, m_c3, m_c4

        # YesNo_v1 logits on base + smoothed
        yn_tpl = proto["prompt_templates"]["yesno_v1"]
        yn_prompts, yn_idx = [], []
        for dr in doc_records:
            for arm, sc_key in [("base", "scopes_base"), ("smoothed", "scopes_smoothed")]:
                ak = f"{dr['id']}__{arm}"
                for ui, u in enumerate(dr["units"]):
                    for j, sc in enumerate(dr[sc_key]):
                        yn_prompts.append(C22.build_yesno_prompt(yn_tpl, sc, dr["text"], u["char_spans"]))
                        yn_idx.append((ak, ui, j))
        print(f"  [PZ teacher] YesNo_v1({len(yn_prompts)} prompts)...", flush=True)
        yn_sc, s_yn = run_batched_yesno(model, tok, device, max_seq_len, vram_gb, is_8b, yn_prompts)
        yesno_out = {}
        for dr in doc_records:
            for arm, sc_key in [("base", "scopes_base"), ("smoothed", "scopes_smoothed")]:
                yesno_out[f"{dr['id']}__{arm}"] = np.zeros((len(dr["units"]), len(dr[sc_key])), dtype=np.float32)
        for (ak, ui, j), val in zip(yn_idx, yn_sc):
            yesno_out[ak][ui, j] = float(val)

        torch.save({
            "C0": c0_out, "C1_v1": c1_v1_out, "C1_avg": c1_avg_out, "C2": c2_out,
            "D7": d7_out, "C3": c3_out, "C4": c4_out, "yesno": yesno_out,
            "exact_neutral_matches": f"{exact_hits}/{tot_n}",
        }, tc_fp)
        st_out["teacher"] = {"C0": s_c0, "C1": s_c1, "C2": s_c2, "C3": s_c3, "C4": s_c4, "yesno": s_yn, "elapsed_s": round(time.time() - t0, 2)}
        print(f"  [PZ teacher] SAVED {tc_fp.name} in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"  [PZ teacher] cached -> skip", flush=True)

    return st_out


def extract_redacbench(model, tok, device: str, layer_idx: int, max_seq_len: int, vram_gb: float, is_8b: bool, rb_rows: list[dict], out_dir: Path) -> dict[str, Any]:
    fp = out_dir / "singlepass_redacbench.pt"
    if fp.exists():
        print("  [RB singlepass] cached -> skip", flush=True)
        return {}
    t0 = time.time()
    jobs_l1, jobs_n1, meta_slim = [], [], []
    for r in rb_rows:
        pr = C23.parse_policy_for_benchmark("redacbench", r["instruction"])
        scs = [x["scope_text"] for x in pr["rules"]] or ["sensitive information"]
        acts = [int(x["action"]) for x in pr["rules"]] or [1]
        units = C23.build_units_for_doc("redacbench", r)
        app_m, kn_m = [], []
        for u in units:
            g, k = C23.match_gold_applicability("redacbench", u, pr["rules"])
            app_m.append(g); kn_m.append(k)
        u_sp = [u["char_spans"] for u in units]
        jobs_l1.append({"key": r["id"], "text": r["text"], "builder_fn": lambda t, s=scs: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {}})
        jobs_n1.append({"key": r["id"], "text": r["text"], "builder_fn": lambda t, p=r["instruction"]: C23.build_layout_N1(p, t), "units": u_sp, "extra_units": {}})
        meta_slim.append({
            "id": r["id"], "fold": int(r["fold"]), "domain": r.get("domain", ""),
            "scopes": scs, "actions": acts, "app": app_m, "known": kn_m,
            "units": [{k: u[k] for k in ("unit_id", "start", "end", "char_spans", "label", "violated_policy_ids")} for u in units],
        })
    print(f"  [RB singlepass] L1({len(jobs_l1)}), N1({len(jobs_n1)})...", flush=True)
    m_l1, s_l1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l1)
    m_n1, s_n1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_n1)
    torch.save({"meta": meta_slim, "L1": m_l1, "N1": m_n1}, fp)
    print(f"  [RB singlepass] SAVED {fp.name} in {time.time()-t0:.1f}s", flush=True)
    return {"L1": s_l1, "N1": s_n1, "elapsed_s": round(time.time() - t0, 2)}


def extract_peep(model, tok, device: str, layer_idx: int, max_seq_len: int, vram_gb: float, is_8b: bool, peep_splits: dict, out_dir: Path) -> dict[str, Any]:
    fp = out_dir / "singlepass_peep.pt"
    if fp.exists():
        print("  [PEEP singlepass] cached -> skip", flush=True)
        return {}
    t0 = time.time()
    all_docs = peep_splits["train"] + peep_splits["val"] + peep_splits["test"]
    jobs_l1, jobs_n1, meta_slim = [], [], []
    for r in all_docs:
        pp = C23.parse_policy_for_benchmark("peep", r["instruction"])
        scs = [x["scope_text"] for x in pp["rules"]] or ["personal information"]
        acts = [int(x["action"]) for x in pp["rules"]] or [1]
        units = C23.build_units_for_doc("peep", r)
        app_m, kn_m = [], []
        for u in units:
            g, k = C23.match_gold_applicability("peep", u, pp["rules"])
            app_m.append(g); kn_m.append(k)
        ac = C23.extract_auto_candidates("peep", r["text"]) if r["split"] in ("val", "test") else []
        u_sp = [u["char_spans"] for u in units]
        extra = {"auto_cands": [c["char_spans"] for c in ac]} if ac else {}
        jobs_l1.append({"key": r["id"], "text": r["text"], "builder_fn": lambda t, s=scs: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": extra})
        jobs_n1.append({"key": r["id"], "text": r["text"], "builder_fn": lambda t, p=r["instruction"]: C23.build_layout_N1(p, t), "units": u_sp, "extra_units": extra})
        meta_slim.append({
            "id": r["id"], "split": r["split"], "parse_status": pp["parse_status"],
            "scopes": scs, "actions": acts, "app": app_m, "known": kn_m,
            "units": [{k: u[k] for k in ("unit_id", "family", "subject", "span_type", "start", "end", "char_spans", "label")} for u in units],
            "auto_cands": [{"cand_id": c["cand_id"], "start": c["start"], "end": c["end"], "char_spans": c["char_spans"], "cand_type": c["cand_type"]} for c in ac],
        })
    print(f"  [PEEP singlepass] L1({len(jobs_l1)}), N1({len(jobs_n1)})...", flush=True)
    m_l1, s_l1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l1)
    m_n1, s_n1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_n1)
    torch.save({"meta": meta_slim, "L1": m_l1, "N1": m_n1}, fp)
    print(f"  [PEEP singlepass] SAVED {fp.name} in {time.time()-t0:.1f}s", flush=True)
    return {"L1": s_l1, "N1": s_n1, "elapsed_s": round(time.time() - t0, 2)}


def extract_diagnostics_cf_fresh(model, tok, device: str, layer_idx: int, max_seq_len: int, vram_gb: float, is_8b: bool, proto: dict, out_dir: Path) -> dict[str, Any]:
    fp = out_dir / "diagnostics_cf_fresh.pt"
    if fp.exists():
        print("  [CF60+Fresh120] cached -> skip", flush=True)
        return {}
    t0 = time.time()
    cf_hn = C22.build_e4_hard_negative_panel(60, seed=22)
    fresh = C22.build_e5_fresh_synthetic_panel(30, seed=22)
    pools = proto["prompt_templates"]["neutral_reference_pools"]
    nb = C22.ExactTokenLengthNeutralBuilder(tok, pools)
    yn_tpl = proto["prompt_templates"]["yesno_v1"]

    # 1. Single-pass L1 for CF60 & Fresh120
    jobs_l1 = []
    for c in cf_hn:
        scs = [s["scope_text"] for s in c["scopes"]]
        u_sp = [c["unit_A"]["char_spans"], c["unit_B"]["char_spans"]]
        jobs_l1.append({"key": c["case_id"], "text": c["text"], "builder_fn": lambda t, s=scs: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {}})
    for d in fresh:
        scs = [r["scope_text"] for r in d["candidate_rules"]]
        u_sp = [u["char_spans"] for u in d["units"]]
        jobs_l1.append({"key": d["doc_id"], "text": d["text"], "builder_fn": lambda t, s=scs: C23.build_layout_L1(s, t), "units": u_sp, "extra_units": {}})
    m_l1, s_l1 = run_batched_singlepass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_l1)

    # 2. Teacher C0, C1(v1..v3), C2, YesNo for CF60 & Fresh120
    jobs_c0, jobs_c1, jobs_c2 = [], [], []
    yn_prompts, yn_idx = [], []
    plen_map = {}
    seen_c1 = set()

    def _add_doc_teacher(did: str, text: str, scs: list[str], u_sp: list[list[list[int]]]):
        jobs_c0.append({"key": did, "text": text, "builder_fn": C22.build_c0_prompt, "units": u_sp, "need_tokens": False})
        for j, sc in enumerate(scs):
            pl = nb.prefix_token_len(sc)
            plen_map[(did, j)] = pl
            for vk in ("v1", "v2", "v3"):
                ck = (did, vk, pl)
                if ck not in seen_c1:
                    seen_c1.add(ck)
                    ns, _, _ = nb.get_neutral_for_target_prefix_len(vk, pl)
                    jobs_c1.append({"key": f"{did}__{vk}__{pl}", "text": text, "builder_fn": lambda t, s=ns: C22.build_c2_prefix_prompt(s, t), "units": u_sp, "need_tokens": False})
            jobs_c2.append({"key": f"{did}__{j}", "text": text, "builder_fn": lambda t, s=sc: C22.build_c2_prefix_prompt(s, t), "units": u_sp, "need_tokens": False})
            for ui, csp in enumerate(u_sp):
                yn_prompts.append(C22.build_yesno_prompt(yn_tpl, sc, text, csp))
                yn_idx.append((did, ui, j))

    for c in cf_hn:
        _add_doc_teacher(c["case_id"], c["text"], [s["scope_text"] for s in c["scopes"]], [c["unit_A"]["char_spans"], c["unit_B"]["char_spans"]])
    for d in fresh:
        _add_doc_teacher(d["doc_id"], d["text"], [r["scope_text"] for r in d["candidate_rules"]], [u["char_spans"] for u in d["units"]])

    m_c0, _, s_c0 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c0)
    m_c1, _, s_c1 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c1)
    m_c2, _, s_c2 = run_batched_teacher_pass(model, tok, device, layer_idx, max_seq_len, vram_gb, is_8b, jobs_c2)
    yn_sc, s_yn = run_batched_yesno(model, tok, device, max_seq_len, vram_gb, is_8b, yn_prompts)

    D = int(model.config.hidden_size)
    t_pack = {}
    for did, n_u, n_m in [(c["case_id"], 2, len(c["scopes"])) for c in cf_hn] + [(d["doc_id"], len(d["units"]), len(d["candidate_rules"])) for d in fresh]:
        a_v1 = np.zeros((n_u, n_m, D), dtype=np.float16)
        a_avg = np.zeros((n_u, n_m, D), dtype=np.float16)
        a_c2 = np.zeros((n_u, n_m, D), dtype=np.float16)
        for j in range(n_m):
            pl = plen_map[(did, j)]
            v1 = m_c1[f"{did}__v1__{pl}"].astype(np.float32)
            v2 = m_c1[f"{did}__v2__{pl}"].astype(np.float32)
            v3 = m_c1[f"{did}__v3__{pl}"].astype(np.float32)
            a_v1[:, j, :] = v1.astype(np.float16)
            a_avg[:, j, :] = ((v1 + v2 + v3) / 3.0).astype(np.float16)
            a_c2[:, j, :] = m_c2[f"{did}__{j}"]
        t_pack[did] = {"C0": m_c0[did], "C1_v1": a_v1, "C1_avg": a_avg, "C2": a_c2, "yesno": np.zeros((n_u, n_m), dtype=np.float32)}
    for (did, ui, j), val in zip(yn_idx, yn_sc):
        t_pack[did]["yesno"][ui, j] = float(val)

    torch.save({"cf_hn_meta": cf_hn, "fresh_meta": fresh, "L1": m_l1, "teacher": t_pack}, fp)
    print(f"  [CF60+Fresh120] SAVED {fp.name} in {time.time()-t0:.1f}s", flush=True)
    return {"L1": s_l1, "C0": s_c0, "C1": s_c1, "C2": s_c2, "yesno": s_yn, "elapsed_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w23_protocol.yaml")
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--local-model-dir", default=None)
    args = ap.parse_args()

    t_all = time.time()
    proto = yaml.safe_load((ROOT / args.protocol).read_text(encoding="utf-8"))
    bcfg = proto["backbones"][args.backbone]
    layer_idx = int(bcfg["primary_layer"])
    max_seq_len = int(bcfg["max_seq_len"])
    is_8b = (args.backbone == "B2")

    out_dir = ROOT / proto["runs_dir"] / "features" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"=== W23 Feature Extraction: {args.backbone} ({bcfg['repo_id']}@{bcfg['revision_short']}) on {gpu_name} ({vram_gb:.1f} GB) ===", flush=True)

    src_id = args.local_model_dir if args.local_model_dir else bcfg["repo_id"]
    src_kw = {"local_files_only": True} if args.local_model_dir else {"revision": bcfg["revision"]}
    tok = AutoTokenizer.from_pretrained(src_id, use_fast=True, **src_kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        src_id,
        dtype=torch.bfloat16, device_map=args.device, **src_kw,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _verify_early_stop_exact(model, tok, args.device, layer_idx)

    split_man = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql = C23.load_quasileak_records(ROOT, split_man)
    pz = C23.load_privasis_records(ROOT, split_man)
    rb = C23.load_redacbench_records(ROOT, split_man)
    peep = C23.load_peep_records(ROOT, split_man)

    stats = {
        "backbone": args.backbone, "repo_id": bcfg["repo_id"], "revision": bcfg["revision"],
        "primary_layer": layer_idx, "gpu_name": gpu_name, "vram_gb": round(vram_gb, 2),
        "n_generate_calls": 0,
    }
    stats["quasileak"] = extract_quasileak(model, tok, args.device, layer_idx, max_seq_len, vram_gb, is_8b, ql, proto, out_dir)
    stats["privasis"] = extract_privasis(model, tok, args.device, layer_idx, max_seq_len, vram_gb, is_8b, pz, proto, out_dir)
    stats["redacbench"] = extract_redacbench(model, tok, args.device, layer_idx, max_seq_len, vram_gb, is_8b, rb, out_dir)
    stats["peep"] = extract_peep(model, tok, args.device, layer_idx, max_seq_len, vram_gb, is_8b, peep, out_dir)
    stats["cf_fresh"] = extract_diagnostics_cf_fresh(model, tok, args.device, layer_idx, max_seq_len, vram_gb, is_8b, proto, out_dir)
    stats["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    stats["total_elapsed_s"] = round(time.time() - t_all, 2)

    C23.write_json(out_dir / "extraction_stats.json", stats)
    print(f"W23_EXTRACT_DONE_{args.backbone} in {stats['total_elapsed_s']}s (peak_vram={stats['peak_gpu_mem_gb']}GB)", flush=True)


if __name__ == "__main__":
    main()
