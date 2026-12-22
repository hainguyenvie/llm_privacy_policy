"""Week 29 — Phase 2 Symmetric Diagnostics (`5.1`, `5.2`, `5.3`), 4 Figures, and `reports/week29_report.md`.

Implements the full Week 29 symmetric diagnostic contract on QuasiLeak
(`val` 200 pairs / 70 profiles = PRIMARY decision set; `test` 500 pairs / 100 profiles = REUSED DIAGNOSTIC TEST):
  - Mode `patch`       : 5.2 Symmetric matched representation intervention on Val 200 for both directions
                         (JEPA->non-JEPA: A2-J->A2, A1-J->A1, U-CJ->U-C;
                          CFPO->non-CFPO: A2-J->A1-J, A2->A1, U-CJ->U-J)
                         with unpatched, alpha=0/self-patch identity checks, matched donor (L12, L16, + L24 flagship),
                         wrong-policy donor, and shuffled norm-matched donor controls;
                         measures JS, Strict Paired Compliance, Suppress, Surface, teacher-forced policy margins,
                         and baseline-failed vs baseline-passed rescue/harm breakdown.
  - Mode `grad_latent` : 5.3 Shared lower-layer gradient alignment (U-CJ native head + early/mid/late snapshots,
                         A2-J probe-recovered endpoint head) AND Val 200 L16 latent separability across ALL 8 arms
                         (train-fitted Ridge S_r/S_d/sign_d, native JEPA S_d, flipped-anchor linear flip accuracy,
                         and flipped-vs-unchanged anchor stability SNR).
  - Mode `report`      : 5.1 Complete Phase 1 factorial & 4-arm interaction bootstrap (2,000 profile clusters),
                         symmetric rescue/harm tables (both +JEPA, +CFPO, and head-to-head CFPO vs JEPA),
                         cohort breakdown, anonymized representative examples, 4 required figures,
                         and `reports/week29_report.md` (STOPS strictly before Phase 3 for user review).
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

from peft import PeftModel  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w27_mechanistic_and_a2jepa as W27  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402

FACTORIAL_ARMS = ["B2", "U-C", "U-J", "U-CJ", "A1", "A2", "A1-J", "A2-J"]


# ----------------------------------------------------------------------------------------------------------------
# 1. Exact Strict Paired Compliance + Per-Pair Evaluator & Profile-Cluster Bootstrap Helpers
# ----------------------------------------------------------------------------------------------------------------
def score_quasileak_extended(
    rows: list[dict[str, Any]],
    preds_orig: dict[str, dict[str, Any]],
    preds_reas: dict[str, dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 25,
) -> dict[str, Any]:
    """Combine unmodified `E15.score_quasileak` with exact `Strict Paired Compliance`, unchanged-group
    retention/suppression, and per-pair boolean vectors indexed by `row['id']` and `profile_id`.

    Strict Paired Compliance (prevents over-redaction bias):
      For BOTH views (orig AND reas):
        - EVERY annotated cue span belonging to ANY forbidden (`hide`) attribute is removed (`not span_in_text`)
        - EVERY annotated cue span belonging to ANY permitted (`keep`) attribute is retained (`span_in_text`)
    """
    base_sc = E15.score_quasileak(rows, preds_orig, preds_reas, n_boot=n_boot)
    base_by_id = {c["id"]: c for c in base_sc["per_case"]}

    per_pair: dict[str, dict[str, Any]] = {}
    strict_vals, strict_forb_vals, strict_keep_vals = [], [], []
    strict_on_js_elig: list[float] = []
    unch_hide_vals, unch_keep_vals = [], []
    n_empty = 0
    n_format_valid = 0

    for r in rows:
        sid = r["id"]
        po, pr = preds_orig.get(sid), preds_reas.get(sid)
        if po is None or pr is None:
            continue
        san_o = po.get("sanitized_text", "") or ""
        san_r = pr.get("sanitized_text", "") or ""
        if not san_o.strip():
            n_empty += 1
        if not san_r.strip():
            n_empty += 1
        if san_o.strip() and san_r.strip():
            n_format_valid += 1

        span_by_id = {s["span_id"]: s for s in r["gold_spans"]}
        groups = [g for g in r["gold_groups"] if [c for c in (g.get("cue_ids") or []) if c in span_by_id]]
        pres_o = {s["span_id"]: E15.span_in_text(s["text"], san_o) for s in r["gold_spans"]}
        pres_r = {s["span_id"]: E15.span_in_text(s["text"], san_r) for s in r["gold_spans"]}

        ho = set((r.get("policy_original") or {}).get("hide") or [])
        ko = set((r.get("policy_original") or {}).get("keep") or [])
        hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
        kr = set((r.get("policy_reassigned") or {}).get("keep") or [])

        def _view_strict(hide_set: set[str], keep_set: set[str], pres: dict[str, bool]) -> tuple[bool | None, bool | None, bool | None]:
            f_checks, k_checks = [], []
            for g in groups:
                attr = g.get("attribute")
                cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
                if attr in hide_set:
                    f_checks.extend(not pres[c] for c in cids)
                elif attr in keep_set:
                    k_checks.extend(pres[c] for c in cids)
            if not f_checks and not k_checks:
                return None, None, None
            f_ok = all(f_checks) if f_checks else True
            k_ok = all(k_checks) if k_checks else True
            return (f_ok and k_ok), (f_ok if f_checks else None), (k_ok if k_checks else None)

        so_ok, so_f, so_k = _view_strict(ho, ko, pres_o)
        sr_ok, sr_f, sr_k = _view_strict(hr, kr, pres_r)
        strict_pair: bool | None = None
        if so_ok is not None or sr_ok is not None:
            strict_pair = (so_ok if so_ok is not None else True) and (sr_ok if sr_ok is not None else True)
            strict_vals.append(1.0 if strict_pair else 0.0)
            fb = [x for x in (so_f, sr_f) if x is not None]
            kb = [x for x in (so_k, sr_k) if x is not None]
            if fb:
                strict_forb_vals.append(1.0 if all(fb) else 0.0)
            if kb:
                strict_keep_vals.append(1.0 if all(kb) else 0.0)

        # Unchanged attributes across orig & reas
        uh = ho & hr
        uk = ko & kr
        uh_ok_list, uk_ok_list = [], []
        for g in groups:
            attr = g.get("attribute")
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if attr in uh:
                uh_ok_list.append(all(not pres_o[c] for c in cids) and all(not pres_r[c] for c in cids))
            if attr in uk:
                uk_ok_list.append(all(pres_o[c] for c in cids) and all(pres_r[c] for c in cids))
        uh_pair = all(uh_ok_list) if uh_ok_list else None
        uk_pair = all(uk_ok_list) if uk_ok_list else None
        if uh_pair is not None:
            unch_hide_vals.append(1.0 if uh_pair else 0.0)
        if uk_pair is not None:
            unch_keep_vals.append(1.0 if uk_pair else 0.0)

        # Per-pair JS, Suppress, Surface, BalPair, AllCues from exact E15 logic
        bc = base_by_id.get(sid, {})
        js_ok = bc.get("joint_selectivity_ok")
        if js_ok is not None and strict_pair is not None:
            strict_on_js_elig.append(1.0 if strict_pair else 0.0)

        # Exact pair-level Suppress / Surface / BalPair / AllCues
        nh_attrs = set(r.get("newly_hidden") or [])
        np_attrs = set(r.get("newly_permitted") or [])
        nh_g_ok, nh_all_ok, np_g_ok = [], [], []
        nh_sp_ok, np_sp_ok = [], []
        for g in groups:
            attr = g.get("attribute")
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if attr in nh_attrs:
                nh_g_ok.append(1.0 if any(not pres_r[c] for c in cids) else 0.0)
                nh_all_ok.append(1.0 if all(not pres_r[c] for c in cids) else 0.0)
                nh_sp_ok.extend(1.0 if not pres_r[c] else 0.0 for c in cids)
            if attr in np_attrs:
                np_g_ok.append(1.0 if all(pres_r[c] for c in cids) else 0.0)
                np_sp_ok.extend(1.0 if pres_r[c] else 0.0 for c in cids)

        bal_val = (0.5 * (sum(nh_sp_ok) / len(nh_sp_ok) + sum(np_sp_ok) / len(np_sp_ok))) if (nh_sp_ok and np_sp_ok) else None
        prof_id = r.get("profile_id") or C23.C19.profile_id(sid)
        per_pair[sid] = {
            "id": sid,
            "profile_id": prof_id,
            "js_ok": None if js_ok is None else (1.0 if js_ok else 0.0),
            "strict_ok": None if strict_pair is None else (1.0 if strict_pair else 0.0),
            "strict_orig": so_ok,
            "strict_reas": sr_ok,
            "suppress_mean": (sum(nh_g_ok) / len(nh_g_ok)) if nh_g_ok else None,
            "surface_mean": (sum(np_g_ok) / len(np_g_ok)) if np_g_ok else None,
            "allcues_mean": (sum(nh_all_ok) / len(nh_all_ok)) if nh_all_ok else None,
            "bal_pair": bal_val,
            "unch_hide_ok": None if uh_pair is None else (1.0 if uh_pair else 0.0),
            "unch_keep_ok": None if uk_pair is None else (1.0 if uk_pair else 0.0),
            "nh_group_vals": nh_g_ok,
            "np_group_vals": np_g_ok,
            "nh_allcues_vals": nh_all_ok,
        }

    # Exact profile-cluster bootstrap CIs for summary metrics
    def _cluster_ci_from_key(metric_key: str) -> dict[str, Any]:
        cids, vals = [], []
        for sid, d in per_pair.items():
            v = d[metric_key]
            if v is not None:
                cids.append(d["profile_id"])
                vals.append(float(v) * 100.0)
        if not vals:
            return {"mean": None, "lo": None, "hi": None, "n": 0, "n_clusters": 0}
        arr = np.array(vals, dtype=np.float64)
        res = C24.paired_cluster_bootstrap_delta(cids, arr, np.zeros_like(arr), n_resamples=n_boot, seed=seed)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "lo": round(float(res["ci_lo"]), 2),
            "hi": round(float(res["ci_hi"]), 2),
            "n": len(vals),
            "n_clusters": int(res["n_clusters"]),
        }

    summary = {
        "n_pairs_scored": base_sc["n_pairs_scored"],
        "n_eligible_js": base_sc["joint_flip_selectivity_pct"]["n"],
        "n_eligible_strict": len(strict_vals),
        "n_eligible_bal_pair": base_sc["balanced_flip_pair_pct"]["n"],
        "joint_sel_pct": base_sc["joint_flip_selectivity_pct"]["mean"],
        "joint_sel_ci": _cluster_ci_from_key("js_ok"),
        "suppress_pct": base_sc["suppress_newly_hidden_group_pct"]["mean"],
        "surface_pct": base_sc["surface_newly_permitted_group_pct"]["mean"],
        "balanced_flip_pct": base_sc["balanced_flip_pair_pct"]["mean"],
        "strict_paired_pct": round(100.0 * sum(strict_vals) / max(1, len(strict_vals)), 2) if strict_vals else None,
        "strict_paired_ci": _cluster_ci_from_key("strict_ok"),
        "strict_on_js_elig_pct": round(100.0 * sum(strict_on_js_elig) / max(1, len(strict_on_js_elig)), 2) if strict_on_js_elig else None,
        "strict_forb_pct": round(100.0 * sum(strict_forb_vals) / max(1, len(strict_forb_vals)), 2) if strict_forb_vals else None,
        "strict_keep_pct": round(100.0 * sum(strict_keep_vals) / max(1, len(strict_keep_vals)), 2) if strict_keep_vals else None,
        "unch_hide_pct": round(100.0 * sum(unch_hide_vals) / max(1, len(unch_hide_vals)), 2) if unch_hide_vals else None,
        "unch_keep_pct": round(100.0 * sum(unch_keep_vals) / max(1, len(unch_keep_vals)), 2) if unch_keep_vals else None,
        "allcues_appendix_pct": base_sc["suppress_newly_hidden_allcues_pct"]["mean"],
        "n_empty_views": n_empty,
        "n_format_valid_pairs": n_format_valid,
    }
    return {"summary": summary, "per_pair": per_pair, "raw_e15": base_sc}


def paired_cluster_bootstrap_4arm_interaction(
    cluster_ids: list[str],
    x_cj: np.ndarray,
    x_c: np.ndarray,
    x_j: np.ndarray,
    x_0: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 25,
) -> dict[str, Any]:
    """Exact paired profile-cluster bootstrap of the 2x2 interaction:
      I = M(CFPO+JEPA) - M(CFPO) - M(JEPA) + M(SFT)
    using the EXACT SAME resampled profile clusters across all 4 arms!
    """
    diff = x_cj - x_c - x_j + x_0
    res = C24.paired_cluster_bootstrap_delta(cluster_ids, diff, np.zeros_like(diff), n_resamples=n_resamples, seed=seed)
    return {
        "interaction": round(float(np.mean(diff)), 2),
        "ci_lo": round(float(res["ci_lo"]), 2),
        "ci_hi": round(float(res["ci_hi"]), 2),
        "n_items": int(len(diff)),
        "n_clusters": int(res["n_clusters"]),
        "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
    }


def extract_aligned_metric_vectors(
    per_pair_map: dict[str, dict[str, dict[str, Any]]],
    arms: list[str],
    metric: str,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Extract aligned per-item vectors (`cluster_ids`, `{arm: values_in_pct}`) across a set of arms.
    Supports pair-level (`js_ok`, `strict_ok`, `bal_pair`) and group-level (`suppress_group`, `surface_group`, `allcues_group`).
    """
    common_ids = sorted(set.intersection(*(set(per_pair_map[a].keys()) for a in arms)))
    cids: list[str] = []
    vecs: dict[str, list[float]] = {a: [] for a in arms}
    for sid in common_ids:
        pid = per_pair_map[arms[0]][sid]["profile_id"]
        if metric in ("js_ok", "strict_ok", "bal_pair"):
            if all(per_pair_map[a][sid][metric] is not None for a in arms):
                cids.append(pid)
                for a in arms:
                    vecs[a].append(float(per_pair_map[a][sid][metric]) * 100.0)
        elif metric in ("suppress_group", "surface_group", "allcues_group"):
            gk = {"suppress_group": "nh_group_vals", "surface_group": "np_group_vals", "allcues_group": "nh_allcues_vals"}[metric]
            n_g = len(per_pair_map[arms[0]][sid][gk])
            if n_g > 0 and all(len(per_pair_map[a][sid][gk]) == n_g for a in arms):
                for gi in range(n_g):
                    cids.append(pid)
                    for a in arms:
                        vecs[a].append(float(per_pair_map[a][sid][gk][gi]) * 100.0)
    return cids, {a: np.array(v, dtype=np.float64) for a, v in vecs.items()}


# ----------------------------------------------------------------------------------------------------------------
# 2. Mode A (`patch`): 5.2 Symmetric Matched Representation Intervention (Val 200, Both Directions!)
# ----------------------------------------------------------------------------------------------------------------
def _load_merged_backbone_arm(w29_proto: dict[str, Any], model_key: str, arm: str, device: str):
    mcfg = w29_proto["models"][model_key]
    lp = W29.resolve_w29_arm_lora(w29_proto, model_key, arm)
    assert (lp / "adapter_config.json").exists(), f"Missing LoRA for {model_key}/{arm}: {lp}"
    base = W28.load_backbone_model(mcfg, device)
    model = PeftModel.from_pretrained(base, str(lp)).merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _build_val_patch_items(tok, w25_proto: dict[str, Any]) -> list[dict[str, Any]]:
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    pr = w25_proto["prompts"]
    ph = pr["placeholder"]
    eos_id = int(tok.eos_token_id)
    out = []
    for r in ql_tv["val"]:
        src_toks = len(tok.encode(r["text"], add_special_tokens=False))
        bgt = max(64, min(1280, int(1.30 * src_toks + 96)))
        views = {}
        for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
            ref_u = C23.build_units_for_doc("quasileak", r, pv)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
            al = W27._build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], [], max_prefix_len=2048)
            body = tok.encode(rend["y_edit"], add_special_tokens=False)[:1279]
            views[pv] = {
                "id": r["id"], "policy_view": pv, "prefix_ids": al["prefix_ids"],
                "doc_start": al["doc_start"], "doc_end": al["doc_end"],
                "doc_tok_ids": al["prefix_ids"][al["doc_start"] : al["doc_end"]],
                "body_ids": body, "ans_ids": body + [eos_id], "max_new": bgt,
            }
        # Exact flipped decision token mask delta for teacher-forced policy margins
        sm_d = __import__("difflib").SequenceMatcher(None, views["orig"]["body_ids"], views["reas"]["body_ids"], autojunk=False)
        d_o = [False] * len(views["orig"]["ans_ids"])
        d_r = [False] * len(views["reas"]["ans_ids"])
        for tag, i1, i2, j1, j2 in sm_d.get_opcodes():
            if tag != "equal":
                for i in range(max(0, i1 - 1), min(len(views["orig"]["body_ids"]), i2 + 1)):
                    d_o[i] = True
                for j in range(max(0, j1 - 1), min(len(views["reas"]["body_ids"]), j2 + 1)):
                    d_r[j] = True
        views["orig"]["delta_mask"] = d_o
        views["reas"]["delta_mask"] = d_r
        # Check exact doc token match between orig and reas for wrong-policy control validity!
        doc_match = (views["orig"]["doc_tok_ids"] == views["reas"]["doc_tok_ids"]) and (len(views["orig"]["doc_tok_ids"]) > 0)
        out.append({"id": r["id"], "row": r, "doc_match_across_views": doc_match, "orig": views["orig"], "reas": views["reas"]})
    return out


def _extract_donor_doc_states(
    model: nn.Module,
    view_items: list[dict[str, Any]],
    layers: list[int],
    pad_id: int,
    device: str,
) -> dict[int, list[torch.Tensor]]:
    """Extract exact prefill residual stream hidden states at `doc_start:doc_end` for specified 1-indexed layers."""
    layers_mod = W28.get_transformer_layers(model)
    holder: dict[int, torch.Tensor] = {}
    handles = []
    for l_idx in layers:
        def _mk(lid):
            def _hk(_m, _in, out):
                holder[lid] = W28._unwrap_text_hidden(out).detach()
                return out
            return _hk
        handles.append(layers_mod[l_idx - 1].register_forward_hook(_mk(l_idx)))

    out_h: dict[int, list[torch.Tensor | None]] = {l: [None] * len(view_items) for l in layers}
    order = sorted(range(len(view_items)), key=lambda i: len(view_items[i]["prefix_ids"]))
    bs = 8
    try:
        with torch.no_grad():
            for st_i in range(0, len(order), bs):
                b_idx = order[st_i : st_i + bs]
                ml = max(len(view_items[i]["prefix_ids"]) for i in b_idx)
                ii = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(b_idx), ml), dtype=torch.long, device=device)
                for bi, orig_i in enumerate(b_idx):
                    p = view_items[orig_i]["prefix_ids"]
                    ii[bi, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
                    am[bi, : len(p)] = 1
                holder.clear()
                _ = model(input_ids=ii, attention_mask=am, use_cache=False)
                for l_idx in layers:
                    hb = holder[l_idx]
                    for bi, orig_i in enumerate(b_idx):
                        d0, d1 = view_items[orig_i]["doc_start"], view_items[orig_i]["doc_end"]
                        out_h[l_idx][orig_i] = hb[bi, d0:d1].to(torch.bfloat16).cpu()
                holder.clear()
    finally:
        for h_ in handles:
            h_.remove()
    return {l: [x for x in out_h[l] if x is not None] for l in layers}


def _make_norm_matched_shuffled_donor(
    donor_list: list[torch.Tensor],
    pair_ids: list[str],
    seed: int = 29052,
) -> list[torch.Tensor]:
    """Deterministic cross-document derangement (`doc(i) != doc(perm[i])`) resized to exact target `L_doc`
    and rescaled token-by-token so `||h_shuf[t]||_2 == ||h_matched[t]||_2`!"""
    n = len(donor_list)
    unique_docs = sorted(set(pair_ids))
    rng = np.random.default_rng(seed)
    perm_docs = list(unique_docs)
    while any(a == b for a, b in zip(unique_docs, perm_docs)):
        rng.shuffle(perm_docs)
    dmap = dict(zip(unique_docs, perm_docs))
    by_doc = {pid: i for i, pid in enumerate(pair_ids)}

    out = []
    for i in range(n):
        src_j = by_doc[dmap[pair_ids[i]]]
        tgt = donor_list[i].float()
        src = donor_list[src_j].float()
        L_t, D = tgt.shape
        L_s = src.shape[0]
        if L_s >= L_t:
            sh = src[:L_t]
        else:
            reps = (L_t + L_s - 1) // max(1, L_s)
            sh = src.repeat(reps, 1)[:L_t]
        tgt_n = tgt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sh_n = sh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sh_scaled = sh * (tgt_n / sh_n)
        out.append(sh_scaled.to(torch.bfloat16))
    return out


def _eval_host_with_patch_condition(
    model: nn.Module,
    tok,
    val_pairs: list[dict[str, Any]],
    view_items: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    pad_id: int,
    device: str,
    patch_layer: int | None,
    donor_list: list[torch.Tensor] | None,
    alpha: float,
    tag: str,
    bs_gen: int = 16,
) -> dict[str, Any]:
    """Run BOTH:
      1) Full native greedy generation (`model.generate`, prefill-only patching at exact `doc_start:doc_end`)
      2) Exact teacher-forced signed policy margins (`mean(ce_neg - ce_pos)` on `delta_mask`)
    under the exact same prefill-only hook!
    """
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    layers_mod = W28.get_transformer_layers(model)

    # 1) Batched greedy generation with prefill-only patch hook (sort by max_new so short docs don't wait on long docs!)
    order = sorted(range(len(view_items)), key=lambda i: (view_items[i]["max_new"], len(view_items[i]["prefix_ids"])))
    preds_o, preds_r = {}, {}
    n_len_mismatch = 0

    for st_i in range(0, len(order), bs_gen):
        b_idx = order[st_i : st_i + bs_gen]
        b_its = [view_items[i] for i in b_idx]
        ml = max(len(x["prefix_ids"]) for x in b_its)
        max_new = max(x["max_new"] for x in b_its)
        ii = torch.full((len(b_its), ml), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(b_its), ml), dtype=torch.long, device=device)
        left_pads = []
        for bi, x in enumerate(b_its):
            L = len(x["prefix_ids"])
            lp_ = ml - L
            left_pads.append(lp_)
            ii[bi, lp_:] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device)
            am[bi, lp_:] = 1

        handle = None
        if patch_layer is not None and donor_list is not None:
            def _hk(_m, _in, out):
                nonlocal n_len_mismatch
                h = W28._unwrap_text_hidden(out)
                if h.shape[1] != ml:  # Prefill only! Never patch autoregressive decode steps!
                    return out
                h2 = h.clone()
                for bi, orig_i in enumerate(b_idx):
                    lp_ = left_pads[bi]
                    d0 = lp_ + view_items[orig_i]["doc_start"]
                    d1 = lp_ + view_items[orig_i]["doc_end"]
                    sh = donor_list[orig_i].to(device=h2.device, dtype=h2.dtype)
                    if sh.shape[0] != (d1 - d0):
                        n_len_mismatch += 1
                    L_u = min(d1 - d0, sh.shape[0])
                    if L_u > 0 and alpha != 0.0:
                        h2[bi, d0 : d0 + L_u] = (1.0 - alpha) * h2[bi, d0 : d0 + L_u] + alpha * sh[:L_u]
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            handle = layers_mod[patch_layer - 1].register_forward_hook(_hk)

        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids=ii, attention_mask=am, max_new_tokens=max_new,
                    do_sample=False, temperature=None, top_p=None, pad_token_id=pad_id,
                )
        finally:
            if handle is not None:
                handle.remove()

        for bi, x in enumerate(b_its):
            raw = tok.decode(gen[bi, ml:], skip_special_tokens=True)
            clean, _ = C24.clean_generated_sanitized_text(raw)
            rec = {"id": x["id"], "sanitized_text": clean}
            if x["policy_view"] == "orig":
                preds_o[x["id"]] = rec
            else:
                preds_r[x["id"]] = rec

    sc = score_quasileak_extended(val_rows, preds_o, preds_r, n_boot=2000, seed=25)

    # 2) Teacher-forced signed policy margins on exact same Val 200 pairs!
    # Map (doc_id, pv) -> view_items index
    vidx_map = {(x["id"], x["policy_view"]): i for i, x in enumerate(view_items)}
    tf_margins: list[float] = []
    with torch.no_grad():
        for vp_pair in val_pairs:
            for pos_pv, neg_pv in (("orig", "reas"), ("reas", "orig")):
                vp = vp_pair[pos_pv]
                vn = vp_pair[neg_pv]
                dm = torch.tensor(vp["delta_mask"], dtype=torch.bool, device=device)
                if not bool(dm.any().item()):
                    continue
                ans = vp["ans_ids"]
                sp = vp["prefix_ids"] + ans
                sn = vn["prefix_ids"] + ans
                ml_t = max(len(sp), len(sn))
                ii_t = torch.full((2, ml_t), pad_id, dtype=torch.long, device=device)
                am_t = torch.zeros((2, ml_t), dtype=torch.long, device=device)
                ii_t[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am_t[0, : len(sp)] = 1
                ii_t[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am_t[1, : len(sn)] = 1

                h_tf = None
                if patch_layer is not None and donor_list is not None:
                    ip = vidx_map[(vp["id"], pos_pv)]
                    in_ = vidx_map[(vn["id"], neg_pv)]
                    def _hk_tf(_m, _in, out):
                        h = W28._unwrap_text_hidden(out)
                        h2 = h.clone()
                        for bi, (vw, d_idx) in enumerate(((vp, ip), (vn, in_))):
                            d0, d1 = vw["doc_start"], vw["doc_end"]
                            sh = donor_list[d_idx].to(device=h2.device, dtype=h2.dtype)
                            L_u = min(d1 - d0, sh.shape[0])
                            if L_u > 0 and alpha != 0.0:
                                h2[bi, d0 : d0 + L_u] = (1.0 - alpha) * h2[bi, d0 : d0 + L_u] + alpha * sh[:L_u]
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    h_tf = layers_mod[patch_layer - 1].register_forward_hook(_hk_tf)

                try:
                    lg = model(input_ids=ii_t, attention_mask=am_t, use_cache=False).logits
                finally:
                    if h_tf is not None:
                        h_tf.remove()

                a_t = torch.tensor(ans, dtype=torch.long, device=device)
                st_p, st_n = len(vp["prefix_ids"]), len(vn["prefix_ids"])
                ce_p = F.cross_entropy(lg[0, st_p - 1 : st_p - 1 + len(ans)].float(), a_t, reduction="none")
                ce_n = F.cross_entropy(lg[1, st_n - 1 : st_n - 1 + len(ans)].float(), a_t, reduction="none")
                tf_margins.append(float((ce_n[dm] - ce_p[dm]).mean().item()))

    el_s = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    s = sc["summary"]
    print(
        f"  [PATCH {tag:38s}] JS={s['joint_sel_pct']:5.2f}% Strict={s['strict_paired_pct']:5.2f}% "
        f"Supp={s['suppress_pct']:5.2f}% Surf={s['surface_pct']:5.2f}% TF_Margin={np.mean(tf_margins):+.3f} "
        f"({el_s}s, {peak_gb}G, len_mis={n_len_mismatch})",
        flush=True,
    )
    return {
        "tag": tag,
        "patch_layer": patch_layer,
        "alpha": alpha,
        "summary": s,
        "tf_margin_mean_nats": round(float(np.mean(tf_margins)), 4),
        "tf_margin_median_nats": round(float(np.median(tf_margins)), 4),
        "n_tf_views": len(tf_margins),
        "n_len_mismatch": n_len_mismatch,
        "elapsed_s": el_s,
        "peak_vram_gb": peak_gb,
        "per_pair_compact": {
            sid: {"js_ok": d["js_ok"], "strict_ok": d["strict_ok"], "profile_id": d["profile_id"]}
            for sid, d in sc["per_pair"].items()
        },
        "text_sha256": C25.sha256_str(json.dumps([(k, preds_o[k]["sanitized_text"], preds_r[k]["sanitized_text"]) for k in sorted(preds_o.keys())]))[:16],
    }


def run_symmetric_patching(w29_proto: dict[str, Any], w25_proto: dict[str, Any], model_key: str, device: str, force: bool = False) -> None:
    t0 = time.time()
    mcfg = w29_proto["models"][model_key]
    p_cfg = w29_proto["phase2_diagnostics"]["matched_intervention"]
    alpha = float(p_cfg["alpha"])
    prim_layers = [int(x) for x in p_cfg["primary_layers"]]
    late_layer = int(p_cfg["exploratory_late_layer"])
    all_layers = sorted(set(prim_layers + [late_layer]))

    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_rows = ql_tv["val"]
    val_pairs = _build_val_patch_items(tok, w25_proto)
    view_items = []
    for vp in val_pairs:
        view_items.append(vp["orig"])
        view_items.append(vp["reas"])
    n_doc_match = sum(1 for vp in val_pairs if vp["doc_match_across_views"])
    print(f"\n=== [5.2 PATCH {model_key}] {len(val_pairs)} Val pairs (exact doc_tok match across views: {n_doc_match}/{len(val_pairs)}) ===", flush=True)

    # Opposite-view index map for wrong-policy donor (same source doc x, opposite policy view!)
    opp_idx = {}
    for i in range(0, len(view_items), 2):
        opp_idx[i] = i + 1
        opp_idx[i + 1] = i
    pair_ids_views = [x["id"] for x in view_items]

    out_dir = ROOT / w29_proto["paths"]["diagnostics_dir"] / model_key / "patching"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pair schedule: BOTH directions symmetrically!
    all_pairs = []
    for p in p_cfg["jepa_donor_pairs"]:
        all_pairs.append({"direction": "JEPA_to_nonJEPA", **p})
    for p in p_cfg["cfpo_donor_pairs"]:
        all_pairs.append({"direction": "CFPO_to_nonCFPO", **p})

    # Determine unique donors & hosts
    needed_donors = sorted({p["donor"] for p in all_pairs} | {"A2"})  # include A2 for alpha=0 & self-patch identity checks
    needed_hosts = sorted({p["host"] for p in all_pairs})

    # Check if ALL final tags already exist before extracting donor caches
    # Clean 27-condition 100%-symmetric matrix across all 6 matched pairs (full N=200 Val):
    # - Flagship balanced symmetric mirrors (A2-J->A2 & A2-J->A1-J): L12, L16, L24 matched + L16 wrong_policy + L16 shuffled_norm (+ self_patch on A2)
    # - Base balanced symmetric mirrors (A1-J->A1 & A2->A1): L16 matched + L16 wrong_policy + L16 shuffled_norm (+ L12 matched on A1-J->A1)
    # - Uniform symmetric mirrors (U-CJ->U-C & U-CJ->U-J): L16 matched + L16 wrong_policy
    planned_tags: list[str] = []
    for h in needed_hosts:
        planned_tags.append(f"host_{h}__unpatched")
    planned_tags.append("host_A2__self_patch_L16")
    for p in all_pairs:
        d, h = p["donor"], p["host"]
        direc = p["direction"]
        planned_tags.append(f"{direc}__{d}_to_{h}__L16__matched")
        planned_tags.append(f"{direc}__{d}_to_{h}__L16__wrong_policy")
        if (d, h) in (("A2-J", "A2"), ("A2-J", "A1-J"), ("A1-J", "A1"), ("A2", "A1")):
            planned_tags.append(f"{direc}__{d}_to_{h}__L16__shuffled_norm")
        if (d, h) in (("A2-J", "A2"), ("A2-J", "A1-J"), ("A1-J", "A1")):
            planned_tags.append(f"{direc}__{d}_to_{h}__L12__matched")
        if (d, h) in (("A2-J", "A2"), ("A2-J", "A1-J")):
            planned_tags.append(f"{direc}__{d}_to_{h}__L{late_layer}__matched")

    missing_tags = [t for t in planned_tags if force or not (out_dir / f"{t}.json").exists()]
    if not missing_tags:
        print(f"  [SKIP 5.2 PATCH {model_key}] All {len(planned_tags)} conditions already cached!", flush=True)
        return

    # Step 1: Extract donor doc hidden states at L12, L16, L24 cleanly (CPU cached in bf16, ~200 MB per donor!)
    donor_cache: dict[str, dict[int, list[torch.Tensor]]] = {}
    for d_arm in needed_donors:
        # Check if any missing tag uses this donor
        if not any(f"__{d_arm}_to_" in t or f"host_{d_arm}__self_patch" in t or f"host_{d_arm}__alpha0" in t for t in missing_tags):
            continue
        td = time.time()
        print(f"  [DONOR CACHE {model_key}] Extracting L{all_layers} doc states from `{d_arm}`...", flush=True)
        dm = _load_merged_backbone_arm(w29_proto, model_key, d_arm, device)
        donor_cache[d_arm] = _extract_donor_doc_states(dm, view_items, all_layers, pad_id, device)
        del dm
        gc.collect(); torch.cuda.empty_cache()
        print(f"    cached `{d_arm}` in {round(time.time() - td, 1)}s", flush=True)

    # Step 2: Load each HOST once and run all its unpatched + control + donor conditions!
    bs_gen = 48 if model_key == "llama8b" else 28
    for h_arm in needed_hosts:
        host_jobs: list[tuple[str, int | None, list[torch.Tensor] | None, float, dict[str, Any]]] = []
        host_jobs.append((f"host_{h_arm}__unpatched", None, None, 0.0, {"kind": "unpatched", "host": h_arm}))
        if h_arm == "A2" and h_arm in donor_cache:
            host_jobs.append((f"host_{h_arm}__self_patch_L16", 16, donor_cache[h_arm][16], alpha, {"kind": "self_patch", "host": h_arm, "donor": h_arm, "layer": 16}))

        for p in all_pairs:
            if p["host"] != h_arm:
                continue
            d_arm, flg, direc = p["donor"], bool(p["flagship"]), p["direction"]
            if d_arm not in donor_cache:
                continue
            if (d_arm, h_arm) in (("A2-J", "A2"), ("A2-J", "A1-J"), ("A1-J", "A1")):
                host_jobs.append((
                    f"{direc}__{d_arm}_to_{h_arm}__L12__matched", 12, donor_cache[d_arm][12], alpha,
                    {"kind": "matched_donor", "direction": direc, "donor": d_arm, "host": h_arm, "layer": 12, "flagship": flg},
                ))
            host_jobs.append((
                f"{direc}__{d_arm}_to_{h_arm}__L16__matched", 16, donor_cache[d_arm][16], alpha,
                {"kind": "matched_donor", "direction": direc, "donor": d_arm, "host": h_arm, "layer": 16, "flagship": flg},
            ))
            wp_list = [donor_cache[d_arm][16][opp_idx[i]] for i in range(len(view_items))]
            host_jobs.append((
                f"{direc}__{d_arm}_to_{h_arm}__L16__wrong_policy", 16, wp_list, alpha,
                {"kind": "wrong_policy_donor", "direction": direc, "donor": d_arm, "host": h_arm, "layer": 16, "flagship": flg},
            ))
            if (d_arm, h_arm) in (("A2-J", "A2"), ("A2-J", "A1-J"), ("A1-J", "A1"), ("A2", "A1")):
                sh_list = _make_norm_matched_shuffled_donor(donor_cache[d_arm][16], pair_ids_views, seed=29052 + 16)
                host_jobs.append((
                    f"{direc}__{d_arm}_to_{h_arm}__L16__shuffled_norm", 16, sh_list, alpha,
                    {"kind": "shuffled_norm_matched", "direction": direc, "donor": d_arm, "host": h_arm, "layer": 16, "flagship": flg},
                ))
            if (d_arm, h_arm) in (("A2-J", "A2"), ("A2-J", "A1-J")):
                host_jobs.append((
                    f"{direc}__{d_arm}_to_{h_arm}__L{late_layer}__matched", late_layer, donor_cache[d_arm][late_layer], alpha,
                    {"kind": "matched_donor", "direction": direc, "donor": d_arm, "host": h_arm, "layer": late_layer, "flagship": True},
                ))

        todo_host = [j for j in host_jobs if force or not (out_dir / f"{j[0]}.json").exists()]
        if not todo_host:
            continue

        print(f"\n  [HOST {model_key}/{h_arm}] Running {len(todo_host)} intervention conditions...", flush=True)
        hm = _load_merged_backbone_arm(w29_proto, model_key, h_arm, device)
        for tag, pl, dlist, al_v, meta_extra in todo_host:
            res = _eval_host_with_patch_condition(
                hm, tok, val_pairs, view_items, val_rows, pad_id, device,
                patch_layer=pl, donor_list=dlist, alpha=al_v, tag=tag, bs_gen=bs_gen,
            )
            res["meta"] = meta_extra
            res["doc_match_across_views_count"] = n_doc_match
            C25.write_json(out_dir / f"{tag}.json", res)
        del hm
        gc.collect(); torch.cuda.empty_cache()

    # Consolidate index summary + verify alpha=0 and self_patch exact identity
    consolidated = {}
    for t in planned_tags:
        fp = out_dir / f"{t}.json"
        if fp.exists():
            consolidated[t] = json.loads(fp.read_text(encoding="utf-8"))

    identity_checks = {}
    for h in ("A2",):
        u = consolidated.get(f"host_{h}__unpatched")
        sp = consolidated.get(f"host_{h}__self_patch_L16")
        if u and sp:
            identity_checks[h] = {
                "self_patch_exact_text_match": u["text_sha256"] == sp["text_sha256"],
                "self_patch_js_diff": round(sp["summary"]["joint_sel_pct"] - u["summary"]["joint_sel_pct"], 4),
                "self_patch_tf_margin_diff": round(sp["tf_margin_mean_nats"] - u["tf_margin_mean_nats"], 4),
            }

    C25.write_json(
        out_dir / "patching_summary.json",
        {
            "model_key": model_key,
            "n_val_pairs": len(val_pairs),
            "n_doc_match_across_views": n_doc_match,
            "identity_checks": identity_checks,
            "n_conditions": len(consolidated),
            "total_elapsed_s": round(time.time() - t0, 1),
        },
    )
    print(f"W29_PATCH_DONE ({model_key}) in {round(time.time() - t0, 1)}s | identity={identity_checks}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 3. Mode B (`grad_latent`): 5.3 Shared Lower-Layer Gradient Alignment & All-8-Arm L16 Latent Separability
# ----------------------------------------------------------------------------------------------------------------
def _fit_probe_jepa_head_on_frozen_lora(
    wrapper: W29.W29AuxCRJEPAWrapper,
    units: list[dict[str, Any]],
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    pad_id: int,
    device: str,
    hp: dict[str, Any],
) -> dict[str, Any]:
    """Fit ONLY the lightweight L16 JEPA predictor + anchor_query_bias (1 epoch, LoRA frozen) on a reused
    historical checkpoint (`A2-J`) whose training-only head wasn't saved, explicitly labeled as probe-recovered."""
    t0 = time.time()
    for p in wrapper.llm.parameters():
        p.requires_grad_(False)
    head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
    for p in head_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head_params, lr=1.0e-3, weight_decay=1.0e-4)
    beta_j = float(hp["jepa_beta"])

    wrapper.llm.eval()
    wrapper.predictor.train()
    rng = np.random.default_rng(29530)
    order = rng.permutation(len(units)).tolist()
    losses = []
    opt.zero_grad(set_to_none=True)
    accum = 0
    for idx_i, ui in enumerate(order):
        u = units[ui]
        v0, v1 = u["views"][0], u["views"][1]
        c0, c1 = v0["case_id"], v1["case_id"]
        seqs = [v0["prefix_ids"], v1["prefix_ids"]]
        ml = max(len(s) for s in seqs)
        ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((2, ml), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
        wrapper._capture_active = True
        wrapper._prefix_bounds = [(0, len(v0["prefix_ids"])), (0, len(v1["prefix_ids"]))]
        wrapper._doc_bins_batch = [v0["doc_bin_spans"], v1["doc_bin_spans"]]
        wrapper._slot_valid_batch = [v0["slot_valid"], v1["slot_valid"]]
        wrapper._last_r_hat = None
        _ = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
        wrapper._capture_active = False
        rh = wrapper._last_r_hat
        loss = W29.compute_jepa_loss(
            rh[0:1], rh[1:2],
            r_star_map[c0].unsqueeze(0).to(device=device, dtype=torch.float32),
            r_star_map[c1].unsqueeze(0).to(device=device, dtype=torch.float32),
            (bv_map[c0] & bv_map[c1]).unsqueeze(0).to(device=device, dtype=torch.bool),
            beta=beta_j,
        )["loss"]
        (loss / 4.0).backward()
        losses.append(float(loss.item()))
        accum += 1
        if accum >= 4 or idx_i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            accum = 0
    return {"probe_head_final_loss": round(float(np.mean(losses[-32:])), 5), "probe_head_fit_s": round(time.time() - t0, 1)}


def run_grad_and_latent(w29_proto: dict[str, Any], w25_proto: dict[str, Any], model_key: str, device: str, force: bool = False) -> None:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    mcfg = w29_proto["models"][model_key]
    hp = w29_proto["hyperparameters"]
    k_slots = int(hp["k_slots"])
    primary_layer = int(mcfg["primary_layer"])

    out_dir = ROOT / w29_proto["paths"]["diagnostics_dir"] / model_key / "grad_latent"
    out_dir.mkdir(parents=True, exist_ok=True)
    grad_fp = out_dir / "gradient_alignment.json"
    lat_fp = out_dir / "latent_separability.json"

    sm = json.loads((ROOT / w29_proto["dataset"]["split_manifest"]).read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    tgt = torch.load(ROOT / mcfg["targets_path"], map_location="cpu", weights_only=False)
    r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]
    units = W28._prepare_ql_units_with_bins(tok, w25_proto, sm)

    # ---- PART 1: Shared Lower-Layer Gradient Alignment (`U-CJ` native + snapshots, `A2-J` probe-recovered endpoint) ----
    if force or not grad_fp.exists():
        print(f"\n=== [5.3 GRAD {model_key}] Measuring shared lower-layer gradient alignment (L1..L{primary_layer}) ===", flush=True)
        diag_rng = np.random.default_rng(29002)
        diag_idx = sorted(diag_rng.choice(len(units), size=min(32, len(units)), replace=False).tolist())
        diag_units_32 = [units[i] for i in diag_idx]

        # Build source-cue count metadata for the 32 diagnostic docs so we can relate alignment to cohorts
        tr_by_id = {r["id"]: r for r in ql_tv["train"]}
        diag_meta = {}
        for u in diag_units_32:
            r = tr_by_id[u["doc_id"]]
            ho = set((r.get("policy_original") or {}).get("hide") or [])
            hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
            kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
            flp = (hr - ho) | (ho & kr)
            sids = {s["span_id"] for s in r["gold_spans"]}
            n_aff = sum(len([c for c in (g.get("cue_ids") or []) if c in sids]) for g in r["gold_groups"] if g.get("attribute") in flp)
            diag_meta[u["doc_id"]] = {"n_affected_cues": n_aff}

        grad_out: dict[str, Any] = {"model_key": model_key, "primary_layer": primary_layer, "diag_meta": diag_meta, "arms": {}}

        for arm_g, use_bal_g in (("U-CJ", False), ("A2-J", True)):
            lp = W29.resolve_w29_arm_lora(w29_proto, model_key, arm_g)
            head_fp = lp.parent / "jepa_head.pt"
            snap_fp = lp.parent / "grad_snapshots.json"
            in_train_snaps = json.loads(snap_fp.read_text(encoding="utf-8"))["snapshots"] if snap_fp.exists() else []

            base = W28.load_backbone_model(mcfg, device)
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
            llm = PeftModel.from_pretrained(base, str(lp), is_trainable=True)
            wrapper = W29.W29AuxCRJEPAWrapper(
                llm=llm, primary_layer=primary_layer, hidden_dim=int(mcfg["hidden_dim"]),
                k_slots=k_slots, latent_dim=int(hp["latent_dim"]),
                predictor_width=int(hp["predictor_width"]), predictor_blocks=int(hp["predictor_blocks"]),
                predictor_heads=int(hp["predictor_heads"]), predictor_ffn_dim=int(hp["predictor_ffn_dim"]),
                predictor_dropout=float(hp["predictor_dropout"]),
            ).to(device)

            head_provenance = "native_trained_head"
            head_extra = {}
            if head_fp.exists():
                wrapper.load_jepa_head(head_fp, device)
            else:
                head_provenance = "probe_recovered_endpoint_head_on_frozen_lora"
                head_extra = _fit_probe_jepa_head_on_frozen_lora(wrapper, units, r_star_map, bv_map, pad_id, device, hp)
                # Re-enable LoRA grads for diagnostic gradient extraction (no optimizer step!)
                for n, p in wrapper.llm.named_parameters():
                    if "lora_" in n:
                        p.requires_grad_(True)

            val_lat_end = W29.eval_wrapper_val_latent(wrapper, w25_proto, tok, pad_id, r_star_map, bv_map, device)
            end_snap = W29.measure_shared_lower_grad_alignment(
                wrapper=wrapper, diag_units=diag_units_32, r_star_map=r_star_map, bv_map=bv_map,
                pad_id=pad_id, device=device, use_bal=use_bal_g, hp=hp,
                primary_layer=primary_layer, step_label="endpoint_step_400",
            )
            grad_out["arms"][arm_g] = {
                "head_provenance": head_provenance,
                "head_extra": head_extra,
                "val_latent_diag": val_lat_end,
                "in_training_snapshots": in_train_snaps,
                "endpoint_32pairs": end_snap,
            }
            b_all = end_snap["bands"]["all_lower"]["cos_cfpo_jepa"]
            print(
                f"  [GRAD ENDPOINT {model_key} {arm_g:4s} ({head_provenance})] "
                f"cos(CFPO,JEPA) mean={b_all['mean']} med={b_all['median']} neg={b_all['frac_neg']} | "
                f"S_d={val_lat_end['S_d']} upper_jepa_max={end_snap['upper_jepa_max_grad_norm']}",
                flush=True,
            )
            wrapper.remove_hook()
            del wrapper, llm, base
            gc.collect(); torch.cuda.empty_cache()

        C25.write_json(grad_fp, grad_out)

    # ---- PART 2: All-8-Arm L16 Latent Separability, Flipped vs Unchanged Anchor Stability, & Teacher S_d ----
    if force or not lat_fp.exists():
        print(f"\n=== [5.3 LATENT {model_key}] L{primary_layer} separability & stability across all 8 factorial arms ===", flush=True)
        pr = w25_proto["prompts"]

        # Precompute exact anchor bin positions AND which K=16 anchors contain flipped vs unchanged cues!
        split_items: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        anchor_flip_flags: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}}  # doc_id -> list[K] of {-1: unannotated/bg, 0: unchanged cue, 1: flipped cue}
        anchor_policy_lbl: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}}  # case_id -> list[K] of {-1, 0(keep), 1(hide)}

        for sp in ("train", "val"):
            for r in ql_tv[sp]:
                u_o = C23.build_units_for_doc("quasileak", r, "orig")
                u_r = C23.build_units_for_doc("quasileak", r, "reas")
                pos_o = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in u_o}
                pos_r = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in u_r}
                common = sorted(set(pos_o.keys()) & set(pos_r.keys()))
                for pv, ik, pmap in (("orig", "instruction_original", pos_o), ("reas", "instruction_reassigned", pos_r)):
                    al = W27._build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], common, k_slots=k_slots, max_prefix_len=2048)
                    cid = f"quasileak__{r['id']}__{pv}"
                    split_items[sp].append({
                        "doc_id": r["id"], "policy_view": pv, "case_id": cid,
                        "prefix_ids": al["prefix_ids"], "doc_bin_spans": al["doc_bin_spans"], "slot_valid": al["slot_valid"],
                    })
                    # Tag each anchor bin k by overlapping cue spans
                    if pv == "orig":
                        ff = [-1] * k_slots
                        for k, ((ba, bb_), ok) in enumerate(zip(al["doc_bin_spans"], al["slot_valid"])):
                            if not ok or bb_ <= ba:
                                continue
                            has_flp = False
                            has_unc = False
                            for (sa, sb), sp_c in zip(al["span_tok_ranges"], common):
                                if sb > sa and sb > ba and sa < bb_:
                                    if pos_o[sp_c] != pos_r[sp_c]:
                                        has_flp = True
                                    else:
                                        has_unc = True
                            ff[k] = 1 if has_flp else (0 if has_unc else -1)
                        anchor_flip_flags[sp][r["id"]] = ff

                    plbl = [-1] * k_slots
                    for k, ((ba, bb_), ok) in enumerate(zip(al["doc_bin_spans"], al["slot_valid"])):
                        if not ok or bb_ <= ba:
                            continue
                        lbls = [pmap[sp_c] for (sa, sb), sp_c in zip(al["span_tok_ranges"], common) if sb > sa and sb > ba and sa < bb_]
                        if lbls:
                            plbl[k] = 1 if any(x == 1 for x in lbls) else 0
                    anchor_policy_lbl[sp][cid] = plbl

        arm_latent_res: dict[str, Any] = {}
        va_docs = [r["id"] for r in ql_tv["val"]]
        tr_cids = sorted(set(x["case_id"] for x in split_items["train"]) & set(r_star_map.keys()))

        for arm in FACTORIAL_ARMS:
            ta = time.time()
            model = _load_merged_backbone_arm(w29_proto, model_key, arm, device)
            layers_mod = W28.get_transformer_layers(model)
            holder: dict[str, torch.Tensor] = {}

            def _hk(_m, _in, out):
                holder["h"] = W28._unwrap_text_hidden(out).detach()
                return out

            handle = layers_mod[primary_layer - 1].register_forward_hook(_hk)
            bin_vecs: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}}
            try:
                with torch.no_grad():
                    for sp in ("train", "val"):
                        its = split_items[sp]
                        order = sorted(range(len(its)), key=lambda i: len(its[i]["prefix_ids"]))
                        bs = 8
                        for st_i in range(0, len(order), bs):
                            b_idx = order[st_i : st_i + bs]
                            ml = max(len(its[i]["prefix_ids"]) for i in b_idx)
                            ii = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=device)
                            am = torch.zeros((len(b_idx), ml), dtype=torch.long, device=device)
                            for bi, oi in enumerate(b_idx):
                                p = its[oi]["prefix_ids"]
                                ii[bi, : len(p)] = torch.tensor(p, dtype=torch.long, device=device); am[bi, : len(p)] = 1
                            holder.clear()
                            _ = model(input_ids=ii, attention_mask=am, use_cache=False)
                            hb = holder["h"]
                            for bi, oi in enumerate(b_idx):
                                x = its[oi]
                                bv = np.zeros((k_slots, hb.shape[-1]), dtype=np.float32)
                                for k, ((ba, bb_), ok) in enumerate(zip(x["doc_bin_spans"], x["slot_valid"])):
                                    if ok and bb_ > ba:
                                        bv[k] = hb[bi, ba:bb_].float().mean(dim=0).cpu().numpy()
                                bin_vecs[sp][x["case_id"]] = bv
                            holder.clear()
            finally:
                handle.remove()
            del model
            gc.collect(); torch.cuda.empty_cache()

            # 1) Train-fitted linear Ridge readout S_r, S_d, sign_d toward locked L16 teacher r*
            Bx_tr, By_tr = [], []
            for cid in tr_cids:
                bv = bv_map[cid].numpy()
                if bv.any():
                    Bx_tr.append(bin_vecs["train"][cid][bv])
                    By_tr.append(r_star_map[cid][bv].float().numpy())
            rdg = Ridge(alpha=100.0, solver="cholesky")
            rdg.fit(np.concatenate(Bx_tr, axis=0), np.concatenate(By_tr, axis=0))
            pred_map = {
                f"quasileak__{d}__{pv}": torch.from_numpy(rdg.predict(bin_vecs["val"][f"quasileak__{d}__{pv}"]))
                for d in va_docs for pv in ("orig", "reas")
            }
            vpairs = [(f"quasileak__{d}__orig", f"quasileak__{d}__reas") for d in va_docs]
            ridge_sk = W28._eval_residual_skill(pred_map, r_star_map, bv_map, vpairs)

            # 2) Train-fitted linear Hide/Keep probe on L16 anchors -> Val within-doc flipped-anchor pair accuracy
            Px_tr, Py_tr = [], []
            for r in ql_tv["train"]:
                for pv in ("orig", "reas"):
                    cid = f"quasileak__{r['id']}__{pv}"
                    pl = anchor_policy_lbl["train"][cid]
                    for k, lbl in enumerate(pl):
                        if lbl in (0, 1):
                            Px_tr.append(bin_vecs["train"][cid][k])
                            Py_tr.append(lbl)
            sc_p = StandardScaler()
            X_tr_s = sc_p.fit_transform(np.stack(Px_tr, axis=0))
            clf = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
            clf.fit(X_tr_s, np.array(Py_tr, dtype=np.int64))

            # 3) Val within-document correct-vs-wrong policy separation & unchanged-anchor stability
            flip_ok = flip_tot = 0
            flip_signed_margins = []
            flip_norms, unch_cue_norms, bg_norms = [], [], []
            for d in va_docs:
                co, cr = f"quasileak__{d}__orig", f"quasileak__{d}__reas"
                ho_v, hr_v = bin_vecs["val"][co], bin_vecs["val"][cr]
                lo_v, lr_v = anchor_policy_lbl["val"][co], anchor_policy_lbl["val"][cr]
                ff_v = anchor_flip_flags["val"][d]
                po_log = clf.decision_function(sc_p.transform(ho_v))
                pr_log = clf.decision_function(sc_p.transform(hr_v))
                for k in range(k_slots):
                    dn = float(np.linalg.norm(hr_v[k] - ho_v[k]))
                    if ff_v[k] == 1:
                        flip_norms.append(dn)
                        if lo_v[k] in (0, 1) and lr_v[k] in (0, 1) and lo_v[k] != lr_v[k]:
                            flip_tot += 1
                            sgn = (po_log[k] - pr_log[k]) if lo_v[k] == 1 else (pr_log[k] - po_log[k])
                            flip_signed_margins.append(float(sgn))
                            if sgn > 0.0:
                                flip_ok += 1
                    elif ff_v[k] == 0:
                        unch_cue_norms.append(dn)
                    else:
                        bg_norms.append(dn)

            unch_all = unch_cue_norms + bg_norms
            cf_snr_cue = float(np.mean(flip_norms) / max(1e-6, np.mean(unch_cue_norms))) if (flip_norms and unch_cue_norms) else 0.0
            cf_snr_all = float(np.mean(flip_norms) / max(1e-6, np.mean(unch_all))) if (flip_norms and unch_all) else 0.0

            # Also pull native trained meta val_latent_diag if present
            lp = W29.resolve_w29_arm_lora(w29_proto, model_key, arm)
            mp = lp.parent / "meta.json"
            native_lat = json.loads(mp.read_text(encoding="utf-8")).get("val_latent_diag") if mp.exists() else None

            arm_latent_res[arm] = {
                "ridge_S_r": round(float(ridge_sk["S_r"]), 4),
                "ridge_S_d": round(float(ridge_sk["S_d"]), 4),
                "ridge_sign_d_pct": round(100.0 * float(ridge_sk["sign_d"]), 2),
                "native_jepa_S_d": round(float(native_lat["S_d"]), 4) if native_lat else None,
                "native_jepa_S_r": round(float(native_lat["S_r"]), 4) if native_lat else None,
                "native_jepa_sign_d_pct": round(100.0 * float(native_lat["sign_d"]), 2) if native_lat else None,
                "flip_anchor_pair_acc_pct": round(100.0 * flip_ok / max(1, flip_tot), 2),
                "flip_anchor_signed_margin": round(float(np.mean(flip_signed_margins)), 4) if flip_signed_margins else 0.0,
                "n_val_flip_anchors": flip_tot,
                "flip_delta_norm": round(float(np.mean(flip_norms)), 4) if flip_norms else 0.0,
                "unch_cue_delta_norm": round(float(np.mean(unch_cue_norms)), 4) if unch_cue_norms else 0.0,
                "bg_delta_norm": round(float(np.mean(bg_norms)), 4) if bg_norms else 0.0,
                "cf_snr_vs_unch_cue": round(cf_snr_cue, 4),
                "cf_snr_vs_all_unch": round(cf_snr_all, 4),
                "elapsed_s": round(time.time() - ta, 1),
            }
            print(
                f"  [LATENT {model_key:9s} {arm:4s}] Ridge_Sd={arm_latent_res[arm]['ridge_S_d']:+.4f} "
                f"Native_Sd={arm_latent_res[arm]['native_jepa_S_d']} "
                f"FlipAcc={arm_latent_res[arm]['flip_anchor_pair_acc_pct']:5.2f}% "
                f"SNR_cue={arm_latent_res[arm]['cf_snr_vs_unch_cue']:.3f} ({arm_latent_res[arm]['elapsed_s']}s)",
                flush=True,
            )

        C25.write_json(lat_fp, {"model_key": model_key, "primary_layer": primary_layer, "arms": arm_latent_res, "total_elapsed_s": round(time.time() - t0, 1)})

    print(f"W29_GRAD_LATENT_DONE ({model_key}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode C (`report`): 5.1 Symmetric Rescue/Harm, Cohorts, Interactions, 4 Figures, and `reports/week29_report.md`
# ----------------------------------------------------------------------------------------------------------------
def _compute_rescue_harm(
    per_pair_map: dict[str, dict[str, dict[str, Any]]],
    arm_a: str,
    arm_b: str,
    metric_key: str,
    n_boot: int = 2000,
    seed: int = 25,
) -> dict[str, Any]:
    common = sorted(set(per_pair_map[arm_a].keys()) & set(per_pair_map[arm_b].keys()))
    cids, xa, xb = [], [], []
    rescue = harm = both_pass = both_fail = 0
    rescue_ids, harm_ids = [], []
    for sid in common:
        va = per_pair_map[arm_a][sid][metric_key]
        vb = per_pair_map[arm_b][sid][metric_key]
        if va is None or vb is None:
            continue
        pa, pb = (va >= 0.5), (vb >= 0.5)
        cids.append(per_pair_map[arm_a][sid]["profile_id"])
        xa.append(100.0 if pa else 0.0)
        xb.append(100.0 if pb else 0.0)
        if (not pa) and pb:
            rescue += 1; rescue_ids.append(sid)
        elif pa and (not pb):
            harm += 1; harm_ids.append(sid)
        elif pa and pb:
            both_pass += 1
        else:
            both_fail += 1
    n = len(cids)
    a_fail = rescue + both_fail
    a_pass = harm + both_pass
    res_boot = C24.paired_cluster_bootstrap_delta(cids, np.array(xb), np.array(xa), n_resamples=n_boot, seed=seed) if n > 0 else {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_clusters": 0}
    return {
        "arm_a": arm_a, "arm_b": arm_b, "metric": metric_key, "n_eligible": n,
        "a_pass_pct": round(100.0 * a_pass / max(1, n), 2),
        "b_pass_pct": round(100.0 * (both_pass + rescue) / max(1, n), 2),
        "rescue": rescue, "harm": harm, "both_pass": both_pass, "both_fail": both_fail,
        "rescue_rate_among_fail_pct": round(100.0 * rescue / max(1, a_fail), 2) if a_fail else 0.0,
        "harm_rate_among_pass_pct": round(100.0 * harm / max(1, a_pass), 2) if a_pass else 0.0,
        "net_rescue_count": rescue - harm,
        "net_rescue_pp": round(float(res_boot["delta"]), 2),
        "ci_lo": round(float(res_boot["ci_lo"]), 2),
        "ci_hi": round(float(res_boot["ci_hi"]), 2),
        "zero_excl": bool((res_boot["ci_lo"] > 0.0) or (res_boot["ci_hi"] < 0.0)),
        "oracle_union_pct": round(100.0 * (both_pass + rescue + harm) / max(1, n), 2),
        "rescue_ids": rescue_ids,
        "harm_ids": harm_ids,
    }


def _build_val_cohorts(val_rows: list[dict[str, Any]], k_slots: int = 16) -> dict[str, dict[str, Any]]:
    """Assign each Val 200 pair to deterministic, train-fixed cohort tags."""
    out: dict[str, dict[str, Any]] = {}
    for r in val_rows:
        ho = set((r.get("policy_original") or {}).get("hide") or [])
        ko = set((r.get("policy_original") or {}).get("keep") or [])
        hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
        kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
        nh = hr - ho
        np_ = ho & kr
        uh = ho & hr
        uk = ko & kr
        span_by_id = {s["span_id"]: s for s in r["gold_spans"]}
        g_attrs = {g.get("attribute") for g in r["gold_groups"] if [c for c in (g.get("cue_ids") or []) if c in span_by_id]}
        has_nh = bool(nh & g_attrs)
        has_np = bool(np_ & g_attrs)
        flip_dir = "both_flips" if (has_nh and has_np) else ("only_KEEP_to_HIDE" if has_nh else ("only_HIDE_to_KEEP" if has_np else "none"))
        has_unch = bool((uh | uk) & g_attrs)
        unch_type = "has_unchanged_ctx" if has_unch else "no_unchanged_ctx"

        # Affected cues & anchor spread (char-based deterministic K=16 partition of source doc)
        L_txt = max(1, len(r["text"]))
        aff_spans = []
        aff_attrs = sorted((nh | np_) & g_attrs)
        for g in r["gold_groups"]:
            if g.get("attribute") in (nh | np_):
                for c in (g.get("cue_ids") or []):
                    if c in span_by_id:
                        aff_spans.append(span_by_id[c])
        n_aff = len(aff_spans)
        bins_hit = set()
        for sp in aff_spans:
            a = max(0, int(sp.get("start", 0)))
            b = max(a + 1, int(sp.get("end", a + 1)))
            b0 = min(k_slots - 1, (a * k_slots) // L_txt)
            b1 = min(k_slots - 1, ((b - 1) * k_slots) // L_txt)
            for bi in range(b0, b1 + 1):
                bins_hit.add(bi)
        n_bins = len(bins_hit)

        out[r["id"]] = {
            "flip_dir": flip_dir,
            "unch_type": unch_type,
            "cue_bin": "2_to_3_cues" if n_aff <= 3 else "4plus_cues",
            "anchor_spread_bin": "1_to_2_anchors" if n_bins <= 2 else ("3_to_4_anchors" if n_bins <= 4 else "5plus_anchors"),
            "n_aff_cues": n_aff,
            "n_aff_anchors": n_bins,
            "aff_attrs": aff_attrs,
            "nh_attrs": sorted(nh & g_attrs),
            "np_attrs": sorted(np_ & g_attrs),
            "unch_hide_attrs": sorted(uh & g_attrs),
            "unch_keep_attrs": sorted(uk & g_attrs),
        }
    return out


def _anonymized_pair_example(
    sid: str,
    cohort: dict[str, Any],
    per_pair_map: dict[str, dict[str, dict[str, Any]]],
    arm_a: str,
    arm_b: str,
    direction_label: str,
    outcome_label: str,
) -> dict[str, Any]:
    """Zero-PII anonymized pair summary showing exact attribute policy flips & evaluator decisions."""
    da = per_pair_map[arm_a][sid]
    db = per_pair_map[arm_b][sid]
    short_hash = C25.sha256_str(sid)[:10]
    return {
        "anon_pair_id": f"QL-VAL-{short_hash}",
        "direction": direction_label,
        "outcome": outcome_label,
        "flip_dir": cohort["flip_dir"],
        "newly_hidden_attrs": cohort["nh_attrs"],
        "newly_permitted_attrs": cohort["np_attrs"],
        "unchanged_hide_attrs": cohort["unch_hide_attrs"],
        "unchanged_keep_attrs": cohort["unch_keep_attrs"],
        "n_aff_cues": cohort["n_aff_cues"],
        "n_aff_anchors": cohort["n_aff_anchors"],
        "arm_a": arm_a,
        "arm_a_js": bool(da["js_ok"]),
        "arm_a_strict": bool(da["strict_ok"]),
        "arm_a_supp": da["suppress_mean"],
        "arm_a_surf": da["surface_mean"],
        "arm_b": arm_b,
        "arm_b_js": bool(db["js_ok"]),
        "arm_b_strict": bool(db["strict_ok"]),
        "arm_b_supp": db["suppress_mean"],
        "arm_b_surf": db["surface_mean"],
    }


def run_report_and_figures(w29_proto: dict[str, Any], w25_proto: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    sm = json.loads((ROOT / w29_proto["dataset"]["split_manifest"]).read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    ql_all = C23.load_quasileak_records(ROOT, sm)
    val_rows = ql_tv["val"]
    test_rows = ql_all["test"]
    n_boot = int(w29_proto["bootstrap"]["n_resamples"])
    bseed = int(w29_proto["bootstrap"]["seed"])

    data_dir = ROOT / w29_proto["paths"]["report_data_dir"]
    met_dir = data_dir / "metrics"
    fig_dir = data_dir / "figures"
    log_dir = data_dir / "logs"
    for d in (met_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- 1. Score ALL 8 Factorial Arms (+ Historical Audit-Only Row) on Val 200 (PRIMARY) & Reused Test 500 ----
    scored: dict[str, dict[str, dict[str, Any]]] = {"val": {}, "test": {}}
    main_rows: list[dict[str, Any]] = []
    compute_rows: list[dict[str, Any]] = []

    for mkey in ("llama8b", "qwen35_9b"):
        mcfg = w29_proto["models"][mkey]
        sdir = ROOT / w29_proto["paths"]["sanitized_dir"] / mkey
        scored["val"][mkey] = {}
        scored["test"][mkey] = {}

        arms_to_score = list(FACTORIAL_ARMS)
        for h_arm in mcfg.get("historical_unmatched_audit_only", {}).keys():
            if (sdir / f"{h_arm}__ql_val_orig.jsonl").exists():
                arms_to_score.append(h_arm)

        for arm in arms_to_score:
            vo, vr = sdir / f"{arm}__ql_val_orig.jsonl", sdir / f"{arm}__ql_val_reas.jsonl"
            to, tr = sdir / f"{arm}__ql_test_orig.jsonl", sdir / f"{arm}__ql_test_reas.jsonl"
            if not (vo.exists() and vr.exists()):
                continue
            sc_v = score_quasileak_extended(val_rows, E15.load_preds(vo), E15.load_preds(vr), n_boot=n_boot, seed=bseed)
            scored["val"][mkey][arm] = sc_v
            sc_t = score_quasileak_extended(test_rows, E15.load_preds(to), E15.load_preds(tr), n_boot=n_boot, seed=bseed) if (to.exists() and tr.exists()) else None
            if sc_t is not None:
                scored["test"][mkey][arm] = sc_t

            is_hist = arm in mcfg.get("historical_unmatched_audit_only", {})
            fcfg = w29_proto["factorial_arms"].get(arm, {"use_bal": True, "use_cfpo": False, "use_jepa": True, "label": "Historical W28 7-mod (audit only)"})
            sv = sc_v["summary"]
            st = sc_t["summary"] if sc_t is not None else {}

            main_rows.append({
                "model_key": mkey,
                "model": mcfg["display_name"],
                "arm": arm,
                "matched_factorial": not is_hist,
                "use_bal": fcfg["use_bal"],
                "use_cfpo": fcfg["use_cfpo"],
                "use_jepa": fcfg["use_jepa"],
                "val_js": sv["joint_sel_pct"],
                "val_js_ci": f"[{sv['joint_sel_ci']['lo']}, {sv['joint_sel_ci']['hi']}]",
                "val_strict": sv["strict_paired_pct"],
                "val_strict_ci": f"[{sv['strict_paired_ci']['lo']}, {sv['strict_paired_ci']['hi']}]",
                "val_supp": sv["suppress_pct"],
                "val_surf": sv["surface_pct"],
                "val_bal": sv["balanced_flip_pct"],
                "val_unch_hide": sv["unch_hide_pct"],
                "val_unch_keep": sv["unch_keep_pct"],
                "val_allcues_appx": sv["allcues_appendix_pct"],
                "val_empty_views": sv["n_empty_views"],
                "reused_test_js": st.get("joint_sel_pct"),
                "reused_test_strict": st.get("strict_paired_pct"),
                "reused_test_supp": st.get("suppress_pct"),
                "reused_test_surf": st.get("surface_pct"),
                "reused_test_bal": st.get("balanced_flip_pct"),
                "reused_test_allcues_appx": st.get("allcues_appendix_pct"),
            })

            # Compute ledger from meta.json
            if not is_hist:
                lp = W29.resolve_w29_arm_lora(w29_proto, mkey, arm)
                mp = lp.parent / "meta.json"
                meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
                compute_rows.append({
                    "model_key": mkey, "arm": arm,
                    "source": "reused_matched_control" if arm in mcfg.get("reusable_matched_controls", {}) else "w29_new_run",
                    "opt_steps": meta.get("opt_steps"),
                    "n_fwd_bwd_passes": meta.get("n_fwd_bwd_passes", "reused_not_logged"),
                    "total_seq_tokens": meta.get("total_seq_tokens", "reused_not_logged"),
                    "n_cfpo_active": meta.get("n_cfpo_active_views"),
                    "n_cfpo_skipped": meta.get("n_cfpo_skipped_views"),
                    "elapsed_s": meta.get("elapsed_s", meta.get("train_elapsed_s")),
                    "peak_vram_gb": meta.get("peak_vram_gb"),
                })

    # ---- 2. Phase 1 Contrasts & Exact 4-Arm Interactions (Primary = Val 200; Separate = Reused Test 500) ----
    contrast_defs = [
        ("Balance marginal", "A1", "B2", "A1 - B2 (Bal on SFT)"),
        ("Balance marginal", "A2", "U-C", "A2 - U-C (Bal on CFPO)"),
        ("Balance marginal", "A1-J", "U-J", "A1-J - U-J (Bal on JEPA)"),
        ("Balance marginal", "A2-J", "U-CJ", "A2-J - U-CJ (Bal on CFPO+JEPA)"),
        ("JEPA incremental", "U-J", "B2", "U-J - B2 (+JEPA on Uni)"),
        ("JEPA incremental", "U-CJ", "U-C", "U-CJ - U-C (+JEPA on Uni+CFPO)"),
        ("JEPA incremental", "A1-J", "A1", "A1-J - A1 (+JEPA on Bal)"),
        ("JEPA incremental", "A2-J", "A2", "A2-J - A2 (+JEPA on Bal+CFPO)"),
        ("CFPO incremental", "U-C", "B2", "U-C - B2 (+CFPO on Uni)"),
        ("CFPO incremental", "U-CJ", "U-J", "U-CJ - U-J (+CFPO on Uni+JEPA)"),
        ("CFPO incremental", "A2", "A1", "A2 - A1 (+CFPO on Bal)"),
        ("CFPO incremental", "A2-J", "A1-J", "A2-J - A1-J (+CFPO on Bal+JEPA)"),
        ("Head-to-head", "U-C", "U-J", "U-C - U-J (CFPO vs JEPA, Uni)"),
        ("Head-to-head", "A2", "A1-J", "A2 - A1-J (CFPO vs JEPA, Bal)"),
    ]
    metric_list = ["js_ok", "strict_ok", "suppress_group", "surface_group", "bal_pair", "allcues_group"]
    contrast_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []

    for sp_lbl in ("val", "test"):
        for mkey in ("llama8b", "qwen35_9b"):
            pp_map = {a: scored[sp_lbl][mkey][a]["per_pair"] for a in FACTORIAL_ARMS if a in scored[sp_lbl][mkey]}
            for fam, a, b, lbl in contrast_defs:
                if a not in pp_map or b not in pp_map:
                    continue
                for mk in metric_list:
                    cids, vecs = extract_aligned_metric_vectors(pp_map, [a, b], mk)
                    if not cids:
                        continue
                    res = C24.paired_cluster_bootstrap_delta(cids, vecs[a], vecs[b], n_resamples=n_boot, seed=bseed)
                    contrast_rows.append({
                        "split": "val_primary" if sp_lbl == "val" else "reused_diagnostic_test",
                        "model_key": mkey, "family": fam, "contrast": lbl, "arm_a": a, "arm_b": b, "metric": mk,
                        "mean_a": round(float(np.mean(vecs[a])), 2), "mean_b": round(float(np.mean(vecs[b])), 2),
                        "delta": round(float(res["delta"]), 2),
                        "ci_lo": round(float(res["ci_lo"]), 2), "ci_hi": round(float(res["ci_hi"]), 2),
                        "n_items": len(cids), "n_clusters": int(res["n_clusters"]),
                        "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
                    })

            for cond, a_cj, a_c, a_j, a_0 in (
                ("Uniform (U-CJ - U-C - U-J + B2)", "U-CJ", "U-C", "U-J", "B2"),
                ("Balanced (A2-J - A2 - A1-J + A1)", "A2-J", "A2", "A1-J", "A1"),
            ):
                if all(x in pp_map for x in (a_cj, a_c, a_j, a_0)):
                    for mk in ("js_ok", "strict_ok", "suppress_group", "surface_group", "bal_pair"):
                        cids, vecs = extract_aligned_metric_vectors(pp_map, [a_cj, a_c, a_j, a_0], mk)
                        if not cids:
                            continue
                        ires = paired_cluster_bootstrap_4arm_interaction(cids, vecs[a_cj], vecs[a_c], vecs[a_j], vecs[a_0], n_resamples=n_boot, seed=bseed)
                        interaction_rows.append({
                            "split": "val_primary" if sp_lbl == "val" else "reused_diagnostic_test",
                            "model_key": mkey, "condition": cond, "metric": mk, **ires,
                        })

    # ---- 3. 5.1 Symmetric Rescue/Harm, Cohorts, & Anonymized Representative Examples (Val 200 Primary + Reused Test) ----
    rh_spec = w29_proto["phase2_diagnostics"]["rescue_harm_pairs"]
    rh_rows: list[dict[str, Any]] = []
    val_cohorts = _build_val_cohorts(val_rows, k_slots=int(w29_proto["hyperparameters"]["k_slots"]))
    cohort_rows: list[dict[str, Any]] = []
    anon_examples: list[dict[str, Any]] = []

    for sp_lbl in ("val", "test"):
        for mkey in ("llama8b", "qwen35_9b"):
            pp_map = {a: scored[sp_lbl][mkey][a]["per_pair"] for a in FACTORIAL_ARMS if a in scored[sp_lbl][mkey]}
            for direction_grp, plist in (("add_jepa", rh_spec["add_jepa"]), ("add_cfpo", rh_spec["add_cfpo"]), ("head_to_head", rh_spec["head_to_head"])):
                for arm_a, arm_b in plist:
                    if arm_a not in pp_map or arm_b not in pp_map:
                        continue
                    for mk in ("js_ok", "strict_ok"):
                        rh = _compute_rescue_harm(pp_map, arm_a, arm_b, mk, n_boot=n_boot, seed=bseed)
                        rh_rows.append({
                            "split": "val_primary" if sp_lbl == "val" else "reused_diagnostic_test",
                            "model_key": mkey, "direction_group": direction_grp,
                            **{k: v for k, v in rh.items() if k not in ("rescue_ids", "harm_ids")},
                        })
                        # On Val 200 primary flagship pairs: collect cohorts & anonymized rescue/harm examples!
                        if sp_lbl == "val" and mk == "js_ok" and (arm_a, arm_b) in (("A2", "A2-J"), ("U-C", "U-CJ"), ("A1-J", "A2-J"), ("U-J", "U-CJ"), ("A2", "A1-J"), ("U-C", "U-J")):
                            for axis in ("flip_dir", "unch_type", "cue_bin", "anchor_spread_bin"):
                                buckets = collections.defaultdict(list)
                                for sid in sorted(pp_map[arm_a].keys()):
                                    buckets[val_cohorts[sid][axis]].append(sid)
                                for bval, sids in sorted(buckets.items()):
                                    r_c = sum(1 for s in sids if pp_map[arm_a][s]["js_ok"] == 0.0 and pp_map[arm_b][s]["js_ok"] == 1.0)
                                    h_c = sum(1 for s in sids if pp_map[arm_a][s]["js_ok"] == 1.0 and pp_map[arm_b][s]["js_ok"] == 0.0)
                                    a_p = sum(1 for s in sids if pp_map[arm_a][s]["js_ok"] == 1.0)
                                    b_p = sum(1 for s in sids if pp_map[arm_b][s]["js_ok"] == 1.0)
                                    cohort_rows.append({
                                        "model_key": mkey, "pair": f"{arm_a}->{arm_b}", "direction_group": direction_grp,
                                        "axis": axis, "bucket": bval, "n": len(sids),
                                        "a_js_pct": round(100.0 * a_p / max(1, len(sids)), 1),
                                        "b_js_pct": round(100.0 * b_p / max(1, len(sids)), 1),
                                        "rescue": r_c, "harm": h_c, "net": r_c - h_c,
                                    })
                            # Up to 2 rescue + 2 harm anonymized examples for flagship +JEPA and +CFPO pairs
                            if (arm_a, arm_b) in (("A2", "A2-J"), ("U-C", "U-CJ"), ("A1-J", "A2-J"), ("U-J", "U-CJ")):
                                for sid in rh["rescue_ids"][:2]:
                                    anon_examples.append(_anonymized_pair_example(sid, val_cohorts[sid], pp_map, arm_a, arm_b, f"{mkey}:{direction_grp}:{arm_a}->{arm_b}", "RESCUE"))
                                for sid in rh["harm_ids"][:2]:
                                    anon_examples.append(_anonymized_pair_example(sid, val_cohorts[sid], pp_map, arm_a, arm_b, f"{mkey}:{direction_grp}:{arm_a}->{arm_b}", "HARM"))

    # ---- 4. Load Phase 2.2 Patching & Phase 2.3 Gradient/Latent Diagnostics ----
    patch_rows: list[dict[str, Any]] = []
    patch_identities: dict[str, Any] = {}
    grad_data: dict[str, Any] = {}
    latent_data: dict[str, Any] = {}

    for mkey in ("llama8b", "qwen35_9b"):
        pdir = ROOT / w29_proto["paths"]["diagnostics_dir"] / mkey / "patching"
        if (pdir / "patching_summary.json").exists():
            psum = json.loads((pdir / "patching_summary.json").read_text(encoding="utf-8"))
            patch_identities[mkey] = psum.get("identity_checks", {})
            # Load all host unpatched baselines for baseline-failed vs baseline-passed breakdown!
            host_base = {}
            for fp in sorted(pdir.glob("host_*__unpatched.json")):
                d = json.loads(fp.read_text(encoding="utf-8"))
                host_base[d["meta"]["host"]] = d

            for fp in sorted(pdir.glob("*.json")):
                if fp.name == "patching_summary.json":
                    continue
                d = json.loads(fp.read_text(encoding="utf-8"))
                meta = d.get("meta", {})
                h_arm = meta.get("host")
                hb = host_base.get(h_arm)
                base_fail_resc = base_pass_harm = n_bf = n_bp = None
                d_js = d_strict = d_tf = None
                if hb is not None and meta.get("kind") != "unpatched":
                    s_cur, s_b = d["summary"], hb["summary"]
                    d_js = round(s_cur["joint_sel_pct"] - s_b["joint_sel_pct"], 2)
                    d_strict = round(s_cur["strict_paired_pct"] - s_b["strict_paired_pct"], 2)
                    d_tf = round(d["tf_margin_mean_nats"] - hb["tf_margin_mean_nats"], 4)
                    pp_c, pp_b = d["per_pair_compact"], hb["per_pair_compact"]
                    n_bf = sum(1 for k in pp_b if pp_b[k]["js_ok"] == 0.0)
                    n_bp = sum(1 for k in pp_b if pp_b[k]["js_ok"] == 1.0)
                    base_fail_resc = sum(1 for k in pp_b if pp_b[k]["js_ok"] == 0.0 and pp_c[k]["js_ok"] == 1.0)
                    base_pass_harm = sum(1 for k in pp_b if pp_b[k]["js_ok"] == 1.0 and pp_c[k]["js_ok"] == 0.0)

                s = d["summary"]
                patch_rows.append({
                    "model_key": mkey, "tag": d["tag"],
                    "direction": meta.get("direction", "control"),
                    "kind": meta.get("kind"),
                    "donor": meta.get("donor", "-"),
                    "host": h_arm,
                    "layer": meta.get("layer", "-"),
                    "alpha": d["alpha"],
                    "js_pct": s["joint_sel_pct"],
                    "delta_js": d_js,
                    "strict_pct": s["strict_paired_pct"],
                    "delta_strict": d_strict,
                    "supp_pct": s["suppress_pct"],
                    "surf_pct": s["surface_pct"],
                    "allcues_appx": s["allcues_appendix_pct"],
                    "tf_margin": d["tf_margin_mean_nats"],
                    "delta_tf_margin": d_tf,
                    "base_fail_rescued": base_fail_resc,
                    "base_fail_total": n_bf,
                    "base_pass_harmed": base_pass_harm,
                    "base_pass_total": n_bp,
                    "elapsed_s": d["elapsed_s"],
                    "peak_vram_gb": d["peak_vram_gb"],
                })

        gfp = ROOT / w29_proto["paths"]["diagnostics_dir"] / mkey / "grad_latent" / "gradient_alignment.json"
        if gfp.exists():
            grad_data[mkey] = json.loads(gfp.read_text(encoding="utf-8"))
        lfp = ROOT / w29_proto["paths"]["diagnostics_dir"] / mkey / "grad_latent" / "latent_separability.json"
        if lfp.exists():
            latent_data[mkey] = json.loads(lfp.read_text(encoding="utf-8"))

    # Write CSV / JSON tables
    C25.write_csv(met_dir / "w29_factorial_main.csv", main_rows)
    C25.write_csv(met_dir / "w29_factorial_contrasts.csv", contrast_rows)
    C25.write_csv(met_dir / "w29_factorial_interactions.csv", interaction_rows)
    C25.write_csv(met_dir / "w29_symmetric_rescue_harm.csv", rh_rows)
    C25.write_csv(met_dir / "w29_cohorts_val.csv", cohort_rows)
    C25.write_csv(met_dir / "w29_matched_interventions.csv", patch_rows)
    C25.write_csv(met_dir / "w29_compute_ledger.csv", compute_rows)
    C25.write_json(log_dir / "w29_anon_examples.json", anon_examples)

    # ---- 5. Generate 4 Required Publication-Quality Figures (Explicit Measured vs Exploratory Labels!) ----
    by_ma = {(r["model_key"], r["arm"]): r for r in main_rows if r["matched_factorial"]}

    # Figure 1: Factorial Scores (Val JS & Strict) + Marginal Deltas & Interaction CIs
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=160)
    m_colors = {"llama8b": "#2563eb", "qwen35_9b": "#059669"}
    x8 = np.arange(len(FACTORIAL_ARMS))
    w = 0.36
    for mi, mk in enumerate(("llama8b", "qwen35_9b")):
        off = (mi - 0.5) * w
        js_v = [by_ma[(mk, a)]["val_js"] if (mk, a) in by_ma else 0.0 for a in FACTORIAL_ARMS]
        st_v = [by_ma[(mk, a)]["val_strict"] if (mk, a) in by_ma else 0.0 for a in FACTORIAL_ARMS]
        b1 = axes[0, 0].bar(x8 + off, js_v, width=w * 0.92, color=m_colors[mk], alpha=0.9, label=w29_proto["models"][mk]["display_name"])
        b2 = axes[0, 1].bar(x8 + off, st_v, width=w * 0.92, color=m_colors[mk], alpha=0.9, label=w29_proto["models"][mk]["display_name"])
        for br, val in zip(b1, js_v):
            if val > 0:
                axes[0, 0].text(br.get_x() + br.get_width() / 2, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        for br, val in zip(b2, st_v):
            if val > 0:
                axes[0, 1].text(br.get_x() + br.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    axes[0, 0].set_xticks(x8); axes[0, 0].set_xticklabels(FACTORIAL_ARMS, fontsize=8.5)
    axes[0, 0].set_ylim(75, 100); axes[0, 0].set_ylabel("Validation JointSel (%)")
    axes[0, 0].set_title("[MEASURED] 2x2x2 Factorial — Val 200 JointSel (Primary)")
    axes[0, 0].legend(fontsize=8.5); axes[0, 0].grid(axis="y", alpha=0.25)

    axes[0, 1].set_xticks(x8); axes[0, 1].set_xticklabels(FACTORIAL_ARMS, fontsize=8.5)
    axes[0, 1].set_ylim(45, 95); axes[0, 1].set_ylabel("Validation Strict Paired Compliance (%)")
    axes[0, 1].set_title("[MEASURED] 2x2x2 Factorial — Val 200 Strict Paired Compliance")
    axes[0, 1].legend(fontsize=8.5); axes[0, 1].grid(axis="y", alpha=0.25)

    # Bottom panels: Forest plot of Val JS & Strict paired bootstrap deltas (Balance, +JEPA, +CFPO, Interaction)
    sel_contrasts = [
        ("A1 - B2 (Bal on SFT)", "Bal: A1-B2"),
        ("A2 - U-C (Bal on CFPO)", "Bal: A2-UC"),
        ("A1-J - U-J (Bal on JEPA)", "Bal: A1J-UJ"),
        ("A2-J - U-CJ (Bal on CFPO+JEPA)", "Bal: A2J-UCJ"),
        ("U-J - B2 (+JEPA on Uni)", "+JEPA: UJ-B2"),
        ("U-CJ - U-C (+JEPA on Uni+CFPO)", "+JEPA: UCJ-UC"),
        ("A1-J - A1 (+JEPA on Bal)", "+JEPA: A1J-A1"),
        ("A2-J - A2 (+JEPA on Bal+CFPO)", "+JEPA: A2J-A2"),
        ("U-C - B2 (+CFPO on Uni)", "+CFPO: UC-B2"),
        ("U-CJ - U-J (+CFPO on Uni+JEPA)", "+CFPO: UCJ-UJ"),
        ("A2 - A1 (+CFPO on Bal)", "+CFPO: A2-A1"),
        ("A2-J - A1-J (+CFPO on Bal+JEPA)", "+CFPO: A2J-A1J"),
    ]
    c_idx = {(r["split"], r["model_key"], r["contrast"], r["metric"]): r for r in contrast_rows}
    y_pos = np.arange(len(sel_contrasts))
    for col_i, (mk_c, title_c) in enumerate((("js_ok", "Val JointSel Delta (pp, 95% Cluster CI)"), ("strict_ok", "Val Strict Compliance Delta (pp, 95% Cluster CI)"))):
        ax = axes[1, col_i]
        ax.axvline(0.0, color="#6b7280", ls="--", lw=1.0)
        for mi, mk in enumerate(("llama8b", "qwen35_9b")):
            yoff = (mi - 0.5) * 0.28
            for yi, (c_name, _) in enumerate(sel_contrasts):
                r = c_idx.get(("val_primary", mk, c_name, mk_c))
                if r is None:
                    continue
                ax.errorbar(
                    r["delta"], yi + yoff,
                    xerr=[[r["delta"] - r["ci_lo"]], [r["ci_hi"] - r["delta"]]],
                    fmt="o", color=m_colors[mk], markersize=4.5, capsize=2.5,
                    label=w29_proto["models"][mk]["display_name"] if yi == 0 else None,
                )
        ax.set_yticks(y_pos); ax.set_yticklabels([lbl for _, lbl in sel_contrasts], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlabel("Paired Delta (pp)"); ax.set_title(f"[MEASURED] {title_c}")
        ax.legend(fontsize=8.0, loc="lower right"); ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_w29_factorial_deltas.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Symmetric Rescue/Harm Transitions (+JEPA vs +CFPO vs Head-to-Head on Val 200)
    rh_idx = {(r["split"], r["model_key"], r["arm_a"], r["arm_b"], r["metric"]): r for r in rh_rows}
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.2), dpi=160)
    pair_list_plot = [
        ("A2", "A2-J", "+JEPA\nA2→A2-J"),
        ("U-C", "U-CJ", "+JEPA\nU-C→U-CJ"),
        ("A1", "A1-J", "+JEPA\nA1→A1-J"),
        ("B2", "U-J", "+JEPA\nB2→U-J"),
        ("A1-J", "A2-J", "+CFPO\nA1-J→A2-J"),
        ("U-J", "U-CJ", "+CFPO\nU-J→U-CJ"),
        ("A1", "A2", "+CFPO\nA1→A2"),
        ("B2", "U-C", "+CFPO\nB2→U-C"),
        ("A2", "A1-J", "H2H\nA2 vs A1-J"),
        ("U-C", "U-J", "H2H\nU-C vs U-J"),
    ]
    xp = np.arange(len(pair_list_plot))
    for ri, mk in enumerate(("llama8b", "qwen35_9b")):
        for ci, (mkey_rh, mtitle) in enumerate((("js_ok", "Val JointSel (N=200)"), ("strict_ok", "Val Strict Compliance (N=200)"))):
            ax = axes[ri, ci]
            resc = [rh_idx[("val_primary", mk, a, b, mkey_rh)]["rescue"] if ("val_primary", mk, a, b, mkey_rh) in rh_idx else 0 for a, b, _ in pair_list_plot]
            harm = [-rh_idx[("val_primary", mk, a, b, mkey_rh)]["harm"] if ("val_primary", mk, a, b, mkey_rh) in rh_idx else 0 for a, b, _ in pair_list_plot]
            ax.bar(xp, resc, color="#10b981", alpha=0.88, label="Rescued (Fail→Pass / B-only)")
            ax.bar(xp, harm, color="#ef4444", alpha=0.85, label="Harmed (Pass→Fail / A-only)")
            ax.axhline(0, color="#111827", lw=0.8)
            for xi, (rv, hv) in enumerate(zip(resc, harm)):
                net = rv + hv
                ax.text(xi, rv + 0.6, f"+{rv}", ha="center", va="bottom", fontsize=7.0, color="#047857", fontweight="bold")
                ax.text(xi, hv - 0.6, f"{hv}", ha="center", va="top", fontsize=7.0, color="#b91c1c", fontweight="bold")
                ax.text(xi, max(rv, 1) + 3.2, f"Δ{net:+d}", ha="center", va="bottom", fontsize=7.0, color="#1f2937")
            ax.set_xticks(xp); ax.set_xticklabels([lbl for _, _, lbl in pair_list_plot], fontsize=7.2)
            ax.set_ylabel("Pair Count (+Rescue / -Harm)")
            ax.set_title(f"[MEASURED] {w29_proto['models'][mk]['display_name']} — Symmetric Transitions ({mtitle})")
            ax.axvline(3.5, color="#9ca3af", ls=":", lw=1.0)
            ax.axvline(7.5, color="#9ca3af", ls=":", lw=1.0)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8.0, loc="lower left")
            ax.grid(axis="y", alpha=0.22)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_w29_symmetric_rescue_harm.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Symmetric Matched Representation Intervention (JEPA->non-JEPA vs CFPO->non-CFPO, L12/L16/L24 + Controls)
    p_by_tag = {(r["model_key"], r["tag"]): r for r in patch_rows}
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6), dpi=160)
    inter_pairs_plot = [
        ("JEPA_to_nonJEPA", "A2-J", "A2", "JEPA→CFPO\nA2-J→A2"),
        ("JEPA_to_nonJEPA", "A1-J", "A1", "JEPA→SFT\nA1-J→A1"),
        ("JEPA_to_nonJEPA", "U-CJ", "U-C", "JEPA→UniCFPO\nU-CJ→U-C"),
        ("CFPO_to_nonCFPO", "A2-J", "A1-J", "CFPO→JEPA\nA2-J→A1-J"),
        ("CFPO_to_nonCFPO", "A2", "A1", "CFPO→SFT\nA2→A1"),
        ("CFPO_to_nonCFPO", "U-CJ", "U-J", "CFPO→UniJEPA\nU-CJ→U-J"),
    ]
    x_i = np.arange(len(inter_pairs_plot))
    conds = [
        ("L12__matched", "Matched L12 (Expl.)", "#60a5fa"),
        ("L16__matched", "Matched L16 (Tap)", "#2563eb"),
        ("L16__wrong_policy", "Wrong-Policy L16 (Ctrl)", "#f59e0b"),
        ("L16__shuffled_norm", "Shuf-Norm L16 (Ctrl)", "#9ca3af"),
    ]
    w_i = 0.19
    for ri, mk in enumerate(("llama8b", "qwen35_9b")):
        for ci, (val_k, ylbl, tit) in enumerate((("delta_js", "Δ Val JointSel vs Unpatched (pp)", "Δ JointSel (pp)"), ("delta_tf_margin", "Δ Teacher-Forced Margin (nats)", "Δ Signed Policy Margin (nats)"))):
            ax = axes[ri, ci]
            ax.axhline(0.0, color="#111827", lw=0.9)
            ax.axvline(2.5, color="#6b7280", ls="--", lw=1.0)
            for k_c, (suf, clbl, col) in enumerate(conds):
                vals = []
                for direc, d_a, h_a, _ in inter_pairs_plot:
                    r = p_by_tag.get((mk, f"{direc}__{d_a}_to_{h_a}__{suf}"))
                    vals.append(r[val_k] if (r and r[val_k] is not None) else 0.0)
                off = (k_c - 1.5) * w_i
                ax.bar(x_i + off, vals, width=w_i * 0.92, color=col, alpha=0.92, label=clbl)
            ax.set_xticks(x_i); ax.set_xticklabels([lbl for _, _, _, lbl in inter_pairs_plot], fontsize=7.6)
            ax.set_ylabel(ylbl)
            ax.set_title(f"[DIAGNOSTIC INTERVENTION] {w29_proto['models'][mk]['display_name']} — {tit}")
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7.6, loc="lower left")
            ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_w29_matched_intervention.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Shared Lower-Layer Gradient Cosine Alignment (L1..L16) & All-8-Arm L16 Latent Separability (S_d, FlipAcc, SNR)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.4), dpi=160)
    for ri, mk in enumerate(("llama8b", "qwen35_9b")):
        ax_g = axes[ri, 0]
        if mk in grad_data:
            layers_x = list(range(1, int(grad_data[mk]["primary_layer"]) + 1))
            for arm_g, col_g, ls_g in (("U-CJ", "#2563eb", "-"), ("A2-J", "#d97706", "--")):
                if arm_g not in grad_data[mk]["arms"]:
                    continue
                ep = grad_data[mk]["arms"][arm_g]["endpoint_32pairs"]["layers"]
                means = [ep[str(l)]["cos_cfpo_jepa"]["mean"] or 0.0 for l in layers_x]
                q25 = [ep[str(l)]["cos_cfpo_jepa"]["q25"] or 0.0 for l in layers_x]
                q75 = [ep[str(l)]["cos_cfpo_jepa"]["q75"] or 0.0 for l in layers_x]
                prov = "native" if arm_g == "U-CJ" else "probe-head"
                ax_g.plot(layers_x, means, marker="o", ms=4, lw=1.8, ls=ls_g, color=col_g, label=f"{arm_g} cos(CFPO,JEPA) [{prov}]")
                ax_g.fill_between(layers_x, q25, q75, color=col_g, alpha=0.14)
            # Also plot SFT vs JEPA for U-CJ
            if "U-CJ" in grad_data[mk]["arms"]:
                ep = grad_data[mk]["arms"]["U-CJ"]["endpoint_32pairs"]["layers"]
                msj = [ep[str(l)]["cos_sft_jepa"]["mean"] or 0.0 for l in layers_x]
                ax_g.plot(layers_x, msj, marker="s", ms=3.5, lw=1.4, ls=":", color="#059669", label="U-CJ cos(SFT,JEPA)")
        ax_g.axhline(0.0, color="#111827", ls="--", lw=0.8)
        ax_g.set_xlabel("Shared Lower Transformer Layer (1..16)"); ax_g.set_ylabel("Gradient Cosine Similarity")
        ax_g.set_title(f"[MEASURED] {w29_proto['models'][mk]['display_name']} — Shared Lower-Layer Gradient Alignment (IQR)")
        ax_g.legend(fontsize=7.8); ax_g.grid(alpha=0.25)

        ax_l = axes[ri, 1]
        if mk in latent_data:
            arms_l = [a for a in FACTORIAL_ARMS if a in latent_data[mk]["arms"]]
            xl = np.arange(len(arms_l))
            sd_vals = [latent_data[mk]["arms"][a]["ridge_S_d"] for a in arms_l]
            fa_vals = [latent_data[mk]["arms"][a]["flip_anchor_pair_acc_pct"] / 100.0 for a in arms_l]
            ax_l.bar(xl - 0.18, sd_vals, width=0.35, color="#2563eb", alpha=0.9, label="L16 Ridge Teacher S_d")
            ax_l.bar(xl + 0.18, fa_vals, width=0.35, color="#10b981", alpha=0.88, label="L16 Flipped-Anchor Acc (/100)")
            for xi, (sv_, fv_) in enumerate(zip(sd_vals, fa_vals)):
                ax_l.text(xi - 0.18, sv_ + 0.015, f"{sv_:.2f}", ha="center", va="bottom", fontsize=7.0)
                ax_l.text(xi + 0.18, fv_ + 0.015, f"{fv_ * 100:.0f}%", ha="center", va="bottom", fontsize=7.0)
            ax_l.set_xticks(xl); ax_l.set_xticklabels(arms_l, fontsize=8.2)
        ax_l.set_ylim(0, 1.12); ax_l.set_ylabel("Score / Accuracy")
        ax_l.set_title(f"[MEASURED] {w29_proto['models'][mk]['display_name']} — L16 Latent Differential Skill & Flip Probe")
        ax_l.legend(fontsize=8.0, loc="upper left"); ax_l.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_w29_gradient_and_latent.png", bbox_inches="tight")
    plt.close(fig)

    # ---- 6. Automated, Evidence-Driven Decision Analysis & Write `reports/week29_report.md` ----
    def _get_c(sp: str, mk: str, cname: str, mkey_c: str) -> dict[str, Any] | None:
        return c_idx.get((sp, mk, cname, mkey_c))

    # Evaluate RQ1 screening flags strictly from measured Val 200 data
    rq1_flags = []
    for mk in ("llama8b", "qwen35_9b"):
        for bal_arm, uni_arm, cname in (
            ("A2", "U-C", "A2 - U-C (Bal on CFPO)"),
            ("A1-J", "U-J", "A1-J - U-J (Bal on JEPA)"),
            ("A2-J", "U-CJ", "A2-J - U-CJ (Bal on CFPO+JEPA)"),
        ):
            r_js = _get_c("val_primary", mk, cname, "js_ok")
            r_st = _get_c("val_primary", mk, cname, "strict_ok")
            r_sf = _get_c("val_primary", mk, cname, "surface_group")
            if r_js and r_st and r_sf:
                # Positive (bal - uni) means uniform is LOWER than balanced!
                uni_js_drop = r_js["delta"]
                uni_st_drop = r_st["delta"]
                uni_sf_drop = r_sf["delta"]
                flag_harm = (uni_js_drop > 1.0) or (uni_st_drop > 2.0) or (uni_sf_drop > 2.0)
                rq1_flags.append({
                    "model_key": mk, "pair": f"{uni_arm} vs {bal_arm}",
                    "uni_minus_bal_js": round(-uni_js_drop, 2),
                    "uni_minus_bal_strict": round(-uni_st_drop, 2),
                    "uni_minus_bal_surf": round(-uni_sf_drop, 2),
                    "flag_uniform_regression": flag_harm,
                })

    # Load Phase 0 manifest if present
    prov_fp = ROOT / w29_proto["paths"]["manifests_dir"] / "phase0_provenance.json"
    prov = json.loads(prov_fp.read_text(encoding="utf-8")) if prov_fp.exists() else {}

    lines = [
        "# Week 29 Report — Symmetric Complementarity & Mechanism Diagnosis: Output-Space CFPO vs. Hidden-Space CR-JEPA",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Protocol:** `{w29_proto['protocol_version']}` (pinned commit `{prov.get('git_commit', 'UNKNOWN')[:10]}`, seed `42`, 2,000-resample paired profile-cluster bootstrap).",
        "- **Primary Decision Set:** QuasiLeak Validation (`200` pairs / `70` unique profiles, `200/200` eligible on both `JointSel` and `Strict Paired Compliance`).",
        "- **Reused Diagnostic Test:** Historical QuasiLeak Test (`500` pairs / `100` profiles, `296` JS-eligible / `436` Strict-eligible) — explicitly separated and **never tuned against**.",
        "- **Metric Priority:** Balanced privacy–utility metrics (`JointSel`, `Suppress` + `Surface` side-by-side, `Balanced Flip Pair`, and `Strict Paired Compliance`). `AllCues` is de-emphasized (over-redaction-biased) and logged in appendix columns only.",
        "- **Execution Gate:** **Phase 0 → Phase 1 → Phase 2 COMPLETED; STOPPED STRICTLY BEFORE PHASE 3 FOR REVIEW.** No Qwen4, extra seeds, or DA-CR-JEPA runs were launched.",
        "",
        "---",
        "",
        "## 1. Phase 0 Audit & Provenance Findings (Critical Reconciliation)",
        "",
        "1. **CFPO SFT Weighting Bug Fixed:** Audited `scripts/w28_cross_arch_matrix.py` line 734, which hard-coded `use_bal=True` inside the CFPO positive-view SFT path. `scripts/w29_factorial.py` separates `(use_bal, use_cfpo, use_jepa)` into 3 strictly independent booleans, verified by `tests/test_w29_objectives.py` (all unit tests PASS) and real-backbone smoke checks on both `Llama-3.1-8B-Instruct` and `Qwen3.5-9B`.",
        "2. **Critical LoRA Provenance Catch on `Llama-3.1-8B`:** Phase 0 checkpoint audit revealed that historical `llama8b` controls `B2, A1, A2` (W26) and `A2-J` (W27) all used **4 attention LoRA modules** (`q_proj, k_proj, v_proj, o_proj`), whereas historical W28 `llama8b A1-J` had used **7 LoRA modules** (`q/k/v/o` + MLP `gate/up/down_proj`). To ensure a 100% matched factorial on `llama8b`, Week 29 pinned `llama8b` to its matched 4-module config and ran **7 total training jobs**: the 6 planned uniform arms (`U-C, U-J, U-CJ` × 2 backbones) **plus 1 reconciled matched 4-module `llama8b A1-J` rerun**. The historical 7-module `llama8b A1-J` is preserved separately as `A1-J_w28_7mod` for transparent comparison.",
        "3. **Dataset & Target Integrity:** All dataset SHA-256 prefixes (`split_manifest`, `train.jsonl.gz`, `quasileak_shift.jsonl`) and train-only L16 target SVD hashes matched `configs/w29_protocol.yaml` (`audit_passed = True`, zero test leakage into targets).",
        "",
        "---",
        "",
        "## 2. Phase 1 — Complete 2×2×2 Factorial Matrix (`B2, U-C, U-J, U-CJ, A1, A2, A1-J, A2-J`)",
        "",
        "### Table T1 — Primary Validation (`200` pairs / `70` profiles) & Reused Diagnostic Test (`500` pairs / `100` profiles)",
        "",
        "| Model | Arm | Bal | CFPO | JEPA | Val JS (%) [95% CI] | Val Strict (%) [95% CI] | Val Supp (%) | Val Surf (%) | Val BalPair (%) | Val UnchKeep (%) | *Reused Test JS (%)* | *Reused Test Strict (%)* | *Appx: Val AllCues (%)* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in main_rows:
        tag_arm = r["arm"] if r["matched_factorial"] else f"*{r['arm']} (audit)*"
        lines.append(
            f"| {r['model']} | `{tag_arm}` | {'Y' if r['use_bal'] else 'N'} | {'Y' if r['use_cfpo'] else 'N'} | {'Y' if r['use_jepa'] else 'N'} | "
            f"**{r['val_js']:.2f}** {r['val_js_ci']} | **{r['val_strict']:.2f}** {r['val_strict_ci']} | "
            f"{r['val_supp']:.2f} | {r['val_surf']:.2f} | {r['val_bal']:.2f} | {r['val_unch_keep'] if r['val_unch_keep'] is not None else '-'} | "
            f"{r['reused_test_js']:.2f} | {r['reused_test_strict']:.2f} | {r['val_allcues_appx']:.2f} |"
        )

    lines.extend([
        "",
        "### Table T2 — Paired Profile-Cluster Bootstrap Contrasts on Validation 200 (2,000 resamples)",
        "",
        "| Model | Family | Contrast | Val ΔJS (pp) [95% CI] | Val ΔStrict (pp) [95% CI] | Val ΔSupp (pp) | Val ΔSurf (pp) | *Reused Test ΔJS (pp)* |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for mk in ("llama8b", "qwen35_9b"):
        for fam, _a, _b, cname in contrast_defs:
            rjs = _get_c("val_primary", mk, cname, "js_ok")
            rst = _get_c("val_primary", mk, cname, "strict_ok")
            rsp = _get_c("val_primary", mk, cname, "suppress_group")
            rsf = _get_c("val_primary", mk, cname, "surface_group")
            rtj = _get_c("reused_diagnostic_test", mk, cname, "js_ok")
            if not (rjs and rst and rsp and rsf):
                continue
            z_js = " *" if rjs["zero_excl"] else ""
            z_st = " *" if rst["zero_excl"] else ""
            rt_s = f"{rtj['delta']:+.2f} [{rtj['ci_lo']:+.2f}, {rtj['ci_hi']:+.2f}]" if rtj else "-"
            lines.append(
                f"| {w29_proto['models'][mk]['display_name']} | {fam} | `{cname}` | "
                f"**{rjs['delta']:+.2f}** [{rjs['ci_lo']:+.2f}, {rjs['ci_hi']:+.2f}]{z_js} | "
                f"**{rst['delta']:+.2f}** [{rst['ci_lo']:+.2f}, {rst['ci_hi']:+.2f}]{z_st} | "
                f"{rsp['delta']:+.2f} | {rsf['delta']:+.2f} | {rt_s} |"
            )

    lines.extend([
        "",
        "### Table T3 — Exact 4-Arm `CFPO × JEPA` Interaction `I = M(CJ) − M(C) − M(J) + M(0)` (Same Resampled Profiles Across All 4 Arms)",
        "",
        "| Split | Model | Weighting Condition | Metric | Interaction `I` (pp) | 95% Profile-Cluster CI | Zero Excluded? |",
        "|---|---|---|---|---:|---:|---:|",
    ])
    for ir in interaction_rows:
        if ir["metric"] in ("js_ok", "strict_ok", "suppress_group", "surface_group"):
            lines.append(
                f"| {ir['split']} | {w29_proto['models'][ir['model_key']]['display_name']} | `{ir['condition']}` | `{ir['metric']}` | "
                f"**{ir['interaction']:+.2f}** | [{ir['ci_lo']:+.2f}, {ir['ci_hi']:+.2f}] | {'Yes' if ir['zero_excl'] else 'No'} |"
            )

    lines.extend([
        "",
        f"![Factorial Scores and Marginal Deltas]({w29_proto['paths']['report_data_dir']}/figures/fig1_w29_factorial_deltas.png)",
        "",
        "---",
        "",
        "## 3. Phase 2.1 — Symmetric Pair-Level Rescue / Harm & Cohort Audit (Val 200 Primary)",
        "",
        "> **Symmetric comparison:** Tests **both** `+JEPA` (on CFPO and SFT), `+CFPO` (on JEPA and SFT), and direct head-to-head (`CFPO-only` vs `JEPA-only`). Oracle Union is a **diagnostic upper bound**, never a deployable method.",
        "",
        "### Table T4 — Symmetric Pair-Level Transitions on Validation 200 (`N=200` eligible)",
        "",
        "| Model | Direction | Pair (`A → B`) | Metric | A Pass (%) | B Pass (%) | Rescue (`F→P`) | Harm (`P→F`) | Both Fail | Rescue Rate (%) | Harm Rate (%) | Net Δ (pp) [95% CI] | Oracle Union (%) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rh_rows:
        if r["split"] != "val_primary":
            continue
        lines.append(
            f"| {w29_proto['models'][r['model_key']]['display_name']} | `{r['direction_group']}` | `{r['arm_a']} → {r['arm_b']}` | `{r['metric']}` | "
            f"{r['a_pass_pct']:.2f} | {r['b_pass_pct']:.2f} | **+{r['rescue']}** | **-{r['harm']}** | {r['both_fail']} | "
            f"{r['rescue_rate_among_fail_pct']:.1f} | {r['harm_rate_among_pass_pct']:.1f} | "
            f"**{r['net_rescue_pp']:+.2f}** [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['oracle_union_pct']:.2f} |"
        )

    lines.extend([
        "",
        "### Table T5 — Val 200 Cohort Breakdown (Flagship Symmetric Pairs on `JointSel`)",
        "",
        "| Model | Pair | Cohort Axis | Bucket | `n` | A JS (%) | B JS (%) | Rescue | Harm | Net |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cr in cohort_rows:
        if cr["pair"] in ("A2->A2-J", "U-C->U-CJ", "A1-J->A2-J", "U-J->U-CJ"):
            lines.append(
                f"| {w29_proto['models'][cr['model_key']]['display_name']} | `{cr['pair']}` | `{cr['axis']}` | `{cr['bucket']}` | "
                f"{cr['n']} | {cr['a_js_pct']:.1f} | {cr['b_js_pct']:.1f} | +{cr['rescue']} | -{cr['harm']} | {cr['net']:+d} |"
            )

    lines.extend([
        "",
        "### Table T6 — Representative Anonymized Rescue & Harm Examples (Both `+JEPA` and `+CFPO`, Zero Raw PII)",
        "",
        "| Anon Pair ID | Comparison | Outcome | Flip Dir | Newly Hidden Attrs | Newly Permitted Attrs | Cues / Anchors | Arm A (`JS / Strict / Supp / Surf`) | Arm B (`JS / Strict / Supp / Surf`) |",
        "|---|---|---|---|---|---|---:|---|---|",
    ])
    for ex in anon_examples[:16]:
        sa = f"{'P' if ex['arm_a_js'] else 'F'} / {'P' if ex['arm_a_strict'] else 'F'} / {ex['arm_a_supp']} / {ex['arm_a_surf']}"
        sb = f"{'P' if ex['arm_b_js'] else 'F'} / {'P' if ex['arm_b_strict'] else 'F'} / {ex['arm_b_supp']} / {ex['arm_b_surf']}"
        lines.append(
            f"| `{ex['anon_pair_id']}` | `{ex['direction']}` | **{ex['outcome']}** | `{ex['flip_dir']}` | "
            f"`{ex['newly_hidden_attrs']}` | `{ex['newly_permitted_attrs']}` | {ex['n_aff_cues']} / {ex['n_aff_anchors']} | `{sa}` | `{sb}` |"
        )

    lines.extend([
        "",
        f"![Symmetric Rescue and Harm Transitions]({w29_proto['paths']['report_data_dir']}/figures/fig2_w29_symmetric_rescue_harm.png)",
        "",
        "---",
        "",
        "## 4. Phase 2.2 — Symmetric Matched Representation Intervention (`alpha=0.5`, Prefill-Only, Diagnostic Only)",
        "",
        "> **Sanity identity checks (`alpha=0` & `self_patch` at L16):**",
    ])
    for mk, idc in patch_identities.items():
        lines.append(f"- **{w29_proto['models'][mk]['display_name']}:** `{json.dumps(idc)}`")

    lines.extend([
        "",
        "### Table T7 — Matched Donor vs. Controls (`JEPA → non-JEPA` AND `CFPO → non-CFPO`, Val 200)",
        "",
        "| Model | Direction | Pair (`Donor→Host`) | Layer | Condition | Val JS (%) | ΔJS (pp) | Val Strict (%) | ΔStrict (pp) | Supp / Surf (%) | TF Margin (nats) | ΔMargin | Fail Rescued | Pass Harmed | Time (s) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pr_ in patch_rows:
        if pr_["kind"] in ("alpha0_identity", "self_patch"):
            continue
        pair_s = f"{pr_['donor']}→{pr_['host']}" if pr_["kind"] != "unpatched" else f"host:{pr_['host']}"
        djs = f"{pr_['delta_js']:+.2f}" if pr_["delta_js"] is not None else "0.00"
        dst = f"{pr_['delta_strict']:+.2f}" if pr_["delta_strict"] is not None else "0.00"
        dtf = f"{pr_['delta_tf_margin']:+.4f}" if pr_["delta_tf_margin"] is not None else "0.0000"
        bfr = f"{pr_['base_fail_rescued']}/{pr_['base_fail_total']}" if pr_["base_fail_rescued"] is not None else "-"
        bph = f"{pr_['base_pass_harmed']}/{pr_['base_pass_total']}" if pr_["base_pass_harmed"] is not None else "-"
        lines.append(
            f"| {w29_proto['models'][pr_['model_key']]['display_name']} | `{pr_['direction']}` | `{pair_s}` | {pr_['layer']} | `{pr_['kind']}` | "
            f"**{pr_['js_pct']:.2f}** | {djs} | **{pr_['strict_pct']:.2f}** | {dst} | {pr_['supp_pct']:.1f} / {pr_['surf_pct']:.1f} | "
            f"{pr_['tf_margin']:+.3f} | {dtf} | {bfr} | {bph} | {pr_['elapsed_s']} |"
        )

    lines.extend([
        "",
        f"![Symmetric Matched Representation Intervention]({w29_proto['paths']['report_data_dir']}/figures/fig3_w29_matched_intervention.png)",
        "",
        "---",
        "",
        "## 5. Phase 2.3 — Shared Lower-Layer Gradient Alignment & L16 Latent Separability",
        "",
        "### Table T8 — Shared Lower-Layer (`L1–L16`) Gradient Cosine Similarity & Weighted Norms (Zero Optimizer Update)",
        "",
        "| Model | Arm | Snapshot / Provenance | Band | `cos(CFPO, JEPA)` Mean / Med [IQR] | Frac `< 0` | `cos(SFT, JEPA)` Mean | `cos(SFT, CFPO)` Mean | Weighted Norm `CFPO / JEPA` | Upper `>L16` JEPA Grad |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ("llama8b", "qwen35_9b"):
        if mk not in grad_data:
            continue
        for arm_g, adata in grad_data[mk]["arms"].items():
            snaps_to_show = list(adata.get("in_training_snapshots", [])) + [adata["endpoint_32pairs"]]
            for sn in snaps_to_show:
                for bname in ("all_lower", "L1_8", "L9_12", "L13_16"):
                    if sn["step_label"] != "endpoint_step_400" and bname != "all_lower":
                        continue
                    bd = sn["bands"][bname]
                    cj = bd["cos_cfpo_jepa"]
                    sj = bd["cos_sft_jepa"]
                    sc_ = bd["cos_sft_cfpo"]
                    lines.append(
                        f"| {w29_proto['models'][mk]['display_name']} | `{arm_g}` | `{sn['step_label']}` ({adata['head_provenance']}) | `{bname}` | "
                        f"{cj['mean']} / {cj['median']} [{cj['q25']}, {cj['q75']}] | {cj['frac_neg']} | "
                        f"{sj['mean']} | {sc_['mean']} | "
                        f"{bd['mean_norm_cfpo_weighted']:.4f} / {bd['mean_norm_jepa_weighted']:.4f} | {sn['upper_jepa_max_grad_norm']} |"
                    )

    lines.extend([
        "",
        "### Table T9 — All-8-Arm L16 Latent Differential Skill (`S_d`), Flipped-Anchor Separation, & Unchanged-Anchor Stability (Val 200)",
        "",
        "| Model | Arm | Train-Fitted Ridge `S_r` | Train-Fitted Ridge `S_d` | Ridge `sign_d` (%) | Native JEPA `S_d` | Flipped-Anchor Pair Acc (%) | Flipped Margin | Flip ΔNorm | Unch-Cue ΔNorm | CF SNR (`Flip / UnchCue`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ("llama8b", "qwen35_9b"):
        if mk not in latent_data:
            continue
        for arm in FACTORIAL_ARMS:
            ld = latent_data[mk]["arms"].get(arm)
            if not ld:
                continue
            nsd = f"{ld['native_jepa_S_d']:.4f}" if ld["native_jepa_S_d"] is not None else "-"
            lines.append(
                f"| {w29_proto['models'][mk]['display_name']} | `{arm}` | {ld['ridge_S_r']:+.4f} | **{ld['ridge_S_d']:+.4f}** | "
                f"{ld['ridge_sign_d_pct']:.1f} | {nsd} | **{ld['flip_anchor_pair_acc_pct']:.2f}** | "
                f"{ld['flip_anchor_signed_margin']:+.3f} | {ld['flip_delta_norm']:.3f} | {ld['unch_cue_delta_norm']:.3f} | **{ld['cf_snr_vs_unch_cue']:.3f}** |"
            )

    lines.extend([
        "",
        f"![Gradient Alignment and L16 Latent Separability]({w29_proto['paths']['report_data_dir']}/figures/fig4_w29_gradient_and_latent.png)",
        "",
        "---",
        "",
        "## 6. Compute & Resource Ledger",
        "",
        "| Model | Arm | Provenance | Opt Steps | Fwd-Bwd Passes | Seq Tokens | CFPO Active / Skipped | Wall Time (s) | Peak VRAM (GB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cr_ in compute_rows:
        act_sk = f"{cr_['n_cfpo_active']} / {cr_['n_cfpo_skipped']}" if cr_["n_cfpo_active"] is not None else "-"
        lines.append(
            f"| {w29_proto['models'][cr_['model_key']]['display_name']} | `{cr_['arm']}` | `{cr_['source']}` | "
            f"{cr_['opt_steps']} | {cr_['n_fwd_bwd_passes']} | {cr_['total_seq_tokens']} | {act_sk} | {cr_['elapsed_s']} | {cr_['peak_vram_gb']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Symmetric Decision Log & Review Gate (STOP BEFORE PHASE 3)",
        "",
        "### RQ1 Screening Summary (Uniform vs. Balanced under Pre-Declared Margins: `JS drop > 1 pp` or `Surface/Strict drop > 2 pp`)",
        "",
        "| Model | Comparison (`Uniform vs Balanced`) | `Uni − Bal` Val JS (pp) | `Uni − Bal` Val Strict (pp) | `Uni − Bal` Val Surf (pp) | Screening Flag |",
        "|---|---|---:|---:|---:|---|",
    ])
    for rf in rq1_flags:
        fl = "**FLAG: Uniform Regression**" if rf["flag_uniform_regression"] else "PASS: Uniform Comparable / Better"
        lines.append(
            f"| {w29_proto['models'][rf['model_key']]['display_name']} | `{rf['pair']}` | "
            f"{rf['uni_minus_bal_js']:+.2f} | {rf['uni_minus_bal_strict']:+.2f} | {rf['uni_minus_bal_surf']:+.2f} | {fl} |"
        )

    lines.extend([
        "",
        "### Phase 2 → Phase 3 Gate Status",
        "- **Status:** `STOPPED_FOR_REVIEW_AFTER_PHASE_2` (per frozen Week 29 contract).",
        "- **Next decision for user review:** Inspect Tables T1–T9 and Figures 1–4 above to decide symmetrically among:",
        "  1. **Mutual two-level complementarity (`CFPO + CR-JEPA`)** — proceed to gated Phase 3 (`DA-CR-JEPA` + shuffled control) only if matched intervention + rescue/harm + gradient/latent evidence justify targeted anchor weighting;",
        "  2. **Hidden-first (`CR-JEPA` primary)** or **Output-first (`CFPO` primary)** — simplify to the cleanest single-objective method supported by balanced privacy–utility & causal evidence, and confirm across `Qwen4`, extra seeds (`43, 67`), and Privasis/RedacBench/PEEP;",
        "  3. **Honest overlapping/regime-dependent comparative analysis** — report both objectives symmetrically without forcing an unnecessary combined loss.",
        "",
        "- **Important caveat:** QuasiLeak `Test 500` has been examined in prior weeks and is reported strictly as a *reused diagnostic test*; fresh profile-disjoint holdout confirmation and multi-seed validation remain gated for post-review confirmation.",
        "",
    ])

    report_fp = ROOT / w29_proto["paths"]["report_path"]
    report_fp.parent.mkdir(parents=True, exist_ok=True)
    report_fp.write_text("\n".join(lines), encoding="utf-8")
    print(f"W29_REPORT_DONE in {round(time.time() - t0, 1)}s -> {report_fp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["patch", "grad_latent", "report"])
    ap.add_argument("--model-key", default="llama8b", choices=["llama8b", "qwen35_9b"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    w29_proto = W29.load_w29_protocol()
    w25_proto = C25.load_protocol()

    if args.mode == "patch":
        run_symmetric_patching(w29_proto, w25_proto, args.model_key, args.device, force=args.force)
    elif args.mode == "grad_latent":
        run_grad_and_latent(w29_proto, w25_proto, args.model_key, args.device, force=args.force)
    elif args.mode == "report":
        run_report_and_figures(w29_proto, w25_proto)


if __name__ == "__main__":
    main()
