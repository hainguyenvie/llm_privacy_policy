"""Week 21 Checkpoint D5 (Step E3) — Selective Policy Response (E3.1–E3.4).

Runs per-backbone on dedicated GPU (B1 on cuda:0, B2 on cuda:1 in parallel), saves drift arrays
under runs/w21/predictions/e3/, and --merge emits all E3 artifacts:
  - reports/week21_data/counterfactual_alignment.csv
  - reports/week21_data/state_displacement.csv
  - reports/week21_data/scorepath_audit.jsonl
  - reports/week21_data/selectivity_metrics.csv
  - reports/week21_data/direction_transfer.csv

Usage:
  python -u scripts/w21_e3_selectivity.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_e3_selectivity.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w21_e3_selectivity.py --protocol configs/w21_protocol.yaml --merge
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w20_common as C20  # noqa: E402
import w21_common as C21  # noqa: E402
import w21_e1_bottleneck as E1_21  # noqa: E402


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _svd_top_k_energy(X: np.ndarray, ks: tuple[int, ...] = (1, 4, 8, 16), center: bool = False, unit_norm: bool = False) -> dict[str, float]:
    """Compute top-k SVD variance/energy fraction in FP64."""
    M = np.asarray(X, dtype=np.float64)
    if M.ndim != 2 or len(M) < 2:
        return {f"e_k{k}": 0.0 for k in ks}
    if unit_norm:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        valid = nrm.squeeze(-1) > 1e-10
        if int(valid.sum()) < 2:
            return {f"e_k{k}": 0.0 for k in ks}
        M = M[valid] / nrm[valid]
    if center:
        M = M - M.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(M, full_matrices=False)
    sv2 = sv ** 2
    tot = float(np.sum(sv2))
    if tot <= 1e-18:
        return {f"e_k{k}": 0.0 for k in ks}
    return {f"e_k{k}": round(float(np.sum(sv2[: min(k, len(sv2))]) / tot), 6) for k in ks}


def _fit_native_n1_linear_readout(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, c_grid: list[float], device: str):
    """Fit locked single-z-score N1 logistic regression and return raw-space effective (w_eff, b_eff, thr, val_f1)."""
    dev = torch.device(device)
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float64)
    sd = np.maximum(1e-6, X_tr.std(axis=0, keepdims=True)).astype(np.float64)
    Xtr_s = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Xva_s = torch.from_numpy(((X_va - mu) / sd).astype(np.float32)).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    n_pos, n_neg = max(1, int((y_tr == 1).sum())), max(1, int((y_tr == 0).sum()))
    sw = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

    best_f1, best_thr, best_w, best_b = -1.0, 0.5, None, 0.0
    D = X_tr.shape[1]
    for C_val in c_grid:
        w = torch.zeros(D, device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
        lam = 1.0 / (float(C_val) * len(y_tr))
        def closure():
            opt.zero_grad()
            logits = Xtr_s @ w + b
            loss = (F.binary_cross_entropy_with_logits(logits, ytr_t, reduction="none") * sw).mean() + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pva = torch.sigmoid(Xva_s @ w + b).cpu().numpy()
        thr, vf1 = C18.select_threshold_macro_f1(y_va, pva)
        if vf1 > best_f1 + 1e-6:
            best_f1, best_thr = vf1, thr
            best_w = w.detach().cpu().numpy().astype(np.float64)
            best_b = float(b.detach().cpu().item())

    # Convert standardized (w, b) to raw hidden coordinates: w_eff^T h + b_eff = w^T ((h - mu)/sd) + b
    w_eff = best_w / sd.squeeze(0)
    b_eff = best_b - float(np.dot(w_eff, mu.squeeze(0)))
    return w_eff, b_eff, float(best_thr), float(best_f1)


# ----------------------------------------------------------------------------------------------------------------
# E3.1 Counterfactual Alignment & Ambiguity Coverage Audit
# ----------------------------------------------------------------------------------------------------------------
def run_e3_1_alignment(bkey: str, dname: str, cf_pt: dict, cf_recs: list[dict]) -> tuple[list[dict], dict[str, np.ndarray]]:
    rows: list[dict] = []
    variants = cf_pt["variants"]
    seq_lens = cf_pt["align_seq_lens"].numpy()   # [N, V]
    doc_t0 = cf_pt["align_doc_t0"].numpy()
    uA_t0 = cf_pt["align_unitA_t0"].numpy()
    uB_t0 = cf_pt["align_unitB_t0"].numpy()
    Gapp_A = cf_pt["Gapp_A"].numpy()
    Gapp_B = cf_pt["Gapp_B"].numpy()
    Msk_v2 = cf_pt["Msk_v2"].numpy()
    hk_vi = variants.index("HK")
    n_docs = len(cf_recs)

    # Strict unambiguous mask: unit A matches >=1 rule, unit B matches >=1 rule, and zero overlap between A & B matched rules on HK
    clean_doc = np.zeros(n_docs, dtype=bool)
    n_overlap_ambig, n_missing_a, n_missing_b = 0, 0, 0
    for di in range(n_docs):
        ma = (Gapp_A[di, hk_vi] > 0.5) & Msk_v2[di, hk_vi]
        mb = (Gapp_B[di, hk_vi] > 0.5) & Msk_v2[di, hk_vi]
        if not np.any(ma):
            n_missing_a += 1
        if not np.any(mb):
            n_missing_b += 1
        if np.any(ma & mb):
            n_overlap_ambig += 1
        if np.any(ma) and np.any(mb) and not np.any(ma & mb):
            clean_doc[di] = True

    pos_matched_masks: dict[str, np.ndarray] = {"clean_doc": clean_doc}
    for vi, vn in enumerate(variants):
        n_ok, n_part, n_fail, rule_cnts = 0, 0, 0, []
        for r in cf_recs:
            p2 = C20.parse_cf_policy_rules_v2(r["variants"][vn]["text"])
            rule_cnts.append(p2["n_rules"])
            if p2["parse_status"] == "OK":
                n_ok += 1
            elif p2["parse_status"] == "PARTIAL":
                n_part += 1
            else:
                n_fail += 1
        d_doc = doc_t0[:, vi] - doc_t0[:, hk_vi]
        d_uA = uA_t0[:, vi] - uA_t0[:, hk_vi]
        d_uB = uB_t0[:, vi] - uB_t0[:, hk_vi]
        pm = (d_doc == 0) & (d_uA == 0) & (d_uB == 0)
        pos_matched_masks[vn] = pm
        rows.append({
            "backbone": bkey, "dataset": dname, "variant": vn,
            "cf_category": cf_recs[0]["variants"][vn].get("cf_category", ""),
            "n_docs": n_docs, "n_clean_unambiguous_docs": int(clean_doc.sum()),
            "n_overlap_ambig_hk": n_overlap_ambig, "n_missing_gold_A_hk": n_missing_a, "n_missing_gold_B_hk": n_missing_b,
            "parser_v2_ok": n_ok, "parser_v2_partial": n_part, "parser_v2_fail": n_fail,
            "mean_rules": round(float(np.mean(rule_cnts)), 4),
            "seq_len_mean": round(float(seq_lens[:, vi].mean()), 2),
            "seq_len_p95": round(float(np.percentile(seq_lens[:, vi], 95)), 2),
            "seq_len_max": int(seq_lens[:, vi].max()),
            "doc_t0_shift_vs_HK_mean": round(float(d_doc.mean()), 4),
            "doc_t0_shift_vs_HK_abs_max": int(np.max(np.abs(d_doc))),
            "n_pos_matched_to_HK": int(pm.sum()),
            "frac_pos_matched_to_HK": round(float(pm.mean()), 6),
        })
    return rows, pos_matched_masks


# ----------------------------------------------------------------------------------------------------------------
# E3.2 Layerwise State Displacement (FP32, all 6 depths, N1 / N2 / N0 / NS_all, synthetic + natural!)
# ----------------------------------------------------------------------------------------------------------------
def run_e3_2_state_displacement(
    bkey: str, dname: str, cf_pt: dict, w18_pt: dict, pos_masks: dict[str, np.ndarray],
    proto: dict, device: str,
) -> list[dict]:
    rows: list[dict] = []
    all_layers = cf_pt["all_layers"]
    prim_l = int(cf_pt["primary_layer"])
    variants = cf_pt["variants"]
    v2i = {v: i for i, v in enumerate(variants)}
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    clean_doc = pos_masks["clean_doc"]

    # Fit layerwise native N1 linear readout once per probe layer on regular train/val!
    meta = w18_pt["meta"]
    readouts_by_layer: dict[int, tuple[np.ndarray, float, float]] = {}
    if dname == "quasileak":
        tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_i, va_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r])
        y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
        y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
    else:
        idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        y_u = np.array([m["label"] for m in mb], dtype=int)
        folds_u = np.array([m["fold"] for m in mb], dtype=int)
        # Use fold 0 split (train=2,3,4, val=1) for canonical synthetic CF readout direction (all 5 folds used for natural OOF!)
        tr_m = (folds_u != 0) & (folds_u != 1)
        va_m = folds_u == 1
        tr_i = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
        va_i = np.concatenate([idx_b[va_m], idx_s[va_m]])
        y_tr = np.concatenate([y_u[tr_m], y_u[tr_m]])
        y_va = np.concatenate([y_u[va_m], y_u[va_m]])

    for lay in all_layers:
        k_ext = w18_pt["extracted_layers"].index(lay)
        H_n1_l = w18_pt["N1"][:, k_ext, :].float().numpy()
        w_eff, b_eff, thr, _ = _fit_native_n1_linear_readout(H_n1_l[tr_i], y_tr, H_n1_l[va_i], y_va, c_grid, device)
        readouts_by_layer[lay] = (w_eff, b_eff, thr)

    def _disp_stats(H0: np.ndarray, H1: np.ndarray, w_eff: np.ndarray | None, action_sign: float):
        """Compute FP32 displacement stats for arrays H0, H1 [N, D]. action_sign = +1 for K->H, -1 for H->K, 0 for no-change."""
        h0 = H0.astype(np.float64)
        h1 = H1.astype(np.float64)
        dh = h1 - h0
        d_l2 = np.linalg.norm(dh, axis=1)
        n0 = np.maximum(1e-8, np.linalg.norm(h0, axis=1))
        n1 = np.maximum(1e-8, np.linalg.norm(h1, axis=1))
        rel_d = d_l2 / n0
        cos_dist = 1.0 - np.clip(np.sum(h0 * h1, axis=1) / (n0 * n1), -1.0, 1.0)
        res = {
            "d_l2_mean": float(d_l2.mean()), "d_l2_p50": float(np.median(d_l2)),
            "rel_d_mean": float(rel_d.mean()), "rel_d_p50": float(np.median(rel_d)),
            "cos_dist_mean": float(cos_dist.mean()),
            "d_l2_vec": d_l2, "rel_d_vec": rel_d, "cos_dist_vec": cos_dist, "dh": dh,
        }
        if w_eff is not None:
            wn = np.maximum(1e-12, np.linalg.norm(w_eff))
            w_hat = w_eff / wn
            ds = dh @ w_eff
            proj = dh @ w_hat
            orth = np.linalg.norm(dh - np.outer(proj, w_hat), axis=1)
            res["delta_logit_mean"] = float(ds.mean())
            res["delta_logit_abs_mean"] = float(np.abs(ds).mean())
            res["delta_logit_aligned_mean"] = float((action_sign * ds).mean()) if action_sign != 0 else float(ds.mean())
            res["norm_proj_mean"] = float(proj.mean())
            res["norm_proj_aligned_mean"] = float((action_sign * proj).mean()) if action_sign != 0 else float(proj.mean())
            res["orth_resid_mean"] = float(orth.mean())
            res["ds_vec"] = ds
        return res

    # Synthetic transitions: (transition_id, cf_cat, v_from, v_to, target_unit, target_sign)
    # Note: in HH both A,B are HIDE(+1); in HK A=HIDE(+1), B=KEEP(-1); in KH A=KEEP(-1), B=HIDE(+1); in KK both KEEP(-1)
    transitions = [
        ("CF0_HK_to_repeat", "CF0_repeat", "HK", "HK_repeat", "none", 0.0),
        ("CF1_HH_to_HK_B_H2K", "CF1_H2K", "HH", "HK", "B", -1.0),
        ("CF1_KK_to_HK_A_K2H", "CF1_K2H", "KK", "HK", "A", +1.0),
        ("CF1_HH_to_KH_A_H2K", "CF1_H2K", "HH", "KH", "A", -1.0),
        ("CF1_KK_to_KH_B_K2H", "CF1_K2H", "KK", "KH", "B", +1.0),
        ("CF2_HK_to_KH_swap", "CF2_swap", "HK", "KH", "both", 0.0),
        ("CF3_HK_to_HK_para", "CF3_paraphrase", "HK", "HK_para", "none", 0.0),
        ("CF4_HK_to_HK_irrel", "CF4_irrel_rule", "HK", "HK_irrel", "none", 0.0),
        ("CF5_HK_to_HK_reorder", "CF5_reorder", "HK", "HK_reorder", "none", 0.0),
        ("CF6_HK_to_HK_neutral", "CF6_neutral_edit", "HK", "HK_neutral_edit", "none", 0.0),
    ]

    # Layouts across all 6 layers (N1, N2, N0) + primary layer NS_all
    for lay_k, lay in enumerate(all_layers):
        w_eff = readouts_by_layer[lay][0]
        layouts_here = [
            ("N1", cf_pt["N1_A"][:, :, lay_k, :].float().numpy(), cf_pt["N1_B"][:, :, lay_k, :].float().numpy()),
            ("N2", cf_pt["N2_A"][:, :, lay_k, :].float().numpy(), cf_pt["N2_B"][:, :, lay_k, :].float().numpy()),
        ]
        if lay == prim_l:
            layouts_here.append(("NS_all", cf_pt["NS_all_A"].float().numpy(), cf_pt["NS_all_B"].float().numpy()))

        for lname, arrA, arrB in layouts_here:
            w_use = w_eff if lname == "N1" else None
            for tid, cat, vf, vt, tgt_u, tsign in transitions:
                i0, i1 = v2i[vf], v2i[vt]
                # Check both clean_doc (all unambiguous) and pos_matched_clean (identical doc_t0/unit_t0 between vf and vt)
                pm_pair = clean_doc & (cf_pt["align_doc_t0"].numpy()[:, i0] == cf_pt["align_doc_t0"].numpy()[:, i1])
                subsets = [("all_clean", clean_doc)]
                if lay == prim_l and lname == "N1" and int(pm_pair.sum()) >= 5 and int(pm_pair.sum()) < int(clean_doc.sum()):
                    subsets.append(("pos_matched_clean", pm_pair))

                for sub_tag, sm in subsets:
                    if not np.any(sm):
                        continue
                    sA = _disp_stats(arrA[sm, i0], arrA[sm, i1], w_use, tsign if tgt_u == "A" else (-1.0 if (tgt_u == "both" and vf == "HK") else 0.0))
                    sB = _disp_stats(arrB[sm, i0], arrB[sm, i1], w_use, tsign if tgt_u == "B" else (+1.0 if (tgt_u == "both" and vf == "HK") else 0.0))
                    if tgt_u == "A":
                        st, su = sA, sB
                    elif tgt_u == "B":
                        st, su = sB, sA
                    elif tgt_u == "both":
                        # Pool A (H->K) and B (K->H) as both target!
                        st = _disp_stats(
                            np.concatenate([arrA[sm, i0], arrB[sm, i0]], axis=0),
                            np.concatenate([arrA[sm, i1], arrB[sm, i1]], axis=0),
                            w_use, 0.0,
                        )
                        su = None
                    else:
                        # No-change edit -> both A and B are unaffected!
                        st = None
                        su = _disp_stats(
                            np.concatenate([arrA[sm, i0], arrB[sm, i0]], axis=0),
                            np.concatenate([arrA[sm, i1], arrB[sm, i1]], axis=0),
                            w_use, 0.0,
                        )

                    # Within-document paired target - unaffected differences
                    wd_rel_diff = float(np.mean(st["rel_d_vec"] - su["rel_d_vec"])) if (st is not None and su is not None) else None
                    wd_l2_diff = float(np.mean(st["d_l2_vec"] - su["d_l2_vec"])) if (st is not None and su is not None) else None
                    wd_ds_diff = (
                        float(np.mean(tsign * st["ds_vec"] - np.abs(su["ds_vec"])))
                        if (st is not None and su is not None and "ds_vec" in st)
                        else None
                    )

                    # SVD energy on target (or unaffected if no target) displacement matrix
                    dh_svd = st["dh"] if st is not None else su["dh"]
                    svd_unc = _svd_top_k_energy(dh_svd, center=False, unit_norm=False)
                    svd_cen = _svd_top_k_energy(dh_svd, center=True, unit_norm=False)
                    svd_uni = _svd_top_k_energy(dh_svd, center=False, unit_norm=True)

                    rows.append({
                        "backbone": bkey, "dataset": dname, "panel_type": "synthetic_cf",
                        "layer": lay, "is_primary_layer": (lay == prim_l),
                        "layout": lname, "transition_id": tid, "cf_category": cat, "subset_tag": sub_tag,
                        "n_docs": int(sm.sum()), "target_unit": tgt_u, "action_sign": tsign,
                        "tgt_d_l2_mean": round(st["d_l2_mean"], 6) if st else None,
                        "tgt_rel_d_mean": round(st["rel_d_mean"], 6) if st else None,
                        "tgt_cos_dist_mean": round(st["cos_dist_mean"], 6) if st else None,
                        "tgt_delta_logit_mean": round(st["delta_logit_mean"], 6) if (st and "delta_logit_mean" in st) else None,
                        "tgt_delta_logit_aligned": round(st["delta_logit_aligned_mean"], 6) if (st and "delta_logit_aligned_mean" in st) else None,
                        "tgt_norm_proj_aligned": round(st["norm_proj_aligned_mean"], 6) if (st and "norm_proj_aligned_mean" in st) else None,
                        "tgt_orth_resid_mean": round(st["orth_resid_mean"], 6) if (st and "orth_resid_mean" in st) else None,
                        "unaff_d_l2_mean": round(su["d_l2_mean"], 6) if su else None,
                        "unaff_rel_d_mean": round(su["rel_d_mean"], 6) if su else None,
                        "unaff_cos_dist_mean": round(su["cos_dist_mean"], 6) if su else None,
                        "unaff_delta_logit_abs": round(su["delta_logit_abs_mean"], 6) if (su and "delta_logit_abs_mean" in su) else None,
                        "within_doc_rel_d_diff": round(wd_rel_diff, 6) if wd_rel_diff is not None else None,
                        "within_doc_l2_diff": round(wd_l2_diff, 6) if wd_l2_diff is not None else None,
                        "within_doc_aligned_ds_minus_abs_unaff": round(wd_ds_diff, 6) if wd_ds_diff is not None else None,
                        **{f"svd_unc_{k}": v for k, v in svd_unc.items()},
                        **{f"svd_cen_{k}": v for k, v in svd_cen.items()},
                        **{f"svd_unit_{k}": v for k, v in svd_uni.items()},
                    })

    # Natural diagnostic panel displacement across all 6 depths (N1, N2, N0)
    for lay in all_layers:
        k_ext = w18_pt["extracted_layers"].index(lay)
        w_eff = readouts_by_layer[lay][0]
        for lname in ("N1", "N2", "N0"):
            H_l = w18_pt[lname][:, k_ext, :].float().numpy()
            w_use = w_eff if lname == "N1" else None
            if dname == "quasileak":
                yo = np.array([m["label"] for m in te_mo], dtype=int)
                yr = np.array([m["label"] for m in te_mr], dtype=int)
                for gtag, gm, asgn in [
                    ("natural_H2K", (yo == 1) & (yr == 0), -1.0),
                    ("natural_K2H", (yo == 0) & (yr == 1), +1.0),
                    ("natural_unchanged", yo == yr, 0.0),
                ]:
                    if not np.any(gm):
                        continue
                    s = _disp_stats(H_l[te_o[gm]], H_l[te_r[gm]], w_use, asgn)
                    svd_unc = _svd_top_k_energy(s["dh"], center=False)
                    svd_cen = _svd_top_k_energy(s["dh"], center=True)
                    rows.append({
                        "backbone": bkey, "dataset": dname, "panel_type": "natural",
                        "layer": lay, "is_primary_layer": (lay == prim_l),
                        "layout": lname, "transition_id": gtag, "cf_category": gtag, "subset_tag": "all_test",
                        "n_docs": int(gm.sum()), "target_unit": ("changed" if asgn != 0 else "unchanged"), "action_sign": asgn,
                        "tgt_d_l2_mean": round(s["d_l2_mean"], 6) if asgn != 0 else None,
                        "tgt_rel_d_mean": round(s["rel_d_mean"], 6) if asgn != 0 else None,
                        "tgt_cos_dist_mean": round(s["cos_dist_mean"], 6) if asgn != 0 else None,
                        "tgt_delta_logit_mean": round(s["delta_logit_mean"], 6) if (asgn != 0 and "delta_logit_mean" in s) else None,
                        "tgt_delta_logit_aligned": round(s["delta_logit_aligned_mean"], 6) if (asgn != 0 and "delta_logit_aligned_mean" in s) else None,
                        "tgt_norm_proj_aligned": round(s["norm_proj_aligned_mean"], 6) if (asgn != 0 and "norm_proj_aligned_mean" in s) else None,
                        "tgt_orth_resid_mean": round(s["orth_resid_mean"], 6) if (asgn != 0 and "orth_resid_mean" in s) else None,
                        "unaff_d_l2_mean": round(s["d_l2_mean"], 6) if asgn == 0 else None,
                        "unaff_rel_d_mean": round(s["rel_d_mean"], 6) if asgn == 0 else None,
                        "unaff_cos_dist_mean": round(s["cos_dist_mean"], 6) if asgn == 0 else None,
                        "unaff_delta_logit_abs": round(s["delta_logit_abs_mean"], 6) if (asgn == 0 and "delta_logit_abs_mean" in s) else None,
                        **{f"svd_unc_{k}": v for k, v in svd_unc.items()},
                        **{f"svd_cen_{k}": v for k, v in svd_cen.items()},
                    })
            else:
                s = _disp_stats(H_l[idx_b], H_l[idx_s], w_use, 0.0)
                svd_unc = _svd_top_k_energy(s["dh"], center=False)
                svd_cen = _svd_top_k_energy(s["dh"], center=True)
                rows.append({
                    "backbone": bkey, "dataset": dname, "panel_type": "natural",
                    "layer": lay, "is_primary_layer": (lay == prim_l),
                    "layout": lname, "transition_id": "natural_base_to_smoothed", "cf_category": "natural_paraphrase",
                    "subset_tag": "all_units", "n_docs": int(len(idx_b)), "target_unit": "paraphrase_unchanged", "action_sign": 0.0,
                    "unaff_d_l2_mean": round(s["d_l2_mean"], 6), "unaff_rel_d_mean": round(s["rel_d_mean"], 6),
                    "unaff_cos_dist_mean": round(s["cos_dist_mean"], 6),
                    "unaff_delta_logit_abs": round(s["delta_logit_abs_mean"], 6) if "delta_logit_abs_mean" in s else None,
                    **{f"svd_unc_{k}": v for k, v in svd_unc.items()},
                    **{f"svd_cen_{k}": v for k, v in svd_cen.items()},
                })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# E3.3 Relevance & Final Decision Response (Natural + Synthetic CF0–CF6, Score-Path Identity Audit)
# ----------------------------------------------------------------------------------------------------------------
def _fit_arm_and_predict_cf(
    arm_id: str, dname: str, pack: dict[str, Any], H_ns_all: np.ndarray, H_ns_pair: np.ndarray,
    cf_pt: dict, proto: dict, device: str,
) -> dict[str, Any]:
    """Fit arm on regular training/val split and evaluate on ALL 10 CF variants for both unit A and unit B."""
    sp = pack["splits"][0]  # QuasiLeak full train/val; Privasis fold-0 train/val (strictly reusing frozen regular setup)
    tr_i, va_i = sp["tr_i"], sp["va_i"]
    y_tr, y_va = sp["y_tr"], sp["y_va"]
    H_n0, H_n1, S_all = pack["H_n0"], pack["H_n1"], pack["S_all"]
    Act, Msk, Gapp, sc_ids = pack["Act"], pack["Msk"], pack["Gapp"], pack["scope_ids"]
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    opt_cfg = proto["optimization"]
    seeds = proto["seeds"]

    all_layers = cf_pt["all_layers"]
    mid_k = all_layers.index(int(cf_pt["primary_layer"]))
    n_docs, V, M_cf, D = cf_pt["S_v2"].shape
    S_cf = cf_pt["S_v2"].float().numpy()        # [N, V, M_cf, D]
    Act_cf = cf_pt["Act_v2"].numpy()            # [N, V, M_cf]
    Msk_cf = cf_pt["Msk_v2"].numpy()            # [N, V, M_cf]
    slot_map = cf_pt["Scope_slot_map"].numpy()  # [N, V, M_cf]
    N0_A = cf_pt["N0_A"][:, mid_k, :].float().numpy()  # [N, D]
    N0_B = cf_pt["N0_B"][:, mid_k, :].float().numpy()
    N1_A = cf_pt["N1_A"][:, :, mid_k, :].float().numpy()  # [N, V, D]
    N1_B = cf_pt["N1_B"][:, :, mid_k, :].float().numpy()
    NSa_A = cf_pt["NS_all_A"].float().numpy()             # [N, V, D]
    NSa_B = cf_pt["NS_all_B"].float().numpy()
    NSp_A_raw = cf_pt["NS_pair_A"].float().numpy()        # [N, <=8, D]
    NSp_B_raw = cf_pt["NS_pair_B"].float().numpy()

    # Map NS_pair slots to [N, V, M_cf, D]
    NSp_A = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
    NSp_B = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
    for di in range(n_docs):
        for vi in range(V):
            for j in range(M_cf):
                sl = int(slot_map[di, vi, j])
                if sl >= 0 and Msk_cf[di, vi, j]:
                    NSp_A[di, vi, j] = NSp_A_raw[di, sl]
                    NSp_B[di, vi, j] = NSp_B_raw[di, sl]

    # Flatten CF evaluation inputs to [2*N*V, ...] (first N*V = unit A, second N*V = unit B)
    NV = n_docs * V
    S_flat = np.concatenate([S_cf.reshape(NV, M_cf, D), S_cf.reshape(NV, M_cf, D)], axis=0)
    Act_flat = np.concatenate([Act_cf.reshape(NV, M_cf), Act_cf.reshape(NV, M_cf)], axis=0)
    Msk_flat = np.concatenate([Msk_cf.reshape(NV, M_cf), Msk_cf.reshape(NV, M_cf)], axis=0)

    def _unpack_2nv(probs_2nv, s_2nv, al_2nv, rl_2nv, thr):
        return {
            "pA": probs_2nv[:NV].reshape(n_docs, V), "pB": probs_2nv[NV:].reshape(n_docs, V),
            "sA": s_2nv[:NV].reshape(n_docs, V) if s_2nv is not None else None,
            "sB": s_2nv[NV:].reshape(n_docs, V) if s_2nv is not None else None,
            "alA": al_2nv[:NV].reshape(n_docs, V, M_cf) if al_2nv is not None else None,
            "alB": al_2nv[NV:].reshape(n_docs, V, M_cf) if al_2nv is not None else None,
            "rlA": rl_2nv[:NV].reshape(n_docs, V, M_cf) if rl_2nv is not None else None,
            "rlB": rl_2nv[NV:].reshape(n_docs, V, M_cf) if rl_2nv is not None else None,
            "thr": float(thr),
        }

    if arm_id == "N1_logreg":
        H_cf = np.concatenate([N1_A.reshape(NV, D), N1_B.reshape(NV, D)], axis=0)
        w_eff, b_eff, thr, _ = _fit_native_n1_linear_readout(H_n1[tr_i], y_tr, H_n1[va_i], y_va, c_grid, device)
        logits = H_cf.astype(np.float64) @ w_eff + b_eff
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        return _unpack_2nv(probs, logits, None, None, thr)

    if arm_id in ("R1_cos_raw", "R0_cos_hist", "NS_all_cos"):
        H_src = H_ns_all if arm_id == "NS_all_cos" else H_n0
        if arm_id == "NS_all_cos":
            H_cf = np.concatenate([NSa_A.reshape(NV, D), NSa_B.reshape(NV, D)], axis=0)
        else:
            H_cf = np.concatenate([np.repeat(N0_A[:, None, :], V, axis=1).reshape(NV, D), np.repeat(N0_B[:, None, :], V, axis=1).reshape(NV, D)], axis=0)

        if arm_id == "R0_cos_hist":
            ph = C19.FlexibleProjector("full", None, seed=21).fit(H_src[tr_i])
            ps = C19.FlexibleProjector("full", None, seed=21).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False)
            Htr_p, Hva_p, Hcf_p = ph.transform(H_src[tr_i]), ph.transform(H_src[va_i]), ph.transform(H_cf)
            Str_p, Sva_p, Scf_p = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_flat, Msk_flat)
        else:
            Htr_p, Hva_p, Hcf_p = H_src[tr_i], H_src[va_i], H_cf
            Str_p, Sva_p, Scf_p = S_all[tr_i], S_all[va_i], S_flat

        str_c, _ = C21.compute_cosine_matrix(Htr_p, Str_p, Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(Hva_p, Sva_p, Msk[va_i])
        scf_c, _ = C21.compute_cosine_matrix(Hcf_p, Scf_p, Msk_flat)
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        p_cf, s_cf, al_cf, rl_cf = C21.aggregate_similarity_to_probs(scf_c, Act_flat, Msk_flat, temp=tb)
        return _unpack_2nv(p_cf, s_cf, al_cf, rl_cf, thr)

    if arm_id == "NS_pair_cos":
        def _pcos(H3, S3, mk):
            hn = H3 / np.maximum(1e-8, np.linalg.norm(H3, axis=-1, keepdims=True))
            sn = S3 / np.maximum(1e-8, np.linalg.norm(S3, axis=-1, keepdims=True))
            return np.where(mk, np.sum(hn * sn, axis=-1), 0.0).astype(np.float32)
        H_cf = np.concatenate([NSp_A.reshape(NV, M_cf, D), NSp_B.reshape(NV, M_cf, D)], axis=0)
        str_c = _pcos(H_ns_pair[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c = _pcos(H_ns_pair[va_i], S_all[va_i], Msk[va_i])
        scf_c = _pcos(H_cf, S_flat, Msk_flat)
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        p_cf, s_cf, al_cf, rl_cf = C21.aggregate_similarity_to_probs(scf_c, Act_flat, Msk_flat, temp=tb)
        return _unpack_2nv(p_cf, s_cf, al_cf, rl_cf, thr)

    # Learned F3 variants (F3_256_sep_W/A, F3_full_W/A, NS_all_f3_W/A, NS_pair_f3_W/A)
    sup = "A" if arm_id.endswith("_A") else "W"
    if arm_id.startswith("NS_pair_f3"):
        mu_h = H_ns_pair[tr_i][Msk[tr_i]].mean(axis=0, keepdims=True)
        sd_h = np.maximum(1e-6, H_ns_pair[tr_i][Msk[tr_i]].std(axis=0, keepdims=True))
        Htr_p = np.where(Msk[tr_i][:, :, None], (H_ns_pair[tr_i] - mu_h) / sd_h, 0.0).astype(np.float32)
        Hva_p = np.where(Msk[va_i][:, :, None], (H_ns_pair[va_i] - mu_h) / sd_h, 0.0).astype(np.float32)
        H_cf_raw = np.concatenate([NSp_A.reshape(NV, M_cf, D), NSp_B.reshape(NV, M_cf, D)], axis=0)
        Hcf_p = np.where(Msk_flat[:, :, None], (H_cf_raw - mu_h) / sd_h, 0.0).astype(np.float32)
        ps = C19.FlexibleProjector("full", None, seed=21).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False)
        Str_p, Sva_p, Scf_p = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_flat, Msk_flat)
        class _PF3(nn.Module):
            def __init__(self):
                super().__init__()
                self.U_h = nn.Linear(D, 8, bias=False); self.U_k = nn.Linear(D, 8, bias=False)
                self.temp = nn.Parameter(torch.tensor(1.0)); self.b_R = nn.Parameter(torch.tensor(0.0))
            def forward_with_details(self, h, k_r, a, m):
                uh, uk = self.U_h(h), self.U_k(k_r)
                rl = ((uk * uh).sum(dim=-1) / math.sqrt(8.0)) * self.temp.clamp(0.1, 20.0) + self.b_R
                al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
                al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
                s = (al * a).sum(dim=-1)
                return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl, uh, uk
        res = E1_21._train_custom_readout(lambda _sd: _PF3(), Htr_p, Str_p, Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                                          Hva_p, Sva_p, Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                                          Hcf_p, Scf_p, Act_flat, Msk_flat, sup, seeds, opt_cfg, device)
    else:
        H_src = H_ns_all if arm_id.startswith("NS_all") else H_n0
        H_cf = (
            np.concatenate([NSa_A.reshape(NV, D), NSa_B.reshape(NV, D)], axis=0)
            if arm_id.startswith("NS_all")
            else np.concatenate([np.repeat(N0_A[:, None, :], V, axis=1).reshape(NV, D), np.repeat(N0_B[:, None, :], V, axis=1).reshape(NV, D)], axis=0)
        )
        pm, kr = ("pca", 256) if "256" in arm_id else ("full", None)
        ph = C19.FlexibleProjector(pm, kr, seed=21).fit(H_src[tr_i])
        ps = C19.FlexibleProjector(pm, kr, seed=21).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False)
        Htr_p, Hva_p, Hcf_p = ph.transform(H_src[tr_i]), ph.transform(H_src[va_i]), ph.transform(H_cf)
        Str_p, Sva_p, Scf_p = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_flat, Msk_flat)
        d_h, d_k = Htr_p.shape[1], Str_p.shape[2]
        class _F3W(nn.Module):
            def __init__(self):
                super().__init__()
                self.core = C19.FactorizedRelevanceF3(d_h, d_k, rank=8, mode="learned")
            def forward_with_details(self, h, k_r, a, m):
                pr, s, al, rl = self.core.forward_with_details(h, k_r, a, m)
                return pr, s, al, rl, self.core.U_h(h), self.core.U_k(k_r)
        res = E1_21._train_custom_readout(lambda _sd: _F3W(), Htr_p, Str_p, Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                                          Hva_p, Sva_p, Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                                          Hcf_p, Scf_p, Act_flat, Msk_flat, sup, seeds, opt_cfg, device)

    # Ensemble probs & rel_logits -> recompute exact alpha and s_signed from seed-averaged rel_logits?
    # Better: use seed 0 exact alpha & s for identity check, and ensemble probs for decision metrics!
    p_ens = np.mean(np.stack(res["probs"], axis=0), axis=0)
    rl_0 = res["rel_logits"][0]
    p_0, s_0, al_0, _ = C21.aggregate_similarity_to_probs(rl_0, Act_flat, Msk_flat, temp=1.0)
    return {
        **_unpack_2nv(p_ens, s_0, al_0, rl_0, float(np.median(res["thrs"]))),
        "pA_s0": p_0[:NV].reshape(n_docs, V), "pB_s0": p_0[NV:].reshape(n_docs, V),
    }


def run_e3_3_selectivity(
    bkey: str, dname: str, pack: dict[str, Any], H_ns_all: np.ndarray, H_ns_pair: np.ndarray,
    cf_pt: dict, pos_masks: dict[str, np.ndarray], proto: dict, device: str, pred_dir: Path,
) -> tuple[list[dict], list[dict]]:
    sel_rows: list[dict] = []
    audit_rows: list[dict] = []

    variants = cf_pt["variants"]
    v2i = {v: i for i, v in enumerate(variants)}
    Act_cf = cf_pt["Act_v2"].numpy()
    Msk_cf = cf_pt["Msk_v2"].numpy()
    Gapp_A = cf_pt["Gapp_A"].numpy()
    Gapp_B = cf_pt["Gapp_B"].numpy()
    clean_doc = pos_masks["clean_doc"]
    prim_l = int(cf_pt["primary_layer"])

    arms_e3 = [
        "N1_logreg", "R1_cos_raw", "R0_cos_hist",
        "F3_256_sep_W", "F3_256_sep_A", "F3_full_W", "F3_full_A",
        "NS_all_cos", "NS_all_f3_W", "NS_all_f3_A",
        "NS_pair_cos", "NS_pair_f3_W", "NS_pair_f3_A",
    ]

    for arm_id in arms_e3:
        out = _fit_arm_and_predict_cf(arm_id, dname, pack, H_ns_all, H_ns_pair, cf_pt, proto, device)
        pA, pB, thr = out["pA"], out["pB"], out["thr"]
        lA, lB = _prob_to_logit(pA), _prob_to_logit(pB)
        sA, sB, alA, alB, rlA, rlB = out["sA"], out["sB"], out["alA"], out["alB"], out["rlA"], out["rlB"]

        # Save per-doc synthetic drift arrays for fig5 & bootstrap!
        i_hh, i_hk, i_kh, i_kk = v2i["HH"], v2i["HK"], v2i["KH"], v2i["KK"]
        i_rep, i_para, i_irr, i_reord, i_neut = v2i["HK_repeat"], v2i["HK_para"], v2i["HK_irrel"], v2i["HK_reorder"], v2i["HK_neutral_edit"]

        np.savez_compressed(
            pred_dir / f"{bkey}__{dname}__e3_cf_{arm_id}.npz",
            pA=pA.astype(np.float32), pB=pB.astype(np.float32), thr=np.array([thr], dtype=np.float32),
            clean_doc=clean_doc,
        )

        # Score-path algebraic identity audit (for factorized arms where s = sum(alpha * a))
        if alA is not None and sA is not None:
            # CF1 HH -> HK: target B flips +1 -> -1, check Δs_obs vs Σ α_j Δa_j (using HH alpha)
            ds_obs_B = sB[clean_doc, i_hk] - sB[clean_doc, i_hh]
            da_cf1 = Act_cf[clean_doc, i_hk] - Act_cf[clean_doc, i_hh]
            ds_pred_B = np.sum(alB[clean_doc, i_hh] * da_cf1, axis=-1)
            al_l1_cf1 = np.sum(np.abs(alB[clean_doc, i_hk] - alB[clean_doc, i_hh]), axis=-1)
            # CF4 HK -> HK_irrel: existing 2-rule raw logit drift vs post-softmax weight change & new rule mass
            rl_diff_cf4 = np.max(np.abs(rlA[clean_doc, i_irr, :2] - rlA[clean_doc, i_hk, :2]), axis=-1)
            al_drop_cf4 = np.sum(alA[clean_doc, i_hk, :2] - alA[clean_doc, i_irr, :2], axis=-1)
            irr_mass_cf4 = alA[clean_doc, i_irr, 2]
            audit_rows.append({
                "backbone": bkey, "dataset": dname, "arm_id": arm_id, "n_clean": int(clean_doc.sum()),
                "cf1_action_identity_max_abs_err": round(float(np.max(np.abs(ds_obs_B - ds_pred_B))), 8),
                "cf1_action_identity_mean_abs_err": round(float(np.mean(np.abs(ds_obs_B - ds_pred_B))), 8),
                "cf1_alpha_l1_max": round(float(np.max(al_l1_cf1)), 8),
                "cf4_existing_logit_max_abs_diff": round(float(np.max(rl_diff_cf4)), 8),
                "cf4_existing_mass_drop_mean": round(float(np.mean(al_drop_cf4)), 6),
                "cf4_irrel_rule_mass_mean": round(float(np.mean(irr_mass_cf4)), 6),
                "cf0_repeat_max_abs_prob_diff": round(float(np.max(np.abs(pA[clean_doc, i_rep] - pA[clean_doc, i_hk]))), 8),
            })
        else:
            audit_rows.append({
                "backbone": bkey, "dataset": dname, "arm_id": arm_id, "n_clean": int(clean_doc.sum()),
                "score_path_type": "native_linear_n1_no_explicit_alpha",
                "cf0_repeat_max_abs_prob_diff": round(float(np.max(np.abs(pA[clean_doc, i_rep] - pA[clean_doc, i_hk]))), 8),
            })

        # Compute comprehensive synthetic selectivity metrics across clean_doc & pos_matched_clean
        for sub_tag, sm in [("all_clean", clean_doc), ("pos_matched_HK_KH", clean_doc & pos_masks["KH"])]:
            if int(sm.sum()) < 5:
                continue
            # CF1 single-rule flips (4 transitions: 2 H->K [HH->HK on B, HH->KH on A], 2 K->H [KK->HK on A, KK->KH on B])
            h2k_t_bc, h2k_t_rf, h2k_u_st, h2k_u_bc = [], [], [], []
            h2k_dt_p, h2k_du_p, h2k_dt_l, h2k_du_l = [], [], [], []
            k2h_t_bc, k2h_t_rf, k2h_u_st, k2h_u_bc = [], [], [], []
            k2h_dt_p, k2h_du_p, k2h_dt_l, k2h_du_l = [], [], [], []

            for v0, v1, tgt_is_A, is_h2k in [(i_hh, i_hk, False, True), (i_hh, i_kh, True, True), (i_kk, i_hk, True, False), (i_kk, i_kh, False, False)]:
                pt0 = pA[sm, v0] if tgt_is_A else pB[sm, v0]
                pt1 = pA[sm, v1] if tgt_is_A else pB[sm, v1]
                pu0 = pB[sm, v0] if tgt_is_A else pA[sm, v0]
                pu1 = pB[sm, v1] if tgt_is_A else pA[sm, v1]
                lt0 = lA[sm, v0] if tgt_is_A else lB[sm, v0]
                lt1 = lA[sm, v1] if tgt_is_A else lB[sm, v1]
                lu0 = lB[sm, v0] if tgt_is_A else lA[sm, v0]
                lu1 = lB[sm, v1] if tgt_is_A else lA[sm, v1]

                yt0, yt1 = (1, 0) if is_h2k else (0, 1)
                yu = 1 if v0 == i_hh else 0
                pred_t0, pred_t1 = (pt0 >= thr).astype(int), (pt1 >= thr).astype(int)
                pred_u0, pred_u1 = (pu0 >= thr).astype(int), (pu1 >= thr).astype(int)

                t_bc = (pred_t0 == yt0) & (pred_t1 == yt1)
                t_rf = (pred_t0 != pred_t1)
                u_st = (pred_u0 == pred_u1)
                u_bc = (pred_u0 == yu) & (pred_u1 == yu)

                sgn = -1.0 if is_h2k else +1.0
                dt_p = sgn * (pt1 - pt0)
                du_p_same = sgn * (pu1 - pu0)
                dt_l = sgn * (lt1 - lt0)
                du_l_same = sgn * (lu1 - lu0)

                if is_h2k:
                    h2k_t_bc.append(t_bc); h2k_t_rf.append(t_rf); h2k_u_st.append(u_st); h2k_u_bc.append(u_bc)
                    h2k_dt_p.append(dt_p); h2k_du_p.append(du_p_same); h2k_dt_l.append(dt_l); h2k_du_l.append(du_l_same)
                else:
                    k2h_t_bc.append(t_bc); k2h_t_rf.append(t_rf); k2h_u_st.append(u_st); k2h_u_bc.append(u_bc)
                    k2h_dt_p.append(dt_p); k2h_du_p.append(du_p_same); k2h_dt_l.append(dt_l); k2h_du_l.append(du_l_same)

            all_t_bc = np.concatenate(h2k_t_bc + k2h_t_bc)
            all_t_rf = np.concatenate(h2k_t_rf + k2h_t_rf)
            all_u_st = np.concatenate(h2k_u_st + k2h_u_st)
            all_u_bc = np.concatenate(h2k_u_bc + k2h_u_bc)
            all_dt_p = np.concatenate(h2k_dt_p + k2h_dt_p)
            all_du_p = np.concatenate(h2k_du_p + k2h_du_p)
            all_dt_l = np.concatenate(h2k_dt_l + k2h_dt_l)
            all_du_l = np.concatenate(h2k_du_l + k2h_du_l)

            # CF2 swap (HK -> KH): A goes 1->0, B goes 0->1
            pA_hk, pA_kh = (pA[sm, i_hk] >= thr).astype(int), (pA[sm, i_kh] >= thr).astype(int)
            pB_hk, pB_kh = (pB[sm, i_hk] >= thr).astype(int), (pB[sm, i_kh] >= thr).astype(int)
            swap_both_ok = float(np.mean((pA_hk == 1) & (pA_kh == 0) & (pB_hk == 0) & (pB_kh == 1)))

            # Invariance edits relative to HK (CF3 para, CF4 irrel, CF5 reorder, CF6 neutral)
            def _inv_metrics(v_cmp):
                pa_c, pb_c = (pA[sm, v_cmp] >= thr).astype(int), (pB[sm, v_cmp] >= thr).astype(int)
                stab = 0.5 * (float(np.mean(pa_c == pA_hk)) + float(np.mean(pb_c == pB_hk)))
                bc = 0.5 * (float(np.mean((pA_hk == 1) & (pa_c == 1))) + float(np.mean((pB_hk == 0) & (pb_c == 0))))
                dp = 0.5 * (float(np.mean(np.abs(pA[sm, v_cmp] - pA[sm, i_hk]))) + float(np.mean(np.abs(pB[sm, v_cmp] - pB[sm, i_hk]))))
                dl = 0.5 * (float(np.mean(np.abs(lA[sm, v_cmp] - lA[sm, i_hk]))) + float(np.mean(np.abs(lB[sm, v_cmp] - lB[sm, i_hk]))))
                return stab, bc, dp, dl

            c3_st, c3_bc, c3_dp, c3_dl = _inv_metrics(i_para)
            c4_st, c4_bc, c4_dp, c4_dl = _inv_metrics(i_irr)
            c5_st, c5_bc, c5_dp, c5_dl = _inv_metrics(i_reord)
            c6_st, c6_bc, c6_dp, c6_dl = _inv_metrics(i_neut)

            # Relevance L1 change & rank change on CF3, CF4, CF5
            rel_l1_c3 = float(np.mean(np.sum(np.abs(alA[sm, i_para] - alA[sm, i_hk]), axis=-1))) if alA is not None else None
            rel_l1_c4 = float(np.mean(np.sum(np.abs(alA[sm, i_irr] - alA[sm, i_hk]), axis=-1))) if alA is not None else None
            irr_mass = float(np.mean(alA[sm, i_irr, 2])) if alA is not None else None
            exist_drop = float(np.mean(np.sum(alA[sm, i_hk, :2] - alA[sm, i_irr, :2], axis=-1))) if alA is not None else None

            # Applicable rule rank change CF4 (HK -> HK_irrel)
            rank_chg_c4 = None
            if rlA is not None:
                rch = []
                for di_loc in np.where(sm)[0]:
                    ga = np.where((Gapp_A[di_loc, i_hk] > 0.5) & Msk_cf[di_loc, i_hk])[0]
                    if len(ga) > 0:
                        r0 = int(np.where(np.argsort(-rlA[di_loc, i_hk, :2]) == ga[0])[0][0])
                        r1 = int(np.where(np.argsort(-rlA[di_loc, i_irr, :3]) == ga[0])[0][0])
                        rch.append(float(r1 - r0))
                rank_chg_c4 = float(np.mean(rch)) if rch else None

            sel_rows.append({
                "backbone": bkey, "dataset": dname, "layer": prim_l,
                "panel_type": "synthetic_cf", "subset_tag": sub_tag, "arm_id": arm_id,
                "n_docs": int(sm.sum()), "n_cf1_transitions": int(len(all_t_bc)),
                "cf0_repeat_max_abs_prob": round(float(np.max(np.abs(pA[sm, i_rep] - pA[sm, i_hk]))), 8),
                "cf1_target_both_correct": round(float(all_t_bc.mean()), 6),
                "cf1_target_raw_flip": round(float(all_t_rf.mean()), 6),
                "cf1_h2k_both_correct": round(float(np.concatenate(h2k_t_bc).mean()), 6),
                "cf1_k2h_both_correct": round(float(np.concatenate(k2h_t_bc).mean()), 6),
                "cf1_unaff_stability": round(float(all_u_st.mean()), 6),
                "cf1_unaff_both_correct": round(float(all_u_bc.mean()), 6),
                "cf1_tgt_delta_prob_aligned": round(float(all_dt_p.mean()), 6),
                "cf1_unaff_abs_delta_prob": round(float(np.abs(all_du_p).mean()), 6),
                "cf1_did_same_dir_prob": round(float((all_dt_p - all_du_p).mean()), 6),
                "cf1_did_abs_unaff_prob": round(float((all_dt_p - np.abs(all_du_p)).mean()), 6),
                "cf1_tgt_delta_logit_aligned": round(float(all_dt_l.mean()), 6),
                "cf1_unaff_abs_delta_logit": round(float(np.abs(all_du_l).mean()), 6),
                "cf1_did_same_dir_logit": round(float((all_dt_l - all_du_l).mean()), 6),
                "cf1_did_abs_unaff_logit": round(float((all_dt_l - np.abs(all_du_l)).mean()), 6),
                "cf2_swap_both_correct": round(swap_both_ok, 6),
                "cf3_para_flip": round(1.0 - c3_st, 6), "cf3_para_both_correct": round(c3_bc, 6), "cf3_para_abs_dprob": round(c3_dp, 6),
                "cf4_irrel_stability": round(c4_st, 6), "cf4_irrel_both_correct": round(c4_bc, 6), "cf4_irrel_abs_dprob": round(c4_dp, 6),
                "cf5_reorder_stability": round(c5_st, 6), "cf5_reorder_both_correct": round(c5_bc, 6), "cf5_reorder_abs_dprob": round(c5_dp, 6),
                "cf6_neutral_stability": round(c6_st, 6), "cf6_neutral_both_correct": round(c6_bc, 6), "cf6_neutral_abs_dprob": round(c6_dp, 6),
                "rel_l1_cf3_para": round(rel_l1_c3, 6) if rel_l1_c3 is not None else None,
                "rel_l1_cf4_irrel": round(rel_l1_c4, 6) if rel_l1_c4 is not None else None,
                "cf4_irrel_rule_mass": round(irr_mass, 6) if irr_mass is not None else None,
                "cf4_existing_mass_drop": round(exist_drop, 6) if exist_drop is not None else None,
                "cf4_gold_rule_rank_change": round(rank_chg_c4, 6) if rank_chg_c4 is not None else None,
            })

    # Natural diagnostic panel selectivity metrics (loaded directly from E1/E2 saved regular predictions!)
    e1_pred_dir = WS / proto["runs_dir"] / "predictions" / "e1"
    nat_arm_files = {
        "N1_logreg": f"{bkey}__{dname}__e1_logreg_N1_full.npz",
        "R1_cos_raw": f"{bkey}__{dname}__e1_R1_raw_cos.npz",
        "R0_cos_hist": f"{bkey}__{dname}__e1_R0_hist_Q0_cos.npz",
        "F3_256_sep_W": f"{bkey}__{dname}__e1_L3_f3_256_sep_W.npz",
        "F3_256_sep_A": f"{bkey}__{dname}__e1_L3_f3_256_sep_A.npz",
        "F3_full_W": f"{bkey}__{dname}__e1_L3_f3_full_W.npz",
        "F3_full_A": f"{bkey}__{dname}__e1_L3_f3_full_A.npz",
        "NS_all_cos": f"{bkey}__{dname}__e1_match_NS_all_S_cos.npz",
        "NS_all_f3_W": f"{bkey}__{dname}__e1_match_NS_all_S_f3_full_W.npz",
        "NS_all_f3_A": f"{bkey}__{dname}__e1_match_NS_all_S_f3_full_A.npz",
        "NS_pair_cos": f"{bkey}__{dname}__e1_match_NS_pair_S_cos.npz",
        "NS_pair_f3_W": f"{bkey}__{dname}__e1_match_NS_pair_S_f3_full_W.npz",
        "NS_pair_f3_A": f"{bkey}__{dname}__e1_match_NS_pair_S_f3_full_A.npz",
    }
    for arm_id, fname in nat_arm_files.items():
        fp = e1_pred_dir / fname
        if not fp.exists():
            continue
        z = np.load(fp)
        probs = z["probs"].astype(np.float64)
        thr = float(z["thr"][0])
        logits = _prob_to_logit(probs)
        n_half = len(probs) // 2
        p0, p1 = probs[:n_half], probs[n_half:]
        l0, l1 = logits[:n_half], logits[n_half:]

        if dname == "quasileak":
            te_mo = pack["eval_meta_pack"]["te_mo"]
            te_mr = pack["eval_meta_pack"]["te_mr"]
            yo = np.array([m["label"] for m in te_mo], dtype=int)
            yr = np.array([m["label"] for m in te_mr], dtype=int)
            pr0, pr1 = (p0 >= thr).astype(int), (p1 >= thr).astype(int)
            chg = yo != yr
            unc = ~chg
            h2k = (yo == 1) & (yr == 0)
            k2h = (yo == 0) & (yr == 1)
            sgn_chg = np.where(yr > yo, +1.0, -1.0)
            dt_p = sgn_chg[chg] * (p1[chg] - p0[chg])
            dt_l = sgn_chg[chg] * (l1[chg] - l0[chg])
            du_p = np.abs(p1[unc] - p0[unc])
            du_l = np.abs(l1[unc] - l0[unc])

            # Within-doc DiD on docs containing BOTH changed and unchanged units
            by_d = collections.defaultdict(list)
            for idx_u, m in enumerate(te_mo):
                by_d[m["doc_id"]].append(idx_u)
            did_p_l, did_l_l = [], []
            for d_idxs in by_d.values():
                ci = [i for i in d_idxs if chg[i]]
                ui = [i for i in d_idxs if unc[i]]
                if ci and ui:
                    did_p_l.append(float(np.mean([sgn_chg[i] * (p1[i] - p0[i]) for i in ci])) - float(np.mean([abs(p1[i] - p0[i]) for i in ui])))
                    did_l_l.append(float(np.mean([sgn_chg[i] * (l1[i] - l0[i]) for i in ci])) - float(np.mean([abs(l1[i] - l0[i]) for i in ui])))

            sel_rows.append({
                "backbone": bkey, "dataset": dname, "layer": prim_l,
                "panel_type": "natural", "subset_tag": "all_test", "arm_id": arm_id,
                "n_docs": int(len(by_d)), "n_cf1_transitions": int(chg.sum()),
                "cf1_target_both_correct": round(float(np.mean((pr0[chg] == yo[chg]) & (pr1[chg] == yr[chg]))), 6),
                "cf1_target_raw_flip": round(float(np.mean(pr0[chg] != pr1[chg])), 6),
                "cf1_h2k_both_correct": round(float(np.mean((pr0[h2k] == 1) & (pr1[h2k] == 0))), 6) if np.any(h2k) else None,
                "cf1_k2h_both_correct": round(float(np.mean((pr0[k2h] == 0) & (pr1[k2h] == 1))), 6) if np.any(k2h) else None,
                "cf1_unaff_stability": round(float(np.mean(pr0[unc] == pr1[unc])), 6),
                "cf1_unaff_both_correct": round(float(np.mean((pr0[unc] == yo[unc]) & (pr1[unc] == yr[unc]))), 6),
                "cf1_tgt_delta_prob_aligned": round(float(dt_p.mean()), 6),
                "cf1_unaff_abs_delta_prob": round(float(du_p.mean()), 6),
                "cf1_did_abs_unaff_prob": round(float(np.mean(did_p_l)), 6) if did_p_l else None,
                "cf1_tgt_delta_logit_aligned": round(float(dt_l.mean()), 6),
                "cf1_unaff_abs_delta_logit": round(float(du_l.mean()), 6),
                "cf1_did_abs_unaff_logit": round(float(np.mean(did_l_l)), 6) if did_l_l else None,
            })
        else:
            mb = pack["eval_meta_pack"]["mb"]
            yu = np.array([m["label"] for m in mb], dtype=int)
            pr0, pr1 = (p0 >= thr).astype(int), (p1 >= thr).astype(int)
            sel_rows.append({
                "backbone": bkey, "dataset": dname, "layer": prim_l,
                "panel_type": "natural", "subset_tag": "all_units_paraphrase", "arm_id": arm_id,
                "n_docs": len({m["doc_id"] for m in mb}), "n_cf1_transitions": 0,
                "cf3_para_flip": round(float(np.mean(pr0 != pr1)), 6),
                "cf3_para_both_correct": round(float(np.mean((pr0 == yu) & (pr1 == yu))), 6),
                "cf3_para_abs_dprob": round(float(np.mean(np.abs(p1 - p0))), 6),
                "cf1_unaff_abs_delta_logit": round(float(np.mean(np.abs(l1 - l0))), 6),
            })

    return sel_rows, audit_rows


# ----------------------------------------------------------------------------------------------------------------
# E3.4 Training-Only Counterfactual Geometry Direction Transfer
# ----------------------------------------------------------------------------------------------------------------
def run_e3_4_direction_transfer(bkey: str, dname: str, w18_pt: dict, proto: dict) -> list[dict]:
    rows: list[dict] = []
    prim_l = int(proto["backbones"][bkey]["primary_layer"])
    k_ext = w18_pt["extracted_layers"].index(prim_l)
    H_n1 = w18_pt["N1"][:, k_ext, :].float().numpy()
    meta = w18_pt["meta"]

    def _eval_subspace(DH_tr_signed: np.ndarray, DH_te_raw: np.ndarray, y_dir_te: np.ndarray | None,
                       center: bool, method: str, regime: str, fold_lbl: str, disp_type: str, is_oracle: bool,
                       seed: int = 21):
        """Fit mean direction + top-k SVD (k=1,4,8,16) on DH_tr_signed and evaluate on DH_te_raw."""
        Xtr = DH_tr_signed.astype(np.float64)
        Xte = DH_te_raw.astype(np.float64)
        if len(Xtr) < 4 or len(Xte) < 4:
            return
        D = Xtr.shape[1]
        if method == "label_permuted_ctrl":
            rng = np.random.default_rng(seed)
            signs = rng.choice([-1.0, 1.0], size=(len(Xtr), 1))
            Xtr = Xtr * signs

        if center:
            mu = Xtr.mean(axis=0, keepdims=True)
            Xtr_svd = Xtr - mu
            Xte_svd = Xte - mu
        else:
            Xtr_svd = Xtr
            Xte_svd = Xte

        if method == "random_orthonormal_ctrl":
            rng = np.random.default_rng(seed)
            G = rng.standard_normal((D, 16))
            Q, _ = np.linalg.qr(G, mode="reduced")
            d_mean = Q[:, 0]
            Vt = Q.T
        else:
            dm = Xtr.mean(axis=0)
            d_mean = dm / max(1e-12, float(np.linalg.norm(dm)))
            _, _, Vt = np.linalg.svd(Xtr_svd, full_matrices=False)

        # Sign-aligned cosine on test (if y_dir_te in {-1, +1} exists, align test displacement to +1)
        Xte_aligned = Xte * y_dir_te[:, None] if y_dir_te is not None else Xte
        cos_vals = (Xte_aligned @ d_mean) / np.maximum(1e-8, np.linalg.norm(Xte_aligned, axis=1))
        # Signed decision AUROC predicting y_dir_te == +1 vs -1 from raw projection Xte @ d_mean
        au_dir = None
        if y_dir_te is not None and len(np.unique(y_dir_te)) == 2:
            au_dir = float(roc_auc_score((y_dir_te > 0).astype(int), Xte @ d_mean))

        tot_e = float(np.sum(Xte_svd ** 2))
        ek = {}
        for k in (1, 4, 8, 16):
            ka = min(k, Vt.shape[0])
            Vk = Vt[:ka].T
            ek[f"explained_energy_k{k}"] = round(float(np.sum((Xte_svd @ Vk) ** 2) / max(1e-18, tot_e)), 6)

        rows.append({
            "backbone": bkey, "dataset": dname, "layer": prim_l,
            "displacement_type": disp_type, "regime": regime, "fold": fold_lbl,
            "method": method, "centering": ("centered" if center else "uncentered"),
            "is_oracle": is_oracle, "status": "COMPLETED",
            "n_train_pairs": int(len(Xtr)), "n_test_pairs": int(len(Xte)),
            "mean_aligned_cos": round(float(cos_vals.mean()), 6),
            "signed_flip_auroc": round(au_dir, 6) if au_dir is not None else None,
            **ek,
        })

    if dname == "quasileak":
        tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        ytr_o = np.array([m["label"] for m in tr_mo], dtype=int); ytr_r = np.array([m["label"] for m in tr_mr], dtype=int)
        yte_o = np.array([m["label"] for m in te_mo], dtype=int); yte_r = np.array([m["label"] for m in te_mr], dtype=int)
        chg_tr = ytr_o != ytr_r
        chg_te = yte_o != yte_r
        dir_tr = np.where(ytr_r > ytr_o, +1.0, -1.0)
        dir_te = np.where(yte_r > yte_o, +1.0, -1.0)
        DH_tr_raw = H_n1[tr_r] - H_n1[tr_o]
        DH_te_raw = H_n1[te_r] - H_n1[te_o]

        # 1. REG (all training action flips -> all test action flips)
        DH_tr_s = DH_tr_raw[chg_tr] * dir_tr[chg_tr, None]
        for cent in (False, True):
            for meth in ("global_train_dir", "random_orthonormal_ctrl", "label_permuted_ctrl"):
                _eval_subspace(DH_tr_s, DH_te_raw[chg_te], dir_te[chg_te], cent, meth, "REG", "ALL", "natural_action_flip", False)

        # Train-family-specific on REG (for each attribute family, fit on train flips of that family, eval on test flips of same family)
        all_attrs = sorted({m["attr"] for m in te_mo})
        for attr in all_attrs:
            m_tr_a = chg_tr & np.array([m["attr"] == attr for m in tr_mo])
            m_te_a = chg_te & np.array([m["attr"] == attr for m in te_mo])
            _eval_subspace(DH_tr_raw[m_tr_a] * dir_tr[m_tr_a, None], DH_te_raw[m_te_a], dir_te[m_te_a], False, "train_family_specific", "REG", attr, "natural_action_flip", False)

        # 2. U-DOC leave-two-family-out folds (global_train_dir, controls, AND explicitly labeled ORACLE_FAMILY_REF)
        for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
            hset = set(held)
            tr_hd = {m["doc_id"] for m in tr_mo if m["attr"] in hset}
            m_tr_ud = chg_tr & np.array([m["doc_id"] not in tr_hd for m in tr_mo])
            m_te_f = chg_te & np.array([m["attr"] in hset for m in te_mo])
            DH_ud_s = DH_tr_raw[m_tr_ud] * dir_tr[m_tr_ud, None]
            flbl = f"fold{fi}_{'+'.join(held)}"
            for cent in (False, True):
                for meth in ("global_train_dir", "random_orthonormal_ctrl", "label_permuted_ctrl"):
                    _eval_subspace(DH_ud_s, DH_te_raw[m_te_f], dir_te[m_te_f], cent, meth, "U-DOC", flbl, "natural_action_flip", False, seed=21 + fi)
            # Explicitly labeled ORACLE_FAMILY_REF (fitted on held-family train pairs, unavailable in true unseen transfer!)
            m_tr_orac = chg_tr & np.array([m["attr"] in hset for m in tr_mo])
            _eval_subspace(DH_tr_raw[m_tr_orac] * dir_tr[m_tr_orac, None], DH_te_raw[m_te_f], dir_te[m_te_f], False, "ORACLE_FAMILY_REF", "U-DOC", flbl, "natural_action_flip", True)

    else:
        # Privasis: no natural action flips -> log UNSUPPORTED_LABEL explicitly, plus paraphrase displacement subspace transfer!
        rows.append({
            "backbone": bkey, "dataset": dname, "layer": prim_l,
            "displacement_type": "natural_action_flip", "regime": "REG", "fold": "ALL",
            "method": "ALL", "centering": "NA", "is_oracle": False, "status": "UNSUPPORTED_LABEL",
            "n_train_pairs": 0, "n_test_pairs": 0,
        })
        idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        folds_u = np.array([m["fold"] for m in mb], dtype=int)
        DH_para = H_n1[idx_s] - H_n1[idx_b]
        tr_m = folds_u != 0
        te_m = folds_u == 0
        for cent in (False, True):
            for meth in ("global_train_dir", "random_orthonormal_ctrl"):
                _eval_subspace(DH_para[tr_m], DH_para[te_m], None, cent, meth, "REG_fold0", "ALL", "paraphrase_base_to_smoothed", False)

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--backbone", choices=["B1", "B2"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    shard_dir = WS / proto["runs_dir"] / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = WS / proto["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        keys = ["alignment", "displacement", "selectivity", "direction_transfer"]
        merged = {k: [] for k in keys}
        audits = []
        for bkey in ("B1", "B2"):
            sp = shard_dir / f"e3_{bkey}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                for k in keys:
                    merged[k].extend(d.get(k, []))
                audits.extend(d.get("scorepath_audit", []))
        E1_21.write_csv_rows(out_dir / "counterfactual_alignment.csv", merged["alignment"])
        E1_21.write_csv_rows(out_dir / "state_displacement.csv", merged["displacement"])
        E1_21.write_csv_rows(out_dir / "selectivity_metrics.csv", merged["selectivity"])
        E1_21.write_csv_rows(out_dir / "direction_transfer.csv", merged["direction_transfer"])
        C21.write_jsonl(out_dir / "scorepath_audit.jsonl", audits)
        print(f"[W21 E3 Merge] Wrote E3 artifacts under {out_dir}: " + ", ".join(f"{k}={len(merged[k])}" for k in keys) + f", audits={len(audits)}", flush=True)
        return

    assert args.backbone in ("B1", "B2"), "--backbone required unless --merge"
    t0 = time.time()
    bkey = args.backbone
    prim_l = int(proto["backbones"][bkey]["primary_layer"])
    pred_dir = WS / proto["runs_dir"] / "predictions" / "e3"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    cf_all = C18.load_jsonl(WS / proto["repo_data_dir"] / "counterfactual_manifest.jsonl")
    all_align, all_disp, all_sel, all_audit, all_dtr = [], [], [], [], []

    for dname in ("quasileak", "privasis"):
        print(f"[W21 E3/{bkey}/{dname}] Loading W18 + W21 CF caches...", flush=True)
        pack = E1_21.load_dataset_splits(WS, proto, bkey, dname, prim_l)
        cf_pt = torch.load(WS / proto["runs_dir"] / "features" / f"{bkey}__{dname}__cf_w21.pt", map_location="cpu", weights_only=False)
        ns_all_pt = torch.load(WS / proto["datasets"][dname]["w20_ns_all_cache"].format(backbone=bkey, layer=prim_l), map_location="cpu", weights_only=False)
        H_ns_all = ns_all_pt["NS_all"][:, ns_all_pt["layers_1idx"].index(prim_l), :].float().numpy()
        H_ns_pair, _ = E1_21._load_ns_pair_3d(WS, proto, bkey, dname, pack)
        cf_recs = [r for r in cf_all if r["dataset"] == dname]

        print(f"[W21 E3.1/{bkey}/{dname}] Alignment & parser v2 audit...", flush=True)
        al_r, pos_m = run_e3_1_alignment(bkey, dname, cf_pt, cf_recs)
        all_align.extend(al_r)

        print(f"[W21 E3.2/{bkey}/{dname}] Layerwise FP32 state displacement (6 layers)...", flush=True)
        dp_r = run_e3_2_state_displacement(bkey, dname, cf_pt, pack["w18"], pos_m, proto, args.device)
        all_disp.extend(dp_r)

        print(f"[W21 E3.3/{bkey}/{dname}] Selectivity & score-path audit...", flush=True)
        sl_r, au_r = run_e3_3_selectivity(bkey, dname, pack, H_ns_all, H_ns_pair, cf_pt, pos_m, proto, args.device, pred_dir)
        all_sel.extend(sl_r); all_audit.extend(au_r)

        print(f"[W21 E3.4/{bkey}/{dname}] Counterfactual direction transfer...", flush=True)
        dt_r = run_e3_4_direction_transfer(bkey, dname, pack["w18"], proto)
        all_dtr.extend(dt_r)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C21.write_json(shard_dir / f"e3_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "alignment": all_align, "displacement": all_disp,
        "selectivity": all_sel, "scorepath_audit": all_audit,
        "direction_transfer": all_dtr,
    })
    print(f"[W21 E3/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | rows: align={len(all_align)} disp={len(all_disp)} sel={len(all_sel)} dtr={len(all_dtr)}", flush=True)


if __name__ == "__main__":
    main()
