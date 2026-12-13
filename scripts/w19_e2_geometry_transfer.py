"""Week 19 Step E2 — Native Geometry Controls, Subspace/G9 Transfer, Ambient Principal Angles, & Conditional Native Transforms.

Produces:
  native_geometry_controls.csv  (E2.1: raw/centered/row-normalized/winsorized/top-coord-removed SVD, quantiles, subspace probes)
  e2_geom_details.json          (SVD spectra & norm quantile arrays for Fig 2 + ambient principal angles)
  rank_transfer_metrics.csv     (E2.2: G3/G9/G1/CTRL-MLP rank sweeps across regular, unseen-unit, strict-doc-excl, frozen-basis transfer)
  native_transform_fits.csv     (E2.3: global + conditional h'=h+f(h,q_before,q_after) transforms with fixed-probe score response)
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
import yaml
from scipy.linalg import orthogonal_procrustes, svd as scipy_svd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e1_compression as E1  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Helpers: SVD, Effective Rank, Principal Angles, CKA, Gram diff
# ----------------------------------------------------------------------------------------------------------------
def effective_rank_from_svals(s: np.ndarray) -> float:
    e = (s.astype(np.float64) ** 2)
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 0.0
    p = e / tot
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def safe_svd(M: np.ndarray, full_matrices: bool = False):
    M64 = np.nan_to_num(M.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        return np.linalg.svd(M64, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        return scipy_svd(M64, full_matrices=full_matrices, lapack_driver="gesvd")


def svd_energy_metrics(D_tr: np.ndarray, D_te: np.ndarray, ranks: list[int]) -> dict[str, Any]:
    """Fit right-singular basis on D_tr and measure held-out squared-energy capture on D_te."""
    if len(D_tr) < 2 or len(D_te) < 2:
        return {"tr_eff_rank": None, "te_eff_rank": None, "te_total_energy": 0.0, "energy_by_rank": {}}
    tr_tot = float(np.sum(D_tr.astype(np.float64) ** 2))
    te_tot = float(np.sum(D_te.astype(np.float64) ** 2))
    if tr_tot <= 1e-18 or te_tot <= 1e-18:
        return {"tr_eff_rank": 0.0, "te_eff_rank": 0.0, "te_total_energy": te_tot, "energy_by_rank": {r: None for r in ranks},
                "svals_tr_top32": [], "svals_te_top32": []}
    _, s_tr, Vt = safe_svd(D_tr, full_matrices=False)
    _, s_te, _ = safe_svd(D_te, full_matrices=False)
    out_r = {}
    proj = D_te.astype(np.float64) @ Vt.T  # [N_te, K]
    cum_e = np.cumsum(np.sum(proj ** 2, axis=0))
    for r in ranks:
        idx = min(r, len(cum_e)) - 1
        out_r[r] = float(cum_e[idx] / te_tot)
    return {
        "tr_eff_rank": effective_rank_from_svals(s_tr),
        "te_eff_rank": effective_rank_from_svals(s_te),
        "te_total_energy": te_tot,
        "energy_by_rank": out_r,
        "svals_tr_top32": [float(x) for x in s_tr[:32]],
        "svals_te_top32": [float(x) for x in s_te[:32]],
    }


def linear_cka_and_gram_diff(A: np.ndarray, B: np.ndarray, max_n: int = 1000) -> tuple[float | None, float | None]:
    n = min(len(A), len(B))
    if n < 4:
        return None, None
    if n > max_n:
        idx = np.linspace(0, n - 1, max_n, dtype=int)
        A, B = A[idx], B[idx]
    Ac = A.astype(np.float64) - A.mean(axis=0, keepdims=True)
    Bc = B.astype(np.float64) - B.mean(axis=0, keepdims=True)
    Ga = Ac @ Ac.T
    Gb = Bc @ Bc.T
    na = float(np.linalg.norm(Ga, "fro"))
    nb = float(np.linalg.norm(Gb, "fro"))
    if na <= 1e-12 or nb <= 1e-12:
        return None, None
    cka = float(np.sum(Ga * Gb) / (na * nb))
    gram_diff = float(np.linalg.norm(Ga - Gb, "fro") / na)
    return cka, gram_diff


def pairwise_cosine_stats(D: np.ndarray, seed: int = 19, max_pairs: int = 2000) -> float | None:
    norms = np.linalg.norm(D, axis=1)
    valid = D[norms > 1e-6]
    if len(valid) < 2:
        return None
    U = valid / np.linalg.norm(valid, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    n = len(U)
    i = rng.integers(0, n, size=max_pairs)
    j = rng.integers(0, n - 1, size=max_pairs)
    j = np.where(j >= i, j + 1, j)
    return float(np.mean(np.sum(U[i] * U[j], axis=1)))


def principal_angles_deg(U1: np.ndarray, U2: np.ndarray) -> dict[str, Any]:
    """Principal angles between two orthonormal bases U1, U2 in the same ambient space R^D."""
    Q1, _ = np.linalg.qr(U1.astype(np.float64), mode="reduced")
    Q2, _ = np.linalg.qr(U2.astype(np.float64), mode="reduced")
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    ang = np.degrees(np.arccos(s))
    return {
        "angles_deg": [round(float(a), 3) for a in ang],
        "mean_angle_deg": round(float(np.mean(ang)), 3),
        "min_angle_deg": round(float(np.min(ang)), 3),
        "max_angle_deg": round(float(np.max(ang)), 3),
        "mean_cos": round(float(np.mean(s)), 4),
    }


def direction_holdout_stats(d_vec: np.ndarray, D_te: np.ndarray) -> dict[str, Any]:
    dn = float(np.linalg.norm(d_vec))
    if dn <= 1e-12 or len(D_te) == 0:
        return {"mean_cos_unit_weighted": None, "mean_cos_norm_weighted": None, "pos_proj_rate": None}
    u = d_vec.astype(np.float64) / dn
    dots = D_te.astype(np.float64) @ u
    norms = np.linalg.norm(D_te.astype(np.float64), axis=1)
    nz = norms > 1e-6
    if not np.any(nz):
        return {"mean_cos_unit_weighted": 0.0, "mean_cos_norm_weighted": 0.0, "pos_proj_rate": 0.0}
    cos_u = float(np.mean(dots[nz] / norms[nz]))
    cos_nw = float(np.sum(dots[nz]) / max(1e-12, float(np.sum(norms[nz]))))
    pos_r = float(np.mean(dots[nz] > 0))
    return {"mean_cos_unit_weighted": cos_u, "mean_cos_norm_weighted": cos_nw, "pos_proj_rate": pos_r}


# ----------------------------------------------------------------------------------------------------------------
# E2.1: Native Displacement Geometry & Outlier/Normalization/Subspace-Probe Controls
# ----------------------------------------------------------------------------------------------------------------
def run_e2_1_native_geometry(bkey: str, manifest: dict, ws: Path, device: str) -> tuple[list[dict], dict]:
    rows = []
    details: dict[str, Any] = {}
    bcfg = manifest["backbones"][bkey]
    ranks = manifest["e2_geometry_transfer"]["svd_ranks"]
    top_rems = manifest["e2_geometry_transfer"]["top_coord_removals"]
    c_grid = manifest["e1_compression"]["logreg_c_grid"]

    if bkey == "B1":
        geom_layers = [18, 23, 27, 36]
        probe_ctrl_layers = [18, 23]
    else:
        geom_layers = [16, 21, 24, 32]
        probe_ctrl_layers = [16, 21]

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        ext_layers = pt["extracted_layers"]
        probe_layers = pt["probe_layers_1idx"]

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")

            tr_lo = np.array([m["label"] for m in tr_mo], dtype=int)
            tr_lr = np.array([m["label"] for m in tr_mr], dtype=int)
            te_lo = np.array([m["label"] for m in te_mo], dtype=int)
            te_lr = np.array([m["label"] for m in te_mr], dtype=int)

            # Same-doc matched mask: test docs having BOTH >=1 changed AND >=1 unchanged unit
            doc_has_ch = set(te_mo[i]["doc_id"] for i in range(len(te_mo)) if te_lo[i] != te_lr[i])
            doc_has_un = set(te_mo[i]["doc_id"] for i in range(len(te_mo)) if te_lo[i] == te_lr[i])
            same_docs = doc_has_ch & doc_has_un
            te_same_ch = np.array([(te_lo[i] != te_lr[i]) and (te_mo[i]["doc_id"] in same_docs) for i in range(len(te_mo))], dtype=bool)
            te_same_un = np.array([(te_lo[i] == te_lr[i]) and (te_mo[i]["doc_id"] in same_docs) for i in range(len(te_mo))], dtype=bool)

            pair_specs = [
                ("changed_oriented", tr_lo != tr_lr, te_lo != te_lr, True),
                ("unchanged_all", tr_lo == tr_lr, te_lo == te_lr, False),
                ("same_doc_changed_oriented", tr_lo != tr_lr, te_same_ch, True),
                ("same_doc_unchanged", tr_lo == tr_lr, te_same_un, False),
            ]
        else:
            idx_b, idx_s, mb, ms = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            y_u = np.array([m["label"] for m in mb], dtype=int)
            # Use fold 0..3 train / fold 4 held-out for geometry basis audit (plus all-fold mean for probes)
            tr_m_p = folds_u != 4
            te_m_p = folds_u == 4
            pair_specs = [("paraphrase_base_to_smoothed", tr_m_p, te_m_p, False)]

        for layout in ("N1", "N2", "N3_pol_ctx"):
            is_routed = (layout == "N3_pol_ctx")
            for li in geom_layers:
                if is_routed:
                    if li not in probe_layers:
                        continue
                    H_all = pt["N3_pol_ctx"][:, probe_layers.index(li), :].float().numpy()
                else:
                    if li not in ext_layers:
                        continue
                    H_all = pt[layout][:, ext_layers.index(li), :].float().numpy()

                for pname, tr_mask, te_mask, orient in pair_specs:
                    if dname == "quasileak":
                        A_tr, B_tr = H_all[tr_o[tr_mask]], H_all[tr_r[tr_mask]]
                        A_te, B_te = H_all[te_o[te_mask]], H_all[te_r[te_mask]]
                        if orient:
                            # Orient h_PROTECT - h_PERMIT
                            sgn_tr = np.where(tr_lr[tr_mask] == 1, 1.0, -1.0)[:, None]
                            sgn_te = np.where(te_lr[te_mask] == 1, 1.0, -1.0)[:, None]
                            D_tr = (B_tr - A_tr) * sgn_tr
                            D_te = (B_te - A_te) * sgn_te
                        else:
                            D_tr = B_tr - A_tr
                            D_te = B_te - A_te
                    else:
                        A_tr, B_tr = H_all[idx_b[tr_mask]], H_all[idx_s[tr_mask]]
                        A_te, B_te = H_all[idx_b[te_mask]], H_all[idx_s[te_mask]]
                        D_tr = B_tr - A_tr
                        D_te = B_te - A_te

                    n_tr, n_te = len(D_tr), len(D_te)
                    norms_tr = np.linalg.norm(D_tr.astype(np.float64), axis=1)
                    norms_te = np.linalg.norm(D_te.astype(np.float64), axis=1)
                    base_norms_te = np.linalg.norm(A_te.astype(np.float64), axis=1) + 1e-8
                    rel_norms_te = norms_te / base_norms_te
                    zero_rate_te = float(np.mean(norms_te < 1e-6))
                    q50, q90, q95, q99, qmax = [float(x) for x in np.quantile(norms_te, [0.50, 0.90, 0.95, 0.99, 1.00])] if n_te > 0 else [None] * 5

                    # Per-coordinate squared displacement energy share (computed on train & evaluated on test)
                    coord_e_tr = np.sum(D_tr.astype(np.float64) ** 2, axis=0)
                    coord_order_tr = np.argsort(-coord_e_tr)
                    coord_e_te = np.sum(D_te.astype(np.float64) ** 2, axis=0)
                    tot_e_te = max(1e-18, float(np.sum(coord_e_te)))
                    top1_share_te = float(coord_e_te[coord_order_tr[0]] / tot_e_te)
                    top4_share_te = float(np.sum(coord_e_te[coord_order_tr[:4]]) / tot_e_te)
                    top8_share_te = float(np.sum(coord_e_te[coord_order_tr[:8]]) / tot_e_te)

                    pw_cos = pairwise_cosine_stats(D_te, seed=19)
                    cka, gram_diff = linear_cka_and_gram_diff(A_te, B_te)

                    base_info = {
                        "backbone": bkey, "dataset": dname, "layout": layout,
                        "repr_type": "routed_policy_ctx" if is_routed else "native_unit_state",
                        "layer": li, "pair_type": pname, "n_train": n_tr, "n_test": n_te,
                        "raw_l2_mean": float(np.mean(norms_te)), "raw_l2_std": float(np.std(norms_te)),
                        "rel_l2_mean": float(np.mean(rel_norms_te)), "zero_disp_rate": zero_rate_te,
                        "norm_p50": q50, "norm_p90": q90, "norm_p95": q95, "norm_p99": q99, "norm_max": qmax,
                        "top1_coord_e_share": top1_share_te, "top4_coord_e_share": top4_share_te, "top8_coord_e_share": top8_share_te,
                        "pairwise_cos": pw_cos, "linear_cka": cka, "gram_diff": gram_diff,
                    }

                    # Variant 1: raw_uncentered
                    svd_raw = svd_energy_metrics(D_tr, D_te, ranks)
                    d_mean = D_tr.mean(axis=0)
                    dir_raw = direction_holdout_stats(d_mean, D_te)
                    rows.append({**base_info, "variant": "raw_uncentered", "clip_or_excl_rate": 0.0, **dir_raw,
                                 "tr_eff_rank": svd_raw["tr_eff_rank"], "te_eff_rank": svd_raw["te_eff_rank"],
                                 **{f"svd_e_r{r}": svd_raw["energy_by_rank"].get(r) for r in ranks}})

                    # Variant 2: train_centered
                    mu_tr = D_tr.mean(axis=0, keepdims=True)
                    svd_cen = svd_energy_metrics(D_tr - mu_tr, D_te - mu_tr, ranks)
                    rows.append({**base_info, "variant": "train_centered", "clip_or_excl_rate": 0.0, **dir_raw,
                                 "tr_eff_rank": svd_cen["tr_eff_rank"], "te_eff_rank": svd_cen["te_eff_rank"],
                                 **{f"svd_e_r{r}": svd_cen["energy_by_rank"].get(r) for r in ranks}})

                    # Variant 3: row_l2_normalized (exclude zero rows; record rate)
                    nz_tr = norms_tr > 1e-6
                    nz_te = norms_te > 1e-6
                    D_tr_n = D_tr[nz_tr] / norms_tr[nz_tr, None]
                    D_te_n = D_te[nz_te] / norms_te[nz_te, None]
                    svd_rn = svd_energy_metrics(D_tr_n, D_te_n, ranks)
                    dir_rn = direction_holdout_stats(D_tr_n.mean(axis=0) if len(D_tr_n) else d_mean, D_te_n)
                    rows.append({**base_info, "variant": "row_l2_normalized", "clip_or_excl_rate": float(1.0 - np.mean(nz_te)), **dir_rn,
                                 "tr_eff_rank": svd_rn["tr_eff_rank"], "te_eff_rank": svd_rn["te_eff_rank"],
                                 **{f"svd_e_r{r}": svd_rn["energy_by_rank"].get(r) for r in ranks}})

                    # Variant 4: winsorized_p99 (threshold strictly from train!)
                    p99_tr = float(np.quantile(norms_tr, 0.99)) if n_tr > 0 else 1e9
                    clip_tr = np.minimum(1.0, p99_tr / np.maximum(norms_tr, 1e-8))[:, None]
                    clip_te = np.minimum(1.0, p99_tr / np.maximum(norms_te, 1e-8))[:, None]
                    D_tr_w = D_tr * clip_tr
                    D_te_w = D_te * clip_te
                    svd_w = svd_energy_metrics(D_tr_w, D_te_w, ranks)
                    dir_w = direction_holdout_stats(D_tr_w.mean(axis=0), D_te_w)
                    rows.append({**base_info, "variant": "winsorized_p99", "clip_or_excl_rate": float(np.mean(norms_te > p99_tr)), **dir_w,
                                 "tr_eff_rank": svd_w["tr_eff_rank"], "te_eff_rank": svd_w["te_eff_rank"],
                                 **{f"svd_e_r{r}": svd_w["energy_by_rank"].get(r) for r in ranks}})

                    # Variant 5: median & 10%-trimmed mean directions (train-derived)
                    d_med = np.median(D_tr, axis=0)
                    dir_med = direction_holdout_stats(d_med, D_te)
                    lo_q, hi_q = np.quantile(D_tr, [0.10, 0.90], axis=0)
                    D_trim = np.clip(D_tr, lo_q, hi_q)
                    dir_trim = direction_holdout_stats(D_trim.mean(axis=0), D_te)
                    rows.append({**base_info, "variant": "median_direction", "clip_or_excl_rate": 0.0, **dir_med})
                    rows.append({**base_info, "variant": "trimmed10_direction", "clip_or_excl_rate": 0.2, **dir_trim})

                    # Variants 6..8: remove top-{1,4,8} high-energy coordinates selected ONLY on train
                    for k_rem in top_rems:
                        D_tr_c = D_tr.copy()
                        D_te_c = D_te.copy()
                        drop_cols = coord_order_tr[:k_rem]
                        D_tr_c[:, drop_cols] = 0.0
                        D_te_c[:, drop_cols] = 0.0
                        svd_c = svd_energy_metrics(D_tr_c, D_te_c, ranks)
                        dir_c = direction_holdout_stats(D_tr_c.mean(axis=0), D_te_c)
                        rows.append({**base_info, "variant": f"remove_top{k_rem}_coords",
                                     "clip_or_excl_rate": float(k_rem / D_tr.shape[1]), **dir_c,
                                     "tr_eff_rank": svd_c["tr_eff_rank"], "te_eff_rank": svd_c["te_eff_rank"],
                                     **{f"svd_e_r{r}": svd_c["energy_by_rank"].get(r) for r in ranks}})

                    # Save detailed SVD spectra & quantiles for Fig 2 on primary pair types
                    if layout == "N1" and pname in ("changed_oriented", "unchanged_all", "paraphrase_base_to_smoothed"):
                        details[f"{bkey}__{dname}__{layout}__L{li}__{pname}"] = {
                            "raw_energy": svd_raw["energy_by_rank"],
                            "centered_energy": svd_cen["energy_by_rank"],
                            "row_norm_energy": svd_rn["energy_by_rank"],
                            "winsor_energy": svd_w["energy_by_rank"],
                            "quantiles": {"p50": q50, "p90": q90, "p95": q95, "p99": q99, "max": qmax},
                            "top1_coord_share": top1_share_te,
                            "top8_coord_share": top8_share_te,
                        }

        # Subspace probe controls on N1 at middle layers (leading SVD vs random vs supervised vs orthogonal residual)
        for li in probe_ctrl_layers:
            H_all = pt["N1"][:, ext_layers.index(li), :].float().numpy()
            if dname == "quasileak":
                tr_i = np.concatenate([tr_o, tr_r])
                va_i = np.concatenate([va_o, va_r])
                te_i = np.concatenate([te_o, te_r])
                y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
                y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
                # Train-only oriented changed displacements for SVD basis
                ch_m = tr_lo != tr_lr
                sgn_tr = np.where(tr_lr[ch_m] == 1, 1.0, -1.0)[:, None]
                D_tr_ch = (H_all[tr_r[ch_m]] - H_all[tr_o[ch_m]]) * sgn_tr
                D_tr_rn = D_tr_ch / np.maximum(1e-6, np.linalg.norm(D_tr_ch, axis=1, keepdims=True))
                _, _, Vt_raw = safe_svd(D_tr_ch, full_matrices=False)
                _, _, Vt_rn = safe_svd(D_tr_rn, full_matrices=False)

                # Supervised low-rank basis (r=8): class-mean diff + top 7 within-class-standardized logreg/PCA-of-margins
                _, _, _, info_w = C19.fit_predict_logreg_gpu(H_all[tr_i], y_tr, H_all[va_i], y_va, H_all[te_i], c_grid, device=device, return_weights=True)
                w_sup = info_w["wb"][0] / np.maximum(1e-6, info_w["wb"][3].squeeze(0))
                mu_diff = H_all[tr_i][y_tr == 1].mean(axis=0) - H_all[tr_i][y_tr == 0].mean(axis=0)
                sup_mat = np.vstack([w_sup, mu_diff, Vt_rn[:6]])
                Q_sup, _ = np.linalg.qr(sup_mat.T, mode="reduced")

                rng = np.random.default_rng(19 + li)
                G_rnd = rng.standard_normal((H_all.shape[1], 32))
                Q_rnd, _ = np.linalg.qr(G_rnd, mode="reduced")

                subspace_specs = [
                    ("probe_svd_raw_r1", Vt_raw[:1].T, False),
                    ("probe_svd_raw_r8", Vt_raw[:8].T, False),
                    ("probe_svd_raw_r32", Vt_raw[:32].T, False),
                    ("probe_svd_rownorm_r8", Vt_rn[:8].T, False),
                    ("probe_svd_rownorm_r32", Vt_rn[:32].T, False),
                    ("probe_random_r8", Q_rnd[:, :8], False),
                    ("probe_random_r32", Q_rnd[:, :32], False),
                    ("probe_supervised_r8", Q_sup[:, :8], False),
                    ("probe_orth_resid_after_svd_raw_r8", Vt_raw[:8].T, True),
                    ("probe_orth_resid_after_svd_raw_r32", Vt_raw[:32].T, True),
                    ("probe_orth_resid_after_svd_rownorm_r32", Vt_rn[:32].T, True),
                ]
                for sname, U_b, is_resid in subspace_specs:
                    U_f = U_b.astype(np.float32)
                    if is_resid:
                        Xtr = H_all[tr_i] - (H_all[tr_i] @ U_f) @ U_f.T
                        Xva = H_all[va_i] - (H_all[va_i] @ U_f) @ U_f.T
                        Xte = H_all[te_i] - (H_all[te_i] @ U_f) @ U_f.T
                    else:
                        Xtr = H_all[tr_i] @ U_f
                        Xva = H_all[va_i] @ U_f
                        Xte = H_all[te_i] @ U_f
                    _, p_te, thr, _ = C19.fit_predict_logreg_gpu(Xtr, y_tr, Xva, y_va, Xte, c_grid, device=device)
                    m = E1.eval_quasileak_probs([p_te], [thr], te_mo, te_mr, do_boot=False)
                    rows.append({
                        "backbone": bkey, "dataset": dname, "layout": "N1", "repr_type": "native_unit_state",
                        "layer": li, "pair_type": "subspace_probe_control", "variant": sname,
                        "n_train": int(len(tr_i)), "n_test": int(len(te_i)),
                        "probe_auroc": m["auroc"], "probe_macro_f1": m["macro_f1"],
                        "probe_paired_flip": m["paired_flip"], "probe_unaffected_both_correct": m["unaffected_both_correct"],
                        "probe_within_policy_auroc": m["within_policy_auroc"],
                    })
            else:
                # Privasis 5-fold subspace probe on paraphrase-SVD basis & its orthogonal residual
                n_u = len(mb)
                for sname, r_k, is_resid, mode_b in [
                    ("probe_para_svd_r8", 8, False, "svd_raw"),
                    ("probe_para_svd_r32", 32, False, "svd_raw"),
                    ("probe_random_r8", 8, False, "rand"),
                    ("probe_random_r32", 32, False, "rand"),
                    ("probe_orth_resid_after_para_svd_r32", 32, True, "svd_raw"),
                ]:
                    oof_p = np.zeros(2 * n_u, dtype=np.float64)
                    thrs = []
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m = folds_u == f
                        va_m = folds_u == va_f
                        tr_m = (~te_m) & (~va_m)
                        if mode_b == "svd_raw":
                            D_f = H_all[idx_s[tr_m]] - H_all[idx_b[tr_m]]
                            _, _, Vt = safe_svd(D_f, full_matrices=False)
                            U_f = Vt[:r_k].T.astype(np.float32)
                        else:
                            rng = np.random.default_rng(19 + li + f)
                            U_f, _ = np.linalg.qr(rng.standard_normal((H_all.shape[1], r_k)))
                            U_f = U_f.astype(np.float32)
                        tri = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
                        vai = np.concatenate([idx_b[va_m], idx_s[va_m]])
                        tei = np.concatenate([idx_b[te_m], idx_s[te_m]])
                        ytr_f = np.concatenate([y_u[tr_m], y_u[tr_m]])
                        yva_f = np.concatenate([y_u[va_m], y_u[va_m]])
                        if is_resid:
                            Xtr = H_all[tri] - (H_all[tri] @ U_f) @ U_f.T
                            Xva = H_all[vai] - (H_all[vai] @ U_f) @ U_f.T
                            Xte = H_all[tei] - (H_all[tei] @ U_f) @ U_f.T
                        else:
                            Xtr, Xva, Xte = H_all[tri] @ U_f, H_all[vai] @ U_f, H_all[tei] @ U_f
                        _, p_te_f, thr_f, _ = C19.fit_predict_logreg_gpu(Xtr, ytr_f, Xva, yva_f, Xte, c_grid, device=device)
                        ntf = int(te_m.sum())
                        oof_p[:n_u][te_m] = p_te_f[:ntf]
                        oof_p[n_u:][te_m] = p_te_f[ntf:]
                        thrs.append(thr_f)
                    m = E1.eval_privasis_probs([oof_p], [float(np.median(thrs))], mb, do_boot=False)
                    rows.append({
                        "backbone": bkey, "dataset": dname, "layout": "N1", "repr_type": "native_unit_state",
                        "layer": li, "pair_type": "subspace_probe_control", "variant": sname,
                        "n_train": int(2 * n_u * 0.6), "n_test": int(n_u),
                        "probe_auroc": m["auroc"], "probe_macro_f1": m["macro_f1"],
                        "probe_paraphrase_flip": m["paraphrase_flip"], "probe_paraphrase_both_correct": m["paraphrase_both_correct"],
                        "probe_within_policy_auroc": m["within_policy_auroc"],
                    })
        print(f"  [E2.1/{bkey}/{dname}] done ({len(rows)} rows)", flush=True)
    return rows, details


# ----------------------------------------------------------------------------------------------------------------
# E2.2: Learned Subspace & Affine Rank/Transfer Sweeps + Ambient Principal Angles + Frozen-Basis Transfer
# ----------------------------------------------------------------------------------------------------------------
def fit_cand_return_basis(
    model_name: str,
    Htr, Qtr, y_tr, Hva, Qva, y_va, Hte, Qte,
    seeds: list[int], opt_cfg: dict, device: str,
    frozen_U: np.ndarray | None = None,
    **mk,
) -> tuple[list[np.ndarray], list[float], int, list[np.ndarray]]:
    """Train candidate model; optionally freeze G3's orthonormal basis U and refit policy head only.
    Returns (seed_probs, seed_thrs, n_params, seed_U_list).
    """
    d = Htr.shape[1]
    s_probs, s_thrs, s_Us = [], [], []
    n_params = 0
    dev = torch.device(device)
    htr_t, qtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Qtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, qva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Qva).to(dev)
    hte_t, qte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Qte).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
    bs = int(opt_cfg["batch_size"])

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        if frozen_U is not None and model_name == "G3":
            r = frozen_U.shape[1]
            class G3FrozenU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("U", torch.from_numpy(frozen_U.astype(np.float32)))
                    self.w_q = nn.Linear(Qtr.shape[1], r)
                    self.b_q = nn.Linear(Qtr.shape[1], 1)
                def forward(self, h, q):
                    z = h @ self.U
                    return (self.w_q(q) * z).sum(dim=-1) + self.b_q(q).squeeze(-1)
            mod = G3FrozenU().to(dev)
        else:
            mod = C18.make_candidate_model(model_name, d, **mk).to(dev)
        n_params = C18.count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))

        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = rng.permutation(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(mod(htr_t[idx], qtr_t[idx]), ytr_t[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            mod.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(mod(hva_t, qva_t)).cpu().numpy()
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st is not None:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            p_te = torch.sigmoid(mod(hte_t, qte_t)).cpu().numpy()
            if model_name == "G3" and frozen_U is None:
                U_learned, _ = torch.linalg.qr(mod.U_raw.detach().cpu(), mode="reduced")
                s_Us.append(U_learned.numpy())
        s_probs.append(p_te)
        s_thrs.append(best_thr)
    return s_probs, s_thrs, n_params, s_Us


def run_e2_2_rank_transfer(bkey: str, manifest: dict, ws: Path, device: str) -> tuple[list[dict], dict]:
    rows = []
    angles_out: dict[str, Any] = {}
    bcfg = manifest["backbones"][bkey]
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    prim_mid = int(bcfg["primary_middle_layer"])
    g3_ranks = manifest["e2_geometry_transfer"]["g3_ranks"]
    g9_ranks = manifest["e2_geometry_transfer"]["g9_ranks"]
    ql_unseen_folds = manifest["datasets"]["quasileak"]["unseen_attribute_folds"]

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        ext_layers = pt["extracted_layers"]
        q_idx_all = pt["q_indices"].numpy()
        Q_table = pt["Q"].float().numpy()

        # Target layers: primary middle layer + W18 selected layer (if distinct)
        sel_l = int(bcfg["w18_selected_layers"][dname])
        layer_list = [prim_mid] if sel_l == prim_mid else [prim_mid, sel_l]

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)

            # Precompute doc -> set of attributes present in units (for strict doc-unit exclusion)
            tr_doc_attrs: dict[str, set[str]] = collections.defaultdict(set)
            va_doc_attrs: dict[str, set[str]] = collections.defaultdict(set)
            for m in tr_mo:
                tr_doc_attrs[m["doc_id"]].add(m["attr"])
            for m in va_mo:
                va_doc_attrs[m["doc_id"]].add(m["attr"])

        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            q_2arm = q_idx_all[idx_2arm]
            n_u = len(mb)
            # Privasis unseen-family strict doc exclusion (families with >=10 docs)
            fam_docs: dict[str, set[str]] = collections.defaultdict(set)
            for m in mb:
                fam_docs[m["attr_family"]].add(m["doc_id"])
            pz_fams = sorted([f for f, ds in fam_docs.items() if len(ds) >= 10])

        for li in layer_list:
            k_ext = ext_layers.index(li)
            H_n0 = pt["N0"][:, k_ext, :].float().numpy()
            Q_lay = Q_table[:, k_ext, :]
            k_dims = [64, 256] if li == prim_mid else [64]

            for k_dim in k_dims:
                # Build model list for this (layer, k_dim)
                model_grid = [("G3", {"rank": r}) for r in g3_ranks]
                model_grid += [("G9", {"rank": r}) for r in g9_ranks]
                model_grid += [("G1", {}), ("CTRL-MLP", {"hidden": 128})]

                # ----------------------------------------------------
                # Regime 1: Regular split
                # ----------------------------------------------------
                if dname == "quasileak":
                    ph = C19.FlexibleProjector("pca", k_dim, seed=19).fit(H_n0[tr_i])
                    pq = C19.FlexibleProjector("pca", k_dim, seed=19).fit(Q_lay[q_idx_all[tr_i]], dedup=True)
                    km = min(ph.d_out, pq.d_out)
                    Htr, Hva, Hte = ph.transform(H_n0[tr_i])[:, :km], ph.transform(H_n0[va_i])[:, :km], ph.transform(H_n0[te_i])[:, :km]
                    Qtr, Qva, Qte = pq.transform(Q_lay[q_idx_all[tr_i]])[:, :km], pq.transform(Q_lay[q_idx_all[va_i]])[:, :km], pq.transform(Q_lay[q_idx_all[te_i]])[:, :km]
                    for mname, mk in model_grid:
                        sp, st, npar, Us = fit_cand_return_basis(mname, Htr, Qtr, y_tr, Hva, Qva, y_va, Hte, Qte, seeds, opt_cfg, device, **mk)
                        metrics = E1.eval_quasileak_probs(sp, st, te_mo, te_mr, do_boot=(li == prim_mid and mname in ("G3", "G9") and mk.get("rank") in (8, 16)))
                        rows.append({
                            "backbone": bkey, "dataset": dname, "regime": "regular", "fold_label": "all",
                            "layout": "N0_plus_Q", "layer": li, "k_dim": km, "model": mname,
                            "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                            "params": npar, "n_train_units": int(len(tr_i)), "n_train_pos": int(np.sum(y_tr == 1)),
                            "status": "COMPLETE", **metrics,
                        })
                        # Record ambient principal angles across seeds for G3 r=8
                        if mname == "G3" and mk.get("rank") == 8 and li == prim_mid and len(Us) == 3:
                            U_amb = [ph.map_subspace_to_ambient(u) for u in Us]
                            seed_angs = [
                                principal_angles_deg(U_amb[0], U_amb[1]),
                                principal_angles_deg(U_amb[0], U_amb[2]),
                                principal_angles_deg(U_amb[1], U_amb[2]),
                            ]
                            rng_a = np.random.default_rng(19)
                            R1, _ = np.linalg.qr(rng_a.standard_normal((H_n0.shape[1], 8)), mode="reduced")
                            R2, _ = np.linalg.qr(rng_a.standard_normal((H_n0.shape[1], 8)), mode="reduced")
                            angles_out[f"{bkey}__quasileak__L{li}__k{km}__across_seeds"] = {
                                "pairs": seed_angs,
                                "mean_across_pairs_deg": round(float(np.mean([x["mean_angle_deg"] for x in seed_angs])), 3),
                                "random_baseline_deg": principal_angles_deg(R1, R2)["mean_angle_deg"],
                            }
                else:
                    fold_cache = []
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m = folds_2 == f
                        va_m = folds_2 == va_f
                        tr_m = (~te_m) & (~va_m)
                        ph = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(H_n0[idx_2arm[tr_m]])
                        pq = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(Q_lay[q_2arm[tr_m]], dedup=True)
                        km = min(ph.d_out, pq.d_out)
                        fold_cache.append((
                            tr_m, va_m, te_m, km,
                            ph.transform(H_n0[idx_2arm[tr_m]])[:, :km], ph.transform(H_n0[idx_2arm[va_m]])[:, :km], ph.transform(H_n0[idx_2arm[te_m]])[:, :km],
                            pq.transform(Q_lay[q_2arm[tr_m]])[:, :km], pq.transform(Q_lay[q_2arm[va_m]])[:, :km], pq.transform(Q_lay[q_2arm[te_m]])[:, :km],
                        ))
                    for mname, mk in model_grid:
                        oof_s = [np.zeros(2 * n_u, dtype=np.float64) for _ in seeds]
                        thrs_s = [[] for _ in seeds]
                        npar = 0
                        km_last = 0
                        for (tr_m, va_m, te_m, km, Htr, Hva, Hte, Qtr, Qva, Qte) in fold_cache:
                            sp, st, npar, _ = fit_cand_return_basis(mname, Htr, Qtr, y_2arm[tr_m], Hva, Qva, y_2arm[va_m], Hte, Qte, seeds, opt_cfg, device, **mk)
                            for si in range(len(seeds)):
                                oof_s[si][te_m] = sp[si]
                                thrs_s[si].append(st[si])
                            km_last = km
                        metrics = E1.eval_privasis_probs(oof_s, [float(np.median(tl)) for tl in thrs_s], mb, do_boot=(li == prim_mid and mname in ("G3", "G9") and mk.get("rank") in (8, 16)))
                        rows.append({
                            "backbone": bkey, "dataset": dname, "regime": "regular", "fold_label": "5fold_oof",
                            "layout": "N0_plus_Q", "layer": li, "k_dim": km_last, "model": mname,
                            "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                            "params": npar, "n_train_units": int(len(y_2arm) * 0.6), "n_train_pos": int(np.sum(y_2arm == 1) * 0.6),
                            "status": "COMPLETE", **metrics,
                        })

                # ----------------------------------------------------
                # Regime 2 & 3: Unseen-Family Transfer + Strict Doc-Unit Exclusion + Frozen-Basis Transfer
                # Run on primary middle layer at k=64 and 256 (plus W18 selected layer at k=64)
                # ----------------------------------------------------
                transfer_models = [("G3", {"rank": r}) for r in [1, 4, 8, 16, 32]] + [("G9", {"rank": r}) for r in [4, 8, 16]] + [("G1", {}), ("CTRL-MLP", {"hidden": 128})]
                if dname == "quasileak":
                    # Both (a) unseen_unit_label and (b) unseen_strict_doc_unit_excl
                    regimes_ql = ["unseen_unit_label", "unseen_strict_doc_unit_excl"]
                    fold_amb_Us: dict[str, list[np.ndarray]] = collections.defaultdict(list)
                    fold_projs: dict[str, list[Any]] = collections.defaultdict(list)

                    for reg in regimes_ql:
                        # Record strict_policy_text_exclusion as UNSUPPORTED_SPLIT once
                        if reg == "unseen_unit_label" and li == prim_mid and k_dim == 64:
                            rows.append({
                                "backbone": bkey, "dataset": dname, "regime": "unseen_strict_policy_text_excl",
                                "fold_label": "all_4_folds", "layout": "N0_plus_Q", "layer": li, "k_dim": k_dim,
                                "model": "ALL", "status": "UNSUPPORTED_SPLIT",
                                "note": "0 train/val docs remain because every QuasiLeak policy explicitly mentions all 8 attributes across HIDE/KEEP/NEUTRAL.",
                            })

                        # Precompute fold splits
                        fold_data = []
                        for fi, held in enumerate(ql_unseen_folds):
                            held_set = set(held)
                            if reg == "unseen_unit_label":
                                m_tr = np.array([m["attr"] not in held_set for m in tr_mo], dtype=bool)
                                m_va = np.array([m["attr"] not in held_set for m in va_mo], dtype=bool)
                            else:
                                m_tr = np.array([len(tr_doc_attrs[m["doc_id"]] & held_set) == 0 for m in tr_mo], dtype=bool)
                                m_va = np.array([len(va_doc_attrs[m["doc_id"]] & held_set) == 0 for m in va_mo], dtype=bool)
                            m_te = np.array([m["attr"] in held_set for m in te_mo], dtype=bool)

                            tri_f = np.concatenate([tr_o[m_tr], tr_r[m_tr]])
                            vai_f = np.concatenate([va_o[m_va], va_r[m_va]])
                            tei_f = np.concatenate([te_o[m_te], te_r[m_te]])
                            ytr_f = np.array([meta[i]["label"] for i in tri_f], dtype=int)
                            yva_f = np.array([meta[i]["label"] for i in vai_f], dtype=int)
                            te_mo_f = [te_mo[i] for i in np.where(m_te)[0]]
                            te_mr_f = [te_mr[i] for i in np.where(m_te)[0]]

                            ph = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(H_n0[tri_f])
                            pq = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(Q_lay[q_idx_all[tri_f]], dedup=True)
                            km = min(ph.d_out, pq.d_out)
                            fold_data.append((
                                fi, "+".join(held), km, ph,
                                ph.transform(H_n0[tri_f])[:, :km], ph.transform(H_n0[vai_f])[:, :km], ph.transform(H_n0[tei_f])[:, :km],
                                pq.transform(Q_lay[q_idx_all[tri_f]])[:, :km], pq.transform(Q_lay[q_idx_all[vai_f]])[:, :km], pq.transform(Q_lay[q_idx_all[tei_f]])[:, :km],
                                ytr_f, yva_f, te_mo_f, te_mr_f, tri_f, vai_f, tei_f,
                            ))

                        # Run all transfer models across the 4 folds + aggregate
                        for mname, mk in transfer_models:
                            # For strict_doc_unit_excl, run focused set {G3 r=1/8/16, G9 r=8, G1, CTRL-MLP} to stay crisp
                            if reg == "unseen_strict_doc_unit_excl" and not (
                                (mname == "G3" and mk.get("rank") in (1, 8, 16))
                                or (mname == "G9" and mk.get("rank") == 8)
                                or mname in ("G1", "CTRL-MLP")
                            ):
                                continue
                            fold_metrics = []
                            for (fi, flbl, km, ph_t, Htr, Hva, Hte, Qtr, Qva, Qte, ytr_f, yva_f, te_mo_f, te_mr_f, _, _, _) in fold_data:
                                sp, st, npar, Us = fit_cand_return_basis(mname, Htr, Qtr, ytr_f, Hva, Qva, yva_f, Hte, Qte, seeds, opt_cfg, device, **mk)
                                fm = E1.eval_quasileak_probs(sp, st, te_mo_f, te_mr_f, do_boot=False)
                                fold_metrics.append(fm)
                                rows.append({
                                    "backbone": bkey, "dataset": dname, "regime": reg, "fold_label": flbl,
                                    "layout": "N0_plus_Q", "layer": li, "k_dim": km, "model": mname,
                                    "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                                    "params": npar, "n_train_units": int(len(ytr_f)), "n_train_pos": int(np.sum(ytr_f == 1)),
                                    "status": "COMPLETE", **fm,
                                })
                                if reg == "unseen_unit_label" and mname == "G3" and mk.get("rank") == 8 and li == prim_mid and Us:
                                    fold_amb_Us[f"{k_dim}"].append(ph_t.map_subspace_to_ambient(Us[0]))
                                    fold_projs[f"{k_dim}"].append((flbl, ph_t, Htr, Hva, Hte, Qtr, Qva, Qte, ytr_f, yva_f, te_mo_f, te_mr_f, km))
                            # Macro average across the 4 folds
                            agg_r = {
                                "backbone": bkey, "dataset": dname, "regime": reg, "fold_label": "mean_4folds",
                                "layout": "N0_plus_Q", "layer": li, "k_dim": k_dim, "model": mname,
                                "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                                "params": npar, "status": "COMPLETE",
                                "n": int(sum(fm["n"] for fm in fold_metrics)),
                            }
                            for k_m in ("auroc", "auprc", "macro_f1", "within_policy_auroc", "paired_flip", "joint_flip_sel", "stability", "unaffected_both_correct"):
                                vs = [fm[k_m] for fm in fold_metrics if fm.get(k_m) is not None]
                                agg_r[k_m] = float(np.mean(vs)) if vs else None
                                agg_r[f"{k_m}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                            rows.append(agg_r)

                    # Ambient principal angles across unseen-family folds + frozen-basis cross-family transfer!
                    if li == prim_mid and f"{k_dim}" in fold_amb_Us and len(fold_amb_Us[f"{k_dim}"]) == 4:
                        Ulist = fold_amb_Us[f"{k_dim}"]
                        pair_angs = []
                        for i in range(4):
                            for j in range(i + 1, 4):
                                pair_angs.append(principal_angles_deg(Ulist[i], Ulist[j]))
                        angles_out[f"{bkey}__quasileak__L{li}__k{k_dim}__across_unseen_folds"] = {
                            "n_pairs": len(pair_angs),
                            "mean_across_pairs_deg": round(float(np.mean([x["mean_angle_deg"] for x in pair_angs])), 3),
                            "min_mean_angle_deg": round(float(np.min([x["mean_angle_deg"] for x in pair_angs])), 3),
                            "max_mean_angle_deg": round(float(np.max([x["mean_angle_deg"] for x in pair_angs])), 3),
                        }
                        # Frozen-basis transfer: freeze U from fold (fi-1)%4 mapped to ambient -> project fold fi features onto U_frozen, refit head ONLY on fold fi train!
                        fb_metrics = []
                        fdata_list = fold_projs[f"{k_dim}"]
                        for fi in range(4):
                            src_fi = (fi + 1) % 4
                            U_src_amb = Ulist[src_fi]  # [D_raw, 8] in ambient standardized space
                            flbl, ph_t, _, _, _, Qtr, Qva, Qte, ytr_f, yva_f, te_mo_f, te_mr_f, km = fdata_list[fi]
                            # Project fold fi's standardized ambient H onto U_src_amb directly (frozen basis!)
                            # Recover fold fi indices
                            held_set = set(ql_unseen_folds[fi])
                            m_tr = np.array([m["attr"] not in held_set for m in tr_mo], dtype=bool)
                            m_va = np.array([m["attr"] not in held_set for m in va_mo], dtype=bool)
                            m_te = np.array([m["attr"] in held_set for m in te_mo], dtype=bool)
                            tri_f = np.concatenate([tr_o[m_tr], tr_r[m_tr]])
                            vai_f = np.concatenate([va_o[m_va], va_r[m_va]])
                            tei_f = np.concatenate([te_o[m_te], te_r[m_te]])
                            Ztr_frz = ph_t.sc1.transform(H_n0[tri_f].astype(np.float32)) @ U_src_amb.astype(np.float32)
                            Zva_frz = ph_t.sc1.transform(H_n0[vai_f].astype(np.float32)) @ U_src_amb.astype(np.float32)
                            Zte_frz = ph_t.sc1.transform(H_n0[tei_f].astype(np.float32)) @ U_src_amb.astype(np.float32)
                            I_r = np.eye(U_src_amb.shape[1], dtype=np.float32)
                            sp, st, npar, _ = fit_cand_return_basis("G3", Ztr_frz, Qtr, ytr_f, Zva_frz, Qva, yva_f, Zte_frz, Qte, seeds, opt_cfg, device, frozen_U=I_r, rank=8)
                            fm = E1.eval_quasileak_probs(sp, st, te_mo_f, te_mr_f, do_boot=False)
                            fb_metrics.append(fm)
                            rows.append({
                                "backbone": bkey, "dataset": dname, "regime": "frozen_basis_cross_family", "fold_label": f"{flbl}_from_f{src_fi}",
                                "layout": "N0_plus_Q", "layer": li, "k_dim": km, "model": "G3_frozen_U", "rank_or_width": 8,
                                "params": npar, "n_train_units": int(len(ytr_f)), "n_train_pos": int(np.sum(ytr_f == 1)),
                                "status": "COMPLETE", **fm,
                            })
                        agg_fb = {
                            "backbone": bkey, "dataset": dname, "regime": "frozen_basis_cross_family", "fold_label": "mean_4folds",
                            "layout": "N0_plus_Q", "layer": li, "k_dim": k_dim, "model": "G3_frozen_U", "rank_or_width": 8,
                            "params": npar, "status": "COMPLETE", "n": int(sum(fm["n"] for fm in fb_metrics)),
                        }
                        for k_m in ("auroc", "macro_f1", "within_policy_auroc", "paired_flip", "unaffected_both_correct"):
                            vs = [fm[k_m] for fm in fb_metrics if fm.get(k_m) is not None]
                            agg_fb[k_m] = float(np.mean(vs)) if vs else None
                        rows.append(agg_fb)

                else:
                    # Privasis unseen-family strict doc exclusion across 6 families
                    pz_fold_data = []
                    for fi, fam in enumerate(pz_fams):
                        excl_docs = fam_docs[fam]
                        te_u = np.array([m["attr_family"] == fam for m in mb], dtype=bool)
                        non_excl_u = np.array([m["doc_id"] not in excl_docs for m in mb], dtype=bool)
                        # Deterministic 80/20 doc split for train/val among non_excl docs
                        rem_docs = sorted(set(mb[i]["doc_id"] for i in np.where(non_excl_u)[0]))
                        va_docs = set(rem_docs[::5])
                        tr_u = non_excl_u & np.array([m["doc_id"] not in va_docs for m in mb], dtype=bool)
                        va_u = non_excl_u & np.array([m["doc_id"] in va_docs for m in mb], dtype=bool)

                        tri_f = np.concatenate([idx_b[tr_u], idx_s[tr_u]])
                        vai_f = np.concatenate([idx_b[va_u], idx_s[va_u]])
                        tei_f = np.concatenate([idx_b[te_u], idx_s[te_u]])
                        ytr_f = np.concatenate([y_u[tr_u], y_u[tr_u]])
                        yva_f = np.concatenate([y_u[va_u], y_u[va_u]])
                        mb_f = [mb[i] for i in np.where(te_u)[0]]

                        ph = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(H_n0[tri_f])
                        pq = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(Q_lay[q_idx_all[tri_f]], dedup=True)
                        km = min(ph.d_out, pq.d_out)
                        pz_fold_data.append((
                            fi, fam, km, ph,
                            ph.transform(H_n0[tri_f])[:, :km], ph.transform(H_n0[vai_f])[:, :km], ph.transform(H_n0[tei_f])[:, :km],
                            pq.transform(Q_lay[q_idx_all[tri_f]])[:, :km], pq.transform(Q_lay[q_idx_all[vai_f]])[:, :km], pq.transform(Q_lay[q_idx_all[tei_f]])[:, :km],
                            ytr_f, yva_f, mb_f, tri_f, vai_f, tei_f,
                        ))

                    pz_amb_Us = []
                    for mname, mk in transfer_models:
                        fold_metrics = []
                        for (fi, fam, km, ph_t, Htr, Hva, Hte, Qtr, Qva, Qte, ytr_f, yva_f, mb_f, _, _, _) in pz_fold_data:
                            sp, st, npar, Us = fit_cand_return_basis(mname, Htr, Qtr, ytr_f, Hva, Qva, yva_f, Hte, Qte, seeds, opt_cfg, device, **mk)
                            fm = E1.eval_privasis_probs(sp, st, mb_f, do_boot=False)
                            fold_metrics.append(fm)
                            rows.append({
                                "backbone": bkey, "dataset": dname, "regime": "unseen_strict_doc_excl", "fold_label": fam,
                                "layout": "N0_plus_Q", "layer": li, "k_dim": km, "model": mname,
                                "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                                "params": npar, "n_train_units": int(len(ytr_f)), "n_train_pos": int(np.sum(ytr_f == 1)),
                                "status": "COMPLETE", **fm,
                            })
                            if mname == "G3" and mk.get("rank") == 8 and li == prim_mid and Us:
                                pz_amb_Us.append(ph_t.map_subspace_to_ambient(Us[0]))
                        agg_r = {
                            "backbone": bkey, "dataset": dname, "regime": "unseen_strict_doc_excl", "fold_label": "mean_6fams",
                            "layout": "N0_plus_Q", "layer": li, "k_dim": k_dim, "model": mname,
                            "rank_or_width": mk.get("rank") or mk.get("hidden") or 1,
                            "params": npar, "status": "COMPLETE", "n": int(sum(fm["n"] for fm in fold_metrics)),
                        }
                        for k_m in ("auroc", "auprc", "macro_f1", "within_policy_auroc", "paraphrase_flip", "paraphrase_both_correct"):
                            vs = [fm[k_m] for fm in fold_metrics if fm.get(k_m) is not None]
                            agg_r[k_m] = float(np.mean(vs)) if vs else None
                            agg_r[f"{k_m}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                        rows.append(agg_r)

                    if li == prim_mid and len(pz_amb_Us) >= 2:
                        pair_angs = [principal_angles_deg(pz_amb_Us[i], pz_amb_Us[j]) for i in range(len(pz_amb_Us)) for j in range(i + 1, len(pz_amb_Us))]
                        angles_out[f"{bkey}__privasis__L{li}__k{k_dim}__across_unseen_fams"] = {
                            "n_pairs": len(pair_angs),
                            "mean_across_pairs_deg": round(float(np.mean([x["mean_angle_deg"] for x in pair_angs])), 3),
                        }
        print(f"  [E2.2/{bkey}/{dname}] done ({len(rows)} rows)", flush=True)
    return rows, angles_out


# ----------------------------------------------------------------------------------------------------------------
# E2.3: Native Transformation Extension (Global + Conditional h' = h + f(h, q_before, q_after))
# ----------------------------------------------------------------------------------------------------------------
def run_e2_3_transforms(bkey: str, manifest: dict, ws: Path, device: str) -> list[dict]:
    rows = []
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    ridge_grid = manifest["e2_geometry_transfer"]["transform_ridge_grid"]
    dims = manifest["e2_geometry_transfer"]["transform_dims"]
    dev = torch.device(device)

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        k_ext = pt["extracted_layers"].index(prim_mid)
        H_n1 = pt["N1"][:, k_ext, :].float().numpy()
        Q_lay = pt["Q"][:, k_ext, :].float().numpy()
        q_idx = pt["q_indices"].numpy()

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr_all = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va_all = np.array([meta[i]["label"] for i in va_i], dtype=int)
            te_lo = np.array([m["label"] for m in te_mo], dtype=int)
            te_lr = np.array([m["label"] for m in te_mr], dtype=int)
            eval_slices = [
                ("changed_keep_to_hide", (te_lo == 0) & (te_lr == 1), +1.0),
                ("changed_hide_to_keep", (te_lo == 1) & (te_lr == 0), -1.0),
                ("unchanged", te_lo == te_lr, 0.0),
            ]
        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            y_u = np.array([m["label"] for m in mb], dtype=int)
            tr_m, va_m, te_m = folds_u < 3, folds_u == 3, folds_u == 4
            tr_o, tr_r = idx_b[tr_m], idx_s[tr_m]
            va_o, va_r = idx_b[va_m], idx_s[va_m]
            te_o, te_r = idx_b[te_m], idx_s[te_m]
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr_all = np.concatenate([y_u[tr_m], y_u[tr_m]])
            y_va_all = np.concatenate([y_u[va_m], y_u[va_m]])
            eval_slices = [("paraphrase_base_to_smoothed", np.ones(len(te_o), dtype=bool), 0.0)]

        for k_dim in dims:
            ph = C19.FlexibleProjector("pca", k_dim, seed=19).fit(H_n1[tr_i])
            pq = C19.FlexibleProjector("pca", k_dim, seed=19).fit(Q_lay[q_idx[tr_i]], dedup=True)
            A_tr, B_tr = ph.transform(H_n1[tr_o]), ph.transform(H_n1[tr_r])
            A_va, B_va = ph.transform(H_n1[va_o]), ph.transform(H_n1[va_r])
            A_te, B_te = ph.transform(H_n1[te_o]), ph.transform(H_n1[te_r])
            Qa_tr, Qb_tr = pq.transform(Q_lay[q_idx[tr_o]]), pq.transform(Q_lay[q_idx[tr_r]])
            Qa_va, Qb_va = pq.transform(Q_lay[q_idx[va_o]]), pq.transform(Q_lay[q_idx[va_r]])
            Qa_te, Qb_te = pq.transform(Q_lay[q_idx[te_o]]), pq.transform(Q_lay[q_idx[te_r]])
            d_h, d_q = A_tr.shape[1], Qa_tr.shape[1]

            # Fit fixed linear disclosure probe in this exact PCA space (for signed score response audit)
            _, _, _, pinfo = C19.fit_predict_logreg_gpu(
                np.vstack([A_tr, B_tr]), y_tr_all,
                np.vstack([A_va, B_va]), y_va_all,
                np.vstack([A_te, B_te]), [1e-2, 1e-1, 1.0], device=device, return_weights=True,
            )
            w_p, b_p, mu_p, sd_p = pinfo["wb"]

            def probe_score(Z):
                return ((Z - mu_p) / sd_p) @ w_p + b_p

            s_a_te = probe_score(A_te)
            s_b_te = probe_score(B_te)

            # 1. Identity
            preds: dict[str, tuple[np.ndarray, str]] = {"identity": (A_te.copy(), "none")}
            # 2. Global translation
            t_vec = (B_tr - A_tr).mean(axis=0)
            preds["translation"] = (A_te + t_vec, "global")
            # 3. Orthogonal Procrustes (centered)
            mu_a, mu_b = A_tr.mean(axis=0), B_tr.mean(axis=0)
            R, _ = orthogonal_procrustes(A_tr - mu_a, B_tr - mu_b)
            preds["procrustes"] = ((A_te - mu_a) @ R + mu_b, "global")
            # 4. Global Affine (Ridge)
            best_mse, best_pred_aff = 1e18, None
            Xa_tr = np.hstack([A_tr, np.ones((len(A_tr), 1), dtype=np.float32)])
            Xa_va = np.hstack([A_va, np.ones((len(A_va), 1), dtype=np.float32)])
            Xa_te = np.hstack([A_te, np.ones((len(A_te), 1), dtype=np.float32)])
            I_aff = np.eye(d_h + 1, dtype=np.float64); I_aff[-1, -1] = 0.0
            for lam in ridge_grid:
                W = np.linalg.solve(Xa_tr.T @ Xa_tr + lam * len(A_tr) * I_aff, Xa_tr.T @ B_tr)
                mse = float(np.mean((Xa_va @ W - B_va) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_pred_aff = (Xa_te @ W).astype(np.float32)
            preds["affine_global"] = (best_pred_aff, "global")

            # 5. Conditional Linear Residual: h' = h + W [h, q_before, q_after, q_after - q_before, 1]
            def make_cond_x(H, Qa, Qb):
                return np.hstack([H, Qa, Qb, Qb - Qa, np.ones((len(H), 1), dtype=np.float32)]).astype(np.float64)
            Xc_tr, Xc_va, Xc_te = make_cond_x(A_tr, Qa_tr, Qb_tr), make_cond_x(A_va, Qa_va, Qb_va), make_cond_x(A_te, Qa_te, Qb_te)
            d_c = Xc_tr.shape[1]
            I_c = np.eye(d_c, dtype=np.float64); I_c[-1, -1] = 0.0
            best_mse, best_pred_cl = 1e18, None
            for lam in ridge_grid:
                W = np.linalg.solve(Xc_tr.T @ Xc_tr + lam * len(A_tr) * I_c, Xc_tr.T @ (B_tr - A_tr))
                mse = float(np.mean((A_va + Xc_va @ W - B_va) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_pred_cl = (A_te + Xc_te @ W).astype(np.float32)
            preds["cond_linear_resid"] = (best_pred_cl, "policy_pair_q_before_q_after")

            # 6. Conditional Residual MLP: h' = h + MLP([h, q_before, q_after, q_after - q_before])
            torch.manual_seed(19)
            mlp = nn.Sequential(nn.Linear(d_h + 3 * d_q, 128), nn.GELU(), nn.Linear(128, d_h)).to(dev)
            opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
            xtr_t = torch.from_numpy(np.hstack([A_tr, Qa_tr, Qb_tr, Qb_tr - Qa_tr]).astype(np.float32)).to(dev)
            ytr_t = torch.from_numpy((B_tr - A_tr).astype(np.float32)).to(dev)
            xva_t = torch.from_numpy(np.hstack([A_va, Qa_va, Qb_va, Qb_va - Qa_va]).astype(np.float32)).to(dev)
            yva_t = torch.from_numpy((B_va - A_va).astype(np.float32)).to(dev)
            xte_t = torch.from_numpy(np.hstack([A_te, Qa_te, Qb_te, Qb_te - Qa_te]).astype(np.float32)).to(dev)
            best_vloss, best_st, bad = 1e18, None, 0
            rng_m = np.random.default_rng(19)
            for _ in range(40):
                mlp.train()
                perm = rng_m.permutation(len(A_tr))
                for i in range(0, len(A_tr), 128):
                    idx = perm[i : i + 128]
                    opt.zero_grad()
                    loss = torch.nn.functional.mse_loss(mlp(xtr_t[idx]), ytr_t[idx])
                    loss.backward()
                    opt.step()
                mlp.eval()
                with torch.no_grad():
                    vl = float(torch.nn.functional.mse_loss(mlp(xva_t), yva_t).item())
                if vl < best_vloss - 1e-6:
                    best_vloss = vl
                    best_st = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 5:
                        break
            if best_st:
                mlp.load_state_dict(best_st)
            mlp.eval()
            with torch.no_grad():
                pred_cmlp = A_te + mlp(xte_t).cpu().numpy()
            preds["cond_mlp_resid"] = (pred_cmlp, "policy_pair_q_before_q_after")

            # Compute metrics per eval slice
            for sl_name, sl_mask, target_sign in eval_slices:
                if not np.any(sl_mask):
                    continue
                Bt = B_te[sl_mask]
                At = A_te[sl_mask]
                denom = float(np.sqrt(np.mean(np.sum(Bt ** 2, axis=1)))) + 1e-8
                id_rmse = float(np.sqrt(np.mean(np.sum((At - Bt) ** 2, axis=1))) / denom)
                true_ds = float(np.mean((s_b_te[sl_mask] - s_a_te[sl_mask]) * (target_sign if target_sign != 0 else 1.0)))
                for tname, (P_te, cond_str) in preds.items():
                    Pt = P_te[sl_mask]
                    nrmse = float(np.sqrt(np.mean(np.sum((Pt - Bt) ** 2, axis=1))) / denom)
                    s_p = probe_score(Pt)
                    ds_raw = s_p - s_a_te[sl_mask]
                    signed_resp = float(np.mean(ds_raw * target_sign)) if target_sign != 0 else float(np.mean(np.abs(ds_raw)))
                    rows.append({
                        "backbone": bkey, "dataset": dname, "layout": "N1", "layer": prim_mid, "k_dim": d_h,
                        "eval_slice": sl_name, "transform": tname, "condition": cond_str,
                        "n": int(np.sum(sl_mask)), "identity_nrmse": id_rmse, "heldout_nrmse": nrmse,
                        "delta_nrmse_vs_identity": nrmse - id_rmse,
                        "pred_score_response": signed_resp, "true_state_score_response": true_ds,
                    })
        print(f"  [E2.3/{bkey}/{dname}] done ({len(rows)} rows)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w19_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (WS / manifest["repo_data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bkeys = [b.strip() for b in args.backbones.split(",") if b.strip()]

    geom_rows, tr_rows, tf_rows = [], [], []
    details_all: dict[str, Any] = {"svd_and_quantiles": {}, "principal_angles": {}}
    for bkey in bkeys:
        gr, gd = run_e2_1_native_geometry(bkey, manifest, WS, args.device)
        geom_rows.extend(gr)
        details_all["svd_and_quantiles"].update(gd)

        tr, ang = run_e2_2_rank_transfer(bkey, manifest, WS, args.device)
        tr_rows.extend(tr)
        details_all["principal_angles"].update(ang)

        tf = run_e2_3_transforms(bkey, manifest, WS, args.device)
        tf_rows.extend(tf)

    C19.write_csv(out_dir / "native_geometry_controls.csv", geom_rows)
    C19.write_csv(out_dir / "rank_transfer_metrics.csv", tr_rows)
    C19.write_csv(out_dir / "native_transform_fits.csv", tf_rows)
    (out_dir / "e2_geom_details.json").write_text(json.dumps(details_all, indent=2), encoding="utf-8")
    print(f"[E2] Finished {bkeys} in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
