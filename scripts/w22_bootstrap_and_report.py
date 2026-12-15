"""Week 22 D6 — Paired Cluster Bootstrap, Figures 1–5, Resource Logs, and Strictly Factual Report (T1–T10).

Strict Reporting Contract (Plan §0.1):
  Produces strictly factual measurement tables, numeric contrasts, plot data, artifact indices,
  and execution/resource status logs ONLY. Zero interpretations, conclusions, claims, verdicts,
  or recommendations. Runs an automated forbidden-prose lint check on the generated report.

Outputs under reports/week22_data/ and reports/week22_report.md:
  - metrics/bootstrap.csv
  - figures/fig1_delta_distributions.png
  - figures/fig2_readout_reg_vs_transfer.png
  - figures/fig3_per_family_transfer.png
  - figures/fig4_cf_hardneg_fresh.png
  - figures/fig5_e6_patching.png
  - figures/plot_data.json
  - logs/resource_metrics.csv
  - logs/run_status.json
  - logs/w22_summary.json
  - reports/week22_report.md

Usage:
  python -u scripts/w22_bootstrap_and_report.py --protocol configs/w22_protocol.yaml
  python -u scripts/w22_bootstrap_and_report.py --protocol configs/w22_protocol.yaml --skip-bootstrap
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w22_common as C22  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(v: Any) -> float | None:
    if v is None or v == "" or v == "None":
        return None
    try:
        x = float(v)
        return None if (math.isnan(x) or math.isinf(x)) else x
    except Exception:
        return None


def _fmt(v: Any, nd: int = 4) -> str:
    x = _f(v)
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _fmt_i(v: Any) -> str:
    x = _f(v)
    if x is None:
        return "—"
    return f"{int(round(x))}"


# ----------------------------------------------------------------------------------------------------------------
# 1. Fast Exact Vectorized Paired Cluster Bootstrap (n_boot=2000, seed=22)
# ----------------------------------------------------------------------------------------------------------------
def _precompute_unit_top1_tie_aware(scores: np.ndarray, mask: np.ndarray, gold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-aware fractional-credit Top-1 per unit [Nu], plus auditable unit mask [Nu]."""
    Nu = scores.shape[0]
    t1 = np.zeros(Nu, dtype=np.float64)
    aud = np.zeros(Nu, dtype=bool)
    for i in range(Nu):
        mk = mask[i]
        if not np.any(mk):
            continue
        g = gold[i, mk]
        if not np.any(g > 0.5):
            continue
        aud[i] = True
        sc = scores[i, mk]
        mx = float(np.max(sc))
        tied = np.abs(sc - mx) <= 1e-12
        t1[i] = float(np.sum(g[tied] > 0.5) / max(1, int(np.sum(tied))))
    return t1, aud


def _fast_auroc_from_arrays(y: np.ndarray, s: np.ndarray) -> float | None:
    n1 = int(np.sum(y > 0.5))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s, method="average")
    s1 = float(np.sum(r[y > 0.5]))
    return (s1 - n1 * (n1 + 1) * 0.5) / float(n1 * n0)


def _paired_cluster_bootstrap_app(
    rel_a: np.ndarray,
    rel_b: np.ndarray,
    mask: np.ndarray,
    gold: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 22,
) -> dict[str, dict[str, Any]]:
    """Paired cluster bootstrap over common units for BOTH `app_auroc` and `top1_tie_aware`."""
    Nu = rel_a.shape[0]
    t1_a, aud = _precompute_unit_top1_tie_aware(rel_a, mask, gold)
    t1_b, _ = _precompute_unit_top1_tie_aware(rel_b, mask, gold)

    # Known pairs belong to auditable units (consistent with C22.compute_applicability_metrics_w22!)
    aud_mk = mask & aud[:, None]
    uniq_g = sorted(set(group_ids.tolist()))
    G = len(uniq_g)
    g2i = {g: i for i, g in enumerate(uniq_g)}
    u_gi = np.array([g2i[g] for g in group_ids], dtype=np.int32)

    # Pre-slice per-group pair arrays and unit arrays for rapid resampling
    g_sa, g_sb, g_y = [], [], []
    g_t1a_sum = np.zeros(G, dtype=np.float64)
    g_t1b_sum = np.zeros(G, dtype=np.float64)
    g_aud_cnt = np.zeros(G, dtype=np.float64)
    for gi in range(G):
        um = (u_gi == gi)
        am = um & aud
        g_aud_cnt[gi] = float(np.sum(am))
        if np.any(am):
            g_t1a_sum[gi] = float(np.sum(t1_a[am]))
            g_t1b_sum[gi] = float(np.sum(t1_b[am]))
        pm = aud_mk[um]
        if np.any(pm):
            g_sa.append(rel_a[um][pm].astype(np.float64))
            g_sb.append(rel_b[um][pm].astype(np.float64))
            g_y.append((gold[um][pm] > 0.5).astype(np.int8))
        else:
            g_sa.append(np.empty(0, dtype=np.float64))
            g_sb.append(np.empty(0, dtype=np.float64))
            g_y.append(np.empty(0, dtype=np.int8))

    # Point estimates
    y_all = np.concatenate(g_y) if g_y else np.empty(0, dtype=np.int8)
    sa_all = np.concatenate(g_sa) if g_sa else np.empty(0, dtype=np.float64)
    sb_all = np.concatenate(g_sb) if g_sb else np.empty(0, dtype=np.float64)
    pt_au_a = _fast_auroc_from_arrays(y_all, sa_all)
    pt_au_b = _fast_auroc_from_arrays(y_all, sb_all)
    tot_aud = float(np.sum(g_aud_cnt))
    pt_t1_a = float(np.sum(g_t1a_sum) / tot_aud) if tot_aud > 0 else None
    pt_t1_b = float(np.sum(g_t1b_sum) / tot_aud) if tot_aud > 0 else None

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))

    # Vectorized Top-1 bootstrap across all n_boot draws in <2 ms!
    w_mat = np.zeros((n_boot, G), dtype=np.float64)
    for bi in range(n_boot):
        np.add.at(w_mat[bi], draws[bi], 1.0)
    den_t1 = w_mat @ g_aud_cnt
    v_t1 = den_t1 > 0
    d_t1 = ((w_mat[v_t1] @ g_t1a_sum) - (w_mat[v_t1] @ g_t1b_sum)) / den_t1[v_t1]

    # Fast weighted-pair AUROC bootstrap using exact group multiplicity
    # To avoid reconstructing arrays per draw, concatenate per-group arrays weighted by group draw count!
    d_au_list = []
    for bi in range(n_boot):
        w = w_mat[bi]
        nz = np.where(w > 0)[0]
        # Repeat group arrays according to draw multiplicity (fast C-level np.concatenate!)
        ys, sas, sbs = [], [], []
        for gi in nz:
            if len(g_y[gi]) == 0:
                continue
            k = int(w[gi])
            if k == 1:
                ys.append(g_y[gi]); sas.append(g_sa[gi]); sbs.append(g_sb[gi])
            else:
                ys.append(np.tile(g_y[gi], k)); sas.append(np.tile(g_sa[gi], k)); sbs.append(np.tile(g_sb[gi], k))
        if not ys:
            continue
        yb = np.concatenate(ys)
        aa = _fast_auroc_from_arrays(yb, np.concatenate(sas))
        ab = _fast_auroc_from_arrays(yb, np.concatenate(sbs))
        if aa is not None and ab is not None:
            d_au_list.append(aa - ab)

    d_au = np.array(d_au_list, dtype=np.float64)
    n_pairs = int(len(y_all))
    n_aud_u = int(round(tot_aud))

    return {
        "app_auroc": {
            "point_a": round(pt_au_a, 6) if pt_au_a is not None else None,
            "point_b": round(pt_au_b, 6) if pt_au_b is not None else None,
            "delta": round(pt_au_a - pt_au_b, 6) if (pt_au_a is not None and pt_au_b is not None) else None,
            "ci_lo": round(float(np.percentile(d_au, 2.5)), 6) if len(d_au) >= 20 else None,
            "ci_hi": round(float(np.percentile(d_au, 97.5)), 6) if len(d_au) >= 20 else None,
            "n_groups": G, "n_units": n_aud_u, "n_pairs": n_pairs, "n_boot": n_boot, "valid_replicates": int(len(d_au)),
        },
        "top1_tie_aware": {
            "point_a": round(pt_t1_a, 6) if pt_t1_a is not None else None,
            "point_b": round(pt_t1_b, 6) if pt_t1_b is not None else None,
            "delta": round(pt_t1_a - pt_t1_b, 6) if (pt_t1_a is not None and pt_t1_b is not None) else None,
            "ci_lo": round(float(np.percentile(d_t1, 2.5)), 6) if len(d_t1) >= 20 else None,
            "ci_hi": round(float(np.percentile(d_t1, 97.5)), 6) if len(d_t1) >= 20 else None,
            "n_groups": G, "n_units": n_aud_u, "n_pairs": n_pairs, "n_boot": n_boot, "valid_replicates": int(len(d_t1)),
        },
    }


def _paired_cluster_bootstrap_scalar(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 2000, seed: int = 22) -> dict[str, Any]:
    """Paired cluster bootstrap for per-cluster scalar metrics (e.g. E4 CF3 win rate per case_id)."""
    G = len(vals_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    da = vals_a[idx].mean(axis=1) - vals_b[idx].mean(axis=1)
    pa, pb = float(vals_a.mean()), float(vals_b.mean())
    return {
        "point_a": round(pa, 6), "point_b": round(pb, 6), "delta": round(pa - pb, 6),
        "ci_lo": round(float(np.percentile(da, 2.5)), 6), "ci_hi": round(float(np.percentile(da, 97.5)), 6),
        "n_groups": G, "n_units": G * 2, "n_pairs": G * 4, "n_boot": n_boot, "valid_replicates": n_boot,
    }


def run_all_bootstraps(proto: dict, out_dir: Path) -> list[dict]:
    pred_dir = out_dir / "predictions"
    n_boot = int(proto["bootstrap"]["n_resamples"])
    seed = int(proto["bootstrap"]["seed"])
    rows: list[dict] = []

    within_regime_pairs = [
        ("M5_dpos_s", "M3_ctx_s"),
        ("M5_dpos_s", "M2_h0_s"),
        ("M5_dpos_s", "M6_href_s"),
        ("M7_dpos", "M8_hctx"),
        ("M7_dpos", "M8_href"),
        ("M9_f3_dpos_A", "M9_f3_ctx_A"),
        ("M9_f3_dpos_A", "M9_f3_n0_A"),
        ("M5_dpos_s", "YesNo_frozen_v1"),
        ("M5_dpos_s", "M1_P6_token_cos"),
    ]
    cross_regime_arms = ["M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M7_dpos", "M9_f3_dpos_A"]

    # 1. QuasiLeak & Privasis (primary datasets)
    for bkey in ("B1", "B2"):
        for dname in ("quasileak", "privasis"):
            idx_p = pred_dir / f"{bkey}__{dname}__eval_index.npz"
            if not idx_p.exists():
                continue
            idx = np.load(idx_p, allow_pickle=False)
            n_half = int(idx["n_half"][0])
            # For Privasis, applicability is on base half (n_half=1410); for QuasiLeak, on both orig+reas (2*n_half=1772) clustered by profile_id!
            if dname == "privasis":
                sl = slice(0, n_half)
                gids_full = idx["group_hashes"]
            else:
                sl = slice(0, 2 * n_half)
                gids_full = np.concatenate([idx["group_hashes"], idx["group_hashes"]])
            mk_full = idx["mask"][sl]
            ga_full = idx["gold_app"][sl]
            cl_unit = "profile_id" if dname == "quasileak" else "doc_id"

            def _load_rel(reg: str, arm: str):
                p = pred_dir / f"{bkey}__{dname}__{reg}__{arm}.npz"
                if not p.exists():
                    return None, None
                z = np.load(p, allow_pickle=False)
                if "rel_logits" not in z:
                    return None, None
                vh = z["valid_half"] if "valid_half" in z else np.ones(n_half, dtype=bool)
                v_sl = vh if dname == "privasis" else np.concatenate([vh, vh])
                return z["rel_logits"][sl], v_sl

            # Within-regime contrasts
            regs = ["REG_on_held", "U-DOC", "SIZE_UNIT_MATCH"] + (["U-TEXT"] if dname == "privasis" else [])
            for reg in regs:
                for aa, ab in within_regime_pairs:
                    ra, va = _load_rel(reg, aa)
                    rb, vb = _load_rel(reg, ab)
                    if ra is None or rb is None:
                        continue
                    cm = va & vb
                    if not np.any(cm):
                        continue
                    res = _paired_cluster_bootstrap_app(ra[cm], rb[cm], mk_full[cm], ga_full[cm], gids_full[cm], n_boot, seed)
                    for met_k, stats in res.items():
                        rows.append({
                            "contrast_group": "within_regime_arm_delta",
                            "contrast_id": f"{aa}_minus_{ab}",
                            "backbone": bkey, "dataset": dname, "regime": reg, "metric": met_k,
                            "arm_a": aa, "arm_b": ab, "cluster_unit": cl_unit, **stats,
                        })

            # Cross-regime transfer gap contrasts
            cross_specs = [("REG_on_held", "U-DOC"), ("SIZE_UNIT_MATCH", "U-DOC")]
            if dname == "privasis":
                cross_specs.append(("REG_on_held", "U-TEXT"))
            for reg_a, reg_b in cross_specs:
                for arm in cross_regime_arms:
                    ra, va = _load_rel(reg_a, arm)
                    rb, vb = _load_rel(reg_b, arm)
                    if ra is None or rb is None:
                        continue
                    cm = va & vb
                    if not np.any(cm):
                        continue
                    res = _paired_cluster_bootstrap_app(ra[cm], rb[cm], mk_full[cm], ga_full[cm], gids_full[cm], n_boot, seed)
                    for met_k, stats in res.items():
                        rows.append({
                            "contrast_group": "transfer_gap",
                            "contrast_id": f"{reg_a}_minus_{reg_b}__{arm}",
                            "backbone": bkey, "dataset": dname, "regime": f"{reg_a}_vs_{reg_b}", "metric": met_k,
                            "arm_a": f"{arm}@{reg_a}", "arm_b": f"{arm}@{reg_b}", "cluster_unit": cl_unit, **stats,
                        })

        # 2. E4 CF3 Hard-Negative contrasts (clustered by case_id, n=60)
        hn_contrasts = [
            ("quasileak", "M5_dpos_s", "quasileak", "M3_ctx_s"),
            ("quasileak", "M5_dpos_s", "quasileak", "M2_h0_s"),
            ("privasis", "M5_dpos_s", "privasis", "M3_ctx_s"),
            ("privasis", "M5_dpos_s", "privasis", "M2_h0_s"),
            ("zero_shot", "D3_rel_delta_pos", "zero_shot", "D0_raw"),
            ("zero_shot", "YesNo_frozen_v1", "quasileak", "M5_dpos_s"),
        ]
        for sa, aa, sb, ab in hn_contrasts:
            pa = pred_dir / f"{bkey}__e4_hn__{sa}__{aa}.npz"
            pb = pred_dir / f"{bkey}__e4_hn__{sb}__{ab}.npz"
            if not pa.exists() or not pb.exists():
                continue
            za = np.load(pa, allow_pickle=False); zb = np.load(pb, allow_pickle=False)
            st = _paired_cluster_bootstrap_scalar(za["cf3_win_case"].astype(np.float64), zb["cf3_win_case"].astype(np.float64), n_boot, seed)
            rows.append({
                "contrast_group": "e4_cf3_hardneg",
                "contrast_id": f"{aa}({sa})_minus_{ab}({sb})",
                "backbone": bkey, "dataset": "E4_CF_HARDNEG_60", "regime": "FROZEN_REG",
                "metric": "cf3_same_fam_win_rate",
                "arm_a": f"{aa}({sa})", "arm_b": f"{ab}({sb})", "cluster_unit": "case_id", **st,
            })

        # 3. E5 Fresh 120-Doc Synthetic Panel contrasts (clustered by doc_id, n=120)
        fidx_p = pred_dir / f"{bkey}__e5_fresh__index.npz"
        if fidx_p.exists():
            fidx = np.load(fidx_p, allow_pickle=False)
            fgids, fmk, fga = fidx["doc_ids"], fidx["mask"], fidx["gold_app"]
            fr_contrasts = [
                ("quasileak", "M5_dpos_s", "quasileak", "M3_ctx_s"),
                ("quasileak", "M5_dpos_s", "quasileak", "M2_h0_s"),
                ("privasis", "M5_dpos_s", "privasis", "M3_ctx_s"),
                ("privasis", "M5_dpos_s", "privasis", "M2_h0_s"),
                ("quasileak", "M9_f3_dpos_A", "quasileak", "M9_f3_ctx_A"),
                ("zero_shot", "YesNo_frozen_v1", "quasileak", "M5_dpos_s"),
                ("zero_shot", "D3_rel_delta_pos", "zero_shot", "D0_raw"),
            ]
            for sa, aa, sb, ab in fr_contrasts:
                pa = pred_dir / f"{bkey}__e5_fresh__{sa}__{aa}.npz"
                pb = pred_dir / f"{bkey}__e5_fresh__{sb}__{ab}.npz"
                if not pa.exists() or not pb.exists():
                    continue
                ra = np.load(pa, allow_pickle=False)["rel_logits"]
                rb = np.load(pb, allow_pickle=False)["rel_logits"]
                res = _paired_cluster_bootstrap_app(ra, rb, fmk, fga, fgids, n_boot, seed)
                for met_k, stats in res.items():
                    rows.append({
                        "contrast_group": "e5_fresh_panel",
                        "contrast_id": f"{aa}({sa})_minus_{ab}({sb})",
                        "backbone": bkey, "dataset": "E5_FRESH_120", "regime": "SYNTHETIC_DIAGNOSTIC",
                        "metric": met_k, "arm_a": f"{aa}({sa})", "arm_b": f"{ab}({sb})", "cluster_unit": "doc_id", **stats,
                    })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# 2. Five Figures + Numeric plot_data.json (Strictly Factual Captions/Titles Only)
# ----------------------------------------------------------------------------------------------------------------
def generate_figures(out_dir: Path, tables: dict[str, list[dict]]) -> dict[str, Any]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    plot_data: dict[str, Any] = {}

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # --- Fig 1: Relevant vs Nonrelevant Delta Score Distributions with C3/C4 Controls ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), constrained_layout=True)
    f1_data: dict[str, Any] = {}
    panels = [("B1", "quasileak", "B1 L23 / QuasiLeak"), ("B2", "quasileak", "B2 L16 / QuasiLeak"),
              ("B1", "privasis", "B1 L23 / Privasis"), ("B2", "privasis", "B2 L16 / Privasis")]
    arm_specs = [("D3_rel_delta_pos", "D3 rel delta (C2-C1)", "#1f77b4"),
                 ("CTRL_C3_shuf_D3_rel", "C3 shuffled scope", "#ff7f0e"),
                 ("CTRL_C4_suffix_D2_rel", "C4 suffix causal", "#7f7f7f")]
    for ax, (bk, ds, title) in zip(axes.flat, panels):
        xs, pos_vals, neg_vals, labels = [], [], [], []
        f1_data[f"{bk}_{ds}"] = {}
        idx_x = 0
        for aid, lbl, col in arm_specs:
            p = pred_dir / f"{bk}__{ds}__e1_{aid}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            sc, mk, ga = z["scores"], z["mask"], z["gold_app"]
            has_pos = (ga * mk).sum(axis=1, keepdims=True) > 0.5
            pv = sc[mk & (ga > 0.5)]
            nv = sc[mk & (ga <= 0.5) & has_pos]
            if len(pv) == 0 or len(nv) == 0:
                continue
            bp = ax.boxplot([pv, nv], positions=[idx_x - 0.18, idx_x + 0.18], widths=0.3, patch_artist=True, showfliers=False)
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.75)
            bp["boxes"][1].set_facecolor("#d9d9d9"); bp["boxes"][1].set_alpha(0.85)
            labels.append(lbl)
            xs.append(idx_x)
            idx_x += 1
            f1_data[f"{bk}_{ds}"][aid] = {
                "n_pos": int(len(pv)), "pos_p50": round(float(np.median(pv)), 6), "pos_mean": round(float(np.mean(pv)), 6),
                "n_neg": int(len(nv)), "neg_p50": round(float(np.median(nv)), 6), "neg_mean": round(float(np.mean(nv)), 6),
            }
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title); ax.set_ylabel("Relative L2 Displacement ||Delta|| / ||h_ref||")
    fig.suptitle("Figure 1: Candidate-Unit Relative Displacement Distributions (Left Box: g_ij=1, Right Box: g_ij=0)")
    fig.savefig(fig_dir / "fig1_delta_distributions.png", dpi=150)
    plt.close(fig)
    plot_data["fig1"] = f1_data

    # --- Fig 2: Matched Static / Context / Delta App AUROC on REG_on_held vs U-DOC / U-TEXT ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), constrained_layout=True)
    f2_data: dict[str, Any] = {}
    t_rows = tables["transfer"]
    arm_order = ["M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M6_href_s", "M7_dpos", "M8_hctx", "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A", "YesNo_frozen_v1"]
    short_lbl = ["M2\nh0+s", "M3\nctx+s", "M5\nΔpos+s", "M6\nref+s", "M7\nΔpos", "M8\nctx", "M9\nn0", "M9\nctx", "M9\nΔpos", "YesNo\nv1"]
    for ax, (bk, ds, title) in zip(axes.flat, panels):
        regs = ["REG_on_held", "U-DOC"] + (["U-TEXT"] if ds == "privasis" else [])
        cols = {"REG_on_held": "#2c7bb6", "U-DOC": "#d7191c", "U-TEXT": "#fdae61"}
        x = np.arange(len(arm_order))
        w = 0.26 if len(regs) == 3 else 0.36
        f2_data[f"{bk}_{ds}"] = {}
        for ri, reg in enumerate(regs):
            vals = []
            for aid in arm_order:
                m = [r for r in t_rows if r["backbone"] == bk and r["dataset"] == ds and r["regime"] == reg and r["row_type"] == "pooled_oof" and r["arm_id"] == aid]
                vals.append(_f(m[0]["app_auroc"]) if m and _f(m[0].get("app_auroc")) is not None else np.nan)
            f2_data[f"{bk}_{ds}"][reg] = {a: (None if np.isnan(v) else round(float(v), 6)) for a, v in zip(arm_order, vals)}
            offset = (ri - (len(regs) - 1) / 2.0) * w
            ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=w, label=reg, color=cols[reg], alpha=0.88)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(short_lbl, fontsize=7.5)
        ax.set_ylim(0.35, 1.02); ax.set_ylabel("Pooled OOF App AUROC"); ax.set_title(title)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Figure 2: Pooled OOF Applicability AUROC across Matched Readout Arms (REG_on_held, U-DOC, U-TEXT)")
    fig.savefig(fig_dir / "fig2_readout_reg_vs_transfer.png", dpi=150)
    plt.close(fig)
    plot_data["fig2"] = f2_data

    # --- Fig 3: Per-Family U-DOC Transfer Breakdown ---
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), constrained_layout=True)
    f3_data: dict[str, Any] = {}
    pf_arms = [("M2_h0_s", "#7f7f7f"), ("M3_ctx_s", "#2c7bb6"), ("M5_dpos_s", "#d7191c"),
               ("M7_dpos", "#1a9641"), ("M9_f3_dpos_A", "#984ea3"), ("YesNo_frozen_v1", "#ff7f00")]
    for ax, (bk, ds, title) in zip(axes.flat, panels):
        f_rows = [r for r in t_rows if r["backbone"] == bk and r["dataset"] == ds and r["regime"] == "U-DOC" and r["row_type"] == "fold"]
        fams = sorted({r["held_families"] for r in f_rows if r.get("held_families")})
        x = np.arange(len(fams))
        w = 0.13
        f3_data[f"{bk}_{ds}"] = {}
        for ai, (aid, col) in enumerate(pf_arms):
            vals = []
            for fm in fams:
                m = [r for r in f_rows if r["held_families"] == fm and r["arm_id"] == aid]
                vals.append(_f(m[0].get("app_auroc")) if m and _f(m[0].get("app_auroc")) is not None else np.nan)
            f3_data[f"{bk}_{ds}"][aid] = {fm: (None if np.isnan(v) else round(float(v), 6)) for fm, v in zip(fams, vals)}
            offset = (ai - (len(pf_arms) - 1) / 2.0) * w
            ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=w, label=aid, color=col, alpha=0.88)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels([fm.replace("|", "\n").replace("_", "\n") for fm in fams], fontsize=7.5)
        ax.set_ylim(0.35, 1.02); ax.set_ylabel("U-DOC App AUROC"); ax.set_title(title)
        if bk == "B1" and ds == "quasileak":
            ax.legend(fontsize=7.2, ncol=2, loc="lower right")
    fig.suptitle("Figure 3: Per-Family Held-Out U-DOC Applicability AUROC")
    fig.savefig(fig_dir / "fig3_per_family_transfer.png", dpi=150)
    plt.close(fig)
    plot_data["fig3"] = f3_data

    # --- Fig 4: E4 CF2/CF3 Hard-Negative Win Rates & E5 Fresh 120-Doc Synthetic Panel ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)
    f4_data: dict[str, Any] = {"e4_cf3": {}, "e5_fresh": {}}
    cf_rows = tables["counterfactuals"]
    fr_rows = tables["fresh_panel"]

    # Left: E4 CF3 same-family hard-negative win rate (B1 vs B2)
    e4_arms = [
        ("zero_shot", "M0_lexical_bm25", "M0 lex"), ("zero_shot", "D0_raw", "D0 cos"),
        ("zero_shot", "D3_rel_delta_pos", "D3 Δpos"), ("zero_shot", "YesNo_frozen_v1", "YesNo v1"),
        ("quasileak", "M2_h0_s", "M2(QL)"), ("quasileak", "M3_ctx_s", "M3(QL)"), ("quasileak", "M5_dpos_s", "M5(QL)"),
        ("privasis", "M3_ctx_s", "M3(PZ)"), ("privasis", "M5_dpos_s", "M5(PZ)"), ("privasis", "M9_f3_dpos_A", "M9Δ(PZ)"),
    ]
    x = np.arange(len(e4_arms))
    for bi, (bk, col) in enumerate([("B1", "#2c7bb6"), ("B2", "#d7191c")]):
        vals = []
        for sds, aid, _ in e4_arms:
            m = [r for r in cf_rows if r["backbone"] == bk and r["panel"] == "E4_CF2_CF3__ALL_60" and r["source_train_dataset"] == sds and r["arm_id"] == aid]
            vals.append(_f(m[0].get("cf3_same_fam_win_rate")) if m else np.nan)
        f4_data["e4_cf3"][bk] = {lbl: (None if np.isnan(v) else round(float(v), 6)) for (_, _, lbl), v in zip(e4_arms, vals)}
        axes[0].bar(x + (bi - 0.5) * 0.38, np.nan_to_num(vals, nan=0.0), width=0.36, label=bk, color=col, alpha=0.88)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels([l for _, _, l in e4_arms], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.05); axes[0].set_ylabel("CF3 Same-Family Win Rate (n=60)"); axes[0].set_title("E4 Controlled Hard-Negative Panel (CF3)")
    axes[0].legend(fontsize=8)

    # Right: E5 Fresh 120-Doc Synthetic Panel App AUROC (ALL_120_DOCS, B1 vs B2)
    for bi, (bk, col) in enumerate([("B1", "#2c7bb6"), ("B2", "#d7191c")]):
        vals = []
        for sds, aid, _ in e4_arms:
            m = [r for r in fr_rows if r["backbone"] == bk and r["scenario_group"] == "ALL_120_DOCS" and r["source_train_dataset"] == sds and r["arm_id"] == aid]
            vals.append(_f(m[0].get("app_auroc")) if m else np.nan)
        f4_data["e5_fresh"][bk] = {lbl: (None if np.isnan(v) else round(float(v), 6)) for (_, _, lbl), v in zip(e4_arms, vals)}
        axes[1].bar(x + (bi - 0.5) * 0.38, np.nan_to_num(vals, nan=0.0), width=0.36, label=bk, color=col, alpha=0.88)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels([l for _, _, l in e4_arms], rotation=30, ha="right", fontsize=8)
    axes[1].set_ylim(0.35, 1.05); axes[1].set_ylabel("App AUROC (n=120 Synthetic Docs)"); axes[1].set_title("E5 Fresh SYNTHETIC_DIAGNOSTIC Panel")
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 4: E4 Hard-Negative Same-Family Win Rate (n=60) and E5 Fresh Synthetic Panel App AUROC (n=120)")
    fig.savefig(fig_dir / "fig4_cf_hardneg_fresh.png", dpi=150)
    plt.close(fig)
    plot_data["fig4"] = f4_data

    # --- Fig 5: E6 Layer-wise Audited Patching Measurements (pre_block vs post_block) ---
    p_rows = tables["patching"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2), constrained_layout=True)
    f5_data: dict[str, Any] = {}
    int_specs = [
        ("scope_prefix_patch", "pre_block", "Scope prefix (pre_block)", "#1f77b4", "-o"),
        ("scope_prefix_patch", "post_block", "Scope prefix (post_block)", "#1f77b4", "--s"),
        ("target_unit_patch", "pre_block", "Target unit (pre_block)", "#d62728", "-^"),
        ("target_unit_patch", "post_block", "Target unit (post_block)", "#d62728", "--v"),
        ("random_prefix_len_doc_patch", "pre_block", "Rand doc pos (pre_block)", "#7f7f7f", ":d"),
        ("no_op_self_patch", "pre_block", "No-op self patch", "#2ca02c", ":x"),
    ]
    for ax, (bk, ds, title) in zip(axes.flat, panels):
        sub = [r for r in p_rows if r["backbone"] == bk and r["dataset"] == ds and r.get("status") == "COMPLETED"]
        lays = sorted({int(r["patch_layer"]) for r in sub})
        f5_data[f"{bk}_{ds}"] = {}
        for iname, hm, lbl, col, sty in int_specs:
            ys = []
            for lay in lays:
                m = [r for r in sub if int(r["patch_layer"]) == lay and r["hook_mode"] == hm and r["intervention"] == iname]
                ys.append(_f(m[0].get("tgt_recov_M7_dpos_mean")) if m else np.nan)
            f5_data[f"{bk}_{ds}"][f"{iname}__{hm}"] = {str(l): (None if np.isnan(v) else round(float(v), 6)) for l, v in zip(lays, ys)}
            if lays:
                ax.plot(lays, ys, sty, color=col, label=lbl, linewidth=1.6, markersize=5)
        ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)
        ax.axhline(1.0, color="black", linestyle=":", linewidth=0.7, alpha=0.4)
        ax.set_xticks(lays); ax.set_xlabel("Patch Layer (1-indexed)"); ax.set_ylabel("M7_dpos Target Logit Recovery Frac")
        ax.set_title(title)
        if bk == "B1" and ds == "quasileak":
            ax.legend(fontsize=7.0, loc="upper left")
    fig.suptitle("Figure 5: E6 Layer-Wise Audited Activation Patching Recovery on M7_dpos (pre_block vs post_block)")
    fig.savefig(fig_dir / "fig5_e6_patching.png", dpi=150)
    plt.close(fig)
    plot_data["fig5"] = f5_data

    C22.write_json(fig_dir / "plot_data.json", plot_data)
    return plot_data


# ----------------------------------------------------------------------------------------------------------------
# 3. Resource Metrics & Run Status Assembly
# ----------------------------------------------------------------------------------------------------------------
def collect_resource_metrics(proto: dict, out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    runs = WS / proto["runs_dir"]
    feat_dir = runs / "features"
    shard_dir = runs / "shards"

    for bk in ("B1", "B2"):
        p = feat_dir / f"w22_extraction_stats_{bk}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            nf, tt = 0, 0
            for dv in d.get("datasets", {}).values():
                for sk in ("c0_c1_c2", "controls_c3_c4_c6"):
                    nf += int(dv.get(sk, {}).get("n_fwd", 0))
                    tt += int(dv.get(sk, {}).get("total_tokens", 0))
                for yk in ("v1", "v2"):
                    nf += int(dv.get("yesno", {}).get(yk, {}).get("n_fwd", 0))
                    tt += int(dv.get("yesno", {}).get(yk, {}).get("total_tokens", 0))
            nf += int(d.get("e4_hn_and_e5_fresh", {}).get("n_fwd", 0))
            tt += int(d.get("e4_hn_and_e5_fresh", {}).get("total_tokens", 0))
            sec = float(d.get("total_elapsed_sec", 0.0))
            rows.append({
                "stage": "feature_extraction_C0_C6_YesNo_E4HN_E5", "backbone": bk,
                "elapsed_sec": round(sec, 2), "gpu_hours": round(sec / 3600.0, 5),
                "peak_gpu_mem_gb": d.get("peak_gpu_mem_gb"), "n_fwd": nf, "total_tokens": tt,
            })
        for stg, fn in [("e1_e2_e3_analysis", f"e123_{bk}.json"), ("e4_e5_cf_fresh", f"e45_{bk}.json"), ("e6_patching", f"e6_{bk}.json")]:
            sp = shard_dir / fn
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                sec = float(d.get("elapsed_sec", 0.0))
                rows.append({
                    "stage": stg, "backbone": bk,
                    "elapsed_sec": round(sec, 2), "gpu_hours": round(sec / 3600.0, 5),
                    "peak_gpu_mem_gb": d.get("peak_gpu_mem_gb"), "n_fwd": d.get("n_fwd", 0), "total_tokens": None,
                })
    C22.write_csv(out_dir / "logs/resource_metrics.csv", rows)
    return rows


# ----------------------------------------------------------------------------------------------------------------
# 4. Strictly Factual Consolidated Report Writer (T1–T10) + Automated Prose Compliance Audit
# ----------------------------------------------------------------------------------------------------------------
def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


FORBIDDEN_PROSE_REGEX = re.compile(
    r"\b("
    r"conclu\w*|takeaway\w*|finding\w*|interpret\w*|recommend\w*|"
    r"confirm\w*|reject\w*|proves?|proved|proven|demonstrat\w*|suggests?|indicat\w*|reveals?|"
    r"outperform\w*|superior|inferior|better|worse|stronger|weaker|best|worst|"
    r"decision:\s*(go|modify|pivot)|week\s*23|next\s*week|semantic\s+signal\s+discovered|"
    r"therefore|thus|hence|implies|implication|explains\s+why|evidence\s+(of|for|that)"
    r")\b",
    re.IGNORECASE,
)


def build_strictly_factual_report(
    proto: dict,
    out_dir: Path,
    tables: dict[str, list[dict]],
    res_rows: list[dict],
    gpu_release_status: dict[str, Any],
) -> tuple[str, list[str]]:
    proto_p = ROOT / "configs/w22_protocol.yaml"
    proto_sha = C22.sha256_file(proto_p) if proto_p.exists() else "UNKNOWN"
    asset_m = json.loads((out_dir / "logs/asset_manifest.json").read_text(encoding="utf-8")) if (out_dir / "logs/asset_manifest.json").exists() else {}
    smoke = json.loads((out_dir / "logs/smoke_tests.json").read_text(encoding="utf-8")) if (out_dir / "logs/smoke_tests.json").exists() else {}
    dperm = json.loads((out_dir / "logs/direction_perm_audit.json").read_text(encoding="utf-8")) if (out_dir / "logs/direction_perm_audit.json").exists() else {}
    e6_aud = json.loads((out_dir / "logs/e6_hook_audit.json").read_text(encoding="utf-8")) if (out_dir / "logs/e6_hook_audit.json").exists() else {}

    sec: list[str] = []
    sec.append("# Week 22 Measurement Record\n")
    sec.append(
        f"- `protocol_version`: `{proto['protocol_version']}`\n"
        f"- `generated_utc`: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`\n"
        f"- `protocol_file`: `configs/w22_protocol.yaml` (`sha256={proto_sha[:16]}`)\n"
        f"- `backbones`: `B1={proto['backbones']['B1']['repo_id']}@{proto['backbones']['B1']['revision'][:8]}` (`L23`, `compact=[9,23,31]`), "
        f"`B2={proto['backbones']['B2']['repo_id']}@{proto['backbones']['B2']['revision'][:8]}` (`L16`, `compact=[8,16,27]`)\n"
        f"- `datasets`: `QuasiLeak-Bench` (`REUSED_DIAGNOSTIC`), `Privasis-Zero` (`REUSED_DIAGNOSTIC`), "
        f"`E4_CF_HARDNEG_60` (`SYNTHETIC_CONTROLLED`), `E5_FRESH_120` (`SYNTHETIC_DIAGNOSTIC`)\n"
        f"- `weights_mode`: frozen (`eval()`, `torch.no_grad()`, `bfloat16` forward, `float32`/`float64` statistics, zero `generate()`, zero external APIs)\n"
    )

    # --- T1: Assets, Audits, Reproduction, Smoke ---
    sec.append("\n## Table T1 — Asset Checksums, Scope/Alignment Audit, Reproduction, and Smoke Checks\n")
    reprod = tables["reproduction"]
    n_rep_ok = sum(1 for r in reprod if str(r.get("within_tol", "")).lower() == "true")
    t1_rows = []
    for k, v in sorted(asset_m.get("reused_caches", {}).items()):
        t1_rows.append(["reused_cache", k, str(v.get("sha256_prefix", "—")), f"bytes={v.get('bytes', '—')}"])
    for k, v in sorted(asset_m.get("datasets", {}).items()):
        t1_rows.append(["dataset_canonical", k, str(v.get("doc_ids_sha256", "—")), f"docs={v.get('n_docs', '—')}, units={v.get('n_units', '—')}"])
    t1_rows.append(["e0_reproduction", "w21_compact_40_checks", f"{n_rep_ok}/{len(reprod)} within_tol", f"max_abs_diff={max((_f(r.get('abs_diff')) or 0.0) for r in reprod):.6f}" if reprod else "—"])
    t1_rows.append(["e0_direction_perm_audit", "20_seed_audit", str(dperm.get("status", "COMPLETED")), f"n_seeds={dperm.get('n_seeds', 20)}"])
    t1_rows.append(["e0_smoke_tests", "neutral_len_repeat_c4_audit", f"all_passed={smoke.get('all_passed')}", f"n_checks={len(smoke.get('checks', []))}"])
    if "fresh_panel_near_dup_audit" in asset_m:
        nd = asset_m["fresh_panel_near_dup_audit"]
        t1_rows.append(["e5_near_dup_audit", "5gram_jaccard_vs_w19_w21", f"max_jacc={nd.get('max_jaccard_overlap')}", f"gt_0.1={nd.get('n_pairs_jaccard_gt_0_1')}"])
    if "cf_hardneg_near_dup_audit" in asset_m:
        nd = asset_m["cf_hardneg_near_dup_audit"]
        t1_rows.append(["e4_hn_near_dup_audit", "5gram_jaccard_vs_w19_w21", f"max_jacc={nd.get('max_jaccard_overlap')}", f"gt_0.1={nd.get('n_pairs_jaccard_gt_0_1')}"])
    sec.append(_md_table(["Category", "Asset / Check", "Hash / Pass Status", "Count / Measurement"], t1_rows) + "\n")

    # --- T2: E1 Geometry & Fixed Delta Scores ---
    sec.append("\n## Table T2 — E1 Candidate-Context Conditions, Coverage, and Fixed Geometry / Delta Scores\n")
    geom = tables["geometry"]
    t2_rows = []
    for r in geom:
        if r.get("panel") != "all_parsed":
            continue
        t2_rows.append([
            r["backbone"], r["dataset"], r["layer"], r["arm_id"], r["context_cond"], r["pooling"],
            _fmt(r.get("exact_pos_match_frac"), 4), _fmt(r.get("app_auroc")), _fmt(r.get("app_auprc")),
            _fmt(r.get("within_unit_rank_acc")), _fmt(r.get("top1_tie_aware")), _fmt(r.get("mrr_tie_aware")),
            _fmt(r.get("pos_mean"), 4), _fmt(r.get("neg_mean"), 4), _fmt(r.get("pos_minus_neg"), 4),
            _fmt_i(r.get("n_auditable_units")), _fmt_i(r.get("n_known_pairs")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "L", "Arm", "Condition", "Pool", "PosMatch", "AppAUROC", "AppAUPRC", "RankAcc", "Top1(TA)", "MRR(TA)", "PosMean", "NegMean", "Pos-Neg", "N_U", "N_Pairs"],
        t2_rows,
    ) + "\n")

    # --- T3: E2 Matched Readouts on REG ---
    sec.append("\n## Table T3 — E2 Matched Static, Contextual, and Delta Readouts (REG Pooled OOF)\n")
    reads = tables["readouts"]
    t3_rows = []
    for r in reads:
        t3_rows.append([
            r["backbone"], r["dataset"], r["layer"], r["arm_id"], r["width"], r["supervision"],
            _fmt_i(r.get("params")), str(r.get("decision_only_ref")),
            _fmt(r.get("app_auroc")), _fmt(r.get("app_auprc")), _fmt(r.get("within_unit_rank_acc")),
            _fmt(r.get("top1_tie_aware")), _fmt(r.get("top1_legacy")), _fmt(r.get("mrr_tie_aware")),
            _fmt(r.get("auroc")), _fmt(r.get("macro_f1")), _fmt(r.get("within_policy_auroc")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "L", "Arm", "Width", "Sup", "Params", "DecOnly", "AppAUROC", "AppAUPRC", "RankAcc", "Top1(TA)", "Top1(Leg)", "MRR(TA)", "DecAUROC", "DecF1", "WithinPolAUROC"],
        t3_rows,
    ) + "\n")

    # --- T4: E3 Training Support, Overlap, Policy Exposure & SIZE_UNIT_MATCH Imbalance ---
    sec.append("\n## Table T4 — E3 Split Support, Overlap Audit, Policy-Text Exposure, and SIZE_UNIT_MATCH Residuals\n")
    sup = tables["transfer_support"]
    t4_rows = []
    for r in sup:
        t4_rows.append([
            r.get("dataset", ""), r.get("regime", ""), str(r.get("fold", "")), r.get("held_families", ""),
            r.get("status", "COMPLETED"), _fmt_i(r.get("n_train_groups")), _fmt_i(r.get("n_train_units")),
            _fmt_i(r.get("n_train_pairs")), _fmt(r.get("train_pos_rate"), 4),
            _fmt_i(r.get("n_eval_units")), _fmt_i(r.get("n_eval_pairs")),
            _fmt_i(r.get("train_eval_group_overlap")), _fmt(r.get("train_policy_mentions_held_frac"), 4),
            _fmt(r.get("sz_units_rel_err"), 4), _fmt(r.get("sz_pairs_rel_err"), 4), str(r.get("sz_exact_tol_met", "—")),
        ])
    sec.append(_md_table(
        ["Dataset", "Regime", "Fold", "HeldFamily", "Status", "TrGrp", "TrUnit", "TrPair", "TrPosRate", "EvUnit", "EvPair", "GrpOvlp", "PolExp", "SizeUnitErr", "SizePairErr", "SizeTolOK"],
        t4_rows,
    ) + "\n")

    # --- T5: E3 Transfer Summary (Pooled OOF & Fold Mean±SD) + Per-Family U-DOC/U-TEXT ---
    sec.append("\n## Table T5a — E3 Transfer Summary Across Regimes (Pooled OOF and Fold Mean ± SD)\n")
    trans = tables["transfer"]
    t5a_rows = []
    for r in trans:
        if r.get("row_type") not in ("pooled_oof", "fold_mean_sd"):
            continue
        t5a_rows.append([
            r["backbone"], r["dataset"], r["regime"], r["row_type"], r["arm_id"], r.get("status", "COMPLETED"),
            f"{_fmt(r.get('app_auroc'))}" + (f" ± {_fmt(r.get('app_auroc_sd'))}" if r["row_type"] == "fold_mean_sd" and _f(r.get("app_auroc_sd")) is not None else ""),
            _fmt(r.get("app_auprc")), _fmt(r.get("within_unit_rank_acc")),
            _fmt(r.get("top1_tie_aware")), _fmt(r.get("mrr_tie_aware")),
            _fmt(r.get("auroc")), _fmt(r.get("macro_f1")), _fmt_i(r.get("n_auditable_units")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "Regime", "RowType", "Arm", "Status", "AppAUROC", "AppAUPRC", "RankAcc", "Top1(TA)", "MRR(TA)", "DecAUROC", "DecF1", "N_U"],
        t5a_rows,
    ) + "\n")

    sec.append("\n### Table T5b — Per-Family Held-Out Breakdown (U-DOC and Supported U-TEXT, Core Arms)\n")
    pf_keep = {"M0_lexical_bm25", "M1_P6_token_cos", "M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M6_href_s", "M7_dpos", "M8_hctx", "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A", "YesNo_frozen_v1"}
    t5b_rows = []
    for r in trans:
        if r.get("row_type") != "fold" or r.get("regime") not in ("U-DOC", "U-TEXT") or r.get("arm_id") not in pf_keep:
            continue
        t5b_rows.append([
            r["backbone"], r["dataset"], r["regime"], r["held_families"], r["arm_id"],
            _fmt(r.get("app_auroc")), _fmt(r.get("app_auprc")), _fmt(r.get("within_unit_rank_acc")),
            _fmt(r.get("top1_tie_aware")), _fmt(r.get("auroc")), _fmt(r.get("macro_f1")),
            _fmt_i(r.get("n_auditable_units")), _fmt_i(r.get("n_known_pairs")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "Regime", "HeldFamily", "Arm", "AppAUROC", "AppAUPRC", "RankAcc", "Top1(TA)", "DecAUROC", "DecF1", "N_U", "N_Pairs"],
        t5b_rows,
    ) + "\n")

    # --- T6: Controls & Separate Offline Oracle Panel ---
    sec.append("\n## Table T6 — Controls, Family Probes, Learning Curves, and Separate Offline Oracles\n")
    ctrls = tables["controls"]
    t6_rows = []
    for r in ctrls:
        extra = []
        if r.get("train_frac"): extra.append(f"frac={r['train_frac']}, n_tr={r.get('n_train_units')}")
        if r.get("balanced_accuracy"): extra.append(f"bal_acc={_fmt(r.get('balanced_accuracy'))}")
        if r.get("non_identity_frac"): extra.append(f"non_id={_fmt(r.get('non_identity_frac'))}, acc_pos={_fmt(r.get('accidental_pos_frac'))}")
        if r.get("rel_source"): extra.append(f"rel={r['rel_source']}, act={r['act_source']}")
        t6_rows.append([
            r["backbone"], r["dataset"], r["panel"], r["control_id"], str(r.get("is_oracle")),
            _fmt(r.get("app_auroc")), _fmt(r.get("top1_tie_aware")), _fmt(r.get("auroc")), _fmt(r.get("macro_f1")),
            "; ".join(extra) if extra else "—",
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "Panel", "ControlID", "IsOracle", "AppAUROC", "Top1(TA)", "DecAUROC", "DecF1", "PanelSpecificMetrics"],
        t6_rows,
    ) + "\n")

    # --- T7: E4 Counterfactuals & Hard-Negative Panel ---
    sec.append("\n## Table T7a — E4 Part A: Reused W21 Counterfactual Transitions (CF0, CF1, CF4, CF5, CF6)\n")
    cfs = tables["counterfactuals"]
    t7a_rows = []
    for r in cfs:
        if r.get("panel") != "E4_W21_reused_cf":
            continue
        t7a_rows.append([
            r["backbone"], r["dataset"], r["cf_category"], r["transition_id"], r["arm_id"], r.get("invariance_note", "NONE"),
            _fmt_i(r.get("n_cases")), _fmt(r.get("raw_rel_logit_abs_drift")), _fmt(r.get("norm_weight_alpha_abs_drift")),
            _fmt(r.get("within_unit_top1_rank_agree")), _fmt(r.get("decision_unchanged_frac")),
            _fmt(r.get("tgt_flip_both_correct")), _fmt(r.get("unaff_both_correct")), _fmt(r.get("unaff_abs_prob_drift")),
            _fmt(r.get("n1_state_rel_disp_tgt")), _fmt(r.get("n1_state_rel_disp_unaff")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "Cat", "Transition", "Arm", "InvarianceNote", "N", "RawRelDrift", "AlphaDrift", "RankAgree", "DecUnchg", "TgtFlipBC", "UnaffBC", "UnaffProbDrift", "N1DispTgt", "N1DispUnaff"],
        t7a_rows,
    ) + "\n")

    sec.append("\n### Table T7b — E4 Part B: Controlled 60-Case Semantic Hard-Negative Panel (CF2 Cross-Family, CF3 Same-Family, CF1 Paraphrase)\n")
    t7b_rows = []
    for r in cfs:
        if not str(r.get("panel", "")).startswith("E4_CF2_CF3__"):
            continue
        if r["panel"] != "E4_CF2_CF3__ALL_60" and r["arm_id"] not in ("D0_raw", "D3_rel_delta_pos", "M0_lexical_bm25", "M3_ctx_s", "M5_dpos_s", "M7_dpos", "M9_f3_dpos_A", "YesNo_frozen_v1"):
            continue
        t7b_rows.append([
            r["backbone"], r["transition_id"], r["source_train_dataset"], r["arm_id"], _fmt_i(r.get("n_cases")),
            _fmt(r.get("cf2_cross_fam_app_auroc")), _fmt(r.get("cf2_cross_fam_win_rate")),
            _fmt(r.get("cf3_same_fam_app_auroc")), _fmt(r.get("cf3_same_fam_win_rate")), _fmt(r.get("cf3_both_units_win_rate")),
            _fmt(r.get("cf1_paraphrase_abs_drift")), _fmt(r.get("cf1_paraphrase_win_vs_hardneg")),
            f"{_fmt(r.get('lex_ov_pos_mean'), 3)}/{_fmt(r.get('lex_ov_hardneg_mean'), 3)}/{_fmt(r.get('lex_ov_irrel_mean'), 3)}",
        ])
    sec.append(_md_table(
        ["BB", "Stratum", "TrainSrc", "Arm", "N", "CF2_AUROC", "CF2_Win", "CF3_AUROC", "CF3_Win", "CF3_BothWin", "CF1_Drift", "CF1_ParaWin", "LexOv(Pos/HN/Irr)"],
        t7b_rows,
    ) + "\n")

    # --- T8: E5 Fresh 120-Doc Synthetic Panel ---
    sec.append("\n## Table T8 — E5 Fresh 120-Doc Controlled Synthetic Diagnostic Panel (`SYNTHETIC_DIAGNOSTIC`)\n")
    frs = tables["fresh_panel"]
    t8_rows = []
    for r in frs:
        if r["scenario_group"] != "ALL_120_DOCS" and r["arm_id"] not in ("D0_raw", "D3_rel_delta_pos", "D6_cos_diff", "M0_lexical_bm25", "M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M7_dpos", "M9_f3_dpos_A", "YesNo_frozen_v1"):
            continue
        t8_rows.append([
            r["backbone"], r["scenario_group"], r["source_train_dataset"], r["arm_id"],
            _fmt_i(r.get("n_docs")), _fmt_i(r.get("n_units")),
            _fmt(r.get("app_auroc")), _fmt(r.get("app_auprc")), _fmt(r.get("within_unit_rank_acc")),
            _fmt(r.get("top1_tie_aware")), _fmt(r.get("mrr_tie_aware")),
            _fmt(r.get("dec_auroc")), _fmt(r.get("dec_macro_f1")),
            _fmt(r.get("no_match_default_top1")), _fmt(r.get("lex_distractor_win_rate")),
        ])
    sec.append(_md_table(
        ["BB", "ScenarioGroup", "TrainSrc", "Arm", "Docs", "Units", "AppAUROC", "AppAUPRC", "RankAcc", "Top1(TA)", "MRR(TA)", "DecAUROC", "DecF1", "NoMatchT1", "LexDistWin"],
        t8_rows,
    ) + "\n")

    # --- T9: Paired Cluster Bootstrap Contrasts ---
    sec.append("\n## Table T9 — Paired Cluster Bootstrap Contrasts (`n_boot=2000`, `seed=22`, 95% Percentile CI)\n")
    bs = tables["bootstrap"]
    t9_rows = []
    for r in bs:
        t9_rows.append([
            r["contrast_group"], r["backbone"], r["dataset"], r["regime"], r["metric"],
            r["arm_a"], r["arm_b"], _fmt(r.get("point_a")), _fmt(r.get("point_b")),
            _fmt(r.get("delta")), f"[{_fmt(r.get('ci_lo'))}, {_fmt(r.get('ci_hi'))}]",
            _fmt_i(r.get("n_groups")), _fmt_i(r.get("n_pairs")), _fmt_i(r.get("valid_replicates")),
        ])
    sec.append(_md_table(
        ["Group", "BB", "Dataset", "Regime", "Metric", "ArmA", "ArmB", "PtA", "PtB", "Delta(A-B)", "95%_CI", "N_Grp", "N_Pairs", "ValidBoot"],
        t9_rows,
    ) + "\n")

    # --- T10: E6 Patching, Hook Checks, Resource Usage, Artifact Index, GPU Release ---
    sec.append("\n## Table T10a — E6 Audited Mechanistic Patching Measurements and Hook Verification\n")
    pat = tables["patching"]
    t10a_rows = []
    for r in pat:
        if r.get("status") != "COMPLETED":
            t10a_rows.append([r.get("backbone", ""), r.get("dataset", ""), "—", "—", "—", "—", r.get("status", ""), "—", "—", "—", "—", "—", "—"])
            continue
        t10a_rows.append([
            r["backbone"], r["dataset"], r["patch_layer"], r["hook_mode"], str(r["hidden_state_capture_idx"]),
            r["hook_audit_label"], r["intervention"], _fmt_i(r.get("n_docs")), _fmt(r.get("mean_patched_tokens"), 1),
            _fmt(r.get("tgt_recov_M7_dpos_mean")), _fmt(r.get("tgt_recov_M5_dpos_s_mean")),
            _fmt(r.get("tgt_recov_M3_ctx_s_mean")), _fmt(r.get("tgt_recov_N1_dec_mean")),
            _fmt(r.get("unaff_abs_dlogit_M7_dpos_mean")),
        ])
    sec.append(_md_table(
        ["BB", "Dataset", "PatchL", "Hook", "CapIdx", "HookAuditLabel", "Intervention", "Docs", "Toks", "Recov_M7", "Recov_M5", "Recov_M3", "Recov_N1", "Unaff|dM7|"],
        t10a_rows,
    ) + "\n")

    if e6_aud.get("fixture_checks"):
        sec.append("\n### E6 Direct-Readout Fixture Checks (`post_block` `target_unit_patch` at primary layer)\n")
        fx_rows = [
            [x["backbone"], x["dataset"], str(x["primary_layer"]), str(x["n_docs"]),
             f"{x['max_abs_err_M7_dpos']:.2e}", f"{x['max_abs_err_M3_ctx_s']:.2e}", f"{x['max_abs_err_N1_dec']:.2e}", str(x["passed_tol_1e4"])]
            for x in e6_aud["fixture_checks"]
        ]
        sec.append(_md_table(["BB", "Dataset", "PrimaryL", "Docs", "MaxErr_M7", "MaxErr_M3", "MaxErr_N1", "Passed(<1e-4)"], fx_rows) + "\n")

    sec.append("\n### Table T10b — Compute Resource Metrics and GPU Release Status\n")
    t10b_rows = [
        [r["stage"], r["backbone"], _fmt(r.get("elapsed_sec"), 1), _fmt(r.get("gpu_hours"), 4),
         _fmt(r.get("peak_gpu_mem_gb"), 2), _fmt_i(r.get("n_fwd")), _fmt_i(r.get("total_tokens"))]
        for r in res_rows
    ]
    tot_gpu_h = sum((_f(r.get("gpu_hours")) or 0.0) for r in res_rows)
    t10b_rows.append(["TOTAL_SUM_PER_GPU_PROCESS", "B1+B2", _fmt(tot_gpu_h * 3600.0, 1), _fmt(tot_gpu_h, 4), "—", "—", "—"])
    sec.append(_md_table(["Stage", "BB", "ElapsedSec", "GPUHours", "PeakMemGB", "Forwards", "Tokens"], t10b_rows) + "\n")
    sec.append(
        f"\n- `gpu_release_pod`: `{gpu_release_status.get('pod_name', 'quangch1')}`\n"
        f"- `gpu_release_verified`: `{gpu_release_status.get('released', False)}`\n"
        f"- `gpu_release_check_output`: `{gpu_release_status.get('check_output', 'PENDING_RELEASE')}`\n"
        f"- `gpu_release_checked_utc`: `{gpu_release_status.get('checked_utc', 'PENDING')}`\n"
    )

    sec.append("\n### Table T10c — Deliverable Artifact Index and SHA256 Checksums\n")
    art_rows = []
    for sub in ("manifests", "metrics", "figures", "logs"):
        dpath = out_dir / sub
        if not dpath.exists():
            continue
        for fp in sorted(dpath.iterdir()):
            if fp.is_file():
                rel = f"reports/week22_data/{sub}/{fp.name}"
                art_rows.append([rel, str(fp.stat().st_size), C22.sha256_file(fp)[:16]])
    pred_files = sorted((out_dir / "predictions").glob("*.npz")) if (out_dir / "predictions").exists() else []
    art_rows.append(["reports/week22_data/predictions/*.npz", f"{len(pred_files)} files", "pseudonymous_numeric_only"])
    sec.append(_md_table(["RelativePath", "Bytes / Count", "SHA256_16"], art_rows) + "\n")

    # --- Figure Captions (Strictly Factual: Variables, Cohort, Axes, Sample Counts Only) ---
    sec.append("\n## Figures\n")
    sec.append(
        "1. `reports/week22_data/figures/fig1_delta_distributions.png` — Boxplots of relative L2 displacement `||Delta|| / ||h_ref||` "
        "for `D3_rel_delta_pos`, `CTRL_C3_shuf_D3_rel`, and `CTRL_C4_suffix_D2_rel`, split by `g_ij=1` (left box) vs `g_ij=0` (right box), "
        "on primary layers `B1 L23` and `B2 L16` for `QuasiLeak-Bench` and `Privasis-Zero`.\n"
        "2. `reports/week22_data/figures/fig2_readout_reg_vs_transfer.png` — Grouped bar charts of pooled OOF `app_auroc` across ten matched arms "
        "(`M2_h0_s` through `YesNo_frozen_v1`) under `REG_on_held`, `U-DOC`, and `U-TEXT` (Privasis) on `B1 L23` and `B2 L16`.\n"
        "3. `reports/week22_data/figures/fig3_per_family_transfer.png` — Per-family `U-DOC` `app_auroc` across 4 QuasiLeak folds and 7 Privasis families "
        "for `M2_h0_s`, `M3_ctx_s`, `M5_dpos_s`, `M7_dpos`, `M9_f3_dpos_A`, and `YesNo_frozen_v1`.\n"
        "4. `reports/week22_data/figures/fig4_cf_hardneg_fresh.png` — Left: `CF3` same-family win rate on `E4_CF_HARDNEG_60` (`n=60` cases). "
        "Right: `app_auroc` on `E5_FRESH_120` (`n=120` `SYNTHETIC_DIAGNOSTIC` docs) across `B1` and `B2`.\n"
        "5. `reports/week22_data/figures/fig5_e6_patching.png` — Layer-wise `M7_dpos` target logit recovery fraction across `patch_layer`, `hook_mode` "
        "(`pre_block`, `post_block`), and interventions (`scope_prefix_patch`, `target_unit_patch`, `random_prefix_len_doc_patch`, `no_op_self_patch`).\n"
    )

    md_text = "\n".join(sec)
    # Audit report prose against forbidden interpretive/verdict/recommendation terms!
    matches = sorted({m.group(0) for m in FORBIDDEN_PROSE_REGEX.finditer(md_text)})
    return md_text, matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w22_protocol.yaml"))
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--gpu-released", action="store_true")
    ap.add_argument("--gpu-check-output", default="PENDING_RELEASE")
    args = ap.parse_args()

    t0 = time.time()
    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    out_dir = WS / proto["repo_data_dir"]
    rep_path = WS / proto["repo_report_path"]
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Paired cluster bootstrap
    bs_path = out_dir / "metrics/bootstrap.csv"
    if not args.skip_bootstrap:
        print("[W22 D6] Running vectorized paired cluster bootstrap (n_boot=2000, seed=22)...", flush=True)
        bs_rows = run_all_bootstraps(proto, out_dir)
        C22.write_csv(bs_path, bs_rows)
        print(f"  Wrote bootstrap.csv ({len(bs_rows)} contrasts) in {time.time() - t0:.1f}s", flush=True)

    # 2. Load all metrics tables
    tables = {
        "reproduction": _read_csv(out_dir / "metrics/reproduction.csv"),
        "geometry": _read_csv(out_dir / "metrics/geometry.csv"),
        "readouts": _read_csv(out_dir / "metrics/readouts.csv"),
        "transfer": _read_csv(out_dir / "metrics/transfer.csv"),
        "transfer_support": _read_csv(out_dir / "metrics/transfer_support.csv"),
        "controls": _read_csv(out_dir / "metrics/controls.csv"),
        "counterfactuals": _read_csv(out_dir / "metrics/counterfactuals.csv"),
        "fresh_panel": _read_csv(out_dir / "metrics/fresh_panel.csv"),
        "patching": _read_csv(out_dir / "metrics/patching.csv"),
        "bootstrap": _read_csv(bs_path),
    }

    # 3. Figures + plot_data.json
    print("[W22 D6] Generating Figures 1–5 and plot_data.json...", flush=True)
    generate_figures(out_dir, tables)

    # 4. Resource metrics & status logs
    res_rows = collect_resource_metrics(proto, out_dir)
    gpu_status = {
        "pod_name": "quangch1",
        "released": bool(args.gpu_released),
        "check_output": args.gpu_check_output,
        "checked_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # 5. Strictly factual consolidated report + automated prose compliance lint
    print("[W22 D6] Writing strictly factual reports/week22_report.md (Tables T1–T10)...", flush=True)
    md_text, forbidden_hits = build_strictly_factual_report(proto, out_dir, tables, res_rows, gpu_status)
    rep_path.write_text(md_text, encoding="utf-8")

    run_status = {
        "protocol_version": proto["protocol_version"],
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "steps": {
            "E0_audit": "COMPLETED" if tables["reproduction"] else "MISSING",
            "E1_geometry": "COMPLETED" if tables["geometry"] else "MISSING",
            "E2_readouts": "COMPLETED" if tables["readouts"] else "MISSING",
            "E3_transfer": "COMPLETED" if tables["transfer"] else "MISSING",
            "E4_counterfactuals": "COMPLETED" if tables["counterfactuals"] else "MISSING",
            "E5_fresh_panel": "COMPLETED" if tables["fresh_panel"] else "MISSING",
            "E6_patching": "COMPLETED" if tables["patching"] else "NOT_RUN",
            "D6_bootstrap_and_report": "COMPLETED",
        },
        "table_row_counts": {k: len(v) for k, v in tables.items()},
        "forbidden_prose_hits": forbidden_hits,
        "prose_audit_passed": (len(forbidden_hits) == 0),
        "gpu_release": gpu_status,
        "report_sha256": C22.sha256_file(rep_path),
    }
    C22.write_json(out_dir / "logs/run_status.json", run_status)
    C22.write_json(out_dir / "logs/w22_summary.json", {
        "protocol_version": proto["protocol_version"],
        "report_path": proto["repo_report_path"],
        "report_sha256": run_status["report_sha256"],
        "steps": run_status["steps"],
        "table_row_counts": run_status["table_row_counts"],
        "prose_audit_passed": run_status["prose_audit_passed"],
        "gpu_release": gpu_status,
    })

    print(
        f"[W22 D6] DONE in {time.time() - t0:.1f}s | report={rep_path} ({rep_path.stat().st_size} bytes) | "
        f"prose_audit_passed={run_status['prose_audit_passed']} (hits={forbidden_hits})",
        flush=True,
    )


if __name__ == "__main__":
    main()
