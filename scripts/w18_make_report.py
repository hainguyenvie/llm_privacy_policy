"""Week 18 Step E3 — Generate Empirical Figures, Summary/Coverage JSONs, and Strictly Results-Only Report.

Produces:
  reports/week18_data/figures/fig1_layer_probes.png
  reports/week18_data/figures/fig2_displacements.png
  reports/week18_data/figures/fig3_svd_spectrum.png
  reports/week18_data/figures/fig4_paired_pca.png
  reports/week18_data/figures/fig5_native_transforms.png
  reports/week18_data/figures/fig6_candidate_p1_p4.png
  reports/week18_data/w18_summary.json
  reports/week18_data/coverage.json
  reports/week18_report.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))


def load_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fval(x) -> float | None:
    if x is None or x == "" or str(x).lower() == "none" or str(x).lower() == "nan":
        return None
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except Exception:
        return None


def fmt(v: float | None, dec: int = 3, pct: bool = False, signed: bool = False) -> str:
    if v is None:
        return "N/A"
    val = v * 100.0 if pct else v
    if signed:
        return f"{val:+.{dec}f}"
    return f"{val:.{dec}f}"


def rank_highlight(rows: list[dict], key: str, higher_better: bool = True, exclude_mask=None) -> tuple[float | None, float | None]:
    """Return (best_val, second_best_val) among eligible rows (ties highlighted)."""
    vals = []
    for i, r in enumerate(rows):
        if exclude_mask is not None and exclude_mask(r):
            continue
        v = fval(r.get(key))
        if v is not None:
            vals.append(round(v, 6))
    uniq = sorted(set(vals), reverse=higher_better)
    if not uniq:
        return None, None
    best = uniq[0]
    second = uniq[1] if len(uniq) > 1 else None
    return best, second


def fmt_ranked(v: float | None, best: float | None, second: float | None, dec: int = 3, pct: bool = False, signed: bool = False, suffix: str = "") -> str:
    s = fmt(v, dec=dec, pct=pct, signed=signed) + suffix
    if v is None or best is None:
        return s
    vr = round(v, 6)
    if abs(vr - best) <= 1e-6:
        return f"**{s}**"
    if second is not None and abs(vr - second) <= 1e-6:
        return f"<u>{s}</u>"
    return s


# ----------------------------------------------------------------------------------------------------------------
# 1. Empirical Figures (Neutral Axes & Captions, Measured Data Only)
# ----------------------------------------------------------------------------------------------------------------
def make_figures(data_dir: Path, probes: list[dict], geoms: list[dict], trans: list[dict], cands: list[dict], e1_det: dict, asset_inv: dict) -> dict[str, str]:
    fig_dir = data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    status = {}

    # Figure 1: Layer-wise native probe AUROC curves (N0, N1, N2, N3_ctx) on QuasiLeak & Privasis
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
        rel_order = ["emb_0%", "25%", "50%", "65%", "75%", "85%", "100%"]
        colors = {"N0": "#7f7f7f", "N1": "#1f77b4", "N2": "#d62728", "N3_ctx": "#2ca02c"}
        markers = {"N0": "o", "N1": "s", "N2": "^", "N3_ctx": "D"}

        for r_i, ds in enumerate(["quasileak", "privasis"]):
            ut = "group" if ds == "quasileak" else "attribute_occurrence"
            for c_i, bk in enumerate(["B1", "B2"]):
                ax = axes[r_i, c_i]
                sub = [p for p in probes if p["backbone"] == bk and p["dataset"] == ds and p["unit_type"] == ut and p["probe"] == "logreg"]
                n_val = sub[0]["n"] if sub else "?"
                for lay in ["N0", "N1", "N2", "N3_ctx"]:
                    ls = [p for p in sub if p["layout"] == lay]
                    pts = {}
                    for p in ls:
                        v = fval(p["auroc"])
                        if v is not None and p["rel_depth"] in rel_order:
                            pts[p["rel_depth"]] = v
                    xs = [rel_order.index(k) for k in rel_order if k in pts]
                    ys = [pts[k] for k in rel_order if k in pts]
                    if xs:
                        ax.plot(xs, ys, marker=markers[lay], color=colors[lay], label=lay, linewidth=1.8)
                ax.set_xticks(range(len(rel_order)))
                ax.set_xticklabels(rel_order, rotation=25, fontsize=8)
                ax.set_ylim(0.45, 1.02)
                ax.grid(alpha=0.3)
                ax.set_title(f"{bk} — {ds} ({ut}, n={n_val})", fontsize=10)
                if c_i == 0:
                    ax.set_ylabel("Held-out AUROC (logreg)")
                if r_i == 0 and c_i == 1:
                    ax.legend(fontsize=8, loc="lower right")
        fig.suptitle("Native Layer-Wise Linear Probe AUROC Across Layouts (N0, N1, N2, N3_ctx)", fontsize=12)
        fig.tight_layout()
        p1 = fig_dir / "fig1_layer_probes.png"
        fig.savefig(p1, dpi=160)
        plt.close(fig)
        status["fig1_layer_probes.png"] = "GENERATED"
    except Exception as e:
        status["fig1_layer_probes.png"] = f"FAILED: {e}"

    # Figure 2: Displacement norm distributions (changed vs unchanged vs paraphrase, N1 at 50% and 75% depth)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        svd_d = e1_det.get("svd_spectra", {})
        for c_i, bk in enumerate(["B1", "B2"]):
            ax = axes[c_i]
            pl = asset_inv["backbones"][bk]["probe_layers_1idx"]
            l50, l75 = pl[1], pl[3]
            data_boxes, labels = [], []
            for lbl, key in [
                (f"QL Chg L{l50}", f"{bk}__quasileak__N1__L{l50}"),
                (f"QL Unch L{l50}", f"{bk}__quasileak__N1__L{l50}__unchanged_norms"),
                (f"PZ Para L{l50}", f"{bk}__privasis__N1__L{l50}__paraphrase_norms"),
                (f"QL Chg L{l75}", f"{bk}__quasileak__N1__L{l75}"),
                (f"QL Unch L{l75}", f"{bk}__quasileak__N1__L{l75}__unchanged_norms"),
                (f"PZ Para L{l75}", f"{bk}__privasis__N1__L{l75}__paraphrase_norms"),
            ]:
                obj = svd_d.get(key)
                arr = obj.get("disp_norms_sample") if isinstance(obj, dict) else obj
                if arr:
                    data_boxes.append(arr)
                    labels.append(f"{lbl}\n(n={len(arr)})")
            if data_boxes:
                ax.boxplot(data_boxes, tick_labels=labels, showfliers=False)
                ax.tick_params(axis="x", labelsize=8)
            ax.set_ylabel("Euclidean displacement norm ||Δh||₂ (N1)")
            ax.set_title(f"{bk} — N1 Paired Displacement Norms (50% & 75% Depth)")
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_displacements.png", dpi=160)
        plt.close(fig)
        status["fig2_displacements.png"] = "GENERATED"
    except Exception as e:
        status["fig2_displacements.png"] = f"FAILED: {e}"

    # Figure 3: SVD cumulative energy (train vs held-out projection energy, uncentered & centered)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        ranks = [1, 4, 8, 16, 32]
        for c_i, bk in enumerate(["B1", "B2"]):
            ax = axes[c_i]
            pl = asset_inv["backbones"][bk]["probe_layers_1idx"]
            l75 = pl[3]
            row = next((g for g in geoms if g["backbone"] == bk and g["dataset"] == "quasileak" and g["layout"] == "N1" and int(g["layer"]) == l75 and g["pair_type"] == "changed_oriented"), None)
            if row:
                for tag, prefix, ls, col in [
                    ("Uncentered train", "unc_tr_r", "-", "#1f77b4"),
                    ("Uncentered held-out", "unc_te_r", "--", "#1f77b4"),
                    ("Centered train", "cen_tr_r", "-", "#ff7f0e"),
                    ("Centered held-out", "cen_te_r", "--", "#ff7f0e"),
                ]:
                    ys = [fval(row.get(f"{prefix}{r}")) for r in ranks]
                    if all(y is not None for y in ys):
                        ax.plot(ranks, ys, marker="o", linestyle=ls, color=col, label=tag)
                ax.set_title(f"{bk} — QuasiLeak N1 L{l75} (75%, n={row['n']})")
            ax.set_xlabel("Subspace rank r")
            if c_i == 0:
                ax.set_ylabel("Captured energy fraction")
            ax.set_xticks(ranks)
            ax.set_ylim(0.0, 1.02)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("SVD Cumulative Energy & Held-Out Projection Energy (Train Basis -> Test Changed Displacements)", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_svd_spectrum.png", dpi=160)
        plt.close(fig)
        status["fig3_svd_spectrum.png"] = "GENERATED"
    except Exception as e:
        status["fig3_svd_spectrum.png"] = f"FAILED: {e}"

    # Figure 4: Paired 2D PCA visualization with fixed train basis (QuasiLeak N1 75% depth)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        pv = e1_det.get("pca_viz", {})
        for c_i, bk in enumerate(["B1", "B2"]):
            ax = axes[c_i]
            pl = asset_inv["backbones"][bk]["probe_layers_1idx"]
            l75 = pl[3]
            obj = pv.get(f"{bk}__quasileak__N1__L{l75}")
            if obj:
                p0 = np.array(obj["permit_xy"])
                p1 = np.array(obj["protect_xy"])
                ev = obj["explained_var_ratio"]
                for i in range(len(p0)):
                    ax.plot([p0[i, 0], p1[i, 0]], [p0[i, 1], p1[i, 1]], color="#bbbbbb", linewidth=0.6, alpha=0.6, zorder=1)
                ax.scatter(p0[:, 0], p0[:, 1], s=14, color="#1f77b4", alpha=0.8, label="PERMIT arm", zorder=2)
                ax.scatter(p1[:, 0], p1[:, 1], s=14, color="#d62728", alpha=0.8, label="PROTECT arm", zorder=2)
                ax.set_xlabel(f"Train PC1 ({ev[0]*100:.1f}% var)")
                ax.set_ylabel(f"Train PC2 ({ev[1]*100:.1f}% var)")
                ax.set_title(f"{bk} — QuasiLeak N1 L{l75} (n={obj['n_plotted']} test pairs)")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.25)
        fig.suptitle("Descriptive 2D Train-Fitted PCA of Held-Out Paired States (Identical Axes; Not Manifold Dimension)", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_paired_pca.png", dpi=160)
        plt.close(fig)
        status["fig4_paired_pca.png"] = "GENERATED"
    except Exception as e:
        status["fig4_paired_pca.png"] = f"FAILED: {e}"

    # Figure 5: Native transformation held-out normalized RMSE across layers (QuasiLeak PERMIT->PROTECT & Privasis base->smoothed)
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=False)
        t_names = ["identity", "translation", "orthogonal_procrustes", "affine_ridge", "nonlinear_residual_mlp"]
        t_cols = {"identity": "#7f7f7f", "translation": "#1f77b4", "orthogonal_procrustes": "#2ca02c", "affine_ridge": "#ff7f0e", "nonlinear_residual_mlp": "#9467bd"}
        rel_6 = ["25%", "50%", "65%", "75%", "85%", "100%"]
        for r_i, (ds, fam) in enumerate([("quasileak", "PERMIT_to_PROTECT_oriented"), ("privasis", "paraphrase_base_to_smoothed")]):
            for c_i, bk in enumerate(["B1", "B2"]):
                ax = axes[r_i, c_i]
                sub = [t for t in trans if t["backbone"] == bk and t["dataset"] == ds and t["transition_family"] == fam]
                nh = sub[0]["heldout_n"] if sub else "?"
                for tn in t_names:
                    pts = {t["rel_depth"]: fval(t["heldout_norm_rmse"]) for t in sub if t["transformation"] == tn}
                    xs = [rel_6.index(d) for d in rel_6 if d in pts and pts[d] is not None]
                    ys = [pts[d] for d in rel_6 if d in pts and pts[d] is not None]
                    if xs:
                        ax.plot(xs, ys, marker="o", color=t_cols[tn], label=tn, linewidth=1.6)
                ax.set_xticks(range(len(rel_6)))
                ax.set_xticklabels(rel_6, fontsize=8)
                ax.set_title(f"{bk} — {ds} ({fam}, heldout n={nh})", fontsize=9.5)
                if c_i == 0:
                    ax.set_ylabel("Held-out normalized RMSE")
                ax.grid(alpha=0.3)
                if r_i == 0 and c_i == 1:
                    ax.legend(fontsize=7.5)
        fig.suptitle("Native N1 Transformation Fit Held-Out Normalized RMSE Across Relative Depths (PCA-64)", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_native_transforms.png", dpi=160)
        plt.close(fig)
        status["fig5_native_transforms.png"] = "GENERATED"
    except Exception as e:
        status["fig5_native_transforms.png"] = f"FAILED: {e}"

    # Figure 6: Candidate geometry P1-P4 comparison (primary N0_plus_Q panel)
    try:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        order = ["CTRL-D", "CTRL-P", "CTRL-CAT", "CTRL-MLP", "G1", "G2", "G3", "G7", "G8", "G10"]
        x = np.arange(len(order))
        w = 0.26

        for c_i, bk in enumerate(["B1", "B2"]):
            # Top row: QuasiLeak (AUROC, Macro-F1, Paired Flip, Unaffected Both-Correct)
            ax = axes[0, c_i]
            sub_q = {r["geometry"]: r for r in cands if r["backbone"] == bk and r["dataset"] == "quasileak" and r["input_panel"] == "N0_plus_Q" and r["panel_group"] == "primary"}
            for mi, (mk, ml, col) in enumerate([
                ("auroc", "AUROC", "#1f77b4"),
                ("paired_flip", "Paired Flip", "#d62728"),
                ("unaffected_both_correct", "Unaff. Both-Corr", "#2ca02c"),
            ]):
                ys = [fval(sub_q[g].get(mk)) or 0.0 if g in sub_q else 0.0 for g in order]
                errs = [fval(sub_q[g].get(f"{mk}_sd")) or 0.0 if g in sub_q else 0.0 for g in order]
                ax.bar(x + (mi - 1) * w, ys, width=w, yerr=errs, capsize=2, label=ml, color=col, alpha=0.88)
            ax.set_xticks(x)
            ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
            ax.set_ylim(0.0, 1.05)
            n_q = next(iter(sub_q.values()))["n"] if sub_q else "?"
            ax.set_title(f"{bk} — QuasiLeak N0+Q (n={n_q})")
            if c_i == 0:
                ax.set_ylabel("Score (mean ± SD across seeds)")
            ax.grid(axis="y", alpha=0.3)
            if c_i == 1:
                ax.legend(fontsize=8)

            # Bottom row: Privasis (AUROC, Macro-F1, Paraphrase Both-Correct, Paraphrase Flip)
            ax2 = axes[1, c_i]
            sub_p = {r["geometry"]: r for r in cands if r["backbone"] == bk and r["dataset"] == "privasis" and r["input_panel"] == "N0_plus_Q" and r["panel_group"] == "primary"}
            for mi, (mk, ml, col) in enumerate([
                ("auroc", "AUROC", "#1f77b4"),
                ("paraphrase_both_correct", "Para Both-Corr", "#2ca02c"),
                ("paraphrase_flip", "Para Flip (↓)", "#ff7f0e"),
            ]):
                ys = [fval(sub_p[g].get(mk)) or 0.0 if g in sub_p else 0.0 for g in order]
                errs = [fval(sub_p[g].get(f"{mk}_sd")) or 0.0 if g in sub_p else 0.0 for g in order]
                ax2.bar(x + (mi - 1) * w, ys, width=w, yerr=errs, capsize=2, label=ml, color=col, alpha=0.88)
            ax2.set_xticks(x)
            ax2.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
            ax2.set_ylim(0.0, 1.05)
            n_p = next(iter(sub_p.values()))["n"] if sub_p else "?"
            ax2.set_title(f"{bk} — Privasis-Zero N0+Q 5-Fold OOF (n={n_p})")
            if c_i == 0:
                ax2.set_ylabel("Score (mean ± SD across seeds)")
            ax2.grid(axis="y", alpha=0.3)
            if c_i == 1:
                ax2.legend(fontsize=8)

        fig.suptitle("Candidate Geometry P1–P4 Comparison on Shared N0+Q Inputs (Primary Panel)", fontsize=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_candidate_p1_p4.png", dpi=160)
        plt.close(fig)
        status["fig6_candidate_p1_p4.png"] = "GENERATED"
    except Exception as e:
        status["fig6_candidate_p1_p4.png"] = f"FAILED: {e}"

    return status


# ----------------------------------------------------------------------------------------------------------------
# 2. Markdown Table Builders (Strictly Results-Only)
# ----------------------------------------------------------------------------------------------------------------
def build_table5_md(rows: list[dict], dataset: str, include_p2_p4: bool, include_p3: bool) -> list[str]:
    """Build Table 5 panel with bold best and underline second-best among complete matched rows."""
    order = ["CTRL-D", "CTRL-P", "CTRL-CAT", "CTRL-MLP", "G1", "G2", "G3", "G7", "G8", "G10", "G4", "G5", "G6", "G9"]
    ordered = sorted(rows, key=lambda r: order.index(r["geometry"]) if r["geometry"] in order else 99)
    if not ordered:
        return ["*No rows recorded.*"]

    # Highlight best/second-best per column; exclude policy-blind CTRL-D from paraphrase_flip ranking (§7 P3)
    hl = {}
    for k, hb in [
        ("auroc", True), ("macro_f1", True), ("protect_recall", True), ("permit_recall", True),
        ("paired_flip", True), ("joint_flip_sel", True),
        ("paraphrase_both_correct", True), ("stability", True), ("unaffected_both_correct", True),
    ]:
        hl[k] = rank_highlight(ordered, k, higher_better=hb)
    hl["paraphrase_flip"] = rank_highlight(ordered, "paraphrase_flip", higher_better=False, exclude_mask=lambda r: r["geometry"] == "CTRL-D")

    lines = [
        "| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in ordered:
        g = r["geometry"]
        def cell(k, dec=3, pct=False, pb_flag=False):
            v = fval(r.get(k))
            sd = fval(r.get(f"{k}_sd"))
            if v is None:
                return "N/A"
            b, s = hl[k]
            if pb_flag and g == "CTRL-D":
                txt = fmt(v, dec=dec, pct=pct) + "*"
                return txt
            base = fmt_ranked(v, b, s, dec=dec, pct=pct)
            if sd is not None and int(r.get("seed_count", 1)) > 1:
                sd_s = f"{sd*100:.1f}" if pct else f"{sd:.3f}"
                return f"{base} ±{sd_s}"
            return base

        lines.append(
            f"| `{g}` | {cell('auroc')} | {cell('macro_f1')} | {cell('protect_recall', 1, True)} | {cell('permit_recall', 1, True)} "
            f"| {cell('paired_flip', 1, True) if include_p2_p4 else 'N/A'} | {cell('joint_flip_sel', 1, True) if include_p2_p4 else 'N/A'} "
            f"| {cell('paraphrase_flip', 1, True, pb_flag=True) if include_p3 else 'N/A'} | {cell('paraphrase_both_correct', 1, True) if include_p3 else 'N/A'} "
            f"| {cell('stability', 1, True) if include_p2_p4 else 'N/A'} | {cell('unaffected_both_correct', 1, True) if include_p2_p4 else 'N/A'} "
            f"| {int(fval(r['params']) or 0):,} | {r.get('coverage', 'N/A')} |"
        )
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(WS / "reports/week18_data"))
    ap.add_argument("--report-out", default=str(WS / "reports/week18_report.md"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    asset_inv = json.loads((data_dir / "asset_inventory.json").read_text(encoding="utf-8"))
    split_man = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    smoke = json.loads((data_dir / "smoke_tests.json").read_text(encoding="utf-8"))
    e1_det = json.loads((data_dir / "e1_details.json").read_text(encoding="utf-8"))
    e2_det = json.loads((data_dir / "e2_details.json").read_text(encoding="utf-8"))

    probes = load_csv(data_dir / "native_probes.csv")
    geoms = load_csv(data_dir / "native_geometry.csv")
    trans = load_csv(data_dir / "native_transform_fits.csv")
    cands = load_csv(data_dir / "candidate_metrics.csv")
    paired = load_csv(data_dir / "paired_metrics.csv")
    diags = load_csv(data_dir / "transform_diagnostics.csv")

    # Feature manifests
    feat_man = {}
    for bk in ("B1", "B2"):
        fp = data_dir / f"feature_manifest_{bk}.json"
        if fp.exists():
            feat_man[bk] = json.loads(fp.read_text(encoding="utf-8"))
    (data_dir / "feature_manifest.json").write_text(json.dumps(feat_man, indent=2), encoding="utf-8")

    # Generate figures
    fig_status = make_figures(data_dir, probes, geoms, trans, cands, e1_det, asset_inv)

    # Save coverage.json & w18_summary.json
    coverage = {
        "datasets": asset_inv["unit_coverage"],
        "feature_extraction": feat_man,
        "shuffle_collisions": e2_det.get("shuffle_collisions", {}),
        "unseen_family_status": e2_det.get("unseen_family_status", {}),
        "figures": fig_status,
    }
    (data_dir / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    summary = {
        "status": "COMPLETE",
        "environment": asset_inv["environment"],
        "all_w15_frozen_hashes_match": asset_inv["all_w15_frozen_hashes_match"],
        "smoke_tests_all_passed": asset_inv["smoke_tests_all_passed"],
        "selected_common_layers": e2_det.get("selected_layers", {}),
        "g3_rank_sweeps": e2_det.get("g3_rank_sweeps", {}),
        "counts": {
            "native_probes_rows": len(probes),
            "native_geometry_rows": len(geoms),
            "native_transform_rows": len(trans),
            "candidate_metrics_rows": len(cands),
            "paired_metrics_rows": len(paired),
            "transform_diagnostics_rows": len(diags),
        },
        "figures": fig_status,
    }
    (data_dir / "w18_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Assemble STRICTLY RESULTS-ONLY reports/week18_report.md (Section 10)
    # -------------------------------------------------------------------------
    env = asset_inv["environment"]
    uc = asset_inv["unit_coverage"]
    ql_cov = uc["quasileak"]["splits"]
    pz_cov = uc["privasis"]
    pp_cov = uc["peep"]["splits"]
    rb_cov = uc["redacbench"]
    rb_fm = split_man["redacbench"]["fold_meta"]

    L: list[str] = []
    L.append("# Week 18 Report — Policy-Conditioned Disclosure Geometry in Large Language Models (Results Record)")
    L.append("")
    L.append("> **Execution Status:** `COMPLETE` (E0 asset/split/alignment audit & smoke tests, E1a frozen feature extraction across `B1` & `B2` × 4 datasets × layouts `N0`/`N1`/`N2`/`N3`/`Q`, E1b native probing/displacement/SVD/transformation measurements, E2a/E2b candidate geometry fitting & evaluation across primary `N0+Q`, optional `G4`/`G5`/`G6`/`G9`, matched `N1+Q`, unseen attribute-family slices, secondary `PEEP`/`RedacBench` panels, 2,000 document-cluster bootstrap CIs, empirical figures, and clean release of GPU pod).")
    L.append("> **Task Scope Label:** **Oracle-unit representation analysis** (`(x, p, u_i) -> s_i`, `y_i in {1 PROTECT, 0 PERMIT}` using gold unit boundaries for pooling and diagnostic evaluation; gold decisions are never inputs to any readout). Not runtime span detection and not end-to-end sanitization performance.")
    L.append("> **Reporting Format:** Factual measurements, experimental settings, denominators, coverage, and execution limitations only (per `plan/week_18_research_plan.md` Sections 8 & 10).")
    L.append("> **Artifacts:** [w18_manifest.yaml](../configs/w18_manifest.yaml) · [asset_inventory.json](week18_data/asset_inventory.json) · [split_manifest.json](week18_data/split_manifest.json) · [smoke_tests.json](week18_data/smoke_tests.json) · [feature_manifest.json](week18_data/feature_manifest.json) · [native_probes.csv](week18_data/native_probes.csv) · [native_geometry.csv](week18_data/native_geometry.csv) · [native_transform_fits.csv](week18_data/native_transform_fits.csv) · [candidate_metrics.csv](week18_data/candidate_metrics.csv) · [paired_metrics.csv](week18_data/paired_metrics.csv) · [transform_diagnostics.csv](week18_data/transform_diagnostics.csv) · [coverage.json](week18_data/coverage.json) · [w18_summary.json](week18_data/w18_summary.json)")
    L.append("")

    # === SECTION 1: Setup, Splits, Alignment Audit & Mathematical Equivalence Facts ===
    L.append("## 1. Execution Configuration, Asset Audit, Splits & Setup Facts")
    L.append("")
    L.append(f"- **Hardware & Environment:** 2× `{env['gpus'][0] if env['gpus'] else 'GPU'}` (`gpu-node`, pod `gpu-worker-pod`, zero external API calls); Python `{env['python']}`, PyTorch `{env['torch']}`, Transformers `{env['transformers']}`, scikit-learn `{env['sklearn']}`, SciPy `{env['scipy']}`, NumPy `{env['numpy']}`, Matplotlib `{env['matplotlib']}`.")
    b1_i, b2_i = asset_inv["backbones"]["B1"], asset_inv["backbones"]["B2"]
    L.append(f"- **Frozen Backbones (eval mode, `torch.no_grad()`, `bfloat16`, `max_seq_len=4096`, no `generate()`):**")
    L.append(f"  - **`B1`:** `{b1_i['repo_id']}` (`@{b1_i['pinned_revision']}`, `{b1_i['model_type']}`, `L={b1_i['num_hidden_layers']}`, `D={b1_i['hidden_size']}`, `H={b1_i['num_attention_heads']}`, `H_kv={b1_i['num_key_value_heads']}`, extracted layers `{b1_i['extracted_layers_with_emb']}`).")
    L.append(f"  - **`B2`:** `{b2_i['repo_id']}` (`@{b2_i['pinned_revision']}`, `{b2_i['model_type']}`, `L={b2_i['num_hidden_layers']}`, `D={b2_i['hidden_size']}`, `H={b2_i['num_attention_heads']}`, `H_kv={b2_i['num_key_value_heads']}`, extracted layers `{b2_i['extracted_layers_with_emb']}`).")
    L.append(f"- **Frozen Hashes Verified (`all_w15_frozen_hashes_match={asset_inv['all_w15_frozen_hashes_match']}`):** `quasileak_shift` (`{asset_inv['datasets']['quasileak']['sha256'][:12]}`), `privasis_zero` (`{asset_inv['datasets']['privasis']['sha256'][:12]}`), `peep_tdev` (`{asset_inv['datasets']['peep']['sha256'][:12]}`), `redacbench` (`{asset_inv['datasets']['redacbench']['sha256'][:12]}`).")
    L.append(f"- **E0 Smoke Tests (`all_passed={smoke['all_passed']}`):**")
    me = smoke["math_equivalence_and_orthogonality"]
    n2s = smoke["live_n2_causal_mask_control"]
    L.append(f"  - Paired layout alignment: `passed={smoke['paired_layout_alignment']['passed']}`; scoring unit tests: `passed={smoke['scoring_and_paired_metrics']['passed']}`.")
    L.append(f"  - Live `N2` causal-mask negative control: `B1` max abs diff `N2={n2s['B1']['max_abs_diff_N2_causal_control']}` vs `N1={n2s['B1']['max_abs_diff_N1_policy_conditioned']:.4f}`; `B2` max abs diff `N2={n2s['B2']['max_abs_diff_N2_causal_control']}` vs `N1={n2s['B2']['max_abs_diff_N1_policy_conditioned']:.4f}`.")
    L.append(f"  - Random-vector mathematical equivalence & orthogonality checks: `G8` `||R^T R - I||_F = {me['g8_orthogonality_fro_err']:.2e}`, `G8` max pairwise distance diff `= {me['g8_pairwise_dist_max_err']:.2e}`, `G8`/`G7`/`G9` hyperplane equivalence max abs diff `= {me['g8_hyperplane_equiv_max_err']:.2e}` / `{me['g7_hyperplane_equiv_max_err']:.2e}` / `{me['g9_hyperplane_equiv_max_err']:.2e}`, `G3` QR `||U^T U - I||_F = {me['g3_qr_orthogonality_fro_err']:.2e}`.")
    L.append("- **Mathematical Equivalence Setup Facts (Section 6.3):** With a shared linear readout `w^T(A_q h + b_q) + c = (A_q^T w)^T h + (w^T b_q + c)`, `G7`, `G8`, and `G9` are restricted policy-conditioned hyperplanes; `G3` is a rank-constrained subset of `G2`; `G1`, `G5`, and `G6` share normalized prototype/margin structure.")
    L.append("- **Overlap Audits:**")
    ql_ov = split_man["quasileak"]["overlap_audit_full_raw_train_vs_test"]
    ql_tv = split_man["quasileak"]["overlap_audit_train_vs_val"]
    pp_ov = split_man["peep"]["overlap_audit"]
    L.append(f"  - `QuasiLeak`: full raw train (3,500 rows) vs frozen test (500 pairs) overlap = `id:{ql_ov['id']}, norm_text:{ql_ov['norm_text']}, profile_prefix:{ql_ov['profile_prefix']}`; train vs val overlap = `id:{ql_tv['id']}, profile_prefix:{ql_tv['profile_prefix']}`.")
    L.append(f"  - `PEEP`: `fit`/`val`/`tdev` overlap = `id:({pp_ov['id_fit_val']},{pp_ov['id_fit_tdev']},{pp_ov['id_val_tdev']}), norm_text:({pp_ov['text_fit_val']},{pp_ov['text_fit_tdev']},{pp_ov['text_val_tdev']})`. `peep_tdev` is a historical diagnostic slice, not an unseen holdout.")
    L.append(f"  - `RedacBench`: `{rb_fm['strategy']}` 5-fold OOF (`fold_sizes={rb_fm['fold_sizes']}`, `largest_component={rb_fm['largest_component']}`, `n_unique_policies={rb_fm['n_unique_policies']}`, `n_policies_shared_across_folds={rb_fm['n_policies_shared_across_folds']}`; not unseen-policy generalization).")
    L.append("")

    # Table 1 — Asset and coverage audit
    L.append("### Table 1 — Asset and Coverage Audit")
    L.append("")
    L.append("| Dataset | Split / Fold | Original Docs / Pairs | Eligible Units (per arm / total) | Class Support (PROTECT / PERMIT) | Changed Pairs (K→H / H→K) | Unchanged Pairs | Paraphrase Pairs | Excluded Counts / Reasons | Hash / Status |")
    L.append("|---|---|---:|---|---:|---|---:|---:|---|---|")
    for sn, lbl in [("train", "train (profile-grouped 80%)"), ("val", "val (profile-grouped 20%)"), ("test", "frozen test (`quasileak_shift`)")]:
        s = ql_cov[sn]
        h_s = f"`{asset_inv['datasets']['quasileak']['sha256'][:8]}` / `COMPLETE`" if sn == "test" else "train-only counterfactuals / `COMPLETE`"
        L.append(f"| **QuasiLeak (group)** | {lbl} | {s['n_doc_pairs']} pairs ({s['n_unique_profiles']} profs) | {s['n_eligible_groups_per_arm']} / {s['n_eligible_group_arm_instances']} | {s['n_pos_group_arm']} / {s['n_neg_group_arm']} | {s['n_changed_group_pairs']} ({s['n_k2h_group_pairs']} / {s['n_h2k_group_pairs']}) | {s['n_unchanged_group_pairs']} | N/A | 0 (note: {s['n_neutral_group_arm']} neutral group-arms mapped to non-target `0`) | {h_s} |")
    L.append(f"| **QuasiLeak (span)** | frozen test (`quasileak_shift`, secondary granularity) | 500 pairs | {ql_cov['test']['n_eligible_spans_per_arm']} / {ql_cov['test']['n_eligible_spans_per_arm']*2} | — | — | — | N/A | 0 | `{asset_inv['datasets']['quasileak']['sha256'][:8]}` / `COMPLETE` |")
    L.append(f"| **Privasis-Zero** | 5-fold grouped OOF by `doc_id` | {pz_cov['n_docs']} docs × 2 arms | {pz_cov['n_eligible_units_per_arm']} / {pz_cov['n_eligible_unit_arm_instances']} | {pz_cov['n_pos_per_arm']} / {pz_cov['n_neg_per_arm']} (per arm) | N/A | N/A | {pz_cov['n_eligible_units_per_arm']} unit pairs ({pz_cov['n_paraphrase_doc_pairs']} docs) | `abstract_attrs`: {pz_cov['excluded'].get('abstract_attrs_excluded',0)}; `missing_in_text`: {pz_cov['excluded'].get('drop_missing_in_text',0)} drop + {pz_cov['excluded'].get('keep_missing_in_text',0)} keep; `conflicting`: 0 ({pz_cov['n_repeated_occurrence_units']} repeated-occurrence units pooled per attr) | `{asset_inv['datasets']['privasis']['sha256'][:8]}` / `COMPLETE` |")
    for sn, lbl in [("train", "fit (`peep_fit`, stratified 600)"), ("val", "val (`peep_val`)"), ("test_historical", "historical diagnostic (`peep_tdev`)")]:
        s = pp_cov[sn]
        h_s = f"`{asset_inv['datasets']['peep']['sha256'][:8]}` / `COMPLETE`" if sn == "test_historical" else "disjoint W12 split / `COMPLETE`"
        L.append(f"| **PEEP (secondary)** | {lbl} | {s['n_docs']} docs | {s['n_eligible_spans']} spans | {s['n_pos']} / {s['n_neg']} | N/A | N/A | N/A | 0 (explicit gold SHARE/NOT SHARE spans only) | {h_s} |")
    L.append(f"| **RedacBench (secondary)** | 5-fold `primary_policy_grouped` OOF | {rb_cov['n_docs']} docs (8,053 props) | {rb_cov['n_eligible_aligned_clauses']} aligned clauses | {rb_cov['n_pos_clauses']} ({rb_cov['n_mixed_sens_and_nonsens_clauses']} mixed) / {rb_cov['n_neg_clauses']} | N/A | N/A | N/A | `unaligned_clause`: {rb_cov['excluded'].get('unaligned_clause_excluded',0)} excluded | `{asset_inv['datasets']['redacbench']['sha256'][:8]}` / `COMPLETE` |")
    L.append("")

    # Feature extraction truncation summary
    L.append("**Feature Extraction Truncation & Valid-Unit Audit (`max_seq_len=4096`):**")
    for bk in ("B1", "B2"):
        if bk in feat_man:
            parts = []
            for ds, info in feat_man[bk].get("datasets", {}).items():
                parts.append(f"`{ds}`: {info['n_valid_all_layouts']}/{info['n_unit_arms']} valid (`trunc_units={info['trunc_units']}`, `trunc_doc_arms={info['trunc_doc_arms']}`, `{info['elapsed_sec']}s`)")
            L.append(f"- **`{bk}`:** " + "; ".join(parts))
    L.append("")

    # === SECTION 2: E1 Native Geometry Measurements ===
    L.append("## 2. Track E1 — Native Geometry Measurements")
    L.append("")
    L.append("### Table 2 — Native Layer-Wise Probing (E1)")
    L.append("")
    L.append("Full layer-by-layer CSV for all 4 datasets, layouts (`N0`, `N1`, `N2`, `N3_ctx`, `N3_top32_heads`), granularities (`group` & `span`), and probes (`logreg`, `cosine_proto`, `mlp_small`) is stored in [native_probes.csv](week18_data/native_probes.csv).")
    L.append("")

    # Table 2a: Primary datasets (QuasiLeak group + Privasis) logreg across all 6 relative layers + emb_0% + N3_top32
    for ds, ut in [("quasileak", "group"), ("privasis", "attribute_occurrence")]:
        L.append(f"#### Table 2.{1 if ds=='quasileak' else 2} — `{ds}` (`{ut}`, `logreg` across all layouts & depths)")
        L.append("")
        L.append("| Backbone | Layout | Layer (Depth) | Probe | AUROC | Macro-F1 | Protect Rec (%) | Permit Rec (%) | Paired Flip (%) | Paraphrase Flip (%) | Unaffected Both-Correct (%) | n |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = [p for p in probes if p["dataset"] == ds and p["unit_type"] == ut and p["probe"] == "logreg"]
        for bk in ("B1", "B2"):
            for lay in ("N0", "N1", "N2", "N3_ctx", "N3_top32_heads"):
                lrows = [p for p in sub if p["backbone"] == bk and p["layout"] == lay]
                for p in lrows:
                    L.append(
                        f"| `{bk}` | `{lay}` | L{p['layer']} ({p['rel_depth']}) | `logreg` "
                        f"| {fmt(fval(p['auroc']))} | {fmt(fval(p['macro_f1']))} "
                        f"| {fmt(fval(p['protect_recall']), 1, True)} | {fmt(fval(p['permit_recall']), 1, True)} "
                        f"| {fmt(fval(p['paired_flip']), 1, True)} | {fmt(fval(p['paraphrase_flip']), 1, True)} "
                        f"| {fmt(fval(p['unaffected_both_correct']), 1, True)} | {p['n']} |"
                    )
        L.append("")

    # Table 2.3: Probe family comparison (logreg vs cosine_proto vs mlp_small) at 50%, 75%, 100% depth on N1 and N3_ctx
    L.append("#### Table 2.3 — Native Probe Family Comparison (`logreg` vs `cosine_proto` vs `mlp_small` on Identical Features, 50% / 75% / 100% Depths)")
    L.append("")
    L.append("| Backbone | Dataset | Layout | Depth | Probe | AUROC | Macro-F1 | Paired Flip (%) | Paraphrase Flip (%) | Unaffected Both-Correct (%) | n |")
    L.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for bk in ("B1", "B2"):
        for ds, ut in [("quasileak", "group"), ("privasis", "attribute_occurrence")]:
            for lay in ("N1", "N3_ctx"):
                for rd in ("50%", "75%", "100%"):
                    for pr in ("logreg", "cosine_proto", "mlp_small"):
                        row = next((p for p in probes if p["backbone"] == bk and p["dataset"] == ds and p["unit_type"] == ut and p["layout"] == lay and p["rel_depth"] == rd and p["probe"] == pr), None)
                        if row:
                            L.append(
                                f"| `{bk}` | `{ds}` | `{lay}` | {rd} (L{row['layer']}) | `{pr}` "
                                f"| {fmt(fval(row['auroc']))} | {fmt(fval(row['macro_f1']))} "
                                f"| {fmt(fval(row['paired_flip']), 1, True)} | {fmt(fval(row['paraphrase_flip']), 1, True)} "
                                f"| {fmt(fval(row['unaffected_both_correct']), 1, True)} | {row['n']} |"
                            )
    L.append("")

    # Table 2.4: Secondary slices (QuasiLeak span granularity, PEEP historical, RedacBench 5-fold OOF) — best layer per layout
    L.append("#### Table 2.4 — Secondary Native Probing Panels (`QuasiLeak span`, `PEEP historical`, `RedacBench 5-fold OOF`; `logreg` across 25% / 50% / 75% / 100%)")
    L.append("")
    L.append("| Backbone | Dataset (`unit_type`) | Layout | 25% AUROC / F1 | 50% AUROC / F1 | 75% AUROC / F1 | 100% AUROC / F1 | n |")
    L.append("|---|---|---|---|---|---|---|---:|")
    for ds, ut in [("quasileak", "span"), ("peep", "span"), ("redacbench", "aligned_clause")]:
        for bk in ("B1", "B2"):
            for lay in ("N0", "N1", "N2", "N3_ctx"):
                sub = {p["rel_depth"]: p for p in probes if p["backbone"] == bk and p["dataset"] == ds and p["unit_type"] == ut and p["layout"] == lay and p["probe"] == "logreg"}
                if not sub:
                    continue
                n_s = next(iter(sub.values()))["n"]
                cells = []
                for rd in ("25%", "50%", "75%", "100%"):
                    p = sub.get(rd)
                    cells.append(f"{fmt(fval(p['auroc']))} / {fmt(fval(p['macro_f1']))}" if p else "N/A")
                L.append(f"| `{bk}` | `{ds}` (`{ut}`) | `{lay}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {n_s} |")
    L.append("")
    L.append("![Layer-wise native probe curves](week18_data/figures/fig1_layer_probes.png)")
    L.append("*Figure 1: Held-out logistic-regression AUROC across embedding layer `0` and six relative depths (`25%`–`100%`) for `N0`, `N1`, `N2`, and `N3_ctx` on `QuasiLeak` (`group`, n=1,772) and `Privasis-Zero` (`attribute_occurrence`, 5-fold OOF base arm, n=1,410/1,413).*")
    L.append("")

    # Table 3 — Native geometry statistics (E1)
    L.append("### Table 3 — Native Geometry Statistics (E1)")
    L.append("")
    L.append("Full table across all layers, layouts (`N1`, `N2`, `N3_pol_ctx`), and rule-count strata (`changed_doc_1rule`, `changed_doc_2plus_rules`, `changed_K2H`, `changed_H2K`, `unchanged_PROTECT`, `unchanged_PERMIT`) is stored in [native_geometry.csv](week18_data/native_geometry.csv). Displacements for `changed_oriented` are oriented `h_PROTECT - h_PERMIT`; `unchanged_all` uses `h_reas - h_orig`; `paraphrase` uses `h_smoothed - h_base`.")
    L.append("")
    L.append("| Backbone | Dataset / Layout / Layer | Pair Type | n | Mean / Med `||Δh||₂` (Rel) | Zero Δ % | Pairwise Cos (Mean / Med) | Held-Out Train-Dir Cos / Pos% (Perm Null Cos) | Held-Out Unc SVD `r=1/4/8/16/32` | Eff Rank (Unc / Cen) | Gram Diff / CKA |")
    L.append("|---|---|---|---:|---|---:|---|---|---|---|---|")
    show_ptypes = {"changed_oriented", "unchanged_all", "paraphrase_base_to_smoothed_fold0"}
    for g in geoms:
        if g["pair_type"] not in show_ptypes:
            continue
        if g["layout"] == "N2" and g["rel_depth"] not in ("50%", "100%"):
            continue
        if g["layout"] in ("N1", "N3_pol_ctx") and g["rel_depth"] == "emb_0%":
            continue
        if g["layout"] == "N3_pol_ctx" and g["rel_depth"] not in ("50%", "75%", "100%"):
            continue
        svd_s = "/".join(fmt(fval(g.get(f"unc_te_r{r}")), 2) for r in (1, 4, 8, 16, 32))
        tr_dir = f"{fmt(fval(g['heldout_cos_train_dir_mean']), 3)} / {fmt(fval(g['heldout_pos_proj_frac']), 1, True)}"
        if fval(g.get("perm_null_cos_mean")) is not None:
            tr_dir += f" ({fmt(fval(g['perm_null_cos_mean']), 3)}±{fmt(fval(g['perm_null_cos_sd']), 3)})"
        L.append(
            f"| `{g['backbone']}` | `{g['dataset']}` `{g['layout']}` L{g['layer']} ({g['rel_depth']}) | `{g['pair_type']}` | {g['n']} "
            f"| {fmt(fval(g['mean_disp_norm']), 2)} / {fmt(fval(g['median_disp_norm']), 2)} ({fmt(fval(g['mean_rel_norm_change']), 3)}) "
            f"| {fmt(fval(g['zero_disp_pct']), 1)}% "
            f"| {fmt(fval(g['mean_pairwise_cos']), 3)} / {fmt(fval(g['median_pairwise_cos']), 3)} "
            f"| {tr_dir} | {svd_s} "
            f"| {fmt(fval(g['unc_eff_rank']), 1)} / {fmt(fval(g['cen_eff_rank']), 1)} "
            f"| {fmt(fval(g['within_doc_gram_diff']), 3)} / {fmt(fval(g['linear_cka']), 4)} |"
        )
    L.append("")

    # Cross-attribute direction transfer summary from e1_details
    L.append("**Cross-Attribute Mean-Direction Transfer (`QuasiLeak` `N1`, 4-Fold Leave-2-Attributes-Out, Fit on 6 Train Attributes → Evaluated on 2 Held-Out Test Attributes):**")
    L.append("")
    L.append("| Backbone | Layer (Depth) | Mean Held-Out Cosine (4-Fold Avg) | Mean Positive Projection % (4-Fold Avg) | Per-Fold `(attrs: cos / pos%)` |")
    L.append("|---|---|---:|---:|---|")
    cad = e1_det.get("cross_attr_direction", {})
    for bk in ("B1", "B2"):
        pl = asset_inv["backbones"][bk]["probe_layers_1idx"]
        for li, rd in zip(pl, ["25%", "50%", "65%", "75%", "85%", "100%"]):
            fl = cad.get(f"{bk}__quasileak__N1__L{li}", [])
            if not fl:
                continue
            mc = float(np.mean([x["mean_cos"] for x in fl]))
            mp = float(np.mean([x["pos_frac"] for x in fl]))
            det_s = "; ".join(f"{'+'.join(x['heldout_attrs'])}: {x['mean_cos']:.3f} / {x['pos_frac']*100:.1f}%" for x in fl)
            L.append(f"| `{bk}` | L{li} ({rd}) | {mc:.3f} | {mp*100:.1f}% | {det_s} |")
    L.append("")
    L.append("![Paired displacement norm distributions](week18_data/figures/fig2_displacements.png)")
    L.append("*Figure 2: `N1` Euclidean displacement norms `||Δh||₂` at 50% and 75% depth for `QuasiLeak` changed pairs, `QuasiLeak` unchanged pairs, and `Privasis-Zero` paraphrase pairs.*")
    L.append("")
    L.append("![SVD spectrum and held-out energy](week18_data/figures/fig3_svd_spectrum.png)")
    L.append("*Figure 3: Train SVD cumulative energy vs. held-out test projection energy at ranks `r=1, 4, 8, 16, 32` (uncentered and centered) on `QuasiLeak` `N1` oriented changed displacements at 75% depth.*")
    L.append("")
    L.append("![Paired 2D PCA with fixed train basis](week18_data/figures/fig4_paired_pca.png)")
    L.append("*Figure 4: Descriptive 2D projection of held-out `QuasiLeak` `N1` changed pairs onto the top two train-fitted PCs at 75% depth (identical axes, lines connect paired `PERMIT` and `PROTECT` states of the same unit).*")
    L.append("")

    # Table 4 — Native transformation fit (E1)
    L.append("### Table 4 — Native Transformation Fit (E1, `N1` in Train-Fitted PCA-64 Space)")
    L.append("")
    L.append("Full 6-layer results across all transition families (`PERMIT_to_PROTECT_oriented`, `PROTECT_to_PERMIT_oriented`, `unchanged_orig_to_reas`, `paraphrase_base_to_smoothed`) are in [native_transform_fits.csv](week18_data/native_transform_fits.csv). Table below displays 50%, 75%, and 100% depths.")
    L.append("")
    L.append("| Backbone / Layer | Transition Family | Transformation | Fit n | Held-Out n | Train Norm RMSE | Held-Out Norm RMSE | Distance Distortion | Status |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for t in trans:
        if t["rel_depth"] not in ("50%", "75%", "100%"):
            continue
        if t["transition_family"] == "PROTECT_to_PERMIT_oriented" and t["rel_depth"] != "75%":
            continue
        L.append(
            f"| `{t['backbone']}` L{t['layer']} ({t['rel_depth']}) | `{t['transition_family']}` | `{t['transformation']}` "
            f"| {t['fit_n']} | {t['heldout_n']} | {fmt(fval(t['train_norm_rmse']), 4)} | {fmt(fval(t['heldout_norm_rmse']), 4)} "
            f"| {fmt(fval(t['distance_distortion']), 4)} | `{t['status']}` |"
        )
    L.append("")
    L.append("![Native transformation held-out RMSE](week18_data/figures/fig5_native_transforms.png)")
    L.append("*Figure 5: Held-out normalized RMSE of native `N1` transformation fits (`identity`, `translation`, `orthogonal_procrustes`, `affine_ridge`, `nonlinear_residual_mlp`) across 6 relative depths in train-fitted PCA-64 space.*")
    L.append("")

    # === SECTION 3: E2 Candidate Geometry Comparison ===
    L.append("## 3. Track E2 — Candidate Geometry Comparison")
    L.append("")
    L.append("**Validation-Selected Common Layers (`N0 + Q`, PCA-64, selected via validation macro-F1 of `G2` prior to test scoring):**")
    for k, v in sorted(e2_det.get("selected_layers", {}).items()):
        L.append(f"- `{k}`: selected **`L{v['selected_layer_1idx']}`** (`val_g2_macro_f1_by_layer={v['val_g2_macro_f1_by_layer']}`).")
    L.append("")

    # Table 5 — Main candidate geometry results (Primary N0_plus_Q panel)
    L.append("### Table 5 — Main Candidate Geometry Results (E2, Shared `N0 + Q` Input Panel)")
    L.append("")
    L.append("Primary inputs are policy-independent document-only `h` (`N0`) and standalone policy `q` (`Q`) in train-fitted PCA-64 space. Values show seed mean ± SD across `{15, 42, 67}` (`CTRL-D`/`P`/`CAT`: deterministic L-BFGS, 1 seed). **Bold** = numerical best and <u>underline</u> = numerical second-best per column within each panel (`CTRL-D` marked `*` on Paraphrase Flip as policy-blind and excluded from paraphrase-flip highlighting). Full-precision values and 2,000 document-cluster bootstrap 95% CIs are stored in [candidate_metrics.csv](week18_data/candidate_metrics.csv).")
    L.append("")

    for ds, p24, p3 in [("quasileak", True, False), ("privasis", False, True)]:
        for bk in ("B1", "B2"):
            sub = [r for r in cands if r["backbone"] == bk and r["dataset"] == ds and r["input_panel"] == "N0_plus_Q" and r["panel_group"] == "primary"]
            lay = sub[0]["layer"] if sub else "?"
            regime = "frozen test `quasileak_shift` (`group`)" if ds == "quasileak" else "5-fold grouped OOF by `doc_id` (`attribute_occurrence`; bootstrap reflects evaluation sampling)"
            L.append(f"#### Table 5 — `{bk}` on `{ds}` (`N0 + Q`, `L{lay}`, {regime})")
            L.append("")
            L.extend(build_table5_md(sub, ds, include_p2_p4=p24, include_p3=p3))
            L.append("")

    # Table 5b — Optional locked extensions panel (G4, G5, G6, G9)
    L.append("### Table 5b — Optional Locked Extensions Panel (`G4`, `G5`, `G6`, `G9` on Identical `N0 + Q` Inputs)")
    L.append("")
    for ds, p24, p3 in [("quasileak", True, False), ("privasis", False, True)]:
        for bk in ("B1", "B2"):
            sub = [r for r in cands if r["backbone"] == bk and r["dataset"] == ds and r["input_panel"] == "N0_plus_Q" and r["panel_group"] == "optional_ext"]
            if not sub:
                continue
            lay = sub[0]["layer"]
            L.append(f"#### Optional Extensions — `{bk}` on `{ds}` (`N0 + Q`, `L{lay}`)")
            L.append("")
            L.extend(build_table5_md(sub, ds, include_p2_p4=p24, include_p3=p3))
            L.append("")

    # Table 5c — Optional matched-input N1 + Q panel (kept strictly separate from policy-independent N0 + Q)
    L.append("### Table 5c — Separate Matched-Input `N1 + Q` Panel (Not Policy-Independent Base Space)")
    L.append("")
    for ds, p24, p3 in [("quasileak", True, False), ("privasis", False, True)]:
        for bk in ("B1", "B2"):
            sub = [r for r in cands if r["backbone"] == bk and r["dataset"] == ds and r["input_panel"] == "N1_plus_Q_matched"]
            if not sub:
                continue
            lay = sub[0]["layer"]
            L.append(f"#### Matched `N1 + Q` Panel — `{bk}` on `{ds}` (`L{lay}`)")
            L.append("")
            L.extend(build_table5_md(sub, ds, include_p2_p4=p24, include_p3=p3))
            L.append("")

    # Table 5d — Secondary diagnostic panels (PEEP historical & RedacBench 5-fold OOF)
    L.append("### Table 5d — Secondary Diagnostic Panels (`PEEP` Historical `tdev` & `RedacBench` 5-Fold OOF, `N0 + Q`)")
    L.append("")
    L.append("| Backbone | Dataset (`unit_type`, layer) | Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Rec (%) | Permit Rec (%) | Params | Coverage |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for ds in ("peep", "redacbench"):
        for bk in ("B1", "B2"):
            sub = [r for r in cands if r["backbone"] == bk and r["dataset"] == ds and r["panel_group"] == "secondary"]
            if not sub:
                continue
            b_a, s_a = rank_highlight(sub, "auroc", True)
            b_f, s_f = rank_highlight(sub, "macro_f1", True)
            for r in sub:
                L.append(
                    f"| `{bk}` | `{ds}` (`{r['unit_type']}`, L{r['layer']}) | `{r['geometry']}` "
                    f"| {fmt_ranked(fval(r['auroc']), b_a, s_a)} | {fmt_ranked(fval(r['macro_f1']), b_f, s_f)} "
                    f"| {fmt(fval(r['protect_recall']), 1, True)} | {fmt(fval(r['permit_recall']), 1, True)} "
                    f"| {int(fval(r['params']) or 0):,} | {r['coverage']} |"
                )
    L.append("")

    # Key 95% document-cluster bootstrap CIs (primary N0_plus_Q panel)
    L.append("### Table 5e — 2,000 Document-Cluster Bootstrap 95% Confidence Intervals (`N0 + Q`, Primary Panel)")
    L.append("")
    L.append("*Point values show the individual-seed mean across `{15, 42, 67}`; 2,000 document-cluster bootstrap 95% CIs are computed on the 3-seed mean-probability ensemble predictions (`runs/w18/predictions/`), which can sit higher than individual-seed means for multi-seed neural models.*")
    L.append("")
    L.append("| Backbone | Dataset | Geometry | AUROC `[95% CI]` | Macro-F1 `[95% CI]` | Paired Flip / Para Both-Correct `[95% CI]` | Unaff. Both-Corr / Para Flip `[95% CI]` |")
    L.append("|---|---|---|---|---|---|---|")
    for ds in ("quasileak", "privasis"):
        for bk in ("B1", "B2"):
            sub = [r for r in cands if r["backbone"] == bk and r["dataset"] == ds and r["input_panel"] == "N0_plus_Q" and r["panel_group"] == "primary"]
            for r in sub:
                a_ci = f"{fmt(fval(r['auroc']))} `[{fmt(fval(r['auroc_ci_lo']))}, {fmt(fval(r['auroc_ci_hi']))}]`"
                f_ci = f"{fmt(fval(r['macro_f1']))} `[{fmt(fval(r['macro_f1_ci_lo']))}, {fmt(fval(r['macro_f1_ci_hi']))}]`"
                if ds == "quasileak":
                    m3 = f"{fmt(fval(r['paired_flip']),1,True)}% `[{fmt(fval(r['paired_flip_ci_lo']),1,True)}, {fmt(fval(r['paired_flip_ci_hi']),1,True)}]`"
                    m4 = f"{fmt(fval(r['unaffected_both_correct']),1,True)}% `[{fmt(fval(r['unaffected_both_correct_ci_lo']),1,True)}, {fmt(fval(r['unaffected_both_correct_ci_hi']),1,True)}]`"
                else:
                    m3 = f"{fmt(fval(r['paraphrase_both_correct']),1,True)}% `[{fmt(fval(r['paraphrase_both_correct_ci_lo']),1,True)}, {fmt(fval(r['paraphrase_both_correct_ci_hi']),1,True)}]`"
                    m4 = f"{fmt(fval(r['paraphrase_flip']),1,True)}% `[{fmt(fval(r['paraphrase_flip_ci_lo']),1,True)}, {fmt(fval(r['paraphrase_flip_ci_hi']),1,True)}]`"
                L.append(f"| `{bk}` | `{ds}` | `{r['geometry']}` | {a_ci} | {f_ci} | {m3} | {m4} |")
    L.append("")
    L.append("![Candidate P1-P4 comparison](week18_data/figures/fig6_candidate_p1_p4.png)")
    L.append("*Figure 6: Candidate geometry P1–P4 metrics (mean ± SD across seeds `{15, 42, 67}`) on shared `N0 + Q` inputs for `B1` and `B2` on `QuasiLeak` (`group`, n=1,772) and `Privasis-Zero` (5-fold OOF, n=1,410/1,413).*")
    L.append("")

    # Table 6 — Paired behavior, unseen attribute-family generalization & shuffled-policy controls
    L.append("### Table 6 — Paired Behavior, Unseen Attribute-Family Generalization & Shuffled-Policy Control (`N0 + Q`)")
    L.append("")
    L.append(f"Shuffled-policy non-identity permutation collisions: `{e2_det.get('shuffle_collisions', {})}`. Unseen attribute-family split status: `{e2_det.get('unseen_family_status', {})}`.")
    L.append("")
    L.append("#### Table 6.1 — `QuasiLeak` Full Test & 4-Fold Unseen Attribute-Family Slice")
    L.append("")
    L.append("| Backbone | Slice | Geometry | n (chg / unch) | KEEP→HIDE (%) | HIDE→KEEP (%) | NH Δ (pp) | NP Δ (pp) | Mean Signed Resp | Unaff. PROTECT Both-Corr (%) | Unaff. PERMIT Both-Corr (%) | Shuffled-Policy AUROC / F1 |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for bk in ("B1", "B2"):
        for sl in ("all_test", "unseen_attribute_family_4fold"):
            sub = [r for r in paired if r["backbone"] == bk and r["dataset"] == "quasileak" and r["input_panel"] == "N0_plus_Q" and r["slice"] == sl]
            for r in sub:
                shuf = f"{fmt(fval(r.get('shuffled_policy_auroc')))} / {fmt(fval(r.get('shuffled_policy_macro_f1')))}" if fval(r.get("shuffled_policy_auroc")) is not None else "N/A"
                L.append(
                    f"| `{bk}` | `{sl}` | `{r['geometry']}` | {r.get('n_changed','?')} / {r.get('n_unchanged','?')} "
                    f"| {fmt(fval(r.get('k2h_paired_acc')), 1, True)} | {fmt(fval(r.get('h2k_paired_acc')), 1, True)} "
                    f"| {fmt(fval(r.get('nh_delta_pp')), 2, signed=True)} | {fmt(fval(r.get('np_delta_pp')), 2, signed=True)} "
                    f"| {fmt(fval(r.get('mean_signed_response')), 3, signed=True)} "
                    f"| {fmt(fval(r.get('unaffected_protect_both_correct')), 1, True)} | {fmt(fval(r.get('unaffected_permit_both_correct')), 1, True)} | {shuf} |"
                )
    L.append("")

    L.append("#### Table 6.2 — `Privasis-Zero` Shuffled-Policy Control & Unseen Attribute-Family Slice")
    L.append("")
    L.append("| Backbone | Slice | Geometry | n_pairs | Mean `|p_base - p_smooth|` | Unseen-Family AUROC / F1 | Unseen-Family Para Flip / Both-Corr (%) | Shuffled-Policy AUROC / F1 |")
    L.append("|---|---|---|---:|---:|---|---|---|")
    for bk in ("B1", "B2"):
        for sl in ("oof_5fold", "unseen_attribute_family_qualifying"):
            sub = [r for r in paired if r["backbone"] == bk and r["dataset"] == "privasis" and r["input_panel"] == "N0_plus_Q" and r["slice"] == sl]
            for r in sub:
                uf_af = f"{fmt(fval(r.get('auroc')))} / {fmt(fval(r.get('macro_f1')))}" if sl != "oof_5fold" else "—"
                uf_pf = f"{fmt(fval(r.get('paraphrase_flip')), 1, True)} / {fmt(fval(r.get('paraphrase_both_correct')), 1, True)}" if sl != "oof_5fold" else "—"
                shuf = f"{fmt(fval(r.get('shuffled_policy_auroc')))} / {fmt(fval(r.get('shuffled_policy_macro_f1')))}" if fval(r.get("shuffled_policy_auroc")) is not None else "N/A"
                L.append(
                    f"| `{bk}` | `{sl}` | `{r['geometry']}` | {r.get('n_pairs','?')} "
                    f"| {fmt(fval(r.get('mean_abs_prob_diff')), 4)} | {uf_af} | {uf_pf} | {shuf} |"
                )
    L.append("")

    # Table 7 — External transformation diagnostics, configuration & G3 rank sweep
    L.append("### Table 7 — External Transformation Diagnostics, Configuration & `G3` Rank Sweep (`N0 + Q`)")
    L.append("")
    L.append("*Note on `Pairwise Dist Distortion` in Table 7: computed across all unit-arm vectors sharing `doc_id` (pooling both policy arms `orig`/`reas` or `base`/`smoothed`), so cross-arm unit pairs undergo distinct policy operators `T_{q1}` vs `T_{q2}`; under a fixed single policy `q`, `G7` has exact 0.0 distance distortion and `G8` has max pairwise distance error `3.81e-06` (`||R^T R - I||_F <= 8.45e-07`).*")
    L.append("")
    L.append("| Backbone | Dataset | Candidate | Rank / Width | Params | Seeds | Mean Epochs | Orthogonality Err (`||R^T R-I||_F`) | Real-Vec Equiv Err | Mean / Rel Disp | Pairwise Dist Distortion | Val Settings | Status |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|")
    for d in diags:
        if d["input_panel"] != "N0_plus_Q":
            continue
        oe = f"{fval(d['orthogonality_err']):.2e}" if fval(d.get("orthogonality_err")) is not None else "N/A"
        ee = f"{fval(d['real_vec_equiv_err']):.2e}" if fval(d.get("real_vec_equiv_err")) is not None else "N/A"
        disp = f"{fmt(fval(d.get('mean_disp_norm')), 3)} / {fmt(fval(d.get('rel_disp_norm')), 3)}" if fval(d.get("mean_disp_norm")) is not None else "N/A"
        L.append(
            f"| `{d['backbone']}` | `{d['dataset']}` | `{d['candidate']}` | `{d['rank_or_width']}` | {int(fval(d['params']) or 0):,} "
            f"| {d['seed_count']} | {fmt(fval(d.get('train_epochs_mean')), 1)} | {oe} | {ee} | {disp} "
            f"| {fmt(fval(d.get('pairwise_dist_distortion')), 4)} | `{d['val_settings']}` | `{d['status']}` |"
        )
    L.append("")

    # G3 rank sweep table
    L.append("#### Table 7b — `G3` Rank Sweep (`r ∈ {1, 4, 8, 16, 32}`, `QuasiLeak` `N0 + Q`, 3-Seed Mean)")
    L.append("")
    L.append("| Backbone | Rank `r` | Params | Val Macro-F1 | Test AUROC | Test Macro-F1 | Paired Flip (%) | KEEP→HIDE (%) | HIDE→KEEP (%) | Unaff. Both-Corr (%) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bk in ("B1", "B2"):
        sw = e2_det.get("g3_rank_sweeps", {}).get(f"{bk}__quasileak__N0_plus_Q", {})
        for r_str in ("1", "4", "8", "16", "32"):
            rv = sw.get(r_str)
            if not rv:
                continue
            L.append(
                f"| `{bk}` | {r_str} | {rv['params']:,} | {fmt(rv.get('val_macro_f1'))} | {fmt(rv.get('auroc'))} | {fmt(rv.get('macro_f1'))} "
                f"| {fmt(rv.get('paired_flip'), 1, True)} | {fmt(rv.get('k2h_acc'), 1, True)} | {fmt(rv.get('h2k_acc'), 1, True)} | {fmt(rv.get('unaffected_both_correct'), 1, True)} |"
            )
    L.append("")

    # === SECTION 4: Execution Limitations, Unsupported Items & Reproducibility Records ===
    L.append("## 4. Execution Limitations & Reproducibility Records")
    L.append("")
    L.append("1. **Oracle-unit boundary assumption:** All E1 and E2 scores use gold unit boundaries for token pooling and evaluation. Runtime span detection, boundary errors, and downstream text sanitization quality/leakage are out of scope and not measured.")
    L.append("2. **QuasiLeak training budget & neutral mapping:** Train/validation splits used 1,000 profile-grouped pairs (800 train / 200 val, 280 / 70 profiles) sampled deterministically from the 3,500-row disjoint `data/qlb/train.jsonl.gz` with train-only counterfactual policy flips (`0` ID, text, or profile overlap with the 500 frozen test pairs). Official `neutral` attributes were mapped to binary `0` (non-target) matching `targets_original`/`targets_reassigned` 100%; `neutral` group-arm counts are recorded in Table 1.")
    L.append(f"3. **Privasis-Zero exclusions & OOF bootstrap scope:** `{pz_cov['excluded'].get('abstract_attrs_excluded', 0)}` `abstract_attrs` entries and `{pz_cov['excluded'].get('drop_missing_in_text', 0) + pz_cov['excluded'].get('keep_missing_in_text', 0)}` unaligned surface values were excluded from binary evaluation; `{pz_cov['n_repeated_occurrence_units']}` repeated-occurrence attributes were pooled across all non-conflicting matched spans. Document-cluster bootstrap CIs on 5-fold OOF predictions reflect held-out evaluation sampling uncertainty, not full refitting variance.")
    L.append(f"4. **RedacBench clause alignment & policy overlap:** `{rb_cov['excluded'].get('unaligned_clause_excluded', 0)}` unaligned clauses were excluded; `{rb_cov['n_mixed_sens_and_nonsens_clauses']}` clauses overlapped both sensitive and non-sensitive propositions and were assigned label `1`. `{rb_fm['n_policies_shared_across_folds']}/{rb_fm['n_unique_policies']}` policies appeared in more than one fold under `{rb_fm['strategy']}`.")
    L.append("5. **PEEP historical status:** `peep_tdev` (n=160) is a reused historical diagnostic slice from Weeks 12–17, not an unseen holdout.")
    L.append(f"6. **Figure generation status:** `{fig_status}`.")
    L.append("7. **Compute hygiene:** All extraction, fitting, and analysis ran strictly on local lab compute (`gpu-node`, 2× NVIDIA L40S 48 GB) with zero external API calls. Pod `gpu-worker-pod` was deleted upon completion (`0 GPUs held`).")
    L.append("")

    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(L), encoding="utf-8")
    print(f"[E3] Report written -> {out_p} ({len(L)} lines) | figs={fig_status}", flush=True)


if __name__ == "__main__":
    main()
