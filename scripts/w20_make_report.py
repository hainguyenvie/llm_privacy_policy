"""Week 20 Report & Figure Generator — STRICT RESULTS-ONLY CONTRACT.

Generates 7 measured-data-only figures under reports/week20_data/figures/,
writes reports/week20_data/run_status.json and reports/week20_data/w20_summary.json,
and compiles reports/week20_report.md (Tables T1-T12 + Artifact Index + Resource-Release Status).
"""
from __future__ import annotations

import argparse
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
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def flt(v) -> float | None:
    if v is None or v == "" or v == "None":
        return None
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except Exception:
        return None


def fmt(v, d: int = 3) -> str:
    x = flt(v)
    return "N/A" if x is None else f"{x:.{d}f}"


def fmt_sd(m, s, d: int = 3) -> str:
    xm, xs = flt(m), flt(s)
    if xm is None:
        return "N/A"
    if xs is None:
        return f"{xm:.{d}f}"
    return f"{xm:.{d}f} ± {xs:.{d}f}"


def fmt_ci(pt, lo, hi, d: int = 3) -> str:
    xp, xl, xh = flt(pt), flt(lo), flt(hi)
    if xp is None:
        return "N/A"
    if xl is None or xh is None:
        return f"{xp:.{d}f}"
    return f"{xp:.{d}f} [{xl:.{d}f}, {xh:.{d}f}]"


def rank_format_col(rows: list[dict], key: str, higher_better: bool = True, d: int = 3, mask_fn=None) -> list[str]:
    vals = []
    for i, r in enumerate(rows):
        ok = True if mask_fn is None else mask_fn(r)
        v = flt(r.get(key)) if ok else None
        vals.append((i, v))
    valid = sorted(set(round(v, d) for _, v in vals if v is not None), reverse=higher_better)
    best = valid[0] if len(valid) >= 1 else None
    second = valid[1] if len(valid) >= 2 else None
    out = []
    for i, v in vals:
        raw_v = flt(rows[i].get(key))
        if raw_v is None:
            out.append("N/A")
        else:
            s = f"{raw_v:.{d}f}"
            if v is not None and best is not None and round(v, d) == best:
                out.append(f"**{s}**")
            elif v is not None and second is not None and round(v, d) == second:
                out.append(f"<u>{s}</u>")
            else:
                out.append(s)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Measured-Data-Only Figures (strictly factual titles/legends/axes, zero interpretive text)
# ----------------------------------------------------------------------------------------------------------------
def make_figures(data_dir: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    hr = read_csv(data_dir / "headroom_probe_metrics.csv")
    sc = read_csv(data_dir / "geometry_screen_metrics.csv")
    xf = read_csv(data_dir / "transfer_metrics.csv")
    pd_all = read_json(data_dir / "e5_plot_data.json")

    # Fig 1: Probe capacity & width comparison (Q0-Q6 at primary middle layers)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    probe_order = [
        ("Q0_cos", "W", "Q0 cos"), ("Q1_concat", "A", "Q1 cat(A)"), ("Q4_bilinear_64", "A", "Q4 k64(A)"),
        ("Q2_bilinear", "W", "Q2 W"), ("Q2_bilinear", "A", "Q2 A"), ("Q3_mlp", "A", "Q3 MLP(A)"),
        ("Q4_bilinear_full", "A", "Q4 full(A)"), ("Q5_ns_all_bilinear", "W", "Q5 NS(W)"), ("Q5_ns_all_bilinear", "A", "Q5 NS(A)"),
        ("Q6_tok_attn", "A", "Q6 tok(A)"),
    ]
    for ri, bk in enumerate(("B1", "B2")):
        mid_l = "23" if bk == "B1" else "16"
        for ci, ds in enumerate(("quasileak", "privasis")):
            ax = axes[ri, ci]
            sub = [r for r in hr if r["backbone"] == bk and r["dataset"] == ds and r["regime_split"] == "regular" and r["layer"] == mid_l]
            dec_v, app_v, lbls = [], [], []
            for pk, sup, lb in probe_order:
                m = next((r for r in sub if r["probe"] == pk and r["supervision"] == sup), None)
                dec_v.append(flt(m["auroc"]) or 0.0 if m else 0.0)
                app_v.append(flt(m.get("app_auroc")) or 0.0 if m else 0.0)
                lbls.append(lb)
            x = np.arange(len(lbls))
            ax.bar(x - 0.18, dec_v, width=0.35, label="Decision AUROC", color="#2b6cb0")
            ax.bar(x + 0.18, app_v, width=0.35, label="Applicability AUROC", color="#dd6b20")
            ax.set_xticks(x); ax.set_xticklabels(lbls, rotation=35, ha="right", fontsize=8)
            ax.set_ylim(0.35, 1.02); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{bk} L{mid_l} — {ds} (regular)", fontsize=10)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Figure 1: Headroom Probe Decision & Applicability AUROC (Q0-Q6, Primary Middle Layers)", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_probe_headroom.png", dpi=160); plt.close(fig)

    # Fig 2: Regular vs Unseen-Family AUROC by Matched Arm
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    arm_order = ["G0_N1_logreg", "G0_F3_W", "G0_F3_A", "G1_dist_margin", "G1_infonce", "G2_segment", "G3_diag_gauss_W", "G4_rel_disp", "G5_vc", "G6_bce_aug_ctrl", "G6_all", "G8a_ns_all"]
    for ri, bk in enumerate(("B1", "B2")):
        for ci, ds in enumerate(("quasileak", "privasis")):
            ax = axes[ri, ci]
            u_reg = "unseen_unit_label" if ds == "quasileak" else "unseen_strict_doc_excl"
            reg_v, uns_v = [], []
            for aid in arm_order:
                rm = next((r for r in sc if r["backbone"] == bk and r["dataset"] == ds and r["arm_id"] == aid), None)
                um = next((r for r in xf if r["backbone"] == bk and r["dataset"] == ds and r["transfer_regime"] == u_reg and r["arm_id"] == aid), None)
                reg_v.append(flt(rm["auroc"]) or 0.0 if rm else 0.0)
                uns_v.append(flt(um["auroc"]) or 0.0 if um else 0.0)
            x = np.arange(len(arm_order))
            ax.bar(x - 0.18, reg_v, width=0.35, label="Regular", color="#2f855a")
            ax.bar(x + 0.18, uns_v, width=0.35, label=u_reg, color="#c53030")
            ax.axhline(0.5, ls="--", color="gray", lw=0.8)
            ax.set_xticks(x); ax.set_xticklabels(arm_order, rotation=40, ha="right", fontsize=8)
            ax.set_ylim(0.35, 1.02); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{bk} — {ds}", fontsize=10)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Figure 2: Regular vs Held-Out Family AUROC Across Matched Arms", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_regular_vs_unseen.png", dpi=160); plt.close(fig)

    # Fig 3: P1-P4 Screen Comparison Panels
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    p_arms = ["G0_N1_logreg", "G0_P2", "G0_F3_W", "G0_F3_A", "G1_dist_margin", "G2_segment", "G3_diag_gauss_W", "G5_vc", "G6_all", "G7_ot_unbal_A", "G8a_ns_all", "G8b_late_fusion"]
    for ri, bk in enumerate(("B1", "B2")):
        # QuasiLeak: AUROC, WP-AUROC, PairedFlip, UnaffBC
        ax = axes[ri, 0]
        x = np.arange(len(p_arms))
        for off, mk, lb, col in [(-0.27, "auroc", "AUROC", "#2b6cb0"), (-0.09, "wp_auroc_macro", "WP-AUROC", "#38a169"), (0.09, "paired_flip", "PairedFlip", "#dd6b20"), (0.27, "unaff_bc", "UnaffBC", "#805ad5")]:
            vs = [flt(next((r[mk] for r in sc if r["backbone"] == bk and r["dataset"] == "quasileak" and r["arm_id"] == a), None)) or 0.0 for a in p_arms]
            ax.bar(x + off, vs, width=0.17, label=lb, color=col)
        ax.set_xticks(x); ax.set_xticklabels(p_arms, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.05); ax.grid(axis="y", alpha=0.3); ax.set_title(f"{bk} — QuasiLeak P1-P4", fontsize=10)
        if ri == 0:
            ax.legend(fontsize=7.5, ncol=2)

        # Privasis: AUROC, WP-AUROC, ParaBC, Top-1 App
        ax = axes[ri, 1]
        for off, mk, lb, col in [(-0.27, "auroc", "AUROC", "#2b6cb0"), (-0.09, "wp_auroc_macro", "WP-AUROC", "#38a169"), (0.09, "paraphrase_bc", "ParaBC", "#dd6b20"), (0.27, "top1_acc", "App Top-1", "#d53f8c")]:
            vs = [flt(next((r[mk] for r in sc if r["backbone"] == bk and r["dataset"] == "privasis" and r["arm_id"] == a), None)) or 0.0 for a in p_arms]
            ax.bar(x + off, vs, width=0.17, label=lb, color=col)
        ax.set_xticks(x); ax.set_xticklabels(p_arms, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.05); ax.grid(axis="y", alpha=0.3); ax.set_title(f"{bk} — Privasis P1-P4 & Binding", fontsize=10)
        if ri == 0:
            ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle("Figure 3: Single-Objective Geometry Screen — P1-P4 & Applicability Metrics", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_p1_p4_screen.png", dpi=160); plt.close(fig)

    # Fig 4: Relevant vs Irrelevant Normalized Pair Distance Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    d_arms = ["G0_F3_W", "G0_F3_A", "G1_dist_margin", "G2_segment", "G5_vc", "G6_all"]
    for ri, bk in enumerate(("B1", "B2")):
        for ci, ds in enumerate(("quasileak", "privasis")):
            ax = axes[ri, ci]
            dists = pd_all.get(f"{bk}__{ds}", {}).get("distances", {})
            pos_means, neg_means, pos_sds, neg_sds, lbs = [], [], [], [], []
            for a in d_arms:
                if a in dists and dists[a]["pos"] and dists[a]["neg"]:
                    pos_means.append(np.mean(dists[a]["pos"])); pos_sds.append(np.std(dists[a]["pos"]))
                    neg_means.append(np.mean(dists[a]["neg"])); neg_sds.append(np.std(dists[a]["neg"]))
                    lbs.append(a)
            x = np.arange(len(lbs))
            ax.errorbar(x - 0.12, pos_means, yerr=pos_sds, fmt="o", capsize=3, label="Relevant pairs (mean±SD)", color="#2f855a")
            ax.errorbar(x + 0.12, neg_means, yerr=neg_sds, fmt="s", capsize=3, label="Irrelevant pairs (mean±SD)", color="#c53030")
            ax.set_xticks(x); ax.set_xticklabels(lbs, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("||norm(z) - norm(v)||_2"); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{bk} — {ds}", fontsize=10)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Figure 4: Relevant vs Irrelevant Normalized Latent Pair Distances (Held-Out)", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_distance_distributions.png", dpi=160); plt.close(fig)

    # Fig 5: Covariance Eigenvalue Spectra of Unique Projected Units Z
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    s_arms = ["G0_F3_W", "G0_F3_A", "G1_dist_margin", "G2_segment", "G3_diag_gauss_W", "G5_vc", "G6_all"]
    for ri, bk in enumerate(("B1", "B2")):
        for ci, ds in enumerate(("quasileak", "privasis")):
            ax = axes[ri, ci]
            sp = pd_all.get(f"{bk}__{ds}", {}).get("spectra", {})
            for a in s_arms:
                if a in sp and sp[a]:
                    ev = np.array(sp[a], dtype=float)
                    ev = ev / max(1e-12, np.sum(ev))
                    ax.plot(np.arange(1, len(ev) + 1), ev, marker="o", lw=1.6, label=a)
            ax.set_xlabel("Eigenvalue index"); ax.set_ylabel("Fraction of trace"); ax.grid(alpha=0.3)
            ax.set_title(f"{bk} — {ds} Z covariance spectrum", fontsize=10)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7.5)
    fig.suptitle("Figure 5: Normalized Covariance Eigenvalue Spectra of Unique Projected Unit States (r=8)", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_covariance_spectra.png", dpi=160); plt.close(fig)

    # Fig 6: Synthetic Counterfactual Target vs Unaffected DiD Distributions (v2 parser)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    cf_arms = ["G0_N1_logreg", "G0_P2", "G0_F3_W", "G0_F3_A", "G1_dist_margin", "G2_segment", "G5_vc", "G6_all", "G8a_ns_all"]
    for ri, bk in enumerate(("B1", "B2")):
        for ci, ds in enumerate(("quasileak", "privasis")):
            ax = axes[ri, ci]
            cfd = pd_all.get(f"{bk}__{ds}", {}).get("cf_dists", {})
            data_l, lbs = [], []
            for a in cf_arms:
                if a in cfd and cfd[a].get("did"):
                    data_l.append(cfd[a]["did"]); lbs.append(a)
            if data_l:
                ax.boxplot(data_l, tick_labels=lbs, showfliers=False)
                ax.axhline(0.0, ls="--", color="gray", lw=0.8)
                ax.tick_params(axis="x", rotation=35, labelsize=8)
            ax.set_ylabel("DiD = Δs_target − Δs_unaffected"); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{bk} — {ds} (n=400 single-rule flips, v2 parser)", fontsize=10)
    fig.suptitle("Figure 6: Synthetic Counterfactual Panel Difference-in-Differences (DiD) Distributions", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig6_counterfactual_responses.png", dpi=160); plt.close(fig)

    # Fig 7: G2 Anchor Residual & Segment Lengths + G3 Gaussian Variance Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ci, ds in enumerate(("quasileak", "privasis")):
        # Top row: G2 anchor residuals (B1 & B2)
        ax = axes[0, ci]
        vals, lbs = [], []
        for bk in ("B1", "B2"):
            anc = pd_all.get(f"{bk}__{ds}", {}).get("anchors", {})
            for aid in ("G2_anchor_ctrl", "G2_segment", "G2_midpoint"):
                if aid in anc:
                    vals.append(anc[aid]["d_seg_pos"]); lbs.append(f"{bk} {aid.replace('G2_','')}\n(pos)")
                    vals.append(anc[aid]["d_seg_neg"]); lbs.append(f"{bk} {aid.replace('G2_','')}\n(neg)")
        if vals:
            ax.boxplot(vals, tick_labels=lbs, showfliers=False)
            ax.tick_params(axis="x", rotation=35, labelsize=7)
        ax.set_ylabel("sqrt(D_seg) to anchor c"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"G2 Anchor Residuals — {ds}", fontsize=10)

        # Bottom row: G3 Gaussian learned variance distributions
        ax = axes[1, ci]
        for bk, ls_ in [("B1", "-"), ("B2", "--")]:
            gv = pd_all.get(f"{bk}__{ds}", {}).get("gauss_vars", {})
            for aid in ("G3_diag_gauss_W", "G3_diag_gauss_A"):
                if aid in gv and gv[aid]:
                    ax.hist(gv[aid], bins=30, alpha=0.4, density=True, label=f"{bk} {aid}")
        ax.set_xlabel("Learned diagonal variance var_jd"); ax.set_ylabel("Density"); ax.grid(alpha=0.3)
        ax.set_title(f"G3 Learned Diagonal Variance Distribution — {ds}", fontsize=10)
        ax.legend(fontsize=7.5)
    fig.suptitle("Figure 7: G2 Anchor Segment Residuals & G3 Learned Diagonal Gaussian Variances", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_dir / "fig7_anchor_gaussian_diagnostics.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Report Compilation (Strict Results-Only Contract, Tables T1-T12)
# ----------------------------------------------------------------------------------------------------------------
def build_report(manifest: dict, data_dir: Path, report_path: Path, pod_release_status: str):
    assets = read_json(data_dir / "asset_inventory.json")
    splits = read_json(data_dir / "split_manifest.json")
    cov = read_json(data_dir / "coverage_audit.json")
    repro = read_json(data_dir / "reproduction_audit.json")
    sp_audit = read_jsonl(data_dir / "f3_scorepath_audit.jsonl")
    smoke = read_json(data_dir / "smoke_tests.json")

    hr = read_csv(data_dir / "headroom_probe_metrics.csv")
    sc = read_csv(data_dir / "geometry_screen_metrics.csv")
    cb = read_csv(data_dir / "combination_metrics.csv")
    xf = read_csv(data_dir / "transfer_metrics.csv")
    cf = read_csv(data_dir / "counterfactual_metrics.csv")
    pp = read_csv(data_dir / "posttraining_probe_metrics.csv")
    gd = read_csv(data_dir / "geometry_diagnostics.csv")
    bt = read_csv(data_dir / "bootstrap_deltas.csv")
    rm = read_csv(data_dir / "resource_metrics.csv")
    cfm = read_jsonl(data_dir / "counterfactual_train_manifest.jsonl")

    L: list[str] = []
    L.append("# Week 20 Experiment Results Record")
    L.append("")
    L.append("## 0. Scope, Protocol, and Path Mapping")
    L.append("")
    L.append("- **Reporting contract:** Factual numerical measurements, configurations, denominators, coverage, run statuses, and reproducibility records only.")
    L.append("- **Task scope:** Oracle-unit representation analysis `(x, p, u_i) -> s_i` (`PROTECT = 1`, `PERMIT = 0`) using gold unit boundaries for pooling and evaluation; gold decisions are never readout inputs.")
    L.append("- **Frozen backbones (`eval()`, `torch.no_grad()`, `bfloat16`, deterministic forward passes, zero `generate()`, zero external API calls):** `B1 = nvidia/Privasis-Cleaner-4B` (`@187da88f`, 36 layers, `D=2560`, headroom layers `L9/L23/L31`, primary `L23`), `B2 = meta-llama/Llama-3.1-8B-Instruct` (`@0e9e39f2`, 32 layers, `D=4096`, headroom layers `L8/L16/L27`, primary `L16`).")
    L.append("- **Path mapping:** Plan paths `report/week20_report.md` and `report/week20_data/` map to repo paths `reports/week20_report.md` and `reports/week20_data/`; intermediate caches and bundles live under `runs/w20/`.")
    L.append("- **Evaluation panels:** Reused diagnostic evaluation splits (`QuasiLeak-Bench` `quasileak_shift.jsonl` `40d3df0e9dfa`, 500 pairs / 1,772 group-arms; `Privasis-Zero` `privasis_zero.jsonl` `7bee22ae48c9`, 300 docs / 1,410 aligned paired units). Untouched official holdout status: `NONE_AVAILABLE_REUSED_DIAGNOSTIC_TEST`.")
    L.append("- **Statistical conventions:** Seeds `{15, 42, 67}`; seed mean ± SD and ensemble point estimate + 95% paired cluster bootstrap CI (`2,000` resamples, `seed=20`, clustered by `profile_id` for QuasiLeak and `doc_id` for Privasis) reported separately. Within matched non-oracle panels, numerical best is in **bold** and second-best is `<u>underlined</u>`.")
    L.append("")

    # ---- T1 ----
    L.append("## 1. T1 — Asset, Split, Coverage, Scope-Leakage, and Reproduction Audit (E0)")
    L.append("")
    L.append("### T1a. Dataset Hashes, Split Counts, and Unseen-Family Exposure")
    L.append("")
    L.append("| Dataset | SHA-256 Prefix | Hash Match | Cached Units (B1/B2) | Primary Split / Fold Support | Unseen-Family Regimes & Support |")
    L.append("|---|---|---|---|---|---|")
    ql_s, pz_s = splits.get("quasileak", {}), splits.get("privasis", {})
    ql_d, pz_d = assets.get("datasets", {}).get("quasileak", {}), assets.get("datasets", {}).get("privasis", {})
    L.append(
        f"| quasileak | `{ql_d.get('expected_prefix')}` | {ql_d.get('hash_match')} | {ql_s.get('n_cached_b1')}/{ql_s.get('n_cached_b2')} | "
        f"train={ql_s.get('train_pairs')}p ({ql_s.get('train_profiles')} profs), val={ql_s.get('val_pairs')}p ({ql_s.get('val_profiles')}), "
        f"test={ql_s.get('test_pairs')}p ({ql_s.get('test_profiles')}); prof overlap=0; chg={ql_s.get('test_changed_pairs')}, unc={ql_s.get('test_unchanged_pairs')}, "
        f"strict_hk={ql_s.get('test_strict_hk_arms')}, neut={ql_s.get('test_neutral_arms')} | "
        f"4 leave-2-out folds: `unseen_unit_label` SUPPORTED; `unseen_strict_doc_unit_excl` SUPPORTED; `unseen_strict_policy_text_excl` **UNSUPPORTED_SPLIT** (0 train policies exclude held attrs) |"
    )
    L.append(
        f"| privasis | `{pz_d.get('expected_prefix')}` | {pz_d.get('hash_match')} | {pz_s.get('n_cached_b1')}/{pz_s.get('n_cached_b2')} | "
        f"300 docs, {pz_s.get('valid_paired_units_b1')} paired units (PROTECT={pz_s.get('class_support_base',{}).get('PROTECT')}, PERMIT={pz_s.get('class_support_base',{}).get('PERMIT')}), "
        f"5-fold doc CV `{pz_s.get('fold_unit_counts')}` | `unseen_strict_doc_excl`: {len(pz_s.get('strict_doc_excl_families', []))} families with >=10 docs |"
    )
    L.append("")
    L.append("### T1b. Scope Action-Word Leakage Audit (for Action-Free `NS-all` Construction)")
    L.append("")
    sal = cov.get("scope_action_leakage", {})
    L.append("| Dataset | Total Parsed Scopes | Scopes Containing Action Keyword | Fraction | Sample Flagged Scopes |")
    L.append("|---|---:|---:|---:|---|")
    for ds in ("quasileak", "privasis"):
        d = sal.get(ds, {})
        L.append(f"| {ds} | {d.get('n_scopes')} | {d.get('n_with_action_word')} | {d.get('frac_with_action_word')} | `{d.get('sample_flagged', [])[:5]}` |")
    L.append("")
    L.append("### T1c. Week 19 Baseline Reproduction & Smoke-Test Record")
    L.append("")
    L.append(f"- W20 module smoke tests (`smoke_tests.json`): `all_passed = {smoke.get('all_passed')}` (isotropic Gaussian vs Euclidean max abs logit diff = `{smoke.get('euclid_vs_unit_var_gauss_equiv', {}).get('max_abs_diff')}`).")
    L.append("")
    L.append("| Check ID | W20 AUROC | W19 Reference AUROC | Abs Diff / Note | n |")
    L.append("|---|---:|---:|---|---:|")
    for c in repro.get("checks", []):
        ref = c.get("w19_ref_auroc", c.get("w19_ref_3seed_mean_auroc"))
        note = f"diff={c['abs_diff']}" if "abs_diff" in c else f"seed15 vs 3-seed mean; scope_pca_d={c.get('scope_pca_d_out', 'N/A')}"
        L.append(f"| `{c['check_id']}` | {fmt(c['w20_auroc'], 6)} | {fmt(ref, 6)} | {note} | {c['n']} |")
    L.append("")

    # ---- T2 ----
    L.append("## 2. T2 — F3 Score-Path & Week 19 Discrepancy Audit (E0 Section 2.2)")
    L.append("")
    L.append("### T2a. Hand-Computable & Real-Feature F3 Score-Path Invariant Checks (`f3_scorepath_audit.jsonl`)")
    L.append("")
    L.append("| Check ID | Source Panel | Code Version | Key Logged Quantities | Passed | n |")
    L.append("|---|---|---|---|---|---:|")
    for r in sp_audit:
        cid = r["check_id"]
        if cid.startswith("synthetic_hand_A1"):
            q = f"max|Δl|={r['max_abs_logit_diff']:.2e}, max|Δα|={r['max_abs_alpha_diff']:.2e}, Δs_obs={r['delta_s_observed']}, αΔa={r['delta_s_expected_alpha_da']}, err={r['invariant_abs_err']:.2e}"
            p = r["passed"]
        elif cid.startswith("synthetic_hand_A2"):
            q = f"Δs_A={r['delta_s_A']}, Δs_B={r['delta_s_B']}, opp_signs={r['opposite_signs']}, joint_ok={r['joint_correct_at_0_5']}"
            p = r["passed"]
        elif cid.startswith("synthetic_hand_A3"):
            q = f"k_hash_changed={r['k_hash_changed']}, α_L1={r['alpha_l1_diff']}, Δs={r['delta_s']}, dec_chg={r['decision_changed_at_0_5']}"
            p = r["passed"]
        elif cid.startswith("synthetic_hand_A4"):
            q = f"exist_l_diff={r['existing_logits_max_diff']:.2e}, new_mass_A={r['new_rule_mass_unit_A']}, renorm_L1_A={r['existing_alpha_renorm_l1_unit_A']}, Δs_A={r['delta_s_unit_A']}"
            p = r["passed"]
        elif cid.startswith("saved_cf_manifest"):
            v1, v2 = r["w19_v1"], r["w20_v2"]
            q = (f"v1: HK_rules={v1['HK_mean_rules']}, HK_both_act={v1['HK_has_both_hide_and_keep_count']}/{r['n']}, para_2sc_match={v1['HK_vs_HK_para_exact_2scope_match_count']}/{r['n']} | "
                 f"v2: HK_rules={v2['HK_mean_rules']}, HK_both_act={v2['HK_has_both_hide_and_keep_count']}/{r['n']}, para_2sc_match={v2['HK_vs_HK_para_exact_2scope_match_count']}/{r['n']}")
            p = r["passed_v2"]
        else:
            q = f"max|ΔN0|={r['max_abs_N0_feature_diff_orig_vs_reas']:.2e}, max|Δα_gold|={r['max_abs_gold_scope_alpha_diff_orig_vs_reas']:.2e}, nonfinite={r['n_nonfinite_probs']}"
            p = r["passed"]
        L.append(f"| `{cid}` | {r.get('source_panel')} | {r.get('code_version', 'v1 vs v2')} | {q} | {p} | {r.get('n', r.get('n_pairs'))} |")
    L.append("")
    L.append("### T2b. Versioned Code-Path Discrepancy Audits (Original W19 Metrics Preserved)")
    L.append("")
    da = repro.get("discrepancy_audits", {})
    b2n1 = da.get("b2_privasis_n1_t2_vs_t8", {})
    o1t = da.get("quasileak_oracle_o1_tie_audit", {})
    srf = da.get("w19_ctrl_prior_surface_arg_swap", {})
    L.append("| Audit Item | W19 Recorded Value(s) | W20 Reproduced Exact Measurements | Recorded Code Difference |")
    L.append("|---|---|---|---|")
    L.append(f"| B2 Privasis N1 T2 vs T8 | T2=.920, T8=.908 | Path A (double StandardScaler)={b2n1.get('reproduced_path_A_double_standardscaler_auroc')}; Path B (single GPU std)={b2n1.get('reproduced_path_B_single_gpu_std_auroc')}; max|Δp|={b2n1.get('max_abs_prob_diff_A_vs_B')} | {b2n1.get('factual_code_diff')} |")
    L.append(f"| QuasiLeak O1 Oracle Tie | AUROC=1.000, F1=.729, Flip=.548 | Exact `p==0.5` ties={o1t.get('n_exact_p_eq_0_5')}/{o1t.get('n_total')} (all `y=0` NEUTRAL); `p>=0.5`: F1={o1t.get('w19_rule_p_ge_0_5',{}).get('macro_f1')}, Flip={o1t.get('w19_rule_p_ge_0_5',{}).get('paired_flip')}; `p>0.5`: F1={o1t.get('strict_tie_rule_p_gt_0_5',{}).get('macro_f1')}, Flip={o1t.get('strict_tie_rule_p_gt_0_5',{}).get('paired_flip')}; `strict_hk` (n={o1t.get('strict_hk_subset_p_ge_0_5',{}).get('n')}): F1={o1t.get('strict_hk_subset_p_ge_0_5',{}).get('macro_f1')} | `w19_e3_e4_structured.py:749` used `thr=0.5` with `p >= thr`, classifying all 479 `act=0` NEUTRAL units (`p=0.5`, `y=0`) as class 1. |")
    L.append(f"| W19 `CTRL-PRIOR_surface` | AUROC=.500 | v1 swapped args: max feature SD={srf.get('v1_swapped_args_feature_std_max')}, QL AUROC={srf.get('v1_quasileak_auroc')}; v2 fixed args: max SD={srf.get('v2_fixed_args_feature_std_max')}, QL AUROC={srf.get('v2_quasileak_auroc')} | {srf.get('factual_code_diff')} |")
    L.append("")

    # ---- T3 ----
    L.append("## 3. T3 — Headroom Probing Before New Geometric Learning (E1: Q0–Q6)")
    L.append("")
    L.append("![Headroom Probe AUROC](week20_data/figures/fig1_probe_headroom.png)")
    L.append("*Figure 1. Measured decision AUROC and applicability AUROC across probe families `Q0`–`Q6` at primary middle layers `B1 L23` and `B2 L16`.*")
    L.append("")
    for ds in ("quasileak", "privasis"):
        L.append(f"### T3 ({ds}) — Primary Middle Layers (`B1 L23`, `B2 L16`), Regular & Held-Out Splits")
        L.append("")
        L.append("| BB | Split | Layer | Layout | Width | Probe | Sup | Params | Dec AUROC | Dec F1 | WP-AUROC | App AUROC | App AUPRC | Top-1 | R@3 | MRR | n |")
        L.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bk in ("B1", "B2"):
            mid_l = "23" if bk == "B1" else "16"
            sub = [r for r in hr if r["backbone"] == bk and r["dataset"] == ds and r["layer"] == mid_l]
            for r in sub:
                L.append(
                    f"| {bk} | {r['regime_split']} | L{r['layer']} | {r['layout']} | {r['width']} | `{r['probe']}` | {r['supervision']} | "
                    f"{r['params']} | {fmt(r['auroc'])} | {fmt(r['macro_f1'])} | {fmt(r['within_policy_auroc'])} | "
                    f"{fmt(r.get('app_auroc'))} | {fmt(r.get('app_auprc'))} | {fmt(r.get('top1_acc'))} | {fmt(r.get('recall_at_3'))} | {fmt(r.get('mrr'))} | {r['n']} |"
                )
        L.append("")

    L.append("### T3c. Multi-Depth Headroom Profile (`25%`, Primary Middle, `85%`, Regular Split)")
    L.append("")
    L.append("| BB | Dataset | Layer | Probe | Sup | Dec AUROC | Dec F1 | App AUROC | Top-1 | MRR | n |")
    L.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in hr:
        if r["regime_split"] == "regular" and r["probe"] in ("Q1_logreg_N1", "Q1_logreg_NS_all", "Q2_bilinear", "Q5_ns_all_bilinear"):
            L.append(f"| {r['backbone']} | {r['dataset']} | L{r['layer']} | `{r['probe']}` | {r['supervision']} | {fmt(r['auroc'])} | {fmt(r['macro_f1'])} | {fmt(r.get('app_auroc'))} | {fmt(r.get('top1_acc'))} | {fmt(r.get('mrr'))} | {r['n']} |")
    L.append("")

    # ---- T4 ----
    L.append("## 4. T4 — Single-Objective Geometry Screening (`G0`–`G8`, E3)")
    L.append("")
    L.append("![P1-P4 Geometry Screen](week20_data/figures/fig3_p1_p4_screen.png)")
    L.append("*Figure 3. Measured P1–P4 and applicability metrics across single-objective geometry arms (`G0`–`G8`).*")
    L.append("")
    for ds in ("quasileak", "privasis"):
        L.append(f"### T4 ({ds}) — Single-Objective Screen (`k=256, r=8` Core + `G7` Token + Controls; Separate Oracle Rows)")
        L.append("")
        if ds == "quasileak":
            L.append("| BB | Arm | Reg | Ctrl | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | PairedFlip | JointFlip | UnaffBC | App AUROC | Top-1 | MRR |")
            L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            L.append("| BB | Arm | Reg | Ctrl | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | ParaFlip | ParaBC | App AUROC | Top-1 | MRR |")
            L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bk in ("B1", "B2"):
            sub = [r for r in sc if r["backbone"] == bk and r["dataset"] == ds and "__k64" not in r["arm_id"] and "__r16" not in r["arm_id"] and "__r32" not in r["arm_id"]]
            non_ora = lambda x: str(x.get("is_oracle", "False")) != "True"
            f_auc = rank_format_col(sub, "ens_auroc", True, 3, non_ora)
            f_f1 = rank_format_col(sub, "ens_macro_f1", True, 3, non_ora)
            f_top1 = rank_format_col(sub, "top1_acc", True, 3, non_ora)
            for idx, r in enumerate(sub):
                if ds == "quasileak":
                    L.append(
                        f"| {bk} | `{r['arm_id']}` | {r['regime']} | {r['control_id']} | {fmt(r['lambda_geo'], 2)} | {r['params']} | "
                        f"{fmt_sd(r['auroc'], r['auroc_sd'])} | {f_auc[idx]} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | "
                        f"{fmt(r['wp_auroc_macro'])} | {fmt(r['paired_flip'])} | {fmt(r['joint_flip_sel'])} | {fmt(r['unaff_bc'])} | "
                        f"{fmt(r.get('app_auroc'))} | {f_top1[idx]} | {fmt(r.get('mrr'))} |"
                    )
                else:
                    L.append(
                        f"| {bk} | `{r['arm_id']}` | {r['regime']} | {r['control_id']} | {fmt(r['lambda_geo'], 2)} | {r['params']} | "
                        f"{fmt_sd(r['auroc'], r['auroc_sd'])} | {f_auc[idx]} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | "
                        f"{fmt(r['wp_auroc_macro'])} | {fmt(r['paraphrase_flip'])} | {fmt(r['paraphrase_bc'])} | "
                        f"{fmt(r.get('app_auroc'))} | {f_top1[idx]} | {fmt(r.get('mrr'))} |"
                    )
        L.append("")

    # Sensitivity subtable (k=64 and r=16/32 on QuasiLeak)
    sens_rows = [r for r in sc if "__k64" in r["arm_id"] or "__r16" in r["arm_id"] or "__r32" in r["arm_id"]]
    if sens_rows:
        L.append("### T4c. Width (`k=64`) and Rank (`r=16, 32`) Sensitivity Panel (QuasiLeak)")
        L.append("")
        L.append("| BB | Arm | Reg | k | r | Params | AUROC (Mean±SD) | F1 (Mean±SD) | PairedFlip | UnaffBC | App AUROC | Top-1 |")
        L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sens_rows:
            L.append(f"| {r['backbone']} | `{r['arm_id']}` | {r['regime']} | {r['k_dim']} | {r['rank']} | {r['params']} | {fmt_sd(r['auroc'], r['auroc_sd'])} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | {fmt(r['paired_flip'])} | {fmt(r['unaff_bc'])} | {fmt(r.get('app_auroc'))} | {fmt(r.get('top1_acc'))} |")
        L.append("")

    # OT diagnostics subtable (G7_ot_bal & G7_ot_unbal)
    ot_rows = [r for r in sc if r["arm_id"].startswith("G7_ot_")]
    if ot_rows:
        L.append("### T4d. `G7` Token Optimal-Transport Diagnostics (`ot_mass_mean`, `ot_resid_mean`)")
        L.append("")
        L.append("| BB | Dataset | Arm | Sup | AUROC (Mean±SD) | F1 (Mean±SD) | App AUROC | Top-1 | OT Mass Mean | OT Margin Residual Mean |")
        L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in ot_rows:
            L.append(f"| {r['backbone']} | {r['dataset']} | `{r['arm_id']}` | {r['regime']} | {fmt_sd(r['auroc'], r['auroc_sd'])} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | {fmt(r.get('app_auroc'))} | {fmt(r.get('top1_acc'))} | {fmt(r.get('ot_mass_mean'), 4)} | {fmt(r.get('ot_resid_mean'), 4)} |")
        L.append("")

    # ---- T5 ----
    L.append("## 5. T5 — Training-Only Counterfactuals Inventory & `G6` Ablations")
    L.append("")
    L.append("### T5a. Verified Training-Only Counterfactual Pair Support (`counterfactual_train_manifest.jsonl`)")
    L.append("")
    L.append("| Backbone | Dataset | Split | Pair Type | Verified Count | Provenance |")
    L.append("|---|---|---|---|---:|---|")
    for r in cfm:
        L.append(f"| {r['backbone']} | {r['dataset']} | {r['split']} | `{r['pair_type']}` | {r['verified_count']} | {r['provenance']} |")
    L.append("")
    L.append("### T5b. `G6` Counterfactual Loss Term Ablations vs Matched `G6_bce_aug_ctrl`")
    L.append("")
    L.append("| BB | Dataset | Arm | λ_geo | AUROC (Mean±SD) | F1 (Mean±SD) | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App Top-1 |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sc:
        if r["arm_id"] in ("G0_F3_W", "G6_bce_aug_ctrl", "G6_flip", "G6_inv", "G6_sel", "G6_all"):
            fl = r["paired_flip"] if r["dataset"] == "quasileak" else r["paraphrase_flip"]
            bc = r["unaff_bc"] if r["dataset"] == "quasileak" else r["paraphrase_bc"]
            L.append(f"| {r['backbone']} | {r['dataset']} | `{r['arm_id']}` | {fmt(r['lambda_geo'], 2)} | {fmt_sd(r['auroc'], r['auroc_sd'])} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | {fmt(r['wp_auroc_macro'])} | {fmt(fl)} | {fmt(bc)} | {fmt(r.get('top1_acc'))} |")
    L.append("")

    # ---- T6 ----
    L.append("## 6. T6 — Held-Out Family Transfer (`transfer_metrics.csv`)")
    L.append("")
    L.append("![Regular vs Unseen AUROC](week20_data/figures/fig2_regular_vs_unseen.png)")
    L.append("*Figure 2. Measured regular vs held-out family AUROC across matched arms.*")
    L.append("")
    L.append("| BB | Dataset | Transfer Regime | Arm | Status | Folds | n | AUROC (Fold Mean±SD) | F1 | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App AUROC | Top-1 | Δ AUROC vs Regular |")
    L.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in xf:
        if r["status"] != "COMPLETED":
            L.append(f"| {r['backbone']} | {r['dataset']} | `{r['transfer_regime']}` | `{r['arm_id']}` | **{r['status']}** | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {r.get('note', '')} |")
            continue
        reg_m = next((x for x in sc if x["backbone"] == r["backbone"] and x["dataset"] == r["dataset"] and x["arm_id"] == r["arm_id"]), None)
        da_r = (flt(r["auroc"]) - flt(reg_m["auroc"])) if (reg_m and flt(r["auroc"]) is not None and flt(reg_m["auroc"]) is not None) else None
        fl = r.get("paired_flip") if r["dataset"] == "quasileak" else r.get("paraphrase_flip")
        bc = r.get("unaffected_both_correct") if r["dataset"] == "quasileak" else r.get("paraphrase_both_correct")
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['transfer_regime']}` | `{r['arm_id']}` | {r['status']} | {r['n_folds']} | {r['n']} | "
            f"{fmt_sd(r['auroc'], r['auroc_sd'])} | {fmt(r['macro_f1'])} | {fmt(r['within_policy_auroc'])} | {fmt(fl)} | {fmt(bc)} | "
            f"{fmt(r.get('app_auroc'))} | {fmt(r.get('top1_acc'))} | {fmt(da_r)} |"
        )
    L.append("")

    # ---- T7 ----
    L.append("## 7. T7 — Synthetic 7-Variant Counterfactual Panel (`counterfactual_metrics.csv`, Separate from Original Test)")
    L.append("")
    L.append("![Counterfactual DiD](week20_data/figures/fig6_counterfactual_responses.png)")
    L.append("*Figure 6. Difference-in-differences (`DiD = Δs_target − Δs_unaffected`) distributions across 400 single-rule flips per dataset (`w20_cf_parser_v2`).*")
    L.append("")
    L.append("| BB | Dataset | Parser | Arm | Docs | 4-Combo AUROC | Tgt Flip | Unaff Stab | Unaff BC | Swap JointFlip | ParaFlip | Para BC | Irrel Stab | Δs_tgt | Δs_unaff | DiD (Mean±SD) | Swap DiD | Rel Flip L1 | Rel Para L1 | Irrel Mass |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cf:
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['parser_version']}` | `{r['arm_id']}` | {r['n_docs']} | {fmt(r['auroc_4combo'])} | "
            f"{fmt(r['targeted_flip_acc'])} | {fmt(r['unaffected_stability'])} | {fmt(r['unaffected_both_correct'])} | {fmt(r['action_swap_joint_flip'])} | "
            f"{fmt(r['paraphrase_flip'])} | {fmt(r['paraphrase_both_correct'])} | {fmt(r['irrel_stability'])} | "
            f"{fmt(r['mean_ds_target'], 2)} | {fmt(r['mean_ds_unaffected'], 2)} | {fmt_sd(r['did_mean'], r['did_sd'], 2)} | {fmt(r['swap_did_mean'], 2)} | "
            f"{fmt(r.get('rel_flip_l1'))} | {fmt(r.get('rel_para_l1'))} | {fmt(r.get('irrel_new_rule_mass'))} |"
        )
    L.append("")

    # ---- T8 ----
    L.append("## 8. T8 — Post-Training Fresh Probes on Frozen Transformed Embeddings (`posttraining_probe_metrics.csv`, E5)")
    L.append("")
    L.append("| BB | Dataset | Projector Arm | r | Fresh Probe | Params | Dec AUROC | Dec F1 | App AUROC | App AUPRC | Top-1 | MRR | n |")
    L.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in pp:
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['projector_arm']}` | {r['latent_dim']} | `{r['fresh_probe']}` | {r['probe_params']} | "
            f"{fmt(r['dec_auroc'])} | {fmt(r['dec_macro_f1'])} | {fmt(r['app_auroc'])} | {fmt(r['app_auprc'])} | {fmt(r['top1_acc'])} | {fmt(r['mrr'])} | {r['n']} |"
        )
    L.append("")

    # ---- T9 ----
    L.append("## 9. T9 — Descriptive Geometry Measurements (`geometry_diagnostics.csv`, E5)")
    L.append("")
    L.append("![Pair Distance Distributions](week20_data/figures/fig4_distance_distributions.png)")
    L.append("*Figure 4. Relevant vs irrelevant normalized pair distances (`||norm(z) - norm(v)||_2`) on held-out units.*")
    L.append("")
    L.append("![Covariance Spectra](week20_data/figures/fig5_covariance_spectra.png)")
    L.append("*Figure 5. Normalized covariance eigenvalue spectra of unique projected unit embeddings (`r=8`).*")
    L.append("")
    L.append("![Anchor & Gaussian Diagnostics](week20_data/figures/fig7_anchor_gaussian_diagnostics.png)")
    L.append("*Figure 7. `G2` anchor segment residuals and `G3` learned diagonal Gaussian variance distributions.*")
    L.append("")
    L.append("### T9a. Representation Health, Pair Distances, and Cross-Seed Principal Angles")
    L.append("")
    L.append("| BB | Dataset | Arm | Z EffRank | Z OffCov | Z Var(min/med/max) | Z Norm p50 | Z GaussErr | V EffRank | Dist Pos | Dist Neg | Dist Gap | Seed Subspace Cos | Grassmann |")
    L.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in gd:
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['arm_id']}` | {fmt(r['z_eff_rank'], 2)} | {fmt(r['z_off_cov_rms'])} | "
            f"{fmt(r['z_var_min'],2)}/{fmt(r['z_var_med'],2)}/{fmt(r['z_var_max'],2)} | {fmt(r['z_norm_p50'], 2)} | {fmt(r['z_proj_gauss_err'])} | "
            f"{fmt(r.get('v_eff_rank'), 2)} | {fmt(r['dist_pos_mean'])} | {fmt(r['dist_neg_mean'])} | {fmt(r['dist_gap'])} | "
            f"{fmt(r.get('seed_subspace_mean_cos'))} | {fmt(r.get('seed_subspace_grassmann'))} |"
        )
    L.append("")
    L.append("### T9b. `G2` Anchor/Intersection & `G3` Diagonal Gaussian Specific Diagnostics")
    L.append("")
    L.append("| BB | Dataset | Arm | SegLen p50 | Degen Segs | t* Interior Frac | t* p50 (pos) | Anc Resid Pos | Anc Resid Neg | Anc EffRank | G3 Var(p10/p50/p90) | Cond p50 | Maha Pos | Maha Neg |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for r in gd:
        if r.get("g2_seg_len_p50") not in (None, "") or r.get("g3_var_p50") not in (None, ""):
            vstr = f"{fmt(r.get('g3_var_p10'),2)}/{fmt(r.get('g3_var_p50'),2)}/{fmt(r.get('g3_var_p90'),2)}" if flt(r.get("g3_var_p50")) is not None else "N/A"
            L.append(
                f"| {r['backbone']} | {r['dataset']} | `{r['arm_id']}` | {fmt(r.get('g2_seg_len_p50'))} | {r.get('g2_degen_seg_count', 'N/A')} | "
                f"{fmt(r.get('g2_t_interior_frac'))} | {fmt(r.get('g2_t_p50_pos'))} | {fmt(r.get('g2_anc_resid_pos'))} | {fmt(r.get('g2_anc_resid_neg'))} | "
                f"{fmt(r.get('g2_anc_eff_rank'), 2)} | {vstr} | {fmt(r.get('g3_cond_p50'), 2)} | {fmt(r.get('g3_maha_pos_mean'), 2)} | {fmt(r.get('g3_maha_neg_mean'), 2)} |"
            )
    L.append("")

    # ---- T10 ----
    L.append("## 10. T10 — Predeclared Combinations (`C1`–`C4`) & Matched Controls (`combination_metrics.csv`, E4)")
    L.append("")
    L.append("| BB | Dataset | Combo Arm | Reg | Control | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App AUROC | Top-1 | MRR |")
    L.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cb:
        fl = r.get("paired_flip") if r["dataset"] == "quasileak" else r.get("paraphrase_flip")
        bc = r.get("unaff_bc") if r["dataset"] == "quasileak" else r.get("paraphrase_bc")
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['arm_id']}` | {r['regime']} | {r['control_id']} | {fmt(r['lambda_geo'], 2)} | {r['params']} | "
            f"{fmt_sd(r['auroc'], r['auroc_sd'])} | {fmt(r['ens_auroc'])} | {fmt_sd(r['macro_f1'], r['macro_f1_sd'])} | "
            f"{fmt(r['wp_auroc_macro'])} | {fmt(fl)} | {fmt(bc)} | {fmt(r.get('app_auroc'))} | {fmt(r.get('top1_acc'))} | {fmt(r.get('mrr'))} |"
        )
    L.append("")

    # ---- T11 ----
    L.append("## 11. T11 — Paired Cluster Bootstrap Comparisons (`2,000` Resamples, `bootstrap_deltas.csv`)")
    L.append("")
    L.append("| BB | Dataset | Contrast (`A − B`) | Cluster | n | Ens AUROC A [95% CI] | Δ AUROC [95% CI] | Δ Macro-F1 [95% CI] | Δ Flip/ParaFlip [95% CI] | Δ UnaffBC/ParaBC [95% CI] |")
    L.append("|---|---|---|---|---:|---|---|---|---|---|")
    for r in bt:
        k_fl = "delta_paired_flip" if r["dataset"] == "quasileak" else "delta_para_flip"
        k_bc = "delta_ubc" if r["dataset"] == "quasileak" else "delta_para_bc"
        L.append(
            f"| {r['backbone']} | {r['dataset']} | `{r['model_a']} − {r['model_b']}` | {r['cluster_unit']} | {r['n']} | "
            f"{fmt_ci(r['ens_auroc_a'], r['ens_auroc_a_ci_lo'], r['ens_auroc_a_ci_hi'])} | "
            f"{fmt_ci(r['delta_auroc'], r['delta_auroc_ci_lo'], r['delta_auroc_ci_hi'])} | "
            f"{fmt_ci(r['delta_macro_f1'], r['delta_macro_f1_ci_lo'], r['delta_macro_f1_ci_hi'])} | "
            f"{fmt_ci(r.get(k_fl), r.get(f'{k_fl}_ci_lo'), r.get(f'{k_fl}_ci_hi'))} | "
            f"{fmt_ci(r.get(k_bc), r.get(f'{k_bc}_ci_lo'), r.get(f'{k_bc}_ci_hi'))} |"
        )
    L.append("")

    # ---- T12 ----
    L.append("## 12. T12 — Resources, Artifact Index, Run Status, and Resource-Release Status")
    L.append("")
    L.append("### T12a. GPU Extraction & Compute Inventory (`resource_metrics.csv`)")
    L.append("")
    L.append("| Backbone | Dataset | Stage | Forward Passes / Batches | Elapsed (s) | Peak GPU Mem (GB) | Details |")
    L.append("|---|---|---|---:|---:|---:|---|")
    for r in rm:
        L.append(f"| {r['backbone']} | {r['dataset']} | `{r['stage']}` | {r.get('n_fwd', 'N/A')} | {r.get('elapsed_sec', 'N/A')} | {r.get('peak_gpu_mem_gb', 'N/A')} | `{r.get('details', '')}` |")
    L.append("")

    expected_artifacts = [
        ("configs/w20_manifest.yaml", WS / "code/configs/w20_manifest.yaml" if (WS / "code/configs/w20_manifest.yaml").exists() else ROOT / "configs/w20_manifest.yaml"),
        ("reports/week20_data/asset_inventory.json", data_dir / "asset_inventory.json"),
        ("reports/week20_data/split_manifest.json", data_dir / "split_manifest.json"),
        ("reports/week20_data/coverage_audit.json", data_dir / "coverage_audit.json"),
        ("reports/week20_data/reproduction_audit.json", data_dir / "reproduction_audit.json"),
        ("reports/week20_data/f3_scorepath_audit.jsonl", data_dir / "f3_scorepath_audit.jsonl"),
        ("reports/week20_data/smoke_tests.json", data_dir / "smoke_tests.json"),
        ("reports/week20_data/headroom_probe_metrics.csv", data_dir / "headroom_probe_metrics.csv"),
        ("reports/week20_data/geometry_screen_metrics.csv", data_dir / "geometry_screen_metrics.csv"),
        ("reports/week20_data/training_curves.csv", data_dir / "training_curves.csv"),
        ("reports/week20_data/counterfactual_train_manifest.jsonl", data_dir / "counterfactual_train_manifest.jsonl"),
        ("reports/week20_data/transfer_metrics.csv", data_dir / "transfer_metrics.csv"),
        ("reports/week20_data/counterfactual_metrics.csv", data_dir / "counterfactual_metrics.csv"),
        ("reports/week20_data/posttraining_probe_metrics.csv", data_dir / "posttraining_probe_metrics.csv"),
        ("reports/week20_data/geometry_diagnostics.csv", data_dir / "geometry_diagnostics.csv"),
        ("reports/week20_data/combination_metrics.csv", data_dir / "combination_metrics.csv"),
        ("reports/week20_data/bootstrap_deltas.csv", data_dir / "bootstrap_deltas.csv"),
        ("reports/week20_data/resource_metrics.csv", data_dir / "resource_metrics.csv"),
        ("reports/week20_data/e5_plot_data.json", data_dir / "e5_plot_data.json"),
        ("reports/week20_data/run_status.json", data_dir / "run_status.json"),
        ("reports/week20_data/w20_summary.json", data_dir / "w20_summary.json"),
    ]
    fig_names = [
        "fig1_probe_headroom.png", "fig2_regular_vs_unseen.png", "fig3_p1_p4_screen.png",
        "fig4_distance_distributions.png", "fig5_covariance_spectra.png",
        "fig6_counterfactual_responses.png", "fig7_anchor_gaussian_diagnostics.png",
    ]

    run_status = {
        "E0_audit": "COMPLETED",
        "GPU_extraction_B1_B2": "COMPLETED",
        "E1_headroom_Q0_Q6": "COMPLETED",
        "E3_geometry_screen_G0_G8": "COMPLETED",
        "E4_combinations_C1_C4": "COMPLETED",
        "E5_postprobes_geometry_bootstrap": "COMPLETED",
        "strict_policy_text_excl_quasileak": "UNSUPPORTED_SPLIT",
        "NS_pair_optional": "NOT_RUN_BUDGET",
        "distillation_optional": "NOT_RUN_BUDGET",
    }
    (data_dir / "run_status.json").write_text(json.dumps(run_status, indent=2), encoding="utf-8")
    summary = {
        "week": 20,
        "run_status": run_status,
        "row_counts": {
            "headroom_probe_metrics": len(hr),
            "geometry_screen_metrics": len(sc),
            "combination_metrics": len(cb),
            "transfer_metrics": len(xf),
            "counterfactual_metrics": len(cf),
            "posttraining_probe_metrics": len(pp),
            "geometry_diagnostics": len(gd),
            "bootstrap_deltas": len(bt),
        },
    }
    (data_dir / "w20_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    L.append("### T12b. Artifact Index & Run Status")
    L.append("")
    L.append("| Artifact Path | Status | Bytes |")
    L.append("|---|---|---:|")
    for rel, fp in expected_artifacts:
        st = "PRESENT" if fp.exists() else "MISSING"
        sz = fp.stat().st_size if fp.exists() else 0
        L.append(f"| `{rel}` | {st} | {sz} |")
    for fn in fig_names:
        fp = data_dir / "figures" / fn
        st = "GENERATED" if fp.exists() else "MISSING"
        sz = fp.stat().st_size if fp.exists() else 0
        L.append(f"| `reports/week20_data/figures/{fn}` | {st} | {sz} |")
    L.append("")
    L.append("- **Run status summary (`run_status.json`):** `E0_audit=COMPLETED`, `GPU_extraction_B1_B2=COMPLETED`, `E1_headroom_Q0_Q6=COMPLETED`, `E3_geometry_screen_G0_G8=COMPLETED`, `E4_combinations_C1_C4=COMPLETED`, `E5_postprobes_geometry_bootstrap=COMPLETED`, `strict_policy_text_excl_quasileak=UNSUPPORTED_SPLIT`, `NS_pair_optional=NOT_RUN_BUDGET`, `distillation_optional=NOT_RUN_BUDGET`.")
    L.append(f"- **Execution environment:** Pod `quangch1` on `ubuntu-sv16` (`2× NVIDIA L40S 48 GB`, `Python {assets.get('python')}`, `PyTorch {assets.get('torch')}`).")
    L.append(f"- **Resource-release status:** {pod_release_status}")
    L.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L), encoding="utf-8")
    print(f"[Report] Wrote {report_path} ({len(L)} lines, {report_path.stat().st_size} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--pod-release-status", default="Pod `quangch1` active during report build; pending final sync and deletion.")
    args = ap.parse_args()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    data_dir = WS / manifest["repo_data_dir"]
    report_path = WS / manifest["repo_report_path"]
    make_figures(data_dir, data_dir / "figures")
    build_report(manifest, data_dir, report_path, args.pod_release_status)


if __name__ == "__main__":
    main()
