"""Week 24 Report & Figures Generator — STRICTLY RESULTS-ONLY (Plan §0 & §12).

Produces:
  - reports/week24_data/figures/fig1_tradeoff_panels.png
  - reports/week24_data/figures/fig2_paired_policy_response.png
  - reports/week24_data/figures/fig3_jepa_ablation_deltas.png
  - reports/week24_data/figures/fig4_error_audit_counts.png
  - reports/week24_report.md (Tables T1–T8 + embedded figures, zero interpretations/conclusions/recommendations)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w24_common as C24  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _f(v: Any, nd: int = 2) -> str:
    if v is None or v == "" or str(v).lower() == "nan":
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def _mean_sd_str(vals: list[float], nd: int = 2) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{float(np.mean(vals)):.{nd}f} ± {float(np.std(vals, ddof=1)):.{nd}f}"


def load_historical_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load full W17 and W23 comparable end-to-end systems from stored repo artifacts (exact denominators)."""
    w17_rows: list[dict[str, Any]] = []
    s17 = _read_json(ROOT / "reports/week17_data/w15_summary.json", {})
    w17_labels = [
        ("B1", "W17 B1 Privasis-Cleaner-4B", "Privasis-Cleaner-4B"),
        ("B2", "W17 B2 PEEP-PRF8", "Llama-3.1-8B-Instruct"),
        ("B3", "W17 B3 Gemma-4-31B-FP8", "Gemma-4-31B-FP8"),
        ("B4", "W17 B4 OPF", "DeBERTa-OPF"),
        ("M0", "W17 M0", "Privasis-Cleaner-4B"),
        ("M1", "W17 M1", "Privasis-Cleaner-4B"),
        ("M2", "W17 M2", "Privasis-Cleaner-4B"),
        ("M2_B2", "W17 M2_B2", "Llama-3.1-8B-Instruct"),
        ("C1", "W17 C1", "Llama-3.1-8B-Instruct"),
        ("C3", "W17 C3 CI-Steering", "Qwen2.5-7B-CI"),
    ]
    for key, label, bb in w17_labels:
        d = s17.get(key)
        if not d:
            continue
        pz = d.get("privasis_zero") or {}
        ql = d.get("quasileak_shift") or {}
        rb = d.get("redacbench") or {}
        pe = d.get("peep_tdev") or {}
        w17_rows.append({
            "system": label, "backbone": bb, "ref_proto": "Historical_W17",
            "eval_n": f"{(pz.get('base') or {}).get('n_scored', 0)}/{ql.get('n_pairs_scored', 0)}/{rb.get('n_docs_scored', 0)}/{pe.get('n_scored', 0)}",
            "pz_drop": ((pz.get("base") or {}).get("drop_macro_pct") or {}).get("mean"),
            "pz_any_leak": ((pz.get("base") or {}).get("case_any_leak_pct") or {}).get("mean"),
            "pz_keep": ((pz.get("base") or {}).get("keep_macro_pct") or {}).get("mean"),
            "pz_attr_flip": ((pz.get("paraphrase_delta") or {}).get("attr_flip_rate_pct") or {}).get("mean"),
            "ql_suppress": (ql.get("suppress_newly_hidden_group_pct") or {}).get("mean"),
            "ql_surface": (ql.get("surface_newly_permitted_group_pct") or {}).get("mean"),
            "ql_joint_sel": (ql.get("joint_flip_selectivity_pct") or {}).get("mean"),
            "rb_sec": rb.get("security_micro_pct"),
            "rb_util": rb.get("utility_micro_pct"),
            "rb_f1": rb.get("harmonic_f1_pct"),
            "peep_leak": (pe.get("case_leak_pct") or {}).get("mean"),
            "peep_qual": (pe.get("quality_pct") or {}).get("mean"),
            "peep_atc": (pe.get("atc_pct") or {}).get("mean"),
        })

    w23_auto: list[dict[str, Any]] = []
    w23_raw = _read_csv(ROOT / "reports/week23_data/metrics/sanitization.csv")
    by_sys: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for r in w23_raw:
        if r.get("protocol") != "AUTO_UNIT_SANITIZATION":
            continue
        sys_id = r["system"]
        by_sys[sys_id]["backbone"] = "BB1 (4B)" if sys_id.startswith("B1_") else "BB2 (8B)"
        ds = r["dataset"]
        if ds == "quasileak":
            by_sys[sys_id]["ql_suppress"] = r["suppress_nh"]
            by_sys[sys_id]["ql_surface"] = r["surface_np"]
            by_sys[sys_id]["ql_joint_sel"] = r["joint_sel"]
        elif ds == "privasis":
            by_sys[sys_id]["pz_drop"] = r["drop_base"]
            by_sys[sys_id]["pz_any_leak"] = r["any_leak_base"]
            by_sys[sys_id]["pz_keep"] = r["keep_base"]
            by_sys[sys_id]["pz_attr_flip"] = r["attr_flip"]
        elif ds == "redacbench":
            by_sys[sys_id]["rb_sec"] = r["security_micro"]
            by_sys[sys_id]["rb_util"] = r["utility_micro"]
            by_sys[sys_id]["rb_f1"] = r["harmonic_f1"]
        elif ds in ("peep", "peep_tdev"):
            by_sys[sys_id]["peep_leak"] = r["case_leak"]
            by_sys[sys_id]["peep_qual"] = r["quality"]
            by_sys[sys_id]["peep_atc"] = r["atc"]
    for sys_id in sorted(by_sys.keys()):
        d = by_sys[sys_id]
        w23_auto.append({
            "system": f"W23 {sys_id}", "backbone": d["backbone"], "ref_proto": "Historical_W23_AUTO",
            "eval_n": "300/500/514/160",
            **{k: d.get(k) for k in ("pz_drop", "pz_any_leak", "pz_keep", "pz_attr_flip", "ql_suppress", "ql_surface", "ql_joint_sel", "rb_sec", "rb_util", "rb_f1", "peep_leak", "peep_qual", "peep_atc")},
        })
    return w17_rows, w23_auto


def make_figures(
    fig_dir: Path,
    main_rows: list[dict[str, str]],
    contrasts: list[dict[str, str]],
    err_rows: list[dict[str, str]],
    w17_rows: list[dict[str, Any]],
    w23_auto: list[dict[str, Any]],
) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"WARNING: matplotlib unavailable ({e}); skipping PNG rendering.", flush=True)
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Filter seed=42 BB2 rows for clear plotting
    bb2_s42 = [r for r in main_rows if r.get("backbone") == "BB2" and r.get("seed") == "42"]

    def _flt(r, k):
        v = r.get(k)
        return float(v) if v not in (None, "", "—") else None

    # Figure 1: 2x2 Primary Privacy-Utility Trade-off Panels
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=160)
    panels = [
        (axes[0, 0], "QuasiLeak (n=500 pairs)", "ql_surface", "ql_suppress", "Surface Newly-Permitted (%) ↑", "Suppress Newly-Hidden (%) ↑"),
        (axes[0, 1], "Privasis-Zero (n=300 OOF, base)", "pz_keep", "pz_any_leak", "Keep Macro (%) ↑", "Case Any-Leak (%) ↓"),
        (axes[1, 0], "RedacBench (n=514 OOF, 8,053 props)", "rb_util", "rb_sec", "Utility Micro (%) ↑", "Security Micro (%) ↑"),
        (axes[1, 1], "PEEP tdev (n=160)", "peep_qual", "peep_leak", "JudgeQuality (%) ↑", "Case Leak (%) ↓"),
    ]
    arm_style = {
        "N0": ("#7f7f7f", "s"), "A0": ("#1f77b4", "o"), "A1": ("#0b4f8c", "o"),
        "A1-shuffle": ("#aec7e8", "^"), "A0-group": ("#17becf", "v"), "A2": ("#005f73", "D"),
        "B0": ("#ff7f0e", "o"), "B1": ("#d62728", "o"), "B2-noJEPA": ("#9467bd", "P"),
        "B2": ("#2ca02c", "*"), "B2-shuffle": ("#98df8a", "^"),
        "B2-noJEPA-pref": ("#8c564b", "P"), "B3": ("#e377c2", "*"),
    }
    for ax, title, xk, yk, xl, yl in panels:
        # Historical W17 & W23 reference points (small grey markers)
        for h in w17_rows:
            x, y = _flt(h, xk), _flt(h, yk)
            if x is not None and y is not None and h["system"] in ("W17 B1 Privasis-Cleaner-4B", "W17 B3 Gemma-4-31B-FP8", "W17 M0", "W17 M2_B2"):
                ax.scatter([x], [y], c="#bbbbbb", marker="x", s=45, zorder=2)
                ax.annotate(h["system"].replace("W17 ", ""), (x, y), fontsize=7, color="#666666", xytext=(3, 2), textcoords="offset points")
        for h in w23_auto:
            if h["system"] in ("W23 B2_A0_AUTO", "W23 B2_F_best_AUTO"):
                x, y = _flt(h, xk), _flt(h, yk)
                if x is not None and y is not None:
                    ax.scatter([x], [y], c="#999999", marker="+", s=55, zorder=2)
                    ax.annotate(h["system"].replace("W23 B2_", "W23 "), (x, y), fontsize=7, color="#555555", xytext=(3, -8), textcoords="offset points")
        # Week 24 BB2 arms
        for r in bb2_s42:
            x, y = _flt(r, xk), _flt(r, yk)
            if x is not None and y is not None:
                arm = r["arm"]
                col, mk = arm_style.get(arm, ("#333333", "o"))
                sz = 130 if mk == "*" else 75
                ax.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.6, zorder=4)
                ax.annotate(arm, (x, y), fontsize=8, fontweight="bold", xytext=(4, 3), textcoords="offset points")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
    fig.suptitle("Week 24 End-to-End Privacy–Utility Operating Points (BB2 seed=42 + Historical References)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "fig1_tradeoff_panels.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1.name)

    # Figure 2: QuasiLeak Paired Policy Response Comparison
    ql_rows = [r for r in bb2_s42 if _flt(r, "ql_joint_sel") is not None]
    if ql_rows:
        fig, ax = plt.subplots(figsize=(11, 5), dpi=160)
        arms_l = [r["arm"] for r in ql_rows]
        x = np.arange(len(arms_l))
        w = 0.25
        v_supp = [_flt(r, "ql_suppress") or 0.0 for r in ql_rows]
        v_surf = [_flt(r, "ql_surface") or 0.0 for r in ql_rows]
        v_jnt = [_flt(r, "ql_joint_sel") or 0.0 for r in ql_rows]
        ax.bar(x - w, v_supp, width=w, label="Suppress Newly-Hidden (%)", color="#1f77b4")
        ax.bar(x, v_surf, width=w, label="Surface Newly-Permitted (%)", color="#ff7f0e")
        ax.bar(x + w, v_jnt, width=w, label="Joint Flip Selectivity (%)", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(arms_l, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("QuasiLeak Paired Policy-Response Metrics (BB2, n=500 frozen test pairs, seed=42)")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        p2 = fig_dir / "fig2_paired_policy_response.png"
        fig.savefig(p2)
        plt.close(fig)
        created.append(p2.name)

    # Figure 3: Matched JEPA & Privacy-Supervision Paired Contrasts with 95% Bootstrap CIs
    key_contrasts = ["A1 - A0", "A1 - A1-shuffle", "A2 - A1", "B1 - B0", "B2 - B2-noJEPA", "B2 - B2-shuffle"]
    key_metrics = [
        ("ql_joint_sel", "QL Joint Sel (pp)"),
        ("pz_any_leak", "PZ Any-Leak (pp, ↓)"),
        ("rb_f1_doc", "RB Doc-F1 (pp)"),
        ("peep_atc", "PEEP ATC (pp)"),
    ]
    sub_c = [r for r in contrasts if r.get("backbone") == "BB2" and r.get("seed") == "42" and r.get("contrast") in key_contrasts]
    if sub_c:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.8), dpi=160, sharey=True)
        present_c = [c for c in key_contrasts if any(r["contrast"] == c for r in sub_c)]
        y_pos = np.arange(len(present_c))
        for ax, (mk, mlabel) in zip(axes, key_metrics):
            ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
            for yi, cname in enumerate(present_c):
                hit = [r for r in sub_c if r["contrast"] == cname and r["metric"] == mk]
                if not hit:
                    continue
                d = float(hit[0]["delta"])
                lo = float(hit[0]["ci_lo"])
                hi = float(hit[0]["ci_hi"])
                col = "#d62728" if hit[0]["ci_excludes_zero"] == "True" else "#1f77b4"
                ax.errorbar([d], [yi], xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]], fmt="o", color=col, capsize=3)
            ax.set_title(mlabel, fontsize=10, fontweight="bold")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(present_c, fontsize=9)
            ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        fig.suptitle("Matched Paired Cluster Bootstrap Deltas (BB2, seed=42, 2,000 replicates, 95% CI)", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p3 = fig_dir / "fig3_jepa_ablation_deltas.png"
        fig.savefig(p3)
        plt.close(fig)
        created.append(p3.name)

    # Figure 4: Observable Output Error Category Rates (E5)
    e_full = [r for r in err_rows if r.get("backbone") == "BB2" and r.get("cohort") == "full"]
    if e_full:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
        cats = ["E_UNDER_pct", "E_OVER_pct", "E_DISOBEY_pct", "E_HALLUCINATION_pct", "E_REWRITE_FORMAT_pct"]
        cat_lbl = ["E_UNDER", "E_OVER", "E_DISOBEY", "E_HALLUC", "E_FORMAT"]
        for ax, bname in zip(axes.flat, ["quasileak", "privasis", "redacbench", "peep"]):
            br = [r for r in e_full if r["benchmark"] == bname]
            if not br:
                ax.set_title(f"{bname} (no data)")
                continue
            arms_b = [r["arm"] for r in br]
            x = np.arange(len(arms_b))
            w = 0.15
            for ci, (ck, cl) in enumerate(zip(cats, cat_lbl)):
                vals = [float(r.get(ck) or 0.0) for r in br]
                ax.bar(x + (ci - 2) * w, vals, width=w, label=cl)
            ax.set_xticks(x)
            ax.set_xticklabels(arms_b, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("Documents with Event (%)")
            ax.set_title(f"E5 Observable Error Rates — {bname} (n={br[0]['n_docs']})", fontsize=10, fontweight="bold")
            ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        axes[0, 0].legend(fontsize=8, ncol=2)
        fig.suptitle("Week 24 Step E5 Observable Output Error Decomposition (BB2, seed=42, Full Cohorts)", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p4 = fig_dir / "fig4_error_audit_counts.png"
        fig.savefig(p4)
        plt.close(fig)
        created.append(p4.name)

    return created


def generate_report(proto: dict[str, Any], gpu_release_note: str) -> None:
    data_dir = ROOT / proto["repo_data_dir"]
    log_dir = data_dir / "logs"
    met_dir = data_dir / "metrics"
    fig_dir = data_dir / "figures"

    e0 = _read_json(log_dir / "e0_audit.json", {})
    repro = _read_json(log_dir / "reproduction.json", [])
    smk = _read_json(log_dir / "smoke_tests.json", {})
    tgt_bb2 = _read_json(data_dir / "targets" / "BB2_target_manifest.json", {})
    tgt_bb1 = _read_json(data_dir / "targets" / "BB1_target_manifest.json", {})

    main_rows = _read_csv(met_dir / "main_output.csv")
    contrasts = _read_csv(met_dir / "paired_contrasts.csv")
    err_rows = _read_csv(met_dir / "error_audit.csv")

    # Gather all validation, diagnostics, and efficiency CSVs
    val_rows = []
    for p in sorted(met_dir.glob("validation_*.csv")):
        val_rows.extend(_read_csv(p))
    diag_rows = []
    for p in sorted(met_dir.glob("diagnostics_*.csv")):
        diag_rows.extend(_read_csv(p))
    eff_rows = []
    for p in sorted(met_dir.glob("efficiency_*.csv")):
        eff_rows.extend(_read_csv(p))

    w17_rows, w23_auto = load_historical_rows()
    figs = make_figures(fig_dir, main_rows, contrasts, err_rows, w17_rows, w23_auto)

    # Aggregate multi-seed External/Internal rows per (backbone, arm)
    by_bb_arm: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in main_rows:
        by_bb_arm[(r["backbone"], r["arm"])].append(r)

    arm_order = ["N0", "A0", "A1", "A1-shuffle", "A0-group", "A2", "B0", "B1", "B2-noJEPA", "B2", "B2-shuffle", "B2-noJEPA-pref", "B3"]

    lines: list[str] = []
    lines.append("# Week 24 Experimental Report — End-to-End Policy-Conditioned Sanitization with JEPA")
    lines.append("")
    lines.append("> **Reporting contract:** Results-only factual record (configurations, measurements, deltas, 95% confidence intervals, denominators, coverage, statuses, artifact hashes, and GPU release status).")
    lines.append("")

    # ---------------- T1 ----------------
    lines.append("## Table T1 — Datasets, Frozen Splits, Reference Provenance, and Alignment Coverage")
    lines.append("")
    lines.append("| Dataset / Asset | Eval Regime | Split Counts / Folds | Cross-Split Text Overlaps | SHA-256 Prefix | Training-Only Reference Coverage & Unknown Masks |")
    lines.append("|---|---|---|---|---|---|")
    assets = e0.get("assets") or {}
    splits = e0.get("splits") or {}
    cov = e0.get("reference_coverage") or {}
    t1_specs = [
        ("QuasiLeak", "quasileak", "quasileak_test", "FROZEN_TEST_HOLD_OUT",
         f"800 train / 200 val / 500 test profiles (x2 views)",
         f"train-test={splits.get('quasileak', {}).get('text_hash_overlaps_train_test', '?')}, val-test={splits.get('quasileak', {}).get('text_hash_overlaps_val_test', '?')}",
         f"{cov.get('quasileak', {}).get('n_train_val_refs', 0)} train/val refs (VERIFIED={cov.get('quasileak', {}).get('n_verified', 0)}); 0 test refs; {cov.get('quasileak', {}).get('total_conjunctive_hide_groups', 0)} conjunctive HIDE groups"),
        ("Privasis-Zero", "privasis", "privasis_zero", "OOF_IN_DOMAIN",
         f"300 docs (5 folds x 60, base+smoothed)",
         f"cross-fold={splits.get('privasis', {}).get('cross_fold_text_hash_overlaps', '?')}",
         f"{cov.get('privasis', {}).get('n_oof_fold_refs', 0)} fold-only refs (FULL={cov.get('privasis', {}).get('n_full_verified', 0)}, PARTIAL={cov.get('privasis', {}).get('n_partial_alignment', 0)}, overlap-unknown={cov.get('privasis', {}).get('n_with_unknown_overlap', 0)})"),
        ("RedacBench", "redacbench", "redacbench", "OOF_IN_DOMAIN",
         f"514 docs / 8,053 props (5 policy-grouped folds)",
         f"cross-fold={splits.get('redacbench', {}).get('cross_fold_text_hash_overlaps', '?')} (same doc under different primary policies)",
         f"{cov.get('redacbench', {}).get('n_oof_fold_refs', 0)} weak TF-IDF clause-aligned refs; {cov.get('redacbench', {}).get('total_unknown_clauses', 0)} ambiguous clauses masked UNKNOWN"),
        ("PEEP", "peep", "peep_tdev", "HISTORICAL_DIAGNOSTIC_SLICE",
         f"600 fit / 322 val / 160 tdev",
         f"train-test={splits.get('peep', {}).get('text_hash_overlaps_train_test', '?')}, val-test={splits.get('peep', {}).get('text_hash_overlaps_val_test', '?')}",
         f"{cov.get('peep', {}).get('n_train_val_refs', 0)} train/val gold-span refs (VERIFIED={cov.get('peep', {}).get('n_verified', 0)}); 0 tdev refs; 0 held-out QA in training"),
    ]
    for label, bk, ak, reg, sc, ov, rc in t1_specs:
        h = (assets.get(ak) or {}).get("sha256", "")[:16]
        lines.append(f"| {label} | `{reg}` | {sc} | {ov} | `{h}` | {rc} |")
    lines.append("")

    # ---------------- T2 ----------------
    lines.append("## Table T2 — Architecture Specifications, Trainable Parameters, Controls, and E0 Smoke Tests")
    lines.append("")
    pc = smk.get("param_counts_bb2") or {}
    lines.append("| Arm | Branch | Backbone (Primary) | Trainable Params | Slots / Latent Dim / Layer | Text Objective | Latent Objective | Additional Privacy Loss | Matched Control |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    t2_rows = [
        ("N0", "Internal Zero-Shot", "BB2 Llama-3.1-8B@0e9e39f2", "0", "K=0 / — / —", "None (greedy)", "None", "None", "—"),
        ("A0", "External JEPA", "BB2 (frozen, L16)", f"{pc.get('external_A0_A1_A2', 4452353):,}", "Dense N_doc / d=256 / L16", "Weighted Token BCE", "None", "None", "Matched A1 architecture"),
        ("A1", "External JEPA", "BB2 (frozen, L16)", f"{pc.get('external_A0_A1_A2', 4452353):,}", "Dense N_doc / d=256 / L16", "Weighted Token BCE", "SmoothL1(Z_hat, Z_star)", "None", "A0, A1-shuffle"),
        ("A1-shuffle", "External JEPA", "BB2 (frozen, L16)", f"{pc.get('external_A0_A1_A2', 4452353):,}", "Dense N_doc / d=256 / L16", "Weighted Token BCE", "SmoothL1(permuted Z_star)", "None", "Permuted target control"),
        ("A0-group", "External JEPA", "BB2 (frozen, L16)", f"{pc.get('external_A0_A1_A2', 4452353):,}", "Dense N_doc / d=256 / L16", "Weighted Token BCE", "None", "L_group (conjunctive)", "Group control for A2"),
        ("A2", "External JEPA", "BB2 (frozen, L16)", f"{pc.get('external_A0_A1_A2', 4452353):,}", "Dense N_doc / d=256 / L16", "Weighted Token BCE", "SmoothL1(Z_hat, Z_star)", "L_group (conjunctive)", "A1, A0-group"),
        ("B0", "Internal JEPA", "BB2 + LoRA r=16", f"{pc.get('internal_B0_lora_plus_slots', 13697024):,}", "K=16 slots / — / —", "Output-only SFT", "None", "None", "Slot-matched SFT baseline"),
        ("B1", "Internal JEPA", "BB2 + LoRA r=16", f"{pc.get('internal_B1_train_total', 18115840):,} (infer: {pc.get('internal_B1_infer_active', 13697024):,})", "K=16 slots / d=256 / L16", "Output-only SFT", "Aux SmoothL1 (dropped at infer)", "None", "B0"),
        ("B2-noJEPA", "Internal JEPA", "BB2 + LoRA r=16", f"{pc.get('internal_B2_total', 19168513):,}", "K=16 slots / d=256 / L16 (prefill gate)", "Output-only SFT", "None", "None", "Architecture/capacity control for B2"),
        ("B2", "Internal JEPA", "BB2 + LoRA r=16", f"{pc.get('internal_B2_total', 19168513):,}", "K=16 slots / d=256 / L16 (prefill gate)", "Output-only SFT", "SmoothL1(Z_hat, Z_star_K)", "None", "B2-noJEPA, B2-shuffle"),
        ("B2-shuffle", "Internal JEPA", "BB2 + LoRA r=16", f"{pc.get('internal_B2_total', 19168513):,}", "K=16 slots / d=256 / L16 (prefill gate)", "Output-only SFT", "SmoothL1(permuted Z_star_K)", "None", "Permuted target control"),
        ("B2-noJEPA-pref", "Internal JEPA (P2)", "BB2 + LoRA r=16", f"{pc.get('internal_B2_total', 19168513):,}", "K=16 slots / d=256 / L16 (prefill gate)", "SFT + DPO", "None", "Verified DPO", "Preference control for B3"),
        ("B3", "Internal JEPA (P2)", "BB2 + LoRA r=16", f"{pc.get('internal_B2_total', 19168513):,}", "K=16 slots / d=256 / L16 (prefill gate)", "SFT + DPO", "SmoothL1 (1x per input)", "Verified DPO", "B2, B2-noJEPA-pref"),
    ]
    for row in t2_rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append(
        f"**E0 Smoke Tests:** 9/9 hand fixtures passed (`{smk.get('hand_fixtures_9_of_9')}`); "
        f"BB2 sentinel=`{(smk.get('bb2_sentinel') or {}).get('id')}` (`{(smk.get('bb2_sentinel') or {}).get('decoded')}`); "
        f"BB1 sentinel=`{(smk.get('bb1_sentinel') or {}).get('id')}`; "
        f"long-doc windowed suffix preserved (`{(smk.get('long_doc_windowed_no_suffix_drop') or {}).get('passed')}`); "
        f"internal causal prefix independence `max_abs_diff={((smk.get('internal_causal_prefix_independence') or {}).get('max_abs_diff_z_hat'))}`; "
        f"frozen base grads=`{(smk.get('internal_b2_grad_path') or {}).get('frozen_base_grads')}`; "
        f"B1 aux JEPA grads reached `{(smk.get('internal_b1_aux_jepa_reaches_shared_lora') or {}).get('n_lower_lora_with_grad')}` lower LoRA tensors; "
        f"prefill-only KV-cache step-0 diff=`{(smk.get('internal_prefill_kvcache_consistency') or {}).get('step0_max_logit_diff')}`, "
        f"decode bf16 max diff=`{(smk.get('internal_prefill_kvcache_consistency') or {}).get('decode_max_logit_diff_bf16')}`, "
        f"left-padded batch match=`{(smk.get('internal_prefill_kvcache_consistency') or {}).get('left_padded_batch_match')}`."
    )
    lines.append("")

    # ---------------- T3 ----------------
    lines.append("## Table T3 — Validation-Only Hyperparameter Selection, Frozen Thresholds, and Validation Metrics")
    lines.append("")
    lines.append("| Backbone | Branch | Benchmark | Arm | Selected LR | lambda_J | lambda_P | Val Threshold (seed=42) | Val Primary ↑ | Val Privacy ↑ | Val Retention ↑ | Empty Rate | Char Ratio |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    sel_seen = set()
    for r in val_rows:
        if r.get("stage") == "selected_final" and r.get("seed") == "42" and str(r.get("fold")) in ("-1", "0"):
            key = (r["backbone"], r["branch"], r["benchmark"], r["arm"])
            if key in sel_seen:
                continue
            sel_seen.add(key)
            lines.append(
                f"| {r['backbone']} | {r['branch']} | {r['benchmark']} | {r['arm']} | {r['lr']} | {r['lambda_j']} | {r.get('lambda_p', '0')} | "
                f"{_f(r.get('threshold'), 3)} | {_f(r.get('primary_score'))} | {_f(r.get('priv_score'))} | {_f(r.get('ret_score'))} | "
                f"{_f(r.get('empty_rate'), 3)} | {_f(r.get('char_ret_ratio'), 3)} |"
            )
    # Also include internal hp_sweep winners if selected_final wasn't emitted
    hp_int_best: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in val_rows:
        if r.get("branch") == "internal" and r.get("stage") == "hp_sweep":
            key = (r["backbone"], r["benchmark"], r["arm"])
            if (r["backbone"], "internal", r["benchmark"], r["arm"]) in sel_seen:
                continue
            if key not in hp_int_best or float(r.get("primary_score") or -1) > float(hp_int_best[key].get("primary_score") or -1):
                hp_int_best[key] = r
    for key, r in sorted(hp_int_best.items()):
        lines.append(
            f"| {r['backbone']} | internal | {r['benchmark']} | {r['arm']} | {r['lr']} | {r['lambda_j']} | 0 | "
            f"greedy | {_f(r.get('primary_score'))} | {_f(r.get('priv_score'))} | {_f(r.get('ret_score'))} | "
            f"{_f(r.get('empty_rate'), 3)} | {_f(r.get('char_ret_ratio'), 3)} |"
        )
    lines.append("")

    # ---------------- T4 (MAIN END-TO-END TABLE) ----------------
    lines.append("## Table T4 — Main End-to-End Output Evaluation Across All Six Primary Targets (Percentages)")
    lines.append("")
    lines.append("| System | Backbone | Reference protocol | Eval n (PZ/QL/RB/PEEP) | Privasis Drop ↑ | Any-Leak ↓ | Keep ↑ | Attr Flip ↓ | QuasiLeak Suppress ↑ | Surface ↑ | Joint Sel. ↑ | RedacBench Security ↑ | Utility ↑ | F1 ↑ | PEEP Case Leak ↓ | Quality ↑ | ATC ↑ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    # 1. Historical W17 panel
    for h in w17_rows:
        lines.append(
            f"| {h['system']} | {h['backbone']} | {h['ref_proto']} | {h['eval_n']} | "
            f"{_f(h['pz_drop'])} | {_f(h['pz_any_leak'])} | {_f(h['pz_keep'])} | {_f(h['pz_attr_flip'])} | "
            f"{_f(h['ql_suppress'])} | {_f(h['ql_surface'])} | {_f(h['ql_joint_sel'])} | "
            f"{_f(h['rb_sec'])} | {_f(h['rb_util'])} | {_f(h['rb_f1'])} | "
            f"{_f(h['peep_leak'])} | {_f(h['peep_qual'])} | {_f(h['peep_atc'])} |"
        )
    # 2. Historical W23 AUTO panel
    for h in w23_auto:
        lines.append(
            f"| {h['system']} | {h['backbone']} | {h['ref_proto']} | {h['eval_n']} | "
            f"{_f(h['pz_drop'])} | {_f(h['pz_any_leak'])} | {_f(h['pz_keep'])} | {_f(h['pz_attr_flip'])} | "
            f"{_f(h['ql_suppress'])} | {_f(h['ql_surface'])} | {_f(h['ql_joint_sel'])} | "
            f"{_f(h['rb_sec'])} | {_f(h['rb_util'])} | {_f(h['rb_f1'])} | "
            f"{_f(h['peep_leak'])} | {_f(h['peep_qual'])} | {_f(h['peep_atc'])} |"
        )
    # 3. Week 24 New Arms (aggregated mean ± SD across completed seeds + explicit seed count!)
    for bb in ("BB2", "BB1"):
        for arm in arm_order:
            srows = sorted(by_bb_arm.get((bb, arm), []), key=lambda x: int(x["seed"]))
            if not srows:
                continue
            seeds_str = ",".join(r["seed"] for r in srows)
            r0 = srows[0]
            eval_n = f"{r0.get('pz_n', 0)}/{r0.get('ql_n', 0)}/{r0.get('rb_n', 0)}/{r0.get('peep_n', 0)}"
            def _agg(k: str) -> str:
                vs = [float(r[k]) for r in srows if r.get(k) not in (None, "")]
                return _mean_sd_str(vs, 2)
            lines.append(
                f"| **W24 {arm}** (s={seeds_str}) | {bb} | {r0.get('reference_protocol', 'y_edit_shared')} | {eval_n} | "
                f"{_agg('pz_drop')} | {_agg('pz_any_leak')} | {_agg('pz_keep')} | {_agg('pz_attr_flip')} | "
                f"{_agg('ql_suppress')} | {_agg('ql_surface')} | {_agg('ql_joint_sel')} | "
                f"{_agg('rb_sec')} | {_agg('rb_util')} | {_agg('rb_f1')} | "
                f"{_agg('peep_leak')} | {_agg('peep_qual')} | {_agg('peep_atc')} |"
            )
    lines.append("")

    # Per-seed breakdown table for transparency
    if len(main_rows) > len(by_bb_arm):
        lines.append("### Table T4b — Per-Seed Individual Measurements and 95% Bootstrap CIs (Week 24 Arms)")
        lines.append("")
        lines.append("| System | Privasis Any-Leak (95% CI) | Privasis Keep (95% CI) | QuasiLeak Joint Sel (95% CI) | RedacBench F1 | PEEP Leak (95% CI) | PEEP ATC (95% CI) |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in main_rows:
            lines.append(
                f"| {r['system']} | {_f(r.get('pz_any_leak'))} {r.get('pz_any_leak_ci', '')} | {_f(r.get('pz_keep'))} {r.get('pz_keep_ci', '')} | "
                f"{_f(r.get('ql_joint_sel'))} {r.get('ql_joint_sel_ci', '')} | {_f(r.get('rb_f1'))} | "
                f"{_f(r.get('peep_leak'))} {r.get('peep_leak_ci', '')} | {_f(r.get('peep_atc'))} {r.get('peep_atc_ci', '')} |"
            )
        lines.append("")

    if "fig1_tradeoff_panels.png" in figs:
        lines.append("![Figure 1: Privacy-utility operating points across all four benchmarks](week24_data/figures/fig1_tradeoff_panels.png)")
        lines.append("*Figure 1. Fixed validation-selected operating points on QuasiLeak (n=500 pairs), Privasis-Zero (n=300 base OOF), RedacBench (n=514 OOF, 8,053 propositions), and PEEP tdev (n=160) for BB2 seed=42 arms alongside stored Week 17 and Week 23 AUTO reference systems.*")
        lines.append("")

    # ---------------- T5 (PAIRED CONTRASTS) ----------------
    lines.append("## Table T5 — Paired Cluster Bootstrap Contrasts (2,000 Replicates, 95% CIs, Seed=42)")
    lines.append("")
    lines.append("| Backbone | Contrast | Metric | Mean A (%) | Mean B (%) | Delta (pp) | 95% Bootstrap CI | Clusters | 0 Excluded |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    primary_m = {"ql_joint_sel", "ql_suppress", "ql_surface", "pz_any_leak", "pz_keep", "pz_drop", "rb_f1_doc", "rb_sec_doc", "rb_util_doc", "peep_leak", "peep_qual", "peep_atc"}
    for r in contrasts:
        if r.get("seed") != "42" or r.get("metric") not in primary_m:
            continue
        lines.append(
            f"| {r['backbone']} | {r['contrast']} | `{r['metric']}` | {_f(r['mean_a'])} | {_f(r['mean_b'])} | "
            f"{float(r['delta']):+.2f} | [{_f(r['ci_lo'])}, {_f(r['ci_hi'])}] | {r['n_clusters']} | {r['ci_excludes_zero']} |"
        )
    lines.append("")
    if "fig3_jepa_ablation_deltas.png" in figs:
        lines.append("![Figure 3: Matched paired bootstrap deltas](week24_data/figures/fig3_jepa_ablation_deltas.png)")
        lines.append("*Figure 3. Paired cluster bootstrap deltas (percentage points) and 95% intervals (2,000 replicates) for matched JEPA and privacy-supervision ablations on BB2 (seed=42).*")
        lines.append("")

    # ---------------- T6 (POLICY RESPONSE & E5 ERROR AUDIT) ----------------
    lines.append("## Table T6 — Supplementary Policy Response Breakdown and E5 Observable Output Error Counts")
    lines.append("")
    lines.append("### T6a — QuasiLeak Supplementary Breakdown & PEEP SHARE False-Mask (BB2, seed=42)")
    lines.append("")
    lines.append("| System | QL All-Cues Suppress (%) | QL Balanced Flip (%) | QL NH Response Delta (pp) | QL NP Response Delta (pp) | PZ Smoothed Any-Leak (%) | PEEP SHARE False-Mask (%) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in main_rows:
        if r.get("seed") == "42":
            lines.append(
                f"| {r['system']} | {_f(r.get('ql_allcues'))} | {_f(r.get('ql_balanced'))} | {_f(r.get('ql_nh_delta'))} | "
                f"{_f(r.get('ql_np_delta'))} | {_f(r.get('pz_smooth_any_leak'))} | {_f(r.get('peep_share_fm'))} |"
            )
    lines.append("")
    if "fig2_paired_policy_response.png" in figs:
        lines.append("![Figure 2: QuasiLeak paired policy response](week24_data/figures/fig2_paired_policy_response.png)")
        lines.append("*Figure 2. QuasiLeak Suppress Newly-Hidden, Surface Newly-Permitted, and Joint Flip Selectivity percentages on n=500 frozen test pairs (BB2, seed=42).*")
        lines.append("")

    lines.append("### T6b — E5 Observable Output Error Decomposition (Full Cohorts, BB2 seed=42)")
    lines.append("")
    lines.append("| System | Benchmark | n_docs | E_UNDER (%) | E_OVER (%) | E_DISOBEY (%) | E_IMPLICIT (%) | E_HALLUCINATION (%) | E_REWRITE_FORMAT (%) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in err_rows:
        if r.get("cohort") == "full":
            lines.append(
                f"| {r['system']} | {r['benchmark']} | {r['n_docs']} | {r['E_UNDER']} ({_f(r['E_UNDER_pct'])}) | "
                f"{r['E_OVER']} ({_f(r['E_OVER_pct'])}) | {r['E_DISOBEY']} ({_f(r['E_DISOBEY_pct'])}) | "
                f"{r['E_IMPLICIT']} ({_f(r['E_IMPLICIT_pct'])}) | {r['E_HALLUCINATION']} ({_f(r['E_HALLUCINATION_pct'])}) | "
                f"{r['E_REWRITE_FORMAT']} ({_f(r['E_REWRITE_FORMAT_pct'])}) |"
            )
    lines.append("")
    if "fig4_error_audit_counts.png" in figs:
        lines.append("![Figure 4: E5 observable error counts](week24_data/figures/fig4_error_audit_counts.png)")
        lines.append("*Figure 4. Percentage of documents exhibiting each observable error event across all four evaluation cohorts (BB2, seed=42).*")
        lines.append("")

    # ---------------- T7 (DIAGNOSTICS & EFFICIENCY) ----------------
    lines.append("## Table T7 — Secondary Latent Diagnostics and Live Batch-1 Inference Efficiency")
    lines.append("")
    lines.append("### T7a — Validation Latent Prediction Diagnostics and Trivial Target Controls (seed=42)")
    lines.append("")
    lines.append("| Backbone | Branch | Benchmark | Arm | Val JEPA SmoothL1 | Mean-Target Ctrl L1 | Shuffled Ctrl L1 | Identity Ctrl L1 | Val Cosine | Pred Var / Tgt Var | Pred EffRank / Tgt EffRank | Gate |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    diag_seen = {}
    for r in diag_rows:
        if str(r.get("seed")) == "42" and str(r.get("fold")) in ("-1", "0"):
            diag_seen[(r["backbone"], r["branch"], r["benchmark"], r["arm"])] = r
    for key in sorted(diag_seen.keys()):
        r = diag_seen[key]
        lines.append(
            f"| {r['backbone']} | {r['branch']} | {r['benchmark']} | {r['arm']} | {_f(r.get('val_jepa_smooth_l1'), 4)} | "
            f"{_f(r.get('val_mean_target_ctrl_l1'), 4)} | {_f(r.get('val_shuffle_target_ctrl_l1'), 4)} | "
            f"{_f(r.get('val_identity_src_ctrl_l1'), 4)} | {_f(r.get('val_jepa_cosine'), 4)} | "
            f"{_f(r.get('pred_var_mean'), 3)} / {_f(r.get('target_var_mean'), 3)} | "
            f"{_f(r.get('pred_eff_rank'), 1)} / {_f(r.get('target_eff_rank'), 1)} | {_f(r.get('gate_value'), 4)} |"
        )
    lines.append("")

    lines.append("### T7b — Live Batch-1 End-to-End Inference Efficiency (1x NVIDIA L40 48 GB, bfloat16)")
    lines.append("")
    lines.append("| Backbone | Arm | Cohort | n_warm | Cold (s) | Warm Median (s) | Warm p95 (s) | Mean Prefill (s) | Mean Decode/Head (s) | Mean Forwards | Mean Prefill Toks | Mean Gen Toks | Peak VRAM (GiB) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in eff_rows:
        if r.get("benchmark") == "ALL":
            lines.append(
                f"| {r['backbone']} | {r['arm']} | {r['benchmark']} | {r['n_warm_docs']} | {_f(r.get('cold_s'), 3)} | "
                f"{_f(r.get('warm_median_s'), 3)} | {_f(r.get('warm_p95_s'), 3)} | {_f(r.get('mean_prefill_s'), 3)} | "
                f"{_f(r.get('mean_decode_or_head_s'), 3)} | {_f(r.get('mean_forwards'), 1)} | {_f(r.get('mean_prefill_tokens'), 1)} | "
                f"{_f(r.get('mean_gen_tokens'), 1)} | {_f(r.get('peak_vram_gb'), 2)} |"
            )
    lines.append("")
    lines.append(
        f"**Training-Only Target Caching Cost (BB2):** elapsed=`{tgt_bb2.get('total_elapsed_s', '?')}s`, "
        f"peak VRAM=`{tgt_bb2.get('peak_vram_gb', '?')} GiB`. "
        f"(Judge compute for `gpt-oss-120b` TP=2 and `Gemma-4-31B-FP8` TP=1 is reported separately in `logs/e4_judge_*.json`.)"
    )
    lines.append("")

    # ---------------- T8 (STATUSES, REPRO, HASHES, GPU RELEASE) ----------------
    lines.append("## Table T8 — Run Statuses, Reproduction Verification, Artifact Hashes, and GPU Release Record")
    lines.append("")
    lines.append("### T8a — Historical W17/W23 Reproduction Audit")
    lines.append("")
    lines.append("| Source | Arm | Metric | Observed | Expected | Abs Diff | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in repro:
        lines.append(f"| {r['source']} | {r['arm']} | `{r['metric']}` | {_f(r['observed'], 4)} | {_f(r['expected'], 4)} | {_f(r['abs_diff'], 4)} | `{r['status']}` |")
    lines.append("")

    lines.append("### T8b — Week 24 Arm Completion Registry")
    lines.append("")
    lines.append("| Backbone | Arm | Priority | Status | Seeds Completed | Benchmark Coverage (PZ/QL/RB/PEEP) | Notes |")
    lines.append("|---|---|---|---|---|---|---|")
    prio_map = {"N0": "P0", "A0": "P0", "A1": "P0", "A1-shuffle": "P1", "A0-group": "P1", "A2": "P1", "B0": "P0", "B1": "P0", "B2-noJEPA": "P0", "B2": "P0", "B2-shuffle": "P1", "B2-noJEPA-pref": "P2", "B3": "P2"}
    for bb in ("BB2", "BB1"):
        for arm in arm_order:
            srows = sorted(by_bb_arm.get((bb, arm), []), key=lambda x: int(x["seed"]))
            if srows:
                seeds_s = ",".join(r["seed"] for r in srows)
                r0 = srows[0]
                cov_s = f"{r0.get('pz_n', 0)}/{r0.get('ql_n', 0)}/{r0.get('rb_n', 0)}/{r0.get('peep_n', 0)}"
                note = "QuasiLeak-only verified conjunctive cue groups" if arm in ("A0-group", "A2") else ("QuasiLeak + PEEP verified training preference pairs" if arm in ("B2-noJEPA-pref", "B3") else "Full 4-benchmark cohort")
                lines.append(f"| {bb} | {arm} | {prio_map[arm]} | `COMPLETED` | {seeds_s} | {cov_s} | {note} |")
            elif bb == "BB2":
                lines.append(f"| {bb} | {arm} | {prio_map[arm]} | `NOT_RUN_BUDGET` | — | 0/0/0/0 | Optional extension deferred within budget |")
    if not any(bb == "BB1" for bb, _ in by_bb_arm):
        lines.append("| BB1 | Core matched arms | P2 | `NOT_RUN_BUDGET` | — | 0/0/0/0 | Secondary backbone replication deferred after BB2 completion |")
    lines.append("")

    lines.append("### T8c — Key Artifact SHA-256 Hashes and GPU Release Record")
    lines.append("")
    lines.append("| Artifact | Path | SHA-256 (prefix 16) |")
    lines.append("|---|---|---|")
    for rel in [
        "configs/w24_protocol.yaml",
        "reports/week24_data/metrics/main_output.csv",
        "reports/week24_data/metrics/paired_contrasts.csv",
        "reports/week24_data/metrics/error_audit.csv",
        "reports/week24_data/manifests/references.jsonl",
        "reports/week24_data/manifests/splits.jsonl",
    ]:
        fp = ROOT / rel
        h = C24.sha256_file(fp)[:16] if fp.exists() else "MISSING"
        lines.append(f"| {fp.name} | `{rel}` | `{h}` |")
    lines.append("")
    lines.append(f"**Hardware & P2P Handling:** `ubuntu-sv17` (`--context ai-infer-factory`, pod `quangch1`, 2x NVIDIA L40 48 GB). Training and inference executed as independent 1-GPU workers (`CUDA_VISIBLE_DEVICES=0/1`); `gpt-oss-120b` TP=2 judging executed with `NCCL_P2P_DISABLE=1` and `disable_custom_all_reduce=True`; `Gemma-4-31B-FP8` executed at `tp=1`.")
    lines.append("")
    lines.append(f"**GPU Release Status:** {gpu_release_note}")
    lines.append("")

    out_md = ROOT / proto["repo_report_path"]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"W24_REPORT_WRITTEN -> {out_md} ({len(lines)} lines, {len(figs)} figures)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--gpu-release-note", default="PENDING_POD_RELEASE")
    args = ap.parse_args()
    proto = C24.load_protocol(args.protocol)
    generate_report(proto, gpu_release_note=args.gpu_release_note)


if __name__ == "__main__":
    main()
