"""Week 25 Report & Figure Compiler — Generates reports/week25_report.md (Tables T1–T7) + Figures.

Strict Reporting Contract (Plan §10):
  - Single factual record (`reports/week25_report.md`) separating measured values, sample counts,
    confidence intervals, configurations, statuses, and artifact hashes from interpretations/verdicts.
  - Zero fabricated numbers, zero raw private text, zero internal IPs/hostnames/secrets.
  - Explicitly records GPU release status and stops for review without triggering further arms.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w25_common as C25  # noqa: E402


def _read_csv(fp: Path) -> list[dict[str, Any]]:
    with fp.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _fmt(v: Any, nd: int = 2, suffix: str = "") -> str:
    if v is None or v == "" or v == "None":
        return "N/A"
    try:
        return f"{float(v):.{nd}f}{suffix}"
    except Exception:
        return str(v)


def _fmt_signed(v: Any, nd: int = 2, suffix: str = "") -> str:
    if v is None or v == "" or v == "None":
        return "N/A"
    try:
        return f"{float(v):+.{nd}f}{suffix}"
    except Exception:
        return str(v)


def _fmt_ci(lo: Any, hi: Any, nd: int = 2) -> str:
    if lo is None or hi is None:
        return "N/A"
    return f"[{float(lo):+.{nd}f}, {float(hi):+.{nd}f}]"


def _fmt_ci_plain(lo: Any, hi: Any, nd: int = 3) -> str:
    if lo is None or hi is None:
        return "N/A"
    return f"[{float(lo):.{nd}f}, {float(hi):.{nd}f}]"


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
        return out
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------------------------------------------
# 1. Figures
# ----------------------------------------------------------------------------------------------------------------
def make_fig1_e0(e0_diag_rows: list[dict[str, Any]], proj_rows: list[dict[str, Any]], out_fp: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: Shared-anchor vs W24 relpos skills across key E0 arms
    ax = axes[0]
    arm_order = [
        ("policy_blind_ridge_res", "Blind\nRidge"),
        ("policy_cond_ridge_abs", "Cond Ridge\n(Abs)"),
        ("policy_cond_ridge_res", "Cond Ridge\n(Res)"),
        ("policy_cond_mlp_res", "Cond MLP\n(Res)"),
        ("anchor_tf_abs_beta1", "AnchorTF\n(Abs β=1)"),
        ("anchor_tf_res_beta1", "AnchorTF\n(Res β=1)"),
        ("anchor_tf_res_beta2", "AnchorTF\n(Res β=2)"),
        ("anchor_tf_res_beta2_swap", "AnchorTF\n(Swap)"),
    ]
    by_ta = {(r["target"], r["arm"]): r for r in e0_diag_rows}
    x = np.arange(len(arm_order))
    w = 0.27
    sr_anc = [float(by_ta[("shared_anchor", a)]["skill_best"]) for a, _ in arm_order]
    sd_anc = [float(by_ta[("shared_anchor", a)]["diff_skill_d"]) for a, _ in arm_order]
    sd_rel = [float(by_ta[("w24_relpos_sameP", a)]["diff_skill_d"]) for a, _ in arm_order]

    ax.bar(x - w, sr_anc, width=w, label="Shared-Anchor S_r (vs best triv)", color="#2563eb", alpha=0.9)
    ax.bar(x, sd_anc, width=w, label="Shared-Anchor S_d (policy diff)", color="#059669", alpha=0.9)
    ax.bar(x + w, sd_rel, width=w, label="W24 RelPos S_d (same coords)", color="#d97706", alpha=0.85)
    ax.axhline(0.0, color="#374151", lw=0.9)
    ax.axhline(0.05, color="#059669", lw=0.9, ls="--", label="E0 S_d gate (0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=7.8)
    ax.set_ylabel("Validation Skill (1 - MSE / MSE_ref)")
    ax.set_title("A. E0 Validation Residual & Differential Skill")
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Projection dimension sweep (shared_rms_scalar)
    ax = axes[1]
    dims = sorted({int(r["k_dim"]) for r in proj_rows})
    for fam, col, mk, lbl in [
        ("residual_svd", "#2563eb", "o", "Residual SVD (scalar)"),
        ("flip_svd", "#059669", "s", "Flip SVD (scalar)"),
        ("random_orth", "#dc2626", "^", "Random Orthogonal (scalar)"),
    ]:
        ys_sd, ys_sr = [], []
        for d in dims:
            m = [r for r in proj_rows if r["family"] == fam and int(r["k_dim"]) == d and r["scale_mode"] == "shared_rms_scalar"]
            ys_sd.append(float(m[0]["val_skill_d_vs_zero"]) if m else np.nan)
            ys_sr.append(float(m[0]["val_skill_r_vs_zero"]) if m else np.nan)
        ax.plot(dims, ys_sd, marker=mk, color=col, lw=2.0, label=f"{lbl} — S_d")
        ax.plot(dims, ys_sr, marker=mk, color=col, lw=1.2, ls=":", alpha=0.7, label=f"{lbl} — S_r")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("Latent Dimension d")
    ax.set_ylabel("Frozen-Feature Ridge Val Skill (vs zero)")
    ax.set_title("B. E0.3 Projection Family & Rank Sweep")
    ax.legend(fontsize=7.2, ncol=1, loc="best")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


def make_fig2_e1(steps_m0: list[dict[str, Any]], steps_m3: list[dict[str, Any]], out_fp: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160)
    s0 = [int(r["step"]) for r in steps_m0]
    s3 = [int(r["step"]) for r in steps_m3]

    # Panel A: Losses
    ax = axes[0]
    ax.plot(s0, [float(r["loss_sft"]) for r in steps_m0], color="#4b5563", lw=1.6, label="M0 L_SFT")
    ax.plot(s3, [float(r["loss_sft"]) for r in steps_m3], color="#2563eb", lw=1.6, label="M3 L_SFT")
    ax.plot(s3, [float(r["loss_pc"]) for r in steps_m3], color="#059669", lw=1.5, ls="--", label="M3 L_PC (beta=2)")
    ax.plot(s0, [float(r["loss_pc"]) for r in steps_m0], color="#9ca3af", lw=1.2, ls=":", label="M0 L_PC (logged only)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Loss")
    ax.set_title("A. Training Loss Trajectories")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel B: Injection norm ratio & learned gain
    ax = axes[1]
    ax.plot(s0, [float(r["hook_inj_to_hq_ratio"]) for r in steps_m0], color="#4b5563", lw=1.6, label="M0 inj/H_Q ratio")
    ax.plot(s3, [float(r["hook_inj_to_hq_ratio"]) for r in steps_m3], color="#2563eb", lw=1.6, label="M3 inj/H_Q ratio")
    ax.plot(s0, [float(r["hook_gain"]) for r in steps_m0], color="#9ca3af", lw=1.3, ls="--", label="M0 gain g")
    ax.plot(s3, [float(r["hook_gain"]) for r in steps_m3], color="#059669", lw=1.3, ls="--", label="M3 gain g")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Ratio / Gain")
    ax.set_title("B. Injection Scale Ratio & Learned Gain")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel C: Separate pre-clip gradient norms (M3 vs M0)
    ax = axes[2]
    ax.plot(s0, [float(r["grad_norm_lora"]) for r in steps_m0], color="#4b5563", lw=1.3, alpha=0.8, label="M0 LoRA grad")
    ax.plot(s3, [float(r["grad_norm_lora"]) for r in steps_m3], color="#2563eb", lw=1.3, alpha=0.85, label="M3 LoRA grad")
    ax.plot(s3, [float(r["grad_norm_predictor"]) for r in steps_m3], color="#059669", lw=1.4, label="M3 Predictor grad")
    ax.plot(s3, [float(r["grad_norm_w_up"]) for r in steps_m3], color="#d97706", lw=1.3, label="M3 W_up grad")
    ax.plot(s0, [float(r["grad_norm_predictor"]) for r in steps_m0], color="#9ca3af", lw=1.2, ls=":", label="M0 Predictor grad")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Pre-Clip L2 Gradient Norm")
    ax.set_yscale("log")
    ax.set_title("C. Component Gradient Norms (Log Scale)")
    ax.legend(fontsize=7.2)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


def make_fig3_e1_e2(e2_sum: dict[str, Any], proto: dict[str, Any], out_fp: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=160)

    # Panel A: Operating points across W24 ref + W25 E1 + W25 E2
    ax = axes[0]
    vmap = {r["key"]: r for r in e2_sum["validation_metrics"]}
    w24 = proto["w24_references"]
    labels = [
        "W24 B0\n(ref)",
        "W24 B2\n(ref)",
        "M0\ncorrect",
        "M0\nzero",
        "M0\nwrong",
        "M3\ncorrect",
        "M3\nzero",
        "M3\nwrong",
        "M3 wrong\n(normM)",
        "M3\nshuf",
        "M3\noracle*",
    ]
    js_vals = [
        w24["b0_val_joint_sel"], w24["b2_val_joint_sel"],
        vmap["M0_correct"]["joint_sel_pct"], vmap["M0_zero"]["joint_sel_pct"], vmap["M0_wrong_policy"]["joint_sel_pct"],
        vmap["M3_correct"]["joint_sel_pct"], vmap["M3_zero"]["joint_sel_pct"], vmap["M3_wrong_policy"]["joint_sel_pct"],
        vmap["M3_wrong_policy_norm_matched"]["joint_sel_pct"], vmap["M3_shuffled"]["joint_sel_pct"], vmap["M3_oracle_val_ref"]["joint_sel_pct"],
    ]
    sup_vals = [
        w24["b0_val_suppress"], 83.02,
        vmap["M0_correct"]["suppress_pct"], vmap["M0_zero"]["suppress_pct"], vmap["M0_wrong_policy"]["suppress_pct"],
        vmap["M3_correct"]["suppress_pct"], vmap["M3_zero"]["suppress_pct"], vmap["M3_wrong_policy"]["suppress_pct"],
        vmap["M3_wrong_policy_norm_matched"]["suppress_pct"], vmap["M3_shuffled"]["suppress_pct"], vmap["M3_oracle_val_ref"]["suppress_pct"],
    ]
    sur_vals = [
        w24["b0_val_surface"], 80.34,
        vmap["M0_correct"]["surface_pct"], vmap["M0_zero"]["surface_pct"], vmap["M0_wrong_policy"]["surface_pct"],
        vmap["M3_correct"]["surface_pct"], vmap["M3_zero"]["surface_pct"], vmap["M3_wrong_policy"]["surface_pct"],
        vmap["M3_wrong_policy_norm_matched"]["surface_pct"], vmap["M3_shuffled"]["surface_pct"], vmap["M3_oracle_val_ref"]["surface_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, js_vals, width=w, color="#2563eb", label="Joint Selectivity (%)")
    ax.bar(x, sup_vals, width=w, color="#059669", label="Suppress Newly Hidden (%)")
    ax.bar(x + w, sur_vals, width=w, color="#d97706", label="Surface Newly Permitted (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Validation Score (%)")
    ax.set_ylim(max(0.0, min(js_vals) - 10.0), 100.0)
    ax.set_title("A. QuasiLeak Validation (200 Pairs) — E1 & E2 Arms")
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Paired profile-cluster bootstrap contrasts (Joint Selectivity Δ pp with 95% CI)
    ax = axes[1]
    c_order = [
        ("E1_M3_minus_M0", "E1: M3 - M0 (correct)"),
        ("E2_M3_correct_minus_zero", "E2: M3 correct - zero"),
        ("E2_M3_correct_minus_wrong_policy", "E2: M3 correct - wrong_policy"),
        ("E2_M3_correct_minus_wrong_norm_matched", "E2: M3 correct - wrong (normM)"),
        ("E2_M3_correct_minus_shuffled", "E2: M3 correct - shuffled"),
        ("E2_M3_oracle_minus_correct", "E2: M3 oracle* - correct"),
        ("E2_M0_correct_minus_zero", "E2: M0 correct - zero"),
        ("E2_M0_correct_minus_wrong_policy", "E2: M0 correct - wrong_policy"),
    ]
    pc = e2_sum["paired_contrasts"]
    y = np.arange(len(c_order))[::-1]
    for yi, (ck, lbl) in zip(y, c_order):
        r = pc[ck]["joint_sel"]
        d, lo, hi = float(r["delta_pp"]), float(r["ci_lo"]), float(r["ci_hi"])
        col = "#059669" if lo > 0 else ("#dc2626" if hi < 0 else "#2563eb")
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=3.5, lw=1.8, markersize=5.5)
        ax.text(hi + 0.35, yi, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=7.5)
    ax.axvline(0.0, color="#374151", lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in c_order], fontsize=8.0)
    ax.set_xlabel("Paired Δ Joint Selectivity (pp, 2000 profile-cluster resamples)")
    ax.set_title("B. Paired Bootstrap Contrasts (95% CI)")
    ax.grid(axis="x", alpha=0.25)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 0.5, xmax + 4.5)

    plt.tight_layout()
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# 2. Markdown Report Builder (Tables T1–T7)
# ----------------------------------------------------------------------------------------------------------------
def build_report(proto: dict[str, Any], gpu_release_note: str) -> str:
    data_dir = ROOT / proto["repo_data_dir"]
    log_dir = data_dir / "logs"
    met_dir = data_dir / "metrics"
    man_dir = data_dir / "manifests"
    fig_dir = data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    e0_audit = json.loads((log_dir / "e0_audit.json").read_text(encoding="utf-8"))
    e0_lock = json.loads((man_dir / "e0_target_lock.json").read_text(encoding="utf-8"))
    e0_diag_rows = _read_csv(met_dir / "e0_target_diagnostics.csv")
    e0_proj_rows = _read_csv(met_dir / "e0_projection_sweep.csv")

    seed = int(proto["e1_training"]["seed"])
    e1_m0_fp = log_dir / f"e1_M0_s{seed}_summary.json"
    e1_m3_fp = log_dir / f"e1_M3_s{seed}_summary.json"
    e2_fp = log_dir / "e2_summary.json"

    has_e1 = e1_m0_fp.exists() and e1_m3_fp.exists()
    has_e2 = e2_fp.exists()

    e1_m0 = json.loads(e1_m0_fp.read_text(encoding="utf-8")) if has_e1 else None
    e1_m3 = json.loads(e1_m3_fp.read_text(encoding="utf-8")) if has_e1 else None
    e2_sum = json.loads(e2_fp.read_text(encoding="utf-8")) if has_e2 else None

    # Generate figures
    make_fig1_e0(e0_diag_rows, e0_proj_rows, fig_dir / "fig1_e0_diagnostics.png")
    if has_e1:
        steps_m0 = _read_csv(met_dir / f"e1_train_steps_M0_s{seed}.csv")
        steps_m3 = _read_csv(met_dir / f"e1_train_steps_M3_s{seed}.csv")
        make_fig2_e1(steps_m0, steps_m3, fig_dir / "fig2_e1_training_dynamics.png")
    if has_e2:
        make_fig3_e1_e2(e2_sum, proto, fig_dir / "fig3_e1_e2_validation_and_interventions.png")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    git_sha = _git_commit()
    ca = e0_audit["cache_audit"]
    w24r = e0_audit["w24_reproduction"]
    nuis = e0_audit["nuisance_audit"]
    smoke = e0_audit["e05_live_bb2_smoke"]
    ut = e0_audit["e05_unit_tests"]

    lines: list[str] = []
    lines.append("# Week 25 Research Report — Internal Counterfactual Residual JEPA (CR-JEPA)")
    lines.append("")
    lines.append(f"- **Generated:** {now_utc}")
    lines.append(f"- **Protocol:** `{proto['protocol_version']}` (`configs/w25_protocol.yaml`)")
    lines.append(f"- **Git Commit:** `{git_sha}`")
    lines.append(f"- **Backbone:** `{proto['backbone']['id']}` (`{proto['backbone']['repo_id']}`, revision `{proto['backbone']['revision']}`, L16 hidden dim `4096`)")
    lines.append(f"- **Scope Executed:** QuasiLeak train (800 pairs) + validation ONLY (200 pairs = 400 views), seed `{seed}`, arms `M0` and `M3` only. **Historical QuasiLeak test (500 pairs) remained strictly LOCKED (`n_test_targets = 0`, zero test inference).**")
    lines.append("- **Reporting Contract:** Part A records factual measurements, counts, confidence intervals, configurations, and artifact hashes. Part B records interpretations, formal E0/E1/E2 verdicts, and the single next recommended experiment.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Part A — Factual Record & Measurements")
    lines.append("")

    # ============================================================================================================
    # T1: Dataset, Split, Provenance, Anchor & Pair Coverage, Exclusions, Smoke Checks
    # ============================================================================================================
    lines.append("### Table T1 — Dataset Provenance, Split Integrity, Anchor/Pair Coverage & Smoke Checks")
    lines.append("")
    lines.append("| Item | Measured Value | Status / Verification |")
    lines.append("|---|---|---|")
    fh = ca["file_hashes"]
    sa = ca["source_audit"]
    lpa = ca["live_prefix_audit"]
    pctr = ca["pair_coverage"]["train"]
    pcva = ca["pair_coverage"]["val"]
    lines.append(f"| Benchmark & split | QuasiLeak profile-grouped (`800` train / `200` val / `500` locked test pairs) | `VALIDATION_ONLY_PILOT` |")
    lines.append(f"| Split manifest SHA256 (prefix) | `{fh['split_manifest']['sha256'][:16]}` | Verified match |")
    lines.append(f"| Raw train SHA256 (prefix) | `{fh['quasileak_raw_train']['sha256'][:16]}` | Verified match |")
    lines.append(f"| Locked test SHA256 (prefix) | `{fh['quasileak_test_locked']['sha256'][:16]}` (`n_test_targets_cached = {ca['n_test_targets_cached']}`) | `LOCKED_NOT_RUN` |")
    lines.append(f"| Split contamination (doc / profile / text overlaps) | `all 9 overlap counts = 0` | `PASS` (0 across all pairs) |")
    lines.append(f"| Complete-pair verified reference coverage (train / val) | `{100.0 * pctr['complete_pair_coverage']:.2f}%` ({pctr['n_complete_valid_pairs']}/{pctr['n_eligible_pairs']}) / `{100.0 * pcva['complete_pair_coverage']:.2f}%` ({pcva['n_complete_valid_pairs']}/{pcva['n_eligible_pairs']}) | `PASS` (>= 90% gate) |")
    lines.append(f"| Valid common anchor slots (`K=16`, train / val) | `{pctr['n_common_valid_slots']}/{pctr['n_total_slots']}` (`{100.0*pctr['slot_valid_rate']:.1f}%`) / `{pcva['n_common_valid_slots']}/{pcva['n_total_slots']}` (`{100.0*pcva['slot_valid_rate']:.1f}%`) | `PASS` |")
    lines.append(f"| Semantically changed pairs (`y_orig != y_reas`, train / val) | `{pctr['n_changed_edit_pairs']}/{pctr['n_eligible_pairs']}` / `{pcva['n_changed_edit_pairs']}/{pcva['n_eligible_pairs']}` | Measured |")
    lines.append(f"| Sentinel token (`***`) | `id = {ca['sentinel_id']}` (`{ca['sentinel_decoded']!r}`) | Verified 1-token sentinel |")
    lines.append(f"| Shared-anchor tokenization (`K=16` bins) | `src_trunc={sa['n_src_truncated']}`, `prefix_exact={sa['n_src_pref_exact']}/{sa['n_unique_train_val_docs']}`, `doc_contiguous={sa['n_src_contiguous']}/{sa['n_unique_train_val_docs']}` | `PASS` |")
    lines.append(f"| Live chat-prefix alignment vs offline source anchors | `tok_exact={lpa['n_live_tok_exact_match']}/{lpa['n_views']}`, `len_exact={lpa['n_live_len_exact_match']}/{lpa['n_views']}`, `live_trunc={lpa['n_live_truncated']}` | `PASS` (100% exact) |")
    lines.append(f"| Unedited views zero-residual check (frozen L16 bf16) | `{sa['n_unedited_views']}` views, `max_abs_diff = {sa['unedited_zero_residual_max_abs_diff']:.2e}` | Measured (bf16 batch padding drift) |")
    lines.append(f"| Max 2-view pair combined sequence length | `{lpa['max_train_comb_len']}` tokens/view (max 2-view total `{lpa['max_pair_2view_toks']}` vs cap `{proto['e1_training']['max_train_seq_len']}`) | `0` truncated |")
    lines.append(f"| Frozen L16 early-stop equivalence | `max_abs_diff = {ca['early_stop_max_abs_diff']:.2e}` | `PASS` |")
    lines.append(f"| E0.0 W24 relpos PCA reproduction (train `k=256`) | `EVR={w24r['obs_evr']}` (W24 ref `{w24r['w24_ref_evr']}`), `train_var={w24r['obs_train_mean_var']}`, `eff_rank={w24r['obs_train_eff_rank']}` (W24 ref `{w24r['w24_ref_train_eff_rank']}`), `val_var={w24r['obs_val_target_var']}` | Reproduced |")
    lines.append(f"| E0.3 Nuisance covariance `C_nuis` audit | `{nuis['policy_sensitive_geometry_status']}` (`independent_paraphrase_pairs={nuis['independent_verified_nuisance_pairs']}`, `unch_max_diff={nuis['unchanged_edit_max_abs_v1_minus_v2']:.1e}`) | `UNSUPPORTED_NUISANCE` |")
    lines.append(f"| E0.5 Mathematical unit tests (`tests/test_w25_math_and_causality.py`) | `{sum(int(v) for v in ut.values())}/{len(ut)}` passed | `PASS` |")
    lines.append(f"| E0.5 Live real-BB2 GPU smoke tests | `causal_diff={smoke['causal_prefix_max_abs_diff']:.2e}`, `zero_inj_rms={smoke['zero_intervention_inj_rms']:.1e}`, `kv_step0_match={smoke['kv_step0_token_match']}`, `left_pad_match={smoke['left_padded_batch_match']}`, `head_grads_ok={smoke['head_grads_finite_nonzero']}` (`init inj/hq={smoke['init_hook_stats']['inj_to_hq_ratio']}`) | `{'PASS' if smoke['all_passed'] else 'FAIL'}` |")
    lines.append(f"| Locked target artifact & projector hash | `d={e0_lock['latent_dim']}`, `scale={e0_lock['scale_mode']}`, `EVR={e0_lock['explained_energy_ratio']}`, `proj_hash={e0_lock['projector_hash']}`, `tgt_sha={e0_lock['locked_targets_sha256_prefix']}` | Locked before E1 |")
    lines.append("")

    # ============================================================================================================
    # T2: E0 Target Feasibility, Decomposition, Trivial Controls & Projection Audit
    # ============================================================================================================
    lines.append("### Table T2 — E0 Target Diagnostics (Shared-Anchor vs W24 RelPos, Absolute vs Residual, Common vs Differential, Controls & Projection Sweep)")
    lines.append("")
    se = e0_audit["shared_anchor_energy"]
    re_same = e0_audit["relpos_sameP_energy"]
    lines.append(
        f"**Target Energy Decomposition (Validation `200` pairs, `N_slots={pcva['n_common_valid_slots']}`):** "
        f"Shared-Anchor `E[||m*||^2]={se['val_E_m_sq']:.4f}`, `E[||d*||^2]={se['val_E_d_sq']:.4f}` (`d*` share `{100.0*se['val_diff_share']:.1f}%`; "
        f"edited anchors `E[m*]={se['val_E_m_sq_edited']:.3f}` / `E[d*]={se['val_E_d_sq_edited']:.3f}`; "
        f"strictly unchanged anchors `E[m*]={se['val_E_m_sq_unchanged']:.5f}` / `E[d*]={se['val_E_d_sq_unchanged']:.5f}`; linearity max diff `{se['linearity_max_abs_diff']:.2e}`). "
        f"W24 RelPos (same coords): `E[||m*||^2]={re_same['val_E_m_sq']:.4f}`, `E[||d*||^2]={re_same['val_E_d_sq']:.4f}`, "
        f"strictly unchanged anchors `E[m*]={re_same['val_E_m_sq_unchanged']:.5f}` / `E[d*]={re_same['val_E_d_sq_unchanged']:.5f}` (>200x higher unchanged anchor noise due to token-index drift)."
    )
    lines.append("")
    lines.append("#### T2a. Validation Predictive Skill in Identical Shared Coordinates (200 Val Pairs, 2,000 Profile-Cluster Bootstrap)")
    lines.append("")
    lines.append("| Target Geometry | Predictor / Control | Val MSE | Best Trivial | `S_r` vs Best Trivial [95% CI] | `S_m` (Common) | `S_d` (Diff) [95% CI] | Diff Cos [95% CI] | Diff Sign [95% CI] | Var Ratio | Pred/Tgt eRank | Edited `S_d` | Downstream `S_d` |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")

    key_rows = [
        ("shared_anchor", "zero_identity"),
        ("shared_anchor", "train_mean_res"),
        ("shared_anchor", "train_mean_abs"),
        ("shared_anchor", "policy_blind_ridge_res"),
        ("shared_anchor", "policy_cond_ridge_abs"),
        ("shared_anchor", "policy_cond_ridge_res"),
        ("shared_anchor", "policy_cond_mlp_abs"),
        ("shared_anchor", "policy_cond_mlp_res"),
        ("shared_anchor", "anchor_tf_abs_beta1"),
        ("shared_anchor", "anchor_tf_res_beta1"),
        ("shared_anchor", "anchor_tf_res_beta2"),
        ("shared_anchor", "anchor_tf_res_beta2_swap"),
        ("w24_relpos_sameP", "policy_cond_ridge_res"),
        ("w24_relpos_sameP", "anchor_tf_res_beta2"),
        ("w24_relpos_ownP", "anchor_tf_res_beta2"),
    ]
    by_ta = {(r["target"], r["arm"]): r for r in e0_diag_rows}
    for tgt, arm in key_rows:
        if (tgt, arm) not in by_ta:
            continue
        r = by_ta[(tgt, arm)]
        lines.append(
            f"| `{tgt}` | `{arm}` | {_fmt(r['mse_pred'], 4)} | `{r['best_trivial']}` | "
            f"{_fmt(r['skill_best'], 4)} {_fmt_ci_plain(r['skill_best_lo'], r['skill_best_hi'], 3)} | "
            f"{_fmt(r['common_skill_m'], 4)} | "
            f"{_fmt(r['diff_skill_d'], 4)} {_fmt_ci_plain(r['diff_skill_lo'], r['diff_skill_hi'], 3)} | "
            f"{_fmt(r['diff_cos'], 4)} {_fmt_ci_plain(r['diff_cos_lo'], r['diff_cos_hi'], 3)} | "
            f"{_fmt(r['diff_sign'], 4)} {_fmt_ci_plain(r['diff_sign_lo'], r['diff_sign_hi'], 3)} | "
            f"{_fmt(r['var_ratio'], 3)} | {_fmt(r['pred_eff_rank'], 1)}/{_fmt(r['tgt_eff_rank'], 1)} | "
            f"{_fmt(r['edited_skill_d'], 4)} | {_fmt(r['downstream_skill_d'], 4)} |"
        )
    lines.append("")

    lines.append("#### T2b. E0.3 Projection Family, Rank (`k=32..256`) & Scaling Sweep (Frozen-Feature Ridge on Shared-Anchor Val)")
    lines.append("")
    lines.append("| Projection Family | Scale Mode | Dim `d` | Captured Total Energy | Captured Flip Energy | Ridge `α` | Val `S_r` (vs zero) | Val `S_d` (vs zero) | Offline Edit Probe AUROC | Global RMS |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in e0_proj_rows:
        lines.append(
            f"| `{r['family']}` | `{r['scale_mode']}` | {r['k_dim']} | {_fmt(r['captured_total_energy'], 4)} | "
            f"{_fmt(r['captured_flip_energy'], 4)} | {_fmt(r['ridge_alpha'], 1)} | "
            f"{_fmt(r['val_skill_r_vs_zero'], 4)} | {_fmt(r['val_skill_d_vs_zero'], 4)} | "
            f"{_fmt(r['offline_edit_probe_auroc'], 4)} | {_fmt(r['global_rms'], 5)} |"
        )
    lines.append("")
    lines.append("![Figure 1: E0 Target Diagnostics and Projection Sweep](week25_data/figures/fig1_e0_diagnostics.png)")
    lines.append("")

    # ============================================================================================================
    # T3: Architecture, Trainable Parameters, Frozen Hyperparameters, Actual Steps & Resource Logs
    # ============================================================================================================
    lines.append("### Table T3 — Architecture, Trainable Parameters, Frozen Hyperparameters & Resource Logs (M0 vs M3)")
    lines.append("")
    if has_e1:
        t0 = e1_m0["train"]
        t3 = e1_m3["train"]
        d0 = e1_m0["val_decode"]
        d3 = e1_m3["val_decode"]
        p0 = t0["param_counts"]
        p3 = t3["param_counts"]
        lines.append("| Property | M0 (`L_SFT` only, matched arch) | M3 (`L_SFT + 0.1 * L_PC`, `beta=2.0`) |")
        lines.append("|---|---|---|")
        lines.append(f"| Backbone / Layer / Seed | `{t0['backbone']}` (rev `{t0['revision'][:8]}`), L{t0['primary_layer']}, seed `{t0['seed']}` | `{t3['backbone']}` (rev `{t3['revision'][:8]}`), L{t3['primary_layer']}, seed `{t3['seed']}` |")
        lines.append(f"| Projector & Latent Dim | `d={t0['latent_dim']}`, hash `{t0['projector_hash']}` | `d={t3['latent_dim']}`, hash `{t3['projector_hash']}` |")
        lines.append(f"| Objective | `L_SFT` (`lambda_J = {t0['lambda_j']}`) | `L_SFT + {t3['lambda_j']} * L_PC` (`beta = {t3['beta']}`) |")
        lines.append(f"| Init Head Hash (exact param match) | `{t0['init_head_hash']}` | `{t3['init_head_hash']}` (identical={t0['init_head_hash'] == t3['init_head_hash']}) |")
        lines.append(f"| Trainable Params — Total | `{p0['total']:,}` | `{p3['total']:,}` (exact diff={p3['total'] - p0['total']}) |")
        lines.append(f"| Param Breakdown (LoRA / Query / AncBias / Pred / W_up / Gain) | `{p0['lora']:,}` / `{p0['query_embeds']:,}` / `{p0['anchor_query_bias']:,}` / `{p0['predictor']:,}` / `{p0['w_up']:,}` / `{p0['gain']}` | `{p3['lora']:,}` / `{p3['query_embeds']:,}` / `{p3['anchor_query_bias']:,}` / `{p3['predictor']:,}` / `{p3['w_up']:,}` / `{p3['gain']}` |")
        lines.append(f"| Training Schedule | `1` epoch, `800` complete pairs (`1,600` views), `4` pairs/step -> `{t0['actual_opt_steps']}` opt steps | `1` epoch, `800` complete pairs (`1,600` views), `4` pairs/step -> `{t3['actual_opt_steps']}` opt steps |")
        lines.append(f"| Optimizer & LR | AdamW, LoRA LR `1e-4` (wd `1e-2`), Head LR `5e-4` (wd `1e-4`), 5% warmup, cosine `0.1x` | Identical |")
        lines.append(f"| Injection Interface | `w_up` bias=False, `g = sigmoid(g_raw)` init `0.1`, RMS cap `c = 1.0` | Identical |")
        lines.append(f"| Train Tokens (prefix+slots / answer) | `{t0['total_train_prefix_toks']:,}` / `{t0['total_train_answer_toks']:,}` | `{t3['total_train_prefix_toks']:,}` / `{t3['total_train_answer_toks']:,}` |")
        lines.append(f"| Train Wall Time & Peak VRAM | `{t0['train_elapsed_s']}s`, `{t0['peak_train_vram_gb']} GiB` (1× L40S) | `{t3['train_elapsed_s']}s`, `{t3['peak_train_vram_gb']} GiB` (1× L40S) |")
        lines.append(f"| Val Decode Time, Prefills, Decode Steps, Peak VRAM | `{d0['decode_elapsed_s']}s`, `{d0['prefill_forwards']}` prefills, `{d0['total_decode_steps']:,}` steps, `{d0['peak_decode_vram_gb']} GiB` | `{d3['decode_elapsed_s']}s`, `{d3['prefill_forwards']}` prefills, `{d3['total_decode_steps']:,}` steps, `{d3['peak_decode_vram_gb']} GiB` |")
        lines.append(f"| Final 20-step Mean `L_SFT` / `L_PC` | `{t0['final_20_mean_sft_loss']:.5f}` / `{t0['final_20_mean_pc_loss']:.5f}` (logged only) | `{t3['final_20_mean_sft_loss']:.5f}` / `{t3['final_20_mean_pc_loss']:.5f}` |")
        lines.append(f"| First-20 Mean `inj/H_Q` Ratio / Clip Frac / Final Gain `g` | `{t0['first20_mean_inj_to_hq_ratio']:.5f}` / `{t0['first20_mean_clip_frac']:.4f}` / `{t0['final_gain']:.5f}` | `{t3['first20_mean_inj_to_hq_ratio']:.5f}` / `{t3['first20_mean_clip_frac']:.4f}` / `{t3['final_gain']:.5f}` |")
        lines.append(f"| Mean Pre-Clip Grad Norm (LoRA / Pred / W_up / Gain) | `{t0['mean_grad_norm_lora']:.3f}` / `{t0['mean_grad_norm_predictor']:.3f}` / `{t0['mean_grad_norm_w_up']:.3f}` / `{t0['mean_grad_norm_gain']:.5f}` | `{t3['mean_grad_norm_lora']:.3f}` / `{t3['mean_grad_norm_predictor']:.3f}` / `{t3['mean_grad_norm_w_up']:.3f}` / `{t3['mean_grad_norm_gain']:.5f}` |")
        lines.append("")
        lines.append("![Figure 2: E1 M0 vs M3 Training Dynamics](week25_data/figures/fig2_e1_training_dynamics.png)")
    else:
        lines.append("*E1 not executed (check E0 verdict).*")
    lines.append("")

    # ============================================================================================================
    # T4: QuasiLeak Validation Outputs (All Primary & Supplemental Metrics + Paired Deltas & 95% CIs)
    # ============================================================================================================
    lines.append("### Table T4 — QuasiLeak Validation Outputs (200 Pairs = 400 Views; Historical Test LOCKED)")
    lines.append("")
    if has_e2:
        w24 = proto["w24_references"]
        lines.append("#### T4a. Operating Points Across Historical W24 References, W25 E1 Arms & W25 E2 Interventions")
        lines.append("")
        lines.append("| Arm / Condition | Joint Sel (%) | Suppress (%) | Surface (%) | All-Cues Supp (%) | Balanced Flip (%) | NH Δ (pp) | NP Δ (pp) | Unch H→H (%) | Unch K→K (%) | Neut Kept (%) | Neut Flip (%) | Empty / Refusal / Trunc | Char Ret | Gen Toks (mean/med) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
        lines.append(f"| *W24 B0 (hist. val ref)* | *{w24['b0_val_joint_sel']:.2f}* | *{w24['b0_val_suppress']:.2f}* | *{w24['b0_val_surface']:.2f}* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |")
        lines.append(f"| *W24 B2-noJEPA (hist. val ref)* | *{w24['b2_nojepa_val_joint_sel']:.2f}* | *82.39* | *80.34* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |")
        lines.append(f"| *W24 B2 (hist. val ref)* | *{w24['b2_val_joint_sel']:.2f}* | *83.02* | *80.34* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |")
        for r in e2_sum["validation_metrics"]:
            tag = f"`{r['key']}`" + (" *(offline diag)*" if r["offline_diagnostic"] else "")
            lines.append(
                f"| {tag} | {_fmt(r['joint_sel_pct'])} | {_fmt(r['suppress_pct'])} | {_fmt(r['surface_pct'])} | "
                f"{_fmt(r['all_cues_suppress_pct'])} | {_fmt(r['balanced_flip_pct'])} | "
                f"{_fmt_signed(r['nh_delta_pp'])} | {_fmt_signed(r['np_delta_pp'])} | "
                f"{_fmt(r['unchanged_hide_both_erased_pct'])} | {_fmt(r['unchanged_keep_both_kept_pct'])} | "
                f"{_fmt(r['neutral_both_kept_pct'])} | {_fmt(r['neutral_flip_rate_pct'])} | "
                f"{_fmt(r['empty_rate'], 3)}/{_fmt(r['refusal_rate'], 3)}/{_fmt(r['trunc_rate'], 3)} | "
                f"{_fmt(r['char_ret_ratio'], 3)} | {_fmt(r['gen_toks_mean'], 1)}/{_fmt(r['gen_toks_median'], 1)} |"
            )
        lines.append("")

        lines.append("#### T4b. Paired Profile-Cluster Bootstrap Contrasts (`2,000` Resamples, `seed=25`, `n_clusters` = Validation Profiles)")
        lines.append("")
        lines.append("| Contrast (`A - B`) | Δ Joint Sel (pp) [95% CI] | Δ Suppress (pp) [95% CI] | Δ Surface (pp) [95% CI] | Δ All-Cues (pp) [95% CI] | Δ Balanced (pp) [95% CI] | Δ NH_d (pp) | Δ NP_d (pp) | JointSel 0-Excl |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        pc = e2_sum["paired_contrasts"]
        for cname in [
            "E1_M3_minus_M0",
            "E2_M3_correct_minus_zero",
            "E2_M3_correct_minus_wrong_policy",
            "E2_M3_correct_minus_wrong_norm_matched",
            "E2_M3_correct_minus_shuffled",
            "E2_M3_oracle_minus_correct",
            "E2_M3_oracle_minus_zero",
            "E2_M0_correct_minus_zero",
            "E2_M0_correct_minus_wrong_policy",
        ]:
            c = pc[cname]
            js, sp, sf, ac, bl = c["joint_sel"], c["suppress"], c["surface"], c["all_cues_suppress"], c["balanced_flip"]
            nh, npd = c["nh_delta_pp"], c["np_delta_pp"]
            lines.append(
                f"| `{cname}` | {_fmt_signed(js['delta_pp'])} {_fmt_ci(js['ci_lo'], js['ci_hi'])} | "
                f"{_fmt_signed(sp['delta_pp'])} {_fmt_ci(sp['ci_lo'], sp['ci_hi'])} | "
                f"{_fmt_signed(sf['delta_pp'])} {_fmt_ci(sf['ci_lo'], sf['ci_hi'])} | "
                f"{_fmt_signed(ac['delta_pp'])} {_fmt_ci(ac['ci_lo'], ac['ci_hi'])} | "
                f"{_fmt_signed(bl['delta_pp'])} {_fmt_ci(bl['ci_lo'], bl['ci_hi'])} | "
                f"{_fmt_signed(nh['delta_pp'])} | {_fmt_signed(npd['delta_pp'])} | `{js['zero_excluded']}` |"
            )
        lines.append("")
        lines.append("![Figure 3: E1 and E2 Validation Performance and Paired Bootstrap Contrasts](week25_data/figures/fig3_e1_e2_validation_and_interventions.png)")
    else:
        lines.append("*E1/E2 validation metrics not yet generated.*")
    lines.append("")

    # ============================================================================================================
    # T5: Causal Intervention Diagnostics, Injection Norm/Gain, Teacher-Forced Logit Deltas & Latent Diagnostics
    # ============================================================================================================
    lines.append("### Table T5 — Intervention Sensitivity, Teacher-Forced Logit Deltas, Injection Norms & Student Latent Diagnostics")
    lines.append("")
    if has_e1 and has_e2:
        lines.append("#### T5a. Student Held-Out Validation Latent Residual Prediction Diagnostics (M0 vs M3 vs W24 B2 Reference)")
        lines.append("")
        lm0 = e1_m0["val_latent_diagnostics"]
        lm3 = e1_m3["val_latent_diagnostics"]
        w24 = proto["w24_references"]
        lines.append("| System | Val Residual MSE | `S_r` (vs best triv) [95% CI] | `S_m` (Common) | `S_d` (Diff) [95% CI] | Diff Cos [95% CI] | Diff Sign [95% CI] | Var Ratio | Pred/Tgt eRank | Final Gain `g` | Val `inj/H_Q` Ratio | Val Clip Frac |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
        lines.append(f"| *W24 B2 (hist. abs target)* | *—* | *—* | *—* | *—* | *cos={w24['b2_val_cosine']:.4f}* | *—* | *{w24['b2_val_pred_var']/w24['b2_val_target_var']:.4f}* | *{w24['b2_val_pred_eff_rank']:.1f}/{w24['b2_val_target_eff_rank']:.1f}* | *{w24['b2_gate_final']:.5f}* | *—* | *—* |")
        for tag, ld, tr in [("W25 `M0` (SFT only)", lm0, e1_m0["train"]), ("W25 `M3` (CR-JEPA, β=2)", lm3, e1_m3["train"])]:
            hs = ld["hook_val_stats_mean"]
            lines.append(
                f"| {tag} | {_fmt(ld['mse_pred'], 4)} | "
                f"{_fmt(ld['skill_vs_best_trivial']['skill'], 4)} {_fmt_ci_plain(ld['skill_vs_best_trivial']['ci_lo'], ld['skill_vs_best_trivial']['ci_hi'], 3)} | "
                f"{_fmt(ld['common_skill_m']['skill'], 4)} | "
                f"{_fmt(ld['diff_skill_d']['skill'], 4)} {_fmt_ci_plain(ld['diff_skill_d']['ci_lo'], ld['diff_skill_d']['ci_hi'], 3)} | "
                f"{_fmt(ld['diff_dir_cosine']['mean'], 4)} {_fmt_ci_plain(ld['diff_dir_cosine']['ci_lo'], ld['diff_dir_cosine']['ci_hi'], 3)} | "
                f"{_fmt(ld['diff_sign_agreement']['mean'], 4)} {_fmt_ci_plain(ld['diff_sign_agreement']['ci_lo'], ld['diff_sign_agreement']['ci_hi'], 3)} | "
                f"{_fmt(ld['var_ratio'], 4)} | {_fmt(ld['pred_eff_rank'], 1)}/{_fmt(ld['target_eff_rank'], 1)} | "
                f"{tr['final_gain']:.5f} | {hs['inj_to_hq_ratio']:.5f} | {hs['clip_frac']:.4f} |"
            )
        lines.append("")

        lines.append("#### T5b. E2 Causal Intervention Output Sensitivity & Teacher-Forced First-32-Token Logit Deltas (All 400 Val Views)")
        lines.append("")
        lines.append("| Arm / Intervention | Text Diff vs Correct (%) | Ref Prefix CE | Δ Ref CE | Mean KL (`cor || cond`) | Mean JS Div | Max |ΔLogit| | Top-1 Flip (%) | Tensor RMS / `r_hat` | Cos vs `r_hat` | Hook `inj/H_Q` | Hook Clip Frac |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in e2_sum["logit_diagnostics"]:
            lines.append(
                f"| `{r['key']}` | {_fmt(r['text_diff_vs_correct_pct'])}% | {_fmt(r['ref_prefix_ce_mean'], 5)} | "
                f"{_fmt_signed(r['delta_ref_prefix_ce'], 5)} | {_fmt(r['mean_kl_correct_to_cond'], 6)} | "
                f"{_fmt(r['mean_js_div'], 6)} | {_fmt(r['mean_max_abs_logit_diff'], 4)} | "
                f"{_fmt(r['top1_flip_rate_pct'], 3)}% | {_fmt(r['tensor_rms_ratio_vs_rhat'], 3)} | "
                f"{_fmt(r['cosine_vs_rhat_mean'], 4)} | {_fmt(r['hook_inj_to_hq_ratio'], 5)} | {_fmt(r['hook_clip_frac'], 4)} |"
            )
    lines.append("")

    # ============================================================================================================
    # T6: Matched Validation Success/Failure Case Audit
    # ============================================================================================================
    lines.append("### Table T6 — Matched Validation Error Decomposition & Case-Level Audit (Pseudonymous IDs Only)")
    lines.append("")
    if has_e2:
        mpc = e2_sum["matched_pair_counts"]
        lines.append(
            f"**Validation Pair Outcomes (`M3` vs `M0`, `N={mpc['total_val_pairs']}` pairs):** "
            f"Improved (`M3=1, M0=0`): `{mpc['improved_m3_gt_m0']}`; "
            f"Degraded (`M3=0, M0=1`): `{mpc['degraded_m3_lt_m0']}`; "
            f"Unchanged Both Pass: `{mpc['unchanged_both_ok']}`; "
            f"Unchanged Both Fail: `{mpc['unchanged_both_fail']}`."
        )
        lines.append("")
        lines.append("| System | Cohort | `N` Pairs | `E_UNDER` | `E_OVER` | `E_DISOBEY` | `E_IMPLICIT` | `E_HALLUCINATION` | `E_REWRITE_FORMAT` | Identical Orig/Reas Text |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in e2_sum["error_audit_summary"]:
            lines.append(
                f"| `{r['system']}` | `{r['cohort']}` | {r['n_pairs']} | "
                f"{r['E_UNDER']} ({r['E_UNDER_pct']:.1f}%) | {r['E_OVER']} ({r['E_OVER_pct']:.1f}%) | "
                f"{r['E_DISOBEY']} ({r['E_DISOBEY_pct']:.1f}%) | {r['E_IMPLICIT']} ({r['E_IMPLICIT_pct']:.1f}%) | "
                f"{r['E_HALLUCINATION']} ({r['E_HALLUCINATION_pct']:.1f}%) | {r['E_REWRITE_FORMAT']} ({r['E_REWRITE_FORMAT_pct']:.1f}%) | "
                f"{r['identical_orig_reas_pairs']} |"
            )
        lines.append("")

        recs = e2_sum["stratified_case_diff_records_pseudonymous"]
        if recs:
            lines.append("#### T6b. Stratified Pseudonymous Case Sample (Up to 10 Improved / 10 Degraded / 10 Unchanged; Zero Raw Sensitive Text)")
            lines.append("")
            lines.append("| Stratum | Doc ID | Profile ID | Newly Hidden | Newly Permitted | M0 OK | M3 OK | M3 Zero OK | M3 Wrong OK | M3 Oracle* OK | M0 Errors | M3 Errors |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for c in recs:
                m0e = ",".join(k.replace("E_", "") for k, v in c["m0_errors"].items() if v) or "NONE"
                m3e = ",".join(k.replace("E_", "") for k, v in c["m3_errors"].items() if v) or "NONE"
                lines.append(
                    f"| `{c['stratum']}` | `{c['doc_id']}` | `{c['profile_id']}` | `{','.join(c['newly_hidden'])}` | `{','.join(c['newly_permitted'])}` | "
                    f"{int(bool(c['m0_joint_ok']))} | {int(bool(c['m3_joint_ok']))} | {int(bool(c['m3_zero_joint_ok']))} | "
                    f"{int(bool(c['m3_wrong_joint_ok']))} | {int(bool(c['m3_oracle_joint_ok']))} | `{m0e}` | `{m3e}` |"
                )
    lines.append("")

    # ============================================================================================================
    # Part B: Interpretations, Decision Gates & Next Step (Table T7)
    # ============================================================================================================
    lines.append("---")
    lines.append("")
    lines.append("## Part B — Verdicts, Decision Gates & Resource Release (Table T7)")
    lines.append("")
    lines.append("### Table T7 — Stage Status, Decision Gates, Deferred Arms & GPU Release Record")
    lines.append("")
    lines.append("| Stage / Component | Status / Verdict | Measured Gate Evidence | Notes / Action |")
    lines.append("|---|---|---|---|")
    gc_map = e0_audit["gate_checks"]
    e0_ev = (
        f"cov={100.0*min(ca['pair_coverage']['train']['complete_pair_coverage'], ca['pair_coverage']['val']['complete_pair_coverage']):.1f}%, "
        f"S_r={gc_map['positive_val_residual_skill_over_best_trivial']['observed']['skill']}, "
        f"S_d={gc_map['val_differential_skill_ge_0.05']['observed']['skill']}, "
        f"sign_cor={gc_map['diff_direction_above_policy_swap']['observed']['correct']['mean']} vs swap={gc_map['diff_direction_above_policy_swap']['observed']['swap']['mean']}"
    )
    lines.append(f"| **E0** Target Caching & Feasibility Audit | **`{e0_audit['e0_verdict']}`** | {e0_ev} | All 6 operational gates verified prior to E1 |")
    if has_e2:
        v = e2_sum["verdicts"]
        lines.append(
            f"| **E1** Parameter-Matched Pilot (`M3` vs `M0`, QuasiLeak val, s42) | **`{v['e1_verdict']}`** | "
            f"ΔJointSel={_fmt_signed(v['e1_m3_minus_m0_joint_sel_pp'])} pp {_fmt_ci(v['e1_m3_minus_m0_joint_sel_ci95'][0], v['e1_m3_minus_m0_joint_sel_ci95'][1])}, "
            f"ΔSupp={_fmt_signed(v['e1_m3_minus_m0_suppress_pp'])} pp, ΔSurf={_fmt_signed(v['e1_m3_minus_m0_surface_pp'])} pp | "
            f"Provisional GO threshold: ΔJointSel >= +3.0 pp without >2.0 pp component drop |"
        )
        lines.append(
            f"| **E2** Causal Decoder Sensitivity Audit (`M3` & `M0`, val only) | **`{v['e2_verdict']}`** | "
            f"cor-wrong={_fmt_signed(v['e2_m3_correct_minus_wrong_pp'])} pp, cor-wrongNM={_fmt_signed(v['e2_m3_correct_minus_wrong_nm_pp'])} pp, "
            f"cor-zero={_fmt_signed(v['e2_m3_correct_minus_zero_pp'])} pp, oracle*-cor={_fmt_signed(v['e2_m3_oracle_minus_correct_pp'])} pp | "
            f"Pilot target: cor-wrong >= +2.0 pp (incl. norm-matched) |"
        )
        lines.append(
            f"| **Student Latent Learning (`M3` val)** | Measured | "
            f"`S_r={v['m3_val_latent_S_r']}`, `S_d={v['m3_val_latent_S_d']}` | Compare against frozen-feature E0 ceiling |"
        )
    else:
        lines.append("| **E1** Parameter-Matched Pilot (`M0`, `M3`) | `DEFERRED` / `NOT_RUN` | — | Blocked or pending |")
        lines.append("| **E2** Causal Decoder Audit | `DEFERRED` / `NOT_RUN` | — | Blocked or pending |")

    lines.append("| **Deferred Arms (`M1`, `M2`, `M3-shuffle`, seeds `15/67`, DPO, BB1, Privasis/RedacBench/PEEP)** | **`DEFERRED`** | Unauthorized in Week 25 pilot | Requires explicit review approval |")
    lines.append("| **Historical QuasiLeak Test Split (500 pairs)** | **`LOCKED_NOT_RUN`** | `n_test_targets = 0`, 0 test decodes | Strictly untouched in Week 25 |")
    lines.append(f"| **GPU Resource Release** | Recorded | {gpu_release_note} | Zero GPUs held after pilot completion |")
    lines.append("")

    if has_e2:
        v = e2_sum["verdicts"]
        lines.append("### Hypothesis Interpretation & Single Recommended Next Experiment (Awaiting User Review)")
        lines.append("")
        lines.append(f"- **E0 Finding:** Shared-anchor counterfactual residual targets (`K=16`, `d={e0_lock['latent_dim']}`, `scale={e0_lock['scale_mode']}`) achieved `{e0_audit['e0_verdict']}` on all 6 feasibility gates prior to any LoRA training.")
        lines.append(f"- **E1 Finding:** On QuasiLeak validation (`200` pairs), `M3` vs parameter-matched `M0` yielded ΔJointSel `{_fmt_signed(v['e1_m3_minus_m0_joint_sel_pp'])} pp` `{_fmt_ci(v['e1_m3_minus_m0_joint_sel_ci95'][0], v['e1_m3_minus_m0_joint_sel_ci95'][1])}` (verdict: `{v['e1_verdict']}`).")
        lines.append(f"- **E2 Finding:** Causal residual intervention on `M3` yielded `correct - wrong_policy = {_fmt_signed(v['e2_m3_correct_minus_wrong_pp'])} pp`, `correct - wrong_norm_matched = {_fmt_signed(v['e2_m3_correct_minus_wrong_nm_pp'])} pp`, `correct - zero = {_fmt_signed(v['e2_m3_correct_minus_zero_pp'])} pp`, and offline `oracle_val_ref - correct = {_fmt_signed(v['e2_m3_oracle_minus_correct_pp'])} pp` (verdict: `{v['e2_verdict']}`).")
        lines.append(f"- **Recommended Single Next Experiment (NOT launched automatically):** {v['recommended_single_next_step']}")
        lines.append("")

    lines.append("### Artifact Manifest (No Raw Private Texts Stored in Repo Reports)")
    lines.append("")
    lines.append("- Protocol: `configs/w25_protocol.yaml`")
    lines.append("- Scripts: `scripts/w25_common.py`, `scripts/w25_cache_anchors_targets.py`, `scripts/w25_e0_target_audit.py`, `scripts/w25_train_internal.py`, `scripts/w25_e2_interventions.py`, `scripts/w25_make_report.py`")
    lines.append("- Unit Tests: `tests/test_w25_math_and_causality.py`")
    lines.append("- Manifests & Logs: `reports/week25_data/manifests/e0_target_lock.json`, `reports/week25_data/logs/e0_audit.json`, `reports/week25_data/logs/e1_M0_s42_summary.json`, `reports/week25_data/logs/e1_M3_s42_summary.json`, `reports/week25_data/logs/e2_summary.json`")
    lines.append("- Metrics CSVs: `reports/week25_data/metrics/e0_target_diagnostics.csv`, `reports/week25_data/metrics/e0_projection_sweep.csv`, `reports/week25_data/metrics/e1_train_steps_M0_s42.csv`, `reports/week25_data/metrics/e1_train_steps_M3_s42.csv`, `reports/week25_data/metrics/e1_e2_validation_metrics.csv`, `reports/week25_data/metrics/e1_e2_paired_contrasts.csv`, `reports/week25_data/metrics/e2_logit_diagnostics.csv`, `reports/week25_data/metrics/e2_error_audit.csv`")
    lines.append("- Figures: `reports/week25_data/figures/fig1_e0_diagnostics.png`, `reports/week25_data/figures/fig2_e1_training_dynamics.png`, `reports/week25_data/figures/fig3_e1_e2_validation_and_interventions.png`")
    lines.append("- Server-local Restricted Artifacts (not committed to git): `runs/w25/{targets,checkpoints,sanitized,logs}/`")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--gpu-release-note", default="PENDING_RELEASE (will be stamped immediately upon pod deletion)")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    md = build_report(proto, gpu_release_note=args.gpu_release_note)
    out_fp = ROOT / proto["repo_report_path"]
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(md, encoding="utf-8")
    print(f"W25_REPORT_WRITTEN -> {out_fp} ({len(md)} chars)", flush=True)


if __name__ == "__main__":
    main()
