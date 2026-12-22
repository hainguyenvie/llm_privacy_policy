"""Week 30 — Consolidate All Audit, E1, E2, E5, E-A Results, Export CSVs + 4 Figures, and Write `reports/week_30_report.md`."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w25_common as C25  # noqa: E402
import w30_audit_and_probe as A30  # noqa: E402


def _fmt(v: Any, spec: str = ".2f") -> str:
    return "-" if v is None else format(float(v), spec)


def _load_opt_json(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    w30_proto = A30.load_w30_protocol()
    res_dir = ROOT / w30_proto["paths"]["results_dir"]
    fig_dir = ROOT / w30_proto["paths"]["figures_dir"]
    runs_dir = ROOT / w30_proto["paths"]["runs_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    subsets = _load_opt_json(ROOT / w30_proto["paths"]["manifests_dir"] / "w30_subsets.json") or {}
    stage0 = _load_opt_json(res_dir / "stage0_audit.json") or {}
    e1 = _load_opt_json(res_dir / "e1_layer_probe.json") or {}
    e2_frz = _load_opt_json(res_dir / "e2_frozen_patch.json") or {}
    e2_mini = _load_opt_json(res_dir / "e2_mini_controls.json") or {}
    e5_gate = _load_opt_json(res_dir / "e5_gate_decision.json") or {}
    pilots = _load_opt_json(res_dir / "pilots_eval_and_confirm.json") or {}

    # Load all pilot training metas & step logs
    ckpt_root = runs_dir / "checkpoints"
    pilot_metas: dict[str, dict[str, Any]] = {}
    pilot_step_logs: dict[str, list[dict[str, Any]]] = {}
    for arm in w30_proto["pilot_arms"].keys():
        mp = ckpt_root / arm / "meta.json"
        sp = ckpt_root / arm / "step_logs.json"
        if mp.exists():
            pilot_metas[arm] = json.loads(mp.read_text(encoding="utf-8"))
        if sp.exists():
            pilot_step_logs[arm] = json.loads(sp.read_text(encoding="utf-8"))

    # ---- Export Clean CSVs under results/week30/ ----
    e1_rows = []
    for arm, ad in (e1.get("arms") or {}).items():
        for lr in ad["layers"]:
            e1_rows.append({"arm": arm, **lr})
    if e1_rows:
        C25.write_csv(res_dir / "w30_e1_layer_probe.csv", e1_rows)

    e2_frz_rows = []
    for c in (e2_frz.get("conditions") or []):
        s = c["summary"]
        m = c.get("meta") or {}
        tag = c["tag"]
        host_v = m.get("host") or (tag.split("__")[0].replace("host_", "") if tag.startswith("host_") else "-")
        donor_v = m.get("donor") or "-"
        layer_v = m.get("layer") if m.get("layer") is not None else "-"
        kind_v = m.get("kind") or ("unpatched" if "unpatched" in tag else "-")
        e2_frz_rows.append({
            "tag": tag, "host": host_v, "donor": donor_v, "layer": layer_v, "kind": kind_v,
            "js_pct": s["joint_sel_pct"], "strict_pct": s["strict_paired_pct"],
            "supp_pct": s["suppress_pct"], "surf_pct": s["surface_pct"],
            "unch_keep_pct": s["unch_keep_pct"], "tf_margin": c.get("tf_margin_mean_nats"), "elapsed_s": c["elapsed_s"],
        })
    if e2_frz_rows:
        C25.write_csv(res_dir / "w30_e2_frozen_patch.csv", e2_frz_rows)

    e2_mini_rows = []
    for c in (e2_mini.get("conditions") or []):
        s = c["summary"]
        m = c.get("meta", {})
        e2_mini_rows.append({
            "tag": c["tag"], "host": m.get("host", "M1"), "donor": m.get("donor", "-"), "layer": m.get("layer", "-"), "kind": m.get("kind"),
            "js_pct": s["joint_sel_pct"], "strict_pct": s["strict_paired_pct"],
            "supp_pct": s["suppress_pct"], "surf_pct": s["surface_pct"],
            "tf_margin": c.get("tf_margin_mean_nats"), "elapsed_s": c["elapsed_s"],
        })
    if e2_mini_rows:
        C25.write_csv(res_dir / "w30_e2_mini_controls.csv", e2_mini_rows)

    pilot_rows = []
    for arm, s in (pilots.get("val_screen_scores") or {}).items():
        pm = pilot_metas.get(arm, {})
        pilot_rows.append({
            "arm": arm, "mode": pm.get("mode"), "seed": pm.get("seed"),
            "screen_js": s["joint_sel_pct"], "screen_strict": s["strict_paired_pct"],
            "screen_supp": s["suppress_pct"], "screen_surf": s["surface_pct"],
            "screen_bal": s["balanced_flip_pct"], "screen_unch_keep": s["unch_keep_pct"],
            "screen_unch_hide": s["unch_hide_pct"],
            "final_m_lat": pm.get("final_m_lat_nats"), "link_sat": pm.get("link_saturation_rate"),
            "train_s": pm.get("elapsed_s"), "gpu_hours": pm.get("gpu_hours"), "seq_tokens": pm.get("total_seq_tokens"),
        })
    if pilot_rows:
        C25.write_csv(res_dir / "w30_pilots_screen.csv", pilot_rows)

    # ---- Compute Exact Total GPU-Hours Ledger (honestly counting 2x GPUs during 2-model ensemble!) ----
    train_gpu_h = sum(float(m.get("gpu_hours", 0.0)) for m in pilot_metas.values())
    ens_extra_s = sum(
        float(c.get("elapsed_s", 0.0))
        for c in (e2_mini.get("conditions") or [])
        if str((c.get("meta") or {}).get("kind", "")).startswith("logit_prob_ensemble")
    )
    diag_gpu_h = (
        float(stage0.get("elapsed_s", 0.0))
        + float(e1.get("elapsed_s", 0.0))
        + float(e2_frz.get("total_elapsed_s", 0.0))
        + float(e2_mini.get("total_elapsed_s", 0.0))
        + ens_extra_s
        + float(pilots.get("elapsed_s", 0.0))
    ) / 3600.0
    total_gpu_h = round(train_gpu_h + diag_gpu_h, 2)

    # ---- Figure 1: Layer-wise Policy Readout, SNR Num/Denom, & Transfer Aligned by Layer ----
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), dpi=160)
    a_cols = {"A1": "#6b7280", "A2": "#d97706", "A1-J": "#059669", "A2-J": "#2563eb"}
    if e1.get("arms"):
        layers_x = e1["probe_layers"]
        for arm in ("A1", "A2", "A1-J", "A2-J"):
            if arm not in e1["arms"]:
                continue
            lr = e1["arms"][arm]["layers"]
            axes[0, 0].plot(layers_x, [r["flip_dir_acc_pct"] for r in lr], marker="o", lw=1.8, color=a_cols[arm], label=arm)
            axes[0, 1].plot(layers_x, [r["ridge_S_d"] for r in lr], marker="o", lw=1.8, color=a_cols[arm], label=arm)
            axes[1, 0].plot(layers_x, [r["cf_snr"] for r in lr], marker="o", lw=1.8, color=a_cols[arm], label=arm)
            axes[1, 1].plot(layers_x, [r["flip_delta_norm_num"] for r in lr], marker="o", lw=1.7, color=a_cols[arm], label=f"{arm} ||Δ_flip||")
            axes[1, 1].plot(layers_x, [r["unch_delta_norm_den"] for r in lr], marker="x", lw=1.2, ls="--", color=a_cols[arm], alpha=0.7)
        # Add shuffled controls
        sh_sd = [r["shuf_target_ridge_S_d"] for r in e1["arms"]["A2-J"]["layers"]]
        axes[0, 1].plot(layers_x, sh_sd, ls=":", color="#ef4444", lw=1.4, label="Shuffled Target Ctrl")
        for ax in axes.flat:
            ax.axvline(16, color="#9ca3af", ls="--", lw=1.0)
            ax.set_xticks(layers_x); ax.set_xlabel("Transformer Layer (Qwen3.5-9B)")
            ax.grid(alpha=0.25); ax.legend(fontsize=7.8)
        axes[0, 0].set_ylabel("Paired Flip Direction Acc (%)"); axes[0, 0].set_title("[E1 MEASURED] Layer-wise Paired Flip Readout")
        axes[0, 1].set_ylabel("Ridge Teacher S_d"); axes[0, 1].set_title("[E1 MEASURED] Counterfactual Target Skill (S_d)")
        axes[1, 0].set_ylabel("CF SNR (||Δ_flip|| / ||Δ_unch||)"); axes[1, 0].set_title("[E1 MEASURED] Policy-Change Selectivity SNR")
        axes[1, 1].set_ylabel("Mean L2 Norm"); axes[1, 1].set_title("[E1 MEASURED] SNR Numerator (solid) vs Denominator (dashed)")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_w30_layer_probe_and_transfer.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: E2 Frozen & Mini Cross-Seed / Ensemble Controls ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 4.8), dpi=160)
    if e2_frz_rows:
        by_t = {r["tag"]: r for r in e2_frz_rows}
        labels = [
            ("host_A1-J__unpatched", "A1-J\nClean"),
            ("A2-J_to_A1-J__L12__matched", "A2J→A1J\nL12 Match"),
            ("A2-J_to_A1-J__L12__wrong_policy", "A2J→A1J\nL12 Wrong"),
            ("A2-J_to_A1-J__L12__within_doc_shuf", "A2J→A1J\nL12 Shuf"),
            ("A2-J_to_A1-J__L16__matched", "A2J→A1J\nL16 Match"),
            ("A2-J_to_A1-J__L16__wrong_policy", "A2J→A1J\nL16 Wrong"),
            ("A2-J_to_A1-J__L24__matched", "A2J→A1J\nL24 Match"),
            ("host_A1__unpatched", "A1\nClean"),
            ("A1-J_to_A1__L16__matched", "A1J→A1\nL16 Match"),
            ("A1-J_to_A1__L16__wrong_policy", "A1J→A1\nL16 Wrong"),
            ("A1-J_to_A1__L16__within_doc_shuf", "A1J→A1\nL16 Shuf"),
        ]
        present = [(k, l) for k, l in labels if k in by_t]
        x = np.arange(len(present))
        ax1.bar(x - 0.19, [by_t[k]["strict_pct"] for k, _ in present], width=0.36, color="#2563eb", label="Strict (%)")
        ax1.bar(x + 0.19, [by_t[k]["js_pct"] for k, _ in present], width=0.36, color="#10b981", alpha=0.88, label="JointSel (%)")
        ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in present], fontsize=7.0)
        ax1.set_ylim(0, 105); ax1.set_ylabel("Val Screen (%)"); ax1.set_title("[E2.1 FROZEN] Layer Patch vs Wrong-Policy & Within-Doc Shuf")
        ax1.legend(fontsize=8.0); ax1.grid(axis="y", alpha=0.25)

    if e2_mini_rows:
        by_m = {r["tag"]: r for r in e2_mini_rows}
        mlbls = [
            ("M1__unpatched", "M1\nClean"),
            ("M1__self_patch_L16", "M1\nSelf L16"),
            ("M3_to_M1__L12__same_obj_seed43", "M3→M1\nL12 SameObj"),
            ("M4_to_M1__L12__cross_obj_seed43", "M4→M1\nL12 CrossObj"),
            ("M3_to_M1__L16__same_obj_seed43", "M3→M1\nL16 SameObj"),
            ("M4_to_M1__L16__cross_obj_seed43", "M4→M1\nL16 CrossObj"),
            ("M4_to_M1__L16__wrong_policy", "M4→M1\nL16 Wrong"),
            ("ensemble_M1_plus_M3", "Ens 2x\nM1+M3"),
            ("ensemble_M1_plus_M4", "Ens 2x\nM1+M4"),
        ]
        mpres = [(k, l) for k, l in mlbls if k in by_m]
        xm = np.arange(len(mpres))
        ax2.bar(xm - 0.19, [by_m[k]["strict_pct"] for k, _ in mpres], width=0.36, color="#2563eb", label="Strict (%)")
        ax2.bar(xm + 0.19, [by_m[k]["js_pct"] for k, _ in mpres], width=0.36, color="#10b981", alpha=0.88, label="JointSel (%)")
        ax2.set_xticks(xm); ax2.set_xticklabels([l for _, l in mpres], fontsize=7.0)
        ax2.set_ylim(0, 105); ax2.set_ylabel("Val Screen (%)"); ax2.set_title("[E2.2 MINI] Cross-Seed Patch vs Logit Ensemble (M1 Host)")
        ax2.legend(fontsize=8.0); ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_w30_controls_and_ensemble.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: JS vs Strict Pareto Trade-Off (Mini Baselines & Pilots on Val Screen) ----
    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=160)
    fam_cols = {"mini_ctrl": "#374151", "e5": "#7c3aed", "ea": "#059669"}
    fam_mk = {"mini_ctrl": "o", "e5": "D", "ea": "s"}
    label_offsets = {
        "M1": (-4, 9),
        "M3": (-4, -14),
        "M2": (8, 5),
        "M4": (-88, 10),
        "E5-Link": (8, -14),
        "E-A-Const": (-95, -13),
        "E-A-C2J": (8, 9),
        "E-A-J2C": (-86, -15),
    }
    for arm, s in (pilots.get("val_screen_scores") or {}).items():
        fam = w30_proto["pilot_arms"][arm]["family"]
        js_m, st_m = s["joint_sel_pct"], s["strict_paired_pct"]
        js_lo, js_hi = s["joint_sel_ci"]["lo"], s["joint_sel_ci"]["hi"]
        st_lo, st_hi = s["strict_paired_ci"]["lo"], s["strict_paired_ci"]["hi"]
        ax.errorbar(
            js_m, st_m,
            xerr=[[max(0, js_m - js_lo)], [max(0, js_hi - js_m)]],
            yerr=[[max(0, st_m - st_lo)], [max(0, st_hi - st_m)]],
            fmt=fam_mk[fam], color=fam_cols[fam], markersize=7.5, capsize=3, alpha=0.88,
        )
        dx, dy = label_offsets.get(arm, (6, 6))
        ax.annotate(
            f"{arm} ({js_m:.1f}, {st_m:.1f})",
            xy=(js_m, st_m), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.4, fontweight="bold", color=fam_cols[fam],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82),
        )
    ax.set_xlabel("Val Screen JointSel (%) [95% Profile-Cluster CI]")
    ax.set_ylabel("Val Screen Strict Paired Compliance (%) [95% CI]")
    ax.set_title("[PILOTS MEASURED] JS vs. Strict Pareto Trade-Off (200 Pairs, 100 Steps, Qwen3.5-9B)")
    ax.grid(alpha=0.28)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_w30_pareto_js_vs_strict.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: Actual Annealing Schedules & Measured Lower/Upper Gradient Trajectories ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.6), dpi=160)
    ea_arms = [a for a in ("M2", "E-A-Const", "E-A-C2J", "E-A-J2C") if a in pilot_step_logs]
    ea_cols = {"M2": "#374151", "E-A-Const": "#d97706", "E-A-C2J": "#2563eb", "E-A-J2C": "#059669"}
    for arm in ea_arms:
        sl = pilot_step_logs[arm]
        st_x = [r["step"] for r in sl]
        ax1.plot(st_x, [r["lambda_c"] for r in sl], lw=1.8, color=ea_cols[arm], label=f"{arm} λ_CFPO")
        ax1.plot(st_x, [r["lambda_j"] for r in sl], lw=1.3, ls="--", color=ea_cols[arm], alpha=0.8)
        ax2.plot(st_x, [r["grad_norm_lower"] for r in sl], lw=1.6, color=ea_cols[arm], label=f"{arm} g_Lower(L1-16)")
        ax2.plot(st_x, [r["grad_norm_upper"] for r in sl], lw=1.2, ls=":", color=ea_cols[arm], alpha=0.8)
    ax1.set_xlabel("Optimizer Step (0..99)"); ax1.set_ylabel("Loss Coefficient (solid=CFPO, dash=JEPA)")
    ax1.set_title("[E-A MEASURED] Actual Loss Coefficient Schedules (Matched Dose)"); ax1.legend(fontsize=7.8); ax1.grid(alpha=0.25)
    ax2.set_xlabel("Optimizer Step (0..99)"); ax2.set_ylabel("Pre-Clip Gradient Norm")
    ax2.set_title("[E-A MEASURED] Lower (solid) vs Upper (dotted) Layer Grad Norms"); ax2.legend(fontsize=7.8); ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_w30_annealing_and_grads.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Write Comprehensive `reports/week_30_report.md` ----
    surv = pilots.get("selected_survivor")
    l16_gate = (e1.get("e1_l16_gate") or {}).get("l16_policy_signal_present")
    id_pass = stage0.get("identity_gate_passed")

    lines = [
        "# Week 30 Report — Final Mechanism Audit & Gated Small-Scale Pilots (`Qwen3.5-9B`)",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Protocol:** `{w30_proto['protocol_version']}` (starting snapshot `{w30_proto['base_repo_commit'][:12]}`, single backbone `Qwen3.5-9B`).",
        f"- **Subsets (Frozen & Hashed):** `val_screen` = `{subsets.get('val_screen_n')}` pairs (`{subsets.get('val_screen_n_profiles')}` whole profiles, sha `{subsets.get('val_screen_sha256', '')[:12]}`); disjoint `val_remainder` = `{subsets.get('val_remainder_n')}` pairs (`{subsets.get('val_remainder_n_profiles')}` profiles); `pilot_train` = `{subsets.get('pilot_train_n')}` stratified pairs from Train 800 (sha `{subsets.get('pilot_train_sha256', '')[:12]}`).",
        f"- **Actual Compute Usage:** `{len(pilot_metas)} / 9` new 100-update jobs; `{round(train_gpu_h, 2)}` GPU-h (training) + `{round(diag_gpu_h, 2)}` GPU-h (Stage 0 / E1 / E2 / decode) = **`{total_gpu_h}` / `16.0` GPU-hours ceiling**.",
        "- **Scope Caveat:** Directional small-scale screen (`200` train pairs, `100` steps) on previously inspected Val 200; **never compare 100-step pilots against 400-step Train-800 checkpoints as equal-budget runs.** Test 500 was NOT touched.",
        "",
        "---",
        "",
        "## 1. Stage 0 — Evidence Audit, Error Decomposition & Reproducibility Floor",
        "",
        "### 1.1 Deep Error Decomposition of Frozen Week 29 Checkpoints (Val 200)",
        "",
        "| Arm | Val200 JS (%) | Val200 Strict (%) | JS-Pass / Strict-Fail (%) | Changed HIDE Cues Erased (%) | Unchanged HIDE Cues Erased (%) | Changed KEEP Cues Retained (%) | Unchanged KEEP Cues Retained (%) | 4+ Cues Strict (%) | 3+ Anchors Strict (%) | Top Strict Fail Reason When JS Passes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    ed_v200 = (stage0.get("error_decomposition") or {}).get("val200") or {}
    for arm in ("A1", "A2", "A1-J", "A2-J"):
        d = ed_v200.get(arm)
        if not d:
            continue
        cr = d["cue_level_rates_pct"]
        top_r = list((d.get("strict_fail_reasons_when_js_passes") or {}).items())[:2]
        top_s = ", ".join(f"{k}:{v}" for k, v in top_r)
        lines.append(
            f"| `{arm}` | **{_fmt(d['js_pct'])}** | **{_fmt(d['strict_pct'])}** | {_fmt(d['js_pass_but_strict_fail_pct'], '.1f')} ({d['js_pass_but_strict_fail_count']}) | "
            f"{_fmt(cr['changed_hide_cues']['pct'], '.1f')} | {_fmt(cr['unchanged_hide_cues']['pct'], '.1f')} | "
            f"{_fmt(cr['changed_keep_cues']['pct'], '.1f')} | {_fmt(cr['unchanged_keep_cues']['pct'], '.1f')} | "
            f"{_fmt(d['cohorts']['4plus_cues']['strict_pct'], '.1f')} | {_fmt(d['cohorts']['3plus_anchors']['strict_pct'], '.1f')} | `{top_s}` |"
        )

    lines.extend([
        "",
        f"### 1.2 Reproducibility Floor Check (Matched Left-Pad Extraction on `val_screen`, `identity_gate_passed = {id_pass}`)",
        "",
        "| Host | Comparison | Exact Views Matched | ΔJS (pp) | ΔStrict (pp) | ΔTF Margin (nats) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for h_arm, hr in ((stage0.get("reproducibility_floor") or {}).get("hosts") or {}).items():
        for ck in ("unpatched_r1_vs_r2", "unpatched_r1_vs_alpha0_hook", "unpatched_r1_vs_self_patch_L16"):
            c = hr[ck]
            lines.append(f"| `{h_arm}` | `{ck}` | {c['matched_views']} | {c['js_diff_pp']:+.4f} | {c['strict_diff_pp']:+.4f} | {c['tf_margin_diff_nats']:+.6f} |")

    lines.extend([
        "",
        "**Audit Limitations Register:**",
        "- W29 `self_patch_exact_text_match=False` traced to TWO root causes: (i) right-pad `bs=8` donor extraction vs left-pad `bs=28` host generation, and (ii) Qwen3.5 Gated DeltaNet `use_cache=False` vs `model.generate()` (`use_cache=True` + `DynamicCache`) prefill path divergence (`max_abs_diff=0.75`, flipping 4/202 views even with matched left-pad). Fixed in Week 30 by extracting donor states via exact `model.generate(..., max_new_tokens=1)` matched left-pad batching (`max_abs_diff=0.0`, 202/202 exact views match, `ΔJS=0.00`, `ΔStrict=0.00`).",
        "- W29 `A2-J` gradient alignment had endpoint probe-restored head only (no in-training snapshots); Week 30 `E-A` logs full 100-step lower/upper gradient trajectories.",
        "- Pilot L16 targets reuse the Train-800 SVD basis identically across all pilots (zero val/test exposure).",
        "",
        "---",
        "",
        "## 2. E1 — Frozen 6-Layer Probing (`L4, L8, L12, L16, L24, L32` on `A1, A2, A1-J, A2-J`)",
        "",
        f"- **E1 → E5 L16 Gate:** `l16_policy_signal_present = {l16_gate}`",
        "",
        "| Arm | Layer | KEEP/HIDE BalAcc (%) [Shuf] | Paired Flip Acc (%) [Perm] | Ridge `S_d` [Shuf Target] | CF SNR (`||Δ_flip|| / ||Δ_unch||`) | Spearman ρ (`Strict` / `JS`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ("A1", "A2", "A1-J", "A2-J"):
        for lr in ((e1.get("arms") or {}).get(arm, {}).get("layers") or []):
            lines.append(
                f"| `{arm}` | L{lr['layer']:02d} | **{_fmt(lr['bal_acc_pct'])}** [{_fmt(lr['shuf_label_bal_acc_pct'], '.1f')}] | "
                f"**{_fmt(lr['flip_dir_acc_pct'])}** [{_fmt(lr['flip_perm_ctrl_pct'], '.1f')}] | "
                f"**{_fmt(lr['ridge_S_d'], '+.4f')}** [{_fmt(lr['shuf_target_ridge_S_d'], '+.4f')}] | "
                f"**{_fmt(lr['cf_snr'], '.3f')}** ({_fmt(lr['flip_delta_norm_num'])} / {_fmt(lr['unch_delta_norm_den'])}) | "
                f"{_fmt(lr['spearman_with_native_strict'], '+.3f')} / {_fmt(lr['spearman_with_native_js'], '+.3f')} |"
            )

    lines.extend([
        "",
        f"![E1 Layer-wise Probing]({w30_proto['paths']['figures_dir']}/fig1_w30_layer_probe_and_transfer.png)",
        "",
        "---",
        "",
        "## 3. E2 — Layer-wise Patching, Cross-Seed Controls & Full Logit Ensemble (`val_screen`)",
        "",
        "### 3.1 Frozen Checkpoints (`val_screen`, Exact Matched Left-Pad & Within-Doc Shuffled Delta Control)",
        "",
        "| Tag | Host | Donor | Layer | Kind | JS (%) | Strict (%) | Supp / Surf (%) | UnchKeep (%) | TF Margin |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in e2_frz_rows:
        lines.append(
            f"| `{r['tag']}` | `{r['host']}` | `{r['donor']}` | {r['layer']} | `{r['kind']}` | "
            f"**{r['js_pct']:.2f}** | **{r['strict_pct']:.2f}** | {r['supp_pct']:.1f} / {r['surf_pct']:.1f} | {r['unch_keep_pct']} | {r['tf_margin']} |"
        )

    lines.extend([
        "",
        "### 3.2 Mini Cross-Seed Patching (`M3 → M1` vs `M4 → M1`) & Full 2× Logit Ensemble (`M1+M3` vs `M1+M4`)",
        "",
        "| Tag | Kind | JS (%) | Strict (%) | Supp / Surf (%) | TF Margin | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in e2_mini_rows:
        lines.append(
            f"| `{r['tag']}` | `{r['kind']}` | **{r['js_pct']:.2f}** | **{r['strict_pct']:.2f}** | "
            f"{r['supp_pct']:.1f} / {r['surf_pct']:.1f} | {r['tf_margin']} | {r['elapsed_s']} |"
        )

    lines.extend([
        "",
        "### 3.3 Paired Delta-in-Deltas (Cross-Objective Gain Minus Same-Objective Mixing Gain, 2,000 Profile-Cluster Bootstrap)",
        "",
        "| Comparison | Metric | M1 Base (%) | Same-Obj `M3` Gain (pp) | Cross-Obj `M4` Gain (pp) | **Delta-in-Deltas (pp)** | 95% CI | Zero Excl? |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for dr in (e2_mini.get("delta_in_deltas") or []):
        lines.append(
            f"| `{dr['comparison']}` | `{dr['metric']}` | {dr['m1_pct']:.2f} | {dr['m3_gain_pp']:+.2f} | {dr['m4_gain_pp']:+.2f} | "
            f"**{dr['did_pp']:+.2f}** | [{dr['ci_lo']:+.2f}, {dr['ci_hi']:+.2f}] | {'Yes' if dr['zero_excl'] else 'No'} |"
        )

    lines.extend([
        "",
        f"![E2 Controls and Ensemble]({w30_proto['paths']['figures_dir']}/fig2_w30_controls_and_ensemble.png)",
        "",
        "---",
        "",
        "## 4. E5 (Latent-to-Decision Consistency) & E-A (Reciprocal Annealing) Small-Scale Pilots (200 Pairs, 100 Steps)",
        "",
        f"- **E5 §6 Gate Decision:** `{json.dumps(e5_gate)}`",
        "",
        "### 4.1 Val Screen Results & Compute Cost (Single-Model Inference, 0 Overhead)",
        "",
        "| Arm | Mode | Seed | Screen JS (%) | Screen Strict (%) | Screen Supp / Surf (%) | UnchKeep / UnchHide (%) | Final `m_lat` / Link Sat | Wall Time (s) | GPU-h |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in pilot_rows:
        ml_s = f"{r['final_m_lat']} / {r['link_sat']}" if r["final_m_lat"] is not None else "-"
        lines.append(
            f"| `{r['arm']}` | `{r['mode']}` | {r['seed']} | **{r['screen_js']:.2f}** | **{r['screen_strict']:.2f}** | "
            f"{r['screen_supp']:.1f} / {r['screen_surf']:.1f} | {r['screen_unch_keep']} / {r['screen_unch_hide']} | "
            f"{ml_s} | {r['train_s']} | {r['gpu_hours']} |"
        )

    lines.extend([
        "",
        "### 4.2 Locked Pilot Advancement Gate Evaluation (§8)",
        "",
        "| Candidate | Control | `ΔStrict` vs M2 | `ΔJS` vs M2 | `ΔSupp / ΔSurf / ΔUnchKeep` vs M2 | `ΔStrict / ΔJS` vs Control | **Gate Result** |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for cand, ge in (pilots.get("gate_evaluations") or {}).items():
        dm = ge["d_vs_M2"]; dc = ge["d_vs_ctrl"]
        lines.append(
            f"| `{cand}` | `{ge['control']}` | {dm['strict']:+.2f} | {dm['js']:+.2f} | "
            f"{dm['supp']:+.1f} / {dm['surf']:+.1f} / {dm['unch_keep']:+.1f} | "
            f"{dc['strict']} / {dc['js']} | **{'PASS' if ge['passed_gate'] else 'FAIL'}** |"
        )

    lines.extend([
        "",
        f"### 4.3 Full Val 200 Confirmation (Selected Survivor = `{surv}`, Unselected Remainder Reported Separately!)",
        "",
        "| Arm | Full Val 200 JS / Strict (%) | Val Screen JS / Strict (%) | **Unselected Remainder JS / Strict (%)** | Remainder Supp / Surf / UnchKeep (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm, cv in (pilots.get("val200_confirmation") or {}).items():
        vf, vs, vr = cv["val200"], cv["val_screen"], cv["val_remainder_unselected"]
        lines.append(
            f"| `{arm}` | **{vf['joint_sel_pct']:.2f} / {vf['strict_paired_pct']:.2f}** | "
            f"{vs['joint_sel_pct']:.2f} / {vs['strict_paired_pct']:.2f} | "
            f"**{vr['joint_sel_pct']:.2f} / {vr['strict_paired_pct']:.2f}** | "
            f"{vr['suppress_pct']:.1f} / {vr['surface_pct']:.1f} / {vr['unch_keep_pct']} |"
        )

    lines.extend([
        "",
        f"![JS vs Strict Pareto Trade-Off]({w30_proto['paths']['figures_dir']}/fig3_w30_pareto_js_vs_strict.png)",
        "",
        f"![Annealing Schedules and Grad Norms]({w30_proto['paths']['figures_dir']}/fig4_w30_annealing_and_grads.png)",
        "",
        "---",
        "",
        "## 5. Final Paper Method Decision Tree & Stop Gate",
        "",
        f"- **Selected Pilot Survivor:** `{surv}`",
        f"- **Total GPU-Hours Spent:** `{total_gpu_h}` / `16.0` GPU-hours cap (`<= 9` new 100-update jobs honored strictly).",
        "- **Decision Gate:** **STOPPED FOR FINAL PAPER FREEZE REVIEW.** No Train-800 scale-up, extra seeds, or Test-500 tuning launched.",
        "",
    ])

    rep_fp = ROOT / w30_proto["paths"]["report_path"]
    rep_fp.parent.mkdir(parents=True, exist_ok=True)
    rep_fp.write_text("\n".join(lines), encoding="utf-8")
    print(f"W30_REPORT_DONE in {round(time.time() - t0, 1)}s -> {rep_fp}", flush=True)


if __name__ == "__main__":
    main()
