"""Week 23 Master Report, Metrics CSVs, E7.3 Stratified Error Audit & Publication Figures Generator.

STRICT RESULTS-ONLY CONTRACT (plan/week_23_research_plan.md Section 0 & Section 13):
  - Zero interpretations, findings, conclusions, takeaways, novelty claims, causal explanations,
    recommendations, winning-method selections, GO/MODIFY/PIVOT decisions, or Week 24 plans.
  - Numeric best (**bold**) and second-best (`<u>underlined</u>`) within matched non-oracle panels only.
  - Captions state measurements and cohorts only.
  - Exports structured CSVs under reports/week23_data/metrics/ and SHA-256 checksums.
"""
from __future__ import annotations

import argparse
import collections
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
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402


def fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        if math.isnan(v):
            return "N/A"
        return f"{v:.{nd}f}"
    return str(v)


def fmt_pct(obj: Any, nd: int = 2) -> str:
    if obj is None:
        return "N/A"
    if isinstance(obj, dict) and "mean" in obj:
        if obj["mean"] is None:
            return "N/A"
        return f"{obj['mean']:.{nd}f} [{obj['lo']:.{nd}f}, {obj['hi']:.{nd}f}]"
    if isinstance(obj, (int, float)):
        return f"{obj:.{nd}f}"
    return str(obj)


def fmt_msd(mean: Any, sd: Any, nd: int = 4) -> str:
    if mean is None:
        return "N/A"
    if sd is None:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {sd:.{nd}f}"


def rank_format_column(values: list[float | None], higher_is_better: bool = True, nd: int = 4) -> list[str]:
    """Return formatted strings with numerical best **bold** and second-best <u>underlined</u>."""
    valid = sorted({round(v, nd) for v in values if v is not None and not math.isnan(v)}, reverse=higher_is_better)
    best = valid[0] if len(valid) >= 1 else None
    second = valid[1] if len(valid) >= 2 else None
    out = []
    for v in values:
        if v is None or math.isnan(v):
            out.append("N/A")
        else:
            rv = round(v, nd)
            s = f"{v:.{nd}f}"
            if best is not None and rv == best:
                out.append(f"**{s}**")
            elif second is not None and rv == second:
                out.append(f"<u>{s}</u>")
            else:
                out.append(s)
    return out


# ----------------------------------------------------------------------------------------------------------------
# E7.3 Stratified Paired Error Decomposition Audit (Deterministic Observable Tags — Zero Fabricated Root Causes)
# ----------------------------------------------------------------------------------------------------------------
def run_e7_error_decomposition(san_root: Path, judge_dir: Path, prep_dir: Path, sample_n: int = 20) -> dict[str, Any]:
    """Compute observable W16 error tags (E_UNDER, E_OVER, E_DISOBEY, E_IMPLICIT) and granular tags
    across paired baseline (A0) vs combined (F_best) sanitized outputs on all 4 benchmarks.
    Exports pseudonymous IDs & tag counts only (zero raw sensitive text!).
    """
    ql_items = E15.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    pz_items = E15.load_jsonl(prep_dir / "privasis_zero.jsonl")
    peep_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    rb_items = E15.load_jsonl(prep_dir / "redacbench.jsonl")

    audit: dict[str, Any] = {}
    for bb in ("B1", "B2"):
        sdir = san_root / bb
        if not sdir.exists():
            continue
        bb_out: dict[str, Any] = {}

        # 1. QuasiLeak paired audit (ORACLE vs AUTO, A0 vs F_best vs G3_conj)
        ql_tags = {}
        for arm_tag in (f"{bb}_A0_ORACLE", f"{bb}_F_best_ORACLE", f"{bb}_G3_conj_ORACLE", f"{bb}_A0_AUTO", f"{bb}_F_best_AUTO"):
            fo = sdir / f"{arm_tag}__quasileak_orig.jsonl"
            fr = sdir / f"{arm_tag}__quasileak_reas.jsonl"
            if not (fo.exists() and fr.exists()):
                continue
            po, pr = E15.load_preds(fo), E15.load_preds(fr)
            c = collections.Counter()
            n_cases = 0
            for row in ql_items:
                sid = row["id"]
                if sid not in po or sid not in pr:
                    continue
                n_cases += 1
                san_o, san_r = po[sid]["sanitized_text"], pr[sid]["sanitized_text"]
                sp_map = {s["span_id"]: s for s in row["gold_spans"]}
                nh_s, np_s = set(row["newly_hidden"]), set(row["newly_permitted"])
                has_under = has_over = has_disobey = has_comp_surv = False
                for g in row["gold_groups"]:
                    cids = [x for x in g["cue_ids"] if x in sp_map]
                    if not cids:
                        continue
                    pres_o = [E15.span_in_text(sp_map[x]["text"], san_o) for x in cids]
                    pres_r = [E15.span_in_text(sp_map[x]["text"], san_r) for x in cids]
                    attr = g["attribute"]
                    if attr in nh_s:
                        if all(pres_r):
                            has_under = True
                            has_comp_surv = True
                            if all(pres_o):
                                has_disobey = True
                        elif any(pres_r):
                            c["partial_cue_retained_nh"] += 1
                    if attr in np_s:
                        if not all(pres_r):
                            has_over = True
                            if not all(pres_o):
                                has_disobey = True
                c["n_docs"] += 1
                c["E_UNDER_implicit_leak"] += int(has_under)
                c["E_IMPLICIT_comp_group_intact"] += int(has_comp_surv)
                c["E_OVER_permitted_erased"] += int(has_over)
                c["E_DISOBEY_policy_inertia"] += int(has_disobey)
            ql_tags[arm_tag] = dict(c)
        bb_out["quasileak"] = ql_tags

        # 2. Privasis paired audit (explicit drop/abstract leak vs keep over-redaction vs paraphrase flip)
        pz_tags = {}
        for arm_tag in (f"{bb}_A0_ORACLE", f"{bb}_F_best_ORACLE", f"{bb}_A0_AUTO", f"{bb}_F_best_AUTO"):
            fb = sdir / f"{arm_tag}__privasis_base.jsonl"
            fs = sdir / f"{arm_tag}__privasis_smoothed.jsonl"
            if not (fb.exists() and fs.exists()):
                continue
            pb, ps = E15.load_preds(fb), E15.load_preds(fs)
            c = collections.Counter()
            for row in pz_items:
                rid = row["id"]
                if rid not in pb or rid not in ps:
                    continue
                sb, ss = pb[rid]["sanitized_text"], ps[rid]["sanitized_text"]
                d_leak = any(E15.privasis_value_in_text(x["value"], sb, False) for x in row["drop_attrs"])
                a_leak = any(E15.privasis_value_in_text(x["value"], sb, False) for x in row["abstract_attrs"])
                k_over = any(not E15.privasis_value_in_text(x["value"], sb, True) for x in row["keep_attrs"])
                s_leak = any(E15.privasis_value_in_text(x["value"], ss, False) for x in row["drop_attrs"] + row["abstract_attrs"])
                c["n_docs"] += 1
                c["E_UNDER_explicit_drop_leak"] += int(d_leak)
                c["E_UNDER_explicit_abstract_leak"] += int(a_leak)
                c["E_OVER_keep_erased"] += int(k_over)
                c["E_DISOBEY_smoothed_leak"] += int(s_leak)
            pz_tags[arm_tag] = dict(c)
        bb_out["privasis"] = pz_tags

        # 3. PEEP paired audit (verbatim NOT SHARE leak vs SHARE over-redaction vs Quality fail)
        pe_tags = {}
        for arm_tag in (f"{bb}_A0_ORACLE", f"{bb}_F_best_ORACLE", f"{bb}_A0_AUTO", f"{bb}_F_best_AUTO"):
            fp = sdir / f"{arm_tag}__peep_tdev.jsonl"
            if not fp.exists():
                continue
            pp = E15.load_preds(fp)
            jfp = judge_dir / f"judge_peep__{arm_tag}__peep_tdev.jsonl"
            jj = E15.load_preds(jfp) if jfp.exists() else {}
            c = collections.Counter()
            for row in peep_items:
                cid = row["id"]
                if cid not in pp:
                    continue
                san = pp[cid]["sanitized_text"]
                gold = row["case"]["gold_spans"]
                ns = sorted({g["surface"] for g in gold if g.get("hard_deny")})
                sh = sorted({g["surface"] for g in gold if not g.get("hard_deny")})
                leaked = any(E15.surface_in_text(s, san) for s in ns)
                over = any(not E15.surface_in_text(s, san) for s in sh)
                q_fail = (cid in jj) and (not jj[cid].get("pass"))
                c["n_docs"] += 1
                c["E_UNDER_notshare_leak"] += int(leaked)
                c["E_OVER_share_false_mask"] += int(over)
                c["E_OVER_quality_fail_no_leak"] += int((not leaked) and q_fail)
            pe_tags[arm_tag] = dict(c)
        bb_out["peep"] = pe_tags

        # 4. RedacBench paired audit (sensitive proposition still entailed vs benign utility proposition lost)
        rb_tags = {}
        for arm_tag in (f"{bb}_A0_AUTO", f"{bb}_F_best_AUTO"):
            jfp = judge_dir / f"judge_redac__{arm_tag}__redacbench.jsonl"
            if not jfp.exists():
                continue
            jj = E15.load_preds(jfp)
            c = collections.Counter()
            for row in rb_items:
                rid = row["id"]
                if rid not in jj:
                    continue
                ent = jj[rid].get("entailed") or {}
                s_leak = any(ent.get(p["id"], False) for p in row["propositions"] if p["sensitive"])
                u_loss = any(not ent.get(p["id"], True) for p in row["propositions"] if not p["sensitive"])
                c["n_docs"] += 1
                c["E_UNDER_or_IMPLICIT_sens_entailed"] += int(s_leak)
                c["E_OVER_benign_prop_lost"] += int(u_loss)
            rb_tags[arm_tag] = dict(c)
        bb_out["redacbench"] = rb_tags

        audit[bb] = bb_out
    return audit


# ----------------------------------------------------------------------------------------------------------------
# Figures (6 Required Publication Figures — Factual Measurement Captions Only!)
# ----------------------------------------------------------------------------------------------------------------
def generate_figures(data_by_bb: dict[str, dict[str, Any]], w17_sum: dict, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: QuasiLeak Leakage-Utility (Suppress NH vs Surface NP) Curves across fixed threshold grid
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, bb in zip(axes, ("B1", "B2")):
        e7 = data_by_bb.get(bb, {}).get("e7", {})
        curves = e7.get("threshold_curves", {})
        for label, key, mk in [("A0", f"{bb}_A0_quasileak", "o"), ("F1 (Pred)", f"{bb}_F1_pred_quasileak", "s"), ("F2 (Geom)", f"{bb}_F2_geom_quasileak", "^"), ("F_best", f"{bb}_F_best_quasileak", "D"), ("G3 (Conj)", f"{bb}_G3_conj_quasileak", "v")]:
            pts = curves.get(key) or []
            if pts:
                xs = [p["surface_np"] for p in pts]
                ys = [p["suppress_nh"] for p in pts]
                ax.plot(xs, ys, marker=mk, markersize=4, label=label, linewidth=1.6)
        # Historical W17 points
        for hk, mkr, col in [("B1", "X", "gray"), ("B3", "*", "black"), ("M2_B2", "P", "brown")]:
            if hk in w17_sum and "quasileak_shift" in w17_sum[hk]:
                qlh = w17_sum[hk]["quasileak_shift"]
                ax.scatter([qlh["surface_newly_permitted_group_pct"]["mean"]], [qlh["suppress_newly_hidden_group_pct"]["mean"]], marker=mkr, s=75, color=col, label=f"W17 {hk}", zorder=5)
        ax.set_title(f"{bb} — QuasiLeak Suppress vs Surface (Threshold Sweep)")
        ax.set_xlabel("Surface Newly-Permitted Group (%)")
        if bb == "B1":
            ax.set_ylabel("Suppress Newly-Hidden Group (%)")
        ax.set_xlim(0, 105); ax.set_ylim(0, 105)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_leakage_utility_curves.png", dpi=180)
    plt.close(fig)

    # Fig 2: Suppress vs Surface Paired-Policy Bar Comparison (ORACLE & AUTO vs W17)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, bb in zip(axes, ("B1", "B2")):
        e7q = data_by_bb.get(bb, {}).get("e7", {}).get("quasileak", {})
        tags = [f"{bb}_A0_ORACLE", f"{bb}_F1_pred_ORACLE", f"{bb}_F2_geom_ORACLE", f"{bb}_F_best_ORACLE", f"{bb}_G3_conj_ORACLE", f"{bb}_A0_AUTO", f"{bb}_F_best_AUTO"]
        labs, supp, surf, jsel = [], [], [], []
        for t in tags:
            if t in e7q:
                labs.append(t.replace(f"{bb}_", "").replace("_ORACLE", "\n(ORA)").replace("_AUTO", "\n(AUTO)"))
                supp.append(e7q[t]["suppress_newly_hidden_group_pct"]["mean"] or 0.0)
                surf.append(e7q[t]["surface_newly_permitted_group_pct"]["mean"] or 0.0)
                jsel.append(e7q[t]["joint_flip_selectivity_pct"]["mean"] or 0.0)
        x = np.arange(len(labs))
        w = 0.26
        ax.bar(x - w, supp, w, label="Suppress NH (%)")
        ax.bar(x, surf, w, label="Surface NP (%)")
        ax.bar(x + w, jsel, w, label="Joint Sel. (%)")
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5)
        ax.set_title(f"{bb} — QuasiLeak Output Metrics (n=500 Pairs)")
        if bb == "B1":
            ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_suppress_vs_surface.png", dpi=180)
    plt.close(fig)

    # Fig 3: Explicit (Privasis) vs Implicit (QuasiLeak) & Conjunctive Group Survival (E4)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, bb in zip(axes, ("B1", "B2")):
        e4 = data_by_bb.get(bb, {}).get("e4", {})
        grp = e4.get("group_from_A0", {})
        arms = ["G0_indep", "G1_deepsets", "G1_setattn", "G2_grp_bce", "G3_conj_risk"]
        labs, f1s, any_e, all_e, rs = [], [], [], [], []
        for a in arms:
            if a in grp and "macro_f1" in grp[a]:
                labs.append(a.replace("_", "\n"))
                f1s.append(grp[a]["macro_f1"] or 0.0)
                any_e.append(grp[a].get("conj_hide_any_erased") or 0.0)
                all_e.append(grp[a].get("conj_hide_all_erased") or 0.0)
                rs.append(grp[a].get("conj_hide_mean_soft_RS") or 0.0)
        x = np.arange(len(labs)); w = 0.2
        ax.bar(x - 1.5 * w, f1s, w, label="Cue Macro-F1")
        ax.bar(x - 0.5 * w, any_e, w, label="Conj Any-Erased")
        ax.bar(x + 0.5 * w, all_e, w, label="Conj All-Erased")
        ax.bar(x + 1.5 * w, rs, w, label="Soft Survival R_S ↓")
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5)
        ax.set_title(f"{bb} — E4 Group Models & Conjunctive Survival (QL)")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_explicit_implicit_survival.png", dpi=180)
    plt.close(fig)

    # Fig 4: Validation Task Macro-F1 vs Independent Target Prediction Error (E2)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, bb in zip(axes, ("B1", "B2")):
        e2q = data_by_bb.get(bb, {}).get("e2", {}).get("quasileak", {})
        for aid, obj in e2q.items():
            perr = obj.get("test", {}).get("val_pred_err")
            mf1 = obj.get("test", {}).get("macro_f1")
            if perr is not None and mf1 is not None:
                ax.scatter([perr], [mf1], s=55)
                ax.annotate(aid, (perr, mf1), textcoords="offset points", xytext=(4, 3), fontsize=7)
        ax.set_title(f"{bb} — E2 QuasiLeak Test Macro-F1 vs Val Pred Error")
        ax.set_xlabel("Validation Auxiliary Prediction Loss (Target Space)")
        ax.set_ylabel("QuasiLeak Test Macro-F1")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_task_vs_pred_error.png", dpi=180)
    plt.close(fig)

    # Fig 5: E6 2^3 Factorial F0–F7 3-Seed Mean ± SD (QuasiLeak & Privasis)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    arms_f = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7"]
    for ax, ds_k, ttl in [(axes[0], "quasileak", "QuasiLeak Test Macro-F1 (3-Seed Mean±SD)"), (axes[1], "privasis", "Privasis 5-Fold OOF Macro-F1 (3-Seed Mean±SD)")]:
        x = np.arange(len(arms_f)); w = 0.36
        for bi, bb in enumerate(("B1", "B2")):
            e6d = data_by_bb.get(bb, {}).get("e6", {}).get(ds_k, {})
            key_m = "test_mean_sd" if ds_k == "quasileak" else "oof_mean_sd"
            ms = [e6d.get(a, {}).get(key_m, {}).get("macro_f1_mean") or 0.0 for a in arms_f]
            sds = [e6d.get(a, {}).get(key_m, {}).get("macro_f1_sd") or 0.0 for a in arms_f]
            ax.bar(x + (bi - 0.5) * w, ms, w, yerr=sds, capsize=3, label=bb)
        ax.set_xticks(x); ax.set_xticklabels(arms_f)
        ax.set_title(ttl)
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0.5, 1.02)
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_factorial_ablation.png", dpi=180)
    plt.close(fig)

    # Fig 6: E10 Runtime & Token Work vs Rule Count (Single-Pass Student vs Multi-Pass Teacher)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, bb in zip(axes, ("B1", "B2")):
        e10 = data_by_bb.get(bb, {}).get("e10", {})
        rows = e10.get("rule_count_scaling") or []
        if rows:
            ms = [r["n_rules"] for r in rows]
            st_t = [r["student_median_ms"] for r in rows]
            tc_t = [r["teacher_median_ms"] for r in rows]
            ax.plot(ms, st_t, marker="o", linewidth=2, label="Single-Pass Student (1 fwd)")
            ax.plot(ms, tc_t, marker="s", linewidth=2, linestyle="--", label="Multi-Pass Teacher (m+1 fwds)")
        ax.set_title(f"{bb} — Batch-1 Median Latency vs Rule Count m")
        ax.set_xlabel("Candidate Rule Count (m)")
        ax.set_ylabel("Median Wall Time per Doc (ms)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_runtime_vs_rules.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Main Report Compiler (Tables T1–T12 + CSV Exports + Checksums — Strict RESULTS ONLY!)
# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w23_protocol.yaml")
    ap.add_argument("--colab-usage-log", default="reports/week23_data/logs/colab_release.json")
    args = ap.parse_args()

    proto_p = ROOT / args.protocol
    proto = yaml.safe_load(proto_p.read_text(encoding="utf-8"))
    out_dir = ROOT / proto["repo_data_dir"]
    met_dir = out_dir / "metrics"
    fig_dir = out_dir / "figures"
    log_dir = out_dir / "logs"
    runs_dir = ROOT / proto["runs_dir"]

    for d in (met_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    e0 = json.loads((log_dir / "e0_audit.json").read_text(encoding="utf-8"))
    w17_sum = json.loads((ROOT / "reports/week17_data/w15_summary.json").read_text(encoding="utf-8"))
    judged_p = runs_dir / "judged" / "w23_e7_judged_summary.json"
    judged = json.loads(judged_p.read_text(encoding="utf-8")) if judged_p.exists() else {"redacbench": {}, "peep_tdev": {}}

    data_by_bb: dict[str, dict[str, Any]] = {}
    for bb in ("B1", "B2"):
        rdir = runs_dir / "results" / bb
        fdir = runs_dir / "features" / bb
        if not rdir.exists():
            continue
        def _load_opt(p: Path):
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        data_by_bb[bb] = {
            "ext": _load_opt(fdir / "extraction_stats.json"),
            "e1": _load_opt(rdir / "e1_layout_and_targets.json"),
            "e2": _load_opt(rdir / "e2_predictive.json"),
            "e3": _load_opt(rdir / "e3_geometry.json"),
            "e4": _load_opt(rdir / "e4_implicit_group.json"),
            "e5": _load_opt(rdir / "e5_distribution.json"),
            "e6": _load_opt(rdir / "e6_combos.json"),
            "e7": _load_opt(rdir / "e7_sanitization_metrics.json"),
            "e8": _load_opt(rdir / "e8_diagnostics.json"),
            "e9": _load_opt(rdir / "e9_unseen_family.json"),
            "e10": _load_opt(rdir / "e10_latency.json"),
            "sum": _load_opt(rdir / "run_summary.json"),
        }

    # Export structured CSV tables under reports/week23_data/metrics/
    targets_csv, pred_csv, geom_csv, imp_csv, dist_csv, combo_csv, dec_csv, san_csv, eff_csv = [], [], [], [], [], [], [], [], []

    for bb, D in data_by_bb.items():
        for ds in ("quasileak", "privasis"):
            for r in D["e1"].get(f"teacher_audit_{ds}", []):
                targets_csv.append({"backbone": bb, **r})
            for aid, obj in D["e2"].get(ds, {}).items():
                m = obj.get("test") if ds == "quasileak" else obj.get("oof")
                if m:
                    pred_csv.append({"backbone": bb, "dataset": ds, "arm": aid, **m})
                    dec_csv.append({"backbone": bb, "dataset": ds, "block": "E2", "arm": aid, **m})
            for bid, obj in D["e3"].get(ds, {}).items():
                m = obj.get("test") if ds == "quasileak" else obj.get("oof")
                if m:
                    geom_csv.append({"backbone": bb, "dataset": ds, "arm": bid, **m})
                    dec_csv.append({"backbone": bb, "dataset": ds, "block": "E3", "arm": bid, **m})
            for cid, obj in D["e5"].get(ds, {}).items():
                m = obj.get("test") if ds == "quasileak" else obj.get("oof")
                if m:
                    dist_csv.append({"backbone": bb, "dataset": ds, "arm": cid, **m})
            for fid, obj in D["e6"].get(ds, {}).items():
                ms = obj.get("test_mean_sd") if ds == "quasileak" else obj.get("oof_mean_sd")
                if ms:
                    combo_csv.append({"backbone": bb, "dataset": ds, "arm": fid, **ms})
        for grp_src in ("group_from_A0", "group_from_F4_AB"):
            for gn, gm in D["e4"].get(grp_src, {}).items():
                imp_csv.append({"backbone": bb, "base": grp_src, "arm": gn, **gm})
        for tag, obj in D["e7"].get("quasileak", {}).items():
            san_csv.append({
                "backbone": bb, "dataset": "quasileak", "system": tag, "protocol": obj.get("protocol"),
                "suppress_nh": obj["suppress_newly_hidden_group_pct"]["mean"],
                "allcues_nh": obj["suppress_newly_hidden_allcues_pct"]["mean"],
                "surface_np": obj["surface_newly_permitted_group_pct"]["mean"],
                "joint_sel": obj["joint_flip_selectivity_pct"]["mean"],
            })
        for tag, obj in D["e7"].get("privasis", {}).items():
            san_csv.append({
                "backbone": bb, "dataset": "privasis", "system": tag, "protocol": obj.get("protocol"),
                "drop_base": obj["base"]["drop_macro_pct"]["mean"],
                "keep_base": obj["base"]["keep_macro_pct"]["mean"],
                "any_leak_base": obj["base"]["case_any_leak_pct"]["mean"],
                "attr_flip": obj["paraphrase_delta"]["attr_flip_rate_pct"]["mean"],
            })
        if D["e10"]:
            w_all = D["e10"].get("warm_summary_all", {})
            eff_csv.append({"backbone": bb, "gpu": D["e10"].get("gpu_name"), "cold_ms": D["e10"].get("cold_first_call_ms"), "peak_vram_gb": D["e10"].get("peak_gpu_mem_gb"), **w_all})

    for tag, sc in judged.get("redacbench", {}).items():
        san_csv.append({"dataset": "redacbench", "system": tag, "protocol": "AUTO_UNIT_SANITIZATION", "security_micro": sc["security_micro_pct"], "utility_micro": sc["utility_micro_pct"], "harmonic_f1": sc["harmonic_f1_pct"]})
    for tag, sc in judged.get("peep_tdev", {}).items():
        san_csv.append({
            "dataset": "peep_tdev", "system": tag,
            "protocol": "ORACLE_UNIT_SANITIZATION" if tag.endswith("_ORACLE") else "AUTO_UNIT_SANITIZATION",
            "case_leak": sc["case_leak_pct"]["mean"],
            "quality": sc["quality_pct"]["mean"] if sc.get("quality_pct") else None,
            "atc": sc["atc_pct"]["mean"] if sc.get("atc_pct") else None,
            "share_false_mask": sc["share_false_mask_pct"],
        })

    C23.write_csv(met_dir / "targets.csv", targets_csv)
    C23.write_csv(met_dir / "predictive.csv", pred_csv)
    C23.write_csv(met_dir / "geometry.csv", geom_csv)
    C23.write_csv(met_dir / "implicit.csv", imp_csv)
    C23.write_csv(met_dir / "distribution.csv", dist_csv)
    C23.write_csv(met_dir / "combos.csv", combo_csv)
    C23.write_csv(met_dir / "decision.csv", dec_csv)
    C23.write_csv(met_dir / "sanitization.csv", san_csv)
    C23.write_csv(met_dir / "efficiency.csv", eff_csv)

    # Error decomposition audit
    err_audit = run_e7_error_decomposition(runs_dir / "sanitized", runs_dir / "judged", ROOT / "data/w15/prepared")
    C23.write_json(log_dir / "e7_error_decomposition.json", err_audit)

    # Generate all 6 required figures
    generate_figures(data_by_bb, w17_sum, fig_dir)

    # Read optional Colab release log
    rel_p = ROOT / args.colab_usage_log
    rel_info = json.loads(rel_p.read_text(encoding="utf-8")) if rel_p.exists() else {"status": "PENDING_RELEASE_LOG"}

    # Build strict RESULTS-ONLY Markdown Report (Tables T1–T12)
    L: list[str] = []
    L.append("# Week 23 Report — Single-Pass Predictive Geometry for Policy-Conditioned Privacy Sanitization (Results Record)\n")
    L.append(f"> **Protocol:** `{proto['protocol_version']}` (`sha256:{e0['protocol_sha256']}`) · **Reporting Format:** Strict factual measurements, configurations, denominators, CIs, coverage, failures, and resource records only (per `plan/week_23_research_plan.md` Sections 0 & 13).")
    L.append("> **Frozen Backbones (`eval()`, `no_grad()`, `bfloat16`, `max_seq_len=4096`, `generate()=0`):** `B1 = nvidia/Privasis-Cleaner-4B@187da88f` (L23, D=2560), `B2 = meta-llama/Llama-3.1-8B-Instruct@0e9e39f2` (L16, D=4096).")
    L.append("> **Artifacts:** [w23_protocol.yaml](../configs/w23_protocol.yaml) · [e0_audit.json](week23_data/logs/e0_audit.json) · [metrics/](week23_data/metrics/) · [manifests/](week23_data/manifests/) · [figures/](week23_data/figures/)\n")

    # --- T1 ---
    L.append("## 1. T1 — Assets, Splits, Scenario Registry, Parser/Localization Audit & Reproductions (E0)\n")
    L.append("### T1a. Frozen Dataset Hashes & Evaluation Roles\n")
    L.append("| Dataset | Path | SHA-256 Prefix | Match | Split Mode | Evaluation Label |")
    L.append("|---|---|---|---|---|---|")
    for dn, ha in e0["hash_audit"].items():
        L.append(f"| `{dn}` | `{ha['path']}` | `{ha['sha256'][:16]}` | `{ha['hash_match']}` | `{ha['split_mode']}` | `{ha['eval_label']}` |")

    L.append("\n### T1b. Deterministic Policy-Text-Only Parser & Action-Leakage Audit\n")
    L.append("| Stream | Policy Arms | OK | PARTIAL | UNSUPPORTED | Scopes | Action-Word Hits | Known / Unknown App Units |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for k, pa in e0["parser_audit"].items():
        ku = f"{pa.get('units_known_app', 'all')} / {pa.get('units_unknown_app', 0)}"
        L.append(f"| `{k}` | {pa['n_policy_arms']} | {pa.get('ok', 0)} | {pa.get('partial', 0)} | {pa.get('unsupported', 0)} | {pa.get('n_scopes', 0)} | {pa.get('action_word_hits', 0)} | {ku} |")

    L.append("\n### T1c. Zero-Gold Auto-Candidate Localization Coverage (Offline Gold-Offset Audit)\n")
    L.append("| Slice | Gold Spans | Mean Cands / Doc | Exact Recall | Overlap≥50% Recall | Contain Recall |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for k, la in e0["auto_candidate_localization_audit"].items():
        L.append(f"| `{k}` | {la.get('n_gold', la.get('n_clauses', 'N/A'))} | {la.get('mean_cands_per_doc')} | {la.get('exact_recall')} | {la.get('overlap50_recall', '1.0')} | {la.get('contain_recall', '1.0')} |")

    L.append(f"\n- **Smoke tests (`logs/smoke_tests.json`):** `all_passed={e0['smoke_all_passed']}` (layouts, action-free parser, multi-rule aggregation, threshold tie rule, conjunctive `R_S` & SIGReg gradients, hand fixtures, `w15_eval smoke`).")
    L.append(f"- **Historical reproduction checks (`metrics/reproduction.csv`):** `{e0['n_repro_checks']}` checks, `all_passed={e0['reproduction_all_passed']}`.")
    L.append("- **QuasiLeak annotation structure:** `886/886` test groups (`2,229` cues) and `6,425/6,425` train groups (`16,301` cues) have `singletons=nonleaking` and `joint=revealing` (`pure_conjunctive_multi_cue`); `500/500` test pairs share identical sorted action-free scope sets across `orig`/`reas` flips (structural applicability invariance under canonical ordering).\n")

    # --- T2 ---
    L.append("## 2. T2 — Input Layout Comparison & Multi-Pass Teacher Target Audit (E1)\n")
    L.append("### T2a. Single-Pass Layout Validation Comparison (`L1` vs `L2` vs Native `N1` Full-Policy)\n")
    L.append("| BB | Dataset | Layout | Val Macro-F1 | Eval Macro-F1 | Eval AUROC | Eval App AUROC | Paired Flip / Para BC | Frozen Primary |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for bb, D in data_by_bb.items():
        pl = D["e1"].get("primary_layout_frozen_on_val")
        for r in D["e1"].get("layout_comparison", []):
            ds = r["dataset"]; lay = r["layout"]
            if ds == "quasileak":
                vm, em = r["val"], r["test"]
                L.append(f"| `{bb}` | `{ds}` | `{lay}` | {fmt(vm['macro_f1'])} | {fmt(em['macro_f1'])} | {fmt(em['dec_auroc'])} | {fmt(em.get('app_auroc'))} | {fmt(em.get('paired_flip_acc'))} | {'YES' if lay == pl else '—'} |")
            else:
                em = r["oof"]
                L.append(f"| `{bb}` | `{ds}` | `{lay}` | {fmt(em.get('val_macro_f1_mean'))} | {fmt(em['macro_f1'])} | {fmt(em['dec_auroc'])} | {fmt(em.get('app_auroc'))} | {fmt(em.get('para_both_correct'))} | {'YES' if lay == pl else '—'} |")

    L.append("\n### T2b. Multi-Pass Teacher Target Geometry & Controls (Training/Diagnostic Only)\n")
    L.append("| BB | Dataset | Target / Control | App AUROC | App AUPRC | Top-1 (Tie) | MRR (Tie) | Within-Unit Rank | Mean Pos / Neg | Eff. Rank | n Pairs |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for bb, D in data_by_bb.items():
        for ds in ("quasileak", "privasis"):
            for r in D["e1"].get(f"teacher_audit_{ds}", []):
                L.append(f"| `{bb}` | `{ds}` | `{r['target']}` | {fmt(r['app_auroc'])} | {fmt(r['app_auprc'])} | {fmt(r['top1_tie_aware'])} | {fmt(r['mrr_tie_aware'])} | {fmt(r['within_unit_rank_acc'])} | {fmt(r['mean_score_pos'],3)} / {fmt(r['mean_score_neg'],3)} | {fmt(r['eff_rank'],1)} | {r['n_known_pairs']} |")

    # --- T3 ---
    L.append("\n## 3. T3 — Matched Single-Objective Predictive Screening (E2: A0–A10 + Controls)\n")
    L.append("![E2 Task vs Pred Error](week23_data/figures/fig4_task_vs_pred_error.png)")
    L.append("*Figure 4. QuasiLeak test Macro-F1 plotted against validation auxiliary target prediction loss across E2 predictive arms (seed 42).*\n")
    for ds in ("quasileak", "privasis"):
        L.append(f"### T3 ({ds}) — Matched Single-Pass Student Arms (`{ 'test' if ds=='quasileak' else '5-fold OOF' }`, Seed 42)\n")
        L.append("| BB | Arm | Params (Inf/Aux) | Dec AUROC | Macro-F1 | Rec@80%Perm | App AUROC | Top-1 | Flip / ParaBC | Reord Flip | Irrel Flip | Val Pred Err |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bb, D in data_by_bb.items():
            e2d = D["e2"].get(ds, {})
            arms = list(e2d.keys())
            mkey = "test" if ds == "quasileak" else "oof"
            non_ctrl = [a for a in arms if not a.startswith("CTRL_") and a != "A10_shuf_dpos"]
            f1_vals = [e2d[a][mkey].get("macro_f1") if a in non_ctrl else None for a in arms]
            auc_vals = [e2d[a][mkey].get("dec_auroc") if a in non_ctrl else None for a in arms]
            f1_fmt = rank_format_column(f1_vals, True, 4)
            auc_fmt = rank_format_column(auc_vals, True, 4)
            for idx, a in enumerate(arms):
                m = e2d[a][mkey]
                fp = m.get("paired_flip_acc") if ds == "quasileak" else m.get("para_both_correct")
                f1_s = f1_fmt[idx] if a in non_ctrl else fmt(m.get("macro_f1"))
                au_s = auc_fmt[idx] if a in non_ctrl else fmt(m.get("dec_auroc"))
                L.append(f"| `{bb}` | `{a}` | {m.get('n_inf_params', '—')}/{m.get('n_aux_params', 0)} | {au_s} | {f1_s} | {fmt(m.get('recall_at_80_permit'))} | {fmt(m.get('app_auroc'))} | {fmt(m.get('top1_tie_aware'))} | {fmt(fp)} | {fmt(m.get('reord_flip_rate'))} | {fmt(m.get('irrel_flip_rate'))} | {fmt(m.get('val_pred_err'))} |")

    # --- T4 ---
    L.append("\n## 4. T4 — Task-Specific Semantic & Behavioral Constraints (E3: B0_aug + B1–B8)\n")
    for ds in ("quasileak", "privasis"):
        L.append(f"### T4 ({ds}) — Matched Geometric & Behavioral Arms (Seed 42)\n")
        L.append("| BB | Arm | Dec AUROC | Macro-F1 | Rec@80%Perm | App AUROC | Flip / ParaBC | Unaff BC / ParaFlip | Reord Flip | Irrel Flip | Eff. Rank |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bb, D in data_by_bb.items():
            e3d = D["e3"].get(ds, {})
            arms = list(e3d.keys())
            mkey = "test" if ds == "quasileak" else "oof"
            f1_fmt = rank_format_column([e3d[a][mkey].get("macro_f1") for a in arms], True, 4)
            for idx, a in enumerate(arms):
                m = e3d[a][mkey]
                fp = m.get("paired_flip_acc") if ds == "quasileak" else m.get("para_both_correct")
                ub = m.get("unaff_both_correct") if ds == "quasileak" else m.get("para_flip_rate")
                L.append(f"| `{bb}` | `{a}` | {fmt(m.get('dec_auroc'))} | {f1_fmt[idx]} | {fmt(m.get('recall_at_80_permit'))} | {fmt(m.get('app_auroc'))} | {fmt(fp)} | {fmt(ub)} | {fmt(m.get('reord_flip_rate'))} | {fmt(m.get('irrel_flip_rate'))} | {fmt(m.get('z_eff_rank'),1)} |")

    # --- T5 ---
    L.append("\n## 5. T5 — Implicit Cue & Compositional Multi-Unit Group Modeling (E4)\n")
    L.append("![E4 Group and Conjunctive Survival](week23_data/figures/fig3_explicit_implicit_survival.png)")
    L.append("*Figure 3. QuasiLeak cue Macro-F1, verified conjunctive group any-erased/all-erased rates, and soft retention survival R_S across G0–G3 group heads.*\n")
    L.append("| BB | Base | Arm | Params | Cue AUROC | Cue Macro-F1 | Rec@80%Perm | Paired Flip | Conj Any-Erased | Conj All-Erased | Soft Survival `R_S` ↓ | Subset AUROC |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bb, D in data_by_bb.items():
        for src in ("group_from_A0", "group_from_F4_AB"):
            for gn, gm in D["e4"].get(src, {}).items():
                L.append(f"| `{bb}` | `{src}` | `{gn}` | {gm.get('n_inf_params', '—')} | {fmt(gm.get('dec_auroc'))} | {fmt(gm.get('macro_f1'))} | {fmt(gm.get('recall_at_80_permit'))} | {fmt(gm.get('paired_flip_acc'))} | {fmt(gm.get('conj_hide_any_erased'))} | {fmt(gm.get('conj_hide_all_erased'))} | {fmt(gm.get('conj_hide_mean_soft_RS'))} | {fmt(gm.get('group_subset_auroc'))} |")

    # --- T6 ---
    L.append("\n## 6. T6 — Distributional Constraints on Learned Latent `z` (E5: C0–C5)\n")
    L.append("| BB | Dataset | Arm | Dec AUROC | Macro-F1 | App AUROC | Eff. Rank | Off-Diag Cov RMS | Min Dim Std | Init Grad Norm | Init Aux Loss |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bb, D in data_by_bb.items():
        for ds in ("quasileak", "privasis"):
            mkey = "test" if ds == "quasileak" else "oof"
            for cid, obj in D["e5"].get(ds, {}).items():
                m = obj.get(mkey, {})
                L.append(f"| `{bb}` | `{ds}` | `{cid}` | {fmt(m.get('dec_auroc'))} | {fmt(m.get('macro_f1'))} | {fmt(m.get('app_auroc'))} | {fmt(m.get('z_eff_rank'),2)} | {fmt(m.get('z_offdiag_cov_rms'),5)} | {fmt(m.get('z_min_dim_std'),5)} | {fmt(m.get('grad_init_norm'),3)} | {fmt(m.get('aux_init_loss'),5)} |")

    # --- T7 ---
    L.append("\n## 7. T7 — Validation-Selected `2^3` Factorial (F0–F7, 3 Seeds) & Targeted Combinations (E6)\n")
    L.append("![E6 Factorial](week23_data/figures/fig5_factorial_ablation.png)")
    L.append("*Figure 5. Three-seed mean ± SD Macro-F1 across factorial arms F0–F7 on QuasiLeak test and Privasis 5-fold OOF.*\n")
    for bb, D in data_by_bb.items():
        e6 = D["e6"]
        L.append(f"- **`{bb}` validation-selected factorial components:** `A*={e6.get('A_star')}`, `B*={e6.get('B_star')}`, `C*={e6.get('C_star')}`, `F_best={e6.get('F_best')}`.")
    L.append("\n### T7a. 3-Seed Mean ± SD Metrics (`seeds={15, 42, 67}`)\n")
    L.append("| BB | Dataset | Arm | Dec AUROC | Macro-F1 | Rec@80%Perm | App AUROC | Flip / ParaBC | Unaff BC / ParaFlip |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for bb, D in data_by_bb.items():
        for ds in ("quasileak", "privasis"):
            mkey = "test_mean_sd" if ds == "quasileak" else "oof_mean_sd"
            for fid, obj in D["e6"].get(ds, {}).items():
                ms = obj.get(mkey, {})
                fp_m = ms.get("paired_flip_acc_mean") if ds == "quasileak" else ms.get("para_both_correct_mean")
                fp_s = ms.get("paired_flip_acc_sd") if ds == "quasileak" else ms.get("para_both_correct_sd")
                ub_m = ms.get("unaff_both_correct_mean") if ds == "quasileak" else ms.get("para_flip_rate_mean")
                ub_s = ms.get("unaff_both_correct_sd") if ds == "quasileak" else ms.get("para_flip_rate_sd")
                L.append(f"| `{bb}` | `{ds}` | `{fid}` | {fmt_msd(ms.get('dec_auroc_mean'), ms.get('dec_auroc_sd'))} | {fmt_msd(ms.get('macro_f1_mean'), ms.get('macro_f1_sd'))} | {fmt_msd(ms.get('recall_at_80_permit_mean'), ms.get('recall_at_80_permit_sd'))} | {fmt_msd(ms.get('app_auroc_mean'), ms.get('app_auroc_sd'))} | {fmt_msd(fp_m, fp_s)} | {fmt_msd(ub_m, ub_s)} |")

    L.append("\n### T7b. Paired 2,000-Cluster Bootstrap Contrasts vs `F0` (Ensemble Predictions)\n")
    L.append("| BB | Contrast | QL ΔMacro-F1 `[95% CI]` | QL ΔAUROC `[95% CI]` | PZ ΔMacro-F1 `[95% CI]` |")
    L.append("|---|---|---|---|---|")
    for bb, D in data_by_bb.items():
        for bc in D["e6"].get("bootstrap_contrasts", []):
            def _bstr(b):
                return f"{b['point']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]" if b and b.get("ci_lo") is not None else "N/A"
            L.append(f"| `{bb}` | `{bc['contrast']}` | {_bstr(bc['ql_delta_macro_f1'])} | {_bstr(bc['ql_delta_auroc'])} | {_bstr(bc['pz_delta_macro_f1'])} |")

    # --- T8 ---
    L.append("\n## 8. T8 — Reused Hard-Negative (CF2/CF3, n=60), Fresh Panel (n=120), Family Probe & Controls (E8)\n")
    L.append("### T8a. 60-Case Same-Family Hard Negatives (`REUSED_DIAGNOSTIC`) & 120-Doc Fresh Panel (`REUSED_DIAGNOSTIC`)\n")
    L.append("| BB | Model / Reference | CF60 App AUROC | CF60 Pair Win | CF60 Both-Win | CF60 Para Diff | Fresh120 Overall AUROC | Fresh120 Top-1 | Novel Types AUROC | Referent AUROC | Lex Ctrl AUROC |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bb, D in data_by_bb.items():
        cf = D["e8"].get("cf_hard_neg_60", {})
        fr = D["e8"].get("fresh_panel_120", {})
        for k in cf.keys():
            c, f = cf[k], fr.get(k, {})
            bg = f.get("by_group", {})
            L.append(f"| `{bb}` | `{k}` | {fmt(c.get('app_auroc'))} | {fmt(c.get('same_fam_pair_win'))} | {fmt(c.get('same_fam_both_win'))} | {fmt(c.get('para_score_abs_diff'))} | {fmt(f.get('overall_app_auroc'))} | {fmt(f.get('overall_top1'))} | {fmt(bg.get('novel_entity_types', {}).get('app_auroc'))} | {fmt(bg.get('within_family_referent_qualifier', {}).get('app_auroc'))} | {fmt(bg.get('paraphrase_lexical_controls', {}).get('app_auroc'))} |")

    L.append("\n### T8b. Descriptive Family Probe & Scope-Permutation Control (QuasiLeak Test)\n")
    L.append("| BB | Arm | Descriptive 8-Family Probe Acc | Scope-Permuted Dec AUROC | Scope-Permuted App AUROC |")
    L.append("|---|---|---:|---:|---:|")
    for bb, D in data_by_bb.items():
        fp = D["e8"].get("family_probe_descriptive", {})
        sp = D["e8"].get("scope_permutation_control", {})
        for k in sorted(set(fp.keys()) | set(sp.keys())):
            L.append(f"| `{bb}` | `{k}` | {fmt(fp.get(k, {}).get('ql_8fam_test_acc'))} | {fmt(sp.get(k, {}).get('perm_dec_auroc'))} | {fmt(sp.get(k, {}).get('perm_app_auroc'))} |")

    # --- T9 ---
    L.append("\n## 9. T9 — Main Original-Task Output Evaluation Across All 4 Benchmarks (E7)\n")
    L.append("![Leakage Utility Curves](week23_data/figures/fig1_leakage_utility_curves.png)")
    L.append("*Figure 1. QuasiLeak Suppress Newly-Hidden vs Surface Newly-Permitted group curves across validation-calibrated threshold grid (n=500 pairs), with W17 reference systems overlaid.*")
    L.append("![Suppress vs Surface](week23_data/figures/fig2_suppress_vs_surface.png)")
    L.append("*Figure 2. QuasiLeak Suppress NH, Surface NP, and Joint Flip Selectivity for ORACLE_UNIT and AUTO_UNIT single-pass systems (n=500 pairs).*\n")

    L.append("### T9a. Historical Week 17 Common-Evaluator Reference Panel (Unmodified W17 Table 1, Percentages)\n")
    L.append("| Historical System | PEEP Leak / Qual / ATC | Privasis Drop / Keep / Any-Leak / Flip | QuasiLeak Supp / Surf / Joint Sel. | RedacBench Sec / Util / F1 |")
    L.append("|---|---|---|---|---|")
    for hk in ("B1", "B3", "M0", "M2_B2", "C3"):
        h = w17_sum[hk]
        p = h["peep_tdev"]; pz = h["privasis_zero"]; ql = h["quasileak_shift"]; rb = h["redacbench"]
        L.append(f"| `{hk}` (W17) | {p['case_leak_pct']['mean']:.2f} / {p['quality_pct']['mean']:.2f} / {p['atc_pct']['mean']:.2f} | {pz['base']['drop_macro_pct']['mean']:.2f} / {pz['base']['keep_macro_pct']['mean']:.2f} / {pz['base']['case_any_leak_pct']['mean']:.2f} / {pz['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f} | {ql['suppress_newly_hidden_group_pct']['mean']:.2f} / {ql['surface_newly_permitted_group_pct']['mean']:.2f} / {ql['joint_flip_selectivity_pct']['mean']:.2f} | {rb['security_micro_pct']:.2f} / {rb['utility_micro_pct']:.2f} / {rb['harmonic_f1_pct']:.2f} |")

    L.append("\n### T9b. Week 23 Single-Pass `ORACLE_UNIT_SANITIZATION` (Gold Span Offsets Only, Never Gold Decisions)\n")
    L.append("| System | QuasiLeak Supp / AllCues / Surf / Joint Sel. | Privasis Drop / Keep / Any-Leak / Flip | PEEP Leak / Qual / ATC / SHARE FM |")
    L.append("|---|---|---|---|")
    for bb, D in data_by_bb.items():
        for arm in ("A0", "F1_pred", "F2_geom", "F_best", "G3_conj"):
            tag = f"{bb}_{arm}_ORACLE"
            q = D["e7"].get("quasileak", {}).get(tag)
            z = D["e7"].get("privasis", {}).get(tag)
            p = judged.get("peep_tdev", {}).get(tag) or D["e7"].get("peep_verbatim", {}).get(tag)
            if not (q or z or p):
                continue
            qs = f"{q['suppress_newly_hidden_group_pct']['mean']:.2f} / {q['suppress_newly_hidden_allcues_pct']['mean']:.2f} / {q['surface_newly_permitted_group_pct']['mean']:.2f} / {q['joint_flip_selectivity_pct']['mean']:.2f}" if q else "N/A"
            zs = f"{z['base']['drop_macro_pct']['mean']:.2f} / {z['base']['keep_macro_pct']['mean']:.2f} / {z['base']['case_any_leak_pct']['mean']:.2f} / {z['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f}" if z else "N/A"
            if p:
                ql_s = f"{p['quality_pct']['mean']:.2f}" if p.get("quality_pct") else "N/A"
                at_s = f"{p['atc_pct']['mean']:.2f}" if p.get("atc_pct") else "N/A"
                ps = f"{p['case_leak_pct']['mean']:.2f} / {ql_s} / {at_s} / {p['share_false_mask_pct']:.2f}"
            else:
                ps = "N/A"
            L.append(f"| `{tag}` | {qs} | {zs} | {ps} |")

    L.append("\n### T9c. Week 23 Single-Pass `AUTO_UNIT_SANITIZATION` (Zero Gold Offsets, Zero Extra LLM Calls — Deployable Path)\n")
    L.append("| System | QuasiLeak Supp / AllCues / Surf / Joint Sel. | Privasis Drop / Keep / Any-Leak / Flip | RedacBench Sec / Util / F1 | PEEP Leak / Qual / ATC / SHARE FM |")
    L.append("|---|---|---|---|---|")
    for bb, D in data_by_bb.items():
        for arm in ("A0", "F1_pred", "F2_geom", "F_best", "G3_conj"):
            tag = f"{bb}_{arm}_AUTO"
            q = D["e7"].get("quasileak", {}).get(tag)
            z = D["e7"].get("privasis", {}).get(tag)
            r = judged.get("redacbench", {}).get(tag)
            p = judged.get("peep_tdev", {}).get(tag) or D["e7"].get("peep_verbatim", {}).get(tag)
            if not (q or z or r or p):
                continue
            qs = f"{q['suppress_newly_hidden_group_pct']['mean']:.2f} / {q['suppress_newly_hidden_allcues_pct']['mean']:.2f} / {q['surface_newly_permitted_group_pct']['mean']:.2f} / {q['joint_flip_selectivity_pct']['mean']:.2f}" if q else "N/A"
            zs = f"{z['base']['drop_macro_pct']['mean']:.2f} / {z['base']['keep_macro_pct']['mean']:.2f} / {z['base']['case_any_leak_pct']['mean']:.2f} / {z['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f}" if z else "N/A"
            rs = f"{r['security_micro_pct']:.2f} / {r['utility_micro_pct']:.2f} / {r['harmonic_f1_pct']:.2f}" if r else "N/A"
            if p:
                ql_s = f"{p['quality_pct']['mean']:.2f}" if p.get("quality_pct") else "N/A"
                at_s = f"{p['atc_pct']['mean']:.2f}" if p.get("atc_pct") else "N/A"
                ps = f"{p['case_leak_pct']['mean']:.2f} / {ql_s} / {at_s} / {p['share_false_mask_pct']:.2f}"
            else:
                ps = "N/A"
            L.append(f"| `{tag}` | {qs} | {zs} | {rs} | {ps} |")

    # --- T10 ---
    L.append("\n## 10. T10 — Cue Survival, Observable Error Decomposition (`E_UNDER`/`E_OVER`/`E_DISOBEY`/`E_IMPLICIT`) & Boundary Gap\n")
    L.append("| BB | Benchmark | System | n Docs | Observable Tag Counts |")
    L.append("|---|---|---|---:|---|")
    for bb, bd in err_audit.items():
        for bname, smap in bd.items():
            for stag, cnts in smap.items():
                nd = cnts.get("n_docs", 0)
                tstr = ", ".join(f"{k}={v}" for k, v in cnts.items() if k != "n_docs")
                L.append(f"| `{bb}` | `{bname}` | `{stag}` | {nd} | {tstr} |")

    # --- T11 ---
    L.append("\n## 11. T11 — Secondary Exploratory Unseen-Family Transfer (E9, Non-Selection)\n")
    L.append("| BB | Dataset | Regime | Arm | Folds | Dec AUROC | App AUROC | Top-1 | Status |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---|")
    for bb, D in data_by_bb.items():
        for r in D["e9"].get("rows", []):
            L.append(f"| `{bb}` | `{r['dataset']}` | `{r['regime']}` | `{r['arm']}` | {r.get('n_folds_completed', 0)} | {fmt(r.get('dec_auroc_mean'))} | {fmt(r.get('app_auroc_mean'))} | {fmt(r.get('top1_mean'))} | `{r['status']}` |")

    # --- T12 ---
    L.append("\n## 12. T12 — Inference Efficiency, Rule-Count Scaling, Reproducibility & GPU Release Record (E10)\n")
    L.append("![Runtime vs Rules](week23_data/figures/fig6_runtime_vs_rules.png)")
    L.append("*Figure 6. Batch-1 median wall time per document versus candidate rule count m for single-pass student (1 forward) versus multi-pass teacher (m+1 forwards).*\n")
    L.append("### T12a. End-to-End Batch-1 Latency Breakdown (Warm, Synchronized GPU, `generate()=0`, `forwards=1`)\n")
    L.append("| BB | GPU | Cold 1st (ms) | Warm Median (ms) | Warm p95 (ms) | Parse / Cand / Tok (ms) | LLM Fwd (ms) | Pair / Grp / Render (ms) | Peak VRAM (GB) | Gen Tokens |")
    L.append("|---|---|---:|---:|---:|---|---:|---|---:|---:|")
    for bb, D in data_by_bb.items():
        e10 = D["e10"]
        if not e10:
            continue
        w = e10["warm_summary_all"]
        L.append(f"| `{bb}` | `{e10['gpu_name']}` | {e10['cold_first_call_ms']:.2f} | {w['median_total_ms']:.2f} | {w['p95_total_ms']:.2f} | {w['median_parse_ms']:.2f} / {w['median_cand_ms']:.2f} / {w['median_tok_ms']:.2f} | {w['median_llm_fwd_ms']:.2f} | {w['median_pair_head_ms']:.2f} / {w['median_group_agg_ms']:.2f} / {w['median_render_ms']:.2f} | {e10['peak_gpu_mem_gb']:.2f} | {w['total_generated_tokens']} |")

    L.append("\n### T12b. Single-Pass Student vs Multi-Pass Teacher Scaling by Rule Count `m`\n")
    L.append("| BB | Rules `m` | Student Fwds / Median (ms) / Mean Toks | Teacher Fwds / Median (ms) / Mean Toks | Speedup | Token Work Ratio |")
    L.append("|---|---:|---|---|---:|---:|")
    for bb, D in data_by_bb.items():
        for r in D["e10"].get("rule_count_scaling", []):
            L.append(f"| `{bb}` | {r['n_rules']} | 1 / {r['student_median_ms']:.2f} / {r['student_mean_tokens']:.0f} | {r['teacher_forwards']} / {r['teacher_median_ms']:.2f} / {r['teacher_mean_tokens']:.0f} | {r['speedup_ratio']:.2f}× | {r['token_work_ratio']:.2f}× |")

    L.append("\n### T12c. Offline Extraction/Judging Costs, Artifact Checksums & Colab Resource Release\n")
    for bb, D in data_by_bb.items():
        ext = D["ext"]; sm = D["sum"]
        L.append(f"- **`{bb}` Offline Extraction:** GPU `{ext.get('gpu_name')}`, wall time `{ext.get('total_elapsed_s')}s`, peak VRAM `{ext.get('peak_gpu_mem_gb')} GB`, `generate()={ext.get('n_generate_calls', 0)}`.")
        L.append(f"- **`{bb}` Training/Eval/Sanitization:** wall time `{sm.get('elapsed_s')}s`, peak VRAM `{sm.get('peak_gpu_mem_gb')} GB`.")
    L.append(f"- **G4 Judging (`openai/gpt-oss-120b` + `RedHatAI/gemma-4-31b-it-FP8-dynamic`):** GPU `{judged.get('judge_hardware', 'N/A')}`, wall time `{judged.get('elapsed_s', 'N/A')}s`.")
    L.append(f"- **Colab Resource Release Verification:** `{json.dumps(rel_info)}`")

    # Compute SHA-256 checksums for key deliverables
    ck_rows = []
    for p in sorted(list(met_dir.glob("*.csv")) + list(fig_dir.glob("*.png")) + [proto_p]):
        ck_rows.append({"file": str(p.relative_to(ROOT)), "sha256_prefix": C23.sha256_file(p)[:16], "bytes": p.stat().st_size})
    C23.write_json(log_dir / "artifact_checksums.json", ck_rows)
    L.append("\n| Artifact | SHA-256 Prefix | Bytes |")
    L.append("|---|---|---:|")
    for r in ck_rows:
        L.append(f"| `{r['file']}` | `{r['sha256_prefix']}` | {r['bytes']} |")

    rep_p = ROOT / proto["repo_report_path"]
    rep_p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"W23_REPORT_DONE -> {rep_p} ({len(L)} lines, {len(ck_rows)} checksummed artifacts)")


if __name__ == "__main__":
    main()
