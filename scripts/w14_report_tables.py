"""Week 14 report tables (CSV) from the JSON results in reports/week14_data: run_registry (plan §2.4), baselines_supervision,
matched_contrasts_tdev, oracle_ladder_tdev, layer_mechanism, joint_vs_separate, minimal_methods, holdout_long,
generalization_matrix. Usage (local): python -I scripts/w14_report_tables.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "reports", "week14_data")


def w(name, header, rows):
    with open(os.path.join(D, name), "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(header)
        c.writerows(rows)
    print("wrote", name, len(rows))


def load(name):
    fp = os.path.join(D, name)
    return json.load(open(fp)) if os.path.exists(fp) else None


REG = [  # run_id, source_model, data_split, supervision, backbone, trainable_params, detector, readout, transform,
    # cloud_calls, eval_mode, prior_art_category
    ["A-SFT (W13 finalist)", "w13_sft", "fit->val/tdev/long", "gold candidate deny labels (BCE)", "Qwen2.5-3B",
     "29.9M LoRA + head", "HYBP", "LoRA + linear head, detail-line end", "redact -> remote -> restore", 1, "E2E",
     "supervised gate (ReCoPII / access-control probes)"],
    ["A-RWR", "w14_rwr", "fit->val/tdev/long", "gold-mask target sequence (LM loss)", "Qwen2.5-3B", "29.9M LoRA (merged)",
     "none (generative)", "-", "rewrite with placeholders -> remote -> aligned restore", 1, "E2E",
     "supervised rewriter (PROFIT-style, mask target)"],
    ["A-PRFC", "w14_prfc", "fit->tdev", "local Llama-8B paraphrases filtered with gold (LM loss)", "Qwen2.5-3B",
     "29.9M LoRA (merged)", "none", "-", "paraphrase -> remote -> q3 aggregator", 1, "E2E",
     "INDEPENDENT_REIMPL of PROFIT"],
    ["A-FROZEN mlpls", "w13 readout", "fit->val/tdev/long", "gold candidate labels", "Qwen2.5-3B frozen", "~1M MLP",
     "HYBP", "MLP on L26 detail-line + L24 span-mean", "redact", 1, "E2E", "frozen probe"],
    ["W12 probe", "w12", "fit->...", "gold candidate labels", "Qwen2.5-3B frozen", "~2k", "HYBP", "logistic L22",
     "redact", 1, "E2E", "frozen probe"],
    ["A-ZS PRF8 / PRFq3", "-", "-", "none (official prompt)", "Llama-3.1-8B / Qwen2.5-3B", 0, "none", "-",
     "paraphrase -> remote -> aggregator", 1, "E2E", "OFFICIAL_PROMPT (PEEP)"],
    ["C-J2", "w14_j2", "fit->val/tdev(/long)", "gold candidate labels + gold token deny labels", "Qwen2.5-3B",
     "29.9M LoRA + 2 heads", "HYBP (+ token tagger spans in TAG_)", "LoRA + policy head + token head",
     "redact", 1, "E2E", "joint detection + policy (multitask)"],
    ["C-J2s", "w14_j2s", "fit->val/tdev", "gold token deny labels only", "Qwen2.5-3B", "29.9M LoRA + head", "tagger",
     "token head", "redact", 1, "E2E", "token tagger"],
    ["E-sfttyp", "w13_sft + val type thresholds", "val (in-sample) -> tdev", "as A-SFT", "Qwen2.5-3B", "as A-SFT",
     "HYBP", "SFT head, per-type L0f thresholds", "redact", 1, "E2E", "threshold tuning"],
    ["oracles PPFM/PPFA/PPFU/PPFN/GRK/PPORA/POL_GOLD/PPS@GOLD", "-", "tdev", "gold (diagnostic)", "-", 0, "HYBP / GOLD",
     "oracle-corrected", "redact", 1, "E2E diagnostic", "oracle"],
    ["B mechanism", "w13_sft vs frozen", "val", "-", "Qwen2.5-3B", "-", "HYBP / GH", "probes, ablation, patching", "-", 0,
     "offline", "interpretability (DAS / patching best practice)"],
]


def main():
    w("run_registry.csv", ["run_id", "source_model", "data_split", "supervision", "backbone", "trainable_params",
                           "detector", "readout", "transform", "cloud_calls_per_case", "eval_mode", "prior_art_category"],
      REG)
    t = load("e2e_tdev.json")
    if t:
        rows = [[c, v["n"], v["quality"], v["atc"], (v.get("atc_ci") or [None] * 3)[1], (v.get("atc_ci") or [None] * 3)[2],
                 v["exp_case_any"], v["exp_span_micro"], v["exp_cw_case_any"]]
                for c, v in sorted(t["table"].items(), key=lambda kv: -kv[1]["atc"])]
        w("e2e_table_tdev.csv", ["condition", "n", "quality", "atc", "atc_lo", "atc_hi", "exp_case_any", "exp_span_micro",
                                 "exp_cw_case_any"], rows)
        mt = []
        for k, v in t["matched"].items():
            for e, x in v.items():
                if isinstance(x, dict) and "diff" in x:
                    mt.append([k, e, x["diff"], *(x["ci"] or [None, None]), x.get("p_two_sided"), x.get("n_boot_defined")])
        w("matched_contrasts_tdev.csv", ["contrast", "point", "dQ", "lo", "hi", "p", "n_boot_defined"], mt)
        pr = []
        for k, v in t["paired_vs_sft95"].items():
            for m, x in v.items():
                if x:
                    pr.append([k, m, *x["diff"], x["p_two_sided"]])
        w("paired_vs_sft95_tdev.csv", ["contrast", "metric", "diff", "lo", "hi", "p"], pr)
        w("taxonomy_tdev.csv", ["condition", "class", "n", "pct"],
          [[c, k, *v] for c, d in t["taxonomy"].items() for k, v in d.items()])
    b1 = load("b1_report.json")
    ab = load("ablate_report.json")
    pt = load("patch_report.json")
    if b1:
        rows = [[f"L{k}", v["frozen"]["auc"], v["sft"]["auc"], v["cka"], v["frozen"]["fm@0.95"], v["sft"]["fm@0.95"]]
                for k, v in b1["layers"].items()]
        if pt:
            for st in ("sft", "frozen"):
                eff = pt["states"][st]["residual_patch_effect"]
                for site in ("readout", "profile_block", "mention", "random_tok"):
                    rows.append([f"patch {st} {site}"] + [eff[site].get(str(l)) for l in (18, 20, 22, 24, 26)])
                hv = pt["states"][st]["head_patch_verification"]
                rows.append([f"heads {st}", hv["top10"]["mean_effect"], hv["rand10_0"]["mean_effect"],
                             hv["rand10_1"]["mean_effect"], hv["rand10_2"]["mean_effect"], None])
        w("layer_mechanism.csv", ["layer_or_site", "frozen_auc | patch@L18", "sft_auc | @L20", "cka | @L22",
                                  "frozen_fm95 | @L24", "sft_fm95 | @L26"], rows)
    if ab:
        w("lora_ablation.csv", ["config", "val_auc", "fm@0.95"], [[k, v["auc"], v["fm@0.95"]] for k, v in ab["cfg"].items()])
    lg = load("e2e_long.json")
    if lg:
        rows = [[c, v["n"], v["quality"], v["atc"], (v.get("atc_ci") or [None] * 3)[1], (v.get("atc_ci") or [None] * 3)[2],
                 v["exp_case_any"], v["exp_span_micro"], v["exp_cw_case_any"]]
                for c, v in sorted(lg["table"].items(), key=lambda kv: -kv[1]["atc"])]
        w("holdout_long.csv", ["condition", "n", "quality", "atc", "atc_lo", "atc_hi", "exp_case_any", "exp_span_micro",
                               "exp_cw_case_any"], rows)
        cf = []
        for k, v in lg["confirmatory"].items():
            p = v.get(v.get("primary", ""), {}) or {}
            dd = p.get("diff")
            est, ci = (dd[0], dd[1:]) if isinstance(dd, list) else (dd, p.get("ci") or [None, None])
            cf.append([k, v.get("primary") if v.get("feasible", True) else "NOT ESTIMABLE", est, *ci,
                       p.get("p_two_sided"), v.get("holm_p")])
        w("confirmatory_long.csv", ["contrast", "primary", "dQ", "lo", "hi", "p", "holm_p"], cf)
    w("generalization_matrix.csv", ["evaluation", "kind", "source", "used_for", "status"], [
        ["peep_val 322", "within-source", "PEEP train split", "selection (thresholds, checkpoints, gates)", "used"],
        ["peep_tdev 160", "within-source", "PEEP train split", "exploratory E2E, finalist choice", "used (W12-W14)"],
        ["W13 peep_reserve 385", "within-source", "PEEP test split", "historical post-hoc audit only", "opened in W13"],
        ["peep_long 320", "within-source, natural length shift", "PEEP train + test, 3000-8000 chars", "W14 final lock",
         "read once after protocol v1"],
        ["CUE2 / CUE3", "synthetic OOD", "templated cues", "stress diagnostics (W12/W13)", "not re-run"],
        ["independent source (natural OOD)", "cross-source", "-", "-", "NOT AVAILABLE (no compatible labels)"]])


if __name__ == "__main__":
    main()
