"""Week 13 report tables (CSV) from the JSON results: baselines_common_peep, matched_privacy_frontier, readout_controls,
oracle_matrix, detector_pairs, ood_matrix, compute_costs (+ holdout_final when the reserve analysis exists).
Usage: python -I scripts/w13_report_tables.py"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "reports", "week13_data")
RO = os.path.join(ROOT, "runs", "w13", "readout")


def w(name, header, rows):
    with open(os.path.join(D, name), "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(header)
        c.writerows(rows)
    print("wrote", name, len(rows))


def table_rows(fp):
    r = json.load(open(fp))
    return [[c, v["n"], v["quality"], v["atc"], (v.get("atc_ci") or [None, None, None])[1],
             (v.get("atc_ci") or [None, None, None])[2], v["exp_case_any"], v["exp_span_micro"], v["exp_case_macro"],
             v["exp_cw_case_any"], v["atc_cw"]] for c, v in sorted(r["table"].items(), key=lambda kv: -kv[1]["atc"])], r


def main():
    H = ["condition", "n", "quality", "atc", "atc_lo", "atc_hi", "exp_case_any", "exp_span_micro", "exp_case_macro",
         "exp_cw_case_any", "atc_cw"]
    rows, r = table_rows(os.path.join(D, "e2e_tdev.json"))
    w("baselines_common_peep.csv", H, rows)
    fr = [[f, e, q] for f, pts in r["frontier"].items() for e, q in pts]
    w("matched_privacy_frontier.csv", ["family", "exposure_case_any", "quality"], fr)
    mt = []
    for k, v in r["matched"].items():
        for e in ("0.1", "0.2", "0.3", "0.4", "mean", "at_B_exposure"):
            if e in v:
                mt.append([k, e, v[e]["diff"], *(v[e]["ci"] or [None, None]), v[e].get("p_two_sided")])
    w("matched_quality_contrasts_tdev.csv", ["contrast", "exposure", "dQ", "lo", "hi", "p"], mt)
    om = [[k, m, *x["diff"]] for k, v in r["paired"].items() for m, x in v.items() if x]
    if "interaction" in r:
        for m, v in r["interaction"].items():
            om.append(["interaction (joint - det - lab)", m, *v["interaction"]])
            for nm in ("d_det", "d_lab", "d_joint"):
                om.append([nm, m, *v[nm]["diff"]])
    w("oracle_matrix.csv", ["contrast", "metric", "diff", "lo", "hi"], om)
    rep = json.load(open(os.path.join(RO, "readout_report.json")))
    rc = [[k, v["auc"], v["prauc"], v["fm@0.80"], v["fm@0.90"], v["fm@0.95"], v["fm@0.98"]] for k, v in rep["readouts"].items()]
    if isinstance(rep.get("vlogit"), dict):
        for k in ("raw", "cal_type"):
            v = rep["vlogit"][k]
            rc.append([f"vlogit_{k}", v["auc"], v["prauc"], v["fm@0.80"], v["fm@0.90"], v["fm@0.95"], v["fm@0.98"]])
    for k in ("Pctl", "P05", "P1"):
        if k in rep.get("P", {}):
            v = rep["P"][k]
            rc.append([k, v["auc"], v["prauc"], v["fm@0.80"], v["fm@0.90"], v["fm@0.95"], v["fm@0.98"]])
    sft = os.path.join(ROOT, "runs", "w13", "sft_export_info.json")
    if os.path.exists(sft):
        v = json.load(open(sft))["val_HYBP"]
        rc.append(["sft", v["auc"], v["prauc"], v["fm@0.80"], v["fm@0.90"], v["fm@0.95"], v["fm@0.98"]])
    w("readout_controls.csv", ["readout", "val_auc", "val_prauc", "fm@0.80", "fm@0.90", "fm@0.95", "fm@0.98"], rc)
    dets = json.load(open(os.path.join(RO, "dets.json")))
    w("detector_pairs.csv", ["set", "detector", "cands_per_case", "non_gold_per_case", "ns_D0_not_covered", "ns_full",
                             "share_covered"],
      [[s, k, v["cands_per_case"], v["non_gold_per_case"], v["ns_D0_not_covered"], v["ns_full"], v["share_covered"]]
       for s, dd in dets.items() for k, v in dd.items()])
    ood = []
    for nm, modes in rep["profile_modes"].items():
        for pm, v in modes.items():
            ood.append(["profile_mode", nm, pm, v["auc"], v.get("decision_same_as_natural@0.95")])
    for st, v in rep["strata"].items():
        ood.append(["stratum", "w12p", st, v["auc_w12p"], None])
        ood.append(["stratum", rep["best_readout"], st, v["auc_best"], None])
    for ty, v in rep["per_type"].items():
        ood.append(["type", "w12p", ty, v["auc_w12p"], None])
        ood.append(["type", rep["best_readout"], ty, v["auc_best"], None])
    cue = os.path.join(ROOT, "runs", "w13", "cue", "cue_q1.json")
    if os.path.exists(cue):
        c = json.load(open(cue))
        for L in ("L12", "L15", "L21"):
            for k, v in c[L].items():
                ood.append(["cue_span_auc", L, k, v, None])
    pc = os.path.join(ROOT, "runs", "w13", "sft_profile_controls.json")
    if os.path.exists(pc):
        v = json.load(open(pc))
        for pm, x in v["modes"].items():
            ood.append(["profile_mode", "sft", pm, x["auc"], x["decision_same_as_natural@0.95"]])
    w("ood_matrix.csv", ["kind", "model", "slice", "auc_or_value", "decision_same_as_natural@0.95"], ood)
    w("compute_costs.csv", ["method", "local_model", "local_trainable_params", "local_generation_calls_per_case",
                            "local_forward_passes_per_case", "remote_calls_per_case", "train_cost", "note"], [
        ["W12 probe / mlpls / typf", "Qwen2.5-3B frozen", "~2k (logistic) / ~1M (MLP)", 0, 1, 1,
         "minutes on CPU/GPU (features: fit 47k candidates in 220 s on one L40)", "forward with hidden states"],
        ["SFT 3B (finalist)", "Qwen2.5-3B + LoRA r16 + head", "24.3M", 0, 1, 1, "1334 steps ~20 min on one L40 (shared)",
         "best val AUC checkpoint (step 1050)"],
        ["J1 token tagger", "Qwen2.5-3B frozen", "~2k", 0, 1, 1, "seconds", "candidate-free prompt"],
        ["PP_HYB verbal gate", "Qwen2.5-3B", 0, "1 (+1 SLM3 shared by all HYB methods)", 0, 1, "-", "JSON labels"],
        ["PRF3 / PRFq3 / PRF8", "Llama-3.2-3B / Qwen2.5-3B / Llama-3.1-8B", 0, "2-6 (paraphrase tries + aggregate)", 0, 1,
         "-", "paraphrase up to 4000 tokens"],
        ["CAPID detector / CAPREL", "Llama-3.1-8B + LoRA r32", "(released)", 1, 0, 1, "-",
         "0.2-0.35 s/case batched (vLLM, one L40)"],
        ["OPF detector", "OPF 1.5B MoE (50M active)", "(released)", 0, 1, 0, "-", "0.03 s/case"],
        ["HYB candidates (all PP-family)", "Presidio + GLiNER + Qwen2.5-3B (SLM3)", 0, 1, 1, 0, "-", "shared"]])
    res = os.path.join(D, "e2e_reserve.json")
    if os.path.exists(res):
        rows, _ = table_rows(res)
        w("holdout_final.csv", H, rows)


if __name__ == "__main__":
    main()
