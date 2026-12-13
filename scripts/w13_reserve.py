"""Week 13 final holdout analysis (protocol w13 v2): peep_reserve 385, read once. Pre-registered contrasts R1-R3 (Holm),
plus the full table and frontier. Usage: python -I scripts/w13_reserve.py --runs <dirs> --out reports/week13_data/e2e_reserve.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w13_analyze as Z  # noqa: E402
import w13_run as R13  # noqa: E402

G = ["0.80", "0.90", "0.95", "0.98", "t0"]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, m, run = [None] * len(ps), len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = round(run, 4)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--items", default="peep:reserve")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items = [i for i in R13.load_items(a.items) if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    Rr = Z.load_runs(a.runs.split(","), items)
    res = {"n_items": len(items), "table": Z.table(Rr, items, groups)}
    sft = [f"PPS_sft@{r}_HYBP" for r in G]
    mlp = [f"PPS_mlpls@{r}_HYBP" for r in G]
    ids = [i["case_id"] for i in items]
    res["frontier"] = {"sft": Z.curve(Rr, sft, ids), "mlpls": Z.curve(Rr, mlp, ids),
                       "w12p": Z.curve(Rr, ["PPS_w12p@w12_HYBP", "PPS_w12p@t0_HYBP"], ids)}
    res["frontier"] = {k: [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(v)] for k, v in res["frontier"].items()}
    R = {}
    R["R1 sft vs W12 (PPS_w12p@w12_HYBP), quality at W12 exposure"] = Z.matched(Rr, sft, ["PPS_w12p@w12_HYBP"], items, groups)
    R["R2 sft vs mlpls (trained vs frozen 3B), mean quality over feasible grid"] = Z.matched(Rr, sft, mlp, items, groups)
    R["R3 sft vs PRF8, quality at PRF8 exposure"] = Z.matched(Rr, sft, ["PRF8"], items, groups)
    keys = list(R)
    pick = ["at_B_exposure", "mean", "at_B_exposure"]
    ps = [(R[k].get(p) or {}).get("p_two_sided") for k, p in zip(keys, pick)]
    adj = holm([p if p is not None else 1.0 for p in ps])
    for k, p, h in zip(keys, pick, adj):
        R[k]["primary"] = p
        R[k]["holm_p"] = h
    res["contrasts"] = R
    res["secondary"] = {
        "ATC sft@0.95 - W12": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PPS_w12p@w12_HYBP", items, groups, "atc"),
        "exposure sft@0.95 - W12": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PPS_w12p@w12_HYBP", items, groups, "exp"),
        "quality sft@0.95 - W12": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PPS_w12p@w12_HYBP", items, groups, "q"),
        "ATC sft@0.95 - PRF8": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PRF8", items, groups, "atc"),
        "ATC sft@0.95 - PP_HYB": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PP_HYB", items, groups, "atc"),
        "ATC sft@0.95 - mlpls@0.95": Z.paired(Rr, "PPS_sft@0.95_HYBP", "PPS_mlpls@0.95_HYBP", items, groups, "atc"),
        "sft vs PRF3 (quality at PRF3 exposure)": Z.matched(Rr, sft, ["PRF3"], items, groups),
        "sft vs PRFq3 (quality at PRFq3 exposure)": Z.matched(Rr, sft, ["PRFq3"], items, groups),
        "sft vs PP_HYB (quality at PP_HYB exposure)": Z.matched(Rr, sft, ["PP_HYB"], items, groups),
        "headroom PPORA_HYBP - sft@0.95": Z.paired(Rr, "PPORA_HYBP", "PPS_sft@0.95_HYBP", items, groups, "atc")}
    if a.out:
        json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    for c, r in sorted(res["table"].items(), key=lambda kv: -kv[1]["atc"]):
        print(f"{c:24s} n={r['n']:3d} Q={r['quality']:5.1f} ATC={r['atc']:5.1f} {r['atc_ci']} exp={r['exp_case_any']:5.1f} "
              f"micro={r['exp_span_micro']:5.1f} macro={r['exp_case_macro']:5.1f} cw={r['exp_cw_case_any']:5.1f}")
    print("frontier", json.dumps(res["frontier"]))
    for k, v in R.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("curveA", "curveB")})
    for k, v in res["secondary"].items():
        print("secondary", k, v if not isinstance(v, dict) or "curveA" not in v else
              {kk: vv for kk, vv in v.items() if kk not in ("curveA", "curveB")})


if __name__ == "__main__":
    main()
