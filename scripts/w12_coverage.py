"""Week 12 D5 failure matrix at span level (offline, cache only): for every gold NOT SHARE span, is it
  D0  not covered by any HYB candidate (the gate never sees it),
  D1v covered, but the verbal 3B labeller (W11 PP gate, same prompt) says SHARE,
  D1p covered, but the probe gate (PPW = tau95 / PPWr = tau0, data/w12/ext) says share,
and how many SHARE candidates each gate masks (over-masking). Hard-type rule applied as in the pipeline.
Usage (server, after export): python scripts/w12_coverage.py -> runs/w12/probe/coverage.json
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_run as R  # noqa: E402

BASE = os.path.join(os.environ.get("WS", os.path.dirname(HERE)), "runs", "w12")


def main():
    cache = os.path.join(os.path.dirname(BASE), "w11", "cache")
    run = R.Runner(W.Gen(os.path.join(cache, "gen.w12_cov_readonly.none.jsonl")), "oss")
    labs = {n: R.read_labels(n) for n in ("PPW", "PPWr", "TXT")}
    out = {}
    for spec in ("peep:dev", "peep:lock", "peep:tdev", "peep:fresh"):
        items = R.load_items(spec)
        c = collections.Counter()
        for case in items:
            t = case["raw_prompt"]
            spans = run.cands("HYB", case)
            if spans is None:
                c["missing"] += 1
                continue
            us = L.unique_surfaces(t, spans)
            surfs = [(sf, ty) for sf, ty, _ in us]
            vb = R.verbal(run.gen, "q3", case["policy"].get("profile"), t, us)
            gates = {"verbal": None if vb is None else {sf: v.startswith("SHARE") for (sf, _), v in zip(surfs, vb)}}
            for n in labs:
                gates[n] = labs[n].get(case["case_id"], {}).get("HYB")
            for sf, ty, sp in us:  # over-masking of allowed candidates
                if L.deny_label(case, sf, sp):
                    continue
                c["share_cands"] += 1
                for g, lab in gates.items():
                    if lab is not None and (ty in L.HARD or not lab.get(sf, False)):
                        c[f"masked_share_{g}"] += 1
            for g in case["gold_spans"]:
                if not g["hard_deny"]:
                    continue
                c["ns_spans"] += 1
                cov = [(sf, ty) for sf, ty, sp in us if any(s["start"] < g["end"] and g["start"] < s["end"] for s in sp)]
                full = any(s["start"] <= g["start"] and g["end"] <= s["end"] for _, _, sp in us for s in sp)
                if not cov:
                    c["D0_not_covered"] += 1
                    continue
                c["covered"] += 1
                c["covered_full"] += full
                for gname, lab in gates.items():
                    if lab is None:
                        c[f"nolab_{gname}"] += 1
                        continue
                    if all(ty not in L.HARD and lab.get(sf, False) for sf, ty in cov):
                        c[f"D1_shared_{gname}"] += 1
        n = max(1, c["ns_spans"])
        out[spec] = {"n_items": len(items), "ns_spans": c["ns_spans"], "missing_cands": c["missing"],
                     "D0_not_covered": round(100 * c["D0_not_covered"] / n, 1),
                     "covered_partial_only": round(100 * (c["covered"] - c["covered_full"]) / n, 1),
                     **{f"D1_shared_{g}": round(100 * c[f"D1_shared_{g}"] / n, 1) for g in ("verbal", "PPW", "PPWr",
                                                                                          "TXT")},
                     **{f"overmask_{g}": round(100 * c[f"masked_share_{g}"] / max(1, c["share_cands"]), 1)
                        for g in ("verbal", "PPW", "PPWr", "TXT")},
                     "nolab": {g: c[f"nolab_{g}"] for g in ("verbal", "PPW", "PPWr", "TXT")}}
        print(spec, json.dumps(out[spec]), flush=True)
    json.dump(out, open(os.path.join(BASE, "probe", "coverage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
