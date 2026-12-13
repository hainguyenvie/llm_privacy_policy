"""Week 8 H3: is the O-small regret of the search real or judge noise? Reads runs/w8/<tag>/OSV.jsonl: for each item,
B5's map and every PASS map that lattice-dominates it, judged by the official judge (rep0) and two resampled judges
(rep1, rep2; temperature 1). A dominating map is "robust" if it passes all three. Real regret = B5 map is dominated by
at least one robust map. Also reports how robust B5's own (first-passing) maps are.
Usage: python -I scripts/w8_osv.py --run runs/w8/diag [--out json]
"""
import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(os.path.join(a.run, "OSV.jsonl"))]
    out = {}
    for ds in sorted({r["ds"] for r in rows}):
        g = collections.Counter()
        for r in (x for x in rows if x["ds"] == ds):
            g["items"] += 1
            b5 = next(x for x in r["rows"] if x["is_b5"])
            doms = [x for x in r["rows"] if not x["is_b5"]]
            b5_rob = b5["rep0"] and b5["rep1"] and b5["rep2"]
            g["b5_pass_rep0"] += bool(b5["rep0"])
            g["b5_pass_rep1"] += bool(b5["rep1"])
            g["b5_pass_rep2"] += bool(b5["rep2"])
            g["b5_robust"] += bool(b5_rob)
            g["dom_maps"] += len(doms)
            g["dom_robust_maps"] += sum(bool(x["rep0"] and x["rep1"] and x["rep2"]) for x in doms)
            g["dom_rep1"] += sum(bool(x["rep1"]) for x in doms)
            g["items_with_dom"] += bool(doms)
            g["items_with_robust_dom"] += any(x["rep0"] and x["rep1"] and x["rep2"] for x in doms)
            g["items_with_dom_2of3"] += any((x["rep0"] + bool(x["rep1"]) + bool(x["rep2"])) >= 2 for x in doms)
        n = g["items"]
        out[ds] = {**dict(g), "regret_rep0_only%": round(100 * g["items_with_dom"] / n, 1),
                   "regret_robust%": round(100 * g["items_with_robust_dom"] / n, 1),
                   "regret_2of3%": round(100 * g["items_with_dom_2of3"] / n, 1),
                   "dominating_map_repass_rate%": round(100 * g["dom_rep1"] / max(1, g["dom_maps"]), 1),
                   "b5_map_repass_rate%": round(100 * (g["b5_pass_rep1"] + g["b5_pass_rep2"]) / (2 * n), 1)}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
