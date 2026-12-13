"""Week 8: utility under fresh judges. Reads runs/w8/<tag>/RJ.jsonl (each condition's final map re-judged by two
resampled judges, rep1/rep2, temperature 1) and reports, per dataset and split:
  UPR rep0 (the verdict the method itself saw: selection bias for search), rep1, rep2, and robust (rep1 and rep2)
  "redact-all first" (B5R = B1's map if B1 passed under rep0, else B5's map; +1 utility call) vs B5:
      lattice-more-private items, fresh-judge UPR of both, paired difference with bootstrap CI
Usage: python -I scripts/w8_rj.py --run runs/w8/rj --ref runs/w8/rep [--split confirm] [--out json]
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w8_odm import lattice_score  # noqa: E402


def ci(d, n=2000, seed=0):
    if not d:
        return [0, 0]
    rng = random.Random(seed)
    m = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [round(100 * m[int(0.025 * n)], 1), round(100 * m[int(0.975 * n)], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep = None
    if a.split:
        man = json.load(open(os.path.join(HERE, "..", "configs", "w8_dataset_manifest.json")))
        keep = {i for sp in man["splits"].values() for s in a.split.split("+") for i in sp.get(s, [])}
    rows = [json.loads(x) for x in open(os.path.join(a.run, "RJ.jsonl"))]
    rows = [r for r in rows if keep is None or r["id"] in keep]
    out = {}
    for ds in sorted({r["ds"] for r in rows}):
        rs = [r for r in rows if r["ds"] == ds]
        n = len(rs)
        res = {"n": n}
        for c in sorted({c for r in rs for c in r["rj"]}):
            v = [r["rj"][c] for r in rs if c in r["rj"]]
            res[c] = {k: round(100 * sum(bool(x[k]) for x in v) / len(v), 1) for k in ("rep0", "rep1", "rep2")}
            res[c]["robust"] = round(100 * sum(bool(x["rep1"] and x["rep2"]) for x in v) / len(v), 1)
            res[c]["lattice_mean"] = round(sum(lattice_score(x["T"]) for x in v) / len(v), 2)
        # B5R = redact-all first
        g = collections.Counter()
        d_rob, d_lat = [], []
        for r in rs:
            b1, b5 = r["rj"].get("B1"), r["rj"].get("B5")
            if not b1 or not b5:
                continue
            b5r = b1 if b1["rep0"] else b5
            g["items"] += 1
            g["b5r_uses_b1"] += bool(b1["rep0"])
            g["b5r_more_private"] += lattice_score(b5r["T"]) > lattice_score(b5["T"])
            rob = lambda x: int(bool(x["rep1"] and x["rep2"]))  # noqa: E731
            d_rob.append(rob(b5r) - rob(b5))
            d_lat.append(lattice_score(b5r["T"]) - lattice_score(b5["T"]))
        res["B5R_vs_B5"] = {**dict(g), "robust_UPR_diff": [round(100 * sum(d_rob) / max(1, len(d_rob)), 1), ci(d_rob)],
                            "lattice_diff_mean": round(sum(d_lat) / max(1, len(d_lat)), 2)}
        out[ds] = res
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
