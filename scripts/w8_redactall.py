"""Week 8: redact-all (B1) as a strong trivial baseline, and what it says about the search (B5).
Per dataset, paired on items:
  UPR differences B1-B4, B1-B2, B5-B1 (bootstrap CI over items)
  B1 PASS but B5 returns a strictly less private map (lattice score below all-redact): the Stage 1 single-entity
  probes said some entity cannot be redacted, yet redacting everything jointly passes (non-monotonic utility or judge
  noise); split by the reason (entity frozen / redact-probe failed)
  B4 vs B1: B1 is at least as private by construction; count B4 PASS & B1 FAIL (where prediction is worth it)
Usage: python -I scripts/w8_redactall.py --run runs/w8/rep [--cond B5] [--split ...] [--out json]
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
    rng = random.Random(seed)
    m = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [round(100 * m[int(0.025 * n)], 1), round(100 * m[int(0.975 * n)], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cond", default="B5")
    ap.add_argument("--split", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep = None
    if a.split:
        man = json.load(open(os.path.join(HERE, "..", "configs", "w8_dataset_manifest.json")))
        keep = {i for sp in man["splits"].values() for s in a.split.split("+") for i in sp.get(s, [])}
    L = {c: {r["id"]: r for r in map(json.loads, open(os.path.join(a.run, f"{c}.jsonl")))}
         for c in ("B0", "B1", "B2", "B4", a.cond)}
    out = {}
    for ds in ("sharegpt", "wildchat", "casehold", "medqa"):
        ids = [i for i in L[a.cond] if L[a.cond][i]["ds"] == ds and all(i in L[c] for c in L)
               and (keep is None or i in keep)]
        if not ids:
            continue
        p = {c: [int(L[c][i]["pass"]) for i in ids] for c in L}
        res = {"n": len(ids), "UPR": {c: round(100 * sum(v) / len(v), 1) for c, v in p.items()}}
        for x, y in (("B1", "B4"), ("B1", "B2"), (a.cond, "B1"), ("B1", "B0")):
            d = [p[x][k] - p[y][k] for k in range(len(ids))]
            res[f"{x}-{y}"] = [round(100 * sum(d) / len(d), 1), ci(d)]
        g = collections.Counter()
        for i in ids:
            r1, r5, r4 = L["B1"][i], L[a.cond][i], L["B4"][i]
            n = len(r1["T"])
            full = 2 * n
            s5 = lattice_score(r5["T"]) if r5["pass"] else 0
            g["b0_pass"] += L["B0"][i]["pass"]
            if r1["pass"]:
                g["b1_pass"] += 1
                if s5 < full:
                    g["b1_pass_search_less_private"] += 1
                    g["  of which: some redact probe failed"] += bool(r5.get("redact_failed"))
                    g["  of which: some entity frozen"] += bool(r5.get("frozen"))
                    g["  of which: search FAIL"] += not r5["pass"]
            g["b4_pass_b1_fail"] += r4["pass"] and not r1["pass"]
            g["b4_fail_b1_pass"] += (not r4["pass"]) and r1["pass"]
        res["counts"] = dict(g)
        out[ds] = res
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
