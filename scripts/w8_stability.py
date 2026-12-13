"""Week 8 H3: how stable is the search-derived reference? Pairwise, against a base condition (default B5), on the
items both finished: same final map, same PASS/FAIL, lattice-score difference (paired bootstrap CI), dominance
(one map at least as private on every entity and strictly more on one), and the share of items that needed more than
one pop (where the comparator order can matter at all).
Usage: python -I scripts/w8_stability.py --run runs/w8/<tag> --base B5 --others B5t,B5c,B5j1,B5j2 [--split ...]
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w8_odm import dominates, lattice_score  # noqa: E402


def ci(d, n=2000, seed=0):
    if not d:
        return [0, 0]
    rng = random.Random(seed)
    m = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [round(m[int(0.025 * n)], 3), round(m[int(0.975 * n)], 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="B5")
    ap.add_argument("--others", default="B5t,B5c,B5j1,B5j2")
    ap.add_argument("--split", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep = None
    if a.split:
        man = json.load(open(os.path.join(HERE, "..", "configs", "w8_dataset_manifest.json")))
        keep = {i for sp in man["splits"].values() for s in a.split.split("+") for i in sp.get(s, [])}

    def load(c):
        p = os.path.join(a.run, f"{c}.jsonl")
        return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    base = load(a.base)
    out = {}
    g0 = collections.Counter()
    for i, r in base.items():
        if keep is None or i in keep:
            g0[(r["ds"], "items")] += 1
            g0[(r["ds"], "multi_pop")] += r.get("n_pops", 1) > 1
            g0[(r["ds"], "search_fail")] += r.get("search_fail", False)
            g0[(r["ds"], "frozen_any")] += bool(r.get("frozen"))
    out["base"] = {ds: {k: g0[(ds, k)] for k in ("items", "multi_pop", "search_fail", "frozen_any")}
                   for ds in sorted({k[0] for k in g0})}
    for c in [x for x in a.others.split(",") if x]:
        oth = load(c)
        res = {}
        for ds in sorted({r["ds"] for r in base.values()}):
            ids = [i for i in base if base[i]["ds"] == ds and i in oth and (keep is None or i in keep)]
            if not ids:
                continue
            same, samepass, d, dom_b, dom_o = 0, 0, [], 0, 0
            for i in ids:
                tb = base[i]["T"] if base[i]["pass"] else {}
                to = oth[i]["T"] if oth[i]["pass"] else {}
                same += tb == to
                samepass += base[i]["pass"] == oth[i]["pass"]
                d.append(lattice_score(to) - lattice_score(tb))
                keys = sorted(set(tb) | set(to))
                vb, vo = [tb.get(k, "retain") for k in keys], [to.get(k, "retain") for k in keys]
                dom_b += dominates(vb, vo)
                dom_o += dominates(vo, vb)
            res[ds] = {"n": len(ids), "same_map%": round(100 * same / len(ids), 1),
                       "same_pass%": round(100 * samepass / len(ids), 1),
                       "score_diff_mean(other-base)": round(sum(d) / len(d), 3), "ci": ci(d),
                       "base_dominates": dom_b, "other_dominates": dom_o,
                       "incomparable_or_equal": len(ids) - dom_b - dom_o}
        out[c] = res
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
