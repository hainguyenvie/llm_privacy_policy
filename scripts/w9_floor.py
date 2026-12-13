"""Week 9 E1 noise-floor analysis: on items whose redact-all reply (N2) is not robust-PASS under J1, how often does each
intervention "fix" the item, compared with the placebo N2p (the IDENTICAL N2 reply re-judged with fresh J1 draws 3/4 and
J2 rep 1)? Two criteria: J1 robust, and J1 robust AND J2. For the single-span reveal R1 (several tries per item), the
per-try rate and the per-item "any try" rate are compared with what independent tries at the placebo or at the
resample (N2s1/N2s2) per-try rate would give: 1 - prod(1 - p) over the item's tries.
Usage: python -I scripts/w9_floor.py --run runs/w9/e0 [--out json]
"""
import argparse
import json
import os
import random


def load(run, c):
    fp = os.path.join(run, f"{c}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(fp))} if os.path.exists(fp) else {}


def rob(r):
    return int(bool(r and r["j1"][0] and r["j1"][1]))


def both(r):
    return int(bool(rob(r) and r["j2"]))


def ci(xs, n=2000):
    rng = random.Random(0)
    m = len(xs)
    bs = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(100 * sum(xs) / m, 1), round(100 * bs[50], 1), round(100 * bs[1949], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    conds = ["N2p", "N2fr", "N2s1", "N2s2", "N2la3", "N2la7", "DEl3", "DEl7", "DEtl3", "DEtl7", "N3h", "N7l3", "N1l3",
             "SEL3", "SELd3", "MG3", "SELp3", "SELp7", "N0s1", "N0s2", "N0"]
    R = {c: load(a.run, c) for c in conds + ["N2", "R1"]}
    out = {}
    for ds in sorted({r["ds"] for r in R["N2"].values()}):
        fail = [i for i, r in R["N2"].items() if r["ds"] == ds and not rob(r)]
        res = {"n_fail": len(fail)}
        for crit, f in (("J1", rob), ("J1&J2", both)):
            row = {}
            for c in conds:
                if R[c] and all(i in R[c] for i in fail):
                    row[c] = ci([f(R[c][i]) for i in fail])
            res[crit] = row
        if R["R1"]:
            tries = [(i, x) for i in fail if i in R["R1"] for x in R["R1"][i]["rows"]]
            p_try = sum(bool(x["j1"][0] and x["j1"][1]) for _, x in tries) / max(1, len(tries))
            p_try2 = sum(bool(x["j1"][0] and x["j1"][1] and x["j2"]) for _, x in tries) / max(1, len(tries))
            items = [i for i in fail if i in R["R1"]]
            anyfix = [int(any(x["j1"][0] and x["j1"][1] for x in R["R1"][i]["rows"])) for i in items]
            anyfix2 = [int(any(x["j1"][0] and x["j1"][1] and x["j2"] for x in R["R1"][i]["rows"])) for i in items]
            pf = sum(rob(R["N2p"].get(i)) for i in fail) / len(fail) if R["N2p"] else None
            ps = None
            if R["N2s1"] and R["N2s2"]:
                ps = sum(rob(R["N2s1"][i]) + rob(R["N2s2"][i]) for i in fail) / (2 * len(fail))
            exp = {}
            for name, p in (("placebo", pf), ("resample", ps)):
                if p is not None:
                    exp[name] = round(100 * sum(1 - (1 - p) ** len(R["R1"][i]["rows"]) for i in items) / len(items), 1)
            res["R1"] = {"tries": len(tries), "per_try_fix%_J1": round(100 * p_try, 1),
                         "per_try_fix%_J1&J2": round(100 * p_try2, 1),
                         "items_any_fix_J1": ci(anyfix), "items_any_fix_J1&J2": ci(anyfix2),
                         "expected_any_fix_if_independent_tries_at": exp}
        out[ds] = res
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
