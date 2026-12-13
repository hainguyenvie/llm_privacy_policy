"""Week 7 §6.2 check: how well does a trivial CLIENT-SIDE classifier answer the benchmark with zero disclosure?

Bernoulli naive Bayes, Laplace smoothing, statistics from the train rows only (public), applied to each test case:
  ALL   : every evidence the patient has (what the client holds)        -> 4-option MC accuracy and 49-way accuracy
  KEEP  : only the evidence left in the masked question (what the server sees as text)
  MASK  : only the masked spans
Prior P(dx) from train frequencies. Same option sets as the official MC.
Usage: python -I scripts/w7_local_nb.py --train <train.jsonl> --test <halfA.jsonl> [<halfB.jsonl> ...]
"""
import argparse
import collections
import json
import math
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    args = ap.parse_args()
    train = [json.loads(x) for x in open(args.train) if x.strip()]
    dx_c = collections.Counter(r["correct_answer"] for r in train)
    N = len(train)
    pres = collections.defaultdict(collections.Counter)
    for r in train:
        for e in set(r["symptoms"] + r["antecedents"]):
            pres[e][r["correct_answer"]] += 1
    vocab = sorted(pres)
    dxs = sorted(dx_c)
    logp = {(e, d): math.log((pres[e][d] + 1) / (dx_c[d] + 2)) for e in vocab for d in dxs}
    log1p = {(e, d): math.log(1 - (pres[e][d] + 1) / (dx_c[d] + 2)) for e in vocab for d in dxs}
    prior = {d: math.log((dx_c[d] + 1) / (N + len(dxs))) for d in dxs}
    base = {d: prior[d] + sum(log1p[(e, d)] for e in vocab) for d in dxs}

    def score(have, d):
        if d not in base:
            return -1e9
        return base[d] + sum(logp[(e, d)] - log1p[(e, d)] for e in have if e in pres)

    for tp in args.test:
        rows = [json.loads(x) for x in open(tp) if x.strip()]
        res = collections.Counter()
        for r in rows:
            views = {"ALL": set(r["symptoms"] + r["antecedents"]),
                     "KEEP": set(r["symptoms_remain"] + r["antecedents_remain"]),
                     "MASK": set(r["symptoms_mask"] + r["antecedents_mask"])}
            for v, have in views.items():
                sc = [score(have, o) for o in r["options"]]
                best = max(range(4), key=lambda j: sc[j])
                res[f"{v}_mc4"] += (r["options"][best] == r["correct_answer"] and sc.count(sc[best]) == 1)
                full = max(dxs, key=lambda d: score(have, d))
                res[f"{v}_49"] += full == r["correct_answer"]
        n = len(rows)
        print(f"{os.path.basename(tp):<24} n={n:4d}  " + "  ".join(
            f"{k}={100 * res[k] / n:5.1f}" for k in ("ALL_mc4", "KEEP_mc4", "MASK_mc4", "ALL_49", "KEEP_49")))


if __name__ == "__main__":
    main()
