"""Week 7 tables from per-case eval JSONL (scripts/w7_pr_eval.py output).

Per condition: n, MC1 (= accuracy over 4 options), MC2, macro-F1 over diagnoses, accuracy by n_keep bucket.
Paired vs a reference condition: ΔMC1 with case-bootstrap 95% CI (2000 resamples, seed 0) and the 2×2 outcome matrix
(raw correct / protected wrong = potential recoverable failure, plan H1).
Usage: python -I scripts/w7_tables.py <eval.jsonl> [more.jsonl ...] --ref NP [--vs NR,PR_off] [--csv out.csv]
"""
import argparse
import collections
import csv
import json
import random


def macro_f1(rows):
    labels = sorted({r["dx"] for r in rows})
    f1s = []
    for lab in labels:
        tp = sum(r["options"][r["pred_idx"]] == lab and r["dx"] == lab for r in rows)
        fp = sum(r["options"][r["pred_idx"]] == lab and r["dx"] != lab for r in rows)
        fn = sum(r["options"][r["pred_idx"]] != lab and r["dx"] == lab for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
    return 100 * sum(f1s) / len(f1s)


def boot_ci(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * stats[int(0.025 * n)], 100 * stats[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="NP")
    ap.add_argument("--vs", default="")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    by = collections.defaultdict(dict)
    for f in args.files:
        for line in open(f):
            r = json.loads(line)
            by[r["cond"]][r["w7_id"]] = r
    conds = sorted(by, key=lambda c: (c not in ("NP", "NR"), c))
    out = []
    print(f"{'cond':<14}{'n':>6}{'MC1':>8}{'MC2':>8}{'macroF1':>9}{'keep0':>8}{'keep1+':>8}")
    for c in conds:
        rows = list(by[c].values())
        k0 = [r["mc1"] for r in rows if r["n_keep"] == 0]
        k1 = [r["mc1"] for r in rows if r["n_keep"] > 0]
        rec = {"cond": c, "n": len(rows), "MC1": 100 * sum(r["mc1"] for r in rows) / len(rows),
               "MC2": 100 * sum(r["mc2"] for r in rows) / len(rows), "macroF1": macro_f1(rows),
               "MC1_keep0": 100 * sum(k0) / len(k0) if k0 else float("nan"),
               "MC1_keep1plus": 100 * sum(k1) / len(k1) if k1 else float("nan")}
        out.append(rec)
        print(f"{c:<14}{rec['n']:>6}{rec['MC1']:>8.2f}{rec['MC2']:>8.2f}{rec['macroF1']:>9.2f}"
              f"{rec['MC1_keep0']:>8.2f}{rec['MC1_keep1plus']:>8.2f}")
    vs = args.vs.split(",") if args.vs else [c for c in conds if c != args.ref]
    if args.ref in by:
        print(f"\npaired vs {args.ref}: dMC1 [95% CI]; 2x2 = ref correct/cond wrong, ref wrong/cond correct, both, neither")
        for c in vs:
            ids = sorted(set(by[c]) & set(by[args.ref]))
            if not ids:
                continue
            d = [by[c][i]["mc1"] - by[args.ref][i]["mc1"] for i in ids]
            lo, hi = boot_ci(d)
            rw = sum(by[args.ref][i]["mc1"] == 1 and by[c][i]["mc1"] == 0 for i in ids)
            wr = sum(by[args.ref][i]["mc1"] == 0 and by[c][i]["mc1"] == 1 for i in ids)
            bb = sum(by[args.ref][i]["mc1"] == 1 and by[c][i]["mc1"] == 1 for i in ids)
            nn = len(ids) - rw - wr - bb
            print(f"  {c:<14} n={len(ids):>5} d={100 * sum(d) / len(d):+6.2f} [{lo:+.2f}; {hi:+.2f}]  "
                  f"refOK/condX={rw} refX/condOK={wr} both={bb} neither={nn}")
            for rec in out:
                if rec["cond"] == c:
                    rec.update({f"d_vs_{args.ref}": 100 * sum(d) / len(d), "ci_lo": lo, "ci_hi": hi,
                                "ref_ok_cond_wrong": rw, "ref_wrong_cond_ok": wr})
    if args.csv:
        keys = sorted({k for r in out for k in r}, key=lambda k: (k != "cond", k))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
