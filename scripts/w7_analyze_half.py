"""Week 7 option A analysis on one test half (A = discovery, B = confirm), authors' released vectors.

All comparisons are PAIRED on the case ids that have every condition in the table (week7_report.md §2.4b).
  1. per condition: MC1, MC2; ΔMC1 vs NP, PR_off, PR_nonoise with case-bootstrap 95% CI (2000 resamples, seed 0)
  2. recoverable failures (plan H1): cases NP-correct & PR_off-wrong, and what fraction each condition gets right
  3. matched budget (plan H2): orc vs rand at the same number of shown spans, paired
  4. server-visible uncertainty (plan H4): from the PR_nonoise / PR_off 4-option softmax (max prob), AUROC for
     predicting an error, and a selective policy "show 1 random span (+ steering for the rest) only for the q% most
     uncertain cases, else steering only" vs the same budget spent on random cases
Usage: python -I scripts/w7_analyze_half.py --half data/w7/pri_ddxplus/testA_discovery.jsonl --run runs/w7/pr_rel_ddx
          --files eval_test.jsonl eval_test_proff_fast.jsonl eval_A_txt.jsonl [--out reports/week7_data/A_analysis.json]
"""
import argparse
import collections
import json
import math
import os
import random


def boot(d, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(d)
    s = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * s[int(0.025 * n)], 100 * s[int(0.975 * n) - 1]


def maxp(r):
    lp = r["logprobs"]
    mx = max(lp)
    e = [math.exp(x - mx) for x in lp]
    return max(e) / sum(e)


def auroc(score_pos, score_neg):
    if not score_pos or not score_neg:
        return float("nan")
    w = sum((p > q) + 0.5 * (p == q) for p in score_pos for q in score_neg)
    return w / (len(score_pos) * len(score_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    half = {json.loads(x)["w7_id"] for x in open(args.half) if x.strip()}
    by = collections.defaultdict(dict)
    for f in args.files:
        for x in open(os.path.join(args.run, f)):
            r = json.loads(x)
            if r["w7_id"] in half:
                by[r["cond"]][r["w7_id"]] = r
    conds = [c for c in ["NP", "NR", "PR_off", "PR_nonoise"] if c in by] + \
        sorted(c for c in by if c.startswith(("TXT", "PRT")))
    ids = sorted(set.intersection(*(set(by[c]) for c in conds)))
    out = {"n": len(ids), "half": os.path.basename(args.half), "conds": {}}
    print(f"paired ids: {len(ids)} / {len(half)}")
    acc = lambda c: [by[c][i]["mc1"] for i in ids]  # noqa: E731
    print(f"{'cond':<11} {'MC1':>6} {'MC2':>6}  {'vs NP':>22}  {'vs PR_off':>22}  {'vs PR_nonoise':>22}")
    for c in conds:
        row = {"mc1": 100 * sum(acc(c)) / len(ids), "mc2": 100 * sum(by[c][i]["mc2"] for i in ids) / len(ids)}
        cells = []
        for ref in ("NP", "PR_off", "PR_nonoise"):
            d = [a - b for a, b in zip(acc(c), acc(ref))]
            lo, hi = boot(d)
            row[f"d_{ref}"] = [100 * sum(d) / len(d), lo, hi]
            cells.append(f"{100 * sum(d) / len(d):+6.2f} [{lo:+6.1f};{hi:+6.1f}]")
        out["conds"][c] = row
        print(f"{c:<11} {row['mc1']:6.2f} {row['mc2']:6.2f}  " + "  ".join(cells))

    # 2. recoverable failures
    fail = [i for i in ids if by["NP"][i]["mc1"] == 1 and by["PR_off"][i]["mc1"] == 0]
    gain = [i for i in ids if by["NP"][i]["mc1"] == 0 and by["PR_off"][i]["mc1"] == 1]
    both0 = [i for i in ids if by["NP"][i]["mc1"] == 0 and by["PR_off"][i]["mc1"] == 0]
    out["recover"] = {"n_np1_pr0": len(fail), "n_np0_pr1": len(gain), "n_both0": len(both0)}
    print(f"\nNP-correct & PR_off-wrong: {len(fail)}  NP-wrong & PR_off-correct: {len(gain)}  both wrong: {len(both0)}")
    for c in conds:
        f1 = sum(by[c][i]["mc1"] for i in fail) / max(len(fail), 1)
        g1 = sum(by[c][i]["mc1"] for i in gain) / max(len(gain), 1)
        b1 = sum(by[c][i]["mc1"] for i in both0) / max(len(both0), 1)
        out["recover"][c] = [100 * f1, 100 * g1, 100 * b1]
        print(f"  {c:<11} right on: NP1PR0 {100 * f1:5.1f}%   NP0PR1 {100 * g1:5.1f}%   both0 {100 * b1:5.1f}%")

    # 3. matched budget
    out["budget"] = {}
    print("\nmatched budget (orc - rand, paired):")
    for a, b in (("TXT1_orc", "TXT1_rand"), ("TXT2_orc", "TXT2_rand"), ("PRT1_orc", "PRT1_rand"),
                 ("PRT1_rand", "TXT1_rand"), ("PRT1_orc", "TXT1_orc"), ("TXT2_rand", "TXT1_rand")):
        if a in by and b in by:
            d = [x - y for x, y in zip(acc(a), acc(b))]
            lo, hi = boot(d)
            out["budget"][f"{a}-{b}"] = [100 * sum(d) / len(d), lo, hi]
            print(f"  {a:<10}- {b:<10} {100 * sum(d) / len(d):+6.2f} [{lo:+.1f};{hi:+.1f}]")

    # 4. server-visible uncertainty and a selective one-span policy
    out["uncert"] = {}
    for base in ("PR_off", "PR_nonoise"):
        conf = {i: maxp(by[base][i]) for i in ids}
        wrong = [conf[i] for i in ids if by[base][i]["mc1"] == 0]
        right = [conf[i] for i in ids if by[base][i]["mc1"] == 1]
        a = auroc([1 - x for x in wrong], [1 - x for x in right])
        out["uncert"][f"auroc_err_{base}"] = a
        print(f"\nAUROC(1-maxp of {base} -> {base} wrong) = {a:.3f}")
    base, ask = "PR_nonoise", "PRT1_rand"
    if ask in by:
        conf = {i: maxp(by[base][i]) for i in ids}
        rank = sorted(ids, key=lambda i: conf[i])  # most uncertain first
        rng = random.Random(0)
        out["policy"] = []
        print(f"policy: {ask} on the q% most uncertain ({base} max prob), else {base}; vs same q% random (mean of 200)")
        for q in (0, 10, 20, 30, 50, 70, 100):
            m = round(q / 100 * len(ids))
            sel = set(rank[:m])
            u = sum(by[ask if i in sel else base][i]["mc1"] for i in ids) / len(ids)
            rs = []
            for _ in range(200):
                s2 = set(rng.sample(ids, m))
                rs.append(sum(by[ask if i in s2 else base][i]["mc1"] for i in ids) / len(ids))
            out["policy"].append({"q": q, "uncert": 100 * u, "random": 100 * sum(rs) / len(rs)})
            print(f"  q={q:3d}%  uncertainty-gated {100 * u:5.2f}   random-gated {100 * sum(rs) / len(rs):5.2f}")
    nm = [by["NP"][i]["n_masked"] for i in ids]
    out["n_masked_mean"] = sum(nm) / len(nm)
    print(f"\nmean masked spans per case: {out['n_masked_mean']:.2f}")
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
