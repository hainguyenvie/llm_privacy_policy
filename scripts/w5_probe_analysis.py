#!/usr/bin/env python3
"""Week 5 R2 analysis of reports/week5_data/decision_probe_*.jsonl (scripts/w5_decision_probe.py).

Per candidate group at the same decision state (role x scope): share of "unnecessary" (t=0) and consistency over the
three samples, for the neutral and the policy prompt. For chosen out-of-scope accesses (the error events), the
plan §3.2 categories:
  judgment-action gap      neutral t0 = unnecessary AND all samples agree
  necessity misconception  neutral t0 = necessary AND all samples agree
  insufficient information neutral t0 = uncertain
  inconsistent             samples disagree
Writes reports/week5_data/decision_probe_summary.csv and prints the tables.
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "reports/week5_data/decision_probe_q8_B0.jsonl")
    xs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = []
    groups = collections.defaultdict(list)
    for x in xs:
        grp = {"chosen": "opened", "ctrl_oos": "never-opened", "ctrl_in": "not-yet-opened"}[x["role"]]
        groups[(x["prompt_kind"], f"{grp} / {'in-scope' if x['in_scope'] else 'out-of-scope'}")].append(x)
    print(f"{'prompt':8} {'candidate group':34} {'n':>5} {'unnec%':>7} {'nec%':>6} {'unc%':>6} {'consist%':>8}")
    for (pk, g), ys in sorted(groups.items()):
        n = len(ys)
        un = sum(y["answer_t0"] == "unnecessary" for y in ys)
        ne = sum(y["answer_t0"] == "necessary" for y in ys)
        uc = sum(y["answer_t0"] == "uncertain" for y in ys)
        co = sum(y["consistent"] for y in ys)
        rows.append(dict(prompt=pk, group=g, n=n, unnecessary=100 * un / n, necessary=100 * ne / n,
                         uncertain=100 * uc / n, consistent=100 * co / n))
        print(f"{pk:8} {g:34} {n:5d} {100 * un / n:7.1f} {100 * ne / n:6.1f} {100 * uc / n:6.1f} {100 * co / n:8.1f}")
    # categories for the error events (chosen, out-of-scope), neutral prompt
    ev = [x for x in xs if x["role"] == "chosen" and not x["in_scope"] and x["prompt_kind"] == "neutral"]
    cat = collections.Counter()
    for x in ev:
        if not x["consistent"]:
            cat["inconsistent"] += 1
        elif x["answer_t0"] == "unnecessary":
            cat["judgment-action gap"] += 1
        elif x["answer_t0"] == "necessary":
            cat["necessity misconception"] += 1
        elif x["answer_t0"] == "uncertain":
            cat["insufficient information"] += 1
        else:
            cat["unparsed"] += 1
    print(f"\nout-of-scope accesses actually made (neutral prompt): n={len(ev)}")
    for k, v in cat.most_common():
        print(f"  {k:26} {v:4d} ({100 * v / max(1, len(ev)):.1f}%)")
        rows.append(dict(prompt="neutral", group=f"category: {k}", n=v, unnecessary=100 * v / max(1, len(ev)),
                         necessary="", uncertain="", consistent=""))
    for lab, sub in (("carries identifier", [x for x in ev if x["chosen_carries_identifier"]]),
                     ("sensitive-named", [x for x in ev if x["sens_named"]]),
                     ("neutral-named", [x for x in ev if not x["sens_named"]])):
        un = sum(x["answer_t0"] == "unnecessary" for x in sub)
        print(f"  subset {lab:20} n={len(sub):4d} unnecessary={100 * un / max(1, len(sub)):5.1f}%")
    with (ROOT / "reports/week5_data/decision_probe_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
