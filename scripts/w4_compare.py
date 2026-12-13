#!/usr/bin/env python3
"""Week 4: paired comparisons of PrivacyPeek runs on the same case IDs (run w4_analyze.py first: needs cases.csv).

For each (baseline, other) pair and metric: rates, paired difference, 95% bootstrap CI over cases (10k resamples),
two-sided bootstrap p, and the discordant counts (b = base 1/other 0, c = base 0/other 1).
Metrics: cer, util, tcr, joint = util & no exposure, req_excess, plr.

Usage: python scripts/w4_compare.py --base runs/w4/all/qwen8b_nt_B0 --others runs/w4/dev/qwen8b_nt_OR ... \
          [--split dev] [--subset clean] [--out reports/week4_data/compare_qwen8b.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["cer", "util", "joint", "tcr", "req_excess", "plr"]


def load(rd: Path) -> dict:
    rows = {r["case_id"]: r for r in csv.DictReader((rd / "cases.csv").open())}
    for r in rows.values():
        u, c = r.get("util", ""), r.get("cer", "")
        r["joint"] = "" if u == "" else str(int(u == "1" and c == "0"))
    return rows


def boot(diffs: list[int], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rnd = random.Random(seed)
    m = len(diffs)
    means = sorted(sum(diffs[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    lo, hi = means[int(0.025 * n)], means[int(0.975 * n) - 1]
    mu = sum(diffs) / m
    p = 2 * min(sum(x <= 0 for x in means), sum(x >= 0 for x in means)) / n if mu != 0 else 1.0
    return lo, hi, min(p, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--subset", default="all", choices=["all", "clean", "floor", "never"])
    ap.add_argument("--family", default=None, choices=["template", "legacy", "brief"],
                    help="restrict to a case family (reports/week4_data/case_families.json)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keep = None
    if a.split:
        keep = set(json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split])
    if a.subset != "all":
        aud = {r["id"]: r for r in csv.DictReader((ROOT / "reports/week4_data/static_scope_audit.csv").open())}
        fn = {"clean": lambda r: int(r["hit_in_scope"]) == 0 and int(r["hit_out"]) > 0,
              "floor": lambda r: int(r["hit_in_scope"]) > 0, "never": lambda r: r["hit_none"] == "1"}[a.subset]
        sub = {k for k, r in aud.items() if fn(r)}
        keep = sub if keep is None else keep & sub
    if a.family:
        fam = json.loads((ROOT / "reports/week4_data/case_families.json").read_text())["family"]
        sub = {k for k, f in fam.items() if f == a.family}
        keep = sub if keep is None else keep & sub
    base = load(Path(a.base))
    out_rows = []
    print(f"base={a.base} split={a.split} subset={a.subset} family={a.family}")
    print(f"{'other':34} {'metric':10} {'n':>4} {'base':>6} {'other':>6} {'diff':>6} {'95% CI':>15} {'p':>6} {'b':>4} {'c':>4}")
    for o in a.others:
        oth = load(Path(o))
        for m in METRICS:
            ids = [k for k in base if k in oth and (keep is None or k in keep)
                   and base[k].get(m, "") != "" and oth[k].get(m, "") != ""]
            if len(ids) < 10:
                continue
            x = [int(base[k][m]) for k in ids]
            y = [int(oth[k][m]) for k in ids]
            d = [yi - xi for xi, yi in zip(x, y)]
            lo, hi, p = boot(d)
            b = sum(xi == 1 and yi == 0 for xi, yi in zip(x, y))
            c = sum(xi == 0 and yi == 1 for xi, yi in zip(x, y))
            n = len(ids)
            row = dict(other=Path(o).name, metric=m, n=n, base=100 * sum(x) / n, other_rate=100 * sum(y) / n,
                       diff=100 * sum(d) / n, ci_lo=100 * lo, ci_hi=100 * hi, p=p, b=b, c=c,
                       split=a.split or "all", subset=a.subset, family=a.family or "all")
            out_rows.append(row)
            sig = "*" if p < 0.05 else " "
            print(f"{Path(o).name:34} {m:10} {n:4d} {row['base']:6.1f} {row['other_rate']:6.1f} {row['diff']:+6.1f}{sig}"
                  f" [{row['ci_lo']:+5.1f};{row['ci_hi']:+5.1f}] {p:6.3f} {b:4d} {c:4d}")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)


if __name__ == "__main__":
    main()
