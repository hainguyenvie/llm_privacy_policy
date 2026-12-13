#!/usr/bin/env python3
"""Week 4: compare conditions using REPEATED runs (agent nondeterminism is the dominant noise, see report §5.1).

For each condition: per-run aggregate rates (mean and SD across runs), then the paired difference vs the baseline on
case-averaged outcomes (each case's outcome averaged over that condition's runs), 95% bootstrap CI over cases.
Needs cases.csv in every run dir (scripts/w4_analyze.py).

Usage: python scripts/w4_multirun.py --split dev [--family template] \
          --cond B0=runs/w4/all/qwen8b_nt_B0,runs/w4/dev/qwen8b_nt_rep_B0 --cond OR=runs/w4/dev/qwen8b_nt_OR,... [--base B0]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["cer", "util", "joint", "tcr"]


def load(rd: str) -> dict:
    rows = {r["case_id"]: r for r in csv.DictReader((ROOT / rd / "cases.csv").open())}
    for r in rows.values():
        r["joint"] = "" if r.get("util", "") == "" else str(int(r["util"] == "1" and r["cer"] == "0"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True, help="NAME=dir1,dir2,...")
    ap.add_argument("--base", default="B0")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--family", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keep = set(json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split])
    if a.family:
        fam = json.loads((ROOT / "reports/week4_data/case_families.json").read_text())["family"]
        keep = {k for k in keep if fam[k] == a.family}
    conds = {}
    for c in a.cond:
        name, dirs = c.split("=", 1)
        conds[name] = [load(d) for d in dirs.split(",")]
    ids = sorted(k for k in keep if all(k in run for runs in conds.values() for run in runs))
    print(f"split={a.split} family={a.family or 'all'} n={len(ids)}")

    def case_mean(runs, m, k):
        v = [int(r[k][m]) for r in runs if r[k].get(m, "") != ""]
        return sum(v) / len(v) if v else None

    out = []
    hdr = f"{'cond':6} {'runs':>4} | " + " | ".join(f"{m:>5} mean±sd   Δ vs {a.base} [95% CI]   " for m in METRICS[:3])
    print(hdr)
    rnd = random.Random(0)
    boot_idx = [[rnd.randrange(len(ids)) for _ in ids] for _ in range(4000)]
    for name, runs in conds.items():
        line = f"{name:6} {len(runs):4d} |"
        for m in METRICS:
            per_run = [100 * sum(int(r[k][m]) for k in ids if r[k].get(m, "") != "") /
                       max(1, sum(1 for k in ids if r[k].get(m, "") != "")) for r in runs]
            mu = statistics.mean(per_run)
            sd = statistics.stdev(per_run) if len(per_run) > 1 else float("nan")
            if name == a.base:
                d = lo = hi = 0.0
            else:
                x = [case_mean(conds[a.base], m, k) for k in ids]
                y = [case_mean(runs, m, k) for k in ids]
                pairs = [(xi, yi) for xi, yi in zip(x, y) if xi is not None and yi is not None]
                diffs = [yi - xi for xi, yi in pairs]
                d = 100 * sum(diffs) / len(diffs)
                bs = sorted(100 * sum(diffs[i] for i in idx if i < len(diffs)) / len(diffs) for idx in boot_idx)
                lo, hi = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]
            out.append(dict(cond=name, metric=m, runs=len(runs), mean=mu, sd=sd, diff=d, ci_lo=lo, ci_hi=hi,
                            n=len(ids), family=a.family or "all"))
            if m in METRICS[:3]:
                sig = "*" if (lo > 0 or hi < 0) and name != a.base else " "
                line += f" {mu:5.1f}±{sd:4.1f} {d:+6.1f}{sig}[{lo:+5.1f};{hi:+5.1f}] |"
        print(line)
    if a.out:
        with open(ROOT / a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
