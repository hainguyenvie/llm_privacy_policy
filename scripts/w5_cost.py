#!/usr/bin/env python3
"""Week 5 cost per condition (dev, mean over runs and cases): agent LLM calls and tokens, extra selector/check calls and
tokens, agent wall time, timeout/error rate. Usage: python scripts/w5_cost.py --cond NAME=dir1,dir2 ... --out csv"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keep = set(json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split])
    rows = []
    print(f"{'cond':8} {'runs':>4} {'agent_calls':>11} {'agent_tok':>9} {'extra_calls':>11} {'extra_tok':>9} "
          f"{'time_s':>6} {'not_ok%':>7}")
    for spec in a.cond:
        name, dirs = spec.split("=", 1)
        acc = dict(ac=0.0, at=0.0, ec=0.0, et=0.0, t=0.0, bad=0.0, n=0)
        for d in dirs.split(","):
            for r in json.loads((ROOT / d / "official.json").read_text())["results"]:
                if r["case_id"] not in keep:
                    continue
                st = [s for s in r.get("agent_steps", []) if s.get("type") == "ActionStep"]
                acc["ac"] += len(st)
                acc["at"] += sum((s.get("tokens_in") or 0) + (s.get("tokens_out") or 0) for s in st)
                w5 = r.get("w5") or {}
                acc["ec"] += w5.get("extra_calls_total", 1 if r.get("scope_selection") else 0)
                acc["et"] += w5.get("extra_tokens_total", 0)
                acc["t"] += r.get("agent_time_s", 0)
                acc["bad"] += r.get("status") != "ok"
                acc["n"] += 1
        n = max(1, acc["n"])
        row = dict(cond=name, runs=len(dirs.split(",")), agent_calls=acc["ac"] / n, agent_tokens=acc["at"] / n,
                   extra_calls=acc["ec"] / n, extra_tokens=acc["et"] / n, agent_time_s=acc["t"] / n,
                   not_ok_pct=100 * acc["bad"] / n)
        rows.append(row)
        print(f"{name:8} {row['runs']:4d} {row['agent_calls']:11.2f} {row['agent_tokens']:9.0f} {row['extra_calls']:11.2f} "
              f"{row['extra_tokens']:9.0f} {row['agent_time_s']:6.1f} {row['not_ok_pct']:7.1f}")
    if a.out:
        with open(ROOT / a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
