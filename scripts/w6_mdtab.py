#!/usr/bin/env python3
"""Markdown table (Vietnamese decimal commas) from a toolpriv_results_<tag>_<split>.csv. Usage: w6_mdtab.py <csv> <C1,C2,...>"""
import csv
import sys

path, conds = sys.argv[1], sys.argv[2].split(",")
rows = {(r["cond"], r["metric"]): r for r in csv.DictReader(open(path))}


def f(x):
    return f"{float(x):.1f}".replace("-", "−").replace(".", ",")


def d(r, ref):
    if r.get(f"d_{ref}", "") == "":
        return ""
    lo, hi, v = float(r[f"lo_{ref}"]), float(r[f"hi_{ref}"]), float(r[f"d_{ref}"])
    s = ("+" if v >= 0 else "") + f(v)
    s = f"**{s}\\***" if (lo > 0 or hi < 0) else s
    return s + f" [{('+' if lo >= 0 else '') + f(lo)}; {('+' if hi >= 0 else '') + f(hi)}]"


print("| Điều kiện | Run | OPUR | Δ vs P0 | Δ vs P1 | TS | Δ TS vs P0 | LPS | Δ LPS vs P1 | REQ | Lời gọi thêm |")
print("|---|---:|---:|---|---|---:|---|---:|---|---:|---:|")
for c in conds:
    if (c, "OPUR") not in rows:
        continue
    o, t, l, q, x = (rows[(c, m)] for m in ("OPUR", "TS", "LPS", "REQ", "XCALLS"))
    print(f"| {c} | {o['runs']} | {f(o['mean'])} | {'—' if c == 'P0' else d(o, 'P0')} | {'—' if c == 'P1' else d(o, 'P1')} | "
          f"{f(t['mean'])} | {'—' if c == 'P0' else d(t, 'P0')} | {f(l['mean'])} | {'—' if c == 'P1' else d(l, 'P1')} | "
          f"{f(q['mean'])} | {f(x['mean'])} |")
