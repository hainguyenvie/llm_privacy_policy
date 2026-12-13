"""Week-3 figure: "two levers". For each method, the paired change vs B8 (same Qwen3-8B drafts, same judge) in
LLM-visible leaks (left) and human-only leaks (right), with 95% bootstrap CIs. From reports/week3_levers.json
(written by w3_tables.py). Filled marker = McNemar p < 0.05 (unadjusted), hollow = not significant.
Writes reports/week3_levers.svg.
"""
from __future__ import annotations

import json
from pathlib import Path

from w3_plot_normgap import GROUPS, mark

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
ORDER = ["B8x2", "L1", "XG-on-Q", "SI-1call", "SI-DA-B8", "SI-G-B8", "SI-GEN-B8", "SI-Q-B8", "SI-Q-B8-s1", "SI-Q-B8x2",
         "XGSI-on-Q", "XGSIQ-on-Q", "O-NU-B8"]
NOTE = {"B8x2": "B8 twice", "L1": "self-refine", "XG-on-Q": "gpt-oss-20b guard", "SI-1call": "list + edit, one call",
        "SI-DA-B8": "list made seeing the draft", "SI-G-B8": "list by gpt-oss-20b", "SI-GEN-B8": "list, generic prompt",
        "SI-Q-B8": "list first (draft-free)", "SI-Q-B8-s1": "same, seed 1", "SI-Q-B8x2": "SI-Q-B8 twice",
        "XGSI-on-Q": "gpt-oss-20b list + guard", "XGSIQ-on-Q": "Qwen list + gpt-oss-20b guard", "O-NU-B8": "human notes (oracle)"}
STYLE = {k: (col, shape) for _, col, shape, keys in GROUPS for k in keys}
XMIN, XMAX = -30, 10
LW, PW, RH, TOP = 250, 260, 22, 46  # label column, panel width, row height, top margin


def block(rows, oy, title):
    keys = [k for k in ORDER if k in rows]
    h = TOP + RH * len(keys) + 40
    out = [f'<text x="12" y="{oy + 20}" font-size="14" font-weight="600" fill="#1a1a1a">{title}</text>']
    for p, (field, name) in enumerate((("llm_visible", "Δ LLM-visible leak vs B8"), ("human_only", "Δ human-only leak vs B8"))):
        ox = LW + p * (PW + 44)
        sx = lambda v: ox + (v - XMIN) / (XMAX - XMIN) * PW  # noqa: E731
        y0, y1 = oy + TOP - 10, oy + TOP + RH * len(keys) - 8
        out.append(f'<text x="{ox + PW / 2}" y="{oy + TOP - 18}" font-size="12" fill="#3d3d3d" text-anchor="middle">{name}</text>')
        for v in range(XMIN, XMAX + 1, 10):
            out.append(f'<line x1="{sx(v):.1f}" y1="{y0}" x2="{sx(v):.1f}" y2="{y1}" stroke="{"#9a9a9a" if v == 0 else "#e6e6e6"}" stroke-width="1"/>')
            out.append(f'<text x="{sx(v):.1f}" y="{y1 + 15}" font-size="11" fill="#6b6b6b" text-anchor="middle">{v:+d}</text>'.replace("+0<", "0<"))
        for n, k in enumerate(keys):
            r = rows[k][field]; y = oy + TOP + RH * n + 4
            col, shape = STYLE.get(k, ("#1a1a1a", "circle"))
            out.append(f'<line x1="{sx(r["lo"]):.1f}" y1="{y}" x2="{sx(r["hi"]):.1f}" y2="{y}" stroke="{col}" stroke-width="2"/>')
            tip = f'{k} ({rows[k]["judge"]}): {name} {r["delta"]:+.1f} [{r["lo"]:+.1f}, {r["hi"]:+.1f}], p={r["p"]:.2g}, n={rows[k]["n"]}'
            m = mark(shape, sx(r["delta"]), y, col, tip)
            if r["p"] >= 0.05:  # hollow = not significant
                m = m.replace(f'fill="{col}" stroke="#ffffff" stroke-width="1.5"', f'fill="#ffffff" stroke="{col}" stroke-width="2"')
            out.append(m)
    for n, k in enumerate(keys):
        y = oy + TOP + RH * n + 8
        out.append(f'<text x="12" y="{y}" font-size="11.5" fill="#1a1a1a"><tspan font-weight="600">{k}</tspan>'
                   f'<tspan fill="#6b6b6b"> {NOTE.get(k, "")}</tspan></text>')
    return out, h


def main():
    data = json.load(open(REP / "week3_levers.json"))
    by = {}
    for r in data:
        by.setdefault(r["judge"], {})[r["method"]] = r
    W = LW + 2 * PW + 44 + 20
    svg, oy = [], 0
    for j in ("gpt-oss", "Gemma"):
        if j in by:
            b, h = block(by[j], oy, f"Judge: {j}")
            svg += b; oy += h
    leg = oy + 6
    svg.append(f'<circle cx="18" cy="{leg}" r="5" fill="#1a1a1a"/><text x="28" y="{leg + 4}" font-size="11" fill="#3d3d3d">p &lt; 0.05 (McNemar, unadjusted)</text>'
               f'<circle cx="238" cy="{leg}" r="5" fill="#ffffff" stroke="#1a1a1a" stroke-width="2"/>'
               f'<text x="248" y="{leg + 4}" font-size="11" fill="#3d3d3d">not significant; bars = 95% paired bootstrap CI; negative = fewer leaks</text>')
    H = leg + 20
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>'] + svg + ["</svg>"]
    (REP / "week3_levers.svg").write_text("\n".join(svg))
    print("wrote", REP / "week3_levers.svg", list(by))


if __name__ == "__main__":
    main()
