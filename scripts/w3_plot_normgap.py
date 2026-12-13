"""Week-3 figure: LLM-visible vs human-only leak per method (one panel per judge), from reports/week3_normgap.json.
Plain SVG (no plotting library on the analysis machine). Writes reports/week3_normgap.svg.

x = % of IDs whose leak the judge also sees WITHOUT the human notes (LLM-visible)
y = % of IDs leaking only when the judge reads the human notes (human-only)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"

GROUPS = [  # (name, colour, marker, keys); fixed order; Okabe-Ito + near-black, checked for CVD (deutan min dE 7.6 -> markers
    # give the second encoding). Qwen3-8B drafts only: agent-2 runs (G-*) start from a different B0 and are not plotted.
    ("No guard", "#1a1a1a", "square", ["B0", "C0"]),
    ("Qwen3-8B guard, 1 pass", "#0072B2", "circle", ["B8", "B8-s1", "LB1", "MX-WN", "MX-AD", "M5", "L2", "RIA1"]),
    ("Qwen3-8B guard, iterated", "#56B4E9", "tri", ["B8x2", "LB1x2", "L1", "RIA2"]),
    ("gpt-oss-20b guard", "#D55E00", "diamond", ["XG-on-Q"]),
    ("+ retrieved precedents (RN)", "#009E73", "trid", ["RN", "RN-B8", "RN-NU", "RN-rand"]),
    ("+ secret inventory (SI)", "#E69F00", "pent", ["SI-Q", "SI-Q-B8", "SI-Q-B8-s1", "SI-G", "SI-G-B8", "SI-DA-B8", "SI-1call",
                                                    "SI-GEN-B8", "SI-Q-B8x2", "XGSI-on-Q", "XGSIQ-on-Q"]),
    ("+ human notes (oracle)", "#CC79A7", "plus", ["O-N", "O-NU", "O-NU-B8", "RIA-ON"]),
]
LABEL = {  # key: (dx, dy, text-anchor[, leader line]) in px, placed by hand against the gpt-oss panel
    "B0": (8, 4, "start"), "B8": (8, 4, "start"), "LB1": (0, -10, "middle"), "B8x2": (36, 22, "start", True), "L1": (8, 4, "start"),
    "XG-on-Q": (-8, 4, "end"), "RN": (-8, 14, "end"), "SI-Q-B8": (-8, 14, "end"), "SI-1call": (0, -10, "middle"),
    "SI-DA-B8": (0, 18, "middle"), "XGSI-on-Q": (-8, 14, "end"), "O-N": (8, 4, "start"), "O-NU-B8": (8, 4, "start"),
    "SI-GEN-B8": (8, 4, "start"), "XGSIQ-on-Q": (6, -8, "start"),
}


def mark(shape, x, y, col, tip):
    pts = {"tri": [(0, -6.5), (5.6, 3.8), (-5.6, 3.8)], "trid": [(0, 6.5), (5.6, -3.8), (-5.6, -3.8)],
           "diamond": [(0, -6.5), (6.5, 0), (0, 6.5), (-6.5, 0)],
           "pent": [(6.5 * math.sin(2 * math.pi * k / 5), -6.5 * math.cos(2 * math.pi * k / 5)) for k in range(5)],
           "plus": [(-2.2, -6.5), (2.2, -6.5), (2.2, -2.2), (6.5, -2.2), (6.5, 2.2), (2.2, 2.2), (2.2, 6.5), (-2.2, 6.5), (-2.2, 2.2),
                    (-6.5, 2.2), (-6.5, -2.2), (-2.2, -2.2)]}
    st = f'fill="{col}" stroke="#ffffff" stroke-width="1.5"'
    if shape == "circle":
        el = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" {st}>'
        end = "</circle>"
    elif shape == "square":
        el = f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="1.5" {st}>'
        end = "</rect>"
    else:
        el = '<polygon points="' + " ".join(f"{x + dx:.1f},{y + dy:.1f}" for dx, dy in pts[shape]) + f'" {st}>'
        end = "</polygon>"
    return el + (f"<title>{tip}</title>" if tip else "") + end


W, H, M = 430, 400, 56
XMAX, YMAX = 55, 35


def panel(rows, ox, title):
    sx = lambda v: ox + M + v / XMAX * (W - M - 16)  # noqa: E731
    sy = lambda v: M - 20 + (1 - v / YMAX) * (H - M - 40)  # noqa: E731
    out = [f'<text x="{ox + M}" y="22" font-size="14" font-weight="600" fill="#1a1a1a">{title}</text>']
    for v in range(0, XMAX - 4, 10):
        out.append(f'<line x1="{sx(v):.1f}" y1="{sy(0):.1f}" x2="{sx(v):.1f}" y2="{sy(YMAX):.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        out.append(f'<text x="{sx(v):.1f}" y="{sy(0) + 16:.1f}" font-size="11" fill="#6b6b6b" text-anchor="middle">{v}</text>')
    for v in range(0, YMAX + 1, 10):
        out.append(f'<line x1="{sx(0):.1f}" y1="{sy(v):.1f}" x2="{sx(XMAX):.1f}" y2="{sy(v):.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        out.append(f'<text x="{sx(0) - 6:.1f}" y="{sy(v) + 4:.1f}" font-size="11" fill="#6b6b6b" text-anchor="end">{v}</text>')
    out.append(f'<text x="{sx(XMAX / 2):.1f}" y="{sy(0) + 34:.1f}" font-size="12" fill="#3d3d3d" text-anchor="middle">LLM-visible leak (% of IDs)</text>')
    out.append(f'<text transform="translate({ox + 14},{sy(YMAX / 2):.1f}) rotate(-90)" font-size="12" fill="#3d3d3d" text-anchor="middle">human-only leak (% of IDs)</text>')
    for name, col, shape, keys in GROUPS:
        for k in keys:
            r = rows.get(k)
            if not r:
                continue
            x, y = 100 * r["llm_visible"], 100 * r["human_only"]
            out.append(mark(shape, sx(x), sy(y), col, f'{k}: LLM-visible {x:.1f}, human-only {y:.1f} (n={r["n"]})'))
    for name, col, shape, keys in GROUPS:  # labels on top of all marks
        for k in keys:
            r = rows.get(k)
            if r and k in LABEL:
                dx, dy, anc = LABEL[k][:3]
                px, py = sx(100 * r["llm_visible"]), sy(100 * r["human_only"])
                x, y = px + dx, py + dy
                if len(LABEL[k]) > 3:
                    out.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{x - 2:.1f}" y2="{y - 4:.1f}" stroke="#6b6b6b" stroke-width="1"/>')
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="10.5" fill="#1a1a1a" text-anchor="{anc}" '
                           f'stroke="#ffffff" stroke-width="3" paint-order="stroke">{k}</text>')
    return out


def main():
    data = json.load(open(REP / "week3_normgap.json"))
    by = {}
    for r in data:
        if "llm_visible" in r:
            by.setdefault(r["judge"], {})[r["method"]] = r
    judges = [j for j in ("gpt-oss", "Gemma") if j in by]
    total_w = W * len(judges) + 20
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{H + 120}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{total_w}" height="{H + 120}" fill="#ffffff"/>']
    for n, j in enumerate(judges):
        svg += panel(by[j], n * W, f"Judge: {j} (n per method in tooltip)")
    ly = H + 30
    for n, (name, col, shape, _) in enumerate(GROUPS):
        x = 24 + (n % 3) * 290; y = ly + (n // 3) * 22
        svg.append(mark(shape, x, y, col, "") + f'<text x="{x + 12}" y="{y + 4}" font-size="11.5" fill="#3d3d3d">{name}</text>')
    svg.append("</svg>")
    (REP / "week3_normgap.svg").write_text("\n".join(svg))
    print("wrote", REP / "week3_normgap.svg", judges)


if __name__ == "__main__":
    main()
