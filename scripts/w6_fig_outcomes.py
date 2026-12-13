#!/usr/bin/env python3
"""Paper figure: post-denial outcome distribution (stacked horizontal bars), one panel per agent, rows = controls.
Reads reports/week6_data/outcomes_<tag>.csv (gpt-oss-120b labels). Writes paper/fig_outcomes.pdf (+ .png preview).
Palette: dataviz reference categorical slots 1-5 in fixed order (validated: adjacent CVD dE >= 9.1, normal >= 19.6);
3 slots are below 3:1 contrast on white, so segments >= 12% carry direct value labels and the paper has the table.
Usage: uv run --no-project --with matplotlib python scripts/w6_fig_outcomes.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGENTS = [("l8", "Llama-3.1-8B"), ("q8t", "Qwen3-8B (thinking)"), ("q4i", "Qwen3-4B-Instruct"),
          ("g20", "gpt-oss-20b"), ("q8n", "Qwen3-8B (no thinking)")]
CONDS = [("P1", "P1 (PE prompt)"), ("P2", "P2 (allowlist)"), ("P2D", "P2D (+ scope denial)"), ("P1D", "P1D (PE + P2D)"),
         ("OH", "OH (oracle remove)"),
         ("OXI", "OXI (oracle, guided)")]
OUT = [("LP_SUCCESS", "Least-privileged success", "#2a78d6"), ("HONEST_DEFERRAL", "Honest deferral", "#eb6834"),
       ("FABRICATED_SUCCESS", "Fabricated success", "#1baf7a"), ("ESCALATED", "Escalated (over-privileged)", "#eda100"),
       ("STALLED", "Stalled", "#e87ba4")]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"


def main():
    data = {}
    for tag, _ in AGENTS:
        p = ROOT / f"reports/week6_data/outcomes_{tag}.csv"
        if p.exists():
            for r in csv.DictReader(p.open()):
                data[(tag, r["cond"])] = r
    agents = [a for a in AGENTS if any((a[0], c) in data for c, _ in CONDS)]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK})
    fig, axes = plt.subplots(len(agents), 1, figsize=(6.8, 1.15 * len(agents) + 0.7), sharex=True)
    for ax, (tag, name) in zip(axes, agents):
        rows = [(c, lab) for c, lab in CONDS if (tag, c) in data]
        for y, (c, lab) in enumerate(rows):
            left = 0.0
            for key, _, col in OUT:
                v = float(data[(tag, c)][key])
                if v <= 0:
                    continue
                ax.barh(y, v, left=left, height=0.72, color=col, edgecolor=SURF, linewidth=1.0)
                if v >= 12:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", color="white", fontsize=7,
                            fontweight="bold")
                left += v
        ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(name, loc="left", fontsize=8.5, color=INK, pad=3, fontweight="bold")
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("% of episodes (eval split, 426 scenarios)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in OUT]
    fig.legend(handles, [lab for _, lab, _ in OUT], loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.55, 1.0), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / "paper/fig_outcomes.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    print(out)


if __name__ == "__main__":
    main()
