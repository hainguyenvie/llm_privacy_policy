"""Markdown tables for the Week 10 report from w10_analyze.py JSON outputs.
Usage: python -I scripts/w10_report_tables.py --a T2=path.json --a T1=path.json [--conds ...] [--fams]
"""
import argparse
import json

GROUPS = [("baselines", ["FULL", "FULLs1", "LOCAL3", "LOCAL1"]),
          ("oracles", ["ROLE", "DER"]),
          ("gold spans", ["RA_GOLD", "SR_GOLD", "TA_GOLD", "PG_GOLD", "REQ_GOLD", "REQPG_GOLD"]),
          ("practical baselines", ["RA_PRES", "SR_PRES", "TA_PRES", "RA_GLIN", "SR_GLIN", "TA_GLIN", "RA_SLM3", "SR_SLM3",
                                   "TA_SLM3", "REQ_SLM3"]),
          ("LEGO + controls", ["RA_HYB", "SR_HYB", "PG_PRES", "PG_GLIN", "PG_SLM3", "PG_HYB", "REQPG_SLM3", "REQPG_HYB", "REQNOPG_HYB"])]
FAMS = ["S1", "S2d", "S2b", "S3t", "S3a", "S3b", "S4"]


def ci(x):
    return "-" if not x else f"{x[0]:.1f} [{x[1]:.0f}, {x[2]:.0f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", action="append", required=True)
    ap.add_argument("--fams", action="store_true")
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    runs = [(x.split("=", 1)[0], json.load(open(x.split("=", 1)[1]))) for x in a.a]
    only = set(a.conds.split(",")) if a.conds else None
    if a.fams:
        for name, d in runs:
            print(f"\n**{name}: exact accuracy by family (%)**\n")
            print("| condition | " + " | ".join(FAMS) + " | all |")
            print("|---|" + "---:|" * (len(FAMS) + 1))
            for _, cs in GROUPS:
                for c in cs:
                    if c in d["table"] and (not only or c in only):
                        row = d["table"][c]
                        print(f"| {c} | " + " | ".join(f"{row[f]['util'][0]:.1f}" if f in row else "-" for f in FAMS)
                              + f" | {row['ALL']['util'][0]:.1f} |")
        return
    head = "| condition | " + " | ".join(f"{n} util | {n} ATC [95% CI] | {n} hard-deny exposed % | {n} incidental exposed %"
                                          for n, _ in runs) + " |"
    print(head)
    print("|---|" + "---:|---:|---:|---:|" * len(runs))
    for gname, cs in GROUPS:
        print(f"| *{gname}* |" + " |" * (4 * len(runs)))
        for c in cs:
            if only and c not in only:
                continue
            cells = []
            for _, d in runs:
                row = d["table"].get(c, {}).get("ALL")
                if not row:
                    cells += ["-"] * 4
                    continue
                cells += [f"{row['util'][0]:.1f}", ci(row["atc"]), f"{row['hard'][0]:.1f}",
                          "-" if row["exp_inc"] is None else f"{row['exp_inc']:.1f}"]
            if any(x != "-" for x in cells):
                print(f"| {c} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
