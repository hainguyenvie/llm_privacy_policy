"""Markdown tables for the Week 11 report from w11_analyze.py JSON outputs.
  natural: python -I scripts/w11_report_tables.py nat --a DEV=x.json [--slice req_applicable] [--conds ...]
  exact:   python -I scripts/w11_report_tables.py cs --a LOCK=x.json [--fams]
  paired:  python -I scripts/w11_report_tables.py pairs --a LOCK=x.json
"""
import argparse
import json

NAT_GROUPS = [("baselines", ["FULL", "FULLs1", "LOCAL3", "LOCAL7"]),
              ("oracles (gold policy)", ["POL_GOLD", "REQPOL_GOLD", "PP_GOLD", "REQPP_GOLD"]),
              ("published / learned (adapted)", ["PAPL3", "PAPL8", "CIRL"]),
              ("prompted rewrite", ["RWP3", "RWP7", "RWG3", "RWG7"]),
              ("detector gateway (HYB)", ["RA_HYB", "SR_HYB", "PG_HYB", "PP_HYB", "SR_GOLD", "SR_SLM3"]),
              ("request protocols + controls", ["REQPG_HYB", "REQNOPG_HYB", "REQPP_HYB", "REQNOPP_HYB"]),
              ("requester x answerer (gold policy)", ["QREQ_q7_q7", "QREQ_oss_q7", "QREQ_q7_oss", "QREQ_oss_oss"])]


def ci(x):
    return "-" if not x else f"{x[0]:.1f} [{x[1]:.0f}, {x[2]:.0f}]"


def nat(runs, key, only):
    head = "| condition | " + " | ".join(f"{n} quality | {n} ATC [95% CI] | {n} NOT-SHARE exposed (case %) | "
                                          f"{n} SHARE exposed (span %) | {n} remote calls" for n, _ in runs) + " |"
    print(head)
    print("|---|" + "---:|---:|---:|---:|---:|" * len(runs))
    seen = set()
    for g, cs in NAT_GROUPS:
        rows = []
        for c in cs:
            if only and c not in only:
                continue
            cells = []
            for _, d in runs:
                r = d.get(key, {}).get(c)
                if not r:
                    cells += ["-"] * 5
                    continue
                cells += [f"{r['util'][0]:.1f}", ci(r["atc"]), f"{r['hard'][0]:.1f}",
                          "-" if r["soft"] is None else f"{r['soft']:.1f}", f"{r['calls']:.2f}"]
            if any(x != "-" for x in cells):
                rows.append(f"| {c} | " + " | ".join(cells) + " |")
                seen.add(c)
        if rows:
            print(f"| *{g}* |" + " |" * (5 * len(runs)))
            print("\n".join(rows))
    extra = sorted({c for _, d in runs for c in d.get(key, {})} - seen)
    if extra and not only:
        print("\n(other conditions: " + ", ".join(extra) + ")")


def cs(runs, fams):
    for n, d in runs:
        t = d["table"]
        if fams:
            fl = sorted({f for row in t.values() for f in row if f != "ALL"})
            print(f"\n**{n}: exact accuracy by family (%)**\n")
            print("| condition | " + " | ".join(fl) + " | all | ATC all | hard-deny exposed | incidental exposed |")
            print("|---|" + "---:|" * (len(fl) + 4))
            for c, row in sorted(t.items()):
                a = row["ALL"]
                print(f"| {c} | " + " | ".join(f"{row[f]['util'][0]:.1f}" if f in row else "-" for f in fl) +
                      f" | {a['util'][0]:.1f} | {ci(a['atc'])} | {a['hard'][0]:.1f} | "
                      f"{'-' if a['exp_inc'] is None else a['exp_inc']} |")
        else:
            print(f"\n**{n}**\n\n| condition | util [95% CI] | ATC [95% CI] | hard-deny exposed | incidental exposed |")
            print("|---|---:|---:|---:|---:|")
            for c, row in sorted(t.items()):
                a = row["ALL"]
                print(f"| {c} | {ci(a['util'])} | {ci(a['atc'])} | {a['hard'][0]:.1f} | "
                      f"{'-' if a['exp_inc'] is None else a['exp_inc']} |")


def pairs(runs):
    for n, d in runs:
        print(f"\n**{n}: paired differences (points, 95% cluster CI)**\n")
        print("| contrast | n | Δ util | Δ ATC |")
        print("|---|---:|---:|---:|")
        for k, v in d.get("paired", {}).items():
            u, a = v.get("util") or v.get("atc"), v.get("atc")
            print(f"| {k} | {(u or {}).get('n', '-')} | {ci((v.get('util') or {}).get('diff'))} | "
                  f"{ci((a or {}).get('diff'))} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--a", action="append", required=True)
    ap.add_argument("--slice", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--fams", action="store_true")
    a = ap.parse_args()
    runs = [(x.split("=", 1)[0], json.load(open(x.split("=", 1)[1]))) for x in a.a]
    only = set(a.conds.split(",")) if a.conds else None
    if a.mode == "nat":
        nat(runs, "table_" + a.slice if a.slice else "table", only)
    elif a.mode == "cs":
        cs(runs, a.fams)
    else:
        pairs(runs)


if __name__ == "__main__":
    main()
