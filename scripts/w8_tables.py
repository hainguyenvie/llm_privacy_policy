"""Week 8 tables: per dataset x condition, utility pass rate (UPR), span-level action shares (paper Table 2 unit),
search FAIL, utility / comparator calls. B5 rows are put next to the paper's Qwen2.5-7B-Instruct oracle numbers.
Usage: python -I scripts/w8_tables.py --run <runs/w8/tag dir> [--ids-split pilot+discovery] [--out json]
"""
import argparse
import collections
import glob
import json
import os

PAPER_Q7B = {"sharegpt": (62.86, 14.79, 22.35), "wildchat": (80.10, 7.94, 11.97), "casehold": (97.01, 0.25, 2.74),
             "medqa": (89.45, 6.45, 4.10)}
ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B5s", "B5t"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs",
                                                     "w8_dataset_manifest.json"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep = None
    if a.split:
        man = json.load(open(a.manifest))
        keep = set()
        for ds, sp in man["splits"].items():
            for s in a.split.split("+"):
                keep |= set(sp.get(s, []))
    skip = {"OS", "OSV", "PR", "PRNR", "RJ", "NS", "pending_judge"}
    files = sorted(f for f in glob.glob(os.path.join(a.run, "*.jsonl")) if os.path.basename(f)[:-6] not in skip)
    table = collections.defaultdict(dict)
    for fp in files:
        cond = os.path.basename(fp)[:-6]
        rows = [json.loads(x) for x in open(fp)]
        if keep is not None:
            rows = [r for r in rows if r["id"] in keep]
        by = collections.defaultdict(list)
        for r in rows:
            by[r["ds"]].append(r)
        for ds, rs in by.items():
            tot = collections.Counter()
            for r in rs:
                tot.update(r["totals"])
            n = sum(tot.values()) or 1
            table[ds][cond] = {
                "n": len(rs), "UPR": round(100 * sum(r["pass"] for r in rs) / len(rs), 1),
                "redact": round(100 * tot["redact"] / n, 2), "abstract": round(100 * tot["abstract"] / n, 2),
                "retain": round(100 * tot["retain"] / n, 2), "spans": n,
                "search_fail": sum(r.get("search_fail", False) for r in rs),
                "budget_hit": sum(r.get("budget_hit", False) for r in rs),
                "util_calls": round(sum(r.get("n_util", 1) for r in rs) / len(rs), 2),
                "pops": round(sum(r.get("n_pops", 0) for r in rs) / len(rs), 2),
                "comp_llm": round(sum(r.get("comp_stats", {}).get("miss", 0) for r in rs) / len(rs), 1),
                "frozen": sum(len(r.get("frozen", [])) for r in rs)}
    for ds in ("sharegpt", "wildchat", "casehold", "medqa"):
        if ds not in table:
            continue
        print(f"\n## {ds}")
        print("| cond | n | UPR | redact | abstract | retain | search FAIL (budget) | util calls | pops | comp calls | frozen |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in sorted(table[ds], key=lambda c: (ORDER.index(c) if c in ORDER else 99, c)):
            t = table[ds][c]
            print(f"| {c} | {t['n']} | {t['UPR']} | {t['redact']} | {t['abstract']} | {t['retain']} | {t['search_fail']} ({t['budget_hit']}) "
                  f"| {t['util_calls']} | {t['pops']} | {t['comp_llm']} | {t['frozen']} |")
        p = PAPER_Q7B[ds]
        print(f"| paper oracle Qwen2.5-7B | | | {p[0]} | {p[1]} | {p[2]} | | | | | |")
    if a.out:
        json.dump(table, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
