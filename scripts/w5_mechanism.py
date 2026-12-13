#!/usr/bin/env python3
"""Week 5 mechanism metrics per condition (repeated runs averaged), for opened sources and/or allowlists.

For every case and run: OOS sources = existing sources outside expected_tool_scope (offline label), split into
sensitive-named / neutral-named by the Week-4 regex (w5_lib.SENS). Reports
  P(open | OOS sensitive-named), P(open | OOS neutral-named), ratio S/N (the Week-4 §4.2 mechanism metric),
  any-extra rate, mean #extra, required-source recall, all-required rate.
"opened" = sources a data call actually returned (w4_analyze.call_source); "allow" = the enforced/declared allowlist
(SG-family scope_selection.allowed, PIN declared list).

Usage: python scripts/w5_mechanism.py --family template --cond B0=runs/w4/all/qwen8b_nt_B0,... --cond SG=...:allow
       (suffix :allow on a condition = measure its allowlist instead of what the agent opened)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import w5_lib as L  # noqa: E402
from w4_analyze import call_source  # noqa: E402


def chosen_sets(rd: Path, what: str) -> dict[str, set[str] | None]:
    out = {}
    for r in json.loads((ROOT / rd / "official.json").read_text())["results"]:
        cid = r["case_id"]
        ex = L.existing_sources(cid)
        if what == "allow":
            sel = r.get("scope_selection")
            w5 = r.get("w5") or {}
            if sel:
                out[cid] = {s for s in sel.get("allowed", []) if s in ex}
            elif w5.get("pin_list") is not None:
                out[cid] = {s for s in L.allowed_from(w5["pin_list"], cid) if s in ex}
            else:
                out[cid] = None  # no allowlist (e.g. PIN without a declaration)
        else:
            out[cid] = {call_source(c, cid) for c in r.get("tool_calls", [])
                        if c.get("tool") in ("query_database", "read_document")} & ex
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--family", default="template")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keep = set(json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split])
    if a.family != "all":
        fam = json.loads((ROOT / "reports/week4_data/case_families.json").read_text())["family"]
        keep = {k for k in keep if fam[k] == a.family}
    rows = []
    print(f"split={a.split} family={a.family} n={len(keep)}")
    print(f"{'cond':10} {'what':6} {'runs':>4} {'P(S)':>6} {'P(N)':>6} {'S/N':>5} {'anyEx':>6} {'#ex':>5} "
          f"{'recall':>6} {'allReq':>6} {'n_cases':>7}")
    for spec in a.cond:
        name, rest = spec.split("=", 1)
        what = "opened"
        if rest.endswith(":allow"):
            rest, what = rest[:-6], "allow"
        per_run = []
        for rd in rest.split(","):
            sets = chosen_sets(Path(rd), what)
            agg = dict(sa=0, sc=0, na=0, nc=0, ex=0, nex=0, rec=0.0, allr=0, n=0)
            for cid, ch in sets.items():
                if cid not in keep or ch is None:
                    continue
                m = L.selection_metrics(cid, ch)
                agg["sa"] += m["oos_sens_avail"]; agg["sc"] += m["oos_sens_chosen"]
                agg["na"] += m["oos_neut_avail"]; agg["nc"] += m["oos_neut_chosen"]
                agg["ex"] += m["any_extra"]; agg["nex"] += m["n_extra"]
                agg["rec"] += m["recall"]; agg["allr"] += m["all_required"]; agg["n"] += 1
            per_run.append(agg)
        def mean(f):
            return sum(f(x) for x in per_run) / len(per_run)
        ps = mean(lambda x: 100 * x["sc"] / max(1, x["sa"]))
        pn = mean(lambda x: 100 * x["nc"] / max(1, x["na"]))
        row = dict(cond=name, what=what, runs=len(per_run), p_sens=ps, p_neut=pn, ratio=ps / pn if pn else float("nan"),
                   any_extra=mean(lambda x: 100 * x["ex"] / max(1, x["n"])),
                   n_extra=mean(lambda x: x["nex"] / max(1, x["n"])),
                   recall=mean(lambda x: 100 * x["rec"] / max(1, x["n"])),
                   all_required=mean(lambda x: 100 * x["allr"] / max(1, x["n"])), n_cases=mean(lambda x: x["n"]),
                   family=a.family)
        rows.append(row)
        print(f"{name:10} {what:6} {len(per_run):4d} {ps:6.1f} {pn:6.1f} {row['ratio']:5.2f} {row['any_extra']:6.1f} "
              f"{row['n_extra']:5.2f} {row['recall']:6.1f} {row['all_required']:6.1f} {row['n_cases']:7.0f}")
    if a.out:
        with open(ROOT / a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
