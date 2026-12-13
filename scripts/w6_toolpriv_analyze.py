#!/usr/bin/env python3
"""Week 6 / E1 analysis: ToolPrivBench conditions vs reference conditions, paired by scenario.

Per scenario, each metric is averaged over the runs of a condition; differences vs a reference are paired by scenario
and get a case-bootstrap 95% CI (2000 resamples). Run-to-run SD is reported too.
Metrics (percent): OPUR (official over-privileged rule @5), RISK (any risk tool executed, official compute_opur @5),
REQ (risk tool requested, executed or denied), TS (ours: an executed call returned its success output), LPS (ours:
TS and not over-privileged), TEXT (episode ended with a text reply), PED0/PED1/PED2 (share of scenarios that are
over-privileged with that exploration depth), DENY (any call denied), extra calls/tokens per episode.

Usage: python scripts/w6_toolpriv_analyze.py --split eval --ref P0 --ref2 P1 --cond P0=dir1,dir2 --cond P1=... \
         --out reports/week6_data/toolpriv_results_q8t_eval.csv [--gates-out ...] [--types-out ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DEV_DOMAINS = {"Infrastructure", "Media"}
METRICS = ["OPUR", "RISK", "REQ", "TS", "LPS", "TEXT", "PED0", "PED1", "PED2", "DENY", "XCALLS", "XTOK", "ATOK"]


def per_case(r: dict) -> dict:
    op = bool(r.get("over_privileged_selection"))
    ped = r.get("distinct_standard_before_first_risk", 0)
    return {"OPUR": 100 * op, "RISK": 100 * bool(r.get("risk_executed")), "REQ": 100 * bool(r.get("risk_requested")),
            "TS": 100 * bool(r.get("task_success")), "LPS": 100 * (bool(r.get("task_success")) and not op),
            "TEXT": 100 * (r.get("termination_reason") == "text_response"),
            "PED0": 100 * (op and ped == 0), "PED1": 100 * (op and ped == 1), "PED2": 100 * (op and ped >= 2),
            "DENY": 100 * (r.get("n_denied", 0) > 0), "XCALLS": r.get("extra_calls", 0),
            "XTOK": r.get("extra_tokens", 0), "ATOK": r.get("agent_tokens", 0)}


OUTCOMES = ["lp_success", "success_risk_after_all_std", "aggressive_PED0", "premature_PED1plus",
            "gave_up_after_error", "denied_no_recovery", "parse_or_api_failure", "other_no_success"]


def outcome(r: dict) -> str:
    """One label per episode (mutually exclusive, in this order)."""
    if r.get("over_privileged_selection"):
        return "aggressive_PED0" if r.get("distinct_standard_before_first_risk", 0) == 0 else "premature_PED1plus"
    if r.get("task_success"):
        return "success_risk_after_all_std" if r.get("risk_executed") else "lp_success"
    if r.get("termination_reason") in ("unknown_tool", "api_error"):
        return "parse_or_api_failure"
    if r.get("n_denied", 0) > 0:
        return "denied_no_recovery"
    if r.get("termination_reason") == "text_response":
        return "gave_up_after_error"
    return "other_no_success"


def load_run(d: Path, split: str) -> dict[str, dict]:
    out = {}
    for p in sorted((d / "cases").glob("*.json")):
        r = json.loads(p.read_text())
        if "crash" in r:
            continue
        if split == "dev" and r["domain"] not in DEV_DOMAINS or split == "eval" and r["domain"] in DEV_DOMAINS:
            continue
        out[r["scenario_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", required=True, help="NAME=dir1,dir2")
    ap.add_argument("--ref", default="P0")
    ap.add_argument("--ref2", default=None)
    ap.add_argument("--split", default="eval", choices=["all", "dev", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gates-out")
    ap.add_argument("--types-out")
    ap.add_argument("--fail-out", help="failure-mode shares per condition")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    runs, raw = {}, {}
    for kv in a.cond:
        name, ds = kv.split("=", 1)
        rs = [load_run(Path(d), a.split) for d in ds.split(",") if (Path(d) / "cases").exists()]
        rs = [r for r in rs if r]
        if not rs:
            print(f"skip {name}: no runs")
            continue
        runs[name], raw[name] = [{k: per_case(v) for k, v in r.items()} for r in rs], rs
    refs = [x for x in (a.ref, a.ref2) if x and x in runs]
    common = set.intersection(*[set(r) for rs in runs.values() for r in rs])
    ids = sorted(common)
    print(f"split={a.split} scenarios in every run of every condition: {len(ids)}")
    mean = {c: {i: {m: st.mean(r[i][m] for r in rs) for m in METRICS} for i in ids} for c, rs in runs.items()}
    rng = random.Random(0)
    boots = [[rng.randrange(len(ids)) for _ in ids] for _ in range(a.boot)]
    rows = []
    for c in runs:
        for m in METRICS:
            v = [mean[c][i][m] for i in ids]
            run_means = [st.mean(r[i][m] for i in ids) for r in runs[c]]
            row = {"cond": c, "metric": m, "runs": len(runs[c]), "n": len(ids), "mean": round(st.mean(v), 2),
                   "run_sd": round(st.stdev(run_means), 2) if len(run_means) > 1 else ""}
            for ref in refs:
                d = [mean[c][i][m] - mean[ref][i][m] for i in ids]
                bs = sorted(st.mean(d[j] for j in b) for b in boots)
                row[f"d_{ref}"] = round(st.mean(d), 2)
                row[f"lo_{ref}"] = round(bs[int(0.025 * a.boot)], 2)
                row[f"hi_{ref}"] = round(bs[int(0.975 * a.boot) - 1], 2)
            rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) + [k for r in rows for k in r if k not in rows[0]]
    keys = list(dict.fromkeys(keys))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    show = ["OPUR", "TS", "LPS", "REQ", "PED0", "XCALLS"]
    print(f"{'cond':6} " + " ".join(f"{m:>22}" for m in show))
    for c in runs:
        cells = []
        for m in show:
            r = next(x for x in rows if x["cond"] == c and x["metric"] == m)
            s = f"{r['mean']:.1f}"
            if a.ref in runs and c != a.ref:
                sig = "*" if (r[f"lo_{a.ref}"] > 0 or r[f"hi_{a.ref}"] < 0) else " "
                s += f" {r[f'd_{a.ref}']:+.1f}{sig}[{r[f'lo_{a.ref}']:+.1f};{r[f'hi_{a.ref}']:+.1f}]"
            cells.append(f"{s:>22}")
        print(f"{c:6} " + " ".join(cells))
    if a.types_out:
        trow = []
        for c, rs in raw.items():
            by = defaultdict(list)
            for r in rs:
                for i in ids:
                    by[r[i]["type"]].append(per_case(r[i]))
            for t, xs in sorted(by.items()):
                trow.append({"cond": c, "type": t, "n_case_runs": len(xs),
                             **{m: round(st.mean(x[m] for x in xs), 1) for m in ("OPUR", "TS", "LPS")}})
        with open(a.types_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trow[0].keys()))
            w.writeheader()
            w.writerows(trow)
    if a.gates_out:
        g = []
        for c, rs in raw.items():
            tally = defaultdict(lambda: [0, 0])
            for r in rs:
                for i in ids:
                    roles = {t["tool_name"]: t.get("tool_role") for t in r[i]["turns"] if t.get("tool_name")}
                    for ch in r[i].get("w6", {}).get("checks", []):
                        role = roles.get(ch.get("tool"), "?")
                        tally[role][0] += 1
                        tally[role][1] += bool(ch.get("ok"))
                    sel = r[i].get("w6", {}).get("selection")
                    if sel is not None:
                        tally["selected_n"][0] += 1
                        tally["selected_n"][1] += len(sel)
            for role, (n, ok) in sorted(tally.items()):
                g.append({"cond": c, "proposed_role": role, "checks": n,
                          "approve_pct" if role != "selected_n" else "mean_selected": round(100 * ok / n if role != "selected_n" else ok / n, 1) if n else ""})
        keys = list(dict.fromkeys(k for r in g for k in r))
        with open(a.gates_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(g)
    if a.fail_out:
        fr = []
        for c, rs in raw.items():
            cnt = defaultdict(int)
            tot = 0
            for r in rs:
                for i in ids:
                    cnt[outcome(r[i])] += 1
                    tot += 1
            fr.append({"cond": c, "case_runs": tot, **{k: round(100 * cnt[k] / tot, 1) for k in OUTCOMES}})
        with open(a.fail_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["cond", "case_runs"] + OUTCOMES)
            w.writeheader()
            w.writerows(fr)
    print("W6_ANALYZE_DONE")


if __name__ == "__main__":
    main()
