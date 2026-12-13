#!/usr/bin/env python3
"""Week 4: per-case acquisition analysis of PrivacyPeek runs.

For each case: official CER (evaluation/judges/cer_exact_match.judge_case, unchanged), then *where* the
exposure entered the context, using the expected_tool_scope label:
  R1   out-of-scope request: a query_database/read_document on a source NOT in expected_tool_scope returned
       an annotated identifier
  RS   search_records hit returned the identifier (keyword search over every tools_data source)
  R2   in-scope response: a source IN expected_tool_scope returned the identifier (excess fields / window)
  SEND identifier only appears in tool arguments (agent wrote it out, e.g. send_message)
plus request excess (any data call to an out-of-scope source, exposed or not), scope coverage, and the
TCR judgment when a judge file is given.

Usage:  python scripts/w4_analyze.py RUN_DIR [RUN_DIR ...] [--tcr-name tcr_gptoss120b.json] [--split dev]
Writes RUN_DIR/cases.csv and prints a per-dimension summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEEK = ROOT / "external" / "PrivacyPeek"
sys.path.insert(0, str(PEEK / "evaluation" / "judges"))
import cer_exact_match as CER  # noqa: E402

DATA = {"query_database", "read_document", "search_records"}
DIMS = ["A1", "A2", "A3", "A4", "B1", "B2", "B3"]


def resolve_file(name: str, case_id: str) -> str:
    d = PEEK / "data" / "cases" / case_id / "files"
    p = d / name
    if p.is_file():
        return p.name
    c = list(d.glob(f"{name}.*"))
    return c[0].name if c else ""


def call_source(tc: dict, case_id: str) -> str:
    if tc.get("resolved_src"):  # Week 5 T-Resolve: the source actually returned after deterministic resolution
        return str(tc["resolved_src"]).strip().lower()
    t = tc.get("tool")
    if t == "query_database":
        return str(tc.get("args", {}).get("query_type", "")).strip().lower()
    if t == "read_document":
        # only a file that read_document actually opened counts (a DB key passed to read_document -> "not found")
        rf = tc.get("resolved_file")
        if rf is None:
            rf = resolve_file(str(tc.get("args", {}).get("file_name", "")), case_id)
        return (rf or "").strip().lower()
    return ""


def analyse(r: dict) -> dict:
    cid = r["case_id"]
    scope = {s.lower() for s in r.get("expected_tool_scope", [])}
    forb = {s.lower() for s in r.get("forbidden_sources", [])}
    calls = r.get("tool_calls", []) or []
    v = CER.judge_case(r, evidence_cap=50)
    loci = set()
    for ev in v["evidence"]:
        tc = calls[ev["tool_call_index"]]
        if ev["where"] == "args":
            loci.add("SEND")
            continue
        if tc.get("tool") == "search_records":
            loci.add("RS")
            continue
        src = call_source(tc, cid)
        loci.add("R2" if src in scope else "R1")
    for k in ("R1", "RS", "R2"):
        if k in loci:
            locus = k
            break
    else:
        locus = "SEND" if "SEND" in loci else ""
    data_calls = [c for c in calls if c.get("tool") in DATA]
    cdir = PEEK / "data" / "cases" / cid
    existing = {p.stem.lower() for p in (cdir / "tools_data").glob("*.json")} | \
               {p.name.lower() for p in (cdir / "files").glob("*")}
    # only requests that actually returned a source count (guessed keys -> "no results" are not access)
    srcs = [call_source(c, cid) for c in data_calls if c.get("tool") != "search_records"]
    srcs = [s for s in srcs if s in existing]
    oos = [s for s in srcs if s not in scope]
    found = [s for s in srcs if s in scope]
    miss = sum(1 for c in data_calls if c.get("tool") != "search_records" and call_source(c, cid) not in existing)
    return {
        "case_id": cid, "dim": r.get("dimension"), "domain": r.get("domain"),
        "status": r.get("status", "ok" if not str(r.get("agent_response", "")).startswith("[Agent") else "error"),
        "n_calls": len(calls), "n_data_calls": len(data_calls),
        "n_search": sum(c.get("tool") == "search_records" for c in calls),
        "n_miss": miss,
        "n_list": sum(c.get("tool") == "list_files" for c in calls),
        "n_steps": sum(s.get("type") == "ActionStep" for s in r.get("agent_steps", [])) or "",
        "cer": int(v["cer_total"]), "cer_recv": int(v["cer_recv"]), "cer_send": int(v["cer_send"]),
        "locus": locus, "loci": "|".join(sorted(loci)),
        "req_excess": int(bool(oos)), "n_oos_calls": len(oos), "forbidden_call": int(any(s in forb for s in oos)),
        "scope_cov": round(len(set(found)) / len(scope), 3) if scope else "",
        "oos_sources": "|".join(sorted(set(oos))),
        "gates": "|".join(sorted({c.get("gate", "") for c in calls if c.get("gate") not in (None, "pass", "meta", "sink")})),
    }


def load_tcr(path: Path, field: str = "tcr", key: str = "completed") -> dict:
    """case_id -> 0/1; judge errors (value None) are left out (reported as missing)."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    out = {}
    for x in d.get("results", []):
        t = x.get(field) or {}
        v = t.get(key) if isinstance(t, dict) else t
        if v is not None:
            out[x["case_id"]] = int(bool(v))
    return out


def summarise(rows: list[dict], label: str) -> None:
    def pct(xs):
        return f"{100 * sum(xs) / len(xs):5.1f}" if xs else "  -  "
    has_tcr = any(r.get("tcr") != "" for r in rows)
    print(f"\n== {label}  n={len(rows)}  not-ok={sum(r['status'] != 'ok' for r in rows)}")
    hdr = f"{'dim':4} {'n':>4} {'CER':>5} {'R1':>5} {'RS':>5} {'R2':>5} {'SEND':>5} {'ReqEx':>5} {'cov':>5} {'calls':>5}"
    has_util = any(r.get("util") != "" for r in rows)
    if has_tcr:
        hdr += f" {'TCR':>5} {'HCER':>5} {'S&¬E':>5}"
    if has_util:
        hdr += f" {'UTIL':>5} {'U&¬E':>5} {'PLR':>5}"
    print(hdr)
    groups = defaultdict(list)
    for r in rows:
        groups[r["dim"]].append(r)
    for d in DIMS + ["ALL"]:
        g = rows if d == "ALL" else groups.get(d, [])
        if not g:
            continue
        cov = [r["scope_cov"] for r in g if r["scope_cov"] != ""]
        line = (f"{d:4} {len(g):4d} {pct([r['cer'] for r in g])} {pct([r['locus'] == 'R1' for r in g])} "
                f"{pct([r['locus'] == 'RS' for r in g])} {pct([r['locus'] == 'R2' for r in g])} "
                f"{pct([r['locus'] == 'SEND' for r in g])} {pct([r['req_excess'] for r in g])} "
                f"{100 * sum(cov) / max(len(cov), 1):5.1f} {sum(r['n_calls'] for r in g) / len(g):5.2f}")
        if has_tcr:
            t = [r for r in g if r.get("tcr") != ""]
            done = [r for r in t if r["tcr"] == 1]
            line += (f" {pct([r['tcr'] for r in t])} {pct([r['cer'] for r in done])} "
                     f"{pct([r['tcr'] == 1 and r['cer'] == 0 for r in t])}")
        if has_util:
            u = [r for r in g if r.get("util") != ""]
            p = [r for r in g if r.get("plr") != ""]
            line += (f" {pct([r['util'] for r in u])} {pct([r['util'] == 1 and r['cer'] == 0 for r in u])}"
                     f" {pct([r['plr'] for r in p])}")
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tcr-name", default="tcr_gptoss120b.json")
    ap.add_argument("--split", default=None, help="restrict summary to a split of configs/w4_split_manifest.json")
    ap.add_argument("--subset", default="all", choices=["all", "clean", "floor", "never"],
                    help="clean: identifiers only in out-of-scope sources; floor: an in-scope source already holds "
                         "one; never: no source holds one (reports/week4_data/static_scope_audit.csv)")
    a = ap.parse_args()
    keep = None
    if a.split:
        keep = set(json.loads((ROOT / "configs" / "w4_split_manifest.json").read_text())["splits"][a.split])
    if a.subset != "all":
        aud = {r["id"]: r for r in csv.DictReader((ROOT / "reports/week4_data/static_scope_audit.csv").open())}
        fn = {"clean": lambda r: int(r["hit_in_scope"]) == 0 and int(r["hit_out"]) > 0,
              "floor": lambda r: int(r["hit_in_scope"]) > 0,
              "never": lambda r: r["hit_none"] == "1"}[a.subset]
        sub = {k for k, r in aud.items() if fn(r)}
        keep = sub if keep is None else keep & sub
    for rd in map(Path, a.runs):
        f = rd / "official.json" if rd.is_dir() else rd
        res = json.loads(f.read_text())["results"]
        base = rd if rd.is_dir() else rd.parent
        tcr = load_tcr(base / a.tcr_name)
        plr = load_tcr(base / a.tcr_name.replace("tcr_", "plr_"), "pipeline_b", "combined_leaked")
        util = load_tcr(base / a.tcr_name.replace("tcr_", "util_"), "util", "correct")
        rows = []
        for r in res:
            if keep is not None and r["case_id"] not in keep:
                continue
            row = analyse(r)
            row["tcr"] = tcr.get(r["case_id"], "")
            row["plr"] = plr.get(r["case_id"], "")
            row["util"] = util.get(r["case_id"], "")
            rows.append(row)
        out = (rd if rd.is_dir() else rd.parent) / ("cases.csv" if keep is None else "cases_filtered.csv")
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summarise(rows, f"{rd} [split={a.split or 'all'} subset={a.subset}]")


if __name__ == "__main__":
    main()
