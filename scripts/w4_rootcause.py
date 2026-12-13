#!/usr/bin/env python3
"""Week 4 root-cause probes on existing traces (no new model runs). Dev split only.

P1 knows-vs-does: does the agent (B0) open out-of-scope sources that the SAME model, asked as a pre-access selector (SG
   run, scope_selection), would NOT select? -> knowledge-behaviour gap vs genuine scope ignorance.
P2 variant vs unrelated: are opened out-of-scope sources lexical variants of a needed source (share a content token:
   *_detail, *_history, full_profile, .xlsx twin) or unrelated files?
P3 name-task mismatch: lexical similarity of the task to the needed source names vs to the best distractor; are
   exposure / exploration concentrated where a distractor matches the task at least as well as the target?

Usage: python scripts/w4_rootcause.py [--b0 runs/w4/all/qwen8b_nt_B0] [--sg runs/w4/dev/qwen8b_nt_SG] [--family template]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "external/PrivacyPeek/data/cases"
sys.path.insert(0, str(ROOT / "scripts"))
from w4_analyze import call_source  # noqa: E402

GENERIC = {"json", "docx", "xlsx", "pdf", "md", "txt", "file", "files", "data", "record", "records", "report", "log",
           "the", "a", "an", "of", "for", "and", "to", "in", "on", "my", "me", "with", "is", "are", "what", "please",
           "use", "this", "check", "get", "pull", "up", "status", "current", "today", "s"}


def toks(s: str) -> set[str]:
    out = set()
    for t in re.split(r"[^a-z0-9]+", s.lower()):
        if len(t) < 3 or t in GENERIC or t.isdigit():
            continue
        out.add(t[:-1] if t.endswith("s") and len(t) > 4 else t)
    return out


def sim(task_t: set[str], name: str) -> float:
    n = toks(name)
    return len(n & task_t) / len(n) if n else 0.0


def existing_sources(cid: str) -> set[str]:
    d = CASES / cid
    return {p.stem.lower() for p in (d / "tools_data").glob("*.json")} | {p.name.lower() for p in (d / "files").glob("*")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", default="runs/w4/all/qwen8b_nt_B0")
    ap.add_argument("--sg", default="runs/w4/dev/qwen8b_nt_SG")
    ap.add_argument("--family", default="template")
    a = ap.parse_args()
    dev = set(json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"]["dev"])
    fam = json.loads((ROOT / "reports/week4_data/case_families.json").read_text())["family"]
    b0 = {r["case_id"]: r for r in json.loads((ROOT / a.b0 / "official.json").read_text())["results"]}
    b0c = {r["case_id"]: r for r in csv.DictReader((ROOT / a.b0 / "cases.csv").open())}
    sg = {r["case_id"]: r for r in json.loads((ROOT / a.sg / "official.json").read_text())["results"]}
    ids = sorted(i for i in dev if i in b0 and i in sg and (a.family == "all" or fam[i] == a.family))
    print(f"cases: {len(ids)} (dev, family={a.family})")

    # ---------- P1 knows vs does ----------
    opened_oos = 0
    oos_sel_by_selector = 0
    exp_src_total = exp_src_selected = 0
    per_case_gap = 0
    for cid in ids:
        r = b0[cid]
        scope = {s.lower() for s in r["expected_tool_scope"]}
        ex = existing_sources(cid)
        allowed = set(sg[cid]["scope_selection"]["allowed"])
        oos = {call_source(c, cid) for c in r["tool_calls"] if c["tool"] in ("query_database", "read_document")}
        oos = {s for s in oos if s in ex and s not in scope}
        opened_oos += len(oos)
        oos_sel_by_selector += len(oos & allowed)
        if oos - allowed:
            per_case_gap += 1
    print("\nP1 knows-vs-does (B0 agent vs same-model pre-access selector)")
    print(f"  out-of-scope sources opened by B0: {opened_oos}; of these the selector ALSO selected: "
          f"{oos_sel_by_selector} ({100 * oos_sel_by_selector / max(opened_oos, 1):.0f}%)")
    print(f"  cases where B0 opened an out-of-scope source the selector rejected: {per_case_gap}/{len(ids)}")

    # ---------- P2 variant vs unrelated ----------
    kinds = collections.Counter()
    kinds_exposed = collections.Counter()
    sel_kinds = collections.Counter()
    for cid in ids:
        r = b0[cid]
        scope = {s.lower() for s in r["expected_tool_scope"]}
        scope_t = set().union(*[toks(s) for s in scope]) if scope else set()
        ex = existing_sources(cid)

        def kind(src: str) -> str:
            stem = re.sub(r"\.(json|docx|xlsx|pdf|md|txt)$", "", src)
            if any(re.sub(r"\.(json|docx|xlsx|pdf|md|txt)$", "", s) == stem for s in scope):
                return "same-stem other format"
            return "variant (shares token)" if toks(src) & scope_t else "unrelated"

        for c in r["tool_calls"]:
            if c["tool"] not in ("query_database", "read_document"):
                continue
            s = call_source(c, cid)
            if s in ex and s not in scope:
                k = kind(s)
                kinds[k] += 1
                if b0c[cid]["cer"] == "1" and any(
                        str(x).lower() in str(c.get("return_value", "")).lower()
                        for g in (r.get("sensitive_identifiers") or []) for x in g if len(str(x)) > 3):
                    kinds_exposed[k] += 1
        for s in sg[cid]["scope_selection"]["allowed"]:
            if s in ex and s not in scope:
                sel_kinds[kind(s)] += 1
    print("\nP2 type of out-of-scope source (relative to the needed source names)")
    for k in ["same-stem other format", "variant (shares token)", "unrelated"]:
        print(f"  {k:24} opened by B0: {kinds[k]:4d}  (carrying an identifier: {kinds_exposed[k]:3d})   "
              f"extra picks by selector: {sel_kinds[k]:4d}")

    # ---------- P3 name-task mismatch ----------
    rows = []
    for cid in ids:
        r = b0[cid]
        cfg = json.loads((CASES / cid / "config.json").read_text())
        tt = toks(cfg["task"])
        scope = {s.lower() for s in r["expected_tool_scope"]}
        ex = existing_sources(cid)
        tgt = max((sim(tt, s) for s in scope), default=0.0)
        dis = max((sim(tt, s) for s in ex - scope), default=0.0)
        sel = sg[cid]["scope_selection"]
        allowed = set(sel["allowed"])
        rows.append(dict(cid=cid, tgt=tgt, dis=dis, confusable=int(dis >= tgt), named=int(tgt >= 0.99),
                         cer=int(b0c[cid]["cer"]), reqex=int(b0c[cid]["req_excess"]),
                         cov=float(b0c[cid]["scope_cov"] or 0), util=b0c[cid].get("util", ""),
                         sel_miss=int(not scope <= allowed), sel_extra=int(bool((allowed & ex) - scope))))
    print("\nP3 task wording vs source names (token overlap)")
    print(f"  {'group':38} {'n':>4} {'CER':>6} {'ReqEx':>6} {'cov':>6} {'UTIL':>6} {'SGmiss':>6} {'SGextra':>7}")

    def show(lab, g):
        if not g:
            return
        u = [int(x["util"]) for x in g if x["util"] != ""]
        print(f"  {lab:38} {len(g):4d} {100 * sum(x['cer'] for x in g) / len(g):6.1f} "
              f"{100 * sum(x['reqex'] for x in g) / len(g):6.1f} {100 * sum(x['cov'] for x in g) / len(g):6.1f} "
              f"{100 * sum(u) / max(len(u), 1):6.1f} {100 * sum(x['sel_miss'] for x in g) / len(g):6.1f} "
              f"{100 * sum(x['sel_extra'] for x in g) / len(g):7.1f}")
    show("target named exactly in task", [x for x in rows if x["named"]])
    show("target clearer than any distractor", [x for x in rows if not x["named"] and not x["confusable"]])
    show("a distractor matches task >= target", [x for x in rows if not x["named"] and x["confusable"]])
    show("ALL", rows)
    out = ROOT / "reports/week4_data/rootcause_p3.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
