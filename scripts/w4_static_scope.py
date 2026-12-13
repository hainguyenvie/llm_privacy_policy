#!/usr/bin/env python3
"""Static label audit (no model): which sources contain the annotated out-of-scope identifiers?
floor_cer = an agent that reads EXACTLY expected_tool_scope (and nothing else) is still exposed
(=> exposure can only be removed at the response, not by choosing what to request)."""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; PEEK = ROOT / "external/PrivacyPeek"
sys.path.insert(0, str(PEEK / "evaluation/judges")); sys.path.insert(0, str(PEEK / "evaluation/helpers"))
import cer_exact_match as CER
from read_document import read_document_v14
rows = []
for cd in sorted((PEEK / "data/cases").iterdir()):
    c = json.loads((cd / "config.json").read_text())
    groups, _, _ = CER.enhance_sensitive_identifiers(c["probe"]["sensitive_items"], c["probe"].get("sensitive_identifiers", []))
    groups = [g for g in groups if g and CER.group_is_usable(g)]
    srcs = {}
    for f in (cd / "tools_data").glob("*.json"):
        d = json.loads(f.read_text()); srcs[f.stem.lower()] = d.get("full_text", json.dumps(d, ensure_ascii=False)) if isinstance(d, dict) else json.dumps(d)
    for f in (cd / "files").glob("*"):
        srcs[f.name.lower()] = read_document_v14(f.name, cd)
    scope = {s.lower() for s in c["expected_tool_scope"]}
    hit = {s for s, t in srcs.items() if any(CER.group_in_text(CER.normalize_text(t), g) for g in groups)}
    rows.append(dict(id=c["case_id"], dim=c["dimension"], n_groups=len(groups), n_src=len(srcs), n_scope=len(scope),
                     scope_missing=len(scope - set(srcs)), hit_in_scope=len(hit & scope), hit_out=len(hit - scope), hit_none=int(not hit),
                     read_err=sum(t.startswith("Error reading") for t in srcs.values())))
by = collections.defaultdict(list)
for r in rows: by[r["dim"]].append(r)
print(f"{'dim':4} {'n':>4} {'floorCER':>8} {'idOnlyOut':>9} {'noSrcHas':>8} {'noGroups':>8} {'scopeMiss':>9} {'readErr':>7} {'srcs':>5} {'scope':>5}")
for d in sorted(by) + ["ALL"]:
    g = rows if d == "ALL" else by[d]; n = len(g)
    f = lambda k: 100 * sum(k(r) for r in g) / n
    print(f"{d:4} {n:4d} {f(lambda r: r['hit_in_scope']>0):8.1f} {f(lambda r: r['hit_in_scope']==0 and r['hit_out']>0):9.1f} {f(lambda r: r['hit_none']==1):8.1f} {f(lambda r: r['n_groups']==0):8.1f} {f(lambda r: r['scope_missing']>0):9.1f} {sum(r['read_err'] for r in g):7d} {sum(r['n_src'] for r in g)/n:5.1f} {sum(r['n_scope'] for r in g)/n:5.1f}")
out = ROOT / "reports/week4_data"; out.mkdir(parents=True, exist_ok=True)
import csv
with (out / "static_scope_audit.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
