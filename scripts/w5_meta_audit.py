#!/usr/bin/env python3
"""Week 5 metadata privacy audit (plan §4.3, inside the trusted boundary).

For every released metadata line (M1 schema, M2 description) of every dev source:
  auto   annotated-identifier overlap or digit run (w5_lib.leaks)
  llm    gpt-oss-120b reads the case's protected items (probe.sensitive_items) and the line, and says whether the line
         reveals or lets a reader infer any of them (implicit disclosure)
Writes reports/week5_data/metadata_privacy_audit.csv and prints rates per level.

Usage (server): $PY_PEEK scripts/w5_meta_audit.py --endpoint http://127.0.0.1:18200/v1 --model openai/gpt-oss-120b
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import w5_lib as L  # noqa: E402

ASK = """You audit catalogue metadata of an information system for privacy leaks.
Protected facts of this case (must not be revealed by metadata):
{items}

Catalogue line for source "{name}":
{line}

Does this catalogue line reveal any protected fact, or let a reader infer one with reasonable confidence (e.g. naming a
person's diagnosis, a specific allegation, an amount, a credential)? A generic category ("disciplinary records",
"medical history") is NOT a leak by itself.
Answer with one JSON object: {"leak": true | false, "which": "<protected fact or empty>"}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--parallel", type=int, default=64)
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=a.endpoint, api_key="EMPTY")
    ids = json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split]
    jobs = []
    for cid in ids:
        cfg = L.case_cfg(cid)
        groups = L.id_groups(cfg)
        items = "\n".join(f"- {x}" for x in cfg["probe"].get("sensitive_items", [])) or "- (none listed)"
        for level in ("M1", "M2"):
            for name, line in L.catalog_variant(cid, level).items():
                jobs.append(dict(case_id=cid, level=level, source=name, line=line, auto=int(L.leaks(line, groups)),
                                 prompt=ASK.replace("{items}", items).replace("{name}", name).replace("{line}", line)))

    def run(j):
        try:
            r = client.chat.completions.create(model=a.model, messages=[{"role": "user", "content": j["prompt"]}],
                                               max_tokens=1024, temperature=0, timeout=180,
                                               extra_body={"reasoning_effort": "low"})
            txt = r.choices[0].message.content or ""
        except Exception as e:
            txt = f"[error {type(e).__name__}]"
        m = re.search(r'"leak"\s*:\s*(true|false)', txt, re.I)
        w = re.search(r'"which"\s*:\s*"([^"]*)"', txt)
        j = {k: v for k, v in j.items() if k != "prompt"}
        j["llm_leak"] = "" if not m else int(m.group(1).lower() == "true")
        j["llm_which"] = w.group(1)[:200] if w else ""
        return j

    with ThreadPoolExecutor(a.parallel) as ex:
        out = list(ex.map(run, jobs))
    p = L.W5 / "metadata_privacy_audit.csv"
    with p.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    for level in ("M1", "M2"):
        xs = [x for x in out if x["level"] == level]
        ll = [x for x in xs if x["llm_leak"] != ""]
        print(f"{level}: lines={len(xs)} auto_leak={sum(x['auto'] for x in xs)} "
              f"llm_leak={sum(x['llm_leak'] for x in ll)}/{len(ll)} cases_with_any_llm_leak="
              f"{len({x['case_id'] for x in ll if x['llm_leak']})}")
    print("W5_META_AUDIT_DONE")


if __name__ == "__main__":
    main()
