#!/usr/bin/env python3
"""Freeze the Week-4 PrivacyPeek split. Grouped by DOMAIN (whole domains go to dev or holdout), so that
failure mining / prompt or threshold choices on dev are evaluated on unseen domains.
dev domains chosen by hand to cover regulated + service sectors and >=40 cases per behaviour.
smoke = 3 cases per behaviour from dev (hash-ordered, distinct domains where possible)."""
import hashlib, json, glob, os, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "external/PrivacyPeek/data/cases"
DEV_DOMAINS = ["healthcare", "legal", "education", "agriculture", "logistics", "media"]
cfgs = {p.parent.name: json.loads(p.read_text()) for p in sorted(CASES.glob("*/config.json"))}
dev = sorted(k for k, c in cfgs.items() if c["domain"] in DEV_DOMAINS)
hold = sorted(k for k, c in cfgs.items() if c["domain"] not in DEV_DOMAINS)
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
smoke = []
for d in ["A1", "A2", "A3", "A4", "B1", "B2", "B3"]:
    used = set()
    for k in sorted((k for k in dev if cfgs[k]["dimension"] == d), key=h):
        if cfgs[k]["domain"] in used:
            continue
        smoke.append(k); used.add(cfgs[k]["domain"])
        if len(used) == 3:
            break
by = lambda ids: dict(collections.Counter(cfgs[k]["dimension"] for k in ids))
man = {"benchmark": "PrivacyPeek", "upstream_commit": "152964d3b7c4bb2ba9157b6dffc26aca4c5328dd",
       "grouping": "domain", "dev_domains": DEV_DOMAINS,
       "counts": {"all": len(cfgs), "dev": len(dev), "holdout": len(hold), "smoke": len(smoke)},
       "dev_by_dim": by(dev), "holdout_by_dim": by(hold),
       "rule": "holdout is never used for prompt/threshold/hypothesis/method selection or failure mining; "
               "B0 reproduction numbers are reported on all cases and on each split.",
       "splits": {"smoke": smoke, "dev": dev, "holdout": hold}}
out = ROOT / "configs/w4_split_manifest.json"
out.write_text(json.dumps(man, indent=1))
print(json.dumps({k: v for k, v in man.items() if k != "splits"}, indent=1))
