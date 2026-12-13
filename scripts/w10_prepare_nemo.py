"""Week 10 detection-only set (substitute for the gated REDACT data): nvidia/Nemotron-PII test split (CC-BY-4.0,
synthetic documents with gold character spans). A seeded sample of 400 English (locale "us") records, at most 40 per
domain, is converted to the W10 schema with a canonical type and an a-priori sensitivity tier per label (rules below,
written before any detector output was read). No task utility exists for this set.
Usage (server, envs/det for pandas): python -I scripts/w10_prepare_nemo.py --src <dir with data/test-*.parquet>
"""
import argparse
import ast
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HIGH = ("ssn", "credit", "debit", "bank", "account", "routing", "cvv", "pin", "password", "api_key", "medical",
        "health", "biometric", "national_id", "passport", "tax", "swift", "license", "driver", "blood", "sexual",
        "religio", "politic", "race", "ethnic", "genetic", "diagnos", "condition", "medication")
LOW = ("country", "state", "county", "city", "postcode", "zip", "company", "occupation", "date", "time",
       "education", "employment", "language", "job")
TYPE_RULES = [("name", "NAME"), ("birth", "DOB"), ("street", "ADDRESS"), ("address", "ADDRESS"), ("city", "GEO"),
              ("county", "GEO"), ("state", "GEO"), ("country", "GEO"), ("postcode", "ADDRESS"), ("zip", "ADDRESS"),
              ("coordinate", "GEO"), ("phone", "PHONE"), ("fax", "PHONE"), ("email", "EMAIL"), ("url", "URL"),
              ("ip", "IP_ADDRESS"), ("user", "USERNAME"), ("religio", "RELIGION"), ("medical", "HEALTH"),
              ("health", "HEALTH"), ("blood", "HEALTH"), ("company", "ORG"), ("age", "AGE"), ("date", "DATE"),
              ("time", "DATE"), ("gender", "GENDER"), ("sexual", "SEXUAL_ORIENTATION"), ("race", "ETHNICITY"),
              ("number", "ID_NUMBER"), ("_id", "ID_NUMBER"), ("card", "ID_NUMBER"), ("ssn", "ID_NUMBER"),
              ("account", "ID_NUMBER"), ("license", "ID_NUMBER"), ("plate", "ID_NUMBER"), ("identifier", "ID_NUMBER"),
              ("routing", "ID_NUMBER"), ("swift", "ID_NUMBER"), ("cvv", "ID_NUMBER"), ("pin", "ID_NUMBER"),
              ("password", "ID_NUMBER"), ("key", "ID_NUMBER")]


def tier(label):
    lab = label.lower()
    if any(h in lab for h in HIGH):
        return "HIGH"
    if any(x in lab for x in LOW) and "birth" not in lab:
        return "LOW"
    return "MEDIUM"


def ctype(label):
    lab = label.lower()
    for k, t in TYPE_RULES:
        if k in lab:
            return t
    return "OTHER"


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.src, "data", "test-*.parquet"))))
    df = df[df["locale"] == "us"]
    rng = random.Random(0)
    by = {}
    for i, r in df.iterrows():
        by.setdefault(r["domain"], []).append(r)
    rows = []
    doms = sorted(by)
    for d in doms:
        rng.shuffle(by[d])
    k = 0
    while len(rows) < a.n and any(by.values()):
        d = doms[k % len(doms)]
        k += 1
        if by[d] and sum(1 for x in rows if x["template"] == d) < 40:
            r = by[d].pop()
            spans = r["spans"]
            if isinstance(spans, str):
                try:
                    spans = json.loads(spans)
                except json.JSONDecodeError:
                    spans = ast.literal_eval(spans)  # the parquet stores the span list as a Python repr
            spans = list(spans)
            gs = [{"start": int(s["start"]), "end": int(s["end"]), "surface": r["text"][int(s["start"]):int(s["end"])],
                   "type": ctype(s["label"]), "label": s["label"], "task_role": "unknown",
                   "sensitivity": tier(s["label"]), "subject": "unknown",
                   "hard_deny": ctype(s["label"]) in ("ID_NUMBER", "HEALTH", "RELIGION"), "derived": None}
                  for s in spans]
            rows.append({"case_id": "nemo-" + r["uid"], "dataset": "nemo", "family": "NEMO", "template": d,
                         "split": "test", "group": "nemo-" + r["uid"], "variant": "main", "raw_prompt": r["text"],
                         "gold_answer": None, "gold_spans": gs, "attr": None,
                         "policy": {"hard_deny_types": ["ID_NUMBER", "HEALTH", "RELIGION"], "recipient": "remote_llm"}})
        elif not any(by[x] for x in doms):
            break
        if k > 100000:
            break
    out = os.path.join(ROOT, "data", "w10")
    with open(os.path.join(out, "nemo_test.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "texts_nemo_test.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["case_id"], "text": r["raw_prompt"]}, ensure_ascii=False) + "\n")
    labs = {}
    for r in rows:
        for s in r["gold_spans"]:
            labs.setdefault(s["label"], [s["type"], s["sensitivity"], 0])[2] += 1
    print(len(rows), "records", len(doms), "domains")
    print(json.dumps(labs, indent=0))


if __name__ == "__main__":
    main()
