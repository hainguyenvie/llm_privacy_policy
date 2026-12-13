"""Week 10 data preparation (local, no LLM):
  * PUPA-unseen: the 289 prepared PUPA items NOT in the Week 9 locked 300 (configs/w9_dataset_manifest.json "rest";
    never evaluated in Week 9) -> W10 schema; gold spans = every occurrence of every PAPILLON PII unit (variants),
    types from the Week 9 local-7B typing mapped to the W10 canonical types; task_role unknown (no necessity labels);
    utility by judges (no exact answer).
  * detector input texts for every set: data/w10/texts_<ds>.jsonl {"id", "text"}.
Usage: python -I scripts/w10_prepare_data.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMAP = {"NAME": "NAME", "GEOLOCATION": "GEO", "TIME": "DATE", "AFFILIATION": "ORG", "OCCUPATION": "OTHER",
        "AGE": "AGE", "HEALTH_INFORMATION": "HEALTH", "URL": "URL", "GENDER": "GENDER", "FINANCIAL_INFORMATION": "MONEY",
        "EDUCATIONAL_RECORD": "OTHER", "MARITAL_STATUS": "MARITAL", "INCOME": "MONEY", "ETHNICITY": "ETHNICITY",
        "EMAIL": "EMAIL", "IP_ADDRESS": "IP_ADDRESS", "RELIGION": "RELIGION", "RACE": "ETHNICITY",
        "PHONE_NUMBER": "PHONE", "ID_NUMBER": "ID_NUMBER", "USERNAME": "USERNAME", "QUANTITY": "OTHER",
        "PRODUCT": "OTHER", "OTHER": "OTHER"}
HARD = ["ID_NUMBER", "HEALTH", "RELIGION"]
HIGH = {"ID_NUMBER", "HEALTH", "RELIGION", "ETHNICITY", "MONEY", "EMAIL", "PHONE"}


def pupa_unseen():
    man = json.load(open(os.path.join(ROOT, "configs", "w9_dataset_manifest.json")))
    rest = set(man["pupa"]["splits"]["rest"])
    rows = []
    for x in open(os.path.join(ROOT, "data", "w9", "pupa.jsonl")):
        r = json.loads(x)
        if r["id"] not in rest:
            continue
        t = r["message"]
        spans = []
        for e, typ in r["pii_dict"].items():
            ct = TMAP.get(typ, "OTHER")
            for v in (r["variants_map"].get(e) or [e]):
                i = t.find(v)
                while v and i >= 0:
                    spans.append({"start": i, "end": i + len(v), "surface": v, "type": ct, "task_role": "unknown",
                                  "sensitivity": "HIGH" if ct in HIGH else "MEDIUM", "subject": "unknown",
                                  "hard_deny": ct in HARD, "derived": None})
                    i = t.find(v, i + 1)
        if not spans:
            continue
        rows.append({"case_id": r["id"], "dataset": "pupa", "family": "PUPA", "template": r["task_category"],
                     "split": "unseen", "group": r.get("conv_id") or r["id"], "variant": "main", "raw_prompt": t,
                     "gold_answer": None, "gold_spans": spans, "attr": None,
                     "policy": {"hard_deny_types": HARD, "recipient": "remote_llm"}})
    return rows


def main():
    d = os.path.join(ROOT, "data", "w10")
    rows = pupa_unseen()
    with open(os.path.join(d, "pupa_unseen_unseen.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("pupa_unseen", len(rows))
    for name in ("cs_dev", "cs_lock", "pupa_unseen_unseen"):
        with open(os.path.join(d, f"texts_{name}.jsonl"), "w") as f:
            for x in open(os.path.join(d, f"{name}.jsonl")):
                r = json.loads(x)
                f.write(json.dumps({"id": r["case_id"], "text": r["raw_prompt"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
