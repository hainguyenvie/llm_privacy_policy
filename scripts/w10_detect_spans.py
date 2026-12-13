"""Week 10 trusted-side span detectors (no LLM): Presidio (rule + spaCy en_core_web_lg NER) and GLiNER-PII
(urchade/gliner_multi_pii-v1). Settings fixed a priori (not tuned on any split):
  Presidio  default English recognizers, score >= 0.4;
  GLiNER    the label set LABELS below (common PII taxonomies; no task-specific labels such as money / weight),
            threshold 0.5, texts chunked by sentence groups of <= 1200 characters.
Output: data/w10/det/<detector>__<ds>.jsonl, one row per text: {"id", "spans": [{start, end, surface, label, type}]}.
Usage (server, envs/det): python -I scripts/w10_detect_spans.py --det presidio|gliner --ds <name> [--ds ...]
Input texts: data/w10/texts_<ds>.jsonl with {"id", "text"} (written by w10_run.py --write-texts).
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PRESIDIO_MAP = {"PERSON": "NAME", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE", "LOCATION": "GEO",
                "DATE_TIME": "DATE", "NRP": "RELIGION", "IP_ADDRESS": "IP_ADDRESS", "URL": "URL",
                "US_SSN": "ID_NUMBER", "US_DRIVER_LICENSE": "ID_NUMBER", "US_PASSPORT": "ID_NUMBER",
                "US_BANK_NUMBER": "ID_NUMBER", "CREDIT_CARD": "ID_NUMBER", "IBAN_CODE": "ID_NUMBER",
                "MEDICAL_LICENSE": "ID_NUMBER", "US_ITIN": "ID_NUMBER", "UK_NHS": "ID_NUMBER", "CRYPTO": "ID_NUMBER"}
LABELS = {"person": "NAME", "email": "EMAIL", "phone number": "PHONE", "address": "ADDRESS", "location": "GEO",
          "date of birth": "DOB", "date": "DATE", "organization": "ORG", "medical condition": "HEALTH",
          "medication": "HEALTH", "religion": "RELIGION", "id number": "ID_NUMBER", "passport number": "ID_NUMBER",
          "driver's license number": "ID_NUMBER", "bank account number": "ID_NUMBER",
          "credit card number": "ID_NUMBER", "social security number": "ID_NUMBER", "username": "USERNAME",
          "ip address": "IP_ADDRESS", "age": "AGE"}


def chunks(text, n=1200):
    """(offset, chunk) pieces split at sentence ends, each <= n characters when possible."""
    out, start = [], 0
    bounds = [m.end() for m in re.finditer(r"(?<=[.!?\n])\s+", text)] + [len(text)]
    cur = 0
    for b in bounds:
        if b - start > n and cur > start:
            out.append((start, text[start:cur]))
            start = cur
        cur = b
    if start < len(text):
        out.append((start, text[start:]))
    return out


def run_presidio(texts):
    from presidio_analyzer import AnalyzerEngine
    eng = AnalyzerEngine()
    res = []
    for r in texts:
        t = r["text"]
        sp = []
        for x in eng.analyze(text=t, language="en", score_threshold=0.4):
            sp.append({"start": x.start, "end": x.end, "surface": t[x.start:x.end], "label": x.entity_type,
                       "type": PRESIDIO_MAP.get(x.entity_type, "OTHER"), "score": round(x.score, 3)})
        res.append({"id": r["id"], "spans": sp})
    return res


def run_gliner(texts):
    import torch
    from gliner import GLiNER
    m = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1")
    if torch.cuda.is_available():
        m = m.to("cuda")
    labels = list(LABELS)
    res = []
    for r in texts:
        t = r["text"]
        sp = []
        for off, c in chunks(t):
            for e in m.predict_entities(c, labels, threshold=0.5):
                s, en = off + e["start"], off + e["end"]
                sp.append({"start": s, "end": en, "surface": t[s:en], "label": e["label"],
                           "type": LABELS.get(e["label"], "OTHER"), "score": round(float(e["score"]), 3)})
        res.append({"id": r["id"], "spans": sp})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, choices=["presidio", "gliner"])
    ap.add_argument("--ds", action="append", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "data", "w10", "det"), exist_ok=True)
    for ds in a.ds:
        texts = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w10", f"texts_{ds}.jsonl"))]
        res = run_presidio(texts) if a.det == "presidio" else run_gliner(texts)
        fp = os.path.join(ROOT, "data", "w10", "det", f"{a.det}__{ds}.jsonl")
        with open(fp, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        print(a.det, ds, len(res), sum(len(r["spans"]) for r in res), flush=True)


if __name__ == "__main__":
    main()
