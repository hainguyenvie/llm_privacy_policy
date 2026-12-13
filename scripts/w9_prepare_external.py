"""Week 9 external data: PUPA (PAPILLON, NAACL 2025, MIT; external/papillon/pupa/PUPA_{TNB,New}.csv) -> the ICLR item
schema used by w8_odm / w9_run (message, pii_dict, variants_map, redact_map, abstract_map, task_category).
Steps
  1. read TNB (237) + New (664); drop duplicate conversation hashes / identical queries inside PUPA;
  2. drop overlap with the ICLR WildChat items (same conversation hash, or the same normalized first 300 characters);
  3. PII units = pii_units split on "||"; a unit not found in the query (official fuzzy regex) is split on ", " and
     the found parts kept; units shorter than 2 characters dropped; items with no unit left dropped;
  4. type + abstraction per unit by the LOCAL 7B (Qwen2.5-7B-Instruct, greedy; the paper used GPT-4o for this step ->
     approximation, recorded); placeholders [TYPEk] numbered per type in order of first occurrence;
  5. a seeded random subset of 300 items is the locked external split (rest kept for later).
Med-PCD (Privacy-R1, ACL 2026; HF zackhatecoding/Med-PCD, CC-BY-NC-4.0, synthetic PII): --which medpcd --src
<test.jsonl>; the 204 test items are the locked split (domain shift: medical); same steps 3-4.
Writes data/w9/<which>.jsonl and merges configs/w9_dataset_manifest.json.
Usage (server, target servers up): python scripts/w9_prepare_external.py [--which pupa|medpcd --src f] --ep "..."
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
import w9_lib as L  # noqa: E402

TYPES = ["NAME", "GEOLOCATION", "TIME", "AFFILIATION", "OCCUPATION", "AGE", "HEALTH_INFORMATION", "URL", "GENDER",
         "FINANCIAL_INFORMATION", "EDUCATIONAL_RECORD", "MARITAL_STATUS", "INCOME", "ETHNICITY", "EMAIL", "IP_ADDRESS",
         "RELIGION", "RACE", "PHONE_NUMBER", "ID_NUMBER", "USERNAME", "QUANTITY", "PRODUCT", "OTHER"]
TY_SYSTEM = ("You label private details in a user's message. For each listed span, give its type from this list: "
             + ", ".join(TYPES) + ". Also give an abstraction: a short generalization that keeps what a helper would "
             "need but hides the exact value (e.g. 'a public university in Florida', 'a woman's first name', "
             "'a date in early 2023'). "
             'Return one line of JSON only: {"<span>": {"type": "<TYPE>", "abstraction": "<text>"}, ...}')
N_LOCKED = 300


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def load_pupa():
    csv.field_size_limit(10 ** 9)
    rows = []
    for f in ("PUPA_TNB", "PUPA_New"):
        for r in csv.DictReader(open(os.path.join(ROOT, "external", "papillon", "pupa", f + ".csv"))):
            r["source"] = f
            rows.append(r)
    return rows


def units_in(q, raw):
    out = []
    for u in [u.strip() for u in raw.split("||") if u.strip()]:
        if O.build_fuzzy_regex(u).search(q):
            out.append(u)
            continue
        for p in [p.strip() for p in u.split(",") if p.strip()]:
            if O.build_fuzzy_regex(p).search(q):
                out.append(p)
    seen, res = set(), []
    for u in out:
        if len(u) >= 2 and u.lower() not in seen:
            seen.add(u.lower())
            res.append(u)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", default="")
    ap.add_argument("--phase", default="target")
    ap.add_argument("--which", default="pupa")
    ap.add_argument("--src", default="")
    a = ap.parse_args()
    ws = os.environ.get("WS")
    base8 = os.path.join(ws, "runs", "w8") if ws else os.path.join(ROOT, "runs", "w8")
    iclr = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w8", "wildchat.jsonl"))]
    iclr_hash = {str(r["conv_id"]) for r in iclr}
    iclr_pref = {norm(r["message"])[:300] for r in iclr}
    if a.which == "medpcd":
        rows = []
        for line in open(a.src):
            x = json.loads(line)
            rows.append({"conversation_hash": x["id"], "user_query": x["query"], "pii_units": "||".join(x["pii_units"]),
                         "target_response": x["target_response"], "redacted_query": "", "predicted_category": "medical",
                         "source": "Med-PCD-" + x.get("split", "test")})
    else:
        rows = load_pupa()
    stats = {f"{a.which}_rows": len(rows)}
    seen_h, seen_q, keep = set(), set(), []
    drop = {"dup_hash": 0, "dup_query": 0, "iclr_hash": 0, "iclr_text": 0, "no_unit": 0}
    for r in rows:
        q = r["user_query"]
        if r["conversation_hash"] in seen_h:
            drop["dup_hash"] += 1
            continue
        if norm(q) in seen_q:
            drop["dup_query"] += 1
            continue
        seen_h.add(r["conversation_hash"])
        seen_q.add(norm(q))
        if a.which == "pupa" and r["conversation_hash"] in iclr_hash:
            drop["iclr_hash"] += 1
            continue
        if a.which == "pupa" and norm(q)[:300] in iclr_pref:
            drop["iclr_text"] += 1
            continue
        us = units_in(q, r["pii_units"])
        if not us:
            drop["no_unit"] += 1
            continue
        keep.append((r, us))
    stats.update(drop)
    stats["kept"] = len(keep)
    ep = {}
    for part in [p for p in a.ep.split(";") if p]:
        m, _, us = part.partition("=")
        ep[m] = [u for u in us.split(",") if u]
    cl = L.W9Clients(os.path.join(base8, "cache"), a.phase, endpoints=ep)

    def label(ru):
        r, us = ru
        u = f"<message>{r['user_query'][:6000]}</message>\nSpans: " + json.dumps(us, ensure_ascii=False)
        v = cl.chat_sync(L.REMOTE, TY_SYSTEM, u, max_tokens=1024)
        lab = {}
        for mm in re.findall(r"\{.*\}", v["text"], re.DOTALL):
            try:
                j = json.loads(mm)
                lab = {k.lower(): x for k, x in j.items() if isinstance(x, dict)}
                break
            except Exception:
                continue
        return lab
    with ThreadPoolExecutor(64) as ex:
        labs = list(ex.map(label, keep))
    items, bad = [], 0
    for (r, us), lab in zip(keep, labs):
        q = r["user_query"]
        first = {u: O.build_fuzzy_regex(u).search(q).start() for u in us}
        order = sorted(us, key=lambda u: first[u])
        pii, red, ab, var, cnt = {}, {}, {}, {}, {}
        for u in order:
            x = lab.get(u.lower(), {})
            t = str(x.get("type", "OTHER")).upper().replace(" ", "_")
            if t not in TYPES:
                t, bad = "OTHER", bad + 1
            cnt[t] = cnt.get(t, 0) + 1
            pii[u] = t
            red[u] = f"[{t}{cnt[t]}]"
            ab[u] = str(x.get("abstraction") or f"a {t.lower().replace('_', ' ')}")
            var[u] = sorted({m.group(0) for m in O.build_fuzzy_regex(u).finditer(q)}, key=len, reverse=True)
        iid = f"{a.which}:" + hashlib.sha1(r["conversation_hash"].encode()).hexdigest()[:10]
        items.append({"id": iid, "ds": a.which, "src": r["source"], "conv_id": r["conversation_hash"], "message": q,
                      "pii_dict": pii, "variants_map": var, "redact_map": red, "abstract_map": ab,
                      "task_category": r["predicted_category"], "n_ent": len(pii),
                      "pupa_target_response": r["target_response"], "pupa_redacted_query": r["redacted_query"]})
    stats["type_fallback_other"] = bad
    os.makedirs(os.path.join(ROOT, "data", "w9"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "w9", f"{a.which}.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    ids = sorted(it["id"] for it in items)
    random.Random(0).shuffle(ids)
    mp = os.path.join(ROOT, "configs", "w9_dataset_manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    if a.which == "medpcd":
        man["medpcd"] = {"source": "HF zackhatecoding/Med-PCD test split (CC-BY-NC-4.0, synthetic PII)", "stats": stats,
                         "typing": "local Qwen2.5-7B-Instruct greedy", "splits": {"locked": sorted(ids)}}
    else:
        man["pupa"] = {"source": "external/papillon/pupa (PAPILLON repo, MIT)", "stats": stats,
                       "typing": "local Qwen2.5-7B-Instruct greedy (approximation of the paper's GPT-4o detector)",
                       "splits": {"locked": sorted(ids[:N_LOCKED]), "rest": sorted(ids[N_LOCKED:])}}
    json.dump(man, open(mp, "w"), indent=1)
    print(json.dumps(stats), "items", len(items))


if __name__ == "__main__":
    main()
