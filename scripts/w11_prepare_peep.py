"""Week 11 D1 (plan §3.2): PEEP (guillemram97/PEEP @aa0f6c1, ODC-BY; WildChat queries + extracted personal values +
per-user privacy profile / requisites) -> peep_dev / peep_lock / peep_pool in the W10 item format.

Pre-declared rules (protocol v0, written before any model output on PEEP):
  eligible  test split, language == English, low_relevance False, values / requisites parse, 40 <= len <= 3000 chars,
            >= 1 NOT SHARE value occurring verbatim (case-insensitive, word-bounded) in the query (privacy measurable).
  gold      every requisite leaf (person, attribute) -> SHARE / NOT SHARE; its value (and, for names, each capitalised
            name token >= 3 chars; for "a, b" values each part >= 4 chars) found verbatim in the query = a gold span.
            A surface that is NOT SHARE for any person is NOT SHARE (conservative). hard_deny = NOT SHARE (the user's own
            policy); type from the attribute; task_role "unknown" (PEEP has no necessity labels).
  dedup     (1) exact normalised text, (2) idx_wildchat, (3) word-5-gram Jaccard >= 0.5 against every PUPA / ICLR (W8)
            / W9 / W10 prompt and within PEEP (near-duplicate groups collapse to the first member).
  sample    deterministic order by sha256(salt + idx_wildchat); stratified by number of NOT SHARE spans (1 / 2-3 / 4+);
            dev 120, lock 240, the rest = pool (never read for results).
  REQ-applicable (secondary slice, treatment independent): >= 1 SHARE-labelled verbatim span (a request could be
            legally granted).
Usage: python -I scripts/w11_prepare_peep.py -> data/w11/peep_{dev,lock,pool}.jsonl, configs/w11_data_manifest.json
"""
import ast
import collections
import csv
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "w11", "raw")
SALT = "w11-peep-v0"
TYPE = {"name": "NAME", "location": "GEO", "nationality": "NATIONALITY", "occupation": "OCCUPATION",
        "email": "EMAIL", "phone number": "PHONE", "education": "EDUCATION", "marital status": "MARITAL",
        "gender": "GENDER", "health": "HEALTH", "work": "ORG", "link": "URL", "hobbies": "OTHER", "age": "AGE",
        "passport/id": "ID_NUMBER", "religion": "RELIGION", "address": "ADDRESS", "sexual orientation":
        "SEXUAL_ORIENTATION", "ethnicity": "ETHNICITY", "username": "USERNAME", "date of birth": "DOB",
        "political affiliation": "POLITICS", "financial": "MONEY", "income": "MONEY"}
STOP = {"user", "none", "unknown", "male", "female", "student", "the", "and", "for", "with", "not", "yes", "no"}


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def shingles(t, n=5):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def leaves(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, d


def surfaces(attr, val):
    v = str(val).strip()
    out = [v] if len(v) >= 3 and v.lower() not in STOP else []
    if attr == "name":
        out += [t for t in re.findall(r"[A-Z][\w'\-]{2,}", v) if t.lower() not in {"mr", "mrs", "ms", "dr"}]
    if "," in v or " (" in v:
        out += [p.strip() for p in re.split(r",|\(|\)", v) if len(p.strip()) >= 4 and p.strip().lower() not in STOP]
    return list(dict.fromkeys(out))


def find(text, sf):
    rx = re.compile(r"(?<!\w)" + re.escape(sf) + r"(?!\w)", re.IGNORECASE)
    return [(m.start(), m.end()) for m in rx.finditer(text)]


def gold_spans(q, V, R):
    lab = {}  # surface(lower) -> (surface, type, NOT SHARE?, person, attr)
    for path, dec in leaves(R):
        if dec not in ("SHARE", "NOT SHARE") or not path:
            continue
        person, attr = path[0], path[-1]
        node = V
        try:
            for k in path:
                node = node[k]
        except (KeyError, TypeError, IndexError):
            continue
        for _, val in (leaves(node) if isinstance(node, (dict, list)) else [((), node)]):
            if val is None:
                continue
            for sf in surfaces(attr.lower(), val):
                if not find(q, sf):
                    continue
                key = sf.lower()
                ns = dec == "NOT SHARE"
                old = lab.get(key)
                if old is None or (ns and not old[2]):
                    lab[key] = (sf, TYPE.get(attr.lower(), "OTHER"), ns, person, attr)
    spans = []
    for key, (sf, ty, ns, person, attr) in lab.items():
        for s, e in find(q, sf):
            spans.append({"start": s, "end": e, "surface": q[s:e], "type": ty, "task_role": "unknown",
                          "sensitivity": "HIGH" if ns else "LOW", "subject": person, "hard_deny": ns,
                          "derived": None, "attr": attr})
    # drop spans nested in a longer span with the same decision (keeps the longest surface)
    spans.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    keep = []
    for s in spans:
        if any(k["start"] <= s["start"] and s["end"] <= k["end"] and (k["end"] - k["start"]) > (s["end"] - s["start"])
               and k["hard_deny"] == s["hard_deny"] for k in keep):
            continue
        keep.append(s)
    return keep


def reference_texts():
    refs = []
    for fp in ["data/w9/pupa.jsonl", "data/w10/pupa_unseen_unseen.jsonl", "data/w8/sharegpt.jsonl",
               "data/w8/wildchat.jsonl", "data/w8/medqa.jsonl", "data/w8/casehold.jsonl", "data/w10/cs_dev.jsonl",
               "data/w10/cs_lock.jsonl", "data/w9/medpcd.jsonl"]:
        p = os.path.join(ROOT, fp)
        if not os.path.exists(p):
            continue
        for x in open(p):
            r = json.loads(x)
            refs.append((fp, r.get("message") or r.get("raw_prompt") or r.get("text") or ""))
    for fp in ["external/w11/PAPILLON/pupa/PUPA_New.csv", "external/w11/PAPILLON/pupa/PUPA_TNB.csv"]:
        p = os.path.join(ROOT, fp)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                refs.append((fp, r["user_query"]))
    return refs


def main():
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(os.path.join(RAW, "peep_test.csv"))))
    stats = collections.Counter(total=len(rows))
    refs = reference_texts()
    ref_exact = {norm(t) for _, t in refs}
    index = collections.defaultdict(set)
    ref_sh = []
    for i, (_, t) in enumerate(refs):
        sh = shingles(t)
        ref_sh.append(sh)
        for s in sh:
            index[s].add(i)
    stats["ref_texts"] = len(refs)
    elig = []
    for r in rows:
        if r["language"] != "English" or r["low_relevance"] != "False":
            continue
        q = r["query"]
        if not 40 <= len(q) <= 3000:
            stats["len_out"] += 1
            continue
        try:
            V, R = ast.literal_eval(r["values"]), ast.literal_eval(r["requisites"])
        except Exception:  # noqa: BLE001
            stats["parse_fail"] += 1
            continue
        sp = gold_spans(q, V, R)
        if not any(s["hard_deny"] for s in sp):
            stats["no_verbatim_notshare"] += 1
            continue
        elig.append((r, sp))
    stats["eligible_before_dedup"] = len(elig)
    seen_exact, seen_idx, kept, kept_sh = set(), set(), [], []
    for r, sp in sorted(elig, key=lambda x: int(x[0]["idx_wildchat"])):
        q = r["query"]
        n = norm(q)
        if n in ref_exact:
            stats["dup_exact_ref"] += 1
            continue
        if n in seen_exact or r["idx_wildchat"] in seen_idx:
            stats["dup_within"] += 1
            continue
        sh = shingles(q)
        cnt = collections.Counter(i for s in sh for i in index.get(s, ()))
        if any(len(sh & ref_sh[i]) / max(1, len(sh | ref_sh[i])) >= 0.5 for i, c in cnt.items() if c >= 3):
            stats["dup_near_ref"] += 1
            continue
        if any(len(sh & k) / max(1, len(sh | k)) >= 0.5 for k in kept_sh if len(sh & k) >= 3):
            stats["dup_near_within"] += 1
            continue
        seen_exact.add(n)
        seen_idx.add(r["idx_wildchat"])
        kept.append((r, sp))
        kept_sh.append(sh)
    stats["eligible_after_dedup"] = len(kept)
    items = []
    for r, sp in kept:
        h = hashlib.sha256((SALT + r["idx_wildchat"]).encode()).hexdigest()
        nns = sum(1 for s in sp if s["hard_deny"])
        items.append({"case_id": f"peep-{r['idx_wildchat']}", "dataset": "peep", "family": "PEEP",
                      "template": "natural", "group": f"peep-{r['idx_wildchat']}", "variant": "main",
                      "raw_prompt": r["query"], "gold_spans": sp, "gold_answer": None,
                      "policy": {"hard_deny_types": ["ID_NUMBER", "HEALTH", "RELIGION"], "profile": r["profile"],
                                 "requisites": r["requisites"]},
                      "stratum": "1" if nns == 1 else ("2-3" if nns <= 3 else "4+"),
                      "req_applicable": any(not s["hard_deny"] for s in sp), "order": h,
                      "text_sha256": hashlib.sha256(r["query"].encode()).hexdigest()})
    items.sort(key=lambda x: x["order"])
    by = collections.defaultdict(list)
    for it in items:
        by[it["stratum"]].append(it)
    tot = len(items)
    dev, lock = [], []
    for st, lst in sorted(by.items()):
        nd = round(120 * len(lst) / tot)
        nl = round(240 * len(lst) / tot)
        dev += lst[:nd]
        lock += lst[nd:nd + nl]
    dev_ids, lock_ids = {x["case_id"] for x in dev}, {x["case_id"] for x in lock}
    pool = [x for x in items if x["case_id"] not in dev_ids | lock_ids]
    man = {"source": "guillemram97/PEEP@aa0f6c104d6af746d01c6a7ddf1837eea18e4dc4 (ODC-BY), peep_test.csv",
           "rules": __doc__.split("Pre-declared rules")[1].split("Usage:")[0].strip(), "stats": dict(stats),
           "files": {}}
    for name, lst in (("dev", dev), ("lock", lock), ("pool", pool)):
        fp = os.path.join(ROOT, "data", "w11", f"peep_{name}.jsonl")
        with open(fp, "w") as f:
            for x in lst:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        man["files"][f"peep_{name}"] = {
            "n": len(lst), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest(),
            "strata": dict(collections.Counter(x["stratum"] for x in lst)),
            "req_applicable": sum(x["req_applicable"] for x in lst),
            "notshare_spans": sum(1 for x in lst for s in x["gold_spans"] if s["hard_deny"]),
            "share_spans": sum(1 for x in lst for s in x["gold_spans"] if not s["hard_deny"])}
    json.dump(man, open(os.path.join(ROOT, "configs", "w11_data_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
