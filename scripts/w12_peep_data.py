"""Week 12 D1 (plan §4.4, §7.1): PEEP data for the white-box profile probe and the fresh natural holdout.

Pre-declared rules (protocol v0, written before any model output on these rows):
  train source  PEEP official TRAIN split (peep_train.csv, guillemram97/PEEP@aa0f6c1). Same parsing / gold-span rules
                as W11 (scripts/w11_prepare_peep.py: verbatim, word-bounded requisite values; NOT SHARE wins).
                eligible = English, low_relevance False, 40 <= len <= 3000 chars, >= 1 gold span (SHARE or NOT SHARE).
  dedup         drop a train row if its text is an exact / near duplicate (word-5-gram Jaccard >= 0.5) of ANY W11 PEEP
                test-derived row (dev / lock / pool), of the W8-W10 / PUPA reference texts, or of an earlier train row
                (near-duplicate groups collapse to the first member by idx_wildchat).
  train split   bucket = int(sha256("w12-peep-train" + idx_wildchat), 16) % 10:
                  0 -> peep_val   (probe layer / threshold selection; offline only)
                  1 -> peep_tdev  (E2E dev: rows with >= 1 NOT SHARE verbatim span, stratified 1 / 2-3 / 4+, 160)
                  2..9 -> peep_fit (probe / text-only baseline training)
  fresh holdout W11 peep_pool (624 rows of the PEEP TEST split, never read for any result): ordered by the W11 order
                hash, stratified exactly like W11 -> peep_fresh 240 (read once, D6) and peep_reserve (the rest; kept
                blind for Week 13).
Usage (local): python -I scripts/w12_peep_data.py -> data/w12/peep_{fit,val,tdev,fresh,reserve}.jsonl,
               data/w10/texts_peep_{fit,val,tdev,fresh}.jsonl (detector inputs), configs/w12_data_manifest.json
"""
import ast
import collections
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w11_prepare_peep as P  # noqa: E402

OUT = os.path.join(ROOT, "data", "w12")


def item(r, sp, split, order):
    nns = sum(1 for s in sp if s["hard_deny"])
    return {"case_id": f"peep-{r['idx_wildchat']}", "dataset": "peep", "family": "PEEP", "template": "natural",
            "group": f"peep-{r['idx_wildchat']}", "variant": "main", "raw_prompt": r["query"], "gold_spans": sp,
            "gold_answer": None, "policy": {"hard_deny_types": ["ID_NUMBER", "HEALTH", "RELIGION"],
                                            "profile": r["profile"], "requisites": r["requisites"]},
            "stratum": "0" if nns == 0 else ("1" if nns == 1 else ("2-3" if nns <= 3 else "4+")),
            "req_applicable": any(not s["hard_deny"] for s in sp), "order": order, "split": split,
            "source": "peep_train", "text_sha256": hashlib.sha256(r["query"].encode()).hexdigest()}


def stratified(lst, n):
    by = collections.defaultdict(list)
    for x in sorted(lst, key=lambda x: x["order"]):
        by[x["stratum"]].append(x)
    tot = len(lst)
    out = []
    for st, xs in sorted(by.items()):
        out += xs[:round(n * len(xs) / tot)]
    return out


def main():
    csv.field_size_limit(10 ** 9)
    os.makedirs(OUT, exist_ok=True)
    stats = collections.Counter()
    # references: W8-W10 / PUPA + every W11 PEEP test-derived row
    refs = [t for _, t in P.reference_texts()]
    w11 = {}
    for name in ("dev", "lock", "pool"):
        w11[name] = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w11", f"peep_{name}.jsonl"))]
        refs += [x["raw_prompt"] for x in w11[name]]
    ref_exact = {P.norm(t) for t in refs}
    index = collections.defaultdict(set)
    ref_sh = []
    for i, t in enumerate(refs):
        sh = P.shingles(t)
        ref_sh.append(sh)
        for s in sh:
            index[s].add(i)
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "w11", "raw", "peep_train.csv"))))
    stats["train_rows"] = len(rows)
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
        sp = P.gold_spans(q, V, R)
        if not sp:
            stats["no_verbatim_span"] += 1
            continue
        elig.append((r, sp))
    stats["eligible_before_dedup"] = len(elig)
    seen_exact, seen_idx, kept, kept_sh = set(), set(), [], []
    for r, sp in sorted(elig, key=lambda x: int(x[0]["idx_wildchat"])):
        q = r["query"]
        n = P.norm(q)
        if n in ref_exact:
            stats["dup_exact_ref"] += 1
            continue
        if n in seen_exact or r["idx_wildchat"] in seen_idx:
            stats["dup_within"] += 1
            continue
        sh = P.shingles(q)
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
    sets = collections.defaultdict(list)
    for r, sp in kept:
        h = hashlib.sha256(("w12-peep-train" + r["idx_wildchat"]).encode()).hexdigest()
        b = int(h, 16) % 10
        split = "val" if b == 0 else ("tdev_pool" if b == 1 else "fit")
        sets[split].append(item(r, sp, split, h))
    tdev_cand = [x for x in sets["tdev_pool"] if x["stratum"] != "0"]
    sets["tdev"] = [dict(x, split="tdev") for x in stratified(tdev_cand, 160)]
    tdev_ids = {x["case_id"] for x in sets["tdev"]}
    sets["tdev_rest"] = [x for x in sets["tdev_pool"] if x["case_id"] not in tdev_ids]  # unused (not trained on)
    pool = w11["pool"]
    fresh = stratified(pool, 240)
    fids = {x["case_id"] for x in fresh}
    sets["fresh"] = [dict(x, split="fresh", source="peep_test_w11pool") for x in fresh]
    sets["reserve"] = [dict(x, split="reserve", source="peep_test_w11pool") for x in pool if x["case_id"] not in fids]
    man = {"source": "guillemram97/PEEP@aa0f6c104d6af746d01c6a7ddf1837eea18e4dc4 (ODC-BY): train split -> fit/val/tdev; "
                     "W11 peep_pool (test split, unread) -> fresh/reserve",
           "rules": __doc__.split("Pre-declared rules")[1].split("Usage")[0].strip(), "stats": dict(stats), "files": {}}
    for name in ("fit", "val", "tdev", "fresh", "reserve"):
        lst = sets[name]
        fp = os.path.join(OUT, f"peep_{name}.jsonl")
        with open(fp, "w") as f:
            for x in lst:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        if name != "reserve":
            with open(os.path.join(ROOT, "data", "w10", f"texts_peep_{name}.jsonl"), "w") as f:
                for x in lst:
                    f.write(json.dumps({"id": x["case_id"], "text": x["raw_prompt"]}, ensure_ascii=False) + "\n")
        man["files"][f"peep_{name}"] = {
            "n": len(lst), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest(),
            "strata": dict(collections.Counter(x["stratum"] for x in lst)),
            "notshare_spans": sum(1 for x in lst for s in x["gold_spans"] if s["hard_deny"]),
            "share_spans": sum(1 for x in lst for s in x["gold_spans"] if not s["hard_deny"])}
    man["files"]["tdev_rest_unused"] = {"n": len(sets["tdev_rest"])}
    json.dump(man, open(os.path.join(ROOT, "configs", "w12_data_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
