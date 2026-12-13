"""Week 14 new locked holdout (plan §2.1, protocol configs/w14_protocol_v0.yaml): PEEP-LONG.

Pre-declared rules (written before any W14 model output; only counts are printed):
  source    PEEP official TRAIN and TEST splits (guillemram97/PEEP@aa0f6c1, data/w11/raw), the rows that every earlier
            week excluded by the 40..3000-character rule: English, low_relevance False, 3000 < len(query) <= 8000.
  gold      same parsing / gold-span rules as W11-W13 (w11_prepare_peep.gold_spans: verbatim, word-bounded requisite
            values; NOT SHARE wins); keep rows with >= 1 NOT SHARE verbatim span.
  dedup     drop a row if it is an exact duplicate, or a near duplicate (word-5-gram Jaccard >= 0.5 OR containment of
            the shorter text >= 0.5) of any W8-W10 / PUPA reference text, any W11 PEEP row (dev / lock / pool), any
            W12 PEEP row (fit / val / tdev / fresh / reserve) or an earlier kept row (ordered by split, idx_wildchat).
  cap       if more than 320 rows survive: stratified (1 / 2-3 / 4+ NOT SHARE spans) by sha256("w14-peep-long" + id).
  role      LOCKED final holdout of Week 14 (G6). Read once, after protocol v1 freezes the finalists. Within-source
            (same PEEP annotation), natural length shift; NOT cross-source.
Usage (local): python -I scripts/w14_data.py -> data/w14/peep_long.jsonl, data/w10/texts_peep_long.jsonl,
               configs/w14_data_manifest.json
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
import w12_peep_data as PD  # noqa: E402

OUT = os.path.join(ROOT, "data", "w14")
CAP = 320


def near(sh, other):
    inter = len(sh & other)
    if inter < 3:
        return False
    return inter / max(1, len(sh | other)) >= 0.5 or inter / max(1, min(len(sh), len(other))) >= 0.5


def main():
    csv.field_size_limit(10 ** 9)
    os.makedirs(OUT, exist_ok=True)
    stats = collections.Counter()
    refs = [t for _, t in P.reference_texts()]
    for name in ("dev", "lock", "pool"):
        refs += [json.loads(x)["raw_prompt"] for x in open(os.path.join(ROOT, "data", "w11", f"peep_{name}.jsonl"))]
    for name in ("fit", "val", "tdev", "fresh", "reserve"):
        refs += [json.loads(x)["raw_prompt"] for x in open(os.path.join(ROOT, "data", "w12", f"peep_{name}.jsonl"))]
    stats["ref_texts"] = len(refs)
    ref_exact = {P.norm(t) for t in refs}
    index = collections.defaultdict(set)
    ref_sh = []
    for i, t in enumerate(refs):
        sh = P.shingles(t)
        ref_sh.append(sh)
        for s in sh:
            index[s].add(i)
    elig = []
    for split in ("train", "test"):
        for r in csv.DictReader(open(os.path.join(ROOT, "data", "w11", "raw", f"peep_{split}.csv"))):
            if r["language"] != "English" or r["low_relevance"] != "False":
                continue
            q = r["query"]
            if not 3000 < len(q) <= 8000:
                continue
            stats[f"len_ok_{split}"] += 1
            try:
                V, R = ast.literal_eval(r["values"]), ast.literal_eval(r["requisites"])
            except Exception:  # noqa: BLE001
                stats["parse_fail"] += 1
                continue
            sp = P.gold_spans(q, V, R)
            if not any(s["hard_deny"] for s in sp):
                stats["no_verbatim_notshare"] += 1
                continue
            elig.append((split, r, sp))
    stats["eligible_before_dedup"] = len(elig)
    kept, kept_sh, seen = [], [], set()
    for split, r, sp in sorted(elig, key=lambda x: (x[0], int(x[1]["idx_wildchat"]))):
        q = r["query"]
        n = P.norm(q)
        if n in ref_exact or n in seen or f"peep-{r['idx_wildchat']}" in {k["case_id"] for k in kept}:
            stats["dup_exact"] += 1
            continue
        sh = P.shingles(q)
        cnt = collections.Counter(i for s in sh for i in index.get(s, ()))
        if any(near(sh, ref_sh[i]) for i, c in cnt.items() if c >= 3):
            stats["dup_near_ref"] += 1
            continue
        if any(near(sh, k) for k in kept_sh):
            stats["dup_near_within"] += 1
            continue
        seen.add(n)
        h = hashlib.sha256(("w14-peep-long" + r["idx_wildchat"]).encode()).hexdigest()
        x = PD.item(r, sp, "long", h)
        x["source"] = f"peep_{split}_long"
        kept.append(x)
        kept_sh.append(sh)
    stats["eligible_after_dedup"] = len(kept)
    lst = PD.stratified(kept, CAP) if len(kept) > CAP else sorted(kept, key=lambda x: x["order"])
    fp = os.path.join(OUT, "peep_long.jsonl")
    with open(fp, "w") as f:
        for x in lst:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(ROOT, "data", "w10", "texts_peep_long.jsonl"), "w") as f:
        for x in lst:
            f.write(json.dumps({"id": x["case_id"], "text": x["raw_prompt"]}, ensure_ascii=False) + "\n")
    man = {"source": "guillemram97/PEEP@aa0f6c104d6af746d01c6a7ddf1837eea18e4dc4 (ODC-BY): train + test rows with "
                     "3000 < len <= 8000 chars (excluded by the W11-W13 length rule, never read)",
           "rules": __doc__.split("Pre-declared rules")[1].split("Usage")[0].strip(), "stats": dict(stats),
           "files": {"peep_long": {
               "n": len(lst), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest(),
               "strata": dict(collections.Counter(x["stratum"] for x in lst)),
               "source_split": dict(collections.Counter(x["source"] for x in lst)),
               "chars_median": sorted(len(x["raw_prompt"]) for x in lst)[len(lst) // 2],
               "notshare_spans": sum(1 for x in lst for s in x["gold_spans"] if s["hard_deny"]),
               "share_spans": sum(1 for x in lst for s in x["gold_spans"] if not s["hard_deny"])}},
           "other_sets": "training / selection sets unchanged from configs/w12_data_manifest.json (peep_fit 2668, "
                         "peep_val 322); peep_tdev 160 exploratory; W11 lock / W12 fresh / W13 reserve historical only"}
    json.dump(man, open(os.path.join(ROOT, "configs", "w14_data_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
