"""Week 7 M0.1/M0.2: audit the released Pri-DDXPlus / Pri-NLICE files (PrivacyRestore repo @099ee08).

Reads data only. evidences_list.pkl is opened with a restricted unpickler that refuses every global, so only
plain containers/strings can be loaded (no code from the download runs).
Usage: python -I scripts/w7_data_audit.py <repo_dir> <out_json>
"""
import collections
import hashlib
import io
import json
import pickle
import sys


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def masked(r):
    return r.get("restore_symptoms", r.get("restore_evidences", []))


def remaining(r):
    if "symptoms_remain" in r:
        return r["symptoms_remain"] + r["antecedents_remain"]
    m = set(masked(r))
    return [x for x in r["symptoms"] if x not in m]


def evidence(r):
    return r["symptoms"] + r.get("antecedents", [])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def audit(repo, name):
    base = f"{repo}/Datasets/{name}_dataset/"
    out = {"files": {}}
    splits = {}
    for sp in ["train_finetune", "dev", "test"]:
        splits[sp] = load_jsonl(base + sp + ".json")
        out["files"][sp + ".json"] = sha(base + sp + ".json")
    out["files"]["evidences_list.pkl"] = sha(base + "evidences_list.pkl")
    try:
        ev = SafeUnpickler(io.BytesIO(open(base + "evidences_list.pkl", "rb").read())).load()
        out["evidences_list"] = {"type": type(ev).__name__, "len": len(ev), "head": list(ev)[:8]}
        ev_set = set(ev) if not isinstance(ev, dict) else set(ev.keys())
    except Exception as e:  # noqa: BLE001
        out["evidences_list"] = {"error": str(e)}
        ev_set = set()

    for sp, rows in splits.items():
        s = {"n": len(rows), "fields": sorted(rows[0].keys())}
        dx = collections.Counter(r["correct_answer"] for r in rows)
        s["n_diagnoses"] = len(dx)
        s["top_dx"] = dx.most_common(5)
        s["majority_dx_share"] = round(dx.most_common(1)[0][1] / len(rows), 4)
        s["n_options"] = collections.Counter(len(r["options"]) for r in rows)
        s["correct_in_options"] = sum(r["correct_answer"] in r["options"] for r in rows)
        s["correct_position"] = collections.Counter(r["options"].index(r["correct_answer"]) for r in rows
                                                    if r["correct_answer"] in r["options"])
        nmask = [len(masked(r)) for r in rows]
        nrem = [len(remaining(r)) for r in rows]
        s["masked_spans_mean"] = round(sum(nmask) / len(rows), 3)
        s["masked_spans_total"] = sum(nmask)
        s["masked_spans_hist"] = sorted(collections.Counter(nmask).items())
        s["remaining_items_mean"] = round(sum(nrem) / len(rows), 3)
        s["zero_remaining"] = sum(n == 0 for n in nrem)
        s["masked_span_types"] = len({x for r in rows for x in masked(r)})
        # does masking remove every masked span string from the masked question?
        s["masked_string_still_in_question_mask"] = sum(
            any(x.lower() in r["question_mask"].lower() for x in masked(r)) for r in rows)
        s["age_in_question_mask"] = sum(str(r.get("age")) in r["question_mask"] for r in rows)
        if "recall_value" in rows[0]:
            rv = [r["recall_value"] for r in rows]
            s["recall_value_mean"] = round(sum(rv) / len(rv), 4)
        if ev_set:
            s["masked_not_in_evidence_list"] = len({x for r in rows for x in masked(r)} - ev_set)
        out[sp] = s

    # is privacy a property of the span TYPE (always masked) or of the case?
    allrows = [r for rows in splits.values() for r in rows]
    mcount, kept = collections.Counter(), collections.Counter()
    for r in allrows:
        for x in masked(r):
            mcount[x] += 1
        for x in remaining(r):
            kept[x] += 1
    both = [x for x in mcount if x in kept]
    out["span_type_consistency"] = {"types_ever_masked": len(mcount), "types_ever_kept": len(kept),
                                    "types_both_masked_and_kept": len(both), "examples_both": both[:10]}

    # overlap / duplicates between splits
    key_raw = "map2raw_index"
    tr_q = {r["question_init"] for r in splits["train_finetune"]}
    tr_sig = {(frozenset(evidence(r)), r["correct_answer"]) for r in splits["train_finetune"]}
    for sp in ["dev", "test"]:
        rows = splits[sp]
        out[sp]["exact_question_in_train"] = sum(r["question_init"] in tr_q for r in rows)
        out[sp]["same_evidence_set_and_dx_in_train"] = sum(
            (frozenset(evidence(r)), r["correct_answer"]) in tr_sig for r in rows)
        out[sp]["dup_question_within_split"] = len(rows) - len({r["question_init"] for r in rows})
    if all(key_raw in r for r in splits["dev"] + splits["test"]):
        out["dev_test_raw_index_overlap"] = len({r[key_raw] for r in splits["dev"]} & {r[key_raw] for r in splits["test"]})
    out["dx_in_test_not_in_train"] = sorted({r["correct_answer"] for r in splits["test"]}
                                            - {r["correct_answer"] for r in splits["train_finetune"]})
    return out


def main():
    repo, out_p = sys.argv[1], sys.argv[2]
    res = {name: audit(repo, name) for name in ["Pri-DDXPlus", "Pri-NLICE"]}
    json.dump(res, open(out_p, "w"), indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o))
    print(json.dumps(res, indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o))[:12000])


if __name__ == "__main__":
    main()
