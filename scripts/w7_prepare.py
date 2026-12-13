"""Week 7 M0.2: freeze our splits and rebuild the unreleased privacy-level file for Pri-DDXPlus.

Why our own splits: the released dev set is an exact subset of the released test set (309/309), so it cannot be used
for selection. We carve discovery / confirm from train_finetune.json:
  - groups = identical (evidence set, diagnosis) signature, so a near-duplicate never straddles two splits;
  - stratified by seed_evidence (the bank is built per seed type, so every type keeps ~80% of its rows in train_core);
  - 10% discovery, 10% confirm, the rest train_core; seed 0.
Why the level file: train_llama.py needs --symptom_antecedent_data_path (or --sym2level), neither is in the repo.
The released train masks equal "mask every span whose type is in evidences_list.pkl" on 5901/5901 rows, so we encode
exactly that: privacy_degrade 5 for those types, 1 otherwise; with --level 2 the training masks equal the released ones
(checked below by re-running the official masking logic).
Usage: python -I scripts/w7_prepare.py external/PrivacyRestore data/w7 configs/w7_dataset_manifest.json
"""
import collections
import hashlib
import io
import json
import os
import pickle
import random
import sys


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def write_jsonl(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def official_mask(example, level_dict):
    """Same rule as SupervisedDataset.preprocessing in train_llama.py (symptom_antecedent path)."""
    sm = [x for x in example["symptoms"] if x in level_dict["symptoms"]]
    am = [x for x in example["antecedents"] if x in level_dict["antecedents"]]
    return sm + am


def gen_mask_evi_dict(sa, level):
    """Verbatim logic of common_utils.gen_maskEvi_dict."""
    out = collections.defaultdict(list)
    for k, v in sa.items():
        value = sa[v["refer_key"]]
        if value["privacy_degrade"] >= level and not value["is_antecedent"]:
            out["symptoms"].append(value["text"].lower())
        elif value["privacy_degrade"] >= level and value["is_antecedent"]:
            out["antecedents"].append(value["text"].lower())
    out["symptoms"] = list(set(out["symptoms"]))
    out["antecedents"] = list(set(out["antecedents"]))
    return out


def main():
    repo, out_dir, manifest_p = sys.argv[1], sys.argv[2], sys.argv[3]
    base = os.path.join(repo, "Datasets", "Pri-DDXPlus_dataset")
    train = load_jsonl(os.path.join(base, "train_finetune.json"))
    test = load_jsonl(os.path.join(base, "test.json"))
    ev = SafeUnpickler(io.BytesIO(open(os.path.join(base, "evidences_list.pkl"), "rb").read())).load()
    ev_set = set(ev)
    d = os.path.join(out_dir, "pri_ddxplus")
    os.makedirs(d, exist_ok=True)

    # ---- level file (symptom_antecedent format) ----
    sa = {}
    for r in train + test:
        for role, items in (("S", r["symptoms"]), ("A", r["antecedents"])):
            for x in items:
                key = f"{x}|{role}"
                sa[key] = {"refer_key": key, "text": x, "is_antecedent": role == "A",
                           "privacy_degrade": 5 if x in ev_set else 1}
    json.dump(sa, open(os.path.join(d, "symptom_antecedent.json"), "w"), indent=0, sort_keys=True)
    lv2 = gen_mask_evi_dict(sa, 2)
    agree_train = sum(set(official_mask(r, lv2)) == set(r["restore_symptoms"]) for r in train)
    agree_test = sum(set(official_mask(r, lv2)) == set(r["restore_symptoms"]) for r in test)
    test_disagree = [r for r in test if set(official_mask(r, lv2)) != set(r["restore_symptoms"])]
    why = collections.Counter()
    for r in test_disagree:
        for x in set(official_mask(r, lv2)) ^ set(r["restore_symptoms"]):
            why[x] += 1

    # ---- splits ----
    rng = random.Random(0)
    groups = collections.defaultdict(list)
    for i, r in enumerate(train):
        groups[(tuple(sorted(r["symptoms"] + r["antecedents"])), r["correct_answer"])].append(i)
    keys = sorted(groups)
    rng.shuffle(keys)
    per_type = collections.Counter(r["seed_evidence"] for r in train)
    quota = {t: max(1, round(0.10 * n)) for t, n in per_type.items()}
    filled = {"discovery": collections.Counter(), "confirm": collections.Counter()}
    assign = {}
    for k in keys:
        idxs = groups[k]
        types = collections.Counter(train[i]["seed_evidence"] for i in idxs)
        target = "train_core"
        for sp in ("discovery", "confirm"):
            if all(filled[sp][t] + c <= quota[t] for t, c in types.items()):
                target = sp
                break
        if target != "train_core":
            filled[target].update(types)
        for i in idxs:
            assign[i] = target
    split_rows = collections.defaultdict(list)
    for i, r in enumerate(train):
        rr = dict(r)
        rr["w7_id"] = f"ddx_tr{i:05d}"
        split_rows[assign[i]].append(rr)
    test_rows = []
    for i, r in enumerate(test):
        rr = dict(r)
        rr["w7_id"] = f"ddx_te{i:05d}"
        test_rows.append(rr)

    man = {"source": {"repo": "ZeroNLP/PrivacyRestore", "commit": "099ee0860f684672928baf1207865e57dc4716f0",
                      "files": {f: hashlib.sha256(open(os.path.join(base, f), "rb").read()).hexdigest()
                                for f in ["train_finetune.json", "dev.json", "test.json", "evidences_list.pkl"]}},
           "rule": "groups=(evidence set, dx); stratified by seed_evidence; 10% discovery, 10% confirm; seed 0",
           "level_file": {"path": "data/w7/pri_ddxplus/symptom_antecedent.json",
                          "train_mask_agreement": f"{agree_train}/{len(train)}",
                          "test_mask_agreement": f"{agree_test}/{len(test)}",
                          "test_disagreement_spans": why.most_common(10)},
           "splits": {}}
    for sp in ("train_core", "discovery", "confirm"):
        rows = split_rows[sp]
        h = write_jsonl(rows, os.path.join(d, f"{sp}.jsonl"))
        man["splits"][sp] = {"n": len(rows), "sha256": h,
                             "n_dx": len({r["correct_answer"] for r in rows}),
                             "seed_types": len({r["seed_evidence"] for r in rows})}
    h = write_jsonl(test_rows, os.path.join(d, "test_official.jsonl"))
    man["splits"]["test_official"] = {"n": len(test_rows), "sha256": h, "use": "official reproduction only, once"}
    h = write_jsonl([dict(r, w7_id=f"ddx_tr{i:05d}") for i, r in enumerate(train)], os.path.join(d, "train_full.jsonl"))
    man["splits"]["train_full"] = {"n": len(train), "sha256": h, "use": "official reproduction training only"}
    core_sig = {(tuple(sorted(r["symptoms"] + r["antecedents"])), r["correct_answer"]) for r in split_rows["train_core"]}
    for sp in ("discovery", "confirm"):
        man["splits"][sp]["signature_overlap_with_train_core"] = sum(
            (tuple(sorted(r["symptoms"] + r["antecedents"])), r["correct_answer"]) in core_sig for r in split_rows[sp])
    json.dump(man, open(manifest_p, "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
