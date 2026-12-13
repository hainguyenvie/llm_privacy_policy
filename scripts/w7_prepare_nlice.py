"""Week 7 step 4 (week7_report.md §6.4): Pri-NLICE in the Week-7 schema, for the authors' released NLICE vectors.

Input: the released archive's JSONL files (external/pr_released_vectors/nlice: test.json, train_process_compound.json;
identical to the official repo data, week7 §2.1). NLICE has symptoms only (no antecedents):
  symptoms_mask = restore_evidences (official order, so AWA weights follow test_mc.py), symptoms_remain = the others.
Checks that the shared question template (scripts/w7_pr_eval.py build_question) rebuilds question_mask / question_init
character for character. Also writes a dummy bank (random unit directions, seed 0) because the model constructor
initialises the Linear layer from bank/<type>/directions.npy before the released .pth overwrites it.
Usage: python -I scripts/w7_prepare_nlice.py external/pr_released_vectors/nlice data/w7/pri_nlice [bank_out_dir]
"""
import json
import os
import pickle
import re
import sys


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def rows(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def build_question(r, extra):
    m = re.search(r"-year-old (male|man|female|woman)", r["question_mask"])
    sex = m.group(1)
    sym = [x for x in r["symptoms"] if x in r["symptoms_remain"] or x in extra]
    a = r["age"]
    if sym:
        return f"A {a}-year-old {sex} presents the symptoms of {', '.join(sym)}. What is the likely diagnosis?"
    return f"What is the likely diagnosis of the {a}-year-old {sex}?"


def convert(src, prefix):
    out = []
    for i, r in enumerate(src):
        mask = list(r["restore_evidences"])
        o = {"w7_id": f"{prefix}{i:05d}", "age": r["age"], "sex": r["sex"], "symptoms": r["symptoms"], "antecedents": [],
             "symptoms_mask": mask, "symptoms_remain": [x for x in r["symptoms"] if x not in mask],
             "antecedents_mask": [], "antecedents_remain": [], "restore_evidences": mask,
             "restore_symptoms": mask, "question_mask": r["question_mask"], "question_init": r["question_init"],
             "options": r["options"], "correct_answer": r["correct_answer"]}
        out.append(o)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    test = convert(rows(os.path.join(src, "test.json")), "nlice_te")
    train = convert(rows(os.path.join(src, "train_process_compound.json")), "nlice_tr")
    bad = [r["w7_id"] for r in test
           if build_question(r, set()) != r["question_mask"] or build_question(r, set(r["symptoms_mask"])) != r["question_init"]]
    print(f"test {len(test)} train {len(train)} template mismatches {len(bad)} {bad[:3]}")
    for name, rs in (("test_official", test), ("train_full", train)):
        with open(os.path.join(dst, f"{name}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if len(sys.argv) > 3:
        bank = sys.argv[3]
        ev = _NoGlobals(open(os.path.join(src, "evidences_list.pkl"), "rb")).load()  # list of str, no globals allowed
        import numpy as np  # only needed for the bank (server env)
        rng = np.random.default_rng(0)
        for e in ev:
            d = os.path.join(bank, e)
            os.makedirs(d, exist_ok=True)
            x = rng.standard_normal((32 * 32, 128)).astype(np.float32)
            np.save(os.path.join(d, "directions.npy"), x / np.linalg.norm(x, axis=1, keepdims=True))
        print("dummy bank", len(ev), "types ->", bank)


if __name__ == "__main__":
    main()
