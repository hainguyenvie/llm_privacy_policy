"""Week 7 option A (user decision 15/11): hypotheses run with the AUTHORS' released vectors, which were trained on all
train rows, so the only data they never saw is the official test set (dev is a subset of test). The test set is split
once into two halves: A (discovery: look, choose) and B (confirm: frozen tests only).
  - groups = identical (evidence set, diagnosis) signature, so near-duplicates (190 duplicate questions in test) never
    straddle the halves;
  - stratified by diagnosis; seed 0; groups are assigned greedily to the half that is further below 50% for that dx.
Usage: python -I scripts/w7_test_split.py data/w7/pri_ddxplus configs/w7_dataset_manifest.json [manifest key prefix]
       (Pri-NLICE: data/w7/pri_nlice ... nlice_ ; files keep the same names inside the dataset dir)
"""
import collections
import hashlib
import json
import os
import random
import sys


def main():
    d, man_p = sys.argv[1], sys.argv[2]
    pre = sys.argv[3] if len(sys.argv) > 3 else ""
    rows = [json.loads(x) for x in open(os.path.join(d, "test_official.jsonl")) if x.strip()]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(tuple(sorted(r["symptoms"] + r["antecedents"])), r["correct_answer"])].append(r)
    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # big groups first, stable within size (shuffled order)
    tot = collections.Counter(r["correct_answer"] for r in rows)
    got = {"A": collections.Counter(), "B": collections.Counter()}
    out = {"A": [], "B": []}
    for k in keys:
        dx = k[1]
        n = len(groups[k])
        h = "A" if got["A"][dx] <= got["B"][dx] else "B"
        got[h][dx] += n
        out[h].extend(groups[k])
    man = json.load(open(man_p))
    for h, name in (("A", "testA_discovery"), ("B", "testB_confirm")):
        p = os.path.join(d, f"{name}.jsonl")
        with open(p, "w") as f:
            for r in sorted(out[h], key=lambda r: r["w7_id"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        man["splits"][pre + name] = {"n": len(out[h]), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
                               "n_dx": len({r["correct_answer"] for r in out[h]}),
                               "use": "option A: authors' released vectors; A = discovery, B = confirm only"}
    sig = lambda r: (tuple(sorted(r["symptoms"] + r["antecedents"])), r["correct_answer"])  # noqa: E731
    man["splits"][pre + "testB_confirm"]["signature_overlap_with_A"] = len({sig(r) for r in out["A"]} & {sig(r) for r in out["B"]})
    man[pre + "test_split_rule"] = "test halves: groups=(evidence set, dx), stratified by dx, seed 0 (scripts/w7_test_split.py)"
    json.dump(man, open(man_p, "w"), indent=1)
    for h in "AB":
        c = collections.Counter(r["correct_answer"] for r in out[h])
        print(h, len(out[h]), "top:", c.most_common(4))
    print("overlap", man["splits"][pre + "testB_confirm"]["signature_overlap_with_A"])


if __name__ == "__main__":
    main()
