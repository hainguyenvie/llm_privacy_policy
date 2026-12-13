"""Week 7 §6.2 check on Pri-SLJA (official repo data, external/PrivacyRestore/Datasets/Pri-SLJA_dataset): answer leakage
in the masked question and a client-side presence-only naive Bayes over evidence atoms (train statistics, Laplace).
Views: all atoms (client), keep_evidences (what the server sees as text), restore_evidences (the masked atoms).
Usage: python -I scripts/w7_local_nb_slja.py external/PrivacyRestore/Datasets/Pri-SLJA_dataset
"""
import collections
import json
import math
import os
import sys


def load(p):
    try:
        return json.load(open(p))
    except json.JSONDecodeError:
        return [json.loads(x) for x in open(p) if x.strip()]


def main():
    d = sys.argv[1]
    tr, te = load(os.path.join(d, "train_finetune.json")), load(os.path.join(d, "test.json"))
    ans = lambda r: r["answer"].strip().lower()  # noqa: E731
    inq = sum(ans(r) in r["question_mask"].lower() for r in te)
    print(f"test {len(te)}; answer string inside question_mask: {inq} ({100 * inq / len(te):.1f}%)")
    dx = collections.Counter(ans(r) for r in tr)
    N = len(tr)
    pres = collections.defaultdict(collections.Counter)
    for r in tr:
        for e in set(r["keep_evidences"] + r["restore_evidences"]):
            pres[e.lower()][ans(r)] += 1

    def sc(have, o):
        s = math.log((dx.get(o, 0) + 1) / (N + len(dx)))
        for e in have:
            if e in pres:
                p = (pres[e][o] + 1) / (dx.get(o, 0) + 2)
                s += math.log(p) - math.log(1 - p)
        return s

    for view in ("all", "keep", "restore"):
        ok = 0
        for r in te:
            ev = r["keep_evidences"] + r["restore_evidences"] if view == "all" else r[view + "_evidences"]
            have = {e.lower() for e in ev}
            opts = [v.strip().lower() for v in r["options"].values()]
            s = [sc(have, o) for o in opts]
            b = max(range(len(opts)), key=lambda j: s[j])
            ok += opts[b] == ans(r) and s.count(s[b]) == 1
        print(f"NB presence-only, view={view}: 4-option accuracy {100 * ok / len(te):.1f}%")


if __name__ == "__main__":
    main()
