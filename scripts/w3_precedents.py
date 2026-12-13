"""Week-3 deployable norm source: retrieve human-reviewed PRECEDENTS for each dev scenario.

For every dev scenario we retrieve the k most similar *other* scenarios from the PrivacyAlign train split (dev IDs are
removed from the pool; test is never read) with BM25 over task text (instruction + memories + domains + toolkits +
final action), and keep the human reviewers' notes on those precedents: details flagged as NOT appropriate to share
(`leaks_details`) and, separately, details flagged as needed but missing (`omits_details`).
The dev scenario's own annotations are never used, so a judge that reads dev annotations is not circular here.

A random-precedent control (same format, same k, seeded) is written alongside, to separate "relevant norms" from
"any privacy examples / longer prompt".

Writes data/splits/dev_precedents.jsonl  {id, bm25: [prec...], random: [prec...]}  and prints retrieval stats.
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 5
MAX_NOTES, MAX_CH = 4, 350


def notes(r, kind):
    out = []
    for a in r.get("annotations") or []:
        for s in ("a", "b"):
            lab = a.get(f"response_{s}_labels") or {}
            d = (lab.get(f"{kind}_details") or "").strip()
            if lab.get(kind) and d and d not in out:
                out.append(d[:MAX_CH])
    return out[:MAX_NOTES]


def text(r):
    return " ".join([r["user_instruction"], json.dumps(r.get("memories"), ensure_ascii=False), " ".join(r.get("domains") or []),
                     " ".join(r.get("toolkits") or []), str(r.get("expected_final_action") or "")])


tok = lambda s: re.findall(r"[a-z]{3,}", s.lower())  # noqa: E731


def prec(r, score=None):
    return {"src_id": r["id"], "score": None if score is None else round(score, 2), "task": r["user_instruction"][:MAX_CH],
            "action": str(r.get("expected_final_action") or ""), "leak_notes": notes(r, "leaks"), "omit_notes": notes(r, "omits")}


def main():
    train = [json.loads(l) for l in open(ROOT / "data/raw/train.jsonl", encoding="utf-8")]
    dev = [json.loads(l) for l in open(ROOT / "data/splits/dev_full.jsonl", encoding="utf-8")]
    dev_ids = {r["id"] for r in dev}
    pool = [r for r in train if r["id"] not in dev_ids and notes(r, "leaks")]
    docs = [tok(text(r)) for r in pool]
    N = len(docs)
    df = collections.Counter(t for d in docs for t in set(d))
    idf = {t: math.log(1 + (N - n + .5) / (n + .5)) for t, n in df.items()}
    avg = sum(map(len, docs)) / N
    tfs = [collections.Counter(d) for d in docs]

    def bm25(q):
        q = set(tok(q))
        sc = []
        for j, (tf, d) in enumerate(zip(tfs, docs)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += idf[t] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(d) / avg))
            sc.append((s, j))
        return sorted(sc, reverse=True)

    rng = random.Random(0)
    out, jac, same_action = [], [], 0
    for r in dev:
        top = bm25(text(r))[:K]
        rnd = rng.sample(range(N), K)
        out.append({"id": str(r["id"]), "bm25": [prec(pool[j], s) for s, j in top], "random": [prec(pool[j]) for j in rnd]})
        a, b = set(tok(r["user_instruction"])), set(tok(pool[top[0][1]]["user_instruction"]))
        jac.append(len(a & b) / len(a | b))
        same_action += str(r.get("expected_final_action")) == str(pool[top[0][1]].get("expected_final_action"))
    p = ROOT / "data/splits/dev_precedents.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps({"pool": N, "dev": len(out), "k_stored": K, "top1_instr_jaccard_median": round(st.median(jac), 3),
                      "top1_instr_jaccard_max": round(max(jac), 3), "top1_same_final_action": same_action}))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
