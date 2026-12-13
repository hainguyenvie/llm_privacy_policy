"""Week 8 H12 verify-then-escalate analysis (protocol v3).
Inputs: runs/w8/<vr tag>/VR.jsonl (local verifier verdict on the restored redact-all reply), runs/w8/rj/RJ.jsonl
(fresh-judge rep1/rep2 verdicts of B0 and B1 for every open-ended item). Robust = PASS under rep1 AND rep2.
Policy: verifier PASS -> keep redact-all; FAIL / unparsed -> escalate to the original prompt.
Per dataset and split: escalation rate e, verifier AUC for robust B1 PASS, robust UPR of the policy vs the random gate
at the same e (exact expectation per item; paired bootstrap CI), the oracle gate, and the share of items kept private.
Usage: python -I scripts/w8_vr.py --vr runs/w8/vr/VR.jsonl --rj runs/w8/rj/RJ.jsonl [--out json]
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vr", required=True)
    ap.add_argument("--rj", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    split_of = {i: s for sp in man["splits"].values() for s, ids in sp.items() for i in ids}
    vr = {r["id"]: r for r in map(json.loads, open(a.vr))}
    rj = {r["id"]: r for r in map(json.loads, open(a.rj))}
    out = {}
    for ds in ("sharegpt", "wildchat"):
        for grp in ("pilot+discovery", "confirm"):
            rows = []
            for i, v in vr.items():
                if v["ds"] != ds or i not in rj:
                    continue
                sp = split_of.get(i)
                if sp == "smoke" or (sp in ("pilot", "discovery")) != (grp == "pilot+discovery"):
                    continue
                b0, b1 = rj[i]["rj"].get("B0"), rj[i]["rj"].get("B1")
                if not b0 or not b1:
                    continue
                rob0 = int(bool(b0["rep1"] and b0["rep2"]))
                rob1 = int(bool(b1["rep1"] and b1["rep2"]))
                ok = v.get("verifier") == "PASS"
                conf = v.get("confidence")
                score = (conf if conf is not None else 0.5) if ok else (1 - conf if conf is not None else 0.5)
                rows.append((ok, score, rob0, rob1))
            n = len(rows)
            if not n:
                continue
            e = sum(not r[0] for r in rows) / n
            pol = [r[3] if r[0] else r[2] for r in rows]
            rnd = [(1 - e) * r[3] + e * r[2] for r in rows]
            d = [p - q for p, q in zip(pol, rnd)]
            rng = random.Random(0)
            bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
            orc = [max(r[2], r[3]) for r in rows]
            out[f"{ds}:{grp}"] = {
                "n": n, "escalation_rate%": round(100 * e, 1), "kept_redact_all%": round(100 * (1 - e), 1),
                "verifier_auc_for_robust_B1_pass": None if auc([r[1] for r in rows], [r[3] for r in rows]) is None
                else round(auc([r[1] for r in rows], [r[3] for r in rows]), 3),
                "verifier_pass_precision%": round(100 * sum(r[3] for r in rows if r[0]) / max(1, sum(r[0] for r in rows)), 1),
                "UPR_robust": {"B1": round(100 * sum(r[3] for r in rows) / n, 1), "B0": round(100 * sum(r[2] for r in rows) / n, 1),
                               "policy": round(100 * sum(pol) / n, 1), "random_gate_same_e": round(100 * sum(rnd) / n, 1),
                               "oracle_gate": round(100 * sum(orc) / n, 1),
                               "oracle_escalation%": round(100 * sum(1 - r[3] for r in rows) / n, 1)},
                "policy_minus_random": [round(100 * sum(d) / n, 1), [round(100 * bs[50], 1), round(100 * bs[1949], 1)]]}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
