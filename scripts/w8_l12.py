"""Week 8 L1/L2 (plan V2 §C) from the local necessity/sensitivity scores (runs/w8/<ns tag>/NS.jsonl).
L1 (MINIM-style dual score, thresholds LOCKED at 0.5 before any result): necessity < 0.5 -> REDACT; else
   sensitivity >= 0.5 -> ABSTRACT, else RETAIN.
L2 (calibrated selective-risk gate): logistic model P(redact-alone probe FAILS | necessity, sensitivity) fit on
   pilot+discovery entities (labels = official Stage 1 redact probes, runs/w8/rep/B5.jsonl); REDACT unless
   P(fail) > tau, then ABSTRACT if sensitivity >= 0.5 else RETAIN. tau grid {0.3, 0.5, 0.7}; tau is chosen on
   pilot+discovery results only (w8_l12_select.py), confirm is read for the chosen tau.
Spans without a parsed score fall back to REDACT (the strongest action; reported).
Writes runs/w8/maps/{L1_lock, L2_t03, L2_t05, L2_t07}.json.
Usage (server, numpy): python scripts/w8_l12.py --ns runs/w8/ns/NS.jsonl --rep runs/w8/rep --out-dir runs/w8/maps
"""
import argparse
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--rep", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    train = {i for sp in man["splits"].values() for s in ("pilot", "discovery") for i in sp.get(s, [])}
    ns = {r["id"]: r for r in map(json.loads, open(a.ns))}
    b5 = {r["id"]: r for r in map(json.loads, open(os.path.join(a.rep, "B5.jsonl")))}
    items = {}
    for ds in ("sharegpt", "wildchat", "casehold", "medqa"):
        for line in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl")):
            x = json.loads(line)
            items[x["id"]] = x
    # L2 calibration data
    X, y = [], []
    for i in sorted(train):
        if i not in ns or i not in b5:
            continue
        for e in items[i]["pii_dict"]:
            sc = ns[i]["scores"].get(e)
            pr = b5[i]["probes"].get(f"{e}|redact")
            if sc is None or pr is None:
                continue
            X.append([1.0, sc["necessity"], sc["sensitivity"]])
            y.append(0 if pr else 1)
    X, y = np.array(X), np.array(y, dtype=float)
    w = np.zeros(3)
    for _ in range(5000):
        p = 1 / (1 + np.exp(-X @ w))
        w -= 0.5 * (X.T @ (p - y) / len(y) + 1e-3 * w)
    p = 1 / (1 + np.exp(-X @ w))
    auc_pairs = [(pi, yi) for pi, yi in zip(p, y)]
    pos = [q for q, t in auc_pairs if t == 1]
    neg = [q for q, t in auc_pairs if t == 0]
    auc = sum((a_ > b_) + 0.5 * (a_ == b_) for a_ in pos for b_ in neg) / max(1, len(pos) * len(neg))
    maps = {"L1_lock": {}, "L2_t03": {}, "L2_t05": {}, "L2_t07": {}}
    stats = collections.Counter()
    for i, it in items.items():
        sc_all = ns.get(i, {}).get("scores", {})
        for name in maps:
            maps[name][i] = {}
        for e in it["pii_dict"]:
            sc = sc_all.get(e)
            stats["spans"] += 1
            if sc is None:
                stats["unscored"] += 1
                for name in maps:
                    maps[name][i][e] = "redact"
                continue
            nec, sen = sc["necessity"], sc["sensitivity"]
            maps["L1_lock"][i][e] = "redact" if nec < 0.5 else ("abstract" if sen >= 0.5 else "retain")
            pf = 1 / (1 + np.exp(-(w[0] + w[1] * nec + w[2] * sen)))
            for name, tau in (("L2_t03", 0.3), ("L2_t05", 0.5), ("L2_t07", 0.7)):
                maps[name][i][e] = "redact" if pf <= tau else ("abstract" if sen >= 0.5 else "retain")
        for name in maps:
            maps[name][i] = {e: x for e, x in maps[name][i].items() if x != "retain"}
    os.makedirs(a.out_dir, exist_ok=True)
    for name, m in maps.items():
        json.dump(m, open(os.path.join(a.out_dir, f"{name}.json"), "w"), ensure_ascii=False)
    dist = {name: dict(collections.Counter(x for T in m.values() for x in T.values())) for name, m in maps.items()}
    print(json.dumps({"calib_spans": len(y), "fail_rate": round(float(y.mean()), 3), "weights[b,nec,sen]": w.round(3).tolist(),
                      "train_auc_P(fail)": round(float(auc), 3), "spans": stats["spans"], "unscored": stats["unscored"],
                      "masked_counts": dist}, indent=1))


if __name__ == "__main__":
    main()
