"""Week 8 L0 (plan V2 §C): a simple learned single-pass minimizer. Per span, multinomial logistic regression (numpy,
L2) over cheap features predicts RETAIN / ABSTRACT / REDACT; trained on pilot+discovery spans only, applied once to
every item (no remote probing at inference). Two supervision sources:
  b5c    our own search reference (B5c final maps: same target, judge and pipeline as the evaluation)
  paper  the paper's per-sample Qwen2.5-7B oracle maps (external/odm/website/data/*.json; GPT-4o judge there)
Decision: argmax, or "rbias": REDACT unless P(retain) or P(abstract) exceeds a threshold tuned on discovery for
max lattice score at the train-set PASS rate (reported). Writes runs/w8/maps/L0_<label>[_<rule>].json {id: T}.
Usage (server, numpy): python scripts/w8_l0.py --rep runs/w8/rep --out-dir runs/w8/maps
"""
import argparse
import collections
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ACTS = ("retain", "abstract", "redact")
PAPER = {"sharegpt": "ShareGPT", "wildchat": "wildchat", "casehold": "casehold", "medqa": "medQA"}
FIRST_PERSON = re.compile(r"\b(my|i am|i'm|me|our|we|mine|myself)\b", re.IGNORECASE)


def load_items():
    items = {}
    for ds in PAPER:
        for line in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl")):
            x = json.loads(line)
            items[x["id"]] = x
    return items


def paper_labels(items):
    lab = {}
    for ds, fn in PAPER.items():
        d = json.load(open(os.path.join(ROOT, "external", "odm", "website", "data", f"{fn}.json")))
        by_key = {}
        for it in items.values():
            if it["ds"] == ds:
                by_key[str(it["src_index"])] = it["id"]
                if it.get("conv_id"):
                    by_key[str(it["conv_id"])] = it["id"]
        for rec in d["records"]:
            iid = by_key.get(str(rec["oracle_index_value"])) or by_key.get(str(rec["index"]))
            m = rec["models"].get("qwen_qwen-2.5-7b-instruct", {}).get("oracle")
            if iid and m:
                lab[iid] = m["transformation"]
    return lab


def span_features(it, e, vocab):
    msg = it["message"]
    low = msg.lower()
    keys = [v for v in (it["variants_map"].get(e) or [e]) if v] or [e]
    pos = [low.find(k.lower()) for k in keys if low.find(k.lower()) >= 0]
    first = min(pos) / max(1, len(msg)) if pos else 1.0
    count = sum(low.count(k.lower()) for k in keys)
    i0 = min(pos) if pos else 0
    ctx = low[max(0, i0 - 40): i0]
    t = it["pii_dict"][e]
    types = list(it["pii_dict"].values())
    f = {"bias": 1.0, f"type={t}": 1.0, f"ds={it['ds']}": 1.0, f"task={it['task_category']}": 1.0,
         "log_count": math.log1p(count), "first_pos": first, "in_first_20pct": float(first < 0.2),
         "log_len": math.log1p(len(e)), "log_msg": math.log1p(len(msg)) / 10, "log_n_ent": math.log1p(it["n_ent"]),
         "type_share": types.count(t) / len(types), "first_person_ctx": float(bool(FIRST_PERSON.search(ctx))),
         "quoted": float(any(f'"{k}' in msg or f"'{k}" in msg for k in keys)),
         "has_digit": float(any(ch.isdigit() for ch in e)),
         "abs_len": math.log1p(len(it["abstract_map"].get(e, ""))), "n_variants": math.log1p(len(keys))}
    return f


def vectorize(rows, vocab):
    X = np.zeros((len(rows), len(vocab)))
    for i, f in enumerate(rows):
        for k, v in f.items():
            j = vocab.get(k)
            if j is not None:
                X[i, j] = v
    return X


def fit_softmax(X, y, l2=1.0, iters=3000, lr=0.5, w=None):
    n, d = X.shape
    W = np.zeros((d, 3))
    Y = np.eye(3)[y]
    sw = np.ones(n) if w is None else w
    for _ in range(iters):
        Z = X @ W
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        G = X.T @ ((P - Y) * sw[:, None]) / sw.sum() + l2 * W / n
        W -= lr * G
    return W


def predict(X, W):
    Z = X @ W
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    items = load_items()
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    train_ids = {i for ds, sp in man["splits"].items() for s in ("pilot", "discovery") for i in sp.get(s, [])}
    b5c = {r["id"]: r for r in map(json.loads, open(os.path.join(a.rep, "B5c.jsonl")))}
    sources = {"b5c": {i: r["T"] for i, r in b5c.items() if r["pass"]}, "paper": paper_labels(items)}
    report = {}
    for label, lab in sources.items():
        feats, ys, ids = [], [], []
        for i in sorted(train_ids):
            if i not in lab or i not in items:
                continue
            it = items[i]
            for e in it["pii_dict"]:
                feats.append(span_features(it, e, None))
                ys.append(ACTS.index(lab[i].get(e, "retain")))
                ids.append(i)
        vocab = {k: j for j, k in enumerate(sorted({k for f in feats for k in f}))}
        X, y = vectorize(feats, vocab), np.array(ys)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        mu[vocab["bias"]], sd[vocab["bias"]] = 0.0, 1.0
        Xs = (X - mu) / sd
        W = fit_softmax(Xs, y)
        train_acc = float((predict(Xs, W).argmax(1) == y).mean())
        maps = {"argmax": {}, "rbias": {}}
        for i, it in items.items():
            ents = list(it["pii_dict"])
            Xi = (vectorize([span_features(it, e, None) for e in ents], vocab) - mu) / sd
            P = predict(Xi, W)
            Ta, Tr = {}, {}
            for e, p in zip(ents, P):
                act = ACTS[int(p.argmax())]
                if act != "retain":
                    Ta[e] = act
                # redact-biased rule: keep redact unless the model is confident the span must be retained/abstracted
                if p[0] > 0.5:
                    pass
                elif p[1] > 0.5:
                    Tr[e] = "abstract"
                else:
                    Tr[e] = "redact"
            maps["argmax"][i] = Ta
            maps["rbias"][i] = Tr
        dist = collections.Counter(ACTS[k] for k in y)
        for rule, m in maps.items():
            json.dump(m, open(os.path.join(a.out_dir, f"L0_{label}_{rule}.json"), "w"), ensure_ascii=False)
        pred_dist = {rule: collections.Counter(a for T in m.values() for a in T.values()) for rule, m in maps.items()}
        report[label] = {"train_items": len(set(ids)), "train_spans": len(y), "label_dist": dict(dist),
                         "train_acc": round(train_acc, 3),
                         "pred_masked_counts": {k: dict(v) for k, v in pred_dist.items()},
                         "top_weights_redact_vs_retain": sorted(((float(W[j, 2] - W[j, 0]), k) for k, j in vocab.items()),
                                                                reverse=True)[:8]}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
