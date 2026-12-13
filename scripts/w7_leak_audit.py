"""Week 7 interface-leakage audit: what can the server infer about the masked span TYPES from what it receives?

Threat model (plan §1.2): honest-but-curious server. It trained the restoration vectors itself, so it knows every
r_e (the head_out_intervention weight). The client sends the masked question and one meta vector Z (client_direction:
Z = normalise(concat_h sum_s w_s r_{s,h}) + noise). Decoders, all ranking the 149 types per case:
  KV  : known-vector decoding, non-negative least squares Z ≈ V a (V columns = full restoration vectors per type)
  PUB : public-only prior, logistic one-vs-rest on what the masked question shows (remaining evidence, sex, age bin),
        trained on train_core rows (labels = their masked types)
  PUBDX: PUB + the true diagnosis (output-inherent information: the server sees its own answer)
Metrics per case, averaged: AUROC of true types vs the rest; R@k = recall in the top-k with k = number of masked types;
exact = top-k set equals the true set. Incremental interface leakage = KV - PUBDX.
Usage (server, pr env): python scripts/w7_leak_audit.py --run <pr run dir> --meta <npz> --data <jsonl>
          --train <train_core.jsonl> --out <json> [--submodule <pth>]
"""
import argparse
import collections
import glob
import io
import json
import os
import pickle

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression


class SafeUnpickler(pickle.Unpickler):
    """Only numpy scalar/array reconstruction is allowed (our own heads file holds numpy ints)."""
    ALLOWED = {("numpy.core.multiarray", "scalar"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy", "ndarray")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def safe_pickle(p):
    return SafeUnpickler(io.BytesIO(open(p, "rb").read())).load()


def auroc(scores, pos):
    pos_s = [s for i, s in enumerate(scores) if i in pos]
    neg_s = [s for i, s in enumerate(scores) if i not in pos]
    if not pos_s or not neg_s:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos_s for n in neg_s)
    return wins / (len(pos_s) * len(neg_s))


def rank_metrics(scores, pos):
    k = len(pos)
    top = set(np.argsort(-np.asarray(scores), kind="stable")[:k].tolist())
    return {"auroc": auroc(scores, pos), "r_at_k": len(top & pos) / k, "exact": float(top == pos)}


def features(r, ev2i_keep, dx2i=None):
    x = np.zeros(len(ev2i_keep) + 2 + 10 + (len(dx2i) if dx2i else 0), dtype=np.float32)
    for e in r["symptoms_remain"] + r["antecedents_remain"]:
        if e in ev2i_keep:
            x[ev2i_keep[e]] = 1
    x[len(ev2i_keep) + (r["sex"] == "M")] = 1
    x[len(ev2i_keep) + 2 + min(int(r["age"]) // 10, 9)] = 1
    if dx2i and r["correct_answer"] in dx2i:
        x[len(ev2i_keep) + 12 + dx2i[r["correct_answer"]]] = 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--submodule", default="")
    args = ap.parse_args()
    import torch  # only to read the trained weight

    ev = safe_pickle(os.path.join(args.run, "heads", "evidences_list.pkl"))
    heads = [int(h) for h in safe_pickle(os.path.join(args.run, "heads", "common_top_head.pkl"))]
    E, H = len(ev), len(heads)
    sub = args.submodule or sorted(glob.glob(os.path.join(args.run, "train", "*_head_out_intervention.pth")))[-1]
    W = torch.load(sub, map_location="cpu", weights_only=True)["model.head_out_intervention.weight"].float().numpy()  # [128, E*H]
    V = np.stack([np.concatenate([W[:, e * H + h] for h in range(H)]) for e in range(E)], axis=1)  # [H*128, E]
    ev2i = {e: i for i, e in enumerate(ev)}

    rows = {r["w7_id"]: r for r in (json.loads(x) for x in open(args.data) if x.strip())}
    train = [json.loads(x) for x in open(args.train) if x.strip()]
    keep_vocab = sorted({e for r in train + list(rows.values()) for e in r["symptoms_remain"] + r["antecedents_remain"]})
    k2i = {e: i for i, e in enumerate(keep_vocab)}
    dxs = sorted({r["correct_answer"] for r in train})
    dx2i = {d: i for i, d in enumerate(dxs)}
    Y = np.zeros((len(train), E), dtype=np.int8)
    for j, r in enumerate(train):
        for e in r["restore_symptoms"]:
            Y[j, ev2i[e]] = 1
    priors = {}
    for name, use_dx in (("PUB", False), ("PUBDX", True)):
        X = np.stack([features(r, k2i, dx2i if use_dx else None) for r in train])
        models = []
        for e in range(E):
            if Y[:, e].min() == Y[:, e].max():
                models.append(float(Y[0, e]))
            else:
                models.append(LogisticRegression(max_iter=2000, C=1.0).fit(X, Y[:, e]))
        priors[name] = (models, use_dx)

    meta = np.load(args.meta)
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for key in meta.files:
        wid, cond = key.split("|")
        r = rows.get(wid)
        if r is None:
            continue
        pos = {ev2i[e] for e in r["symptoms_mask"] + r["antecedents_mask"]}
        z = meta[key].astype(np.float64)
        a, _ = nnls(V, z)
        for m, v in rank_metrics(a, pos).items():
            res[f"KV|{cond}"][m].append(v)
    for wid, r in rows.items():
        pos = {ev2i[e] for e in r["symptoms_mask"] + r["antecedents_mask"]}
        for name, (models, use_dx) in priors.items():
            x = features(r, k2i, dx2i if use_dx else None)[None]
            s = [m if isinstance(m, float) else m.predict_proba(x)[0, 1] for m in models]
            for k, v in rank_metrics(s, pos).items():
                res[name][k].append(v)
    summary = {k: {m: float(np.nanmean(v)) for m, v in d.items()} | {"n": len(next(iter(d.values())))}
               for k, d in res.items()}
    json.dump(summary, open(args.out, "w"), indent=1)
    for k in sorted(summary):
        s = summary[k]
        print(f"{k:<22} n={s['n']:>5} AUROC={s['auroc']:.3f} R@k={s['r_at_k']:.3f} exact={s['exact']:.3f}")


if __name__ == "__main__":
    main()
