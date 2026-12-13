"""Week 7 §6.1: interface leakage of the reconstructed PrivacyRestore payloads (authors' released vectors).

Threat model: honest-but-curious server that trained (so knows) every restoration vector r_{e,h} (the released Linear
weight). The official code sends span NAMES to the server hook (full leakage by construction), so the payload a client
would have to send is reconstructed from the clean client meta vector Z0 (PRC_inf, saved by w7_pr_eval.py --save-meta):
  P-meta(eps): Z0 + dx noise over the full 175*128 dims (paper's client protocol, common_utils.client_direction)
  P-head(eps): per-head unit directions U (Z0 normalised head by head = exactly the test-path directions) + the same
               noise (the private version of the setup that produces the paper's numbers; utility = PRH_<eps>)
Noise: official DX_privacy form, Gamma(d, 1/eps) * uniform direction, d = 22400 (drawn here with a seeded numpy RNG).
Decoders (per case, scores for each of the E span types):
  NNLS : Z ~ V a, a >= 0, V = concatenated known vectors per type (exact for clean P-meta)
  MF   : matched filter, sum_h <payload_h, r_{e,h}> / |r_{e,h}|
  TLS  : P-head only; n_h U_h = V_h w for all heads is linear in (n, w) -> smallest right singular vector of
         [blkdiag(U_h) | -V] (exact for clean P-head; the attacker does not need the per-head scales)
Public-information attackers (no payload), logistic one-vs-rest per type trained on the train rows:
  PUB (masked question: remaining evidence, sex, age bin), PUBDX (+ true diagnosis), PUBPRED (+ the server's own
  PR_nonoise answer). Combined attacker: logit(PUBDX) + lam * standardised decoder score, lam chosen on half A.
Metrics per case, averaged: AUROC (true masked types vs the rest), R@k (k = number of masked types), exact set.
Usage (server, pr env): python scripts/w7_leak_payload.py --run <run dir> --metas a.npz b.npz --halves A.jsonl B.jsonl
         --train train_full.jsonl --evals eval_test.jsonl --out out.json [--eps inf,22400,...]
"""
import argparse
import collections
import glob
import json
import os
import sys
import zlib

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w7_leak_audit import features, rank_metrics, safe_pickle  # noqa: E402

D = 128


def noise(rng, eps, d):
    if eps == "inf":
        return np.zeros(d)
    v = rng.standard_normal(d)
    return rng.gamma(d, 1.0 / float(eps)) * v / np.linalg.norm(v)


def tls_decode(U, Vh, VtV):
    """U: [H, D] payload per head; Vh: [H, D, E]. Smallest right singular vector of [blkdiag(U_h) | -V]."""
    H, E = U.shape[0], Vh.shape[2]
    G = np.zeros((H + E, H + E))
    G[np.arange(H), np.arange(H)] = (U * U).sum(1)
    C = -np.einsum("hd,hde->he", U, Vh)  # blkdiag(U)^T (-V)
    G[:H, H:] = C
    G[H:, :H] = C.T
    G[H:, H:] = VtV
    w, vec = np.linalg.eigh(G)
    x = vec[:, 0]
    if x[:H].sum() < 0:
        x = -x
    return x[H:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--metas", nargs="+", required=True)
    ap.add_argument("--halves", nargs="+", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--evals", nargs="+", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", default="inf,224000,74667,22400,7467,4480,2240,747,224,75")
    args = ap.parse_args()
    import torch

    ev = safe_pickle(os.path.join(args.run, "heads", "evidences_list.pkl"))
    E = len(ev)
    sub = sorted(glob.glob(os.path.join(args.run, "train", "*_head_out_intervention.pth")))[-1]
    sd = torch.load(sub, map_location="cpu", weights_only=True)
    assert [k for k in sd if "head_out_intervention" in k] == ["model.head_out_intervention.weight"], list(sd)
    W = sd["model.head_out_intervention.weight"].float().numpy().astype(np.float64)  # [128, E*H]
    H = W.shape[1] // E
    Vh = np.stack([np.stack([W[:, e * H + h] for e in range(E)], axis=1) for h in range(H)])  # [H, D, E]
    V = Vh.reshape(H * D, E)  # concat over heads, hid order (same as client_direction)
    VtV = V.T @ V
    Lc = cholesky(VtV, lower=True)  # NNLS on the 149-dim normal form: |V a - z|^2 = |Lc^T a - Lc^-1 V^T z|^2 + const

    def nnls_fast(z):
        return nnls(Lc.T, solve_triangular(Lc, V.T @ z, lower=True), maxiter=5000)[0]
    Vn = np.linalg.norm(Vh, axis=1)  # [H, E]
    ev2i = {e: i for i, e in enumerate(ev)}

    rows = {}
    half_of = {}
    for hp in args.halves:
        name = os.path.basename(hp).split(".")[0]
        for x in open(hp):
            if x.strip():
                r = json.loads(x)
                rows[r["w7_id"]] = r
                half_of[r["w7_id"]] = name
    pred = {}
    for f in args.evals:
        for x in open(f):
            r = json.loads(x)
            if r["cond"] == "PR_nonoise":
                pred[r["w7_id"]] = r["options"][r["pred_idx"]]
    train = [json.loads(x) for x in open(args.train) if x.strip()]
    keep_vocab = sorted({e for r in train + list(rows.values()) for e in r["symptoms_remain"] + r["antecedents_remain"]})
    k2i = {e: i for i, e in enumerate(keep_vocab)}
    dxs = sorted({r["correct_answer"] for r in train} | {r["correct_answer"] for r in rows.values()})
    dx2i = {d: i for i, d in enumerate(dxs)}
    Y = np.zeros((len(train), E), dtype=np.int8)
    for j, r in enumerate(train):
        for e in r["symptoms_mask"] + r["antecedents_mask"]:
            Y[j, ev2i[e]] = 1
    prior = {}
    for name, use_dx in (("PUB", False), ("PUBDX", True)):
        X = np.stack([features(r, k2i, dx2i if use_dx else None) for r in train])
        ms = [float(Y[0, e]) if Y[:, e].min() == Y[:, e].max() else
              LogisticRegression(max_iter=2000, C=1.0).fit(X, Y[:, e]) for e in range(E)]
        prior[name] = (ms, use_dx)

    def prior_scores(r, name, dx_override=None):
        ms, use_dx = prior[name]
        rr = dict(r, correct_answer=dx_override) if dx_override else r
        x = features(rr, k2i, dx2i if use_dx else None)[None]
        return np.array([m if isinstance(m, float) else m.predict_proba(x)[0, 1] for m in ms])

    z0 = {}
    for mp in args.metas:
        m = np.load(mp)
        for k in m.files:
            wid, cond = k.split("|")
            if cond == "PRC_inf" and wid in rows:
                z0[wid] = m[k].astype(np.float64)
    ids = sorted(z0)
    print(f"cases with payload: {len(ids)}; types {E}, heads {H}")
    eps_list = args.eps.split(",")
    per = collections.defaultdict(dict)  # (wid) -> {key: scores}
    pos = {}
    for n, wid in enumerate(ids):
        r = rows[wid]
        pos[wid] = {ev2i[e] for e in r["symptoms_mask"] + r["antecedents_mask"]}
        p_dx = prior_scores(r, "PUBDX")
        per[wid]["PUB"] = prior_scores(r, "PUB")
        per[wid]["PUBDX"] = p_dx
        if wid in pred:
            per[wid]["PUBPRED"] = prior_scores(r, "PUBDX", pred[wid])
        Z = z0[wid]
        U = Z.reshape(H, D) / np.linalg.norm(Z.reshape(H, D), axis=1, keepdims=True)
        rng = np.random.default_rng(zlib.crc32(wid.encode()))
        for eps in eps_list:
            nz = noise(rng, eps, H * D)
            pm = Z + nz
            ph = (U.reshape(-1) + nz)
            per[wid][f"meta|{eps}|NNLS"] = nnls_fast(pm)
            per[wid][f"meta|{eps}|MF"] = (np.einsum("hd,hde->he", pm.reshape(H, D), Vh) / Vn).sum(0)
            per[wid][f"head|{eps}|NNLS"] = nnls_fast(ph)
            per[wid][f"head|{eps}|MF"] = (np.einsum("hd,hde->he", ph.reshape(H, D), Vh) / Vn).sum(0)
            per[wid][f"head|{eps}|TLS"] = tls_decode(ph.reshape(H, D), Vh, VtV)
        if n % 100 == 0:
            print(f"  {n}/{len(ids)}", flush=True)

    def std(s):
        return (s - s.mean()) / (s.std() + 1e-12)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    halves = sorted(set(half_of[w] for w in ids))
    disc = halves[0]
    assert "A" in disc, halves  # testA_discovery sorts first: lam / decoder are chosen there only
    res = {}
    keys = sorted({k for w in ids for k in per[w]})
    for h in halves:
        hid_ = [w for w in ids if half_of[w] == h]
        for k in keys:
            ms = collections.defaultdict(list)
            for w in hid_:
                for mname, v in rank_metrics(per[w][k], pos[w]).items():
                    ms[mname].append(v)
            res[f"{h}|{k}"] = {m: float(np.nanmean(v)) for m, v in ms.items()} | {"n": len(hid_)}
    # combined attacker: logit(PUBDX) + lam * std(decoder), lam and decoder chosen on the discovery half by R@k
    lams = [0, 0.25, 0.5, 1, 2, 4, 8, 16, 64]
    disc_ids = [w for w in ids if half_of[w] == disc]
    for pay in ("meta", "head"):
        for eps in eps_list:
            best = None
            for dec in (("NNLS", "MF", "TLS") if pay == "head" else ("NNLS", "MF")):
                for lam in lams:
                    v = np.mean([rank_metrics(logit(per[w]["PUBDX"]) + lam * std(per[w][f"{pay}|{eps}|{dec}"]),
                                              pos[w])["r_at_k"] for w in disc_ids])
                    if best is None or v > best[0]:
                        best = (v, dec, lam)
            _, dec, lam = best
            for h in halves:
                hid_ = [w for w in ids if half_of[w] == h]
                ms = collections.defaultdict(list)
                for w in hid_:
                    s = logit(per[w]["PUBDX"]) + lam * std(per[w][f"{pay}|{eps}|{dec}"])
                    for mname, v in rank_metrics(s, pos[w]).items():
                        ms[mname].append(v)
                res[f"{h}|{pay}|{eps}|COMB"] = {m: float(np.nanmean(v)) for m, v in ms.items()} | \
                    {"n": len(hid_), "decoder": dec, "lam": lam}
    json.dump(res, open(args.out, "w"), indent=1)
    for h in halves:
        print(f"\n== {h}")
        for base in ("PUB", "PUBDX", "PUBPRED"):
            if f"{h}|{base}" in res:
                s = res[f"{h}|{base}"]
                print(f"  {base:<8} AUROC {s['auroc']:.3f} R@k {s['r_at_k']:.3f} exact {s['exact']:.3f}")
        for pay in ("meta", "head"):
            for eps in eps_list:
                cells = []
                for dec in ("NNLS", "MF", "TLS", "COMB"):
                    k = f"{h}|{pay}|{eps}|{dec}"
                    if k in res:
                        cells.append(f"{dec} {res[k]['r_at_k']:.3f}/{res[k]['exact']:.3f}")
                print(f"  {pay} eps={eps:<7} R@k/exact: " + "  ".join(cells))


if __name__ == "__main__":
    main()
