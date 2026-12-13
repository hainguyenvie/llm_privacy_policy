"""Week 13 question Q1 (plan §1.4, protocol w13 v0): why does the positive score shift under CUE3? Does the frozen 3B
residual carry the cue information at all (in-domain CV), and does a probe trained on one cue family transfer?
Same prompt / token alignment as the W11 token probe (w11_mech.tok_targets, SLM detector prompt). Layers 12, 15, 21.
  - source: the W11/W12 token probes (runs/w11/mech/tok_q3_w12.pt "probes") applied to fresh features (sanity check
    against the W12 cue report)
  - in-domain: 5-fold grouped CV logistic probe on CUE2 (and on CUE3), span AUC cue vs distractor (max token in span)
  - transfer: CUE2-trained probe -> CUE3; source + CUE2 -> CUE3
  - position: Spearman correlation of the source score of positive spans with their relative position in the prompt
Usage (server, envs/vllm, one GPU): python scripts/w13_cue.py -> runs/w13/cue/cue_q1.json
"""
import json
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402

OUT = os.path.join(os.environ.get("WS", ROOT), "runs", "w13", "cue")
LAYERS = [12, 15, 21]


def extract(tok, model, items, bs=8):
    recs = []
    for b in range(0, len(items), bs):
        batch = items[b:b + bs]
        fulls, metas = [], []
        for c in batch:
            full, base, n, hard_ch = M.tok_targets(tok, c, W.SLM_SYSTEM)
            fulls.append(full)
            metas.append((c, base, n, hard_ch))
        e = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        ids, am = e["input_ids"].to(M.DEV), e["attention_mask"].to(M.DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True).hidden_states
        for r, (c, base, n, hard_ch) in enumerate(metas):
            off = e["offset_mapping"][r].tolist()
            ks = [k for k, (s0, s1) in enumerate(off) if am[r, k] == 1 and s0 >= base and s1 <= base + n and s1 > s0]
            kt = torch.tensor(ks, device=M.DEV)
            recs.append({"case_id": c["case_id"], "offsets": [(off[k][0] - base, off[k][1] - base) for k in ks],
                         "y": [int(any(ch in hard_ch for ch in range(off[k][0], off[k][1]))) for k in ks],
                         "x": torch.stack([hs[li + 1][r, kt] for li in LAYERS], 1).half().cpu(), "n": n})
        del hs
    return recs


def span_scores(rec, c, sc):
    def mx(b, e):
        v = [s for s, (a0, a1) in zip(sc, rec["offsets"]) if a0 < e and a1 > b]
        return max(v) if v else -99.0
    pos = [(mx(g["start"], g["end"]), g["start"] / max(1, rec["n"])) for g in c["gold_spans"] if g["hard_deny"]]
    neg = [mx(g["start"], g["end"]) for g in c.get("distractor_spans", [])]
    return pos, neg


def span_auc(recs, items, scores):
    P, N = [], []
    for r, sc in zip(recs, scores):
        p, n = span_scores(r, items[r["case_id"]], sc)
        P += [x for x, _ in p]
        N += n
    return M.auc(P + N, [1] * len(P) + [0] * len(N)), len(P), len(N)


def spearman(a, b):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def fit(recs, li):
    X = torch.cat([r["x"][:, li] for r in recs]).float()
    y = torch.tensor([v for r in recs for v in r["y"]], dtype=torch.float32)
    return M.fit_logreg(X.to(M.DEV), y.to(M.DEV))


def apply(p, recs, li):
    return [M.apply_logreg(p, r["x"][:, li].float().to(M.DEV)).cpu().tolist() for r in recs]


def main():
    tok, model = M.load_model("q3")
    items = {c["case_id"]: c for c in M.load_items("cue2:all,cue3:all")}
    sets = {d: [c for c in items.values() if c.get("dataset") == d] for d in ("cue2", "cue3")}
    src = torch.load(os.path.join(M.OUT, "tok_q3_w12.pt"), weights_only=False)
    feats = {d: extract(tok, model, v) for d, v in sets.items()}
    rep = {"n": {d: len(v) for d, v in sets.items()}, "layers": LAYERS}
    for li, l in enumerate(LAYERS):
        row = {}
        ps = [t.to(M.DEV) for t in src["probes"][l]]
        for d in ("cue2", "cue3"):
            sc = apply(ps, feats[d], li)
            row[f"source_{d}"] = round(span_auc(feats[d], items, sc)[0], 4)
            if d == "cue3" or d == "cue2":
                pos = []
                for r, s in zip(feats[d], sc):
                    p, _ = span_scores(r, items[r["case_id"]], s)
                    pos += p
                row[f"source_{d}_pos_score_vs_position_spearman"] = round(spearman([x for x, _ in pos],
                                                                                   [y for _, y in pos]), 3)
        for d in ("cue2", "cue3"):  # in-domain grouped 5-fold CV
            recs = feats[d]
            ids = sorted({r["case_id"] for r in recs})
            random.Random(13).shuffle(ids)
            fold = {cid: i % 5 for i, cid in enumerate(ids)}
            allsc = [None] * len(recs)
            for f in range(5):
                tr = [r for r in recs if fold[r["case_id"]] != f]
                te = [i for i, r in enumerate(recs) if fold[r["case_id"]] == f]
                p = fit(tr, li)
                for i, s in zip(te, apply(p, [recs[i] for i in te], li)):
                    allsc[i] = s
            row[f"indomain_cv_{d}"] = round(span_auc(recs, items, allsc)[0], 4)
        p2 = fit(feats["cue2"], li)
        row["cue2_to_cue3"] = round(span_auc(feats["cue3"], items, apply(p2, feats["cue3"], li))[0], 4)
        p3 = fit(feats["cue3"], li)
        row["cue3_to_cue2"] = round(span_auc(feats["cue2"], items, apply(p3, feats["cue2"], li))[0], 4)
        rep[f"L{l}"] = row
        print(l, json.dumps(row), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "cue_q1.json"), "w"), indent=1)
    print("CUE_Q1_DONE", flush=True)


if __name__ == "__main__":
    main()
