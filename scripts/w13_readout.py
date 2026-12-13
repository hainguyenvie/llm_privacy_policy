"""Week 13 offline readouts, J1 tagger and diagnostics on frozen Qwen2.5-3B features (protocol configs/w13_protocol_v0.yaml,
stages F0 / L0 / J). Fits on peep_fit, selects on peep_val only; tdev / reserve are only scored (export).

  dets    detector coverage (val, tdev): per candidate list, gold NOT SHARE span coverage (D0), SHARE coverage, size
  train   Q3 (train candidates GH vs GHP), L0a W12 probe, L0c single layer / span-mean / concat, L0d MLP, L0b verbal
          logit (raw + calibrated with type), L0e / L0f type thresholds on the best readout, J1 token tagger; Q2 flips,
          profile toggles, per-type / strata AUC; gates J1 / P. -> runs/w13/readout/readout_report.json + models.pt
  export  --sets peep:val,peep:tdev[,...] -> data/w13/ext/score_<name>__<ds>.jsonl, thr_<name>.json, j1__<ds>.jsonl
Usage (server, envs/vllm, one GPU): python scripts/w13_readout.py dets|train|export [--sets ...]
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402
import w12_lib as L  # noqa: E402
import w13_lib as K  # noqa: E402
import w13_run as R13  # noqa: E402

WS = os.environ.get("WS", ROOT)
FEAT = os.path.join(WS, "runs", "w13", "feat")
OUT = os.path.join(WS, "runs", "w13", "readout")
EXT = R13.EXT13
DEV = M.DEV
RS = ["0.80", "0.90", "0.95", "0.98"]
DEPLOY = "HYBP"
TDEV_LISTS = ["HYB", "HYBP", "GOLD"]


def rr(x, n=4):
    return None if x is None else round(float(x), n)


def ds(spec):
    return spec.replace(":", "_")


def load(kind, spec, cands, prof="natural"):
    fp = os.path.join(FEAT, f"{kind}_{ds(spec)}__{cands}__{prof}.pt" if kind == "cand" else
                      f"{kind}_{ds(spec)}" + (f"__{cands}" if cands else "") + ".pt")
    return torch.load(fp, weights_only=False)


def stack(rec, pred=lambda j: True):
    le, sm, y, meta = [], [], [], []
    for j, a, b in zip(rec["jobs"], rec["le"], rec["sm"]):
        if not pred(j):
            continue
        le.append(a)
        sm.append(b)
        y += j["deny"]
        meta += [(j, k) for k in range(len(j["surfs"]))]
    return torch.cat(le), torch.cat(sm), torch.tensor(y, dtype=torch.float32), meta


def tau_for_recall(s, y, target):
    pos = sorted(float(v) for v, t in zip(s, y) if t > 0.5)
    if not pos:
        return 0.0
    k = int(math.floor((1 - target) * len(pos)))
    return pos[min(k, len(pos) - 1)]


def rates(s, y, tau):
    tp = sum(1 for v, t in zip(s, y) if t > 0.5 and v >= tau)
    p = sum(1 for t in y if t > 0.5)
    fp = sum(1 for v, t in zip(s, y) if t < 0.5 and v >= tau)
    n = len(y) - p
    return {"recall": rr(tp / max(1, p)), "false_mask": rr(fp / max(1, n))}


def fm_at(s, y, r):
    return rates(s, y, tau_for_recall(s, y, r))["false_mask"]


def auprc(s, y):
    s, y = torch.as_tensor(s, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    yy = y[torch.argsort(-s)]
    prec = torch.cumsum(yy, 0) / torch.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(1.0, float(yy.sum())))


def summary(s, y):
    return {"auc": rr(M.auc(s, y)), "prauc": rr(auprc(s, y)), **{f"fm@{r}": fm_at(s, y, float(r)) for r in RS}}


# ------------------------------------------------------------------------------------------------ models
class MLP(torch.nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(X, y, Xv, yv, epochs=30, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z, Zv = ((X - mu) / sd).to(DEV), ((Xv - mu) / sd).to(DEV)
    yd = y.to(DEV)
    pos = y.mean().clamp(1e-3, 1 - 1e-3)
    m = MLP(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, best_ep = -1, None, -1
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Z), generator=g)
        for b in range(0, len(Z), 512):
            i = perm[b:b + 512].to(DEV)
            wt = torch.where(yd[i] > 0.5, 0.5 / pos, 0.5 / (1 - pos))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Z[i]), yd[i], weight=wt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            a = M.auc(m(Zv).cpu(), yv)
        if a > best:
            best, best_ep = a, ep
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    return {"kind": "mlp", "mu": mu, "sd": sd, "state": {k: v.cpu() for k, v in best_state.items()}, "d": X.shape[1],
            "best_epoch": best_ep, "val_auc": best}


def apply_mlp(p, X):
    m = MLP(p["d"]).to(DEV)
    m.load_state_dict({k: v.to(DEV) for k, v in p["state"].items()})
    m.eval()
    with torch.no_grad():
        return m(((X.float().to(DEV) - p["mu"].to(DEV)) / p["sd"].to(DEV))).cpu()


# readout spec: {"kind": "lin"|"mlp", "feat": [("le", layer) | ("sm", layer) ...], params}
def feats_of(spec_feat, le, sm, le_layers, sm_layers):
    cols = []
    for src, l in spec_feat:
        cols.append(le[:, le_layers.index(l)] if src == "le" else sm[:, sm_layers.index(l)])
    return torch.cat([c.float() for c in cols], 1)


def score(model, le, sm, le_layers, sm_layers):
    X = feats_of(model["feat"], le, sm, le_layers, sm_layers)
    if model["kind"] == "lin":
        return M.apply_logreg([t.to(DEV) for t in model["p"]], X.to(DEV)).cpu()
    return apply_mlp(model["p"], X)


def fit_lin(X, y, l2=1e-3):
    return [t.cpu() for t in M.fit_logreg(X.to(DEV), y.to(DEV), l2=l2)]


# ------------------------------------------------------------------------------------------------ type thresholds
def type_thresholds(s, y, types, r, mode, min_pos=30):
    """L0e: per-type tau_r within each type (>= min_pos val deny candidates; the rest pooled as '_').
    L0f: Lagrangian per-type thresholds minimising false MASK subject to overall val recall >= r."""
    groups = collections.defaultdict(list)
    cnt = collections.Counter(t for t, yy in zip(types, y) if yy > 0.5)
    for v, yy, t in zip(s, y, types):
        groups[t if cnt[t] >= min_pos else "_"].append((v, yy))
    if mode == "e":
        out = {g: tau_for_recall([v for v, _ in rows], [yy for _, yy in rows], float(r)) for g, rows in groups.items()}
        out.setdefault("_", tau_for_recall(s, y, float(r)))
        return out
    P = sum(1 for yy in y if yy > 0.5)
    table = {}  # group -> [(tau, fp, fn, tp)] for tau in its positive scores (+ inf)
    for g, rows in groups.items():
        rows = sorted(rows, key=lambda x: -x[0])
        npos = sum(1 for _, yy in rows if yy > 0.5)
        out, fp, tp = [], 0, 0
        for v, yy in rows:  # descending; threshold = v (mask iff score >= v)
            if yy > 0.5:
                tp += 1
                out.append((v, fp, npos - tp, tp))
            else:
                fp += 1
        out.append((float("inf"), 0, npos, 0))
        table[g] = out

    def best_for(lmb):
        th, tp = {}, 0
        for g, opts in table.items():
            t, fp_, fn_, tp_ = min(opts, key=lambda o: (o[1] + lmb * o[2], -o[0]))
            th[g], tp = t, tp + tp_
        return th, tp / max(1, P)
    lo, hi = 0.0, 1e4
    th, rec = best_for(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        t2, r2 = best_for(mid)
        if r2 >= float(r):
            hi, th, rec = mid, t2, r2
        else:
            lo = mid
    th = {g: (1e9 if v == float("inf") else v) for g, v in th.items()}
    th.setdefault("_", tau_for_recall(s, y, float(r)))
    return th


def apply_type_thr(s, types, th):
    return [v >= th.get(t, th["_"]) for v, t in zip(s, types)]


# ------------------------------------------------------------------------------------------------ J1 decoding
WORD = re.compile(r"[A-Za-z0-9']")


def decode_spans(text, offs, scores, tau):
    """Maximal runs of tokens >= tau (adjacent if only whitespace between them), snapped to whole words."""
    spans = []
    for (a, b), s in zip(offs, scores):
        if s < tau:
            continue
        if spans and not text[spans[-1][1]:a].strip():
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    out = []
    for a, b in spans:
        while a > 0 and WORD.match(text[a - 1]) and WORD.match(text[a]):
            a -= 1
        while b < len(text) and WORD.match(text[b]) and b > 0 and WORD.match(text[b - 1]):
            b += 1
        while a < b and not text[a].strip():
            a += 1
        if b > a:
            out.append([a, b])
    return out


def masked_text(text, spans):
    out, last = [], 0
    for a, b in sorted(spans):
        if a < last:
            a = last
        if b <= a:
            continue
        out.append(text[last:a] + "[X]")
        last = b
    return "".join(out) + text[last:]


def span_metrics(cases, spans_by_case):
    """direct / content-word NOT SHARE recall, SHARE spans touched (any char masked), masked char share."""
    n = ed = ec = 0
    ns_share = touched = 0
    for c in cases:
        sp = spans_by_case.get(c["case_id"], [])
        mt = masked_text(c["raw_prompt"], sp)
        e = W.exposure(c, [mt])
        cw = K.content_exposure(c, [mt])
        n += e["n_hard"]
        ed += e["exp_hard"]
        ec += cw["exp"]
        for g in c["gold_spans"]:
            if g["hard_deny"]:
                continue
            ns_share += 1
            touched += any(a < g["end"] and g["start"] < b for a, b in sp)
    return {"ns_spans": n, "recall_direct": rr(1 - ed / max(1, n)), "recall_cw": rr(1 - ec / max(1, n)),
            "share_spans": ns_share, "share_touched": rr(touched / max(1, ns_share))}


def j1_scores(model, recs, layer_i):
    out = {}
    for r in recs:
        out[r["case_id"]] = M.apply_logreg([t.to(DEV) for t in model], r["x"][:, layer_i].float().to(DEV)).cpu().tolist()
    return out


def j1_tau(cases, recs, sc, r, key="recall_cw"):
    allv = sorted(v for x in sc.values() for v in x)
    qs = sorted({allv[int(q * (len(allv) - 1))] for q in [i / 400 for i in range(401)]})
    byid = {x["case_id"]: x for x in recs}
    best = qs[0]
    lo, hi = 0, len(qs) - 1
    while lo <= hi:  # largest tau whose recall >= r (recall non-increasing in tau)
        mid = (lo + hi) // 2
        sp = {c["case_id"]: decode_spans(c["raw_prompt"], byid[c["case_id"]]["off"], sc[c["case_id"]], qs[mid])
              for c in cases}
        if span_metrics(cases, sp)[key] >= r:
            best, lo = qs[mid], mid + 1
        else:
            hi = mid - 1
    return best


# ------------------------------------------------------------------------------------------------ dets
def cmd_dets(a):
    run = R13.Runner(W.Gen(os.path.join(WS, "runs", "w11", "cache", "gen.w13_dets_readonly.none.jsonl")), "oss")
    lists = ["HYB", "HYBP", "OPF", "CAPID", "HYBP+OPF", "HYBP+CAPID", "HYBP+OPF+CAPID", "GOLD"]
    rep = {}
    for spec in a.sets.split(","):
        items = R13.load_items(spec)
        rep[spec] = {}
        for D in lists:
            c = collections.Counter()
            for case in items:
                sp = run.cands(D, case)
                if sp is None:
                    c["missing"] += 1
                    continue
                us = L.unique_surfaces(case["raw_prompt"], sp)
                c["cands"] += len(us)
                c["cases"] += 1
                c["non_gold"] += sum(1 for sf, _, spp in us if not any(
                    s["start"] < g["end"] and g["start"] < s["end"] for s in spp for g in case["gold_spans"]))
                for g in case["gold_spans"]:
                    cov = any(s["start"] < g["end"] and g["start"] < s["end"] for s in sp)
                    full = any(s["start"] <= g["start"] and g["end"] <= s["end"] for s in sp)
                    k = "ns" if g["hard_deny"] else "sh"
                    c[k] += 1
                    c[k + "_cov"] += cov
                    c[k + "_full"] += full
            rep[spec][D] = {"cases": c["cases"], "missing": c["missing"], "cands_per_case": rr(c["cands"] / max(1, c["cases"]), 2),
                            "non_gold_per_case": rr(c["non_gold"] / max(1, c["cases"]), 2),
                            "ns_spans": c["ns"], "ns_D0_not_covered": rr(1 - c["ns_cov"] / max(1, c["ns"])),
                            "ns_full": rr(c["ns_full"] / max(1, c["ns"])),
                            "share_covered": rr(c["sh_cov"] / max(1, c["sh"]))}
            print(spec, D, rep[spec][D], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "dets.json"), "w"), indent=1)
    print("DETS_DONE", flush=True)


# ------------------------------------------------------------------------------------------------ train
def cmd_train(a):
    t00 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rep = {"protocol": "configs/w13_protocol_v0.yaml"}
    fit = load("cand", "peep:fit", "GH+GHP")
    val = load("cand", "peep:val", "GH+GHP+HYB+HYBP")
    LE, SMl = fit["le_layers"], fit["sm_layers"]
    w12 = torch.load(os.path.join(WS, "runs", "w12", "probe", "probe_q3.pt"), weights_only=False)
    w12m = {"kind": "lin", "feat": [("le", w12["layer"])], "p": w12["probe"]}
    vX = {D: stack(val, lambda j, D=D: j["cand"] == D) for D in ("GH", "GHP", "HYB", "HYBP")}
    yv = vX[DEPLOY][2]
    types_v = [j["surfs"][k][1] for j, k in vX[DEPLOY][3]]

    def ev(model, D=DEPLOY):
        le, sm, y, _ = vX[D]
        return score(model, le, sm, LE, SMl).tolist()

    # --- Q3: training candidates GH vs GHP (same layer as W12, same probe recipe)
    trn = {}
    for T in ("GH", "GHP"):
        le, sm, y, meta = stack(fit, lambda j, T=T: j["cand"] == T)
        trn[T] = (le, sm, y, meta)
    rep["n_fit"] = {T: {"cands": len(v[2]), "deny": int(v[2].sum())} for T, v in trn.items()}
    rep["n_val"] = {D: {"cands": len(v[2]), "deny": int(v[2].sum())} for D, v in vX.items()}
    q3 = {}
    for T in ("GH", "GHP"):
        le, sm, y, _ = trn[T]
        m = {"kind": "lin", "feat": [("le", w12["layer"])], "p": fit_lin(le[:, LE.index(w12["layer"])].float(), y)}
        q3[T] = summary(ev(m), yv.tolist())
    q3["w12_probe"] = summary(ev(w12m), yv.tolist())
    TR = "GHP" if q3["GH"]["fm@0.95"] - q3["GHP"]["fm@0.95"] >= 0.02 else "GH"
    rep["Q3"] = {**q3, "train_cands": TR, "rule": "GHP iff fm@0.95 lower by >= 0.02 on val HYBP"}
    print("Q3", json.dumps(rep["Q3"]), flush=True)
    le, sm, y, meta_f = trn[TR]
    types_f = [j["surfs"][k][1] for j, k in meta_f]

    # --- L0c: single layers (detail-line end), span-mean layers, concat
    models = {"w12p": w12m}
    per = {}
    for l in LE:
        m = {"kind": "lin", "feat": [("le", l)], "p": fit_lin(le[:, LE.index(l)].float(), y)}
        per[f"le{l}"] = summary(ev(m), yv.tolist())
        models[f"le{l}"] = m
    for l in SMl:
        m = {"kind": "lin", "feat": [("sm", l)], "p": fit_lin(sm[:, SMl.index(l)].float(), y)}
        per[f"sm{l}"] = summary(ev(m), yv.tolist())
        models[f"sm{l}"] = m
    rep["layers"] = per
    best_le = max((k for k in per if k.startswith("le")), key=lambda k: (per[k]["auc"], -int(k[2:])))
    best_sm = max((k for k in per if k.startswith("sm")), key=lambda k: (per[k]["auc"], -int(k[2:])))
    top3 = sorted((k for k in per if k.startswith("le")), key=lambda k: -per[k]["auc"])[:3]
    cat_feat = [("le", int(k[2:])) for k in top3]
    models["cat3"] = {"kind": "lin", "feat": cat_feat, "p": fit_lin(feats_of(cat_feat, le, sm, LE, SMl), y, l2=3e-3)}
    lesm = [("le", int(best_le[2:])), ("sm", int(best_sm[2:]))]
    models["lesm"] = {"kind": "lin", "feat": lesm, "p": fit_lin(feats_of(lesm, le, sm, LE, SMl), y, l2=3e-3)}
    # --- L0d: MLP on the best detail-line layer and on le+sm (early stop on val deployment AUC)
    for nm, ft in (("mlp", [("le", int(best_le[2:]))]), ("mlpls", lesm)):
        Xf = feats_of(ft, le, sm, LE, SMl)
        Xv = feats_of(ft, vX[DEPLOY][0], vX[DEPLOY][1], LE, SMl)
        p = fit_mlp(Xf, y, Xv, yv)
        models[nm] = {"kind": "mlp", "feat": ft, "p": p}
    rep["readouts"] = {}
    for nm in ("w12p", best_le, best_sm, "cat3", "lesm", "mlp", "mlpls"):
        rep["readouts"][nm] = {**summary(ev(models[nm]), yv.tolist()),
                               "GH_auc": rr(M.auc(ev(models[nm], "GH"), vX["GH"][2]))}
    rep["best_le"], rep["best_sm"], rep["cat3_layers"] = best_le, best_sm, top3
    # --- L0b: constrained verbal logit (raw; calibrated with type one-hot on the fit subset)
    try:
        vlf = load("vlogit", "peep:fit", "GH")
        vlv = load("vlogit", "peep:val", "GH+HYBP")
        TY = sorted({ty for j in vlf["jobs"] for _, ty in j["surfs"]})

        def vfeat(jobs, D=None):
            X, Y, meta = [], [], []
            for j in jobs:
                if D and j["cand"] != D:
                    continue
                for k, (sf, ty) in enumerate(j["surfs"]):
                    X.append([j["vlogit"][k]] + [float(ty == t) for t in TY])
                    Y.append(j["deny"][k])
                    meta.append((j["case_id"], j["cand"], sf))
            return torch.tensor(X), torch.tensor(Y, dtype=torch.float32), meta
        Xf, Yf, _ = vfeat(vlf["jobs"])
        pv = fit_lin(Xf, Yf)
        Xv, Yv, _ = vfeat(vlv["jobs"], DEPLOY)
        sv_raw = Xv[:, 0].tolist()
        sv_cal = M.apply_logreg([t.to(DEV) for t in pv], Xv.to(DEV)).cpu().tolist()
        rep["vlogit"] = {"raw": summary(sv_raw, Yv.tolist()), "cal_type": summary(sv_cal, Yv.tolist()),
                         "fit_cands": len(Yf), "types": TY}
        models["vlcal"] = {"kind": "vl", "p": pv, "types": TY}
    except FileNotFoundError as e:
        rep["vlogit"] = f"missing: {e}"
    print("readouts", json.dumps(rep["readouts"]), "\nvlogit", json.dumps(rep.get("vlogit")), flush=True)
    # --- best readout by val false-MASK at r = 0.95 (deployment set); type thresholds on top of it
    cands_best = [k for k in rep["readouts"] if k != "w12p"]
    best = min(cands_best, key=lambda k: (rep["readouts"][k]["fm@0.95"], -rep["readouts"][k]["auc"]))
    rep["best_readout"] = best
    sb = ev(models[best])
    rep["type_thr"] = {}
    for mode in ("e", "f"):
        rep["type_thr"][mode] = {}
        for r in RS:
            th = type_thresholds(sb, yv.tolist(), types_v, r, mode)
            dec = apply_type_thr(sb, types_v, th)
            tp = sum(1 for d, t in zip(dec, yv.tolist()) if d and t > 0.5)
            fp = sum(1 for d, t in zip(dec, yv.tolist()) if d and t < 0.5)
            P = int(yv.sum())
            rep["type_thr"][mode][r] = {"recall": rr(tp / P), "false_mask": rr(fp / (len(dec) - P)),
                                        "thr": {g: rr(v, 3) for g, v in th.items()}}
    print("best", best, "type_thr", json.dumps({m: {r: (v["recall"], v["false_mask"]) for r, v in d.items()}
                                                 for m, d in rep["type_thr"].items()}), flush=True)
    # --- per-type AUC (val deployment), strata
    rep["per_type"] = {}
    s12 = ev(w12m)
    for ty in sorted(set(types_v)):
        idx = [i for i, t in enumerate(types_v) if t == ty]
        yy = [yv[i].item() for i in idx]
        if sum(yy) >= 10 and len(yy) - sum(yy) >= 10:
            rep["per_type"][ty] = {"n": len(idx), "deny": int(sum(yy)), "auc_best": rr(M.auc([sb[i] for i in idx], yy)),
                                   "auc_w12p": rr(M.auc([s12[i] for i in idx], yy)),
                                   "share_masked_w12p_tau95": rr(sum(1 for i in idx if s12[i] >= w12["tau95"] and
                                                                     yv[i] < 0.5) / max(1, len(yy) - sum(yy)))}
    items_v = {c["case_id"]: c for c in R13.load_items("peep:val")}
    seen = {j["surfs"][k][0].lower() for j, k in meta_f}
    meta_v = vX[DEPLOY][3]
    strata = {"unseen_surface": lambda j, k: j["surfs"][k][0].lower() not in seen,
              "seen_surface": lambda j, k: j["surfs"][k][0].lower() in seen,
              "long_prompt": lambda j, k: len(items_v[j["case_id"]]["raw_prompt"]) > 900,
              "short_prompt": lambda j, k: len(items_v[j["case_id"]]["raw_prompt"]) <= 450,
              "many_cands": lambda j, k: len(j["surfs"]) >= 12, "few_cands": lambda j, k: len(j["surfs"]) <= 5}
    rep["strata"] = {}
    for nm, f in strata.items():
        idx = [i for i, (j, k) in enumerate(meta_v) if f(j, k)]
        yy = [yv[i].item() for i in idx]
        rep["strata"][nm] = {"n": len(idx), "deny": int(sum(yy)), "auc_best": rr(M.auc([sb[i] for i in idx], yy)),
                             "auc_w12p": rr(M.auc([s12[i] for i in idx], yy)),
                             "fm_w12p_tau_val95": rr(sum(1 for i in idx if s12[i] >= tau_for_recall(s12, yv.tolist(), 0.95)
                                                         and yv[i] < 0.5) / max(1, len(yy) - sum(yy)))}
    # --- Q2 + profile toggles on val GH (W12 probe and best readout), thresholds from val deployment set
    try:
        vp = load("cand", "peep:val", "GH", "none+shuffled+templated+flip+reordered+paraphrased+contra")
        nat = vX["GH"]
        rep["profile_modes"], rep["flip"] = {}, {}
        for nm in ("w12p", best):
            mdl = models[nm]
            sv = ev(mdl)
            taus = {r: tau_for_recall(sv, yv.tolist(), float(r)) for r in RS}
            taus["t0"] = 0.0
            s_nat = score(mdl, nat[0], nat[1], LE, SMl).tolist()
            key = {(j["case_id"], j["surfs"][k][0]): s for (j, k), s in zip(nat[3], s_nat)}
            rep["profile_modes"][nm] = {"natural": {"auc": rr(M.auc(s_nat, nat[2])), "mean": rr(sum(s_nat) / len(s_nat), 3)}}
            for pm in ("none", "shuffled", "templated", "reordered", "paraphrased", "contra"):
                le_, sm_, y_, meta_ = stack(vp, lambda j, pm=pm: j["prof"] == pm)
                s_ = score(mdl, le_, sm_, LE, SMl).tolist()
                same = [((s_i >= taus["0.95"]) == (key[(j["case_id"], j["surfs"][k][0])] >= taus["0.95"]))
                        for (j, k), s_i in zip(meta_, s_) if (j["case_id"], j["surfs"][k][0]) in key]
                rep["profile_modes"][nm][pm] = {"auc": rr(M.auc(s_, y_)), "mean": rr(sum(s_) / len(s_), 3),
                                                "decision_same_as_natural@0.95": rr(sum(same) / max(1, len(same)))}
            le_, sm_, y_, meta_ = stack(vp, lambda j: j["prof"].startswith("flip"))
            s_ = score(mdl, le_, sm_, LE, SMl).tolist()
            fl = collections.defaultdict(dict)
            for (j, k), v in zip(meta_, s_):
                kk = (j["case_id"], j["flip"]["i"], j["surfs"][k][0])
                fl[kk][j["flip"]["side"]] = v
                fl[kk]["target"] = j["surfs"][k][0] in j["flip"]["targets"]
            tg = [v for v in fl.values() if v["target"] and "share" in v and "notshare" in v]
            ot = [v for v in fl.values() if not v["target"] and "share" in v and "notshare" in v]
            d = sorted(v["notshare"] - v["share"] for v in tg)
            rep["flip"][nm] = {"n_target": len(tg), "dir_acc": rr(sum(x > 0 for x in d) / max(1, len(d))),
                               "median_delta": rr(d[len(d) // 2], 3) if d else None,
                               "median_abs_score_minus_tau95": rr(sorted(abs(v["share"] - taus["0.95"]) for v in tg)[len(tg) // 2], 3) if tg else None}
            for r, tau in taus.items():
                rep["flip"][nm][f"decision_flip@{r}"] = rr(sum(v["notshare"] >= tau > v["share"] for v in tg) / max(1, len(tg)))
                rep["flip"][nm][f"other_stable@{r}"] = rr(sum((v["notshare"] >= tau) == (v["share"] >= tau) for v in ot) / max(1, len(ot)))
        g = rep["flip"][best]
        rep["gate_P"] = {"decision_flip@0.90": g["decision_flip@0.90"], "dir_acc": g["dir_acc"],
                         "GO_P": bool(g["decision_flip@0.90"] < 0.5 and g["dir_acc"] >= 0.8)}
        print("flip", json.dumps(rep["flip"]), "\nprofile", json.dumps(rep["profile_modes"]), flush=True)
    except FileNotFoundError as e:
        rep["flip"] = f"missing: {e}"
    # --- J1 token tagger
    try:
        tf = load("tok", "peep:fit", "")
        tv = load("tok", "peep:val", "")
        TL = tf["layers"]
        Xt = torch.cat([r["x"] for r in tf["recs"]])
        Yt = torch.tensor([v for r in tf["recs"] for v in r["deny"]], dtype=torch.float32)
        Xv_ = torch.cat([r["x"] for r in tv["recs"]])
        Yv_ = torch.tensor([v for r in tv["recs"] for v in r["deny"]], dtype=torch.float32)
        jl = {}
        jm = {}
        for li, l in enumerate(TL):
            p = fit_lin(Xt[:, li].float(), Yt)
            jm[l] = p
            jl[l] = rr(M.auc(M.apply_logreg([t.to(DEV) for t in p], Xv_[:, li].float().to(DEV)).cpu(), Yv_))
        bl = max(TL, key=lambda l: (jl[l], -l))
        cases_v = R13.load_items("peep:val")
        sc = j1_scores(jm[bl], tv["recs"], TL.index(bl))
        j1 = {"token_auc_by_layer": jl, "layer": bl, "fit_tokens": len(Yt), "fit_deny": int(Yt.sum())}
        byid = {x["case_id"]: x for x in tv["recs"]}
        j1["tau"] = {}
        for r in RS:
            tau = j1_tau(cases_v, tv["recs"], sc, float(r))
            sp = {c["case_id"]: decode_spans(c["raw_prompt"], byid[c["case_id"]]["off"], sc[c["case_id"]], tau)
                  for c in cases_v}
            j1["tau"][r] = {"tau": rr(tau, 4), **span_metrics(cases_v, sp)}
        # comparison: HYBP + W12 probe (PPW on HYBP at val tau_0.95 of the deployment set) + hard rule, same metrics
        tau12 = tau_for_recall(s12, yv.tolist(), 0.95)
        sp12, d0miss = collections.defaultdict(list), []
        for (j, k), v in zip(meta_v, s12):
            if v >= tau12 or j["surfs"][k][1] in L.HARD:
                c = items_v[j["case_id"]]
                sp12[j["case_id"]] += [[s, e] for s, e in K.find_spans(c["raw_prompt"], j["surfs"][k][0])] or \
                    [list(j["occ"][k])]
        j1["hybp_w12p_0.95"] = span_metrics(cases_v, sp12)
        run = R13.Runner(W.Gen(os.path.join(WS, "runs", "w11", "cache", "gen.w13_dets_readonly.none.jsonl")), "oss")
        rec_d0 = tot_d0 = 0
        sp95 = {c["case_id"]: decode_spans(c["raw_prompt"], byid[c["case_id"]]["off"], sc[c["case_id"]],
                                           j1["tau"]["0.95"]["tau"]) for c in cases_v}
        for c in cases_v:
            hy = run.cands(DEPLOY, c) or []
            for g in c["gold_spans"]:
                if g["hard_deny"] and not any(s["start"] < g["end"] and g["start"] < s["end"] for s in hy):
                    tot_d0 += 1
                    rec_d0 += any(a_ < g["end"] and g["start"] < b_ for a_, b_ in sp95[c["case_id"]])
        j1["D0_hybp_missed"] = tot_d0
        j1["D0_recovered_by_j1@0.95"] = rr(rec_d0 / max(1, tot_d0))
        base = j1["hybp_w12p_0.95"]
        j1["GO_E2E"] = bool((j1["tau"]["0.95"]["recall_direct"] >= base["recall_direct"] - 0.02 and
                             j1["tau"]["0.95"]["share_touched"] < base["share_touched"]) or
                            j1["D0_recovered_by_j1@0.95"] >= 0.30)
        rep["J1"] = j1
        models["j1"] = {"layer": bl, "p": jm[bl], "tau": {r: j1["tau"][r]["tau"] for r in RS}}
        print("J1", json.dumps(j1), flush=True)
    except FileNotFoundError as e:
        rep["J1"] = f"missing: {e}"
    # --- thresholds for export (val deployment set)
    thr = {}
    for nm in [k for k in models if k in rep["readouts"] or k == "vlcal"]:
        if nm == "vlcal":
            sv = sv_cal
            yy = Yv.tolist()
        else:
            sv, yy = ev(models[nm]), yv.tolist()
        thr[nm] = {r: tau_for_recall(sv, yy, float(r)) for r in RS}
        thr[nm]["t0"] = 0.0
    for mode in ("e", "f"):
        thr[f"typ{mode}"] = {r: rep["type_thr"][mode][r]["thr"] for r in RS}
    rep["thresholds"] = {k: {r: (v if isinstance(v, dict) else rr(v, 4)) for r, v in d.items()} for k, d in thr.items()}
    torch.save({"models": models, "thr": thr, "best": best, "train_cands": TR, "le_layers": LE, "sm_layers": SMl},
               os.path.join(OUT, "models.pt"))
    rep["seconds"] = round(time.time() - t00)
    json.dump(rep, open(os.path.join(OUT, "readout_report.json"), "w"), indent=1)
    print("TRAIN_DONE", flush=True)


# ------------------------------------------------------------------------------------------------ P (counterfactual)
def flip_pairs(rec, feat_spec, LE, SMl):
    """Fit / val templated flip jobs -> features, labels (target leaf label follows the flip side, others = gold
    label), pair index arrays (target pairs share -> notshare, non-target pairs)."""
    X, Y, key = [], [], {}
    for j, le, sm in zip(rec["jobs"], rec["le"], rec["sm"]):
        if not j["prof"].startswith("flip"):
            continue
        Z = feats_of(feat_spec, le, sm, LE, SMl)
        for k, (sf, _) in enumerate(j["surfs"]):
            tgt = sf in j["flip"]["targets"]
            y = (1.0 if j["flip"]["side"] == "notshare" else 0.0) if tgt else float(j["deny"][k])
            key[(j["case_id"], j["flip"]["i"], sf, j["flip"]["side"])] = (len(Y), tgt)
            X.append(Z[k])
            Y.append(y)
    tp, op = [], []
    for (cid, i, sf, side), (idx, tgt) in key.items():
        if side != "share":
            continue
        o = key.get((cid, i, sf, "notshare"))
        if o is None:
            continue
        (tp if tgt else op).append((idx, o[0]))
    return torch.stack(X).float(), torch.tensor(Y), torch.tensor(tp, dtype=torch.long), torch.tensor(op, dtype=torch.long)


def fit_P(Xn, yn, Xf, yf, tp, op, lf, li, steps=600, l2=1e-3, seed=0):
    torch.manual_seed(seed)
    X = torch.cat([Xn, Xf])
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Zn, Zf = ((Xn - mu) / sd).to(DEV), ((Xf - mu) / sd).to(DEV)
    yn, yf = yn.to(DEV), yf.to(DEV)
    tp, op = tp.to(DEV), op.to(DEV)
    y = torch.cat([yn, yf])
    pos = y.mean().clamp(1e-3, 1 - 1e-3)
    w = torch.zeros(Zn.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=5e-3)
    for _ in range(steps):
        zn, zf = Zn @ w + b, Zf @ w + b
        z = torch.cat([zn, zf])
        wt = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=wt) + l2 * (w * w).sum()
        if lf and len(tp):
            loss = loss + lf * torch.relu(1 - (zf[tp[:, 1]] - zf[tp[:, 0]])).mean()
        if li and len(op):
            loss = loss + li * ((zf[op[:, 1]] - zf[op[:, 0]]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [mu.cpu(), sd.cpu(), w.detach().cpu(), b.detach().cpu()]


def cmd_trainP(a):
    """Prototype P (protocol v0 stage_P): linear readout on the best readout's features (le + sm) trained on fit natural
    + fit templated flips, with a pairwise flip hinge and an invariance term; control = same data, BCE only."""
    pk = torch.load(os.path.join(OUT, "models.pt"), weights_only=False)
    LE, SMl = pk["le_layers"], pk["sm_layers"]
    rep = json.load(open(os.path.join(OUT, "readout_report.json")))
    best = pk["best"]
    ft = pk["models"][best]["feat"]
    fit = load("cand", "peep:fit", "GH+GHP")
    le, sm, yn, _ = stack(fit, lambda j: j["cand"] == pk["train_cands"])
    Xn = feats_of(ft, le, sm, LE, SMl)
    ff = load("cand", "peep:fit", "GH", "flip")
    Xf, yf, tp, op = flip_pairs(ff, ft, LE, SMl)
    del ff
    val = load("cand", "peep:val", "GH+GHP+HYB+HYBP")
    lev, smv, yv, _ = stack(val, lambda j: j["cand"] == DEPLOY)
    Xv = feats_of(ft, lev, smv, LE, SMl)
    vp = load("cand", "peep:val", "GH", "none+shuffled+templated+flip+reordered+paraphrased+contra")
    Xvf, yvf, tpv, opv = flip_pairs(vp, ft, LE, SMl)
    out = {"feat": ft, "n": {"fit_nat": len(yn), "fit_flip": len(yf), "fit_target_pairs": len(tp),
                             "fit_other_pairs": len(op), "val_target_pairs": len(tpv)}}
    models = {}
    for nm, lf, li in (("Pctl", 0.0, 0.0), ("P05", 0.5, 0.5), ("P1", 1.0, 1.0)):
        p = fit_P(Xn, yn, Xf, yf, tp, op, lf, li)
        sv = M.apply_logreg([t.to(DEV) for t in p], Xv.to(DEV)).cpu().tolist()
        sf_ = M.apply_logreg([t.to(DEV) for t in p], Xvf.to(DEV)).cpu()
        row = summary(sv, yv.tolist())
        for r in ("0.80", "0.90", "0.95", "t0"):
            tau = 0.0 if r == "t0" else tau_for_recall(sv, yv.tolist(), float(r))
            row[f"flip_both_correct@{r}"] = rr(float(((sf_[tpv[:, 1]] >= tau) & (sf_[tpv[:, 0]] < tau)).float().mean()))
            row[f"flip_other_stable@{r}"] = rr(float(((sf_[opv[:, 1]] >= tau) == (sf_[opv[:, 0]] >= tau)).float().mean()))
        row["flip_dir_acc"] = rr(float((sf_[tpv[:, 1]] > sf_[tpv[:, 0]]).float().mean()))
        out[nm] = row
        models[nm] = {"kind": "lin", "feat": ft, "p": p}
        print(nm, json.dumps(row), flush=True)
    # reference on the same val flips: the best readout (its own thresholds)
    sv = score(pk["models"][best], lev, smv, LE, SMl).tolist()
    s_b = []
    for j, le_, sm_ in zip(vp["jobs"], vp["le"], vp["sm"]):
        if j["prof"].startswith("flip"):
            s_b += score(pk["models"][best], le_, sm_, LE, SMl).tolist()
    s_b = torch.tensor(s_b)
    ref = {}
    for r in ("0.80", "0.90", "0.95", "t0"):
        tau = 0.0 if r == "t0" else tau_for_recall(sv, yv.tolist(), float(r))
        ref[f"flip_both_correct@{r}"] = rr(float(((s_b[tpv[:, 1]] >= tau) & (s_b[tpv[:, 0]] < tau)).float().mean()))
    ref["flip_dir_acc"] = rr(float((s_b[tpv[:, 1]] > s_b[tpv[:, 0]]).float().mean()))
    out["best_readout_ref"] = {"name": best, **summary(sv, yv.tolist()), **ref}
    selP = min(("P05", "P1"), key=lambda k: (out[k]["fm@0.95"], -out[k]["flip_both_correct@0.90"]))
    out["selected_P"] = selP
    rep["P"] = out
    pk["models"].update(models)
    for nm in models:
        sv_ = M.apply_logreg([t.to(DEV) for t in models[nm]["p"]], Xv.to(DEV)).cpu().tolist()
        pk["thr"][nm] = {r: tau_for_recall(sv_, yv.tolist(), float(r)) for r in RS}
        pk["thr"][nm]["t0"] = 0.0
    torch.save(pk, os.path.join(OUT, "models.pt"))
    json.dump(rep, open(os.path.join(OUT, "readout_report.json"), "w"), indent=1)
    print("TRAINP_DONE", selP, flush=True)


def cmd_j1thr(a):
    """Recompute the J1 thresholds / val span metrics with the current w13_lib content-word rule (v1 note)."""
    pk = torch.load(os.path.join(OUT, "models.pt"), weights_only=False)
    rep = json.load(open(os.path.join(OUT, "readout_report.json")))
    jm = pk["models"]["j1"]
    tv = load("tok", "peep:val", "")
    sc = j1_scores(jm["p"], tv["recs"], tv["layers"].index(jm["layer"]))
    cases_v = R13.load_items("peep:val")
    byid = {x["case_id"]: x for x in tv["recs"]}
    old = rep["J1"]["tau"]
    rep["J1"]["tau_rule_v0"] = old
    rep["J1"]["tau"] = {}
    for r in RS:
        tau = j1_tau(cases_v, tv["recs"], sc, float(r))
        sp = {c["case_id"]: decode_spans(c["raw_prompt"], byid[c["case_id"]]["off"], sc[c["case_id"]], tau)
              for c in cases_v}
        rep["J1"]["tau"][r] = {"tau": rr(tau, 4), **span_metrics(cases_v, sp)}
    jm["tau"] = {r: rep["J1"]["tau"][r]["tau"] for r in RS}
    torch.save(pk, os.path.join(OUT, "models.pt"))
    json.dump(rep, open(os.path.join(OUT, "readout_report.json"), "w"), indent=1)
    print("J1THR", json.dumps(rep["J1"]["tau"]), flush=True)


# ------------------------------------------------------------------------------------------------ export
def cmd_export(a):
    pk = torch.load(os.path.join(OUT, "models.pt"), weights_only=False)
    models, thr, best = pk["models"], pk["thr"], pk["best"]
    LE, SMl = pk["le_layers"], pk["sm_layers"]
    names = a.names.split(",") if a.names else [k for k in models if k not in ("j1", "vlcal")]
    names = [n for n in names if n not in ("typf", "type")]
    os.makedirs(EXT, exist_ok=True)
    offline = {}
    for nm in names + ["typf", "type"]:
        src = best if nm in ("typf", "type") else nm
        th = dict(thr[nm]) if nm in thr else None
        if nm == "w12p":  # W12 tau95 (val HYB): PPS_w12p@w12_<D> reproduces the W12 PPX_PPW_<D> decisions exactly
            th["w12"] = float(torch.load(os.path.join(WS, "runs", "w12", "probe", "probe_q3.pt"),
                                         weights_only=False)["tau95"])
        if th is not None:
            json.dump({r: v for r, v in th.items()}, open(os.path.join(EXT, f"thr_{nm}.json"), "w"), indent=1)
        for spec in a.sets.split(","):
            fp = os.path.join(FEAT, f"cand_{ds(spec)}__{a.lists}__natural.pt")
            if not os.path.exists(fp):
                print("missing", fp, flush=True)
                continue
            rec = torch.load(fp, weights_only=False)
            rows = collections.defaultdict(dict)
            sfp = os.path.join(EXT, f"score_{nm}__{ds(spec)}.jsonl")
            if os.path.exists(sfp):  # merge: other candidate lists exported earlier stay
                for x in open(sfp):
                    r_ = json.loads(x)
                    rows[r_["case_id"]].update(r_["scores"])
            for j, le, sm in zip(rec["jobs"], rec["le"], rec["sm"]):
                s = score(models[src], le, sm, LE, SMl).tolist()
                rows[j["case_id"]][j["cand"]] = {sf: round(v, 4) for (sf, _), v in zip(j["surfs"], s)}
            with open(os.path.join(EXT, f"score_{nm}__{ds(spec)}.jsonl"), "w") as fo:
                for cid, sc in rows.items():
                    fo.write(json.dumps({"case_id": cid, "scores": sc}, ensure_ascii=False) + "\n")
            # offline check of the val thresholds on this set (labels used for evaluation only)
            if th is not None:
                for D in sorted({j["cand"] for j in rec["jobs"]}):
                    sv, yy, ty = [], [], []
                    for j in rec["jobs"]:
                        if j["cand"] == D:
                            sv += [rows[j["case_id"]][D][sf] for sf, _ in j["surfs"]]
                            yy += j["deny"]
                            ty += [t for _, t in j["surfs"]]
                    for r, tau in th.items():
                        dec = [v >= (tau.get(t, tau["_"]) if isinstance(tau, dict) else tau) for v, t in zip(sv, ty)]
                        P_ = sum(yy)
                        offline.setdefault(spec, {}).setdefault(D, {}).setdefault(nm, {})[r] = {
                            "recall": rr(sum(1 for d, y_ in zip(dec, yy) if d and y_) / max(1, P_)),
                            "false_mask": rr(sum(1 for d, y_ in zip(dec, yy) if d and not y_) / max(1, len(yy) - P_))}
                    offline[spec][D][nm]["auc"] = rr(M.auc(sv, yy))
            print("exported", nm, spec, len(rows), flush=True)
    if "j1" in models and a.j1:
        jm = models["j1"]
        for spec in a.sets.split(","):
            fp = os.path.join(FEAT, f"tok_{ds(spec)}.pt")
            if not os.path.exists(fp):
                continue
            tv = torch.load(fp, weights_only=False)
            li = tv["layers"].index(jm["layer"])
            sc = j1_scores(jm["p"], tv["recs"], li)
            items = {c["case_id"]: c for c in R13.load_items(spec)}
            with open(os.path.join(EXT, f"j1__{ds(spec)}.jsonl"), "w") as fo:
                for r in tv["recs"]:
                    t = items[r["case_id"]]["raw_prompt"]
                    fo.write(json.dumps({"case_id": r["case_id"], "spans": {
                        k: decode_spans(t, r["off"], sc[r["case_id"]], v) for k, v in jm["tau"].items()}}) + "\n")
            print("exported j1", spec, flush=True)
    fo_ = os.path.join(OUT, "offline_thresholds.json")
    prev = json.load(open(fo_)) if os.path.exists(fo_) else {}
    for spec, v in offline.items():
        for D, w in v.items():
            prev.setdefault(spec, {}).setdefault(D, {}).update(w)
    json.dump(prev, open(fo_, "w"), indent=1)
    print("EXPORT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dets", "train", "trainP", "j1thr", "export"])
    ap.add_argument("--sets", default="peep:val,peep:tdev")
    ap.add_argument("--lists", default="HYB+HYBP+GOLD")
    ap.add_argument("--names", default="")
    ap.add_argument("--j1", action="store_true")
    a = ap.parse_args()
    {"dets": cmd_dets, "train": cmd_train, "trainP": cmd_trainP, "j1thr": cmd_j1thr, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
