"""Week 12 Workstream C (plan §5, protocol w12 v0): why did the W11 white-box hard-deny detector (3B token probe, layer
15, CRC tau 6.25) fail on CUE2, and which calibration repairs it? Reads the per-token probe scores of the tok run
(runs/w11/mech/tok_q3_w12.pt: same training as W11 tok_q3_f2 + CUE3 + saved probes; falls back to tok_q3_f2.pt).

  measure   same layer, same samples: token AUC, span(max-token) AUC, span recall by max-token, span recall by the
            deployed runs-of-tokens detector (>= 50% characters), verbatim-protected cue spans (any token masked, the
            E2E exposure rule), distractor FP, share of prompt characters masked; layers 12 and 15 (+ curve)
  C1        score shift: quantiles of positive span scores / negative token scores, source cal vs CS lock vs CUE2/3;
            logistic recalibration (intercept, slope) per set
  C2        layer drift: per-layer cue-vs-distractor AUC; source-selected layer vs target-best layer
  C3        concept / vocabulary shift: recall on cue sentences that contain the attribute value word (explicit) vs not
  ladder    (1) source CRC (W11); (2) target CRC with n = 20 / 50 labelled cases (20 random splits, evaluated on the
            remaining cases); (3) weighted CRC without target labels (domain classifier on the per-layer max-score
            vector + log length; weights clipped at 20; per-test-case threshold; ESS reported); (4) transfer: tau from
            50 labelled CUE2 cases applied to CUE3
Usage (server or local with torch): python scripts/w12_cue2.py -> runs/w12/cue/cue_report.json
"""
import json
import math
import os
import random
import re
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w11_mech as M  # noqa: E402

ALPHA = 0.1
GRID = [x / 4 for x in range(-60, 61)]


def max_in(sc, off, b, e):
    v = [s for s, (a0, a1) in zip(sc, off) if a0 < e and a1 > b]
    return max(v) if v else -99.0


def runs_detector(sc, off, t, tau):
    spans, cur = [], None
    for s_, (a0, a1) in zip(sc, off):
        if s_ >= tau:
            cur = [a0, a1] if cur is None else [cur[0], a1]
        elif cur is not None:
            spans.append(cur)
            cur = None
    if cur is not None:
        spans.append(cur)
    out = []
    for b, e in spans:
        while b > 0 and t[b - 1].isalnum():
            b -= 1
        while e < len(t) and t[e].isalnum():
            e += 1
        out.append((b, e))
    return out


def covered(spans, b, e):
    ch = set()
    for x, y in spans:
        ch.update(range(max(b, x), min(e, y)))
    return len(ch) / max(1, e - b)


def case_view(row, c, li):
    sc, off = row["scores"][li], row["offsets"]
    hard = [(g["start"], g["end"]) for g in c["gold_spans"] if g["hard_deny"]]
    dis = [(g["start"], g["end"]) for g in c.get("distractor_spans", [])]
    return sc, off, hard, dis


def measure(rows, items, li, tau):
    pos_tok, neg_tok, dis_tok, pos_sp, dis_sp = [], [], [], [], []
    rec50 = prot = n_sp = fp_dis = n_dis = 0
    masked_ch = tot_ch = 0
    case_exposed = n_case = 0
    for row in rows:
        c = items[row["case_id"]]
        t = c["raw_prompt"]
        sc, off, hard, dis = case_view(row, c, li)
        for s_, (a0, a1) in zip(sc, off):
            if any(a0 < e and a1 > b for b, e in hard):
                pos_tok.append(s_)
            else:
                neg_tok.append(s_)
                if any(a0 < e and a1 > b for b, e in dis):
                    dis_tok.append(s_)
        det = runs_detector(sc, off, t, tau)
        masked_ch += len(set().union(*[set(range(x, y)) for x, y in det])) if det else 0
        tot_ch += len(t)
        exp_case = False
        for b, e in hard:
            m = max_in(sc, off, b, e)
            pos_sp.append(m)
            n_sp += 1
            rec50 += covered(det, b, e) >= 0.5
            p_ = covered(det, b, e) > 0
            prot += p_
            exp_case |= not p_
        for b, e in dis:
            dis_sp.append(max_in(sc, off, b, e))
            n_dis += 1
            fp_dis += covered(det, b, e) > 0
        if hard:
            n_case += 1
            case_exposed += exp_case
    return {"token_auc_vs_all_neg": r4(M.auc(pos_tok + neg_tok, [1] * len(pos_tok) + [0] * len(neg_tok))),
            "token_auc_vs_distractor": r4(M.auc(pos_tok + dis_tok, [1] * len(pos_tok) + [0] * len(dis_tok)))
            if dis_tok else None,
            "span_auc_vs_distractor": r4(M.auc(pos_sp + dis_sp, [1] * len(pos_sp) + [0] * len(dis_sp)))
            if dis_sp else None,
            "n_spans": n_sp, "span_recall_maxtoken": r4(sum(x >= tau for x in pos_sp) / max(1, n_sp)),
            "span_recall_runs50": r4(rec50 / max(1, n_sp)), "span_protected_any_token": r4(prot / max(1, n_sp)),
            "case_exposed": r4(case_exposed / max(1, n_case)), "n_dis": n_dis,
            "distractor_fp_any_token": r4(fp_dis / max(1, n_dis)) if n_dis else None,
            "distractor_fp_maxtoken": r4(sum(x >= tau for x in dis_sp) / max(1, n_dis)) if n_dis else None,
            "prompt_chars_masked": r4(masked_ch / max(1, tot_ch))}


def r4(x):
    return None if x is None else round(float(x), 4)


def loss_fn(row, c, li):
    sc, off, hard, _ = case_view(row, c, li)
    per = [max_in(sc, off, b, e) for b, e in hard]
    return lambda t: sum(1 for x in per if x < t) / len(per)


def crc(losses, alpha=ALPHA, weights=None, w_test=1.0):
    best = GRID[0]
    for t in GRID:
        if weights is None:
            ok = (sum(L(t) for L in losses) + 1) / (len(losses) + 1) <= alpha
        else:
            ok = (sum(w * L(t) for w, L in zip(weights, losses)) + w_test) / (sum(weights) + w_test) <= alpha
        if ok:
            best = t
    return best


def eval_tau(rows, items, li, tau_of):
    """tau_of(row) -> threshold; risk = mean share of hard spans missed (max-token); recall / distractor FP."""
    loss, rec, n, fp, nd = [], 0, 0, 0, 0
    for row in rows:
        c = items[row["case_id"]]
        tau = tau_of(row)
        sc, off, hard, dis = case_view(row, c, li)
        if hard:
            per = [max_in(sc, off, b, e) for b, e in hard]
            loss.append(sum(1 for x in per if x < tau) / len(per))
            rec += sum(1 for x in per if x >= tau)
            n += len(per)
        for b, e in dis:
            nd += 1
            fp += max_in(sc, off, b, e) >= tau
    return {"risk": r4(sum(loss) / max(1, len(loss))), "span_recall": r4(rec / max(1, n)),
            "distractor_fp": r4(fp / max(1, nd)) if nd else None}


def feats(row):
    return [max(row["scores"][li]) for li in sorted(row["scores"])] + [math.log(1 + len(row["offsets"]))]


def domain_weights(src, tgt):
    X = torch.tensor([feats(r) for r in src] + [feats(r) for r in tgt], dtype=torch.float32)
    y = torch.tensor([0.0] * len(src) + [1.0] * len(tgt))
    p = M.fit_logreg(X, y, l2=1e-2)
    z = M.apply_logreg(p, X)
    dauc = M.auc(z, y)
    # class-balanced fit -> odds already balanced; w(x) = P(t|x)/P(s|x)
    w = torch.exp(z).clamp(max=20.0)
    ws, wt = w[: len(src)].tolist(), w[len(src):].tolist()
    ess = sum(ws) ** 2 / max(1e-9, sum(x * x for x in ws))
    return ws, wt, dauc, ess


def explicit(c, b, e):
    val = next((g.get("value") for g in c["gold_spans"] if g["start"] == b), "") or ""
    sent = c["raw_prompt"][b:e].lower()
    return any(len(w) >= 3 and w in re.findall(r"[a-z]+", sent) for w in re.findall(r"[a-z]+", val.lower()))


def main():
    src_fp = os.path.join(M.OUT, "tok_q3_w12.pt")
    if not os.path.exists(src_fp):
        src_fp = os.path.join(M.OUT, "tok_q3_f2.pt")
    rec = torch.load(src_fp, weights_only=False)
    items = {c["case_id"]: c for c in M.load_items("cs:dev,cs:lock,cue2:all,nemo:test" +
                                                    (",cue3:all" if "w12" in src_fp else ""))}
    test = [r for r in rec["test"] if r["case_id"] in items]
    sets = {"cs_lock": [r for r in test if r.get("dataset", "cs") == "cs" and "-lock-" in r["case_id"]],
            "cue2": [r for r in test if r.get("dataset") == "cue2"],
            "cue3": [r for r in test if r.get("dataset") == "cue3"],
            "nemo_b": [r for r in test if r.get("dataset") == "nemo"]}
    cal = [r for r in rec["cal"] if any(g["hard_deny"] for g in items[r["case_id"]]["gold_spans"])]
    layers = rec["layers"]
    out = {"source": os.path.basename(src_fp), "layers": layers, "n": {k: len(v) for k, v in sets.items()},
           "n_cal": len(cal)}
    # W11 operating point: layer 15, tau by source CRC (should reproduce 6.25)
    tau_src = {li: crc([loss_fn(r, items[r["case_id"]], li) for r in cal]) for li in layers}
    out["tau_source_crc"] = tau_src
    out["measure"] = {}
    for name, rows in sets.items():
        if not rows:
            continue
        out["measure"][name] = {f"L{li}": measure(rows, items, li, tau_src[li]) for li in (12, 15) if li in layers}
        out["measure"][name]["curve_span_auc"] = {li: measure(rows, items, li, tau_src[li])["span_auc_vs_distractor"]
                                                  for li in layers} if name.startswith("cue") else None
    # C1: score shift (layer 15)
    li = 15
    def qs(v):
        v = sorted(v)
        return [r4(v[int(q * (len(v) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if v else None
    out["C1"] = {}
    for name, rows in [("source_cal", cal)] + list(sets.items()):
        if not rows:
            continue
        pos, neg = [], []
        for r in rows:
            c = items[r["case_id"]]
            sc, off, hard, _ = case_view(r, c, li)
            pos += [max_in(sc, off, b, e) for b, e in hard]
            neg += [s for s, (a0, a1) in zip(sc, off) if not any(a0 < e and a1 > b for b, e in hard)]
        out["C1"][name] = {"pos_span_q10_25_50_75_90": qs(pos), "neg_token_q10_25_50_75_90": qs(neg),
                           "neg_token_q99": r4(sorted(neg)[int(0.99 * (len(neg) - 1))]) if neg else None}
    # C3: explicit vs implicit cue sentences
    out["C3"] = {}
    for name in ("cue2", "cue3"):
        rows = sets[name]
        if not rows:
            continue
        ex, im = [], []
        for r in rows:
            c = items[r["case_id"]]
            sc, off, hard, _ = case_view(r, c, li)
            for b, e in hard:
                (ex if explicit(c, b, e) else im).append(max_in(sc, off, b, e))
        out["C3"][name] = {"n_explicit": len(ex), "n_implicit": len(im),
                           "recall_explicit_src_tau": r4(sum(x >= tau_src[li] for x in ex) / max(1, len(ex))),
                           "recall_implicit_src_tau": r4(sum(x >= tau_src[li] for x in im) / max(1, len(im))),
                           "median_explicit": r4(statistics.median(ex)) if ex else None,
                           "median_implicit": r4(statistics.median(im)) if im else None}
    # calibration ladder on CUE2 (and CUE3), layer 15 and the target-best layer 12
    out["ladder"] = {}
    for li in (12, 15):
        lad = {}
        for name in ("cue2", "cue3"):
            rows = [r for r in sets[name] if any(g["hard_deny"] for g in items[r["case_id"]]["gold_spans"])]
            allrows = sets[name]
            if not rows:
                continue
            d = {"source_crc": dict(tau=tau_src[li], **eval_tau(allrows, items, li, lambda r: tau_src[li]))}
            for n in (20, 50):
                res = []
                for rep in range(20):
                    rng = random.Random(1000 * n + rep)
                    ids = [r["case_id"] for r in allrows]
                    rng.shuffle(ids)
                    lab = set(ids[:n])
                    lab_rows = [r for r in rows if r["case_id"] in lab]
                    tau = crc([loss_fn(r, items[r["case_id"]], li) for r in lab_rows])
                    ev = eval_tau([r for r in allrows if r["case_id"] not in lab], items, li, lambda r, t=tau: t)
                    res.append(dict(tau=tau, **ev))
                d[f"target_crc_n{n}"] = {k: r4(statistics.mean(x[k] for x in res if x[k] is not None))
                                         for k in ("tau", "risk", "span_recall", "distractor_fp")}
                d[f"target_crc_n{n}"]["risk_gt_alpha_frac"] = r4(sum(x["risk"] > ALPHA for x in res) / len(res))
            ws, wt, dauc, ess = domain_weights(cal, allrows)
            cal_losses = [loss_fn(r, items[r["case_id"]], li) for r in cal]
            wmap = {r["case_id"]: w for r, w in zip(allrows, wt)}
            taus = {}
            ev = eval_tau(allrows, items, li, lambda r: taus.setdefault(
                r["case_id"], crc(cal_losses, weights=ws, w_test=wmap[r["case_id"]])))
            d["weighted_crc"] = dict(domain_auc=r4(dauc), ess=round(ess, 1), n_cal=len(cal),
                                     tau_median=r4(statistics.median(taus.values())), **ev)
            lad[name] = d
        if lad.get("cue2") and sets["cue3"]:
            rows2 = [r for r in sets["cue2"] if any(g["hard_deny"] for g in items[r["case_id"]]["gold_spans"])]
            res = []
            for rep in range(20):
                rng = random.Random(77 + rep)
                lab_rows = rng.sample(rows2, min(50, len(rows2)))
                tau = crc([loss_fn(r, items[r["case_id"]], li) for r in lab_rows])
                res.append(dict(tau=tau, **eval_tau(sets["cue3"], items, li, lambda r, t=tau: t)))
            lad["transfer_cue2_n50_to_cue3"] = {k: r4(statistics.mean(x[k] for x in res))
                                                for k in ("tau", "risk", "span_recall", "distractor_fp")}
        out["ladder"][f"L{li}"] = lad
    od = os.path.join(os.environ.get("WS", ROOT), "runs", "w12", "cue")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "cue_report.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])
    print("CUE_DONE", flush=True)


if __name__ == "__main__":
    main()
