"""Week 7 §6.2–6.3: can the oracle single-span disclosure gain be learned without the label, and at what privacy cost?

Offline on the ALL1PRT / ALL1TXT tables (w7_pr_eval.py: every single-span disclosure scored for every case).
Setting PRT: disclosed span as text + steering for the rest, base = PR_nonoise. Setting TXT: text only, base = NR.
Selectors (one span per case; all label-free unless marked):
  RAND    exact expectation over the case's masked spans (no sampling noise)
  MI      static clinical relevance: mutual information I(type present; dx) on the train rows
  SHIFT   KL(q' || q): q = the server's 4-option distribution at base (returned to the client), q'(o) ~ q(o) P(s|o)
          with P(s|dx) from train (Laplace) -- deployable, the client knows its own span and the options
  DISC    |log P(s|o1) - log P(s|o2)| for the top-2 options of q -- deployable
  CONF    max server confidence after disclosure (needs one server query per candidate span, so it reveals every
          candidate: NOT deployable; label-free reference only)
  NBSPEC  client-side naive Bayes (all own evidence, train stats) picks o_hat; disclose the span most specific to o_hat
          (log P(s|o_hat) - log max_{o != o_hat} P(s|o)) -- deployable; LOCAL_NB = the client answering alone
  LEARN   gain predictor fit on half A only (labels used for training there), features below; applied to half B
  ORACLE  argmax p(correct) after disclosure (uses the label)
  LOWLEAK privacy-first: the span the attacker could already guess best (highest attacker prior)
Privacy cost of the disclosed span: surprisal -log2 P_att(span present | attacker knowledge), attacker = logistic prior
on the masked question (PUB) or + the server's own answer (PUBPRED); trained on the train rows (w7_leak_audit.features).
Gate: disclose only for the q% cases with the lowest base confidence (server-visible), else keep base.
Usage (server or local with numpy/sklearn): python -I scripts/w7_selector.py --halves A.jsonl B.jsonl --train train.jsonl
          --base eval_test.jsonl --all1 eval_A_all1.jsonl eval_B_all1.jsonl --out out.json
"""
import argparse
import collections
import json
import math
import os
import random
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w7_leak_audit import features  # noqa: E402


HIGH_KEYS = ("hiv", "sexual", "sex with", "unprotected sex", "genital", "vaginal", "pregnan", "menstruation", "menarche",
             "hormone", "alcohol", "drug use", "stimulant", "psychiatric", "depression", "anxi", "antipsychotic",
             "mood instability", "depersonalization", "cancer", "herpes", "gonorrhea", "syphilis", "chlamydia", "urethr",
             "dyspareunia", "altered_mental", "altered_behaviour")  # last three: Pri-NLICE type names


def tier(span, is_antecedent):
    """Our sensitivity rubric (the paper's level file is not released; week7_report.md §6.3): HIGH = special-category
    health data (sexual/reproductive health, HIV/STI, substance use, mental health, cancer), MED = other history,
    LOW = current symptoms."""
    t = span.lower()
    if any(k in t for k in HIGH_KEYS):
        return "HIGH"
    return "MED" if is_antecedent else "LOW"


def jsonl(path):
    """Rows of a JSONL file; a truncated last line (job stopped mid-write) is skipped."""
    out = []
    for x in open(path):
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def softmax(lp):
    lp = np.asarray(lp, dtype=float)
    p = np.exp(lp - lp.max())
    return p / p.sum()


def boot(d, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(d)
    s = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * s[int(0.025 * n)], 100 * s[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--halves", nargs=2, required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--all1", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    half = {}
    rows = {}
    for hp, name in zip(args.halves, ("A", "B")):
        for x in open(hp):
            if x.strip():
                r = json.loads(x)
                rows[r["w7_id"]] = r
                half[r["w7_id"]] = name
    base = collections.defaultdict(dict)
    for f in args.base:
        for r in jsonl(f):
            if r["w7_id"] in rows:
                base[r["cond"]][r["w7_id"]] = r
    all1 = collections.defaultdict(dict)
    for f in args.all1:
        for r in jsonl(f):
            if r["w7_id"] in rows:
                all1[r["cond"]][r["w7_id"]] = r
    train = [json.loads(x) for x in open(args.train) if x.strip()]

    # train statistics: P(type present | dx), MI(type; dx)
    dx_c = collections.Counter(r["correct_answer"] for r in train)
    types = sorted({e for r in rows.values() for e in r["symptoms_mask"] + r["antecedents_mask"]} |
                   {e for r in train for e in r["symptoms_mask"] + r["antecedents_mask"]})
    pres = collections.defaultdict(collections.Counter)
    for r in train:
        for e in set(r["symptoms"] + r["antecedents"]):
            pres[e][r["correct_answer"]] += 1
    N = len(train)

    def p_s_dx(s, dx):
        return (pres[s][dx] + 1) / (dx_c.get(dx, 0) + 2)

    vocab = sorted({e for r in train for e in r["symptoms"] + r["antecedents"]})

    def nb_scores(r, opts):
        """Client-side Bernoulli naive Bayes over ALL its own evidence (present and absent), train statistics only."""
        have = set(r["symptoms"] + r["antecedents"])
        out = []
        for o in opts:
            sc = math.log((dx_c.get(o, 0) + 1) / (N + len(dx_c)))
            for e in vocab:
                p = p_s_dx(e, o)
                sc += math.log(p) if e in have else math.log(1 - p)
            out.append(sc)
        return np.array(out)

    mi = {}
    for s in types:
        tot = 0.0
        ps = sum(pres[s].values()) / N
        for dx, c in dx_c.items():
            pd = c / N
            for present in (1, 0):
                pj = (pres[s][dx] if present else c - pres[s][dx]) / N
                pm = ps if present else 1 - ps
                if pj > 0:
                    tot += pj * math.log(pj / (pd * pm))
        mi[s] = tot

    # attacker priors (PUB, PUB + server answer) for surprisal of the disclosed span
    ev = types
    ev2i = {e: i for i, e in enumerate(ev)}
    keep_vocab = sorted({e for r in train + list(rows.values()) for e in r["symptoms_remain"] + r["antecedents_remain"]})
    k2i = {e: i for i, e in enumerate(keep_vocab)}
    dxs = sorted(set(dx_c) | {r["correct_answer"] for r in rows.values()})
    dx2i = {d: i for i, d in enumerate(dxs)}
    Y = np.zeros((len(train), len(ev)), dtype=np.int8)
    for j, r in enumerate(train):
        for e in r["symptoms_mask"] + r["antecedents_mask"]:
            Y[j, ev2i[e]] = 1
    att = {}
    for name, use_dx in (("PUB", False), ("PUBPRED", True)):
        X = np.stack([features(r, k2i, dx2i if use_dx else None) for r in train])
        att[name] = ([float(Y[0, e]) if Y[:, e].min() == Y[:, e].max() else
                      LogisticRegression(max_iter=2000).fit(X, Y[:, e]) for e in range(len(ev))], use_dx)

    def att_p(r, name, dx=None):
        ms, use_dx = att[name]
        rr = dict(r, correct_answer=dx) if dx else r
        x = features(rr, k2i, dx2i if use_dx else None)[None]
        return np.array([m if isinstance(m, float) else m.predict_proba(x)[0, 1] for m in ms])

    out = {}
    for setting, cond, bcond in (("PRT", "ALL1PRT", "PR_nonoise"), ("TXT", "ALL1TXT", "NR")):
        if cond not in all1:
            continue
        ids = sorted(w for w in all1[cond] if w in base[bcond])
        cases = {}
        for w in ids:
            r = rows[w]
            ci = r["options"].index(r["correct_answer"])
            q = softmax(base[bcond][w]["logprobs"])
            b_mc1 = base[bcond][w]["mc1"]
            pred_dx = r["options"][int(np.argmax(q))]
            pa = att_p(r, "PUB")
            pp = att_p(r, "PUBPRED", pred_dx)
            awa = all1[cond][w]["awa"]
            spans = list(all1[cond][w]["per_span"])
            order = r["symptoms_mask"] + r["antecedents_mask"]
            top2 = np.argsort(-q)[:2]
            nb = nb_scores(r, r["options"])
            o_hat = int(np.argmax(nb))
            local_mc1 = float(o_hat == ci and sum(nb == nb[o_hat]) == 1)
            cand = []
            for s in spans:
                lp = all1[cond][w]["per_span"][s]
                p = softmax(lp)
                lps = np.array(lp)
                mc1 = float(lps[ci] > max(lps[j] for j in range(4) if j != ci))
                lik = np.array([p_s_dx(s, o) for o in r["options"]])
                qn = q * lik
                qn = qn / qn.sum()
                kl = float(np.sum(qn * np.log(qn / q)))
                disc = abs(math.log(lik[top2[0]]) - math.log(lik[top2[1]]))
                others = [lik[j] for j in range(4) if j != o_hat]
                nbspec = math.log(lik[o_hat]) - math.log(max(others))
                cand.append({"s": s, "mc1": mc1, "pc": float(p[ci]), "conf": float(p.max()), "kl": kl, "disc": disc,
                             "nbspec": nbspec,
                             "mi": mi.get(s, 0.0), "logps": math.log(sum(pres[s].values()) / N + 1e-9),
                             "awa": float(awa[order.index(s)]) if s in order else 0.0,
                             "tier": tier(s, s in r["antecedents_mask"]),
                             "bits_pub": -math.log2(max(pa[ev2i[s]], 1e-9)),
                             "bits_pred": -math.log2(max(pp[ev2i[s]], 1e-9))})
            cases[w] = {"half": half[w], "base_mc1": b_mc1, "local_mc1": local_mc1, "base_pc": float(q[ci]), "base_conf": float(q.max()),
                        "base_ent": float(-(q * np.log(q)).sum()), "n": len(spans), "cand": cand}

        def feats(c, x):
            return [x["kl"], x["disc"], x["mi"], x["logps"], x["awa"], x["bits_pub"], x["bits_pred"], c["base_conf"],
                    c["base_ent"], c["n"]]

        A = [w for w in ids if cases[w]["half"] == "A"]
        B = [w for w in ids if cases[w]["half"] == "B"]
        XA = [feats(cases[w], x) for w in A for x in cases[w]["cand"]]
        yA = [x["pc"] - cases[w]["base_pc"] for w in A for x in cases[w]["cand"]]
        gbr = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                        random_state=0).fit(np.array(XA), np.array(yA))
        yP = np.array(yA)
        np.random.default_rng(0).shuffle(yP)  # negative control: same features, targets permuted within half A
        gbr_perm = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                             random_state=0).fit(np.array(XA), yP)
        fnames = ["kl", "disc", "mi", "logps", "awa", "bits_pub", "bits_pred", "base_conf", "base_ent", "n"]
        print(f"\n[{setting}] LEARN feature importances (fit on A, {len(XA)} rows): " +
              ", ".join(f"{n}={v:.2f}" for n, v in sorted(zip(fnames, gbr.feature_importances_), key=lambda t: -t[1])))
        rng = random.Random(0)
        sel = {
            "MI": lambda c: max(c["cand"], key=lambda x: x["mi"]),
            "SHIFT": lambda c: max(c["cand"], key=lambda x: x["kl"]),
            "DISC": lambda c: max(c["cand"], key=lambda x: x["disc"]),
            "CONF": lambda c: max(c["cand"], key=lambda x: x["conf"]),
            "NBSPEC": lambda c: max(c["cand"], key=lambda x: x["nbspec"]),
            "LEARN": lambda c: c["cand"][int(np.argmax(gbr.predict(np.array([feats(c, x) for x in c["cand"]]))))],
            "LEARN_perm": lambda c: c["cand"][int(np.argmax(gbr_perm.predict(np.array([feats(c, x) for x in c["cand"]]))))],
            "ORACLE": lambda c: max(c["cand"], key=lambda x: (x["pc"], x["mc1"])),
            "LOWLEAK": lambda c: min(c["cand"], key=lambda x: x["bits_pub"]),
        }
        # tier-restricted variants: never disclose a HIGH span (if every span is HIGH, disclose nothing = base)
        nohigh = lambda c: [x for x in c["cand"] if x["tier"] != "HIGH"]  # noqa: E731
        base_x = lambda c: {"mc1": c["base_mc1"], "pc": c["base_pc"], "bits_pub": 0.0, "bits_pred": 0.0, "tier": "NONE"}  # noqa: E731,E501
        for k in ("SHIFT", "LEARN", "ORACLE"):
            f0 = sel[k]
            sel[k + "_noHIGH"] = (lambda f0: lambda c: f0(dict(c, cand=nohigh(c))) if nohigh(c) else base_x(c))(f0)
        res = {}
        for hname, hids in (("A", A), ("B", B)):
            if not hids:
                continue
            rows_out = {}

            def ev_rand(c):
                n = len(c["cand"])
                return (sum(x["mc1"] for x in c["cand"]) / n, sum(x["pc"] for x in c["cand"]) / n,
                        sum(x["bits_pub"] for x in c["cand"]) / n, sum(x["bits_pred"] for x in c["cand"]) / n)

            per = {"BASE": [(cases[w]["base_mc1"], cases[w]["base_pc"], 0.0, 0.0) for w in hids],
                   "LOCAL_NB": [(cases[w]["local_mc1"], cases[w]["local_mc1"], 0.0, 0.0) for w in hids],
                   "RAND": [ev_rand(cases[w]) for w in hids]}
            for k, f in sel.items():
                per[k] = []
                for w in hids:
                    x = f(cases[w])
                    per[k].append((x["mc1"], x["pc"], x["bits_pub"], x["bits_pred"], x["tier"]))
            for k, v in per.items():
                d = [a[0] - b[0] for a, b in zip(v, per["RAND"])]
                lo, hi = boot(d)
                tiers = collections.Counter(a[4] for a in v if len(a) > 4)
                rows_out[k] = {"mc1": 100 * np.mean([a[0] for a in v]), "pc": 100 * np.mean([a[1] for a in v]),
                               "high_frac": tiers["HIGH"] / len(v) if tiers else float("nan"),
                               "bits_pub": float(np.mean([a[2] for a in v])), "bits_pred": float(np.mean([a[3] for a in v])),
                               "d_rand_mc1": [100 * float(np.mean(d)), lo, hi]}
            o, rnd = rows_out["ORACLE"]["mc1"], rows_out["RAND"]["mc1"]
            for k in rows_out:
                rows_out[k]["frac_oracle_gain"] = (rows_out[k]["mc1"] - rnd) / (o - rnd) if o != rnd else float("nan")
            # gate: disclose (with selector k) only for the q% least confident base cases
            gate = {}
            rank = sorted(hids, key=lambda w: cases[w]["base_conf"])
            for k in ("RAND", "SHIFT", "DISC", "LEARN", "CONF", "ORACLE"):
                gate[k] = []
                idx = {w: i for i, w in enumerate(hids)}
                for qq in (0, 10, 20, 30, 50, 100):
                    m = round(qq / 100 * len(hids))
                    chosen = set(rank[:m])
                    acc = np.mean([per[k][idx[w]][0] if w in chosen else cases[w]["base_mc1"] for w in hids])
                    bits = np.mean([per[k][idx[w]][2] if w in chosen else 0.0 for w in hids])
                    gate[k].append({"q": qq, "mc1": 100 * float(acc), "bits_pub": float(bits)})
            res[hname] = {"n": len(hids), "sel": rows_out, "gate": gate,
                          "per_case": {k: {w: v[i][0] for i, w in enumerate(hids)} for k, v in per.items()}}
            print(f"\n== {setting} half {hname} (n={len(hids)}; base {bcond})")
            print(f"  {'sel':<14} {'MC1':>6} {'p(c)':>6} {'Δ vs RAND [CI]':>24} {'%oracle':>8} {'bits PUB':>9} "
                  f"{'bits PRED':>9} {'HIGH':>5}")
            for k, s in rows_out.items():
                print(f"  {k:<14} {s['mc1']:6.2f} {s['pc']:6.2f} {s['d_rand_mc1'][0]:+7.2f} [{s['d_rand_mc1'][1]:+5.1f};"
                      f"{s['d_rand_mc1'][2]:+5.1f}] {100 * s['frac_oracle_gain']:7.1f}% {s['bits_pub']:9.2f} "
                      f"{s['bits_pred']:9.2f} {100 * s['high_frac']:5.1f}")
            for k, g in gate.items():
                print(f"  gate {k:<7} " + " ".join(f"q{x['q']}:{x['mc1']:.1f}/{x['bits_pub']:.2f}b" for x in g))
        out[setting] = res
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
