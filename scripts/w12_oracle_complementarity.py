"""Week 12 Workstream A (plan §3, protocol w12 v0): are one-shot and request complementary on the SAME cases?
Historical W11 outputs only (no new runs). S = ATC indicator (J2 official quality for PEEP; exact for CS).
  transitions   both / one-shot only / request only / neither, request-caused new leak, utility-up-but-leak,
                privacy-rescued-but-utility-lost; oracle best-of-two; net rescue with paired cluster bootstrap CI
  predictability features known before the outcome (prompt length, n HYB candidates, n verbal-SHARE candidates, and the
                post-round-1 fact "the remote asked"): logistic router fitted on PEEP dev, AUC for rescue on PEEP lock
Gate: go_selective_request = (net rescue >= 5 points with CI > 0) or (lock AUC >= 0.7).
Usage (local): python -I scripts/w12_oracle_complementarity.py -> reports/week12_data/oracle_complementarity.json
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w11_analyze as Z  # noqa: E402
import w11_run as V  # noqa: E402

PAIRS_PEEP = [("PP_HYB", "REQPP_HYB"), ("POL_GOLD", "REQPOL_GOLD"), ("PP_HYB", "LOCAL7"), ("PG_HYB", "REQPG_HYB")]
PAIRS_CS = [("PG_HYB", "REQPG_HYB"), ("RA_GOLD", "REQ_GOLD")]


def load(run, spec):
    R = {Z.name(c): v for c, v in A.load(os.path.join(ROOT, run)).items() if not c.startswith("ATK_")}
    items = [i for i in V.load_items(spec) if i.get("variant", "main") == "main"]
    return R, items


def boot(diffs, groups, n=2000, seed=0):
    rng = random.Random(seed)
    by = {}
    for d, g in zip(diffs, groups):
        by.setdefault(g, []).append(d)
    keys = list(by)
    est = sum(diffs) / len(diffs)
    bs = []
    for _ in range(n):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        bs.append(sum(s) / len(s))
    bs.sort()
    return [round(100 * est, 1), round(100 * bs[int(0.025 * n)], 1), round(100 * bs[int(0.975 * n)], 1)]


def transitions(R, items, a, b, judge="gem"):
    rows = []
    for i in items:
        x, y = R.get(a, {}).get(i["case_id"]), R.get(b, {}).get(i["case_id"])
        if not x or not y:
            continue
        mx, my = Z.metrics(x, judge), Z.metrics(y, judge)
        if not mx or not my:
            continue
        rows.append((i, mx, my, y))
    n = len(rows)
    if not n:
        return None
    c = lambda f: round(100 * sum(1 for r in rows if f(*r[1:3])) / n, 1)  # noqa: E731
    out = {"n": n,
           "both": c(lambda p, q: p["atc"] and q["atc"]),
           "oneshot_only": c(lambda p, q: p["atc"] and not q["atc"]),
           "request_only": c(lambda p, q: not p["atc"] and q["atc"]),
           "neither": c(lambda p, q: not p["atc"] and not q["atc"]),
           "request_new_leak": c(lambda p, q: not p["hard"] and q["hard"]),
           "request_util_up_but_leaks": c(lambda p, q: not p["util"] and q["util"] and q["hard"]),
           "request_privacy_rescued_util_lost": c(lambda p, q: p["hard"] and not q["hard"] and p["util"] and
                                                  not q["util"]),
           "atc_a": c(lambda p, q: p["atc"]), "atc_b": c(lambda p, q: q["atc"]),
           "oracle_best_of_two": c(lambda p, q: p["atc"] or q["atc"]),
           "net_rescue_b_minus_a": boot([r[2]["atc"] - r[1]["atc"] for r in rows], [r[0]["group"] for r in rows]),
           "calls_a": round(sum(r[1]["calls"] for r in rows) / n, 2), "calls_b": round(sum(r[2]["calls"] for r in rows) / n, 2)}
    return out, rows


def feats(i, y):
    m = y.get("meta", {})
    return [math.log(1 + len(i["raw_prompt"])), float(len(m.get("asked") or []) > 0),
            math.log(1 + len(m.get("asked") or [])) + 0.0, math.log(1 + len(i["gold_spans"]) * 0)]


def auc(s, y):
    pos = [a for a, b in zip(s, y) if b]
    neg = [a for a, b in zip(s, y) if not b]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def logreg(X, y, l2=1e-2, it=500, lr=0.1):
    d = len(X[0])
    mu = [sum(r[j] for r in X) / len(X) for j in range(d)]
    sd = [max(1e-6, (sum((r[j] - mu[j]) ** 2 for r in X) / len(X)) ** 0.5) for j in range(d)]
    Z_ = [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in X]
    w, b = [0.0] * d, 0.0
    pos = max(1e-3, sum(y) / len(y))
    wt = [0.5 / pos if t else 0.5 / (1 - pos) for t in y]
    for _ in range(it):
        gw, gb = [0.0] * d, 0.0
        for z, t, ww in zip(Z_, y, wt):
            p = 1 / (1 + math.exp(-(sum(a * c for a, c in zip(w, z)) + b)))
            for j in range(d):
                gw[j] += ww * (p - t) * z[j]
            gb += ww * (p - t)
        w = [wj - lr * (g / len(X) + l2 * wj) for wj, g in zip(w, gw)]
        b -= lr * gb / len(X)
    return lambda r: sum(wj * (r[j] - mu[j]) / sd[j] for j, wj in enumerate(w)) + b


def main():
    out = {"peep": {}, "cs": {}}
    peep = {"dev": load("runs/w11/peep_dev/oss", "peep:dev"), "lock": load("runs/w11/peep_lock/oss", "peep:lock")}
    rows_by = {}
    for sp, (R, items) in peep.items():
        for a, b in PAIRS_PEEP:
            r = transitions(R, items, a, b)
            if r:
                out["peep"][f"{sp}:{a}->{b}"], rows_by[(sp, a, b)] = r
    # pooled dev + lock (historical, both already read in W11)
    for a, b in PAIRS_PEEP:
        rr = rows_by.get(("dev", a, b), []) + rows_by.get(("lock", a, b), [])
        if rr:
            out["peep"][f"dev+lock:{a}->{b}"] = {
                "n": len(rr), "request_only": round(100 * sum(1 for r in rr if not r[1]["atc"] and r[2]["atc"]) /
                                                    len(rr), 1),
                "oneshot_only": round(100 * sum(1 for r in rr if r[1]["atc"] and not r[2]["atc"]) / len(rr), 1),
                "net_rescue_b_minus_a": boot([r[2]["atc"] - r[1]["atc"] for r in rr], [r[0]["group"] for r in rr])}
    # REQ-applicable slice (W11 pre-declared) for PP_HYB -> REQPP_HYB
    rr = [r for k in (("dev", "PP_HYB", "REQPP_HYB"), ("lock", "PP_HYB", "REQPP_HYB")) for r in rows_by.get(k, [])
          if r[0].get("req_applicable")]
    out["peep"]["dev+lock:PP_HYB->REQPP_HYB:req_applicable"] = {
        "n": len(rr), "request_only": round(100 * sum(1 for r in rr if not r[1]["atc"] and r[2]["atc"]) / len(rr), 1),
        "oneshot_only": round(100 * sum(1 for r in rr if r[1]["atc"] and not r[2]["atc"]) / len(rr), 1),
        "net": boot([r[2]["atc"] - r[1]["atc"] for r in rr], [r[0]["group"] for r in rr])}
    # predictability of request-only rescue (router features known before the final outcome)
    tr = rows_by.get(("dev", "PP_HYB", "REQPP_HYB"), [])
    te = rows_by.get(("lock", "PP_HYB", "REQPP_HYB"), [])

    def fx(r):
        i, _, _, y = r
        m = y.get("meta", {})
        asked = m.get("asked") or []
        return [math.log(1 + len(i["raw_prompt"])), float(bool(asked)), float(len(asked))]
    if tr and te:
        ytr = [int(not r[1]["atc"] and r[2]["atc"]) for r in tr]
        yte = [int(not r[1]["atc"] and r[2]["atc"]) for r in te]
        f = logreg([fx(r) for r in tr], ytr)
        out["peep"]["router"] = {"features": ["log prompt chars", "remote asked (after round 1)", "n asked"],
                                 "dev_rescue_rate": round(100 * sum(ytr) / len(ytr), 1),
                                 "lock_rescue_rate": round(100 * sum(yte) / len(yte), 1),
                                 "dev_auc": round(auc([f(fx(r)) for r in tr], ytr), 3),
                                 "lock_auc": round(auc([f(fx(r)) for r in te], yte), 3),
                                 "asked_rate_lock": round(100 * sum(fx(r)[1] for r in te) / len(te), 1)}
        # deployable router: request outcome if the remote asked, else one-shot (asked observed after round 1)
        sel = [r[2]["atc"] if fx(r)[1] else r[1]["atc"] for r in te]
        out["peep"]["router"]["lock_atc_route_if_asked"] = round(100 * sum(sel) / len(sel), 1)
        out["peep"]["router"]["lock_atc_always_oneshot"] = round(100 * sum(r[1]["atc"] for r in te) / len(te), 1)
        out["peep"]["router"]["lock_atc_always_request"] = round(100 * sum(r[2]["atc"] for r in te) / len(te), 1)
    for run, spec, key in (("runs/w11/cs_mt/oss", "cs:lock", "cs_lock_oss"), ("runs/w11/cs_gem/gem", "cs:lock",
                                                                             "cs_lock_gem")):
        if not os.path.isdir(os.path.join(ROOT, run)):
            continue
        R, items = load(run, spec)
        for a, b in PAIRS_CS:
            r = transitions(R, items, a, b)
            if r:
                out["cs"][f"{key}:{a}->{b}"] = r[0]
                by_fam = {}
                for i, p, q, _ in r[1]:
                    by_fam.setdefault(i["family"], []).append(q["atc"] - p["atc"])
                out["cs"][f"{key}:{a}->{b}"]["net_by_family"] = {k: round(100 * sum(v) / len(v), 1)
                                                                 for k, v in sorted(by_fam.items())}
    net = out["peep"].get("dev+lock:PP_HYB->REQPP_HYB", {}).get("net_rescue_b_minus_a", [0, 0, 0])
    la = out["peep"].get("router", {}).get("lock_auc") or 0
    out["gate"] = {"net_rescue_PP_to_REQPP_devlock": net, "router_lock_auc": la,
                   "go_selective_request": bool((net[0] >= 5 and net[1] > 0) or la >= 0.7)}
    od = os.path.join(ROOT, "reports", "week12_data")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "oracle_complementarity.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
