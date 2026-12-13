"""Week 9 L-C: verifier calibration and escalation / abstention policies on the redact-all (N2) final.
Scores per item: p_lp (first-token P(PASS)), p_sc (PASS share of 5 samples), binary H12 verdict; local 3B and 7B.
Label: N2 final is robust-PASS under J1 (rep1 AND rep2); also reported against J2.
  calibration  AUC, Brier, ECE (10 bins) per dataset and split
  escalation   (escalated answer = N0s1, a fresh full-prompt sample, when available: N0's own final is the reference)
               escalate when score < tau; tau chosen on ICLR pilot+discovery to match the binary H12 escalation rate
               (same budget of raw sends), then frozen and applied to ICLR confirm and PUPA; R-UPR of the policy vs
               binary H12 vs the random gate at the same rate (paired bootstrap)
  abstention   hard-deny setting (no raw send): answer only when score >= tau; coverage vs selective risk
Usage: python -I scripts/w9_calib.py --e0 runs/w9/e0 [--pupa runs/w9/pupa] [--out json]
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(run, c):
    fp = os.path.join(run, f"{c}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(fp))} if fp and os.path.exists(fp) else {}


def rob(r):
    return int(bool(r and r["j1"][0] and r["j1"][1]))


def auc(s, y):
    pos = [a for a, b in zip(s, y) if b]
    neg = [a for a, b in zip(s, y) if not b]
    if not pos or not neg:
        return None
    return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)


def ece(s, y, bins=10):
    n = len(s)
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i in range(n) if lo <= s[i] < hi or (b == bins - 1 and s[i] == 1.0)]
        if idx:
            tot += len(idx) / n * abs(sum(s[i] for i in idx) / len(idx) - sum(y[i] for i in idx) / len(idx))
    return round(tot, 3)


def boot(d, n=2000):
    rng = random.Random(0)
    m = len(d)
    bs = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(100 * sum(d) / m, 1), round(100 * bs[50], 1), round(100 * bs[1949], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", required=True)
    ap.add_argument("--pupa", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    split_of = {i: s for sp in man["splits"].values() for s, ids in sp.items() for i in ids}
    groups = {}
    for run in [a.e0] + ([a.pupa] if a.pupa else []):
        n0 = load(run, "N0s1") or load(run, "N0")  # fair escalation target: a fresh full-prompt sample (N0 = reference)
        for lm in ("l3", "l7"):
            vc, h12 = load(run, f"VCl{lm[-1]}"), load(run, f"H12l{lm[-1]}")
            for i, r in vc.items():
                ds = r["ds"]
                sp = "locked" if ds == "pupa" else ("dev" if split_of.get(i) in ("smoke", "pilot", "discovery") else "confirm")
                g = groups.setdefault((lm, ds, sp), [])
                g.append({"id": i, "y": rob(r), "y2": int(bool(r["j2"])), "y0": rob(n0.get(i)),
                          "lp": r["p_lp"], "sc": r["p_sc"], "bin": float((h12.get(i) or {}).get("verifier") == "PASS")})
    out = {"calibration": {}, "escalation": {}, "abstention": {}}
    taus = {}
    for (lm, ds, sp), g in sorted(groups.items()):
        key = f"{lm}:{ds}:{sp}"
        y = [x["y"] for x in g]
        out["calibration"][key] = {"n": len(g), "base_pass%": round(100 * sum(y) / len(g), 1)}
        for s in ("lp", "sc", "bin"):
            sc = [x[s] for x in g]
            out["calibration"][key][s] = {"AUC_J1": auc(sc, y), "AUC_J2": auc(sc, [x["y2"] for x in g]),
                                          "Brier": round(sum((a_ - b) ** 2 for a_, b in zip(sc, y)) / len(g), 3),
                                          "ECE": ece(sc, y)}
        # tau on ICLR dev (both datasets pooled), matched to the binary H12 escalation rate there
        if sp == "dev":
            for s in ("lp", "sc"):
                pool = [x for (l2, d2, s2), gg in groups.items() if l2 == lm and s2 == "dev" and d2 != "pupa" for x in gg]
                e = sum(1 - x["bin"] for x in pool) / len(pool)
                vals = sorted(x[s] for x in pool)
                taus[(lm, s)] = vals[min(len(vals) - 1, int(e * len(vals)))]
    for (lm, ds, sp), g in sorted(groups.items()):
        key = f"{lm}:{ds}:{sp}"
        row = {}
        n = len(g)
        eb = sum(1 - x["bin"] for x in g) / n
        polb = [x["y"] if x["bin"] else x["y0"] for x in g]
        row["H12_binary"] = {"esc%": round(100 * eb, 1), "R-UPR": round(100 * sum(polb) / n, 1)}
        for s in ("lp", "sc"):
            if (lm, s) not in taus:
                continue
            t = taus[(lm, s)]
            esc = [x[s] < t for x in g]
            e = sum(esc) / n
            pol = [x["y0"] if z else x["y"] for x, z in zip(g, esc)]
            rnd = [(1 - e) * x["y"] + e * x["y0"] for x in g]
            # same escalation count as the binary verifier, ranked by the score
            k = round(eb * n)
            order = sorted(range(n), key=lambda i: g[i][s])
            escm = set(order[:k])
            polm = [g[i]["y0"] if i in escm else g[i]["y"] for i in range(n)]
            row[s] = {"tau(dev)": round(t, 3), "esc%": round(100 * e, 1), "R-UPR": round(100 * sum(pol) / n, 1),
                      "random_gate_same_esc": round(100 * sum(rnd) / n, 1),
                      "minus_random": boot([p - q for p, q in zip(pol, rnd)]),
                      "matched_to_binary_esc": {"R-UPR": round(100 * sum(polm) / n, 1),
                                                "minus_binary": boot([p - q for p, q in zip(polm, polb)])}}
        out["escalation"][key] = row
        # abstention: answer the redact-all reply only when score >= tau; selective risk among answered
        ab = {}
        for s in ("lp", "sc", "bin"):
            pts = []
            for cov in (1.0, 0.8, 0.6, 0.4):
                k = max(1, round(cov * n))
                top = sorted(g, key=lambda x: -x[s])[:k]
                pts.append({"coverage%": round(100 * k / n), "selective_risk%": round(100 * (1 - sum(x["y"] for x in top) / k), 1)})
            ab[s] = pts
        out["abstention"][key] = ab
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
