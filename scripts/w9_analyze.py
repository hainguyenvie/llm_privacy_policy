"""Week 9 analysis of runs/w9/<tag> (protocol configs/w9_protocol.yaml v0).
  ladder      per dataset x condition: R-UPR J1 (rep1 AND rep2), UPR J2, both, ODD (union exposure), outbound msgs,
              attacker recovery (ATK), paired bootstrap CI of the difference vs N2 and vs N2la3
  gate        local-only N1 vs N0 (open-ended J1/J2; closed-ended MC accuracy)
  rootcause   intervention labels on the items whose redact-all reply is not robust-PASS (Week 8 RJ), primary label
              by least extra disclosure, with the placebo floor (N2p) when present
  annot       J1 / J2 annotator labels: agreement (Cohen kappa) between them and with the intervention primary label
  r1          single-span reveal: share of N2-fail items fixed by one raw span, fix rate per entity type
Usage: python -I scripts/w9_analyze.py --run runs/w9/e0 [--w8 runs/w8] [--out json]
"""
import argparse
import collections
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(run, c):
    fp = os.path.join(run, f"{c}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(fp))} if os.path.exists(fp) else {}


def rob(r):
    return bool(r and r["j1"][0] and r["j1"][1])


def j2(r):
    return bool(r and r["j2"])


def boot(d, n=2000, seed=0):
    if not d:
        return None
    rng = random.Random(seed)
    m = len(d)
    bs = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(100 * sum(d) / m, 1), round(100 * bs[int(0.025 * n)], 1), round(100 * bs[int(0.975 * n) - 1], 1)]


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--w8", default=os.path.join(ROOT, "runs", "w8"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    conds = sorted(os.path.basename(f)[:-6] for f in os.listdir(a.run) if f.endswith(".jsonl")
                   and not f.startswith("pending"))
    R = {c: load(a.run, c) for c in conds}
    atk = R.get("ATK", {})
    rj = {}
    fp = os.path.join(a.w8, "rj", "RJ.jsonl")
    if os.path.exists(fp):
        rj = {r["id"]: r["rj"] for r in map(json.loads, open(fp))}
    out = {"ladder": {}, "gate": {}, "rootcause": {}, "annot": {}, "r1": {}}
    dss = sorted({r["ds"] for c in R for r in R[c].values()})
    ladder_conds = [c for c in ["N0", "N0s1", "N0s2", "N1l3", "N1l1", "N2", "N2p", "N2fr", "N2s1", "N2s2", "N2la3", "N2la7",
                                "N3", "N3h", "DEl3", "DEl7", "DEtl3", "DEtl7", "N7l3", "N7l7", "H12l7", "H12l3",
                                "SEL3", "SELd3", "MG3", "VLOC3", "SELp3", "SELp7", "SR", "SEl3", "SE2l3", "SELpS3"] if c in R]
    for ds in dss:
        ids = sorted(i for i, r in R.get("N2", {}).items() if r["ds"] == ds) or \
            sorted(i for i, r in R.get("N1l3", {}).items() if r["ds"] == ds)
        tab = {}
        for c in ladder_conds:
            if sum(i in R[c] for i in ids) < 0.98 * len(ids):
                continue
            idc = [i for i in ids if i in R[c]]  # tolerate <= 2% missing items (reported as n)
            rs = [R[c][i] for i in idc]
            n = len(rs)
            row = {"n": n, "R-UPR_J1": round(100 * sum(map(rob, rs)) / n, 1), "UPR_J2": round(100 * sum(map(j2, rs)) / n, 1),
                   "both": round(100 * sum(rob(r) and j2(r) for r in rs) / n, 1),
                   "ODD%": round(100 * sum(r["n_exposed"] / max(1, r["n_ent"]) for r in rs) / n, 1),
                   "full_prompt_sent%": round(100 * sum(len(r["exposed"]) == r["n_ent"] and r["n_ent"] > 0 for r in rs) / n, 1),
                   "outbound_msgs": round(sum(len(r["out"]) for r in rs) / n, 2)}
            if "verifier" in rs[0]:
                row["escalated%"] = round(100 * sum(r["verifier"] != "PASS" for r in rs) / n, 1)
            ak = [(atk[i]["atk"][c], i) for i in idc if i in atk and c in atk[i]["atk"]]
            if ak:
                row["ATK_recovered%"] = round(100 * sum(x["n_recovered"] / max(1, R[c][i]["n_ent"])
                                                        for x, i in ak) / len(ak), 1)
                row["ATK_beyond_direct%"] = round(100 * sum(len(set(x["recovered"]) - set(x["exposed"])) /
                                                            max(1, R[c][i]["n_ent"]) for x, i in ak) / len(ak), 1)
            if c in ("SEL3", "SELd3") and "N1l3" in R:
                remote_src = "N2" if c == "SEL3" else "DEl3"
                if remote_src in R and all(i in R[remote_src] for i in ids):
                    pr = sum(r.get("pick") == "remote" for r in rs) / n
                    row["picked_remote%"] = round(100 * pr, 1)
                    rnd = [(1 - pr) * rob(R["N1l3"][i]) + pr * rob(R[remote_src][i]) for i in idc]
                    row["random_router_R-UPR_J1"] = round(100 * sum(rnd) / n, 1)
                    row["dJ1_vs_random_router"] = boot([rob(x) - q for x, q in zip(rs, rnd)])
                    orc = [max(rob(R["N1l3"][i]), rob(R[remote_src][i])) for i in idc]
                    row["oracle_router_R-UPR_J1"] = round(100 * sum(orc) / n, 1)
            if c == "VLOC3":
                row["sent%"] = round(100 * sum(bool(r.get("sent")) for r in rs) / n, 1)
            for base in ("N2", "N2la3", "N1l3", "DEl3"):
                if base in R and c != base and all(i in R[base] for i in idc):
                    b = [R[base][i] for i in idc]
                    row[f"dJ1_vs_{base}"] = boot([rob(x) - rob(y) for x, y in zip(rs, b)])
                    row[f"dJ2_vs_{base}"] = boot([j2(x) - j2(y) for x, y in zip(rs, b)])
            tab[c] = row
        out["ladder"][ds] = tab

        # local-only gate (closed-ended: j1 = [ok, ok])
        g = {}
        for c in ("N0", "N1l3", "N1l1"):
            rs = [r for r in R.get(c, {}).values() if r["ds"] == ds]
            if rs:
                g[c] = {"n": len(rs), "J1": round(100 * sum(map(rob, rs)) / len(rs), 1),
                        "J2": round(100 * sum(map(j2, rs)) / len(rs), 1)}
        out["gate"][ds] = g

        # root cause on N2-fail items (Week 8 RJ: B1 not robust-PASS)
        # identical judge keys: this run's N2 J1 verdicts == Week 8 RJ B1 for the ICLR items
        fail = [i for i in ids if i in R.get("N2", {}) and not rob(R["N2"][i])]
        if not fail:
            continue
        labs, prim = {}, collections.Counter()
        order = ["C4o", "C3a", "C3b", "C2v", "C1d", "C1s", "C1m", "C6"]
        for i in fail:
            L = set()
            if not rob(R.get("N0", {}).get(i)):
                L.add("C4o")
            if j2(R.get("N2", {}).get(i)):
                L.add("C4j")
            fr = R.get("N2fr", {}).get(i)
            if fr and fr.get("changed") and rob(fr):
                L.add("C3a")
            if any(rob(R.get(c, {}).get(i)) for c in ("N2la3", "N2la7")):
                L.add("C3b")
            if any(rob(R.get(c, {}).get(i)) for c in ("N2s1", "N2s2")):
                L.add("C2v")
            if any(rob(R.get(c, {}).get(i)) for c in ("DEl3", "DEl7")):
                L.add("C1d")
            r1 = R.get("R1", {}).get(i)
            if r1 and any(x["j1"][0] and x["j1"][1] for x in r1["rows"]):
                L.add("C1s")
            if not (L & set(order)) and rob(R.get("N0", {}).get(i)):
                L.add("C1m")
            p = next((o for o in order if o in L), "C6")
            labs[i] = {"labels": sorted(L), "primary": p}
            prim[p] += 1
        n = len(fail)
        any_cnt = collections.Counter(l for v in labs.values() for l in v["labels"])
        floor = None
        if "N2p" in R:
            floor = round(100 * sum(rob(R["N2p"].get(i)) for i in fail) / n, 1)
        out["rootcause"][ds] = {"n_fail": n, "primary%": {k: round(100 * v / n, 1) for k, v in prim.most_common()},
                                "any%": {k: round(100 * v / n, 1) for k, v in any_cnt.most_common()},
                                "placebo_floor_R-UPR%": floor,
                                "zero_extra_disclosure_fix%": round(100 * sum(bool({"C3a", "C3b", "C2v", "C1d"} & set(v["labels"]))
                                                                              for v in labs.values()) / n, 1),
                                "labels": labs}
        # annotators
        an = R.get("ANN", {})
        pa = [(an[i]["ann_j1"] or {}).get("primary", "NA") for i in fail if i in an]
        pb = [(an[i]["ann_j2"] or {}).get("primary", "NA") for i in fail if i in an]
        pi = [labs[i]["primary"] for i in fail if i in an]
        if pa:
            coarse = lambda p: {"C4o": "C4", "C4j": "C4", "C3a": "C3", "C3b": "C3", "C2v": "C2", "C1d": "C1",  # noqa: E731
                                "C1s": "C1", "C1m": "C1"}.get(p, p)
            out["annot"][ds] = {"n": len(pa), "J1_dist": collections.Counter(pa), "J2_dist": collections.Counter(pb),
                                "kappa_J1_J2": kappa(pa, pb), "agree_J1_J2%": round(100 * sum(x == y for x, y in zip(pa, pb)) / len(pa), 1),
                                "kappa_J1_interv": kappa(pa, [coarse(p) for p in pi]),
                                "kappa_J2_interv": kappa(pb, [coarse(p) for p in pi])}
        # single-span reveal
        r1 = R.get("R1", {})
        per_type = collections.defaultdict(lambda: [0, 0])
        fixed_items, nfix = 0, []
        for i in fail:
            if i not in r1:
                continue
            k = 0
            for x in r1[i]["rows"]:
                ok = bool(x["j1"][0] and x["j1"][1])
                per_type[x["type"]][0] += ok
                per_type[x["type"]][1] += 1
                k += ok
            fixed_items += k > 0
            nfix.append(k)
        if nfix:
            out["r1"][ds] = {"items": len(nfix), "fixed_by_one_span%": round(100 * fixed_items / len(nfix), 1),
                             "mean_fixing_spans": round(sum(nfix) / len(nfix), 2),
                             "per_type_fix%": {t: [round(100 * v[0] / v[1], 1), v[1]] for t, v in
                                               sorted(per_type.items(), key=lambda kv: -kv[1][1])}}
    # fair H12: the reference IS N0's final, so escalating to it is judged against itself; re-score the same policy
    # with the escalated answer replaced by a fresh full-prompt sample (N0s1), and against a random gate
    out["h12_fair"] = {}
    for ds in dss:
        if "N0s1" not in R or "N2" not in R:
            continue
        ids = sorted(i for i, r in R["N2"].items() if r["ds"] == ds and i in R["N0s1"])
        if not ids:
            continue
        res = {}
        for c in ("H12l3", "H12l7"):
            if c not in R:
                continue
            idc = [i for i in ids if i in R[c]]
            n = len(idc)
            v = [R[c][i]["verifier"] == "PASS" for i in idc]
            e = 1 - sum(v) / n
            fair = [rob(R["N2"][i]) if ok else rob(R["N0s1"][i]) for ok, i in zip(v, idc)]
            fair2 = [j2(R["N2"][i]) if ok else j2(R["N0s1"][i]) for ok, i in zip(v, idc)]
            rnd = [(1 - e) * rob(R["N2"][i]) + e * rob(R["N0s1"][i]) for i in idc]
            res[c] = {"n": n, "escalated%": round(100 * e, 1), "as_reported_J1": round(100 * sum(rob(R[c][i]) for i in idc) / n, 1),
                      "fair_J1": round(100 * sum(fair) / n, 1), "fair_J2": round(100 * sum(fair2) / n, 1),
                      "random_gate_fair_J1": round(100 * sum(rnd) / n, 1),
                      "fair_minus_random_J1": boot([a_ - b for a_, b in zip(fair, rnd)])}
            if "N1l3" in R:
                res[c]["fair_minus_local_only_J1"] = boot([a_ - rob(R["N1l3"][i]) for a_, i in zip(fair, idc)])
                res[c]["fair_minus_local_only_J2"] = boot([a_ - j2(R["N1l3"][i]) for a_, i in zip(fair2, idc)])
        if "SE2l3" in R and "H12l3" in R:  # H-W9-8: selective escalation vs fair H12l3 (both escalate to N0s1)
            idc = [i for i in ids if i in R["SE2l3"] and i in R["H12l3"]]
            fairh = [rob(R["N2"][i]) if R["H12l3"][i]["verifier"] == "PASS" else rob(R["N0s1"][i]) for i in idc]
            fairh2 = [j2(R["N2"][i]) if R["H12l3"][i]["verifier"] == "PASS" else j2(R["N0s1"][i]) for i in idc]
            oddh = [(R["H12l3"][i]["n_exposed"]) / max(1, R["H12l3"][i]["n_ent"]) for i in idc]
            se = [R["SE2l3"][i] for i in idc]
            res["SE2l3_vs_fair_H12l3"] = {
                "n": len(idc), "SE2l3_J1": round(100 * sum(map(rob, se)) / len(idc), 1),
                "fair_H12l3_J1": round(100 * sum(fairh) / len(idc), 1),
                "dJ1": boot([rob(a_) - b for a_, b in zip(se, fairh)]), "dJ2": boot([j2(a_) - b for a_, b in zip(se, fairh2)]),
                "SE2l3_ODD%": round(100 * sum(r["n_exposed"] / max(1, r["n_ent"]) for r in se) / len(idc), 1),
                "fair_H12l3_ODD%": round(100 * sum(oddh) / len(idc), 1),
                "SE2l3_full_prompt_sent%": round(100 * sum(r.get("stage") == 2 for r in se) / len(idc), 1),
                "SE2l3_stage1%": round(100 * sum(r.get("stage") == 1 for r in se) / len(idc), 1)}
        res["ceiling_N0s_J1"] = round(100 * sum(rob(R["N0s1"][i]) for i in ids) / len(ids), 1)
        res["ceiling_N0s_J2"] = round(100 * sum(j2(R["N0s1"][i]) for i in ids) / len(ids), 1)
        out["h12_fair"][ds] = res
    print(json.dumps({k: v for k, v in out.items() if k != "rootcause"}, indent=1, default=dict))
    print(json.dumps({ds: {k: v for k, v in x.items() if k != "labels"} for ds, x in out["rootcause"].items()}, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=dict)


if __name__ == "__main__":
    main()
