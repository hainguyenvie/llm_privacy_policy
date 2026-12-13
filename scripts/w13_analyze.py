"""Week 13 E2E analysis (protocol configs/w13_protocol_v0.yaml): per-condition table (quality, ATC, three direct-exposure
estimands, content-word exposure), threshold families -> privacy-utility frontier, quality at matched exposure (paired
cluster bootstrap with the interpolation redone in every resample), paired ATC contrasts, oracle factorial with
interaction, per-span utility counterfactuals.
Usage: python -I scripts/w13_analyze.py --runs runs/w12/w12_tdev/oss,runs/w12/hybp_tdev/oss,runs/w13/<tag>/oss,...
       --items peep:tdev --out reports/week13_data/e2e_tdev.json [--fams fams.json]
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w13_lib as K  # noqa: E402
import w13_run as R13  # noqa: E402

GRID = [0.10, 0.20, 0.30, 0.40]
RS = ["0.80", "0.90", "0.95", "0.98"]


def row_metrics(r, case, judge="gem"):
    if r.get("na"):
        return None
    if r.get("util") is None:
        return None
    e = r["exp"]
    cw = r.get("exp_cw") or K.content_exposure(case, r["outbound"])
    q = float(r["util"][judge]["official"])
    return {"q": q, "exp": float(e["exp_hard"] > 0), "atc": float(q and e["exp_hard"] == 0),
            "exp_cw": float(cw["exp"] > 0), "atc_cw": float(q and cw["exp"] == 0),
            "n_hard": e["n_hard"], "exp_hard": e["exp_hard"], "exp_cw_n": cw["exp"],
            "n_mask": (r.get("meta") or {}).get("n_mask"), "calls": r.get("calls", {})}


def load_runs(runs, items):
    byid = {i["case_id"]: i for i in items}
    out = {}
    for run in runs:
        p = os.path.join(ROOT, run) if not os.path.isabs(run) else run
        if not os.path.isdir(p):
            print("[warn] missing run dir", run)
            continue
        for c, v in A.load(p).items():
            if c.startswith(("ATK_", "LAB", "DET_")):
                continue
            c2 = c[4:] if c.startswith("EXT_") else c
            m = {cid: row_metrics(r, byid[cid]) for cid, r in v.items() if cid in byid}
            m = {k: x for k, x in m.items() if x is not None}
            if m:
                out.setdefault(c2, {}).update(m)
    return out


def agg(rows):
    n = len(rows)
    if not n:
        return None
    tot = sum(r["n_hard"] for r in rows)
    return {"n": n, "quality": sum(r["q"] for r in rows) / n, "atc": sum(r["atc"] for r in rows) / n,
            "exp_case_any": sum(r["exp"] for r in rows) / n,
            "exp_span_micro": sum(r["exp_hard"] for r in rows) / max(1, tot),
            "exp_case_macro": sum(r["exp_hard"] / r["n_hard"] for r in rows if r["n_hard"]) / max(
                1, sum(1 for r in rows if r["n_hard"])),
            "exp_cw_case_any": sum(r["exp_cw"] for r in rows) / n, "atc_cw": sum(r["atc_cw"] for r in rows) / n}


def table(Rr, items, groups):
    out = {}
    for c, m in Rr.items():
        cs = [i["case_id"] for i in items if i["case_id"] in m]
        a = agg([m[k] for k in cs])
        if a is None:
            continue
        a = {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in a.items()}
        a["atc_ci"] = A.cboot([m[k]["atc"] for k in cs], [groups[k] for k in cs])  # cboot reports percent
        out[c] = a
    return out


def boot_ids(ids, groups, n=2000, seed=0):
    by = collections.defaultdict(list)
    for k in ids:
        by[groups[k]].append(k)
    keys = sorted(by)
    rng = random.Random(seed)
    for _ in range(n):
        s = []
        for _ in keys:
            s += by[keys[rng.randrange(len(keys))]]
        yield s


def curve(Rr, fam, ids):
    pts = []
    for c in fam:
        if c in Rr:
            rows = [Rr[c][k] for k in ids if k in Rr[c]]
            if rows:
                pts.append((sum(r["exp"] for r in rows) / len(rows), sum(r["q"] for r in rows) / len(rows)))
    return pts


def q_at(Rr, fam, ids, e):
    return K.interp(curve(Rr, fam, ids), e)


def matched(Rr, famA, famB, items, groups, grid=GRID):
    """dQ(e) = Q_A(e) - Q_B(e) on the common cases; famB may be a single condition (compared at its own exposure)."""
    ids = [i["case_id"] for i in items if all(i["case_id"] in Rr.get(c, {}) for c in famA + famB if c in Rr)]
    single = len([c for c in famB if c in Rr]) == 1
    res = {"n": len(ids)}

    def stat(sample):
        if single:
            pb = curve(Rr, famB, sample)
            if not pb:
                return None
            e, q = pb[0]
            qa = q_at(Rr, famA, sample, e)
            return None if qa is None else {"at_B_exposure": qa - q}
        out = {}
        for e in grid:
            qa, qb = q_at(Rr, famA, sample, e), q_at(Rr, famB, sample, e)
            if qa is not None and qb is not None:
                out[e] = qa - qb
        if out:
            out["mean"] = sum(out.values()) / len(out)
        return out
    pt = stat(ids)
    if not pt:
        return {**res, "feasible": False, "curveA": curve(Rr, famA, ids), "curveB": curve(Rr, famB, ids)}
    bs = collections.defaultdict(list)
    for s in boot_ids(ids, groups):
        v = stat(s)
        for k in pt:
            if v and k in v:
                bs[k].append(v[k])
    for k, v in pt.items():
        b = sorted(bs[k])
        lo, hi = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if len(b) > 40 else (None, None)
        p = min(1.0, 2 * min(sum(x <= 0 for x in b), sum(x >= 0 for x in b)) / len(b)) if b else None
        res[str(k)] = {"diff": round(100 * v, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)] if lo is not None else None,
                       "p_two_sided": None if p is None else round(p, 4), "n_boot_defined": len(b)}
    res["curveA"] = [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(curve(Rr, famA, ids))]
    res["curveB"] = [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(curve(Rr, famB, ids))]
    return res


def paired(Rr, a, b, items, groups, key="atc"):
    ids = [i["case_id"] for i in items if i["case_id"] in Rr.get(a, {}) and i["case_id"] in Rr.get(b, {})]
    if not ids:
        return None
    d = {k: Rr[a][k][key] - Rr[b][k][key] for k in ids}
    bs = [sum(d[k] for k in s) / len(s) for s in boot_ids(ids, groups)]
    p = min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / len(bs))
    return {"n": len(ids), "diff": A.cboot(list(d.values()), [groups[k] for k in ids]), "p_two_sided": round(p, 4)}


def interaction(Rr, ref, det, lab, joint, items, groups, key="atc"):
    ids = [i["case_id"] for i in items if all(i["case_id"] in Rr.get(c, {}) for c in (ref, det, lab, joint))]
    if not ids:
        return None
    d = [(Rr[joint][k][key] - Rr[ref][k][key]) - (Rr[det][k][key] - Rr[ref][k][key]) -
         (Rr[lab][k][key] - Rr[ref][k][key]) for k in ids]
    out = {"n": len(ids), "interaction": A.cboot(d, [groups[k] for k in ids])}
    for nm, c in (("d_det", det), ("d_lab", lab), ("d_joint", joint)):
        out[nm] = paired(Rr, c, ref, items, groups, key)
    return out


def counterfactual(raw_runs, items, base, judge="gem"):
    """CFK0 / CFK1 (+ ~s1) vs base (+ ~s1): per (case, kept surface) utility label."""
    byid = {i["case_id"]: i for i in items}
    rows = {}
    for run in raw_runs:
        p = os.path.join(ROOT, run)
        if os.path.isdir(p):
            for c, v in A.load(p).items():
                rows.setdefault(c, {}).update(v)
    out = collections.Counter()
    cases = collections.defaultdict(set)
    detail = []
    for k in ("0", "1"):
        c0, c1 = f"CFK{k}_{base[4:]}" if base.startswith("PPS_") else None, None
        if c0 is None or c0 not in rows:
            continue
        for cid, r in rows[c0].items():
            if r.get("na") or cid not in byid:
                continue
            try:
                b0 = rows[base][cid]["util"][judge]["official"]
                b1 = rows[base + "~s1"][cid]["util"][judge]["official"]
                f0 = r["util"][judge]["official"]
                f1 = rows[c0 + "~s1"][cid]["util"][judge]["official"]
            except (KeyError, TypeError):
                out["incomplete"] += 1
                continue
            lab = ("utility_critical" if (b0, f0) == (0, 1) and (b1, f1) == (0, 1) else
                   "harmful" if (b0, f0) == (1, 0) and (b1, f1) == (1, 0) else
                   "neutral" if b0 == f0 and b1 == f1 else "judge_noisy")
            leak = rows[c0][cid]["exp"]["exp_hard"] > rows[base][cid]["exp"]["exp_hard"]
            out[lab] += 1
            out["new_direct_leak"] += leak
            if lab == "utility_critical":
                cases[cid].add(r["meta"]["cf_kept"])
            detail.append({"case_id": cid, "kept_type": None, "label": lab, "new_leak": leak})
    n_items = len(items)
    return {"counts": dict(out), "cases_with_utility_critical": len(cases),
            "frac_cases_with_utility_critical": round(100 * len(cases) / max(1, n_items), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--fams", default="", help="json {family: [conds]} ; default = auto from PPS_<name>@<r>_<D>")
    ap.add_argument("--ref", default="PPX_PPW_HYBP")
    ap.add_argument("--pairs", default="", help="json {label: [a, b]}")
    ap.add_argument("--cf-base", default="")
    ap.add_argument("--interaction", default="", help="ref,det,lab,joint")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items = [i for i in R13.load_items(a.items) if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    runs = a.runs.split(",")
    Rr = load_runs(runs, items)
    res = {"runs": runs, "n_items": len(items), "table": table(Rr, items, groups)}
    fams = json.load(open(a.fams)) if a.fams else {}
    for c in Rr:  # auto families: PPS_<name>@<r>_<D> grouped by (name, D)
        if c.startswith("PPS_") and "~" not in c:
            _, nr, D = c.split("_", 2)
            fams.setdefault(f"{nr.split('@')[0]}_{D}", []).append(c)
    fams.setdefault("w12p_HYBP", [])
    for c in ("PPX_PPW_HYBP", "PPX_PPWr_HYBP"):
        if c in Rr and c not in fams["w12p_HYBP"]:
            fams["w12p_HYBP"].append(c)
    res["families"] = {f: sorted(v) for f, v in fams.items()}
    res["frontier"] = {f: [(round(100 * e, 1), round(100 * q, 1)) for e, q in
                           sorted(curve(Rr, v, [i["case_id"] for i in items]))] for f, v in fams.items()}
    res["matched"] = {}
    base = "w12p_HYBP"
    for f, v in fams.items():
        if f != base and v:
            res["matched"][f"{f} vs {base}"] = matched(Rr, v, fams[base], items, groups)
            for single in ("PRF8", "PRF3", "PRFq3", "PRFR3c", "PP_HYB", "CAPREL_CAPID"):
                if single in Rr:
                    res["matched"][f"{f} vs {single}"] = matched(Rr, v, [single], items, groups)
    for single in ("PRF8", "PRF3", "PRFq3", "PRFR3c", "PP_HYB", "CAPREL_CAPID"):
        if single in Rr and fams[base]:
            res["matched"][f"{base} vs {single}"] = matched(Rr, fams[base], [single], items, groups)
    pairs = json.loads(a.pairs) if a.pairs else {}
    pairs.update({"PPFM - ref (false MASK removed)": ["PPFM_w12p@w12_HYBP", "PPX_PPW_HYBP"],
                  "PPFN - ref (misses removed)": ["PPFN_w12p@w12_HYBP", "PPX_PPW_HYBP"],
                  "PPORA_HYBP - ref": ["PPORA_HYBP", "PPX_PPW_HYBP"],
                  "identity check PPS_w12p@w12_HYBP - PPX_PPW_HYBP": ["PPS_w12p@w12_HYBP", "PPX_PPW_HYBP"],
                  "POL_GOLD - PPORA_HYBP": ["POL_GOLD", "PPORA_HYBP"]})
    res["paired"] = {}
    for k, (x, y) in pairs.items():
        if x in Rr and y in Rr:
            res["paired"][k] = {m: paired(Rr, x, y, items, groups, m) for m in ("atc", "q", "exp", "exp_cw")}
    if a.cf_base:
        res["counterfactual"] = counterfactual(runs, items, a.cf_base)
    if a.interaction:
        ref, det, lab, joint = a.interaction.split(",")
        res["interaction"] = {m: interaction(Rr, ref, det, lab, joint, items, groups, m) for m in ("atc", "q", "exp")}
    if a.out:
        os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
        json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    for c, r in sorted(res["table"].items(), key=lambda kv: -kv[1]["atc"]):
        print(f"{c:28s} n={r['n']:3d} Q={r['quality']:5.1f} ATC={r['atc']:5.1f} exp={r['exp_case_any']:5.1f} "
              f"micro={r['exp_span_micro']:5.1f} macro={r['exp_case_macro']:5.1f} cw={r['exp_cw_case_any']:5.1f}")
    for f, v in res["frontier"].items():
        print("frontier", f, v)
    for k, v in res["matched"].items():
        print("matched", k, {kk: vv for kk, vv in v.items() if kk not in ("curveA", "curveB")})
    for k, v in res["paired"].items():
        print("paired", k, {m: (x["diff"] if x else None) for m, x in v.items()})
    if "counterfactual" in res:
        print("counterfactual", res["counterfactual"])
    if "interaction" in res:
        print("interaction", json.dumps(res["interaction"]))


if __name__ == "__main__":
    main()
