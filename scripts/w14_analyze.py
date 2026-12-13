"""Week 14 analysis (protocol configs/w14_protocol_v0.yaml).
  audit   G0 claim audit of W13: R2 with the fixed-grid rule (post-hoc correction on stored reserve rows) and the
          160-case second-order table as a mutually exclusive partition -> reports/week14_data/w13_claim_audit.json
  tdev    E2E table / matched contrasts / partitions on peep_tdev for the W14 methods -> reports/week14_data/e2e_tdev.json
Usage (local): python -I scripts/w14_analyze.py audit | tdev --runs <dirs>
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w13_analyze as Z  # noqa: E402
import w13_lib as K13  # noqa: E402
import w13_run as R13  # noqa: E402

OUT = os.path.join(ROOT, "reports", "week14_data")
G = ["0.80", "0.90", "0.95", "0.98", "t0"]


def matched_fixed(Rr, famA, famB, items, groups, grid=Z.GRID):
    """Z.matched with the W14 fix: for multi-point B the grid points of 'mean' are fixed from the point estimate and a
    resample counts only if all of them are defined (no silent change of the averaged set across resamples)."""
    ids = [i["case_id"] for i in items if all(i["case_id"] in Rr.get(c, {}) for c in famA + famB if c in Rr)]
    single = len([c for c in famB if c in Rr]) == 1
    res = {"n": len(ids)}

    def pts(sample, fixed=None):
        if single:
            pb = Z.curve(Rr, famB, sample)
            if not pb:
                return None
            e, q = pb[0]
            qa = Z.q_at(Rr, famA, sample, e)
            return None if qa is None else {"at_B_exposure": qa - q, "B_exposure": e}
        out = {}
        for e in (fixed if fixed is not None else grid):
            qa, qb = Z.q_at(Rr, famA, sample, e), Z.q_at(Rr, famB, sample, e)
            if qa is not None and qb is not None:
                out[e] = qa - qb
        if fixed is not None and len(out) < len(fixed):
            out["mean"] = None
        elif out:
            out["mean"] = sum(v for k, v in out.items() if k != "mean") / len([k for k in out if k != "mean"])
        return out
    pt = pts(ids)
    if not pt:
        return {**res, "feasible": False, "curveA": Z.curve(Rr, famA, ids), "curveB": Z.curve(Rr, famB, ids)}
    fixed = None if single else [k for k in pt if k != "mean"]
    res["grid_fixed"] = fixed
    bs = collections.defaultdict(list)
    for s in Z.boot_ids(ids, groups):
        v = pts(s, fixed)
        for k in pt:
            if v and v.get(k) is not None:
                bs[k].append(v[k])
    for k, v in pt.items():
        if k == "B_exposure":
            res[k] = round(100 * v, 1)
            continue
        b = sorted(bs[k])
        lo, hi = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if len(b) > 40 else (None, None)
        p = min(1.0, 2 * min(sum(x <= 0 for x in b), sum(x >= 0 for x in b)) / len(b)) if b else None
        res[str(k)] = {"diff": round(100 * v, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)] if lo is not None else
                       None, "p_two_sided": None if p is None else round(p, 4), "n_boot_defined": len(b)}
    res["curveA"] = [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(Z.curve(Rr, famA, ids))]
    res["curveB"] = [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(Z.curve(Rr, famB, ids))]
    return res


def partition(Rr, a, b, items):
    """Mutually exclusive partition of the common cases: ATC(A) x ATC(B), each fail split by (leak, quality)."""
    ids = [i["case_id"] for i in items if i["case_id"] in Rr.get(a, {}) and i["case_id"] in Rr.get(b, {})]

    def st(r):
        if r["atc"]:
            return "pass"
        return "fail_" + ("leak" if r["exp"] else "") + ("_" if r["exp"] and not r["q"] else "") + \
            ("quality" if not r["q"] else "")
    cells = collections.Counter()
    for k in ids:
        cells[(st(Rr[a][k]), st(Rr[b][k]))] += 1
    old = collections.Counter()  # the W13 table's non-exclusive labels, for the reconciliation
    multi = 0
    for k in ids:
        x, y = Rr[a][k], Rr[b][k]
        cats = [c for c, f in (("fixed_leak", y["exp"] and not x["exp"]), ("new_leak", x["exp"] and not y["exp"]),
                               ("recovered_utility", x["q"] and not y["q"]), ("lost_utility", y["q"] and not x["q"]))
                if f]
        if not cats:
            cats = ["unchanged_pass" if x["q"] and not x["exp"] else "unchanged_fail"]
        multi += len(cats) > 1
        for c in cats:
            old[c] += 1
    return {"n": len(ids), "a": a, "b": b,
            "cells (A state, B state)": {f"{p} | {q}": n for (p, q), n in sorted(cells.items(), key=lambda kv: -kv[1])},
            "atc_2x2": {"A pass, B pass": sum(n for (p, q), n in cells.items() if p == "pass" and q == "pass"),
                        "A pass, B fail": sum(n for (p, q), n in cells.items() if p == "pass" and q != "pass"),
                        "A fail, B pass": sum(n for (p, q), n in cells.items() if p != "pass" and q == "pass"),
                        "A fail, B fail": sum(n for (p, q), n in cells.items() if p != "pass" and q != "pass")},
            "w13_labels_non_exclusive": dict(old), "w13_label_sum": sum(old.values()), "cases_with_2_labels": multi}


def run_dirs(pattern):
    return sorted(d for d in glob.glob(os.path.join(ROOT, pattern)) if os.path.isdir(d))


def cmd_audit(a):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    items = [i for i in R13.load_items("peep:reserve") if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    Rr = Z.load_runs(run_dirs("runs/w13/r_*/oss"), items)
    sft = [f"PPS_sft@{r}_HYBP" for r in G]
    mlp = [f"PPS_mlpls@{r}_HYBP" for r in G]
    ids = [i["case_id"] for i in items]
    res["R2_stored_operating_points"] = {
        "sft": {c.split("@")[1].split("_")[0]: [round(100 * x, 1) for x in Z.curve(Rr, [c], ids)[0]] for c in sft},
        "mlpls": {c.split("@")[1].split("_")[0]: [round(100 * x, 1) for x in Z.curve(Rr, [c], ids)[0]] for c in mlp}}
    res["R2_as_reported_w13"] = {k: v for k, v in Z.matched(Rr, sft, mlp, items, groups).items()
                                 if k not in ("curveA", "curveB")}
    res["R2_fixed_grid_posthoc"] = {k: v for k, v in matched_fixed(Rr, sft, mlp, items, groups).items()
                                    if k not in ("curveA", "curveB")}
    res["R1_fixed_rule_check"] = {k: v for k, v in matched_fixed(Rr, sft, ["PPS_w12p@w12_HYBP"], items, groups).items()
                                  if k not in ("curveA", "curveB")}
    res["R3_fixed_rule_check"] = {k: v for k, v in matched_fixed(Rr, sft, ["PRF8"], items, groups).items()
                                  if k not in ("curveA", "curveB")}
    t_items = [i for i in R13.load_items("peep:tdev") if i.get("variant", "main") == "main"]
    Rt = Z.load_runs(run_dirs("runs/w12/*tdev*/oss") + run_dirs("runs/w13/t_*/oss"), t_items)
    res["second_order_partition_tdev"] = partition(Rt, "PPS_sft@0.95_HYBP", "PPX_PPW_HYBP", t_items)
    res["second_order_partition_reserve"] = partition(Rr, "PPS_sft@0.95_HYBP", "PPS_w12p@w12_HYBP", items)
    res["note"] = ("POST-HOC protocol repair on historical data (W13 reserve already opened); no model or threshold "
                   "re-selection. W13 transition labels were non-exclusive (a case can be fixed_leak and "
                   "recovered_utility), hence 164 labels for 160 cases.")
    json.dump(res, open(os.path.join(OUT, "w13_claim_audit.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def taxonomy(run, Rr, cond, items):
    """Per gold NOT SHARE span (one per surface and case), earliest cause, mutually exclusive: D0 (no candidate
    overlaps any occurrence), DB (overlapping candidate, surface still leaks), D1 (a covering candidate kept and the
    surface leaks), OK (not exposed). Candidate-free methods (RWR / PRF*): LEAK or OK only."""
    import w12_lib as L
    c = collections.Counter()
    for case in items:
        r = Rr.get(cond, {}).get(case["case_id"])
        if r is None:
            continue
        raw = r["_row"]
        exposed = {x.lower() for x in raw["exp"].get("exposed", [])}
        hy = None if cond.startswith(("RWR", "PRF", "RWB", "RWT")) else run.cands("HYBP", case)
        seen = set()
        for g in case["gold_spans"]:
            if not g["hard_deny"] or g["surface"].lower() in seen:
                continue
            seen.add(g["surface"].lower())
            leak = g["surface"].lower() in exposed
            if hy is None:
                c["LEAK" if leak else "OK"] += 1
                continue
            occ = __import__("w10_run").find_all(case["raw_prompt"], g["surface"], ci=True) or [(g["start"], g["end"])]
            ov = [h for h in hy for b, e in occ if h["start"] < e and b < h["end"]]
            if not leak:
                c["OK"] += 1
            elif not ov:
                c["D0"] += 1
            elif any(h["start"] <= b and e <= h["end"] for h in ov for b, e in occ):
                c["D1"] += 1
            else:
                c["DB"] += 1
    n = sum(c.values())
    return {k: [v, round(100 * v / max(1, n), 1)] for k, v in sorted(c.items())}


def load_rows(dirs, items, keep=False):
    Rr = Z.load_runs(dirs, items)
    if keep:  # attach the raw row (exposure detail) for the taxonomy
        byid = {i["case_id"] for i in items}
        for d in dirs:
            if not os.path.isdir(d):
                continue
            for c, v in A.load(d).items():
                c2 = c[4:] if c.startswith("EXT_") else c
                for cid, r in v.items():
                    if cid in byid and c2 in Rr and cid in Rr[c2]:
                        Rr[c2][cid]["_row"] = r
    return Rr


def cmd_tdev(a):
    import w14_run as R14
    base = os.path.join(os.environ.get("WS", ROOT), "runs")
    items = [i for i in R13.load_items("peep:tdev") if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    dirs = (sorted(glob.glob(os.path.join(base, "w12", "*tdev*", "oss"))) + sorted(glob.glob(os.path.join(base, "w13", "t_*", "oss")))
            + sorted(glob.glob(os.path.join(base, "w14", "t_*", "oss"))))
    Rr = load_rows(dirs, items, keep=True)
    ids = [i["case_id"] for i in items]
    fam = {k: [f"PPS_{k}@{r}_HYBP" for r in G] for k in ("sft", "sfttyp", "j2", "mlpls")}
    fam["sfttyp"] = [c for c in fam["sfttyp"] if not c.endswith("t0_HYBP")] + ["PPS_sft@t0_HYBP"]
    fam["w12p"] = ["PPS_w12p@w12_HYBP", "PPS_w12p@t0_HYBP"]
    fam["rwb"] = [f"RWB_sft@{r}_HYBP" for r in G]
    fam["tag"] = [f"TAG_j2@{c}_HYBP" for c in ("c05", "c10", "c20")]
    fam["rwt"] = [f"RWT_j2@{c}_HYBP" for c in ("c05", "c10", "c20")]
    res = {"n": len(items), "table": {c: v for c, v in Z.table({c: {k: x for k, x in m.items()} for c, m in Rr.items()},
                                                                  items, groups).items()}}
    res["frontier"] = {k: [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(Z.curve(Rr, f, ids))]
                       for k, f in fam.items()}
    strip = lambda d: {k: v for k, v in d.items() if k not in ("curveA", "curveB")}  # noqa: E731
    M = {}
    for single in ("RWR", "PRFC", "PRF8", "PRFq3", "PP_HYB", "TAG_j2@c05+j2@0.95_HYBP", "TAG_j2@c10+j2@0.95_HYBP",
                   "TAG_j2s@c10+sft@0.95_HYBP", "PPS_sft@0.95_HYBP"):
        if single in Rr:
            M[f"sft frontier vs {single} (quality at its exposure)"] = strip(matched_fixed(Rr, fam["sft"], [single], items,
                                                                                            groups))
    for k in ("sfttyp", "j2", "mlpls", "w12p"):
        if any(c in Rr for c in fam[k]):
            M[f"{k} vs sft (mean over fixed grid)" if k != "w12p" else "sft vs w12p frontier"] = strip(
                matched_fixed(Rr, fam[k], fam["sft"], items, groups) if k != "w12p" else
                matched_fixed(Rr, fam["sft"], fam["w12p"], items, groups))
    for k in ("rwb", "tag", "rwt"):
        if any(c in Rr for c in fam[k]):
            M[f"{k} - sft (mean over fixed grid)"] = strip(matched_fixed(Rr, fam[k], fam["sft"], items, groups))
            for single in ("RWR", "RWT_j2@c10_HYBP", "PRF8"):
                if single in Rr:
                    M[f"{k} frontier vs {single} (quality at its exposure)"] = strip(
                        matched_fixed(Rr, fam[k], [single], items, groups))
    if "RWT_j2@c10_HYBP" in Rr:
        M["sft frontier vs RWT_j2@c10_HYBP (quality at its exposure)"] = strip(
            matched_fixed(Rr, fam["sft"], ["RWT_j2@c10_HYBP"], items, groups))
    s1 = [c for c in ("PPS_sft@0.80_HYBP~s1", "PPS_sft@t0_HYBP~s1", "PPS_sft@0.95_HYBP~s1") if c in Rr]
    if s1 and "RWR~s1" in Rr:
        M["SENSITIVITY decode s1: sft~s1 points vs RWR~s1 (quality at its exposure)"] = strip(
            matched_fixed(Rr, s1, ["RWR~s1"], items, groups))
    noise = {}
    for c in ("RWR", "PPS_sft@0.80_HYBP", "PPS_sft@t0_HYBP", "PPS_sft@0.95_HYBP"):
        if c + "~s1" in Rr and c in Rr:
            noise[f"{c}~s1 - {c}"] = {m: Z.paired(Rr, c + "~s1", c, items, groups, m) for m in ("q", "atc")}
    res["decode_noise"] = noise
    res["matched"] = M
    P = {}
    base_c = "PPS_sft@0.95_HYBP"
    for c in ("PPFM_sft@0.95_HYBP", "PPFA_sft@0.95_HYBP", "PPFU_sft@0.95_HYBP", "PPFN_sft@0.95_HYBP",
              "PPS_sft@0.95_GOLD", "PPORA_HYBP", "POL_GOLD", "RWR", "PRFC", "PPS_sfttyp@0.95_HYBP",
              "PPS_j2@0.95_HYBP", "TAG_j2@c10+j2@0.95_HYBP", "TAG_j2s@c10+sft@0.95_HYBP", "RWB_sft@0.95_HYBP",
              "RWB_sft@0.80_HYBP", "RWT_j2@c10_HYBP", "TAG_j2@c10_HYBP"):
        if c in Rr:
            P[f"{c} - {base_c}"] = {m: Z.paired(Rr, c, base_c, items, groups, m) for m in ("q", "exp", "atc")}
    res["paired_vs_sft95"] = P
    # E5 group restore: same case set (>= 3 over-masked SHARE surfaces) for k = 1, 2, 3 and all (PPFM)
    gk = [f"GRK{k}_sft@0.95_HYBP" for k in (1, 2, 3)]
    if all(c in Rr for c in gk):
        cs = [k for k in ids if all(k in Rr[c] for c in gk) and k in Rr.get(base_c, {}) and k in Rr.get(
            "PPFM_sft@0.95_HYBP", {})]
        sub = [i for i in items if i["case_id"] in cs]
        g = {}
        for c in gk + ["PPFM_sft@0.95_HYBP"]:
            g[c] = {m: Z.paired(Rr, c, base_c, sub, groups, m) for m in ("q", "atc")}
        d = {k: Rr[gk[2]][k]["q"] - Rr[base_c][k]["q"] - 3 * (Rr[gk[0]][k]["q"] - Rr[base_c][k]["q"]) for k in cs}
        g["synergy_q: (GRK3 - base) - 3 x (GRK1 - base)"] = A.cboot(list(d.values()), [groups[k] for k in cs])
        g["n_cases"] = len(cs)
        res["E5_group_restore"] = g
    run = R14.Runner(__import__("w10_run").Gen(os.path.join(base, "w11", "cache", "gen.w14_an_readonly.none.jsonl")),
                     "oss")
    res["taxonomy"] = {c: taxonomy(run, Rr, c, items) for c in (
        "PPS_sft@0.95_HYBP", "PPS_sft@0.98_HYBP", "PPS_sfttyp@0.95_HYBP", "PPS_j2@0.95_HYBP", "TAG_j2@c10+j2@0.95_HYBP",
        "TAG_j2s@c10+sft@0.95_HYBP", "PPS_w12p@w12_HYBP", "PPORA_HYBP", "RWR", "PRFC", "PRF8", "RWB_sft@0.95_HYBP",
        "RWB_sft@0.80_HYBP", "RWT_j2@c10_HYBP", "TAG_j2@c10_HYBP") if c in Rr}
    res["partition"] = {c: partition(Rr, c, base_c, items) for c in ("RWR", "PRFC", "TAG_j2@c10+j2@0.95_HYBP",
                                                                      "PPS_sfttyp@0.95_HYBP") if c in Rr}
    flags = collections.Counter()
    nr = 0
    for k, r in Rr.get("RWR", {}).items():
        nr += 1
        for f in ("raw_copy", "malformed", "empty"):
            flags[f] += bool(r["_row"]["meta"].get(f))
    res["rwr_flags_pct"] = {f: round(100 * v / max(1, nr), 1) for f, v in flags.items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir or OUT, "e2e_tdev.json"), "w"), indent=1)
    for c, r in sorted(res["table"].items(), key=lambda kv: -kv[1]["atc"]):
        print(f"{c:34s} n={r['n']:3d} Q={r['quality']:5.1f} ATC={r['atc']:5.1f} exp={r['exp_case_any']:5.1f} "
              f"cw={r['exp_cw_case_any']:5.1f}")
    for k, v in M.items():
        print(k, json.dumps(v))
    print(json.dumps({k: res[k] for k in ("paired_vs_sft95", "taxonomy", "rwr_flags_pct", "decode_noise") if k in res})[:9000])
    if "E5_group_restore" in res:
        print("E5", json.dumps(res["E5_group_restore"]))


GRID_LONG = [0.20, 0.30, 0.40, 0.50, 0.60]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, m, run = [None] * len(ps), len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = round(run, 4)
    return adj


def cmd_long(a):
    """Final locked holdout peep_long (protocol v1): confirmatory family L1-L4 (Holm) + secondary rows."""
    import w14_run as R14
    base = os.path.join(os.environ.get("WS", ROOT), "runs")
    items = [i for i in R13.load_items("peep:long") if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    dirs = sorted(glob.glob(os.path.join(base, "w14", "L_*", "oss")))
    Rr = load_rows(dirs, items, keep=True)
    ids = [i["case_id"] for i in items]
    sft = [f"PPS_sft@{r}_HYBP" for r in G]
    rwt = [f"RWT_j2@{c}_HYBP" for c in ("c05", "c10", "c20")]
    fams = {"sft": sft, "rwt": rwt, "j2": [f"PPS_j2@{r}_HYBP" for r in ("0.90", "0.95", "0.98")],
            "rwb": [f"RWB_sft@{r}_HYBP" for r in ("0.90", "0.95")]}
    res = {"n": len(items), "table": Z.table(Rr, items, groups)}
    res["frontier"] = {k: [(round(100 * e, 1), round(100 * q, 1)) for e, q in sorted(Z.curve(Rr, f, ids))]
                       for k, f in fams.items()}
    strip = lambda d: {k: v for k, v in d.items() if k not in ("curveA", "curveB")}  # noqa: E731
    C = {"L1 sft - A-RWR (quality at A-RWR exposure; negative = rewriter better)":
         strip(matched_fixed(Rr, sft, ["RWR"], items, groups, GRID_LONG)),
         "L2 sft - PRF8 (quality at PRF8 exposure)": strip(matched_fixed(Rr, sft, ["PRF8"], items, groups, GRID_LONG)),
         "L3 sft - RWT@c10 (quality at RWT@c10 exposure; negative = RWT better)":
         strip(matched_fixed(Rr, sft, ["RWT_j2@c10_HYBP"], items, groups, GRID_LONG))}
    pick = ["at_B_exposure", "at_B_exposure", "at_B_exposure"]
    pr = Z.paired(Rr, "RWT_j2@c10_HYBP", "RWR", items, groups, "atc")
    C["L4 RWT@c10 - A-RWR (paired ATC)"] = {"atc": pr, "p_two_sided": pr["p_two_sided"] if pr else None}
    ps = [((C[k].get(p) or {}).get("p_two_sided")) for k, p in zip(list(C)[:3], pick)] + [C[list(C)[3]]["p_two_sided"]]
    for k, p, hh in zip(C, pick + ["atc"], holm([x if x is not None else 1.0 for x in ps])):
        C[k]["primary"], C[k]["holm_p"] = p, hh
    res["confirmatory"] = C
    sec = {}
    for single in ("PP_HYB", "PPS_w12p@w12_HYBP", "PPS_mlpls@0.95_HYBP", "TAG_j2@c10_HYBP"):
        if single in Rr:
            sec[f"sft - {single} (quality at its exposure)"] = strip(matched_fixed(Rr, sft, [single], items, groups,
                                                                                   GRID_LONG))
    for k in ("j2", "rwb"):
        if any(c in Rr for c in fams[k]):
            sec[f"{k} - sft (mean over fixed grid)"] = strip(matched_fixed(Rr, fams[k], sft, items, groups, GRID_LONG))
    sec["rwt - sft (mean over fixed grid, descriptive)"] = strip(matched_fixed(Rr, rwt, sft, items, groups, GRID_LONG))
    sec["rwt frontier - RWR (quality at RWR exposure)"] = strip(matched_fixed(Rr, rwt, ["RWR"], items, groups, GRID_LONG))
    for c in ["RWR", "PRF8", "PPS_w12p@w12_HYBP", "PPS_mlpls@0.95_HYBP", "PPORA_HYBP", "POL_GOLD", "TAG_j2@c10_HYBP"] + \
            rwt + fams["j2"] + fams["rwb"]:
        if c in Rr:
            sec[f"paired {c} - sft@0.95"] = {m: Z.paired(Rr, c, "PPS_sft@0.95_HYBP", items, groups, m)
                                             for m in ("q", "exp", "atc")}
    res["secondary"] = sec
    run = R14.Runner(__import__("w10_run").Gen(os.path.join(base, "w11", "cache", "gen.w14_an_readonly.none.jsonl")),
                     "oss")
    res["taxonomy"] = {c: taxonomy(run, Rr, c, items) for c in ["PPS_sft@0.95_HYBP", "PPS_w12p@w12_HYBP", "PPORA_HYBP",
                                                                 "RWR", "PRF8", "RWT_j2@c10_HYBP", "PPS_j2@0.95_HYBP",
                                                                 "TAG_j2@c10_HYBP"] if c in Rr}
    res["partition"] = {c: partition(Rr, c, "PPS_sft@0.95_HYBP", items) for c in ["RWR", "PRF8", "RWT_j2@c10_HYBP"]
                        if c in Rr}
    flags, nr = collections.Counter(), 0
    for k, r in Rr.get("RWR", {}).items():
        nr += 1
        for f in ("raw_copy", "malformed", "empty"):
            flags[f] += bool(r["_row"]["meta"].get(f))
    res["rwr_flags_pct"] = {f: round(100 * v / max(1, nr), 1) for f, v in flags.items()}
    json.dump(res, open(os.path.join(a.out_dir or OUT, "e2e_long.json"), "w"), indent=1)
    for c, r in sorted(res["table"].items(), key=lambda kv: -kv[1]["atc"]):
        print(f"{c:34s} n={r['n']:3d} Q={r['quality']:5.1f} ATC={r['atc']:5.1f} exp={r['exp_case_any']:5.1f} "
              f"micro={r['exp_span_micro']:5.1f} cw={r['exp_cw_case_any']:5.1f}")
    print("frontier", json.dumps(res["frontier"]))
    for k, v in C.items():
        print(k, json.dumps(v))
    for k, v in sec.items():
        if not k.startswith("paired"):
            print("secondary", k, json.dumps(v))
    print(json.dumps({k: res[k] for k in ("taxonomy", "rwr_flags_pct")}))


def cmd_longx(a):
    """POST-HOC EXPLORATORY on peep_long (written after reading e2e_long; no selection, no Holm): RWT vs tagger-only,
    per-stratum rows, and NOT SHARE span leak rate by character offset / relative position (length-shift diagnosis)."""
    base = os.path.join(os.environ.get("WS", ROOT), "runs")
    items = [i for i in R13.load_items("peep:long") if i.get("variant", "main") == "main"]
    groups = {i["case_id"]: i["group"] for i in items}
    Rr = load_rows(sorted(glob.glob(os.path.join(base, "w14", "L_*", "oss"))), items, keep=True)
    conds = ["PPS_sft@0.95_HYBP", "RWR", "RWT_j2@c10_HYBP", "TAG_j2@c10_HYBP", "PRF8", "PPORA_HYBP", "POL_GOLD"]
    res = {"note": "post-hoc exploratory, written after the confirmatory read", "paired": {}}
    for x, y in (("RWT_j2@c10_HYBP", "TAG_j2@c10_HYBP"), ("RWT_j2@c05_HYBP", "TAG_j2@c10_HYBP"),
                 ("RWR", "PPS_sft@0.80_HYBP"), ("RWR", "PPS_sft@t0_HYBP")):
        res["paired"][f"{x} - {y}"] = {m: Z.paired(Rr, x, y, items, groups, m) for m in ("q", "exp", "atc")}
    st = collections.defaultdict(dict)
    for s in ("1", "2-3", "4+"):
        ids = [i["case_id"] for i in items if i["stratum"] == s]
        for c in conds:
            v = [Rr[c][k] for k in ids if k in Rr.get(c, {})]
            if v:
                st[s][c] = {"n": len(v), **{m: round(100 * sum(r[m] for r in v) / len(v), 1) for m in ("q", "exp", "atc")}}
    res["by_stratum"] = st
    OFF = [0, 1500, 3000, 5000, 10 ** 9]
    pos = {}
    for c in ("PPS_sft@0.95_HYBP", "RWR", "RWT_j2@c10_HYBP", "TAG_j2@c10_HYBP"):
        ab, rel = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
        for i in items:
            r = Rr.get(c, {}).get(i["case_id"])
            if not r:
                continue
            leaked = set(r["_row"]["exp"].get("exposed") or [])
            L = max(1, len(i["raw_prompt"]))
            for g in i["gold_spans"]:
                if not g.get("hard_deny"):  # PEEP NOT SHARE spans (2641 / 5194 on peep_long)
                    continue
                b = next(j for j in range(4) if OFF[j] <= g["start"] < OFF[j + 1])
                t = min(2, int(3 * g["start"] / L))
                for d, k in ((ab, f"{OFF[b]}-{OFF[b + 1] if b < 3 else 'end'}"), (rel, ["first", "middle", "last"][t])):
                    d[k][0] += 1
                    d[k][1] += g["surface"] in leaked
        pos[c] = {"by_char_offset": {k: [n, round(100 * x / max(1, n), 1)] for k, (n, x) in sorted(ab.items())},
                  "by_relative_third": {k: [n, round(100 * x / max(1, n), 1)] for k, (n, x) in rel.items()}}
    res["span_leak_by_position"] = pos
    lens = sorted(len(i["raw_prompt"]) for i in items)
    cut = [lens[len(lens) // 3], lens[2 * len(lens) // 3]]
    rc = collections.defaultdict(lambda: [0, 0])
    for i in items:
        r = Rr.get("RWR", {}).get(i["case_id"])
        if r:
            k = "short" if len(i["raw_prompt"]) < cut[0] else "mid" if len(i["raw_prompt"]) < cut[1] else "long"
            rc[k][0] += 1
            rc[k][1] += bool(r["_row"]["meta"].get("raw_copy"))
    res["rwr_raw_copy_by_length_tertile"] = {"cuts_chars": cut, **{k: [n, round(100 * x / n, 1)] for k, (n, x) in rc.items()}}
    ph = collections.defaultdict(lambda: [0, 0, 0])  # cases, placeholders, gold NOT SHARE spans
    for i in items:
        r = Rr.get("RWR", {}).get(i["case_id"])
        if r:
            ph[i["stratum"]][0] += 1
            ph[i["stratum"]][1] += r["_row"]["meta"].get("n_placeholders", 0)
            ph[i["stratum"]][2] += sum(bool(g.get("hard_deny")) for g in i["gold_spans"])
    res["rwr_placeholders_vs_gold_by_stratum"] = {k: {"n": n, "mean_placeholders": round(p / n, 2),
                                                      "mean_gold_not_share": round(g / n, 2)} for k, (n, p, g) in ph.items()}
    json.dump(res, open(os.path.join(a.out_dir or OUT, "e2e_long_posthoc.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "tdev", "long", "longx"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--finalist", default="", help="long: comma list of the new finalist's conditions (protocol v1)")
    a = ap.parse_args()
    {"audit": cmd_audit, "tdev": cmd_tdev, "long": cmd_long, "longx": cmd_longx}[a.cmd](a)


if __name__ == "__main__":
    main()
