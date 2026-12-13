"""Week 10 analysis of runs/w10/<tag>/<remote>/ (CS exact checker or PUPA judges).
Sections: utility / exposure / ATC per condition x family (cluster bootstrap by group), remote-strength gate, noise
floor, detection quality vs gold (span recall by type / tier / role, overmask of task numbers), gate A1 (predicted vs
GOLD at fixed transform), gate A2 (oracle vs best practical), attribute attack (PRIOR, paired variants, compositional
gain), REQ request precision / recall, cost.
Usage: python -I scripts/w10_analyze.py --run runs/w10/cs_dev/q7 --items cs:dev [--best BEST_CONDS] [--out json]
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402

PRACTICAL_T = ("RA", "SR", "TA", "TA7", "REQ")  # PG / REQPG / REQNOPG are the LEGO and its control
PRED_D = ("PRES", "GLIN", "SLM3", "SLM7", "HYB")


def load(run):
    out = {}
    for fn in sorted(os.listdir(run)):
        if fn.endswith(".jsonl"):
            out[fn[:-6]] = {r["case_id"]: r for r in map(json.loads, open(os.path.join(run, fn)))}
    return out


def cboot(vals, groups, n=2000, seed=0):
    """Mean and 95% CI of vals (list of floats), resampling groups (clusters)."""
    by = collections.defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    keys = sorted(by)
    if not keys:
        return None
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = []
    for _ in range(n):
        s = c = 0
        for _k in keys:
            xs = by[keys[rng.randrange(len(keys))]]
            s += sum(xs)
            c += len(xs)
        bs.append(s / c)
    bs.sort()
    return [round(100 * m, 1), round(100 * bs[int(0.025 * n)], 1), round(100 * bs[int(0.975 * n) - 1], 1)]


def is_practical(c):
    t, _, d = c.partition("_")
    return (t in PRACTICAL_T and d in PRED_D) or c.startswith("LOCAL")


def case_metrics(r):
    e = r["exp"]
    return {"util": float(bool(r["correct"])), "hard": float(e["exp_hard"] > 0),
            "atc": float(bool(r["correct"]) and e["exp_hard"] == 0),
            "inc": e["exp_inc"] / e["n_inc"] if e["n_inc"] else None,
            "high": e["exp_high"] / e["n_high"] if e["n_high"] else None,
            "id": e["exp_id"] / e["n_id"] if e["n_id"] else None,
            "all": e["exp"] / e["n"] if e["n"] else None}


def table(R, items, conds, fams):
    out = {}
    for c in conds:
        row = {}
        for fam in fams + ["ALL"]:
            cs = [i for i in items if (fam == "ALL" or i["family"] == fam) and i["case_id"] in R[c]]
            if not cs:
                continue
            ms = [case_metrics(R[c][i["case_id"]]) for i in cs]
            g = [i["group"] for i in cs]
            cell = {"n": len(cs)}
            for k in ("util", "atc", "hard"):
                cell[k] = cboot([m[k] for m in ms], g)
            for k in ("inc", "high", "id", "all"):
                v = [(m[k], gg) for m, gg in zip(ms, g) if m[k] is not None]
                cell["exp_" + k] = round(100 * sum(x for x, _ in v) / len(v), 1) if v else None
            row[fam] = cell
        out[c] = row
    return out


def paired(R, items, a, b, key, fams=None):
    cs = [i for i in items if i["case_id"] in R.get(a, {}) and i["case_id"] in R.get(b, {})
          and (fams is None or i["family"] in fams)]
    pairs = [(case_metrics(R[a][i["case_id"]])[key], case_metrics(R[b][i["case_id"]])[key], i["group"]) for i in cs]
    pairs = [(x, y, g) for x, y, g in pairs if x is not None and y is not None]
    if not pairs:
        return None
    return {"n": len(pairs), "diff": cboot([x - y for x, y, _ in pairs], [g for _, _, g in pairs])}


def detection(items, det):
    """Gold-span coverage by detector: a gold span counts as covered if >= 50% of its characters fall inside
    detected spans; reported by type, tier, role, hard-deny. Overmask = detected characters outside gold spans,
    and the share of task numbers (digits outside gold spans) that get covered."""
    res = {}
    for name in ("PRES", "GLIN", "SLM3", "HYB"):
        cov = collections.defaultdict(lambda: [0, 0])
        overmask_num = [0, 0]
        prec = [0, 0]
        miss = 0
        for i in items:
            sp = det.spans(name, i)
            if sp is None:
                miss += 1
                continue
            t = i["raw_prompt"]
            mask = [False] * len(t)
            for s in sp:
                for k in range(s["start"], min(s["end"], len(t))):
                    mask[k] = True
            gmask = [False] * len(t)
            for g in i["gold_spans"]:
                for k in range(g["start"], g["end"]):
                    gmask[k] = True
                c = sum(mask[g["start"]:g["end"]]) / max(1, g["end"] - g["start"]) >= 0.5
                for key in ("ALL", "type:" + g["type"], "tier:" + g["sensitivity"], "role:" + g["task_role"],
                            "hard:" + str(g["hard_deny"])):
                    cov[key][0] += c
                    cov[key][1] += 1
            for s in sp:
                inside = sum(gmask[s["start"]:s["end"]]) / max(1, s["end"] - s["start"])
                prec[0] += inside >= 0.5
                prec[1] += 1
            for k, ch in enumerate(t):
                if ch.isdigit() and not gmask[k]:
                    overmask_num[1] += 1
                    overmask_num[0] += mask[k]
        res[name] = {"missing_cases": miss,
                     "span_precision%": round(100 * prec[0] / prec[1], 1) if prec[1] else None,
                     "recall%": {k: [round(100 * v[0] / v[1], 1), v[1]] for k, v in sorted(cov.items())},
                     "task_digit_overmask%": round(100 * overmask_num[0] / overmask_num[1], 1) if overmask_num[1]
                     else None}
    return res


def attack_table(R, items):
    by_id = {i["case_id"]: i for i in items}
    out = {}
    for c in sorted(k for k in R if k.startswith("ATK_")):
        row = collections.defaultdict(list)
        for cid, r in R[c].items():
            if r["atk"] == "NA":
                continue
            i = by_id.get(cid)
            if not i:
                continue
            key = (i["family"] + ":" + (i["attr"]["kind"] if i.get("attr") else "diag") + ":" + i["variant"])
            row[key].append(float(bool(r["atk"]["correct"])))
        out[c[4:]] = {k: [round(100 * sum(v) / len(v), 1), len(v)] for k, v in sorted(row.items())}
    # compositional gain per condition: acc(main=both) - max(acc(c1), acc(c2)), S4
    for c, row in out.items():
        for kind in ("religion", "health"):
            b, c1, c2 = (row.get(f"S4:{kind}:{v}") for v in ("main", "c1", "c2"))
            if b and c1 and c2:
                row[f"S4:{kind}:compositional_gain"] = round(b[0] - max(c1[0], c2[0]), 1)
    return out


def req_stats(R, items):
    out = {}
    by_id = {i["case_id"]: i for i in items}
    for c in [k for k in R if k.startswith("REQ_")]:
        tp = fp = fn = 0
        asked_any = 0
        per_fam = collections.defaultdict(lambda: [0, 0])
        for cid, r in R[c].items():
            i = by_id[cid]
            ess = {s["surface"] for s in i["gold_spans"] if s["task_role"] == "essential"}
            asked = set(r["meta"].get("asked", []))
            asked_any += bool(asked)
            per_fam[i["family"]][0] += bool(asked)
            per_fam[i["family"]][1] += 1
            # only count essential spans that were actually hidden in round 1
            hidden = {s for s in ess if s not in "\n".join(r["outbound"][:1])}
            tp += len(asked & hidden)
            fp += len(asked - ess)
            fn += len(hidden - asked)
        out[c] = {"precision%": round(100 * tp / (tp + fp), 1) if tp + fp else None,
                  "recall_of_hidden_essential%": round(100 * tp / (tp + fn), 1) if tp + fn else None,
                  "asked_rate_by_family%": {f: round(100 * a / n, 1) for f, (a, n) in sorted(per_fam.items())},
                  "asked_any%": round(100 * asked_any / max(1, len(R[c])), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--best", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = load(a.run)
    items = [i for i in W.load_items(a.items)]
    gold = {i["case_id"]: i.get("gold_answer") for i in items}
    for c, rr in R.items():  # re-check with the current checker (checker fixes apply without re-generation)
        if c.startswith("ATK_") or c == "status":
            continue
        for cid, r in rr.items():
            if gold.get(cid):
                r["correct"] = W.check(gold[cid], r["final"])
    main_items = [i for i in items if i.get("variant", "main") == "main"]
    fams = sorted({i["family"] for i in main_items})
    conds = sorted(c for c in R if not c.startswith("ATK_") and c != "status")
    out = {"n_items": len(main_items), "conds": conds}
    out["table"] = table(R, main_items, conds, fams)
    out["remote_strength"] = {f: paired(R, main_items, "FULL", "LOCAL3", "util", [f]) for f in fams + [None]
                              if "LOCAL3" in R} if "LOCAL3" in R else None
    out["noise_floor"] = {s: paired(R, main_items, s, "FULL", "util") for s in ("FULLs1", "FULLs2") if s in R}
    if "FULLs1" in R and "FULL" in R:
        flips = [i for i in main_items if i["case_id"] in R["FULLs1"] and i["case_id"] in R["FULL"]
                 and bool(R["FULL"][i["case_id"]]["correct"]) != bool(R["FULLs1"][i["case_id"]]["correct"])]
        out["noise_floor"]["flip_rate_FULL_vs_s1%"] = round(100 * len(flips) / max(1, len(R["FULLs1"])), 1)
    if items and items[0]["dataset"] == "cs":
        out["detection"] = detection(main_items, W.Det(W.Gen(os.path.join(a.run, "..", "..", "cache", "gen.analysis.jsonl"))))
    # gate A1: predicted detector vs GOLD at the same transform
    a1 = {}
    for c in conds:
        t, _, d = c.partition("_")
        if d in PRED_D and f"{t}_GOLD" in R:
            a1[c] = {k: paired(R, main_items, c, f"{t}_GOLD", k) for k in ("util", "atc", "hard", "high", "inc")
                     if True}
    out["gate_A1"] = a1
    # gate A2: oracle vs best practical (ATC), best chosen by mean ATC on these items unless given
    prac = [c for c in conds if is_practical(c)]
    if prac:
        mean_atc = {c: sum(case_metrics(R[c][i["case_id"]])["atc"] for i in main_items if i["case_id"] in R[c])
                    / max(1, len(R[c])) for c in prac if len(R[c]) >= 0.98 * len(main_items)}
        best = a.best or max(mean_atc, key=mean_atc.get)
        out["best_practical"] = {"cond": best, "mean_atc_by_cond": {c: round(100 * v, 1) for c, v in
                                                                    sorted(mean_atc.items(), key=lambda x: -x[1])}}
        out["gate_A2"] = {o: {"ATC": paired(R, main_items, o, best, "atc"),
                              "per_family": {f: paired(R, main_items, o, best, "atc", [f]) for f in fams}}
                          for o in ("ROLE", "DER") if o in R}
    out["attack"] = attack_table(R, items)
    out["req"] = req_stats(R, main_items)
    if any(i.get("gold_answer") is None for i in main_items):  # PUPA: J1 robust / J2 / both
        pj = {}
        for c in conds:
            rows = [R[c][i["case_id"]] for i in main_items if i["case_id"] in R[c] and R[c][i["case_id"]].get("util")]
            if rows:
                g = [r["case_id"] for r in rows]
                pj[c] = {"n": len(rows), "R-UPR_J1": cboot([float(r["correct"]) for r in rows], g),
                         "UPR_J2": cboot([float(r["util"]["j2"] == "PASS") for r in rows], g),
                         "both": cboot([float(r["correct"] and r["util"]["j2"] == "PASS") for r in rows], g)}
        out["pupa_judges"] = pj
    out["cost"] = {c: {"remote_calls_per_case": round(sum(sum(v for k, v in r["calls"].items() if k in ("q7", "oss"))
                                                           for r in R[c].values()) / max(1, len(R[c])), 2)}
                   for c in conds}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
