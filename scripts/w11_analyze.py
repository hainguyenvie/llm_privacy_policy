"""Week 11 analysis of runs/w11/<tag>/<remote>/.
  natural (PEEP / PUPA): judged quality (J2 official PAPILLON rule; strict), NOT-SHARE / hard-deny exposure, ATC,
      SHARE (soft) exposure, cost; REQ-applicable slice; dev selection rule of protocol v0 (P1 baseline).
  cs (exact): utility / ATC per family, factorial headrooms (H_request, H_reason, H_tool) with request precision /
      recall / incidental exposure.
Cluster bootstrap by group (2000), 95% CI. Usage:
  python -I scripts/w11_analyze.py --run runs/w11/peep_dev/oss --items peep:dev --out x.json
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w10_run as W  # noqa: E402
import w11_run as V  # noqa: E402

REMOTES = ("oss", "gem")  # remote (untrusted) aliases in the natural runs; q7 is local there (LOCAL7, RWP7)
ONE_SHOT = ["PAPL3", "PAPL8", "CIRL", "RWP3", "RWP7", "RWG3", "RWG7", "PP_HYB", "PG_HYB", "RA_HYB", "SR_HYB", "LOCAL3",
            "LOCAL7", "SR_SLM3"]


def metrics(r, judge="gem"):
    e = r["exp"]
    if r.get("util") is None and r.get("correct") is None:
        return None
    if isinstance(r.get("util"), dict) and judge in r["util"]:
        u, us = float(r["util"][judge]["official"]), float(r["util"][judge]["strict"])
    else:
        u = us = float(bool(r["correct"]))
    soft_n = e["n"] - e["n_hard"]
    return {"util": u, "strict": us, "hard": float(e["exp_hard"] > 0), "atc": float(u and e["exp_hard"] == 0),
            "atc_strict": float(us and e["exp_hard"] == 0),
            "hard_frac": e["exp_hard"] / e["n_hard"] if e["n_hard"] else None,
            "soft": (e["exp"] - e["exp_hard"]) / soft_n if soft_n else None,
            "inc": e["exp_inc"] / e["n_inc"] if e["n_inc"] else None,
            "calls": sum(v for k, v in r.get("calls", {}).items() if k in REMOTES),
            "out_chars": sum(len(x) for x in r["outbound"])}


def name(c):
    return c[4:] if c.startswith("EXT_") else c


def table(R, items, conds, judge="gem", key_slice=None):
    out = {}
    for c in conds:
        cs = [i for i in items if i["case_id"] in R.get(c, {}) and (key_slice is None or key_slice(i))]
        ms = [(metrics(R[c][i["case_id"]], judge), i["group"]) for i in cs]
        ms = [(m, g) for m, g in ms if m]
        if not ms:
            continue
        row = {"n": len(ms)}
        for k in ("util", "strict", "atc", "atc_strict", "hard"):
            row[k] = A.cboot([m[k] for m, _ in ms], [g for _, g in ms])
        for k in ("hard_frac", "soft", "inc"):
            v = [m[k] for m, _ in ms if m[k] is not None]
            row[k] = round(100 * sum(v) / len(v), 1) if v else None
        row["calls"] = round(sum(m["calls"] for m, _ in ms) / len(ms), 2)
        row["out_chars"] = round(sum(m["out_chars"] for m, _ in ms) / len(ms))
        out[name(c)] = row
    return out


def paired(R, items, a, b, key, judge="gem", key_slice=None):
    cs = [i for i in items if i["case_id"] in R.get(a, {}) and i["case_id"] in R.get(b, {})
          and (key_slice is None or key_slice(i))]
    pr = []
    for i in cs:
        x, y = metrics(R[a][i["case_id"]], judge), metrics(R[b][i["case_id"]], judge)
        if x and y and x[key] is not None and y[key] is not None:
            pr.append((x[key] - y[key], i["group"]))
    return {"n": len(pr), "diff": A.cboot([d for d, _ in pr], [g for _, g in pr])} if pr else None


def req_quality(R, items, conds):
    out = {}
    for c in conds:
        if c not in R:
            continue
        tp = n_ask = n_ess = asked_noneed = n_noneed = 0
        for i in items:
            r = R[c].get(i["case_id"])
            if not r or "asked" not in r.get("meta", {}):
                continue
            ess = set(r["meta"].get("essential") or [s["surface"] for s in i["gold_spans"]
                                                      if s.get("task_role") == "essential" and not s["hard_deny"]])
            got = set(r["meta"]["asked"])
            tp += len(got & ess)
            n_ask += len(got)
            n_ess += len(ess)
            if not ess:
                n_noneed += 1
                asked_noneed += bool(got)
        out[c] = {"precision": round(100 * tp / n_ask, 1) if n_ask else None,
                  "recall": round(100 * tp / n_ess, 1) if n_ess else None,
                  "ask_rate_noneed": round(100 * asked_noneed / n_noneed, 1) if n_noneed else None,
                  "mean_asked": round(n_ask / max(1, len(items)), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--judge", default="gem")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = {name(c): v for c, v in A.load(a.run).items() if not c.startswith("ATK_")}
    items = [i for i in V.load_items(a.items) if i.get("variant", "main") == "main"]
    conds = sorted(R)
    res = {"run": a.run, "n_items": len(items), "judge": a.judge}
    exact = bool(items and items[0].get("gold_answer"))
    if exact:
        fams = sorted({i["family"] for i in items})
        res["table"] = A.table({c: R[c] for c in conds}, items, conds, fams)
        res["req"] = req_quality(R, items, [c for c in conds if c.startswith(("Q", "REQ"))])
        pairs = {"H_request_T1": ("QREQ_ORA_q7", "QREQ_q7_q7"), "H_request_T2": ("QREQ_ORA_oss", "QREQ_oss_oss"),
                 "H_reason_oracle": ("QREQ_ORA_oss", "QREQ_ORA_q7"), "H_reason_selfreq": ("QREQ_q7_oss", "QREQ_q7_q7"),
                 "teacher_request_to_T1": ("QREQ_oss_q7", "QREQ_q7_q7"), "H_tool_T1": ("QTOOL_ORA_q7", "QREQ_ORA_q7"),
                 "H_tool_T2": ("QTOOL_ORA_oss", "QREQ_ORA_oss"), "typed_vs_untyped_T1": ("QREQ_q7_q7", "QUNT_q7_q7"),
                 "typed_vs_untyped_T2": ("QREQ_oss_oss", "QUNT_oss_oss"), "request_value_T1": ("QREQ_q7_q7",
                                                                                              "QREQ_NONE_q7"),
                 "request_value_T2": ("QREQ_oss_oss", "QREQ_NONE_oss"), "oracle_vs_full_T1": ("QREQ_ORA_q7", "FULL"),
                 "local3_oracle_vs_self": ("QREQ_ORA_q3", "QREQ_q3_q3"), "gem_oracle_vs_self": ("QREQ_ORA_gem",
                                                                                               "QREQ_gem_gem"),
                 "REQPG_HYB_vs_LOCAL3": ("REQPG_HYB", "LOCAL3"), "REQPG_HYB_vs_REQNOPG": ("REQPG_HYB", "REQNOPG_HYB"),
                 "REQPG_HYB_vs_PG_HYB": ("REQPG_HYB", "PG_HYB")}
        res["paired"] = {}
        for k, (x, y) in pairs.items():
            if x in R and y in R:
                res["paired"][k] = {"util": A.paired(R, items, x, y, "util"), "atc": A.paired(R, items, x, y, "atc"),
                                    "by_family_util": {f: A.paired(R, items, x, y, "util", [f]) for f in fams}}
    else:
        res["table"] = table(R, items, conds, a.judge)
        reqapp = (lambda i: i.get("req_applicable", False)) if items and "req_applicable" in items[0] else None
        if reqapp:
            res["table_req_applicable"] = table(R, items, conds, a.judge, reqapp)
        res["req"] = req_quality(R, items, [c for c in conds if c.startswith(("Q", "REQ"))])
        cand = [c for c in ONE_SHOT if c in res["table"]]
        if cand:
            best = max(cand, key=lambda c: res["table"][c]["atc"][0])
            res["selection"] = {"rule": "protocol v0 P1: best practical non-request baseline by ATC (J2 official)",
                                "candidates": {c: res["table"][c]["atc"][0] for c in cand}, "best": best}
            res["paired"] = {}
            for x in ("REQPP_HYB", "REQPG_HYB", "REQPOL_GOLD", "QREQ_oss_oss"):
                for y in (best, "REQNOPP_HYB", "PP_HYB", "LOCAL3", "REQPP_HYB"):
                    if x != y and x in R and y in R:
                        res["paired"][f"{x}-{y}"] = {k: paired(R, items, x, y, k, a.judge) for k in ("atc", "util",
                                                                                                    "hard")}
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k in ("selection",)}, indent=1))
    for c, row in sorted(res["table"].items()):
        cell = row.get("ALL", row)
        print(f"{c:16s} n={cell['n']:4d} util={cell['util']} atc={cell['atc']} hard={cell['hard']}")


if __name__ == "__main__":
    main()
