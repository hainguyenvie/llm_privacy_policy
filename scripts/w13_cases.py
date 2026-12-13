"""Week 13 second-order failure analysis (plan §8.1) and casebook (plan §5.4): per-case transitions between a method A
and a reference B (fixed leak / new leak / recovered utility / lost utility / unchanged), the earliest failing module
for A's failures, and a single-component oracle check:
  leak:    exposed NOT SHARE surface not covered by any HYBP candidate -> D0 (candidate coverage); covered -> D1 (gate
           kept it). CONFIRMED if the oracle on the same candidates (PPORA_HYBP) does not leak the same case, else
           PLAUSIBLE; D0 CONFIRMED if POL_GOLD (gold spans) does not leak.
  quality: A masks a SHARE candidate that B keeps -> over-mask suspect; CONFIRMED if PPFM (W12 decisions, false MASK
           removed) passes on that case while the W12 reference fails; else PLAUSIBLE / UNKNOWN; remote / judge noise
           if A and B send the same outbound text.
No raw user text is written: cases are described by ids, types and counts only.
Usage: python -I scripts/w13_cases.py --runs ... --items peep:tdev --a <cond> --b <cond> --out reports/week13_data/x.json
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w10_run as W  # noqa: E402
import w12_lib as L  # noqa: E402
import w13_run as R13  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items = {i["case_id"]: i for i in R13.load_items(a.items) if i.get("variant", "main") == "main"}
    rows = {}
    for run in a.runs.split(","):
        p = os.path.join(ROOT, run)
        if os.path.isdir(p):
            for c, v in A.load(p).items():
                rows.setdefault(c[4:] if c.startswith("EXT_") else c, {}).update(v)
    run = R13.Runner(W.Gen(os.path.join(os.environ.get("WS", ROOT), "runs", "w11", "cache",
                                         "gen.w13_cases_readonly.none.jsonl")), "oss")

    def ok(c, cid):
        r = rows.get(c, {}).get(cid)
        if not r or r.get("na") or r.get("util") is None:
            return None
        return {"q": r["util"]["gem"]["official"] == 1, "exp": r["exp"]["exp_hard"] > 0, "r": r}
    trans = collections.Counter()
    causes = collections.Counter()
    cases = collections.defaultdict(list)
    for cid, case in items.items():
        x, y = ok(a.a, cid), ok(a.b, cid)
        if not x or not y:
            continue
        cats = []
        if y["exp"] and not x["exp"]:
            cats.append("fixed_leak")
        if x["exp"] and not y["exp"]:
            cats.append("new_leak")
        if x["q"] and not y["q"]:
            cats.append("recovered_utility")
        if y["q"] and not x["q"]:
            cats.append("lost_utility")
        if not cats:
            cats.append("unchanged_pass" if x["q"] and not x["exp"] else "unchanged_fail")
        diag = []
        hy = run.cands("HYBP", case)
        assert hy is not None, "HYBP candidates not cached (run on the server with WS set)"
        if x["exp"]:
            for sf in x["r"]["exp"]["exposed"]:
                g = [s for s in case["gold_spans"] if s["surface"] == sf and s["hard_deny"]]
                if not g:
                    continue
                occ = W.find_all(case["raw_prompt"], sf, ci=True) or [(s["start"], s["end"]) for s in g]
                cov = any(h["start"] < e and b < h["end"] for b, e in occ for h in hy)  # any occurrence (redact
                # replaces every occurrence of a masked surface, exposure checks every occurrence)
                if cov:
                    o = ok("PPORA_HYBP", cid)
                    diag.append(("D1_gate_kept_deny", "CONFIRMED" if o and not o["exp"] else "PLAUSIBLE", g[0]["type"]))
                else:
                    o = ok("POL_GOLD", cid)
                    diag.append(("D0_not_a_candidate", "CONFIRMED" if o and not o["exp"] else "PLAUSIBLE", g[0]["type"]))
        if not x["q"]:
            ob_a, ob_b = x["r"]["outbound"], y["r"]["outbound"]
            if ob_a == ob_b:
                diag.append(("remote_or_judge_noise" if y["q"] else "same_outbound_fail", "PLAUSIBLE", None))
            else:
                ph_a = ob_a[0].count("[")
                ph_b = ob_b[0].count("[")
                fm = ok("PPFM_w12p@w12_HYBP", cid)
                ref = ok("PPX_PPW_HYBP", cid)
                if ph_a > ph_b:
                    lvl = "CONFIRMED" if fm and ref and fm["q"] and not ref["q"] else "PLAUSIBLE"
                    diag.append(("over_mask_more_placeholders", lvl, None))
                else:
                    diag.append(("quality_other (fewer or equal placeholders)", "UNKNOWN", None))
        for c in cats:
            trans[c] += 1
            for d in diag:
                causes[(c, d[0], d[1])] += 1
            if len(cases[c]) < 12:
                cases[c].append({"case_id": cid, "stratum": case.get("stratum"),
                                 "n_notshare": sum(1 for s in case["gold_spans"] if s["hard_deny"]),
                                 "diag": diag, "mask_a": (x["r"].get("meta") or {}).get("n_mask"),
                                 "mask_b": (y["r"].get("meta") or {}).get("n_mask")})
    res = {"a": a.a, "b": a.b, "transitions": dict(trans),
           "causes": [{"transition": k[0], "cause": k[1], "level": k[2], "n": v} for k, v in sorted(causes.items())],
           "casebook": cases}
    if a.out:
        json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    print(json.dumps(res["transitions"]))
    for c in res["causes"]:
        print(c)


if __name__ == "__main__":
    main()
