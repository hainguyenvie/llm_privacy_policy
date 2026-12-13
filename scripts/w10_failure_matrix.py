"""Week 10 counterfactual failure matrix (plan A-E2): every failure of a practical pipeline X = <T>_<D> on a CS case is
labelled by WHICH controlled intervention removes it (no annotator text):
  utility failure of X (X wrong):
    L5_remote     FULL is wrong too (the remote fails even with everything)            -> capability, not privacy
    L1_detector   FULL right, <T>_GOLD right (same transform on gold spans)             -> detection error
    L3_necessity  FULL right, <T>_GOLD wrong, ROLE right (keep gold-essential spans)    -> necessity / policy
    L4_transform  FULL right, ROLE wrong (placeholder / transformation loses structure) -> transformation
  privacy failure of X (a hard-deny span reaches the remote):
    L1_miss       the same transform on GOLD exposes no hard-deny span                -> detector false negative
    L2_policy     it does too (the transform keeps a hard-deny type, e.g. SR keeps HEALTH)
  Each utility label also carries noise_sensitive = FULL and FULLs1 disagree on this case (sampling flips).
Usage: python -I scripts/w10_failure_matrix.py --run runs/w10/cs_dev/q7 --items cs:dev --conds RA_SLM3,SR_SLM3,...
       [--csv out.csv] [--out json]
"""
import argparse
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w10_run as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = A.load(a.run)
    items = [i for i in W.load_items(a.items) if i.get("variant", "main") == "main"]
    ok = lambda c, i: c in R and i["case_id"] in R[c] and W.check(i["gold_answer"], R[c][i["case_id"]]["final"])  # noqa: E731
    hard = lambda c, i: R[c][i["case_id"]]["exp"]["exp_hard"] > 0  # noqa: E731
    rows, counts = [], {}
    for c in a.conds.split(","):
        if c not in R:
            continue
        t = c.split("_", 1)[0]
        g = f"{t}_GOLD" if f"{t}_GOLD" in R else ("PG_GOLD" if t in ("REQPG", "REQNOPG") else None)
        cnt = collections.Counter()
        fam = collections.defaultdict(collections.Counter)
        for i in items:
            cid = i["case_id"]
            if cid not in R[c]:
                continue
            u = p = ""
            if not ok(c, i):
                if not ok("FULL", i):
                    u = "L5_remote"
                elif g and ok(g, i):
                    u = "L1_detector"
                elif ok("ROLE", i):
                    u = "L3_necessity"
                else:
                    u = "L4_transform"
            if hard(c, i):
                p = "L1_miss" if (g and cid in R[g] and not hard(g, i)) else "L2_policy"
            noise = "FULLs1" in R and cid in R["FULLs1"] and ok("FULL", i) != ok("FULLs1", i)
            if u:
                cnt[u] += 1
                fam[i["family"]][u] += 1
                cnt["noise_sensitive"] += noise
            if p:
                cnt[p] += 1
                fam[i["family"]][p] += 1
            if u or p:
                rows.append({"case_id": cid, "family": i["family"], "cond": c, "utility_fail": u, "privacy_fail": p,
                             "noise_sensitive": int(noise),
                             "exposed_hard": ";".join(s["surface"] for s in i["gold_spans"] if s["hard_deny"]
                                                      and s["surface"] in R[c][cid]["exp"]["exposed"])})
        counts[c] = {"n": sum(1 for i in items if i["case_id"] in R[c]), "labels": dict(cnt),
                     "by_family": {f: dict(v) for f, v in sorted(fam.items())}}
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(counts, indent=1))
    if a.out:
        json.dump(counts, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
