"""Week 8 H13/H14 (exploratory): graded verify-then-escalate and verifier-confidence thresholds.
Levels (most private first): B1 redact-all -> X (HY hybrid or L1 dual-score map) -> B0 original. At each level the
local verifier checks the restored reply; the first level it accepts is used (B0 always accepted). The remote sees
every prompt sent, so the disclosure of an item = that of the LAST level sent (earlier levels add nothing beyond it).
Utility = robust fresh-judge verdict (rep1 AND rep2) of the level used. Also H14: B1->B0 with a confidence threshold
(escalate unless verifier PASS with confidence >= c), c chosen on pilot+discovery (max robust UPR - 0.5 * escalation),
read on confirm.
Usage: python -I scripts/w8_vr2.py --w8 runs/w8 [--out json]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def robust(x):
    return int(bool(x and x["rep1"] and x["rep2"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w8", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    split_of = {i: s for sp in man["splits"].values() for s, ids in sp.items() for i in ids}
    rj = load(os.path.join(a.w8, "rj", "RJ.jsonl"))
    rj_hy = load(os.path.join(a.w8, "pirj", "RJ.jsonl"))
    rj_l1 = load(os.path.join(a.w8, "l12rj", "RJ.jsonl"))
    v1 = load(os.path.join(a.w8, "vr", "VR.jsonl"))
    vhy = load(os.path.join(a.w8, "vr2", "VR_HY.jsonl"))
    vl1 = load(os.path.join(a.w8, "vr2", "VR_L1.jsonl"))
    out = {}
    for ds in ("sharegpt", "wildchat"):
        for grp in ("pilot+discovery", "confirm"):
            ids = [i for i, v in v1.items() if v["ds"] == ds and split_of.get(i) != "smoke"
                   and (split_of.get(i) in ("pilot", "discovery")) == (grp == "pilot+discovery") and i in rj]
            if not ids:
                continue
            res = {"n": len(ids)}
            for name, vx, rx, cx in (("HY", vhy, rj_hy, "HY"), ("L1", vl1, rj_l1, "PM_L1_lock")):
                used = {"B1": 0, name: 0, "B0": 0}
                ut = 0
                for i in ids:
                    b1 = rj[i]["rj"]["B1"]
                    b0 = rj[i]["rj"]["B0"]
                    if v1[i].get("verifier") == "PASS":
                        used["B1"] += 1
                        ut += robust(b1)
                    elif i in vx and i in rx and cx in rx[i]["rj"] and vx[i].get("verifier") == "PASS":
                        used[name] += 1
                        ut += robust(rx[i]["rj"][cx])
                    else:
                        used["B0"] += 1
                        ut += robust(b0)
                res[f"B1->{name}->B0"] = {"UPR_robust": round(100 * ut / len(ids), 1),
                                          "final_level%": {k: round(100 * v / len(ids), 1) for k, v in used.items()}}
            ut2 = sum(robust(rj[i]["rj"]["B1"]) if v1[i].get("verifier") == "PASS" else robust(rj[i]["rj"]["B0"]) for i in ids)
            res["B1->B0 (H12)"] = {"UPR_robust": round(100 * ut2 / len(ids), 1),
                                   "kept_B1%": round(100 * sum(v1[i].get("verifier") == "PASS" for i in ids) / len(ids), 1)}
            curve = []
            for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                keep = [i for i in ids if v1[i].get("verifier") == "PASS" and (v1[i].get("confidence") or 0) >= c]
                u = sum(robust(rj[i]["rj"]["B1"]) if i in keep else robust(rj[i]["rj"]["B0"]) for i in ids)
                curve.append({"c": c, "kept_B1%": round(100 * len(keep) / len(ids), 1), "UPR_robust": round(100 * u / len(ids), 1)})
            res["H14_confidence_curve"] = curve
            out[f"{ds}:{grp}"] = res
    # H14 selection on pilot+discovery: maximise UPR - 0.5 * escalation% (one point of utility worth two of privacy)
    for ds in ("sharegpt", "wildchat"):
        pd, cf = out.get(f"{ds}:pilot+discovery"), out.get(f"{ds}:confirm")
        if pd and cf:
            best = max(pd["H14_confidence_curve"], key=lambda r: r["UPR_robust"] - 0.5 * (100 - r["kept_B1%"]))
            sel = next(r for r in cf["H14_confidence_curve"] if r["c"] == best["c"])
            out[f"{ds}:H14_selected"] = {"c": best["c"], "pd": best, "confirm": sel}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
