"""Week 12 E2E analysis (protocol w12 v0 §workstream_B): table (quality / NOT-SHARE exposure / ATC, cluster bootstrap),
the tdev selection rule (PPW vs PPWr; best external baseline), the pre-registered paired comparisons B1-B3 and the
LEGO failure matrix (oracle replacement).
Usage: python -I scripts/w12_analyze.py --run runs/w12/w12_tdev/oss --items peep:tdev [--cand PPX_PPW_HYB
       --ext-best PRF8] --out reports/week12_data/e2e_tdev.json
On tdev the script applies the selection rules; on fresh pass the frozen choices (protocol v1) with --cand / --ext-best.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w11_analyze as Z  # noqa: E402
import w12_run as R  # noqa: E402

Z.REMOTES = ("oss", "gem")
EXT_CANDS = ["PRF3", "PRF8", "PRFR3", "PAPL8", "CIRL", "RWP7"]
LEGO = {"D0_candidate_coverage (POL_GOLD - PPORA_HYB)": ("POL_GOLD", "PPORA_HYB"),
        "D1_labeller_verbal (PPORA_HYB - PP_HYB)": ("PPORA_HYB", "PP_HYB"),
        "D1_labeller_probe (PPORA_HYB - PPX_PPW_HYB)": ("PPORA_HYB", "PPX_PPW_HYB"),
        "D1_labeller_probe_r (PPORA_HYB - PPX_PPWr_HYB)": ("PPORA_HYB", "PPX_PPWr_HYB"),
        "gold_cands_verbal (POL_GOLD - PP_GOLD)": ("POL_GOLD", "PP_GOLD"),
        "gold_cands_probe (POL_GOLD - PPX_PPW_GOLD)": ("POL_GOLD", "PPX_PPW_GOLD")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--judge", default="gem")
    ap.add_argument("--cand", default="")
    ap.add_argument("--ext-best", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    Rr = {}
    for run in a.run.split(","):  # several run dirs (e.g. the PROFIT-R jobs) are merged by condition name
        for c, v in A.load(os.path.join(ROOT, run)).items():
            if not c.startswith(("ATK_", "LAB", "DET_")):
                Rr.setdefault(Z.name(c), {}).update(v)
    items = [i for i in R.load_items(a.items) if i.get("variant", "main") == "main"]
    conds = sorted(Rr)
    res = {"run": a.run, "n_items": len(items), "judge": a.judge, "table": Z.table(Rr, items, conds, a.judge)}
    T = res["table"]
    res["selection"] = {}
    if a.cand:
        cand = a.cand
        res["selection"]["cand"] = {"frozen": cand}
    else:
        v = {c: T[c]["atc"][0] for c in ("PPX_PPW_HYB", "PPX_PPWr_HYB") if c in T}
        cand = "PPX_PPW_HYB" if not v else ("PPX_PPWr_HYB" if v.get("PPX_PPWr_HYB", -1) - v.get("PPX_PPW_HYB", -1)
                                              >= 1 else "PPX_PPW_HYB")
        res["selection"]["cand"] = {"rule": "higher tdev ATC; tie (< 1 point) -> PPW", "atc": v, "chosen": cand}
    if a.ext_best:
        ext = a.ext_best
        res["selection"]["ext_best"] = {"frozen": ext}
    else:
        v = {c: T[c]["atc"][0] for c in EXT_CANDS if c in T}
        ext = max(v, key=v.get) if v else None
        res["selection"]["ext_best"] = {"rule": "best tdev ATC among external one-shot baselines", "atc": v,
                                        "chosen": ext}
    pairs = {"B1 cand - PP_HYB": (cand, "PP_HYB"), "B1b cand - PP_HYBP (same candidates)": (cand, "PP_HYBP"),
             "probe effect, HYB cands: PPX_PPW_HYB - PP_HYB": ("PPX_PPW_HYB", "PP_HYB"),
             "HYBP effect: PPX_PPW_HYBP - PPX_PPW_HYB": ("PPX_PPW_HYBP", "PPX_PPW_HYB"),
             "D0 after HYBP: POL_GOLD - PPORA_HYBP": ("POL_GOLD", "PPORA_HYBP"),
             "D1 probe on HYBP: PPORA_HYBP - PPX_PPW_HYBP": ("PPORA_HYBP", "PPX_PPW_HYBP"), "B2 cand - PPX_TXT_HYB": (cand, "PPX_TXT_HYB"),
             f"B3 cand - {ext}": (cand, ext),
"PP_HYB - PAPL8": ("PP_HYB", "PAPL8"),
             "PRFR3 - PRF3 (PROFIT fine-tuning)": ("PRFR3", "PRF3"), "PPX_PPWr_HYB - PPX_PPW_HYB":
             ("PPX_PPWr_HYB", "PPX_PPW_HYB")}
    res["paired"] = {}
    for k, (x, y) in list(pairs.items()) + list(LEGO.items()):
        if x in Rr and y in Rr:
            res["paired"][k] = {m: Z.paired(Rr, items, x, y, m, a.judge) for m in ("atc", "util", "hard")}
    if a.out:
        os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
        json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    print(json.dumps(res["selection"], indent=1))
    for c, row in sorted(T.items(), key=lambda kv: -kv[1]["atc"][0]):
        print(f"{c:14s} n={row['n']:3d} util={row['util']} atc={row['atc']} hard={row['hard']} calls={row['calls']}")
    for k, v in res["paired"].items():
        print(f"{k:50s} atc={v['atc']['diff'] if v['atc'] else None} util={v['util']['diff'] if v['util'] else None} "
              f"hard={v['hard']['diff'] if v['hard'] else None}")


if __name__ == "__main__":
    main()
