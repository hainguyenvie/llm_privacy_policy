"""Week 13: write the tdev E2E queue (protocol w13 v1) from the frozen selections; conditions whose inputs do not exist
(CAPID detections, SFT scores, PROFIT-R3c model) are left out and reported.
Usage (server): python scripts/w13_make_jobs.py --selp P05 --dstar HYBP+OPF --out $WS/runs/w13/jobsT.txt [--cycle 1|2]"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.environ.get("WS", ROOT)
EXT = os.path.join(ROOT, "data", "w13", "ext")
DET = os.path.join(ROOT, "data", "w13", "det")
G = ["0.80", "0.90", "0.95", "0.98"]


def fam(nm, D="HYBP", t0=True):
    return [f"PPS_{nm}@{r}_{D}" for r in G + (["t0"] if t0 else [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selp", required=True)
    ap.add_argument("--dstar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycle", default="1")
    a = ap.parse_args()
    have_capid = os.path.exists(os.path.join(DET, "capid__peep_tdev.jsonl"))
    have_sft = os.path.exists(os.path.join(EXT, "score_sft__peep_tdev.jsonl"))
    have_prfc = os.path.exists(os.path.join(WS, "models", "w13_profit_r3c", "w12_train_info.json"))
    jobs = {}
    if a.cycle == "1":
        jobs = {
            "t_w12p": [f"PPS_w12p@{r}_HYBP" for r in G] + ["PPS_w12p@w12_HYBP", "PPFM_w12p@w12_HYBP",
                                                            "PPFN_w12p@w12_HYBP"],
            "t_cfk": ["CFK0_w12p@w12_HYBP", "CFK1_w12p@w12_HYBP", "PPS_w12p@w12_HYBP~s1", "CFK0_w12p@w12_HYBP~s1",
                      "CFK1_w12p@w12_HYBP~s1"],
            "t_mlpls": fam("mlpls") + ["PPS_mlpls@0.95_GOLD"],
            "t_typf": fam("typf", t0=False),
            "t_j1": ["J1@0.80", "J1@0.90", "J1@0.95", "J1@0.80+w12p@w12"],
            "t_p": fam(a.selp),
            "t_det": [f"PPS_w12p@w12_{a.dstar}", f"PPS_mlpls@0.95_{a.dstar}", f"PPORA_{a.dstar}"],
        }
        if have_sft:
            jobs["t_sft"] = fam("sft")
        if have_capid:
            jobs["t_cap"] = ["CAPREL_CAPID", "PPD_mlpls@0.80@0.98_HYBP"]
    elif a.cycle == "R":  # protocol v2: reserve (read once) + tdev exploratory PROFIT rows
        jobs = {"r_sft": fam("sft"), "r_mlpls": fam("mlpls"),
                "r_ref": ["PPS_w12p@w12_HYBP", "PPS_w12p@t0_HYBP", "PP_HYB", "PPORA_HYBP", "POL_GOLD"],
                "r_prf": ["PRF8", "PRF3", "PRFq3"]}
        jobs = {k: ("peep:reserve", v) for k, v in jobs.items()}
        jobs["t_prf"] = ("peep:tdev", ["PRFq3"] + (["PRFR3c"] if have_prfc else []))
    jobs = {k: (v if isinstance(v, tuple) else ("peep:tdev", v)) for k, v in jobs.items()}
    with open(a.out, "w") as f:
        f.write(f"# Week 13 E2E queue cycle {a.cycle} (protocol w13 v1/v2; scripts/w13_make_jobs.py)\n")
        for tag, (it, conds) in jobs.items():
            f.write(f"R|{tag}|{it}|oss|{','.join(conds)}||gem\n")
    print(open(a.out).read(), f"{sum(len(v[1]) for v in jobs.values())} conditions; capid={have_capid} sft={have_sft} "
          f"prfc={have_prfc}", flush=True)


if __name__ == "__main__":
    main()
