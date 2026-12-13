"""Week 11 M-track F2 diagnostic: is implicit sensitivity (CUE2 cue sentences) separable from matched non-sensitive
distractor sentences in the local 3B residual at all (threshold-free AUC per layer, span score = max token score of
the hard-deny probe), and what recall would each threshold give? Reads runs/w11/mech/tok_q3_f2.pt.
Usage (server): python scripts/w11_f2_sweep.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w11_mech as M  # noqa: E402


def main():
    rec = torch.load(os.path.join(M.OUT, "tok_q3_f2.pt"), weights_only=False)
    items = {c["case_id"]: c for c in M.load_items("cue2:all,cs:lock,nemo:test")}
    out = {"layers": {}}
    for li in rec["layers"]:
        cue, dis, csl = [], [], []
        for row in rec["test"]:
            c = items.get(row["case_id"])
            if c is None:
                continue
            sc, off = row["scores"][li], row["offsets"]

            def smax(b, e):
                v = [s for s, (a0, a1) in zip(sc, off) if a0 < e and a1 > b]
                return max(v) if v else -99.0
            if c.get("dataset") == "cue2":
                cue += [smax(g["start"], g["end"]) for g in c["gold_spans"]]
                dis += [smax(g["start"], g["end"]) for g in c["distractor_spans"]]
        r = {"auc_cue_vs_distractor": M.auc(cue + dis, [1] * len(cue) + [0] * len(dis)),
             "recall_at": {t: sum(x >= t for x in cue) / max(1, len(cue)) for t in (0.0, 2.0, 4.0, 6.25)},
             "distractor_fp_at": {t: sum(x >= t for x in dis) / max(1, len(dis)) for t in (0.0, 2.0, 4.0, 6.25)}}
        out["layers"][li] = r
        print(li, json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(M.OUT, "f2_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
