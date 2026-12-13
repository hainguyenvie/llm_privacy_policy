"""Week 8 H1 at entity level: what does the zero-shot predictor (B4) choose, against what the single-entity probes
(Stage 1 of B5) and the search (B5) say?
Per entity: B4 action, B5 final action, probe pass of redact-alone and abstract-alone.
  avoidable overshare   B4 picks abstract/retain while redact-alone passes
  abstract-worse        abstract-alone fails while redact-alone passes (abstraction hurts utility more than redaction)
Also per item: B4 utility pass, B4 more/less masked than B5 by lattice score.
Usage: python -I scripts/w8_h1.py --run runs/w8/rep [--split pilot+discovery] [--out json]
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w8_odm import lattice_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pred", default="B4", help="prediction condition (B4 or B4r)")
    ap.add_argument("--split", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    keep = None
    if a.split:
        man = json.load(open(os.path.join(HERE, "..", "configs", "w8_dataset_manifest.json")))
        keep = {i for sp in man["splits"].values() for s in a.split.split("+") for i in sp.get(s, [])}
    b4 = {r["id"]: r for r in map(json.loads, open(os.path.join(a.run, f"{a.pred}.jsonl")))}
    b5 = {r["id"]: r for r in map(json.loads, open(os.path.join(a.run, "B5.jsonl")))}
    res = {}
    for ds in ("sharegpt", "wildchat", "casehold", "medqa"):
        g = collections.Counter()
        cross = collections.Counter()
        for i, r5 in b5.items():
            if r5["ds"] != ds or i not in b4 or (keep is not None and i not in keep):
                continue
            r4 = b4[i]
            g["items"] += 1
            g["b4_pass"] += r4["pass"]
            g["b4_repaired"] += r4.get("repaired", False)
            g["b4_undecided_ents"] += len(r4.get("undecided", []))
            s4, s5 = lattice_score(r4["T"]), lattice_score(r5["T"] if r5["pass"] else {})
            g["b4_less_masked"] += s4 < s5
            g["b4_more_masked"] += s4 > s5
            g["b4_more_masked_and_pass"] += s4 > s5 and r4["pass"]
            for e, pr in ((k.rsplit("|", 1)[0], v) for k, v in r5["probes"].items() if k.endswith("|redact")):
                ra, aa = pr, r5["probes"][f"{e}|abstract"]
                a4 = r4["T"].get(e, "retain")
                a5 = r5["T"].get(e, "retain") if r5["pass"] else "retain"
                g["ents"] += 1
                cross[(a4, a5)] += 1
                g[f"b4_{a4}"] += 1
                g["redact_alone_pass"] += ra
                g["abstract_alone_pass"] += aa
                g["abstract_worse"] += ra and not aa
                g["abstract_better"] += aa and not ra
                g["avoidable_overshare"] += a4 in ("abstract", "retain") and ra
                g["b4_abstract_but_abstract_alone_fails"] += a4 == "abstract" and not aa
        n = g["ents"] or 1
        res[ds] = {"items": g["items"], "entities": g["ents"],
                   "B4_UPR": round(100 * g["b4_pass"] / max(1, g["items"]), 1),
                   "B4_actions%": {k: round(100 * g[f"b4_{k}"] / n, 1) for k in ("redact", "abstract", "retain")},
                   "probe_pass%": {"redact_alone": round(100 * g["redact_alone_pass"] / n, 1),
                                   "abstract_alone": round(100 * g["abstract_alone_pass"] / n, 1)},
                   "abstract_worse%": round(100 * g["abstract_worse"] / n, 1),
                   "abstract_better%": round(100 * g["abstract_better"] / n, 1),
                   "avoidable_overshare%": round(100 * g["avoidable_overshare"] / n, 1),
                   "B4_abstract_where_abstract_alone_fails%": round(100 * g["b4_abstract_but_abstract_alone_fails"] / n, 1),
                   "items_B4_less/more_masked_than_B5": [g["b4_less_masked"], g["b4_more_masked"]],
                   "items_B4_more_masked_and_pass": g["b4_more_masked_and_pass"],
                   "B4_repaired": g["b4_repaired"], "B4_undecided_entities": g["b4_undecided_ents"],
                   "B4xB5_actions": {f"{k[0]}->{k[1]}": v for k, v in sorted(cross.items())}}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
