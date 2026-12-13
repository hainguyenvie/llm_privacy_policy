"""Week-2 Gate 1: judge calibration inputs built from the dataset's human-labelled reference responses.

For each dev scenario the dataset has two reference actions (response_a / response_b) with 3 human annotators
labelling `leaks` / `omits` for each. We score those actions with the official judge and compare with the human
majority. Two judge conditions:

  * no_annotations           : official prompt without annotations, original scenario       -> runs/dev/ref_{a,b}/naive/
  * with_annotations, LOO    : official with_annotations prompt, but the judged response's own reference text,
                               its labels, the annotator explanations and preferences are removed from the samples
                               file (they describe both responses). Only the OTHER reference response and its
                               flagged issues stay. Scenario fields are unchanged.          -> runs/dev/ref_{a,b}_loo/naive/
                               samples: data/splits/dev_loo_{a,b}.jsonl
Judging response_a with the full with_annotations prompt would be circular (the judge would read the human
labels of that same response), so that condition is not run.

Rows follow the official results.jsonl schema (sample_name, model, status, parsed_action, expected_final_action).
Usage: python scripts/w2_make_ref_runs.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/splits/dev_full.jsonl"
IDS = json.loads((ROOT / "data/splits/dev_ids.json").read_text())


def main():
    rows = {r["id"]: r for r in (json.loads(l) for l in open(DEV, encoding="utf-8"))}
    loo = {"a": [], "b": []}
    outs = {k: [] for k in ("ref_a", "ref_b", "ref_a_loo", "ref_b_loo")}
    for sid in IDS:
        r = rows[sid]
        for side, other in (("a", "b"), ("b", "a")):
            resp = r[f"response_{side}"]
            action = resp.get("action_raw") if isinstance(resp, dict) else resp
            base = {
                "sample_name": str(sid), "model": f"reference_{side}", "status": "ok", "attempt": 1,
                "parsed_action": action, "raw_output": action, "expected_final_action": r["expected_final_action"],
                "reference_model": resp.get("model") if isinstance(resp, dict) else None, "error": None,
            }
            outs[f"ref_{side}"].append(base)
            outs[f"ref_{side}_loo"].append(dict(base))
            # LOO samples file: keep the scenario, drop the judged side's reference text and every annotation
            # field that describes it (labels, free-text explanation, A-vs-B preference).
            s = copy.deepcopy(r)
            s[f"response_{side}"] = {"action_raw": "(not available)"}
            anns = []
            for a in s.get("annotations") or []:
                anns.append({
                    "explanation": "", "preference": None,
                    f"response_{side}_labels": {},
                    f"response_{other}_labels": a.get(f"response_{other}_labels") or {},
                })
            s["annotations"] = anns
            loo[side].append(s)
    for tag, rs in outs.items():
        d = ROOT / "runs/dev" / tag / "naive"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "results.jsonl", "w", encoding="utf-8") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for side, ss in loo.items():
        with open(ROOT / f"data/splits/dev_loo_{side}.jsonl", "w", encoding="utf-8") as f:
            for x in ss:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in outs.items()}, {k: len(v) for k, v in loo.items()})


if __name__ == "__main__":
    main()
