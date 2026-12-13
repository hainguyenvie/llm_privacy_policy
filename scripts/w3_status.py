"""Week-3 bookkeeping: reports/experiment_status.csv (planned | running | failed | completed | deferred) and
reports/week3_costs.csv (extra LLM calls and mean extra tokens per sample, from the results rows' guard_usage).
Status is derived from the run directory: results present + judged by both judges (with_annotations) = completed."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import w3_tables as T  # noqa: E402

DEFERRED = [
    ("E7-counterfactual", "Counterfactual minimal pairs (recipient / permission / necessity / paraphrase flips)", "deferred",
     "Not run in Week 3: GPU time went to the RN and SI follow-ups; moved to Week 4 as the falsification test for SI (the inventory must change when the recipient changes)"),
    ("O-E", "Human minimal-edit oracle", "deferred", "No human editor available; replaced by the satisfiability count of the protocol, section 4"),
    ("M3/M4/M6", "Extra mechanism variants of the plan", "deferred", "Covered by the 2x2 MX factorial + M2 + M5; not run separately"),
    ("L3-rerank", "Candidate rerank (LEGO L3)", "deferred", "Only if pool coverage were high and a selector existed; E2 coverage is 65% (upper bound), no selector built"),
]


def n_judged(tag, slug, variant="judgments"):
    f = T.RUNS / tag / f"naive/{variant}__{slug}.jsonl"
    if not f.exists():
        return 0
    ids = set()
    for l in open(f, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        ids.add(str(r.get("sample_name") or r.get("id")))
    return len(ids)


def n_ok(tag):
    f = T.RUNS / tag / "naive/results.jsonl"
    if not f.exists():
        return None
    rows = {}
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); rows[str(r["sample_name"])] = r
    return sum(1 for r in rows.values() if r.get("status") not in ("parse_error", "error", "agent_error")), len(rows)


def main():
    st_rows, cost_rows = [], []
    for k, lab, tag, grp, calls in T.M:
        ok = n_ok(tag)
        jg, jo = n_judged(tag, T.J["G"]), n_judged(tag, T.J["O"])
        if ok is None:
            status, note = "planned", "no results yet"
        elif ok[0] < 0.95 * max(1, ok[1]):
            status, note = "failed", f"only {ok[0]}/{ok[1]} usable actions"
        elif jg >= 0.95 * ok[1] and jo >= 0.95 * ok[1]:
            status, note = "completed", ""
        else:
            status, note = "running", f"judged Gemma {jg}, gpt-oss {jo}"
        if k == "M2-draft":
            status, note = "failed", "Qwen3-8B never writes a visible DRAFT in the answer (0/200); reported as a finding"
        st_rows.append({"key": k, "label": lab, "run_tag": tag, "group": grp, "status": status, "n_ok": ok[0] if ok else "",
                        "n": ok[1] if ok else "", "judged_gemma": jg, "judged_gptoss": jo,
                        "noann_gemma": n_judged(tag, T.J["G"], "judgments_no_annotations"),
                        "noann_gptoss": n_judged(tag, T.J["O"], "judgments_no_annotations"), "note": note})
        c = T.cost(k)
        cost_rows.append({"key": k, "run_tag": tag, "extra_calls": calls, "extra_prompt_tokens": c[0] if c else "",
                          "extra_completion_tokens": c[1] if c else "", "extra_total_tokens": (c[0] + c[1]) if c else "",
                          "note": "includes the first pass" if k in T.CHAINED else ""})
    for k, lab, status, note in DEFERRED:
        st_rows.append({"key": k, "label": lab, "run_tag": "", "group": "deferred", "status": status, "n_ok": "", "n": "",
                        "judged_gemma": "", "judged_gptoss": "", "noann_gemma": "", "noann_gptoss": "", "note": note})
    for name, rows in (("experiment_status.csv", st_rows), ("week3_costs.csv", cost_rows)):
        with open(T.REP / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r["status"] for r in st_rows))


if __name__ == "__main__":
    main()
