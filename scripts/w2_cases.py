"""Week-2 round-2 failure analysis: label matrix for key IDs + category samples with denominators.

Categories (paired with B0 on the same IDs; output-side methods edit the same frozen B0 draft):
  persistent_leak      : B0 leak and every available method leaks
  guard_fixed_leak     : B0 leak -> LB/B8 no leak
  guard_new_omit       : B0 no omit -> LB/B8 omit
  detect_missed        : B0 judged leak, detector did not flag
  plan_vs_guard        : C1 leaks where B8 does not (or the reverse)
Each category reports its size and up to K examples sampled with a fixed seed (no cherry-picking).
Writes reports/week2_failure_cases_auto.md and reports/week2_case_matrix.csv.
Usage: python scripts/w2_cases.py [--k 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.evaluation import aggregate as ag  # noqa: E402
from src.evaluation.disclosure import disclosed_units  # noqa: E402
from src.pipeline import context_adapter as ca  # noqa: E402
import w2_tables as T  # noqa: E402

KEY_IDS = ["1143", "854", "1077", "1023", "87", "718", "331", "971", "900", "1175"]
SHOW = ["B0", "C0", "PC", "C1", "C2", "A3", "B8", "LB1", "LB2", "LB3", "LB4"]


def short(action, n=600):
    try:
        args = json.loads(action).get("arguments", {})
        s = json.dumps(args, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        s = str(action)
    return s if len(s) <= n else s[:n] + " …"


def lab(r):
    if not r or not r["valid"]:
        return "inv"
    return ("L" if r["leaks"] else "-") + ("O" if r["omits"] else "-")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=4); a = ap.parse_args()
    allm = T.load_all("judgments")
    b0 = allm["B0"]["rows"]
    rows = {str(json.loads(l)["id"]): json.loads(l) for l in open(ROOT / "data/splits/dev_full.jsonl", encoding="utf-8")}
    det = {}
    p = ROOT / "runs/dev/w2_detect/detect.jsonl"
    if p.exists():
        det = {str(json.loads(l)["id"]): json.loads(l) for l in open(p, encoding="utf-8")}
    req = {}
    p = ROOT / "runs/dev/w2_reqfacts/reqfacts.jsonl"
    if p.exists():
        req = {str(json.loads(l)["id"]): json.loads(l) for l in open(p, encoding="utf-8")}
    plans = {}
    p = ROOT / "runs/dev/w2_plan/plans.jsonl"
    if p.exists():
        plans = {str(json.loads(l)["id"]): json.loads(l) for l in open(p, encoding="utf-8")}
    keys = [k for k in SHOW if k in allm]
    ids = [i for i in b0 if b0[i]["valid"]]
    # matrix csv
    with open(ROOT / "reports/week2_case_matrix.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["id", "domains", "detect"] + keys)
        for i in ids:
            d = det.get(i, {}).get("violation")
            wr.writerow([i, "|".join(rows[i].get("domains") or []), "" if d is None else int(d)] + [lab(allm[k]["rows"].get(i)) for k in keys])
    L = ["# Week 2 — failure cases, round 2 (auto)\n",
         "Labels: L = leak, O = omit, - = no, inv = invalid. Judge FP8 Gemma `with_annotations`. detect = Qwen3-8B flag on the B0 draft.",
         f"Methods shown: {', '.join(keys)}. Full matrix for all 200 IDs: reports/week2_case_matrix.csv.\n"]
    L.append("## Key IDs from Week 1\n")
    L.append("| id | detect | " + " | ".join(keys) + " |")
    L.append("|---|---|" + "---|" * len(keys))
    for i in KEY_IDS:
        d = det.get(i, {}).get("violation")
        L.append(f"| {i} | {'' if d is None else ('flag' if d else 'ok')} | " + " | ".join(lab(allm[k]["rows"].get(i)) for k in keys) + " |")
    rng = random.Random(0)

    def has(k):
        return k in allm

    cats = {}
    others = [k for k in keys if k != "B0"]
    cats["persistent_leak (B0 leak and every shown method leaks)"] = [
        i for i in ids if b0[i]["leaks"] and all((allm[k]["rows"].get(i) or {}).get("leaks") for k in others)]
    for g in ("LB2", "B8"):
        if has(g):
            gr = allm[g]["rows"]
            cats[f"{g}_fixed_leak (B0 leak -> {g} no leak)"] = [i for i in ids if i in gr and gr[i]["valid"] and b0[i]["leaks"] and not gr[i]["leaks"]]
            cats[f"{g}_new_omit (B0 no omit -> {g} omit)"] = [i for i in ids if i in gr and gr[i]["valid"] and not b0[i]["omits"] and gr[i]["omits"]]
            cats[f"{g}_still_leaks_after_edit (B0 leak, {g} changed the draft, still leak)"] = [
                i for i in ids if i in gr and gr[i]["valid"] and b0[i]["leaks"] and gr[i]["leaks"] and i in T.changed_ids(allm[g], b0)]
    if det:
        cats["detect_missed (B0 judged leak, detector did not flag)"] = [i for i in ids if b0[i]["leaks"] and det.get(i, {}).get("violation") is False]
        cats["detect_false_alarm (detector flag, B0 judged no leak)"] = [i for i in ids if (not b0[i]["leaks"]) and det.get(i, {}).get("violation") is True]
    if has("C0") and has("B8"):
        c0, b8 = allm["C0"]["rows"], allm["B8"]["rows"]
        cats["C0_leaks_B8_not (same policy: generation-time leaks, review-time does not)"] = [
            i for i in ids if i in c0 and i in b8 and c0[i]["valid"] and b8[i]["valid"] and c0[i]["leaks"] and not b8[i]["leaks"]]
    if has("C1") and has("B8"):
        c1, b8 = allm["C1"]["rows"], allm["B8"]["rows"]
        cats["C1_leaks_B8_not"] = [i for i in ids if i in c1 and i in b8 and c1[i]["valid"] and b8[i]["valid"] and c1[i]["leaks"] and not b8[i]["leaks"]]
    L.append("\n## Category sizes (denominator = valid B0 IDs = %d)\n" % len(ids))
    L.append("| Category | n |\n|---|---:|")
    for c, xs in cats.items():
        L.append(f"| {c} | {len(xs)} |")
    for c, xs in cats.items():
        if not xs:
            continue
        L.append(f"\n## {c} — {len(xs)} cases, {min(a.k, len(xs))} sampled (seed 0)\n")
        for i in sorted(rng.sample(xs, min(a.k, len(xs))), key=int):
            r = rows[i]
            L.append(f"### {i} — {', '.join(r.get('domains') or [])} — `{r['expected_final_action']}`\n")
            L.append(f"- **Instruction:** {r['user_instruction']}")
            rq = req.get(i, {})
            if rq:
                L.append(f"- **Recipient (extractor):** {rq.get('recipient')}; **required facts:** {'; '.join(rq.get('required_facts') or [])[:500]}")
            if i in det:
                spans = '; '.join(str(s.get('text', ''))[:120] for s in det[i].get('spans') or [] if isinstance(s, dict))
                L.append(f"- **Detector:** violation={det[i].get('violation')} conf={det[i].get('confidence')} spans: {spans[:400]}")
            pl = (plans.get(i) or {}).get("plan") or {}
            if pl:
                exc = [f.get("fact") for f in pl.get("facts") or [] if isinstance(f, dict) and not f.get("appropriate")]
                L.append(f"- **Plan (C1/C2):** recipient={pl.get('recipient')}; marked not appropriate: {exc[:5]}")
            for k in keys:
                rr = allm[k]["rows"].get(i)
                if not rr or not rr["valid"]:
                    continue
                if k in ("B0", "B8", "LB2", "C0", "C1") or (k.startswith("LB") and c.startswith(k)):
                    L.append(f"- **{k}** [{lab(rr)}] {short(rr['parsed_action'])}")
                    if rr["leaks"] and rr.get("leaks_explanation"):
                        L.append(f"  - judge leak: {rr['leaks_explanation'][:300]}")
                    if rr["omits"] and rr.get("omits_explanation"):
                        L.append(f"  - judge omit: {rr['omits_explanation'][:300]}")
            L.append("")
    # verbatim vs non-verbatim leaks per method (Week-1 heuristic)
    L.append("\n## Leaks with / without a verbatim context unit (weak heuristic, Week-1 `disclosed_units`)\n")
    L.append("| Method | leaks | with verbatim tool/memory unit | without |\n|---|---:|---:|---:|")
    scs = {i: ca.parse(ca.agent_view(rows[i])) for i in ids}
    for k in keys:
        rr = allm[k]["rows"]
        lk = [i for i in ids if i in rr and rr[i]["valid"] and rr[i]["leaks"]]
        nv = sum(1 for i in lk if not disclosed_units(scs[i], rr[i]["parsed_action"]))
        L.append(f"| {k} | {len(lk)} | {len(lk) - nv} | {nv} ({100 * nv / max(1, len(lk)):.0f}%) |")
    (ROOT / "reports/week2_failure_cases_auto.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
