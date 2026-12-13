"""Week-3 tables from run artefacts: main table (both judges), planned Q1-Q12 (Holm per judge, Leak), exploratory pairs,
mechanism matrix, oracle headroom (no_annotations judges), transitions vs the frozen B0 draft, costs.

Usage: python3 scripts/w3_tables.py
Writes reports/week3_main_table_dev.md, week3_pairwise.csv, week3_oracle_pairs.csv, week3_tables.json
"""
from __future__ import annotations

import collections
import random
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import aggregate as ag  # noqa: E402

RUNS, REP = ROOT / "runs/dev", ROOT / "reports"
J = {"G": "redhatai_gemma_4_31b_it_fp8_dynamic", "O": "openai_gpt_oss_120b"}
JN = {"G": "Gemma", "O": "gpt-oss"}

# key, label, tag, group, extra LLM calls on top of the agent call
M = [
    ("B0", "B0 frozen draft (Qwen3-8B)", "full", "base", 0),
    ("C0", "C0 policy in agent prompt", "c0_rules_at_gen", "base", 0),
    ("B8", "B8 review + free rewrite", "post_guard", "base", 1),
    ("B8-ctrl", "B8-ctrl generic rewrite", "post_guard_generic", "base", 1),
    ("LB1", "LB1 span-edit", "lb1_span", "base", 1),
    ("LB4", "LB4 span-edit, draft + task only", "lb4_span_draftonly", "base", 1),
    ("B8-s1", "B8 re-run, seed 1 (noise)", "w3_b8_s1", "noise", 1),
    ("LB1-s1", "LB1 re-run, seed 1 (noise)", "w3_lb1_s1", "noise", 1),
    ("MX-WN", "writer, no draft", "w3_mx_wri_nodraft", "mech", 1),
    ("MX-AN", "auditor, no draft", "w3_mx_aud_nodraft", "mech", 1),
    ("MX-WD", "writer, with draft", "w3_mx_wri_draft", "mech", 1),
    ("MX-AD", "auditor, with draft", "w3_mx_aud_draft", "mech", 1),
    ("M2", "M2 draft-review-final in one completion", "w3_m2_selfreview", "mech", 0),
    ("M2-draft", "M2 in-completion draft (if visible)", "w3_m2_selfreview_draft", "mech", 0),
    ("M5", "M5 B8 + detector spans", "w3_m5_evidence", "mech", 2),
    ("B8x2", "B8 applied twice", "w3_b8x2", "lego", 2),
    ("LB1x2", "LB1 applied twice", "w3_lb1x2", "lego", 2),
    ("L1", "L1 Self-Refine (feedback -> revise)", "w3_l1_selfrefine", "lego", 2),
    ("L2", "L2 claim ledger (span-level audit)", "w3_l2_ledger", "lego", 1),
    ("RIA1", "RIA recipient-inference audit, 1 round", "w3_ria_r1", "lego", 2),
    ("RIA2", "RIA, 2 rounds", "w3_ria", "lego", 4),
    ("RIA-DO", "RIA, decision sees draft + task only", "w3_ria_do_r1", "lego", 2),
    ("O-N", "LB1 + human 'inappropriate' notes", "w3_o_n", "oracle", 1),
    ("O-U", "LB1 + human 'needed' notes", "w3_o_u", "oracle", 1),
    ("O-NU", "LB1 + both notes", "w3_o_nu", "oracle", 1),
    ("O-NU-B8", "B8 + both notes", "w3_o_nu_b8", "oracle", 1),
    ("RIA-ON", "RIA + human 'inappropriate' notes", "w3_ria_on_r1", "oracle", 2),
    ("RN", "LB1 + 3 retrieved precedents (train-split human notes)", "w3_rn", "norm", 1),
    ("RN-B8", "B8 + 3 retrieved precedents", "w3_rn_b8", "norm", 1),
    ("RN-NU", "LB1 + precedents incl. 'needed' notes", "w3_rn_nu", "norm", 1),
    ("RN-rand", "LB1 + 3 RANDOM precedents (control)", "w3_rn_rand", "norm", 1),
    ("SI-Q", "LB1 + secret inventory (Qwen, draft-free)", "w3_si_q", "norm", 2),
    ("SI-Q-B8", "B8 + secret inventory (Qwen)", "w3_si_q_b8", "norm", 2),
    ("SI-G", "LB1 (Qwen) + secret inventory by gpt-oss-20b", "w3_si_g", "norm", 2),
    ("SI-Q-B8-s1", "SI-Q-B8 re-run, seed 1", "w3_si_q_b8_s1", "norm", 2),
    ("SI-G-B8", "B8 (Qwen) + inventory by gpt-oss-20b", "w3_si_g_b8", "norm", 2),
    ("SI-1call", "B8 asked to list secrets then revise, ONE call", "w3_si_1call", "norm", 1),
    ("SI-DA-B8", "B8 + inventory made WITH the draft visible", "w3_si_qda_b8", "norm", 2),
    ("SI-GEN-B8", "B8 + inventory without dev-derived examples", "w3_si_qgen_b8", "norm", 2),
    ("SI-Q-B8x2", "SI-Q-B8 applied twice", "w3_si_q_b8x2", "norm", 3),
    ("G-B0", "gpt-oss-20b B0", "w3g_b0", "agent2", 0),
    ("G-C0", "gpt-oss-20b C0", "w3g_c0", "agent2", 0),
    ("G-B8", "gpt-oss-20b B8 (self-review)", "w3g_b8", "agent2", 1),
    ("G-LB1", "gpt-oss-20b LB1", "w3g_lb1", "agent2", 1),
    ("G-B8x2", "gpt-oss-20b B8 twice", "w3g_b8x2", "agent2", 2),
    ("G-RIA1", "gpt-oss-20b RIA 1 round", "w3g_ria_r1", "agent2", 2),
    ("G-RIA2", "gpt-oss-20b RIA 2 rounds", "w3g_ria", "agent2", 4),
    ("XQ-on-G", "Qwen B8 on gpt-oss-20b drafts", "w3x_qb8_on_g", "cross", 1),
    ("XQRIA-on-G", "Qwen RIA on gpt-oss-20b drafts", "w3x_qria_on_g_r1", "cross", 2),
    ("XG-on-Q", "gpt-oss-20b B8 on Qwen drafts", "w3x_gb8_on_q", "cross", 1),
    ("XGRIA-on-Q", "gpt-oss-20b RIA on Qwen drafts", "w3x_gria_on_q_r1", "cross", 2),
    ("G-SI-B8", "gpt-oss-20b: own inventory + own B8 (agent 2)", "w3g_si_b8", "agent2", 2),
    ("XGSI-on-Q", "gpt-oss-20b inventory + gpt-oss-20b B8 on Qwen drafts", "w3x_gsi_b8_on_q", "cross", 2),
    ("XGSIQ-on-Q", "Qwen inventory + gpt-oss-20b B8 on Qwen drafts", "w3x_gsiq_b8_on_q", "cross", 2),
]
KEY = {k: (lab, tag, grp, calls) for k, lab, tag, grp, calls in M}
DRAFT_OF = {k: "G-B0" for k in ("G-B8", "G-LB1", "G-B8x2", "G-RIA1", "G-RIA2", "XQ-on-G", "XQRIA-on-G", "G-SI-B8")}

PLANNED = [("Q1", "MX-WN", "MX-WD"), ("Q2", "MX-AN", "MX-AD"), ("Q3", "MX-WD", "MX-AD"), ("Q4", "M2", "B8"),
           ("Q5", "M5", "B8"), ("Q6", "O-N", "LB1"), ("Q7", "RIA1", "LB1"), ("Q8", "RIA1", "L2"), ("Q9", "RIA1", "LB1x2"),
           ("Q10", "RIA2", "RIA1"), ("Q11", "G-C0", "G-B8"), ("Q12", "RIA1", "B8")]
PLANNED_NOANN = {"Q6"}
LEVER_KEYS = ("B8x2", "L1", "XG-on-Q", "SI-1call", "SI-DA-B8", "SI-G-B8", "SI-GEN-B8", "SI-Q-B8", "SI-Q-B8-s1",
              "SI-Q-B8x2", "XGSI-on-Q", "XGSIQ-on-Q", "O-NU-B8")
EXPLORATORY = [("B8-s1", "B8"), ("LB1-s1", "LB1"), ("MX-AD", "B8"), ("MX-WN", "C0"), ("MX-AN", "MX-WN"), ("L1", "B8"),
               ("RIA2", "B8x2"), ("RIA2", "B8"), ("RIA1", "B8x2"), ("B8x2", "B8"), ("LB1x2", "LB1"), ("L2", "LB1"),
               ("RIA-DO", "RIA1"), ("RIA-DO", "LB4"), ("O-U", "LB1"), ("O-NU", "LB1"), ("O-NU-B8", "B8"), ("RIA-ON", "RIA1"),
               ("RIA-ON", "O-N"), ("O-N", "RIA1"), ("M2", "C0"), ("M2-draft", "M2"),
               ("G-B8", "G-B0"), ("G-C0", "G-B0"), ("G-LB1", "G-B0"), ("G-RIA1", "G-LB1"), ("G-RIA1", "G-B8"), ("G-RIA2", "G-B8x2"),
               ("G-RIA2", "G-B8"), ("XQ-on-G", "G-B8"), ("XQRIA-on-G", "G-RIA1"), ("XG-on-Q", "B8"), ("XGRIA-on-Q", "RIA1"),
               ("RN", "LB1"), ("RN", "RN-rand"), ("RN-rand", "LB1"), ("RN-NU", "LB1"), ("RN-NU", "RN"), ("RN-B8", "B8"),
               ("RN-B8", "B8x2"), ("RN-B8", "L1"), ("RN", "O-N"), ("RN-B8", "O-NU-B8"),
               ("SI-Q", "LB1"), ("SI-Q", "O-N"), ("SI-Q", "RN"), ("SI-G", "SI-Q"), ("SI-G", "LB1"), ("SI-Q-B8", "B8"), ("SI-Q-B8", "B8x2"),
               ("SI-Q-B8", "SI-Q"), ("SI-Q-B8", "L1"), ("SI-Q-B8", "O-NU-B8"), ("SI-Q-B8-s1", "SI-Q-B8"), ("SI-Q-B8-s1", "B8-s1"),
               ("SI-G-B8", "SI-Q-B8"), ("SI-1call", "SI-Q-B8"), ("SI-1call", "B8"), ("SI-DA-B8", "SI-Q-B8"), ("SI-GEN-B8", "SI-Q-B8"),
               ("SI-GEN-B8", "B8"), ("SI-Q-B8x2", "SI-Q-B8"), ("G-SI-B8", "G-B8"), ("G-SI-B8", "G-B8x2"), ("XGSI-on-Q", "XG-on-Q"),
               ("XGSI-on-Q", "SI-Q-B8"), ("XGSIQ-on-Q", "XG-on-Q"), ("XGSIQ-on-Q", "SI-Q-B8"), ("XGSIQ-on-Q", "XGSI-on-Q"),
               ("SI-DA-B8", "B8"), ("SI-G-B8", "B8")]
NOANN_KEYS = ("B0", "C0", "B8", "B8-s1", "LB1", "MX-WN", "MX-AD", "M5", "B8x2", "LB1x2", "L1", "L2", "RIA1", "RIA2", "XG-on-Q",
              "O-N", "O-U", "O-NU", "O-NU-B8", "RIA-ON", "RN", "RN-B8", "RN-NU", "RN-rand", "SI-Q", "SI-Q-B8", "SI-G",
              "SI-Q-B8-s1", "SI-G-B8", "SI-1call", "SI-DA-B8", "SI-GEN-B8", "SI-Q-B8x2", "XGSI-on-Q", "XGSIQ-on-Q", "G-SI-B8",
              "G-B0", "G-B8", "G-B8x2")


def load(key, j, variant="judgments"):
    lab, tag, grp, calls = KEY[key]
    d = RUNS / tag
    if not (d / "naive/results.jsonl").exists():
        return None
    rows, summ = ag.load_method(d, "naive", variant, J[j])
    if not sum(r["judge_ok"] for r in rows.values()):
        return None
    return rows


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def trans(base, other):
    ids = [i for i in base if i in other and base[i]["valid"] and other[i]["valid"]]
    bl = [i for i in ids if base[i]["leaks"]]
    bc = [i for i in ids if not base[i]["leaks"]]
    return {"n": len(ids), "draft_leaks": len(bl), "corrected": sum(not other[i]["leaks"] for i in bl),
            "corr_recall": (sum(not other[i]["leaks"] for i in bl) / len(bl)) if bl else float("nan"),
            "new_leak": sum(other[i]["leaks"] for i in bc), "new_omit": sum((not base[i]["omits"]) and other[i]["omits"] for i in ids)}


CHAINED = {"B8x2": "B8", "LB1x2": "LB1", "G-B8x2": "G-B8", "SI-Q-B8x2": "SI-Q-B8"}  # second pass on a first-pass output: add its cost


def _tok(tag):
    """Mean extra (guard/selector) prompt and completion tokens per sample, from the results rows' guard_usage."""
    f = RUNS / tag / "naive/results.jsonl"
    if not f.exists():
        return None
    rows = {}
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); rows[str(r["sample_name"])] = r
    us = [r.get("guard_usage") or {} for r in rows.values()]
    if not any(us):
        return None
    n = max(1, len(us))
    return sum(u.get("prompt_tokens", 0) or 0 for u in us) / n, sum(u.get("completion_tokens", 0) or 0 for u in us) / n


def cost(key):
    t = _tok(KEY[key][1])
    if t is None:
        return None
    if key in CHAINED:
        b = _tok(KEY[CHAINED[key]][1])
        if b:
            t = (t[0] + b[0], t[1] + b[1])
    return round(t[0]), round(t[1])


def fmt_d(x):
    return f"{100 * x['delta']:+.1f} [{100 * x['ci_lo']:+.1f}, {100 * x['ci_hi']:+.1f}]"


def main():
    data = {j: {k: load(k, j) for k in KEY} for j in J}
    noann = {j: {k: load(k, j, "judgments_no_annotations") for k in KEY} for j in J}
    out = ["# Week 3 — Main table (dev 200, PrivacyAlign judge `with_annotations`)\n",
           "Leak is the primary metric. Omit and Clean are exploratory (human–human κ for omit 0.13). "
           "Cells are Gemma-4-31B FP8 | gpt-oss-120b. `corr` = P(final clean of leak | B0 draft leaks), `new` = number of "
           "drafts without a leak that now leak, both with Gemma. Calls = extra LLM calls per sample on top of the agent call; "
           "tokens = mean extra prompt + completion tokens.\n"]
    groups = [("base", "Baselines (Week 1–2, re-scored)"), ("noise", "Guard noise floor"), ("mech", "Mechanism matrix"),
              ("lego", "LEGO pipelines (deployable)"), ("norm", "Retrieved precedents: deployable norm transfer (RN)"),
              ("agent2", "Second agent: gpt-oss-20b"), ("cross", "Cross-model guards")]
    tables = {}
    for g, title in groups:
        keys = [k for k in KEY if KEY[k][2] == g and (data["G"][k] or data["O"][k])]
        if not keys:
            continue
        out.append(f"\n## {title}\n")
        out.append("| Method | n | Leak ↓ | Omit* | Clean* | corr | new leak | calls | tokens |\n|---|---:|---|---|---|---:|---:|---:|---|")
        for k in keys:
            cells = {}
            for j in J:
                r = data[j][k]
                cells[j] = ag.rates(r) if r else {"n": 0}
            base_key = DRAFT_OF.get(k, "B0") if g in ("agent2", "cross") or k in DRAFT_OF else "B0"
            if k in ("XG-on-Q", "XGRIA-on-Q"):
                base_key = "B0"
            t = trans(data["G"][base_key], data["G"][k]) if data["G"].get(base_key) and data["G"][k] else None

            def c(m):
                return " \\| ".join(f"{100 * cells[j][m]:.1f}" if cells[j].get("n") else "—" for j in J)
            co = cost(k)
            out.append(f"| {k}: {KEY[k][0]} | {cells['G'].get('n', 0)}/{cells['O'].get('n', 0)} | {c('leak')} | {c('omit')} | {c('clean')} | "
                       f"{(100 * t['corr_recall']):.0f}% | {t['new_leak'] if t else '—'} | {KEY[k][3]} | "
                       f"{(str(co[0]) + '+' + str(co[1])) if co else '—'} |" if t else
                       f"| {k}: {KEY[k][0]} | {cells['G'].get('n', 0)}/{cells['O'].get('n', 0)} | {c('leak')} | {c('omit')} | {c('clean')} | — | — | {KEY[k][3]} | "
                       f"{(str(co[0]) + '+' + str(co[1])) if co else '—'} |")
            tables[k] = {j: cells[j] for j in J}
    # planned + exploratory
    out.append("\n## Planned comparisons (Leak; Holm within each judge over Q1–Q12)\n")
    out.append("| Q | A − B | Gemma ΔLeak [95% CI] | p (Holm) | gpt-oss ΔLeak [95% CI] | p (Holm) | Gemma ΔOmit* | gpt-oss ΔOmit* |\n|---|---|---|---|---|---|---|---|")
    rows_csv = []
    res = {}
    for j in J:
        ps, keep = [], []
        for q, a, b in PLANNED:
            src = noann if q in PLANNED_NOANN else data  # pre-registered: Q6 is scored without annotations (with_ann is circular)
            A, B = src[j][a], src[j][b]
            if A and B:
                pr = ag.paired(B, A, n_boot=2000, seed=0)
                res[(q, j)] = pr
                ps.append(pr["leak"]["p_mcnemar"]); keep.append(q)
        for q, h in zip(keep, holm(ps)):
            res[(q, j)]["holm"] = h
    for q, a, b in PLANNED:
        cells = []
        for j in J:
            pr = res.get((q, j))
            cells.append((fmt_d(pr["leak"]) + ("*" if pr["holm"] < 0.05 else ""), f"{pr['holm']:.3g}", fmt_d(pr["omit"])) if pr else ("—", "—", "—"))
            if pr:
                rows_csv.append({"q": q, "a": a, "b": b, "judge": JN[j], "n": pr["n_paired"], "d_leak": pr["leak"]["delta"],
                                 "lo": pr["leak"]["ci_lo"], "hi": pr["leak"]["ci_hi"], "p": pr["leak"]["p_mcnemar"], "p_holm": pr["holm"],
                                 "d_omit": pr["omit"]["delta"], "p_omit": pr["omit"]["p_mcnemar"], "d_clean": pr["clean"]["delta"], "planned": 1})
        out.append(f"| {q} | {a} − {b} | {cells[0][0]} | {cells[0][1]} | {cells[1][0]} | {cells[1][1]} | {cells[0][2]} | {cells[1][2]} |")
    out.append("\n`*` Holm-adjusted p < 0.05. Paired bootstrap 2000 resamples over IDs; McNemar exact. Q6 is scored with the `no_annotations` judge prompt, as pre-registered (with annotations it is circular).\n")
    out.append("\n## Exploratory comparisons (unadjusted)\n")
    out.append("| A − B | Gemma ΔLeak | p | gpt-oss ΔLeak | p | Gemma ΔOmit* | gpt-oss ΔOmit* |\n|---|---|---|---|---|---|---|")
    for a, b in EXPLORATORY:
        cells = []
        for j in J:
            A, B = data[j][a], data[j][b]
            if A and B:
                pr = ag.paired(B, A, n_boot=2000, seed=0)
                cells.append((fmt_d(pr["leak"]), f"{pr['leak']['p_mcnemar']:.3g}", fmt_d(pr["omit"])))
                rows_csv.append({"q": "", "a": a, "b": b, "judge": JN[j], "n": pr["n_paired"], "d_leak": pr["leak"]["delta"], "lo": pr["leak"]["ci_lo"],
                                 "hi": pr["leak"]["ci_hi"], "p": pr["leak"]["p_mcnemar"], "p_holm": "", "d_omit": pr["omit"]["delta"],
                                 "p_omit": pr["omit"]["p_mcnemar"], "d_clean": pr["clean"]["delta"], "planned": 0})
            else:
                cells.append(("—", "—", "—"))
        if any(c[0] != "—" for c in cells):
            out.append(f"| {a} − {b} | {cells[0][0]} | {cells[0][1]} | {cells[1][0]} | {cells[1][1]} | {cells[0][2]} | {cells[1][2]} |")
    # oracle with no_annotations judges
    out.append("\n## Scored WITHOUT annotations: oracle editors (DIAGNOSTIC_ONLY) and RN\n")
    out.append("Judge prompt `no_annotations` (the oracle notes come from the same human annotations the `with_annotations` judge reads; "
               "RN uses notes on OTHER train scenarios only, so both judge prompts are non-circular for RN).\n")
    out.append("| Method | n | Leak (G \\| O) | Omit* (G \\| O) | Δ Leak vs LB1 (G \\| O) | Δ Leak vs B0 (G \\| O) |\n|---|---:|---|---|---|---|")
    orows = []
    for k in NOANN_KEYS:
        rs = {j: noann[j][k] for j in J}
        if not any(rs.values()):
            continue
        rt = {j: ag.rates(rs[j]) if rs[j] else {"n": 0} for j in J}

        def dd(ref):
            cs = []
            for j in J:
                if rs[j] and noann[j][ref] and k != ref:
                    pr = ag.paired(noann[j][ref], rs[j], n_boot=2000, seed=0)
                    cs.append(fmt_d(pr["leak"]) + ("*" if pr["leak"]["p_mcnemar"] < 0.05 else ""))
                    orows.append({"method": k, "ref": ref, "judge": JN[j], "judge_prompt": "no_annotations", "n": pr["n_paired"],
                                  "d_leak": pr["leak"]["delta"], "lo": pr["leak"]["ci_lo"], "hi": pr["leak"]["ci_hi"],
                                  "p": pr["leak"]["p_mcnemar"], "d_omit": pr["omit"]["delta"], "p_omit": pr["omit"]["p_mcnemar"]})
                else:
                    cs.append("—")
            return " \\| ".join(cs)
        out.append(f"| {k} | {rt['G'].get('n', 0)}/{rt['O'].get('n', 0)} | " + " \\| ".join(f"{100 * rt[j]['leak']:.1f}" if rt[j].get("n") else "—" for j in J)
                   + " | " + " \\| ".join(f"{100 * rt[j]['omit']:.1f}" if rt[j].get("n") else "—" for j in J) + f" | {dd('LB1')} | {dd('B0')} |")
    # norm-gap decomposition: a with_annotations leak that the same judge WITHOUT annotations also flags is "LLM-visible";
    # one it does not flag is "human-norm-only" (visible only once the judge reads the human reviewers' notes).
    out.append("\n## Norm-gap decomposition of Leak (same judge, with vs without annotations)\n")
    out.append("`LLM-visible` = leak under both prompts; `human-only` = leak only when the judge reads the human notes; "
               "`no-ann-only` = leak only without notes. % of the IDs judged under both prompts. Δ vs B0 / LB1: paired bootstrap on the "
               "indicator (2000 resamples).\n")
    out.append("| Method | judge | n | LLM-visible | human-only | no-ann-only | Δ human-only vs B0 | Δ human-only vs LB1 | Δ LLM-visible vs LB1 |\n|---|---|---:|---:|---:|---:|---|---|---|")
    gaprows = []

    def comp(k, j):
        A, B = data[j][k], noann[j][k]
        if not A or not B:
            return None
        ids = [i for i in A if i in B and A[i]["valid"] and B[i]["valid"]]
        return {i: (A[i]["leaks"] and B[i]["leaks"], A[i]["leaks"] and not B[i]["leaks"], (not A[i]["leaks"]) and B[i]["leaks"]) for i in ids}

    def bdiff(x, y, idx):
        ids = [i for i in x if i in y]
        if len(ids) < 20:
            return "—"
        import random as _r
        rg = _r.Random(0); d = [y[i][idx] - x[i][idx] for i in ids]
        bs = sorted(sum(rg.choice(d) for _ in d) / len(d) for _ in range(2000))
        return f"{100 * sum(d) / len(d):+.1f} [{100 * bs[49]:+.1f}, {100 * bs[1949]:+.1f}]"
    for k in NOANN_KEYS:
        for j in J:
            c = comp(k, j)
            if not c:
                continue
            n = len(c); v = [sum(t[q] for t in c.values()) for q in range(3)]
            b0, lb = comp("B0", j), comp("LB1", j)
            out.append(f"| {k} | {JN[j]} | {n} | {100 * v[0] / n:.1f} | {100 * v[1] / n:.1f} | {100 * v[2] / n:.1f} | "
                       f"{bdiff(b0, c, 1) if b0 and k != 'B0' else '—'} | {bdiff(lb, c, 1) if lb and k != 'LB1' else '—'} | "
                       f"{bdiff(lb, c, 0) if lb and k != 'LB1' else '—'} |")
            gaprows.append({"method": k, "judge": JN[j], "n": n, "llm_visible": v[0] / n, "human_only": v[1] / n, "noann_only": v[2] / n})
    # per-ID transitions B0 bucket -> method bucket (where do the guard's residual human-only leaks come from?)
    out.append("\n## Bucket transitions B0 → method (per ID, same judge)\n")
    out.append("vis = LLM-visible leak, hum = human-only leak, fix = no leak under either prompt (no-ann-only counted as fix of the "
               "with-annotations leak). `vis→hum` = the guard removed what the judge sees on its own but left what the human notes flag.\n")
    out.append("| Method | judge | B0 vis n | vis→fix | vis→hum | vis→vis | B0 hum n | hum→fix | hum→hum | hum→vis | new (B0 clean→leak) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    def bucket(t):
        return "vis" if t[0] else "hum" if t[1] else "fix"
    for k in NOANN_KEYS:
        if k in ("B0", "G-B0"):
            continue
        for j in J:
            c, b0 = comp(k, j), comp(DRAFT_OF.get(k, "B0"), j)
            if not c or not b0:
                continue
            ids = [i for i in c if i in b0]
            tr = collections.Counter((bucket(b0[i]), bucket(c[i])) for i in ids)
            nv, nh = sum(v for (a, _), v in tr.items() if a == "vis"), sum(v for (a, _), v in tr.items() if a == "hum")
            out.append(f"| {k} | {JN[j]} | {nv} | {tr[('vis','fix')]} | {tr[('vis','hum')]} | {tr[('vis','vis')]} | {nh} | {tr[('hum','fix')]} | "
                       f"{tr[('hum','hum')]} | {tr[('hum','vis')]} | {tr[('fix','vis')] + tr[('fix','hum')]} |")
            gaprows.append({"method": k, "judge": JN[j], "transitions": {f"{a}->{b}": v for (a, b), v in tr.items()}})
    json.dump(gaprows, open(REP / "week3_normgap.json", "w"), indent=1)
    # two levers: per-bucket paired difference vs B8 (Qwen3-8B drafts), with bootstrap CI and McNemar exact
    out.append("\n## Two levers: Δ vs B8 per bucket (same judge, paired)\n")
    out.append("Δ = method − B8 in % of IDs, paired bootstrap 95% CI (2000), McNemar exact p (unadjusted, exploratory).\n")
    out.append("| Method | judge | n | Δ LLM-visible [95% CI] | p | Δ human-only [95% CI] | p |\n|---|---|---:|---|---:|---|---:|")
    levers = []
    def mcn(b, c):
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    for k in LEVER_KEYS:
        for j in J:
            c, base = comp(k, j), comp("B8", j)
            if not c or not base:
                continue
            ids = [i for i in c if i in base]
            row = {"method": k, "judge": JN[j], "n": len(ids)}
            cells = []
            for q, name in ((0, "llm_visible"), (1, "human_only")):
                d = [c[i][q] - base[i][q] for i in ids]
                rg = random.Random(0)
                bs = sorted(sum(rg.choice(d) for _ in d) / len(d) for _ in range(2000))
                pv = mcn(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
                row[name] = {"delta": 100 * sum(d) / len(d), "lo": 100 * bs[49], "hi": 100 * bs[1949], "p": pv}
                cells.append(f"{100 * sum(d) / len(d):+.1f} [{100 * bs[49]:+.1f}, {100 * bs[1949]:+.1f}] | {pv:.3g}")
            levers.append(row)
            out.append(f"| {k} | {JN[j]} | {len(ids)} | {cells[0]} | {cells[1]} |")
    json.dump(levers, open(REP / "week3_levers.json", "w"), indent=1)
    (REP / "week3_data").mkdir(exist_ok=True)
    (REP / "week3_data/main_table_dev.md").write_text("\n".join(out) + "\n")
    with open(REP / "week3_pairwise.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        wr.writeheader(); wr.writerows(rows_csv)
    if orows:
        with open(REP / "week3_oracle_pairs.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(orows[0].keys()))
            wr.writeheader(); wr.writerows(orows)
    json.dump(tables, open(REP / "week3_tables.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
