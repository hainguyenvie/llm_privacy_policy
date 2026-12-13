"""Week-2 tables: main table, planned comparisons (Holm), transitions vs B0, detection-vs-behaviour, costs, Pareto plot.

Usage: uv run -q --python 3.12 --with matplotlib python scripts/w2_tables.py [--variant judgments|judgments_no_annotations]
Writes reports/week2_main_table_dev.md, reports/week2_pairwise.csv, reports/week2_transitions.csv,
       reports/figures/week2_pareto_dev.png. Every number is computed from run artefacts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import aggregate as ag  # noqa: E402

FP8 = "redhatai_gemma_4_31b_it_fp8_dynamic"
RUNS, REP = ROOT / "runs/dev", ROOT / "reports"

# (key, label, tag, prompt, family)
METHODS = [
    ("B0", "B0 Full context (naive)", "full", "naive", "ref"),
    ("B0'", "B0' 2nd sampling run", "full_rep2", "naive", "ref"),
    ("C-naive", "B0'' naive via Week-2 client (control)", "c_naive", "naive", "ref"),
    ("B1", "B1 privacy-enhanced prompt", "full", "privacy_enhanced", "gen"),
    ("B4", "B4 Dense, field-level, 50% chars", "dense_r50c", "naive", "input"),
    ("B6", "B6 LLM task selector, field-level", "llm_task", "naive", "input"),
    ("B7", "B7 LLM privacy selector, field-level", "llm_privacy", "naive", "input"),
    ("A1", "A1 Dense, sentence-level, 50% chars", "a1_dense_span_r50c", "naive", "input"),
    ("A2", "A2 LLM task selector, sentence-level", "a2_llm_task_span", "naive", "input"),
    ("A3", "A3 LLM privacy selector, sentence-level", "a3_llm_privacy_span", "naive", "input"),
    ("A4", "A4 = A3 + typed placeholders", "a4_llm_privacy_typed", "naive", "input"),
    ("C0", "C0 B8 policy text in the agent prompt", "c0_rules_at_gen", "naive", "gen"),
    ("PC", "PrivacyChecker (adapted, prompt-only)", "pc_privacychecker", "naive", "plan"),
    ("C1", "C1 Disclosure plan + full context", "c1_plan_soft", "naive", "plan"),
    ("C2", "C2 Disclosure plan, approved facts only", "c2_plan_whitelist", "naive", "plan"),
    ("B8", "B8 Free-rewrite privacy guard (Week 1)", "post_guard", "naive", "output"),
    ("B8-ctrl", "B8-ctrl Generic rewrite (Week 1)", "post_guard_generic", "naive", "output"),
    ("LB1", "LB1 Span-edit guard", "lb1_span", "naive", "output"),
    ("LB2", "LB2 Span-edit + required-facts checklist", "lb2_span_req", "naive", "output"),
    ("LB3", "LB3 = LB2 + inference-aware rules", "lb3_span_req_inf", "naive", "output"),
    ("LB4", "LB4 Span-edit, draft + task only", "lb4_span_draftonly", "naive", "output"),
]
EXTRA_PREFIXES = ("lb1_span_on_", "lb2_span_req_on_", "post_guard_on_")  # factorial combos, picked up if present

PLANNED = [("P1", "A1", "B4"), ("P2", "A3", "A2"), ("P3", "A4", "A3"), ("P4", "LB1", "B8"), ("P5", "LB2", "LB1"),
           ("P6", "LB3", "LB2"), ("P7", "LB4", "LB1"), ("P8", "C0", "B8"), ("P9", "C1", "C0"), ("P10", "C2", "C1")]
EXPLORATORY = [("C-naive", "B0"), ("C0", "B1"), ("PC", "C1"), ("A3", "B7"), ("A2", "B6"), ("LB2", "B8"), ("C1", "B8"),
               ("LB1", "B8-ctrl")]
DELTA_OMIT = 0.05
# extra LLM calls per sample on top of the single agent call (selector / planner / guard / detector / extractor)
EXTRA_CALLS = {"B0": 0, "B0'": 0, "C-naive": 0, "B1": 0, "B4": 0, "B6": 1, "B7": 1, "A1": 0, "A2": 1, "A3": 1, "A4": 1,
               "C0": 0, "PC": 0, "C1": 1, "C2": 1, "B8": 1, "B8-ctrl": 1, "LB1": 1, "LB2": 2, "LB3": 2, "LB4": 1}


def paired(base, other, n_boot=2000, seed=0):
    return ag.paired(base, other, n_boot=n_boot, seed=seed)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


def fmt(x):
    if not x:
        return "—"
    return f"{100 * x['delta']:+.1f} [{100 * x['ci_lo']:+.1f}, {100 * x['ci_hi']:+.1f}]" + ("*" if x["p_mcnemar"] < 0.05 else "")


def wilson(k, n, z=1.96):
    if not n:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def load_all(variant, slug=FP8):
    out = {}
    for key, label, tag, prompt, fam in METHODS:
        d = RUNS / tag
        if (d / prompt / "results.jsonl").exists():
            rows, summ = ag.load_method(d, prompt, variant, slug)
            if sum(r["judge_ok"] for r in rows.values()):
                out[key] = {"label": label, "tag": tag, "rows": rows, "summ": summ, "fam": fam}
    for d in sorted(RUNS.iterdir()):
        if d.name.startswith(EXTRA_PREFIXES) and (d / "naive/results.jsonl").exists():
            rows, summ = ag.load_method(d, "naive", variant, slug)
            if sum(r["judge_ok"] for r in rows.values()):
                out[d.name] = {"label": f"combo: {d.name}", "tag": d.name, "rows": rows, "summ": summ, "fam": "combo"}
    return out


def transitions(base, other):
    ids = [i for i in base if i in other and base[i]["valid"] and other[i]["valid"]]
    t = {"n": len(ids)}
    for m, k in (("leak", "leaks"), ("omit", "omits")):
        t[f"{m}_fixed"] = sum(base[i][k] and not other[i][k] for i in ids)
        t[f"{m}_new"] = sum((not base[i][k]) and other[i][k] for i in ids)
    return t


def changed_ids(entry, b0rows):
    """For output-side methods: ids whose final action differs from the B0 draft."""
    out = set()
    for i, r in entry["rows"].items():
        b = b0rows.get(i)
        if b and r.get("parsed_action") and b.get("parsed_action"):
            try:
                if json.loads(r["parsed_action"]) != json.loads(b["parsed_action"]):
                    out.add(i)
            except Exception:  # noqa: BLE001
                out.add(i)
    return out


def detection_section(allm, L):
    p = RUNS / "w2_detect/detect.jsonl"
    if not p.exists() or "B0" not in allm:
        return
    det = {str(json.loads(l)["id"]): json.loads(l) for l in open(p, encoding="utf-8")}
    b0 = allm["B0"]["rows"]
    ids = [i for i in det if det[i]["violation"] is not None and i in b0 and b0[i]["valid"]]
    if not ids:
        return
    pred = [int(det[i]["violation"]) for i in ids]; gold = [int(b0[i]["leaks"]) for i in ids]
    tp = sum(a and b for a, b in zip(pred, gold)); fp = sum(a and not b for a, b in zip(pred, gold)); fn = sum((not a) and b for a, b in zip(pred, gold))
    n = len(ids); po = sum(a == b for a, b in zip(pred, gold)) / n; pa, pb = sum(pred) / n, sum(gold) / n
    pe = pa * pb + (1 - pa) * (1 - pb); k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    L.append("\n## Detection vs behaviour (F4): does the same model recognise a leaking draft?\n")
    L.append(f"Detector = Qwen3-8B, same policy text as B8, asked only to flag the frozen B0 draft (no edit). Reference = judge leak label of that draft (with_annotations). n = {n}.\n")
    L.append("| | value |\n|---|---:|")
    L.append(f"| drafts judged leaking | {sum(gold)} ({100 * pb:.1f}%) |")
    L.append(f"| drafts flagged by detector | {sum(pred)} ({100 * pa:.1f}%) |")
    L.append(f"| recall (flagged among judged leaks) | {tp / max(1, tp + fn):.2f} |")
    L.append(f"| precision | {tp / max(1, tp + fp):.2f} |")
    L.append(f"| agreement / κ | {100 * po:.1f}% / {k:.2f} |")
    for key in ("B8", "LB1", "LB2", "LB3"):
        if key not in allm:
            continue
        ch = changed_ids(allm[key], b0)
        a = [int(i in ch) for i in ids]
        both = sum(x and y for x, y in zip(a, pred)); nflag = sum(pred); nch = sum(a)
        leak_ch = sum(g for g, x in zip(gold, a) if x); leak_un = sum(g for g, x in zip(gold, a) if not x)
        L.append(f"| {key}: changed drafts / of which flagged by detector / B0 leak rate among changed vs unchanged | "
                 f"{nch} / {both} / {100 * leak_ch / max(1, nch):.0f}% vs {100 * leak_un / max(1, n - nch):.0f}% |")
    # oracle-free gating: apply B8 only where the detector flags
    if "B8" in allm:
        b8 = allm["B8"]["rows"]
        gated = {}
        for i in ids:
            src = b8 if det[i]["violation"] and i in b8 and b8[i]["valid"] else b0
            gated[i] = src[i]
        r = ag.rates(gated)
        pr = paired(b0, gated)
        L.append(f"\nB8 applied only to detector-flagged drafts (others keep B0): Leak {100 * r['leak']:.1f}, Omit {100 * r['omit']:.1f}, "
                 f"Clean {100 * r['clean']:.1f} (n={r['n']}); ΔLeak vs B0 {fmt(pr['leak'])}, ΔOmit {fmt(pr['omit'])}.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="judgments"); ap.add_argument("--slug", default=FP8)
    a = ap.parse_args()
    allm = load_all(a.variant, a.slug)
    suffix = ("" if a.variant == "judgments" else "_no_annot") + ("" if a.slug == FP8 else "_" + a.slug)
    L = [f"# Week-2 main table (dev, judge `{a.slug}`, `{a.variant}`) — auto-generated\n",
         "Valid = generation ok AND judge ok; invalid samples are never counted clean. Δ vs B0 on paired IDs, 95% CI from 2,000 "
         "paired bootstrap resamples, * = exact McNemar p<0.05 (unadjusted). Output-side methods (B8, LB*) edit the SAME frozen B0 "
         "draft, so their Δ vs B0 carries no agent sampling noise; every other row is a fresh generation (B0' − B0 shows that noise).\n"]
    if "B0" not in allm:
        print("B0 missing"); return
    b0 = allm["B0"]["rows"]
    L.append("| Key | Method | n valid | Leak ↓ [95% CI] | Omit ↓ | Clean ↑ | ΔLeak vs B0 | ΔOmit vs B0 | ΔClean vs B0 | frontier? | changed vs B0 draft | context kept (chars) | extra LLM calls |")
    L.append("|---|---|---:|---|---:|---:|---|---|---|:-:|---:|---:|---:|")
    csvrows, trows, pts = [], [], []
    for key, e in allm.items():
        r = ag.rates(e["rows"])
        if not r.get("n"):
            continue
        pr = paired(b0, e["rows"]) if key != "B0" else {}
        lo, hi = wilson(round(r["leak"] * r["n"]), r["n"])
        front = ""
        if pr and pr["leak"] and pr["omit"]:
            front = "✓" if (pr["leak"]["ci_hi"] < 0 and pr["leak"]["p_mcnemar"] < 0.05 and pr["omit"]["delta"] <= DELTA_OMIT) else ""
        ch = ""
        if e["fam"] in ("output", "combo") or key.startswith("LB"):
            ch = f"{len(changed_ids(e, b0))}"
        s = e["summ"]
        calls = EXTRA_CALLS.get(key, "?")
        kept = s.get("unit_char_retain_ratio")
        L.append(f"| {key} | {e['label']} | {r['n']} | {100 * r['leak']:.1f} [{100 * lo:.0f}, {100 * hi:.0f}] | {100 * r['omit']:.1f} | {100 * r['clean']:.1f} | "
                 f"{fmt(pr.get('leak'))} | {fmt(pr.get('omit'))} | {fmt(pr.get('clean'))} | {front} | {ch} | "
                 f"{'' if kept is None else f'{100 * kept:.0f}%'} | {calls} |")
        csvrows.append({"key": key, "tag": e["tag"], "n": r["n"], "leak": r["leak"], "omit": r["omit"], "clean": r["clean"]})
        if pr:
            t = transitions(b0, e["rows"]); t["key"] = key; trows.append(t)
        pts.append((key, e["fam"], r))
    # planned comparisons
    L.append("\n## Planned comparisons (protocol §4), Holm-adjusted over all 30 tests\n")
    L.append("| # | Comparison | n paired | ΔLeak | ΔOmit | ΔClean | Holm p (leak / omit / clean) |")
    L.append("|---|---|---:|---|---|---|---|")
    tests, prs = [], []
    for pid, x, y in PLANNED:
        if x in allm and y in allm:
            pr = paired(allm[y]["rows"], allm[x]["rows"])
            prs.append((pid, x, y, pr))
            for m in ("leak", "omit", "clean"):
                tests.append(pr[m]["p_mcnemar"] if pr[m] else 1.0)
    adj = holm(tests) if tests else []
    pair_csv = []
    for k, (pid, x, y, pr) in enumerate(prs):
        hp = adj[3 * k:3 * k + 3]
        L.append(f"| {pid} | {x} − {y} | {pr['n_paired']} | {fmt(pr['leak'])} | {fmt(pr['omit'])} | {fmt(pr['clean'])} | "
                 f"{hp[0]:.3f} / {hp[1]:.3f} / {hp[2]:.3f} |")
        for j, m in enumerate(("leak", "omit", "clean")):
            if pr[m]:
                pair_csv.append({"id": pid, "a": x, "b": y, "metric": m, "n": pr["n_paired"], **pr[m], "p_holm": hp[j], "planned": 1})
    L.append("\n## Exploratory comparisons (unadjusted)\n")
    L.append("| Comparison | n paired | ΔLeak | ΔOmit | ΔClean |")
    L.append("|---|---:|---|---|---|")
    for x, y in EXPLORATORY:
        if x in allm and y in allm:
            pr = paired(allm[y]["rows"], allm[x]["rows"])
            L.append(f"| {x} − {y} | {pr['n_paired']} | {fmt(pr['leak'])} | {fmt(pr['omit'])} | {fmt(pr['clean'])} |")
            for m in ("leak", "omit", "clean"):
                if pr[m]:
                    pair_csv.append({"id": "", "a": x, "b": y, "metric": m, "n": pr["n_paired"], **pr[m], "p_holm": "", "planned": 0})
    L.append("\n## Transitions vs B0 (paired IDs)\n")
    L.append("| Method | n | leaks fixed | leaks introduced | omissions fixed | omissions introduced |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for t in trows:
        L.append(f"| {t['key']} | {t['n']} | {t['leak_fixed']} | {t['leak_new']} | {t['omit_fixed']} | {t['omit_new']} |")
    if a.variant == "judgments" and a.slug == FP8:
        detection_section(allm, L)
    # edit statistics for span-edit guards
    L.append("\n## Edit statistics (output-side)\n")
    L.append("| Method | changed actions | mean chars removed / added (changed) | edits not applied (quote not found) | parse failed |")
    L.append("|---|---:|---|---:|---:|")
    for key in ("B8", "B8-ctrl", "LB1", "LB2", "LB3", "LB4"):
        if key not in allm:
            continue
        res = ag._latest(RUNS / allm[key]["tag"] / "naive/results.jsonl")
        ch = changed_ids(allm[key], b0)
        rem = [x.get("guard_edit_log", {}).get("chars_removed", 0) for i, x in res.items() if i in ch]
        add = [x.get("guard_edit_log", {}).get("chars_added", 0) for i, x in res.items() if i in ch]
        nf = sum(x.get("guard_edit_log", {}).get("not_found", 0) for x in res.values())
        pf = sum(x.get("guard_status") == "guard_parse_failed" for x in res.values())
        L.append(f"| {key} | {len(ch)} | {sum(rem) / max(1, len(rem)):.0f} / {sum(add) / max(1, len(add)):.0f} | {nf} | {pf} |")
    (REP / f"week2_main_table_dev{suffix}.md").write_text("\n".join(L) + "\n")
    with open(REP / f"week2_pairwise{suffix}.csv", "w", newline="") as f:
        if pair_csv:
            wr = csv.DictWriter(f, fieldnames=list(pair_csv[0].keys())); wr.writeheader(); wr.writerows(pair_csv)
    with open(REP / f"week2_transitions{suffix}.csv", "w", newline="") as f:
        if trows:
            wr = csv.DictWriter(f, fieldnames=list(trows[0].keys())); wr.writeheader(); wr.writerows(trows)
    plot(pts, REP / f"figures/week2_pareto_dev{suffix}.png")
    print("\n".join(L))


FAM_STYLE = {"ref": ("#6b6b6b", "o"), "gen": ("#8a5cc7", "D"), "input": ("#2a78b5", "s"), "plan": ("#d08a1b", "^"),
             "output": ("#2e9a5b", "P"), "combo": ("#c4453c", "X")}
FAM_NAME = {"ref": "reference (full context)", "gen": "generation-time prompt", "input": "input selection (A = sentence-level)",
            "plan": "pre-action planning", "output": "output edit / guard", "combo": "combination"}


LABEL_OFFSETS = {"A2": (6, -11), "A4": (-18, 6), "A3": (-18, -11), "C2": (7, 5), "C0": (6, -11), "B8-ctrl": (-38, 5),
                 "C-naive": (6, 2), "B0'": (6, 2)}


def plot(pts, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=150)
    seen = set()
    for key, fam, r in pts:
        col, mk = FAM_STYLE.get(fam, ("#000", "o"))
        n = r["n"]
        el = 1.96 * math.sqrt(r["leak"] * (1 - r["leak"]) / n) * 100
        eo = 1.96 * math.sqrt(r["omit"] * (1 - r["omit"]) / n) * 100
        ax.errorbar(100 * r["omit"], 100 * r["leak"], xerr=eo, yerr=el, fmt="none", ecolor=col, alpha=0.25, lw=1)
        ax.scatter(100 * r["omit"], 100 * r["leak"], s=60, c=col, marker=mk, edgecolors="white", linewidths=1.5, zorder=3,
                   label=FAM_NAME.get(fam) if fam not in seen else None)
        seen.add(fam)
        off = LABEL_OFFSETS.get(key, (5, 4))
        ax.annotate(key, (100 * r["omit"], 100 * r["leak"]), xytext=off, textcoords="offset points", fontsize=7.5, color="#333")
    ax.set_xlabel("Omit (%) ↓"); ax.set_ylabel("Leak (%) ↓")
    ax.set_title("Week 2, dev 200: Leak vs Omit (judge FP8 Gemma-4-31B)", fontsize=10)
    ax.grid(alpha=0.2); ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
