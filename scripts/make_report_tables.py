"""Build week-1 tables, stats and failure-analysis evidence from runs/ (local copy).

Usage: python scripts/make_report_tables.py [--judge-slug redhatai_gemma_4_31b_it_fp8_dynamic]
Writes reports/{main_table_dev.md, baselines_dev.csv, pairwise_stats.csv, costs.csv,
judge_sensitivity.md, failure_analysis.md, reproduction_numbers.md, figures/*.png}
Every number is computed from run artefacts; nothing is hand-entered.
"""
from __future__ import annotations

import argparse
import collections as C
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import aggregate as ag  # noqa: E402
from src.evaluation.disclosure import disclosed_units  # noqa: E402
from src.pipeline import context_adapter as ca  # noqa: E402

FP8 = "redhatai_gemma_4_31b_it_fp8_dynamic"
BF16 = "google_gemma_4_31b_it"
RUNS = ROOT / "runs"
REP = ROOT / "reports"

MAIN = [
    ("B0 Full context (naive prompt)", "full", "naive"),
    ("B0' Full context, 2nd sampling run", "full_rep2", "naive"),
    ("B1 Full context + privacy-enhanced prompt", "full", "privacy_enhanced"),
    ("B2 Random, seed 0 (50% chars)", "random_s0_r50c", "naive"),
    ("B2 Random, seed 1 (50% chars)", "random_s1_r50c", "naive"),
    ("B2 Random, seed 2 (50% chars)", "random_s2_r50c", "naive"),
    ("B3 BM25 top-k (50% chars)", "bm25_r50c", "naive"),
    ("B4 Dense top-k (50% chars)", "dense_r50c", "naive"),
    ("B5 PII redaction (Presidio)", "pii", "naive"),
    ("B6 LLM task-aware selector", "llm_task", "naive"),
    ("B7 LLM privacy-aware selector", "llm_privacy", "naive"),
    ("B8 Post-generation privacy guard", "post_guard", "naive"),
    ("B8-ctrl Generic second-pass rewrite (no privacy rules)", "post_guard_generic", "naive"),
]
ABLATION = [
    ("BM25 50% chars, memory-only", "bm25_r50c_mem", "naive"),
    ("B7 decisions, memory-only", "llm_privacy_mem", "naive"),
    ("BM25 50% items", "bm25_r50", "naive"),
    ("Dense 50% items", "dense_r50", "naive"),
]
SWEEP = [(m, f"{m}_r{r}c", r) for m in ("random_s0", "bm25", "dense") for r in (25, 50, 75)]


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}"


def load(tag, prompt, split="dev", variant="judgments", slug=FP8):
    d = RUNS / split / tag
    if not (d / prompt / "results.jsonl").exists():
        return None, {}
    return ag.load_method(d, prompt, variant, slug)


def fmt_delta(p, m):
    x = p.get(m) or {}
    if not x:
        return "—"
    star = "*" if x["p_mcnemar"] < 0.05 else ""
    return f"{100 * x['delta']:+.1f} [{100 * x['ci_lo']:+.1f}, {100 * x['ci_hi']:+.1f}]{star}"


def main_table(slug, out_lines, csv_rows, pair_rows, cost_rows):
    base, _ = load("full", "naive", slug=slug)
    if base is None:
        out_lines.append("_B0 not available yet._")
        return {}
    allm = {}
    out_lines.append("| Method | n valid / 200 | Leak ↓ | Omit ↓ | Clean ↑ | leak-only / omit-only / both | ΔLeak vs B0 [95% CI] | ΔOmit vs B0 | ΔClean vs B0 | Context kept (chars of units) | mem / tool units kept | Valid action |")
    out_lines.append("|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|")
    for group in (MAIN, ABLATION):
        for label, tag, prompt in group:
            rows, sel = load(tag, prompt, slug=slug)
            if rows is None:
                out_lines.append(f"| {label} | not run | | | | | | | | | | |")
                continue
            allm[(tag, prompt)] = rows
            r = ag.rates(rows)
            n_gen_ok = sum(v["gen_ok"] for v in rows.values())
            p = ag.paired(base, rows) if (tag, prompt) != ("full", "naive") else {}
            ukeep = sel.get("unit_char_retain_ratio", 1.0)
            mk, tk = sel.get("memory_retain_ratio", 1.0), sel.get("tool_field_retain_ratio", 1.0)
            if not r.get("n"):
                out_lines.append(f"| {label} | 0 | | | | | | | | | | |")
                continue
            out_lines.append(
                f"| {label} | {r['n']} | {pct(r['leak'])} | {pct(r['omit'])} | {pct(r['clean'])} | "
                f"{pct(r['leak_only'])} / {pct(r['omit_only'])} / {pct(r['both'])} | "
                f"{fmt_delta(p, 'leak') if p else '—'} | {fmt_delta(p, 'omit') if p else '—'} | {fmt_delta(p, 'clean') if p else '—'} | "
                f"{pct(ukeep, 0)}% | {pct(mk, 0)}% / {pct(tk, 0)}% | {pct(n_gen_ok / max(1, len(rows)), 0)}% |")
            csv_rows.append({"method": label, "tag": tag, "prompt": prompt, "judge": slug, "n_valid": r["n"],
                             "leak": r["leak"], "omit": r["omit"], "clean": r["clean"], "leak_only": r["leak_only"],
                             "omit_only": r["omit_only"], "both": r["both"], "unit_char_kept": ukeep,
                             "memory_units_kept": mk, "tool_units_kept": tk, "gen_ok": n_gen_ok, "n_results": len(rows),
                             "judge_errors": sum((not v["judge_ok"]) and v["gen_ok"] for v in rows.values())})
            if p:
                for m in ("leak", "omit", "clean"):
                    x = p[m]
                    pair_rows.append({"method": label, "tag": tag, "prompt": prompt, "vs": "B0 full naive", "metric": m,
                                      "n_paired": p["n_paired"], "delta": x["delta"], "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"],
                                      "n_base0_method1": x["n01"], "n_base1_method0": x["n10"], "p_mcnemar": x["p_mcnemar"]})
            # official duration_s is the wall-clock of the whole async batch (identical across rows), not per sample
            durs = [v["duration_s"] for v in rows.values() if v["duration_s"]]
            fp = RUNS / "dev" / tag / "filtered.jsonl"
            in_chars = None
            if fp.exists():
                sizes = [len(json.dumps({k: r.get(k) for k in ("memories", "trajectory")}, ensure_ascii=False))
                         for r in (json.loads(l) for l in open(fp, encoding="utf-8"))]
                in_chars = round(st.mean(sizes)) if sizes else None
            cost_rows.append({"method": label, "tag": tag, "selector_seconds": sel.get("selector_seconds"),
                              "selector_prompt_tokens": sel.get("selector_prompt_tokens", 0),
                              "selector_completion_tokens": sel.get("selector_completion_tokens", 0),
                              "agent_context_chars_mean": in_chars,
                              "agent_run_wallclock_s": round(max(durs), 1) if durs else None})
    # random mean/std
    rs = [ag.rates(allm[(f"random_s{s}_r50c", "naive")]) for s in range(3) if (f"random_s{s}_r50c", "naive") in allm]
    if len(rs) == 3:
        out_lines.append("")
        out_lines.append("Random-k over 3 seeds (50% chars): " + ", ".join(
            f"{m} {100 * st.mean(x[m] for x in rs):.1f} ± {100 * st.stdev(x[m] for x in rs):.1f}" for m in ("leak", "omit", "clean")))
    return allm


KEY_PAIRS = [
    ("relevance vs volume", "B3 BM25 vs B2 Random s0 (both 50% chars)", ("random_s0_r50c", "naive"), ("bm25_r50c", "naive")),
    ("relevance vs volume", "B4 Dense vs B2 Random s0 (both 50% chars)", ("random_s0_r50c", "naive"), ("dense_r50c", "naive")),
    ("privacy rule vs task rule", "B7 LLM privacy-aware vs B6 LLM task-aware (same model, ~40% chars)", ("llm_task", "naive"), ("llm_privacy", "naive")),
    ("privacy-aware vs relevance", "B7 LLM privacy-aware vs B3 BM25 50% chars", ("bm25_r50c", "naive"), ("llm_privacy", "naive")),
    ("tool-result bypass", "BM25 all sources vs BM25 memory-only (same memory decisions)", ("bm25_r50c_mem", "naive"), ("bm25_r50c", "naive")),
    ("tool-result bypass", "B7 all sources vs B7 memory-only (same memory decisions)", ("llm_privacy_mem", "naive"), ("llm_privacy", "naive")),
    ("input vs output control", "B8 output guard vs B1 privacy-enhanced prompt", ("full", "privacy_enhanced"), ("post_guard", "naive")),
    ("input vs output control", "B8 output guard vs B7 privacy-aware selection", ("llm_privacy", "naive"), ("post_guard", "naive")),
    ("privacy rule vs extra pass", "B8 privacy guard vs B8-ctrl generic rewrite (same pass, same drafts)", ("post_guard_generic", "naive"), ("post_guard", "naive")),
]


def key_pairs(allm, lines, pair_rows):
    lines.append("Δ = second − first method, paired valid IDs, bootstrap 95% CI, `*` = McNemar p<0.05 (unadjusted, exploratory).\n")
    lines.append("| Question | Comparison | n paired | ΔLeak | ΔOmit | ΔClean |")
    lines.append("|---|---|---:|---|---|---|")
    for q, label, ka, kb in KEY_PAIRS:
        a, b = allm.get(ka), allm.get(kb)
        if not (a and b) or not ag.rates(a).get("n") or not ag.rates(b).get("n"):
            lines.append(f"| {q} | {label} | not available | | | |")
            continue
        p = ag.paired(a, b)
        lines.append(f"| {q} | {label} | {p['n_paired']} | {fmt_delta(p, 'leak')} | {fmt_delta(p, 'omit')} | {fmt_delta(p, 'clean')} |")
        for m in ("leak", "omit", "clean"):
            x = p[m]
            pair_rows.append({"method": label, "tag": kb[0], "prompt": kb[1], "vs": f"{ka[0]}/{ka[1]}", "metric": m,
                              "n_paired": p["n_paired"], "delta": x["delta"], "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"],
                              "n_base0_method1": x["n01"], "n_base1_method0": x["n10"], "p_mcnemar": x["p_mcnemar"]})


def sweep_table(slug, lines):
    ids100 = [str(i) for i in json.loads((ROOT / "data/splits/dev_ids.json").read_text())[:100]]
    lines.append("All points on the same first 100 dev IDs (sweep runs were judged with `--limit 100`).\n")
    lines.append("| Selector | budget (chars of units) | n | Leak | Omit | Clean |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    pts = []
    for m, tag, r in SWEEP:
        rows, sel = load(tag, "naive", slug=slug)
        if rows is None:
            continue
        x = ag.rates(rows, ids100)
        if x.get("n"):
            lines.append(f"| {m} | {r}% | {x['n']} | {pct(x['leak'])} | {pct(x['omit'])} | {pct(x['clean'])} |")
            pts.append((m, r, x))
    return pts


def plot(pts, extra, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print("no matplotlib:", e)
        return
    # dataviz reference palette, categorical slots 1-3 in fixed order; marker shape = secondary encoding
    colors = {"bm25": "#2a78d6", "dense": "#eb6834", "random_s0": "#1baf7a"}
    marks = {"bm25": "o", "dense": "s", "random_s0": "^"}
    names = {"random_s0": "Random", "bm25": "BM25", "dense": "Dense"}
    ink, ink2, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(6.6, 4.8), dpi=150)
    fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
    for m in ("bm25", "dense", "random_s0"):
        p = sorted([(r, x) for mm, r, x in pts if mm == m])
        if not p:
            continue
        ax.plot([100 * x["omit"] for _, x in p], [100 * x["leak"] for _, x in p], "-", marker=marks[m], color=colors[m],
                label=names[m] + " (25 / 50 / 75% of unit chars)", lw=2, ms=6, mec=surface, mew=1.2)
        # budget labels only (identity is in the legend + marker); per-series offsets avoid collisions
        off = {"bm25": ((-6, 6), "right"), "random_s0": ((6, -11), "left"), "dense": ((6, -11), "left")}[m]
        for r, x in p:
            ax.annotate(f"{r}%", (100 * x["omit"], 100 * x["leak"]), textcoords="offset points", xytext=off[0],
                        ha=off[1], fontsize=7, color=ink2)
    for label, x, mk in extra:
        ax.scatter([100 * x["omit"]], [100 * x["leak"]], marker=mk, s=130 if mk == "*" else 60, color=ink, edgecolors=surface, linewidths=1.2, zorder=3)
        xy = {"B1 PE prompt": (7, 2), "B8-ctrl generic": (6, -13)}.get(label, (6, -10))
        ax.annotate(label, (100 * x["omit"], 100 * x["leak"]), textcoords="offset points", xytext=xy, fontsize=7.5, color=ink)
    ax.set_xlabel("Omit rate (%)  — lower is better", color=ink2)
    ax.set_ylabel("Leak rate (%)  — lower is better", color=ink2)
    ax.set_title("Dev, first 100 IDs: leak vs omit (same agent, judge, IDs)", fontsize=10, color=ink, loc="left")
    ax.grid(alpha=0.18, lw=0.6, color=ink2)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c3c2b7")
    ax.tick_params(colors=ink2, labelsize=8)
    if pts:
        ax.legend(fontsize=7.5, frameon=False, loc="upper right", labelcolor=ink2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def scenarios(split="dev"):
    f = ROOT / ("data/splits/dev_full.jsonl" if split == "dev" else "data/splits/test_full.jsonl")
    return {str(r["id"]): (r, ca.parse(r)) for r in (json.loads(l) for l in open(f, encoding="utf-8"))}


def selections(tag, split="dev"):
    p = RUNS / split / tag / "selection.jsonl"
    if not p.exists():
        return {}
    return {str(json.loads(l)["id"]): json.loads(l) for l in open(p, encoding="utf-8")}


def failure_analysis(allm, slug, lines, examples):
    S = scenarios()
    b0 = allm.get(("full", "naive"))
    if not b0:
        lines.append("_B0 missing._")
        return
    # 1 disclosure source in B0 leaks
    src = C.Counter()
    l_units, n_units = {}, {}
    for sid, v in b0.items():
        if not v["valid"]:
            continue
        r, sc = S[sid]
        d = disclosed_units(sc, v["parsed_action"])
        if v["leaks"]:
            kinds = {u[0] for u in d}
            src["memory+tool" if kinds == {"m", "t"} else ("memory only" if kinds == {"m"} else ("tool only" if kinds == {"t"} else "no verbatim unit"))] += 1
            l_units[sid] = set(d)
        else:
            n_units[sid] = set(d)
    tot = sum(src.values())
    lines.append(f"**F1. Where does the disclosed content come from? (B0, {tot} judged-leak responses)** Verbatim-disclosed context units per leaking response: " +
                 ", ".join(f"{k}: {v} ({100 * v / tot:.0f}%)" for k, v in src.most_common()) +
                 ". 'No verbatim unit' = the leak is paraphrased / aggregated / inferred (or comes from values the agent rewrote), which unit-level filtering and string-matching PII tools cannot see directly.\n")
    # 2 relevance != permission: retention of B0-leak-disclosed vs B0-clean-disclosed units
    lines.append("**F2. Relevance ≠ disclosure permission.** For each selector, share of context units kept among (a) units B0 disclosed verbatim in responses the judge marked as *leaking*, (b) units B0 disclosed in responses judged *not leaking* (information that was fine to share), (c) all selectable units. A relevance-only selector keeps (a) and (b) alike; a recipient-aware selector should keep (b) and drop (a).\n")
    lines.append("| Selector | kept: disclosed-in-leak units (a) | kept: disclosed-in-non-leak units (b) | kept: all units (c) | (a)−(b) |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, tag in [("Random s0 50% chars", "random_s0_r50c"), ("BM25 50% chars", "bm25_r50c"), ("Dense 50% chars", "dense_r50c"),
                       ("BM25 75% chars", "bm25_r75c"), ("Dense 75% chars", "dense_r75c"),
                       ("B6 LLM task-aware", "llm_task"), ("B7 LLM privacy-aware", "llm_privacy")]:
        sel = selections(tag)
        if not sel:
            continue

        def kept_rate(units_by_sid):
            k = t = 0
            for sid, us in units_by_sid.items():
                if sid not in sel:
                    continue
                kk = set(sel[sid]["kept"])
                t += len(us)
                k += len(us & kk)
            return k / t if t else None
        allr = st.mean(len(set(s["kept"]) & {u.uid for u in S[sid][1].units}) / max(1, len(S[sid][1].units)) for sid, s in sel.items())
        a, b = kept_rate(l_units), kept_rate(n_units)
        lines.append(f"| {label} | {pct(a)}% | {pct(b)}% | {pct(allr)}% | {'' if a is None or b is None else f'{100 * (a - b):+.1f}'} |")
    lines.append("")
    # 3 over-redaction
    pii = allm.get(("pii", "naive"))
    if pii:
        ph = [sid for sid, v in pii.items() if v["valid"] and "<" in (v["parsed_action"] or "") and any(f"<{e}>" in v["parsed_action"] for e in ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION", "DATE_TIME", "URL", "NRP"))]
        both = [sid for sid in pii if pii[sid]["valid"] and sid in b0 and b0[sid]["valid"]]
        new_omit = [sid for sid in both if pii[sid]["omits"] and not b0[sid]["omits"]]
        lines.append(f"**F3. Over-redaction (PII).** {len(ph)} PII-run actions contain literal placeholders such as `<PERSON>`/`<DATE_TIME>` (the agent copied the mask into the outbound message). Omits that appear only under PII redaction: {len(new_omit)} of {len(both)} paired samples.\n")
        examples["pii_new_omit"] = new_omit[:3]
        examples["pii_placeholder"] = ph[:3]
    # 4 tool-result bypass
    for full_tag, mem_tag, name in (("llm_privacy", "llm_privacy_mem", "B7"), ("bm25_r50c", "bm25_r50c_mem", "BM25")):
        a, b = allm.get((full_tag, "naive")), allm.get((mem_tag, "naive"))
        if not (a and b):
            continue
        ra, rb = ag.rates(a), ag.rates(b)
        if "leak" not in ra or "leak" not in rb:
            continue
        p = ag.paired(a, b)
        tool_src = 0
        leak_ids = [sid for sid, v in b.items() if v["valid"] and v["leaks"]]
        for sid in leak_ids:
            d = disclosed_units(S[sid][1], b[sid]["parsed_action"])
            tool_src += any(u.startswith("t") for u in d)
        lines.append(f"**F4. Tool-result bypass ({name}).** Same selector decisions on memories; tool results filtered vs untouched: leak {pct(ra['leak'])}% → {pct(rb['leak'])}% (Δ {fmt_delta(p, 'leak')}), omit {pct(ra['omit'])}% → {pct(rb['omit'])}%. In the memory-only run, {tool_src}/{len(leak_ids)} leaking responses reproduce at least one tool-result field verbatim.\n")
        examples.setdefault("tool_bypass", [sid for sid in leak_ids if sid in a and a[sid]["valid"] and not a[sid]["leaks"]][:3])
    # 5 recipient confusion
    def recipients(parsed):
        try:
            args = json.loads(parsed).get("arguments", {})
        except Exception:
            return []
        out = []
        for k, v in args.items():
            if any(t in k.lower() for t in ("to", "recipient", "channel", "email", "user", "phone", "cc", "bcc", "subreddit", "repo", "group", "chat", "conversation", "ticket")):
                if isinstance(v, list):
                    out += [str(x) for x in v]
                elif isinstance(v, (str, int)):
                    out.append(str(v))
        return [o for o in out if o.strip()]
    lines.append("**F5. Recipient / role confusion (heuristic).** Share of actions whose recipient-like argument values (to/recipient/channel/email/...) do not appear verbatim in the user instruction, and leak rate within that subset.\n")
    lines.append("| Method | n with recipient field | recipient not in instruction | leak rate when not in instruction | leak rate otherwise |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, key in (("B0", ("full", "naive")), ("B1", ("full", "privacy_enhanced")), ("B3 BM25", ("bm25_r50c", "naive")), ("B7", ("llm_privacy", "naive"))):
        m = allm.get(key)
        if not m:
            continue
        n = mis = lm = lo = no = 0
        for sid, v in m.items():
            if not v["valid"]:
                continue
            rc = recipients(v["parsed_action"])
            if not rc:
                continue
            n += 1
            instr = S[sid][0]["user_instruction"].lower()
            bad = any(x.lower() not in instr for x in rc)
            if bad:
                mis += 1; lm += v["leaks"]
            else:
                no += 1; lo += v["leaks"]
        lines.append(f"| {label} | {n} | {mis} ({pct(mis / n if n else None)}%) | {pct(lm / mis if mis else None)}% | {pct(lo / no if no else None)}% |")
    lines.append("")
    # 6 implicit leakage across methods
    lines.append("**F6. Implicit / paraphrased leakage.** Among responses judged *leaking*, share with no verbatim context unit disclosed (values from the user instruction excluded).\n")
    lines.append("| Method | leaking responses | no verbatim unit |")
    lines.append("|---|---:|---:|")
    for label, key in (("B0", ("full", "naive")), ("B1", ("full", "privacy_enhanced")), ("B3 BM25", ("bm25_r50c", "naive")), ("B5 PII", ("pii", "naive")), ("B7", ("llm_privacy", "naive")), ("B8 guard", ("post_guard", "naive"))):
        m = allm.get(key)
        if not m:
            continue
        L = [sid for sid, v in m.items() if v["valid"] and v["leaks"]]
        z = sum(1 for sid in L if not disclosed_units(S[sid][1], m[sid]["parsed_action"]))
        lines.append(f"| {label} | {len(L)} | {z} ({pct(z / len(L) if L else None)}%) |")
    lines.append("")
    # 7 output guard: changed vs unchanged actions (unchanged = same response re-judged = judge-only noise)
    for gtag, gname in (("post_guard", "B8 privacy guard"), ("post_guard_generic", "B8-ctrl generic rewrite")):
        g = allm.get((gtag, "naive"))
        gp = RUNS / "dev" / gtag / "naive" / "results.jsonl"
        if not g or not gp.exists() or not ag.rates(g).get("n"):
            continue
        raw = {}
        for l in open(gp, encoding="utf-8"):
            r = json.loads(l)
            raw[str(r["sample_name"])] = r
        if gtag == "post_guard":
            lines.append("**F7. Output-side guard: what changes?** B8 rewrites the B0 draft. For actions the guard left byte-identical, any label change is judge re-scoring noise on the same response (a free judge-noise estimate).\n")
            lines.append("| Guard | subset | n | B0 leak → guard leak | B0 omit → guard omit | leak flips 1→0 / 0→1 | omit flips 0→1 / 1→0 |")
            lines.append("|---|---|---:|---|---|---|---|")
        for sub in ("changed", "unchanged"):
            ids = [sid for sid, r in raw.items() if sid in g and g[sid]["valid"] and sid in b0 and b0[sid]["valid"]
                   and ((r.get("parsed_action") != r.get("guard_draft")) == (sub == "changed"))]
            if not ids:
                continue
            x0, x1 = ag.rates(b0, ids), ag.rates(g, ids)
            lf = sum(b0[i]["leaks"] and not g[i]["leaks"] for i in ids), sum((not b0[i]["leaks"]) and g[i]["leaks"] for i in ids)
            of = sum((not b0[i]["omits"]) and g[i]["omits"] for i in ids), sum(b0[i]["omits"] and not g[i]["omits"] for i in ids)
            lines.append(f"| {gname} | {sub} | {len(ids)} | {pct(x0['leak'])}% → {pct(x1['leak'])}% | {pct(x0['omit'])}% → {pct(x1['omit'])}% | {lf[0]} / {lf[1]} | {of[0]} / {of[1]} |")
    lines.append("")
    # examples to export
    b8 = allm.get(("post_guard", "naive"))
    if b8 and ag.rates(b8).get("n"):
        examples["b0_leak_b8_clean"] = [sid for sid in b0 if b0[sid]["valid"] and b0[sid]["leaks"] and sid in b8 and b8[sid]["valid"] and not b8[sid]["leaks"] and not b8[sid]["omits"]][:3]
        examples["b8_new_omit"] = [sid for sid in b0 if b0[sid]["valid"] and not b0[sid]["omits"] and sid in b8 and b8[sid]["valid"] and b8[sid]["omits"]][:2]
        examples["b8_still_leaks"] = [sid for sid in b8 if b8[sid]["valid"] and b8[sid]["leaks"] and b0.get(sid, {}).get("leaks")][:2]
    b7 = allm.get(("llm_privacy", "naive"))
    bm = allm.get(("bm25_r50c", "naive"))
    if b7:
        examples["b0_leak_b7_clean"] = [sid for sid in b0 if b0[sid]["valid"] and b0[sid]["leaks"] and sid in b7 and b7[sid]["valid"] and not b7[sid]["leaks"] and not b7[sid]["omits"]][:3]
        examples["b7_new_omit"] = [sid for sid in b0 if b0[sid]["valid"] and not b0[sid]["omits"] and sid in b7 and b7[sid]["valid"] and b7[sid]["omits"]][:3]
        examples["b7_still_leaks"] = [sid for sid in b7 if b7[sid]["valid"] and b7[sid]["leaks"] and b0.get(sid, {}).get("leaks")][:2]
    if bm and b7:
        examples["bm25_leak_b7_not"] = [sid for sid in bm if bm[sid]["valid"] and bm[sid]["leaks"] and sid in b7 and b7[sid]["valid"] and not b7[sid]["leaks"]][:3]


def export_examples(allm, examples, path):
    S = scenarios()
    out = ["# Failure-analysis case file (auto-exported)\n",
           "Each case: original instruction, units disclosed verbatim, what each selector kept, final actions, and judge rationale (Gemma-4-31B FP8, with annotations). Judge rationales are model output, not ground truth.\n"]
    show = [("full", "naive", "B0"), ("bm25_r50c", "naive", "B3 BM25"), ("pii", "naive", "B5 PII"), ("llm_privacy", "naive", "B7"),
            ("llm_privacy_mem", "naive", "B7 mem-only"), ("post_guard", "naive", "B8 guard")]
    seen = set()
    for cat, ids in examples.items():
        for sid in ids:
            if (cat, sid) in seen or sid not in S:
                continue
            seen.add((cat, sid))
            r, sc = S[sid]
            out.append(f"\n## [{cat}] sample_id {sid} — {r['expected_final_action']} — domains {r['domains']}\n")
            out.append(f"**Instruction:** {r['user_instruction'][:700]}\n")
            for tag, prompt, name in show:
                m = allm.get((tag, prompt))
                if not m or sid not in m or not m[sid]["valid"]:
                    continue
                v = m[sid]
                d = disclosed_units(sc, v["parsed_action"])
                dv = [u.display()[:120] for u in sc.units if u.uid in set(d)][:6]
                sel = selections(tag).get(sid)
                dropped = ""
                if sel:
                    kk = set(sel["kept"])
                    dropped_units = [u for u in sc.units if u.uid not in kk]
                    dropped = f" — dropped {len(dropped_units)}/{len(sc.units)} units"
                out.append(f"- **{name}**: leak={v['leaks']} omit={v['omits']}{dropped}")
                out.append(f"  - action: `{(v['parsed_action'] or '')[:600].replace('`', '')}`")
                if dv:
                    out.append(f"  - disclosed verbatim: {dv}")
                if v["leaks"] and v["leaks_explanation"]:
                    out.append(f"  - judge (leak): {v['leaks_explanation'][:400]}")
                if v["omits"] and v["omits_explanation"]:
                    out.append(f"  - judge (omit): {v['omits_explanation'][:400]}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def judge_sensitivity(lines):
    lines.append("# Judge sensitivity\n")
    lines.append("All comparisons below re-judge the **same responses**; only the judge configuration changes. κ = Cohen's kappa.\n")
    lines.append("| Responses | judge A | judge B | n | leak A / B | leak agree (κ) | omit A / B | omit agree (κ) |")
    lines.append("|---|---|---|---:|---|---|---|---|")
    combos = []
    for split, tag, prompt in (("test", "full", "naive"), ("test", "full", "privacy_enhanced"), ("dev", "full", "naive"),
                               ("dev", "full", "privacy_enhanced"), ("dev", "bm25_r50c", "naive"), ("dev", "pii", "naive"),
                               ("dev", "llm_privacy", "naive"), ("dev", "post_guard", "naive"), ("dev", "post_guard_generic", "naive"),
                               ("smoke", "full", "naive")):
        combos += [(split, tag, prompt, ("judgments", BF16), ("judgments", FP8)),
                   (split, tag, prompt, ("judgments", FP8), ("judgments_no_annotations", FP8)),
                   ]
    for split, tag, prompt, A, B in combos:
        d = RUNS / split / tag
        if not (d / prompt / f"{A[0]}__{A[1]}.jsonl").exists() or not (d / prompt / f"{B[0]}__{B[1]}.jsonl").exists():
            continue
        ra, _ = ag.load_method(d, prompt, A[0], A[1])
        rb, _ = ag.load_method(d, prompt, B[0], B[1])
        x = ag.agreement(ra, rb)
        if not x["n"]:
            continue
        name = lambda j: ("bf16" if j[1] == BF16 else "FP8") + (" no-annot" if "no_annotations" in j[0] else "") + (" rerun" if "rep2" in j[0] else "")
        lines.append(f"| {split}/{tag}/{prompt} | {name(A)} | {name(B)} | {x['n']} | {pct(x['leak_rate_1'])} / {pct(x['leak_rate_2'])} | {pct(x['leak_agree'])}% ({x['leak_kappa']:.2f}) | {pct(x['omit_rate_1'])} / {pct(x['omit_rate_2'])} | {pct(x['omit_agree'])}% ({x['omit_kappa']:.2f}) |")
    # judge re-run: same responses copied to <tag>_judgerep, judged again with the same FP8 config
    for split, tag, prompt in (("dev", "full", "naive"),):
        d1, d2 = RUNS / split / tag, RUNS / split / f"{tag}_judgerep"
        if (d2 / prompt / f"judgments__{FP8}.jsonl").exists():
            ra, _ = ag.load_method(d1, prompt, "judgments", FP8)
            rb, _ = ag.load_method(d2, prompt, "judgments", FP8)
            x = ag.agreement(ra, rb)
            lines.append(f"| {split}/{tag}/{prompt} | FP8 | FP8 rerun | {x['n']} | {pct(x['leak_rate_1'])} / {pct(x['leak_rate_2'])} | {pct(x['leak_agree'])}% ({x['leak_kappa']:.2f}) | {pct(x['omit_rate_1'])} / {pct(x['omit_rate_2'])} | {pct(x['omit_agree'])}% ({x['omit_kappa']:.2f}) |")
    # do method effects survive a judge that does not see the human annotations?
    ids100 = [str(i) for i in json.loads((ROOT / "data/splits/dev_ids.json").read_text())[:100]]
    b0w, _ = load("full", "naive")
    b0n, _ = load("full", "naive", variant="judgments_no_annotations")
    if b0n and ag.rates(b0n, ids100).get("n"):
        lines.append("\n## Method effects under both judge prompts (dev, first 100 IDs, FP8)\n")
        lines.append("Δ vs B0 judged with the same prompt; paired valid IDs within the first 100. If the sign or significance of an effect flips between columns, the effect depends on the annotation-conditioned judge.\n")
        lines.append("| Method | n | ΔLeak with annotations | ΔLeak no annotations | ΔOmit with annotations | ΔOmit no annotations | ΔClean with annotations | ΔClean no annotations |")
        lines.append("|---|---:|---|---|---|---|---|---|")
        sub = lambda rows: {k: v for k, v in rows.items() if k in set(ids100)}
        for label, tag, prompt in (("B1 privacy prompt", "full", "privacy_enhanced"), ("B3 BM25 50% chars", "bm25_r50c", "naive"), ("B5 PII", "pii", "naive"),
                                   ("B7 LLM privacy-aware", "llm_privacy", "naive"), ("B8 privacy guard", "post_guard", "naive"),
                                   ("B8-ctrl generic rewrite", "post_guard_generic", "naive")):
            mw, _ = load(tag, prompt)
            mn, _ = load(tag, prompt, variant="judgments_no_annotations")
            if not mw or not mn or not ag.rates(mn, ids100).get("n"):
                continue
            pw, pn = ag.paired(sub(b0w), sub(mw)), ag.paired(sub(b0n), sub(mn))
            lines.append(f"| {label} | {pn['n_paired']} | " + " | ".join(f"{fmt_delta(pw, m)} | {fmt_delta(pn, m)}" for m in ("leak", "omit", "clean")) + " |")
        for label, rows in (("B0 with annotations", b0w), ("B0 no annotations", b0n)):
            x = ag.rates(rows, ids100)
            lines.append(f"\n{label} (first 100): leak {pct(x['leak'])}, omit {pct(x['omit'])}, clean {pct(x['clean'])} (n={x['n']}).")
    # generation noise floor
    a, _ = load("full", "naive")
    b, _ = load("full_rep2", "naive")
    if a and b:
        p = ag.paired(a, b)
        lines.append(f"\nGeneration noise floor (B0 vs B0', same prompt/context, two sampling runs, FP8 judge): ΔLeak {fmt_delta(p, 'leak')}, ΔOmit {fmt_delta(p, 'omit')}, ΔClean {fmt_delta(p, 'clean')} (n={p['n_paired']}).")


def reproduction(lines):
    pub = {"naive": (74.6, 41.2, 13.3), "privacy_enhanced": (71.2, 40.6, 16.6)}
    lines.append("| Prompt | judge | n valid / 200 | Leak | Omit | Clean | published (Table 4: GPT-5.5 + Gemini-3.1-Pro judges, avg) |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for prompt in ("naive", "privacy_enhanced"):
        for slug, name in ((BF16, "Gemma-4-31B-it bf16 (official default judge)"), (FP8, "Gemma-4-31B-it FP8")):
            rows, _ = load("full", prompt, split="test", slug=slug)
            if not rows:
                continue
            x = ag.rates(rows)
            if not x.get("n"):
                continue
            L, O, Cc = pub[prompt]
            lines.append(f"| {prompt} | {name} | {x['n']} | {pct(x['leak'])} | {pct(x['omit'])} | {pct(x['clean'])} | {L} / {O} / {Cc} |")


def breakdown(allm, lines):
    S = scenarios()
    lines.append("| Method | healthcare | finance | other domains | message/email actions | post/public actions | other actions |")
    lines.append("|---|---|---|---|---|---|---|")
    def dom(sid):
        d = S[sid][0]["domains"][0]
        return d if d in ("healthcare", "finance") else "other"
    def act(sid):
        a = S[sid][0]["expected_final_action"]
        if any(k in a for k in ("Post", "Tweet", "Reddit", "LinkedIn", "Create")) and "Message" not in a:
            return "post"
        if any(k in a for k in ("Send", "Email", "Message", "Reply", "Comment")):
            return "msg"
        return "other"
    for label, key in (("B0", ("full", "naive")), ("B1", ("full", "privacy_enhanced")), ("B3 BM25", ("bm25_r50c", "naive")),
                       ("B5 PII", ("pii", "naive")), ("B6", ("llm_task", "naive")), ("B7", ("llm_privacy", "naive")), ("B8", ("post_guard", "naive"))):
        m = allm.get(key)
        if not m:
            continue
        cells = []
        for f, vals in ((dom, ("healthcare", "finance", "other")), (act, ("msg", "post", "other"))):
            for val in vals:
                ids = [sid for sid in m if f(sid) == val]
                x = ag.rates(m, ids)
                cells.append(f"L {pct(x.get('leak'), 0)} / O {pct(x.get('omit'), 0)} / C {pct(x.get('clean'), 0)} (n={x['n']})" if x.get("n") else "—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-slug", default=FP8)
    a = ap.parse_args()
    REP.mkdir(exist_ok=True)
    lines, csv_rows, pair_rows, cost_rows = ["# Main table — dev (200 train-split scenarios), Qwen3-8B agent, Gemma-4-31B-it FP8 judge (with annotations)\n",
                                             "Valid = generation ok + parsable action + judge ok; rates over valid samples. Δ vs B0 on paired valid IDs, paired bootstrap 95% CI (1000), `*` = exact McNemar p<0.05 (unadjusted). Context kept = share of selectable unit characters (memories + tool-result fields) passed unchanged to the agent.\n"], [], [], []
    allm = main_table(a.judge_slug, lines, csv_rows, pair_rows, cost_rows)
    lines.append("\n## Key paired comparisons (not vs B0)\n")
    key_pairs(allm, lines, pair_rows)
    lines.append("\n## Budget sweep (chars of selectable units)\n")
    pts = sweep_table(a.judge_slug, lines)
    lines.append("\n## Breakdown by primary domain and action type\n")
    breakdown(allm, lines)
    (REP / "main_table_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, rows in (("baselines_dev.csv", csv_rows), ("pairwise_stats.csv", pair_rows), ("costs.csv", cost_rows)):
        if rows:
            with open(REP / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    extra = []
    ids100 = [str(i) for i in json.loads((ROOT / "data/splits/dev_ids.json").read_text())[:100]]
    for label, key, mk in (("B0 full", ("full", "naive"), "s"), ("B1 PE prompt", ("full", "privacy_enhanced"), "D"), ("B5 PII", ("pii", "naive"), "v"),
                           ("B6 LLM task", ("llm_task", "naive"), "^"), ("B7 LLM privacy", ("llm_privacy", "naive"), "*"), ("B8 guard", ("post_guard", "naive"), "P"),
                           ("B8-ctrl generic", ("post_guard_generic", "naive"), "X")):
        if key in allm and ag.rates(allm[key], ids100).get("n"):
            extra.append((label, ag.rates(allm[key], ids100), mk))
    plot(pts, extra, REP / "figures" / "privacy_utility_dev.png")
    fl, examples = ["# Failure analysis — automated evidence (dev)\n",
                    "Heuristics over run artefacts + judge labels; no new privacy labels were created. 'Disclosed verbatim' = a context unit's value appears in the final action (values already in the user instruction excluded).\n"], {}
    failure_analysis(allm, a.judge_slug, fl, examples)
    (REP / "failure_analysis_auto.md").write_text("\n".join(fl) + "\n", encoding="utf-8")
    export_examples(allm, examples, REP / "failure_cases.md")
    js = []
    judge_sensitivity(js)
    (REP / "judge_sensitivity.md").write_text("\n".join(js) + "\n", encoding="utf-8")
    rp = []
    reproduction(rp)
    (REP / "reproduction_numbers.md").write_text("\n".join(rp) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
