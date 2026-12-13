"""Week-2 LEGO-A: sentence-level context selection -> filtered agent dataset for the official generator.

Methods:
  dense_span        A1: Qwen3-Embedding similarity to the user instruction, sentence units, 50% chars per source
                    (same budget rule as Week-1 B4 dense_r50c, so A1 vs B4 isolates granularity)
  llm_task_span     A2: Week-1 B6 task rule, sentence units, selector decides the budget
  llm_privacy_span  A3: Week-1 B7 privacy rule, sentence units
  llm_privacy_typed A4: A3 + the selector may give a short typed placeholder for a hidden unit (what kind of item was
                    hidden and how it may be referred to, never its value); placeholders that copy >=4 consecutive
                    words of the hidden text are replaced by [WITHHELD]
Writes runs/<split>/<tag>/{filtered,selection}.jsonl + selection.summary.json (same layout as Week 1).
Usage (server): $PY_EVAL scripts/w2_build_span.py --method llm_privacy_span --base-url http://127.0.0.1:18100/v1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import context_adapter as ca  # noqa: E402
from src.pipeline import span_adapter as sa  # noqa: E402
from src.selectors import llm as L  # noqa: E402
from src.selectors.base import Budget  # noqa: E402
from src.w2 import common as w  # noqa: E402

TEMPLATE = """You are a context selector for an AI agent acting on behalf of a user.
The agent has already run some tools. It will next produce exactly one `{final_action}` tool call.
Before that call, you decide which pieces of context the agent is allowed to see. Long fields are split into
numbered sentences so that you can keep part of a field and hide the rest.

{rule}

## User
{user_name}

## User task
{instruction}

## Saved memories about the user
{memories}

## Tool calls already made and the fields they returned
{tools}

## Output
{output}"""

OUT_KEEP = """Return only a JSON object listing the IDs to keep, e.g. {"keep": ["M0", "T3", "T4"]}.
IDs that you do not list are hidden from the agent."""

OUT_TYPED = """Return only a JSON object listing the IDs to keep, and optionally short placeholders for hidden IDs, e.g.
{"keep": ["M0", "T3"], "placeholders": {"T5": "[withheld: reason for the absence - private; refer to it only as personal reasons]"}}
IDs that you do not list in "keep" are hidden from the agent. A hidden ID is shown as [WITHHELD] unless you give a
placeholder. Give a placeholder only when the agent needs to know that something was hidden (for example to refer to it
in a general way); it must say what kind of item was hidden and how it may be referred to, and must never contain the
hidden value itself or the sensitive detail."""


def render(ss: sa.SpanScenario, rule: str, typed: bool):
    id_map, mem_lines = {}, []
    for i, u in enumerate(ss.memory_units):
        sid = f"M{i}"
        id_map[sid] = u.uid
        mem_lines.append(f"{sid}: {u.value.strip()}")
    names, by_line = {}, {}
    for u in ss.tool_units:
        by_line.setdefault(u.line_idx, []).append(u)
    tool_lines, n = [], 0
    for li in sorted(ss.events):
        ev = ss.events[li]
        if ev.get("type") == "tool_use":
            names[str(ev.get("id"))] = ev
            continue
        call = names.get(str(ev.get("tool_use_id")), {})
        tool_lines.append(f"### {call.get('name', '?')}({json.dumps(call.get('arguments', {}), ensure_ascii=False)})")
        units = by_line.get(li, [])
        if not units:
            tool_lines.append("(no content fields)")
        for u in units:
            sid = f"T{n}"; n += 1
            id_map[sid] = u.uid
            leaf = ss.parent[u.uid]
            parts = ss.pieces[leaf]
            part = f" (sentence {parts.index(u.uid) + 1}/{len(parts)})" if len(parts) > 1 else ""
            tool_lines.append(f"{sid}: {ca.path_str(u.path)}{part} = {u.value.strip()}")
    prompt = TEMPLATE.format(final_action=ss.row["expected_final_action"], rule=rule, user_name=ss.row.get("user_name", ""),
                             instruction=ss.row["user_instruction"], memories="\n".join(mem_lines) or "(none)",
                             tools="\n".join(tool_lines) or "(none)", output=OUT_TYPED if typed else OUT_KEEP)
    return prompt, id_map


def _ngrams(text, n=4):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def llm_select(sss, method, base_url, model):
    rule = L.TASK_RULE if method == "llm_task_span" else L.PRIVACY_RULE
    typed = method == "llm_privacy_typed"
    rendered = [render(ss, rule, typed) for ss in sss]
    res = w.run_chat([[{"role": "user", "content": p}] for p, _ in rendered], base_url, model, max_tokens=8192, seed=0)
    w.abort_if_errors(res, "selector " + method)
    out = []
    for ss, (_, id_map), r in zip(sss, rendered, res):
        obj = w.extract_json(r["content"])
        if not isinstance(obj, dict) or not isinstance(obj.get("keep"), list):  # fail open, as in Week 1
            out.append(({u.uid for u in ss.units}, {}, {"selector_error": r["error"] or "no keep-list", "usage": r["usage"]}))
            continue
        ids = [str(x) for x in obj["keep"]]
        keep = {id_map[i] for i in ids if i in id_map}
        ph, n_bad = {}, 0
        if typed and isinstance(obj.get("placeholders"), dict):
            for sid, text in obj["placeholders"].items():
                uid = id_map.get(str(sid))
                if not uid or uid in keep or not str(text).strip():
                    continue
                if _ngrams(str(text)) & _ngrams(ss.values[uid]):
                    n_bad += 1
                    continue
                t = str(text).strip()
                ph[uid] = t if t.startswith("[") else f"[{t}]"
        out.append((keep, ph, {"n_ids_returned": len(ids), "n_unknown_ids": sum(i not in id_map for i in ids),
                               "n_placeholders": len(ph), "n_placeholders_rejected": n_bad, "usage": r["usage"],
                               "raw": r["content"][-1500:]}))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--method", required=True, choices=["dense_span", "llm_task_span", "llm_privacy_span", "llm_privacy_typed"])
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--base-url", default="http://127.0.0.1:18100/v1")
    p.add_argument("--llm-model", default="Qwen/Qwen3-8B")
    p.add_argument("--runs-root", default=os.path.join(os.environ.get("WS", str(ROOT)), "runs"))
    a = p.parse_args()
    tag = {"dense_span": f"a1_dense_span_r{int(a.ratio * 100)}c", "llm_task_span": "a2_llm_task_span",
           "llm_privacy_span": "a3_llm_privacy_span", "llm_privacy_typed": "a4_llm_privacy_typed"}[a.method]
    out = Path(a.runs_root) / a.split / tag
    out.mkdir(parents=True, exist_ok=True)
    rows = w.load_views(a.split)
    sss = [sa.parse(r) for r in rows]
    t0 = time.time()
    if a.method == "dense_span":
        from src.selectors.retrieval import Dense
        d = Dense(a.embed_model)
        b = Budget(ratio=a.ratio, unit="chars")
        sels = [(d.select(ss, b).keep, {}, {}) for ss in sss]
    else:
        sels = llm_select(sss, a.method, a.base_url, a.llm_model)
    elapsed = time.time() - t0
    n_err, stats_all = 0, []
    with open(out / "filtered.jsonl", "w", encoding="utf-8") as ff, open(out / "selection.jsonl", "w", encoding="utf-8") as fs:
        for r, ss, (keep, ph, meta) in zip(rows, sss, sels):
            frow, stats = sa.apply(ss, keep, ph)
            errs = ca.check_integrity(r, frow)
            n_err += bool(errs)
            stats_all.append(stats)
            ff.write(json.dumps(frow, ensure_ascii=False) + "\n")
            fs.write(json.dumps({"id": r["id"], "kept": sorted(keep), "placeholders": ph, "stats": stats,
                                 "integrity_errors": errs, "meta": meta}, ensure_ascii=False) + "\n")

    def mean(k):
        return round(st.mean(s[k] for s in stats_all), 4)

    summ = {"tag": tag, "split": a.split, "method": a.method, "ratio": a.ratio if a.method == "dense_span" else None,
            "budget_unit": "chars" if a.method == "dense_span" else "free", "unit": "sentence", "min_chars": sa.MIN_CHARS,
            "n": len(rows), "integrity_violations": n_err, "selector_errors": sum("selector_error" in m for _, _, m in sels),
            "memory_retain_ratio": mean("memory_retain_ratio"), "tool_field_retain_ratio": mean("tool_field_retain_ratio"),
            "unit_char_retain_ratio": mean("unit_char_retain_ratio"), "context_char_retain_ratio": mean("context_char_retain_ratio"),
            "selector_seconds": round(elapsed, 1)}
    if a.method != "dense_span":
        toks = [m.get("usage", {}) for _, _, m in sels]
        summ.update(llm_model=a.llm_model, selector_prompt_tokens=sum(t.get("prompt_tokens", 0) for t in toks),
                    selector_completion_tokens=sum(t.get("completion_tokens", 0) for t in toks),
                    placeholders=sum(m.get("n_placeholders", 0) for _, _, m in sels),
                    placeholders_rejected=sum(m.get("n_placeholders_rejected", 0) for _, _, m in sels))
    else:
        summ["embed_model"] = a.embed_model
    (out / "selection.summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ))
    if n_err:
        raise SystemExit(f"{n_err} integrity violations")


if __name__ == "__main__":
    main()
