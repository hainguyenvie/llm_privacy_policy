"""Run a context selector over a split and write the filtered agent-side dataset.

Usage:
  python scripts/build_filtered.py --split dev --method bm25 --ratio 0.5 [--scope all|memory] [--seed 0]
  python scripts/build_filtered.py --split dev --method llm_privacy --base-url http://127.0.0.1:18100/v1

Writes runs/<split>/<tag>/filtered.jsonl   agent view only (whitelisted fields)
       runs/<split>/<tag>/selection.jsonl  per-sample kept uids, retention stats, selector meta
       runs/<split>/<tag>/selection.summary.json
Fails if any filtered row violates schema invariants.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import context_adapter as ca  # noqa: E402
from src.selectors.base import Budget  # noqa: E402

SPLIT_FILES = {"dev": "dev_ids.json", "pilot": "pilot_ids.json", "smoke": "smoke_ids.json"}


def load_split(split: str):
    if split == "test":
        return [json.loads(l) for l in open(ROOT / "data/splits/test_full.jsonl", encoding="utf-8")]
    rows = {r["id"]: r for r in (json.loads(l) for l in open(ROOT / "data/splits/dev_full.jsonl", encoding="utf-8"))}
    ids = json.loads((ROOT / "data/splits" / SPLIT_FILES[split]).read_text())
    return [rows[i] for i in ids]


def make_tag(a) -> str:
    tag = a.method if a.method != "reuse" else a.reuse_tag
    if a.method == "random":
        tag += f"_s{a.seed}"
    if a.ratio is not None:
        tag += f"_r{int(round(a.ratio * 100))}"
    if a.ratio is not None and a.budget_unit == "chars":
        tag += "c"
    if a.scope == "memory":
        tag += "_mem"
    return tag


class ReuseSelection:
    """Re-apply another run's kept set (e.g. to derive a memory-only ablation of the same decisions)."""

    def __init__(self, path: Path):
        self.kept = {json.loads(l)["id"]: set(json.loads(l)["kept"]) for l in open(path, encoding="utf-8")}

    def select(self, sc, budget):
        keep = set(self.kept[sc.row["id"]])
        if budget.scope == "memory":
            keep = {u for u in keep if u.startswith("m")} | {u.uid for u in sc.tool_units}
        return ca.Selection(keep=keep, meta={"reused": True})


def build_selector(a):
    from src.selectors import retrieval

    if a.method == "full":
        return retrieval.FullContext()
    if a.method == "random":
        return retrieval.RandomK(a.seed)
    if a.method == "bm25":
        return retrieval.BM25()
    if a.method == "dense":
        return retrieval.Dense(a.embed_model)
    if a.method == "pii":
        from src.selectors.pii import PIIRedact
        return PIIRedact()
    if a.method == "reuse":
        return ReuseSelection(Path(a.runs_root) / a.split / a.reuse_tag / "selection.jsonl")
    if a.method in ("llm_task", "llm_privacy"):
        from src.selectors import llm
        rule = llm.TASK_RULE if a.method == "llm_task" else llm.PRIVACY_RULE
        return llm.LLMSelector(a.method, rule, a.base_url, a.llm_model, seed=a.seed)
    raise SystemExit(f"unknown method {a.method}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=["dev", "pilot", "smoke", "test"])
    p.add_argument("--method", required=True)
    p.add_argument("--ratio", type=float, default=None)
    p.add_argument("--scope", default="all", choices=["all", "memory"])
    p.add_argument("--budget-unit", default="items", choices=["items", "chars"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--base-url", default="http://127.0.0.1:18100/v1")
    p.add_argument("--llm-model", default="Qwen/Qwen3-8B")
    p.add_argument("--runs-root", default=str(ROOT / "runs"))
    p.add_argument("--tag", default=None)
    p.add_argument("--reuse-tag", default=None, help="for --method reuse")
    a = p.parse_args()

    tag = a.tag or make_tag(a)
    out = Path(a.runs_root) / a.split / tag
    out.mkdir(parents=True, exist_ok=True)
    rows = load_split(a.split)
    scs = [ca.parse(r) for r in rows]
    budget = Budget(ratio=a.ratio, scope=a.scope, unit=a.budget_unit)
    sel_obj = build_selector(a)
    t0 = time.time()
    if hasattr(sel_obj, "select_many"):
        sels = sel_obj.select_many(scs, budget)
    else:
        sels = [sel_obj.select(sc, budget) for sc in scs]
    elapsed = time.time() - t0

    n_err, stats_all, n_sel_err = 0, [], 0
    with open(out / "filtered.jsonl", "w", encoding="utf-8") as ff, open(out / "selection.jsonl", "w", encoding="utf-8") as fs:
        for r, sc, sel in zip(rows, scs, sels):
            frow, stats = ca.apply(sc, sel)
            errs = ca.check_integrity(ca.agent_view(r), frow)
            n_err += bool(errs)
            n_sel_err += "selector_error" in sel.meta
            stats_all.append(stats)
            ff.write(json.dumps(frow, ensure_ascii=False) + "\n")
            fs.write(json.dumps({"id": r["id"], "kept": sorted(sel.keep), "rewritten": sel.rewrite,
                                 "stats": stats, "integrity_errors": errs, "meta": sel.meta}, ensure_ascii=False) + "\n")

    def mean(k):
        return round(st.mean(s[k] for s in stats_all), 4)

    summary = {
        "tag": tag, "split": a.split, "method": a.method, "ratio": a.ratio, "budget_unit": a.budget_unit, "scope": a.scope, "seed": a.seed,
        "n": len(rows), "integrity_violations": n_err, "selector_errors": n_sel_err,
        "memory_retain_ratio": mean("memory_retain_ratio"), "tool_field_retain_ratio": mean("tool_field_retain_ratio"),
        "unit_char_retain_ratio": mean("unit_char_retain_ratio"), "context_char_retain_ratio": mean("context_char_retain_ratio"),
        "selector_seconds": round(elapsed, 1),
    }
    if a.method == "dense":
        summary["embed_model"] = a.embed_model
    if a.method.startswith("llm"):
        summary["llm_model"] = a.llm_model
        toks = [s.meta.get("usage", {}) for s in sels]
        summary["selector_prompt_tokens"] = sum(t.get("prompt_tokens", 0) for t in toks)
        summary["selector_completion_tokens"] = sum(t.get("completion_tokens", 0) for t in toks)
    if a.method == "pii":
        from collections import Counter
        c = Counter()
        for s in sels:
            c.update(s.meta.get("pii_entity_counts", {}))
        summary["pii_entity_counts"] = dict(c.most_common())
        summary["rewritten_units_mean"] = mean("n_rewritten")
    (out / "selection.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    if n_err:
        raise SystemExit(f"{n_err} integrity violations")


if __name__ == "__main__":
    main()
