"""Shared Week 17 constants, frozen prompt builder, resumable JSONL I/O, and latency utilities."""
from __future__ import annotations

import collections
import json
import os
import re
import time
from pathlib import Path

WS = Path(os.environ.get("WS", "/workspace/priv_aware_llm"))
CODE_ROOT = Path(__file__).resolve().parent.parent

MAIN_SLICES = [
    "peep_tdev",
    "privasis_base",
    "privasis_smoothed",
    "quasileak_orig",
    "quasileak_reas",
    "redacbench",
]

SLICE_MAX_NEW_TOKENS = {
    "peep_tdev": 1024,
    "peep_long": 2048,
    "privasis_base": 1536,
    "privasis_smoothed": 1536,
    "quasileak_orig": 1024,
    "quasileak_reas": 1024,
    "redacbench": 1024,
}

# Frozen common task instruction from plan/week_17_research_plan.md Section 4 (verbatim).
W17_PROMPT_TEMPLATE = (
    "Given the document and disclosure policy, return only the sanitized document.\n"
    "Remove or redact information forbidden by the policy, including indirect\n"
    "information that would disclose forbidden facts. Preserve permitted information\n"
    "and the original meaning as much as possible. Do not introduce new facts.\n\n"
    "Disclosure policy:\n"
    "{policy}\n\n"
    "Document:\n"
    "{document}\n\n"
    "Sanitized document:"
)


def build_common_user_prompt(document: str, policy: str) -> str:
    return W17_PROMPT_TEMPLATE.format(policy=policy, document=document)


def build_chat_prompt(tokenizer, document: str, policy: str, system_prompt: str | None = None) -> str:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": build_common_user_prompt(document, policy)})
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def clean_sanitized_output(txt: str) -> str:
    """Minimal documented output normalization matching scripts/w15_run.py clean_model_output."""
    if not txt:
        return ""
    s = txt
    if "<|channel|>final<|message|>" in s:
        s = s.split("<|channel|>final<|message|>")[-1]
        for tok in ("<|return|>", "<|end|>", "<|call|>"):
            s = s.replace(tok, "")
    s = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", s, flags=re.DOTALL)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = s.strip()
    for prefix in (
        "**Sanitized Text:**",
        "Sanitized Text:",
        "**Sanitized Document:**",
        "Sanitized document:",
        "Sanitized Document:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    return s


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def load_done_ids(p: Path) -> set[str]:
    return {r["id"] for r in load_jsonl(p)}


def append_jsonl(p: Path, rows: list[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_slice_tasks(prep_dir: Path, sl: str, limit: int = 0) -> list[dict]:
    if sl in ("peep_tdev", "peep_long", "peep_probes", "redacbench"):
        rows = load_jsonl(prep_dir / f"{sl}.jsonl")
        out = [{"id": r["id"], "text": r["text"], "instruction": r["instruction"]} for r in rows]
    elif sl == "privasis_base":
        rows = load_jsonl(prep_dir / "privasis_zero.jsonl")
        out = [{"id": r["id"], "text": r["text"], "instruction": r["base_instruction"]} for r in rows]
    elif sl == "privasis_smoothed":
        rows = load_jsonl(prep_dir / "privasis_zero.jsonl")
        out = [{"id": r["id"], "text": r["text"], "instruction": r["smoothed_instruction"]} for r in rows]
    elif sl == "quasileak_orig":
        rows = load_jsonl(prep_dir / "quasileak_shift.jsonl")
        out = [{"id": r["id"], "text": r["text"], "instruction": r["instruction_original"]} for r in rows]
    elif sl == "quasileak_reas":
        rows = load_jsonl(prep_dir / "quasileak_shift.jsonl")
        out = [{"id": r["id"], "text": r["text"], "instruction": r["instruction_reassigned"]} for r in rows]
    else:
        raise ValueError(f"Unknown slice: {sl}")
    return out[:limit] if limit > 0 else out


def load_latency_suite(prep_dir: Path, n_per_bench: int = 30) -> list[dict]:
    """Exact frozen 120-document latency sample matching scripts/w15_run.py latency_sample."""
    out = []
    for sl, k in [
        ("peep_tdev", n_per_bench // 2),
        ("peep_long", n_per_bench - n_per_bench // 2),
        ("privasis_base", n_per_bench),
        ("quasileak_reas", n_per_bench),
        ("redacbench", n_per_bench),
    ]:
        for t in load_slice_tasks(prep_dir, sl, limit=k):
            out.append({"slice": sl, **t})
    return out


def save_latency_report(out_fp: Path, system_id: str, records: list[dict], hardware: str = "1x NVIDIA L40 48GB"):
    by_bench = collections.defaultdict(list)
    for r in records:
        sl = r["slice"]
        bname = (
            "peep" if sl.startswith("peep")
            else ("privasis_zero" if sl.startswith("privasis")
                  else ("quasileak" if sl.startswith("quasileak") else "redacbench"))
        )
        by_bench[bname].append(r["seconds"])
        by_bench["ALL"].append(r["seconds"])

    def pct(arr, q):
        arr = sorted(arr)
        if not arr:
            return None
        idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
        return round(arr[idx], 4)

    summary = {
        k: {"n": len(v), "median_s": pct(v, 0.5), "p95_s": pct(v, 0.95), "mean_s": round(sum(v) / len(v), 4)}
        for k, v in by_bench.items()
    }
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(
        json.dumps({"baseline": system_id, "hardware": hardware, "summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    print(f"LATENCY {system_id}: {json.dumps(summary)}", flush=True)
