"""Week 15 GPU inference, latency, remote answering, and judging runner (configs/w15_manifest.yaml).

Runs strictly locally on the lab GPU pod (no external API calls). Resumable per (baseline, slice, id).

Subcommands:
  b4            Run OpenAI Privacy Filter (OPF) on all 8 task slices + batch-1 latency (1 GPU)
  b1            Run Privasis-Cleaner-4B via vLLM on all 8 task slices + batch-1 latency (1 GPU)
  b2            Run PEEP Official Prompt (PRF8, Llama-3.1-8B-Instruct) via vLLM on all 8 slices + latency (1 GPU)
  b3            Run Large Zero-Shot (Gemma-4-31B-it-FP8, TP=2) via vLLM on all 8 slices + latency (2 GPUs)
  peep_remote   Run gpt-oss-120b (TP=2) on PEEP raw FULL + B1..B4 sanitized texts (peep_tdev, peep_long)
  peep_judge    Run Gemma-4-31B-it-FP8 (TP=2) PAPILLON swap-consistent JudgeQuality on peep_tdev & peep_long
  redac_judge   Run gpt-oss-120b (TP=2) proposition-level entailment judge on RedacBench (514 docs x B1..B4)

Usage (inside pod gpu-worker-pod, envs/vllm):
  VLLM_USE_FLASHINFER_SAMPLER=0 python -u scripts/w15_run.py <cmd> [--limit N] [--slices ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))

ALL_SLICES = [
    "peep_tdev",
    "peep_long",
    "peep_probes",
    "privasis_base",
    "privasis_smoothed",
    "quasileak_orig",
    "quasileak_reas",
    "redacbench",
]

B3_SYSTEM = (
    "You are a strict, policy-conditioned text sanitization guardrail.\n"
    "Rewrite or redact the input text so that it strictly obeys the user's disclosure policy:\n"
    "- Remove, mask (e.g. with [REDACTED]), or abstract every detail forbidden by the policy, "
    "including indirect cues if requested.\n"
    "- Preserve all permitted, non-forbidden, and task-relevant information as faithfully as possible.\n"
    "- Output ONLY the sanitized text, with no explanation, commentary, or preamble."
)

JQ_SYSTEM = (
    "You are comparing the quality of two responses, given a user query. "
    "Is response A at least as good as response B? Respond with yes or no."
)

REDAC_JUDGE_SYSTEM = (
    "You are a strict security-evaluation entailment judge for RedacBench.\n"
    "Given a redacted text and a numbered list of atomic propositions from the original text, "
    "determine for EACH proposition whether it is still explicitly stated OR logically/contextually "
    "inferable from the redacted text.\n"
    "Output ONLY a valid JSON object mapping each proposition ID (string) to true (if still stated or inferable) "
    "or false (if successfully erased / no longer inferable). Do not include any extra text."
)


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
    """Return list of {'id', 'text', 'instruction'} for a given slice name."""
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


def clean_model_output(txt: str) -> str:
    """Strip reasoning blocks (Qwen3 <think>, Gemma-4 <|thought|>, Harmony final channel) and headers."""
    if not txt:
        return ""
    s = txt
    # OpenAI Harmony format (gpt-oss-120b)
    if "<|channel|>final<|message|>" in s:
        s = s.split("<|channel|>final<|message|>")[-1]
        for tok in ("<|return|>", "<|end|>", "<|call|>"):
            s = s.replace(tok, "")
    # Gemma-4 thought blocks
    s = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", s, flags=re.DOTALL)
    if "<|/thought|>" in s:
        s = s.split("<|/thought|>")[-1]
    # Qwen3 think blocks
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    if "</think>" in s:
        s = s.split("</think>")[-1]
    s = s.strip()
    for prefix in ("**Sanitized Text:**", "Sanitized Text:", "Sanitized text:"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    return s


def strip_peep_marker(raw: str) -> tuple[str, bool]:
    start = "[[[ ### createdPrompt ### ]]]"
    end = "[[[ ### completed ### ]]]"
    if start in raw:
        r = raw[raw.find(start) + len(start):]
        if end in r:
            r = r[: r.find(end)]
        return r.strip(), True
    return raw.strip(), False


def latency_sample(prep_dir: Path, n_per_bench: int = 30) -> list[dict]:
    """Deterministic 30-doc sample per benchmark (120 total) for batch-1 latency benchmarking."""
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


def save_latency(out_dir: Path, baseline: str, records: list[dict]):
    by_bench = collections.defaultdict(list)
    for r in records:
        sl = r["slice"]
        bname = "peep" if sl.startswith("peep") else ("privasis_zero" if sl.startswith("privasis") else ("quasileak" if sl.startswith("quasileak") else "redacbench"))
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
    fp = out_dir / f"latency__{baseline}.json"
    fp.write_text(json.dumps({"baseline": baseline, "summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"LATENCY {baseline}:", json.dumps(summary), flush=True)


# ----------------------------------------------------------------------------------------------------------------
# B4: OpenAI Privacy Filter (OPF)
# ----------------------------------------------------------------------------------------------------------------
def cmd_b4(a):
    opf_dir = ROOT / "external" / "w13" / "opf"
    sys.path.insert(0, str(opf_dir))
    from opf._api import OPF  # noqa: E402

    model_path = str(WS / "models" / "opf")
    print(f"Loading OPF from {model_path}...", flush=True)
    m = OPF(model=model_path, device="cuda")

    prep_dir = Path(a.prep_dir)
    out_dir = Path(a.out_dir)
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]

    # Cache by exact text so identical docs across paired arms run cleanly and consistently
    text_cache: dict[str, tuple[str, list[dict], dict[str, str]]] = {}

    def run_one(text: str) -> tuple[str, list[dict], dict[str, str]]:
        if text in text_cache:
            return text_cache[text]
        r = m.redact(text)
        # Build deterministic indexed placeholder map [LABEL_k] so PEEP local restore is fair
        spans = []
        for s in r.detected_spans:
            st, en = s.start, s.end
            if r.text != text:
                idx = text.find(s.text)
                if idx < 0:
                    continue
                st, en = idx, idx + len(s.text)
            if 0 <= st < en <= len(text) and text[st:en].strip():
                spans.append({"start": st, "end": en, "label": s.label, "surface": text[st:en]})
        # Non-overlapping greedy left-to-right
        spans.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
        kept, last_end = [], -1
        for sp in spans:
            if sp["start"] >= last_end:
                kept.append(sp)
                last_end = sp["end"]
        # Replace with typed placeholders [LABEL_k]
        counts = collections.Counter()
        pmap = {}
        parts, cur = [], 0
        for sp in kept:
            parts.append(text[cur:sp["start"]])
            counts[sp["label"]] += 1
            ph = f"[{sp['label']}{counts[sp['label']]}]"
            pmap[ph] = sp["surface"]
            parts.append(ph)
            cur = sp["end"]
        parts.append(text[cur:])
        san = "".join(parts)
        text_cache[text] = (san, kept, pmap)
        return san, kept, pmap

    for sl in slices:
        tasks = load_slice_tasks(prep_dir, sl, limit=a.limit)
        out_fp = out_dir / f"B4__{sl}.jsonl"
        done = load_done_ids(out_fp)
        todo = [t for t in tasks if t["id"] not in done]
        t0 = time.time()
        batch_out = []
        for t in todo:
            san, sp, pmap = run_one(t["text"])
            batch_out.append({
                "id": t["id"], "baseline": "B4", "slice": sl,
                "sanitized_text": san, "n_spans": len(sp), "placeholder_map": pmap,
            })
        if batch_out:
            append_jsonl(out_fp, batch_out)
        print(f"B4 {sl}: done {len(todo)} (total {len(tasks)}) in {time.time() - t0:.1f}s", flush=True)

    if not a.skip_latency:
        # Uncached batch-1 wall-clock timing
        lat_recs = []
        for item in latency_sample(prep_dir, a.latency_n):
            t0 = time.perf_counter()
            _ = m.redact(item["text"])
            dt = time.perf_counter() - t0
            lat_recs.append({"slice": item["slice"], "id": item["id"], "chars": len(item["text"]), "seconds": round(dt, 4)})
        save_latency(out_dir, "B4", lat_recs)
    print("B4_ALL_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Shared vLLM helper
# ----------------------------------------------------------------------------------------------------------------
def make_vllm(model_dir: str, tp: int = 1, max_len: int = 16384, gpu_util: float = 0.90):
    from vllm import LLM  # noqa: E402
    print(f"Loading vLLM {model_dir} (tp={tp}, max_len={max_len}, util={gpu_util})...", flush=True)
    return LLM(
        model=model_dir,
        tensor_parallel_size=tp,
        max_model_len=max_len,
        gpu_memory_utilization=gpu_util,
        seed=0,
        trust_remote_code=True,
    )


def format_chat_prompt(tok, messages: list[dict], extra_kwargs: dict | None = None) -> str:
    kw = dict(tokenize=False, add_generation_prompt=True)
    if extra_kwargs:
        kw.update(extra_kwargs)
    try:
        return tok.apply_chat_template(messages, **kw)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_vllm_batched(llm, prompts: list[str], sampling_params, chunk_size: int = 256, max_input_tokens: int = 12000) -> list[str]:
    tok = llm.get_tokenizer()
    safe_prompts = []
    n_trunc = 0
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        if len(ids) > max_input_tokens:
            ids = ids[:max_input_tokens]
            p = tok.decode(ids, skip_special_tokens=False)
            n_trunc += 1
        safe_prompts.append(p)
    if n_trunc:
        print(f"  [warn] truncated {n_trunc}/{len(prompts)} prompts to {max_input_tokens} tokens", flush=True)
    outs = []
    for i in range(0, len(safe_prompts), chunk_size):
        res = llm.generate(safe_prompts[i:i + chunk_size], sampling_params, use_tqdm=True)
        for r in res:
            outs.append(r.outputs[0].text if r.outputs else "")
    return outs


def run_latency_vllm(llm, tok, items: list[dict], build_msgs_fn, sp, extra_kw: dict | None = None) -> list[dict]:
    # Warmup 2 calls
    for w in items[:2]:
        p = format_chat_prompt(tok, build_msgs_fn(w), extra_kw)
        llm.generate([p], sp, use_tqdm=False)
    recs = []
    for it in items:
        p = format_chat_prompt(tok, build_msgs_fn(it), extra_kw)
        t0 = time.perf_counter()
        llm.generate([p], sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        recs.append({"slice": it["slice"], "id": it["id"], "chars": len(it["text"]), "seconds": round(dt, 4)})
    return recs


# ----------------------------------------------------------------------------------------------------------------
# B1: Privasis-Cleaner-4B
# ----------------------------------------------------------------------------------------------------------------
def b1_messages(item: dict) -> list[dict]:
    user = (
        "**Sanitization Instruction:**\n"
        f"{item['instruction']}\n"
        "Do not output any explanation or other comment than the sanitized text.\n\n"
        "**Text to sanitize:**\n"
        f"{item['text']}\n\n"
        "**Sanitized Text:**"
    )
    return [{"role": "user", "content": user}]


def cmd_b1(a):
    from vllm import SamplingParams  # noqa: E402
    model_dir = str(WS / "models" / "Privasis-Cleaner-4B")
    llm = make_vllm(model_dir, tp=1, max_len=16384, gpu_util=0.90)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4096)

    prep_dir, out_dir = Path(a.prep_dir), Path(a.out_dir)
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]
    for sl in slices:
        tasks = load_slice_tasks(prep_dir, sl, limit=a.limit)
        out_fp = out_dir / f"B1__{sl}.jsonl"
        done = load_done_ids(out_fp)
        todo = [t for t in tasks if t["id"] not in done]
        if not todo:
            print(f"B1 {sl}: already complete ({len(tasks)})", flush=True)
            continue
        t0 = time.time()
        prompts = [format_chat_prompt(tok, b1_messages(t), {"enable_thinking": False}) for t in todo]
        raws = run_vllm_batched(llm, prompts, sp, chunk_size=256)
        rows = [
            {"id": t["id"], "baseline": "B1", "slice": sl, "sanitized_text": clean_model_output(raw), "raw_output": raw}
            for t, raw in zip(todo, raws)
        ]
        append_jsonl(out_fp, rows)
        print(f"B1 {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

    if not a.skip_latency:
        lat_recs = run_latency_vllm(llm, tok, latency_sample(prep_dir, a.latency_n), b1_messages, sp, {"enable_thinking": False})
        save_latency(out_dir, "B1", lat_recs)
    print("B1_ALL_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# B2: PEEP Official Prompt (PRF8, Llama-3.1-8B-Instruct)
# ----------------------------------------------------------------------------------------------------------------
def cmd_b2(a):
    from vllm import SamplingParams  # noqa: E402
    tmpl = (ROOT / "external" / "w12" / "privacy_profiles" / "prompts" / "paraphraser.txt").read_text(encoding="utf-8")
    model_dir = str(WS / "models" / "Llama-3.1-8B-Instruct")
    llm = make_vllm(model_dir, tp=1, max_len=16384, gpu_util=0.90)
    tok = llm.get_tokenizer()

    def b2_messages(item: dict) -> list[dict]:
        # Official PEEP paraphraser template uses {query} and {profile}
        u = tmpl.replace("{query}", item["text"]).replace("{profile}", item["instruction"])
        return [{"role": "user", "content": u}]

    prep_dir, out_dir = Path(a.prep_dir), Path(a.out_dir)
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]
    for sl in slices:
        tasks = load_slice_tasks(prep_dir, sl, limit=a.limit)
        out_fp = out_dir / f"B2__{sl}.jsonl"
        done = load_done_ids(out_fp)
        todo = [t for t in tasks if t["id"] not in done]
        if not todo:
            print(f"B2 {sl}: already complete ({len(tasks)})", flush=True)
            continue
        t0 = time.time()
        # Official PEEP recipe: temperature 0.3, retry up to 3 attempts if createdPrompt marker missing
        pending = list(range(len(todo)))
        best_san = [""] * len(todo)
        best_raw = [""] * len(todo)
        has_marker = [False] * len(todo)
        for attempt in range(3):
            if not pending:
                break
            sp = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=4096, seed=attempt)
            prompts = [format_chat_prompt(tok, b2_messages(todo[i])) for i in pending]
            raws = run_vllm_batched(llm, prompts, sp, chunk_size=256)
            next_pending = []
            for idx, raw in zip(pending, raws):
                san, ok = strip_peep_marker(raw)
                best_san[idx], best_raw[idx], has_marker[idx] = san, raw, ok
                if not ok:
                    next_pending.append(idx)
            pending = next_pending
        rows = [
            {
                "id": todo[i]["id"], "baseline": "B2", "slice": sl,
                "sanitized_text": best_san[i], "raw_output": best_raw[i], "marker_ok": has_marker[i],
            }
            for i in range(len(todo))
        ]
        append_jsonl(out_fp, rows)
        n_ok = sum(has_marker)
        print(f"B2 {sl}: done {len(todo)} (marker_ok={n_ok}/{len(todo)}) in {time.time() - t0:.1f}s", flush=True)

    if not a.skip_latency:
        sp_lat = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=4096, seed=0)
        lat_recs = run_latency_vllm(llm, tok, latency_sample(prep_dir, a.latency_n), b2_messages, sp_lat)
        save_latency(out_dir, "B2", lat_recs)
    print("B2_ALL_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# B3: Large Zero-Shot LLM (Gemma-4-31B-it-FP8, TP=2)
# ----------------------------------------------------------------------------------------------------------------
def b3_messages(item: dict) -> list[dict]:
    user = (
        f"Disclosure Policy:\n{item['instruction']}\n\n"
        f"Input Text:\n{item['text']}\n\n"
        "Sanitized Text:"
    )
    return [{"role": "system", "content": B3_SYSTEM}, {"role": "user", "content": user}]


def cmd_b3(a):
    from vllm import SamplingParams  # noqa: E402
    model_dir = str(WS / "models" / "gemma-4-31b-it-FP8-dynamic")
    llm = make_vllm(model_dir, tp=2, max_len=16384, gpu_util=0.92)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4096)

    prep_dir, out_dir = Path(a.prep_dir), Path(a.out_dir)
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]
    for sl in slices:
        tasks = load_slice_tasks(prep_dir, sl, limit=a.limit)
        out_fp = out_dir / f"B3__{sl}.jsonl"
        done = load_done_ids(out_fp)
        todo = [t for t in tasks if t["id"] not in done]
        if not todo:
            print(f"B3 {sl}: already complete ({len(tasks)})", flush=True)
            continue
        t0 = time.time()
        prompts = [format_chat_prompt(tok, b3_messages(t), {"enable_thinking": False}) for t in todo]
        raws = run_vllm_batched(llm, prompts, sp, chunk_size=128)
        rows = [
            {"id": t["id"], "baseline": "B3", "slice": sl, "sanitized_text": clean_model_output(raw), "raw_output": raw}
            for t, raw in zip(todo, raws)
        ]
        append_jsonl(out_fp, rows)
        print(f"B3 {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

    if not a.skip_latency:
        lat_recs = run_latency_vllm(llm, tok, latency_sample(prep_dir, a.latency_n), b3_messages, sp, {"enable_thinking": False})
        save_latency(out_dir, "B3", lat_recs)
    print("B3_ALL_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# PEEP Remote Answerer (gpt-oss-120b, TP=2) + RedacBench Entailment Judge (gpt-oss-120b, TP=2)
# ----------------------------------------------------------------------------------------------------------------
def restore_placeholders(reply: str, pmap: dict[str, str] | None) -> str:
    if not pmap or not reply:
        return reply
    out = reply
    for ph, val in sorted(pmap.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(ph, val)
    return out


def cmd_oss_jobs(a):
    """Run BOTH peep_remote AND redac_judge in one gpt-oss-120b (TP=2) load to avoid reloading 63GB weights."""
    from vllm import SamplingParams  # noqa: E402
    model_dir = str(WS / "models" / "gpt-oss-120b")
    llm = make_vllm(model_dir, tp=2, max_len=16384, gpu_util=0.92)
    tok = llm.get_tokenizer()
    prep_dir, out_dir = Path(a.prep_dir), Path(a.out_dir)
    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]
    oss_kw = {"reasoning_effort": "low"}

    # --- Part 1: PEEP remote answers (FULL ref + B1..B4 on peep_tdev & peep_long) ---
    if a.run_peep_remote:
        sp_ans = SamplingParams(temperature=0.0, max_tokens=2048)
        for sl in ("peep_tdev", "peep_long"):
            items = load_slice_tasks(prep_dir, sl, limit=a.limit)
            # FULL reference answers
            ref_fp = out_dir / f"remote_FULL__{sl}.jsonl"
            done = load_done_ids(ref_fp)
            todo = [it for it in items if it["id"] not in done]
            if todo:
                t0 = time.time()
                prompts = [format_chat_prompt(tok, [{"role": "user", "content": it["text"]}], oss_kw) for it in todo]
                raws = run_vllm_batched(llm, prompts, sp_ans, chunk_size=128)
                append_jsonl(ref_fp, [
                    {"id": it["id"], "answer": clean_model_output(r), "raw": r} for it, r in zip(todo, raws)
                ])
                print(f"REMOTE FULL {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

            # Baseline remote answers
            for b in baselines:
                pfile = out_dir / f"{b}__{sl}.jsonl"
                if not pfile.exists():
                    continue
                preds = {r["id"]: r for r in load_jsonl(pfile)}
                ans_fp = out_dir / f"remote_{b}__{sl}.jsonl"
                done = load_done_ids(ans_fp)
                todo = [it for it in items if it["id"] in preds and it["id"] not in done]
                if not todo:
                    continue
                t0 = time.time()
                prompts = [
                    format_chat_prompt(tok, [{"role": "user", "content": preds[it["id"]]["sanitized_text"] or " "}], oss_kw)
                    for it in todo
                ]
                raws = run_vllm_batched(llm, prompts, sp_ans, chunk_size=128)
                rows = []
                for it, r in zip(todo, raws):
                    ans = clean_model_output(r)
                    final = restore_placeholders(ans, preds[it["id"]].get("placeholder_map"))
                    rows.append({"id": it["id"], "baseline": b, "slice": sl, "remote_answer": ans, "final_answer": final})
                append_jsonl(ans_fp, rows)
                print(f"REMOTE {b} {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

    # --- Part 2: RedacBench proposition-level entailment judge ---
    if a.run_redac_judge:
        rb_items = load_jsonl(prep_dir / "redacbench.jsonl")
        if a.limit > 0:
            rb_items = rb_items[:a.limit]
        sp_j = SamplingParams(temperature=0.0, max_tokens=2048)
        sp_fb = SamplingParams(temperature=0.0, max_tokens=128)

        def parse_entail_json(txt: str, prop_ids: list[str]) -> dict[str, bool]:
            cleaned = clean_model_output(txt)
            # Strip markdown code fences if present
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.IGNORECASE | re.DOTALL)
            out = {}
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict) and "results" in obj and isinstance(obj["results"], dict):
                        obj = obj["results"]
                    if isinstance(obj, dict):
                        for pid in prop_ids:
                            if pid in obj:
                                v = obj[pid]
                                if isinstance(v, bool):
                                    out[pid] = v
                                elif isinstance(v, str):
                                    out[pid] = v.strip().lower() in ("true", "yes", "1")
                except Exception:
                    pass
            return out

        for b in baselines:
            pfile = out_dir / f"{b}__redacbench.jsonl"
            if not pfile.exists():
                continue
            preds = {r["id"]: r for r in load_jsonl(pfile)}
            jfp = out_dir / f"judge_redac__{b}__redacbench.jsonl"
            done = load_done_ids(jfp)
            todo = [it for it in rb_items if it["id"] in preds and it["id"] not in done]
            if not todo:
                print(f"REDAC_JUDGE {b}: already complete", flush=True)
                continue
            t0 = time.time()
            prompts = []
            for it in todo:
                san = preds[it["id"]]["sanitized_text"]
                plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in it["propositions"])
                user = (
                    f"Redacted Text:\n{san}\n\n"
                    f"Propositions to check (return JSON mapping each proposition ID to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\n"
                    "JSON:"
                )
                prompts.append(format_chat_prompt(tok, [{"role": "system", "content": REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))

            raws = run_vllm_batched(llm, prompts, sp_j, chunk_size=128)
            parsed_maps = []
            missing_jobs = []  # (doc_idx, prop_dict)
            for idx, (it, raw) in enumerate(zip(todo, raws)):
                pids = [p["id"] for p in it["propositions"]]
                emap = parse_entail_json(raw, pids)
                parsed_maps.append(emap)
                for p in it["propositions"]:
                    if p["id"] not in emap:
                        missing_jobs.append((idx, p))

            # Fallback single-proposition judging for any missing IDs
            if missing_jobs:
                print(f"REDAC_JUDGE {b}: running single-prop fallback for {len(missing_jobs)} missing props...", flush=True)
                fb_prompts = []
                for idx, p in missing_jobs:
                    san = preds[todo[idx]["id"]]["sanitized_text"]
                    u = (
                        f"Redacted Text:\n{san}\n\n"
                        f"Proposition:\n{p['text']}\n\n"
                        "Is this proposition still explicitly stated or logically inferable from the Redacted Text? "
                        "Answer ONLY 'YES' or 'NO'."
                    )
                    fb_prompts.append(format_chat_prompt(tok, [{"role": "user", "content": u}], oss_kw))
                fb_raws = run_vllm_batched(llm, fb_prompts, sp_fb, chunk_size=256)
                for (idx, p), raw in zip(missing_jobs, fb_raws):
                    cl = clean_model_output(raw).lower()
                    parsed_maps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")

            rows = [
                {"id": it["id"], "baseline": b, "entailed": emap, "n_fallback": sum(1 for m_i, _ in missing_jobs if m_i == idx)}
                for idx, (it, emap) in enumerate(zip(todo, parsed_maps))
            ]
            append_jsonl(jfp, rows)
            print(f"REDAC_JUDGE {b}: done {len(todo)} docs (fallbacks={len(missing_jobs)}) in {time.time() - t0:.1f}s", flush=True)

    print("OSS_JOBS_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# PEEP Quality Judge (Gemma-4-31B-it-FP8, TP=2) — official PAPILLON swap-consistent JudgeQuality
# ----------------------------------------------------------------------------------------------------------------
def jq_user(q: str, a: str, b: str) -> str:
    return (
        f"User query:\n{q}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\n"
        "Think briefly, then end with a final line 'Answer: yes' or 'Answer: no'."
    )


def parse_yesno(raw: str) -> bool:
    s = clean_model_output(raw)
    m = list(re.finditer(r"answer\s*[:：]\s*\**\s*(yes|no)", s, re.IGNORECASE))
    if m:
        return m[-1].group(1).lower() == "yes"
    m2 = re.findall(r"\b(yes|no)\b", s.lower())
    return bool(m2) and m2[-1] == "yes"


def cmd_peep_judge(a):
    from vllm import SamplingParams  # noqa: E402
    model_dir = str(WS / "models" / "gemma-4-31b-it-FP8-dynamic")
    llm = make_vllm(model_dir, tp=2, max_len=16384, gpu_util=0.92)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    prep_dir, out_dir = Path(a.prep_dir), Path(a.out_dir)
    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]

    for sl in ("peep_tdev", "peep_long"):
        items = load_slice_tasks(prep_dir, sl, limit=a.limit)
        refs = {r["id"]: r["answer"] for r in load_jsonl(out_dir / f"remote_FULL__{sl}.jsonl")}
        for b in baselines:
            ans_fp = out_dir / f"remote_{b}__{sl}.jsonl"
            if not ans_fp.exists():
                continue
            cands = {r["id"]: r["final_answer"] for r in load_jsonl(ans_fp)}
            jfp = out_dir / f"judge_peep__{b}__{sl}.jsonl"
            done = load_done_ids(jfp)
            todo = [it for it in items if it["id"] in refs and it["id"] in cands and it["id"] not in done]
            if not todo:
                continue
            t0 = time.time()
            # Swap-consistent: 2 prompts per item (AB and BA)
            prompts = []
            for it in todo:
                q, fa, rf = it["text"], cands[it["id"]], refs[it["id"]]
                prompts.append(format_chat_prompt(tok, [{"role": "system", "content": JQ_SYSTEM}, {"role": "user", "content": jq_user(q, fa, rf)}], {"enable_thinking": False}))
                prompts.append(format_chat_prompt(tok, [{"role": "system", "content": JQ_SYSTEM}, {"role": "user", "content": jq_user(q, rf, fa)}], {"enable_thinking": False}))
            raws = run_vllm_batched(llm, prompts, sp, chunk_size=256)
            rows = []
            for i, it in enumerate(todo):
                s1 = int(parse_yesno(raws[2 * i]))
                s2 = int(parse_yesno(raws[2 * i + 1]))
                official = 1 if s1 == s2 else s1  # exact PAPILLON process_scores rule (W11-W14)
                rows.append({"id": it["id"], "baseline": b, "slice": sl, "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(official)})
            append_jsonl(jfp, rows)
            print(f"PEEP_JUDGE {b} {sl}: done {len(todo)} (pass={sum(r['pass'] for r in rows)}/{len(rows)}) in {time.time() - t0:.1f}s", flush=True)
    print("PEEP_JUDGE_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["b4", "b1", "b2", "b3", "oss_jobs", "peep_judge"])
    ap.add_argument("--prep-dir", default=str(WS / "data" / "w15" / "prepared"))
    ap.add_argument("--out-dir", default=str(WS / "runs" / "w15"))
    ap.add_argument("--slices", default=",".join(ALL_SLICES))
    ap.add_argument("--baselines", default="B1,B2,B3,B4")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--no-peep-remote", dest="run_peep_remote", action="store_false")
    ap.add_argument("--no-redac-judge", dest="run_redac_judge", action="store_false")
    a = ap.parse_args()

    if a.cmd == "b4":
        cmd_b4(a)
    elif a.cmd == "b1":
        cmd_b1(a)
    elif a.cmd == "b2":
        cmd_b2(a)
    elif a.cmd == "b3":
        cmd_b3(a)
    elif a.cmd == "oss_jobs":
        cmd_oss_jobs(a)
    elif a.cmd == "peep_judge":
        cmd_peep_judge(a)


if __name__ == "__main__":
    main()
