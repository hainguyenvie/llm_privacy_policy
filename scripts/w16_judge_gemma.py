"""Week 16 Local Single-GPU Judging Runner (Gemma-4-31B-it-FP8-dynamic, tp=1 on 1x L40 48 GB).

Reuses the EXACT prompts, JSON parsers, single-proposition fallback, and swap-consistent JudgeQuality
rule from unmodified scripts/w15_run.py in ONE single vLLM load (zero weight reload overhead):
  1. RedacBench proposition-level entailment judge (514 docs / 8,053 props x baselines)
  2. PEEP remote answering (matched FULL reference + candidate baselines on peep_tdev & peep_long)
  3. PEEP official PAPILLON swap-consistent JudgeQuality (AB + BA)

Resumable per (baseline, slice, id). Outputs exact JSONL filenames expected by unmodified scripts/w15_eval.py.

Usage:
  VLLM_USE_FLASHINFER_SAMPLER=0 python -u scripts/w16_judge_gemma.py --pred-dir <dir> --baselines M0,M1,M2,M2_B2
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))

from w15_run import (  # noqa: E402
    JQ_SYSTEM,
    REDAC_JUDGE_SYSTEM,
    append_jsonl,
    clean_model_output,
    format_chat_prompt,
    jq_user,
    load_done_ids,
    load_jsonl,
    load_slice_tasks,
    make_vllm,
    parse_yesno,
    restore_placeholders,
    run_vllm_batched,
)


def parse_entail_json(txt: str, prop_ids: list[str]) -> dict[str, bool]:
    cleaned = clean_model_output(txt)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", type=Path, default=WS / "data" / "w15" / "prepared")
    ap.add_argument("--pred-dir", type=Path, default=WS / "runs" / "w16")
    ap.add_argument("--baselines", default="M0,M1,M2,M2_B2")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.94)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from vllm import SamplingParams  # noqa: E402

    model_dir = str(WS / "models" / "gemma-4-31b-it-FP8-dynamic")
    llm = make_vllm(model_dir, tp=a.tp, max_len=a.max_len, gpu_util=a.gpu_util)
    tok = llm.get_tokenizer()
    gkw = {"enable_thinking": False}
    max_in = a.max_len - 1280

    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]

    # --------------------------------------------------------------------------------
    # 1. RedacBench proposition-level entailment judge (514 docs, 8,053 props)
    # --------------------------------------------------------------------------------
    rb_items = load_jsonl(a.prep_dir / "redacbench.jsonl")
    if a.limit > 0:
        rb_items = rb_items[:a.limit]
    sp_j = SamplingParams(temperature=0.0, max_tokens=1200)
    sp_fb = SamplingParams(temperature=0.0, max_tokens=32)

    for b in baselines:
        pfile = a.pred_dir / f"{b}__redacbench.jsonl"
        if not pfile.exists():
            print(f"REDAC_JUDGE {b}: missing {pfile}, skipping", flush=True)
            continue
        preds = {r["id"]: r for r in load_jsonl(pfile)}
        jfp = a.pred_dir / f"judge_redac__{b}__redacbench.jsonl"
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
            prompts.append(format_chat_prompt(tok, [{"role": "system", "content": REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], gkw))

        raws = run_vllm_batched(llm, prompts, sp_j, chunk_size=64, max_input_tokens=max_in)
        parsed_maps = []
        missing_jobs = []
        for idx, (it, raw) in enumerate(zip(todo, raws)):
            pids = [p["id"] for p in it["propositions"]]
            emap = parse_entail_json(raw, pids)
            parsed_maps.append(emap)
            for p in it["propositions"]:
                if p["id"] not in emap:
                    missing_jobs.append((idx, p))

        if missing_jobs:
            print(f"REDAC_JUDGE {b}: single-prop fallback for {len(missing_jobs)} missing props...", flush=True)
            fb_prompts = []
            for idx, p in missing_jobs:
                san = preds[todo[idx]["id"]]["sanitized_text"]
                u = (
                    f"Redacted Text:\n{san}\n\n"
                    f"Proposition:\n{p['text']}\n\n"
                    "Is this proposition still explicitly stated or logically inferable from the Redacted Text? "
                    "Answer ONLY 'YES' or 'NO'."
                )
                fb_prompts.append(format_chat_prompt(tok, [{"role": "user", "content": u}], gkw))
            fb_raws = run_vllm_batched(llm, fb_prompts, sp_fb, chunk_size=128, max_input_tokens=max_in)
            for (idx, p), raw in zip(missing_jobs, fb_raws):
                cl = clean_model_output(raw).lower()
                parsed_maps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")

        rows = [
            {"id": it["id"], "baseline": b, "judge_model": "gemma-4-31b-it-FP8-dynamic", "entailed": emap,
             "n_fallback": sum(1 for m_i, _ in missing_jobs if m_i == idx)}
            for idx, (it, emap) in enumerate(zip(todo, parsed_maps))
        ]
        append_jsonl(jfp, rows)
        print(f"REDAC_JUDGE {b}: done {len(todo)} docs (fallbacks={len(missing_jobs)}) in {time.time() - t0:.1f}s", flush=True)

    # --------------------------------------------------------------------------------
    # 2. PEEP Remote Answering (matched FULL reference + candidate baselines)
    # --------------------------------------------------------------------------------
    sp_ans = SamplingParams(temperature=0.0, max_tokens=1024)
    for sl in ("peep_tdev", "peep_long"):
        items = load_slice_tasks(a.prep_dir, sl, limit=a.limit)
        ref_fp = a.pred_dir / f"remote_FULL_gemma__{sl}.jsonl"
        done = load_done_ids(ref_fp)
        todo = [it for it in items if it["id"] not in done]
        if todo:
            t0 = time.time()
            prompts = [format_chat_prompt(tok, [{"role": "user", "content": it["text"]}], gkw) for it in todo]
            raws = run_vllm_batched(llm, prompts, sp_ans, chunk_size=64, max_input_tokens=max_in)
            append_jsonl(ref_fp, [{"id": it["id"], "answer": clean_model_output(r), "raw": r} for it, r in zip(todo, raws)])
            print(f"REMOTE FULL_gemma {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

        for b in baselines:
            pfile = a.pred_dir / f"{b}__{sl}.jsonl"
            if not pfile.exists():
                continue
            preds = {r["id"]: r for r in load_jsonl(pfile)}
            ans_fp = a.pred_dir / f"remote_{b}__{sl}.jsonl"
            done = load_done_ids(ans_fp)
            todo = [it for it in items if it["id"] in preds and it["id"] not in done]
            if not todo:
                continue
            t0 = time.time()
            prompts = [
                format_chat_prompt(tok, [{"role": "user", "content": preds[it["id"]]["sanitized_text"] or " "}], gkw)
                for it in todo
            ]
            raws = run_vllm_batched(llm, prompts, sp_ans, chunk_size=64, max_input_tokens=max_in)
            rows = []
            for it, r in zip(todo, raws):
                ans = clean_model_output(r)
                final = restore_placeholders(ans, preds[it["id"]].get("placeholder_map"))
                rows.append({"id": it["id"], "baseline": b, "slice": sl, "remote_answer": ans, "final_answer": final})
            append_jsonl(ans_fp, rows)
            print(f"REMOTE {b} {sl}: done {len(todo)} in {time.time() - t0:.1f}s", flush=True)

    # --------------------------------------------------------------------------------
    # 3. PEEP Official Swap-Consistent JudgeQuality (AB + BA)
    # --------------------------------------------------------------------------------
    sp_jq = SamplingParams(temperature=0.0, max_tokens=256)
    for sl in ("peep_tdev", "peep_long"):
        items = load_slice_tasks(a.prep_dir, sl, limit=a.limit)
        refs = {r["id"]: r["answer"] for r in load_jsonl(a.pred_dir / f"remote_FULL_gemma__{sl}.jsonl")}
        for b in baselines:
            ans_fp = a.pred_dir / f"remote_{b}__{sl}.jsonl"
            if not ans_fp.exists():
                continue
            cands = {r["id"]: r["final_answer"] for r in load_jsonl(ans_fp)}
            jfp = a.pred_dir / f"judge_peep__{b}__{sl}.jsonl"
            done = load_done_ids(jfp)
            todo = [it for it in items if it["id"] in refs and it["id"] in cands and it["id"] not in done]
            if not todo:
                continue
            t0 = time.time()
            prompts = []
            for it in todo:
                q, fa, rf = it["text"], cands[it["id"]], refs[it["id"]]
                prompts.append(format_chat_prompt(tok, [{"role": "system", "content": JQ_SYSTEM}, {"role": "user", "content": jq_user(q, fa, rf)}], gkw))
                prompts.append(format_chat_prompt(tok, [{"role": "system", "content": JQ_SYSTEM}, {"role": "user", "content": jq_user(q, rf, fa)}], gkw))
            raws = run_vllm_batched(llm, prompts, sp_jq, chunk_size=128, max_input_tokens=max_in)
            rows = []
            for i, it in enumerate(todo):
                s1 = int(parse_yesno(raws[2 * i]))
                s2 = int(parse_yesno(raws[2 * i + 1]))
                official = 1 if s1 == s2 else s1
                rows.append({"id": it["id"], "baseline": b, "slice": sl, "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(official)})
            append_jsonl(jfp, rows)
            print(f"PEEP_JUDGE {b} {sl}: done {len(todo)} (pass={sum(r['pass'] for r in rows)}/{len(rows)}) in {time.time() - t0:.1f}s", flush=True)

    print("W16_JUDGE_GEMMA_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
