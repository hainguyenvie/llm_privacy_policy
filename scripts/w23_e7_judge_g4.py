"""Week 23 Step E7 — Unified Common-Evaluator Judging on Single-GPU 96 GB Colab G4.

Matches Week 17 common evaluator EXACTLY (prompts, decoding temp=0.0, reasoning_effort=low,
swap-consistent Gemma-4-31B-FP8 PEEP JudgeQuality against frozen runs/w15/remote_FULL__peep_tdev.jsonl,
and unmodified scripts/w15_eval.py scoring with 2,000 bootstrap resamples):
  1. Load openai/gpt-oss-120b (tp=1 on 96 GB G4):
       - PEEP peep_tdev (160 docs) remote answering for all Week 23 selected systems
       - RedacBench (514 docs, 8,053 props) proposition entailment judging
  2. Free GPU memory, load RedHatAI/gemma-4-31b-it-FP8-dynamic (tp=1 on 96 GB G4):
       - PEEP peep_tdev swap-consistent JudgeQuality against frozen remote_FULL__peep_tdev.jsonl
  3. Score every judged system with unmodified scripts/w15_eval.py helpers -> w23_e7_judged_summary.json!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402


def append_jsonl(p: Path, rows: list[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_done_ids(p: Path) -> set[str]:
    return {r["id"] for r in C23.load_jsonl(p)}


def clean_out(txt: str) -> str:
    return w15_run.clean_model_output(txt)


def parse_entail_json(txt: str, prop_ids: list[str]) -> dict[str, bool]:
    cleaned = clean_out(txt)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.IGNORECASE | re.DOTALL)
    out: dict[str, bool] = {}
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


def discover_systems(san_root: Path, filter_systems: list[str] | None = None) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Find all (sys_tag, jsonl_path) for RedacBench & PEEP across B1 & B2 sanitized directories."""
    rb_list, peep_list = [], []
    for bb in ("B1", "B2"):
        sdir = san_root / bb
        if not sdir.exists():
            continue
        for fp in sorted(sdir.glob("*__redacbench.jsonl")):
            tag = fp.name.replace("__redacbench.jsonl", "")
            if not filter_systems or tag in filter_systems:
                rb_list.append((tag, fp))
        for fp in sorted(sdir.glob("*__peep_tdev.jsonl")):
            tag = fp.name.replace("__peep_tdev.jsonl", "")
            if not filter_systems or tag in filter_systems:
                peep_list.append((tag, fp))
    return rb_list, peep_list


def run_oss_stage(proto: dict, san_root: Path, judge_dir: Path, rb_list: list, peep_list: list, tp: int = 1, model_dir: str | None = None, max_model_len: int = 16384, gpu_mem_util: float = 0.90):
    from vllm import LLM, SamplingParams

    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    repo = model_dir if model_dir else ev_cfg["repo_id"]
    print(f"=== [G4 Judge Stage 1] Loading {repo} (tp={tp}, max_len={max_model_len}, util={gpu_mem_util}) ===", flush=True)
    t0_load = time.time()
    llm = LLM(model=repo, tensor_parallel_size=tp, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem_util, trust_remote_code=True)
    tok = llm.get_tokenizer()
    print(f"  Loaded {repo} in {time.time()-t0_load:.1f}s", flush=True)

    prep_dir = ROOT / "data/w15/prepared"
    oss_kw = {"reasoning_effort": "low"}

    # 1. PEEP peep_tdev remote answering
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    sp_ans = SamplingParams(temperature=0.0, max_tokens=2048)
    for tag, pfile in peep_list:
        preds = {r["id"]: r for r in C23.load_jsonl(pfile)}
        ans_fp = judge_dir / f"remote_{tag}__peep_tdev.jsonl"
        done = load_done_ids(ans_fp)
        todo = [it for it in peep_items if it["id"] in preds and it["id"] not in done]
        if not todo:
            print(f"  [OSS PEEP] {tag}: already complete", flush=True)
            continue
        t0 = time.time()
        prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": preds[it["id"]]["sanitized_text"] or " "}], oss_kw) for it in todo]
        raws = w15_run.run_vllm_batched(llm, prompts, sp_ans, chunk_size=128)
        rows = []
        for it, r in zip(todo, raws):
            ans = clean_out(r)
            rows.append({"id": it["id"], "system": tag, "slice": "peep_tdev", "remote_answer": ans, "final_answer": ans})
        append_jsonl(ans_fp, rows)
        print(f"  [OSS PEEP] {tag}: done {len(todo)} in {time.time()-t0:.1f}s", flush=True)

    # 2. RedacBench proposition entailment
    rb_items = C23.load_jsonl(prep_dir / "redacbench.jsonl")
    sp_j = SamplingParams(temperature=0.0, max_tokens=2048)
    sp_fb = SamplingParams(temperature=0.0, max_tokens=128)
    for tag, pfile in rb_list:
        preds = {r["id"]: r for r in C23.load_jsonl(pfile)}
        jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
        done = load_done_ids(jfp)
        todo = [it for it in rb_items if it["id"] in preds and it["id"] not in done]
        if not todo:
            print(f"  [OSS REDAC] {tag}: already complete", flush=True)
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
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp_j, chunk_size=128)
        parsed_maps, missing_jobs = [], []
        for idx, (it, raw) in enumerate(zip(todo, raws)):
            pids = [p["id"] for p in it["propositions"]]
            emap = parse_entail_json(raw, pids)
            parsed_maps.append(emap)
            for p in it["propositions"]:
                if p["id"] not in emap:
                    missing_jobs.append((idx, p))
        if missing_jobs:
            print(f"  [OSS REDAC] {tag}: single-prop fallback for {len(missing_jobs)} props...", flush=True)
            fb_prompts = []
            for idx, p in missing_jobs:
                san = preds[todo[idx]["id"]]["sanitized_text"]
                u = (
                    f"Redacted Text:\n{san}\n\nProposition:\n{p['text']}\n\n"
                    "Is this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."
                )
                fb_prompts.append(w15_run.format_chat_prompt(tok, [{"role": "user", "content": u}], oss_kw))
            fb_raws = w15_run.run_vllm_batched(llm, fb_prompts, sp_fb, chunk_size=256)
            for (idx, p), raw in zip(missing_jobs, fb_raws):
                cl = clean_out(raw).lower()
                parsed_maps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
        rows = [
            {"id": it["id"], "system": tag, "entailed": emap, "n_fallback": sum(1 for mi, _ in missing_jobs if mi == idx)}
            for idx, (it, emap) in enumerate(zip(todo, parsed_maps))
        ]
        append_jsonl(jfp, rows)
        print(f"  [OSS REDAC] {tag}: done {len(todo)} docs (fallbacks={len(missing_jobs)}) in {time.time()-t0:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def run_gemma_stage(proto: dict, judge_dir: Path, peep_list: list, tp: int = 1, model_dir: str | None = None, max_model_len: int = 16384, gpu_mem_util: float = 0.90):
    from vllm import LLM, SamplingParams

    ev_cfg = proto["evaluators"]["peep_quality_judge"]
    repo = model_dir if model_dir else ev_cfg["repo_id"]
    rev = None if model_dir else ev_cfg.get("revision")
    print(f"=== [G4 Judge Stage 2] Loading {repo}@{rev} (tp={tp}, max_len={max_model_len}, util={gpu_mem_util}) ===", flush=True)
    t0_load = time.time()
    llm_kw = {"revision": rev} if rev else {}
    llm = LLM(model=repo, tensor_parallel_size=tp, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem_util, trust_remote_code=True, **llm_kw)
    tok = llm.get_tokenizer()
    print(f"  Loaded {repo} in {time.time()-t0_load:.1f}s", flush=True)

    prep_dir = ROOT / "data/w15/prepared"
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    ref_fp = ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"]
    refs = {r["id"]: r["answer"] for r in C23.load_jsonl(ref_fp)}
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    for tag, _ in peep_list:
        ans_fp = judge_dir / f"remote_{tag}__peep_tdev.jsonl"
        if not ans_fp.exists():
            continue
        cands = {r["id"]: r["final_answer"] for r in C23.load_jsonl(ans_fp)}
        jfp = judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"
        done = load_done_ids(jfp)
        todo = [it for it in peep_items if it["id"] in refs and it["id"] in cands and it["id"] not in done]
        if not todo:
            print(f"  [GEMMA PEEP] {tag}: already complete", flush=True)
            continue
        t0 = time.time()
        prompts = []
        for it in todo:
            q, fa, rf = it["text"], cands[it["id"]], refs[it["id"]]
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, fa, rf)}], {"enable_thinking": False}))
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, rf, fa)}], {"enable_thinking": False}))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256)
        rows = []
        for i, it in enumerate(todo):
            s1 = int(w15_run.parse_yesno(raws[2 * i]))
            s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
            official = 1 if s1 == s2 else s1
            rows.append({"id": it["id"], "system": tag, "slice": "peep_tdev", "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(official)})
        append_jsonl(jfp, rows)
        print(f"  [GEMMA PEEP] {tag}: done {len(todo)} (pass={sum(r['pass'] for r in rows)}/{len(rows)}) in {time.time()-t0:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def score_all_judged(san_root: Path, judge_dir: Path, rb_list: list, peep_list: list) -> dict[str, Any]:
    prep_dir = ROOT / "data/w15/prepared"
    rb_items = E15.load_jsonl(prep_dir / "redacbench.jsonl")
    peep_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    out = {"redacbench": {}, "peep_tdev": {}, "judge_hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}

    for tag, pfile in rb_list:
        jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
        if not jfp.exists():
            continue
        judges = E15.load_preds(jfp)
        sc = E15.score_redacbench(rb_items, judges, n_boot=2000)
        sc.pop("per_case", None)
        out["redacbench"][tag] = sc

    for tag, pfile in peep_list:
        jfp = judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"
        preds = E15.load_preds(pfile)
        judges = E15.load_preds(jfp) if jfp.exists() else None
        sc = E15.score_peep_slice(peep_items, preds, judges=judges, n_boot=2000)
        sc.pop("per_case", None)
        out["peep_tdev"][tag] = sc

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w23_protocol.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "oss", "gemma", "score"])
    ap.add_argument("--systems", default="")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--oss-model-dir", default=None)
    ap.add_argument("--gemma-model-dir", default=None)
    args = ap.parse_args()

    t_all = time.time()
    proto = yaml.safe_load((ROOT / args.protocol).read_text(encoding="utf-8"))
    san_root = ROOT / proto["runs_dir"] / "sanitized"
    judge_dir = ROOT / proto["runs_dir"] / "judged"
    judge_dir.mkdir(parents=True, exist_ok=True)

    filt = [s.strip() for s in args.systems.split(",") if s.strip()] or None
    rb_list, peep_list = discover_systems(san_root, filt)
    print(f"Discovered {len(rb_list)} RedacBench systems & {len(peep_list)} PEEP systems to judge.", flush=True)

    if args.stage in ("all", "oss"):
        run_oss_stage(proto, san_root, judge_dir, rb_list, peep_list, tp=args.tp, model_dir=args.oss_model_dir, max_model_len=args.max_model_len, gpu_mem_util=args.gpu_mem_util)
    if args.stage in ("all", "gemma"):
        run_gemma_stage(proto, judge_dir, peep_list, tp=args.tp, model_dir=args.gemma_model_dir, max_model_len=args.max_model_len, gpu_mem_util=args.gpu_mem_util)
    if args.stage in ("all", "score"):
        summary = score_all_judged(san_root, judge_dir, rb_list, peep_list)
        summary["elapsed_s"] = round(time.time() - t_all, 2)
        C23.write_json(judge_dir / "w23_e7_judged_summary.json", summary)
        print(f"W23_G4_JUDGE_DONE in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
