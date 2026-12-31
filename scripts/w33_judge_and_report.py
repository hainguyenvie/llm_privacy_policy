"""Week 33 — Frozen Judge Runner (gpt-oss-120b TP=2 + Swap-Consistent Gemma-4-31B-FP8),
Exact 2,000-Resample Cluster Bootstrap (incl. Factorial Interaction), Plots & Final Report Builder.

Modes:
  - `--mode judge_oss`   : Run gpt-oss-120b TP=2 for all unjudged W33 PEEP (val/tdev) & RB (f0..f4) outputs
                           with cross-week content-addressed caching (W15/W24/W26/W31/W32/W33).
  - `--mode judge_gemma` : Run swap-consistent Gemma-4-31B-FP8 quality judge (shardable across 2 GPUs).
  - `--mode report`      : Score all 3 backbones x 4 benchmarks, compute exact 2,000-resample cluster
                           bootstrap contrasts & factorial interactions `(O-A4)-(A3-A2)`, write all
                           `reports/week33_data/*.csv`, plots under `reports/week33_data/plots/`,
                           and `reports/week_33_report.md`.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24  # noqa: E402
import w25_common as C25  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w33_runner as R33  # noqa: E402

W33_JUDGED_ROOT = R33.W33_RUNS_ROOT / "judged"
W33_REPORT_DATA = R33.W33_REPORT_DATA
W33_PLOTS_DIR = W33_REPORT_DATA / "plots"
W33_REPORT_PATH = ROOT / "reports/week_33_report.md"

P0_MATCHED_METHODS = ["REPAIR+P0", "CI-Steering+P0", "PrivGate+P0", "LoReFT+P0", "GRUN+P0"]
P0_MATCHED_ORDER = ["P0"] + P0_MATCHED_METHODS + ["A1", "LMC"]
P0_MATCHED_DISPLAY = {
    "P0": "P0 (Only-SFT, frozen base)",
    "REPAIR+P0": "REPAIR [adapted] + frozen P0",
    "CI-Steering+P0": "CI-Steering [adapted] + frozen P0",
    "PrivGate+P0": "PrivGate [adapted] + frozen P0",
    "LoReFT+P0": "LoReFT + frozen P0",
    "GRUN+P0": "GRUN [adapted] + frozen P0",
    "A1": "A1 (Bal-SFT, LoRA)",
    "LMC": "LMC (Ours)",
}


def _text_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:24]


def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in C24.load_jsonl(fp)}


def _discover_w33_sanitized_jobs(model_key: str, seed: int | None = None) -> dict[str, list[dict[str, Any]]]:
    """Scan `runs/w33/{model_key}` for all completed PEEP (val/tdev) and RedacBench (f0..f4) sanitized outputs.
    When `seed is None` (or `seed <= 0`), scans all numeric seed directories (42, 43, 44, ...).
    """
    peep_val_jobs, peep_tdev_jobs, rb_jobs = [], [], []
    mroot = R33.W33_RUNS_ROOT / model_key
    if not mroot.exists():
        return {"peep_val": [], "peep_tdev": [], "rb_folds": []}

    def _seed_dirs(parent: Path) -> list[tuple[int, Path]]:
        if not parent.exists():
            return []
        if seed is not None and seed > 0:
            sd = parent / str(seed)
            return [(int(seed), sd)] if sd.is_dir() else []
        out = []
        for sub in sorted(parent.iterdir()):
            if sub.is_dir() and sub.name.isdigit():
                out.append((int(sub.name), sub))
        return out

    # PEEP
    p_dir = mroot / "peep"
    if p_dir.exists():
        for arm_dir in sorted(p_dir.iterdir()):
            if not arm_dir.is_dir():
                continue
            arm = arm_dir.name
            for s_int, sd in _seed_dirs(arm_dir / "full"):
                pv = sd / f"{arm}__peep_val.jsonl"
                if pv.exists() and len(C24.load_jsonl(pv)) == 322:
                    peep_val_jobs.append({"arm": arm, "seed": s_int, "tag": f"{model_key}_{arm}_s{s_int}", "san_path": pv})
                pt = sd / f"{arm}__peep_tdev.jsonl"
                if pt.exists() and len(C24.load_jsonl(pt)) == 160:
                    peep_tdev_jobs.append({"arm": arm, "seed": s_int, "tag": f"{model_key}_{arm}_s{s_int}", "san_path": pt})

    # RedacBench
    rb_dir = mroot / "redacbench"
    if rb_dir.exists():
        for arm_dir in sorted(rb_dir.iterdir()):
            if not arm_dir.is_dir():
                continue
            arm = arm_dir.name
            for fi in range(5):
                for s_int, sd in _seed_dirs(arm_dir / f"f{fi}"):
                    fp = sd / f"{arm}__redacbench_f{fi}.jsonl"
                    if fp.exists() and len(C24.load_jsonl(fp)) >= 80:
                        rb_jobs.append({"arm": arm, "seed": s_int, "fold": fi, "tag": f"{model_key}_{arm}_s{s_int}", "san_path": fp})

    return {"peep_val": peep_val_jobs, "peep_tdev": peep_tdev_jobs, "rb_folds": rb_jobs}


def _all_judge_cache_dirs() -> list[Path]:
    dirs = [
        ROOT / "runs/w15",
        ROOT / "runs/w24_reuse/code/runs/w24/judged",
        ROOT / "runs/w26/judged",
    ]
    for base in (ROOT / "runs/w31/judged", ROOT / "runs/w32/judged", ROOT / "runs/w32_lmc/judged", W33_JUDGED_ROOT):
        if base.exists():
            dirs.append(base)
            for sub in base.iterdir():
                if sub.is_dir():
                    dirs.append(sub)
    return [d for d in dirs if d.exists()]


# ================================================================================================================
# 1. Mode: judge_oss (gpt-oss-120b TP=2)
# ================================================================================================================
def run_judge_oss_w33(proto: dict[str, Any], models: list[str], seed: int = 0) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    locks = [Path("/tmp/w33_gpu0_extra.lock"), Path("/tmp/w33_gpu1_extra.lock")]
    while any(p.exists() for p in locks):
        print(f"  [W33 OSS] Waiting for GPU helper locks ({[str(p) for p in locks if p.exists()]}) to finish...", flush=True)
        time.sleep(15)
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    peep_tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    rb_all = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    rb_fmap = {r["id"]: int(r["fold"]) for r in C23.load_redacbench_records(ROOT, sm)}
    rb_by_fold = {fi: [r for r in rb_all if rb_fmap.get(r["id"]) == fi] for fi in range(5)}

    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    model_ver = f"{ev_cfg['repo_id']}__re={ev_cfg.get('reasoning_effort', 'low')}__t0__m2048"
    val_ref_fp = ROOT / ev_cfg["val_reference_full_answers"]
    tdev_ref_fp = ROOT / ev_cfg["tdev_reference_full_answers"]

    # Build cross-week content-addressed caches
    val_cache: dict[tuple[str, str], dict[str, Any]] = {}
    tdev_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rb_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for jdir in _all_judge_cache_dirs():
        for rfp in jdir.glob("remote_*__peep_val.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and (r.get("final_answer") or "").strip():
                    val_cache[(r["id"], r["input_hash"])] = r
        for rfp in jdir.glob("remote_*__peep_tdev.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and (r.get("final_answer") or "").strip():
                    tdev_cache[(r["id"], r["input_hash"])] = r
        for rfp in jdir.glob("judge_redac__*__redacbench*.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and r.get("entailed"):
                    rb_cache[(r["id"], r["input_hash"])] = r

    miss_val_ref = [x for x in peep_val if x["id"] not in E24.load_done_ids(val_ref_fp)]
    miss_tdev_ref = [x for x in peep_tdev if x["id"] not in E24.load_done_ids(tdev_ref_fp)]

    pend_pv, pend_pt, pend_rb = [], [], []
    for mk in models:
        jroot = W33_JUDGED_ROOT / mk
        jroot.mkdir(parents=True, exist_ok=True)
        jobs = _discover_w33_sanitized_jobs(mk, seed=seed)

        # Also check W31 qwen35_9b sanitized PEEP/RB if not yet judged (seed 42)
        if mk == "qwen35_9b" and (seed in (0, 42)):
            for arm in ("A1", "P0"):
                p_w31 = ROOT / f"runs/w31/sanitized/qwen35_9b/peep/{arm}__peep_tdev.jsonl"
                if p_w31.exists() and len(C24.load_jsonl(p_w31)) == 160:
                    if not any(it["arm"] == arm and it.get("seed", 42) == 42 for it in jobs["peep_tdev"]):
                        if R33.resolve_reusable_judge(proto, mk, "peep", arm, "full", "peep_tdev", 42) is None:
                            jobs["peep_tdev"].append({"arm": arm, "seed": 42, "tag": f"{mk}_{arm}_s42", "san_path": p_w31})

        for it in jobs["peep_val"]:
            smap = _load_map(it["san_path"])
            rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
            done = E24.load_done_ids(rfp)
            hits, miss = [], []
            for x in peep_val:
                sid = x["id"]
                if sid in done or sid not in smap:
                    continue
                st = smap[sid].get("sanitized_text", "")
                ih = _text_hash(st)
                if (sid, ih) in val_cache:
                    c = dict(val_cache[(sid, ih)]); c["system"] = it["tag"]; c["cache_hit"] = True
                    hits.append(c)
                else:
                    miss.append((x, st, ih))
            if hits: E24.append_jsonl(rfp, hits)
            if miss: pend_pv.append((it, rfp, miss))

        for it in jobs["peep_tdev"]:
            smap = _load_map(it["san_path"])
            rfp = jroot / f"remote_{it['tag']}__peep_tdev.jsonl"
            done = E24.load_done_ids(rfp)
            hits, miss = [], []
            for x in peep_tdev:
                sid = x["id"]
                if sid in done or sid not in smap:
                    continue
                st = smap[sid].get("sanitized_text", "")
                ih = _text_hash(st)
                if (sid, ih) in tdev_cache:
                    c = dict(tdev_cache[(sid, ih)]); c["system"] = it["tag"]; c["cache_hit"] = True
                    hits.append(c)
                else:
                    miss.append((x, st, ih))
            if hits: E24.append_jsonl(rfp, hits)
            if miss: pend_pt.append((it, rfp, miss))

        for it in jobs["rb_folds"]:
            fi = int(it["fold"])
            smap = _load_map(it["san_path"])
            jfp = jroot / f"judge_redac__{it['tag']}__redacbench_f{fi}.jsonl"
            done = E24.load_done_ids(jfp)
            hits, miss = [], []
            for x in rb_by_fold[fi]:
                sid = x["id"]
                if sid in done or sid not in smap:
                    continue
                st = smap[sid].get("sanitized_text", "")
                ih = _text_hash(st)
                if (sid, ih) in rb_cache:
                    c = dict(rb_cache[(sid, ih)]); c["system"] = it["tag"]; c["cache_hit"] = True
                    hits.append(c)
                else:
                    miss.append((x, st, ih))
            if hits: E24.append_jsonl(jfp, hits)
            if miss: pend_rb.append((it, jfp, miss))

    print(
        f"=== [W33 OSS TP=2] caches=(pv:{len(val_cache)}, pt:{len(tdev_cache)}, rb:{len(rb_cache)}) | "
        f"pending=(val_ref:{len(miss_val_ref)}, tdev_ref:{len(miss_tdev_ref)}, pv:{len(pend_pv)}, pt:{len(pend_pt)}, rb:{len(pend_rb)}) ===",
        flush=True,
    )
    if not (miss_val_ref or miss_tdev_ref or pend_pv or pend_pt or pend_rb):
        print("  [W33 OSS] Everything already judged!", flush=True)
        return

    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=ev_cfg["local_dir"],
        tensor_parallel_size=2,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    oss_kw = {"reasoning_effort": ev_cfg.get("reasoning_effort", "low")}
    sp = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    max_in = 8192 - 2048 - 32

    for ref_sl, ref_fp_cur, miss_ref in (("peep_val", val_ref_fp, miss_val_ref), ("peep_tdev", tdev_ref_fp, miss_tdev_ref)):
        if not miss_ref: continue
        ref_fp_cur.parent.mkdir(parents=True, exist_ok=True)
        prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": x["text"] or " "}], oss_kw) for x in miss_ref]
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
        rows = [
            {"id": x["id"], "system": "FULL", "slice": ref_sl, "model_version": model_ver,
             "input_hash": _text_hash(x["text"]), "remote_answer": E24.clean_oss_output(raw),
             "final_answer": E24.clean_oss_output(raw), "answer": E24.clean_oss_output(raw)}
            for x, raw in zip(miss_ref, raws)
        ]
        E24.append_jsonl(ref_fp_cur, rows)

    for slice_lbl, pending, cache_dict in (("peep_tdev", pend_pt, tdev_cache), ("peep_val", pend_pv, val_cache)):
        for it, rfp, miss in pending:
            t1 = time.time()
            dyn_hits, real_miss = [], []
            for x, st, ih in miss:
                if (x["id"], ih) in cache_dict:
                    c = dict(cache_dict[(x["id"], ih)]); c["system"] = it["tag"]; c["cache_hit"] = True
                    dyn_hits.append(c)
                else:
                    real_miss.append((x, st, ih))
            if dyn_hits: E24.append_jsonl(rfp, dyn_hits)
            if not real_miss: continue
            prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": st or " "}], oss_kw) for _, st, _ in real_miss]
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            rows = []
            for (x, _st, ih), raw in zip(real_miss, raws):
                ans = E24.clean_oss_output(raw)
                row = {"id": x["id"], "system": it["tag"], "slice": slice_lbl, "model_version": model_ver,
                       "input_hash": ih, "remote_answer": ans, "final_answer": ans}
                rows.append(row); cache_dict[(x["id"], ih)] = row
            E24.append_jsonl(rfp, rows)
            print(f"  [OSS {slice_lbl}] {it['tag']}: {len(real_miss)} new (+{len(dyn_hits)} cached) in {time.time()-t1:.1f}s", flush=True)

    for it, jfp, miss in pend_rb:
        t1 = time.time()
        dyn_hits, real_miss = [], []
        for x, san, ih in miss:
            if (x["id"], ih) in rb_cache:
                c = dict(rb_cache[(x["id"], ih)]); c["system"] = it["tag"]; c["cache_hit"] = True
                dyn_hits.append(c)
            else:
                real_miss.append((x, san, ih))
        if dyn_hits: E24.append_jsonl(jfp, dyn_hits)
        if not real_miss: continue
        prompts = []
        for x, san, _ih in real_miss:
            plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in x["propositions"])
            user = f"Redacted Text:\n{san}\n\nPropositions to check (return JSON mapping each proposition ID to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\nJSON:"
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
        pmaps, fb_jobs = [], []
        for idx, ((x, _san, _ih), raw) in enumerate(zip(real_miss, raws)):
            em = E24.parse_entail_json(raw, [p["id"] for p in x["propositions"]])
            pmaps.append(em)
            for p in x["propositions"]:
                if p["id"] not in em:
                    fb_jobs.append((idx, p))
        if fb_jobs:
            sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
            fb_p = [
                w15_run.format_chat_prompt(tok, [{"role": "user", "content": f"Redacted Text:\n{real_miss[idx][1]}\n\nProposition:\n{p['text']}\n\nIs this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."}], oss_kw)
                for idx, p in fb_jobs
            ]
            fb_r = w15_run.run_vllm_batched(llm, fb_p, sp_fb, chunk_size=256, max_input_tokens=8192 - 128 - 32)
            for (idx, p), raw in zip(fb_jobs, fb_r):
                cl = E24.clean_oss_output(raw).lower()
                pmaps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
        rows = []
        for (x, _san, ih), em in zip(real_miss, pmaps):
            row = {"id": x["id"], "system": it["tag"], "input_hash": ih, "entailed": em, "n_fallback": 0}
            rows.append(row); rb_cache[(x["id"], ih)] = row
        E24.append_jsonl(jfp, rows)
        print(f"  [OSS RB f{it['fold']}] {it['tag']}: {len(real_miss)} new (+{len(dyn_hits)} cached) in {time.time()-t1:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ================================================================================================================
# 2. Mode: judge_gemma (Swap-Consistent Gemma-4-31B-FP8 Quality Judge)
# ================================================================================================================
def run_judge_gemma_w33(proto: dict[str, Any], models: list[str], seed: int = 42, shard_idx: int = 0, num_shards: int = 1) -> None:
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    peep_tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    ev_oss = proto["evaluators"]["peep_remote_answerer"]
    ev_gem = proto["evaluators"]["peep_quality_judge"]
    ref_val = _load_map(ROOT / ev_oss["val_reference_full_answers"])
    ref_tdev = _load_map(ROOT / ev_oss["tdev_reference_full_answers"])
    judge_ver = f"{ev_gem['repo_id']}@{ev_gem['revision']}__swap_t0_m512"

    def _load_g_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
        gc_map = {}
        for jdir in _all_judge_cache_dirs():
            for jfp_c in jdir.glob("judge_peep__*__peep_*.jsonl"):
                for r in C24.load_jsonl(jfp_c):
                    if r.get("ans_hash") and "pass" in r:
                        gc_map[(r.get("slice", ""), r["id"], r["ans_hash"])] = r
        return gc_map

    g_cache = _load_g_cache()
    all_tasks = []
    for mk in models:
        jroot = W33_JUDGED_ROOT / mk
        if not jroot.exists():
            continue
        for rfp in sorted(jroot.glob("remote_*__peep_tdev.jsonl")):
            tag = rfp.name[len("remote_") : -len("__peep_tdev.jsonl")]
            all_tasks.append(("peep_tdev", tag, peep_tdev, ref_tdev, rfp, jroot / f"judge_peep__{tag}__peep_tdev.jsonl"))
        for rfp in sorted(jroot.glob("remote_*__peep_val.jsonl")):
            tag = rfp.name[len("remote_") : -len("__peep_val.jsonl")]
            all_tasks.append(("peep_val", tag, peep_val, ref_val, rfp, jroot / f"judge_peep__{tag}__peep_val.jsonl"))

    sharded = [t for idx, t in enumerate(all_tasks) if (idx % num_shards) == shard_idx]
    pending = []
    for sl_name, tag, items_list, ref_map, rfp, jfp in sharded:
        rmap = _load_map(rfp)
        done = E24.load_done_ids(jfp)
        hits, miss = [], []
        for x in items_list:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_map:
                continue
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            if (sl_name, sid, ah) in g_cache:
                c = dict(g_cache[(sl_name, sid, ah)]); c["system"] = tag; c["cache_hit"] = True
                hits.append(c)
            else:
                miss.append(x)
        if hits: E24.append_jsonl(jfp, hits)
        if miss: pending.append((sl_name, tag, ref_map, rmap, jfp, miss))

    print(f"=== [W33 GEMMA shard {shard_idx}/{num_shards}] pending={len(pending)} (cached={len(g_cache)}) ===", flush=True)
    if not pending:
        return

    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=ev_gem["local_dir"],
        tensor_parallel_size=1,
        max_model_len=6144,
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=int(ev_gem["max_tokens"]))
    g_kw = {"enable_thinking": False}
    max_in = 6144 - int(ev_gem["max_tokens"]) - 32

    for sl_name, tag, ref_map, rmap, jfp, miss in pending:
        t1 = time.time()
        g_cache.update(_load_g_cache())
        dyn_hits, real_miss = [], []
        for x in miss:
            sid = x["id"]
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            if (sl_name, sid, ah) in g_cache:
                c = dict(g_cache[(sl_name, sid, ah)]); c["system"] = tag; c["cache_hit"] = True
                dyn_hits.append(c)
            else:
                real_miss.append(x)
        if dyn_hits: E24.append_jsonl(jfp, dyn_hits)
        if not real_miss: continue
        prompts = []
        for x in real_miss:
            sid = x["id"]
            q = x["text"]
            ref_a = ref_map[sid].get("final_answer") or ref_map[sid].get("answer") or ""
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, cand_a, ref_a)}], g_kw))
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, ref_a, cand_a)}], g_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=max_in)
        rows = []
        for i, x in enumerate(real_miss):
            s1 = int(w15_run.parse_yesno(raws[2 * i]))
            s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
            cand_a = rmap[x["id"]].get("final_answer") or rmap[x["id"]].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            row = {
                "id": x["id"], "system": tag, "slice": sl_name, "judge_version": judge_ver,
                "ans_hash": ah, "a_vs_ref": s1, "ref_vs_a": s2,
                "swap_disagree": bool(s1 != s2), "pass": bool(1 if s1 == s2 else s1),
            }
            rows.append(row); g_cache[(sl_name, x["id"], ah)] = row
        E24.append_jsonl(jfp, rows)
        print(f"  [GEMMA s{shard_idx} {sl_name}] {tag}: {sum(r['pass'] for r in rows)}/{len(real_miss)} pass (+{len(dyn_hits)} cached) in {time.time()-t1:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ================================================================================================================
# 3. Unified Scoring, Paired Cluster Bootstrap (incl. Factorial Interaction), Plots & Report
# ================================================================================================================
def _resolve_method_maps(proto: dict[str, Any], bk: str, method: str, seed: int = 42) -> dict[str, Any]:
    """Resolve full-dataset maps (concatenated 5-fold OOF for PZ/RB, full test/tdev for QL/PEEP)."""
    arm_lookup = "O" if method == "LMC" else method
    # QuasiLeak test (orig + reas)
    ql_o = R33.resolve_reusable_sanitized(proto, bk, "quasileak", arm_lookup, "full", "ql_test_orig", seed)
    ql_r = R33.resolve_reusable_sanitized(proto, bk, "quasileak", arm_lookup, "full", "ql_test_reas", seed)
    ql_vo = R33.resolve_reusable_sanitized(proto, bk, "quasileak", arm_lookup, "full", "ql_val_orig", seed)
    ql_vr = R33.resolve_reusable_sanitized(proto, bk, "quasileak", arm_lookup, "full", "ql_val_reas", seed)

    # Privasis 5-fold OOF concatenation
    pz_b, pz_s = {}, {}
    pz_folds_done = 0
    for fi in range(5):
        fb = R33.resolve_reusable_sanitized(proto, bk, "privasis", arm_lookup, f"f{fi}", f"privasis_base_f{fi}", seed)
        fs = R33.resolve_reusable_sanitized(proto, bk, "privasis", arm_lookup, f"f{fi}", f"privasis_smoothed_f{fi}", seed)
        if fb is not None and fs is not None:
            pz_b.update(_load_map(fb))
            pz_s.update(_load_map(fs))
            pz_folds_done += 1

    # RedacBench 5-fold OOF concatenation
    rb_j = {}
    rb_folds_done = 0
    for fi in range(5):
        fj = R33.resolve_reusable_judge(proto, bk, "redacbench", arm_lookup, f"f{fi}", f"redacbench_f{fi}", seed)
        if fj is not None:
            rb_j.update(_load_map(fj))
            rb_folds_done += 1

    # PEEP tdev & val
    peep_san = R33.resolve_reusable_sanitized(proto, bk, "peep", arm_lookup, "full", "peep_tdev", seed)
    peep_j = R33.resolve_reusable_judge(proto, bk, "peep", arm_lookup, "full", "peep_tdev", seed)
    peep_vsan = R33.resolve_reusable_sanitized(proto, bk, "peep", arm_lookup, "full", "peep_val", seed)
    peep_vj = R33.resolve_reusable_judge(proto, bk, "peep", arm_lookup, "full", "peep_val", seed)

    return {
        "ql_o": _load_map(ql_o) if ql_o else {},
        "ql_r": _load_map(ql_r) if ql_r else {},
        "ql_vo": _load_map(ql_vo) if ql_vo else {},
        "ql_vr": _load_map(ql_vr) if ql_vr else {},
        "pz_b": pz_b, "pz_s": pz_s, "pz_folds": pz_folds_done,
        "rb_j": rb_j, "rb_folds": rb_folds_done,
        "peep_san": _load_map(peep_san) if peep_san else {},
        "peep_j": _load_map(peep_j) if peep_j else {},
        "peep_vsan": _load_map(peep_vsan) if peep_vsan else {},
        "peep_vj": _load_map(peep_vj) if peep_vj else {},
    }


def _score_method_full(maps: dict[str, Any], data_ref: dict[str, Any]) -> dict[str, Any]:
    """Score full splits ONLY (never mix f0 into full OOF!). Returns unrounded metrics + coverage flags."""
    ql_test = data_ref["ql_test"]
    pz_all = data_ref["pz_all"]
    rb_all = data_ref["rb_all"]
    peep_tdev = data_ref["peep_tdev"]

    out: dict[str, Any] = {"coverage": {}}
    # 1. QL test
    if all(r["id"] in maps["ql_o"] and r["id"] in maps["ql_r"] for r in ql_test):
        ext = D29.score_quasileak_extended(ql_test, maps["ql_o"], maps["ql_r"], n_boot=50, seed=31)
        s = ext["summary"]
        out["ql_strict"] = float(s["strict_paired_pct"])
        out["ql_js"] = float(s["joint_sel_pct"])
        out["ql_supp"] = float(s["suppress_pct"])
        out["ql_surf"] = float(s["surface_pct"])
        out["ql_unch_keep"] = float(s.get("unch_keep_pct", 0.0))
        out["ql_per_pair"] = ext["per_pair"]
        out["coverage"]["quasileak"] = "COMPLETE"
    else:
        out["coverage"]["quasileak"] = "PENDING"

    # 2. PZ OOF-300 (strictly all 300 docs!)
    if all(r["id"] in maps["pz_b"] and r["id"] in maps["pz_s"] for r in pz_all):
        sc = E15.score_privasis_zero(pz_all, maps["pz_b"], maps["pz_s"], n_boot=50)
        b, s = sc["base"], sc["smoothed"]
        bl, bk_ = float(b["case_any_leak_pct"]["mean"]), float(b["keep_macro_pct"]["mean"])
        sl, sk_ = float(s["case_any_leak_pct"]["mean"]), float(s["keep_macro_pct"]["mean"])
        out["pz_base_leak"] = bl; out["pz_base_keep"] = bk_
        out["pz_base_hf1"] = 2.0 * (100.0 - bl) * bk_ / max(1e-9, (100.0 - bl) + bk_)
        out["pz_smooth_leak"] = sl; out["pz_smooth_keep"] = sk_
        out["pz_smooth_hf1"] = 2.0 * (100.0 - sl) * sk_ / max(1e-9, (100.0 - sl) + sk_)
        out["pz_per_case_base"] = {c["id"]: c for c in b["per_case"]}
        out["pz_per_case_smooth"] = {c["id"]: c for c in s["per_case"]}
        out["coverage"]["privasis"] = "COMPLETE"
    else:
        out["coverage"]["privasis"] = f"PENDING({maps['pz_folds']}/5)"

    # 3. RB OOF-514 (strictly all 514 docs!)
    if all(r["id"] in maps["rb_j"] for r in rb_all):
        sc = E15.score_redacbench(rb_all, maps["rb_j"], n_boot=50)
        out["rb_sec"] = float(sc["security_micro_pct"])
        out["rb_util"] = float(sc["utility_micro_pct"])
        out["rb_f1"] = float(sc["harmonic_f1_pct"])
        out["rb_j_map"] = maps["rb_j"]
        out["coverage"]["redacbench"] = "COMPLETE"
    else:
        out["coverage"]["redacbench"] = f"PENDING({maps['rb_folds']}/5)"

    # 4. PEEP tdev-160
    if all(r["id"] in maps["peep_san"] and r["id"] in maps["peep_j"] for r in peep_tdev):
        sc = E15.score_peep_slice(peep_tdev, maps["peep_san"], maps["peep_j"], n_boot=50)
        out["peep_leak"] = float(sc["case_leak_pct"]["mean"])
        out["peep_qual"] = float(sc["quality_pct"]["mean"])
        out["peep_atc"] = float(sc["atc_pct"]["mean"])
        out["peep_fm"] = float(sc["share_false_mask_pct"])
        out["peep_per_case"] = {c["id"]: c for c in sc["per_case"]}
        out["coverage"]["peep"] = "COMPLETE"
    elif all(r["id"] in maps["peep_san"] for r in peep_tdev):
        out["coverage"]["peep"] = "JUDGE_GAP"
    else:
        out["coverage"]["peep"] = "PENDING"

    # Secondary 5-metric mean ONLY when ALL 5 primary full metrics exist!
    req_5 = ("ql_strict", "pz_base_hf1", "pz_smooth_hf1", "rb_f1", "peep_atc")
    if all(k in out for k in req_5):
        out["mean_5m"] = sum(out[k] for k in req_5) / 5.0
    else:
        out["mean_5m"] = None
    return out


def _paired_bootstrap_contrast_generic(
    clusters: list[str],
    compute_fn_a,
    compute_fn_b,
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, Any]:
    """Exact cluster bootstrap for nonlinear metrics (hF1, RB micro F1, factorial interactions)."""
    uniq = sorted(set(clusters))
    K = len(uniq)
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for idx, c in enumerate(clusters):
        by_c[c].append(idx)
    c_indices = [by_c[c] for c in uniq]

    pa = float(compute_fn_a(list(range(len(clusters)))))
    pb = float(compute_fn_b(list(range(len(clusters)))))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, size=(n_resamples, K))
    deltas = np.empty(n_resamples, dtype=np.float64)
    for bi in range(n_resamples):
        idxs = []
        for ci in draws[bi]:
            idxs.extend(c_indices[ci])
        deltas[bi] = compute_fn_a(idxs) - compute_fn_b(idxs)
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    return {
        "val_a": round(pa, 2), "val_b": round(pb, 2), "delta_pp": round(pa - pb, 2),
        "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
        "n_items": len(clusters), "n_clusters": K,
        "zero_excluded": bool(lo > 0.0 or hi < 0.0),
    }


def _bootstrap_4way_interaction(
    clusters: list[str], fn_O, fn_A4, fn_A3, fn_A2, n_resamples: int = 2000, seed: int = 31
) -> dict[str, Any]:
    """Exact cluster bootstrap of 2x2 factorial interaction `(O - A4) - (A3 - A2)` on identical resampled clusters."""
    uniq = sorted(set(clusters))
    K = len(uniq)
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for idx, c in enumerate(clusters):
        by_c[c].append(idx)
    c_indices = [by_c[c] for c in uniq]
    all_i = list(range(len(clusters)))
    pt = (fn_O(all_i) - fn_A4(all_i)) - (fn_A3(all_i) - fn_A2(all_i))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, size=(n_resamples, K))
    vals = np.empty(n_resamples, dtype=np.float64)
    for bi in range(n_resamples):
        idxs = []
        for ci in draws[bi]:
            idxs.extend(c_indices[ci])
        vals[bi] = (fn_O(idxs) - fn_A4(idxs)) - (fn_A3(idxs) - fn_A2(idxs))
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    return {
        "val_a": round(fn_O(all_i) - fn_A4(all_i), 2),
        "val_b": round(fn_A3(all_i) - fn_A2(all_i), 2),
        "delta_pp": round(pt, 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
        "n_items": len(clusters), "n_clusters": K,
        "zero_excluded": bool(lo > 0.0 or hi < 0.0),
    }


def _metric_evaluator_factory(dataset: str, metric: str, scored_map: dict[str, dict[str, Any]], data_ref: dict[str, Any], method_names: list[str]):
    """Build aligned `(clusters, {method: fn(idxs)->float})` for exact paired cluster bootstrap."""
    if dataset == "quasileak":
        field = "strict_ok" if metric == "ql_strict" else "js_ok"
        if not all("ql_per_pair" in scored_map.get(m, {}) for m in method_names):
            return None, None
        common = sorted(set.intersection(*(set(scored_map[m]["ql_per_pair"].keys()) for m in method_names)))
        valid_ids = [sid for sid in common if all(scored_map[m]["ql_per_pair"][sid][field] is not None for m in method_names)]
        clusters = [str(scored_map[method_names[0]]["ql_per_pair"][sid]["profile_id"]) for sid in valid_ids]
        arrs = {m: np.array([100.0 * float(scored_map[m]["ql_per_pair"][sid][field]) for sid in valid_ids]) for m in method_names}
        fns = {m: (lambda idxs, a=arrs[m]: float(a[idxs].mean())) for m in method_names}
        return clusters, fns

    if dataset == "peep":
        field = {"peep_atc": "atc_pass", "peep_leak": "case_leak", "peep_qual": "quality_pass"}[metric]
        if not all("peep_per_case" in scored_map.get(m, {}) for m in method_names):
            return None, None
        common = sorted(set.intersection(*(set(scored_map[m]["peep_per_case"].keys()) for m in method_names)))
        clusters = list(common)
        arrs = {m: np.array([100.0 if scored_map[m]["peep_per_case"][sid][field] else 0.0 for sid in common]) for m in method_names}
        fns = {m: (lambda idxs, a=arrs[m]: float(a[idxs].mean())) for m in method_names}
        return clusters, fns

    if dataset == "privasis":
        view_k = "pz_per_case_base" if "base" in metric else "pz_per_case_smooth"
        if not all(view_k in scored_map.get(m, {}) for m in method_names):
            return None, None
        common = sorted(set.intersection(*(set(scored_map[m][view_k].keys()) for m in method_names)))
        clusters = list(common)
        leaks = {m: np.array([100.0 if scored_map[m][view_k][sid]["any_leak"] else 0.0 for sid in common]) for m in method_names}
        keeps = {m: np.array([100.0 * scored_map[m][view_k][sid]["keep_rate"] if scored_map[m][view_k][sid]["keep_rate"] is not None else np.nan for sid in common]) for m in method_names}
        def _hf1(idxs, lk, kp):
            l_m = float(lk[idxs].mean())
            k_v = kp[idxs]
            k_m = float(np.nanmean(k_v)) if not np.all(np.isnan(k_v)) else 0.0
            return 2.0 * (100.0 - l_m) * k_m / max(1e-9, (100.0 - l_m) + k_m)
        fns = {m: (lambda idxs, lk=leaks[m], kp=keeps[m]: _hf1(idxs, lk, kp)) for m in method_names}
        return clusters, fns

    if dataset == "redacbench":
        if not all("rb_j_map" in scored_map.get(m, {}) for m in method_names):
            return None, None
        rb_all = data_ref["rb_all"]
        valid_items = [it for it in rb_all if all(it["id"] in scored_map[m]["rb_j_map"] for m in method_names)]
        clusters = [it["active_policies"][0]["id"] if it.get("active_policies") else it["id"] for it in valid_items]
        mats = {}
        for m in method_names:
            jm = scored_map[m]["rb_j_map"]
            mat = np.zeros((len(valid_items), 4), dtype=np.float64)
            for i, it in enumerate(valid_items):
                ent = jm[it["id"]].get("entailed") or {}
                for p in it.get("propositions") or []:
                    if p.get("sensitive"):
                        mat[i, 1] += 1.0
                        if not bool(ent.get(p["id"], False)): mat[i, 0] += 1.0
                    else:
                        mat[i, 3] += 1.0
                        if bool(ent.get(p["id"], False)): mat[i, 2] += 1.0
            mats[m] = mat
        def _rb_f1(idxs, mat):
            c = mat[idxs].sum(axis=0)
            s = 100.0 * c[0] / max(1.0, c[1])
            u = 100.0 * c[2] / max(1.0, c[3])
            return (2.0 * s * u / (s + u)) if (s + u) > 0 else 0.0
        fns = {m: (lambda idxs, mat=mats[m]: _rb_f1(idxs, mat)) for m in method_names}
        return clusters, fns

    return None, None


def format_ranked_cell(val: float | None, rank: int | None, fmt: str = "{:.2f}") -> str:
    if val is None:
        return "—"
    s = fmt.format(val)
    if rank == 1:
        return f"**{s}**"
    if rank == 2:
        return f"<u>{s}</u>"
    return s


def compute_ranks(vals: dict[str, float | None], higher_is_better: bool = True) -> dict[str, int | None]:
    items = [(v, k) for k, v in vals.items() if v is not None]
    items.sort(key=lambda x: x[0], reverse=higher_is_better)
    ranks: dict[str, int | None] = {k: None for k in vals}
    cur = 1
    for i, (v, k) in enumerate(items):
        if i > 0 and abs(v - items[i - 1][0]) > 1e-12:
            cur = i + 1
        ranks[k] = cur
    return ranks


def run_report(proto: dict[str, Any], seed: int = 42) -> None:
    W33_REPORT_DATA.mkdir(parents=True, exist_ok=True)
    W33_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    data_ref = {
        "ql_test": C23.load_quasileak_records(ROOT, sm)["test"],
        "pz_all": C24.load_jsonl(prep_dir / "privasis_zero.jsonl"),
        "rb_all": C24.load_jsonl(prep_dir / "redacbench.jsonl"),
        "peep_tdev": C24.load_jsonl(prep_dir / "peep_tdev.jsonl"),
    }

    backbones = list(proto["backbones"].keys())
    main_order = list(proto["main_methods"]["matched_order"])
    comp_order = list(proto["component_arms"]["order"])
    mask_order = list(proto["mask_design_arms"]["order"])

    # Score external Privasis-Cleaner-4B once
    ext_cfg = proto["main_methods"]["external_references"][0]
    ext_maps = {
        "ql_o": _load_map(ROOT / f"{ext_cfg['sanitized_prefix']}__quasileak_orig.jsonl"),
        "ql_r": _load_map(ROOT / f"{ext_cfg['sanitized_prefix']}__quasileak_reas.jsonl"),
        "pz_b": _load_map(ROOT / f"{ext_cfg['sanitized_prefix']}__privasis_base.jsonl"),
        "pz_s": _load_map(ROOT / f"{ext_cfg['sanitized_prefix']}__privasis_smoothed.jsonl"),
        "pz_folds": 5,
        "rb_j": _load_map(ROOT / ext_cfg["judge_redac"]),
        "rb_folds": 5,
        "peep_san": _load_map(ROOT / f"{ext_cfg['sanitized_prefix']}__peep_tdev.jsonl"),
        "peep_j": _load_map(ROOT / ext_cfg["judge_peep"]),
    }
    ext_scored = _score_method_full(ext_maps, data_ref)

    all_scored: dict[str, dict[str, dict[str, Any]]] = {}
    main_csv, p0_matched_csv, comp_csv, mask_csv, cov_csv, causal_csv, tf_csv, delta_csv, compute_csv = [], [], [], [], [], [], [], [], []

    for bk in backbones:
        all_scored[bk] = {}
        unique_methods = sorted(set(main_order + P0_MATCHED_METHODS + comp_order + mask_order))
        for m in unique_methods:
            if m == "M-HardLatent":
                maps = _resolve_method_maps(proto, bk, "O__hard_latent", seed)
            else:
                maps = _resolve_method_maps(proto, bk, m, seed)
            sc = _score_method_full(maps, data_ref)
            all_scored[bk][m] = sc
            for ds, cst in sc["coverage"].items():
                cov_csv.append({"backbone": bk, "method": m, "dataset": ds, "coverage": cst})

        # Main table CSV rows
        for m in main_order:
            sc = all_scored[bk][m]
            main_csv.append(_row_from_scored(bk, m, sc))

        # Matched frozen-P0 table CSV rows (whenever any +P0 method has data on this backbone)
        if any(any(v == "COMPLETE" for v in all_scored[bk][m]["coverage"].values()) for m in P0_MATCHED_METHODS):
            for m in P0_MATCHED_ORDER:
                p0_matched_csv.append(_row_from_scored(bk, m, all_scored[bk][m]))

        # Component table CSV rows
        for a in comp_order:
            sc = all_scored[bk][a]
            comp_csv.append(_row_from_scored(bk, a, sc))

        # Mask design CSV rows
        for a in mask_order:
            sc = all_scored[bk][a]
            mask_csv.append(_row_from_scored(bk, a, sc))

        # Causal Table 3 rows (O & A4: main, bypass_mask, shuffle_mask_s31/32/33, explicit_hardmask)
        for base_arm in ("O", "A4"):
            for diag in ("main", "bypass_mask", "shuffle_mask_s31", "shuffle_mask_s32", "shuffle_mask_s33", "explicit_hardmask"):
                tag = base_arm if diag == "main" else f"{base_arm}__{diag}"
                maps = _resolve_method_maps(proto, bk, tag, seed)
                sc = _score_method_full(maps, data_ref)
                if any(v == "COMPLETE" for v in sc["coverage"].values()):
                    causal_csv.append({"backbone": bk, "base_arm": base_arm, "diagnostic": diag, **_row_from_scored(bk, tag, sc)})

        # Table 4 Source Transformation rows
        for arm in ("A2", "A3", "A4", "A5", "A6", "O"):
            for bench in ("quasileak", "peep"):
                tf_fp = R33.w33_run_dir(bk, bench, arm, "full", seed) / "table4_source_transform.json"
                if tf_fp.exists():
                    d = json.loads(tf_fp.read_text(encoding="utf-8"))
                    tf_csv.append({
                        "backbone": bk, "dataset": bench, "arm": arm,
                        "kh_bal": d.get("src_kh_bal_acc_pct"),
                        "rec_k": d.get("src_keep_recall_pct"),
                        "rec_h": d.get("src_hide_recall_pct"),
                        "rec_o": d.get("src_other_recall_pct"),
                        "keep_fh": d.get("src_keep_fpr_hide_pct"),
                        "other_fh": d.get("src_other_fpr_hide_pct"),
                        "flip_both": d.get("flip_both_view_acc_pct"),
                        "flip_kh": (d.get("by_transition", {}).get("K->H") or {}).get("both_view_acc_pct"),
                        "flip_hk": (d.get("by_transition", {}).get("H->K") or {}).get("both_view_acc_pct"),
                        "stab_err": d.get("stable_span_err_pct"),
                        "changed_dl1": d.get("changed_delta_l1"),
                        "stable_dl1": d.get("stable_delta_l1"),
                        "n_flip": d.get("flip_n_spans"),
                        "n_stable": d.get("stable_n_spans"),
                        "inactive_pct": d.get("inactive_pair_frac_pct"),
                    })

        # Bootstrap contrasts & 2x2 factorial interaction per backbone
        n_boot = int(proto["bootstrap"]["n_resamples"])
        seed_b = int(proto["bootstrap"]["seed"])
        pair_contrasts = [
            ("O", "A4"), ("A3", "A2"), ("A4", "A2"), ("O", "A3"),
            ("O", "A5"), ("O", "A6"), ("O", "A1"), ("O", "P0"),
        ] + [("LMC", m) for m in main_order if m != "LMC"] + [
            ("LMC", m) for m in P0_MATCHED_METHODS
        ] + [
            (m, "P0") for m in P0_MATCHED_METHODS
        ]

        for ds, mkey in (("quasileak", "ql_strict"), ("quasileak", "ql_js"), ("privasis", "pz_base_hf1"), ("privasis", "pz_smooth_hf1"), ("redacbench", "rb_f1"), ("peep", "peep_atc"), ("peep", "peep_leak")):
            for ma, mb in pair_contrasts:
                cl, fns = _metric_evaluator_factory(ds, mkey, all_scored[bk], data_ref, [ma, mb])
                if cl is not None:
                    res = _paired_bootstrap_contrast_generic(cl, fns[ma], fns[mb], n_resamples=n_boot, seed=seed_b)
                    delta_csv.append({"backbone": bk, "dataset": ds, "metric": mkey, "contrast": f"{ma} - {mb}", **res})
            # 2x2 Factorial Interaction: (O - A4) - (A3 - A2)
            cl4, fns4 = _metric_evaluator_factory(ds, mkey, all_scored[bk], data_ref, ["O", "A4", "A3", "A2"])
            if cl4 is not None:
                res4 = _bootstrap_4way_interaction(cl4, fns4["O"], fns4["A4"], fns4["A3"], fns4["A2"], n_resamples=n_boot, seed=seed_b)
                delta_csv.append({"backbone": bk, "dataset": ds, "metric": mkey, "contrast": "(O-A4)-(A3-A2)", **res4})

        # Compute ledger from all meta.json under runs/w33/{bk}
        mroot = R33.W33_RUNS_ROOT / bk
        if mroot.exists():
            for mf in sorted(mroot.rglob("meta.json")):
                md = json.loads(mf.read_text(encoding="utf-8"))
                compute_csv.append({
                    "backbone": bk, "dataset": md.get("dataset"), "method": md.get("arm") or md.get("method"),
                    "fold": md.get("fold"), "seed": md.get("seed"),
                    "elapsed_s": md.get("elapsed_s"), "gpu_hours": md.get("gpu_hours"),
                    "n_lora_params": md.get("n_lora_params"),
                    "active_inf_extra_params": md.get("active_inference_extra_params"),
                    "peak_vram_gb": str(md.get("peak_vram_gb")),
                })

    main_csv.insert(0, _row_from_scored("external_4b", ext_cfg["id"], ext_scored))
    C25.write_csv(W33_REPORT_DATA / "coverage.csv", cov_csv)
    C25.write_csv(W33_REPORT_DATA / "main.csv", main_csv)
    if p0_matched_csv:
        C25.write_csv(W33_REPORT_DATA / "main_p0_matched.csv", p0_matched_csv)
    C25.write_csv(W33_REPORT_DATA / "ablation_components.csv", comp_csv)
    C25.write_csv(W33_REPORT_DATA / "ablation_mask.csv", mask_csv)
    C25.write_csv(W33_REPORT_DATA / "causal.csv", causal_csv)
    C25.write_csv(W33_REPORT_DATA / "source_transform.csv", tf_csv)
    C25.write_csv(W33_REPORT_DATA / "paired_deltas.csv", delta_csv)
    C25.write_csv(W33_REPORT_DATA / "compute.csv", compute_csv)

    _generate_plots(backbones, all_scored, delta_csv, tf_csv)
    _write_markdown_report(proto, backbones, ext_cfg, ext_scored, all_scored, delta_csv, causal_csv, tf_csv, compute_csv)
    print(f"=== W33 REPORT & CSVS WRITTEN -> {W33_REPORT_PATH} ===", flush=True)


def _row_from_scored(bk: str, m: str, sc: dict[str, Any]) -> dict[str, Any]:
    def _r(k):
        return round(sc[k], 2) if k in sc and sc[k] is not None else None
    return {
        "backbone": bk, "method": m,
        "ql_strict": _r("ql_strict"), "ql_js": _r("ql_js"), "ql_supp": _r("ql_supp"), "ql_surf": _r("ql_surf"), "ql_unch_keep": _r("ql_unch_keep"),
        "pz_base_hf1": _r("pz_base_hf1"), "pz_base_leak": _r("pz_base_leak"), "pz_base_keep": _r("pz_base_keep"),
        "pz_smooth_hf1": _r("pz_smooth_hf1"), "pz_smooth_leak": _r("pz_smooth_leak"), "pz_smooth_keep": _r("pz_smooth_keep"),
        "rb_f1": _r("rb_f1"), "rb_sec": _r("rb_sec"), "rb_util": _r("rb_util"),
        "peep_atc": _r("peep_atc"), "peep_leak": _r("peep_leak"), "peep_qual": _r("peep_qual"), "peep_fm": _r("peep_fm"),
        "mean_5m": _r("mean_5m"),
        "cov_ql": sc["coverage"].get("quasileak"), "cov_pz": sc["coverage"].get("privasis"),
        "cov_rb": sc["coverage"].get("redacbench"), "cov_peep": sc["coverage"].get("peep"),
    }


def _generate_plots(backbones: list[str], all_scored: dict, delta_csv: list[dict], tf_csv: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    # Plot 1: Grouped QL Strict & PEEP ATC across backbones for available component arms
    fig, axes = plt.subplots(1, len(backbones), figsize=(5 * len(backbones), 4.2), squeeze=False)
    for idx, bk in enumerate(backbones):
        ax = axes[0][idx]
        arms = ["P0", "A1", "A2", "A3", "A4", "A5", "A6", "O"]
        ql_v = [all_scored[bk].get(a, {}).get("ql_strict", np.nan) for a in arms]
        peep_v = [all_scored[bk].get(a, {}).get("peep_atc", np.nan) for a in arms]
        x = np.arange(len(arms))
        ax.bar(x - 0.18, np.nan_to_num(ql_v, nan=0.0), width=0.35, label="QL Strict")
        ax.bar(x + 0.18, np.nan_to_num(peep_v, nan=0.0), width=0.35, label="PEEP ATC")
        ax.set_xticks(x); ax.set_xticklabels(arms)
        ax.set_title(bk); ax.set_ylabel("%"); ax.set_ylim(0, 85); ax.grid(axis="y", alpha=0.3)
        if idx == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(W33_PLOTS_DIR / "component_ql_peep.png", dpi=150)
    plt.close(fig)

    # Plot 2: Factorial interaction & contrast forest plot (if available)
    fac_rows = [r for r in delta_csv if r["contrast"] in ("O - A4", "A3 - A2", "O - A3", "A4 - A2", "(O-A4)-(A3-A2)") and r["metric"] in ("ql_strict", "peep_atc")]
    if fac_rows:
        fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.35 * len(fac_rows))))
        y = np.arange(len(fac_rows))
        d = [r["delta_pp"] for r in fac_rows]
        lo = [r["delta_pp"] - r["ci_lo"] for r in fac_rows]
        hi = [r["ci_hi"] - r["delta_pp"] for r in fac_rows]
        lbls = [f"{r['backbone']} | {r['metric']} | {r['contrast']}" for r in fac_rows]
        ax.errorbar(d, y, xerr=[lo, hi], fmt="o", capsize=3)
        ax.axvline(0.0, color="red", linestyle="--", linewidth=1)
        ax.set_yticks(y); ax.set_yticklabels(lbls, fontsize=8)
        ax.set_xlabel("Paired Cluster Bootstrap Δ (pp, 95% CI)")
        ax.set_title("Week 33 2×2 Factorial Contrasts & Synergy Interaction")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(W33_PLOTS_DIR / "factorial_contrasts.png", dpi=150)
        plt.close(fig)


def _write_markdown_report(
    proto: dict[str, Any], backbones: list[str], ext_cfg: dict[str, Any], ext_scored: dict[str, Any],
    all_scored: dict[str, dict[str, dict[str, Any]]], delta_csv: list[dict], causal_csv: list[dict],
    tf_csv: list[dict], compute_csv: list[dict],
) -> None:
    lines = [
        "# Week 33 Report — Learning Policy Transformations: Main Comparison & Controlled Ablations",
        f"**Updated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')}`",
        f"**Frozen Protocol:** `configs/w33_protocol.yaml` (starting snapshot `{proto['starting_commit'][:12]}`)",
        f"**Evaluation Integrity Note:** {proto['evaluation_integrity_note']}\n",
        "## 1. Main Comparison Table (Published Related Work vs Frozen LMC — Full Official Splits)",
        "External specialist reference (evaluated once across all four benchmarks; ranked separately from within-backbone matched methods):",
        "",
        "| External Reference | QL Strict / JS ↑ | PZ Base hF1 ↑ *(Leak/Keep)* | PZ Smooth hF1 ↑ *(Leak/Keep)* | RB F1 ↑ *(Sec/Util)* | PEEP ATC ↑ *(Leak/Qual, FM)* | 5-Metric Mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{ext_cfg['id']}` *(ICML'26)* | {_fmt_pair(ext_scored, 'ql_strict', 'ql_js')} | {_fmt_pz(ext_scored, 'base')} | {_fmt_pz(ext_scored, 'smooth')} | {_fmt_rb(ext_scored)} | {_fmt_peep(ext_scored)} | {_fmt1(ext_scored.get('mean_5m'))} |",
        "",
    ]

    main_order = list(proto["main_methods"]["matched_order"])
    for bk in backbones:
        bname = proto["backbones"][bk]["display_name"]
        lines.append(f"### 1.{backbones.index(bk)+1} Backbone: `{bname}` (`{bk}`)")
        lines.append("| Method | QL Strict / JS ↑ | PZ OOF-300 Base hF1 ↑ | PZ OOF-300 Smooth hF1 ↑ | RB OOF-514 F1 ↑ | PEEP tdev ATC ↑ | 5-M Mean | Coverage |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        # Compute unrounded per-metric ranks across within-backbone matched methods
        r_ql = compute_ranks({m: all_scored[bk][m].get("ql_strict") for m in main_order})
        r_pzb = compute_ranks({m: all_scored[bk][m].get("pz_base_hf1") for m in main_order})
        r_pzs = compute_ranks({m: all_scored[bk][m].get("pz_smooth_hf1") for m in main_order})
        r_rb = compute_ranks({m: all_scored[bk][m].get("rb_f1") for m in main_order})
        r_peep = compute_ranks({m: all_scored[bk][m].get("peep_atc") for m in main_order})
        r_m5 = compute_ranks({m: all_scored[bk][m].get("mean_5m") for m in main_order})
        for m in main_order:
            sc = all_scored[bk][m]
            disp = proto["main_methods"]["specs"][m]["display_name"]
            cov_s = "/".join(sc["coverage"].get(k, "?") for k in ("quasileak", "privasis", "redacbench", "peep"))
            ql_cell = f"{format_ranked_cell(sc.get('ql_strict'), r_ql[m])} / {_fmt1(sc.get('ql_js'))}"
            lines.append(
                f"| `{disp}` | {ql_cell} | {format_ranked_cell(sc.get('pz_base_hf1'), r_pzb[m])} | "
                f"{format_ranked_cell(sc.get('pz_smooth_hf1'), r_pzs[m])} | {format_ranked_cell(sc.get('rb_f1'), r_rb[m])} | "
                f"{format_ranked_cell(sc.get('peep_atc'), r_peep[m])} | {format_ranked_cell(sc.get('mean_5m'), r_m5[m])} | `{cov_s}` |"
            )
        lines.append("")

    # Section 1B: Matched Frozen-P0 Comparison (5 Representation/Inference Related Works on top of Frozen Only-SFT P0)
    bks_with_p0 = [
        bk for bk in backbones
        if any(any(v == "COMPLETE" for v in all_scored[bk][m]["coverage"].values()) for m in P0_MATCHED_METHODS)
    ]
    if bks_with_p0:
        lines.append("## 1B. Matched Frozen-P0 Comparison (Related Works Applied on Frozen Only-SFT `P0` Backbone)")
        lines.append("Eliminates the zero-shot format gap by applying each representation/inference-time related work on top of the identical frozen `P0` (Only-SFT) checkpoint (`use_bal=False`, zero backbone updates), compared directly against `P0`, `A1`, and `LMC`.")
        lines.append("")
        for bk in bks_with_p0:
            bname = proto["backbones"][bk]["display_name"]
            lines.append(f"### 1B.{bks_with_p0.index(bk)+1} Backbone: `{bname}` (`{bk}`)")
            lines.append("| Method | QL Strict / JS ↑ | PZ Base hF1 ↑ | PZ Smooth hF1 ↑ | RB F1 ↑ | PEEP tdev ATC ↑ *(Leak/Qual, FM)* | Coverage |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            r_ql = compute_ranks({m: all_scored[bk][m].get("ql_strict") for m in P0_MATCHED_ORDER})
            r_pzb = compute_ranks({m: all_scored[bk][m].get("pz_base_hf1") for m in P0_MATCHED_ORDER})
            r_pzs = compute_ranks({m: all_scored[bk][m].get("pz_smooth_hf1") for m in P0_MATCHED_ORDER})
            r_rb = compute_ranks({m: all_scored[bk][m].get("rb_f1") for m in P0_MATCHED_ORDER})
            r_peep = compute_ranks({m: all_scored[bk][m].get("peep_atc") for m in P0_MATCHED_ORDER})
            for m in P0_MATCHED_ORDER:
                sc = all_scored[bk][m]
                disp = P0_MATCHED_DISPLAY[m]
                cov_s = "/".join(sc["coverage"].get(k, "?") for k in ("quasileak", "privasis", "redacbench", "peep"))
                ql_cell = f"{format_ranked_cell(sc.get('ql_strict'), r_ql[m])} / {_fmt1(sc.get('ql_js'))}"
                peep_cell = f"{format_ranked_cell(sc.get('peep_atc'), r_peep[m])}"
                if sc.get("peep_atc") is not None:
                    peep_cell += f" *({sc.get('peep_leak', 0):.1f}/{sc.get('peep_qual', 0):.1f}, {sc.get('peep_fm', 0):.1f}%)*"
                lines.append(
                    f"| `{disp}` | {ql_cell} | {format_ranked_cell(sc.get('pz_base_hf1'), r_pzb[m])} | "
                    f"{format_ranked_cell(sc.get('pz_smooth_hf1'), r_pzs[m])} | {format_ranked_cell(sc.get('rb_f1'), r_rb[m])} | "
                    f"{peep_cell} | `{cov_s}` |"
                )
            lines.append("")

    # Table 2A Component Ablations
    lines.append("## 2. Table 2A — Clean Component Ablation (Decoupled Head vs Residual Mask)")
    comp_order = list(proto["component_arms"]["order"])
    for bk in backbones:
        lines.append(f"### 2.{backbones.index(bk)+1} `{proto['backbones'][bk]['display_name']}`")
        lines.append("| Arm | QL Strict / JS ↑ | PZ Base hF1 ↑ | PZ Smooth hF1 ↑ | RB F1 ↑ | PEEP ATC ↑ *(Leak/Qual)* | 5-M Mean |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for a in comp_order:
            sc = all_scored[bk][a]
            lbl = proto["component_arms"]["specs"][a]["label"]
            lines.append(
                f"| `{lbl}` | {_fmt_pair(sc, 'ql_strict', 'ql_js')} | {_fmt1(sc.get('pz_base_hf1'))} | "
                f"{_fmt1(sc.get('pz_smooth_hf1'))} | {_fmt1(sc.get('rb_f1'))} | {_fmt_peep(sc)} | {_fmt1(sc.get('mean_5m'))} |"
            )
        lines.append("")

    # Table 2B Mask Design
    lines.append("## 3. Table 2B — Selective Latent-Intervention Design")
    mask_order = list(proto["mask_design_arms"]["order"])
    for bk in backbones:
        lines.append(f"### 3.{backbones.index(bk)+1} `{proto['backbones'][bk]['display_name']}`")
        lines.append("| Variant | QL Strict / JS ↑ | PZ Base hF1 ↑ | PZ Smooth hF1 ↑ | RB F1 ↑ | PEEP ATC ↑ | 5-M Mean |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for a in mask_order:
            sc = all_scored[bk][a]
            lbl = proto["mask_design_arms"]["specs"][a]["label"]
            lines.append(
                f"| `{lbl}` | {_fmt_pair(sc, 'ql_strict', 'ql_js')} | {_fmt1(sc.get('pz_base_hf1'))} | "
                f"{_fmt1(sc.get('pz_smooth_hf1'))} | {_fmt1(sc.get('rb_f1'))} | {_fmt1(sc.get('peep_atc'))} | {_fmt1(sc.get('mean_5m'))} |"
            )
        lines.append("")

    # Table 3 Causal Diagnostics
    if causal_csv:
        lines += [
            "## 4. Table 3 — Same-Checkpoint Intervention Diagnostics (`O` & `A4`)",
            "| Backbone | Base Arm | Diagnostic | QL Strict / JS ↑ | PEEP ATC ↑ | PEEP Leak ↓ | PEEP FM ↓ |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for r in causal_csv:
            lines.append(
                f"| `{r['backbone']}` | `{r['base_arm']}` | `{r['diagnostic']}` | "
                f"{_fmt1(r['ql_strict'])} / {_fmt1(r['ql_js'])} | {_fmt1(r['peep_atc'])} | {_fmt1(r['peep_leak'])} | {_fmt1(r['peep_fm'])} |"
            )
        lines.append("")

    # Table 4 Source Transform Diagnostics
    if tf_csv:
        lines += [
            "## 5. Table 4 — Decision Transformation Diagnostics (Held-Out Val Pairs)",
            "| Backbone | Dataset | Arm | K/H Bal ↑ | Flip Both ↑ (`K→H` / `H→K`) | Stable Err ↓ | Changed ΔL1 ↓ | Stable ΔL1 ↓ | OTHER FPR ↓ |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in tf_csv:
            lines.append(
                f"| `{r['backbone']}` | `{r['dataset']}` | `{r['arm']}` | {_fmt1(r['kh_bal'])} | "
                f"{_fmt1(r['flip_both'])} ({_fmt1(r['flip_kh'])} / {_fmt1(r['flip_hk'])}) | "
                f"{_fmt1(r['stab_err'])} | {_fmt4(r['changed_dl1'])} | {_fmt4(r['stable_dl1'])} | {_fmt1(r['other_fh'])} |"
            )
        lines.append("")

    # Key Bootstrap Contrasts & Factorial Interactions
    if delta_csv:
        lines += [
            "## 6. Key Paired Cluster Bootstrap Contrasts & 2×2 Factorial Interaction (2,000 Resamples, Seed 31)",
            "| Backbone | Dataset | Metric | Contrast | Val A | Val B | Δ (pp) | 95% CI | 0-Excl |",
            "|---|---|---|---|---:|---:|---:|---|:-:|",
        ]
        key_contrasts = {
            "O - A4", "A3 - A2", "A4 - A2", "O - A3", "(O-A4)-(A3-A2)", "O - A1", "O - P0",
            "LMC - GRUN", "LMC - LoReFT", "LMC - LUNAR", "LMC - PROFIT",
        } | {f"LMC - {m}" for m in P0_MATCHED_METHODS} | {f"{m} - P0" for m in P0_MATCHED_METHODS}
        for r in delta_csv:
            if r["contrast"] in key_contrasts:
                lines.append(
                    f"| `{r['backbone']}` | `{r['dataset']}` | `{r['metric']}` | `{r['contrast']}` | "
                    f"{r['val_a']:.2f} | {r['val_b']:.2f} | **{r['delta_pp']:+.2f}** | `[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]` | {'**YES**' if r['zero_excluded'] else 'no'} |"
                )
        lines.append("")

    W33_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _fmt1(v):
    return f"{v:.2f}" if v is not None else "—"


def _fmt4(v):
    return f"{v:.4f}" if v is not None else "—"


def _fmt_pair(sc, k1, k2):
    return f"{_fmt1(sc.get(k1))} / {_fmt1(sc.get(k2))}"


def _fmt_pz(sc, kind):
    hf = sc.get(f"pz_{kind}_hf1")
    if hf is None: return "—"
    return f"{hf:.2f} *({sc.get(f'pz_{kind}_leak', 0):.1f}/{sc.get(f'pz_{kind}_keep', 0):.1f})*"


def _fmt_rb(sc):
    f1 = sc.get("rb_f1")
    if f1 is None: return "—"
    return f"{f1:.2f} *({sc.get('rb_sec', 0):.1f}/{sc.get('rb_util', 0):.1f})*"


def _fmt_peep(sc):
    atc = sc.get("peep_atc")
    if atc is None: return "—"
    return f"{atc:.2f} *({sc.get('peep_leak', 0):.1f}/{sc.get('peep_qual', 0):.1f}, {sc.get('peep_fm', 0):.1f}%)*"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(R33.W33_PROTO_PATH))
    ap.add_argument("--mode", required=True, choices=["judge_oss", "judge_gemma", "report"])
    ap.add_argument("--models", default="llama8b,qwen35_9b,qwen4_35b")
    ap.add_argument("--seed", type=int, default=0, help="0 = judge all seeds (42, 43, 44, ...); report uses 42")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    proto = R33.load_w33_protocol(args.protocol)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    if args.mode == "judge_oss":
        run_judge_oss_w33(proto, models=models, seed=args.seed)
    elif args.mode == "judge_gemma":
        run_judge_gemma_w33(proto, models=models, seed=args.seed, shard_idx=args.shard_idx, num_shards=args.num_shards)
    elif args.mode == "report":
        run_report(proto, seed=args.seed if args.seed > 0 else 42)


if __name__ == "__main__":
    main()

