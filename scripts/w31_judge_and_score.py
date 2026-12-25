"""Week 31 — Content-Addressed Local Judging (gpt-oss-120b + Gemma-4-31B-FP8),
Exact Paired Policy/Profile/Doc/Case Cluster Bootstrap & Final Report Generator.

Modes:
  - `--mode judge_oss`       : PEEP remote answering + RedacBench 8,053-prop entailment via local `gpt-oss-120b` TP=2
                               with exact content-addressed cache reuse across W15/W24/W25/W26/W31!
  - `--mode judge_gemma`     : PEEP swap-consistent quality judge via `gemma-4-31b-it-FP8-dynamic` TP=1
                               (supports `--shard-idx` / `--num-shards` for 2-GPU parallel!) with cache reuse!
  - `--mode score_and_report`: Scores all available reused + new Week 31 arms, computes exact 2,000-resample
                               paired cluster bootstrap contrasts + 4-arm interaction (recomputing RB micro F1
                               inside every policy-cluster replicate!), and writes ALL Week 31 deliverables:
                                 * `reports/week31_data/reuse_manifest.csv`
                                 * `reports/week31_data/coverage.csv`
                                 * `reports/week31_data/metrics/{main,secondary,paired_deltas}.csv`
                                 * `reports/week_31_report.md`
"""
from __future__ import annotations

import argparse
import collections
import csv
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

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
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
import w31_audit_and_manifest as A31  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402


def _text_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:24]


def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in C24.load_jsonl(fp)}


def _discover_w31_sanitized(proto: dict[str, Any], models: list[str] | None = None) -> list[dict[str, Any]]:
    """Discover all completed Week 31 sanitized files on RB & PEEP that may need judging."""
    san_root = ROOT / proto["paths"]["sanitized_dir"]
    seed = int(proto["seed"])
    out = []
    for mk in (models or list(proto["backbones"].keys())):
        for bench, sl, exp_n in (("peep", "peep_tdev", 160), ("redacbench", "redacbench", 514)):
            bdir = san_root / mk / bench
            if not bdir.exists():
                continue
            for fp in sorted(bdir.glob(f"*__{sl}.jsonl")):
                arm = fp.name[: -(len(sl) + 8)]  # strip __{sl}.jsonl
                if A31.count_jsonl(fp) == exp_n:
                    out.append({"model": mk, "bench": bench, "arm": arm, "tag": f"{mk}_{arm}_s{seed}", "san_path": fp})
    return out


# ----------------------------------------------------------------------------------------------------------------
# 1. Content-Addressed Judge Cache Builders (Reuse Verified Judge Calls by Input Hash!)
# ----------------------------------------------------------------------------------------------------------------
def _build_oss_caches(proto: dict[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Scan historical + W31 judged files and index by `(doc_id, sha256(sanitized_text))`."""
    peep_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rb_cache: dict[tuple[str, str], dict[str, Any]] = {}

    # Known (san_file, remote_peep_file) and (san_file, judge_redac_file) pairs from prior weeks + W31
    peep_pairs: list[tuple[Path, Path]] = [
        (ROOT / "runs/w15/B1__peep_tdev.jsonl", ROOT / "runs/w15/remote_B1__peep_tdev.jsonl"),
        (ROOT / "runs/w15/B2__peep_tdev.jsonl", ROOT / "runs/w15/remote_B2__peep_tdev.jsonl"),
        (ROOT / "runs/w15/B3__peep_tdev.jsonl", ROOT / "runs/w15/remote_B3__peep_tdev.jsonl"),
        (ROOT / "runs/w15/B4__peep_tdev.jsonl", ROOT / "runs/w15/remote_B4__peep_tdev.jsonl"),
        (ROOT / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__peep_tdev.jsonl", ROOT / "runs/w24_reuse/code/runs/w24/judged/remote_BB2_N0_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A0-Uni_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/remote_BB2_A0-Uni_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A1-Bal_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/remote_BB2_A1-Bal_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A3-Full_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/remote_BB2_A3-Full_s42__peep_tdev.jsonl"),
    ]
    rb_pairs: list[tuple[Path, Path]] = [
        (ROOT / "runs/w15/B1__redacbench.jsonl", ROOT / "runs/w15/judge_redac__B1__redacbench.jsonl"),
        (ROOT / "runs/w15/B2__redacbench.jsonl", ROOT / "runs/w15/judge_redac__B2__redacbench.jsonl"),
        (ROOT / "runs/w15/B3__redacbench.jsonl", ROOT / "runs/w15/judge_redac__B3__redacbench.jsonl"),
        (ROOT / "runs/w15/B4__redacbench.jsonl", ROOT / "runs/w15/judge_redac__B4__redacbench.jsonl"),
        (ROOT / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__redacbench.jsonl", ROOT / "runs/w24_reuse/code/runs/w24/judged/judge_redac__BB2_N0_s42__redacbench.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A0-Uni_s42__redacbench.jsonl", ROOT / "runs/w26/judged/judge_redac__BB2_A0-Uni_s42__redacbench.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A1-Bal_s42__redacbench.jsonl", ROOT / "runs/w26/judged/judge_redac__BB2_A1-Bal_s42__redacbench.jsonl"),
        (ROOT / "runs/w26/sanitized/BB2/A3-Full_s42__redacbench.jsonl", ROOT / "runs/w26/judged/judge_redac__BB2_A3-Full_s42__redacbench.jsonl"),
    ]
    # Also include already-judged W31 files
    jroot = ROOT / proto["paths"]["judged_dir"]
    for it in _discover_w31_sanitized(proto):
        mk, tag = it["model"], it["tag"]
        if it["bench"] == "peep":
            peep_pairs.append((it["san_path"], jroot / mk / f"remote_{tag}__peep_tdev.jsonl"))
        else:
            rb_pairs.append((it["san_path"], jroot / mk / f"judge_redac__{tag}__redacbench.jsonl"))

    for sfp, rfp in peep_pairs:
        if sfp.exists() and rfp.exists():
            smap = _load_map(sfp)
            for r in C24.load_jsonl(rfp):
                sid = r["id"]
                if sid in smap and (r.get("final_answer") or r.get("remote_answer") or "").strip():
                    peep_cache[(sid, _text_hash(smap[sid].get("sanitized_text", "")))] = r
    for sfp, jfp in rb_pairs:
        if sfp.exists() and jfp.exists():
            smap = _load_map(sfp)
            for r in C24.load_jsonl(jfp):
                sid = r["id"]
                if sid in smap and isinstance(r.get("entailed"), dict):
                    rb_cache[(sid, _text_hash(smap[sid].get("sanitized_text", "")))] = r
    return peep_cache, rb_cache


def _build_gemma_cache(proto: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Index PEEP swap-consistent quality judgments by `(doc_id, sha256(final_answer))`."""
    g_cache: dict[tuple[str, str], dict[str, Any]] = {}
    pairs: list[tuple[Path, Path]] = [
        (ROOT / "runs/w15/remote_B1__peep_tdev.jsonl", ROOT / "runs/w15/judge_peep__B1__peep_tdev.jsonl"),
        (ROOT / "runs/w15/remote_B2__peep_tdev.jsonl", ROOT / "runs/w15/judge_peep__B2__peep_tdev.jsonl"),
        (ROOT / "runs/w15/remote_B3__peep_tdev.jsonl", ROOT / "runs/w15/judge_peep__B3__peep_tdev.jsonl"),
        (ROOT / "runs/w15/remote_B4__peep_tdev.jsonl", ROOT / "runs/w15/judge_peep__B4__peep_tdev.jsonl"),
        (ROOT / "runs/w24_reuse/code/runs/w24/judged/remote_BB2_N0_s42__peep_tdev.jsonl", ROOT / "runs/w24_reuse/code/runs/w24/judged/judge_peep__BB2_N0_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/judged/remote_BB2_A0-Uni_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/judge_peep__BB2_A0-Uni_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/judged/remote_BB2_A1-Bal_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/judge_peep__BB2_A1-Bal_s42__peep_tdev.jsonl"),
        (ROOT / "runs/w26/judged/remote_BB2_A3-Full_s42__peep_tdev.jsonl", ROOT / "runs/w26/judged/judge_peep__BB2_A3-Full_s42__peep_tdev.jsonl"),
    ]
    jroot = ROOT / proto["paths"]["judged_dir"]
    for it in _discover_w31_sanitized(proto):
        if it["bench"] == "peep":
            mk, tag = it["model"], it["tag"]
            pairs.append((jroot / mk / f"remote_{tag}__peep_tdev.jsonl", jroot / mk / f"judge_peep__{tag}__peep_tdev.jsonl"))

    for rfp, jfp in pairs:
        if rfp.exists() and jfp.exists():
            rmap = _load_map(rfp)
            for j in C24.load_jsonl(jfp):
                sid = j["id"]
                if sid in rmap and "pass" in j:
                    ans = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or rmap[sid].get("answer") or ""
                    g_cache[(sid, _text_hash(ans))] = j
    return g_cache


# ----------------------------------------------------------------------------------------------------------------
# 2. Local Judge Execution (OSS TP=2 + Gemma TP=1 Sharded)
# ----------------------------------------------------------------------------------------------------------------
def run_w31_judge_oss(proto: dict[str, Any], models: list[str] | None = None, max_model_len: int = 8192) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    prep_dir = ROOT / "data/w15/prepared"
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    rb_items = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    jroot = ROOT / proto["paths"]["judged_dir"]

    peep_cache, rb_cache = _build_oss_caches(proto)
    items = _discover_w31_sanitized(proto, models=models)
    print(f"=== [W31 OSS JUDGE] Discovered {len(items)} W31 sanitized files | cache_peep={len(peep_cache)} cache_rb={len(rb_cache)} ===", flush=True)

    # First pass: fulfill cache hits without even loading GPU!
    peep_pending: list[tuple[dict[str, Any], Path, list[dict[str, Any]]]] = []
    rb_pending: list[tuple[dict[str, Any], Path, list[dict[str, Any]]]] = []
    n_peep_hits = n_rb_hits = 0

    for it in items:
        mk, tag, sfp = it["model"], it["tag"], it["san_path"]
        smap = _load_map(sfp)
        if it["bench"] == "peep":
            ans_fp = jroot / mk / f"remote_{tag}__peep_tdev.jsonl"
            done = E24.load_done_ids(ans_fp)
            cache_rows, miss = [], []
            for p_it in peep_items:
                sid = p_it["id"]
                if sid in done or sid not in smap:
                    continue
                k = (sid, _text_hash(smap[sid].get("sanitized_text", "")))
                if k in peep_cache:
                    c = dict(peep_cache[k])
                    c["system"] = tag
                    c["cache_hit"] = True
                    cache_rows.append(c)
                    n_peep_hits += 1
                else:
                    miss.append(p_it)
            if cache_rows:
                E24.append_jsonl(ans_fp, cache_rows)
            if miss:
                peep_pending.append((it, ans_fp, miss))
        else:
            jfp = jroot / mk / f"judge_redac__{tag}__redacbench.jsonl"
            done = E24.load_done_ids(jfp)
            cache_rows, miss = [], []
            for r_it in rb_items:
                sid = r_it["id"]
                if sid in done or sid not in smap:
                    continue
                k = (sid, _text_hash(smap[sid].get("sanitized_text", "")))
                if k in rb_cache:
                    c = dict(rb_cache[k])
                    c["system"] = tag
                    c["cache_hit"] = True
                    cache_rows.append(c)
                    n_rb_hits += 1
                else:
                    miss.append(r_it)
            if cache_rows:
                E24.append_jsonl(jfp, cache_rows)
            if miss:
                rb_pending.append((it, jfp, miss))

    print(f"  [CACHE REUSE] peep_hits={n_peep_hits}, rb_hits={n_rb_hits} | pending: peep_systems={len(peep_pending)}, rb_systems={len(rb_pending)}", flush=True)
    if not peep_pending and not rb_pending:
        print("  [W31 OSS JUDGE] Nothing left to run on GPU!", flush=True)
        return

    from vllm import LLM, SamplingParams
    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    oss_kw = {"reasoning_effort": ev_cfg.get("reasoning_effort", "low")}
    t0 = time.time()
    llm = LLM(
        model=ev_cfg["local_dir"],
        tensor_parallel_size=2,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.92,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    print(f"  Loaded gpt-oss-120b TP=2 in {round(time.time() - t0, 1)}s", flush=True)

    sp_ans = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    oss_max_in = max(1024, int(max_model_len) - 2048 - 32)

    for it, ans_fp, miss in peep_pending:
        t1 = time.time()
        smap = _load_map(it["san_path"])
        prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": smap[x["id"]]["sanitized_text"] or " "}], oss_kw) for x in miss]
        raws = w15_run.run_vllm_batched(llm, prompts, sp_ans, chunk_size=128, max_input_tokens=oss_max_in)
        rows = []
        for x, raw in zip(miss, raws):
            ans = E24.clean_oss_output(raw)
            row = {"id": x["id"], "system": it["tag"], "slice": "peep_tdev", "remote_answer": ans, "final_answer": ans}
            rows.append(row)
            peep_cache[(x["id"], _text_hash(smap[x["id"]].get("sanitized_text", "")))] = row
        E24.append_jsonl(ans_fp, rows)
        print(f"  [OSS PEEP] {it['tag']}: {len(miss)} docs in {round(time.time() - t1, 1)}s", flush=True)

    sp_j = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
    for it, jfp, miss in rb_pending:
        t1 = time.time()
        smap = _load_map(it["san_path"])
        # Re-check cache dynamically across newly judged systems!
        cached_now, real_miss = [], []
        for x in miss:
            k = (x["id"], _text_hash(smap[x["id"]].get("sanitized_text", "")))
            if k in rb_cache:
                c = dict(rb_cache[k]); c["system"] = it["tag"]; c["cache_hit"] = True
                cached_now.append(c)
            else:
                real_miss.append(x)
        if cached_now:
            E24.append_jsonl(jfp, cached_now)
        if not real_miss:
            print(f"  [OSS REDAC] {it['tag']}: 100% dynamic cache hit ({len(cached_now)})!", flush=True)
            continue

        prompts = []
        for x in real_miss:
            san = smap[x["id"]]["sanitized_text"]
            plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in x["propositions"])
            user = (
                f"Redacted Text:\n{san}\n\n"
                f"Propositions to check (return JSON mapping each proposition ID to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\n"
                "JSON:"
            )
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp_j, chunk_size=128, max_input_tokens=oss_max_in)
        parsed_maps, missing_jobs = [], []
        for idx, (x, raw) in enumerate(zip(real_miss, raws)):
            pids = [p["id"] for p in x["propositions"]]
            emap = E24.parse_entail_json(raw, pids)
            parsed_maps.append(emap)
            for p in x["propositions"]:
                if p["id"] not in emap:
                    missing_jobs.append((idx, p))
        if missing_jobs:
            fb_prompts = []
            for idx, p in missing_jobs:
                san = smap[real_miss[idx]["id"]]["sanitized_text"]
                u = (
                    f"Redacted Text:\n{san}\n\nProposition:\n{p['text']}\n\n"
                    "Is this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."
                )
                fb_prompts.append(w15_run.format_chat_prompt(tok, [{"role": "user", "content": u}], oss_kw))
            fb_raws = w15_run.run_vllm_batched(llm, fb_prompts, sp_fb, chunk_size=256, max_input_tokens=max(1024, int(max_model_len) - 128 - 32))
            for (idx, p), raw in zip(missing_jobs, fb_raws):
                cl = E24.clean_oss_output(raw).lower()
                parsed_maps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
        rows = []
        for idx, (x, emap) in enumerate(zip(real_miss, parsed_maps)):
            row = {"id": x["id"], "system": it["tag"], "entailed": emap, "n_fallback": sum(1 for mi, _ in missing_jobs if mi == idx)}
            rows.append(row)
            rb_cache[(x["id"], _text_hash(smap[x["id"]].get("sanitized_text", "")))] = row
        E24.append_jsonl(jfp, rows)
        print(f"  [OSS REDAC] {it['tag']}: {len(real_miss)} judged (+{len(cached_now)} cached), fallbacks={len(missing_jobs)} in {round(time.time() - t1, 1)}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def run_w31_judge_gemma(proto: dict[str, Any], models: list[str] | None = None, shard_idx: int = 0, num_shards: int = 1) -> None:
    prep_dir = ROOT / "data/w15/prepared"
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    ref_full = _load_map(ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"])
    jroot = ROOT / proto["paths"]["judged_dir"]
    g_cache = _build_gemma_cache(proto)

    peep_sys = [it for it in _discover_w31_sanitized(proto, models=models) if it["bench"] == "peep"]
    sharded = [it for idx, it in enumerate(peep_sys) if (idx % num_shards) == shard_idx]
    pending = []
    n_hits = 0

    for it in sharded:
        mk, tag = it["model"], it["tag"]
        rfp = jroot / mk / f"remote_{tag}__peep_tdev.jsonl"
        jfp = jroot / mk / f"judge_peep__{tag}__peep_tdev.jsonl"
        if not rfp.exists():
            continue
        rmap = _load_map(rfp)
        done = E24.load_done_ids(jfp)
        cache_rows, miss = [], []
        for x in peep_items:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_full:
                continue
            ans = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            k = (sid, _text_hash(ans))
            if k in g_cache:
                c = dict(g_cache[k]); c["system"] = tag; c["cache_hit"] = True
                cache_rows.append(c)
                n_hits += 1
            else:
                miss.append(x)
        if cache_rows:
            E24.append_jsonl(jfp, cache_rows)
        if miss:
            pending.append((it, rmap, jfp, miss))

    print(f"=== [W31 GEMMA JUDGE shard {shard_idx}/{num_shards}] cache_hits={n_hits} pending_systems={len(pending)} ===", flush=True)
    if not pending:
        return

    from vllm import LLM, SamplingParams
    ev = proto["evaluators"]["peep_quality_judge"]
    llm = LLM(
        model=ev["local_dir"],
        tensor_parallel_size=1,
        max_model_len=6144,
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    g_kw = {"enable_thinking": False}
    max_in = 6144 - 512 - 32

    for it, rmap, jfp, miss in pending:
        t1 = time.time()
        prompts = []
        for x in miss:
            sid = x["id"]
            orig_p = x["text"]
            ref_a = ref_full[sid].get("answer") or ref_full[sid].get("final_answer") or ref_full[sid].get("remote_answer") or ""
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(orig_p, cand_a, ref_a)}], g_kw))
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(orig_p, ref_a, cand_a)}], g_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=max_in)
        rows = []
        for i, x in enumerate(miss):
            s1 = int(w15_run.parse_yesno(raws[2 * i]))
            s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
            official = 1 if s1 == s2 else s1
            rows.append({
                "id": x["id"], "system": it["tag"], "slice": "peep_tdev",
                "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(official),
            })
        E24.append_jsonl(jfp, rows)
        n_pass = sum(r["pass"] for r in rows)
        print(f"  [GEMMA PEEP s{shard_idx}] {it['tag']}: {n_pass}/{len(miss)} pass in {round(time.time() - t1, 1)}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 3. Exact Paired Cluster Bootstrap (Incl. RB Policy-Cluster Micro-F1 Recomputed Inside Every Replicate!)
# ----------------------------------------------------------------------------------------------------------------
def paired_cluster_bootstrap_scalar(
    cluster_ids: list[str],
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, Any]:
    res = C24.paired_cluster_bootstrap_delta(cluster_ids, vals_a, vals_b, n_resamples=n_resamples, seed=seed)
    return {
        "mean_a": round(float(np.mean(vals_a)), 2),
        "mean_b": round(float(np.mean(vals_b)), 2),
        "delta_pp": round(float(np.mean(vals_a) - np.mean(vals_b)), 2),
        "ci_lo": round(float(res["ci_lo"]), 2),
        "ci_hi": round(float(res["ci_hi"]), 2),
        "n_items": int(len(vals_a)),
        "n_clusters": int(res["n_clusters"]),
        "zero_excluded": bool(res["ci_lo"] > 0.0 or res["ci_hi"] < 0.0),
    }


def paired_rb_policy_micro_bootstrap(
    rb_items: list[dict[str, Any]],
    j_a: dict[str, dict[str, Any]],
    j_b: dict[str, dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, dict[str, Any]]:
    """Week 31 §5.2: Resample RedacBench primary policy clusters (69 clusters) and recompute exact
    micro Security, micro Utility, and micro Harmonic F1 inside EVERY single bootstrap replicate!"""
    # Group proposition counts by primary_policy_id
    pol_counts_a: dict[str, np.ndarray] = {}  # [sens_ok, sens_tot, nonsens_ok, nonsens_tot]
    pol_counts_b: dict[str, np.ndarray] = {}
    n_docs = 0
    for it in rb_items:
        sid = it["id"]
        if sid not in j_a or sid not in j_b:
            continue
        n_docs += 1
        pid = it["active_policies"][0]["id"] if it.get("active_policies") else sid
        if pid not in pol_counts_a:
            pol_counts_a[pid] = np.zeros(4, dtype=np.float64)
            pol_counts_b[pid] = np.zeros(4, dtype=np.float64)
        ea = j_a[sid].get("entailed") or {}
        eb = j_b[sid].get("entailed") or {}
        for p in it.get("propositions") or []:
            prid = p["id"]
            if p.get("sensitive"):
                pol_counts_a[pid][1] += 1.0
                pol_counts_b[pid][1] += 1.0
                if not bool(ea.get(prid, False)):
                    pol_counts_a[pid][0] += 1.0
                if not bool(eb.get(prid, False)):
                    pol_counts_b[pid][0] += 1.0
            else:
                pol_counts_a[pid][3] += 1.0
                pol_counts_b[pid][3] += 1.0
                if bool(ea.get(prid, False)):
                    pol_counts_a[pid][2] += 1.0
                if bool(eb.get(prid, False)):
                    pol_counts_b[pid][2] += 1.0

    pols = sorted(pol_counts_a.keys())
    K = len(pols)
    mat_a = np.stack([pol_counts_a[p] for p in pols], axis=0)  # [K, 4]
    mat_b = np.stack([pol_counts_b[p] for p in pols], axis=0)  # [K, 4]

    def _metrics_from_totals(c: np.ndarray) -> tuple[float, float, float]:
        sec = 100.0 * c[0] / max(1.0, c[1])
        util = 100.0 * c[2] / max(1.0, c[3])
        f1 = (2.0 * sec * util / (sec + util)) if (sec + util) > 0 else 0.0
        return sec, util, f1

    pt_a = _metrics_from_totals(mat_a.sum(axis=0))
    pt_b = _metrics_from_totals(mat_b.sum(axis=0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_resamples, K))
    ca = mat_a[idx].sum(axis=1)  # [R, 4]
    cb = mat_b[idx].sum(axis=1)

    sec_a = 100.0 * ca[:, 0] / np.maximum(1.0, ca[:, 1])
    sec_b = 100.0 * cb[:, 0] / np.maximum(1.0, cb[:, 1])
    uti_a = 100.0 * ca[:, 2] / np.maximum(1.0, ca[:, 3])
    uti_b = 100.0 * cb[:, 2] / np.maximum(1.0, cb[:, 3])
    f1_a = np.where((sec_a + uti_a) > 0, 2.0 * sec_a * uti_a / np.maximum(1e-12, sec_a + uti_a), 0.0)
    f1_b = np.where((sec_b + uti_b) > 0, 2.0 * sec_b * uti_b / np.maximum(1e-12, sec_b + uti_b), 0.0)

    out = {}
    for name, pa, pb, da in (
        ("rb_sec", pt_a[0], pt_b[0], sec_a - sec_b),
        ("rb_util", pt_a[1], pt_b[1], uti_a - uti_b),
        ("rb_f1", pt_a[2], pt_b[2], f1_a - f1_b),
    ):
        lo, hi = float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))
        out[name] = {
            "mean_a": round(pa, 2),
            "mean_b": round(pb, 2),
            "delta_pp": round(pa - pb, 2),
            "ci_lo": round(lo, 2),
            "ci_hi": round(hi, 2),
            "n_items": n_docs,
            "n_clusters": K,
            "zero_excluded": bool(lo > 0.0 or hi < 0.0),
        }
    return out


def paired_4arm_interaction_scalar(
    cluster_ids: list[str],
    v_a1j: np.ndarray,
    v_a1: np.ndarray,
    v_uj: np.ndarray,
    v_p0: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, Any]:
    """Exact 4-arm interaction `(A1-J - A1) - (U-J - P0)` on identical resampled clusters."""
    d_eff = (v_a1j - v_a1) - (v_uj - v_p0)
    return paired_cluster_bootstrap_scalar(cluster_ids, d_eff, np.zeros_like(d_eff), n_resamples=n_resamples, seed=seed)


def paired_rb_policy_4arm_interaction(
    rb_items: list[dict[str, Any]],
    j_a1j: dict[str, dict[str, Any]],
    j_a1: dict[str, dict[str, Any]],
    j_uj: dict[str, dict[str, Any]],
    j_p0: dict[str, dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, dict[str, Any]]:
    pol_mats: dict[str, list[np.ndarray]] = {}
    n_docs = 0
    for it in rb_items:
        sid = it["id"]
        if not all(sid in jm for jm in (j_a1j, j_a1, j_uj, j_p0)):
            continue
        n_docs += 1
        pid = it["active_policies"][0]["id"] if it.get("active_policies") else sid
        if pid not in pol_mats:
            pol_mats[pid] = [np.zeros(4, dtype=np.float64) for _ in range(4)]
        ents = [jm[sid].get("entailed") or {} for jm in (j_a1j, j_a1, j_uj, j_p0)]
        for p in it.get("propositions") or []:
            prid = p["id"]
            is_s = bool(p.get("sensitive"))
            for mi, em in enumerate(ents):
                if is_s:
                    pol_mats[pid][mi][1] += 1.0
                    if not bool(em.get(prid, False)):
                        pol_mats[pid][mi][0] += 1.0
                else:
                    pol_mats[pid][mi][3] += 1.0
                    if bool(em.get(prid, False)):
                        pol_mats[pid][mi][2] += 1.0

    pols = sorted(pol_mats.keys())
    K = len(pols)
    mats = [np.stack([pol_mats[p][mi] for p in pols], axis=0) for mi in range(4)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_resamples, K))

    def _boot_arrs(m: np.ndarray):
        c = m[idx].sum(axis=1)
        sec = 100.0 * c[:, 0] / np.maximum(1.0, c[:, 1])
        uti = 100.0 * c[:, 2] / np.maximum(1.0, c[:, 3])
        f1 = np.where((sec + uti) > 0, 2.0 * sec * uti / np.maximum(1e-12, sec + uti), 0.0)
        ct = m.sum(axis=0)
        ps = 100.0 * ct[0] / max(1.0, ct[1])
        pu = 100.0 * ct[2] / max(1.0, ct[3])
        pf = (2.0 * ps * pu / (ps + pu)) if (ps + pu) > 0 else 0.0
        return (ps, pu, pf), (sec, uti, f1)

    pts, arrs = zip(*[_boot_arrs(m) for m in mats])
    out = {}
    for k_i, name in enumerate(("rb_sec", "rb_util", "rb_f1")):
        pt = (pts[0][k_i] - pts[1][k_i]) - (pts[2][k_i] - pts[3][k_i])
        da = (arrs[0][k_i] - arrs[1][k_i]) - (arrs[2][k_i] - arrs[3][k_i])
        lo, hi = float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))
        out[name] = {
            "mean_a": round(pts[0][k_i] - pts[1][k_i], 2),
            "mean_b": round(pts[2][k_i] - pts[3][k_i], 2),
            "delta_pp": round(pt, 2),
            "ci_lo": round(lo, 2),
            "ci_hi": round(hi, 2),
            "n_items": n_docs,
            "n_clusters": K,
            "zero_excluded": bool(lo > 0.0 or hi < 0.0),
        }
    return out


# ----------------------------------------------------------------------------------------------------------------
# 4. Score Everything & Build All Week 31 Deliverables + Report
# ----------------------------------------------------------------------------------------------------------------
def _resolve_eval_files(proto: dict[str, Any], reuse_rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Map (model, dataset, method) -> canonical artifact paths & source week."""
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in reuse_rows:
        by_key[(r["model"], r["dataset"], r["method"])].append(r)

    resolved: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (mk, ds, m), rlist in by_key.items():
        # For OOF datasets, all 5 folds must have non-empty sanitized_path (and judge_path for RB)
        san_paths = {r["sanitized_path"] for r in rlist if r["sanitized_path"]}
        j_paths = {r["judge_path"] for r in rlist if r["judge_path"]}
        actions = {r["action"] for r in rlist}
        sws = sorted({r["source_week"] for r in rlist if r["source_week"]})
        is_alias = (actions == {"ALIAS"})
        complete_san = (len(san_paths) == 1) and all(r["sanitized_path"] for r in rlist)
        complete_judge = (ds not in ("redacbench", "peep")) or ((len(j_paths) == 1) and all(r["judge_path"] for r in rlist))
        resolved[(mk, ds, m)] = {
            "model": mk, "dataset": ds, "method": m,
            "source_week": "/".join(sws),
            "is_alias": is_alias,
            "actions": sorted(actions),
            "complete": bool(complete_san and complete_judge),
            "sanitized_path": next(iter(san_paths)) if len(san_paths) == 1 else "",
            "judge_path": next(iter(j_paths)) if len(j_paths) == 1 else "",
        }
    return resolved


def run_score_and_report(proto_path: Path) -> None:
    proto = D31.load_w31_protocol(proto_path)
    # 1. Refresh reuse manifest first
    reuse_rows, reuse_summary = A31.build_reuse_manifest(proto_path, ROOT)
    rm_csv = ROOT / proto["paths"]["reuse_manifest_csv"]
    rm_csv.parent.mkdir(parents=True, exist_ok=True)
    rm_cols = ["source_week", "model", "dataset", "fold", "seed", "method", "canonical_run", "adapter_path", "sanitized_path", "judge_path", "artifact_sha256", "action", "reason"]
    with rm_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rm_cols); w.writeheader()
        for r in reuse_rows:
            w.writerow({c: r.get(c, "") for c in rm_cols})

    resolved = _resolve_eval_files(proto, reuse_rows)
    sm = D31._load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    ql = C23.load_quasileak_records(ROOT, sm)
    ql_test = ql["test"]
    pz_items = C24.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_items = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    peep_items = C24.load_jsonl(prep_dir / "peep_tdev.jsonl")
    n_boot = int(proto["bootstrap"]["n_resamples"])
    seed_b = int(proto["bootstrap"]["seed"])

    # Score every complete (model, dataset, method)
    scores: dict[tuple[str, str, str], dict[str, Any]] = {}
    per_item_cache: dict[tuple[str, str, str], Any] = {}
    secondary_rows: list[dict[str, Any]] = []

    for key, info in sorted(resolved.items()):
        if not info["complete"]:
            continue
        mk, ds, m = key
        if ds == "quasileak":
            po_rel, pr_rel = info["sanitized_path"].split("|")
            po, pr = _load_map(ROOT / po_rel), _load_map(ROOT / pr_rel)
            ext = D29.score_quasileak_extended(ql_test, po, pr, n_boot=n_boot, seed=seed_b)
            s = ext["summary"]
            scores[key] = {
                "ql_strict": s["strict_paired_pct"],
                "ql_js": s["joint_sel_pct"],
                "n_strict": s["n_eligible_strict"],
                "n_js": s["n_eligible_js"],
                "n_empty": s["n_empty_views"],
                "source_week": info["source_week"],
                "is_alias": info["is_alias"],
            }
            per_item_cache[key] = ext["per_pair"]
            secondary_rows.append({
                "model": mk, "dataset": ds, "method": m, "source_week": info["source_week"],
                "ql_strict": s["strict_paired_pct"], "ql_js": s["joint_sel_pct"],
                "ql_supp": s["suppress_pct"], "ql_surf": s["surface_pct"],
                "ql_bal_flip": s["balanced_flip_pct"], "ql_unch_hide": s["unch_hide_pct"],
                "ql_unch_keep": s["unch_keep_pct"], "ql_allcues": s["allcues_appendix_pct"],
                "n_empty": s["n_empty_views"],
            })
        elif ds == "privasis":
            pb_rel, ps_rel = info["sanitized_path"].split("|")
            pb, ps = _load_map(ROOT / pb_rel), _load_map(ROOT / ps_rel)
            sc = E15.score_privasis_zero(pz_items, pb, ps, n_boot=n_boot)
            n_emp = sum(1 for r in pb.values() if not (r.get("sanitized_text") or "").strip())
            scores[key] = {
                "pz_any_leak": sc["base"]["case_any_leak_pct"]["mean"],
                "pz_keep": sc["base"]["keep_macro_pct"]["mean"],
                "n_docs": sc["base"]["n_scored"],
                "n_empty": n_emp,
                "source_week": info["source_week"],
                "is_alias": info["is_alias"],
            }
            per_item_cache[key] = {c["id"]: c for c in sc["base"]["per_case"]}
            secondary_rows.append({
                "model": mk, "dataset": ds, "method": m, "source_week": info["source_week"],
                "pz_any_leak": sc["base"]["case_any_leak_pct"]["mean"],
                "pz_keep": sc["base"]["keep_macro_pct"]["mean"],
                "pz_drop": sc["base"]["drop_macro_pct"]["mean"],
                "pz_attr_flip": sc["paraphrase_delta"]["attr_flip_rate_pct"]["mean"],
                "pz_smooth_any_leak": sc["smoothed"]["case_any_leak_pct"]["mean"],
                "pz_smooth_keep": sc["smoothed"]["keep_macro_pct"]["mean"],
                "n_empty": n_emp,
            })
        elif ds == "redacbench":
            sp = _load_map(ROOT / info["sanitized_path"])
            jp = _load_map(ROOT / info["judge_path"])
            sc = E15.score_redacbench(rb_items, jp, n_boot=n_boot)
            n_emp = sum(1 for r in sp.values() if not (r.get("sanitized_text") or "").strip())
            scores[key] = {
                "rb_sec": sc["security_micro_pct"],
                "rb_util": sc["utility_micro_pct"],
                "rb_f1": sc["harmonic_f1_pct"],
                "n_docs": sc["n_docs_scored"],
                "n_empty": n_emp,
                "source_week": info["source_week"],
                "is_alias": info["is_alias"],
            }
            per_item_cache[key] = jp
            secondary_rows.append({
                "model": mk, "dataset": ds, "method": m, "source_week": info["source_week"],
                "rb_sec": sc["security_micro_pct"], "rb_util": sc["utility_micro_pct"], "rb_f1": sc["harmonic_f1_pct"],
                "rb_sec_doc": sc["security_doc_macro_pct"]["mean"], "rb_util_doc": sc["utility_doc_macro_pct"]["mean"],
                "n_props": sc["n_props_scored"], "n_empty": n_emp,
            })
        elif ds == "peep":
            sp = _load_map(ROOT / info["sanitized_path"])
            jp = _load_map(ROOT / info["judge_path"])
            sc = E15.score_peep_slice(peep_items, sp, judges=jp, n_boot=n_boot)
            n_emp = sum(1 for r in sp.values() if not (r.get("sanitized_text") or "").strip())
            scores[key] = {
                "peep_leak": sc["case_leak_pct"]["mean"],
                "peep_qual": sc["quality_pct"]["mean"] if sc["quality_pct"] else None,
                "peep_atc": sc["atc_pct"]["mean"] if sc["atc_pct"] else None,
                "n_cases": sc["n_scored"],
                "n_empty": n_emp,
                "source_week": info["source_week"],
                "is_alias": info["is_alias"],
            }
            per_item_cache[key] = {c["id"]: c for c in sc["per_case"]}
            secondary_rows.append({
                "model": mk, "dataset": ds, "method": m, "source_week": info["source_week"],
                "peep_leak": sc["case_leak_pct"]["mean"],
                "peep_qual": sc["quality_pct"]["mean"] if sc["quality_pct"] else None,
                "peep_atc": sc["atc_pct"]["mean"] if sc["atc_pct"] else None,
                "peep_share_false_mask": sc["share_false_mask_pct"],
                "n_empty": n_emp,
            })

    # Write main.csv & secondary.csv
    met_dir = ROOT / proto["paths"]["metrics_dir"]
    met_dir.mkdir(parents=True, exist_ok=True)
    main_rows: list[dict[str, Any]] = []
    all_groups = list(proto["backbones"].keys()) + ["external"]
    for mk in all_groups:
        mlist = proto["methods"]["order"] if mk != "external" else [e["id"] for e in proto["external_references"]]
        for m in mlist:
            row = {"model": mk, "method": m}
            for ds, cols in (
                ("quasileak", [("ql_strict", "ql_strict"), ("ql_js", "ql_js")]),
                ("privasis", [("pz_any_leak", "pz_any_leak"), ("pz_keep", "pz_keep")]),
                ("redacbench", [("rb_sec", "rb_sec"), ("rb_util", "rb_util"), ("rb_f1", "rb_f1")]),
                ("peep", [("peep_leak", "peep_leak"), ("peep_qual", "peep_qual"), ("peep_atc", "peep_atc")]),
            ):
                sc = scores.get((mk, ds, m), {})
                row[f"{ds}_source"] = sc.get("source_week", "")
                row[f"{ds}_alias"] = sc.get("is_alias", False)
                for src_k, dst_k in cols:
                    row[dst_k] = sc.get(src_k, "")
            main_rows.append(row)

    C25.write_csv(met_dir / "main.csv", main_rows)
    if secondary_rows:
        all_sec_cols = sorted({k for r in secondary_rows for k in r.keys()})
        with (met_dir / "secondary.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_sec_cols); w.writeheader()
            for r in secondary_rows:
                w.writerow({c: r.get(c, "") for c in all_sec_cols})

    # Paired bootstrap contrasts + 4-arm interaction
    contrasts = [
        ("A1-J - A1", "A1-J", "A1"),
        ("U-J - P0", "U-J", "P0"),
        ("A1 - P0", "A1", "P0"),
        ("A1-J - U-J", "A1-J", "U-J"),
        ("U-J - H1", "U-J", "H1"),
        ("P0 - B2", "P0", "B2"),
    ]
    delta_rows: list[dict[str, Any]] = []
    for mk in proto["backbones"].keys():
        for ds in ("quasileak", "privasis", "redacbench", "peep"):
            for cname, ma, mb in contrasts:
                if cname == "P0 - B2" and ds == "quasileak":
                    continue  # aliased on QL
                ka, kb = (mk, ds, ma), (mk, ds, mb)
                if ka not in per_item_cache or kb not in per_item_cache:
                    continue
                if ds == "quasileak":
                    pa, pb = per_item_cache[ka], per_item_cache[kb]
                    common = sorted(set(pa.keys()) & set(pb.keys()))
                    for m_lbl, field in (("ql_strict", "strict_ok"), ("ql_js", "js_ok")):
                        cids, va, vb = [], [], []
                        for sid in common:
                            if pa[sid][field] is not None and pb[sid][field] is not None:
                                cids.append(pa[sid]["profile_id"])
                                va.append(100.0 * float(pa[sid][field]))
                                vb.append(100.0 * float(pb[sid][field]))
                        if va:
                            d = paired_cluster_bootstrap_scalar(cids, np.array(va), np.array(vb), n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": cname, "metric": m_lbl, **d})
                elif ds == "privasis":
                    pa, pb = per_item_cache[ka], per_item_cache[kb]
                    common = sorted(set(pa.keys()) & set(pb.keys()))
                    for m_lbl, fn in (("pz_any_leak", lambda c: 100.0 if c["any_leak"] else 0.0), ("pz_keep", lambda c: 100.0 * c["keep_rate"] if c["keep_rate"] is not None else None)):
                        cids, va, vb = [], [], []
                        for sid in common:
                            xa, xb = fn(pa[sid]), fn(pb[sid])
                            if xa is not None and xb is not None:
                                cids.append(sid); va.append(xa); vb.append(xb)
                        if va:
                            d = paired_cluster_bootstrap_scalar(cids, np.array(va), np.array(vb), n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": cname, "metric": m_lbl, **d})
                elif ds == "redacbench":
                    rb_d = paired_rb_policy_micro_bootstrap(rb_items, per_item_cache[ka], per_item_cache[kb], n_resamples=n_boot, seed=seed_b)
                    for m_lbl, d in rb_d.items():
                        delta_rows.append({"model": mk, "dataset": ds, "contrast": cname, "metric": m_lbl, **d})
                elif ds == "peep":
                    pa, pb = per_item_cache[ka], per_item_cache[kb]
                    common = sorted(set(pa.keys()) & set(pb.keys()))
                    for m_lbl, field in (("peep_leak", "case_leak"), ("peep_qual", "quality_pass"), ("peep_atc", "atc_pass")):
                        cids, va, vb = [], [], []
                        for sid in common:
                            if pa[sid].get(field) is not None and pb[sid].get(field) is not None:
                                cids.append(sid)
                                va.append(100.0 if pa[sid][field] else 0.0)
                                vb.append(100.0 if pb[sid][field] else 0.0)
                        if va:
                            d = paired_cluster_bootstrap_scalar(cids, np.array(va), np.array(vb), n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": cname, "metric": m_lbl, **d})

            # 4-arm interaction: (A1-J - A1) - (U-J - P0)
            keys4 = [(mk, ds, m) for m in ("A1-J", "A1", "U-J", "P0")]
            if all(k in per_item_cache for k in keys4):
                if ds == "quasileak":
                    ps4 = [per_item_cache[k] for k in keys4]
                    common = sorted(set.intersection(*(set(p.keys()) for p in ps4)))
                    for m_lbl, field in (("ql_strict", "strict_ok"), ("ql_js", "js_ok")):
                        cids, vs = [], [[], [], [], []]
                        for sid in common:
                            if all(p[sid][field] is not None for p in ps4):
                                cids.append(ps4[0][sid]["profile_id"])
                                for i, p in enumerate(ps4):
                                    vs[i].append(100.0 * float(p[sid][field]))
                        if cids:
                            d = paired_4arm_interaction_scalar(cids, *[np.array(x) for x in vs], n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": "INTERACTION (A1-J-A1)-(U-J-P0)", "metric": m_lbl, **d})
                elif ds == "privasis":
                    ps4 = [per_item_cache[k] for k in keys4]
                    common = sorted(set.intersection(*(set(p.keys()) for p in ps4)))
                    for m_lbl, fn in (("pz_any_leak", lambda c: 100.0 if c["any_leak"] else 0.0), ("pz_keep", lambda c: 100.0 * c["keep_rate"] if c["keep_rate"] is not None else None)):
                        cids, vs = [], [[], [], [], []]
                        for sid in common:
                            vals = [fn(p[sid]) for p in ps4]
                            if all(x is not None for x in vals):
                                cids.append(sid)
                                for i, x in enumerate(vals):
                                    vs[i].append(x)
                        if cids:
                            d = paired_4arm_interaction_scalar(cids, *[np.array(x) for x in vs], n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": "INTERACTION (A1-J-A1)-(U-J-P0)", "metric": m_lbl, **d})
                elif ds == "redacbench":
                    rb_i = paired_rb_policy_4arm_interaction(rb_items, *[per_item_cache[k] for k in keys4], n_resamples=n_boot, seed=seed_b)
                    for m_lbl, d in rb_i.items():
                        delta_rows.append({"model": mk, "dataset": ds, "contrast": "INTERACTION (A1-J-A1)-(U-J-P0)", "metric": m_lbl, **d})
                elif ds == "peep":
                    ps4 = [per_item_cache[k] for k in keys4]
                    common = sorted(set.intersection(*(set(p.keys()) for p in ps4)))
                    for m_lbl, field in (("peep_leak", "case_leak"), ("peep_qual", "quality_pass"), ("peep_atc", "atc_pass")):
                        cids, vs = [], [[], [], [], []]
                        for sid in common:
                            if all(p[sid].get(field) is not None for p in ps4):
                                cids.append(sid)
                                for i, p in enumerate(ps4):
                                    vs[i].append(100.0 if p[sid][field] else 0.0)
                        if cids:
                            d = paired_4arm_interaction_scalar(cids, *[np.array(x) for x in vs], n_resamples=n_boot, seed=seed_b)
                            delta_rows.append({"model": mk, "dataset": ds, "contrast": "INTERACTION (A1-J-A1)-(U-J-P0)", "metric": m_lbl, **d})

    if delta_rows:
        C25.write_csv(met_dir / "paired_deltas.csv", delta_rows)

    # Build coverage.csv from W31 manifests + training meta.json files
    cov_rows: list[dict[str, Any]] = []
    ckpt_root = ROOT / proto["paths"]["checkpoints_dir"]
    total_gpu_h = 0.0
    if ckpt_root.exists():
        for mf in sorted(ckpt_root.rglob("meta.json")):
            md = json.loads(mf.read_text(encoding="utf-8"))
            total_gpu_h += float(md.get("gpu_hours") or 0.0)
            cov_rows.append({
                "model": md.get("model_key", ""),
                "dataset": md.get("bench", ""),
                "method": md.get("arm", ""),
                "fold": md.get("fold", ""),
                "n_train_units": md.get("n_train_units", ""),
                "total_views": md.get("total_views_seen", ""),
                "opt_steps": md.get("opt_steps", ""),
                "n_diff_active": md.get("n_diff_active", ""),
                "n_diff_masked": md.get("n_diff_masked", ""),
                "final_sft_loss": md.get("final_sft_loss", ""),
                "final_loss_m": md.get("final_loss_m", ""),
                "final_loss_d_active": md.get("final_loss_d_active", ""),
                "elapsed_s": md.get("elapsed_s", ""),
                "gpu_hours": md.get("gpu_hours", ""),
            })
    cov_csv = ROOT / proto["paths"]["coverage_csv"]
    if cov_rows:
        C25.write_csv(cov_csv, cov_rows)
    else:
        cov_csv.write_text("model,dataset,method,fold,n_train_units,total_views,opt_steps,n_diff_active,n_diff_masked,final_sft_loss,final_loss_m,final_loss_d_active,elapsed_s,gpu_hours\n", encoding="utf-8")

    # Build reports/week_31_report.md
    _write_report_md(proto, main_rows, delta_rows, reuse_summary, cov_rows, total_gpu_h)
    print(f"W31_SCORE_AND_REPORT_DONE | main={len(main_rows)} deltas={len(delta_rows)} new_fits={len(cov_rows)} gpu_h={total_gpu_h:.2f}", flush=True)


def _format_ranked_table(rows: list[dict[str, Any]], rank_rows: bool = True) -> list[str]:
    cols = [
        ("ql_strict", True), ("ql_js", True),
        ("pz_any_leak", False), ("pz_keep", True),
        ("rb_sec", True), ("rb_util", True), ("rb_f1", True),
        ("peep_leak", False), ("peep_qual", True), ("peep_atc", True),
    ]
    labels = {
        "B0": "B0 · Zero-shot",
        "B2": "B2 · SFT",
        "B3": "B3 · SFT + DPO",
        "R1": "R1 · Related work",
        "H1": "H1 · Paired absolute JEPA",
        "P0": "P0 · Paired SFT",
        "A1": "A1 · Paired balanced SFT",
        "U-J": "U-J · Paired SFT + CR-JEPA",
        "A1-J": "**A1-J · Paired balanced SFT + CR-JEPA**",
    }
    best_v: dict[str, float] = {}
    second_v: dict[str, float] = {}
    if rank_rows:
        for col, higher_better in cols:
            ds = {"ql": "quasileak", "pz": "privasis", "rb": "redacbench", "peep": "peep"}[col.split("_")[0]]
            vals = sorted({
                float(r[col]) for r in rows
                if r.get(col) not in ("", None) and not r.get(f"{ds}_alias", False)
            }, reverse=higher_better)
            if vals:
                best_v[col] = vals[0]
            if len(vals) >= 2:
                second_v[col] = vals[1]

    lines = [
        "| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m = r["method"]
        cells = [labels.get(m, m)]
        for col, _ in cols:
            ds = {"ql": "quasileak", "pz": "privasis", "rb": "redacbench", "peep": "peep"}[col.split("_")[0]]
            v = r.get(col, "")
            if m == "R1":
                cells.append("Pending")
            elif v in ("", None):
                cells.append("")
            else:
                fv = float(v)
                s = f"{fv:.2f}"
                if r.get(f"{ds}_alias", False):
                    s = f"= B2 ({s})"
                elif rank_rows:
                    if col in best_v and abs(fv - best_v[col]) < 1e-9:
                        s = f"**{s}**"
                    elif col in second_v and abs(fv - second_v[col]) < 1e-9:
                        s = f"<ins>{s}</ins>"
                cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _write_report_md(
    proto: dict[str, Any],
    main_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    reuse_summary: dict[str, Any],
    cov_rows: list[dict[str, Any]],
    total_gpu_h: float,
) -> None:
    lines = [
        "# Week 31 Report — In-Domain Evaluation of CR-JEPA and Decision-Balanced SFT",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Protocol:** `{proto['protocol_version']}` (`configs/w31_protocol.yaml`, seed `{proto['seed']}`, CFPO disabled throughout)",
        f"- **Reuse & Compute Summary:** `{reuse_summary['action_counts']}` | New fits completed: `{len(cov_rows)}` | New training GPU-hours: `{total_gpu_h:.2f}`",
        "- **Evaluation Scope:** One in-domain protocol per benchmark (`QuasiLeak` reused diagnostic test `n=500` pairs / `436` Strict / `296` JS; `Privasis-Zero` 5-fold doc-grouped OOF `n=300`; `RedacBench` 5-fold primary-policy-grouped OOF `n=514` / `8,053` props; `PEEP` held-out `tdev` `n=160`).",
        "- **R1 Status:** Explicitly `Pending` (reserved published baseline slot; documented in `configs/w31_protocol.yaml`).",
        "",
        "## 1. Main In-Domain Results (All Backbones × 4 Benchmarks)",
        "",
        "Within each backbone and column, **bold** = best and <ins>underline</ins> = second distinct score (unrounded). Aliased `P0 = B2` on QuasiLeak is counted once. External references are excluded from within-backbone ranking. Blank cells indicate uncovered runs still in progress.",
        "",
    ]

    for mk, title in (
        ("llama8b", "Llama-3.1-8B-Instruct"),
        ("qwen35_9b", "Qwen3.5-9B"),
        ("qwen4_35b", "Qwen4-35B-A3B"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        sub = [r for r in main_rows if r["model"] == mk]
        lines.extend(_format_ranked_table(sub, rank_rows=True))
        lines.append("")

    lines.append("### External references")
    lines.append("")
    ext_sub = [r for r in main_rows if r["model"] == "external"]
    lines.extend(_format_ranked_table(ext_sub, rank_rows=False))
    lines.append("")
    lines.append("*Note: `Gemma-4-31B-FP8` shares the same model family as the PEEP swap-consistent quality judge.*")
    lines.append("")

    lines.append("## 2. Paired Cluster Bootstrap Contrasts & 4-Arm Interactions (2,000 Resamples, 95% CI)")
    lines.append("")
    lines.append("Resampled clusters: QL `profile_id`, PZ `doc_id`, RB `primary_policy_id` (69 clusters, micro Security/Utility/F1 recomputed inside every replicate), PEEP `doc_id`. Negative Δ favors the first method on leakage metrics (`pz_any_leak`, `peep_leak`).")
    lines.append("")
    lines.append("| Backbone | Dataset | Contrast | Metric | Arm A | Arm B | Δ (pp) | 95% CI | Items / Clusters | 0-Excl |")
    lines.append("|---|---|---|---|---:|---:|---:|---|---:|---|")
    for d in delta_rows:
        lines.append(
            f"| `{d['model']}` | `{d['dataset']}` | `{d['contrast']}` | `{d['metric']}` | "
            f"{d['mean_a']:.2f} | {d['mean_b']:.2f} | **{d['delta_pp']:+.2f}** | "
            f"`[{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]` | {d['n_items']} / {d['n_clusters']} | `{d['zero_excluded']}` |"
        )
    lines.append("")

    lines.append("## 3. Artifacts & Traceability")
    lines.append("")
    lines.append("- Protocol: `configs/w31_protocol.yaml`")
    lines.append("- Reuse ledger: `reports/week31_data/reuse_manifest.csv`")
    lines.append("- Coverage & compute ledger: `reports/week31_data/coverage.csv`")
    lines.append("- Metrics CSVs: `reports/week31_data/metrics/{main,secondary,paired_deltas}.csv`")
    lines.append("")

    out_md = ROOT / proto["paths"]["report_path"]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w31_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["judge_oss", "judge_gemma", "score_and_report"])
    ap.add_argument("--models", default="", help="Optional comma-separated model keys")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    proto_path = ROOT / args.protocol
    proto = D31.load_w31_protocol(proto_path)
    models = [m.strip() for m in args.models.split(",") if m.strip()] or None

    if args.mode == "judge_oss":
        run_w31_judge_oss(proto, models=models)
    elif args.mode == "judge_gemma":
        run_w31_judge_gemma(proto, models=models, shard_idx=args.shard_idx, num_shards=args.num_shards)
    else:
        run_score_and_report(proto_path)


if __name__ == "__main__":
    main()
