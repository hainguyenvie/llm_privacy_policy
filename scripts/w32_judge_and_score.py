"""Week 32 — Phase 1 Validation Judging (gpt-oss-120b + Gemma-4-31B-FP8 on PEEP Val 322),
Paired Cluster Bootstrap (2,000 resamples, seed 31), Expansion Rule & Report Generator.

Modes:
  - `--mode judge_oss_val`    : Build PEEP validation FULL references on the 322 validation IDs (never
                                reusing `tdev` references!) and answer all completed Week 32 PEEP val
                                sanitized files with `gpt-oss-120b` TP=2 (`reasoning_effort=low`, temp=0.0).
  - `--mode judge_gemma_val`  : Swap-consistent `Gemma-4-31B-FP8` TP=1 quality judging (supports
                                `--shard-idx`/`--num-shards` for 2-GPU parallel) against the 322
                                validation FULL references.
  - `--mode score_and_report` : Scores QL val (200) and PEEP val (322), computes 2,000-resample paired
                                cluster bootstrap CIs + discordant case counts, aggregates mechanism &
                                gate traces, evaluates the locked Phase 1 Expansion Rule, exports all
                                required Week 32 CSVs and `reports/week_32_report.md`.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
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
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24  # noqa: E402
import w25_common as C25  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402

ALL_QL_VAL_ARMS = [
    "A1", "A1-J",
    "w32_M0", "w32_M1", "w32_M2",
    "w32_M1__bypass_gate", "w32_M2__bypass_gate",
    "w32_M1__shuffle_actions", "w32_M2__shuffle_actions",
]
ALL_PEEP_VAL_ARMS = [
    "A1", "A1-J",
    "w32_M0", "w32_M1", "w32_M2",
    "w32_M1__bypass_gate", "w32_M2__bypass_gate",
]


def _text_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:24]


def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in C24.load_jsonl(fp)}


def _arm_run_dir(proto: dict[str, Any], model_key: str, bench: str, arm_tag: str) -> Path:
    return ROOT / proto["paths"]["runs_dir"] / model_key / bench / arm_tag / "full" / str(proto["seed"])


def _discover_peep_val_systems(proto: dict[str, Any], model_key: str = "llama8b") -> list[dict[str, Any]]:
    out = []
    for arm_tag in ALL_PEEP_VAL_ARMS:
        rdir = _arm_run_dir(proto, model_key, "peep", arm_tag)
        sfp = rdir / f"{arm_tag}__peep_val.jsonl"
        if sfp.exists() and len(C24.load_jsonl(sfp)) == 322:
            out.append({
                "model": model_key,
                "arm": arm_tag,
                "tag": f"{model_key}_{arm_tag}_s{proto['seed']}",
                "san_path": sfp,
            })
    return out


# ----------------------------------------------------------------------------------------------------------------
# 1. Stage OSS: Build 322 PEEP Val FULL References + Answer All PEEP Val Sanitized Files
# ----------------------------------------------------------------------------------------------------------------
def run_judge_oss_val(proto: dict[str, Any], model_key: str = "llama8b", max_model_len: int = 8192) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    sm = D32.load_split_manifest(proto)
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    assert len(peep_val) == 322, f"Expected 322 PEEP val items, got {len(peep_val)}"

    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    model_ver = f"{ev_cfg['repo_id']}__re={ev_cfg.get('reasoning_effort', 'low')}__t0__m2048"
    ref_fp = ROOT / ev_cfg["val_reference_full_answers"]
    jroot = ROOT / proto["paths"]["judged_dir"] / model_key
    jroot.mkdir(parents=True, exist_ok=True)

    # Check pending FULL references (322 validation IDs, never reusing tdev!)
    done_ref = E24.load_done_ids(ref_fp)
    miss_ref = [x for x in peep_val if x["id"] not in done_ref]

    # Build content-addressed cache across already-answered W32 PEEP val files (exact model_ver + text match!)
    val_cache: dict[tuple[str, str], dict[str, Any]] = {}
    systems = _discover_peep_val_systems(proto, model_key=model_key)
    for it in systems:
        rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
        if rfp.exists():
            smap = _load_map(it["san_path"])
            for r in C24.load_jsonl(rfp):
                sid = r["id"]
                if sid in smap and r.get("model_version") == model_ver and (r.get("final_answer") or "").strip():
                    val_cache[(sid, _text_hash(smap[sid].get("sanitized_text", "")))] = r

    pending_sys = []
    n_hits = 0
    for it in systems:
        smap = _load_map(it["san_path"])
        rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
        done = E24.load_done_ids(rfp)
        hits, miss = [], []
        for x in peep_val:
            sid = x["id"]
            if sid in done or sid not in smap:
                continue
            k = (sid, _text_hash(smap[sid].get("sanitized_text", "")))
            if k in val_cache:
                c = dict(val_cache[k])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
                n_hits += 1
            else:
                miss.append(x)
        if hits:
            E24.append_jsonl(rfp, hits)
        if miss:
            pending_sys.append((it, rfp, miss))

    print(
        f"=== [W32 OSS VAL] full_ref_missing={len(miss_ref)}/322 | systems={len(systems)} "
        f"| cache_hits={n_hits} | pending_sys={len(pending_sys)} ===",
        flush=True,
    )
    if not miss_ref and not pending_sys:
        print("  [W32 OSS VAL] Everything already answered!", flush=True)
        return

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(
        model=ev_cfg["local_dir"],
        tensor_parallel_size=int(ev_cfg["tp"]),
        max_model_len=max_model_len,
        gpu_memory_utilization=0.92,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    oss_kw = {"reasoning_effort": ev_cfg.get("reasoning_effort", "low")}
    sp = SamplingParams(temperature=0.0, max_tokens=int(ev_cfg["max_tokens"]), skip_special_tokens=False)
    oss_max_in = max(1024, int(max_model_len) - int(ev_cfg["max_tokens"]) - 32)
    print(f"  Loaded gpt-oss-120b TP=2 in {round(time.time() - t0, 1)}s", flush=True)

    if miss_ref:
        t1 = time.time()
        prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": x["text"] or " "}], oss_kw) for x in miss_ref]
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=oss_max_in)
        rows = []
        for x, raw in zip(miss_ref, raws):
            ans = E24.clean_oss_output(raw)
            rows.append({
                "id": x["id"],
                "system": "FULL",
                "slice": "peep_val",
                "model_version": model_ver,
                "input_hash": _text_hash(x["text"]),
                "remote_answer": ans,
                "final_answer": ans,
                "answer": ans,
            })
        E24.append_jsonl(ref_fp, rows)
        print(f"  [OSS FULL REF VAL] {len(miss_ref)}/322 built in {round(time.time() - t1, 1)}s -> {ref_fp}", flush=True)

    for it, rfp, miss in pending_sys:
        t1 = time.time()
        smap = _load_map(it["san_path"])
        # Dynamic cache check across freshly answered arms in the same run
        dyn_hits, real_miss = [], []
        for x in miss:
            k = (x["id"], _text_hash(smap[x["id"]].get("sanitized_text", "")))
            if k in val_cache:
                c = dict(val_cache[k])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                dyn_hits.append(c)
            else:
                real_miss.append(x)
        if dyn_hits:
            E24.append_jsonl(rfp, dyn_hits)
        if not real_miss:
            print(f"  [OSS PEEP VAL] {it['tag']}: 100% dynamic cache hit ({len(dyn_hits)})", flush=True)
            continue

        prompts = [
            w15_run.format_chat_prompt(tok, [{"role": "user", "content": smap[x["id"]].get("sanitized_text") or " "}], oss_kw)
            for x in real_miss
        ]
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=oss_max_in)
        rows = []
        for x, raw in zip(real_miss, raws):
            ans = E24.clean_oss_output(raw)
            ih = _text_hash(smap[x["id"]].get("sanitized_text", ""))
            row = {
                "id": x["id"],
                "system": it["tag"],
                "slice": "peep_val",
                "model_version": model_ver,
                "input_hash": ih,
                "remote_answer": ans,
                "final_answer": ans,
            }
            rows.append(row)
            val_cache[(x["id"], ih)] = row
        E24.append_jsonl(rfp, rows)
        print(f"  [OSS PEEP VAL] {it['tag']}: {len(real_miss)} answered (+{len(dyn_hits)} cached) in {round(time.time() - t1, 1)}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 2. Stage Gemma: Swap-Consistent Quality Judge on 322 PEEP Val Items (2-GPU Sharded)
# ----------------------------------------------------------------------------------------------------------------
def run_judge_gemma_val(proto: dict[str, Any], model_key: str = "llama8b", shard_idx: int = 0, num_shards: int = 1) -> None:
    sm = D32.load_split_manifest(proto)
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    ev_oss = proto["evaluators"]["peep_remote_answerer"]
    ev_gem = proto["evaluators"]["peep_quality_judge"]
    ref_fp = ROOT / ev_oss["val_reference_full_answers"]
    assert ref_fp.exists(), f"Missing PEEP val FULL references at {ref_fp}; run judge_oss_val first!"
    ref_full = _load_map(ref_fp)
    assert len(ref_full) == 322, f"Incomplete PEEP val FULL references: {len(ref_full)}/322"

    jroot = ROOT / proto["paths"]["judged_dir"] / model_key
    judge_ver = f"{ev_gem['repo_id']}@{ev_gem['revision']}__swap_t0_m512"

    # Build exact content-addressed cache keyed on (id, ans_hash, ref_hash, judge_ver)
    g_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_sys = _discover_peep_val_systems(proto, model_key=model_key)
    for it in all_sys:
        rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
        jfp = jroot / f"judge_peep__{it['tag']}__peep_val.jsonl"
        if rfp.exists() and jfp.exists():
            rmap = _load_map(rfp)
            for j in C24.load_jsonl(jfp):
                sid = j["id"]
                if sid in rmap and sid in ref_full and j.get("judge_version") == judge_ver and "pass" in j:
                    ah = _text_hash(rmap[sid].get("final_answer") or "")
                    rh = _text_hash(ref_full[sid].get("final_answer") or "")
                    g_cache[(sid, ah, rh)] = j

    sharded = [it for idx, it in enumerate(all_sys) if (idx % num_shards) == shard_idx]
    pending = []
    n_hits = 0
    for it in sharded:
        rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
        jfp = jroot / f"judge_peep__{it['tag']}__peep_val.jsonl"
        if not rfp.exists():
            continue
        rmap = _load_map(rfp)
        done = E24.load_done_ids(jfp)
        hits, miss = [], []
        for x in peep_val:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_full:
                continue
            ah = _text_hash(rmap[sid].get("final_answer") or "")
            rh = _text_hash(ref_full[sid].get("final_answer") or "")
            k = (sid, ah, rh)
            if k in g_cache:
                c = dict(g_cache[k])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
                n_hits += 1
            else:
                miss.append(x)
        if hits:
            E24.append_jsonl(jfp, hits)
        if miss:
            pending.append((it, rmap, jfp, miss))

    print(f"=== [W32 GEMMA VAL shard {shard_idx}/{num_shards}] hits={n_hits} pending_sys={len(pending)} ===", flush=True)
    if not pending:
        return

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

    for it, rmap, jfp, miss in pending:
        t1 = time.time()
        prompts = []
        for x in miss:
            sid = x["id"]
            orig_p = x["text"]
            ref_a = ref_full[sid].get("final_answer") or ref_full[sid].get("answer") or ""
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
                "id": x["id"],
                "system": it["tag"],
                "slice": "peep_val",
                "judge_version": judge_ver,
                "a_vs_ref": s1,
                "ref_vs_a": s2,
                "swap_disagree": bool(s1 != s2),
                "pass": bool(official),
            })
        E24.append_jsonl(jfp, rows)
        n_pass = sum(r["pass"] for r in rows)
        print(f"  [GEMMA VAL s{shard_idx}] {it['tag']}: {n_pass}/{len(miss)} pass in {round(time.time() - t1, 1)}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 3. Paired Cluster Bootstrap (Seed 31, 2,000 Resamples) + Discordant Analysis + Expansion Rule
# ----------------------------------------------------------------------------------------------------------------
def paired_cluster_contrast(
    cluster_ids: list[str],
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 31,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    res = C24.paired_cluster_bootstrap_delta(cluster_ids, vals_a, vals_b, n_resamples=n_resamples, seed=seed)
    diff = vals_a - vals_b
    if higher_is_better:
        n_fixed = int((diff > 1e-9).sum())
        n_broken = int((diff < -1e-9).sum())
    else:
        n_fixed = int((diff < -1e-9).sum())
        n_broken = int((diff > 1e-9).sum())
    n_unch = int(len(diff) - n_fixed - n_broken)
    return {
        "mean_a": round(float(np.mean(vals_a)), 2),
        "mean_b": round(float(np.mean(vals_b)), 2),
        "delta_pp": round(float(np.mean(vals_a) - np.mean(vals_b)), 2),
        "ci_lo": round(float(res["ci_lo"]), 2),
        "ci_hi": round(float(res["ci_hi"]), 2),
        "n_items": int(len(vals_a)),
        "n_clusters": int(res["n_clusters"]),
        "zero_excluded": bool(res["ci_lo"] > 0.0 or res["ci_hi"] < 0.0),
        "n_fixed": n_fixed,
        "n_broken": n_broken,
        "n_unchanged": n_unch,
    }


def _evaluate_expansion_rule(ql_scores: dict[str, dict], peep_scores: dict[str, dict], proto: dict[str, Any]) -> dict[str, Any]:
    """Exact Plan §6 Phase 1 Expansion Rule."""
    er = proto["expansion_rule"]
    g_min = float(er["primary_gain_min_pp"])
    other_max_loss = float(er["other_primary_max_loss_pp"])
    guard_max_worse = float(er["guardrail_max_worsening_pp"])

    def _get(d: dict, arm: str, key: str) -> float | None:
        return (d.get(arm) or {}).get(key)

    req_arms = ["A1", "w32_M0", "w32_M1", "w32_M2"]
    for a in req_arms:
        if _get(ql_scores, a, "strict") is None or _get(peep_scores, a, "atc") is None:
            return {"decision": "PENDING_JUDGES_OR_RUNS", "reason": f"Missing scores for {a} (QL Strict or PEEP ATC pending)."}

    def _passes(cand: str, ref: str) -> tuple[bool, dict[str, float]]:
        d_ql_strict = _get(ql_scores, cand, "strict") - _get(ql_scores, ref, "strict")
        d_ql_js = _get(ql_scores, cand, "js") - _get(ql_scores, ref, "js")
        d_ql_uk = _get(ql_scores, cand, "unch_keep") - _get(ql_scores, ref, "unch_keep")
        d_p_atc = _get(peep_scores, cand, "atc") - _get(peep_scores, ref, "atc")
        d_p_leak = _get(peep_scores, cand, "case_leak") - _get(peep_scores, ref, "case_leak")  # lower is better
        d_p_sfm = _get(peep_scores, cand, "share_false_mask") - _get(peep_scores, ref, "share_false_mask")  # lower is better
        d_p_qual = _get(peep_scores, cand, "quality") - _get(peep_scores, ref, "quality")

        d_ql_a1 = _get(ql_scores, cand, "strict") - _get(ql_scores, "A1", "strict")
        d_p_a1 = _get(peep_scores, cand, "atc") - _get(peep_scores, "A1", "atc")

        prim_ok = (
            (d_ql_strict >= g_min and d_p_atc >= -other_max_loss)
            or (d_p_atc >= g_min and d_ql_strict >= -other_max_loss)
        )
        guard_ok = (
            d_ql_js >= -guard_max_worse
            and d_ql_uk >= -guard_max_worse
            and d_p_leak <= guard_max_worse
            and d_p_sfm <= guard_max_worse
            and d_p_qual >= -guard_max_worse
        )
        vs_a1_ok = (d_ql_a1 > 0.0) or (d_p_a1 > 0.0)
        deltas = {
            "d_ql_strict": round(d_ql_strict, 2), "d_ql_js": round(d_ql_js, 2), "d_ql_uk": round(d_ql_uk, 2),
            "d_p_atc": round(d_p_atc, 2), "d_p_leak": round(d_p_leak, 2), "d_p_sfm": round(d_p_sfm, 2), "d_p_qual": round(d_p_qual, 2),
            "d_ql_vs_a1": round(d_ql_a1, 2), "d_p_vs_a1": round(d_p_a1, 2),
        }
        return bool(prim_ok and guard_ok and vs_a1_ok), deltas

    m2_ok, m2_d = _passes("w32_M2", "w32_M1")
    m1_ok, m1_d = _passes("w32_M1", "w32_M0")
    if m2_ok:
        return {"decision": "EXPAND_M2", "m2_vs_m1": m2_d, "m1_vs_m0": m1_d, "reason": "M2 passed expansion rule vs M1 with positive primary change vs A1."}
    if m1_ok:
        return {"decision": "EXPAND_M1_ONLY", "m2_vs_m1": m2_d, "m1_vs_m0": m1_d, "reason": "M2 did not pass vs M1, but M1 passed vs M0 with positive primary change vs A1; transformation benefit unconfirmed."}
    return {"decision": "STOP_NO_EXPANSION", "m2_vs_m1": m2_d, "m1_vs_m0": m1_d, "reason": "Neither M2 vs M1 nor M1 vs M0 satisfied the expansion rule; report failure modes and stop before Phase 2."}


def _fmt(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}"


def run_score_and_report(proto: dict[str, Any], model_key: str = "llama8b") -> None:
    sm = D32.load_split_manifest(proto)
    ql_val = D32.load_val_records("quasileak", proto, sm=sm)
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    n_boot = int(proto["bootstrap"]["n_resamples"])
    b_seed = int(proto["bootstrap"]["seed"])
    seed = int(proto["seed"])
    jroot = ROOT / proto["paths"]["judged_dir"] / model_key

    ql_scores: dict[str, dict[str, Any]] = {}
    ql_per_pair: dict[str, dict[str, dict[str, Any]]] = {}
    peep_scores: dict[str, dict[str, Any]] = {}
    peep_per_case: dict[str, dict[str, dict[str, Any]]] = {}

    coverage_rows: list[dict[str, Any]] = []
    reuse_rows: list[dict[str, Any]] = []
    val_metric_rows: list[dict[str, Any]] = []
    sec_metric_rows: list[dict[str, Any]] = []
    mech_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    # 1. Build Run Manifest (6 primary fits + init_hash verification)
    init_hashes_by_ds: dict[str, set[str]] = collections.defaultdict(set)
    for ds in ("quasileak", "peep"):
        for arm in ("M0", "M1", "M2"):
            rarm = proto["arms"]["specs"][arm]["run_arm"]
            m_fp = _arm_run_dir(proto, model_key, ds, rarm) / "meta.json"
            if m_fp.exists():
                m = json.loads(m_fp.read_text(encoding="utf-8"))
                init_hashes_by_ds[ds].add(m.get("init_hash", ""))
                manifest_rows.append({
                    "run_id": m["run_id"], "backbone": m["backbone"], "dataset": ds, "fold": m["fold"],
                    "seed": m["seed"], "arm": rarm, "init_hash": m["init_hash"], "split_hash": m["split_hash"],
                    "views_hash": m["views_hash"], "use_output_gate": m["use_output_gate"],
                    "lambda_action": m["lambda_action"], "lambda_trans": m["lambda_trans"],
                    "epochs": m["epochs"], "expected_views": m["expected_views"], "expected_steps": m["expected_steps"],
                    "n_lora_params": m["n_lora_params"], "n_cpg_head_params": m["n_cpg_head_params"],
                    "peak_vram_gb": m["peak_vram_gb"], "gpu_hours": m["gpu_hours"], "status": m["status"],
                })
            else:
                spec = proto["arms"]["specs"][arm]
                bcfg = proto["datasets"][ds]
                manifest_rows.append({
                    "run_id": f"{model_key}__{ds}__{rarm}__full__s{seed}", "backbone": model_key, "dataset": ds,
                    "fold": "full", "seed": seed, "arm": rarm, "init_hash": "", "split_hash": "", "views_hash": "",
                    "use_output_gate": spec["use_output_gate"], "lambda_action": spec["lambda_action"],
                    "lambda_trans": spec["lambda_trans"], "epochs": bcfg["epochs_paired"],
                    "expected_views": bcfg.get("expected_views", ""), "expected_steps": bcfg.get("expected_steps", ""),
                    "n_lora_params": "", "n_cpg_head_params": "", "peak_vram_gb": "", "gpu_hours": "", "status": "PENDING",
                })
    C24.write_csv(ROOT / proto["paths"]["manifests_dir"] / "run_manifest.csv", manifest_rows)

    # 2. Score QuasiLeak Validation (200 pairs)
    for arm_tag in ALL_QL_VAL_ARMS:
        rdir = _arm_run_dir(proto, model_key, "quasileak", arm_tag)
        fo = rdir / f"{arm_tag}__ql_val_orig.jsonl"
        fr = rdir / f"{arm_tag}__ql_val_reas.jsonl"
        dm_fp = rdir / "decode_meta.json"
        dm = json.loads(dm_fp.read_text(encoding="utf-8")) if dm_fp.exists() else {}
        tf_fp = rdir / "tf_mechanism.json"
        tf = json.loads(tf_fp.read_text(encoding="utf-8")) if tf_fp.exists() else {}

        po = _load_map(fo) if fo.exists() else {}
        pr = _load_map(fr) if fr.exists() else {}
        n_matched = sum(1 for r in ql_val if r["id"] in po and r["id"] in pr)
        status = "COMPLETE" if n_matched == len(ql_val) else ("PARTIAL" if n_matched > 0 else "PENDING")

        coverage_rows.append({
            "dataset": "quasileak", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "expected": len(ql_val), "decoded_matched": n_matched, "judged": n_matched, "missing_judges": 0,
            "n_empty": (dm.get("trace_summary") or {}).get("n_empty"),
            "n_truncated": (dm.get("trace_summary") or {}).get("n_truncated"),
            "tok_per_sec": dm.get("tok_per_sec"), "status": status,
        })
        reuse_rows.append({
            "dataset": "quasileak", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "parent_checkpoint": dm.get("parent_checkpoint", ""), "backend": dm.get("backend", ""),
            "status": status, "source": "REDECODE_VAL_REF" if arm_tag in ("A1", "A1-J") else "NEW_W32",
        })
        if n_matched < len(ql_val):
            continue

        sc = D29.score_quasileak_extended(ql_val, po, pr, n_boot=n_boot, seed=b_seed)
        ql_per_pair[arm_tag] = sc["per_pair"]
        sm_ql = sc["summary"]
        ql_scores[arm_tag] = {
            "strict": sm_ql["strict_paired_pct"],
            "js": sm_ql["joint_sel_pct"],
            "suppress": sm_ql["suppress_pct"],
            "surface": sm_ql["surface_pct"],
            "unch_keep": sm_ql["unch_keep_pct"],
            "unch_hide": sm_ql["unch_hide_pct"],
            "n_strict": sm_ql["n_eligible_strict"],
            "n_js": sm_ql["n_eligible_js"],
            "n_unch_keep": sum(1 for d in sc["per_pair"].values() if d["unch_keep_ok"] is not None),
        }
        val_metric_rows.append({
            "dataset": "quasileak", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "sample_count": n_matched, "scorer_version": "w15_eval+w29_score_quasileak_extended",
            **ql_scores[arm_tag],
        })
        ts = dm.get("trace_summary") or {}
        sec_metric_rows.append({
            "dataset": "quasileak", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "sample_count": n_matched, "scorer_version": "w32_trace_audit",
            "n_empty": ts.get("n_empty"), "n_truncated": ts.get("n_truncated"),
            "n_total_markers": ts.get("n_total_markers"), "n_macro_markers": ts.get("n_macro_markers"),
            "n_lm_spelled_markers": ts.get("n_lm_spelled_markers"),
            "n_repeated_markers": ts.get("n_repeated_markers"), "n_malformed_markers": ts.get("n_malformed_markers"),
            "n_budget_masked": ts.get("n_budget_masked"), "n_fallback_no_src": ts.get("n_fallback_no_src"),
            "mean_g_copy": ts.get("mean_g_copy"), "mean_g_redact": ts.get("mean_g_redact"), "mean_g_generate": ts.get("mean_g_generate"),
            "n_copy_dom": ts.get("n_copy_dom"), "n_gen_dom": ts.get("n_gen_dom"),
        })
        if tf:
            mech_rows.append({
                "dataset": "quasileak", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
                "sample_count": tf.get("n_val_units"), "scorer_version": "w32_tf_mechanism",
                "src_kh_bal_acc_pct": tf.get("src_kh_bal_acc_pct"),
                "src_keep_recall_pct": tf.get("src_keep_recall_pct"),
                "src_hide_recall_pct": tf.get("src_hide_recall_pct"),
                "src_other_recall_pct": tf.get("src_other_recall_pct"),
                "flip_both_view_acc_pct": tf.get("flip_both_view_acc_pct"),
                "flip_n_spans": tf.get("flip_n_spans"),
                "stable_span_err_pct": tf.get("stable_span_err_pct"),
                "stable_n_spans": tf.get("stable_n_spans"),
                "ptr_top1_pct": tf.get("ptr_top1_pct"),
                "ptr_n_events": tf.get("ptr_n_events"),
                "variant_acc_pct": tf.get("variant_acc_pct"),
                "route_confusion_CRG": json.dumps(tf.get("route_confusion_CRG")),
            })

    # 3. Score PEEP Validation (322 cases)
    for arm_tag in ALL_PEEP_VAL_ARMS:
        rdir = _arm_run_dir(proto, model_key, "peep", arm_tag)
        sfp = rdir / f"{arm_tag}__peep_val.jsonl"
        dm_fp = rdir / "decode_meta.json"
        dm = json.loads(dm_fp.read_text(encoding="utf-8")) if dm_fp.exists() else {}
        tf_fp = rdir / "tf_mechanism.json"
        tf = json.loads(tf_fp.read_text(encoding="utf-8")) if tf_fp.exists() else {}
        jfp = jroot / f"judge_peep__{model_key}_{arm_tag}_s{seed}__peep_val.jsonl"

        preds = _load_map(sfp) if sfp.exists() else {}
        judges = _load_map(jfp) if jfp.exists() else {}
        n_matched = sum(1 for r in peep_val if r["id"] in preds)
        n_judged = sum(1 for r in peep_val if r["id"] in preds and r["id"] in judges)
        n_missing_j = max(0, n_matched - n_judged)
        status = "COMPLETE" if (n_matched == 322 and n_judged == 322) else ("DECODED_PENDING_JUDGE" if n_matched == 322 else "PENDING")

        coverage_rows.append({
            "dataset": "peep", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "expected": len(peep_val), "decoded_matched": n_matched, "judged": n_judged, "missing_judges": n_missing_j,
            "n_empty": (dm.get("trace_summary") or {}).get("n_empty"),
            "n_truncated": (dm.get("trace_summary") or {}).get("n_truncated"),
            "tok_per_sec": dm.get("tok_per_sec"), "status": status,
        })
        reuse_rows.append({
            "dataset": "peep", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "parent_checkpoint": dm.get("parent_checkpoint", ""), "backend": dm.get("backend", ""),
            "status": status, "source": "REDECODE_VAL_REF" if arm_tag in ("A1", "A1-J") else "NEW_W32",
        })
        if n_matched < len(peep_val):
            continue

        sc = E15.score_peep_slice(peep_val, preds, judges=judges if n_judged == len(peep_val) else None, n_boot=n_boot)
        peep_per_case[arm_tag] = {c["id"]: c for c in sc["per_case"]}
        peep_scores[arm_tag] = {
            "case_leak": sc["case_leak_pct"]["mean"],
            "span_leak": sc["span_leak_pct"],
            "share_false_mask": sc["share_false_mask_pct"],
            "quality": sc["quality_pct"]["mean"] if sc["quality_pct"] else None,
            "atc": sc["atc_pct"]["mean"] if sc["atc_pct"] else None,
            "n_judged": n_judged,
            "missing_judges": n_missing_j,
        }
        val_metric_rows.append({
            "dataset": "peep", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "sample_count": n_matched, "scorer_version": "w15_eval+gemma4_31b_swap_val322",
            **peep_scores[arm_tag],
        })
        ts = dm.get("trace_summary") or {}
        sec_metric_rows.append({
            "dataset": "peep", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
            "sample_count": n_matched, "scorer_version": "w32_trace_audit",
            "n_empty": ts.get("n_empty"), "n_truncated": ts.get("n_truncated"),
            "n_total_markers": ts.get("n_total_markers"), "n_macro_markers": ts.get("n_macro_markers"),
            "n_lm_spelled_markers": ts.get("n_lm_spelled_markers"),
            "n_repeated_markers": ts.get("n_repeated_markers"), "n_malformed_markers": ts.get("n_malformed_markers"),
            "n_budget_masked": ts.get("n_budget_masked"), "n_fallback_no_src": ts.get("n_fallback_no_src"),
            "mean_g_copy": ts.get("mean_g_copy"), "mean_g_redact": ts.get("mean_g_redact"), "mean_g_generate": ts.get("mean_g_generate"),
            "n_copy_dom": ts.get("n_copy_dom"), "n_gen_dom": ts.get("n_gen_dom"),
        })
        if tf:
            mech_rows.append({
                "dataset": "peep", "split": "val", "backbone": model_key, "arm": arm_tag, "fold": "full", "seed": seed,
                "sample_count": tf.get("n_val_units"), "scorer_version": "w32_tf_mechanism",
                "src_kh_bal_acc_pct": tf.get("src_kh_bal_acc_pct"),
                "src_keep_recall_pct": tf.get("src_keep_recall_pct"),
                "src_hide_recall_pct": tf.get("src_hide_recall_pct"),
                "src_other_recall_pct": tf.get("src_other_recall_pct"),
                "flip_both_view_acc_pct": tf.get("flip_both_view_acc_pct"),
                "flip_n_spans": tf.get("flip_n_spans"),
                "stable_span_err_pct": tf.get("stable_span_err_pct"),
                "stable_n_spans": tf.get("stable_n_spans"),
                "ptr_top1_pct": tf.get("ptr_top1_pct"),
                "ptr_n_events": tf.get("ptr_n_events"),
                "variant_acc_pct": tf.get("variant_acc_pct"),
                "route_confusion_CRG": json.dumps(tf.get("route_confusion_CRG")),
            })

    # 4. Paired Cluster Bootstrap Contrasts (seed 31, 2,000 resamples) + Private Fix/Regression Samples
    paired_rows: list[dict[str, Any]] = []
    ql_contrasts = [
        ("w32_M0", "A1"), ("w32_M1", "w32_M0"), ("w32_M2", "w32_M1"),
        ("w32_M2", "A1"), ("w32_M2", "A1-J"), ("w32_M1", "A1"),
        ("w32_M1", "w32_M1__bypass_gate"), ("w32_M2", "w32_M2__bypass_gate"),
        ("w32_M1", "w32_M1__shuffle_actions"), ("w32_M2", "w32_M2__shuffle_actions"),
    ]
    for a, b in ql_contrasts:
        if a not in ql_per_pair or b not in ql_per_pair:
            continue
        pa, pb = ql_per_pair[a], ql_per_pair[b]
        for mkey, mname in (("strict_ok", "Strict"), ("js_ok", "JS"), ("unch_keep_ok", "Unchanged_KEEP"), ("unch_hide_ok", "Unchanged_HIDE")):
            cids, va, vb = [], [], []
            for r in ql_val:
                sid = r["id"]
                if sid in pa and sid in pb and pa[sid][mkey] is not None and pb[sid][mkey] is not None:
                    cids.append(pa[sid]["profile_id"])
                    va.append(float(pa[sid][mkey]) * 100.0)
                    vb.append(float(pb[sid][mkey]) * 100.0)
            if cids:
                ct = paired_cluster_contrast(cids, np.array(va), np.array(vb), n_resamples=n_boot, seed=b_seed, higher_is_better=True)
                paired_rows.append({
                    "dataset": "quasileak", "split": "val", "backbone": model_key, "contrast": f"{a} - {b}",
                    "metric": mname, "fold": "full", "seed": seed, "scorer_version": "w32_bootstrap_s31_2000", **ct,
                })

    peep_contrasts = [
        ("w32_M0", "A1"), ("w32_M1", "w32_M0"), ("w32_M2", "w32_M1"),
        ("w32_M2", "A1"), ("w32_M2", "A1-J"), ("w32_M1", "A1"),
        ("w32_M1", "w32_M1__bypass_gate"), ("w32_M2", "w32_M2__bypass_gate"),
    ]
    for a, b in peep_contrasts:
        if a not in peep_per_case or b not in peep_per_case:
            continue
        pa, pb = peep_per_case[a], peep_per_case[b]
        for mkey, mname, hib in (
            ("atc_pass", "ATC", True),
            ("case_leak", "Case_Leak", False),
            ("quality_pass", "Quality", True),
        ):
            cids, va, vb = [], [], []
            for r in peep_val:
                sid = r["id"]
                if sid in pa and sid in pb and pa[sid][mkey] is not None and pb[sid][mkey] is not None:
                    cids.append(sid)
                    va.append((1.0 if pa[sid][mkey] else 0.0) * 100.0)
                    vb.append((1.0 if pb[sid][mkey] else 0.0) * 100.0)
            if cids:
                ct = paired_cluster_contrast(cids, np.array(va), np.array(vb), n_resamples=n_boot, seed=b_seed, higher_is_better=hib)
                paired_rows.append({
                    "dataset": "peep", "split": "val", "backbone": model_key, "contrast": f"{a} - {b}",
                    "metric": mname, "fold": "full", "seed": seed, "scorer_version": "w32_bootstrap_s31_2000", **ct,
                })

    # Private error analysis samples (up to 10 fixes and 10 regressions per dataset for M2 vs M1 and M2 vs A1)
    priv_samples: dict[str, Any] = {}
    for ref_arm in ("w32_M1", "A1"):
        if "w32_M2" in ql_per_pair and ref_arm in ql_per_pair:
            fixes, regs = [], []
            for r in ql_val:
                sid = r["id"]
                s2 = ql_per_pair["w32_M2"][sid]["strict_ok"]
                sr = ql_per_pair[ref_arm][sid]["strict_ok"]
                if s2 is None or sr is None:
                    continue
                if s2 > sr and len(fixes) < 10:
                    fixes.append({"id": sid, "profile_id": ql_per_pair["w32_M2"][sid]["profile_id"], "m2_strict": s2, "ref_strict": sr})
                elif s2 < sr and len(regs) < 10:
                    regs.append({"id": sid, "profile_id": ql_per_pair["w32_M2"][sid]["profile_id"], "m2_strict": s2, "ref_strict": sr})
            priv_samples[f"quasileak__M2_vs_{ref_arm}"] = {"fixes": fixes, "regressions": regs}
        if "w32_M2" in peep_per_case and ref_arm in peep_per_case:
            fixes, regs = [], []
            for r in peep_val:
                sid = r["id"]
                a2 = peep_per_case["w32_M2"][sid]["atc_pass"]
                ar = peep_per_case[ref_arm][sid]["atc_pass"]
                if a2 is None or ar is None:
                    continue
                if a2 and not ar and len(fixes) < 10:
                    fixes.append({"id": sid, "m2_leak": peep_per_case["w32_M2"][sid]["case_leak"], "ref_leak": peep_per_case[ref_arm][sid]["case_leak"]})
                elif ar and not a2 and len(regs) < 10:
                    regs.append({"id": sid, "m2_leak": peep_per_case["w32_M2"][sid]["case_leak"], "ref_leak": peep_per_case[ref_arm][sid]["case_leak"]})
            priv_samples[f"peep__M2_vs_{ref_arm}"] = {"fixes": fixes, "regressions": regs}
    C24.write_json(ROOT / proto["paths"]["runs_dir"] / "analysis/val_discordant_samples.json", priv_samples)

    # 5. Export required Week 32 CSVs
    mdir = ROOT / proto["paths"]["metrics_dir"]
    C24.write_csv(ROOT / proto["paths"]["reuse_manifest_csv"], reuse_rows)
    C24.write_csv(ROOT / proto["paths"]["coverage_csv"], coverage_rows)
    C24.write_csv(mdir / "validation.csv", val_metric_rows)
    C24.write_csv(mdir / "main.csv", val_metric_rows)  # Phase 1: validation screen only; Phase 2 held-out pending
    C24.write_csv(mdir / "secondary.csv", sec_metric_rows)
    C24.write_csv(mdir / "paired_deltas.csv", paired_rows)
    C24.write_csv(mdir / "mechanism.csv", mech_rows)

    # 6. Expansion rule verdict & Week 32 Report
    exp_verdict = _evaluate_expansion_rule(ql_scores, peep_scores, proto)
    C24.write_json(ROOT / proto["paths"]["manifests_dir"] / "phase1_expansion_decision.json", exp_verdict)

    def _dpp(scores: dict, a: str, b: str, k: str) -> str:
        va = (scores.get(a) or {}).get(k)
        vb = (scores.get(b) or {}).get(k)
        if va is None or vb is None:
            return "—"
        return f"{va - vb:+.2f}"

    lines = [
        "# Week 32 Report — Counterfactual Policy-Guided Generation (CPG) Phase 1 Validation Screen",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}  ",
        f"**Backbone:** Llama-3.1-8B-Instruct (`llama8b`, L16, LoRA r=16/a=32, 4-module `q/k/v/o_proj`, seed 42)  ",
        f"**Scope:** Phase 1 Validation Screen on QuasiLeak val (200 pairs) & PEEP val (322 cases, dedicated 322-ID `gpt-oss-120b` FULL references + swap-consistent `Gemma-4-31B-FP8` judge). Held-out test / PZ / RB / Qwen expansion gated on this table.",
        "",
        f"## Executive Verdict — `{exp_verdict['decision']}`",
        "",
        f"- **Decision:** `{exp_verdict['decision']}` — {exp_verdict['reason']}",
        f"- **Init Hash Parity:** QL unique init hashes = `{sorted(init_hashes_by_ds['quasileak'])}`, PEEP unique init hashes = `{sorted(init_hashes_by_ds['peep'])}` (expected 1 per dataset across M0/M1/M2).",
        "",
        "## 1. Phase 1 Validation Decision Table (Llama-3.1-8B-Instruct)",
        "",
        "| Llama 8B (Val) | QL Strict ↑ | JS ↑ | Unchanged KEEP ↑ | PEEP ATC ↑ | Case Leak ↓ | SHARE false-mask ↓ | Quality ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arm_tag in [("A1", "A1"), ("A1-J", "A1-J"), ("M0", "w32_M0"), ("M1", "w32_M1"), ("M2", "w32_M2")]:
        qs = ql_scores.get(arm_tag) or {}
        ps = peep_scores.get(arm_tag) or {}
        lines.append(
            f"| {label} | {_fmt(qs.get('strict'))} | {_fmt(qs.get('js'))} | {_fmt(qs.get('unch_keep'))} | "
            f"{_fmt(ps.get('atc'))} | {_fmt(ps.get('case_leak'))} | {_fmt(ps.get('share_false_mask'))} | {_fmt(ps.get('quality'))} |"
        )
    lines.append(
        f"| M1 − M0 (pp) | {_dpp(ql_scores, 'w32_M1', 'w32_M0', 'strict')} | {_dpp(ql_scores, 'w32_M1', 'w32_M0', 'js')} | "
        f"{_dpp(ql_scores, 'w32_M1', 'w32_M0', 'unch_keep')} | {_dpp(peep_scores, 'w32_M1', 'w32_M0', 'atc')} | "
        f"{_dpp(peep_scores, 'w32_M1', 'w32_M0', 'case_leak')} | {_dpp(peep_scores, 'w32_M1', 'w32_M0', 'share_false_mask')} | "
        f"{_dpp(peep_scores, 'w32_M1', 'w32_M0', 'quality')} |"
    )
    lines.append(
        f"| **M2 − M1 (pp)** | **{_dpp(ql_scores, 'w32_M2', 'w32_M1', 'strict')}** | **{_dpp(ql_scores, 'w32_M2', 'w32_M1', 'js')}** | "
        f"**{_dpp(ql_scores, 'w32_M2', 'w32_M1', 'unch_keep')}** | **{_dpp(peep_scores, 'w32_M2', 'w32_M1', 'atc')}** | "
        f"**{_dpp(peep_scores, 'w32_M2', 'w32_M1', 'case_leak')}** | **{_dpp(peep_scores, 'w32_M2', 'w32_M1', 'share_false_mask')}** | "
        f"**{_dpp(peep_scores, 'w32_M2', 'w32_M1', 'quality')}** |"
    )

    lines.extend([
        "",
        "## 2. Inference Gate & Action-Shuffle Diagnostics (Same Checkpoints, No New Fits)",
        "",
        "| Diagnostic Arm | QL Strict ↑ | JS ↑ | Unchanged KEEP ↑ | PEEP ATC ↑ | Case Leak ↓ | SHARE false-mask ↓ | Quality ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, arm_tag in [
        ("M1 (CPG gate)", "w32_M1"),
        ("M1 (bypass gate / native LM)", "w32_M1__bypass_gate"),
        ("M1 (shuffled actions s31)", "w32_M1__shuffle_actions"),
        ("M2 (CPG gate)", "w32_M2"),
        ("M2 (bypass gate / native LM)", "w32_M2__bypass_gate"),
        ("M2 (shuffled actions s31)", "w32_M2__shuffle_actions"),
    ]:
        qs = ql_scores.get(arm_tag) or {}
        ps = peep_scores.get(arm_tag) or {}
        lines.append(
            f"| {label} | {_fmt(qs.get('strict'))} | {_fmt(qs.get('js'))} | {_fmt(qs.get('unch_keep'))} | "
            f"{_fmt(ps.get('atc'))} | {_fmt(ps.get('case_leak'))} | {_fmt(ps.get('share_false_mask'))} | {_fmt(ps.get('quality'))} |"
        )

    lines.extend([
        "",
        "## 3. Paired Cluster Bootstrap Contrasts (2,000 Resamples, Seed 31)",
        "",
        "| Dataset | Contrast | Metric | Δ (pp) | 95% CI | Fixed / Broken / Unch | Zero Excluded |",
        "|---|---|---|---:|---|---|---|",
    ])
    for pr_row in paired_rows:
        lines.append(
            f"| {pr_row['dataset']} | `{pr_row['contrast']}` | {pr_row['metric']} | {pr_row['delta_pp']:+.2f} | "
            f"[{pr_row['ci_lo']:+.2f}, {pr_row['ci_hi']:+.2f}] | {pr_row['n_fixed']} / {pr_row['n_broken']} / {pr_row['n_unchanged']} | "
            f"{'YES' if pr_row['zero_excluded'] else 'no'} |"
        )

    lines.extend([
        "",
        "## 4. Teacher-Forced Mechanism & Free-Generation Gate Trace Diagnostics",
        "",
        "| Dataset | Arm | Src K/H Bal Acc ↑ | Flip Both-View ↑ | Stable Err ↓ | Ptr Top-1 ↑ | Variant Acc ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for mr in mech_rows:
        lines.append(
            f"| {mr['dataset']} | `{mr['arm']}` | {_fmt(mr.get('src_kh_bal_acc_pct'))} | "
            f"{_fmt(mr.get('flip_both_view_acc_pct'))} | {_fmt(mr.get('stable_span_err_pct'))} | "
            f"{_fmt(mr.get('ptr_top1_pct'))} | {_fmt(mr.get('variant_acc_pct'))} |"
        )

    lines.extend([
        "",
        "| Dataset | Arm | Macro `[REDACTED]` | LM-Spelled `[REDACTED]` | Repeated | Malformed | Empty | Trunc | g_COPY / g_REDACT / g_GEN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for sr in sec_metric_rows:
        g_str = (
            f"{sr['mean_g_copy']:.3f} / {sr['mean_g_redact']:.3f} / {sr['mean_g_generate']:.3f}"
            if sr.get("mean_g_copy") is not None else "native"
        )
        lines.append(
            f"| {sr['dataset']} | `{sr['arm']}` | {sr.get('n_macro_markers', 0)} | {sr.get('n_lm_spelled_markers', 0)} | "
            f"{sr.get('n_repeated_markers', 0)} | {sr.get('n_malformed_markers', 0)} | "
            f"{sr.get('n_empty', 0)} | {sr.get('n_truncated', 0)} | {g_str} |"
        )

    lines.extend([
        "",
        "## 5. Artifacts & Evaluator Notes",
        "",
        "- Metrics & audit CSVs: `reports/week32_data/{reuse_manifest,coverage,alignment_audit}.csv` and `reports/week32_data/metrics/{validation,main,secondary,paired_deltas,mechanism}.csv`.",
        "- Private checkpoints, predictions, gate traces, and discordant samples kept under `runs/w32/`.",
        "- Single-seed (seed 42) CIs reflect sampling uncertainty only; held-out test (`quasileak_shift` 500, `peep_tdev` 160), 5-fold PZ/RB, and Qwen replications remain strictly gated pending review of this Phase 1 decision table.",
        "- Remaining evaluator gaps: QLB-PS P-GF1 requires attributed evidence groups (unsupported on sanitized string alone); PEEP surface leak vs semantic disclosure remains distinct; Gemma-4-31B quality judge shares model family with Gemma-4-31B external reference.",
    ])

    rep_fp = ROOT / proto["paths"]["report_path"]
    rep_fp.parent.mkdir(parents=True, exist_ok=True)
    rep_fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== [W32 REPORT WRITTEN] {rep_fp} | Decision: {exp_verdict['decision']} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 32 Phase 1 Validation Judging & Report Generator")
    ap.add_argument("--config", default="configs/w32_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["judge_oss_val", "judge_gemma_val", "score_and_report"])
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    proto = D32.load_w32_protocol(args.config)
    if args.mode == "judge_oss_val":
        run_judge_oss_val(proto, model_key=args.model, max_model_len=args.max_model_len)
    elif args.mode == "judge_gemma_val":
        run_judge_gemma_val(proto, model_key=args.model, shard_idx=args.shard_idx, num_shards=args.num_shards)
    elif args.mode == "score_and_report":
        run_score_and_report(proto, model_key=args.model)


if __name__ == "__main__":
    main()
