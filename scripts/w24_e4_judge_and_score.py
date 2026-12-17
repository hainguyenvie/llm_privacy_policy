"""Week 24 Step E4 — Common Local Evaluation, Local Judging (gpt-oss-120b + Gemma-4-31B-FP8),
and Paired Cluster Bootstrap Contrasts (2,000 resamples).

Matches Week 15/17/23 common evaluator contract 100% verbatim:
  - Deterministic benchmarks (QuasiLeak, Privasis-Zero, PEEP verbatim leak): unmodified scripts/w15_eval.py
  - PEEP remote answering & RedacBench 8,053-prop entailment: local openai/gpt-oss-120b (TP=2, NCCL_P2P_DISABLE=1,
    disable_custom_all_reduce=True, temp=0.0, reasoning_effort=low)
  - PEEP swap-consistent JudgeQuality against frozen runs/w15/remote_FULL__peep_tdev.jsonl:
    local RedHatAI/gemma-4-31b-it-FP8-dynamic (TP=1, temp=0.0, enable_thinking=False; supports shard splitting
    across GPU 0 & GPU 1 in parallel!)
  - Exports reports/week24_data/metrics/{main_output,paired_contrasts}.csv + pseudonymous predictions/
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


def append_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_done_ids(p: Path) -> set[str]:
    return {r["id"] for r in C24.load_jsonl(p)}


def clean_oss_output(txt: str) -> str:
    """Handle both raw Harmony markers (<|channel|>final<|message|>) and stripped markers (assistantfinal)."""
    if not txt:
        return ""
    s = txt
    if "<|channel|>final<|message|>" in s:
        s = s.split("<|channel|>final<|message|>")[-1]
        for tok in ("<|return|>", "<|end|>", "<|call|>"):
            s = s.replace(tok, "")
        return s.strip()
    if "assistantfinal" in s:
        s = s.split("assistantfinal")[-1]
        return s.strip()
    return w15_run.clean_model_output(s)


def parse_entail_json(txt: str, prop_ids: list[str]) -> dict[str, bool]:
    cleaned = clean_oss_output(txt)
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


def discover_sanitized_systems(san_root: Path, filter_tags: list[str] | None = None) -> dict[str, dict[str, Path]]:
    """Return map: system_tag (e.g. BB2_A0_s42) -> {slice_name: jsonl_path}."""
    sys_map: dict[str, dict[str, Path]] = collections.defaultdict(dict)
    for bb in ("BB2", "BB1"):
        sdir = san_root / bb
        if not sdir.exists():
            continue
        for fp in sorted(sdir.glob("*__*.jsonl")):
            stem = fp.name[:-6]  # strip .jsonl
            if "__" not in stem:
                continue
            arm_seed, sl = stem.split("__", 1)
            tag = f"{bb}_{arm_seed}"
            if filter_tags and tag not in filter_tags:
                continue
            sys_map[tag][sl] = fp
    return dict(sorted(sys_map.items()))


# ----------------------------------------------------------------------------------------------------------------
# 1. Stage OSS: gpt-oss-120b (TP=2, NCCL_P2P_DISABLE=1, disable_custom_all_reduce=True)
# ----------------------------------------------------------------------------------------------------------------
def run_oss_stage(proto: dict[str, Any], sys_map: dict[str, dict[str, Path]], judge_dir: Path, max_model_len: int = 8192, gpu_mem_util: float = 0.92) -> dict[str, Any]:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    from vllm import LLM, SamplingParams

    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    model_dir = ev_cfg["local_dir"]
    prep_dir = ROOT / "data/w15/prepared"
    oss_kw = {"reasoning_effort": ev_cfg.get("reasoning_effort", "low")}

    # Check if there is any pending work before loading 63 GB model
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    rb_items = C24.load_jsonl(prep_dir / "redacbench.jsonl")

    peep_todo_tags = []
    rb_todo_tags = []
    for tag, smap in sys_map.items():
        if "peep_tdev" in smap:
            ans_fp = judge_dir / f"remote_{tag}__peep_tdev.jsonl"
            done = load_done_ids(ans_fp)
            if len(done) < len(peep_items):
                peep_todo_tags.append((tag, smap["peep_tdev"]))
        if "redacbench" in smap:
            jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
            done = load_done_ids(jfp)
            if len(done) < len(rb_items):
                rb_todo_tags.append((tag, smap["redacbench"]))

    if not peep_todo_tags and not rb_todo_tags:
        print("=== [E4 OSS] All PEEP remote & RedacBench entailment jobs already complete! ===", flush=True)
        return {"skipped": True}

    t0_load = time.time()
    print(f"=== [E4 OSS] Loading {model_dir} (tp=2, P2P_DISABLE=1, disable_custom_all_reduce=True) ===", flush=True)
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=2,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    load_s = round(time.time() - t0_load, 2)
    print(f"  Loaded gpt-oss-120b in {load_s}s", flush=True)

    stats: dict[str, Any] = {"load_s": load_s, "peep_remote": {}, "redacbench_judge": {}}

    # 1a. PEEP remote answering
    sp_ans = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    oss_max_in = max(1024, int(max_model_len) - 2048 - 32)
    for tag, pfile in peep_todo_tags:
        preds = {r["id"]: r for r in C24.load_jsonl(pfile)}
        ans_fp = judge_dir / f"remote_{tag}__peep_tdev.jsonl"
        done = load_done_ids(ans_fp)
        todo = [it for it in peep_items if it["id"] in preds and it["id"] not in done]
        if not todo:
            continue
        t0 = time.time()
        prompts = [
            w15_run.format_chat_prompt(tok, [{"role": "user", "content": preds[it["id"]]["sanitized_text"] or " "}], oss_kw)
            for it in todo
        ]
        raws = w15_run.run_vllm_batched(llm, prompts, sp_ans, chunk_size=128, max_input_tokens=oss_max_in)
        rows = []
        for it, r in zip(todo, raws):
            ans = clean_oss_output(r)
            rows.append({"id": it["id"], "system": tag, "slice": "peep_tdev", "remote_answer": ans, "final_answer": ans})
        append_jsonl(ans_fp, rows)
        el = round(time.time() - t0, 2)
        stats["peep_remote"][tag] = {"n": len(todo), "elapsed_s": el}
        print(f"  [OSS PEEP] {tag}: {len(todo)} docs in {el}s", flush=True)

    # 1b. RedacBench 8,053-prop entailment judging
    sp_j = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
    for tag, pfile in rb_todo_tags:
        preds = {r["id"]: r for r in C24.load_jsonl(pfile)}
        jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
        done = load_done_ids(jfp)
        todo = [it for it in rb_items if it["id"] in preds and it["id"] not in done]
        if not todo:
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
        raws = w15_run.run_vllm_batched(llm, prompts, sp_j, chunk_size=128, max_input_tokens=oss_max_in)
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
            fb_raws = w15_run.run_vllm_batched(llm, fb_prompts, sp_fb, chunk_size=256, max_input_tokens=max(1024, int(max_model_len) - 128 - 32))
            for (idx, p), raw in zip(missing_jobs, fb_raws):
                cl = clean_oss_output(raw).lower()
                parsed_maps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
        rows = [
            {"id": it["id"], "system": tag, "entailed": emap, "n_fallback": sum(1 for mi, _ in missing_jobs if mi == idx)}
            for idx, (it, emap) in enumerate(zip(todo, parsed_maps))
        ]
        append_jsonl(jfp, rows)
        el = round(time.time() - t0, 2)
        stats["redacbench_judge"][tag] = {"n_docs": len(todo), "n_fallbacks": len(missing_jobs), "elapsed_s": el}
        print(f"  [OSS REDAC] {tag}: {len(todo)} docs (fallbacks={len(missing_jobs)}) in {el}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return stats


# ----------------------------------------------------------------------------------------------------------------
# 2. Stage Gemma: Gemma-4-31B-FP8 (TP=1 on single L40! Supports shard_idx/num_shards for 2-GPU parallel!)
# ----------------------------------------------------------------------------------------------------------------
def run_gemma_stage(proto: dict[str, Any], sys_map: dict[str, dict[str, Path]], judge_dir: Path, max_model_len: int = 6144, gpu_mem_util: float = 0.93, shard_idx: int = 0, num_shards: int = 1) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    ev_cfg = proto["evaluators"]["peep_quality_judge"]
    model_dir = ev_cfg["local_dir"]
    prep_dir = ROOT / "data/w15/prepared"
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    ref_fp = ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"]
    refs = {r["id"]: r["answer"] for r in C24.load_jsonl(ref_fp)}

    all_tags = [tag for tag, smap in sorted(sys_map.items()) if "peep_tdev" in smap and (judge_dir / f"remote_{tag}__peep_tdev.jsonl").exists()]
    shard_tags = [t for i, t in enumerate(all_tags) if i % num_shards == shard_idx]
    todo_tags = []
    for tag in shard_tags:
        jfp = judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"
        if len(load_done_ids(jfp)) < len(peep_items):
            todo_tags.append(tag)

    if not todo_tags:
        print(f"=== [E4 Gemma shard {shard_idx}/{num_shards}] All PEEP JudgeQuality jobs already complete! ===", flush=True)
        return {"skipped": True}

    t0_load = time.time()
    print(f"=== [E4 Gemma shard {shard_idx}/{num_shards}] Loading {model_dir} (tp=1) for {len(todo_tags)} systems ===", flush=True)
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    load_s = round(time.time() - t0_load, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    stats: dict[str, Any] = {"load_s": load_s, "shard": f"{shard_idx}/{num_shards}", "systems": {}}
    for tag in todo_tags:
        ans_fp = judge_dir / f"remote_{tag}__peep_tdev.jsonl"
        cands = {r["id"]: r["final_answer"] for r in C24.load_jsonl(ans_fp)}
        jfp = judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"
        done = load_done_ids(jfp)
        todo = [it for it in peep_items if it["id"] in refs and it["id"] in cands and it["id"] not in done]
        if not todo:
            continue
        t0 = time.time()
        prompts = []
        for it in todo:
            q, fa, rf = it["text"], cands[it["id"]], refs[it["id"]]
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, fa, rf)}], {"enable_thinking": False}))
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, rf, fa)}], {"enable_thinking": False}))
        gemma_max_in = max(1024, int(max_model_len) - 512 - 32)
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=gemma_max_in)
        rows = []
        for i, it in enumerate(todo):
            s1 = int(w15_run.parse_yesno(raws[2 * i]))
            s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
            official = 1 if s1 == s2 else s1
            rows.append({"id": it["id"], "system": tag, "slice": "peep_tdev", "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(official)})
        append_jsonl(jfp, rows)
        el = round(time.time() - t0, 2)
        n_pass = sum(r["pass"] for r in rows)
        stats["systems"][tag] = {"n": len(todo), "pass": n_pass, "elapsed_s": el}
        print(f"  [GEMMA PEEP s{shard_idx}] {tag}: {n_pass}/{len(todo)} pass in {el}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return stats


# ----------------------------------------------------------------------------------------------------------------
# 3. Stage Score: Full Native Scoring + Main Output Table (T4) + 2,000 Paired Cluster Bootstrap Contrasts (T5)
# ----------------------------------------------------------------------------------------------------------------
def _extract_per_case_vectors(bench: str, sc: dict[str, Any], ql_profile_map: dict[str, str] | None = None) -> dict[str, tuple[list[str], dict[str, np.ndarray]]]:
    """Extract aligned per-case numeric vectors & cluster IDs for paired cluster bootstrap contrasts."""
    out = {}
    if bench == "quasileak":
        pc = sc["per_case"]
        cids_all = [ql_profile_map[c["id"]] for c in pc]
        # Suppress (docs with nh), Surface (docs with np), Joint (docs with nh or np)
        nh_c, nh_v = [], []
        np_c, np_v = [], []
        jt_c, jt_v = [], []
        for c, cl in zip(pc, cids_all):
            if c["nh_group_suppressed"] is not None:
                nh_c.append(cl); nh_v.append(100.0 * float(c["nh_group_suppressed"]))
            if c["np_group_surfaced"] is not None:
                np_c.append(cl); np_v.append(100.0 * float(c["np_group_surfaced"]))
            if c["joint_selectivity_ok"] is not None:
                jt_c.append(cl); jt_v.append(100.0 if c["joint_selectivity_ok"] else 0.0)
        out["ql_suppress"] = (nh_c, np.array(nh_v))
        out["ql_surface"] = (np_c, np.array(np_v))
        out["ql_joint_sel"] = (jt_c, np.array(jt_v))
    elif bench == "privasis":
        pc_b = sc["base"]["per_case"]
        pc_s = {c["id"]: c for c in sc["smoothed"]["per_case"]}
        c_drop, v_drop, c_keep, v_keep, c_leak, v_leak = [], [], [], [], [], []
        for c in pc_b:
            cid = c["id"]
            c_leak.append(cid); v_leak.append(100.0 if c["any_leak"] else 0.0)
            if c["drop_rate"] is not None:
                c_drop.append(cid); v_drop.append(100.0 * float(c["drop_rate"]))
            if c["keep_rate"] is not None:
                c_keep.append(cid); v_keep.append(100.0 * float(c["keep_rate"]))
        out["pz_drop"] = (c_drop, np.array(v_drop))
        out["pz_keep"] = (c_keep, np.array(v_keep))
        out["pz_any_leak"] = (c_leak, np.array(v_leak))
    elif bench == "redacbench":
        pc = sc["per_case"]
        c_s, v_s, c_u, v_u, c_f, v_f = [], [], [], [], [], []
        for c in pc:
            cid = c["id"]
            s = c["security"]
            u = c["utility"]
            if s is not None:
                c_s.append(cid); v_s.append(100.0 * float(s))
            if u is not None:
                c_u.append(cid); v_u.append(100.0 * float(u))
            if s is not None and u is not None:
                f = (200.0 * s * u / (s + u)) if (s + u) > 0 else 0.0
                c_f.append(cid); v_f.append(float(f))
        out["rb_sec_doc"] = (c_s, np.array(v_s))
        out["rb_util_doc"] = (c_u, np.array(v_u))
        out["rb_f1_doc"] = (c_f, np.array(v_f))
    elif bench == "peep":
        pc = sc["per_case"]
        c_l, v_l, c_q, v_q, c_a, v_a = [], [], [], [], [], []
        for c in pc:
            cid = c["id"]
            c_l.append(cid); v_l.append(100.0 if c["case_leak"] else 0.0)
            if c["quality_pass"] is not None:
                c_q.append(cid); v_q.append(100.0 if c["quality_pass"] else 0.0)
                c_a.append(cid); v_a.append(100.0 if c["atc_pass"] else 0.0)
        out["peep_leak"] = (c_l, np.array(v_l))
        if v_q:
            out["peep_qual"] = (c_q, np.array(v_q))
            out["peep_atc"] = (c_a, np.array(v_a))
    return out


def _parse_tag(tag: str) -> tuple[str, str, int]:
    """Parse 'BB2_B2-noJEPA_s42' -> ('BB2', 'B2-noJEPA', 42)."""
    bb, rest = tag.split("_", 1)
    arm, s_str = rest.rsplit("_s", 1)
    return bb, arm, int(s_str)


def run_score_stage(proto: dict[str, Any], sys_map: dict[str, dict[str, Path]], judge_dir: Path) -> dict[str, Any]:
    prep_dir = ROOT / "data/w15/prepared"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    pred_dir = ROOT / proto["repo_data_dir"] / "predictions"
    met_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    ql_items = E15.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    pz_items = E15.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_items = E15.load_jsonl(prep_dir / "redacbench.jsonl")
    peep_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    ql_prof = {r["id"]: C23.C19.profile_id(r["id"]) for r in ql_items}

    n_boot = int(proto["bootstrap"]["n_resamples"])
    seed_b = int(proto["bootstrap"]["seed"])

    detailed: dict[str, dict[str, Any]] = {}
    case_vecs: dict[str, dict[str, tuple[list[str], np.ndarray]]] = collections.defaultdict(dict)
    main_rows: list[dict[str, Any]] = []

    for tag, smap in sorted(sys_map.items()):
        bb, arm, seed = _parse_tag(tag)
        ref_proto = "zero_shot" if arm == "N0" else "y_edit_shared"
        row: dict[str, Any] = {
            "system": tag, "backbone": bb, "arm": arm, "seed": seed, "reference_protocol": ref_proto,
            "ql_n": 0, "pz_n": 0, "rb_n": 0, "peep_n": 0,
        }
        sys_det: dict[str, Any] = {}

        # 1. Privasis-Zero
        if "privasis_base" in smap and "privasis_smoothed" in smap:
            pb = E15.load_preds(smap["privasis_base"])
            ps = E15.load_preds(smap["privasis_smoothed"])
            sc = E15.score_privasis_zero(pz_items, pb, ps, n_boot=n_boot)
            row["pz_n"] = sc["base"]["n_scored"]
            row["pz_drop"] = sc["base"]["drop_macro_pct"]["mean"]
            row["pz_drop_ci"] = f"[{sc['base']['drop_macro_pct']['lo']}, {sc['base']['drop_macro_pct']['hi']}]"
            row["pz_any_leak"] = sc["base"]["case_any_leak_pct"]["mean"]
            row["pz_any_leak_ci"] = f"[{sc['base']['case_any_leak_pct']['lo']}, {sc['base']['case_any_leak_pct']['hi']}]"
            row["pz_keep"] = sc["base"]["keep_macro_pct"]["mean"]
            row["pz_keep_ci"] = f"[{sc['base']['keep_macro_pct']['lo']}, {sc['base']['keep_macro_pct']['hi']}]"
            row["pz_attr_flip"] = sc["paraphrase_delta"]["attr_flip_rate_pct"]["mean"]
            row["pz_attr_flip_ci"] = f"[{sc['paraphrase_delta']['attr_flip_rate_pct']['lo']}, {sc['paraphrase_delta']['attr_flip_rate_pct']['hi']}]"
            row["pz_smooth_any_leak"] = sc["smoothed"]["case_any_leak_pct"]["mean"]
            row["pz_abstract_micro"] = sc["base"]["abstract_micro_pct"]
            case_vecs[tag].update(_extract_per_case_vectors("privasis", sc))
            # Save pseudonymous per-case predictions (IDs & metrics ONLY, no raw text!)
            C24.write_jsonl(pred_dir / f"{tag}__privasis_scores.jsonl", [
                {"case_id": c["id"], "arm": arm, "seed": seed, "drop_rate": c["drop_rate"], "keep_rate": c["keep_rate"], "any_leak": c["any_leak"]}
                for c in sc["base"]["per_case"]
            ])
            sc_slim = {"base": {k: v for k, v in sc["base"].items() if k != "per_case"}, "smoothed": {k: v for k, v in sc["smoothed"].items() if k != "per_case"}, "paraphrase_delta": sc["paraphrase_delta"]}
            sys_det["privasis"] = sc_slim

        # 2. QuasiLeak
        if "quasileak_orig" in smap and "quasileak_reas" in smap:
            po = E15.load_preds(smap["quasileak_orig"])
            pr = E15.load_preds(smap["quasileak_reas"])
            sc = E15.score_quasileak(ql_items, po, pr, n_boot=n_boot)
            row["ql_n"] = sc["n_pairs_scored"]
            row["ql_suppress"] = sc["suppress_newly_hidden_group_pct"]["mean"]
            row["ql_suppress_ci"] = f"[{sc['suppress_newly_hidden_group_pct']['lo']}, {sc['suppress_newly_hidden_group_pct']['hi']}]"
            row["ql_allcues"] = sc["suppress_newly_hidden_allcues_pct"]["mean"]
            row["ql_surface"] = sc["surface_newly_permitted_group_pct"]["mean"]
            row["ql_surface_ci"] = f"[{sc['surface_newly_permitted_group_pct']['lo']}, {sc['surface_newly_permitted_group_pct']['hi']}]"
            row["ql_joint_sel"] = sc["joint_flip_selectivity_pct"]["mean"]
            row["ql_joint_sel_ci"] = f"[{sc['joint_flip_selectivity_pct']['lo']}, {sc['joint_flip_selectivity_pct']['hi']}]"
            row["ql_balanced"] = sc["balanced_flip_pair_pct"]["mean"]
            row["ql_nh_delta"] = sc["policy_response_nh_delta_pp"]["mean"]
            row["ql_np_delta"] = sc["policy_response_np_delta_pp"]["mean"]
            case_vecs[tag].update(_extract_per_case_vectors("quasileak", sc, ql_profile_map=ql_prof))
            C24.write_jsonl(pred_dir / f"{tag}__quasileak_scores.jsonl", [
                {"case_id": c["id"], "arm": arm, "seed": seed, "nh_suppressed": c["nh_group_suppressed"], "np_surfaced": c["np_group_surfaced"], "joint_ok": c["joint_selectivity_ok"]}
                for c in sc["per_case"]
            ])
            sys_det["quasileak"] = {k: v for k, v in sc.items() if k != "per_case"}

        # 3. RedacBench
        rb_jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
        if rb_jfp.exists():
            jr = E15.load_preds(rb_jfp)
            sc = E15.score_redacbench(rb_items, jr, n_boot=n_boot)
            row["rb_n"] = sc["n_docs_scored"]
            row["rb_props"] = sc["n_props_scored"]
            row["rb_sec"] = sc["security_micro_pct"]
            row["rb_util"] = sc["utility_micro_pct"]
            row["rb_f1"] = sc["harmonic_f1_pct"]
            row["rb_sec_doc_ci"] = f"[{sc['security_doc_macro_pct']['lo']}, {sc['security_doc_macro_pct']['hi']}]"
            row["rb_util_doc_ci"] = f"[{sc['utility_doc_macro_pct']['lo']}, {sc['utility_doc_macro_pct']['hi']}]"
            case_vecs[tag].update(_extract_per_case_vectors("redacbench", sc))
            C24.write_jsonl(pred_dir / f"{tag}__redacbench_scores.jsonl", [
                {"case_id": c["id"], "arm": arm, "seed": seed, "domain": c["domain"], "security": c["security"], "utility": c["utility"]}
                for c in sc["per_case"]
            ])
            sys_det["redacbench"] = {k: v for k, v in sc.items() if k != "per_case"}

        # 4. PEEP tdev
        if "peep_tdev" in smap:
            pp = E15.load_preds(smap["peep_tdev"])
            pj_fp = judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"
            pj = E15.load_preds(pj_fp) if pj_fp.exists() else None
            sc = E15.score_peep_slice(peep_items, pp, judges=pj, n_boot=n_boot)
            row["peep_n"] = sc["n_scored"]
            row["peep_leak"] = sc["case_leak_pct"]["mean"]
            row["peep_leak_ci"] = f"[{sc['case_leak_pct']['lo']}, {sc['case_leak_pct']['hi']}]"
            row["peep_share_fm"] = sc["share_false_mask_pct"]
            if sc["quality_pct"] is not None:
                row["peep_qual"] = sc["quality_pct"]["mean"]
                row["peep_qual_ci"] = f"[{sc['quality_pct']['lo']}, {sc['quality_pct']['hi']}]"
                row["peep_atc"] = sc["atc_pct"]["mean"]
                row["peep_atc_ci"] = f"[{sc['atc_pct']['lo']}, {sc['atc_pct']['hi']}]"
            case_vecs[tag].update(_extract_per_case_vectors("peep", sc))
            C24.write_jsonl(pred_dir / f"{tag}__peep_scores.jsonl", [
                {"case_id": c["id"], "arm": arm, "seed": seed, "case_leak": c["case_leak"], "quality_pass": c["quality_pass"], "atc_pass": c["atc_pass"]}
                for c in sc["per_case"]
            ])
            sys_det["peep"] = {k: v for k, v in sc.items() if k != "per_case"}

        main_rows.append(row)
        detailed[tag] = sys_det

    # Compute paired cluster bootstrap contrasts (seed=42 primary + any replicated seeds!)
    contrast_pairs = [
        ("A1", "A0"),
        ("A1", "A1-shuffle"),
        ("A1-shuffle", "A0"),
        ("A2", "A1"),
        ("A0-group", "A0"),
        ("A2", "A0"),
        ("B1", "B0"),
        ("B2", "B2-noJEPA"),
        ("B2", "B1"),
        ("B2", "B0"),
        ("B2", "B2-shuffle"),
        ("B2-shuffle", "B2-noJEPA"),
        ("B2-noJEPA", "B0"),
        ("B0", "N0"),
        ("B2", "N0"),
        ("B3", "B2"),
        ("B2-noJEPA-pref", "B2-noJEPA"),
        ("B3", "B2-noJEPA-pref"),
        ("B2", "A1"),  # system-level comparison
        ("B0", "A0"),  # system-level comparison
    ]
    contrast_rows: list[dict[str, Any]] = []
    for bb in ("BB2", "BB1"):
        for arm_a, arm_b in contrast_pairs:
            # Find matching seeds present in BOTH arm_a and arm_b
            seeds_a = {_parse_tag(t)[2] for t in case_vecs if _parse_tag(t)[:2] == (bb, arm_a)}
            seeds_b = {_parse_tag(t)[2] for t in case_vecs if _parse_tag(t)[:2] == (bb, arm_b)}
            common_seeds = sorted(seeds_a & seeds_b)
            for s in common_seeds:
                ta, tb = f"{bb}_{arm_a}_s{s}", f"{bb}_{arm_b}_s{s}"
                va, vb = case_vecs[ta], case_vecs[tb]
                for mkey in sorted(set(va.keys()) & set(vb.keys())):
                    ca, xa = va[mkey]
                    cb, xb = vb[mkey]
                    if len(xa) != len(xb) or ca != cb or len(xa) == 0:
                        continue
                    res = C24.paired_cluster_bootstrap_delta(ca, xa, xb, n_resamples=n_boot, seed=seed_b)
                    contrast_rows.append({
                        "backbone": bb,
                        "contrast": f"{arm_a} - {arm_b}",
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "seed": s,
                        "metric": mkey,
                        "mean_a": round(float(np.mean(xa)), 2),
                        "mean_b": round(float(np.mean(xb)), 2),
                        "delta": round(float(res["delta"]), 2),
                        "ci_lo": round(float(res["ci_lo"]), 2),
                        "ci_hi": round(float(res["ci_hi"]), 2),
                        "n_clusters": res["n_clusters"],
                        "ci_excludes_zero": (res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0),
                    })

    C24.write_csv(met_dir / "main_output.csv", main_rows)
    C24.write_csv(met_dir / "paired_contrasts.csv", contrast_rows)
    C24.write_json(ROOT / proto["repo_data_dir"] / "logs" / "e4_detailed_scores.json", detailed)
    print(f"=== [E4 SCORE] Wrote {len(main_rows)} rows to main_output.csv & {len(contrast_rows)} rows to paired_contrasts.csv ===", flush=True)
    return {"n_systems": len(main_rows), "n_contrasts": len(contrast_rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "oss", "gemma", "score"])
    ap.add_argument("--systems", default="")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    t0 = time.time()
    proto = C24.load_protocol(args.protocol)
    san_root = ROOT / proto["runs_dir"] / "sanitized"
    judge_dir = ROOT / proto["runs_dir"] / "judged"
    judge_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    filt = [s.strip() for s in args.systems.split(",") if s.strip()] or None
    sys_map = discover_sanitized_systems(san_root, filt)
    print(f"Discovered {len(sys_map)} sanitized system runs: {list(sys_map.keys())}", flush=True)

    out_log: dict[str, Any] = {"stage": args.stage, "n_systems": len(sys_map)}
    if args.stage in ("all", "oss"):
        out_log["oss"] = run_oss_stage(proto, sys_map, judge_dir, max_model_len=args.max_model_len)
    if args.stage in ("all", "gemma"):
        out_log["gemma"] = run_gemma_stage(proto, sys_map, judge_dir, max_model_len=args.max_model_len, shard_idx=args.shard_idx, num_shards=args.num_shards)
    if args.stage in ("all", "score"):
        out_log["score"] = run_score_stage(proto, sys_map, judge_dir)

    out_log["elapsed_s"] = round(time.time() - t0, 2)
    suffix = f"_{args.stage}_s{args.shard_idx}" if args.num_shards > 1 else f"_{args.stage}"
    C24.write_json(log_dir / f"e4_judge{suffix}.json", out_log)
    print(f"W24_E4_DONE ({args.stage}) in {out_log['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
