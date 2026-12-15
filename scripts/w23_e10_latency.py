"""Week 23 Step E10 — Batch-1 Inference Efficiency, Stage Breakdown & Rule-Count Scaling Benchmark.

Measures cold vs warm batch-1 latency (median & p95) with torch.cuda.synchronize(), fixed warmup,
exact stage breakdown (parser, candidate extraction, tokenize, single-pass LLM forward, pair/group head,
aggregation, rendering), actual LLM forward count (1), generated token count (0), peak GPU VRAM,
and runtime/token scaling vs rule count m in {2, 4, 8, 12, 16} against multi-pass teacher (m+1 forwards)!
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w22_common as C22  # noqa: E402
import w23_common as C23  # noqa: E402


def _pct(arr: list[float], q: float) -> float:
    if not arr:
        return 0.0
    a = sorted(arr)
    idx = min(len(a) - 1, max(0, int(round(q * (len(a) - 1)))))
    return round(float(a[idx]), 5)


@torch.no_grad()
def run_single_pass_doc(
    model, tok, student: C23.SinglePassPairStudent, group_head: C23.GroupInteractionHead,
    bench: str, text: str, instruction: str, layer_idx: int, max_seq_len: int, device: str,
) -> dict[str, Any]:
    """Execute one complete end-to-end single-pass AUTO_UNIT_SANITIZATION call with per-stage timing."""
    dev = torch.device(device)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    # 1. Policy parsing
    parsed = C23.parse_policy_for_benchmark(bench, instruction, is_bulleted=(bench != "privasis" or "\n" in instruction))
    scopes = [r["scope_text"] for r in parsed["rules"]] or ["sensitive information"]
    actions = [int(r["action"]) for r in parsed["rules"]] or [1]
    t1 = time.perf_counter()

    # 2. Deterministic candidate extraction (zero gold offsets!)
    cands = C23.extract_auto_candidates(bench, text)
    t2 = time.perf_counter()

    # 3. Single-pass layout L1 + tokenization
    lo = C23.build_layout_L1(scopes, text)
    enc = tok(lo["full"], return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_seq_len, return_tensors="pt")
    offs = enc.pop("offset_mapping")[0].numpy().tolist()
    seq_len = int(enc["input_ids"].shape[1])
    t3 = time.perf_counter()

    # 4. Frozen LLM single forward (0 generate calls!)
    out = model(**{k: v.to(dev) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[layer_idx][0].float()  # [T, D]
    torch.cuda.synchronize(dev)
    t4 = time.perf_counter()

    # 5. GPU pooling + pair head + group head + aggregation
    D = hs.shape[1]
    v_vecs = []
    for s0, s1 in lo["scope_spans"]:
        a, b = C18.char_range_to_token_bounds(offs, s0, s1)
        if 0 <= a < b <= seq_len:
            v_vecs.append(hs[a:b].mean(dim=0))
        else:
            v_vecs.append(torch.zeros(D, device=dev))
    V_t = torch.stack(v_vecs, dim=0)  # [M, D]

    u_vecs = []
    for c in cands:
        tlist = [t for t in C18.char_spans_to_token_indices(offs, lo["doc_c0"], lo["doc_c1"], c["char_spans"]) if 0 <= t < seq_len]
        u_vecs.append(hs[tlist].mean(dim=0) if tlist else torch.zeros(D, device=dev))
    if u_vecs:
        H_t = torch.stack(u_vecs, dim=0)  # [U, D]
        U, M = H_t.shape[0], V_t.shape[0]
        V_rep = V_t.unsqueeze(0).expand(U, M, D)
        a_t = torch.tensor(actions, dtype=torch.float32, device=dev).unsqueeze(0).expand(U, M)
        rm_t = torch.ones((U, M), dtype=torch.bool, device=dev)
        st_out = student(H_t, V_rep, a_t, rm_t, protect_only=(bench == "redacbench"))
        t5 = time.perf_counter()
        u_ord = torch.linspace(0.0, 1.0, U, device=dev)
        r_ref, _ = group_head(st_out["z"], st_out["r_logits"], u_ord)
        d_log = student.aggregate_decision(r_ref, a_t, rm_t, protect_only=(bench == "redacbench"))
        probs = torch.sigmoid(d_log).cpu().numpy()
        torch.cuda.synchronize(dev)
        t6 = time.perf_counter()
    else:
        probs = np.zeros((0,), dtype=np.float32)
        t5 = t6 = time.perf_counter()

    # 6. Deterministic span rendering
    _ = C23.sanitize_from_unit_probs(text, cands, probs, 0.5, instruction)
    t7 = time.perf_counter()

    return {
        "total_s": t7 - t0,
        "parse_ms": (t1 - t0) * 1000.0,
        "cand_ms": (t2 - t1) * 1000.0,
        "tok_ms": (t3 - t2) * 1000.0,
        "llm_fwd_ms": (t4 - t3) * 1000.0,
        "pair_head_ms": (t5 - t4) * 1000.0,
        "group_agg_ms": (t6 - t5) * 1000.0,
        "render_ms": (t7 - t6) * 1000.0,
        "seq_len": seq_len,
        "n_rules": len(scopes),
        "n_cands": len(cands),
        "n_llm_forwards": 1,
        "n_generated_tokens": 0,
    }


@torch.no_grad()
def run_rule_scaling_benchmark(model, tok, student: C23.SinglePassPairStudent, sample_docs: list[str], rule_counts: list[int], layer_idx: int, max_seq_len: int, device: str) -> list[dict[str, Any]]:
    """Compare single-pass student (1 forward) vs multi-pass teacher (C1_ref + m C2 forwards = m+1 forwards)
    across m in {2, 4, 8, 12, 16} rules on identical documents!
    """
    dev = torch.device(device)
    pool_scopes = [
        "age", "education", "gender", "health", "income", "nationality", "occupation", "relationship",
        "home street address", "personal phone number", "bank account identifier", "medical diagnosis",
        "employer name", "passport number", "travel itinerary", "biometric identifier",
    ]
    rows = []
    for m in rule_counts:
        scs = pool_scopes[:m]
        sp_times, sp_toks, mp_times, mp_toks = [], [], [], []
        for doc in sample_docs:
            # Single-pass student (1 forward)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            lo = C23.build_layout_L1(scs, doc)
            enc = tok(lo["full"], add_special_tokens=True, truncation=True, max_length=max_seq_len, return_tensors="pt")
            s_len = int(enc["input_ids"].shape[1])
            out = model(**{k: v.to(dev) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[layer_idx][0].float()
            # Pair head on 16 synthetic unit vectors x m rules
            H_u = hs[:16]
            V_m = hs[:m].unsqueeze(0).expand(16, m, hs.shape[1])
            _ = student.encode_pairs(H_u, V_m)
            torch.cuda.synchronize(dev)
            sp_times.append(time.perf_counter() - t0)
            sp_toks.append(s_len)

            # Multi-pass teacher (1 C1 neutral ref + m C2 per-scope forwards = m + 1 forwards)
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            mtok = 0
            for sc in ["neutral formatting note"] + scs:
                full, _, _, _, _ = C22.build_c2_prefix_prompt(sc, doc)
                e2 = tok(full, add_special_tokens=True, truncation=True, max_length=max_seq_len, return_tensors="pt")
                mtok += int(e2["input_ids"].shape[1])
                _ = model(**{k: v.to(dev) for k, v in e2.items()}, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize(dev)
            mp_times.append(time.perf_counter() - t1)
            mp_toks.append(mtok)

        rows.append({
            "n_rules": m,
            "n_docs": len(sample_docs),
            "student_forwards": 1,
            "teacher_forwards": m + 1,
            "student_median_ms": round(_pct(sp_times, 0.5) * 1000.0, 2),
            "student_p95_ms": round(_pct(sp_times, 0.95) * 1000.0, 2),
            "student_mean_tokens": round(float(np.mean(sp_toks)), 1),
            "teacher_median_ms": round(_pct(mp_times, 0.5) * 1000.0, 2),
            "teacher_p95_ms": round(_pct(mp_times, 0.95) * 1000.0, 2),
            "teacher_mean_tokens": round(float(np.mean(mp_toks)), 1),
            "speedup_ratio": round(_pct(mp_times, 0.5) / max(1e-6, _pct(sp_times, 0.5)), 2),
            "token_work_ratio": round(float(np.mean(mp_toks)) / max(1.0, float(np.mean(sp_toks))), 2),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w23_protocol.yaml")
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--local-model-dir", default=None)
    args = ap.parse_args()

    proto = yaml.safe_load((ROOT / args.protocol).read_text(encoding="utf-8"))
    bcfg = proto["backbones"][args.backbone]
    layer_idx = int(bcfg["primary_layer"])
    max_seq_len = int(bcfg["max_seq_len"])

    src_id = args.local_model_dir if args.local_model_dir else bcfg["repo_id"]
    src_kw = {"local_files_only": True} if args.local_model_dir else {"revision": bcfg["revision"]}
    tok = AutoTokenizer.from_pretrained(src_id, use_fast=True, **src_kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(src_id, dtype=torch.bfloat16, device_map=args.device, **src_kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    D = int(model.config.hidden_size)
    student = C23.SinglePassPairStudent(D, latent_dim=int(proto["student_architecture"]["latent_dim"]), hidden_dim=int(proto["student_architecture"]["hidden_dim"])).to(args.device).eval()
    group_head = C23.GroupInteractionHead(latent_dim=int(proto["student_architecture"]["latent_dim"]), mode="deepsets").to(args.device).eval()

    prep_dir = ROOT / "data/w15/prepared"
    n_per = int(proto["e10_efficiency"]["n_docs_per_bench"])
    samples = {
        "quasileak": [(r["text"], r["instruction_reassigned"]) for r in C23.load_jsonl(prep_dir / "quasileak_shift.jsonl")[:n_per]],
        "privasis": [(r["text"], r["base_instruction"]) for r in C23.load_jsonl(prep_dir / "privasis_zero.jsonl")[:n_per]],
        "redacbench": [(r["text"], r["instruction"]) for r in C23.load_jsonl(prep_dir / "redacbench.jsonl")[:n_per]],
        "peep": [(r["text"], r["instruction"]) for r in C23.load_jsonl(prep_dir / "peep_tdev.jsonl")[:n_per]],
    }

    torch.cuda.reset_peak_memory_stats()
    # Cold call (first call before warmup!)
    cold_rec = run_single_pass_doc(model, tok, student, group_head, "quasileak", samples["quasileak"][0][0], samples["quasileak"][0][1], layer_idx, max_seq_len, args.device)

    # Fixed warmup
    for wi in range(int(proto["e10_efficiency"]["n_warmup"])):
        run_single_pass_doc(model, tok, student, group_head, "quasileak", samples["quasileak"][wi % len(samples["quasileak"])][0], samples["quasileak"][wi % len(samples["quasileak"])][1], layer_idx, max_seq_len, args.device)

    # Timed warm batch-1 runs across all 4 benchmarks
    by_bench_recs = {}
    all_recs = []
    for bname, items in samples.items():
        recs = [run_single_pass_doc(model, tok, student, group_head, bname, txt, ins, layer_idx, max_seq_len, args.device) for txt, ins in items]
        by_bench_recs[bname] = recs
        all_recs.extend(recs)

    def _summarize(recs):
        return {
            "n_docs": len(recs),
            "median_total_ms": round(_pct([r["total_s"] for r in recs], 0.5) * 1000.0, 2),
            "p95_total_ms": round(_pct([r["total_s"] for r in recs], 0.95) * 1000.0, 2),
            "mean_total_ms": round(float(np.mean([r["total_s"] for r in recs])) * 1000.0, 2),
            "median_parse_ms": round(_pct([r["parse_ms"] for r in recs], 0.5), 3),
            "median_cand_ms": round(_pct([r["cand_ms"] for r in recs], 0.5), 3),
            "median_tok_ms": round(_pct([r["tok_ms"] for r in recs], 0.5), 3),
            "median_llm_fwd_ms": round(_pct([r["llm_fwd_ms"] for r in recs], 0.5), 2),
            "median_pair_head_ms": round(_pct([r["pair_head_ms"] for r in recs], 0.5), 3),
            "median_group_agg_ms": round(_pct([r["group_agg_ms"] for r in recs], 0.5), 3),
            "median_render_ms": round(_pct([r["render_ms"] for r in recs], 0.5), 3),
            "mean_seq_len": round(float(np.mean([r["seq_len"] for r in recs])), 1),
            "mean_n_rules": round(float(np.mean([r["n_rules"] for r in recs])), 2),
            "mean_n_cands": round(float(np.mean([r["n_cands"] for r in recs])), 2),
            "total_llm_forwards": sum(r["n_llm_forwards"] for r in recs),
            "total_generated_tokens": sum(r["n_generated_tokens"] for r in recs),
        }

    # Rule-count scaling vs multi-pass teacher (10 representative QuasiLeak docs)
    scale_docs = [x[0] for x in samples["quasileak"][:10]]
    scaling_rows = run_rule_scaling_benchmark(
        model, tok, student, scale_docs, [int(m) for m in proto["e10_efficiency"]["rule_count_sweep"]], layer_idx, max_seq_len, args.device,
    )

    out_obj = {
        "backbone": args.backbone, "repo_id": bcfg["repo_id"], "revision": bcfg["revision"],
        "dtype": bcfg["dtype"], "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
        "cold_first_call_ms": round(cold_rec["total_s"] * 1000.0, 2),
        "warm_summary_all": _summarize(all_recs),
        "warm_summary_by_bench": {b: _summarize(rs) for b, rs in by_bench_recs.items()},
        "rule_count_scaling": scaling_rows,
    }
    res_dir = ROOT / proto["runs_dir"] / "results" / args.backbone
    res_dir.mkdir(parents=True, exist_ok=True)
    C23.write_json(res_dir / "e10_latency.json", out_obj)
    print(f"W23_E10_LATENCY_DONE_{args.backbone}: warm_median={out_obj['warm_summary_all']['median_total_ms']}ms, p95={out_obj['warm_summary_all']['p95_total_ms']}ms, peak={out_obj['peak_gpu_mem_gb']}GB", flush=True)


if __name__ == "__main__":
    main()
