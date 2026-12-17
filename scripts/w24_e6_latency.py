"""Week 24 Step E6 — True Batch-1 Live End-to-End Latency, Forward/Token Count & Peak VRAM Benchmark.

Measures real live end-to-end inference (raw (x, p) -> final sanitized_text) on 1x NVIDIA L40 48 GB (bf16):
  - External JEPA (A1): frozen LLM L16 single forward + 2-block global predictor + parallel edit head + renderer
  - Internal Zero-Shot (N0): native LLM prefill + KV-cached greedy autoregressive decode
  - Internal JEPA (B0, B1, B2): LoRA + K=16 query slots prefill (+ L16 prefill intervention for B2; B1 drops predictor)
                                + KV-cached greedy autoregressive decode

Reports warm median, warm p95, cold latency separately, prefill vs decode split, total forwards,
generated tokens, source/policy/output lengths, peak GPU memory, hardware and precision.
Writes reports/week24_data/metrics/efficiency.csv and reports/week24_data/logs/e6_latency.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_run  # noqa: E402
import w24_cache_targets_and_context as C_CACHE  # noqa: E402
import w24_common as C24  # noqa: E402


def _pct(vals: list[float], q: float) -> float:
    arr = sorted(vals)
    if not arr:
        return 0.0
    idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
    return round(float(arr[idx]), 4)


def load_latency_cases(prep_dir: Path, n_per_bench: int = 20) -> list[dict[str, Any]]:
    cases = []
    for bench, sl in [
        ("quasileak", "quasileak_reas"),
        ("privasis", "privasis_base"),
        ("redacbench", "redacbench"),
        ("peep", "peep_tdev"),
    ]:
        tasks = w15_run.load_slice_tasks(prep_dir, sl, limit=n_per_bench)
        for t in tasks:
            cases.append({"bench": bench, "slice": sl, **t})
    return cases


def bench_external_live(proto: dict[str, Any], bb_name: str, cases: list[dict[str, Any]], device: str, n_warmup: int = 3) -> dict[str, Any]:
    bb = proto["backbones"][bb_name]
    layer_idx = int(bb["primary_layer"])
    max_seq = int(bb["max_seq_len"])
    max_pol = int(proto["external_jepa"]["max_pol_tokens"])
    ph = proto["prompts"]["placeholder"]

    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device).eval()

    # Load saved A1 checkpoint (or fresh matched architecture if ckpt absent)
    ckpt_fp = ROOT / proto["runs_dir"] / "checkpoints" / bb_name / "external" / "quasileak" / "A1_s42_f-1.pt"
    ext_m = C24.ExternalJEPASanitizer(d_in=int(bb["hidden_dim"]), width=256, latent_dim=256, n_blocks=2, n_heads=4).to(device).eval()
    thr = 0.5
    pos_w = 1.0
    if ckpt_fp.exists():
        sd = torch.load(ckpt_fp, map_location=device, weights_only=False)
        ext_m.load_state_dict(sd["state_dict"])
        thr = float(sd.get("threshold", 0.5))
        pos_w = float(sd.get("pos_weight", 1.0))
    logit_off = float(np.log(max(1.0, pos_w)))

    torch.cuda.reset_peak_memory_stats(device)
    recs = []
    cold_s = None

    with torch.no_grad():
        for i, c in enumerate(cases):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            tk = C24.tokenize_external_pair(tok, c["instruction"], c["text"], max_seq_len=max_seq, max_pol_tokens=max_pol)
            all_probs, all_offs = [], []
            t_llm = 0.0
            t_pred = 0.0
            n_pre_toks = 0
            for ch in tk["chunks"]:
                ids_t = torch.tensor([ch["input_ids"]], dtype=torch.long, device=device)
                am_t = torch.ones_like(ids_t)
                n_pre_toks += len(ch["input_ids"])
                t_a = time.perf_counter()
                hs = C_CACHE.forward_layer_hs(base, ids_t, am_t, layer_idx)[0]  # [T, D]
                torch.cuda.synchronize(device)
                t_b = time.perf_counter()
                t_llm += (t_b - t_a)

                h_pol = hs[ch["pol_tok_idx"]].unsqueeze(0) if ch["pol_tok_idx"] else hs[:1].unsqueeze(0)
                h_doc = hs[ch["doc_tok_idx"]].unsqueeze(0)
                out = ext_m(h_doc, h_pol)
                probs = torch.sigmoid(out["mask_logits"][0] - logit_off).cpu().numpy()
                torch.cuda.synchronize(device)
                t_c = time.perf_counter()
                t_pred += (t_c - t_b)
                all_probs.append(probs)
                all_offs.extend(ch["doc_offsets"])

            ren = C24.render_external_from_token_probs(c["text"], all_offs, np.concatenate(all_probs), threshold=thr, placeholder=ph)
            torch.cuda.synchronize(device)
            tot_s = time.perf_counter() - t0
            if i == 0:
                cold_s = round(tot_s, 4)
            if i >= n_warmup:
                recs.append({
                    "bench": c["bench"], "total_s": tot_s, "prefill_s": t_llm, "decode_or_head_s": t_pred,
                    "n_forwards": len(tk["chunks"]), "n_prefill_toks": n_pre_toks, "n_gen_toks": 0,
                    "src_chars": len(c["text"]), "pol_chars": len(c["instruction"]), "out_chars": len(ren["sanitized_text"]),
                })

    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    del base, ext_m
    gc.collect()
    torch.cuda.empty_cache()
    return {"arm": "A1_external", "cold_s": cold_s, "peak_vram_gb": peak_gb, "records": recs}


def bench_internal_live(proto: dict[str, Any], bb_name: str, arm: str, cases: list[dict[str, Any]], device: str, n_warmup: int = 3) -> dict[str, Any]:
    bb = proto["backbones"][bb_name]
    cfg = proto["internal_jepa"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_ids = {int(tok.eos_token_id)}
    for tname in ("<|eot_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            eos_ids.add(int(tid))

    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device).eval()
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb_name / "internal" / "quasileak"

    wrapper = None
    if arm != "N0":
        lora_dir = ckpt_dir / f"{arm}_s42_f-1_lora"
        heads_fp = ckpt_dir / f"{arm}_s42_f-1_heads.pt"
        if lora_dir.exists() and heads_fp.exists():
            llm = PeftModel.from_pretrained(base, str(lora_dir)).to(device).eval()
            hd = torch.load(heads_fp, map_location=device, weights_only=False)
            use_pred = arm in ("B1", "B2-noJEPA", "B2")
            use_interv = arm in ("B2-noJEPA", "B2")
            wrapper = C24.InternalJEPAWrapper(
                llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
                k_slots=int(cfg["num_query_slots"]), latent_dim=256,
                use_predictor=use_pred, use_intervention=use_interv,
            ).to(device).eval()
            with torch.no_grad():
                wrapper.query_embeds.copy_(hd["query_embeds"].to(device))
                if wrapper.predictor is not None and hd.get("predictor") is not None:
                    wrapper.predictor.load_state_dict(hd["predictor"])
                if wrapper.w_up is not None and hd.get("w_up") is not None:
                    wrapper.w_up.load_state_dict(hd["w_up"])
                if wrapper.gate is not None and hd.get("gate") is not None:
                    wrapper.gate.copy_(hd["gate"].to(device))
        else:
            # Fallback to fresh LoRA + heads if checkpoint not saved
            from peft import LoraConfig, get_peft_model
            llm = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj","k_proj","v_proj","o_proj"], task_type="CAUSAL_LM")).to(device).eval()
            wrapper = C24.InternalJEPAWrapper(
                llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
                k_slots=int(cfg["num_query_slots"]), latent_dim=256,
                use_predictor=(arm in ("B1", "B2-noJEPA", "B2")), use_intervention=(arm in ("B2-noJEPA", "B2")),
            ).to(device).eval()

    sys_p = proto["prompts"]["internal_system_prompt"]
    usr_t = proto["prompts"]["internal_user_template"]
    torch.cuda.reset_peak_memory_stats(device)
    recs = []
    cold_s = None

    with torch.no_grad():
        for i, c in enumerate(cases):
            bcfg = proto["datasets"][c["bench"]]
            cap = int(bcfg["max_new_tokens_cap"])
            src_toks = len(tok.encode(c["text"], add_special_tokens=False))
            budget = max(64, min(cap, int(float(bcfg["source_len_multiplier"]) * src_toks + int(bcfg["source_len_margin"]))))
            max_pre = int(bb["max_seq_len"]) - cap - 48
            p_ids, _ = C24.build_internal_prefix_ids(tok, sys_p, usr_t, c["instruction"], c["text"], max_prefix_len=max(1024, max_pre))

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            if arm == "N0":
                ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
                am_t = torch.ones_like(ids_t)
                pos_t = torch.arange(len(p_ids), dtype=torch.long, device=device).unsqueeze(0)
                out = base(input_ids=ids_t, attention_mask=am_t, position_ids=pos_t, use_cache=True)
                torch.cuda.synchronize(device)
                t_pre = time.perf_counter() - t0
                pkv = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
                gen_ids = []
                cur_pos = len(p_ids)
                for _ in range(budget):
                    tid = int(nxt.item())
                    if tid in eos_ids:
                        break
                    gen_ids.append(tid)
                    if len(gen_ids) >= budget:
                        break
                    am_t = torch.cat([am_t, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
                    out = base(input_ids=nxt.unsqueeze(1), attention_mask=am_t, position_ids=torch.tensor([[cur_pos]], device=device), past_key_values=pkv, use_cache=True)
                    cur_pos += 1
                    pkv = out.past_key_values
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
                n_pre_toks = len(p_ids)
            else:
                emb_l = wrapper.get_input_embeddings()
                K = wrapper.k_slots
                p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
                pre_e = torch.cat([emb_l(p_t), wrapper.query_embeds.to(emb_l.weight.dtype)], dim=0).unsqueeze(0)
                am_t = torch.ones((1, pre_e.shape[1]), dtype=torch.long, device=device)
                pos_t = torch.arange(pre_e.shape[1], dtype=torch.long, device=device).unsqueeze(0)
                wrapper._hook_mode = "prefill"
                wrapper._prefix_bounds = [(0, len(p_ids))]
                out = wrapper.llm(inputs_embeds=pre_e, attention_mask=am_t, position_ids=pos_t, use_cache=True)
                wrapper._hook_mode = "decode"
                wrapper._prefix_bounds = []
                torch.cuda.synchronize(device)
                t_pre = time.perf_counter() - t0
                pkv = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
                gen_ids = []
                cur_pos = pre_e.shape[1]
                for _ in range(budget):
                    tid = int(nxt.item())
                    if tid in eos_ids:
                        break
                    gen_ids.append(tid)
                    if len(gen_ids) >= budget:
                        break
                    am_t = torch.cat([am_t, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
                    out = wrapper.llm(input_ids=nxt.unsqueeze(1), attention_mask=am_t, position_ids=torch.tensor([[cur_pos]], device=device), past_key_values=pkv, use_cache=True)
                    cur_pos += 1
                    pkv = out.past_key_values
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
                wrapper._hook_mode = "off"
                n_pre_toks = len(p_ids) + K

            san, _ = C24.clean_generated_sanitized_text(tok.decode(gen_ids, skip_special_tokens=True))
            torch.cuda.synchronize(device)
            tot_s = time.perf_counter() - t0
            t_dec = max(0.0, tot_s - t_pre)
            if i == 0:
                cold_s = round(tot_s, 4)
            if i >= n_warmup:
                recs.append({
                    "bench": c["bench"], "total_s": tot_s, "prefill_s": t_pre, "decode_or_head_s": t_dec,
                    "n_forwards": 1 + len(gen_ids), "n_prefill_toks": n_pre_toks, "n_gen_toks": len(gen_ids),
                    "src_chars": len(c["text"]), "pol_chars": len(c["instruction"]), "out_chars": len(san),
                })

    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    del base
    if wrapper is not None:
        del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return {"arm": arm, "cold_s": cold_s, "peak_vram_gb": peak_gb, "records": recs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2", choices=["BB1", "BB2"])
    ap.add_argument("--n-per-bench", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = C24.load_protocol(args.protocol)
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    eff_fp = met_dir / f"efficiency_{args.backbone}.csv"
    if eff_fp.exists() and not args.force:
        txt = eff_fp.read_text(encoding="utf-8")
        if all(a in txt for a in ("A1_external", ",N0,", ",B0,", ",B1,", ",B2,")):
            print(f"W24_E6_LATENCY_ALREADY_COMPLETE ({args.backbone}) -> {eff_fp}, skipping!", flush=True)
            return
    prep_dir = ROOT / "data/w15/prepared"
    n_warmup = int(proto["efficiency"]["n_warmup"])
    cases = load_latency_cases(prep_dir, n_per_bench=args.n_per_bench)
    gpu_name = torch.cuda.get_device_name(args.device)

    results = []
    print(f"=== [E6 Latency {args.backbone}] Benchmarking External A1 on {len(cases)} docs ({gpu_name}) ===", flush=True)
    results.append(bench_external_live(proto, args.backbone, cases, args.device, n_warmup=n_warmup))
    for arm in ("N0", "B0", "B1", "B2"):
        print(f"=== [E6 Latency {args.backbone}] Benchmarking Internal {arm} on {len(cases)} docs ===", flush=True)
        results.append(bench_internal_live(proto, args.backbone, arm, cases, args.device, n_warmup=n_warmup))

    csv_rows = []
    for res in results:
        recs = res["records"]
        for bname in ("ALL", "quasileak", "privasis", "redacbench", "peep"):
            sub = recs if bname == "ALL" else [r for r in recs if r["bench"] == bname]
            if not sub:
                continue
            csv_rows.append({
                "backbone": args.backbone, "arm": res["arm"], "benchmark": bname, "n_warm_docs": len(sub),
                "cold_s": res["cold_s"] if bname == "ALL" else None,
                "warm_median_s": _pct([r["total_s"] for r in sub], 0.5),
                "warm_p95_s": _pct([r["total_s"] for r in sub], 0.95),
                "mean_prefill_s": round(float(np.mean([r["prefill_s"] for r in sub])), 4),
                "mean_decode_or_head_s": round(float(np.mean([r["decode_or_head_s"] for r in sub])), 4),
                "mean_forwards": round(float(np.mean([r["n_forwards"] for r in sub])), 2),
                "mean_prefill_tokens": round(float(np.mean([r["n_prefill_toks"] for r in sub])), 1),
                "mean_gen_tokens": round(float(np.mean([r["n_gen_toks"] for r in sub])), 1),
                "peak_vram_gb": res["peak_vram_gb"],
                "hardware": gpu_name,
                "precision": "bfloat16",
            })

    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    C24.write_csv(met_dir / f"efficiency_{args.backbone}.csv", csv_rows)
    C24.write_json(log_dir / f"e6_latency_{args.backbone}.json", {"hardware": gpu_name, "rows": csv_rows})
    print(f"W24_E6_LATENCY_DONE ({args.backbone})!", flush=True)


if __name__ == "__main__":
    main()
