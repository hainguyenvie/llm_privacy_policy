"""Week 24 Native Zero-Shot Instruction Baseline (N0) on Frozen BB2/BB1 via vLLM (1 GPU).

Uses IDENTICAL system/user prompt template, deterministic greedy decoding (temp=0.0),
and source-length-derived max_new_tokens budget as the Internal JEPA arms (B0/B1/B2).
Records truncation, refusal, preamble, empty output rates, and inference throughput/tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_run  # noqa: E402
import w24_common as C24  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2", choices=["BB1", "BB2"])
    ap.add_argument("--slices", default="quasileak_orig,quasileak_reas,privasis_base,privasis_smoothed,redacbench,peep_tdev")
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    t0 = time.time()
    proto = C24.load_protocol(args.protocol)
    bb = proto["backbones"][args.backbone]
    prep_dir = ROOT / "data/w15/prepared"
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / args.backbone
    san_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [N0 Zero-Shot {args.backbone}] Loading {bb['local_dir']} via vLLM (tp=1) ===", flush=True)
    llm = LLM(
        model=bb["local_dir"],
        tensor_parallel_size=1,
        max_model_len=int(bb["max_seq_len"]),
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="bfloat16",
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    sys_p = proto["prompts"]["internal_system_prompt"]
    usr_t = proto["prompts"]["internal_user_template"]

    slice_to_bench = {
        "quasileak_orig": "quasileak",
        "quasileak_reas": "quasileak",
        "privasis_base": "privasis",
        "privasis_smoothed": "privasis",
        "redacbench": "redacbench",
        "peep_tdev": "peep",
    }

    stats: dict[str, Any] = {"backbone": args.backbone, "arm": "N0", "slices": {}}
    slices = [s.strip() for s in args.slices.split(",") if s.strip()]

    for sl in slices:
        out_fp = san_dir / f"N0_s42__{sl}.jsonl"
        bench = slice_to_bench[sl]
        bcfg = proto["datasets"][bench]
        tasks = w15_run.load_slice_tasks(prep_dir, sl)
        if out_fp.exists() and len(C24.load_jsonl(out_fp)) >= len(tasks):
            print(f"  [N0 {sl}] Already complete ({len(tasks)} rows) -> skip", flush=True)
            continue

        t_sl = time.time()
        prompts = []
        sp_list = []
        cap = int(bcfg["max_new_tokens_cap"])
        mult = float(bcfg["source_len_multiplier"])
        marg = int(bcfg["source_len_margin"])
        max_pre = int(bb["max_seq_len"]) - cap - 32

        for t in tasks:
            p_ids, _ = C24.build_internal_prefix_ids(tok, sys_p, usr_t, t["instruction"], t["text"], max_prefix_len=max(1024, max_pre))
            prompts.append({"prompt_token_ids": p_ids})
            src_toks = len(tok.encode(t["text"], add_special_tokens=False))
            budget = max(64, min(cap, int(mult * src_toks + marg)))
            sp_list.append(SamplingParams(temperature=0.0, max_tokens=budget))

        outs = llm.generate(prompts, sp_list)
        rows = []
        n_empty = n_refusal = n_preamble = n_trunc = tot_gen = tot_pre = 0
        for t, p_obj, o in zip(tasks, prompts, outs):
            raw = o.outputs[0].text
            fin = o.outputs[0].finish_reason
            ntok = len(o.outputs[0].token_ids)
            clean, fl = C24.clean_generated_sanitized_text(raw)
            trunc = (fin == "length")
            n_empty += int(fl["is_empty"])
            n_refusal += int(fl["is_refusal"])
            n_preamble += int(fl["has_preamble"])
            n_trunc += int(trunc)
            tot_gen += ntok
            tot_pre += len(p_obj["prompt_token_ids"])
            rows.append({
                "id": t["id"],
                "system": f"{args.backbone}_N0_s42",
                "arm": "N0",
                "seed": 42,
                "slice": sl,
                "sanitized_text": clean,
                "n_prefix_tokens": len(p_obj["prompt_token_ids"]),
                "n_gen_tokens": ntok,
                "truncated": trunc,
                "is_empty": fl["is_empty"],
                "is_refusal": fl["is_refusal"],
                "has_preamble": fl["has_preamble"],
            })
        C24.write_jsonl(out_fp, rows)
        el = round(time.time() - t_sl, 2)
        stats["slices"][sl] = {
            "n": len(rows), "elapsed_s": el,
            "mean_prefill_toks": round(tot_pre / max(1, len(rows)), 1),
            "mean_gen_toks": round(tot_gen / max(1, len(rows)), 1),
            "n_empty": n_empty, "n_refusal": n_refusal, "n_preamble": n_preamble, "n_trunc": n_trunc,
        }
        print(f"  [N0 {sl}] {len(rows)} docs in {el}s | empty={n_empty} refusal={n_refusal} trunc={n_trunc} avg_gen={tot_gen/max(1,len(rows)):.0f}", flush=True)

    stats["total_elapsed_s"] = round(time.time() - t0, 2)
    C24.write_json(log_dir / f"n0_{args.backbone}_stats.json", stats)
    print(f"W24_N0_DONE ({args.backbone}) in {stats['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
