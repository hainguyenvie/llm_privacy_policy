"""Week 14 full-gateway local cost (plan §2.3 secondary): per-case wall-clock at batch size 1 on one GPU (HF, bf16, no
vLLM batching) for the local steps of each pipeline, on the first N peep_tdev cases (exploratory set):
  SLM3 candidate extraction (q3 generation, shared by every HYB/HYBP gate), SFT gate (one forward pass over the PP
  prompt with the HYBP list), A-RWR rewrite (greedy generation of the whole sanitised request).
Presidio / GLiNER are reported from their own logs (CPU / GPU batch runs). Output: runs/w14/latency.json
Usage (server, envs/vllm, one GPU): python scripts/w14_latency.py [--n 30]
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402
import w13_run as R13  # noqa: E402
import w13_sft as S  # noqa: E402
import w14_lib as K  # noqa: E402
import w14_mech as MC  # noqa: E402

WS = os.environ.get("WS", ROOT)


def gen_time(tok, model, msgs_text, max_new):
    ids = tok(msgs_text, return_tensors="pt", add_special_tokens=False).to(M.DEV)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    torch.cuda.synchronize()
    return time.time() - t0, out.shape[1] - ids["input_ids"].shape[1], ids["input_ids"].shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    items = R13.load_items("peep:tdev")[:a.n]
    rep = {"n": len(items), "device": torch.cuda.get_device_name(0)}
    # SLM3 + SFT gate (same base model; LoRA zeroed for SLM3)
    tok, model, loras, gate = MC.load_sft()
    MC.set_lora(loras, lambda l, k: False)
    t_slm, n_slm = [], []
    for c in items:
        txt = M.chat(tok, "Message:\n" + c["raw_prompt"], W.SLM_SYSTEM)
        dt, n_out, _ = gen_time(tok, model, txt, 1024)
        t_slm.append(dt)
        n_slm.append(n_out)
    MC.set_lora(loras, lambda l, k: True)
    jobs, byid = S.build("peep:tdev", "HYBP")
    data = S.encode(tok, [j for j in jobs if j["case_id"] in {c["case_id"] for c in items}], byid)
    t_sft = []
    for x in data:
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            gate([x], tok.pad_token_id)
        torch.cuda.synchronize()
        t_sft.append(time.time() - t0)
    del model, gate
    torch.cuda.empty_cache()
    # A-RWR
    from transformers import AutoModelForCausalLM, AutoTokenizer
    od = os.path.join(WS, "models", "w14_rwr")
    tk = AutoTokenizer.from_pretrained(od)
    rw = AutoModelForCausalLM.from_pretrained(od, dtype=torch.bfloat16).to(M.DEV).eval()
    t_rw, n_rw, n_in = [], [], []
    for c in items:
        txt = M.chat(tk, K.rwr_user(c["policy"].get("profile"), c["raw_prompt"]), K.RWR_SYSTEM)
        dt, n_out, n_i = gen_time(tk, rw, txt, min(6000, 2 * (len(c["raw_prompt"]) // 3 + 64)))
        t_rw.append(dt)
        n_rw.append(n_out)
        n_in.append(n_i)
    med = lambda v: round(statistics.median(v), 3)  # noqa: E731
    rep["slm3_generation_s"] = {"median": med(t_slm), "mean": round(sum(t_slm) / len(t_slm), 3),
                                "median_out_tokens": med(n_slm)}
    rep["sft_gate_forward_s"] = {"median": med(t_sft), "mean": round(sum(t_sft) / len(t_sft), 3), "n": len(t_sft)}
    rep["rwr_generation_s"] = {"median": med(t_rw), "mean": round(sum(t_rw) / len(t_rw), 3),
                               "median_out_tokens": med(n_rw), "median_in_tokens": med(n_in)}
    json.dump(rep, open(os.path.join(WS, "runs", "w14", "latency.json"), "w"), indent=1)
    print("LATENCY", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
