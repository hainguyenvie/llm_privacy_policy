"""Week 28 Stage 3 — Qwen4-35B-A3B-FP8 (56.8B total / 3.8B active, 40L Hybrid MoE) Evaluation & 2-GPU FP8+LoRA Pipeline.

Runs inside `/workspace/qwen4_venv/bin/python3` (`torch 2.14+cu130`, `transformers 5.27.1`, `vllm 0.36.0rc1`, `peft 0.22.0`).
Executes cleanly in strict scientific priority order with wall-clock budget guard:
  1. `B0` (Zero-shot) & `B1` (Few-shot) via `vLLM TP=2` (`limit_mm_per_prompt={"image":0,"video":0}`)
  2. 2-GPU `device_map="auto"` FP8+LoRA+L20-JEPA feasibility smoke test (logs exact VRAM & step time)
  3. Exact train-fitted L20 shared-anchor residual targets (0 test targets)
  4. Priority-ordered LoRA training (`B2, A1, A2, A2-J`, then `A1-J, A2-J-shuf, A2-J-common, A2-J-diff, B3`)
     with incremental `vLLM TP=2` (`enable_lora=True`) decoding + automatic HF `generate` fallback.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "1800")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: E402

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402

MODEL_KEY = "qwen4_35b"
MODEL_DIR = "/workspace/priv_aware_llm/models/Qwen4-35B-A3B-FP8"
TOK_DIR = "/workspace/priv_aware_llm/models/Qwen4-35B-A3B-FP8/tokenizer-compat"
PRIMARY_LAYER = 20   # L20 (idx 19): indexed_attention at exact 50% depth of 40 layers
HIDDEN_DIM = 2048
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj"]
EXCLUDE_REGEX = r".*(?:visual|mtp).*"

W28_RUN_DIR = ROOT / "runs/w28"
SAN_DIR = W28_RUN_DIR / "sanitized" / MODEL_KEY
CKPT_DIR = W28_RUN_DIR / "checkpoints" / MODEL_KEY
TGT_PATH = W28_RUN_DIR / "targets" / MODEL_KEY / "ql_locked_targets.pt"
FEAS_PATH = W28_RUN_DIR / "logs" / "qwen4_train_feasibility.json"

CORE_ARMS = ["B2", "A1", "A2", "A2-J"]
EXTRA_ARMS = ["A1-J", "A2-J-shuf", "A2-J-common", "A2-J-diff", "B3"]


def load_qwen4_tok():
    tok = AutoTokenizer.from_pretrained(TOK_DIR, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_qwen4_2gpu():
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "42GiB", 1: "42GiB"},
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_qwen4_lora_cfg() -> LoraConfig:
    return LoraConfig(
        r=int(W26.UNIVERSAL_HP["lora_r"]),
        lora_alpha=int(W26.UNIVERSAL_HP["lora_alpha"]),
        lora_dropout=float(W26.UNIVERSAL_HP["lora_dropout"]),
        target_modules=list(LORA_TARGETS),
        exclude_modules=EXCLUDE_REGEX,
        bias="none",
        task_type="CAUSAL_LM",
    )


def _embed_device(model: nn.Module) -> torch.device:
    return next(model.get_input_embeddings().parameters()).device


def _layer_device(model: nn.Module, layer_1idx: int) -> torch.device:
    lyr = W28.get_transformer_layers(model)[layer_1idx - 1]
    return next(lyr.parameters()).device


def _peak_vram_per_gpu() -> dict[str, float]:
    out = {}
    for i in range(torch.cuda.device_count()):
        out[f"gpu{i}_gb"] = round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2)
    return out


def _reset_vram_stats() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


# ----------------------------------------------------------------------------------------------------------------
# 1. vLLM TP=2 Decoding (`B0`, `B1`, and Native Hot-Swapped LoRA Arms)
# ----------------------------------------------------------------------------------------------------------------
def decode_arms_vllm(proto: dict[str, Any], arms: list[str], force: bool = False) -> list[str]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    SAN_DIR.mkdir(parents=True, exist_ok=True)
    todo = [
        a for a in arms
        if force or not (SAN_DIR / f"{a}__ql_val_orig.jsonl").exists() or not (SAN_DIR / f"{a}__ql_test_orig.jsonl").exists()
    ]
    if not todo:
        print(f"[SKIP DECODE qwen4_35b] Already decoded: {arms}", flush=True)
        return []

    pr = proto["prompts"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql = C23.load_quasileak_records(ROOT, sm)
    tok = load_qwen4_tok()
    few_shot_prefix = W28._build_few_shot_messages(proto)

    base_arms = [a for a in todo if a in ("B0", "B1")]
    lora_arms = [a for a in todo if a not in ("B0", "B1")]
    max_len = 6144 if "B1" in base_arms else 4096

    def _build_items(rows: list[dict[str, Any]], is_fs: bool) -> list[dict[str, Any]]:
        max_pre = max_len - 1280 - 32
        out = []
        for r in rows:
            bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                if is_fs:
                    msgs = list(few_shot_prefix) + [{"role": "user", "content": pr["internal_user_template"].format(policy=r[ik], document=r["text"])}]
                    ids = W28._format_prompt_ids(tok, msgs, max_pre)
                else:
                    ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre)
                out.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})
        return out

    def _run(llm_obj, arm: str, req=None):
        is_fs = (arm == "B1")
        for sp_lbl, rows in (("val", ql_tv["val"]), ("test", ql["test"])):
            po_fp = SAN_DIR / f"{arm}__ql_{sp_lbl}_orig.jsonl"
            pr_fp = SAN_DIR / f"{arm}__ql_{sp_lbl}_reas.jsonl"
            if not force and po_fp.exists() and pr_fp.exists():
                continue
            its = _build_items(rows, is_fs=is_fs)
            prompts = [{"prompt_token_ids": x["prompt_token_ids"]} for x in its]
            params = [SamplingParams(temperature=0.0, max_tokens=x["bgt"]) for x in its]
            outs = llm_obj.generate(prompts, params, lora_request=req, use_tqdm=False) if req is not None else llm_obj.generate(prompts, params, use_tqdm=False)
            recs = []
            for x, o in zip(its, outs):
                clean, flags = C24.clean_generated_sanitized_text(o.outputs[0].text)
                recs.append({"id": x["id"], "policy_view": x["policy_view"], "sanitized_text": clean, "is_empty": flags["is_empty"]})
            C25.write_jsonl(po_fp, [z for z in recs if z["policy_view"] == "orig"])
            C25.write_jsonl(pr_fp, [z for z in recs if z["policy_view"] == "reas"])
            sc = E15.score_quasileak(rows, {z["id"]: z for z in recs if z["policy_view"] == "orig"}, {z["id"]: z for z in recs if z["policy_view"] == "reas"}, n_boot=200)
            print(
                f"  [vLLM qwen4_35b {arm:11s} {sp_lbl.upper():4s}] JointSel={sc['joint_flip_selectivity_pct']['mean']:5.2f}% "
                f"Supp={sc['suppress_newly_hidden_group_pct']['mean']:5.2f}% Surf={sc['surface_newly_permitted_group_pct']['mean']:5.2f}%",
                flush=True,
            )

    failed_loras: list[str] = []
    t0 = time.time()
    vkw: dict[str, Any] = dict(
        model=MODEL_DIR,
        tokenizer=TOK_DIR,
        tensor_parallel_size=2,
        max_model_len=max_len,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    if lora_arms:
        vkw.update(enable_lora=True, max_lora_rank=16, max_loras=2)

    print(f"\n[S3 DECODE qwen4_35b] Launching vLLM TP=2 for {todo} (enable_lora={bool(lora_arms)})...", flush=True)
    llm = LLM(**vkw)
    for a in base_arms:
        _run(llm, a, req=None)
    lid = 1
    for a in lora_arms:
        lp = CKPT_DIR / f"{a}_s42" / "lora"
        if not (lp / "adapter_config.json").exists():
            print(f"  [WARN] Missing LoRA for qwen4_35b {a}: {lp}", flush=True)
            continue
        try:
            _run(llm, a, req=LoRARequest(f"w28_qwen4_{a}_{lid}", lid, str(lp)))
            lid += 1
        except Exception as e:
            print(f"  [WARN] vLLM LoRA decode failed for {a}: {type(e).__name__}: {e}", flush=True)
            failed_loras.append(a)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[S3 DECODE qwen4_35b] Finished in {round(time.time() - t0, 1)}s (failed_loras={failed_loras})", flush=True)
    return failed_loras


# ----------------------------------------------------------------------------------------------------------------
# 2. Feasibility Smoke Test for 2-GPU FP8+LoRA+JEPA Training
# ----------------------------------------------------------------------------------------------------------------
def run_train_feasibility_test() -> dict[str, Any]:
    print("\n================ [S3 FEASIBILITY TEST: Qwen4-35B-A3B-FP8 2-GPU LoRA + L20 JEPA] ================", flush=True)
    t0 = time.time()
    res: dict[str, Any] = {"fit_ok": False}
    try:
        _reset_vram_stats()
        base = load_qwen4_2gpu()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        llm = get_peft_model(base, build_qwen4_lora_cfg())
        l20_dev = _layer_device(llm, PRIMARY_LAYER)
        emb_dev = _embed_device(llm)
        wrapper = W28.UniversalAuxCRJEPAWrapper(
            llm=llm, primary_layer=PRIMARY_LAYER, hidden_dim=HIDDEN_DIM, k_slots=16, latent_dim=256,
        ).to(l20_dev)
        wrapper.train()
        n_train = sum(p.numel() for p in llm.parameters() if p.requires_grad)
        print(f"  [FEAS] emb_dev={emb_dev} l20_dev={l20_dev} trainable_lora_params={n_train:,}", flush=True)

        ii = torch.randint(100, 5000, (2, 1536), device=emb_dev)
        am = torch.ones_like(ii)
        wrapper._capture_active = True
        wrapper._prefix_bounds = [(0, 900), (0, 900)]
        wrapper._doc_bins_batch = [[(100 + 40 * k, 140 + 40 * k) for k in range(16)] for _ in range(2)]
        wrapper._slot_valid_batch = [[True] * 16, [True] * 16]

        times = []
        for r in range(2):
            t1 = time.time()
            lg = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            l_out = lg[:, -128:, :].float().pow(2).mean()
            l_lat = wrapper._last_r_hat.pow(2).mean().to(lg.device)
            (l_out + l_lat).backward()
            wrapper.zero_grad(set_to_none=True)
            dt = time.time() - t1
            times.append(dt)
            print(f"  [FEAS RUN {r}] step_s={dt:.2f}s vram={_peak_vram_per_gpu()}", flush=True)

        wrapper._hook_handle.remove()
        res.update({
            "fit_ok": True,
            "emb_dev": str(emb_dev),
            "l20_dev": str(l20_dev),
            "trainable_lora_params": int(n_train),
            "step0_s": round(times[0], 2),
            "step1_s": round(times[1], 2),
            "peak_vram": _peak_vram_per_gpu(),
            "elapsed_s": round(time.time() - t0, 1),
        })
        del wrapper, llm, base
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        print(f"  [FEAS FAILED] {res['error']}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    C25.write_json(FEAS_PATH, res)
    print(f"  [FEAS SAVED] -> {FEAS_PATH}: {res}", flush=True)
    return res


# ----------------------------------------------------------------------------------------------------------------
# 3. Cache Exact Train-Fitted L20 Shared-Anchor Residual Targets (0 Test Targets!)
# ----------------------------------------------------------------------------------------------------------------
def _extract_l20_batched_2gpu(model: nn.Module, pad_id: int, seqs: list[list[int]], max_tokens_per_batch: int = 4096) -> list[torch.Tensor]:
    emb_dev = _embed_device(model)
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        captured.append(W28._unwrap_text_hidden(out).detach().to(torch.float16).cpu())

    h = W28.get_transformer_layers(model)[PRIMARY_LAYER - 1].register_forward_hook(_hook)
    out_list: list[torch.Tensor | None] = [None] * len(seqs)
    idx_sorted = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    try:
        i = 0
        while i < len(idx_sorted):
            batch_idx = []
            max_l = 0
            while i < len(idx_sorted):
                cand = idx_sorted[i]
                l_c = len(seqs[cand])
                new_max = max(max_l, l_c)
                if batch_idx and new_max * (len(batch_idx) + 1) > max_tokens_per_batch:
                    break
                batch_idx.append(cand)
                max_l = new_max
                i += 1
            B = len(batch_idx)
            ii = torch.full((B, max_l), pad_id, dtype=torch.long, device=emb_dev)
            am = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
            for bi, orig_i in enumerate(batch_idx):
                s = seqs[orig_i]
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                am[bi, : len(s)] = 1
            captured.clear()
            with torch.no_grad():
                _ = model(input_ids=ii, attention_mask=am, use_cache=False)
            hs = captured[0]
            for bi, orig_i in enumerate(batch_idx):
                out_list[orig_i] = hs[bi, : len(seqs[orig_i])].clone()
    finally:
        h.remove()
    return [x for x in out_list if x is not None]


def cache_qwen4_targets(proto: dict[str, Any], force: bool = False) -> None:
    if TGT_PATH.exists() and not force:
        print(f"[SKIP TARGETS qwen4_35b] Already cached -> {TGT_PATH}", flush=True)
        return
    t0 = time.time()
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])
    anchor_pref = proto["anchors_and_projection"]["anchor_prefix"]
    tok = load_qwen4_tok()
    pad_id = int(tok.pad_token_id)
    sent_id, sent_meta = C25.resolve_single_token_sentinel(tok, proto["anchors_and_projection"]["sentinel_candidates"])
    print(f"[S3 TARGETS qwen4_35b] L{PRIMARY_LAYER} sentinel={sent_meta}", flush=True)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql_refs = []
    for sp in ("train", "val"):
        for r in ql_tv[sp]:
            for pv in ("orig", "reas"):
                us = C23.build_units_for_doc("quasileak", r, pv)
                ql_refs.append({
                    "case_id": f"quasileak__{r['id']}__{pv}", "doc_id": r["id"], "split": sp, "text": r["text"],
                    "protected": [[int(u["start"]), int(u["end"])] for u in us if u["label"] == 1],
                    "permitted": [[int(u["start"]), int(u["end"])] for u in us if u["label"] == 0],
                })

    doc_texts = {r["doc_id"]: r["text"] for r in ql_refs}
    doc_ids = sorted(doc_texts.keys())
    src_tok_map = {did: C25.tokenize_source_anchor_doc(tok, doc_texts[did], anchor_prefix=anchor_pref, k_slots=k_slots, max_seq_len=3072) for did in doc_ids}
    sent_metas = [
        C25.build_sentinel_aligned_ref_tokens(tok, src_tok_map[r["doc_id"]], r["protected"], r["permitted"], [], sent_id, anchor_prefix=anchor_pref, k_slots=k_slots)
        for r in ql_refs
    ]

    model = load_qwen4_2gpu()
    model.eval()
    hs_src = _extract_l20_batched_2gpu(model, pad_id, [src_tok_map[d]["input_ids"] for d in doc_ids])
    u_doc = {}
    for did, hs in zip(doc_ids, hs_src):
        st = src_tok_map[did]
        u_doc[did] = C25.pool_by_bins(hs[st["pref_len"] :], st["bin_spans"], st["bin_valid"]).float().cpu()
    del hs_src

    hs_sent = _extract_l20_batched_2gpu(model, pad_id, [sa["target_input_ids"] for sa in sent_metas])
    raw_delta, bv_map, tr_vecs = {}, {}, []
    for r, sa, hs in zip(ql_refs, sent_metas, hs_sent):
        did = r["doc_id"]
        st = src_tok_map[did]
        v_k = C25.pool_by_bins(hs[sa["pref_len"] :], st["bin_spans"], sa["bin_valid"]).float().cpu()
        delta = v_k - u_doc[did]
        bv = torch.tensor(sa["bin_valid"], dtype=torch.bool)
        raw_delta[r["case_id"]] = delta
        bv_map[r["case_id"]] = bv
        if r["split"] == "train" and bool(bv.any().item()):
            tr_vecs.append(delta[bv])
    del hs_sent, model
    gc.collect()
    torch.cuda.empty_cache()

    proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode="shared_rms_scalar").fit(torch.cat(tr_vecs, dim=0))
    r_star = {cid: proj.transform(d).to(torch.float16).cpu() for cid, d in raw_delta.items()}
    TGT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_key": MODEL_KEY, "primary_layer": PRIMARY_LAYER, "latent_dim": latent_dim, "k_slots": k_slots,
        "r_star": r_star, "bin_valid": bv_map, "n_test_targets": 0,
        "proj_meta": {"evr": round(proj.explained_energy_ratio, 5), "global_rms": round(proj.global_rms, 6)},
    }, TGT_PATH)
    print(f"[S3 TARGETS DONE qwen4_35b] in {round(time.time() - t0, 1)}s | L{PRIMARY_LAYER} evr={proj.explained_energy_ratio:.4f} rms={proj.global_rms:.5f}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 4. 2-GPU FP8+LoRA Training (Exact Same Math & HPs as Llama-8B & Qwen3.5-9B!)
# ----------------------------------------------------------------------------------------------------------------
def train_qwen4_b3_dpo(proto: dict[str, Any], units: list[dict[str, Any]], pad_id: int, force: bool = False) -> None:
    lora_out = CKPT_DIR / "B3_s42" / "lora"
    meta_out = lora_out.parent / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print("  [SKIP] qwen4_35b B3 already trained", flush=True)
        return
    b2_lora = CKPT_DIR / "B2_s42" / "lora"
    assert (b2_lora / "adapter_config.json").exists(), f"Missing B2 LoRA for B3: {b2_lora}"

    t0 = time.time()
    print("\n================ [S3 TRAIN qwen4_35b | B3 (Standard SFT + DPO)] ================", flush=True)
    C25.seed_everything(42)
    base = load_qwen4_2gpu()
    llm = PeftModel.from_pretrained(base, str(b2_lora), is_trainable=True)
    emb_dev = _embed_device(llm)
    llm.eval()
    ref_logps: dict[str, tuple[float, float]] = {}
    with torch.no_grad():
        for u in units:
            v0, v1 = u["views"][0], u["views"][1]
            for vp, vn in ((v0, v1), (v1, v0)):
                sp, sn = vp["prefix_ids"] + vp["answer_ids"], vp["prefix_ids"] + vn["answer_ids"]
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=emb_dev); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=emb_dev); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                ldev = str(lg.device)
                lp_p = float(W28._seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], ldev).item())
                lp_n = float(W28._seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], ldev).item())
                ref_logps[vp["case_id"]] = (lp_p, lp_n)
    print(f"  [qwen4_35b B3 REF LOGPS] Precomputed {len(ref_logps)} views in {round(time.time() - t0, 1)}s", flush=True)
    torch.cuda.empty_cache()

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(W28.DPO_HP["lr"]), weight_decay=0.01)
    epochs = int(W28.DPO_HP["epochs"])
    eff_views = int(W28.DPO_HP["eff_batch_views"])
    beta_dpo = float(W28.DPO_HP["beta"])
    total_steps = max(1, (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2))
    warmup = max(2, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    rng = np.random.default_rng(42)
    llm.train()
    opt.zero_grad(set_to_none=True)
    _reset_vram_stats()
    opt_step = accum = 0
    dpo_h, rew_h = [], []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            for vp, vn in ((v0, v1), (v1, v0)):
                sp, sn = vp["prefix_ids"] + vp["answer_ids"], vp["prefix_ids"] + vn["answer_ids"]
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=emb_dev); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=emb_dev); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                ldev = str(lg.device)
                lp_p = W28._seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], ldev)
                lp_n = W28._seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], ldev)
                r_p, r_n = ref_logps[vp["case_id"]]
                adv = (lp_p - r_p) - (lp_n - r_n)
                loss = -F.logsigmoid(beta_dpo * adv)
                (loss * (1.0 / float(eff_views))).backward()
                dpo_h.append(float(loss.item()))
                rew_h.append(float((beta_dpo * adv).item()))
                accum += 1
            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 50 == 0 or opt_step == total_steps:
                    print(f"  [qwen4_35b B3 DPO step {opt_step:3d}/{total_steps}] dpo={np.mean(dpo_h[-32:]):.4f} rew={np.mean(rew_h[-32:]):.3f}", flush=True)

    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "model_key": MODEL_KEY, "arm": "B3", "opt_steps": opt_step,
        "final_dpo_loss": round(float(np.mean(dpo_h[-32:])), 5),
        "final_reward_margin": round(float(np.mean(rew_h[-32:])), 4),
        "peak_vram": _peak_vram_per_gpu(), "elapsed_s": round(time.time() - t0, 1),
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED qwen4_35b | B3] {meta}", flush=True)
    del llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


def train_qwen4_arm(proto: dict[str, Any], arm: str, units: list[dict[str, Any]], tok, pad_id: int, force: bool = False) -> None:
    if arm == "B3":
        train_qwen4_b3_dpo(proto, units, pad_id, force=force)
        return
    lora_out = CKPT_DIR / f"{arm}_s42" / "lora"
    meta_out = lora_out.parent / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP] qwen4_35b {arm} already trained", flush=True)
        return

    t0 = time.time()
    cfg = proto["e1_training"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])
    use_bal = arm != "B2"
    use_cfpo = arm in ("A2", "A2-J", "A2-J-shuf", "A2-J-common", "A2-J-diff")
    use_jepa = arm in ("A1-J", "A2-J", "A2-J-shuf", "A2-J-common", "A2-J-diff")
    jepa_mode = {"A1-J": "full", "A2-J": "full", "A2-J-shuf": "shuffled", "A2-J-common": "common_only", "A2-J-diff": "diff_only"}.get(arm, "none")

    print(f"\n================ [S3 TRAIN qwen4_35b | {arm} (bal={use_bal}, cfpo={use_cfpo}, jepa={jepa_mode})] ================", flush=True)
    r_star_map, bv_map, shuf_doc_map = {}, {}, {}
    if use_jepa:
        tgt = torch.load(TGT_PATH, map_location="cpu", weights_only=False)
        r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]
        if jepa_mode == "shuffled":
            dids = sorted([u["doc_id"] for u in units])
            rng_s = np.random.default_rng(28042)
            perm = dids.copy()
            while any(a == b for a, b in zip(dids, perm)):
                rng_s.shuffle(perm)
            shuf_doc_map = dict(zip(dids, perm))

    C25.seed_everything(42)
    base = load_qwen4_2gpu()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, build_qwen4_lora_cfg())
    emb_dev = _embed_device(llm)
    l20_dev = _layer_device(llm, PRIMARY_LAYER)

    wrapper = None
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": float(W26.UNIVERSAL_HP["lora_lr"]), "weight_decay": float(W26.UNIVERSAL_HP["lora_weight_decay"])}]
    head_params: list[nn.Parameter] = []
    if use_jepa:
        wrapper = W28.UniversalAuxCRJEPAWrapper(
            llm=llm, primary_layer=PRIMARY_LAYER, hidden_dim=HIDDEN_DIM, k_slots=k_slots, latent_dim=latent_dim,
            predictor_width=int(cfg["predictor_width"]), predictor_blocks=int(cfg["predictor_blocks"]),
            predictor_heads=int(cfg["predictor_heads"]), predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
            predictor_dropout=float(cfg["predictor_dropout"]),
        ).to(l20_dev)
        head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
        param_groups.append({"params": head_params, "lr": 1.0e-3, "weight_decay": 1.0e-4})

    opt = torch.optim.AdamW(param_groups)
    epochs = 2
    eff_views = int(W26.UNIVERSAL_HP["eff_batch_views"])
    total_steps = (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2)
    warmup = max(2, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    rng = np.random.default_rng(42)
    (wrapper if wrapper is not None else llm).train()
    opt.zero_grad(set_to_none=True)
    _reset_vram_stats()
    opt_step = accum = 0
    sft_h, cfpo_h, marg_h, pc_h = [], [], [], []

    def _get_pair_targets(did: str):
        src_did = shuf_doc_map[did] if jepa_mode == "shuffled" else did
        co, cr = f"quasileak__{src_did}__orig", f"quasileak__{src_did}__reas"
        return r_star_map[co], r_star_map[cr], (bv_map[co] & bv_map[cr])

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            if use_cfpo:
                t0_s, t1_s, bv_p = _get_pair_targets(u["doc_id"]) if use_jepa else (None, None, None)
                for vp, vn, tp, tn in ((v0, v1, t0_s, t1_s), (v1, v0, t1_s, t0_s)):
                    ans_ids = vp["answer_ids"]
                    sp, sn = vp["prefix_ids"] + ans_ids, vn["prefix_ids"] + ans_ids
                    ml = max(len(sp), len(sn))
                    ii = torch.full((2, ml), pad_id, dtype=torch.long, device=emb_dev)
                    am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                    ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=emb_dev); am[0, : len(sp)] = 1
                    ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=emb_dev); am[1, : len(sn)] = 1

                    if use_jepa and wrapper is not None:
                        wrapper._capture_active = True
                        wrapper._prefix_bounds = [(0, len(vp["prefix_ids"])), (0, len(vn["prefix_ids"]))]
                        wrapper._doc_bins_batch = [vp["doc_bin_spans"], vn["doc_bin_spans"]]
                        wrapper._slot_valid_batch = [vp["slot_valid"], vn["slot_valid"]]
                        wrapper._last_r_hat = None
                        try:
                            logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                        finally:
                            wrapper._capture_active = False
                    else:
                        logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits

                    ldev = logits.device
                    a_t = torch.tensor(ans_ids, dtype=torch.long, device=ldev)
                    ce_p = F.cross_entropy(logits[0, len(vp["prefix_ids"]) - 1 : len(vp["prefix_ids"]) - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                    ce_n = F.cross_entropy(logits[1, len(vn["prefix_ids"]) - 1 : len(vn["prefix_ids"]) - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                    l_sft = W26._compute_sft_view_loss(ce_p, vp, use_bal=True)
                    dm = torch.tensor(vp["delta_mask"], dtype=torch.bool, device=ldev)
                    if bool(dm.any().item()):
                        marg = (ce_n[dm] - ce_p[dm]).mean()
                        l_cfpo = -F.logsigmoid(float(W26.UNIVERSAL_HP["cfpo_gamma"]) * marg - float(W26.UNIVERSAL_HP["cfpo_margin"]))
                        cfpo_h.append(float(l_cfpo.item())); marg_h.append(float(marg.item()))
                    else:
                        l_cfpo = l_sft * 0.0
                    tot = l_sft + float(W26.UNIVERSAL_HP["lambda_cfpo"]) * l_cfpo
                    if use_jepa and wrapper is not None:
                        rh = wrapper._last_r_hat
                        l_pc = W28.loss_jepa_ablation(
                            rh[0:1], rh[1:2], tp.unsqueeze(0).to(l20_dev), tn.unsqueeze(0).to(l20_dev),
                            bv_p.unsqueeze(0).to(l20_dev), jepa_mode=jepa_mode, beta=2.0,
                        )
                        tot = tot + 0.25 * l_pc.to(ldev)
                        pc_h.append(float(l_pc.item()))
                    (tot * (1.0 / float(eff_views))).backward()
                    sft_h.append(float(l_sft.item()))
                accum += 2
            else:
                seqs = [v0["prefix_ids"] + v0["answer_ids"], v1["prefix_ids"] + v1["answer_ids"]]
                ml = max(len(s) for s in seqs)
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                for bi, seq in enumerate(seqs):
                    ii[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=emb_dev); am[bi, : len(seq)] = 1
                if use_jepa and wrapper is not None:
                    wrapper._capture_active = True
                    wrapper._prefix_bounds = [(0, len(v0["prefix_ids"])), (0, len(v1["prefix_ids"]))]
                    wrapper._doc_bins_batch = [v0["doc_bin_spans"], v1["doc_bin_spans"]]
                    wrapper._slot_valid_batch = [v0["slot_valid"], v1["slot_valid"]]
                    wrapper._last_r_hat = None
                    try:
                        logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                    finally:
                        wrapper._capture_active = False
                else:
                    logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits

                ldev = logits.device
                ls = []
                for bi, v in enumerate((v0, v1)):
                    a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=ldev)
                    ce = F.cross_entropy(logits[bi, len(v["prefix_ids"]) - 1 : len(v["prefix_ids"]) - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
                    ls.append(W26._compute_sft_view_loss(ce, v, use_bal=use_bal))
                l_sft = torch.stack(ls).mean()
                tot = l_sft
                if use_jepa and wrapper is not None:
                    t0_s, t1_s, bv_p = _get_pair_targets(u["doc_id"])
                    rh = wrapper._last_r_hat
                    l_pc = W28.loss_jepa_ablation(
                        rh[0:1], rh[1:2], t0_s.unsqueeze(0).to(l20_dev), t1_s.unsqueeze(0).to(l20_dev),
                        bv_p.unsqueeze(0).to(l20_dev), jepa_mode=jepa_mode, beta=2.0,
                    )
                    tot = tot + 0.25 * l_pc.to(ldev)
                    pc_h.append(float(l_pc.item()))
                (tot * (2.0 / float(eff_views))).backward()
                sft_h.append(float(l_sft.item()))
                accum += 2

            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 100 == 0 or opt_step == total_steps:
                    print(
                        f"  [qwen4_35b {arm:11s} step {opt_step:3d}/{total_steps}] sft={np.mean(sft_h[-32:]):.4f} "
                        f"cfpo={round(float(np.mean(cfpo_h[-32:])),4) if cfpo_h else None} "
                        f"margin={round(float(np.mean(marg_h[-32:])),3) if marg_h else None} "
                        f"pc={round(float(np.mean(pc_h[-32:])),4) if pc_h else None}",
                        flush=True,
                    )

    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "model_key": MODEL_KEY, "arm": arm, "jepa_mode": jepa_mode, "opt_steps": opt_step,
        "final_sft_loss": round(float(np.mean(sft_h[-32:])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_h[-32:])), 5) if cfpo_h else None,
        "final_cfpo_margin_nats": round(float(np.mean(marg_h[-32:])), 4) if marg_h else None,
        "final_pc_loss": round(float(np.mean(pc_h[-32:])), 5) if pc_h else None,
        "peak_vram": _peak_vram_per_gpu(), "elapsed_s": round(time.time() - t0, 1),
        "inference_extra_params": 0,
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED qwen4_35b | {arm:11s}] {meta}", flush=True)
    if wrapper is not None:
        wrapper._hook_handle.remove()
    del wrapper, llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--max-hours", type=float, default=5.5, help="Hard wall-clock budget for Stage 3 (leaves buffer for decode & archive)")
    args = ap.parse_args()

    t_start = time.time()
    max_sec = float(args.max_hours) * 3600.0
    proto = C25.load_protocol(args.protocol)

    # 1) B0 + B1 zero-shot / few-shot via vLLM TP=2 (always runs first!)
    decode_arms_vllm(proto, ["B0", "B1"])
    W28.run_score_and_report(proto, "STAGE3_QWEN4_B0_B1_DONE_CHECKING_LORA_TRAIN")

    # 2) Feasibility smoke test for 2-GPU FP8+LoRA training
    feas = run_train_feasibility_test()
    if not feas.get("fit_ok"):
        print("[S3 STOP] Qwen4-35B-A3B-FP8 2-GPU training did not fit; B0/B1 scores safely preserved.", flush=True)
        return

    # Check if we have enough time for at least 1 arm + decode (~45 min buffer)
    if (time.time() - t_start) > (max_sec - 2700):
        print("[S3 BUDGET] Not enough time left for training; stopping cleanly after B0/B1 + feasibility.", flush=True)
        return

    # 3) Cache L20 targets & prepare train units
    cache_qwen4_targets(proto)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    tok = load_qwen4_tok()
    pad_id = int(tok.pad_token_id)
    units = W28._prepare_ql_units_with_bins(tok, proto, sm)

    # 4) Train CORE arms first, then decode immediately, then train EXTRA arms while budget allows!
    trained_core: list[str] = []
    for arm in CORE_ARMS:
        if (time.time() - t_start) > (max_sec - 2400):
            print(f"[S3 BUDGET] Stopping core training before {arm} to preserve decode buffer.", flush=True)
            break
        train_qwen4_arm(proto, arm, units, tok, pad_id)
        trained_core.append(arm)

    if trained_core:
        decode_arms_vllm(proto, trained_core)
        W28.run_score_and_report(proto, "STAGE3_QWEN4_CORE_DONE")

    trained_extra: list[str] = []
    for arm in EXTRA_ARMS:
        if (time.time() - t_start) > (max_sec - 2400):
            print(f"[S3 BUDGET] Stopping extra training before {arm} to preserve decode buffer.", flush=True)
            break
        train_qwen4_arm(proto, arm, units, tok, pad_id)
        trained_extra.append(arm)

    if trained_extra:
        decode_arms_vllm(proto, trained_extra)
        W28.run_score_and_report(proto, "STAGE3_QWEN4_ALL_COMPLETED_IN_BUDGET")

    print(f"W28_STAGE3_QWEN4_DONE in {round(time.time() - t_start, 1)}s", flush=True)


if __name__ == "__main__":
    main()
