"""Week 27 — Mechanistic Interpretability & Complementary Transfer Suite (`P0-1`, `P0-2`, `P1-3`).

Three targeted experiments on `BB2` (`Llama-3.1-8B-Instruct`, QuasiLeak `train 800 / val 200 / test 500`, Seed `42`):
  - P0-1 (`probe_layers`): 16-layer probing (`L2, L4, ..., L32`) across `Base`, `A0-Uni`, `A1-Bal`, `A2-CFPO`, `M3-aux`,
    and `A2+JEPA` measuring:
      (1) Policy-conditioned span Hide/Keep linear AUROC (`span_auroc`),
      (2) Zero-lexical-confound Flipped-Span Pair Accuracy (`flip_pair_acc`),
      (3) Counterfactual Policy-Shift Selectivity SNR (`cf_snr = ||dH_flip|| / ||dH_unch||`),
      (4) Linear Ridge readout skill `S_d(l)` toward locked E0 teacher residual `r*`.
  - P0-2 (`train_a2_jepa`): Train `A2+JEPA` (`L_Bal-SFT + L_Dec-CFPO + Aux CR-JEPA at L16`, `lambda_J=0.25, beta=2.0`,
    0 inference overhead) at exact matched 400-step budget vs `A2-CFPO`, evaluate on Val 200 + Test 500 via vLLM.
  - P1-3 (`patch_and_fuse`):
      (3A) Within-model layer-wise causal counterfactual activation patching (`L4, L8, L12, L16, L20, L24, L28` +
           half-depth `L1-16` vs `L17-32`) on `A0-Uni`, `A2-CFPO`, `M3-aux` measuring exact Causal Flip Recovery (`CFR`).
      (3B) Cross-model runtime activation patching/residual fusion during full greedy generation on Val 200:
           `A0-Uni <- H_doc(A2-CFPO)` at `L16`, `L24`, `L16-24`; and `A2-CFPO + alpha*(H_doc(M3-aux) - H_doc(A2-CFPO))` at `L16`.
      (3C) Zero-overhead LoRA weight-space layer-split & rank-16 SVD merge fusion:
           `Split-M3lo-A2hi` (`M3[L1-16] + A2[L17-32]`), `Split-A2lo-M3hi` (`A2[L1-16] + M3[L17-32]`),
           and `Merge-0.7A2-0.3M3`, evaluated natively on vLLM for BOTH Val 200 and Test 500!
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24_4  # noqa: E402
import w25_appendix_b_4bench_aux_crjepa as APPX_B  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402

W27_RUN_DIR = ROOT / "runs/w27"
W27_DATA_DIR = ROOT / "reports/week27_data"
W27_REPORT_FP = ROOT / "reports/week27_report.md"

PROBE_LAYERS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
PATCH_LAYERS = [4, 8, 12, 16, 20, 24, 28]


def get_model_lora_paths() -> dict[str, Path | None]:
    return {
        "Base": None,
        "A0-Uni": ROOT / "runs/w26/checkpoints/BB2/quasileak/A0-Uni_s42_full/lora",
        "A1-Bal": ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora",
        "A2-CFPO": ROOT / "runs/w26/checkpoints/BB2/quasileak/A2-CFPO_s42_full/lora",
        "M3-aux": ROOT / "runs/w25/appx_b/checkpoints/BB2/quasileak/M3-aux_s42_full/lora",
        "A2+JEPA": W27_RUN_DIR / "checkpoints/BB2/quasileak/A2-CFPO-JEPA_s42_full/lora",
    }


def _eval_residual_skill(
    pred_map: dict[str, torch.Tensor],
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    pairs: list[tuple[str, str]],
) -> dict[str, float]:
    """Exact W25 residual skill diagnostics: S_r (vs 0-baseline), S_d (differential d = r_reas - r_orig vs 0),
    and sign_d (fraction of nonzero d* bins with positive inner product <d_hat, d*> > 0)."""
    r_err, r_zero = [], []
    d_err, d_zero, d_sign = [], [], []
    for c1, c2 in pairs:
        if c1 not in pred_map or c2 not in pred_map:
            continue
        p1, p2 = pred_map[c1].float(), pred_map[c2].float()
        t1, t2 = r_star_map[c1].float(), r_star_map[c2].float()
        cv = bv_map[c1] & bv_map[c2]
        if not bool(cv.any().item()):
            continue
        for pr_, tr_ in ((p1[cv], t1[cv]), (p2[cv], t2[cv])):
            r_err.append((pr_ - tr_).pow(2).mean(dim=-1))
            r_zero.append(tr_.pow(2).mean(dim=-1))
        dp, dt = p2[cv] - p1[cv], t2[cv] - t1[cv]
        d_err.append((dp - dt).pow(2).mean(dim=-1))
        d_zero.append(dt.pow(2).mean(dim=-1))
        nz = dt.norm(dim=-1) > 1e-4
        if bool(nz.any().item()):
            dots = (dp[nz] * dt[nz]).sum(dim=-1)
            d_sign.append((dots > 0).float())
    re_ = float(torch.cat(r_err).mean().item()) if r_err else 0.0
    rz_ = float(torch.cat(r_zero).mean().item()) if r_zero else 1.0
    de_ = float(torch.cat(d_err).mean().item()) if d_err else 0.0
    dz_ = float(torch.cat(d_zero).mean().item()) if d_zero else 1.0
    sd_ = float(torch.cat(d_sign).mean().item()) if d_sign else 0.0
    return {
        "MSE_r": round(re_, 5),
        "S_r": round(1.0 - re_ / max(1e-8, rz_), 5),
        "S_d": round(1.0 - de_ / max(1e-8, dz_), 5),
        "sign_d": round(sd_, 5),
    }


def _load_merged_model(base_dir: str, lora_path: Path | None, device: str):
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).to(device)
    if lora_path is not None:
        m = PeftModel.from_pretrained(base, str(lora_path))
        model = m.merge_and_unload()
    else:
        model = base
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _build_chat_prefix_with_span_tokens(
    tok,
    pr: dict[str, Any],
    policy: str,
    doc_text: str,
    spans_char: list[tuple[int, int]],
    k_slots: int = 16,
    max_prefix_len: int = 2048,
) -> dict[str, Any]:
    """Build exact native chat prefix IDs + exact token indices for each `(char_a, char_b)` span in `doc_text`
    AND K=16 doc-anchor bin spans (matching `C25.build_internal_prefix_with_doc_bins`)."""
    user_prefix = pr["internal_user_template"].format(policy=policy, document="")
    user_content = pr["internal_user_template"].format(policy=policy, document=doc_text)
    msgs = [
        {"role": "system", "content": pr["internal_system_prompt"]},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    u_pos = s.rfind(user_content)
    if u_pos >= 0:
        doc_c0 = u_pos + len(user_prefix)
        doc_c1 = doc_c0 + len(doc_text)
    else:
        uc_strip = user_content.strip()
        u_pos = s.rfind(uc_strip)
        assert u_pos >= 0, "Could not locate user_content in chat template!"
        lead_ws = len(user_content) - len(user_content.lstrip())
        doc_c1 = u_pos + len(uc_strip)
        doc_c0 = min(doc_c1, u_pos + max(0, len(user_prefix) - lead_ws))

    enc = tok(s, return_offsets_mapping=True, add_special_tokens=False)
    ids = [int(x) for x in enc["input_ids"]][:max_prefix_len]
    offs = enc["offset_mapping"][:max_prefix_len]

    doc_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > doc_c0 and a < doc_c1]
    d0, d1 = (doc_idx[0], doc_idx[-1] + 1) if doc_idx else (len(ids), len(ids))
    rel_spans, rel_valid = C25.partition_k_bins(d1 - d0, k_slots=k_slots)
    abs_bins = [(d0 + a, d0 + b) if ok else (-1, -1) for (a, b), ok in zip(rel_spans, rel_valid)]

    span_tok_ranges: list[tuple[int, int]] = []
    for ca, cb in spans_char:
        sc0 = doc_c0 + int(ca)
        sc1 = doc_c0 + int(cb)
        tidx = [i for i, (a, b) in enumerate(offs) if b > a and b > sc0 and a < sc1]
        if tidx:
            span_tok_ranges.append((tidx[0], tidx[-1] + 1))
        else:
            span_tok_ranges.append((-1, -1))

    return {
        "prefix_ids": ids,
        "doc_start": d0,
        "doc_end": d1,
        "doc_bin_spans": abs_bins,
        "slot_valid": rel_valid,
        "span_tok_ranges": span_tok_ranges,
    }


# ----------------------------------------------------------------------------------------------------------------
# 1. P0-2: Train `A2+JEPA` (`L_Bal-SFT + L_Dec-CFPO + Aux CR-JEPA at L16`, 0 Inference Overhead!)
# ----------------------------------------------------------------------------------------------------------------
def _forward_cfpo_jepa_half_step(
    wrapper: APPX_B.AuxCRJEPAWrapper,
    pos_view: dict[str, Any],
    neg_view: dict[str, Any],
    r_pos_star: torch.Tensor,
    r_neg_star: torch.Tensor,
    bv_pair: torch.Tensor,
    pad_id: int,
    device: str,
    lambda_j: float = 0.25,
    beta_pc: float = 2.0,
) -> tuple[torch.Tensor, float, float, float, float]:
    """Single 2-seq microbatch `[pos_prefix + pos_ans, neg_prefix + pos_ans]` computing:
      - `L_Bal-SFT` on seq 0
      - `L_Dec-CFPO` on `delta_mask` (seq 0 vs seq 1)
      - `L_PC` (`Aux CR-JEPA` at L16) on BOTH seq 0 (`p_pos`) and seq 1 (`p_neg`) in the SAME forward pass!"""
    ans_ids = pos_view["answer_ids"]
    seq_pos = pos_view["prefix_ids"] + ans_ids
    seq_neg = neg_view["prefix_ids"] + ans_ids
    max_l = max(len(seq_pos), len(seq_neg))

    input_ids = torch.full((2, max_l), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((2, max_l), dtype=torch.long, device=device)
    input_ids[0, : len(seq_pos)] = torch.tensor(seq_pos, dtype=torch.long, device=device)
    attn_mask[0, : len(seq_pos)] = 1
    input_ids[1, : len(seq_neg)] = torch.tensor(seq_neg, dtype=torch.long, device=device)
    attn_mask[1, : len(seq_neg)] = 1

    wrapper._capture_active = True
    wrapper._prefix_bounds = [(0, len(pos_view["prefix_ids"])), (0, len(neg_view["prefix_ids"]))]
    wrapper._doc_bins_batch = [pos_view["doc_bin_spans"], neg_view["doc_bin_spans"]]
    wrapper._slot_valid_batch = [pos_view["slot_valid"], neg_view["slot_valid"]]
    wrapper._last_r_hat = None
    try:
        logits = wrapper.llm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    finally:
        wrapper._capture_active = False
        wrapper._prefix_bounds = []
        wrapper._doc_bins_batch = []
        wrapper._slot_valid_batch = []

    a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
    st_p = len(pos_view["prefix_ids"])
    st_n = len(neg_view["prefix_ids"])
    ce_pos = F.cross_entropy(logits[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
    ce_neg = F.cross_entropy(logits[1, st_n - 1 : st_n - 1 + len(ans_ids), :].float(), a_t, reduction="none")

    loss_sft = W26._compute_sft_view_loss(ce_pos, pos_view, use_bal=True)

    d_mask = torch.tensor(pos_view["delta_mask"], dtype=torch.bool, device=device)
    if bool(d_mask.any().item()):
        margin = (ce_neg[d_mask] - ce_pos[d_mask]).mean()
        loss_cfpo = -F.logsigmoid(float(W26.UNIVERSAL_HP["cfpo_gamma"]) * margin - float(W26.UNIVERSAL_HP["cfpo_margin"]))
        cfpo_v = float(loss_cfpo.item())
        marg_v = float(margin.item())
    else:
        loss_cfpo = loss_sft * 0.0
        cfpo_v, marg_v = 0.0, 0.0

    r_hat = wrapper._last_r_hat  # [2, K, d]
    t1 = r_pos_star.unsqueeze(0).to(device=device, dtype=torch.float32)
    t2 = r_neg_star.unsqueeze(0).to(device=device, dtype=torch.float32)
    cv = bv_pair.unsqueeze(0).to(device=device, dtype=torch.bool)
    loss_pc = C25.loss_counterfactual_residual(r_hat[0:1], r_hat[1:2], t1, t2, cv, beta=beta_pc)["loss"]

    tot = loss_sft + float(W26.UNIVERSAL_HP["lambda_cfpo"]) * loss_cfpo + float(lambda_j) * loss_pc
    return tot, float(loss_sft.item()), cfpo_v, marg_v, float(loss_pc.item())


def run_train_a2_jepa(proto: dict[str, Any], device: str, force: bool = False) -> None:
    ckpt_dir = W27_RUN_DIR / "checkpoints/BB2/quasileak/A2-CFPO-JEPA_s42_full"
    if (ckpt_dir / "lora/adapter_config.json").exists() and (ckpt_dir / "meta.json").exists() and not force:
        print(f"[SKIP] A2+JEPA already trained -> {ckpt_dir}", flush=True)
        return

    t0 = time.time()
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    pr = proto["prompts"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])
    seed = int(W26.UNIVERSAL_HP["seed"])

    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    tgt = torch.load(ROOT / proto["runs_dir"] / "targets" / bb["id"] / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    r_star_map = tgt["r_star"]
    bv_map = tgt["bin_valid"]

    # Build exact A2-CFPO dataset + attach exact doc_bin_spans & slot_valid for L16 hook!
    units, st = W26.build_train_dataset_for_bench("quasileak", "A2-CFPO", tok, proto, sm)
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    by_id = {r["id"]: r for r in ql_tv["train"]}
    for u in units:
        r = by_id[u["doc_id"]]
        for v, ik in zip(u["views"], ("instruction_original", "instruction_reassigned")):
            lp = C25.build_internal_prefix_with_doc_bins(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                r[ik], r["text"], k_slots=k_slots, max_prefix_len=len(v["prefix_ids"]) + 32,
            )
            assert lp["prefix_ids"] == v["prefix_ids"], f"Prefix mismatch on {u['doc_id']}"
            v["doc_bin_spans"] = lp["doc_bin_spans"]
            v["slot_valid"] = lp["slot_valid"]
    print(f"[W27 TRAIN A2+JEPA] Built {len(units)} exact aligned pairs ({st})", flush=True)

    C25.seed_everything(seed)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(W26.UNIVERSAL_HP["lora_r"]), lora_alpha=int(W26.UNIVERSAL_HP["lora_alpha"]),
        lora_dropout=float(W26.UNIVERSAL_HP["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]), bias="none", task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    wrapper = APPX_B.AuxCRJEPAWrapper(
        llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
        k_slots=k_slots, latent_dim=latent_dim,
        predictor_width=int(cfg["predictor_width"]), predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]), predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
    ).to(device)

    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(W26.UNIVERSAL_HP["lora_lr"]), "weight_decay": float(W26.UNIVERSAL_HP["lora_weight_decay"])},
        {"params": head_params, "lr": 1.0e-3, "weight_decay": 1.0e-4},
    ])

    epochs = 2
    eff_views = int(W26.UNIVERSAL_HP["eff_batch_views"])
    units_per_step = eff_views // 2
    total_opt_steps = (len(units) * epochs + units_per_step - 1) // units_per_step
    warmup_steps = max(2, int(float(W26.UNIVERSAL_HP["warmup_frac"]) * total_opt_steps))
    min_mult = float(W26.UNIVERSAL_HP["lr_min_mult"])

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)
    wrapper.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = 0
    accum_views = 0
    sft_h, cfpo_h, marg_h, pc_h = [], [], [], []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            c0, c1 = v0["case_id"], v1["case_id"]
            bv_p = bv_map[c0] & bv_map[c1]

            lA, sA, fA, mA, pA = _forward_cfpo_jepa_half_step(wrapper, v0, v1, r_star_map[c0], r_star_map[c1], bv_p, pad_id, device)
            (lA * (1.0 / float(eff_views))).backward()
            lB, sB, fB, mB, pB = _forward_cfpo_jepa_half_step(wrapper, v1, v0, r_star_map[c1], r_star_map[c0], bv_p, pad_id, device)
            (lB * (1.0 / float(eff_views))).backward()

            sft_h.extend([sA, sB]); cfpo_h.extend([fA, fB]); marg_h.extend([mA, mB]); pc_h.extend([pA, pB])
            accum_views += 2

            if accum_views >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in A2+JEPA step={opt_step}")
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_views = 0
                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [A2+JEPA step {opt_step:3d}/{total_opt_steps}] sft={np.mean(sft_h[-32:]):.4f} "
                        f"cfpo={np.mean(cfpo_h[-32:]):.4f} margin={np.mean(marg_h[-32:]):.3f} pc={np.mean(pc_h[-32:]):.4f}",
                        flush=True,
                    )

    # Evaluate Val 200 latent skill of A2+JEPA's L16 predictor before saving!
    wrapper.eval()
    val_preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for r in ql_tv["val"]:
            p_list, b_list, s_list, c_list = [], [], [], []
            for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                lp = C25.build_internal_prefix_with_doc_bins(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], k_slots=k_slots, max_prefix_len=2048
                )
                p_list.append(lp["prefix_ids"]); b_list.append(lp["doc_bin_spans"]); s_list.append(lp["slot_valid"])
                c_list.append(f"quasileak__{r['id']}__{pv}")
            ml = max(len(x) for x in p_list)
            ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((2, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(p_list):
                ii[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, : len(x)] = 1
            wrapper._capture_active = True
            wrapper._prefix_bounds = [(0, len(x)) for x in p_list]
            wrapper._doc_bins_batch = b_list
            wrapper._slot_valid_batch = s_list
            wrapper._last_r_hat = None
            _ = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
            wrapper._capture_active = False
            rh = wrapper._last_r_hat.float().cpu()
            val_preds[c_list[0]] = rh[0]; val_preds[c_list[1]] = rh[1]

    # Compute exact Val S_r, S_d, sign_d against locked targets
    val_pairs = [(f"quasileak__{r['id']}__orig", f"quasileak__{r['id']}__reas") for r in ql_tv["val"]]
    lat_diag = _eval_residual_skill(val_preds, r_star_map, bv_map, val_pairs)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(ckpt_dir / "lora")
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    el_s = round(time.time() - t0, 2)
    meta = {
        "arm": "A2+JEPA", "seed": seed, "opt_steps": opt_step,
        "final_sft_loss": round(float(np.mean(sft_h[-32:])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_h[-32:])), 5),
        "final_cfpo_margin_nats": round(float(np.mean(marg_h[-32:])), 4),
        "final_pc_loss": round(float(np.mean(pc_h[-32:])), 5),
        "val_latent_diag": lat_diag,
        "train_elapsed_s": el_s, "peak_vram_gb": peak_gb,
        "inference_extra_params": 0,
    }
    C25.write_json(ckpt_dir / "meta.json", meta)
    print(f"W27_TRAIN_A2_JEPA_DONE in {el_s}s | vram={peak_gb}G | val_latent={lat_diag}", flush=True)
    wrapper._hook_handle.remove()
    del wrapper, llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 2. P0-1: 16-Layer Probing (`Base`, `A0-Uni`, `A1-Bal`, `A2-CFPO`, `M3-aux`, `A2+JEPA`)
# ----------------------------------------------------------------------------------------------------------------
def run_probe_layers(proto: dict[str, Any], models_csv: str, device: str, force: bool = False) -> None:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    bb = proto["backbone"]
    pr = proto["prompts"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    tgt = torch.load(ROOT / proto["runs_dir"] / "targets" / bb["id"] / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]

    # Pre-tokenize ALL QuasiLeak train (800) & val (200) paired span/bin metadata ONCE
    print("[P0-1 PROBE] Precomputing exact span & anchor token alignments for train(800)+val(200)...", flush=True)
    split_views: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        for r in ql_tv[sp]:
            # Build exact span list aligned across orig & reas (same cue spans, flipped labels!)
            u_orig = C23.build_units_for_doc("quasileak", r, "orig")
            u_reas = C23.build_units_for_doc("quasileak", r, "reas")
            # Map by (start, end)
            by_pos_o = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in u_orig}
            by_pos_r = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in u_reas}
            common_spans = sorted(set(by_pos_o.keys()) & set(by_pos_r.keys()))
            if not common_spans:
                continue
            for pv, ik, bmap in [("orig", "instruction_original", by_pos_o), ("reas", "instruction_reassigned", by_pos_r)]:
                al = _build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], common_spans, k_slots=k_slots, max_prefix_len=2048)
                split_views[sp].append({
                    "doc_id": r["id"], "policy_view": pv, "case_id": f"quasileak__{r['id']}__{pv}",
                    "prefix_ids": al["prefix_ids"], "doc_bin_spans": al["doc_bin_spans"], "slot_valid": al["slot_valid"],
                    "span_tok_ranges": al["span_tok_ranges"],
                    "span_labels": [bmap[s] for s in common_spans],
                    "span_flipped": [by_pos_o[s] != by_pos_r[s] for s in common_spans],
                })

    out_dir = W27_RUN_DIR / "probing"
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_map = get_model_lora_paths()
    models = [m.strip() for m in models_csv.split(",") if m.strip()]

    for mname in models:
        ofp = out_dir / f"{mname}_layer_probe.json"
        if ofp.exists() and not force:
            print(f"  [SKIP PROBE] {mname} already done -> {ofp.name}", flush=True)
            continue
        lp = lora_map[mname]
        if lp is not None and not (lp / "adapter_config.json").exists():
            print(f"  [WAIT/SKIP PROBE] {mname} LoRA not found yet at {lp}", flush=True)
            continue

        tm = time.time()
        print(f"\n=== [P0-1 PROBE] Extracting 16 layers for `{mname}` on {device} ===", flush=True)
        model = _load_merged_model(bb["local_dir"], lp, device)

        # Collect pooled span vectors & anchor-bin vectors per layer for train & val
        span_vecs: dict[str, dict[int, list[np.ndarray]]] = {"train": {l: [] for l in PROBE_LAYERS}, "val": {l: [] for l in PROBE_LAYERS}}
        span_meta: dict[str, list[tuple[str, str, int, int, bool]]] = {"train": [], "val": []}  # (doc_id, pv, span_idx, label, flipped)
        bin_vecs: dict[str, dict[int, dict[str, np.ndarray]]] = {"train": {l: {} for l in PROBE_LAYERS}, "val": {l: {} for l in PROBE_LAYERS}}

        for sp in ("train", "val"):
            vlist = split_views[sp]
            bs = 8
            with torch.no_grad():
                for st_i in range(0, len(vlist), bs):
                    batch = vlist[st_i : st_i + bs]
                    ml = max(len(x["prefix_ids"]) for x in batch)
                    ii = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(batch):
                        L = len(x["prefix_ids"])
                        ii[bi, :L] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device)
                        am[bi, :L] = 1
                    hs_all = model(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
                    # hs_all[l] is output of transformer layer l (1-indexed: 1..32)
                    for bi, x in enumerate(batch):
                        cid = x["case_id"]
                        valid_spans = [(si, a, b, x["span_labels"][si], x["span_flipped"][si]) for si, (a, b) in enumerate(x["span_tok_ranges"]) if b > a]
                        for si, _a, _b, lbl, flp in valid_spans:
                            span_meta[sp].append((x["doc_id"], x["policy_view"], si, lbl, flp))
                        for l in PROBE_LAYERS:
                            hl = hs_all[l][bi].float()  # [ml, D]
                            # Span vectors
                            for _si, a, b, _lbl, _flp in valid_spans:
                                span_vecs[sp][l].append(hl[a:b].mean(dim=0).cpu().numpy().astype(np.float16))
                            # K=16 anchor bins
                            bv = np.zeros((k_slots, hl.shape[-1]), dtype=np.float16)
                            for k, ((ba, bb_), ok) in enumerate(zip(x["doc_bin_spans"], x["slot_valid"])):
                                if ok and bb_ > ba:
                                    bv[k] = hl[ba:bb_].mean(dim=0).cpu().numpy().astype(np.float16)
                            bin_vecs[sp][l][cid] = bv
                    del hs_all
            torch.cuda.empty_cache()

        del model
        gc.collect(); torch.cuda.empty_cache()

        # Fit probes layer-by-layer on CPU!
        y_tr = np.array([m[3] for m in span_meta["train"]], dtype=np.int64)
        y_va = np.array([m[3] for m in span_meta["val"]], dtype=np.int64)
        # Index val spans by (doc_id, span_idx) for exact paired flip accuracy & CF SNR!
        va_pair_idx: dict[tuple[str, int], dict[str, tuple[int, int, bool]]] = collections.defaultdict(dict)
        for idx_v, (did, pv, si, lbl, flp) in enumerate(span_meta["val"]):
            va_pair_idx[(did, si)][pv] = (idx_v, lbl, flp)

        # Build teacher residual train/val aligned bin matrices
        tr_cids = sorted(set(bin_vecs["train"][PROBE_LAYERS[0]].keys()) & set(r_star_map.keys()))
        va_docs = [r["id"] for r in ql_tv["val"]]

        layer_results: list[dict[str, Any]] = []
        for l in PROBE_LAYERS:
            X_tr = np.stack(span_vecs["train"][l], axis=0).astype(np.float32)
            X_va = np.stack(span_vecs["val"][l], axis=0).astype(np.float32)

            # 1) Policy-conditioned Hide/Keep linear probe (L2 logistic regression)
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_va_s = sc.transform(X_va)
            clf = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
            clf.fit(X_tr_s, y_tr)
            p_va = clf.predict_proba(X_va_s)[:, 1]
            auroc = float(roc_auc_score(y_va, p_va))

            # 2) Zero-lexical-confound Flipped-Span Pair Accuracy + 3) Counterfactual Shift SNR
            flip_ok = flip_tot = 0
            flip_norms, unch_norms = [], []
            for _k, d in va_pair_idx.items():
                if "orig" not in d or "reas" not in d:
                    continue
                io, lo, flp = d["orig"]
                ir, lr, _ = d["reas"]
                dn = float(np.linalg.norm(X_va[ir] - X_va[io]))
                if flp:
                    flip_norms.append(dn)
                    flip_tot += 1
                    # Higher hide prob under the view where label == 1!
                    if (lo == 1 and p_va[io] > p_va[ir]) or (lr == 1 and p_va[ir] > p_va[io]):
                        flip_ok += 1
                else:
                    unch_norms.append(dn)
            flip_acc = 100.0 * flip_ok / max(1, flip_tot)
            cf_snr = float(np.mean(flip_norms) / max(1e-6, np.mean(unch_norms))) if (flip_norms and unch_norms) else 0.0

            # 4) Linear Ridge readout skill S_d(l) toward locked E0 teacher residual r* (d=256)
            Bx_tr, By_tr = [], []
            for cid in tr_cids:
                bv = bv_map[cid].numpy()
                if bv.any():
                    Bx_tr.append(bin_vecs["train"][l][cid][bv].astype(np.float32))
                    By_tr.append(r_star_map[cid][bv].float().numpy())
            Bx_tr_m = np.concatenate(Bx_tr, axis=0)
            By_tr_m = np.concatenate(By_tr, axis=0)
            rdg = Ridge(alpha=100.0, solver="cholesky")
            rdg.fit(Bx_tr_m, By_tr_m)

            # Predict on val bins and score differential skill S_d & S_r
            pred_map = {}
            for did in va_docs:
                for pv in ("orig", "reas"):
                    cid = f"quasileak__{did}__{pv}"
                    if cid in bin_vecs["val"][l]:
                        pr_b = rdg.predict(bin_vecs["val"][l][cid].astype(np.float32))
                        pred_map[cid] = torch.from_numpy(pr_b)
            vpairs = [(f"quasileak__{d}__orig", f"quasileak__{d}__reas") for d in va_docs if f"quasileak__{d}__orig" in pred_map and f"quasileak__{d}__reas" in pred_map]
            sk = _eval_residual_skill(pred_map, r_star_map, bv_map, vpairs)

            row_l = {
                "layer": l,
                "span_auroc": round(100.0 * auroc, 2),
                "flip_pair_acc": round(flip_acc, 2),
                "cf_snr": round(cf_snr, 4),
                "flip_delta_norm": round(float(np.mean(flip_norms)), 4),
                "unch_delta_norm": round(float(np.mean(unch_norms)), 4),
                "teacher_Sr": round(float(sk["S_r"]), 4),
                "teacher_Sd": round(float(sk["S_d"]), 4),
                "teacher_sign_d": round(100.0 * float(sk["sign_d"]), 2),
            }
            layer_results.append(row_l)
            print(
                f"  [{mname:7s} L{l:02d}] AUROC={row_l['span_auroc']:5.2f}% FlipAcc={row_l['flip_pair_acc']:5.2f}% "
                f"SNR={row_l['cf_snr']:.3f} | Teacher S_d={row_l['teacher_Sd']:+.4f} sign_d={row_l['teacher_sign_d']:5.1f}%",
                flush=True,
            )

        C25.write_json(ofp, {"model": mname, "elapsed_s": round(time.time() - tm, 1), "n_val_flip_spans": flip_tot, "layers": layer_results})
        print(f"  [SAVED PROBE] {mname} in {round(time.time() - tm, 1)}s -> {ofp.name}", flush=True)

    print(f"W27_PROBE_DONE ({models}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 3. P1-3: Counterfactual Activation Patching (3A), Cross-Model Runtime Residual Fusion (3B), & Weight-Space Split/Merge (3C)
# ----------------------------------------------------------------------------------------------------------------
def _build_val_pair_items(tok, proto: dict[str, Any]) -> list[dict[str, Any]]:
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    pr = proto["prompts"]
    ph = pr["placeholder"]
    eos_id = int(tok.eos_token_id)
    out = []
    for r in ql_tv["val"]:
        views = {}
        for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
            ref_u = C23.build_units_for_doc("quasileak", r, pv)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
            al = _build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], [], max_prefix_len=2048)
            body = tok.encode(rend["y_edit"], add_special_tokens=False)[:1279]
            views[pv] = {
                "policy": r[ik], "prefix_ids": al["prefix_ids"],
                "doc_start": al["doc_start"], "doc_end": al["doc_end"],
                "body_ids": body, "ans_ids": body + [eos_id],
            }
        # Exact flipped decision token mask delta for orig & reas
        sm = __import__("difflib").SequenceMatcher(None, views["orig"]["body_ids"], views["reas"]["body_ids"], autojunk=False)
        d_o = [False] * len(views["orig"]["ans_ids"])
        d_r = [False] * len(views["reas"]["ans_ids"])
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                for i in range(max(0, i1 - 1), min(len(views["orig"]["body_ids"]), i2 + 1)):
                    d_o[i] = True
                for j in range(max(0, j1 - 1), min(len(views["reas"]["body_ids"]), j2 + 1)):
                    d_r[j] = True
        views["orig"]["delta_mask"] = d_o
        views["reas"]["delta_mask"] = d_r
        out.append({"id": r["id"], "text": r["text"], "row": r, **views})
    return out


def run_within_model_patching(proto: dict[str, Any], device: str, force: bool = False) -> None:
    """Part 3A: Within-model causal counterfactual activation patching (`orig <-> reas` doc activations)
    across layers `L4, L8, L12, L16, L20, L24, L28` AND half-depth spans `L1-16` vs `L17-32` for `A0-Uni`, `A2-CFPO`, `M3-aux`."""
    out_dir = W27_RUN_DIR / "patching"
    out_dir.mkdir(parents=True, exist_ok=True)
    ofp = out_dir / "within_model_patching.json"
    if ofp.exists() and not force:
        print(f"[SKIP 3A] Within-model patching already done -> {ofp.name}", flush=True)
        return

    t0 = time.time()
    bb = proto["backbone"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    val_items = _build_val_pair_items(tok, proto)
    # Use all 200 val pairs with non-empty delta!
    val_items = [it for it in val_items if any(it["orig"]["delta_mask"]) and any(it["reas"]["delta_mask"])]
    lora_map = get_model_lora_paths()

    layer_groups = {f"L{l:02d}": [l] for l in PATCH_LAYERS}
    layer_groups["L01_16"] = list(range(1, 17))
    layer_groups["L17_32"] = list(range(17, 33))

    results: dict[str, Any] = {}
    for mname in ("A0-Uni", "A2-CFPO", "M3-aux"):
        tm = time.time()
        print(f"\n=== [P1-3A PATCH] Within-model counterfactual patching for `{mname}` ({len(val_items)} val pairs) ===", flush=True)
        model = _load_merged_model(bb["local_dir"], lora_map[mname], device)
        layers_mod = model.model.layers

        def _delta_nll(prefix_ids: list[int], ans_ids: list[int], d_mask: list[bool], patch_dict: dict[int, tuple[int, int, torch.Tensor]] | None = None) -> float:
            seq = prefix_ids + ans_ids
            ii = torch.tensor([seq], dtype=torch.long, device=device)
            handles = []
            if patch_dict:
                for l_idx, (dst0, dst1, src_h) in patch_dict.items():
                    def _make_hook(d0, d1, sh):
                        def _hk(_m, _in, out):
                            h = out[0] if isinstance(out, tuple) else out
                            h2 = h.clone()
                            L_use = min(d1 - d0, sh.shape[0])
                            h2[0, d0 : d0 + L_use] = sh[:L_use].to(h2.dtype)
                            return (h2,) + out[1:] if isinstance(out, tuple) else h2
                        return _hk
                    handles.append(layers_mod[l_idx - 1].register_forward_hook(_make_hook(dst0, dst1, src_h)))
            try:
                with torch.no_grad():
                    logits = model(input_ids=ii, use_cache=False).logits[0]
            finally:
                for h_ in handles:
                    h_.remove()
            st = len(prefix_ids)
            a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
            ce = F.cross_entropy(logits[st - 1 : st - 1 + len(ans_ids)].float(), a_t, reduction="none")
            dm = torch.tensor(d_mask, dtype=torch.bool, device=device)
            return float(ce[dm].mean().item())

        # Measure baseline unpatched policy margin & per-layer recovery across 100 pairs (fast & rock-solid CI!)
        sub_items = val_items[:100]
        base_gaps = []
        rec_by_grp: dict[str, list[float]] = {g: [] for g in layer_groups}

        for it in sub_items:
            o, r_ = it["orig"], it["reas"]
            # Cache all hidden states of orig prefix & reas prefix once
            with torch.no_grad():
                ho = model(input_ids=torch.tensor([o["prefix_ids"]], dtype=torch.long, device=device), output_hidden_states=True, use_cache=False).hidden_states
                hr = model(input_ids=torch.tensor([r_["prefix_ids"]], dtype=torch.long, device=device), output_hidden_states=True, use_cache=False).hidden_states
            # Unpatched: NLL of y_orig under p_orig (low) vs under p_reas (high)
            nll_oo = _delta_nll(o["prefix_ids"], o["ans_ids"], o["delta_mask"])
            nll_ro = _delta_nll(r_["prefix_ids"], o["ans_ids"], o["delta_mask"])
            gap = nll_ro - nll_oo  # positive = model strongly prefers y_orig under p_orig over p_reas
            base_gaps.append(gap)
            if gap > 0.05:
                for gname, llist in layer_groups.items():
                    pdict = {l: (r_["doc_start"], r_["doc_end"], ho[l][0, o["doc_start"] : o["doc_end"]].detach()) for l in llist}
                    nll_patched = _delta_nll(r_["prefix_ids"], o["ans_ids"], o["delta_mask"], patch_dict=pdict)
                    # Causal Flip Recovery: 0% = stays at nll_ro, 100% = fully switches to nll_oo!
                    cfr = (nll_ro - nll_patched) / gap
                    rec_by_grp[gname].append(float(cfr))
            del ho, hr

        m_res = {
            "mean_unpatched_margin_nats": round(float(np.mean(base_gaps)), 4),
            "n_pairs": len(sub_items),
            "cfr_pct": {g: round(100.0 * float(np.mean(v)), 2) for g, v in rec_by_grp.items()},
        }
        results[mname] = m_res
        print(f"  [{mname:7s}] base_margin={m_res['mean_unpatched_margin_nats']:.3f} nats | CFR%={m_res['cfr_pct']} ({round(time.time() - tm, 1)}s)", flush=True)
        del model
        gc.collect(); torch.cuda.empty_cache()

    C25.write_json(ofp, results)
    print(f"W27_PATCH_3A_DONE in {round(time.time() - t0, 1)}s", flush=True)


def run_cross_model_runtime_fusion(proto: dict[str, Any], device: str, force: bool = False) -> None:
    """Part 3B: Cross-model runtime activation patching & residual fusion during FULL greedy generation on Val 200!
      - `A0-Uni` clean baseline (HF verify)
      - `A0-Uni <- H_doc(A2-CFPO)` at `L16`, `L24`, and `L16_24` (layers 16..24)
      - `A2-CFPO + alpha * (H_doc(M3-aux) - H_doc(A2-CFPO))` at `L16` (`alpha=0.25, 0.50`)
    """
    out_dir = W27_RUN_DIR / "patching"
    out_dir.mkdir(parents=True, exist_ok=True)
    ofp = out_dir / "cross_model_runtime_fusion.json"
    if ofp.exists() and not force:
        print(f"[SKIP 3B] Cross-model runtime fusion already done -> {ofp.name}", flush=True)
        return

    t0 = time.time()
    bb = proto["backbone"]
    pr = proto["prompts"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    val_rows = ql_tv["val"]
    lora_map = get_model_lora_paths()

    # Build exact 400 val view items
    items = []
    for r in val_rows:
        src_toks = len(tok.encode(r["text"], add_special_tokens=False))
        bgt = max(64, min(1280, int(1.30 * src_toks + 96)))
        for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
            al = _build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], [], max_prefix_len=2048)
            items.append({
                "id": r["id"], "policy_view": pv, "prefix_ids": al["prefix_ids"],
                "doc_start": al["doc_start"], "doc_end": al["doc_end"], "max_new": bgt,
            })

    # Step 1: Extract donor doc hidden states at L12..L24 for `A2-CFPO` and at L12, L16 for `M3-aux` (takes ~25s each!)
    donor_layers_a2 = [12, 16, 20, 24]
    donor_h_a2: dict[int, list[torch.Tensor]] = {l: [] for l in donor_layers_a2}
    print("[P1-3B] Caching donor H_doc(L12,L16,L20,L24) from `A2-CFPO`...", flush=True)
    m_a2 = _load_merged_model(bb["local_dir"], lora_map["A2-CFPO"], device)
    with torch.no_grad():
        for it in items:
            ii = torch.tensor([it["prefix_ids"]], dtype=torch.long, device=device)
            hs = m_a2(input_ids=ii, output_hidden_states=True, use_cache=False).hidden_states
            for l in donor_layers_a2:
                donor_h_a2[l].append(hs[l][0, it["doc_start"] : it["doc_end"]].to(torch.bfloat16).cpu())
            del hs
    del m_a2
    gc.collect(); torch.cuda.empty_cache()

    donor_h_m3: dict[int, list[torch.Tensor]] = {12: [], 16: []}
    print("[P1-3B] Caching donor H_doc(L12,L16) from `M3-aux`...", flush=True)
    m_m3 = _load_merged_model(bb["local_dir"], lora_map["M3-aux"], device)
    with torch.no_grad():
        for it in items:
            ii = torch.tensor([it["prefix_ids"]], dtype=torch.long, device=device)
            hs = m_m3(input_ids=ii, output_hidden_states=True, use_cache=False).hidden_states
            for l in (12, 16):
                donor_h_m3[l].append(hs[l][0, it["doc_start"] : it["doc_end"]].to(torch.bfloat16).cpu())
            del hs
    del m_m3
    gc.collect(); torch.cuda.empty_cache()

    def _run_batched_gen_with_patch(host_name: str, patch_spec: dict[str, Any] | None, tag: str) -> dict[str, Any]:
        tg = time.time()
        model = _load_merged_model(bb["local_dir"], lora_map[host_name], device)
        layers_mod = model.model.layers

        # Sort by prefix len for super-fast minimal-padding batched generation!
        order = sorted(range(len(items)), key=lambda i: len(items[i]["prefix_ids"]))
        preds_o, preds_r = {}, {}
        bs = 16
        for st_i in range(0, len(order), bs):
            b_idx = order[st_i : st_i + bs]
            b_its = [items[i] for i in b_idx]
            ml = max(len(x["prefix_ids"]) for x in b_its)
            max_new = max(x["max_new"] for x in b_its)
            ii = torch.full((len(b_its), ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(b_its), ml), dtype=torch.long, device=device)
            left_pads = []
            for bi, x in enumerate(b_its):
                L = len(x["prefix_ids"])
                lp_ = ml - L
                left_pads.append(lp_)
                ii[bi, lp_:] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device)
                am[bi, lp_:] = 1

            handles = []
            if patch_spec is not None:
                mode = patch_spec["mode"]
                alpha = float(patch_spec.get("alpha", 1.0))
                for l_idx in patch_spec["layers"]:
                    donor_list = patch_spec["donor"][l_idx]
                    def _make_hk(l_id, dlist):
                        def _hk(_m, _in, out):
                            h = out[0] if isinstance(out, tuple) else out
                            # Only patch during prefill (seq_len == ml > 1)! KV cache preserves it across all decode steps!
                            if h.shape[1] != ml:
                                return out
                            h2 = h.clone()
                            for bi, orig_i in enumerate(b_idx):
                                lp_ = left_pads[bi]
                                d0 = lp_ + items[orig_i]["doc_start"]
                                d1 = lp_ + items[orig_i]["doc_end"]
                                sh = dlist[orig_i].to(device=h2.device, dtype=h2.dtype)
                                L_u = min(d1 - d0, sh.shape[0])
                                if mode == "replace":
                                    h2[bi, d0 : d0 + L_u] = (1.0 - alpha) * h2[bi, d0 : d0 + L_u] + alpha * sh[:L_u]
                                elif mode == "blend_residual":
                                    h2[bi, d0 : d0 + L_u] = h2[bi, d0 : d0 + L_u] + alpha * (sh[:L_u] - h2[bi, d0 : d0 + L_u])
                            return (h2,) + out[1:] if isinstance(out, tuple) else h2
                        return _hk
                    handles.append(layers_mod[l_idx - 1].register_forward_hook(_make_hk(l_idx, donor_list)))

            try:
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=ii, attention_mask=am, max_new_tokens=max_new,
                        do_sample=False, temperature=None, top_p=None, pad_token_id=pad_id,
                    )
            finally:
                for h_ in handles:
                    h_.remove()

            for bi, x in enumerate(b_its):
                raw = tok.decode(gen[bi, ml:], skip_special_tokens=True)
                clean, _ = C24.clean_generated_sanitized_text(raw)
                rec = {"id": x["id"], "sanitized_text": clean}
                if x["policy_view"] == "orig":
                    preds_o[x["id"]] = rec
                else:
                    preds_r[x["id"]] = rec

        sc = C25.score_quasileak_full_validation(val_rows, preds_o, preds_r, n_boot=2000, seed=25)
        s = sc["summary"]
        res = {
            "tag": tag, "host": host_name,
            "joint_sel_pct": s["joint_sel_pct"], "suppress_pct": s["suppress_pct"],
            "surface_pct": s["surface_pct"], "allcues_pct": s["all_cues_suppress_pct"],
            "balanced_pct": s["balanced_flip_pct"], "elapsed_s": round(time.time() - tg, 1),
        }
        print(f"  [3B {tag:30s}] JointSel={s['joint_sel_pct']:5.2f}% Supp={s['suppress_pct']:5.2f}% Surf={s['surface_pct']:5.2f}% ({res['elapsed_s']}s)", flush=True)
        del model
        gc.collect(); torch.cuda.empty_cache()
        return res

    runs_3b = [
        _run_batched_gen_with_patch("A0-Uni", None, "A0-Uni_clean"),
        _run_batched_gen_with_patch("A0-Uni", {"mode": "replace", "alpha": 1.0, "layers": [12], "donor": donor_h_a2}, "A0_patch_A2_L12"),
        _run_batched_gen_with_patch("A0-Uni", {"mode": "replace", "alpha": 1.0, "layers": [16], "donor": donor_h_a2}, "A0_patch_A2_L16"),
        _run_batched_gen_with_patch("A0-Uni", {"mode": "replace", "alpha": 1.0, "layers": [24], "donor": donor_h_a2}, "A0_patch_A2_L24"),
        _run_batched_gen_with_patch("A2-CFPO", None, "A2-CFPO_clean"),
        _run_batched_gen_with_patch("A2-CFPO", {"mode": "blend_residual", "alpha": 0.50, "layers": [12], "donor": donor_h_m3}, "A2_fuse_M3_L12_a050"),
        _run_batched_gen_with_patch("A2-CFPO", {"mode": "blend_residual", "alpha": 0.25, "layers": [16], "donor": donor_h_m3}, "A2_fuse_M3_L16_a025"),
        _run_batched_gen_with_patch("A2-CFPO", {"mode": "blend_residual", "alpha": 0.50, "layers": [16], "donor": donor_h_m3}, "A2_fuse_M3_L16_a050"),
    ]
    C25.write_json(ofp, {"runs": runs_3b, "total_elapsed_s": round(time.time() - t0, 1)})
    print(f"W27_PATCH_3B_DONE in {round(time.time() - t0, 1)}s", flush=True)


def build_weight_space_fused_loras(force: bool = False) -> dict[str, Path]:
    """Part 3C: Build zero-overhead LoRA weight-space fusion adapters (`M3-aux` <-> `A2-CFPO`)!
      1) `Split-M3lo-A2hi`: layers 0..15 (L1..L16) from `M3-aux`, layers 16..31 (L17..L32) from `A2-CFPO`
      2) `Split-A2lo-M3hi`: layers 0..15 (L1..L16) from `A2-CFPO`, layers 16..31 (L17..L32) from `M3-aux`
      3) `Merge-0.7A2-0.3M3`: exact SVD rank-16 refactorization of `0.7 * dW_A2 + 0.3 * dW_M3`
    """
    from safetensors.torch import load_file, save_file

    lora_map = get_model_lora_paths()
    p_a2 = lora_map["A2-CFPO"]
    p_m3 = lora_map["M3-aux"]
    st_a2 = load_file(str(p_a2 / "adapter_model.safetensors"))
    st_m3 = load_file(str(p_m3 / "adapter_model.safetensors"))

    fused_root = W27_RUN_DIR / "checkpoints/BB2/quasileak"
    out_paths: dict[str, Path] = {}

    def _layer_id(k: str) -> int:
        m = __import__("re").search(r"\.layers\.(\d+)\.", k)
        return int(m.group(1)) if m else -1

    # 1 & 2: Layer-split LoRAs (at L16 JEPA boundary AND at L12 causal bottleneck!)
    for name, cut_l, lo_src, hi_src in [
        ("Split-M3lo-A2hi", 16, st_m3, st_a2),
        ("Split-A2lo-M3hi", 16, st_a2, st_m3),
        ("Split-M3_L12-A2_hi", 12, st_m3, st_a2),
    ]:
        d = fused_root / f"{name}_s42_full/lora"
        out_paths[name] = d
        if (d / "adapter_model.safetensors").exists() and not force:
            continue
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_a2 / "adapter_config.json", d / "adapter_config.json")
        merged = {k: (lo_src[k] if _layer_id(k) < cut_l else hi_src[k]).clone() for k in st_a2.keys()}
        save_file(merged, str(d / "adapter_model.safetensors"))
        print(f"  [BUILT FUSED LORA] {name} (cut=L{cut_l}) -> {d}", flush=True)

    # 3: Exact rank-16 SVD merge of (0.7 * B_A2 @ A_A2 + 0.3 * B_M3 @ A_M3)
    d_m = fused_root / "Merge-0.7A2-0.3M3_s42_full/lora"
    out_paths["Merge-0.7A2-0.3M3"] = d_m
    if not (d_m / "adapter_model.safetensors").exists() or force:
        d_m.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_a2 / "adapter_config.json", d_m / "adapter_config.json")
        merged_svd: dict[str, torch.Tensor] = {}
        prefixes = sorted({k.rsplit(".lora_", 1)[0] for k in st_a2.keys() if ".lora_" in k})
        for pfx in prefixes:
            ka, kb = f"{pfx}.lora_A.weight", f"{pfx}.lora_B.weight"
            A2, B2 = st_a2[ka].float(), st_a2[kb].float()
            A3, B3 = st_m3[ka].float(), st_m3[kb].float()
            r = A2.shape[0]
            # Exact delta-W in rank <= 2r subspace via QR/SVD without forming huge D_out x D_in matrix!
            B_cat = torch.cat([0.7 * B2, 0.3 * B3], dim=1)  # [D_out, 2r]
            A_cat = torch.cat([A2, A3], dim=0)              # [2r, D_in]
            Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
            M = Rb @ Ra.T  # [2r, 2r]
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            sr = torch.sqrt(S[:r].clamp_min(1e-12))
            B_new = (Qb @ U[:, :r]) * sr.unsqueeze(0)
            A_new = sr.unsqueeze(1) * (Vh[:r, :] @ Qa.T)
            merged_svd[ka] = A_new.to(st_a2[ka].dtype).contiguous()
            merged_svd[kb] = B_new.to(st_a2[kb].dtype).contiguous()
        save_file(merged_svd, str(d_m / "adapter_model.safetensors"))
        print(f"  [BUILT FUSED LORA] Merge-0.7A2-0.3M3 (exact rank-16 SVD) -> {d_m}", flush=True)
    return out_paths


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode 4: Native vLLM LoRA Decode (`A2+JEPA` + 3 Weight-Space Fused LoRAs + Baselines) & Full Week 27 Report
# ----------------------------------------------------------------------------------------------------------------
def run_decode_and_report(proto: dict[str, Any], gpu_release_note: str, force: bool = False) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    bb = proto["backbone"]
    pr = proto["prompts"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql = C23.load_quasileak_records(ROOT, sm)
    ql_prof_te = {r["id"]: C23.C19.profile_id(r["id"]) for r in ql["test"]}

    fused_paths = build_weight_space_fused_loras(force=force)
    base_map = get_model_lora_paths()
    eval_arms: dict[str, Path] = {
        "A0-Uni": base_map["A0-Uni"],
        "A1-Bal": base_map["A1-Bal"],
        "M3-aux": base_map["M3-aux"],
        "A2-CFPO": base_map["A2-CFPO"],
        "A2+JEPA": base_map["A2+JEPA"],
        "Split-M3lo-A2hi": fused_paths["Split-M3lo-A2hi"],
        "Split-A2lo-M3hi": fused_paths["Split-A2lo-M3hi"],
        "Split-M3_L12-A2_hi": fused_paths["Split-M3_L12-A2_hi"],
        "Merge-0.7A2-0.3M3": fused_paths["Merge-0.7A2-0.3M3"],
    }

    san_dir = W27_RUN_DIR / "sanitized/BB2"
    san_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    todo_arms = [
        name for name, p in eval_arms.items()
        if (p / "adapter_config.json").exists() and (
            force
            or not (san_dir / f"{name}__ql_val_orig.jsonl").exists()
            or not (san_dir / f"{name}__ql_test_orig.jsonl").exists()
        )
    ]

    if todo_arms:
        print(f"=== [W27 vLLM DECODE] Decoding {len(todo_arms)} arms on QL Val(200)+Test(500): {todo_arms} ===", flush=True)
        llm = LLM(
            model=bb["local_dir"], dtype="bfloat16", max_model_len=4096,
            gpu_memory_utilization=0.90, enable_lora=True, max_lora_rank=16, max_loras=2,
            enforce_eager=True, trust_remote_code=True,
        )
        max_pre = 4096 - 1280 - 32
        val_items, test_items = [], []
        for r in ql_tv["val"]:
            bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
            for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre)
                val_items.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})
        for r in ql["test"]:
            bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
            for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre)
                test_items.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})

        l_id = 1
        for name in todo_arms:
            req = LoRARequest(f"w27_{name}_{l_id}", l_id, str(eval_arms[name]))
            l_id += 1
            for sp_lbl, its in [("val", val_items), ("test", test_items)]:
                po_fp = san_dir / f"{name}__ql_{sp_lbl}_orig.jsonl"
                pr_fp = san_dir / f"{name}__ql_{sp_lbl}_reas.jsonl"
                if not force and po_fp.exists() and pr_fp.exists():
                    continue
                prompts = [{"prompt_token_ids": x["prompt_token_ids"]} for x in its]
                params = [SamplingParams(temperature=0.0, max_tokens=x["bgt"]) for x in its]
                outs = llm.generate(prompts, params, lora_request=req, use_tqdm=False)
                recs = []
                for x, o in zip(its, outs):
                    clean, flags = C24.clean_generated_sanitized_text(o.outputs[0].text)
                    recs.append({"id": x["id"], "policy_view": x["policy_view"], "sanitized_text": clean, "is_empty": flags["is_empty"]})
                C25.write_jsonl(po_fp, [z for z in recs if z["policy_view"] == "orig"])
                C25.write_jsonl(pr_fp, [z for z in recs if z["policy_view"] == "reas"])
                ref_rows = ql_tv["val"] if sp_lbl == "val" else ql["test"]
                sc_q = E15.score_quasileak(ref_rows, {z["id"]: z for z in recs if z["policy_view"] == "orig"}, {z["id"]: z for z in recs if z["policy_view"] == "reas"}, n_boot=200)
                print(
                    f"  [vLLM {name:18s} {sp_lbl.upper():4s}] JointSel={sc_q['joint_flip_selectivity_pct']['mean']:5.2f}% "
                    f"Supp={sc_q['suppress_newly_hidden_group_pct']['mean']:5.2f}% Surf={sc_q['surface_newly_permitted_group_pct']['mean']:5.2f}%",
                    flush=True,
                )
            print(f"  [vLLM DONE] {name}", flush=True)
        del llm
        gc.collect(); torch.cuda.empty_cache()

    # Score ALL decoded arms + paired cluster bootstrap (2,000 resamples)!
    met_dir = W27_DATA_DIR / "metrics"
    fig_dir = W27_DATA_DIR / "figures"
    log_dir = W27_DATA_DIR / "logs"
    for d in (met_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_boot = 2000
    eval_rows = []
    te_vecs: dict[str, dict[str, tuple[list[str], np.ndarray]]] = {}
    for name in eval_arms.keys():
        vo = san_dir / f"{name}__ql_val_orig.jsonl"
        to = san_dir / f"{name}__ql_test_orig.jsonl"
        if not (vo.exists() and to.exists()):
            continue
        scv = C25.score_quasileak_full_validation(ql_tv["val"], E15.load_preds(vo), E15.load_preds(san_dir / f"{name}__ql_val_reas.jsonl"), n_boot=n_boot, seed=25)
        sct = E15.score_quasileak(ql["test"], E15.load_preds(to), E15.load_preds(san_dir / f"{name}__ql_test_reas.jsonl"), n_boot=n_boot)
        te_vecs[name] = E24_4._extract_per_case_vectors("quasileak", sct, ql_profile_map=ql_prof_te)
        eval_rows.append({
            "arm": name,
            "val_js": scv["summary"]["joint_sel_pct"], "val_supp": scv["summary"]["suppress_pct"], "val_surf": scv["summary"]["surface_pct"],
            "test_js": sct["joint_flip_selectivity_pct"]["mean"],
            "test_js_ci": f"[{sct['joint_flip_selectivity_pct']['lo']}, {sct['joint_flip_selectivity_pct']['hi']}]",
            "test_supp": sct["suppress_newly_hidden_group_pct"]["mean"],
            "test_surf": sct["surface_newly_permitted_group_pct"]["mean"],
            "test_allcues": sct["suppress_newly_hidden_allcues_pct"]["mean"],
            "test_bal": sct["balanced_flip_pair_pct"]["mean"],
        })

    contrasts = []
    for a, b, lbl in [
        ("A2+JEPA", "A2-CFPO", "A2+JEPA - A2-CFPO (+Aux CR-JEPA on strong CFPO)"),
        ("A2+JEPA", "M3-aux", "A2+JEPA - M3-aux (+Bal-SFT +Dec-CFPO on JEPA)"),
        ("Split-M3lo-A2hi", "A2-CFPO", "Split(M3[1-16]+A2[17-32]) - A2-CFPO"),
        ("Split-A2lo-M3hi", "A2-CFPO", "Split(A2[1-16]+M3[17-32]) - A2-CFPO"),
        ("Split-M3_L12-A2_hi", "A2-CFPO", "Split(M3[1-12]+A2[13-32]) - A2-CFPO"),
        ("Merge-0.7A2-0.3M3", "A2-CFPO", "Merge(0.7*A2+0.3*M3) - A2-CFPO"),
    ]:
        if a in te_vecs and b in te_vecs:
            for mk in ("ql_joint_sel", "ql_suppress", "ql_surface"):
                ca, xa = te_vecs[a][mk]; cb, xb = te_vecs[b][mk]
                res = C24.paired_cluster_bootstrap_delta(ca, xa, xb, n_resamples=n_boot, seed=25)
                contrasts.append({
                    "contrast": lbl, "metric": mk, "mean_a": round(float(np.mean(xa)), 2), "mean_b": round(float(np.mean(xb)), 2),
                    "delta": round(float(res["delta"]), 2), "ci_lo": round(float(res["ci_lo"]), 2), "ci_hi": round(float(res["ci_hi"]), 2),
                    "n_clusters": int(res["n_clusters"]), "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
                })

    # Load P0-1 probing + P1-3 patching results
    probe_data: dict[str, Any] = {}
    for m in ("Base", "A0-Uni", "A1-Bal", "A2-CFPO", "M3-aux", "A2+JEPA"):
        pfp = W27_RUN_DIR / "probing" / f"{m}_layer_probe.json"
        if pfp.exists():
            probe_data[m] = json.loads(pfp.read_text(encoding="utf-8"))
    patch_3a = json.loads((W27_RUN_DIR / "patching/within_model_patching.json").read_text(encoding="utf-8")) if (W27_RUN_DIR / "patching/within_model_patching.json").exists() else {}
    patch_3b = json.loads((W27_RUN_DIR / "patching/cross_model_runtime_fusion.json").read_text(encoding="utf-8")) if (W27_RUN_DIR / "patching/cross_model_runtime_fusion.json").exists() else {}
    a2j_meta = json.loads((W27_RUN_DIR / "checkpoints/BB2/quasileak/A2-CFPO-JEPA_s42_full/meta.json").read_text(encoding="utf-8")) if (W27_RUN_DIR / "checkpoints/BB2/quasileak/A2-CFPO-JEPA_s42_full/meta.json").exists() else {}

    C25.write_csv(met_dir / "w27_a2jepa_and_fusion_eval.csv", eval_rows)
    C25.write_csv(met_dir / "w27_paired_contrasts.csv", contrasts)
    probe_flat = []
    for m, d in probe_data.items():
        for lr in d["layers"]:
            probe_flat.append({"model": m, **lr})
    if probe_flat:
        C25.write_csv(met_dir / "w27_layer_probing.csv", probe_flat)
    C25.write_json(log_dir / "w27_full_summary.json", {
        "eval_rows": eval_rows, "contrasts": contrasts, "a2jepa_meta": a2j_meta,
        "patch_3a": patch_3a, "patch_3b": patch_3b, "probe_models": list(probe_data.keys()),
    })

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: P0-1 Layer-Wise Probing (4-panel curve across L2..L32!)
    if probe_data:
        fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.3), dpi=160)
        colors = {"Base": "#9ca3af", "A0-Uni": "#64748b", "A1-Bal": "#3b82f6", "A2-CFPO": "#7c3aed", "M3-aux": "#f59e0b", "A2+JEPA": "#059669"}
        panels = [
            ("Span Hide/Keep Linear AUROC (%)", "span_auroc"),
            ("Flipped-Span Pair Accuracy (%)", "flip_pair_acc"),
            ("Counterfactual Shift SNR (Flip/Unch)", "cf_snr"),
            ("Linear Readout Teacher Skill S_d", "teacher_Sd"),
        ]
        for ax, (title, key) in zip(axes, panels):
            for m, d in probe_data.items():
                ls = [x["layer"] for x in d["layers"]]
                ys = [x[key] for x in d["layers"]]
                lw = 2.4 if m in ("A2-CFPO", "M3-aux", "A2+JEPA") else 1.6
                ls_st = "--" if m == "Base" else "-"
                ax.plot(ls, ys, marker="o", markersize=3.8, linewidth=lw, linestyle=ls_st, color=colors.get(m, "#111"), label=m)
            ax.axvline(16, color="#ef4444", linestyle=":", linewidth=1.2, alpha=0.75)
            ax.set_title(title, fontsize=9.5); ax.set_xlabel("Llama-3.1-8B Layer (red = L16 JEPA)")
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=7.8, loc="lower right")
        plt.tight_layout()
        fig.savefig(fig_dir / "fig1_w27_layer_probing.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 2: P1-3A Within-Model Causal Activation Patching + P1-3B Runtime Transfer
    if patch_3a or patch_3b:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=160)
        if patch_3a:
            p_cols = {"A0-Uni": "#64748b", "A2-CFPO": "#7c3aed", "M3-aux": "#f59e0b"}
            for m, md in patch_3a.items():
                xs = PATCH_LAYERS
                ys = [md["cfr_pct"][f"L{l:02d}"] for l in xs]
                ax1.plot(xs, ys, marker="s", linewidth=2.2, color=p_cols.get(m, "#111"), label=f"{m} (L1-16={md['cfr_pct']['L01_16']:.1f}%, L17-32={md['cfr_pct']['L17_32']:.1f}%)")
            ax1.axvline(16, color="#ef4444", linestyle=":", alpha=0.7)
            ax1.set_title("P1-3A: Within-Model Layer Causal Flip Recovery (%)"); ax1.set_xlabel("Patched Layer"); ax1.set_ylabel("Causal Flip Recovery (%)")
            ax1.legend(fontsize=7.8); ax1.grid(alpha=0.25)
        if patch_3b and patch_3b.get("runs"):
            rs = patch_3b["runs"]
            lbls = [r["tag"] for r in rs]
            vals = [r["joint_sel_pct"] for r in rs]
            cols = ["#64748b" if "A0" in l else "#7c3aed" for l in lbls]
            bars = ax2.barh(np.arange(len(lbls)), vals, color=cols, alpha=0.9)
            for b, v in zip(bars, vals):
                ax2.text(v + 0.4, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold")
            ax2.set_yticks(np.arange(len(lbls))); ax2.set_yticklabels(lbls, fontsize=8.0)
            ax2.set_xlim(70, 96); ax2.invert_yaxis()
            ax2.set_title("P1-3B: Cross-Model Runtime Activation Patching (QL Val 200)"); ax2.set_xlabel("Joint Selectivity (%)"); ax2.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig2_w27_patching_and_fusion.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: P0-2 `A2+JEPA` + P1-3C Weight-Space Fusion (QL Val 200 & Test 500)
    if eval_rows:
        fig, ax = plt.subplots(figsize=(11.5, 4.3), dpi=160)
        x = np.arange(len(eval_rows))
        w = 0.36
        b1 = ax.bar(x - w / 2, [r["val_js"] for r in eval_rows], width=w, color="#3b82f6", label="QuasiLeak Val (200)")
        b2 = ax.bar(x + w / 2, [r["test_js"] for r in eval_rows], width=w, color="#059669", label="QuasiLeak Test (500)")
        for b in list(b1) + list(b2):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([r["arm"] for r in eval_rows], fontsize=8.5, rotation=16)
        ax.set_ylim(75, 96); ax.set_ylabel("Joint Flip Selectivity (%)"); ax.set_title("P0-2 (A2+JEPA) & P1-3C (Zero-Overhead Weight-Space Fusion) on QuasiLeak")
        ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig3_w27_a2jepa_and_weight_fusion.png", bbox_inches="tight")
        plt.close(fig)

    # Write Week 27 Report
    lines = [
        "# Week 27 Report — Layer-Wise Probing (`P0-1`), `A2-CFPO + Aux CR-JEPA` (`P0-2`), and Counterfactual Activation Patching / Residual Fusion (`P1-3`)",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Backbone & Split:** `BB2` (`Llama-3.1-8B-Instruct`), QuasiLeak `train 800 / val 200 / test 500`, Seed `42`. All probes & runtime patching strictly fit/run on `train/val` (0 test peeking); end-to-end LoRA decodes run natively via vLLM (`temperature=0.0`, 0 overhead).",
        "",
        "## 1. P0-1 — Layer-Wise Probing (`Base` vs `A0-Uni` vs `A1-Bal` vs `A2-CFPO` vs `M3-aux` vs `A2+JEPA`)",
        "",
        "| Model | L08 FlipAcc / SNR / S_d | L12 FlipAcc / SNR / S_d | **L16 (JEPA Layer)** FlipAcc / SNR / S_d | L24 FlipAcc / SNR / S_d | L32 FlipAcc / SNR / S_d | Peak Layer (FlipAcc) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, d in probe_data.items():
        by_l = {x["layer"]: x for x in d["layers"]}
        def _fmt(l_):
            x = by_l.get(l_)
            return f"{x['flip_pair_acc']:.1f}% / {x['cf_snr']:.2f} / {x['teacher_Sd']:+.3f}" if x else "—"
        best = max(d["layers"], key=lambda x: x["flip_pair_acc"])
        lines.append(f"| `{m}` | {_fmt(8)} | {_fmt(12)} | **{_fmt(16)}** | {_fmt(24)} | {_fmt(32)} | `L{best['layer']:02d}` ({best['flip_pair_acc']:.1f}%) |")

    lines.extend([
        "",
        "![Figure 1: P0-1 Layer-Wise Probing Across L2-L32](week27_data/figures/fig1_w27_layer_probing.png)",
        "",
        "## 2. P0-2 (`A2+JEPA`) & P1-3C (Zero-Overhead LoRA Weight-Space Fusion) — QuasiLeak Val (200) & Test (500)",
        "",
        "| Arm / Model | Val JointSel (%) | Val Supp / Surf | **Test JointSel (%)** `[95% CI]` | Test Supp (%) | Test Surf (%) | Test AllCues (%) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for r in eval_rows:
        lines.append(
            f"| `{r['arm']}` | {r['val_js']:.2f} | {r['val_supp']:.2f} / {r['val_surf']:.2f} | "
            f"**{r['test_js']:.2f}** `{r['test_js_ci']}` | {r['test_supp']:.2f} | {r['test_surf']:.2f} | {r['test_allcues']:.2f} |"
        )
    if a2j_meta:
        lines.append(f"\n- **`A2+JEPA` Training Diagnostics:** `sft={a2j_meta.get('final_sft_loss')}`, `cfpo={a2j_meta.get('final_cfpo_loss')}`, `margin={a2j_meta.get('final_cfpo_margin_nats')} nats`, `pc={a2j_meta.get('final_pc_loss')}`, `val_latent={a2j_meta.get('val_latent_diag')}`.")

    lines.extend([
        "",
        "### Table T2b — Paired Profile-Cluster Bootstrap Contrasts on Held-Out QuasiLeak Test (500 Pairs, `2,000` Resamples)",
        "",
        "| Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ])
    for c in contrasts:
        lines.append(
            f"| {c['contrast']} | `{c['metric']}` | {c['mean_a']:.2f} | {c['mean_b']:.2f} | {c['delta']:+.2f} | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['n_clusters']} | `{c['zero_excl']}` |"
        )

    lines.extend([
        "",
        "![Figure 3: P0-2 A2+JEPA and P1-3C Weight-Space Fusion](week27_data/figures/fig3_w27_a2jepa_and_weight_fusion.png)",
        "",
        "## 3. P1-3A & P1-3B — Counterfactual Activation Patching & Runtime Cross-Model Residual Fusion",
        "",
        "### Table T3a — Within-Model Layer Causal Flip Recovery (`CFR %`, 100 Val Pairs)",
        "",
        "| Model | Base Margin (nats) | L04 | L08 | L12 | **L16** | L20 | L24 | L28 | `L01–L16` | `L17–L32` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m, md in patch_3a.items():
        c = md["cfr_pct"]
        lines.append(
            f"| `{m}` | {md['mean_unpatched_margin_nats']:.3f} | {c['L04']:.1f}% | {c['L08']:.1f}% | {c['L12']:.1f}% | "
            f"**{c['L16']:.1f}%** | {c['L20']:.1f}% | {c['L24']:.1f}% | {c['L28']:.1f}% | {c['L01_16']:.1f}% | {c['L17_32']:.1f}% |"
        )

    lines.extend([
        "",
        "### Table T3b — Cross-Model Runtime Activation Patching / Residual Fusion (Full Greedy Generation, QuasiLeak Val 200)",
        "",
        "| Condition | Host Model | Val JointSel (%) | Val Supp (%) | Val Surf (%) | Val AllCues (%) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in patch_3b.get("runs", []):
        lines.append(f"| `{r['tag']}` | `{r['host']}` | **{r['joint_sel_pct']:.2f}** | {r['suppress_pct']:.2f} | {r['surface_pct']:.2f} | {r['allcues_pct']:.2f} |")

    lines.extend([
        "",
        "![Figure 2: P1-3A Causal Patching and P1-3B Cross-Model Runtime Fusion](week27_data/figures/fig2_w27_patching_and_fusion.png)",
        "",
        "## GPU Release & Artifacts",
        "",
        f"- **Week 27 GPU Release:** {gpu_release_note}",
        "- **Artifacts:** `reports/week27_data/metrics/{w27_layer_probing,w27_a2jepa_and_fusion_eval,w27_paired_contrasts}.csv`, `reports/week27_data/logs/w27_full_summary.json`, `reports/week27_data/figures/fig{1,2,3}_w27_*.png`.",
        "",
    ])
    W27_REPORT_FP.write_text("\n".join(lines), encoding="utf-8")
    print("================ W27 MECHANISTIC & A2+JEPA SUMMARY ================", flush=True)
    for r in eval_rows:
        print(f"  {r['arm']:18s} | Val JS={r['val_js']:5.2f}% ({r['val_supp']:5.1f}/{r['val_surf']:5.1f}) | Test JS={r['test_js']:5.2f}% ({r['test_supp']:5.1f}/{r['test_surf']:5.1f})", flush=True)
    print(f"W27_REPORT_WRITTEN -> {W27_REPORT_FP} in {round(time.time() - t0, 1)}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["train_a2_jepa", "probe_layers", "patch_3a", "patch_3b", "decode_and_report"])
    ap.add_argument("--models", default="Base,A0-Uni,A1-Bal,A2-CFPO,M3-aux")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-release-note", default="PENDING_W27_RELEASE")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    if args.mode == "train_a2_jepa":
        run_train_a2_jepa(proto, args.device, force=args.force)
    elif args.mode == "probe_layers":
        run_probe_layers(proto, args.models, args.device, force=args.force)
    elif args.mode == "patch_3a":
        run_within_model_patching(proto, args.device, force=args.force)
    elif args.mode == "patch_3b":
        run_cross_model_runtime_fusion(proto, args.device, force=args.force)
    else:
        run_decode_and_report(proto, args.gpu_release_note, force=args.force)


if __name__ == "__main__":
    main()
