"""Week 28 — Cross-Architecture Generalization & Mechanistic Ablation Matrix.

Supports all 3 target architectures cleanly under ONE unified, zero-leakage QuasiLeak protocol
(train 800 / val 200 / held-out test 500, Seed 42, 0 synthetic slots, 0 inference overhead):
  1. `llama8b`   : `Llama-3.1-8B-Instruct` (8B, 32L Dense Transformer, L16 JEPA)
  2. `qwen35_9b` : `Qwen/Qwen3.5-9B` (9.65B, 32L Hybrid Gated DeltaNet + Full Attention, L16 full_attention JEPA)
  3. `qwen4_35b` : `Qwen/Qwen4-35B-A3B-FP8` / `Qwen4-35B-A3B` (56.8B total / 3.8B active, 40L Hybrid MoE, L20 JEPA)

Complete 12-Arm Matrix (Exact 3-Group Table):
  Group 1 — Standard Baselines:
    - `B0` : Zero-shot prompting
    - `B1` : Few-shot prompting (2 concise paired counterfactual examples from `train`, 0 test leakage)
    - `B2` : Standard Uniform SFT (`A0-Uni`)
    - `B3` : Standard SFT + Full-Sequence DPO (`A0-Uni` init + exact precomputed frozen `A0-Uni` ref logps, beta=0.1)
  Group 2 — Our Main Methods:
    - `A1`   : Balanced CF-SFT (`L_Bal-SFT`, alpha_edit=1.5, alpha_keep=1.5)
    - `A2`   : `A1 + L_Dec-CFPO` (lambda_cfpo=0.5, gamma=1.0, margin=0.5)
    - `A1-J` : `A1 + Aux CR-JEPA` (lambda_J=0.25, beta=2.0 at primary layer)
    - `A2-J` : `A2 + Aux CR-JEPA` (Dual token+latent supervision, 0 inference overhead)
  Group 3 — Crucial JEPA Mechanistic Ablations (on `A2-J`):
    - `A2-J w/o JEPA`       : identically `A2`
    - `A2-J-shuf`           : `A2 + Aux CR-JEPA` with deterministically deranged targets from DIFFERENT docs
    - `A2-J-common`         : `A2 + Aux CR-JEPA` supervising ONLY policy-invariant midpoint `m*` (`2.0 * L_m`)
    - `A2-J-diff`           : `A2 + Aux CR-JEPA` supervising ONLY counterfactual policy-shift `d*` (`2.0 * L_d`)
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402

W28_RUN_DIR = ROOT / "runs/w28"
W28_DATA_DIR = ROOT / "reports/week28_data"
W28_REPORT_FP = ROOT / "reports/week28_report.md"

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "llama8b": {
        "display_name": "Llama-3.1-8B-Instruct",
        "params": "8B",
        "layers": 32,
        "arch": "Dense Transformer",
        "loader": "causal_lm",
        "local_dir": "/workspace/priv_aware_llm/models/Llama-3.1-8B-Instruct",
        "primary_layer": 16,
        "hidden_dim": 4096,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "reuse_targets": str(ROOT / "runs/w25/targets/BB2/w25_locked_targets.pt"),
        "reuse_loras": {
            "B2": str(ROOT / "runs/w26/checkpoints/BB2/quasileak/A0-Uni_s42_full/lora"),
            "A1": str(ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora"),
            "A2": str(ROOT / "runs/w26/checkpoints/BB2/quasileak/A2-CFPO_s42_full/lora"),
            "A2-J": str(ROOT / "runs/w27/checkpoints/BB2/quasileak/A2-CFPO-JEPA_s42_full/lora"),
        },
        "vllm_tp": 1,
        "vllm_merge_lora": False,
    },
    "qwen35_9b": {
        "display_name": "Qwen3.5-9B",
        "params": "9.65B",
        "layers": 32,
        "arch": "Hybrid DeltaNet + Attention",
        "loader": "image_text_to_text",
        "local_dir": "/workspace/priv_aware_llm/models/Qwen3.5-9B",
        "primary_layer": 16,  # layer idx 15 = full_attention at exact 50% depth!
        "hidden_dim": 4096,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"],
        "exclude_modules": None,  # verified: 0 visual modules match text target_modules (176 pure language_model layers)
        "reuse_targets": None,
        "reuse_loras": {},
        "vllm_tp": 1,
        "vllm_merge_lora": True,  # safe & fast for hybrid DeltaNet VL wrapper in vLLM 0.20.1
    },
    "qwen4_35b": {
        "display_name": "Qwen4-35B-A3B",
        "params": "56.8B (3.8B active)",
        "layers": 40,
        "arch": "Hybrid MoE + Sparse Attn + Gated Residual",
        "loader": "image_text_to_text",
        "local_dir": "/workspace/priv_aware_llm/models/Qwen4-35B-A3B-FP8",
        "primary_layer": 20,  # 50% depth
        "hidden_dim": 2048,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "exclude_modules": "visual",
        "reuse_targets": None,
        "reuse_loras": {},
        "vllm_tp": 2,
        "vllm_merge_lora": True,
    },
}

ALL_MATRIX_ARMS = [
    "B0", "B1", "B2", "B3",
    "A1", "A2", "A1-J", "A2-J",
    "A2-J-shuf", "A2-J-common", "A2-J-diff",
]

DPO_HP = {"beta": 0.1, "epochs": 1, "lr": 5.0e-5, "eff_batch_views": 8}


# ----------------------------------------------------------------------------------------------------------------
# 1. Architecture-Agnostic Model Loader & Layer Locator (Llama, Qwen3.5 Hybrid DeltaNet, Qwen4 Hybrid MoE)
# ----------------------------------------------------------------------------------------------------------------
def load_backbone_model(mcfg: dict[str, Any], device: str, load_4bit: bool = False):
    loader = mcfg["loader"]
    kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        )
        kwargs["device_map"] = {"": device}
    if loader == "causal_lm":
        model = AutoModelForCausalLM.from_pretrained(mcfg["local_dir"], **kwargs)
    else:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(mcfg["local_dir"], **kwargs)
    if not load_4bit:
        model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the text transformer layer stack cleanly across Llama, Qwen3.5, Qwen4, with or without PeftModel."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    # Qwen3.5 / Qwen4 VL conditional generation wrappers
    if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "layers"):
        return m.model.language_model.layers
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    # Standard Llama / Qwen2 / Qwen3 CausalLM
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    raise AttributeError(f"Could not locate transformer layers on {type(m).__name__}")


def _unwrap_text_hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _eval_residual_skill(
    pred_map: dict[str, torch.Tensor],
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    pairs: list[tuple[str, str]],
) -> dict[str, float]:
    r_err, r_zero, d_err, d_zero, d_sign = [], [], [], [], []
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
            d_sign.append(((dp[nz] * dt[nz]).sum(dim=-1) > 0).float())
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


def loss_jepa_ablation(
    r1_hat: torch.Tensor,
    r2_hat: torch.Tensor,
    r1_star: torch.Tensor,
    r2_star: torch.Tensor,
    common_valid: torch.Tensor,
    jepa_mode: str = "full",
    beta: float = 2.0,
) -> torch.Tensor:
    """Exact matched-scale CR-JEPA loss supporting Group 3 ablations:
      - `full` / `shuffled`: (2/(1+beta)) * (L_m + beta * L_d)  [sum of weights = 2.0]
      - `common_only`      : 2.0 * L_m  (supervises ONLY policy-invariant midpoint m*)
      - `diff_only`        : 2.0 * L_d  (supervises ONLY counterfactual policy shift d*)
    """
    out = C25.loss_counterfactual_residual(r1_hat, r2_hat, r1_star, r2_star, common_valid, beta=beta)
    if jepa_mode == "common_only":
        return 2.0 * out["loss_m"]
    if jepa_mode == "diff_only":
        return 2.0 * out["loss_d"]
    return out["loss"]


# ----------------------------------------------------------------------------------------------------------------
# 2. Architecture-Agnostic Read-Only L_mid Aux CR-JEPA Wrapper (Zero Inference Overhead!)
# ----------------------------------------------------------------------------------------------------------------
class UniversalAuxCRJEPAWrapper(nn.Module):
    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        k_slots: int = 16,
        latent_dim: int = 256,
        predictor_width: int = 256,
        predictor_blocks: int = 2,
        predictor_heads: int = 4,
        predictor_ffn_dim: int = 1024,
        predictor_dropout: float = 0.1,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.latent_dim = int(latent_dim)
        self.anchor_query_bias = nn.Parameter(torch.randn(k_slots, hidden_dim, dtype=torch.float32) * 0.02)
        self.predictor = C25.AnchorPrefixPredictor(
            d_in=hidden_dim, width=predictor_width, latent_dim=latent_dim,
            n_blocks=predictor_blocks, n_heads=predictor_heads, ffn_dim=predictor_ffn_dim, dropout=predictor_dropout,
        )
        self._capture_active: bool = False
        self._prefix_bounds: list[tuple[int, int]] = []
        self._doc_bins_batch: list[list[tuple[int, int]]] = []
        self._slot_valid_batch: list[list[bool]] = []
        self._last_r_hat: torch.Tensor | None = None

        tgt_layer = get_transformer_layers(self.llm)[self.primary_layer - 1]
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._read_only_hook)

    def _read_only_hook(self, _mod, _inp, out):
        if not self._capture_active:
            return out
        h = _unwrap_text_hidden(out)  # [B, T, D]
        B, _, D = h.shape
        K = self.k_slots
        bounds = self._prefix_bounds
        max_p = max(max(1, pe - ps) for ps, pe in bounds)
        h_pref = h.new_zeros((B, max_p, D))
        pref_pad = torch.ones((B, max_p), dtype=torch.bool, device=h.device)
        a_live = h.new_zeros((B, K, D), dtype=torch.float32)
        slot_valid = torch.zeros((B, K), dtype=torch.bool, device=h.device)

        for b, (ps, pe) in enumerate(bounds):
            plen = pe - ps
            if plen > 0:
                h_pref[b, :plen] = h[b, ps:pe]
                pref_pad[b, :plen] = False
            bins_b = self._doc_bins_batch[b]
            val_b = self._slot_valid_batch[b]
            for j in range(K):
                s_j, e_j = bins_b[j]
                if val_b[j] and e_j > s_j and ps <= s_j and e_j <= pe:
                    a_live[b, j] = h[b, s_j:e_j].float().mean(dim=0)
                    slot_valid[b, j] = True

        q_in = a_live + self.anchor_query_bias.unsqueeze(0)
        q_pad_mask = ~slot_valid
        all_pad = q_pad_mask.all(dim=-1)
        if all_pad.any():
            q_pad_mask = q_pad_mask.clone()
            q_pad_mask[all_pad, 0] = False

        r_hat = self.predictor(q_in, h_pref, q_pad_mask=q_pad_mask, pref_pad_mask=pref_pad)
        self._last_r_hat = r_hat * slot_valid.unsqueeze(-1).float()
        return out


# ----------------------------------------------------------------------------------------------------------------
# 3. Mode 1: Cache Exact Train-Fitted Shared-Anchor Residual Targets for Any Backbone (0 Test Leakage!)
# ----------------------------------------------------------------------------------------------------------------
def _extract_layer_hs_batched(model: nn.Module, pad_id: int, device: str, layer_idx: int, seqs: list[list[int]], max_tokens_per_batch: int = 6144) -> list[torch.Tensor]:
    """Extract hidden states at exact transformer layer `layer_idx` (1-indexed) via a forward hook (works on ALL architectures!)."""
    captured: list[torch.Tensor] = []
    tgt_layer = get_transformer_layers(model)[layer_idx - 1]
    holder: dict[str, torch.Tensor] = {}

    def _hk(_m, _in, out):
        holder["h"] = _unwrap_text_hidden(out).detach()
        return out

    handle = tgt_layer.register_forward_hook(_hk)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    results: list[torch.Tensor | None] = [None] * len(seqs)
    try:
        i = 0
        with torch.no_grad():
            while i < len(order):
                batch_idx = []
                max_l = 0
                while i < len(order):
                    cand = order[i]
                    nl = max(max_l, len(seqs[cand]))
                    if batch_idx and nl * (len(batch_idx) + 1) > max_tokens_per_batch:
                        break
                    batch_idx.append(cand)
                    max_l = nl
                    i += 1
                B = len(batch_idx)
                ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
                am = torch.zeros((B, max_l), dtype=torch.long, device=device)
                for bi, orig_i in enumerate(batch_idx):
                    L = len(seqs[orig_i])
                    ii[bi, :L] = torch.tensor(seqs[orig_i], dtype=torch.long, device=device)
                    am[bi, :L] = 1
                _ = model(input_ids=ii, attention_mask=am, use_cache=False)
                hb = holder["h"]
                for bi, orig_i in enumerate(batch_idx):
                    L = len(seqs[orig_i])
                    results[orig_i] = hb[bi, :L].to(torch.float16).cpu()
                del hb, ii, am
                holder.clear()
    finally:
        handle.remove()
    return [x for x in results if x is not None]


def get_targets_path(model_key: str) -> Path:
    mcfg = MODEL_REGISTRY[model_key]
    if mcfg.get("reuse_targets") and Path(mcfg["reuse_targets"]).exists():
        return Path(mcfg["reuse_targets"])
    return W28_RUN_DIR / "targets" / model_key / "ql_locked_targets.pt"


def run_cache_targets(proto: dict[str, Any], model_key: str, device: str, force: bool = False) -> None:
    mcfg = MODEL_REGISTRY[model_key]
    tpath = get_targets_path(model_key)
    if tpath.exists() and not force:
        print(f"[SKIP TARGETS] {model_key} targets already ready -> {tpath}", flush=True)
        return

    t0 = time.time()
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])
    anchor_prefix = proto["prompts"]["anchor_encoding_prefix"]
    layer_idx = int(mcfg["primary_layer"])

    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    sent_id, sent_str = C24.resolve_sentinel_token_id(tok, proto["backbone"]["sentinel_text"])
    print(f"[W28 TARGETS {model_key}] L{layer_idx} sentinel={repr(sent_str)} (id={sent_id}) loading frozen model...", flush=True)

    ql_refs = C25.load_jsonl(ROOT / proto["runs_dir"] / "references" / "quasileak_train_val_refs.jsonl")
    doc_text_map: dict[str, str] = {}
    for r in ql_refs:
        doc_text_map[r["doc_id"]] = r["text"]
    doc_ids = sorted(doc_text_map.keys())

    model = load_backbone_model(mcfg, device)
    model.eval()

    src_tok_map = {did: C25.tokenize_source_anchor_doc(tok, doc_text_map[did], anchor_prefix=anchor_prefix, k_slots=k_slots, max_seq_len=2048) for did in doc_ids}
    hs_src = _extract_layer_hs_batched(model, pad_id, device, layer_idx, [src_tok_map[d]["input_ids"] for d in doc_ids])
    u_doc = {}
    for did, hs in zip(doc_ids, hs_src):
        st = src_tok_map[did]
        u_doc[did] = C25.pool_by_bins(hs[st["doc_tok_idx"]], st["bin_spans"], st["bin_valid"]).float().cpu()
    del hs_src
    gc.collect()

    sent_seqs, sent_metas = [], []
    for r in ql_refs:
        st = src_tok_map[r["doc_id"]]
        sa = C25.build_sentinel_aligned_ref_tokens(
            tok, st, r["protected_spans"], r["permitted_spans"], r["unknown_spans"],
            sentinel_id=sent_id, anchor_prefix=anchor_prefix, k_slots=k_slots,
        )
        sent_seqs.append(sa["target_input_ids"])
        sent_metas.append(sa)

    hs_sent = _extract_layer_hs_batched(model, pad_id, device, layer_idx, sent_seqs)
    raw_delta, bv_map = {}, {}
    tr_vecs = []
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
    gc.collect(); torch.cuda.empty_cache()

    proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode="shared_rms_scalar").fit(torch.cat(tr_vecs, dim=0))
    r_star = {cid: proj.transform(d).to(torch.float16).cpu() for cid, d in raw_delta.items()}
    tpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_key": model_key, "primary_layer": layer_idx, "latent_dim": latent_dim, "k_slots": k_slots,
        "r_star": r_star, "bin_valid": bv_map, "n_test_targets": 0,
        "proj_meta": {"evr": round(proj.explained_energy_ratio, 5), "global_rms": round(proj.global_rms, 6)},
    }, tpath)
    print(
        f"W28_TARGETS_DONE ({model_key}) in {round(time.time() - t0, 1)}s | "
        f"L{layer_idx} evr={proj.explained_energy_ratio:.4f} rms={proj.global_rms:.5f} -> {tpath}",
        flush=True,
    )


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode 2: Train Any Arm of the 12-Row Matrix (`B2`, `B3`, `A1`, `A2`, `A1-J`, `A2-J`, `A2-J-shuf/common/diff`)
# ----------------------------------------------------------------------------------------------------------------
def resolve_arm_lora(model_key: str, arm: str) -> Path:
    mcfg = MODEL_REGISTRY[model_key]
    if arm in mcfg.get("reuse_loras", {}) and (Path(mcfg["reuse_loras"][arm]) / "adapter_config.json").exists():
        return Path(mcfg["reuse_loras"][arm])
    return W28_RUN_DIR / "checkpoints" / model_key / f"{arm}_s42" / "lora"


def _build_lora_config(mcfg: dict[str, Any]) -> LoraConfig:
    kw: dict[str, Any] = dict(
        r=int(W26.UNIVERSAL_HP["lora_r"]),
        lora_alpha=int(W26.UNIVERSAL_HP["lora_alpha"]),
        lora_dropout=float(W26.UNIVERSAL_HP["lora_dropout"]),
        target_modules=list(mcfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    if mcfg.get("exclude_modules"):
        kw["exclude_modules"] = mcfg["exclude_modules"]
    return LoraConfig(**kw)


def _prepare_ql_units_with_bins(tok, proto: dict[str, Any], sm: dict[str, Any]) -> list[dict[str, Any]]:
    pr = proto["prompts"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    units, _ = W26.build_train_dataset_for_bench("quasileak", "A2-CFPO", tok, proto, sm)
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    by_id = {r["id"]: r for r in ql_tv["train"]}
    for u in units:
        r = by_id[u["doc_id"]]
        for v, ik in zip(u["views"], ("instruction_original", "instruction_reassigned")):
            lp = C25.build_internal_prefix_with_doc_bins(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                r[ik], r["text"], k_slots=k_slots, max_prefix_len=len(v["prefix_ids"]) + 32,
            )
            if lp["prefix_ids"] != v["prefix_ids"]:
                # Align exactly if tokenizer trimmed differently
                v["prefix_ids"] = lp["prefix_ids"]
            v["doc_bin_spans"] = lp["doc_bin_spans"]
            v["slot_valid"] = lp["slot_valid"]
    return units


def _seq_logp_sum(logits: torch.Tensor, start_pos: int, ans_ids: list[int], device: str) -> torch.Tensor:
    a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
    sub = logits[start_pos - 1 : start_pos - 1 + len(ans_ids), :].float()
    return -F.cross_entropy(sub, a_t, reduction="sum")


def train_b3_dpo(proto: dict[str, Any], model_key: str, units: list[dict[str, Any]], pad_id: int, device: str, force: bool = False) -> None:
    """B3: Standard SFT + Full-Sequence DPO initialized from B2 (`A0-Uni`) with exact frozen `B2` reference logps."""
    lora_out = resolve_arm_lora(model_key, "B3")
    meta_out = lora_out.parent / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP] {model_key} B3 already trained", flush=True)
        return

    t0 = time.time()
    mcfg = MODEL_REGISTRY[model_key]
    b2_lora = resolve_arm_lora(model_key, "B2")
    assert (b2_lora / "adapter_config.json").exists(), f"B2 must be trained before B3! Missing {b2_lora}"

    print(f"\n================ [W28 TRAIN {model_key} | B3 (Standard SFT + DPO)] ================", flush=True)
    # 1) Precompute exact frozen reference sequence log-probs under B2 (A0-Uni) ONCE (~20s, saves 50% VRAM & 2x speed!)
    C25.seed_everything(42)
    base = load_backbone_model(mcfg, device)
    llm = PeftModel.from_pretrained(base, str(b2_lora), is_trainable=True)
    llm.eval()
    ref_logps: dict[str, tuple[float, float]] = {}  # case_id -> (logp_pos, logp_neg)
    with torch.no_grad():
        for u in units:
            v0, v1 = u["views"][0], u["views"][1]
            for vp, vn in ((v0, v1), (v1, v0)):
                sp = vp["prefix_ids"] + vp["answer_ids"]
                sn = vp["prefix_ids"] + vn["answer_ids"]
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                lp_p = float(_seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], device).item())
                lp_n = float(_seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], device).item())
                ref_logps[vp["case_id"]] = (lp_p, lp_n)
    print(f"  [B3 REF LOGPS] Precomputed {len(ref_logps)} views in {round(time.time() - t0, 1)}s", flush=True)
    torch.cuda.empty_cache()

    # 2) Trainable DPO continuing directly on the SAME B2 LoRA (zero double-wrapping!)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    assert len(lora_params) > 0, "No trainable LoRA params in B3!"
    opt = torch.optim.AdamW(lora_params, lr=float(DPO_HP["lr"]), weight_decay=0.01)

    epochs = int(DPO_HP["epochs"])
    eff_views = int(DPO_HP["eff_batch_views"])
    beta_dpo = float(DPO_HP["beta"])
    total_steps = max(1, (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2))
    warmup = max(2, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    rng = np.random.default_rng(42)
    llm.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    opt_step = accum = 0
    dpo_h, rew_h = [], []

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            for vp, vn in ((v0, v1), (v1, v0)):
                sp = vp["prefix_ids"] + vp["answer_ids"]
                sn = vp["prefix_ids"] + vn["answer_ids"]
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                lp_p = _seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], device)
                lp_n = _seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], device)
                r_p, r_n = ref_logps[vp["case_id"]]
                adv = (lp_p - r_p) - (lp_n - r_n)
                loss = -F.logsigmoid(beta_dpo * adv)
                (loss * (1.0 / float(eff_views))).backward()
                dpo_h.append(float(loss.item()))
                rew_h.append(float((beta_dpo * adv).item()))
                accum += 1
            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in {model_key} B3 step={opt_step}")
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 50 == 0 or opt_step == total_steps:
                    print(f"  [{model_key} B3 DPO step {opt_step:3d}/{total_steps}] dpo={np.mean(dpo_h[-32:]):.4f} rew_margin={np.mean(rew_h[-32:]):.3f}", flush=True)

    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "model_key": model_key, "arm": "B3", "opt_steps": opt_step,
        "final_dpo_loss": round(float(np.mean(dpo_h[-32:])), 5),
        "final_reward_margin": round(float(np.mean(rew_h[-32:])), 4),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED {model_key} | B3] {meta}", flush=True)
    del llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


def train_arm_unified(
    proto: dict[str, Any],
    model_key: str,
    arm: str,
    units: list[dict[str, Any]],
    tok,
    pad_id: int,
    device: str,
    force: bool = False,
) -> None:
    if arm == "B3":
        train_b3_dpo(proto, model_key, units, pad_id, device, force=force)
        return

    lora_out = resolve_arm_lora(model_key, arm)
    meta_out = lora_out.parent / "meta.json"
    if (lora_out / "adapter_config.json").exists() and (meta_out.exists() or arm in MODEL_REGISTRY[model_key].get("reuse_loras", {})) and not force:
        print(f"  [SKIP] {model_key} {arm} already exists -> {lora_out}", flush=True)
        return

    t0 = time.time()
    mcfg = MODEL_REGISTRY[model_key]
    cfg = proto["e1_training"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])

    use_bal = arm != "B2"
    use_cfpo = arm in ("A2", "A2-J", "A2-J-shuf", "A2-J-common", "A2-J-diff")
    use_jepa = arm in ("A1-J", "A2-J", "A2-J-shuf", "A2-J-common", "A2-J-diff")
    jepa_mode = {"A1-J": "full", "A2-J": "full", "A2-J-shuf": "shuffled", "A2-J-common": "common_only", "A2-J-diff": "diff_only"}.get(arm, "none")

    print(f"\n================ [W28 TRAIN {model_key} | {arm} (bal={use_bal}, cfpo={use_cfpo}, jepa={jepa_mode})] ================", flush=True)
    r_star_map, bv_map = {}, {}
    shuf_doc_map: dict[str, str] = {}
    if use_jepa:
        tgt = torch.load(get_targets_path(model_key), map_location="cpu", weights_only=False)
        r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]
        if jepa_mode == "shuffled":
            # Deterministic derangement (every doc mapped to a DIFFERENT doc's targets!)
            dids = sorted([u["doc_id"] for u in units])
            rng_s = np.random.default_rng(28042)
            perm = dids.copy()
            while any(a == b for a, b in zip(dids, perm)):
                rng_s.shuffle(perm)
            shuf_doc_map = dict(zip(dids, perm))
            assert all(k != v for k, v in shuf_doc_map.items())

    C25.seed_everything(42)
    base = load_backbone_model(mcfg, device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, _build_lora_config(mcfg))

    wrapper = None
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": float(W26.UNIVERSAL_HP["lora_lr"]), "weight_decay": float(W26.UNIVERSAL_HP["lora_weight_decay"])}]
    head_params: list[nn.Parameter] = []
    if use_jepa:
        wrapper = UniversalAuxCRJEPAWrapper(
            llm=llm, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            k_slots=k_slots, latent_dim=latent_dim,
            predictor_width=int(cfg["predictor_width"]), predictor_blocks=int(cfg["predictor_blocks"]),
            predictor_heads=int(cfg["predictor_heads"]), predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
            predictor_dropout=float(cfg["predictor_dropout"]),
        ).to(device)
        head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
        param_groups.append({"params": head_params, "lr": 1.0e-3, "weight_decay": 1.0e-4})

    opt = torch.optim.AdamW(param_groups)
    epochs = 2
    eff_views = int(W26.UNIVERSAL_HP["eff_batch_views"])
    total_steps = (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2)
    warmup = max(2, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    rng = np.random.default_rng(42)
    (wrapper if wrapper is not None else llm).train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = accum = 0
    sft_h, cfpo_h, marg_h, pc_h = [], [], [], []

    def _get_pair_targets(did: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                    ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((2, ml), dtype=torch.long, device=device)
                    ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am[0, : len(sp)] = 1
                    ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am[1, : len(sn)] = 1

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

                    a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
                    ce_p = F.cross_entropy(logits[0, len(vp["prefix_ids"]) - 1 : len(vp["prefix_ids"]) - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                    ce_n = F.cross_entropy(logits[1, len(vn["prefix_ids"]) - 1 : len(vn["prefix_ids"]) - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                    l_sft = W26._compute_sft_view_loss(ce_p, vp, use_bal=True)
                    dm = torch.tensor(vp["delta_mask"], dtype=torch.bool, device=device)
                    if bool(dm.any().item()):
                        marg = (ce_n[dm] - ce_p[dm]).mean()
                        l_cfpo = -F.logsigmoid(float(W26.UNIVERSAL_HP["cfpo_gamma"]) * marg - float(W26.UNIVERSAL_HP["cfpo_margin"]))
                        cfpo_h.append(float(l_cfpo.item())); marg_h.append(float(marg.item()))
                    else:
                        l_cfpo = l_sft * 0.0
                    tot = l_sft + float(W26.UNIVERSAL_HP["lambda_cfpo"]) * l_cfpo
                    if use_jepa and wrapper is not None:
                        rh = wrapper._last_r_hat
                        l_pc = loss_jepa_ablation(
                            rh[0:1], rh[1:2], tp.unsqueeze(0).to(device), tn.unsqueeze(0).to(device),
                            bv_p.unsqueeze(0).to(device), jepa_mode=jepa_mode, beta=2.0,
                        )
                        tot = tot + 0.25 * l_pc
                        pc_h.append(float(l_pc.item()))
                    (tot * (1.0 / float(eff_views))).backward()
                    sft_h.append(float(l_sft.item()))
                accum += 2
            else:
                # Non-CFPO arms: B2 (Uniform SFT), A1 (Bal-SFT), A1-J (Bal-SFT + Aux CR-JEPA)
                seqs = [v0["prefix_ids"] + v0["answer_ids"], v1["prefix_ids"] + v1["answer_ids"]]
                ml = max(len(s) for s in seqs)
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                for bi, seq in enumerate(seqs):
                    ii[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device); am[bi, : len(seq)] = 1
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

                ls = []
                for bi, v in enumerate((v0, v1)):
                    a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                    ce = F.cross_entropy(logits[bi, len(v["prefix_ids"]) - 1 : len(v["prefix_ids"]) - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
                    ls.append(W26._compute_sft_view_loss(ce, v, use_bal=use_bal))
                l_sft = torch.stack(ls).mean()
                tot = l_sft
                if use_jepa and wrapper is not None:
                    t0_s, t1_s, bv_p = _get_pair_targets(u["doc_id"])
                    rh = wrapper._last_r_hat
                    l_pc = loss_jepa_ablation(
                        rh[0:1], rh[1:2], t0_s.unsqueeze(0).to(device), t1_s.unsqueeze(0).to(device),
                        bv_p.unsqueeze(0).to(device), jepa_mode=jepa_mode, beta=2.0,
                    )
                    tot = tot + 0.25 * l_pc
                    pc_h.append(float(l_pc.item()))
                (tot * (2.0 / float(eff_views))).backward()
                sft_h.append(float(l_sft.item()))
                accum += 2

            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in {model_key} {arm} step={opt_step}")
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 100 == 0 or opt_step == total_steps:
                    print(
                        f"  [{model_key} {arm:11s} step {opt_step:3d}/{total_steps}] sft={np.mean(sft_h[-32:]):.4f} "
                        f"cfpo={round(float(np.mean(cfpo_h[-32:])),4) if cfpo_h else None} "
                        f"margin={round(float(np.mean(marg_h[-32:])),3) if marg_h else None} "
                        f"pc={round(float(np.mean(pc_h[-32:])),4) if pc_h else None}",
                        flush=True,
                    )

    # Validation latent skill diagnostic for JEPA arms
    val_lat = None
    if use_jepa and wrapper is not None:
        wrapper.eval()
        ql_tv, _ = C25.load_quasileak_train_val_only(proto)
        pr = proto["prompts"]
        vp_map = {}
        with torch.no_grad():
            for r in ql_tv["val"]:
                pl, bl, sl, cl = [], [], [], []
                for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                    lp = C25.build_internal_prefix_with_doc_bins(
                        tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], k_slots=k_slots, max_prefix_len=2048
                    )
                    pl.append(lp["prefix_ids"]); bl.append(lp["doc_bin_spans"]); sl.append(lp["slot_valid"]); cl.append(f"quasileak__{r['id']}__{pv}")
                ml = max(len(x) for x in pl)
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(pl):
                    ii[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, : len(x)] = 1
                wrapper._capture_active = True
                wrapper._prefix_bounds = [(0, len(x)) for x in pl]
                wrapper._doc_bins_batch = bl; wrapper._slot_valid_batch = sl; wrapper._last_r_hat = None
                _ = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
                wrapper._capture_active = False
                rh = wrapper._last_r_hat.float().cpu()
                vp_map[cl[0]] = rh[0]; vp_map[cl[1]] = rh[1]
        val_lat = _eval_residual_skill(vp_map, r_star_map, bv_map, [(f"quasileak__{r['id']}__orig", f"quasileak__{r['id']}__reas") for r in ql_tv["val"]])

    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "model_key": model_key, "arm": arm, "jepa_mode": jepa_mode, "opt_steps": opt_step,
        "final_sft_loss": round(float(np.mean(sft_h[-32:])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_h[-32:])), 5) if cfpo_h else None,
        "final_cfpo_margin_nats": round(float(np.mean(marg_h[-32:])), 4) if marg_h else None,
        "final_pc_loss": round(float(np.mean(pc_h[-32:])), 5) if pc_h else None,
        "val_latent_diag": val_lat,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1), "inference_extra_params": 0,
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED {model_key} | {arm:11s}] {meta}", flush=True)
    if wrapper is not None:
        wrapper._hook_handle.remove()
    del wrapper, llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


def run_train_list(proto: dict[str, Any], model_key: str, arms_csv: str, device: str, force: bool = False) -> None:
    mcfg = MODEL_REGISTRY[model_key]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    units = _prepare_ql_units_with_bins(tok, proto, sm)
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    for arm in arms:
        train_arm_unified(proto, model_key, arm, units, tok, pad_id, device, force=force)
    print(f"W28_TRAIN_DONE ({model_key}: {arms})", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode 3: Native vLLM Decoding (`B0` Zero-shot, `B1` Few-shot, & All Trained LoRA Arms) on Val 200 + Test 500
# ----------------------------------------------------------------------------------------------------------------
def _build_few_shot_messages(proto: dict[str, Any]) -> list[dict[str, str]]:
    """Build 2 deterministic paired counterfactual few-shot turns from shortest QuasiLeak TRAIN docs (0 test leakage!)."""
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    pr = proto["prompts"]
    ph = pr["placeholder"]
    # Pick 2 shortest train docs that have non-empty flipped spans in both views
    cands = sorted(ql_tv["train"], key=lambda r: len(r["text"]))
    shots: list[dict[str, str]] = [{"role": "system", "content": pr["internal_system_prompt"]}]
    picked = 0
    for r in cands:
        if picked >= 1:  # 1 paired doc = 2 full counterfactual examples (orig + reas) -> fits comfortably under 4096!
            break
        uo = C23.build_units_for_doc("quasileak", r, "orig")
        ur = C23.build_units_for_doc("quasileak", r, "reas")
        po = [(int(u["start"]), int(u["end"]), 1.0) for u in uo if u["label"] == 1]
        pr_ = [(int(u["start"]), int(u["end"]), 1.0) for u in ur if u["label"] == 1]
        if not po or not pr_:
            continue
        yo = W26.render_redactions_with_coord_map(r["text"], po, placeholder=ph)["y_edit"]
        yr = W26.render_redactions_with_coord_map(r["text"], pr_, placeholder=ph)["y_edit"]
        if yo == yr:
            continue
        shots.append({"role": "user", "content": pr["internal_user_template"].format(policy=r["instruction_original"], document=r["text"])})
        shots.append({"role": "assistant", "content": yo})
        shots.append({"role": "user", "content": pr["internal_user_template"].format(policy=r["instruction_reassigned"], document=r["text"])})
        shots.append({"role": "assistant", "content": yr})
        picked += 1
    return shots


def _format_prompt_ids(tok, msgs: list[dict[str, str]], max_pre: int) -> list[int]:
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
    return ids[:max_pre]


def run_decode_model(proto: dict[str, Any], model_key: str, arms_csv: str, force: bool = False) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    mcfg = MODEL_REGISTRY[model_key]
    pr = proto["prompts"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql = C23.load_quasileak_records(ROOT, sm)

    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    san_dir = W28_RUN_DIR / "sanitized" / model_key
    san_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]

    # Reuse already-decoded Llama-8B JSONLs from W27 if available (exact same checkpoints & prompts!)
    if model_key == "llama8b" and not force:
        w27_san = ROOT / "runs/w27/sanitized/BB2"
        reuse_map = {"B2": "A0-Uni", "A1": "A1-Bal", "A2": "A2-CFPO", "A2-J": "A2+JEPA"}
        for a_new, a_old in reuse_map.items():
            if a_new in arms:
                for suf in ("ql_val_orig", "ql_val_reas", "ql_test_orig", "ql_test_reas"):
                    src = w27_san / f"{a_old}__{suf}.jsonl"
                    dst = san_dir / f"{a_new}__{suf}.jsonl"
                    if src.exists() and not dst.exists():
                        shutil.copy2(src, dst)

    todo = [
        a for a in arms
        if force or not (san_dir / f"{a}__ql_val_orig.jsonl").exists() or not (san_dir / f"{a}__ql_test_orig.jsonl").exists()
    ]
    if not todo:
        print(f"[SKIP DECODE] {model_key} all requested arms already decoded: {arms}", flush=True)
        return

    few_shot_prefix = _build_few_shot_messages(proto)
    max_len_model = 6144 if "B1" in todo else 4096

    def _build_items(rows: list[dict[str, Any]], is_fewshot: bool) -> list[dict[str, Any]]:
        max_pre = max_len_model - 1280 - 32
        out = []
        for r in rows:
            bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                if is_fewshot:
                    msgs = list(few_shot_prefix) + [{"role": "user", "content": pr["internal_user_template"].format(policy=r[ik], document=r["text"])}]
                    ids = _format_prompt_ids(tok, msgs, max_pre)
                else:
                    ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre)
                out.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})
        return out

    def _run_llm_decode(llm_obj, arm: str, req=None):
        is_fs = (arm == "B1")
        for sp_lbl, rows in (("val", ql_tv["val"]), ("test", ql["test"])):
            po_fp = san_dir / f"{arm}__ql_{sp_lbl}_orig.jsonl"
            pr_fp = san_dir / f"{arm}__ql_{sp_lbl}_reas.jsonl"
            if not force and po_fp.exists() and pr_fp.exists():
                continue
            its = _build_items(rows, is_fewshot=is_fs)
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
                f"  [vLLM {model_key:9s} {arm:11s} {sp_lbl.upper():4s}] JointSel={sc['joint_flip_selectivity_pct']['mean']:5.2f}% "
                f"Supp={sc['suppress_newly_hidden_group_pct']['mean']:5.2f}% Surf={sc['surface_newly_permitted_group_pct']['mean']:5.2f}%",
                flush=True,
            )

    tp = int(mcfg.get("vllm_tp", 1))
    merge_mode = bool(mcfg.get("vllm_merge_lora", False))
    base_arms = [a for a in todo if a in ("B0", "B1")]
    lora_arms = [a for a in todo if a not in ("B0", "B1")]

    if not merge_mode:
        # Single vLLM engine with native LoRA hot-swapping (Llama-3.1-8B-Instruct!)
        llm = LLM(
            model=mcfg["local_dir"], dtype="bfloat16", tensor_parallel_size=tp,
            max_model_len=max_len_model, gpu_memory_utilization=0.90,
            enable_lora=bool(lora_arms), max_lora_rank=16, max_loras=2,
            enforce_eager=True, trust_remote_code=True,
        )
        for a in base_arms:
            _run_llm_decode(llm, a, req=None)
        lid = 1
        for a in lora_arms:
            lp = resolve_arm_lora(model_key, a)
            assert (lp / "adapter_config.json").exists(), f"Missing LoRA for {model_key} {a}: {lp}"
            _run_llm_decode(llm, a, req=LoRARequest(f"w28_{model_key}_{a}_{lid}", lid, str(lp)))
            lid += 1
        del llm
        gc.collect(); torch.cuda.empty_cache()
    else:
        # Base arms first without LoRA overhead
        if base_arms:
            vkw: dict[str, Any] = dict(
                model=mcfg["local_dir"], tensor_parallel_size=tp, max_model_len=max_len_model,
                gpu_memory_utilization=0.88, enforce_eager=True, trust_remote_code=True,
            )
            if tp > 1:
                vkw["disable_custom_all_reduce"] = True
            else:
                vkw["dtype"] = "bfloat16"
            llm = LLM(**vkw)
            for a in base_arms:
                _run_llm_decode(llm, a, req=None)
            del llm
            gc.collect(); torch.cuda.empty_cache()
        # Trained arms: cleanly merge LoRA into temporary BF16 dir (100% compatible with hybrid DeltaNet / VL models!), decode with vLLM, remove temp dir!
        tmp_merge_dir = W28_RUN_DIR / "tmp_merged" / f"{model_key}_{os.getpid()}"
        for a in lora_arms:
            lp = resolve_arm_lora(model_key, a)
            assert (lp / "adapter_config.json").exists(), f"Missing LoRA for {model_key} {a}: {lp}"
            if tmp_merge_dir.exists():
                shutil.rmtree(tmp_merge_dir)
            tmp_merge_dir.mkdir(parents=True, exist_ok=True)
            print(f"  [MERGE->vLLM {model_key} {a}] Merging LoRA into temp dir...", flush=True)
            bm = load_backbone_model(mcfg, "cpu")
            pm = PeftModel.from_pretrained(bm, str(lp)).merge_and_unload()
            pm.save_pretrained(tmp_merge_dir)
            tok.save_pretrained(tmp_merge_dir)
            # Also copy any processor/preprocessor configs if present
            for fname in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
                sf = Path(mcfg["local_dir"]) / fname
                if sf.exists() and not (tmp_merge_dir / fname).exists():
                    shutil.copy2(sf, tmp_merge_dir / fname)
            del pm, bm
            gc.collect()
            llm = LLM(
                model=str(tmp_merge_dir), dtype="bfloat16", tensor_parallel_size=tp,
                max_model_len=4096, gpu_memory_utilization=0.88, enforce_eager=True, trust_remote_code=True,
            )
            _run_llm_decode(llm, a, req=None)
            del llm
            gc.collect(); torch.cuda.empty_cache()
            shutil.rmtree(tmp_merge_dir, ignore_errors=True)

    print(f"W28_DECODE_DONE ({model_key}: {todo}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 6. Mode 4: Score ALL Completed Models/Arms + Paired Cluster Bootstrap + Write Week 28 Report & Figures
# ----------------------------------------------------------------------------------------------------------------
def run_score_and_report(proto: dict[str, Any], gpu_release_note: str) -> None:
    t0 = time.time()
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql = C23.load_quasileak_records(ROOT, sm)
    ql_prof_te = {r["id"]: C23.C19.profile_id(r["id"]) for r in ql["test"]}

    met_dir = W28_DATA_DIR / "metrics"
    fig_dir = W28_DATA_DIR / "figures"
    log_dir = W28_DATA_DIR / "logs"
    for d in (met_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_contrasts = []
    n_boot = 2000

    for mkey in ("llama8b", "qwen35_9b", "qwen4_35b"):
        mcfg = MODEL_REGISTRY[mkey]
        sdir = W28_RUN_DIR / "sanitized" / mkey
        if not sdir.exists():
            continue
        te_vecs: dict[str, dict[str, tuple[list[str], np.ndarray]]] = {}
        for arm in ALL_MATRIX_ARMS:
            vo, vr = sdir / f"{arm}__ql_val_orig.jsonl", sdir / f"{arm}__ql_val_reas.jsonl"
            to, tr = sdir / f"{arm}__ql_test_orig.jsonl", sdir / f"{arm}__ql_test_reas.jsonl"
            if not (to.exists() and tr.exists()):
                continue
            val_js = val_supp = val_surf = None
            if vo.exists() and vr.exists():
                scv = C25.score_quasileak_full_validation(ql_tv["val"], E15.load_preds(vo), E15.load_preds(vr), n_boot=n_boot, seed=25)
                val_js = scv["summary"]["joint_sel_pct"]
                val_supp = scv["summary"]["suppress_pct"]
                val_surf = scv["summary"]["surface_pct"]
            sct = E15.score_quasileak(ql["test"], E15.load_preds(to), E15.load_preds(tr), n_boot=n_boot)
            te_vecs[arm] = E24_4._extract_per_case_vectors("quasileak", sct, ql_profile_map=ql_prof_te)
            grp = "Group 1 (Baseline)" if arm.startswith("B") else ("Group 2 (Main)" if arm in ("A1", "A2", "A1-J", "A2-J") else "Group 3 (Ablation)")
            all_rows.append({
                "model_key": mkey, "model": mcfg["display_name"], "arch": mcfg["arch"], "group": grp, "arm": arm,
                "val_js": val_js, "val_supp": val_supp, "val_surf": val_surf,
                "test_js": sct["joint_flip_selectivity_pct"]["mean"],
                "test_js_ci": f"[{sct['joint_flip_selectivity_pct']['lo']}, {sct['joint_flip_selectivity_pct']['hi']}]",
                "test_supp": sct["suppress_newly_hidden_group_pct"]["mean"],
                "test_surf": sct["surface_newly_permitted_group_pct"]["mean"],
                "test_allcues": sct["suppress_newly_hidden_allcues_pct"]["mean"],
                "test_bal": sct["balanced_flip_pair_pct"]["mean"],
            })

        # Paired cluster bootstrap contrasts within each architecture!
        for a, b, lbl in [
            ("A1", "B2", "A1 - B2 (+Bal-SFT)"),
            ("A2", "A1", "A2 - A1 (+CFPO)"),
            ("A2", "B3", "A2 - B3 (CFPO vs Seq-DPO)"),
            ("A1-J", "A1", "A1-J - A1 (+JEPA on A1)"),
            ("A2-J", "A2", "A2-J - A2 (+JEPA on A2 / w/o JEPA)"),
            ("A2-J", "A2-J-shuf", "A2-J - A2-J-shuf (Structured vs Shuffled)"),
            ("A2-J", "A2-J-common", "A2-J - A2-J-common (Full vs Common-Only)"),
            ("A2-J", "A2-J-diff", "A2-J - A2-J-diff (Full vs Diff-Only)"),
            ("A2-J", "B2", "A2-J - B2 (Full vs Standard SFT)"),
        ]:
            if a in te_vecs and b in te_vecs:
                for mk in ("ql_joint_sel", "ql_suppress", "ql_surface"):
                    ca, xa = te_vecs[a][mk]; cb, xb = te_vecs[b][mk]
                    res = C24.paired_cluster_bootstrap_delta(ca, xa, xb, n_resamples=n_boot, seed=25)
                    all_contrasts.append({
                        "model_key": mkey, "model": mcfg["display_name"], "contrast": lbl, "metric": mk,
                        "mean_a": round(float(np.mean(xa)), 2), "mean_b": round(float(np.mean(xb)), 2),
                        "delta": round(float(res["delta"]), 2), "ci_lo": round(float(res["ci_lo"]), 2), "ci_hi": round(float(res["ci_hi"]), 2),
                        "n_clusters": int(res["n_clusters"]), "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
                    })

    C25.write_csv(met_dir / "w28_cross_arch_main.csv", all_rows)
    C25.write_csv(met_dir / "w28_paired_contrasts.csv", all_contrasts)
    C25.write_json(log_dir / "w28_summary.json", {"rows": all_rows, "contrasts": all_contrasts})

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_m = collections.defaultdict(dict)
    for r in all_rows:
        by_m[r["model_key"]][r["arm"]] = r

    present_models = [m for m in ("llama8b", "qwen35_9b", "qwen4_35b") if m in by_m]
    if present_models:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.6), dpi=160)
        # Panel 1: Groups 1 & 2 across architectures
        g12_arms = ["B0", "B1", "B2", "B3", "A1", "A2", "A1-J", "A2-J"]
        m_cols = {"llama8b": "#2563eb", "qwen35_9b": "#059669", "qwen4_35b": "#d97706"}
        x = np.arange(len(g12_arms))
        w = 0.72 / max(1, len(present_models))
        for mi, mk in enumerate(present_models):
            vals = [by_m[mk][a]["test_js"] if a in by_m[mk] else 0.0 for a in g12_arms]
            off = (mi - (len(present_models) - 1) / 2.0) * w
            bars = ax1.bar(x + off, vals, width=w * 0.92, color=m_cols[mk], label=MODEL_REGISTRY[mk]["display_name"], alpha=0.92)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax1.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax1.set_xticks(x); ax1.set_xticklabels(g12_arms, fontsize=8.5)
        ax1.set_ylim(0, 100); ax1.set_ylabel("QuasiLeak Test JointSel (%)")
        ax1.set_title("Groups 1 & 2: Baselines vs CF-DFS + CR-JEPA Across Architectures")
        ax1.legend(fontsize=8.2); ax1.grid(axis="y", alpha=0.25)

        # Panel 2: Group 3 JEPA Ablations
        g3_arms = [("A2", "w/o JEPA\n(A2)"), ("A2-J-shuf", "Shuffled\nTargets"), ("A2-J-common", "Common\nOnly (m*)"), ("A2-J-diff", "Diff\nOnly (d*)"), ("A2-J", "Full\nA2-J")]
        x3 = np.arange(len(g3_arms))
        train_models = [mk for mk in present_models if "A2-J" in by_m[mk]]
        w3 = 0.68 / max(1, len(train_models))
        for mi, mk in enumerate(train_models):
            vals = [by_m[mk][ak]["test_js"] if ak in by_m[mk] else 0.0 for ak, _ in g3_arms]
            off = (mi - (len(train_models) - 1) / 2.0) * w3
            bars = ax2.bar(x3 + off, vals, width=w3 * 0.92, color=m_cols[mk], label=MODEL_REGISTRY[mk]["display_name"], alpha=0.92)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.set_xticks(x3); ax2.set_xticklabels([lbl for _, lbl in g3_arms], fontsize=8.2)
        ax2.set_ylim(75, 96); ax2.set_ylabel("QuasiLeak Test JointSel (%)")
        ax2.set_title("Group 3: Mechanistic JEPA Ablations on A2-J")
        ax2.legend(fontsize=8.2); ax2.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig1_w28_cross_arch_and_ablations.png", bbox_inches="tight")
        plt.close(fig)

    # Write Week 28 Report
    lines = [
        "# Week 28 Report — Cross-Architecture Generalization (`Llama-3.1-8B`, `Qwen3.5-9B`, `Qwen4-35B-A3B`) & Group 3 Mechanistic Ablations",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Protocol:** QuasiLeak (`800` train / `200` val / `500` held-out test, Seed `42`), native chat templates (`enable_thinking=False` for Qwen3.5/Qwen4), **0 synthetic slots, 0 inference overhead**, evaluated with unmodified `scripts/w15_eval.py` and 2,000-resample paired profile-cluster bootstrap.",
        "",
        "## Table T1 — Complete Cross-Architecture Results (Groups 1, 2, and 3)",
        "",
        "| Model (Architecture) | Group | Arm | Val JS (%) | **Test JS (%)** `[95% CI]` | Test Supp (%) | Test Surf (%) | Test AllCues (%) |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for r in all_rows:
        vj = f"{r['val_js']:.2f}" if r["val_js"] is not None else "—"
        arm_disp = "`A2` *(also `A2-J w/o JEPA`)*" if r["arm"] == "A2" else f"**`{r['arm']}`**"
        lines.append(
            f"| `{r['model']}` | {r['group']} | {arm_disp} | {vj} | **{r['test_js']:.2f}** `{r['test_js_ci']}` | "
            f"{r['test_supp']:.2f} | {r['test_surf']:.2f} | {r['test_allcues']:.2f} |"
        )

    lines.extend([
        "",
        "## Table T2 — Paired Profile-Cluster Bootstrap Contrasts on QuasiLeak Test (500 Pairs, `2,000` Resamples)",
        "",
        "| Model | Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |",
        "|---|---|---|---:|---:|---:|---|---:|---|",
    ])
    for c in all_contrasts:
        if c["metric"] == "ql_joint_sel" or c["zero_excl"]:
            lines.append(
                f"| `{c['model']}` | {c['contrast']} | `{c['metric']}` | {c['mean_a']:.2f} | {c['mean_b']:.2f} | "
                f"{c['delta']:+.2f} | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['n_clusters']} | `{c['zero_excl']}` |"
            )

    lines.extend([
        "",
        "![Figure 1: Cross-Architecture Baselines, Main Methods, and JEPA Ablations](week28_data/figures/fig1_w28_cross_arch_and_ablations.png)",
        "",
        f"- **Week 28 GPU Release:** {gpu_release_note}",
        "- **Artifacts:** `reports/week28_data/metrics/{w28_cross_arch_main,w28_paired_contrasts}.csv`, `reports/week28_data/logs/w28_summary.json`, `reports/week28_data/figures/fig1_w28_cross_arch_and_ablations.png`.",
        "",
    ])
    W28_REPORT_FP.write_text("\n".join(lines), encoding="utf-8")
    print(f"W28_REPORT_WRITTEN -> {W28_REPORT_FP} ({len(all_rows)} rows) in {round(time.time() - t0, 1)}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["cache_targets", "train", "decode", "score_and_report"])
    ap.add_argument("--model-key", choices=list(MODEL_REGISTRY.keys()), default="llama8b")
    ap.add_argument("--arms", default="B0,B1,B2,B3,A1,A2,A1-J,A2-J,A2-J-shuf,A2-J-common,A2-J-diff")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-release-note", default="PENDING_W28_RELEASE")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    if args.mode == "cache_targets":
        run_cache_targets(proto, args.model_key, args.device, force=args.force)
    elif args.mode == "train":
        run_train_list(proto, args.model_key, args.arms, args.device, force=args.force)
    elif args.mode == "decode":
        run_decode_model(proto, args.model_key, args.arms, force=args.force)
    else:
        run_score_and_report(proto, args.gpu_release_note)


if __name__ == "__main__":
    main()
