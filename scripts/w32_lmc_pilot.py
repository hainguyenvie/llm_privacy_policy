"""Week 32 — Latent-Mask Causal Non-Interference (LMC) Pilot: Phase 0 Smoke, Train, Fast Batched Decode,
Judging (gpt-oss-120b TP=2 + Gemma-4-31B-FP8) & 4-Benchmark Leaderboard Report.

Two cleanly ablated arms (sharing exact seed=42 init_hash & views_hash):
  - `LMC-Mask`: Prefill-only L16 Hidden-State Policy Masking + L_Bal-SFT + 0.4*L_src-cal + 0.15*L_trans
  - `LMC-Full`: `LMC-Mask` + CNI-Idem decoder-stream Non-Interference (1.5*JS-NI + 0.25*Lat-NI[L20/24/28/32] + 0.15*Idem)

Outputs strictly isolated under:
  - `runs/w32_lmc/llama8b/<bench>/<arm>/<fold>/42/`
  - `runs/w32_lmc/judged/llama8b/`
  - `reports/week32_lmc_data/`
  - `reports/week32_lmc_report.md`
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w32_judge_and_score as J32  # noqa: E402
import w32_lmc as LMC  # noqa: E402
import w32_train_and_decode as T32  # noqa: E402

LMC_RUNS_ROOT = ROOT / "runs/w32_lmc"
LMC_JUDGED_ROOT = LMC_RUNS_ROOT / "judged"
LMC_REPORT_DATA = ROOT / "reports/week32_lmc_data"
LMC_REPORT_PATH = ROOT / "reports/week32_lmc_report.md"

_REPEATED_MARKER_RE = re.compile(r"\[REDACTED\]\s*\[REDACTED\]")
_MALFORMED_MARKER_RE = re.compile(
    r"(?:\[(?!REDACTED\])(?:REDACT|redacted|Redacted)[^\]]*\]|\[REDACTED(?!\])|(?<!\[)REDACTED\])"
)

LMC_ARM_SPECS: dict[str, dict[str, Any]] = {
    "LMC-Mask": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.5, 1.0),
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "description": "Compact single-pass Prefill-Only L16 Hidden-State Masking + Bal-SFT + L_src-cal + L_trans.",
    },
    "LMC-Mask-v2": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.5, 1.8, 1.0),
        "mask_gate_tau": 0.60,
        "mask_gate_temp": 10.0,
        "description": "Compact precision-gated LMC-Mask (w_K=2.5, w_H=1.8, w_O=1.0, smooth margin gate tau=0.60).",
    },
    "LMC-Mask-noTrans": {
        "lam_src": 0.40,
        "lam_trans": 0.0,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.5, 1.8, 1.0),
        "mask_gate_tau": 0.60,
        "mask_gate_temp": 10.0,
        "description": "Ablation of LMC-Mask-v2 without L_trans (lam_trans=0.0).",
    },
    "LMC-Margin": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Compact 1-pass parameter-free Margin-Masked LMC (m=a_H*ReLU(a_H-a_K), symmetric w=(2,2,1), empirical prior init, separate grad clip).",
    },
    "LMC-Bayes": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (1.0, 1.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Ultra-minimal 1-pass Margin-Masked LMC with pure unweighted Bayes CE w=(1,1,1), empirical prior init, separate grad clip (0 threshold/weight hyperparams).",
    },
    "LMC-Margin-noTrans": {
        "lam_src": 0.40,
        "lam_trans": 0.0,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Ablation of LMC-Margin without L_trans (lam_trans=0.0).",
    },
    "LMC-Margin-noDeltaK": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "freeze_delta_keep": True,
        "description": "Ablation of LMC-Margin with delta_keep frozen at zero.",
    },
    "LMC-Bayes-noTrans": {
        "lam_src": 0.40,
        "lam_trans": 0.0,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (1.0, 1.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Ablation of LMC-Bayes without L_trans (lam_trans=0.0).",
    },
    "LMC-Bayes-noDeltaK": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (1.0, 1.0, 1.0),
        "mask_mode": "margin",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "freeze_delta_keep": True,
        "description": "Ablation of LMC-Bayes with delta_keep frozen at zero.",
    },
    "LMC-Linear-Sym": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0),
        "mask_mode": "linear",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Cleanest 1-pass linear LMC (m=a_H, symmetric w=(2,2,1), empirical prior init, separate grad clip, 0 threshold hyperparams).",
    },
    "LMC-Linear-Bal": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.5, 1.8, 1.0),
        "mask_mode": "linear",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Clean 1-pass linear LMC with KEEP-protective weights w=(2.5,1.8,1.0), empirical prior init, separate grad clip, 0 threshold hyperparams.",
    },
    "LMC-Linear-Sym-noTrans": {
        "lam_src": 0.40, "lam_trans": 0.0, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0), "mask_mode": "linear", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True,
        "description": "Ablation of LMC-Linear-Sym without L_trans.",
    },
    "LMC-Linear-Sym-noDeltaK": {
        "lam_src": 0.40, "lam_trans": 0.15, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0), "mask_mode": "linear", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True, "freeze_delta_keep": True,
        "description": "Ablation of LMC-Linear-Sym with delta_keep frozen at zero.",
    },
    "LMC-Linear-Bal-noTrans": {
        "lam_src": 0.40, "lam_trans": 0.0, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.5, 1.8, 1.0), "mask_mode": "linear", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True,
        "description": "Ablation of LMC-Linear-Bal without L_trans.",
    },
    "LMC-Linear-Bal-noDeltaK": {
        "lam_src": 0.40, "lam_trans": 0.15, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.5, 1.8, 1.0), "mask_mode": "linear", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True, "freeze_delta_keep": True,
        "description": "Ablation of LMC-Linear-Bal with delta_keep frozen at zero.",
    },
    "LMC-Signed": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 0.0,
        "lam_lat": 0.0,
        "lam_idem": 0.0,
        "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0),
        "mask_mode": "signed",
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "empirical_prior_init": True,
        "separate_grad_clip": True,
        "description": "Compact 1-pass Signed-Margin LMC: delta=a_H-a_K, m_h=[delta]_+, m_k=[-delta]_+, symmetric w=(2,2,1), empirical prior init, separate grad clip (0 thresholds, full linear HIDE erasure + exact 0 mixed-clause erasure).",
    },
    "LMC-Signed-noTrans": {
        "lam_src": 0.40, "lam_trans": 0.0, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0), "mask_mode": "signed", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True,
        "description": "Ablation of LMC-Signed without L_trans (lam_trans=0.0).",
    },
    "LMC-Signed-noDeltaK": {
        "lam_src": 0.40, "lam_trans": 0.15, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (2.0, 2.0, 1.0), "mask_mode": "signed", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True, "freeze_delta_keep": True,
        "description": "Ablation of LMC-Signed with delta_keep frozen at zero.",
    },
    "LMC-Signed-Bayes": {
        "lam_src": 0.40, "lam_trans": 0.15, "lam_js": 0.0, "lam_lat": 0.0, "lam_idem": 0.0, "lat_layers": [],
        "class_weights": (1.0, 1.0, 1.0), "mask_mode": "signed", "mask_gate_tau": 0.0, "mask_gate_temp": 10.0,
        "empirical_prior_init": True, "separate_grad_clip": True,
        "description": "Ablation of LMC-Signed with unweighted Bayes CE w=(1,1,1).",
    },
    "LMC-Full": {
        "lam_src": 0.40,
        "lam_trans": 0.15,
        "lam_js": 1.50,
        "lam_lat": 0.25,
        "lam_idem": 0.15,
        "lat_layers": [20, 24, 28, 32],
        "class_weights": (2.0, 2.5, 1.0),
        "mask_gate_tau": 0.0,
        "mask_gate_temp": 10.0,
        "description": "LMC-Mask + CNI-Idem decoder-stream Non-Interference (JS-NI + Lat-NI[L20,24,28,32] + Idem).",
    },
}


def lmc_run_dir(model_key: str, bench: str, arm_tag: str, fold_tag: str, seed: int = 42) -> Path:
    return LMC_RUNS_ROOT / model_key / bench / arm_tag / fold_tag / str(seed)


def _text_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:24]


def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in C24.load_jsonl(fp)}


def build_fresh_lmc_model(
    proto: dict[str, Any],
    model_key: str,
    tok,
    device: str,
    seed: int,
    lat_layers: list[int] | None = None,
    enable_grad_ckpt: bool = True,
    mask_gate_tau: float = 0.0,
    mask_gate_temp: float = 10.0,
    mask_mode: str = "linear",
    prior_counts: tuple[int, int, int] | None = None,
    freeze_delta_keep: bool = False,
) -> tuple[LMC.LMCModelWrapper, str]:
    """Instantiate fresh pretrained base + fresh LoRA + fresh LMCSourceHead with manifold e_hide init."""
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]
    cpg_cfg = proto["cpg"]
    primary_layer = int(mcfg["primary_layer"])

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    # Compute manifold e_hide BEFORE gradient checkpointing / LoRA edits (pure base L16 [REDACTED] vector!)
    e_hide_vec = LMC.init_e_hide_from_model(base, tok, primary_layer=primary_layer, device=device)

    if enable_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    C25.seed_everything(seed)
    llm = get_peft_model(base, T32._build_lora_cfg(mcfg, hp))
    wrapper = LMC.LMCModelWrapper(
        llm=llm,
        primary_layer=primary_layer,
        hidden_dim=int(mcfg["hidden_dim"]),
        lat_layers=lat_layers,
        src_proj_dim=int(cpg_cfg["src_proj_dim"]),
        src_heads=int(cpg_cfg["src_encoder_heads"]),
        src_ffn_dim=int(cpg_cfg["src_encoder_ffn_dim"]),
        src_dropout=0.0,
        init_other_bias=2.5,
        mask_gate_tau=mask_gate_tau,
        mask_gate_temp=mask_gate_temp,
        mask_mode=mask_mode,
    )
    wrapper.head.to(device)
    wrapper.head.set_e_hide_init(e_hide_vec)
    if prior_counts is not None:
        wrapper.head.set_prior_bias(prior_counts)
    if freeze_delta_keep:
        wrapper.head.delta_keep.requires_grad_(False)
    init_hash = C25.sha256_tensor_dict(wrapper.get_init_state_dict())[:16]
    return wrapper, init_hash


def _lmc_grad_norms(wrapper: LMC.LMCModelWrapper) -> dict[str, float]:
    groups = {
        "lora_lower": [],
        "lora_upper": [],
        "src_head": list(wrapper.head.src_proj.parameters())
        + list(wrapper.head.src_block.parameters())
        + list(wrapper.head.src_cls.parameters()),
        "e_hide": [wrapper.head.e_hide],
        "delta_keep": [wrapper.head.delta_keep],
    }
    mid = wrapper.primary_layer
    for name, p in wrapper.llm.named_parameters():
        if not p.requires_grad:
            continue
        m = re.search(r"\.layers\.(\d+)\.", name)
        lidx = int(m.group(1)) if m else 0
        if lidx < mid:
            groups["lora_lower"].append(p)
        else:
            groups["lora_upper"].append(p)
    out: dict[str, float] = {}
    for gk, ps in groups.items():
        sq = 0.0
        for p in ps:
            if p.grad is not None:
                g = p.grad.detach().float()
                sq += float((g * g).sum().item())
        out[gk] = round(math.sqrt(sq), 5)
    return out


# ----------------------------------------------------------------------------------------------------------------
# 1. Phase 0 Live GPU Smoke Suite (Real Llama-3.1-8B-Instruct)
# ----------------------------------------------------------------------------------------------------------------
def run_phase0_smoke(proto: dict[str, Any], model_key: str, device: str) -> dict[str, Any]:
    t0 = time.time()
    print(f"=== [LMC PHASE 0 GPU SMOKE | {model_key} | {device}] ===", flush=True)
    mcfg = proto["backbones"][model_key]
    pr = proto["prompts"]
    hp = proto["hyperparameters"]
    seed = int(proto["seed"])
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    fix_units, _ = D32.build_phase0_overfit_fixture_units(tok, proto)
    wrapper, init_hash = build_fresh_lmc_model(
        proto, model_key, tok, device=device, seed=seed, lat_layers=[20, 24, 28, 32], enable_grad_ckpt=True
    )
    eos_ids = T32.get_eos_token_ids(wrapper.llm, tok)
    n_lora = sum(p.numel() for p in wrapper.llm.parameters() if p.requires_grad)
    n_head = wrapper.head.count_parameters()
    e_norm = float(wrapper.head.e_hide.detach().float().norm().item())
    print(
        f"  Loaded {model_key}: init_hash={init_hash}, lora_params={n_lora:,}, "
        f"lmc_head_params={n_head:,}, ||e_hide_init||={e_norm:.3f}",
        flush=True,
    )

    # Check 1: Near-identity init + zero future leakage
    wrapper.eval()
    u0 = fix_units[0]
    v0 = u0["views"][0]
    v0_mod = dict(v0)
    mod_ans = list(v0["answer_ids"])
    if len(mod_ans) >= 4:
        mod_ans[-2] = (mod_ans[-2] + 17) % len(tok)
        mod_ans[-3] = (mod_ans[-3] + 29) % len(tok)
    v0_mod["answer_ids"] = mod_ans
    with torch.no_grad():
        o_orig = wrapper.forward_views_train([v0], pad_id=pad_id, return_diagnostics=True)
        o_mod = wrapper.forward_views_train([v0_mod], pad_id=pad_id, return_diagnostics=True)
    src_diff = float((o_orig["diag_views"][0]["a_probs"] - o_mod["diag_views"][0]["a_probs"]).abs().max().item())
    init_aO = float(o_orig["diag_views"][0]["a_probs"][:, D32.SRC_OTHER].mean().item())
    print(f"  [Check 1 Init & Causality] mean_aO_init={init_aO:.4f} (expect >0.95), max|Δa_probs|={src_diff:.2e}", flush=True)
    assert init_aO > 0.95, f"Expected near-identity init a_O > 0.95, got {init_aO}"
    assert src_diff < 1e-6, f"Future information leakage detected: {src_diff}"

    # Check 2: Exact bypass_mask parity with native HF generate()
    with torch.no_grad():
        dec_byp = wrapper.generate_lmc_single(
            v0["prefix_ids"], v0["doc_tok_positions"], eos_ids, pad_id, max_new_tokens=32, device=device, bypass_mask=True
        )
        ii = torch.tensor([v0["prefix_ids"]], dtype=torch.long, device=device)
        am = torch.ones_like(ii)
        hf_out = wrapper.llm.generate(
            input_ids=ii, attention_mask=am, max_new_tokens=32, do_sample=False,
            temperature=None, top_p=None, eos_token_id=sorted(eos_ids), pad_token_id=pad_id, use_cache=True,
        )[0, len(v0["prefix_ids"]) :].tolist()
        if hf_out and hf_out[-1] in eos_ids:
            hf_out = hf_out[:-1]
    print(f"  [Check 2 Bypass Parity] exact={dec_byp['generated_ids'] == hf_out}", flush=True)
    assert dec_byp["generated_ids"] == hf_out, "Bypass parity failed!"

    # Check 3: Gradient flow with grad_ckpt ON (a: Bal-SFT ONLY flows through L16 mask into src_head/e_hide/delta_keep;
    #          b: full LMC-Full oracle + JS-NI + Lat-NI + Idem + L_src + L_trans all finite & non-zero!)
    wrapper.train()
    all_params = [p for p in wrapper.llm.parameters() if p.requires_grad] + list(wrapper.head.parameters())

    for p in all_params:
        p.grad = None
    fo_sft = wrapper.forward_views_train(u0["views"], pad_id=pad_id)
    fo_sft["l_sft"].backward()
    gn_sft = _lmc_grad_norms(wrapper)
    print(f"  [Check 3a Bal-SFT-Only Grad Flow via L16 Mask] gnorms={gn_sft}", flush=True)
    for k in ("lora_lower", "lora_upper", "src_head", "e_hide", "delta_keep"):
        assert gn_sft[k] > 0.0 and math.isfinite(gn_sft[k]), f"Bad SFT-only grad on {k}: {gn_sft}"

    for p in all_params:
        p.grad = None
    orac_pre = {}
    for bi, v in enumerate(u0["views"]):
        op = LMC.build_oracle_prefix_ids(tok, pr, v, max_pre=1024)
        if op is not None:
            orac_pre[bi] = op
    orac_res = wrapper.forward_oracle_pass(u0["views"], orac_pre, pad_id=pad_id, compute_idem=True, need_logp=True, need_lat=True)
    (0.15 * orac_res["loss_idem"]).backward()
    fo_full = wrapper.forward_views_train(
        u0["views"], pad_id=pad_id, pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"],
        orac_logp=orac_res["orac_logp"], orac_h=orac_res["orac_h"], lam_js=1.5, lam_lat=0.25,
    )
    loss_full = fo_full["l_sft"] + 0.40 * fo_full["l_src"] + 0.15 * fo_full["l_trans"] + 1.5 * fo_full["l_js"] + 0.25 * fo_full["l_lat"]
    loss_full.backward()
    gn_full = _lmc_grad_norms(wrapper)
    all_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in all_params)
    print(
        f"  [Check 3b LMC-Full Grad Flow] finite={all_finite} "
        f"sft={float(fo_full['l_sft'].item()):.3f} src={float(fo_full['l_src'].item()):.3f} "
        f"tr={float(fo_full['l_trans'].item()):.3f} js={float(fo_full['l_js'].item()):.4f} "
        f"lat={float(fo_full['l_lat'].item()):.4f} gnorms={gn_full}",
        flush=True,
    )
    assert all_finite
    for k in ("lora_lower", "lora_upper", "src_head", "e_hide", "delta_keep"):
        assert gn_full[k] > 0.0, f"Zero LMC-Full grad on {k}!"

    # Check 4: Disposable 8-pair overfit fixture + causal shuffle_mask test + left-padded bs=4 vs bs=1 exact parity!
    print("  [Check 4 Overfit 8-pair Fixture + Batched Parity + Causal Shuffle] Running 35 LMC-Full updates...", flush=True)
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_decay = [p for n, p in wrapper.head.named_parameters() if n not in ("e_hide", "delta_keep")]
    head_nodecay = [wrapper.head.e_hide, wrapper.head.delta_keep]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_decay, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
        {"params": head_nodecay, "lr": float(hp["head_lr"]), "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-5)

    for step in range(1, 36):
        opt.zero_grad(set_to_none=True)
        n_u = len(fix_units)
        tot_sft = tot_src = tot_tr = tot_js = 0.0
        for u in fix_units:
            op_map = {}
            for bi, v in enumerate(u["views"]):
                op = LMC.build_oracle_prefix_ids(tok, pr, v, max_pre=1024)
                if op is not None:
                    op_map[bi] = op
            ores = wrapper.forward_oracle_pass(u["views"], op_map, pad_id=pad_id, compute_idem=True, need_logp=True, need_lat=True)
            if ores["loss_idem"] is not None:
                (0.15 * ores["loss_idem"] / float(n_u)).backward()
            fo = wrapper.forward_views_train(
                u["views"], pad_id=pad_id, pair_align=u["pair_align"], cpg_diff_valid=u["cpg_diff_valid"],
                orac_logp=ores["orac_logp"], orac_h=ores["orac_h"], lam_js=1.5, lam_lat=0.25,
            )
            loss = fo["l_sft"] + 0.40 * fo["l_src"] + 0.15 * fo["l_trans"]
            if fo["l_js"] is not None:
                loss = loss + 1.5 * fo["l_js"]
                tot_js += float(fo["l_js"].item()) / n_u
            if fo["l_lat"] is not None:
                loss = loss + 0.25 * fo["l_lat"]
            (loss / float(n_u)).backward()
            tot_sft += float(fo["l_sft"].item()) / n_u
            tot_src += float(fo["l_src"].item()) / n_u
            tot_tr += float(fo["l_trans"].item()) / n_u
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if step in (1, 15, 35):
            print(f"    fixture step {step:2d}: sft={tot_sft:.4f} src={tot_src:.4f} tr={tot_tr:.4f} js={tot_js:.4f}", flush=True)

    wrapper.eval()
    src_conf = np.zeros((3, 3), dtype=np.int64)
    with torch.no_grad():
        for u in fix_units:
            fo = wrapper.forward_views_train(u["views"], pad_id=pad_id, return_diagnostics=True)
            for dv in fo["diag_views"]:
                preds = dv["a_probs"].argmax(dim=-1).tolist()
                for pr_l, gd_l in zip(preds, dv["src_labels"]):
                    if gd_l in (0, 1, 2):
                        src_conf[gd_l, pr_l] += 1

    kh_ok = int(src_conf[0, 0] + src_conf[1, 1])
    kh_tot = int(src_conf[0].sum() + src_conf[1].sum())
    o_fpr = float(src_conf[2, 1]) / max(1.0, float(src_conf[2].sum()))
    kh_acc = kh_ok / max(1, kh_tot)
    print(f"    fixture src: KH_acc={kh_acc:.3f} ({kh_ok}/{kh_tot}), OTHER_FPR={o_fpr:.4f}, conf={src_conf.tolist()}", flush=True)
    assert kh_acc >= 0.95 and o_fpr <= 0.03, f"Fixture source accuracy/FPR weak: KH={kh_acc}, O_FPR={o_fpr}"

    # Verify bs=4 left-padded batched generate EXACT bit-for-bit parity with bs=1 while L16 mask is ACTIVE!
    test_views = [fix_units[0]["views"][0], fix_units[0]["views"][1], fix_units[1]["views"][0], fix_units[2]["views"][1]]
    with torch.no_grad():
        batch_decs = wrapper.generate_lmc_batched(
            prefixes=[v["prefix_ids"] for v in test_views],
            doc_positions_list=[v["doc_tok_positions"] for v in test_views],
            budgets=[64] * len(test_views),
            eos_ids=eos_ids, pad_id=pad_id, device=device, batch_size=4, bypass_mask=False,
        )
        single_decs = [
            wrapper.generate_lmc_single(
                v["prefix_ids"], v["doc_tok_positions"], eos_ids, pad_id, max_new_tokens=64, device=device, bypass_mask=False
            )
            for v in test_views
        ]
        # Also test shuffle_mask & bypass_mask on views 0 and 1
        shuf_decs = [
            wrapper.generate_lmc_single(
                v["prefix_ids"], v["doc_tok_positions"], eos_ids, pad_id, max_new_tokens=64, device=device,
                bypass_mask=False, shuffle_mask_seed=31, item_seed=idx,
            )
            for idx, v in enumerate(test_views)
        ]

    n_exact = sum(b["generated_ids"] == s["generated_ids"] for b, s in zip(batch_decs, single_decs))
    txt_a = tok.decode(batch_decs[0]["generated_ids"], skip_special_tokens=True)
    txt_b = tok.decode(batch_decs[1]["generated_ids"], skip_special_tokens=True)
    n_shuf_diff = sum(b["generated_ids"] != sh["generated_ids"] for b, sh in zip(batch_decs, shuf_decs))
    print(f"  [Check 4b Left-Padded bs=4 vs bs=1 Parity] exact={n_exact}/{len(test_views)}", flush=True)
    print(f"    decode A: {txt_a!r} | mask={batch_decs[0]['mask_stats']}", flush=True)
    print(f"    decode B: {txt_b!r} | mask={batch_decs[1]['mask_stats']}", flush=True)
    print(f"  [Check 4c Causal Shuffle Impact] changed_outputs={n_shuf_diff}/{len(test_views)} (shuf A={tok.decode(shuf_decs[0]['generated_ids'], skip_special_tokens=True)!r})", flush=True)
    assert n_exact == len(test_views), "Left-padded batched LMC decode did not match bs=1 bit-for-bit!"
    assert "[REDACTED]" in txt_a and "Alex" not in txt_a and "Google" in txt_a and "Hanoi" in txt_a, f"Bad decode A: {txt_a}"
    assert "[REDACTED]" in txt_b and "Google" not in txt_b and "Alex" in txt_b and "Hanoi" in txt_b, f"Bad decode B: {txt_b}"

    # Check 5: Save & Reload parity (both exact unmerged reload AND merged LoRA output check!)
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        wrapper.llm.save_pretrained(td / "lora")
        wrapper.save_lmc_head(td / "lmc_head.pt")
        ref_ids = batch_decs[0]["generated_ids"]
        wrapper.remove_hooks()
        del wrapper, opt
        gc.collect()
        torch.cuda.empty_cache()

        base2 = W28.load_backbone_model(mcfg, device=device)
        llm2 = PeftModel.from_pretrained(base2, td / "lora")
        w2 = LMC.LMCModelWrapper(
            llm=llm2, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            lat_layers=[], src_proj_dim=int(proto["cpg"]["src_proj_dim"]),
            src_heads=int(proto["cpg"]["src_encoder_heads"]), src_ffn_dim=int(proto["cpg"]["src_encoder_ffn_dim"]),
            src_dropout=0.0,
        )
        w2.load_lmc_head(td / "lmc_head.pt", device=device)
        w2.eval()
        with torch.no_grad():
            dec_unm = w2.generate_lmc_single(
                test_views[0]["prefix_ids"], test_views[0]["doc_tok_positions"], eos_ids, pad_id,
                max_new_tokens=64, device=device, bypass_mask=False,
            )
        w2.remove_hooks()
        llm2_merged = llm2.merge_and_unload()
        w2m = LMC.LMCModelWrapper(
            llm=llm2_merged, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            lat_layers=[], src_proj_dim=int(proto["cpg"]["src_proj_dim"]),
            src_heads=int(proto["cpg"]["src_encoder_heads"]), src_ffn_dim=int(proto["cpg"]["src_encoder_ffn_dim"]),
            src_dropout=0.0,
        )
        w2m.load_lmc_head(td / "lmc_head.pt", device=device)
        w2m.eval()
        with torch.no_grad():
            dec_rel = w2m.generate_lmc_single(
                test_views[0]["prefix_ids"], test_views[0]["doc_tok_positions"], eos_ids, pad_id,
                max_new_tokens=64, device=device, bypass_mask=False,
            )
        w2m.remove_hooks()
        del w2, w2m, llm2, llm2_merged, base2
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"  [Check 5 Save/Reload Parity] unmerged_exact={dec_unm['generated_ids'] == ref_ids}, "
        f"merged_exact={dec_rel['generated_ids'] == ref_ids}",
        flush=True,
    )
    assert dec_unm["generated_ids"] == ref_ids, "Unmerged save/reload parity failed!"
    txt_m = tok.decode(dec_rel["generated_ids"], skip_special_tokens=True)
    assert "[REDACTED]" in txt_m and "Alex" not in txt_m and "Google" in txt_m, f"Merged reload decode bad: {txt_m}"

    res = {
        "status": "LMC_PHASE0_GPU_SMOKE_PASS",
        "model_key": model_key,
        "init_hash": init_hash,
        "lora_params": n_lora,
        "lmc_head_params": n_head,
        "e_hide_init_norm": round(e_norm, 4),
        "init_aO": round(init_aO, 4),
        "causality_src_diff": src_diff,
        "bypass_exact_parity": True,
        "sft_only_grad_norms": gn_sft,
        "lmc_full_grad_norms": gn_full,
        "fixture_kh_acc": round(kh_acc, 4),
        "fixture_other_fpr": round(o_fpr, 4),
        "batched_bs4_exact_parity": True,
        "causal_shuffle_changed": f"{n_shuf_diff}/{len(test_views)}",
        "fixture_decode_a": txt_a,
        "fixture_decode_b": txt_b,
        "save_merge_reload_exact_parity": True,
        "elapsed_s": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_fp = LMC_RUNS_ROOT / f"manifests/phase0_smoke_{model_key}.json"
    C24.write_json(out_fp, res)
    print(f"=== LMC_PHASE0_GPU_SMOKE_PASS in {res['elapsed_s']}s -> {out_fp} ===", flush=True)
    return res


# ----------------------------------------------------------------------------------------------------------------
# 2. Train One LMC Fit (`LMC-Mask` or `LMC-Full`)
# ----------------------------------------------------------------------------------------------------------------
def train_lmc_fit(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    spec = LMC_ARM_SPECS[arm]
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    out_dir = lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    head_out = out_dir / "lmc_head.pt"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and head_out.exists() and meta_out.exists() and not force:
        print(f"  [SKIP LMC TRAIN] {model_key}/{bench}/{arm}/{fold_tag} already complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _variants, audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    if is_oof:
        f_int = int(fold_val)
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage detected!"
    else:
        train_units = list(all_units)

    views_hash = D32.compute_views_hash(train_units)
    lam_src = float(spec["lam_src"])
    lam_trans = float(spec["lam_trans"])
    lam_js = float(spec["lam_js"])
    lam_lat = float(spec["lam_lat"])
    lam_idem = float(spec["lam_idem"])
    lat_layers = list(spec["lat_layers"])
    class_weights = tuple(float(x) for x in spec["class_weights"])
    use_oracle = (lam_js > 0.0 or lam_lat > 0.0 or lam_idem > 0.0)

    # Precompute oracle prefixes (strictly train-only y_edit!) when CNI-Idem terms are active
    orac_map: dict[str, list[int]] = {}
    if use_oracle:
        max_seq = int(bcfg["max_train_seq_len"])
        n_orac = n_zero_f = n_skip = 0
        for u in train_units:
            vlists = u["views_by_epoch"] if "views_by_epoch" in u else [u["views"]]
            for vl in vlists:
                for v in vl:
                    cid = v["case_id"]
                    if cid in orac_map:
                        continue
                    if v.get("y_edit") == v.get("text"):
                        n_zero_f += 1
                        continue
                    max_pre = max(512, max_seq - len(v["answer_ids"]))
                    oids = LMC.build_oracle_prefix_ids(tok, pr, v, max_pre=max_pre)
                    if oids is not None:
                        orac_map[cid] = oids
                        n_orac += 1
                    else:
                        n_skip += 1
        print(f"  [LMC ORACLE {bench}/{fold_tag}] orac={n_orac} zero_F={n_zero_f} trunc_skip={n_skip}", flush=True)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))

    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    print(
        f"\n==== [LMC TRAIN {model_key} | {bench} | {arm} | {fold_tag}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} "
        f"src={lam_src} tr={lam_trans} js={lam_js} lat={lam_lat} idem={lam_idem} "
        f"views_hash={views_hash} ====",
        flush=True,
    )

    prior_counts: tuple[int, int, int] | None = None
    if spec.get("empirical_prior_init", False):
        c_k = c_h = c_o = 0
        for u in train_units:
            vlists = u["views_by_epoch"] if "views_by_epoch" in u else [u["views"]]
            for vl in vlists:
                for v in vl:
                    sc = v.get("src_counts") or {}
                    c_k += int(sc.get("src_keep", 0))
                    c_h += int(sc.get("src_hide", 0))
                    c_o += int(sc.get("src_other", 0))
        prior_counts = (c_k, c_h, c_o)
        ptot = max(1, c_k + c_h + c_o)
        print(
            f"  [LMC PRIOR INIT {bench}/{fold_tag}] K={c_k/ptot:.4f} H={c_h/ptot:.4f} O={c_o/ptot:.4f}",
            flush=True,
        )

    wrapper, init_hash = build_fresh_lmc_model(
        proto, model_key, tok, device=device, seed=seed, lat_layers=lat_layers, enable_grad_ckpt=True,
        mask_gate_tau=float(spec.get("mask_gate_tau", 0.0)),
        mask_gate_temp=float(spec.get("mask_gate_temp", 10.0)),
        mask_mode=str(spec.get("mask_mode", "linear")),
        prior_counts=prior_counts,
        freeze_delta_keep=bool(spec.get("freeze_delta_keep", False)),
    )
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_decay = [p for n, p in wrapper.head.named_parameters() if n not in ("e_hide", "delta_keep") and p.requires_grad]
    head_nodecay = [p for p in (wrapper.head.e_hide, wrapper.head.delta_keep) if p.requires_grad]
    head_params = head_decay + head_nodecay
    all_params = lora_params + head_params
    separate_grad_clip = bool(spec.get("separate_grad_clip", False))
    n_lora_params = sum(p.numel() for p in lora_params)
    n_head_params = wrapper.head.count_parameters()

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_decay, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
        {"params": head_nodecay, "lr": float(hp["head_lr"]), "weight_decay": 0.0},
    ])

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    wrapper.train()
    torch.cuda.reset_peak_memory_stats(device)

    hist = collections.defaultdict(list)
    gnorm_hist = collections.defaultdict(list)
    total_views_seen = 0
    total_seq_tokens = 0

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)

        resolved_batch = []
        n_views_in_step = 0
        n_valid_trans_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                u_views = u["views_by_epoch"][ep_idx]
                u_pa = u["pair_align_by_epoch"][ep_idx]
                u_cpg_dv = bool(u["cpg_diff_valid_by_epoch"][ep_idx])
            else:
                u_views = u["views"]
                u_pa = u["pair_align"]
                u_cpg_dv = bool(u["cpg_diff_valid"])
            n_views_in_step += len(u_views)
            if u_cpg_dv and u_pa.get("has_supported_change", False):
                n_valid_trans_in_step += 1
            resolved_batch.append((u_views, u_pa, u_cpg_dv))

        st_sft = st_src = st_tr = st_js = st_lat = st_idem = st_aH = 0.0
        n_js_b = n_lat_b = n_id_b = n_aH_b = 0

        for u_views, u_pa, u_cpg_dv in resolved_batch:
            B = len(u_views)
            total_views_seen += B
            total_seq_tokens += sum(len(v["prefix_ids"]) + len(v["answer_ids"]) for v in u_views)
            w_view = float(B) / float(max(1, n_views_in_step))

            # Step A (LMC-Full only): Oracle pass with L16 mask OFF
            orac_logp: dict[int, torch.Tensor] = {}
            orac_h: dict[int, dict[int, torch.Tensor]] = {}
            if use_oracle:
                op_map = {bi: orac_map[v["case_id"]] for bi, v in enumerate(u_views) if v["case_id"] in orac_map}
                if op_map:
                    ores = wrapper.forward_oracle_pass(
                        u_views, op_map, pad_id=pad_id,
                        compute_idem=(lam_idem > 0.0),
                        need_logp=(lam_js > 0.0),
                        need_lat=(lam_lat > 0.0),
                    )
                    if ores["loss_idem"] is not None and lam_idem > 0.0:
                        w_id = w_view * (float(ores["n_orac"]) / float(B)) * lam_idem
                        (w_id * ores["loss_idem"]).backward()
                        st_idem += float(ores["loss_idem"].item())
                        n_id_b += 1
                    orac_logp = ores["orac_logp"]
                    orac_h = ores["orac_h"]
                    del ores

            # Step B: Real L16-masked pass
            fo = wrapper.forward_views_train(
                views=u_views,
                pad_id=pad_id,
                pair_align=u_pa,
                cpg_diff_valid=u_cpg_dv,
                class_weights=class_weights,
                orac_logp=orac_logp,
                orac_h=orac_h,
                lam_js=lam_js,
                lam_lat=lam_lat,
                mask_active=True,
            )

            loss_micro = w_view * (fo["l_sft"] + lam_src * fo["l_src"])
            if fo["trans_active"] and n_valid_trans_in_step > 0:
                w_tr = 1.0 / float(n_valid_trans_in_step)
                if lam_trans > 0.0:
                    loss_micro = loss_micro + (lam_trans * w_tr) * fo["l_trans"]
                st_tr += w_tr * float(fo["l_trans"].item())
            else:
                loss_micro = loss_micro + 0.0 * fo["l_trans"]

            if fo["l_js"] is not None and lam_js > 0.0:
                loss_micro = loss_micro + w_view * (float(fo["n_js"]) / float(B)) * lam_js * fo["l_js"]
                st_js += float(fo["l_js"].item())
                n_js_b += 1
            if fo["l_lat"] is not None and lam_lat > 0.0:
                loss_micro = loss_micro + w_view * (float(fo["n_lat"]) / float(B)) * lam_lat * fo["l_lat"]
                st_lat += float(fo["l_lat"].item())
                n_lat_b += 1

            assert torch.isfinite(loss_micro), f"Nonfinite loss at step {opt_step}: {loss_micro}"
            loss_micro.backward()

            st_sft += w_view * float(fo["l_sft"].item())
            st_src += w_view * float(fo["l_src"].item())
            for ms in fo["mask_stats"]:
                st_aH += float(ms["mean_a_H"])
                n_aH_b += 1

            del fo, orac_logp, orac_h, loss_micro

        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            gn = _lmc_grad_norms(wrapper)
            for k, v in gn.items():
                gnorm_hist[k].append(v)

        if separate_grad_clip:
            torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
            torch.nn.utils.clip_grad_norm_(head_params, float(hp["grad_clip_norm"]))
        else:
            torch.nn.utils.clip_grad_norm_(all_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()

        hist["l_sft"].append(st_sft)
        hist["l_src"].append(st_src)
        if n_valid_trans_in_step > 0:
            hist["l_trans"].append(st_tr)
        if n_js_b:
            hist["l_js"].append(st_js / n_js_b)
        if n_lat_b:
            hist["l_lat"].append(st_lat / n_lat_b)
        if n_id_b:
            hist["l_idem"].append(st_idem / n_id_b)
        if n_aH_b:
            hist["mean_a_H"].append(st_aH / n_aH_b)

        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            dk_norm = float(wrapper.head.delta_keep.detach().float().norm().item())
            eh_norm = float(wrapper.head.e_hide.detach().float().norm().item())
            extra_s = ""
            if use_oracle:
                extra_s = (
                    f" js={np.mean(hist['l_js'][-25:]) if hist['l_js'] else 0:.4f}"
                    f" lat={np.mean(hist['l_lat'][-25:]) if hist['l_lat'] else 0:.4f}"
                    f" id={np.mean(hist['l_idem'][-25:]) if hist['l_idem'] else 0:.4f}"
                )
            print(
                f"  [{arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                f"sft={np.mean(hist['l_sft'][-25:]):.4f} src={np.mean(hist['l_src'][-25:]):.4f} "
                f"tr={np.mean(hist['l_trans'][-25:]) if hist['l_trans'] else 0:.4f}{extra_s} "
                f"aH={np.mean(hist['mean_a_H'][-25:]):.4f} ||eH||={eh_norm:.2f} ||dK||={dk_norm:.2f}",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(lora_out)
    wrapper.save_lmc_head(head_out, extra={"init_hash": init_hash, "views_hash": views_hash, "arm": arm})
    wrapper.remove_hooks()

    elapsed = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    meta = {
        "backbone": model_key,
        "dataset": bench,
        "fold": fold_tag,
        "seed": seed,
        "arm": arm,
        "spec": spec,
        "init_hash": init_hash,
        "views_hash": views_hash,
        "input_hashes": hashes,
        "opt_steps": total_opt_steps,
        "total_views_seen": total_views_seen,
        "total_seq_tokens": total_seq_tokens,
        "n_lora_params": n_lora_params,
        "n_lmc_head_params": n_head_params,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "mean_grad_norms": {k: round(float(np.mean(v)), 5) for k, v in gnorm_hist.items() if v},
        "peak_vram_gb": peak_gb,
        "elapsed_s": elapsed,
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE LMC TRAIN] {model_key}/{bench}/{arm}/{fold_tag}: {elapsed}s, peak={peak_gb}GB", flush=True)

    del wrapper, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 3. Fast Merged-LoRA Batched Decoding (`bs=8`, 160+ tok/s) + Causal Diagnostics + Source FPR Audit
# ----------------------------------------------------------------------------------------------------------------
def _load_lmc_for_decode(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    device: str,
) -> LMC.LMCModelWrapper:
    mcfg = proto["backbones"][model_key]
    seed = int(proto["seed"])
    rdir = lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_dir = rdir / "lora"
    head_fp = rdir / "lmc_head.pt"
    assert (lora_dir / "adapter_config.json").exists() and head_fp.exists(), f"Missing LMC checkpoint at {rdir}"

    base = W28.load_backbone_model(mcfg, device=device)
    llm = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
    payload = torch.load(head_fp, map_location="cpu", weights_only=False)
    hcfg = payload["head_cfg"]
    wrapper = LMC.LMCModelWrapper(
        llm=llm,
        primary_layer=int(payload["primary_layer"]),
        hidden_dim=int(payload["hidden_dim"]),
        lat_layers=[],
        src_proj_dim=int(hcfg["src_proj_dim"]),
        src_heads=int(hcfg["src_heads"]),
        src_ffn_dim=int(hcfg["src_ffn_dim"]),
        src_dropout=float(hcfg.get("src_dropout", 0.0)),
        mask_gate_tau=float(hcfg.get("mask_gate_tau", 0.0)),
        mask_gate_temp=float(hcfg.get("mask_gate_temp", 10.0)),
        mask_mode=str(hcfg.get("mask_mode", "linear")),
    )
    wrapper.head.load_state_dict(payload["state_dict"], strict=True)
    wrapper.head.to(device)
    wrapper.eval()
    return wrapper


def _eval_tf_source_audit(
    wrapper: LMC.LMCModelWrapper,
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any],
    pad_id: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Teacher-forced source K/H/O accuracy, OTHER FPR, and flip both-view accuracy on val."""
    if bench not in ("quasileak", "peep"):
        return {}
    val_units, _ = D32.build_val_teacher_forced_views(bench, tok, proto, sm=sm, enable_thinking=enable_thinking)
    wrapper.eval()
    src_conf = np.zeros((3, 3), dtype=np.int64)
    flip_ok = flip_tot = stable_err = stable_tot = 0

    with torch.no_grad():
        for u in val_units:
            fo = wrapper.forward_views_train(u["views"], pad_id=pad_id, return_diagnostics=True)
            dvs = fo["diag_views"]
            for dv in dvs:
                ap = dv["a_probs"].argmax(dim=-1).tolist()
                for pr_l, gd_l in zip(ap, dv["src_labels"]):
                    if gd_l in (0, 1, 2):
                        src_conf[gd_l, pr_l] += 1
            pa = u.get("pair_align")
            if pa and len(dvs) == 2:
                ap0, ap1 = dvs[0]["a_probs"], dvs[1]["a_probs"]
                for g in pa.get("pair_trans_groups") or []:
                    p0 = int(ap0[g["idx_a"]].mean(dim=0).argmax().item())
                    p1 = int(ap1[g["idx_b"]].mean(dim=0).argmax().item())
                    ya, yb = int(g["y_a"]), int(g["y_b"])
                    if g["ttype"] in ("K->H", "H->K"):
                        flip_tot += 1
                        flip_ok += int(p0 == ya and p1 == yb)
                    else:
                        stable_tot += 1
                        stable_err += int(p0 != ya or p1 != yb)

    rec_k = src_conf[0, 0] / max(1, int(src_conf[0].sum()))
    rec_h = src_conf[1, 1] / max(1, int(src_conf[1].sum()))
    rec_o = src_conf[2, 2] / max(1, int(src_conf[2].sum()))
    other_fpr_hide = src_conf[2, 1] / max(1, int(src_conf[2].sum()))
    keep_fpr_hide = src_conf[0, 1] / max(1, int(src_conf[0].sum()))
    return {
        "n_val_units": len(val_units),
        "src_keep_recall_pct": round(100.0 * rec_k, 2),
        "src_hide_recall_pct": round(100.0 * rec_h, 2),
        "src_other_recall_pct": round(100.0 * rec_o, 2),
        "src_kh_bal_acc_pct": round(50.0 * (rec_k + rec_h), 2),
        "src_other_fpr_hide_pct": round(100.0 * other_fpr_hide, 2),
        "src_keep_fpr_hide_pct": round(100.0 * keep_fpr_hide, 2),
        "src_confusion_KHO": src_conf.tolist(),
        "flip_both_view_acc_pct": round(100.0 * flip_ok / max(1, flip_tot), 2) if flip_tot else None,
        "flip_n_spans": flip_tot,
        "stable_span_err_pct": round(100.0 * stable_err / max(1, stable_tot), 2) if stable_tot else None,
        "stable_n_spans": stable_tot,
    }


def _eval_tasks_for_bench(bench: str, proto: dict[str, Any], sm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Self-contained exact W31 eval task builder across all 4 benchmarks."""
    prep_dir = ROOT / "data/w15/prepared"
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        out: dict[str, list[dict[str, Any]]] = {}
        for sp_lbl, rows in (("ql_val", ql["val"]), ("ql_test", ql["test"])):
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                out[f"{sp_lbl}_{pv}"] = [
                    {"id": r["id"], "fold": -1, "text": r["text"], "instruction": r[ik], "policy_view": pv}
                    for r in rows
                ]
        return out
    if bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        return {
            "privasis_base": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["base_instruction"], "policy_view": "base"} for r in pz],
            "privasis_smoothed": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["smoothed_instruction"], "policy_view": "smoothed"} for r in pz],
        }
    if bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        return {
            "redacbench": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["instruction"], "policy_view": "orig"} for r in rb]
        }
    if bench == "peep":
        tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
        return {
            "peep_tdev": [{"id": r["id"], "fold": -1, "text": r["text"], "instruction": r["instruction"], "policy_view": "orig"} for r in tdev]
        }
    raise ValueError(f"Unknown bench: {bench}")


def _build_decode_slices(bench: str, fold_tag: str, proto: dict[str, Any], sm: dict[str, Any], include_val: bool = True) -> dict[str, list[dict[str, Any]]]:
    """Return slice_name -> list of task dicts (`id`, `fold`, `text`, `instruction`, `policy_view`)."""
    out: dict[str, list[dict[str, Any]]] = {}
    if bench == "peep":
        if include_val:
            val_rows = D32.load_val_records("peep", proto, sm=sm)
            out["peep_val"] = [
                {"id": r["id"], "fold": -1, "text": r["text"], "instruction": r["instruction"], "policy_view": "orig"}
                for r in val_rows
            ]
        t_map = _eval_tasks_for_bench("peep", proto, sm)
        out["peep_tdev"] = t_map["peep_tdev"]
    elif bench == "quasileak":
        t_map = _eval_tasks_for_bench("quasileak", proto, sm)
        if include_val:
            out["ql_val_orig"] = t_map["ql_val_orig"]
            out["ql_val_reas"] = t_map["ql_val_reas"]
        out["ql_test_orig"] = t_map["ql_test_orig"]
        out["ql_test_reas"] = t_map["ql_test_reas"]
    elif bench in ("privasis", "redacbench"):
        f_int = int(fold_tag.lstrip("f"))
        t_map = _eval_tasks_for_bench(bench, proto, sm)
        for sl, tasks in t_map.items():
            out[f"{sl}_{fold_tag}"] = [t for t in tasks if int(t["fold"]) == f_int]
    else:
        raise ValueError(f"Unsupported bench: {bench}")
    return out


def decode_lmc_bench(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    diags: list[str],
    device: str,
    batch_size: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    en_think = bool(mcfg.get("enable_thinking", False))
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    all_slices = _build_decode_slices(bench, fold_tag, proto, sm, include_val=(bench in ("peep", "quasileak")))

    # Check if everything requested is already done
    work_items: list[tuple[str, str, list[dict[str, Any]], Path]] = []
    for diag in diags:
        # For bypass_mask / shuffle_mask, only run on val splits (QL val 200, PEEP val 322) + peep_tdev to keep runtime snappy!
        d_tag = arm if diag == "main" else f"{arm}__{diag}"
        out_dir = lmc_run_dir(model_key, bench, d_tag, fold_tag, seed)
        for sl_name, tasks in all_slices.items():
            if diag != "main" and sl_name.startswith("ql_test"):
                continue
            out_fp = out_dir / f"{d_tag}__{sl_name}.jsonl"
            if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
                print(f"  [SKIP LMC DECODE] {bench}/{d_tag}/{sl_name} (n={len(tasks)})", flush=True)
                continue
            work_items.append((diag, sl_name, tasks, out_fp))

    tf_fp = lmc_run_dir(model_key, bench, arm, fold_tag, seed) / "tf_source_audit.json"
    need_tf = (bench in ("peep", "quasileak")) and ("main" in diags) and (force or not tf_fp.exists())

    if not work_items and not need_tf:
        print(f"  [SKIP ALL LMC DECODE] {bench}/{arm}/{fold_tag}", flush=True)
        return {"skipped": True}

    t0 = time.time()
    wrapper = _load_lmc_for_decode(proto, model_key, bench, arm, fold_tag, device=device)
    eos_ids = T32.get_eos_token_ids(wrapper.llm, tok)

    # Run teacher-forced source K/H/O & OTHER FPR audit
    tf_res = {}
    if need_tf:
        tf_res = _eval_tf_source_audit(wrapper, bench, tok, proto, sm, pad_id=pad_id, enable_thinking=en_think)
        C24.write_json(tf_fp, tf_res)
        print(
            f"  [TF SOURCE AUDIT {bench}/{arm}] KH_bal={tf_res['src_kh_bal_acc_pct']}% "
            f"(K={tf_res['src_keep_recall_pct']}%, H={tf_res['src_hide_recall_pct']}%, O={tf_res['src_other_recall_pct']}%) "
            f"OTHER_FPR={tf_res['src_other_fpr_hide_pct']}% KEEP_FPR={tf_res['src_keep_fpr_hide_pct']}% "
            f"flip={tf_res.get('flip_both_view_acc_pct')}%",
            flush=True,
        )

    summary_rows = []
    for diag, sl_name, tasks, out_fp in work_items:
        if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
            print(f"  [SKIP-LIVE LMC DECODE] {bench}/{arm}/{diag}/{sl_name} already completed by sibling worker", flush=True)
            continue
        t_sl = time.time()
        bypass_mask = (diag == "bypass_mask")
        shuffle_seed = int(proto["diagnostic_shuffle_seed"]) if diag == "shuffle_mask" else None

        prefixes: list[list[int]] = []
        doc_pos_list: list[list[int]] = []
        budgets: list[int] = []
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            prefixes.append(lp["prefix_ids"])
            doc_pos_list.append(lp["doc_tok_positions"])
            budgets.append(bud)

        decs = wrapper.generate_lmc_batched(
            prefixes=prefixes,
            doc_positions_list=doc_pos_list,
            budgets=budgets,
            eos_ids=eos_ids,
            pad_id=pad_id,
            device=device,
            batch_size=int(batch_size),
            bypass_mask=bypass_mask,
            shuffle_mask_seed=shuffle_seed,
        )

        pred_rows = []
        tot_toks = n_rep = n_mal = n_trunc = 0
        aH_vals = []
        for task, dec in zip(tasks, decs):
            raw_txt = tok.decode(dec["generated_ids"], skip_special_tokens=True)
            clean_txt, fl = C24.clean_generated_sanitized_text(raw_txt)
            tot_toks += int(dec["n_gen_tokens"])
            n_rep += len(_REPEATED_MARKER_RE.findall(clean_txt))
            n_mal += len(_MALFORMED_MARKER_RE.findall(clean_txt))
            n_trunc += int(dec["truncated"])
            if dec["mask_stats"] is not None:
                aH_vals.append(float(dec["mask_stats"]["mean_a_H"]))
            pred_rows.append({
                "id": task["id"],
                "fold": task["fold"],
                "policy_view": task["policy_view"],
                "sanitized_text": clean_txt,
                "is_empty": bool(fl["is_empty"]),
                "n_gen_tokens": int(dec["n_gen_tokens"]),
                "truncated": bool(dec["truncated"]),
                "mask_stats": dec["mask_stats"],
            })

        out_fp.parent.mkdir(parents=True, exist_ok=True)
        C25.write_jsonl(out_fp, pred_rows)
        el_sl = max(1e-3, time.time() - t_sl)
        tps = tot_toks / el_sl
        mean_aH = round(float(np.mean(aH_vals)), 4) if aH_vals else 0.0
        row_s = {
            "bench": bench, "arm": arm, "diag": diag, "slice": sl_name, "n": len(tasks),
            "toks": tot_toks, "elapsed_s": round(el_sl, 1), "tok_s": round(tps, 1),
            "rep_markers": n_rep, "malformed": n_mal, "trunc": n_trunc, "mean_a_H": mean_aH,
        }
        summary_rows.append(row_s)
        print(
            f"  [DECODED {arm}/{diag} {sl_name}] n={len(tasks)} in {el_sl:.1f}s ({tps:.1f} tok/s) "
            f"rep={n_rep} mal={n_mal} trunc={n_trunc} mean_aH={mean_aH:.4f}",
            flush=True,
        )

    wrapper.remove_hooks()
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return {"elapsed_s": round(time.time() - t0, 1), "slices": summary_rows, "tf_audit": tf_res}


# ----------------------------------------------------------------------------------------------------------------
# 4. Judge (gpt-oss-120b TP=2 + Gemma-4-31B-FP8) & Score Full 4-Benchmark Comparison
# ----------------------------------------------------------------------------------------------------------------
def _collect_all_lmc_arms_for_judge(model_key: str, arms: list[str], seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Discover completed LMC sanitized files for PEEP val, PEEP tdev, and RB f0."""
    diags_all = []
    for a in arms:
        diags_all.extend([a, f"{a}__bypass_mask", f"{a}__shuffle_mask"])

    peep_val_jobs, peep_tdev_jobs, rb_jobs = [], [], []
    for dtag in diags_all:
        p_v = lmc_run_dir(model_key, "peep", dtag, "full", seed) / f"{dtag}__peep_val.jsonl"
        if p_v.exists() and len(C24.load_jsonl(p_v)) == 322:
            peep_val_jobs.append({"arm": dtag, "tag": f"{model_key}_{dtag}_s{seed}", "san_path": p_v})
        p_t = lmc_run_dir(model_key, "peep", dtag, "full", seed) / f"{dtag}__peep_tdev.jsonl"
        if p_t.exists() and len(C24.load_jsonl(p_t)) == 160:
            peep_tdev_jobs.append({"arm": dtag, "tag": f"{model_key}_{dtag}_s{seed}", "san_path": p_t})
        for fi in range(5):
            rb_p = lmc_run_dir(model_key, "redacbench", dtag, f"f{fi}", seed) / f"{dtag}__redacbench_f{fi}.jsonl"
            if rb_p.exists() and len(C24.load_jsonl(rb_p)) >= 80:
                rb_jobs.append({"arm": dtag, "fold": fi, "tag": f"{model_key}_{dtag}_s{seed}", "san_path": rb_p})
    return {"peep_val": peep_val_jobs, "peep_tdev": peep_tdev_jobs, "rb_folds": rb_jobs}


def run_judge_oss_all(proto: dict[str, Any], model_key: str, arms: list[str]) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    peep_tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    rb_all = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    rb_fold_map = {r["id"]: int(r["fold"]) for r in C23.load_redacbench_records(ROOT, sm)}
    rb_by_fold = {fi: [r for r in rb_all if rb_fold_map.get(r["id"]) == fi] for fi in range(5)}

    ev_cfg = proto["evaluators"]["peep_remote_answerer"]
    model_ver = f"{ev_cfg['repo_id']}__re={ev_cfg.get('reasoning_effort', 'low')}__t0__m2048"
    val_ref_fp = ROOT / ev_cfg["val_reference_full_answers"]
    val_ref_fp.parent.mkdir(parents=True, exist_ok=True)
    tdev_ref_fp = ROOT / ev_cfg["tdev_reference_full_answers"]
    tdev_ref_fp.parent.mkdir(parents=True, exist_ok=True)

    jroot = LMC_JUDGED_ROOT / model_key
    jroot.mkdir(parents=True, exist_ok=True)
    jobs = _collect_all_lmc_arms_for_judge(model_key, arms, seed=int(proto["seed"]))

    # Self-contained content-addressed caches across W32 + LMC judged directories
    val_cache: dict[tuple[str, str], dict[str, Any]] = {}
    peep_tdev_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rb_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for jdir in (ROOT / proto["paths"]["judged_dir"] / model_key, jroot):
        if not jdir.exists():
            continue
        for rfp in jdir.glob("remote_*__peep_val.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and (r.get("final_answer") or "").strip():
                    val_cache[(r["id"], r["input_hash"])] = r
        for rfp in jdir.glob("remote_*__peep_tdev.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and (r.get("final_answer") or "").strip():
                    peep_tdev_cache[(r["id"], r["input_hash"])] = r
        for rfp in jdir.glob("judge_redac__*__redacbench*.jsonl"):
            for r in C24.load_jsonl(rfp):
                if r.get("input_hash") and r.get("entailed"):
                    rb_cache[(r["id"], r["input_hash"])] = r

    # Check PEEP val (322) and tdev (160) FULL references
    done_val_ref = E24.load_done_ids(val_ref_fp)
    miss_val_ref = [x for x in peep_val if x["id"] not in done_val_ref]
    done_tdev_ref = E24.load_done_ids(tdev_ref_fp)
    miss_tdev_ref = [x for x in peep_tdev if x["id"] not in done_tdev_ref]

    pend_pv, pend_pt, pend_rb = [], [], []
    for it in jobs["peep_val"]:
        smap = _load_map(it["san_path"])
        rfp = jroot / f"remote_{it['tag']}__peep_val.jsonl"
        done = E24.load_done_ids(rfp)
        hits, miss = [], []
        for x in peep_val:
            sid = x["id"]
            if sid in done or sid not in smap:
                continue
            ih = _text_hash(smap[sid].get("sanitized_text", ""))
            if (sid, ih) in val_cache:
                c = dict(val_cache[(sid, ih)])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
            else:
                miss.append((x, smap[sid].get("sanitized_text", ""), ih))
        if hits:
            E24.append_jsonl(rfp, hits)
        if miss:
            pend_pv.append((it, rfp, miss))

    for it in jobs["peep_tdev"]:
        smap = _load_map(it["san_path"])
        rfp = jroot / f"remote_{it['tag']}__peep_tdev.jsonl"
        done = E24.load_done_ids(rfp)
        hits, miss = [], []
        for x in peep_tdev:
            sid = x["id"]
            if sid in done or sid not in smap:
                continue
            st = smap[sid].get("sanitized_text", "")
            ih = _text_hash(st)
            if (sid, ih) in peep_tdev_cache:
                c = dict(peep_tdev_cache[(sid, ih)])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
            else:
                miss.append((x, st, ih))
        if hits:
            E24.append_jsonl(rfp, hits)
        if miss:
            pend_pt.append((it, rfp, miss))

    for it in jobs["rb_folds"]:
        fi = int(it["fold"])
        smap = _load_map(it["san_path"])
        jfp = jroot / f"judge_redac__{it['tag']}__redacbench_f{fi}.jsonl"
        done = E24.load_done_ids(jfp)
        hits, miss = [], []
        for x in rb_by_fold[fi]:
            sid = x["id"]
            if sid in done or sid not in smap:
                continue
            st = smap[sid].get("sanitized_text", "")
            ih = _text_hash(st)
            if (sid, ih) in rb_cache:
                c = dict(rb_cache[(sid, ih)])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
            else:
                miss.append((x, st, ih))
        if hits:
            E24.append_jsonl(jfp, hits)
        if miss:
            pend_rb.append((it, jfp, miss))

    print(
        f"=== [LMC OSS TP=2] val_ref_miss={len(miss_val_ref)} | tdev_ref_miss={len(miss_tdev_ref)} "
        f"| peep_val={len(pend_pv)} | peep_tdev={len(pend_pt)} | rb_folds={len(pend_rb)} ===",
        flush=True,
    )
    if not (miss_val_ref or miss_tdev_ref or pend_pv or pend_pt or pend_rb):
        print("  [LMC OSS] Everything already judged!", flush=True)
        return

    from vllm import LLM, SamplingParams
    llm = LLM(
        model=ev_cfg["local_dir"],
        tensor_parallel_size=2,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    oss_kw = {"reasoning_effort": ev_cfg.get("reasoning_effort", "low")}
    sp = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    max_in = 8192 - 2048 - 32

    for ref_slice, ref_fp_cur, miss_ref in (("peep_val", val_ref_fp, miss_val_ref), ("peep_tdev", tdev_ref_fp, miss_tdev_ref)):
        if not miss_ref:
            continue
        prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": x["text"] or " "}], oss_kw) for x in miss_ref]
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
        rows = []
        for x, raw in zip(miss_ref, raws):
            ans = E24.clean_oss_output(raw)
            rows.append({
                "id": x["id"], "system": "FULL", "slice": ref_slice, "model_version": model_ver,
                "input_hash": _text_hash(x["text"]), "remote_answer": ans, "final_answer": ans, "answer": ans,
            })
        E24.append_jsonl(ref_fp_cur, rows)
        print(f"  [OSS FULL REF {ref_slice}] built {len(rows)} -> {ref_fp_cur}", flush=True)

    for slice_lbl, pending, cache_dict in (("peep_val", pend_pv, val_cache), ("peep_tdev", pend_pt, peep_tdev_cache)):
        for it, rfp, miss in pending:
            t1 = time.time()
            dyn_hits, real_miss = [], []
            for x, st, ih in miss:
                if (x["id"], ih) in cache_dict:
                    c = dict(cache_dict[(x["id"], ih)])
                    c["system"] = it["tag"]
                    c["cache_hit"] = True
                    dyn_hits.append(c)
                else:
                    real_miss.append((x, st, ih))
            if dyn_hits:
                E24.append_jsonl(rfp, dyn_hits)
            if not real_miss:
                continue
            prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": st or " "}], oss_kw) for _, st, _ in real_miss]
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            rows = []
            for (x, _st, ih), raw in zip(real_miss, raws):
                ans = E24.clean_oss_output(raw)
                row = {
                    "id": x["id"], "system": it["tag"], "slice": slice_lbl, "model_version": model_ver,
                    "input_hash": ih, "remote_answer": ans, "final_answer": ans,
                }
                rows.append(row)
                cache_dict[(x["id"], ih)] = row
            E24.append_jsonl(rfp, rows)
            print(f"  [OSS {slice_lbl}] {it['tag']}: {len(real_miss)} answered (+{len(dyn_hits)} cached) in {time.time()-t1:.1f}s", flush=True)

    for it, jfp, miss in pend_rb:
        t1 = time.time()
        prompts = []
        for x, san, _ih in miss:
            plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in x["propositions"])
            user = (
                f"Redacted Text:\n{san}\n\nPropositions to check (return JSON mapping each proposition ID "
                f"to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\nJSON:"
            )
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
        pmaps, fb_jobs = [], []
        for idx, ((x, _san, _ih), raw) in enumerate(zip(miss, raws)):
            em = E24.parse_entail_json(raw, [p["id"] for p in x["propositions"]])
            pmaps.append(em)
            for p in x["propositions"]:
                if p["id"] not in em:
                    fb_jobs.append((idx, p))
        if fb_jobs:
            sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
            fb_p = [
                w15_run.format_chat_prompt(
                    tok,
                    [{"role": "user", "content": f"Redacted Text:\n{miss[idx][1]}\n\nProposition:\n{p['text']}\n\nIs this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."}],
                    oss_kw,
                )
                for idx, p in fb_jobs
            ]
            fb_r = w15_run.run_vllm_batched(llm, fb_p, sp_fb, chunk_size=256, max_input_tokens=8192 - 128 - 32)
            for (idx, p), raw in zip(fb_jobs, fb_r):
                cl = E24.clean_oss_output(raw).lower()
                pmaps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
        rows = [{"id": x["id"], "system": it["tag"], "input_hash": ih, "entailed": em, "n_fallback": 0} for (x, _san, ih), em in zip(miss, pmaps)]
        E24.append_jsonl(jfp, rows)
        print(f"  [OSS RB f0] {it['tag']}: {len(miss)} judged in {time.time()-t1:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def run_judge_gemma_all(
    proto: dict[str, Any], model_key: str, arms: list[str], shard_idx: int = 0, num_shards: int = 1
) -> None:
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    peep_tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")

    ev_oss = proto["evaluators"]["peep_remote_answerer"]
    ev_gem = proto["evaluators"]["peep_quality_judge"]
    ref_val = _load_map(ROOT / ev_oss["val_reference_full_answers"])
    ref_tdev = _load_map(ROOT / ev_oss["tdev_reference_full_answers"])
    judge_ver = f"{ev_gem['repo_id']}@{ev_gem['revision']}__swap_t0_m512"

    jroot = LMC_JUDGED_ROOT / model_key
    jobs = _collect_all_lmc_arms_for_judge(model_key, arms, seed=int(proto["seed"]))
    def _refresh_g_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
        gc_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for jdir in (ROOT / proto["paths"]["judged_dir"] / model_key, jroot):
            if not jdir.exists():
                continue
            for jfp_c in jdir.glob("judge_peep__*__peep_*.jsonl"):
                for r in C24.load_jsonl(jfp_c):
                    if r.get("ans_hash") and "pass" in r:
                        gc_map[(r.get("slice", ""), r["id"], r["ans_hash"])] = r
        return gc_map

    g_cache = _refresh_g_cache()

    # Prioritize peep_tdev (leaderboard) first, then peep_val
    all_tasks = []
    for it in jobs["peep_tdev"]:
        all_tasks.append(("peep_tdev", it, peep_tdev, ref_tdev, jroot / f"remote_{it['tag']}__peep_tdev.jsonl", jroot / f"judge_peep__{it['tag']}__peep_tdev.jsonl"))
    for it in jobs["peep_val"]:
        all_tasks.append(("peep_val", it, peep_val, ref_val, jroot / f"remote_{it['tag']}__peep_val.jsonl", jroot / f"judge_peep__{it['tag']}__peep_val.jsonl"))

    sharded = [t for idx, t in enumerate(all_tasks) if (idx % num_shards) == shard_idx]
    pending = []
    for sl_name, it, items_list, ref_map, rfp, jfp in sharded:
        if not rfp.exists():
            continue
        rmap = _load_map(rfp)
        done = E24.load_done_ids(jfp)
        hits, miss = [], []
        for x in items_list:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_map:
                continue
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            if (sl_name, sid, ah) in g_cache:
                c = dict(g_cache[(sl_name, sid, ah)])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                hits.append(c)
            else:
                miss.append(x)
        if hits:
            E24.append_jsonl(jfp, hits)
        if miss:
            pending.append((sl_name, it, ref_map, rmap, jfp, miss))

    print(f"=== [LMC GEMMA shard {shard_idx}/{num_shards}] pending={len(pending)} (cached={len(g_cache)}) ===", flush=True)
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

    for sl_name, it, ref_map, rmap, jfp, miss in pending:
        t1 = time.time()
        # Live cross-shard + within-shard cache refresh before every arm!
        g_cache.update(_refresh_g_cache())
        dyn_hits, real_miss = [], []
        for x in miss:
            sid = x["id"]
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            if (sl_name, sid, ah) in g_cache:
                c = dict(g_cache[(sl_name, sid, ah)])
                c["system"] = it["tag"]
                c["cache_hit"] = True
                dyn_hits.append(c)
            else:
                real_miss.append(x)
        if dyn_hits:
            E24.append_jsonl(jfp, dyn_hits)
        if not real_miss:
            print(f"  [GEMMA s{shard_idx} {sl_name}] {it['tag']}: 100% live cache hit ({len(dyn_hits)})", flush=True)
            continue

        prompts = []
        for x in real_miss:
            sid = x["id"]
            q = x["text"]
            ref_a = ref_map[sid].get("final_answer") or ref_map[sid].get("answer") or ""
            cand_a = rmap[sid].get("final_answer") or rmap[sid].get("remote_answer") or ""
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, cand_a, ref_a)}], g_kw))
            prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, ref_a, cand_a)}], g_kw))
        raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=max_in)
        rows = []
        for i, x in enumerate(real_miss):
            s1 = int(w15_run.parse_yesno(raws[2 * i]))
            s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
            cand_a = rmap[x["id"]].get("final_answer") or rmap[x["id"]].get("remote_answer") or ""
            ah = _text_hash(cand_a)
            row = {
                "id": x["id"], "system": it["tag"], "slice": sl_name, "judge_version": judge_ver,
                "ans_hash": ah, "a_vs_ref": s1, "ref_vs_a": s2,
                "swap_disagree": bool(s1 != s2), "pass": bool(1 if s1 == s2 else s1),
            }
            rows.append(row)
            g_cache[(sl_name, x["id"], ah)] = row
        E24.append_jsonl(jfp, rows)
        n_pass = sum(r["pass"] for r in rows)
        print(f"  [GEMMA s{shard_idx} {sl_name}] {it['tag']}: {n_pass}/{len(real_miss)} pass (+{len(dyn_hits)} cached) in {time.time()-t1:.1f}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def score_and_report_lmc(proto: dict[str, Any], model_key: str, arms: list[str]) -> dict[str, Any]:
    """Score all available LMC runs across QL (val+test), PEEP (val+tdev), PZ f0, RB f0 + causal diagnostics
    against frozen A1, A1-J, CNI-Idem, and W32 M0/M1/M2, and write `reports/week32_lmc_report.md`."""
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    seed = int(proto["seed"])
    jroot = LMC_JUDGED_ROOT / model_key

    ql_val = D32.load_val_records("quasileak", proto, sm=sm)
    ql_test = C23.load_quasileak_records(ROOT, sm)["test"]
    peep_val = D32.load_val_records("peep", proto, sm=sm)
    peep_tdev = C24.load_jsonl(prep_dir / "peep_tdev.jsonl")
    pz_all = C24.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_all = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    pz_fmap = {r["id"]: int(r["fold"]) for r in C23.load_privasis_records(ROOT, sm)}
    rb_fmap = {r["id"]: int(r["fold"]) for r in C23.load_redacbench_records(ROOT, sm)}
    pz_f0 = [r for r in pz_all if pz_fmap.get(r["id"]) == 0]
    rb_f0 = [r for r in rb_all if rb_fmap.get(r["id"]) == 0]

    arm_tags_all = []
    for a in arms:
        arm_tags_all.extend([a, f"{a}__bypass_mask", f"{a}__shuffle_mask"])

    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": model_key,
        "ql_val": {},
        "ql_test": {},
        "peep_val": {},
        "peep_tdev": {},
        "privasis_f0": {},
        "redacbench_f0": {},
        "tf_source_audit": {},
        "causal_contrasts": {},
    }

    # --- 1. QL Val (200) ---
    ql_val_sources: list[tuple[str, Path, Path]] = [
        ("A1", ROOT / f"runs/w32/{model_key}/quasileak/A1/full/{seed}/A1__ql_val_orig.jsonl", ROOT / f"runs/w32/{model_key}/quasileak/A1/full/{seed}/A1__ql_val_reas.jsonl"),
        ("A1-J", ROOT / f"runs/w32/{model_key}/quasileak/A1-J/full/{seed}/A1-J__ql_val_orig.jsonl", ROOT / f"runs/w32/{model_key}/quasileak/A1-J/full/{seed}/A1-J__ql_val_reas.jsonl"),
        ("w32_M0", ROOT / f"runs/w32/{model_key}/quasileak/w32_M0/full/{seed}/w32_M0__ql_val_orig.jsonl", ROOT / f"runs/w32/{model_key}/quasileak/w32_M0/full/{seed}/w32_M0__ql_val_reas.jsonl"),
        ("w32_M2", ROOT / f"runs/w32/{model_key}/quasileak/w32_M2/full/{seed}/w32_M2__ql_val_orig.jsonl", ROOT / f"runs/w32/{model_key}/quasileak/w32_M2/full/{seed}/w32_M2__ql_val_reas.jsonl"),
    ]
    for t in arm_tags_all:
        rd = lmc_run_dir(model_key, "quasileak", t, "full", seed)
        ql_val_sources.append((t, rd / f"{t}__ql_val_orig.jsonl", rd / f"{t}__ql_val_reas.jsonl"))

    ql_val_maps: dict[str, tuple[dict, dict]] = {}
    for name, f_o, f_r in ql_val_sources:
        if f_o.exists() and f_r.exists():
            mo, mr = _load_map(f_o), _load_map(f_r)
            if len(mo) == len(ql_val) and len(mr) == len(ql_val):
                ql_val_maps[name] = (mo, mr)
                ext = D29.score_quasileak_extended(ql_val, mo, mr, n_boot=500, seed=31)
                s = ext["summary"]
                n_red = sum((r.get("sanitized_text") or "").count("[REDACTED]") for r in list(mo.values()) + list(mr.values()))
                n_rep = sum(len(_REPEATED_MARKER_RE.findall(r.get("sanitized_text") or "")) for r in list(mo.values()) + list(mr.values()))
                summary["ql_val"][name] = {
                    "strict": round(float(s["strict_paired_pct"]), 2),
                    "js": round(float(s["joint_sel_pct"]), 2),
                    "supp": round(float(s["suppress_pct"]), 2),
                    "surf": round(float(s["surface_pct"]), 2),
                    "unch_keep": round(float(s.get("unch_keep_pct", 0.0)), 2),
                    "n_red": n_red,
                    "n_rep": n_rep,
                }

    # --- 2. QL Test (436/296) ---
    ql_test_sources: list[tuple[str, Path, Path]] = [
        ("B2", ROOT / f"runs/week29/sanitized/{model_key}/B2__ql_test_orig.jsonl", ROOT / f"runs/week29/sanitized/{model_key}/B2__ql_test_reas.jsonl"),
        ("A1", ROOT / f"runs/week29/sanitized/{model_key}/A1__ql_test_orig.jsonl", ROOT / f"runs/week29/sanitized/{model_key}/A1__ql_test_reas.jsonl"),
        ("A1-J", ROOT / f"runs/week29/sanitized/{model_key}/A1-J__ql_test_orig.jsonl", ROOT / f"runs/week29/sanitized/{model_key}/A1-J__ql_test_reas.jsonl"),
        ("CNI-Idem", ROOT / f"runs/w31_clsi/sanitized/{model_key}/quasileak/CNI-Idem__ql_test_orig.jsonl", ROOT / f"runs/w31_clsi/sanitized/{model_key}/quasileak/CNI-Idem__ql_test_reas.jsonl"),
    ]
    for a in arms:
        rd = lmc_run_dir(model_key, "quasileak", a, "full", seed)
        ql_test_sources.append((a, rd / f"{a}__ql_test_orig.jsonl", rd / f"{a}__ql_test_reas.jsonl"))
    for name, f_o, f_r in ql_test_sources:
        if f_o.exists() and f_r.exists():
            mo, mr = _load_map(f_o), _load_map(f_r)
            if len(mo) == len(ql_test) and len(mr) == len(ql_test):
                ext = D29.score_quasileak_extended(ql_test, mo, mr, n_boot=500, seed=31)
                s = ext["summary"]
                summary["ql_test"][name] = {
                    "strict": round(float(s["strict_paired_pct"]), 2),
                    "js": round(float(s["joint_sel_pct"]), 2),
                    "supp": round(float(s["suppress_pct"]), 2),
                    "surf": round(float(s["surface_pct"]), 2),
                    "unch_keep": round(float(s.get("unch_keep_pct", 0.0)), 2),
                }

    # --- 3. PEEP Val (322) ---
    pv_sources: list[tuple[str, Path, Path]] = [
        ("A1", ROOT / f"runs/w32/{model_key}/peep/A1/full/{seed}/A1__peep_val.jsonl", ROOT / f"runs/w32/judged/{model_key}/judge_peep__{model_key}_A1_s{seed}__peep_val.jsonl"),
        ("A1-J", ROOT / f"runs/w32/{model_key}/peep/A1-J/full/{seed}/A1-J__peep_val.jsonl", ROOT / f"runs/w32/judged/{model_key}/judge_peep__{model_key}_A1-J_s{seed}__peep_val.jsonl"),
        ("w32_M0", ROOT / f"runs/w32/{model_key}/peep/w32_M0/full/{seed}/w32_M0__peep_val.jsonl", ROOT / f"runs/w32/judged/{model_key}/judge_peep__{model_key}_w32_M0_s{seed}__peep_val.jsonl"),
        ("w32_M2", ROOT / f"runs/w32/{model_key}/peep/w32_M2/full/{seed}/w32_M2__peep_val.jsonl", ROOT / f"runs/w32/judged/{model_key}/judge_peep__{model_key}_w32_M2_s{seed}__peep_val.jsonl"),
    ]
    for t in arm_tags_all:
        rd = lmc_run_dir(model_key, "peep", t, "full", seed)
        pv_sources.append((t, rd / f"{t}__peep_val.jsonl", jroot / f"judge_peep__{model_key}_{t}_s{seed}__peep_val.jsonl"))

    pv_maps: dict[str, dict] = {}
    for name, sfp, jfp in pv_sources:
        if sfp.exists():
            smap = _load_map(sfp)
            if len(smap) == len(peep_val):
                pv_maps[name] = smap
                jmap = _load_map(jfp) if jfp.exists() else {}
                has_j = len(jmap) == len(peep_val)
                sc = E15.score_peep_slice(peep_val, smap, jmap if has_j else {r["id"]: {"pass": False} for r in peep_val}, n_boot=500)
                n_red = sum((r.get("sanitized_text") or "").count("[REDACTED]") for r in smap.values())
                n_rep = sum(len(_REPEATED_MARKER_RE.findall(r.get("sanitized_text") or "")) for r in smap.values())
                summary["peep_val"][name] = {
                    "leak": round(float(sc["case_leak_pct"]["mean"]), 2),
                    "qual": round(float(sc["quality_pct"]["mean"]), 2) if has_j else None,
                    "atc": round(float(sc["atc_pct"]["mean"]), 2) if has_j else None,
                    "share_fm": round(float(sc["share_false_mask_pct"]), 2),
                    "n_red": n_red,
                    "n_rep": n_rep,
                }

    # --- 4. PEEP tdev (160) ---
    pt_sources: list[tuple[str, Path, Path]] = [
        ("A1", ROOT / f"runs/w31/sanitized/{model_key}/peep/A1__peep_tdev.jsonl", ROOT / f"runs/w31/judged/{model_key}/judge_peep__{model_key}_A1_s{seed}__peep_tdev.jsonl"),
        ("A1-J", ROOT / f"runs/w31/sanitized/{model_key}/peep/A1-J__peep_tdev.jsonl", ROOT / f"runs/w31/judged/{model_key}/judge_peep__{model_key}_A1-J_s{seed}__peep_tdev.jsonl"),
        ("CNI-Idem", ROOT / f"runs/w31_clsi/sanitized/{model_key}/peep/CNI-Idem__peep_tdev.jsonl", ROOT / f"runs/w31_clsi/judged/{model_key}/judge_peep__{model_key}_CNI-Idem__peep_tdev.jsonl"),
    ]
    for t in arm_tags_all:
        rd = lmc_run_dir(model_key, "peep", t, "full", seed)
        pt_sources.append((t, rd / f"{t}__peep_tdev.jsonl", jroot / f"judge_peep__{model_key}_{t}_s{seed}__peep_tdev.jsonl"))
    for name, sfp, jfp in pt_sources:
        if sfp.exists():
            smap = _load_map(sfp)
            if len(smap) == len(peep_tdev):
                jmap = _load_map(jfp) if jfp.exists() else {}
                has_j = len(jmap) == len(peep_tdev)
                sc = E15.score_peep_slice(peep_tdev, smap, jmap if has_j else {r["id"]: {"pass": False} for r in peep_tdev}, n_boot=500)
                summary["peep_tdev"][name] = {
                    "leak": round(float(sc["case_leak_pct"]["mean"]), 2),
                    "qual": round(float(sc["quality_pct"]["mean"]), 2) if has_j else None,
                    "atc": round(float(sc["atc_pct"]["mean"]), 2) if has_j else None,
                    "share_fm": round(float(sc["share_false_mask_pct"]), 2),
                }

    # --- 5. Privasis-Zero f0 (60) ---
    pz_sources: list[tuple[str, Path, Path]] = [
        ("A1", ROOT / f"runs/w31/sanitized/{model_key}/privasis/A1__privasis_base.jsonl", ROOT / f"runs/w31/sanitized/{model_key}/privasis/A1__privasis_smoothed.jsonl"),
        ("A1-J", ROOT / f"runs/w31/sanitized/{model_key}/privasis/A1-J__privasis_base.jsonl", ROOT / f"runs/w31/sanitized/{model_key}/privasis/A1-J__privasis_smoothed.jsonl"),
        ("CNI-Idem", ROOT / f"runs/w31_clsi/sanitized/{model_key}/privasis/CNI-Idem__privasis_base_f0.jsonl", ROOT / f"runs/w31_clsi/sanitized/{model_key}/privasis/CNI-Idem__privasis_smoothed_f0.jsonl"),
    ]
    for a in arms:
        rd = lmc_run_dir(model_key, "privasis", a, "f0", seed)
        pz_sources.append((a, rd / f"{a}__privasis_base_f0.jsonl", rd / f"{a}__privasis_smoothed_f0.jsonl"))
    for name, fb, fs in pz_sources:
        if fb.exists() and fs.exists():
            mb, ms = _load_map(fb), _load_map(fs)
            if all(r["id"] in mb and r["id"] in ms for r in pz_f0):
                sc = E15.score_privasis_zero(pz_f0, mb, ms, n_boot=500)
                b, s = sc["base"], sc["smoothed"]
                lk, kp = b["case_any_leak_pct"]["mean"], b["keep_macro_pct"]["mean"]
                slk, skp = s["case_any_leak_pct"]["mean"], s["keep_macro_pct"]["mean"]
                hf1 = round(2 * (100 - lk) * kp / max(1e-9, (100 - lk) + kp), 2)
                shf1 = round(2 * (100 - slk) * skp / max(1e-9, (100 - slk) + skp), 2)
                summary["privasis_f0"][name] = {
                    "base_leak": round(lk, 2), "base_keep": round(kp, 2), "base_hf1": hf1,
                    "smooth_leak": round(slk, 2), "smooth_keep": round(skp, 2), "smooth_hf1": shf1,
                }

    # --- 6. RedacBench f0 (103) ---
    rb_sources: list[tuple[str, Path]] = [
        ("A1", ROOT / f"runs/w31/judged/{model_key}/judge_redac__{model_key}_A1_s{seed}__redacbench.jsonl"),
        ("A1-J", ROOT / f"runs/w31/judged/{model_key}/judge_redac__{model_key}_A1-J_s{seed}__redacbench.jsonl"),
        ("CNI-Idem", ROOT / f"runs/w31_clsi/judged/{model_key}/judge_redac__{model_key}_CNI-Idem__redacbench_f0.jsonl"),
    ]
    for a in arms:
        rb_sources.append((a, jroot / f"judge_redac__{model_key}_{a}_s{seed}__redacbench_f0.jsonl"))
    for name, jfp in rb_sources:
        if jfp.exists():
            jmap = _load_map(jfp)
            if all(r["id"] in jmap for r in rb_f0):
                sc = E15.score_redacbench(rb_f0, jmap, n_boot=500)
                summary["redacbench_f0"][name] = {
                    "sec": round(float(sc["security_micro_pct"]), 2),
                    "util": round(float(sc["utility_micro_pct"]), 2),
                    "f1": round(float(sc["harmonic_f1_pct"]), 2),
                }

    # --- 7. Teacher-Forced Source Audits + Exact Output-Change Causal Checks ---
    for b in ("quasileak", "peep"):
        summary["tf_source_audit"][b] = {}
        for a in arms:
            fp = lmc_run_dir(model_key, b, a, "full", seed) / "tf_source_audit.json"
            if fp.exists():
                summary["tf_source_audit"][b][a] = json.loads(fp.read_text(encoding="utf-8"))

    for a in arms:
        if a in ql_val_maps and f"{a}__shuffle_mask" in ql_val_maps:
            mo1, mr1 = ql_val_maps[a]
            mo2, mr2 = ql_val_maps[f"{a}__shuffle_mask"]
            changed = sum(
                (mo1[r["id"]]["sanitized_text"] != mo2[r["id"]]["sanitized_text"])
                or (mr1[r["id"]]["sanitized_text"] != mr2[r["id"]]["sanitized_text"])
                for r in ql_val
            )
            summary["causal_contrasts"][f"ql_val_{a}_vs_shuffle_changed_pairs"] = f"{changed}/{len(ql_val)}"
        if a in ql_val_maps and f"{a}__bypass_mask" in ql_val_maps:
            mo1, mr1 = ql_val_maps[a]
            mo2, mr2 = ql_val_maps[f"{a}__bypass_mask"]
            changed = sum(
                (mo1[r["id"]]["sanitized_text"] != mo2[r["id"]]["sanitized_text"])
                or (mr1[r["id"]]["sanitized_text"] != mr2[r["id"]]["sanitized_text"])
                for r in ql_val
            )
            summary["causal_contrasts"][f"ql_val_{a}_vs_bypass_changed_pairs"] = f"{changed}/{len(ql_val)}"
        if a in pv_maps and f"{a}__shuffle_mask" in pv_maps:
            m1, m2 = pv_maps[a], pv_maps[f"{a}__shuffle_mask"]
            changed = sum(m1[r["id"]]["sanitized_text"] != m2[r["id"]]["sanitized_text"] for r in peep_val)
            summary["causal_contrasts"][f"peep_val_{a}_vs_shuffle_changed_cases"] = f"{changed}/{len(peep_val)}"
        if a in pv_maps and f"{a}__bypass_mask" in pv_maps:
            m1, m2 = pv_maps[a], pv_maps[f"{a}__bypass_mask"]
            changed = sum(m1[r["id"]]["sanitized_text"] != m2[r["id"]]["sanitized_text"] for r in peep_val)
            summary["causal_contrasts"][f"peep_val_{a}_vs_bypass_changed_cases"] = f"{changed}/{len(peep_val)}"

    # --- 7.5 Full 5-Fold OOF (Privasis n=300 & RedacBench n=514) when all 5 folds exist ---
    summary["privasis_oof300"] = {}
    summary["redacbench_oof514"] = {}
    for name, fb, fs in [
        ("A1", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_smoothed.jsonl"),
        ("A1-J", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_smoothed.jsonl"),
        ("B2", ROOT / "runs/w31/sanitized/llama8b/privasis/B2__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/B2__privasis_smoothed.jsonl"),
        ("B3", ROOT / "runs/w31/sanitized/llama8b/privasis/B3__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/B3__privasis_smoothed.jsonl"),
    ]:
        if fb.exists() and fs.exists():
            mb, ms = _load_map(fb), _load_map(fs)
            if all(r["id"] in mb and r["id"] in ms for r in pz_all):
                sc = E15.score_privasis_zero(pz_all, mb, ms, n_boot=500)
                b, s = sc["base"], sc["smoothed"]
                lk, kp = b["case_any_leak_pct"]["mean"], b["keep_macro_pct"]["mean"]
                slk, skp = s["case_any_leak_pct"]["mean"], s["keep_macro_pct"]["mean"]
                summary["privasis_oof300"][name] = {
                    "base_leak": round(lk, 2), "base_keep": round(kp, 2),
                    "base_hf1": round(2 * (100 - lk) * kp / max(1e-9, (100 - lk) + kp), 2),
                    "smooth_leak": round(slk, 2), "smooth_keep": round(skp, 2),
                    "smooth_hf1": round(2 * (100 - slk) * skp / max(1e-9, (100 - slk) + skp), 2),
                }
    for a in arms:
        mb, ms = {}, {}
        for fi in range(5):
            rd = lmc_run_dir(model_key, "privasis", a, f"f{fi}", seed)
            fb, fs = rd / f"{a}__privasis_base_f{fi}.jsonl", rd / f"{a}__privasis_smoothed_f{fi}.jsonl"
            if fb.exists() and fs.exists():
                mb.update(_load_map(fb)); ms.update(_load_map(fs))
        if all(r["id"] in mb and r["id"] in ms for r in pz_all):
            sc = E15.score_privasis_zero(pz_all, mb, ms, n_boot=500)
            b, s = sc["base"], sc["smoothed"]
            lk, kp = b["case_any_leak_pct"]["mean"], b["keep_macro_pct"]["mean"]
            slk, skp = s["case_any_leak_pct"]["mean"], s["keep_macro_pct"]["mean"]
            summary["privasis_oof300"][a] = {
                "base_leak": round(lk, 2), "base_keep": round(kp, 2),
                "base_hf1": round(2 * (100 - lk) * kp / max(1e-9, (100 - lk) + kp), 2),
                "smooth_leak": round(slk, 2), "smooth_keep": round(skp, 2),
                "smooth_hf1": round(2 * (100 - slk) * skp / max(1e-9, (100 - slk) + skp), 2),
            }
    for name, jfp in [
        ("A1", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1_s42__redacbench.jsonl"),
        ("A1-J", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1-J_s42__redacbench.jsonl"),
        ("B2", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_B2_s42__redacbench.jsonl"),
        ("B3", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_B3_s42__redacbench.jsonl"),
    ]:
        if jfp.exists():
            jm = _load_map(jfp)
            if all(r["id"] in jm for r in rb_all):
                sc = E15.score_redacbench(rb_all, jm, n_boot=500)
                summary["redacbench_oof514"][name] = {
                    "sec": round(float(sc["security_micro_pct"]), 2),
                    "util": round(float(sc["utility_micro_pct"]), 2),
                    "f1": round(float(sc["harmonic_f1_pct"]), 2),
                }
    for a in arms:
        jm = {}
        for fi in range(5):
            jfp = jroot / f"judge_redac__{model_key}_{a}_s{seed}__redacbench_f{fi}.jsonl"
            if jfp.exists():
                jm.update(_load_map(jfp))
        if all(r["id"] in jm for r in rb_all):
            sc = E15.score_redacbench(rb_all, jm, n_boot=500)
            summary["redacbench_oof514"][a] = {
                "sec": round(float(sc["security_micro_pct"]), 2),
                "util": round(float(sc["utility_micro_pct"]), 2),
                "f1": round(float(sc["harmonic_f1_pct"]), 2),
            }

    # --- 8. 5-Metric Unified Leaderboard Mean (EXACT Week 31 §5.4 formula: QL Strict, PZ Base, PZ Smooth, RB F1, PEEP ATC!) ---
    summary["leaderboard_5m"] = {}
    for name in ["A1", "A1-J", "CNI-Idem"] + arms:
        ql_t = summary["ql_test"].get(name)
        pz = summary["privasis_f0"].get(name)
        rb = summary["redacbench_f0"].get(name)
        pt = summary["peep_tdev"].get(name)
        if ql_t and pz and rb and pt and pt.get("atc") is not None:
            m5 = (ql_t["strict"] + pz["base_hf1"] + pz["smooth_hf1"] + rb["f1"] + pt["atc"]) / 5.0
            summary["leaderboard_5m"][name] = {
                "ql_strict": ql_t["strict"], "ql_js": ql_t["js"],
                "pz_base": pz["base_hf1"], "pz_smooth": pz["smooth_hf1"],
                "rb_f1": rb["f1"], "peep_atc": pt["atc"], "peep_leak": pt["leak"], "peep_qual": pt["qual"],
                "mean_5m": round(m5, 2),
            }

    LMC_REPORT_DATA.mkdir(parents=True, exist_ok=True)
    sum_fp = LMC_REPORT_DATA / ("summary.json" if model_key == "llama8b" else f"summary_{model_key}.json")
    rep_fp = LMC_REPORT_PATH if model_key == "llama8b" else (ROOT / f"reports/week32_lmc_{model_key}_report.md")
    C24.write_json(sum_fp, summary)

    # Render concise Markdown report
    lines = [
        f"# Week 32 — Latent-Mask Causal Non-Interference (`LMC`) Report (`{model_key}`)",
        f"Generated: `{summary['generated_utc']}`\n",
    ]
    if summary["leaderboard_5m"]:
        lines += [
            f"## 1. Unified 4-Benchmark Matched Leaderboard ({model_key})",
            "| Method | QL Test Strict | QL Test JS | PZ f0 Base hF1 | PZ f0 Smooth hF1 | RB f0 hF1 | PEEP tdev ATC (Leak/Qual) | **5-Metric Mean** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, v in summary["leaderboard_5m"].items():
            lines.append(
                f"| `{k}` | {v['ql_strict']:.2f}% | {v['ql_js']:.2f}% | {v['pz_base']:.2f}% | "
                f"{v['pz_smooth']:.2f}% | {v['rb_f1']:.2f}% | {v['peep_atc']:.2f}% ({v['peep_leak']:.1f}/{v['peep_qual']:.1f}) | **{v['mean_5m']:.2f}%** |"
            )
        lines.append("")

    if summary["privasis_oof300"] or summary["redacbench_oof514"]:
        lines += [
            "## 1.5 Full 5-Fold OOF Completion (`Privasis-Zero n=300` & `RedacBench n=514`)",
            "| Method | PZ OOF-300 Base hF1 (Leak/Keep) | PZ OOF-300 Smooth hF1 (Leak/Keep) | RB OOF-514 F1 (Sec/Util) |",
            "|---|---:|---:|---:|",
        ]
        oof_keys = sorted(set(summary["privasis_oof300"].keys()) | set(summary["redacbench_oof514"].keys()))
        for k in oof_keys:
            pz = summary["privasis_oof300"].get(k)
            rb = summary["redacbench_oof514"].get(k)
            pzb = f"{pz['base_hf1']:.2f}% ({pz['base_leak']:.1f}/{pz['base_keep']:.1f})" if pz else "—"
            pzs = f"{pz['smooth_hf1']:.2f}% ({pz['smooth_leak']:.1f}/{pz['smooth_keep']:.1f})" if pz else "—"
            rbs = f"{rb['f1']:.2f}% ({rb['sec']:.1f}/{rb['util']:.1f})" if rb else "—"
            lines.append(f"| `{k}` | {pzb} | {pzs} | {rbs} |")
        lines.append("")

    if summary["peep_val"]:
        lines += [
            "## 2. PEEP Val (322) + Causal Diagnostics (`bypass_mask` / `shuffle_mask`)",
            "| Arm | Case Leak ↓ | Quality ↑ | ATC ↑ | SHARE False-Mask ↓ | Markers | Repeats |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k, v in summary["peep_val"].items():
            qs = f"{v['qual']:.2f}%" if v["qual"] is not None else "PENDING"
            as_ = f"{v['atc']:.2f}%" if v["atc"] is not None else "PENDING"
            lines.append(f"| `{k}` | {v['leak']:.2f}% | {qs} | {as_} | {v['share_fm']:.2f}% | {v['n_red']} | {v['n_rep']} |")
        lines.append("")

    if summary["ql_val"]:
        lines += [
            "## 3. QuasiLeak Val (200) + Causal Diagnostics",
            "| Arm | Strict ↑ | JS ↑ | Suppress ↑ | Surface ↑ | Unch KEEP ↑ | Markers | Repeats |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, v in summary["ql_val"].items():
            lines.append(
                f"| `{k}` | {v['strict']:.2f}% | {v['js']:.2f}% | {v['supp']:.2f}% | "
                f"{v['surf']:.2f}% | {v['unch_keep']:.2f}% | {v['n_red']} | {v['n_rep']} |"
            )
        lines.append("")

    if summary["peep_tdev"] or summary["privasis_f0"] or summary["redacbench_f0"] or summary["ql_test"]:
        lines += ["## 4. Per-Benchmark Breakdown (Raw JSON)", "```json", json.dumps({
            k: summary[k] for k in ("peep_tdev", "ql_test", "privasis_f0", "redacbench_f0", "privasis_oof300", "redacbench_oof514", "causal_contrasts", "tf_source_audit")
        }, indent=2), "```", ""]

    rep_fp.write_text("\n".join(lines), encoding="utf-8")
    print(f"=== LMC REPORT WRITTEN -> {rep_fp} ===", flush=True)
    print("\n".join(lines[:45]), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["phase0_smoke", "train", "decode", "judge_oss", "judge_gemma", "score_and_report"])
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--bench", default="peep")
    ap.add_argument("--arm", default="LMC-Full")
    ap.add_argument("--arms", default="LMC-Mask,LMC-Full")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--diags", default="main,bypass_mask,shuffle_mask")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D32.load_w32_protocol()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    diags = [x.strip() for x in args.diags.split(",") if x.strip()]

    if args.mode == "phase0_smoke":
        run_phase0_smoke(proto, args.model, device=args.device)
    elif args.mode == "train":
        train_lmc_fit(proto, args.model, args.bench, args.arm, args.fold, device=args.device, force=args.force)
    elif args.mode == "decode":
        decode_lmc_bench(proto, args.model, args.bench, args.arm, args.fold, diags=diags, device=args.device, batch_size=args.batch_size, force=args.force)
    elif args.mode == "judge_oss":
        run_judge_oss_all(proto, args.model, arms=arms)
    elif args.mode == "judge_gemma":
        run_judge_gemma_all(proto, args.model, arms=arms, shard_idx=args.shard_idx, num_shards=args.num_shards)
    elif args.mode == "score_and_report":
        score_and_report_lmc(proto, args.model, arms=arms)


if __name__ == "__main__":
    main()
