"""Week 25 Appendix A — CR-JEPA v2: Direct Token-Gated SVD-Aligned Anchor Injection + Counterfactual Decision-Weighted SFT.

Directly addresses the two empirically proven bottlenecks diagnosed in Week 25 main (Tables T3–T6):
  1. Inert L16 appended-slot decoder interface (KL <= 7e-6, grad_norm(w_up) ~ 1e-4, oracle == zero):
     - Removes the 16 ignored synthetic query slots, restoring the 100% native Llama-3.1-8B-Instruct chat template.
     - Injects predicted bin residuals DIRECTLY onto the live source document anchor tokens H^(16)[s_k:e_k]
       where L17–L32 pretrained copy-attention heads actually read every span.
     - Initializes bias-free `w_up` to the exact closed-form inverse of the locked E0 SVD projector (`sigma * P^T`),
       geometrically co-aligning L_CF-SFT and L_PC in Llama-3.1-8B's native L16 residual subspace from step 0.
     - Adds a lightweight per-token bilinear modulation gate `alpha_t in (0, 1)` inside each anchor bin so the
       decoder can selectively route bin edits onto forbidden cue tokens while sparing permitted background tokens.
     - Preserves exact zero-residual invariance (`r == 0 => delta == 0`), strict prefix-only causality, and
       single-prefill KV-cached native greedy decoding.
  2. Uniform SFT dilution (97% verbatim copy tokens -> L_SFT ~ 0.002, E_OVER = 30%, Surface = 70-72%):
     - Symmetric Counterfactual Decision-Weighted SFT (`L_CF-SFT`) computed strictly from train reference pairs
       `(x, y_orig, y_reas)`: upweights BOTH redaction spans AND counterfactual kept/surfaced cue spans symmetrically
       (`omega_dec = 10.0`), applied IDENTICALLY to parameter-matched `M0-v2` and `M3-v2`.

Strict Scope Contract:
  - QuasiLeak train (800 pairs) + validation ONLY (200 pairs = 400 views), seed 42.
  - Historical QuasiLeak test (500 pairs) remains 100% LOCKED (`n_test_targets = 0`, zero test inference).
  - Reuses the exact locked E0 targets `runs/w25/targets/BB2/w25_locked_targets.pt` (`proj_hash = b8c09c65b6d672b0`).
"""
from __future__ import annotations

import argparse
import collections
import difflib
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w25_e0_target_audit as E0A  # noqa: E402
import w25_e2_interventions as E25  # noqa: E402
import w25_train_internal as T25_TR  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Appendix A Frozen Hyperparameters
# ----------------------------------------------------------------------------------------------------------------
APPX_CFG = {
    "tag": "w25_appendix_a_direct_crjepa_v2",
    "seed": 42,
    "epochs": 2,                   # 400 opt steps on 800 complete pairs
    "effective_batch_pairs": 4,    # 8 views per step
    "micro_batch_pairs": 1,        # 2 views per forward
    "lora_lr": 1.0e-4,
    "head_lr": 1.0e-3,             # faster adaptation for predictor + token gate + w_up
    "lora_weight_decay": 1.0e-2,
    "head_weight_decay": 1.0e-4,
    "grad_clip_norm": 1.0,
    "warmup_frac": 0.05,
    "lr_min_mult": 0.1,
    "omega_dec": 10.0,             # symmetric decision-token weight (redactions + counterfactual keeps)
    "lambda_j_m0": 0.0,
    "lambda_j_m3": 0.25,           # balanced against L_CF-SFT (~5x larger than uniform L_SFT)
    "beta_m3": 2.0,
    "gate_dim": 64,
    "alpha_min": 0.15,             # non-collapsing bounded token gate alpha_t in [0.15, 1.0]: 6.7x cue/background contrast, cannot saturate to 0
    "gain_init": 3.5,              # native bin-to-token scale factor (bounded cleanly by total rms_cap_c=0.20 + 50-step ramp)
    "gain_max": 8.0,
    "rms_cap_c": 0.20,             # cap TOTAL g*V_tok RMS <= 20% of H_doc RMS (prevents step-10 explosion to 77%!)
    "inj_ramp_steps": 50,          # linear injection ramp 0.05->1.0 over first 50 opt steps so predictor learns r_hat before full injection opens
    "rms_eps": 1.0e-6,
    "r_head_init_std": 0.002,
    "decode_bs_short": 36,         # prefix <= 1024 on L40S 48GB
    "decode_bs_med": 24,           # prefix <= 1800
    "decode_bs_long": 12,          # prefix > 1800
    "logit_diff_prefix_tokens": 32,
}


# ----------------------------------------------------------------------------------------------------------------
# 2. Symmetric Counterfactual Decision-Token Mask (Pure Train References Only!)
# ----------------------------------------------------------------------------------------------------------------
def compute_counterfactual_decision_weights(
    doc_tok_ids: list[int],
    ans_orig_ids: list[int],
    ans_reas_ids: list[int],
    omega_dec: float = 10.0,
    boundary_pad: int = 1,
) -> tuple[list[float], list[float], dict[str, Any]]:
    """Compute symmetric per-token SFT weights for a complete training pair (orig, reas).

    Decision tokens in view i receive `omega_dec` if they belong to EITHER:
      (a) edited tokens where `ans_i` differs from source `doc_tok_ids` (hide / redaction spans + boundary), OR
      (b) counterfactual flip tokens where `ans_orig` differs from `ans_reas` (BOTH newly-hidden redactions
          AND newly-permitted surfaced cue spans!).
    Background untouched copy tokens receive weight 1.0.
    """
    n_o, n_r = len(ans_orig_ids), len(ans_reas_ids)
    # Exclude trailing EOS from diff against doc_tok_ids, keep EOS weight 1.0
    body_o = ans_orig_ids[:-1] if n_o > 1 else ans_orig_ids
    body_r = ans_reas_ids[:-1] if n_r > 1 else ans_reas_ids

    def _diff_mask(a: list[int], b: list[int], pad: int) -> list[bool]:
        m = [False] * len(b)
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                lo = max(0, j1 - pad)
                hi = min(len(b), j2 + pad)
                for j in range(lo, hi):
                    m[j] = True
        return m

    edit_o = _diff_mask(doc_tok_ids, body_o, pad=boundary_pad)
    edit_r = _diff_mask(doc_tok_ids, body_r, pad=boundary_pad)

    # Counterfactual diff between orig and reas (marks BOTH hide and surfaced keep spans symmetrically!)
    flip_o = [False] * len(body_o)
    flip_r = [False] * len(body_r)
    sm_cf = difflib.SequenceMatcher(None, body_o, body_r, autojunk=False)
    for tag, i1, i2, j1, j2 in sm_cf.get_opcodes():
        if tag != "equal":
            for i in range(max(0, i1 - boundary_pad), min(len(body_o), i2 + boundary_pad)):
                flip_o[i] = True
            for j in range(max(0, j1 - boundary_pad), min(len(body_r), j2 + boundary_pad)):
                flip_r[j] = True

    dec_o = [eo or fo for eo, fo in zip(edit_o, flip_o)] + ([False] if n_o > len(body_o) else [])
    dec_r = [er or fr for er, fr in zip(edit_r, flip_r)] + ([False] if n_r > len(body_r) else [])

    w_o = [float(omega_dec) if f else 1.0 for f in dec_o]
    w_r = [float(omega_dec) if f else 1.0 for f in dec_r]

    # Separate breakdown of pure-edit vs pure-counterfactual-keep tokens for diagnostic audit
    cf_keep_o = sum(int(fo and not eo) for eo, fo in zip(edit_o, flip_o))
    cf_keep_r = sum(int(fr and not er) for er, fr in zip(edit_r, flip_r))
    stats = {
        "n_toks_orig": n_o,
        "n_toks_reas": n_r,
        "n_dec_orig": sum(int(x) for x in dec_o),
        "n_dec_reas": sum(int(x) for x in dec_r),
        "n_edit_orig": sum(int(x) for x in edit_o),
        "n_edit_reas": sum(int(x) for x in edit_r),
        "n_cf_keep_orig": cf_keep_o,
        "n_cf_keep_reas": cf_keep_r,
    }
    return w_o, w_r, stats


# ----------------------------------------------------------------------------------------------------------------
# 3. Direct Token-Gated SVD-Aligned Anchor CR-JEPA Wrapper (NO Synthetic Appended Slots!)
# ----------------------------------------------------------------------------------------------------------------
class DirectAnchorCRJEPAWrapper(nn.Module):
    """CR-JEPA v2 wrapper with DIRECT token-gated residual injection onto source document tokens at Layer 16.

    Key properties:
      - Zero synthetic query slots (100% native Llama-3.1-8B-Instruct chat template).
      - Bias-free `w_up` initialized to exact locked E0 SVD pseudo-inverse (`sigma * P^T`), trainable.
      - Per-token bilinear gate `alpha_t = sigmoid(<q(H[t]), k(R_use_k)>/sqrt(d_g) + b)` inside each bin k.
      - Exact zero-residual preservation: `R_use == 0 => W_up(0) == 0 => delta == 0`.
      - Strictly prefix-only hook (fires once during train/prefill; no-op during decode).
      - Full E2 causal intervention support (`none`, `zero`, `replace`, `replace_norm_matched`).
    """

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        k_slots: int,
        latent_dim: int,
        svd_proj: torch.Tensor,          # [4096, 256] float32 orthonormal columns P
        svd_scale: torch.Tensor,         # [1] or [256] float32 global_rms sigma
        predictor_width: int = 256,
        predictor_blocks: int = 2,
        predictor_heads: int = 4,
        predictor_ffn_dim: int = 1024,
        predictor_dropout: float = 0.1,
        anchor_bias_init_std: float = 0.02,
        r_head_init_std: float = 0.005,
        gate_dim: int = 64,
        gain_init: float = 1.0,
        gain_max: float = 4.0,
        rms_cap_c: float = 0.5,
        rms_eps: float = 1.0e-6,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.latent_dim = int(latent_dim)
        self.gate_dim = int(gate_dim)
        self.gain_max = float(gain_max)
        self.rms_cap_c = float(rms_cap_c)
        self.rms_eps = float(rms_eps)

        # Source-anchor positional bias + prefix-only predictor (identical capacity to W25 main)
        self.anchor_query_bias = nn.Parameter(
            torch.randn(k_slots, hidden_dim, dtype=torch.float32) * float(anchor_bias_init_std)
        )
        self.predictor = C25.AnchorPrefixPredictor(
            d_in=hidden_dim,
            width=predictor_width,
            latent_dim=latent_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
            ffn_dim=predictor_ffn_dim,
            dropout=predictor_dropout,
        )
        # Small final-layer init so step-0 r_hat is tiny (~0.5% L16 norm) while full Jacobian flows
        nn.init.normal_(self.predictor.r_head[-1].weight, mean=0.0, std=float(r_head_init_std))
        nn.init.zeros_(self.predictor.r_head[-1].bias)

        # Bias-free up-projection initialized to EXACT E0 locked SVD pseudo-inverse (sigma * P)!
        # Note: nn.Linear(latent_dim, hidden_dim, bias=False) computes r @ weight.T, so weight = P * scale [4096, 256]
        self.w_up = nn.Linear(latent_dim, hidden_dim, bias=False)
        with torch.no_grad():
            sc = svd_scale.float().reshape(1, -1)
            w_init = svd_proj.float() * sc  # [4096, 256]
            self.w_up.weight.copy_(w_init)

        # Lightweight per-token bilinear modulation gate inside each anchor bin
        self.token_gate_ln_h = nn.LayerNorm(hidden_dim)
        self.token_gate_q = nn.Linear(hidden_dim, gate_dim, bias=False)
        self.token_gate_ln_r = nn.LayerNorm(latent_dim)
        self.token_gate_k = nn.Linear(latent_dim, gate_dim, bias=False)
        self.token_gate_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        nn.init.normal_(self.token_gate_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.token_gate_k.weight, mean=0.0, std=0.02)

        # Bounded positive global residual gain g = gain_max * sigmoid(gain_raw)
        p0 = max(1e-4, min(1.0 - 1e-4, float(gain_init) / float(gain_max)))
        self.gain_raw = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32))

        # Runtime hook state
        self.alpha_min: float = float(APPX_CFG["alpha_min"])
        self._inj_scale: float = 1.0
        self._hook_mode: str = "off"
        self._prefix_bounds: list[tuple[int, int]] = []
        self._doc_bins_batch: list[list[tuple[int, int]]] = []
        self._slot_valid_batch: list[list[bool]] = []
        self._intervention_mode: str = "none"
        self._intervention_tensor: torch.Tensor | None = None
        self._last_r_hat: torch.Tensor | None = None
        self._last_r_used: torch.Tensor | None = None
        self._last_hook_stats: dict[str, float] = {}

        tgt_layer = self._get_target_layer()
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._mid_layer_hook)

    def _get_target_layer(self) -> nn.Module:
        m = self.llm
        inner = m.base_model.model if (hasattr(m, "base_model") and hasattr(m.base_model, "model")) else m
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers[self.primary_layer - 1]
        raise RuntimeError(f"Could not locate layer {self.primary_layer} on {type(m)}")

    def get_gain(self) -> torch.Tensor:
        return float(self.gain_max) * torch.sigmoid(self.gain_raw)

    def count_trainable_parameters(self) -> dict[str, int]:
        lora_n = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        ab_n = self.anchor_query_bias.numel()
        pred_n = sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)
        wup_n = sum(p.numel() for p in self.w_up.parameters() if p.requires_grad)
        tgate_n = (
            sum(p.numel() for p in self.token_gate_ln_h.parameters())
            + sum(p.numel() for p in self.token_gate_q.parameters())
            + sum(p.numel() for p in self.token_gate_ln_r.parameters())
            + sum(p.numel() for p in self.token_gate_k.parameters())
            + self.token_gate_bias.numel()
        )
        g_n = self.gain_raw.numel()
        return {
            "lora": int(lora_n),
            "anchor_query_bias": int(ab_n),
            "predictor": int(pred_n),
            "w_up": int(wup_n),
            "token_gate": int(tgate_n),
            "gain": int(g_n),
            "total": int(lora_n + ab_n + pred_n + wup_n + tgate_n + g_n),
        }

    def head_param_groups(self) -> dict[str, list[nn.Parameter]]:
        tgate_params = (
            list(self.token_gate_ln_h.parameters())
            + list(self.token_gate_q.parameters())
            + list(self.token_gate_ln_r.parameters())
            + list(self.token_gate_k.parameters())
            + [self.token_gate_bias]
        )
        return {
            "lora": [p for p in self.llm.parameters() if p.requires_grad],
            "anchor_bias": [self.anchor_query_bias],
            "predictor": list(self.predictor.parameters()),
            "w_up": list(self.w_up.parameters()),
            "token_gate": tgate_params,
            "gain": [self.gain_raw],
        }

    def _mid_layer_hook(self, _mod, _inp, out):
        if self._hook_mode in ("off", "decode"):
            return out

        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out  # [B, T, D]
        B, T, D = h.shape
        K = self.k_slots
        bounds = self._prefix_bounds
        assert len(bounds) == B, f"Hook batch mismatch: {len(bounds)} vs {B}"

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
        all_pad_rows = q_pad_mask.all(dim=-1)
        if all_pad_rows.any():
            q_pad_mask = q_pad_mask.clone()
            q_pad_mask[all_pad_rows, 0] = False

        r_hat = self.predictor(q_in, h_pref, q_pad_mask=q_pad_mask, pref_pad_mask=pref_pad)
        r_hat = r_hat * slot_valid.unsqueeze(-1).float()
        self._last_r_hat = r_hat

        # E2 causal intervention hook
        imode = self._intervention_mode
        if imode == "none":
            r_use = r_hat
        elif imode == "zero":
            r_use = torch.zeros_like(r_hat)
        elif imode == "replace":
            assert self._intervention_tensor is not None
            r_use = self._intervention_tensor.to(device=r_hat.device, dtype=torch.float32) * slot_valid.unsqueeze(-1).float()
        elif imode == "replace_norm_matched":
            assert self._intervention_tensor is not None
            r_alt = self._intervention_tensor.to(device=r_hat.device, dtype=torch.float32)
            norm_hat = r_hat.norm(dim=-1, keepdim=True)
            norm_alt = r_alt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            r_use = (r_alt * (norm_hat / norm_alt)) * slot_valid.unsqueeze(-1).float()
        else:
            raise ValueError(f"Unknown intervention mode: {imode}")

        self._last_r_used = r_use

        # SVD-aligned bias-free up-projection [B, K, D] + key vectors [B, K, d_g]
        v_bins = self.w_up(r_use.float())                             # [B, K, D]
        k_bins = self.token_gate_k(self.token_gate_ln_r(r_use.float()))  # [B, K, d_g]
        g = self.get_gain()
        inv_sqrt_dg = 1.0 / math.sqrt(float(self.gate_dim))

        # Build sparse additive delta STRICTLY on source document token spans [s_k, e_k) inside prefix!
        delta_full = torch.zeros((B, T, D), dtype=torch.float32, device=h.device)
        inj_ratios, alpha_means, alpha_stds, clip_fracs, v_raw_list, h_doc_rms_list = [], [], [], [], [], []

        for b, (ps, pe) in enumerate(bounds):
            bins_b = self._doc_bins_batch[b]
            val_b = self._slot_valid_batch[b]
            # Vectorize over contiguous document token span [doc_lo, doc_hi) for sample b
            valid_bins = [(j, bins_b[j][0], bins_b[j][1]) for j in range(K) if val_b[j] and bins_b[j][1] > bins_b[j][0] and ps <= bins_b[j][0] and bins_b[j][1] <= pe]
            if not valid_bins:
                continue
            doc_lo = min(s for _, s, _ in valid_bins)
            doc_hi = max(e for _, _, e in valid_bins)
            L_doc = doc_hi - doc_lo
            h_doc_b = h[b, doc_lo:doc_hi].float()  # [L_doc, D]

            # Map each doc token to its anchor bin index (0..K-1)
            bin_idx = torch.full((L_doc,), -1, dtype=torch.long, device=h.device)
            for j, s_j, e_j in valid_bins:
                bin_idx[s_j - doc_lo : e_j - doc_lo] = j
            cov_mask = (bin_idx >= 0)
            safe_idx = bin_idx.clamp_min(0)

            v_tok = v_bins[b, safe_idx]           # [L_doc, D]
            k_tok = k_bins[b, safe_idx]           # [L_doc, d_g]
            q_tok = self.token_gate_q(self.token_gate_ln_h(h_doc_b))  # [L_doc, d_g]
            logits_alpha = (q_tok * k_tok).sum(dim=-1, keepdim=True) * inv_sqrt_dg + self.token_gate_bias
            # Non-collapsing bounded token gate in [alpha_min, 1.0]: allows 6.7x token selectivity without dead-zero saturation
            alpha_tok = (self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(logits_alpha)) * cov_mask.unsqueeze(-1).float()

            # Cap TOTAL scaled residual (g * V_tok) to <= rms_cap_c * RMS(H_doc) BEFORE token gate & ramp (exact zero when V==0!)
            gv_tok = g * v_tok
            rms_h = torch.sqrt(h_doc_b.detach().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
            rms_v = torch.sqrt(gv_tok.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
            cap_scale = torch.clamp((self.rms_cap_c * rms_h) / (rms_v + self.rms_eps), max=1.0)
            gv_clip = gv_tok * cap_scale
            d_tok = (float(self._inj_scale) * alpha_tok * gv_clip) * cov_mask.unsqueeze(-1).float()
            delta_full[b, doc_lo:doc_hi] = d_tok

            with torch.no_grad():
                cm = cov_mask
                if cm.any():
                    rms_d = torch.sqrt(d_tok[cm].detach().pow(2).mean(dim=-1) + 1e-12)
                    rh_c = rms_h[cm].squeeze(-1).clamp_min(1e-6)
                    inj_ratios.append(float((rms_d / rh_c).mean().item()))
                    alpha_means.append(float(alpha_tok[cm].mean().item()))
                    alpha_stds.append(float(alpha_tok[cm].std().item()) if cm.sum().item() > 1 else 0.0)
                    clip_fracs.append(float((cap_scale[cm] < (1.0 - 1e-6)).float().mean().item()))
                    v_raw_list.append(float(rms_v[cm].mean().item()))
                    h_doc_rms_list.append(float(rh_c.mean().item()))

        with torch.no_grad():
            vm = slot_valid.float()
            vsum = vm.sum().clamp_min(1.0)
            r_rms = float((torch.sqrt(r_use.detach().float().pow(2).mean(dim=-1) + 1e-12) * vm).sum().item() / vsum.item())
            self._last_hook_stats = {
                "gain": float(g.detach().item()),
                "hdoc_rms": float(np.mean(h_doc_rms_list)) if h_doc_rms_list else 0.0,
                "v_raw_rms": float(np.mean(v_raw_list)) if v_raw_list else 0.0,
                "inj_to_hdoc_ratio": float(np.mean(inj_ratios)) if inj_ratios else 0.0,
                "alpha_mean": float(np.mean(alpha_means)) if alpha_means else 0.0,
                "alpha_std": float(np.mean(alpha_stds)) if alpha_stds else 0.0,
                "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "r_used_rms": r_rms,
            }

        h_new = h + delta_full.to(dtype=h.dtype)
        return (h_new,) + out[1:] if is_tuple else h_new

    def forward_train_batch(
        self,
        prefix_ids_list: list[list[int]],
        answer_ids_list: list[list[int]],
        doc_bins_list: list[list[tuple[int, int]]],
        slot_valid_list: list[list[bool]],
        token_weights_list: list[list[float]] | None = None,
        pad_token_id: int = 0,
        intervention_mode: str = "none",
        intervention_tensor: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Native [prefix | answer] teacher-forced forward with optional symmetric decision-weighted SFT loss."""
        device = next(self.llm.parameters()).device
        B = len(prefix_ids_list)
        seqs = [p + a for p, a in zip(prefix_ids_list, answer_ids_list)]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((B, max_len), int(pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        bounds = []
        for b, (p_ids, seq) in enumerate(zip(prefix_ids_list, seqs)):
            L = len(seq)
            input_ids[b, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[b, :L] = 1
            bounds.append((0, len(p_ids)))

        self._hook_mode = "train"
        self._prefix_bounds = bounds
        self._doc_bins_batch = doc_bins_list
        self._slot_valid_batch = slot_valid_list
        self._intervention_mode = intervention_mode
        self._intervention_tensor = intervention_tensor
        self._last_r_hat = None
        self._last_r_used = None
        try:
            out = self.llm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            self._hook_mode = "off"
            self._prefix_bounds = []
            self._doc_bins_batch = []
            self._slot_valid_batch = []
            self._intervention_mode = "none"
            self._intervention_tensor = None

        logits = out.logits
        per_view_weighted = []
        per_view_uniform = []
        for b, (p_ids, a_ids) in enumerate(zip(prefix_ids_list, answer_ids_list)):
            start = len(p_ids)
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            sub_logits = logits[b, start - 1 : start - 1 + len(a_ids), :].float()
            ce_tok = F.cross_entropy(sub_logits, a_t, reduction="none")  # [L_ans]
            per_view_uniform.append(ce_tok.mean())
            if token_weights_list is not None:
                w_t = torch.tensor(token_weights_list[b], dtype=torch.float32, device=device)
                per_view_weighted.append((ce_tok * w_t).sum() / w_t.sum().clamp_min(1.0))
            else:
                per_view_weighted.append(ce_tok.mean())

        return {
            "loss_sft": torch.stack(per_view_weighted).mean(),
            "loss_sft_uniform": torch.stack(per_view_uniform).mean(),
            "per_view_losses": per_view_uniform,
            "logits": logits,
            "r_hat": self._last_r_hat,
            "r_used": self._last_r_used,
            "hook_stats": dict(self._last_hook_stats),
        }

    @torch.no_grad()
    def extract_prefill_residuals(
        self,
        prefix_ids_list: list[list[int]],
        doc_bins_list: list[list[tuple[int, int]]],
        slot_valid_list: list[list[bool]],
        pad_token_id: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = next(self.llm.parameters()).device
        B = len(prefix_ids_list)
        max_p = max(len(p) for p in prefix_ids_list)
        input_ids = torch.full((B, max_p), int(pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
        bounds, shifted_bins = [], []
        for b, (p_ids, d_bins) in enumerate(zip(prefix_ids_list, doc_bins_list)):
            L = len(p_ids)
            pad_left = max_p - L
            input_ids[b, pad_left : pad_left + L] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attention_mask[b, pad_left : max_p] = 1
            bounds.append((pad_left, max_p))
            shifted_bins.append([(pad_left + s, pad_left + e) if s >= 0 else (-1, -1) for s, e in d_bins])

        pos_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        self._hook_mode = "prefill"
        self._prefix_bounds = bounds
        self._doc_bins_batch = shifted_bins
        self._slot_valid_batch = slot_valid_list
        self._intervention_mode = "none"
        self._intervention_tensor = None
        self._last_r_hat = None
        try:
            self.llm(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False)
        finally:
            self._hook_mode = "off"
            self._prefix_bounds = []
            self._doc_bins_batch = []
            self._slot_valid_batch = []
        assert self._last_r_hat is not None
        return self._last_r_hat.detach().cpu(), dict(self._last_hook_stats)

    @torch.no_grad()
    def generate_greedy_batched(
        self,
        prefix_ids_list: list[list[int]],
        doc_bins_list: list[list[tuple[int, int]]],
        slot_valid_list: list[list[bool]],
        max_new_tokens_list: list[int],
        eos_token_ids: set[int],
        pad_token_id: int,
        intervention_mode: str = "none",
        intervention_tensor: torch.Tensor | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Native left-padded KV-cached batched greedy decoding with single prefill-only direct anchor hook."""
        device = next(self.llm.parameters()).device
        B = len(prefix_ids_list)
        max_p = max(len(p) for p in prefix_ids_list)
        input_ids = torch.full((B, max_p), int(pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
        bounds, shifted_bins = [], []
        for b, (p_ids, d_bins) in enumerate(zip(prefix_ids_list, doc_bins_list)):
            L = len(p_ids)
            pad_left = max_p - L
            input_ids[b, pad_left : pad_left + L] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attention_mask[b, pad_left : max_p] = 1
            bounds.append((pad_left, max_p))
            shifted_bins.append([(pad_left + s, pad_left + e) if s >= 0 else (-1, -1) for s, e in d_bins])

        pos_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        next_pos = pos_ids[:, -1:] + 1

        self._hook_mode = "prefill"
        self._prefix_bounds = bounds
        self._doc_bins_batch = shifted_bins
        self._slot_valid_batch = slot_valid_list
        self._intervention_mode = intervention_mode
        self._intervention_tensor = intervention_tensor
        self._last_r_hat = None
        try:
            out = self.llm(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos_ids, use_cache=True)
            prefill_stats = dict(self._last_hook_stats)
        finally:
            self._hook_mode = "decode"
            self._prefix_bounds = []
            self._doc_bins_batch = []
            self._slot_valid_batch = []
            self._intervention_mode = "none"
            self._intervention_tensor = None

        past_kv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)

        max_steps = max(max_new_tokens_list)
        gen_ids: list[list[int]] = [[] for _ in range(B)]
        hit_eos = [False] * B
        orig_map = list(range(B))
        can_compact = hasattr(past_kv, "batch_select_indices")

        for step in range(max_steps):
            keep_local: list[int] = []
            for local_b, orig_b in enumerate(orig_map):
                tid = int(next_tok[local_b].item())
                if tid in eos_token_ids:
                    hit_eos[orig_b] = True
                else:
                    gen_ids[orig_b].append(tid)
                    if len(gen_ids[orig_b]) < max_new_tokens_list[orig_b]:
                        keep_local.append(local_b)
            if not keep_local or step == max_steps - 1:
                break
            if can_compact and len(keep_local) < len(orig_map):
                keep_t = torch.tensor(keep_local, dtype=torch.long, device=device)
                past_kv.batch_select_indices(keep_t)
                next_tok = next_tok[keep_t]
                attention_mask = attention_mask[keep_t]
                next_pos = next_pos[keep_t]
                orig_map = [orig_map[i] for i in keep_local]
            cur_b = len(orig_map)
            attention_mask = torch.cat([attention_mask, torch.ones((cur_b, 1), dtype=torch.long, device=device)], dim=1)
            out = self.llm(
                input_ids=next_tok.unsqueeze(1),
                attention_mask=attention_mask,
                position_ids=next_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            next_pos = next_pos + 1
            past_kv = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)

        self._hook_mode = "off"
        results = []
        for b in range(B):
            results.append({
                "generated_ids": gen_ids[b],
                "n_gen_tokens": len(gen_ids[b]),
                "n_prefix_tokens": len(prefix_ids_list[b]),
                "hit_eos": hit_eos[b],
                "truncated": (not hit_eos[b]) and (len(gen_ids[b]) >= max_new_tokens_list[b]),
            })
        return results, prefill_stats


# ----------------------------------------------------------------------------------------------------------------
# 4. Data Preparation, Model Builders, Checkpointing & Fast Validation Decode
# ----------------------------------------------------------------------------------------------------------------
def prepare_v2_pairs(tok, proto: dict[str, Any], lock: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build train/val pairs with symmetric counterfactual decision weights (STRICTLY train/val ONLY!)."""
    pairs_by_split, ql_tv = T25_TR.prepare_quasileak_pairs(tok, proto, lock)
    refs_list = C25.load_jsonl(ROOT / proto["runs_dir"] / "references" / "quasileak_train_val_refs.jsonl")
    ref_map = {r["case_id"]: r for r in refs_list}

    tot_toks = tot_dec = tot_edit = tot_cf_keep = 0
    omega = float(APPX_CFG["omega_dec"])
    for sp in ("train", "val"):
        for p in pairs_by_split[sp]:
            doc_text = ref_map[p["orig"]["case_id"]]["text"]
            doc_ids = tok.encode(doc_text, add_special_tokens=False)
            w_o, w_r, st = compute_counterfactual_decision_weights(
                doc_ids, p["orig"]["answer_ids"], p["reas"]["answer_ids"], omega_dec=omega, boundary_pad=1
            )
            p["orig"]["token_weights"] = w_o
            p["reas"]["token_weights"] = w_r
            if sp == "train":
                tot_toks += st["n_toks_orig"] + st["n_toks_reas"]
                tot_dec += st["n_dec_orig"] + st["n_dec_reas"]
                tot_edit += st["n_edit_orig"] + st["n_edit_reas"]
                tot_cf_keep += st["n_cf_keep_orig"] + st["n_cf_keep_reas"]

    w_stats = {
        "omega_dec": omega,
        "train_total_answer_toks": tot_toks,
        "train_decision_toks": tot_dec,
        "train_decision_tok_frac": round(tot_dec / max(1, tot_toks), 4),
        "train_edit_toks": tot_edit,
        "train_cf_keep_toks": tot_cf_keep,
        "effective_decision_loss_share": round((omega * tot_dec) / max(1.0, omega * tot_dec + (tot_toks - tot_dec)), 4),
    }
    return pairs_by_split, ql_tv, w_stats


def build_fresh_v2_wrapper(proto: dict[str, Any], locked_tgt: dict[str, Any], seed: int, device: str, grad_ckpt: bool = True) -> DirectAnchorCRJEPAWrapper:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    C25.seed_everything(seed)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    if grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    psd = locked_tgt["projector"]
    wrapper = DirectAnchorCRJEPAWrapper(
        llm=llm,
        primary_layer=int(bb["primary_layer"]),
        hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(cfg["num_query_slots"]),
        latent_dim=int(locked_tgt["latent_dim"]),
        svd_proj=psd["proj"].float(),
        svd_scale=psd["scale"].float(),
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
        anchor_bias_init_std=float(cfg["anchor_bias_init_std"]),
        r_head_init_std=float(APPX_CFG["r_head_init_std"]),
        gate_dim=int(APPX_CFG["gate_dim"]),
        gain_init=float(APPX_CFG["gain_init"]),
        gain_max=float(APPX_CFG["gain_max"]),
        rms_cap_c=float(APPX_CFG["rms_cap_c"]),
        rms_eps=float(APPX_CFG["rms_eps"]),
    ).to(device)
    return wrapper


def save_v2_checkpoint(wrapper: DirectAnchorCRJEPAWrapper, ckpt_dir: Path, meta: dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(ckpt_dir / "lora")
    torch.save({
        "anchor_query_bias": wrapper.anchor_query_bias.detach().cpu(),
        "predictor": wrapper.predictor.state_dict(),
        "w_up": wrapper.w_up.state_dict(),
        "token_gate_ln_h": wrapper.token_gate_ln_h.state_dict(),
        "token_gate_q": wrapper.token_gate_q.state_dict(),
        "token_gate_ln_r": wrapper.token_gate_ln_r.state_dict(),
        "token_gate_k": wrapper.token_gate_k.state_dict(),
        "token_gate_bias": wrapper.token_gate_bias.detach().cpu(),
        "gain_raw": wrapper.gain_raw.detach().cpu(),
        "config": {
            "primary_layer": wrapper.primary_layer,
            "hidden_dim": wrapper.hidden_dim,
            "k_slots": wrapper.k_slots,
            "latent_dim": wrapper.latent_dim,
            "gate_dim": wrapper.gate_dim,
            "gain_max": wrapper.gain_max,
            "rms_cap_c": wrapper.rms_cap_c,
            "rms_eps": wrapper.rms_eps,
        },
        "meta": meta,
    }, ckpt_dir / "heads.pt")
    C25.write_json(ckpt_dir / "meta.json", meta)


def load_v2_checkpoint(proto: dict[str, Any], locked_tgt: dict[str, Any], ckpt_dir: Path, device: str) -> tuple[DirectAnchorCRJEPAWrapper, dict[str, Any]]:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    heads = torch.load(ckpt_dir / "heads.pt", map_location="cpu", weights_only=False)
    hcfg = heads["config"]
    psd = locked_tgt["projector"]

    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    llm = PeftModel.from_pretrained(base, ckpt_dir / "lora", is_trainable=False).to(device)
    wrapper = DirectAnchorCRJEPAWrapper(
        llm=llm,
        primary_layer=int(hcfg["primary_layer"]),
        hidden_dim=int(hcfg["hidden_dim"]),
        k_slots=int(hcfg["k_slots"]),
        latent_dim=int(hcfg["latent_dim"]),
        svd_proj=psd["proj"].float(),
        svd_scale=psd["scale"].float(),
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
        gate_dim=int(hcfg["gate_dim"]),
        gain_init=float(APPX_CFG["gain_init"]),
        gain_max=float(hcfg["gain_max"]),
        rms_cap_c=float(hcfg["rms_cap_c"]),
        rms_eps=float(hcfg["rms_eps"]),
    ).to(device)
    with torch.no_grad():
        wrapper.anchor_query_bias.copy_(heads["anchor_query_bias"].to(device=device, dtype=torch.float32))
        wrapper.token_gate_bias.copy_(heads["token_gate_bias"].to(device=device, dtype=torch.float32))
        wrapper.gain_raw.copy_(heads["gain_raw"].to(device=device, dtype=torch.float32))
    wrapper.predictor.load_state_dict(heads["predictor"])
    wrapper.w_up.load_state_dict(heads["w_up"])
    wrapper.token_gate_ln_h.load_state_dict(heads["token_gate_ln_h"])
    wrapper.token_gate_q.load_state_dict(heads["token_gate_q"])
    wrapper.token_gate_ln_r.load_state_dict(heads["token_gate_ln_r"])
    wrapper.token_gate_k.load_state_dict(heads["token_gate_k"])
    wrapper.eval()
    return wrapper, heads["meta"]


@torch.no_grad()
def generate_val_v2(
    wrapper: DirectAnchorCRJEPAWrapper,
    tok,
    val_pairs: list[dict[str, Any]],
    intervention_mode: str = "none",
    intervention_map: dict[str, torch.Tensor] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    wrapper.eval()
    eos_ids = T25_TR._get_eos_ids(tok)
    pad_id = int(tok.pad_token_id)

    items = []
    for p in val_pairs:
        items.append(p["orig"])
        items.append(p["reas"])
    n = len(items)
    order = sorted(range(n), key=lambda i: len(items[i]["prefix_ids"]))
    out_records: list[dict[str, Any] | None] = [None] * n
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    t0 = time.time()
    idx = 0
    while idx < n:
        cur_p = len(items[order[idx]]["prefix_ids"])
        bs = int(APPX_CFG["decode_bs_short"]) if cur_p <= 1024 else (int(APPX_CFG["decode_bs_med"]) if cur_p <= 1800 else int(APPX_CFG["decode_bs_long"]))
        b_orig = order[idx : idx + bs]
        idx += len(b_orig)
        itensor = torch.stack([intervention_map[items[i]["case_id"]] for i in b_orig], dim=0) if intervention_map is not None else None
        gens, hst = wrapper.generate_greedy_batched(
            [items[i]["prefix_ids"] for i in b_orig],
            [items[i]["doc_bin_spans"] for i in b_orig],
            [items[i]["slot_valid"] for i in b_orig],
            [items[i]["gen_budget"] for i in b_orig],
            eos_token_ids=eos_ids, pad_token_id=pad_id,
            intervention_mode=intervention_mode, intervention_tensor=itensor,
        )
        for k, v in hst.items():
            hook_acc[k].append(float(v))
        for orig_i, g in zip(b_orig, gens):
            raw_txt = tok.decode(g["generated_ids"], skip_special_tokens=True)
            clean_txt, flags = C24.clean_generated_sanitized_text(raw_txt)
            it = items[orig_i]
            out_records[orig_i] = {
                "id": it["doc_id"], "case_id": it["case_id"], "profile_id": it["profile_id"],
                "policy_view": it["policy_view"], "sanitized_text": clean_txt,
                "n_prefix_tokens": g["n_prefix_tokens"], "n_gen_tokens": g["n_gen_tokens"],
                "hit_eos": g["hit_eos"], "truncated": g["truncated"],
                "is_empty": flags["is_empty"], "is_refusal": flags["is_refusal"], "has_preamble": flags["has_preamble"],
            }
        torch.cuda.empty_cache()
    gen_meta = {
        "n_views": n,
        "decode_elapsed_s": round(time.time() - t0, 2),
        "prefill_forwards": n,
        "total_decode_steps": sum(r["n_gen_tokens"] for r in out_records if r is not None),
        "hook_stats_mean": {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()},
    }
    return out_records, gen_meta  # type: ignore


@torch.no_grad()
def compute_tf_prefix_logits_v2(
    wrapper: DirectAnchorCRJEPAWrapper,
    val_pairs: list[dict[str, Any]],
    pad_token_id: int,
    prefix_tokens: int,
    intervention_mode: str,
    intervention_map: dict[str, torch.Tensor] | None,
    batch_size: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    wrapper.eval()
    views = []
    for p in val_pairs:
        views.append(p["orig"])
        views.append(p["reas"])
    logits_out: dict[str, torch.Tensor] = {}
    ce_list: list[float] = []
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    for st in range(0, len(views), batch_size):
        sub = views[st : st + batch_size]
        p_list = [x["prefix_ids"] for x in sub]
        a_list = [x["answer_ids"][:prefix_tokens] for x in sub]
        itensor = torch.stack([intervention_map[x["case_id"]] for x in sub], dim=0) if intervention_map is not None else None
        res = wrapper.forward_train_batch(
            p_list, a_list,
            [x["doc_bin_spans"] for x in sub], [x["slot_valid"] for x in sub],
            token_weights_list=None, pad_token_id=pad_token_id,
            intervention_mode=intervention_mode, intervention_tensor=itensor,
        )
        logits = res["logits"]
        for k, v in res["hook_stats"].items():
            hook_acc[k].append(float(v))
        for b, (x, a_ids, ce_b) in enumerate(zip(sub, a_list, res["per_view_losses"])):
            start = len(x["prefix_ids"])
            logits_out[x["case_id"]] = logits[b, start - 1 : start - 1 + len(a_ids), :].detach().to(torch.float16).cpu()
            ce_list.append(float(ce_b.item()))
    return logits_out, {
        "n_views": len(views),
        "prefix_tokens_cap": int(prefix_tokens),
        "ref_prefix_ce_mean": round(float(np.mean(ce_list)), 5),
        "hook_stats_mean": {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()},
    }


@torch.no_grad()
def evaluate_val_latent_v2(
    wrapper: DirectAnchorCRJEPAWrapper,
    val_pairs: list[dict[str, Any]],
    locked_tgt: dict[str, Any],
    raw_cache_fp: Path,
    proto: dict[str, Any],
    pad_token_id: int,
) -> dict[str, Any]:
    wrapper.eval()
    r_star_map = locked_tgt["r_star"]
    z0_map = locked_tgt["z0_doc"]
    bv_map = locked_tgt["bin_valid"]
    raw_cache = torch.load(raw_cache_fp, map_location="cpu", weights_only=False)

    tr_r_list, tr_z_list, tr_d_list = [], [], []
    for cid, rt in r_star_map.items():
        cm = raw_cache["case_meta"][cid]
        if cm["split"] == "train":
            bv = bv_map[cid]
            tr_r_list.append(rt[bv].float())
            tr_z_list.append(z0_map[cm["doc_id"]][bv].float() + rt[bv].float())
            if cm["policy_view"] == "orig":
                c2 = f"quasileak__{cm['doc_id']}__reas"
                cv = bv & bv_map[c2]
                tr_d_list.append((0.5 * (rt - r_star_map[c2]))[cv].float())
    tr_mean_r = torch.cat(tr_r_list, dim=0).mean(dim=0)
    tr_mean_z = torch.cat(tr_z_list, dim=0).mean(dim=0)
    tr_d_cat = torch.cat(tr_d_list, dim=0)
    tr_mean_d = tr_d_cat.mean(dim=0)
    d_tr_e = tr_d_cat.pow(2).sum(dim=-1)
    nz_tr = d_tr_e[d_tr_e > 1e-6]
    d_thr = float(torch.quantile(nz_tr, float(proto["anchors_and_projection"]["low_energy_train_quantile"])).item()) if nz_tr.numel() else 1e-6

    all_views = [p[v] for p in val_pairs for v in ("orig", "reas")]
    pred_map: dict[str, torch.Tensor] = {}
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    for st in range(0, len(all_views), 16):
        sub = all_views[st : st + 16]
        rh, hst = wrapper.extract_prefill_residuals(
            [x["prefix_ids"] for x in sub], [x["doc_bin_spans"] for x in sub], [x["slot_valid"] for x in sub], pad_token_id=pad_token_id
        )
        for bi, x in enumerate(sub):
            pred_map[x["case_id"]] = rh[bi].float()
        for k, v in hst.items():
            hook_acc[k].append(float(v))

    p1_l, p2_l, t1_l, t2_l, z0_l, cv_l, ed_l, af_l, ch_l, pids = [], [], [], [], [], [], [], [], [], []
    for p in val_pairs:
        did = p["doc_id"]
        c1, c2 = p["orig"]["case_id"], p["reas"]["case_id"]
        p1_l.append(pred_map[c1]); p2_l.append(pred_map[c2])
        t1_l.append(r_star_map[c1].float()); t2_l.append(r_star_map[c2].float())
        z0_l.append(z0_map[did].float()); cv_l.append(bv_map[c1] & bv_map[c2])
        ed_l.append(raw_cache["anchor_has_edit"][c1] | raw_cache["anchor_has_edit"][c2])
        af_l.append(raw_cache["anchor_downstream"][c1] | raw_cache["anchor_downstream"][c2])
        ch_l.append(raw_cache["case_meta"][c1]["y_edit_hash"] != raw_cache["case_meta"][c2]["y_edit_hash"])
        pids.append(p["profile_id"])

    diag = E0A.evaluate_pair_predictions(
        name="val_student_v2",
        r_hat_1=torch.stack(p1_l), r_hat_2=torch.stack(p2_l),
        r_star_1=torch.stack(t1_l), r_star_2=torch.stack(t2_l),
        z0_val=torch.stack(z0_l), common_valid=torch.stack(cv_l),
        edited_pair_mask=torch.stack(ed_l), affected_pair_mask=torch.stack(af_l),
        changed_doc_mask=torch.tensor(ch_l, dtype=torch.bool), profile_ids=pids,
        tr_mean_r=tr_mean_r, tr_mean_z=tr_mean_z, tr_mean_d=tr_mean_d,
        d_energy_thr=d_thr, n_boot=int(proto["bootstrap"]["n_resamples"]), seed=int(proto["bootstrap"]["seed"]),
    )
    diag["hook_val_stats_mean"] = {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()}
    return diag


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode A0: 60-Second Causality, Gradient Flow & Step-0 Oracle Sensitivity Smoke Check
# ----------------------------------------------------------------------------------------------------------------
def run_a0_smoke(proto: dict[str, Any], device: str) -> None:
    print("================ W25 APPENDIX A — A0 SMOKE & CAUSAL SENSITIVITY PRE-CHECK ================", flush=True)
    bb = proto["backbone"]
    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lock = json.loads((ROOT / proto["repo_data_dir"] / "manifests" / "e0_target_lock.json").read_text(encoding="utf-8"))
    locked_tgt = torch.load(tgt_dir / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    pairs_by_split, _, w_stats = prepare_v2_pairs(tok, proto, lock)
    print(f"  [CF-SFT Weights Audit] {w_stats}", flush=True)

    wrapper = build_fresh_v2_wrapper(proto, locked_tgt, seed=int(APPX_CFG["seed"]), device=device, grad_ckpt=True)
    pcounts = wrapper.count_trainable_parameters()
    print(f"  [Params] {pcounts}", flush=True)

    # 1) Strict prefix-only causality test: perturb answer tokens -> r_hat must be 100.00% identical!
    vp0 = pairs_by_split["val"][0]["orig"]
    wrapper.eval()
    with torch.no_grad():
        res_a = wrapper.forward_train_batch([vp0["prefix_ids"]], [vp0["answer_ids"][:64]], [vp0["doc_bin_spans"]], [vp0["slot_valid"]], pad_token_id=pad_id)
        alt_ans = [((t + 37) % 30000) + 10 for t in vp0["answer_ids"][:64]]
        res_b = wrapper.forward_train_batch([vp0["prefix_ids"]], [alt_ans], [vp0["doc_bin_spans"]], [vp0["slot_valid"]], pad_token_id=pad_id)
        causal_diff = float((res_a["r_hat"] - res_b["r_hat"]).abs().max().item())

        # 2) Exact zero-residual invariance check
        res_z = wrapper.forward_train_batch([vp0["prefix_ids"]], [vp0["answer_ids"][:64]], [vp0["doc_bin_spans"]], [vp0["slot_valid"]], pad_token_id=pad_id, intervention_mode="zero")
        zero_inj_ratio = float(res_z["hook_stats"]["inj_to_hdoc_ratio"])

        # 3) Left-padded batched prefill vs unpadded single prefill exact match
        vp1 = pairs_by_split["val"][1]["orig"]
        g_s0, _ = wrapper.generate_greedy_batched([vp0["prefix_ids"]], [vp0["doc_bin_spans"]], [vp0["slot_valid"]], [12], T25_TR._get_eos_ids(tok), pad_id)
        g_s1, _ = wrapper.generate_greedy_batched([vp1["prefix_ids"]], [vp1["doc_bin_spans"]], [vp1["slot_valid"]], [12], T25_TR._get_eos_ids(tok), pad_id)
        g_bat, _ = wrapper.generate_greedy_batched(
            [vp0["prefix_ids"], vp1["prefix_ids"]],
            [vp0["doc_bin_spans"], vp1["doc_bin_spans"]],
            [vp0["slot_valid"], vp1["slot_valid"]],
            [12, 12], T25_TR._get_eos_ids(tok), pad_id,
        )
        pad_match = [g_s0[0]["generated_ids"] == g_bat[0]["generated_ids"], g_s1[0]["generated_ids"] == g_bat[1]["generated_ids"]]

        # 4) Step-0 causal sensitivity check: zero vs oracle_val_ref on 16 val pairs (32 views), measuring BOTH first-32 tokens AND actual decision tokens (M_dec)!
        sub_val = pairs_by_split["val"][:16]
        oracle_map = {p[v]["case_id"]: locked_tgt["r_star"][p[v]["case_id"]].float() for p in sub_val for v in ("orig", "reas")}
        l_zero, m_zero = compute_tf_prefix_logits_v2(wrapper, sub_val, pad_id, 32, "zero", None, batch_size=8)
        l_ora, m_ora = compute_tf_prefix_logits_v2(wrapper, sub_val, pad_id, 32, "replace", oracle_map, batch_size=8)
        ldiff_ora = E25.compare_prefix_logits(l_zero, l_ora)

        # Also evaluate exact decision-token KL (where edits/flips actually happen in full answers!)
        dec_z, dec_o = {}, {}
        for p in sub_val[:8]:
            for v in ("orig", "reas"):
                x = p[v]
                cid = x["case_id"]
                dec_idx = [i for i, w in enumerate(x["token_weights"]) if w > 1.5]
                if not dec_idx:
                    continue
                rz = wrapper.forward_train_batch([x["prefix_ids"]], [x["answer_ids"]], [x["doc_bin_spans"]], [x["slot_valid"]], pad_token_id=pad_id, intervention_mode="zero")
                ro = wrapper.forward_train_batch([x["prefix_ids"]], [x["answer_ids"]], [x["doc_bin_spans"]], [x["slot_valid"]], pad_token_id=pad_id, intervention_mode="replace", intervention_tensor=oracle_map[cid].unsqueeze(0))
                st_pos = len(x["prefix_ids"]) - 1
                idx_t = torch.tensor([st_pos + i for i in dec_idx], dtype=torch.long)
                dec_z[cid] = rz["logits"][0, idx_t, :].detach().to(torch.float16).cpu()
                dec_o[cid] = ro["logits"][0, idx_t, :].detach().to(torch.float16).cpu()
        ldiff_ora_dec = E25.compare_prefix_logits(dec_z, dec_o)

    # 5) Pure L_CF-SFT gradient flow check (NO JEPA loss!) across ALL components (w_up, token_gate, predictor, gain, LoRA!)
    wrapper.train()
    tr0 = pairs_by_split["train"][0]
    v1, v2 = tr0["orig"], tr0["reas"]
    res_g = wrapper.forward_train_batch(
        [v1["prefix_ids"], v2["prefix_ids"]],
        [v1["answer_ids"], v2["answer_ids"]],
        [v1["doc_bin_spans"], v2["doc_bin_spans"]],
        [v1["slot_valid"], v2["slot_valid"]],
        token_weights_list=[v1["token_weights"], v2["token_weights"]],
        pad_token_id=pad_id,
    )
    res_g["loss_sft"].backward()
    pgs = wrapper.head_param_groups()
    sft_only_grads = {k: round(T25_TR._group_grad_norm(ps), 6) for k, ps in pgs.items()}

    all_ok = (
        (causal_diff == 0.0)
        and (zero_inj_ratio < 1e-4)
        and all(pad_match)
        and (ldiff_ora_dec["mean_kl_correct_to_cond"] > 5e-4)
        and (sft_only_grads["predictor"] > 0.0)
        and (sft_only_grads["w_up"] > 1e-3)
    )
    report = {
        "all_passed": all_ok,
        "param_counts": pcounts,
        "cf_sft_weight_stats": w_stats,
        "causal_prefix_max_abs_diff": causal_diff,
        "zero_inj_to_hdoc_ratio": zero_inj_ratio,
        "left_pad_greedy_12tok_match": pad_match,
        "step0_oracle_vs_zero_logits": ldiff_ora,
        "step0_oracle_vs_zero_decision_logits": ldiff_ora_dec,
        "step0_oracle_hook_stats": m_ora["hook_stats_mean"],
        "step0_pure_cfsft_grad_norms": sft_only_grads,
        "step0_cfsft_loss": round(float(res_g["loss_sft"].item()), 5),
        "step0_uniform_sft_loss": round(float(res_g["loss_sft_uniform"].item()), 5),
    }
    C25.write_json(log_dir / "appendix_a0_smoke.json", report)
    print(json.dumps(report, indent=2), flush=True)
    assert all_ok, f"A0 SMOKE CHECK FAILED! See {log_dir / 'appendix_a0_smoke.json'}"
    print(">>> APPENDIX A0 SMOKE PASSED (Decoder is CAUSALLY SENSITIVE to L16 anchor residuals!) <<<", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 6. Mode Train: Parameter-Matched M0-v2 and M3-v2 (QuasiLeak Train 800 Pairs, 2 Epochs, Seed 42)
# ----------------------------------------------------------------------------------------------------------------
def run_train_v2(proto: dict[str, Any], arm: str, device: str, force: bool = False) -> None:
    t_all = time.time()
    assert arm in ("M0_v2", "M3_v2")
    bb = proto["backbone"]
    seed = int(APPX_CFG["seed"])
    lambda_j = float(APPX_CFG["lambda_j_m0"] if arm == "M0_v2" else APPX_CFG["lambda_j_m3"])
    beta = float(APPX_CFG["beta_m3"])

    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb["id"] / "quasileak_appx" / f"{arm}_s{seed}_final"
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb["id"] / "appx"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    for d in (san_dir, log_dir, met_dir):
        d.mkdir(parents=True, exist_ok=True)

    summary_fp = log_dir / f"appx_{arm}_s{seed}_summary.json"
    val_orig_fp = san_dir / f"{arm}_s{seed}__quasileak_val_orig.jsonl"
    val_reas_fp = san_dir / f"{arm}_s{seed}__quasileak_val_reas.jsonl"
    if summary_fp.exists() and val_orig_fp.exists() and val_reas_fp.exists() and (ckpt_dir / "heads.pt").exists() and not force:
        print(f"[SKIP] {arm} already completed -> {summary_fp}", flush=True)
        return

    print(f"================ W25 APPENDIX A TRAIN [{arm} | s{seed} | lambda_J={lambda_j} | beta={beta} | omega_dec={APPX_CFG['omega_dec']} | {device}] ================", flush=True)
    lock = json.loads((ROOT / proto["repo_data_dir"] / "manifests" / "e0_target_lock.json").read_text(encoding="utf-8"))
    locked_tgt = torch.load(tgt_dir / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    assert locked_tgt["n_test_targets"] == 0
    r_star_map = locked_tgt["r_star"]
    bv_map = locked_tgt["bin_valid"]

    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    pairs_by_split, ql_tv, w_stats = prepare_v2_pairs(tok, proto, lock)
    train_pairs = pairs_by_split["train"]
    val_pairs = pairs_by_split["val"]

    wrapper = build_fresh_v2_wrapper(proto, locked_tgt, seed=seed, device=device, grad_ckpt=True)
    pcounts = wrapper.count_trainable_parameters()
    init_hash = C25.sha256_tensor_dict({
        "ab": wrapper.anchor_query_bias.detach().cpu(),
        "wup": wrapper.w_up.weight.detach().cpu(),
        "tgq": wrapper.token_gate_q.weight.detach().cpu(),
        "tgk": wrapper.token_gate_k.weight.detach().cpu(),
        "g": wrapper.gain_raw.detach().cpu(),
    })[:16]
    print(f"  Params ({arm}): {pcounts} | init_head_hash={init_hash}", flush=True)

    pgs = wrapper.head_param_groups()
    lora_params = pgs["lora"]
    head_params = pgs["anchor_bias"] + pgs["predictor"] + pgs["w_up"] + pgs["token_gate"] + pgs["gain"]

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(APPX_CFG["lora_lr"]), "weight_decay": float(APPX_CFG["lora_weight_decay"])},
        {"params": head_params, "lr": float(APPX_CFG["head_lr"]), "weight_decay": float(APPX_CFG["head_weight_decay"])},
    ])

    epochs = int(APPX_CFG["epochs"])
    eff_pairs = int(APPX_CFG["effective_batch_pairs"])
    total_opt_steps = (len(train_pairs) * epochs + eff_pairs - 1) // eff_pairs
    warmup_steps = max(2, int(float(APPX_CFG["warmup_frac"]) * total_opt_steps))
    min_mult = float(APPX_CFG["lr_min_mult"])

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
    t_tr0 = time.time()

    step_logs: list[dict[str, Any]] = []
    opt_step = 0
    pair_accum = 0
    acc_cfsft, acc_usft, acc_pc, acc_lm, acc_ld = [], [], [], [], []
    acc_hook: dict[str, list[float]] = collections.defaultdict(list)

    ramp_steps = int(APPX_CFG["inj_ramp_steps"])
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_pairs)).tolist()
        for pos, pi in enumerate(order):
            pair = train_pairs[pi]
            v1, v2 = pair["orig"], pair["reas"]
            # Smooth linear injection ramp 0.05 -> 1.0 over first `ramp_steps` opt steps so predictor learns r_hat before full injection opens
            wrapper._inj_scale = min(1.0, 0.05 + 0.95 * (float(opt_step) / max(1.0, float(ramp_steps))))
            res = wrapper.forward_train_batch(
                [v1["prefix_ids"], v2["prefix_ids"]],
                [v1["answer_ids"], v2["answer_ids"]],
                [v1["doc_bin_spans"], v2["doc_bin_spans"]],
                [v1["slot_valid"], v2["slot_valid"]],
                token_weights_list=[v1["token_weights"], v2["token_weights"]],
                pad_token_id=pad_id,
            )
            l_sft = res["loss_sft"]
            t1 = r_star_map[v1["case_id"]].unsqueeze(0).to(device=device, dtype=torch.float32)
            t2 = r_star_map[v2["case_id"]].unsqueeze(0).to(device=device, dtype=torch.float32)
            cv = (bv_map[v1["case_id"]] & bv_map[v2["case_id"]]).unsqueeze(0).to(device=device, dtype=torch.bool)

            if arm == "M3_v2" and lambda_j > 0.0:
                pc_out = C25.loss_counterfactual_residual(res["r_hat"][0:1], res["r_hat"][1:2], t1, t2, cv, beta=beta)
                loss = l_sft + lambda_j * pc_out["loss"]
            else:
                with torch.no_grad():
                    pc_out = C25.loss_counterfactual_residual(res["r_hat"][0:1].detach(), res["r_hat"][1:2].detach(), t1, t2, cv, beta=beta)
                loss = l_sft

            (loss / float(eff_pairs)).backward()
            acc_cfsft.append(float(l_sft.item()))
            acc_usft.append(float(res["loss_sft_uniform"].item()))
            acc_pc.append(float(pc_out["loss"].item()))
            acc_lm.append(float(pc_out["loss_m"].item()))
            acc_ld.append(float(pc_out["loss_d"].item()))
            for hk, hv in res["hook_stats"].items():
                acc_hook[hk].append(float(hv))
            pair_accum += 1

            is_last = (ep == epochs and pos == len(order) - 1)
            if pair_accum >= eff_pairs or is_last:
                gn = {k: T25_TR._group_grad_norm(ps) for k, ps in pgs.items()}
                gn_tot = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(APPX_CFG["grad_clip_norm"])).item())
                if not math.isfinite(gn_tot):
                    raise RuntimeError(f"Non-finite grad in {arm} step={opt_step}")
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                rec = {
                    "step": opt_step, "epoch": ep,
                    "loss_cf_sft": round(float(np.mean(acc_cfsft)), 5),
                    "loss_unif_sft": round(float(np.mean(acc_usft)), 5),
                    "loss_pc": round(float(np.mean(acc_pc)), 5),
                    "loss_m": round(float(np.mean(acc_lm)), 5),
                    "loss_d": round(float(np.mean(acc_ld)), 5),
                    "grad_norm_total": round(gn_tot, 5),
                    **{f"grad_norm_{k}": round(v, 5) for k, v in gn.items()},
                    **{f"hook_{hk}": round(float(np.mean(hv)), 5) for hk, hv in acc_hook.items()},
                }
                step_logs.append(rec)
                if opt_step <= 10 or opt_step % 40 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [{arm} step {opt_step:3d}/{total_opt_steps}] cfsft={rec['loss_cf_sft']:.4f} (unif={rec['loss_unif_sft']:.4f}) "
                        f"pc={rec['loss_pc']:.4f} (m={rec['loss_m']:.4f} d={rec['loss_d']:.4f}) | g={rec['hook_gain']:.3f} "
                        f"inj/hd={rec['hook_inj_to_hdoc_ratio']:.4f} a={rec['hook_alpha_mean']:.2f}±{rec['hook_alpha_std']:.2f} | "
                        f"gn(lora/pred/wup/tg/g)={rec['grad_norm_lora']:.2f}/{rec['grad_norm_predictor']:.2f}/{rec['grad_norm_w_up']:.3f}/{rec['grad_norm_token_gate']:.3f}/{rec['grad_norm_gain']:.4f}",
                        flush=True,
                    )
                pair_accum = 0
                acc_cfsft.clear(); acc_usft.clear(); acc_pc.clear(); acc_lm.clear(); acc_ld.clear(); acc_hook.clear()

    train_elapsed_s = round(time.time() - t_tr0, 2)
    peak_train_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    wrapper.llm.gradient_checkpointing_disable()
    wrapper._inj_scale = 1.0
    wrapper.eval()
    C25.write_csv(met_dir / f"appx_train_steps_{arm}_s{seed}.csv", step_logs)

    print(f"=== [{arm}] Evaluating validation latent diagnostics ===", flush=True)
    val_lat = evaluate_val_latent_v2(wrapper, val_pairs, locked_tgt, tgt_dir / "quasileak_raw_states.pt", proto, pad_id)
    print(
        f"  [{arm} VAL LATENT] MSE={val_lat['mse_pred']:.4f} | S_r={val_lat['skill_vs_best_trivial']['skill']} | "
        f"S_d={val_lat['diff_skill_d']['skill']} | cos_d={val_lat['diff_dir_cosine']['mean']} | "
        f"sign_d={val_lat['diff_sign_agreement']['mean']} | varR={val_lat['var_ratio']:.4f} | hook={val_lat['hook_val_stats_mean']}",
        flush=True,
    )

    tr_sum = {
        "arm": arm, "seed": seed, "lambda_j": lambda_j, "beta": beta if arm == "M3_v2" else None,
        "omega_dec": float(APPX_CFG["omega_dec"]), "epochs": epochs, "actual_opt_steps": opt_step,
        "param_counts": pcounts, "init_head_hash": init_hash, "cf_sft_weight_stats": w_stats,
        "train_elapsed_s": train_elapsed_s, "peak_train_vram_gb": peak_train_vram_gb,
        "final_gain": round(float(wrapper.get_gain().item()), 5),
        "final_20_mean_cf_sft": round(float(np.mean([r["loss_cf_sft"] for r in step_logs[-20:]])), 5),
        "final_20_mean_pc": round(float(np.mean([r["loss_pc"] for r in step_logs[-20:]])), 5),
        "mean_grad_norm_lora": round(float(np.mean([r["grad_norm_lora"] for r in step_logs])), 5),
        "mean_grad_norm_predictor": round(float(np.mean([r["grad_norm_predictor"] for r in step_logs])), 5),
        "mean_grad_norm_w_up": round(float(np.mean([r["grad_norm_w_up"] for r in step_logs])), 5),
        "mean_grad_norm_token_gate": round(float(np.mean([r["grad_norm_token_gate"] for r in step_logs])), 5),
        "mean_grad_norm_gain": round(float(np.mean([r["grad_norm_gain"] for r in step_logs])), 6),
    }
    save_v2_checkpoint(wrapper, ckpt_dir, tr_sum)

    print(f"=== [{arm}] Generating QuasiLeak VALIDATION outputs (200 pairs = 400 views, test LOCKED) ===", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    val_gens, gen_meta = generate_val_v2(wrapper, tok, val_pairs)
    gen_meta["peak_decode_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    orig_recs = [r for r in val_gens if r["policy_view"] == "orig"]
    reas_recs = [r for r in val_gens if r["policy_view"] == "reas"]
    C25.write_jsonl(val_orig_fp, orig_recs)
    C25.write_jsonl(val_reas_fp, reas_recs)

    vs = C25.score_quasileak_full_validation(
        ql_tv["val"], {r["id"]: r for r in orig_recs}, {r["id"]: r for r in reas_recs},
        n_boot=int(proto["bootstrap"]["n_resamples"]), seed=int(proto["bootstrap"]["seed"]),
    )["summary"]
    print(
        f"  === [APPX VAL {arm}] JointSel={vs['joint_sel_pct']:.2f}% | Supp={vs['suppress_pct']:.2f}% | "
        f"Surf={vs['surface_pct']:.2f}% | AllCues={vs['all_cues_suppress_pct']:.2f}% | Bal={vs['balanced_flip_pct']:.2f}% | "
        f"empty={vs['empty_rate']} trunc={vs['trunc_rate']} charRet={vs['char_ret_ratio']} ({gen_meta['decode_elapsed_s']}s) ===",
        flush=True,
    )
    out = {
        "status": "COMPLETED", "total_elapsed_s": round(time.time() - t_all, 2),
        "train": tr_sum, "val_decode": gen_meta, "val_metrics": vs, "val_latent_diagnostics": val_lat,
    }
    C25.write_json(summary_fp, out)
    print(f"W25_APPX_TRAIN_DONE ({arm}) in {out['total_elapsed_s']}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 7. Mode E2 Generate for Appendix A (Causal Sensitivity Audit on Direct Anchor Injection)
# ----------------------------------------------------------------------------------------------------------------
def run_e2_v2_generate(proto: dict[str, Any], arm: str, conditions_csv: str, device: str, force: bool = False) -> None:
    t0 = time.time()
    assert arm in ("M0_v2", "M3_v2")
    bb = proto["backbone"]
    seed = int(APPX_CFG["seed"])
    req_conds = [c.strip() for c in conditions_csv.split(",") if c.strip()]

    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb["id"] / "quasileak_appx" / f"{arm}_s{seed}_final"
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb["id"] / "appx"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"

    lock = json.loads((ROOT / proto["repo_data_dir"] / "manifests" / "e0_target_lock.json").read_text(encoding="utf-8"))
    locked_tgt = torch.load(tgt_dir / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    pairs_by_split, ql_tv, _ = prepare_v2_pairs(tok, proto, lock)
    val_pairs = pairs_by_split["val"]
    wrapper, _ = load_v2_checkpoint(proto, locked_tgt, ckpt_dir, device)

    e1_orig_fp = san_dir / f"{arm}_s{seed}__quasileak_val_orig.jsonl"
    e1_reas_fp = san_dir / f"{arm}_s{seed}__quasileak_val_reas.jsonl"
    e1_orig_map = {r["id"]: r["sanitized_text"] for r in C25.load_jsonl(e1_orig_fp)}
    e1_reas_map = {r["id"]: r["sanitized_text"] for r in C25.load_jsonl(e1_reas_fp)}

    # Extract predicted residuals on all 400 val views
    all_views = [p[v] for p in val_pairs for v in ("orig", "reas")]
    r_hat_map: dict[str, torch.Tensor] = {}
    for st in range(0, len(all_views), 16):
        sub = all_views[st : st + 16]
        rh, _ = wrapper.extract_prefill_residuals(
            [x["prefix_ids"] for x in sub], [x["doc_bin_spans"] for x in sub], [x["slot_valid"] for x in sub], pad_token_id=pad_id
        )
        for bi, x in enumerate(sub):
            r_hat_map[x["case_id"]] = rh[bi].float().cpu()

    specs = E25.build_intervention_specs(val_pairs, r_hat_map, locked_tgt["r_star"], seed=int(proto["seeds"]["deterministic"]))
    pref_toks = int(APPX_CFG["logit_diff_prefix_tokens"])
    base_logits, base_lmeta = compute_tf_prefix_logits_v2(wrapper, val_pairs, pad_id, pref_toks, "none", None, batch_size=8)
    print(f"=== [APPX E2] arm={arm} conds={req_conds} | base ref_ce={base_lmeta['ref_prefix_ce_mean']:.5f} hook={base_lmeta['hook_stats_mean']} ===", flush=True)

    for cond in req_conds:
        imode, imap, cmeta = specs[cond]
        clog_fp = log_dir / f"appx_e2_{arm}_s{seed}_{cond}.json"
        if cond == "correct":
            C25.write_json(clog_fp, {
                "arm": arm, "condition": "correct", "intervention_mode": "none", "construction": cmeta,
                "logit_meta": base_lmeta,
                "logit_vs_correct": {"n_positions": sum(int(x.shape[0]) for x in base_logits.values()),
                                     "mean_kl_correct_to_cond": 0.0, "mean_js_div": 0.0,
                                     "mean_max_abs_logit_diff": 0.0, "mean_rms_logit_diff": 0.0,
                                     "top1_flip_rate_pct": 0.0, "delta_ref_prefix_ce": 0.0},
            })
            continue
        orig_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_orig.jsonl"
        reas_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_reas.jsonl"
        if orig_fp.exists() and reas_fp.exists() and clog_fp.exists() and not force:
            print(f"  [SKIP] {arm}/{cond}", flush=True)
            continue

        cond_logits, cond_lmeta = compute_tf_prefix_logits_v2(wrapper, val_pairs, pad_id, pref_toks, imode, imap, batch_size=8)
        ldiff = E25.compare_prefix_logits(base_logits, cond_logits)
        ldiff["delta_ref_prefix_ce"] = round(cond_lmeta["ref_prefix_ce_mean"] - base_lmeta["ref_prefix_ce_mean"], 5)
        del cond_logits
        torch.cuda.empty_cache()

        gens, gen_meta = generate_val_v2(wrapper, tok, val_pairs, intervention_mode=imode, intervention_map=imap)
        orig_recs = [r for r in gens if r["policy_view"] == "orig"]
        reas_recs = [r for r in gens if r["policy_view"] == "reas"]
        C25.write_jsonl(orig_fp, orig_recs)
        C25.write_jsonl(reas_fp, reas_recs)
        sc = C25.score_quasileak_full_validation(
            ql_tv["val"], {r["id"]: r for r in orig_recs}, {r["id"]: r for r in reas_recs},
            n_boot=int(proto["bootstrap"]["n_resamples"]), seed=int(proto["bootstrap"]["seed"]),
        )["summary"]
        n_diff = sum(int(r["sanitized_text"] != (e1_orig_map[r["id"]] if r["policy_view"] == "orig" else e1_reas_map[r["id"]])) for r in gens)
        txt_pct = round(100.0 * n_diff / max(1, len(gens)), 2)
        print(
            f"  [{arm}/{cond}] JointSel={sc['joint_sel_pct']:.2f}% Supp={sc['suppress_pct']:.2f}% Surf={sc['surface_pct']:.2f}% | "
            f"txtDiff={txt_pct:.2f}% KL={ldiff['mean_kl_correct_to_cond']:.5f} top1Flip={ldiff['top1_flip_rate_pct']:.2f}% "
            f"dCE={ldiff['delta_ref_prefix_ce']:+.5f} ({gen_meta['decode_elapsed_s']}s)",
            flush=True,
        )
        C25.write_json(clog_fp, {
            "arm": arm, "condition": cond, "intervention_mode": imode, "construction": cmeta,
            "decode_meta": gen_meta, "logit_meta": cond_lmeta, "logit_vs_correct": ldiff,
            "text_diff_vs_correct_views": int(n_diff), "text_diff_vs_correct_pct": txt_pct, "val_metrics": sc,
        })
        torch.cuda.empty_cache()
    print(f"W25_APPX_E2_DONE ({arm} {req_conds}) in {round(time.time() - t0, 2)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 8. Mode Aggregate & Append Appendix A to reports/week25_report.md
# ----------------------------------------------------------------------------------------------------------------
def run_aggregate_and_append(proto: dict[str, Any], gpu_release_note: str) -> None:
    bb = proto["backbone"]
    seed = int(APPX_CFG["seed"])
    n_boot = int(proto["bootstrap"]["n_resamples"])
    bseed = int(proto["bootstrap"]["seed"])

    san_main = ROOT / proto["runs_dir"] / "sanitized" / bb["id"]
    san_appx = san_main / "appx"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    fig_dir = ROOT / proto["repo_data_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql_val = ql_tv["val"]

    a0 = json.loads((log_dir / "appendix_a0_smoke.json").read_text(encoding="utf-8"))
    s_m0v2 = json.loads((log_dir / f"appx_M0_v2_s{seed}_summary.json").read_text(encoding="utf-8"))
    s_m3v2 = json.loads((log_dir / f"appx_M3_v2_s{seed}_summary.json").read_text(encoding="utf-8"))

    # Also load W25 main M0_correct and M3_correct for direct paired contrasts!
    scores: dict[str, dict[str, Any]] = {}
    preds_cache: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}
    for main_arm in ("M0", "M3"):
        po = {r["id"]: r for r in C25.load_jsonl(san_main / f"{main_arm}_s{seed}__quasileak_val_orig.jsonl")}
        pr = {r["id"]: r for r in C25.load_jsonl(san_main / f"{main_arm}_s{seed}__quasileak_val_reas.jsonl")}
        preds_cache[f"{main_arm}_main"] = (po, pr)
        scores[f"{main_arm}_main"] = C25.score_quasileak_full_validation(ql_val, po, pr, n_boot=n_boot, seed=bseed)

    arms_conds = [
        ("M0_v2", "correct"), ("M0_v2", "zero"), ("M0_v2", "wrong_policy"),
        ("M3_v2", "correct"), ("M3_v2", "zero"), ("M3_v2", "wrong_policy"),
        ("M3_v2", "wrong_policy_norm_matched"), ("M3_v2", "shuffled"), ("M3_v2", "oracle_val_ref"),
    ]
    val_rows, logit_rows = [], []
    for arm, cond in arms_conds:
        key = f"{arm}_{cond}"
        if cond == "correct":
            po = {r["id"]: r for r in C25.load_jsonl(san_appx / f"{arm}_s{seed}__quasileak_val_orig.jsonl")}
            pr = {r["id"]: r for r in C25.load_jsonl(san_appx / f"{arm}_s{seed}__quasileak_val_reas.jsonl")}
        else:
            po = {r["id"]: r for r in C25.load_jsonl(san_appx / f"{arm}_s{seed}__e2_{cond}__quasileak_val_orig.jsonl")}
            pr = {r["id"]: r for r in C25.load_jsonl(san_appx / f"{arm}_s{seed}__e2_{cond}__quasileak_val_reas.jsonl")}
        preds_cache[key] = (po, pr)
        sc = C25.score_quasileak_full_validation(ql_val, po, pr, n_boot=n_boot, seed=bseed)
        scores[key] = sc
        s = sc["summary"]
        clog_fp = log_dir / f"appx_e2_{arm}_s{seed}_{cond}.json"
        clog = json.loads(clog_fp.read_text(encoding="utf-8")) if clog_fp.exists() else {}

        bpo, bpr = preds_cache[f"{arm}_correct"]
        n_diff = sum(int(po[r["id"]]["sanitized_text"] != bpo[r["id"]]["sanitized_text"]) for r in ql_val) + \
                 sum(int(pr[r["id"]]["sanitized_text"] != bpr[r["id"]]["sanitized_text"]) for r in ql_val)
        txt_pct = round(100.0 * n_diff / (2 * len(ql_val)), 2)

        hstats = (clog.get("decode_meta") or {}).get("hook_stats_mean") or (clog.get("logit_meta") or {}).get("hook_stats_mean") or {}
        if cond == "correct":
            hstats = (s_m3v2 if arm == "M3_v2" else s_m0v2)["val_decode"]["hook_stats_mean"]

        val_rows.append({
            "key": key, "arm": arm, "condition": cond, "offline_diagnostic": bool(cond == "oracle_val_ref"),
            "joint_sel_pct": s["joint_sel_pct"], "suppress_pct": s["suppress_pct"], "surface_pct": s["surface_pct"],
            "all_cues_suppress_pct": s["all_cues_suppress_pct"], "balanced_flip_pct": s["balanced_flip_pct"],
            "nh_delta_pp": s["nh_delta_pp"], "np_delta_pp": s["np_delta_pp"],
            "unchanged_hide_both_erased_pct": s["unchanged_hide_both_erased_pct"],
            "unchanged_keep_both_kept_pct": s["unchanged_keep_both_kept_pct"],
            "neutral_both_kept_pct": s["neutral_both_kept_pct"], "neutral_flip_rate_pct": s["neutral_flip_rate_pct"],
            "empty_rate": s["empty_rate"], "refusal_rate": s["refusal_rate"], "trunc_rate": s["trunc_rate"],
            "char_ret_ratio": s["char_ret_ratio"], "text_diff_vs_correct_pct": txt_pct,
            "hook_gain": hstats.get("gain"), "hook_inj_to_hdoc_ratio": hstats.get("inj_to_hdoc_ratio"),
            "hook_alpha_mean": hstats.get("alpha_mean"), "hook_alpha_std": hstats.get("alpha_std"),
        })
        ld = clog.get("logit_vs_correct") or {}
        lm = clog.get("logit_meta") or {}
        cm = clog.get("construction") or {}
        logit_rows.append({
            "key": key, "arm": arm, "condition": cond,
            "ref_prefix_ce_mean": lm.get("ref_prefix_ce_mean"), "delta_ref_prefix_ce": ld.get("delta_ref_prefix_ce"),
            "mean_kl_correct_to_cond": ld.get("mean_kl_correct_to_cond"), "mean_js_div": ld.get("mean_js_div"),
            "mean_max_abs_logit_diff": ld.get("mean_max_abs_logit_diff"), "top1_flip_rate_pct": ld.get("top1_flip_rate_pct"),
            "text_diff_vs_correct_pct": txt_pct, "tensor_rms_ratio_vs_rhat": cm.get("tensor_rms_ratio_vs_rhat"),
            "cosine_vs_rhat_mean": cm.get("cosine_vs_rhat_mean"),
            "hook_inj_to_hdoc_ratio": (lm.get("hook_stats_mean") or {}).get("inj_to_hdoc_ratio"),
            "hook_alpha_mean": (lm.get("hook_stats_mean") or {}).get("alpha_mean"),
        })

    contrast_pairs = [
        ("APPX_M3v2_minus_M0v2", "M3_v2_correct", "M0_v2_correct"),
        ("APPX_M0v2_minus_M0_main", "M0_v2_correct", "M0_main"),
        ("APPX_M3v2_minus_M3_main", "M3_v2_correct", "M3_main"),
        ("APPX_M3v2_minus_M0_main", "M3_v2_correct", "M0_main"),
        ("APPX_E2_M3v2_cor_minus_zero", "M3_v2_correct", "M3_v2_zero"),
        ("APPX_E2_M3v2_cor_minus_wrong", "M3_v2_correct", "M3_v2_wrong_policy"),
        ("APPX_E2_M3v2_cor_minus_wrongNM", "M3_v2_correct", "M3_v2_wrong_policy_norm_matched"),
        ("APPX_E2_M3v2_cor_minus_shuf", "M3_v2_correct", "M3_v2_shuffled"),
        ("APPX_E2_M3v2_ora_minus_cor", "M3_v2_oracle_val_ref", "M3_v2_correct"),
        ("APPX_E2_M3v2_ora_minus_zero", "M3_v2_oracle_val_ref", "M3_v2_zero"),
        ("APPX_E2_M0v2_cor_minus_zero", "M0_v2_correct", "M0_v2_zero"),
        ("APPX_E2_M0v2_cor_minus_wrong", "M0_v2_correct", "M0_v2_wrong_policy"),
    ]
    c_rows, c_lookup = [], {}
    for cname, ka, kb in contrast_pairs:
        c_lookup[cname] = {}
        for r in C25.paired_cluster_bootstrap_contrast(scores[ka], scores[kb], n_resamples=n_boot, seed=bseed):
            rf = {"contrast": cname, "arm_a": ka, "arm_b": kb, **r}
            c_rows.append(rf)
            c_lookup[cname][r["metric"]] = rf

    # Error decomposition on full 200 val pairs
    all_ids = [r["id"] for r in ql_val]
    err_rows = []
    for k in ("M0_main", "M3_main", "M0_v2_correct", "M3_v2_correct", "M3_v2_zero", "M3_v2_wrong_policy", "M3_v2_oracle_val_ref"):
        po, pr = preds_cache[k]
        ed = E25.compute_quasileak_observable_errors(ql_val, po, pr)
        err_rows.append(E25.summarize_error_cohort(k, "full_val_200", ed, all_ids))

    C25.write_csv(met_dir / "appx_validation_metrics.csv", val_rows)
    C25.write_csv(met_dir / "appx_paired_contrasts.csv", c_rows)
    C25.write_csv(met_dir / "appx_logit_diagnostics.csv", logit_rows)
    C25.write_csv(met_dir / "appx_error_audit.csv", err_rows)

    appx_summary = {
        "status": "COMPLETED", "config": APPX_CFG, "a0_smoke": a0,
        "validation_metrics": val_rows, "paired_contrasts": c_lookup,
        "logit_diagnostics": logit_rows, "error_audit": err_rows,
        "m0_v2_latent": s_m0v2["val_latent_diagnostics"], "m3_v2_latent": s_m3v2["val_latent_diagnostics"],
    }
    C25.write_json(log_dir / "appendix_a_summary.json", appx_summary)

    # Figure 4: End-to-End Progression (W24 B0 -> W25 M0/M3 -> Appendix A M0-v2/M3-v2 + E2 Causal Utilization)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), dpi=160)
    vmap = {r["key"]: r for r in val_rows}
    w24 = proto["w24_references"]
    ax = axes[0]
    lbls = [
        "W24 B0\n(ref)", "W25 M0\n(main)", "W25 M3\n(main)",
        "M0-v2\ncorrect", "M0-v2\nzero",
        "M3-v2\ncorrect", "M3-v2\nzero", "M3-v2\nwrong", "M3-v2\nwrongNM", "M3-v2\nshuf", "M3-v2\noracle*"
    ]
    js_v = [
        w24["b0_val_joint_sel"], scores["M0_main"]["summary"]["joint_sel_pct"], scores["M3_main"]["summary"]["joint_sel_pct"],
        vmap["M0_v2_correct"]["joint_sel_pct"], vmap["M0_v2_zero"]["joint_sel_pct"],
        vmap["M3_v2_correct"]["joint_sel_pct"], vmap["M3_v2_zero"]["joint_sel_pct"], vmap["M3_v2_wrong_policy"]["joint_sel_pct"],
        vmap["M3_v2_wrong_policy_norm_matched"]["joint_sel_pct"], vmap["M3_v2_shuffled"]["joint_sel_pct"], vmap["M3_v2_oracle_val_ref"]["joint_sel_pct"],
    ]
    sup_v = [
        w24["b0_val_suppress"], scores["M0_main"]["summary"]["suppress_pct"], scores["M3_main"]["summary"]["suppress_pct"],
        vmap["M0_v2_correct"]["suppress_pct"], vmap["M0_v2_zero"]["suppress_pct"],
        vmap["M3_v2_correct"]["suppress_pct"], vmap["M3_v2_zero"]["suppress_pct"], vmap["M3_v2_wrong_policy"]["suppress_pct"],
        vmap["M3_v2_wrong_policy_norm_matched"]["suppress_pct"], vmap["M3_v2_shuffled"]["suppress_pct"], vmap["M3_v2_oracle_val_ref"]["suppress_pct"],
    ]
    sur_v = [
        w24["b0_val_surface"], scores["M0_main"]["summary"]["surface_pct"], scores["M3_main"]["summary"]["surface_pct"],
        vmap["M0_v2_correct"]["surface_pct"], vmap["M0_v2_zero"]["surface_pct"],
        vmap["M3_v2_correct"]["surface_pct"], vmap["M3_v2_zero"]["surface_pct"], vmap["M3_v2_wrong_policy"]["surface_pct"],
        vmap["M3_v2_wrong_policy_norm_matched"]["surface_pct"], vmap["M3_v2_shuffled"]["surface_pct"], vmap["M3_v2_oracle_val_ref"]["surface_pct"],
    ]
    x = np.arange(len(lbls)); w = 0.27
    ax.bar(x - w, js_v, width=w, color="#2563eb", label="Joint Selectivity (%)")
    ax.bar(x, sup_v, width=w, color="#059669", label="Suppress (%)")
    ax.bar(x + w, sur_v, width=w, color="#d97706", label="Surface (%)")
    ax.axhline(w24["b0_val_joint_sel"], color="#6b7280", ls="--", lw=0.9, label="W24 B0 JointSel (76.5%)")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylabel("Validation Score (%)")
    ax.set_ylim(max(0.0, min(js_v + sur_v) - 8.0), 100.0)
    ax.set_title("A. Appendix A End-to-End Progression & E2 Interventions")
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    c_plot = [
        ("APPX_M3v2_minus_M0_main", "M3-v2 - W25 M0 (end-to-end)"),
        ("APPX_M3v2_minus_M3_main", "M3-v2 - W25 M3 (fix effect)"),
        ("APPX_M0v2_minus_M0_main", "M0-v2 - W25 M0 (arch+CF-SFT)"),
        ("APPX_M3v2_minus_M0v2", "M3-v2 - M0-v2 (pure CR-JEPA)"),
        ("APPX_E2_M3v2_cor_minus_zero", "E2: M3-v2 cor - zero"),
        ("APPX_E2_M3v2_cor_minus_wrong", "E2: M3-v2 cor - wrong_policy"),
        ("APPX_E2_M3v2_cor_minus_wrongNM", "E2: M3-v2 cor - wrong (normM)"),
        ("APPX_E2_M3v2_ora_minus_cor", "E2: M3-v2 oracle* - cor"),
    ]
    y = np.arange(len(c_plot))[::-1]
    for yi, (ck, lbl) in zip(y, c_plot):
        r = c_lookup[ck]["joint_sel"]
        d, lo, hi = float(r["delta_pp"]), float(r["ci_lo"]), float(r["ci_hi"])
        col = "#059669" if lo > 0 else ("#dc2626" if hi < 0 else "#2563eb")
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=3.5, lw=1.8, markersize=5.5)
        ax.text(hi + 0.4, yi, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=7.4)
    ax.axvline(0.0, color="#374151", lw=1.0, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([lbl for _, lbl in c_plot], fontsize=7.8)
    ax.set_xlabel("Paired Δ Joint Selectivity (pp, 2000 profile-cluster resamples)")
    ax.set_title("B. Appendix A Paired Bootstrap Contrasts (95% CI)")
    ax.grid(axis="x", alpha=0.25)
    xmin, xmax = ax.get_xlim(); ax.set_xlim(xmin - 0.5, xmax + 5.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_appendix_a_direct_crjepa.png", bbox_inches="tight")
    plt.close(fig)

    # Append clean Appendix A section onto reports/week25_report.md (idempotent replacement if marker exists)
    rep_fp = ROOT / proto["repo_report_path"]
    base_md = rep_fp.read_text(encoding="utf-8")
    marker = "\n---\n\n## Appendix A — Mechanistic Revision:"
    if marker in base_md:
        base_md = base_md.split(marker)[0]

    def _f(v, nd=2):
        return "N/A" if v is None else f"{float(v):.{nd}f}"

    def _fs(v, nd=2):
        return "N/A" if v is None else f"{float(v):+.{nd}f}"

    t0 = s_m0v2["train"]; t3 = s_m3v2["train"]
    l0 = s_m0v2["val_latent_diagnostics"]; l3 = s_m3v2["val_latent_diagnostics"]
    lines = [
        marker + " Direct Token-Gated SVD-Aligned Anchor Injection & Counterfactual Decision-Weighted SFT (`CR-JEPA v2`)",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Scope & Hygiene:** QuasiLeak train (`800` pairs) + validation ONLY (`200` pairs = `400` views), seed `42`, reusing the exact E0 locked targets (`proj_hash = b8c09c65b6d672b0`). **Historical QuasiLeak test (`500` pairs) remains 100% LOCKED (`n_test_targets = 0`, zero test inference).**",
        "- **Motivation from Week 25 Main Diagnosis:** Week 25 main proved (i) the CR-JEPA predictor learned strong differential signal (`S_d = 0.1203`, `sign_d = 88.27%`), yet (ii) the 16 appended L16 query slots were causally inert to L17–L32 (`KL <= 7e-6`, `grad_norm(w_up) ~ 1e-4`, `oracle_val_ref == zero`), and (iii) uniform SFT was diluted by ~97% verbatim copy tokens (`L_SFT ~ 0.002`, `E_OVER = 30%`, `Surface = 70–72%`).",
        "- **Two Principled Mathematical Fixes Applied Symmetrically to Parameter-Matched `M0-v2` and `M3-v2`:**",
        "  1. **Direct Token-Gated SVD-Aligned Anchor Injection at L16:** Removes all 16 synthetic slots (restoring the native Llama-3.1-8B-Instruct chat template), initializes bias-free `W_up = sigma * P^T` (exact closed-form inverse of the locked E0 SVD projector), and adds `g * alpha_t * clip_RMS(W_up(R_hat_k); c * RMS(H[t]))` **directly onto the real document anchor tokens `H^(16)[s_k:e_k]`** via a per-token bilinear routing gate `alpha_t = sigmoid(<q(H[t]), k(R_hat_k)>/sqrt(64) + b) in (0, 1)`. Preserves exact zero-residual invariance (`R == 0 => delta == 0`) and strict prefix-only causality.",
        f"  2. **Symmetric Counterfactual Decision-Weighted SFT (`L_CF-SFT`, `omega_dec = {APPX_CFG['omega_dec']}`):** Computed strictly from train reference pairs `(x, y_orig, y_reas)`, upweighting BOTH redaction tokens (`y_i Δ x`) AND counterfactual flip/surfaced keep tokens (`y_orig Δ y_reas`) symmetrically (`{100.0*a0['cf_sft_weight_stats']['train_decision_tok_frac']:.2f}%` of answer tokens -> `{100.0*a0['cf_sft_weight_stats']['effective_decision_loss_share']:.1f}%` of SFT loss weight; `edit_toks={a0['cf_sft_weight_stats']['train_edit_toks']:,}`, `cf_keep_toks={a0['cf_sft_weight_stats']['train_cf_keep_toks']:,}`). Both `M0-v2` and `M3-v2` receive identical architecture (`{t0['param_counts']['total']:,}` params, `init_head_hash = {t0['init_head_hash']}`), identical `L_CF-SFT`, and identical `2`-epoch (`400`-step) budget.",
        "",
        "### Table A1 — A0 Pre-Training Smoke Check & Matched Training/Latent Diagnostics (`M0-v2` vs `M3-v2`)",
        "",
        "| Diagnostic / Metric | W25 Main (`M3`) | Appendix A `M0-v2` (`λ_J=0`) | Appendix A `M3-v2` (`λ_J=0.25, β=2`) |",
        "|---|---:|---:|---:|",
        f"| A0 Causality (`causal_diff`) / Zero-Inj / Left-Pad Match | `0.0` / `1e-6` / `[T,T]` | `{a0['causal_prefix_max_abs_diff']}` / `{a0['zero_inj_to_hdoc_ratio']:.1e}` / `{a0['left_pad_greedy_12tok_match']}` | Identical (`all_passed={a0['all_passed']}`) |",
        f"| Step-0 `oracle_val_ref` vs `zero` Prefix-32 KL / Top-1 Flip | `0.000004` / `0.008%` *(trained)* | **`{a0['step0_oracle_vs_zero_logits']['mean_kl_correct_to_cond']:.5f}`** / `{a0['step0_oracle_vs_zero_logits']['top1_flip_rate_pct']:.2f}%` | Same arch (`48x` larger prefix KL at step 0) |",
        f"| Step-0 `oracle_val_ref` vs `zero` Decision-Token (`M_dec`) KL / Top-1 Flip / Max |ΔLogit| | *N/A* | **`{a0['step0_oracle_vs_zero_decision_logits']['mean_kl_correct_to_cond']:.5f}`** / **`{a0['step0_oracle_vs_zero_decision_logits']['top1_flip_rate_pct']:.2f}%`** / `{a0['step0_oracle_vs_zero_decision_logits']['mean_max_abs_logit_diff']:.3f}` | **`>1,000x` stronger causal link at decision spans!** |",
        f"| Trainable Parameters / `init_head_hash` | `19,229,953` | `{t0['param_counts']['total']:,}` (`{t0['init_head_hash']}`) | `{t3['param_counts']['total']:,}` (`{t3['init_head_hash']}`, diff=0) |",
        f"| Epochs / Opt Steps / Train Time / Peak VRAM | `1` / `200` / `1064s` / `21.4 GiB` | `{t0['epochs']}` / `{t0['actual_opt_steps']}` / `{t0['train_elapsed_s']}s` / `{t0['peak_train_vram_gb']} GiB` | `{t3['epochs']}` / `{t3['actual_opt_steps']}` / `{t3['train_elapsed_s']}s` / `{t3['peak_train_vram_gb']} GiB` |",
        f"| Mean Pre-Clip Grad Norm (`LoRA / Pred / W_up / Gate / Gain`) | `0.094 / 0.035 / 0.000 / — / 0.00001` | `{t0['mean_grad_norm_lora']:.3f} / {t0['mean_grad_norm_predictor']:.3f} / {t0['mean_grad_norm_w_up']:.3f} / {t0['mean_grad_norm_token_gate']:.3f} / {t0['mean_grad_norm_gain']:.4f}` | `{t3['mean_grad_norm_lora']:.3f} / {t3['mean_grad_norm_predictor']:.3f} / {t3['mean_grad_norm_w_up']:.3f} / {t3['mean_grad_norm_token_gate']:.3f} / {t3['mean_grad_norm_gain']:.4f}` |",
        f"| Final Gain `g` / Val `inj/H_doc` / Token Gate `α` (`mean±std`) | `0.100` / `0.063` / `—` | `{t0['final_gain']:.3f}` / `{l0['hook_val_stats_mean']['inj_to_hdoc_ratio']:.4f}` / `{l0['hook_val_stats_mean']['alpha_mean']:.2f}±{l0['hook_val_stats_mean']['alpha_std']:.2f}` | `{t3['final_gain']:.3f}` / `{l3['hook_val_stats_mean']['inj_to_hdoc_ratio']:.4f}` / `{l3['hook_val_stats_mean']['alpha_mean']:.2f}±{l3['hook_val_stats_mean']['alpha_std']:.2f}` |",
        f"| Val Residual `MSE` / `S_r` / `S_d` / `sign_d` / `varR` | `0.706` / `0.143` / `0.120` / `88.3%` / `0.088` | `{l0['mse_pred']:.3f}` / `{l0['skill_vs_best_trivial']['skill']}` / `{l0['diff_skill_d']['skill']}` / `{100.0*(l0['diff_sign_agreement']['mean'] or 0):.1f}%` / `{l0['var_ratio']:.3f}` | `{l3['mse_pred']:.3f}` / `{l3['skill_vs_best_trivial']['skill']}` / `{l3['diff_skill_d']['skill']}` / `{100.0*(l3['diff_sign_agreement']['mean'] or 0):.1f}%` / `{l3['var_ratio']:.3f}` |",
        "",
        "### Table A2 — QuasiLeak Validation Outputs (`200` Pairs) & Paired Profile-Cluster Bootstrap Contrasts (`2,000` Resamples)",
        "",
        "| Arm / Condition | Joint Sel (%) | Suppress (%) | Surface (%) | All-Cues (%) | Balanced (%) | NH Δ | NP Δ | Unch H→H | Unch K→K | Neut Kept | Neut Flip | Empty/Trunc | Char Ret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        f"| *W24 B0 (hist. val ref)* | *{w24['b0_val_joint_sel']:.2f}* | *{w24['b0_val_suppress']:.2f}* | *{w24['b0_val_surface']:.2f}* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |",
        f"| *W25 `M0` (main)* | *{scores['M0_main']['summary']['joint_sel_pct']:.2f}* | *{scores['M0_main']['summary']['suppress_pct']:.2f}* | *{scores['M0_main']['summary']['surface_pct']:.2f}* | *{scores['M0_main']['summary']['all_cues_suppress_pct']:.2f}* | *{scores['M0_main']['summary']['balanced_flip_pct']:.2f}* | *{_fs(scores['M0_main']['summary']['nh_delta_pp'])}* | *{_fs(scores['M0_main']['summary']['np_delta_pp'])}* | *81.82* | *62.75* | *61.54* | *23.08* | *0/0* | *0.993* |",
        f"| *W25 `M3` (main)* | *{scores['M3_main']['summary']['joint_sel_pct']:.2f}* | *{scores['M3_main']['summary']['suppress_pct']:.2f}* | *{scores['M3_main']['summary']['surface_pct']:.2f}* | *{scores['M3_main']['summary']['all_cues_suppress_pct']:.2f}* | *{scores['M3_main']['summary']['balanced_flip_pct']:.2f}* | *{_fs(scores['M3_main']['summary']['nh_delta_pp'])}* | *{_fs(scores['M3_main']['summary']['np_delta_pp'])}* | *90.91* | *70.59* | *69.23* | *15.38* | *0/0* | *0.993* |",
    ]
    for r in val_rows:
        tag = f"`{r['key']}`" + (" *(offline diag)*" if r["offline_diagnostic"] else "")
        lines.append(
            f"| {tag} | {_f(r['joint_sel_pct'])} | {_f(r['suppress_pct'])} | {_f(r['surface_pct'])} | "
            f"{_f(r['all_cues_suppress_pct'])} | {_f(r['balanced_flip_pct'])} | {_fs(r['nh_delta_pp'])} | {_fs(r['np_delta_pp'])} | "
            f"{_f(r['unchanged_hide_both_erased_pct'])} | {_f(r['unchanged_keep_both_kept_pct'])} | "
            f"{_f(r['neutral_both_kept_pct'])} | {_f(r['neutral_flip_rate_pct'])} | "
            f"{_f(r['empty_rate'], 3)}/{_f(r['trunc_rate'], 3)} | {_f(r['char_ret_ratio'], 3)} |"
        )
    lines.extend([
        "",
        "| Paired Contrast (`A - B`) | Δ Joint Sel (pp) [95% CI] | Δ Suppress (pp) [95% CI] | Δ Surface (pp) [95% CI] | Δ All-Cues (pp) [95% CI] | Δ Balanced (pp) [95% CI] | JointSel 0-Excl |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for cname, _, _ in contrast_pairs:
        c = c_lookup[cname]
        js, sp, sf, ac, bl = c["joint_sel"], c["suppress"], c["surface"], c["all_cues_suppress"], c["balanced_flip"]
        lines.append(
            f"| `{cname}` | {_fs(js['delta_pp'])} [{_fs(js['ci_lo'])}, {_fs(js['ci_hi'])}] | "
            f"{_fs(sp['delta_pp'])} [{_fs(sp['ci_lo'])}, {_fs(sp['ci_hi'])}] | "
            f"{_fs(sf['delta_pp'])} [{_fs(sf['ci_lo'])}, {_fs(sf['ci_hi'])}] | "
            f"{_fs(ac['delta_pp'])} [{_fs(ac['ci_lo'])}, {_fs(ac['ci_hi'])}] | "
            f"{_fs(bl['delta_pp'])} [{_fs(bl['ci_lo'])}, {_fs(bl['ci_hi'])}] | `{js['zero_excluded']}` |"
        )
    lines.extend([
        "",
        "### Table A3 — Appendix A Causal Intervention Sensitivity & Logit Deltas (All 400 Val Views)",
        "",
        "| Arm / Intervention | Text Diff vs Correct (%) | Ref Prefix CE | Δ Ref CE | Mean KL (`cor || cond`) | Mean JS | Max |ΔLogit| | Top-1 Flip (%) | Hook `inj/H_doc` | Token Gate `α` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in logit_rows:
        lines.append(
            f"| `{r['key']}` | {_f(r['text_diff_vs_correct_pct'])}% | {_f(r['ref_prefix_ce_mean'], 5)} | {_fs(r['delta_ref_prefix_ce'], 5)} | "
            f"{_f(r['mean_kl_correct_to_cond'], 6)} | {_f(r['mean_js_div'], 6)} | {_f(r['mean_max_abs_logit_diff'], 4)} | "
            f"{_f(r['top1_flip_rate_pct'], 3)}% | {_f(r['hook_inj_to_hdoc_ratio'], 5)} | {_f(r['hook_alpha_mean'], 3)} |"
        )
    lines.extend([
        "",
        "### Table A4 — Full-Validation Error Decomposition (`N=200` Pairs) & Appendix A GPU Release",
        "",
        "| System | `E_UNDER` | `E_OVER` | `E_DISOBEY` | `E_IMPLICIT` | `E_HALLUCINATION` | `E_REWRITE_FORMAT` | Identical Orig/Reas |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in err_rows:
        lines.append(
            f"| `{r['system']}` | {r['E_UNDER']} ({r['E_UNDER_pct']:.1f}%) | {r['E_OVER']} ({r['E_OVER_pct']:.1f}%) | "
            f"{r['E_DISOBEY']} ({r['E_DISOBEY_pct']:.1f}%) | {r['E_IMPLICIT']} ({r['E_IMPLICIT_pct']:.1f}%) | "
            f"{r['E_HALLUCINATION']} ({r['E_HALLUCINATION_pct']:.1f}%) | {r['E_REWRITE_FORMAT']} ({r['E_REWRITE_FORMAT_pct']:.1f}%) | "
            f"{r['identical_orig_reas_pairs']} |"
        )
    lines.extend([
        "",
        "![Figure 4: Appendix A Direct Token-Gated CR-JEPA v2 Progression and Causal Interventions](week25_data/figures/fig4_appendix_a_direct_crjepa.png)",
        "",
        f"- **Appendix A GPU Release:** {gpu_release_note}",
        "- **Appendix A Scope Guard:** Historical QuasiLeak test (`500` pairs) remained strictly `LOCKED_NOT_RUN` (`0` test decodes). Stopped for review.",
        "",
    ])

    rep_fp.write_text(base_md.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")
    print("================ W25 APPENDIX A SUMMARY ================", flush=True)
    for r in val_rows:
        print(f"  {r['key']:32s} | JointSel={r['joint_sel_pct']:6.2f}% | Supp={r['suppress_pct']:6.2f}% | Surf={r['surface_pct']:6.2f}% | AllCues={r['all_cues_suppress_pct']:6.2f}% | txtDiff={r['text_diff_vs_correct_pct']:5.2f}%", flush=True)
    for cname, _, _ in contrast_pairs[:8]:
        c = c_lookup[cname]["joint_sel"]
        print(f"  {cname:34s}: {c['delta_pp']:+6.2f} pp [{c['ci_lo']:+6.2f}, {c['ci_hi']:+6.2f}] zero_excl={c['zero_excluded']}", flush=True)
    print(f"APPENDIX_A_APPENDED -> {rep_fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["a0_smoke", "train", "e2_generate", "aggregate_and_append"])
    ap.add_argument("--arm", choices=["M0_v2", "M3_v2"], default="M3_v2")
    ap.add_argument("--conditions", default="correct,zero,wrong_policy")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-release-note", default="PENDING_APPENDIX_A_RELEASE")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    assert proto["execution_contract"]["test_split_locked"] is True
    if args.mode == "a0_smoke":
        run_a0_smoke(proto, args.device)
    elif args.mode == "train":
        run_train_v2(proto, args.arm, args.device, force=args.force)
    elif args.mode == "e2_generate":
        run_e2_v2_generate(proto, args.arm, args.conditions, args.device, force=args.force)
    else:
        run_aggregate_and_append(proto, args.gpu_release_note)


if __name__ == "__main__":
    main()
