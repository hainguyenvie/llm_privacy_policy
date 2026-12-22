"""Week 29 — Phase 0 Audit/Smoke & Phase 1 Independent 2x2x2 Factorial Trainer + vLLM Decoder.

Fixes the historical W28 CFPO bug (hard-coded `use_bal=True` inside CFPO positive-view SFT loss)
by exposing 3 strictly independent boolean switches:
  - `use_bal`  : Uniform SFT (`False`) vs Group-Balanced Confidence-Aware SFT (`True`)
  - `use_cfpo` : Off (`False`) vs Decision-Token Counterfactual Preference Loss (`True`, on `delta_mask`)
  - `use_jepa` : Off (`False`) vs Read-Only Prefix-Only L_mid Aux CR-JEPA (`True`, 0 inference overhead)

Complete 8-cell 2x2x2 factorial (`B2, U-C, U-J, U-CJ, A1, A2, A1-J, A2-J`) on QuasiLeak
(`800 train / 200 val [PRIMARY] / 500 test [REUSED DIAGNOSTIC]`, Seed `42`).

Also reconciles the Phase 0 provenance finding on `llama8b`: historical W28 `A1-J` used 7 LoRA modules
(Attn+MLP) while `B2, A1, A2, A2-J` used 4 Attn LoRA modules (`q/k/v/o_proj`). Week 29 pins `llama8b` to
its matched 4-module config and trains `U-C, U-J, U-CJ` PLUS a matched 4-module `A1-J` control rerun.

Modes:
  - `audit_manifest` : verify dataset/target/checkpoint hashes & provenance -> `runs/week29/manifests/phase0_provenance.json`
  - `smoke`          : run 1 small batch per arm (`U-C, U-J, U-CJ`) checking finite losses, grads, tap-layer grad support & greedy gen
  - `train`          : train specified arms, log compute/tokens/CFPO active-vs-skipped counts, save LoRA + train-only `jepa_head.pt` + in-training grad snapshots for `U-CJ`
  - `decode`         : stage verified matched controls and run native vLLM greedy decode on Val 200 + Reused Test 500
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
import yaml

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
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402

W29_PROTO_PATH = ROOT / "configs/w29_protocol.yaml"


def load_w29_protocol(path: Path | str = W29_PROTO_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def sha256_file_prefix(path: Path, n_chars: int = 24) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:n_chars]


# ----------------------------------------------------------------------------------------------------------------
# 1. Pure, Unit-Testable Objective Functions (Strict Independent Flags: use_bal, use_cfpo, use_jepa)
# ----------------------------------------------------------------------------------------------------------------
def compute_sft_view_loss(ce: torch.Tensor, view: dict[str, Any], use_bal: bool) -> torch.Tensor:
    """Compute exact per-view SFT loss.
    - `use_bal=False`: exact unweighted mean CE over valid supervised tokens (`ce.mean()`).
    - `use_bal=True` : exact Week 26 group-balanced confidence-aware SFT (`L_Bal-SFT`).
    """
    return W26._compute_sft_view_loss(ce, view, use_bal=bool(use_bal))


def compute_cfpo_loss(
    ce_pos: torch.Tensor,
    ce_neg: torch.Tensor,
    delta_mask: list[bool] | torch.Tensor,
    gamma: float = 1.0,
    margin: float = 0.5,
) -> tuple[torch.Tensor, float | None, bool]:
    """Compute zero-reference, length-matched decision-token CFPO loss on `delta_mask`.
    Scores the SAME positive answer tokens `y_pos` under `p_pos` vs `p_neg`:
      margin = mean_{t in Delta}(ce_neg[t] - ce_pos[t]) = mean_{t in Delta}(log P(y_pos,t | p_pos) - log P(y_pos,t | p_neg))
      L_CFPO = -log sigmoid(gamma * margin - margin_offset)
    When `delta_mask` is empty, skips safely (`loss = 0.0`, `is_active = False`).
    """
    if isinstance(delta_mask, torch.Tensor):
        dm = delta_mask.to(device=ce_pos.device, dtype=torch.bool)
    else:
        dm = torch.tensor(delta_mask, dtype=torch.bool, device=ce_pos.device)
    if not bool(dm.any().item()):
        return ce_pos.sum() * 0.0, None, False
    m_val = (ce_neg[dm] - ce_pos[dm]).mean()
    loss_cfpo = -F.logsigmoid(float(gamma) * m_val - float(margin))
    return loss_cfpo, float(m_val.item()), True


def compute_jepa_loss(
    r1_hat: torch.Tensor,
    r2_hat: torch.Tensor,
    r1_star: torch.Tensor,
    r2_star: torch.Tensor,
    common_valid: torch.Tensor,
    beta: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Exact paired counterfactual residual JEPA loss `L_J = (2 / (1 + beta)) * (L_m + beta * L_d)`."""
    return C25.loss_counterfactual_residual(r1_hat, r2_hat, r1_star, r2_star, common_valid, beta=float(beta))


# ----------------------------------------------------------------------------------------------------------------
# 2. Prefix-Only Read-Only Aux CR-JEPA Wrapper (Verified 0 Answer Leakage, 0 Inference Overhead)
# ----------------------------------------------------------------------------------------------------------------
class W29AuxCRJEPAWrapper(nn.Module):
    """Architecture-agnostic read-only hook at `primary_layer` (1-indexed).
    - Reads strictly `h[b, ps:pe]` where `[ps, pe)` is the prompt/source prefix ONLY (never touches answer tokens).
    - When `_capture_active` is `False`, returns layer output completely untouched (`_last_r_hat` remains `None`).
    - Never injects predictor outputs back into the residual stream (0 inference overhead).
    """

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
            d_in=hidden_dim,
            width=predictor_width,
            latent_dim=latent_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
            ffn_dim=predictor_ffn_dim,
            dropout=predictor_dropout,
        )
        self._capture_active: bool = False
        self._prefix_bounds: list[tuple[int, int]] = []
        self._doc_bins_batch: list[list[tuple[int, int]]] = []
        self._slot_valid_batch: list[list[bool]] = []
        self._last_r_hat: torch.Tensor | None = None

        tgt_layer = W28.get_transformer_layers(self.llm)[self.primary_layer - 1]
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._read_only_hook)

    def remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def _read_only_hook(self, _mod, _inp, out):
        if not self._capture_active:
            return out
        h = W28._unwrap_text_hidden(out)  # [B, T, D]
        B, T, D = h.shape
        K = self.k_slots
        bounds = self._prefix_bounds
        assert len(bounds) == B, f"Prefix bounds mismatch: {len(bounds)} vs {B}"
        max_p = max(max(1, pe - ps) for ps, pe in bounds)
        h_pref = h.new_zeros((B, max_p, D))
        pref_pad = torch.ones((B, max_p), dtype=torch.bool, device=h.device)
        a_live = h.new_zeros((B, K, D), dtype=torch.float32)
        slot_valid = torch.zeros((B, K), dtype=torch.bool, device=h.device)

        for b, (ps, pe) in enumerate(bounds):
            assert 0 <= ps <= pe <= T, f"Prefix bound [{ps}, {pe}) out of range T={T}"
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

    def save_jepa_head(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "primary_layer": self.primary_layer,
                "hidden_dim": self.hidden_dim,
                "k_slots": self.k_slots,
                "latent_dim": self.latent_dim,
                "anchor_query_bias": self.anchor_query_bias.detach().cpu(),
                "predictor_state_dict": {k: v.detach().cpu() for k, v in self.predictor.state_dict().items()},
            },
            path,
        )

    def load_jepa_head(self, path: Path, device: str) -> None:
        sd = torch.load(path, map_location=device, weights_only=False)
        with torch.no_grad():
            self.anchor_query_bias.copy_(sd["anchor_query_bias"].to(device=device, dtype=torch.float32))
        self.predictor.load_state_dict(sd["predictor_state_dict"])


def forward_factorial_pair(
    llm: nn.Module,
    wrapper: W29AuxCRJEPAWrapper | None,
    v0: dict[str, Any],
    v1: dict[str, Any],
    pad_id: int,
    device: str,
    use_bal: bool,
    use_cfpo: bool,
    use_jepa: bool,
    hp: dict[str, Any],
    t0_star: torch.Tensor | None = None,
    t1_star: torch.Tensor | None = None,
    bv_pair: torch.Tensor | None = None,
    eff_views: float = 8.0,
    do_backward: bool = True,
) -> dict[str, Any]:
    """Execute one complete counterfactual pair `(v0, v1)` under ANY of the 8 `(use_bal, use_cfpo, use_jepa)` settings.
    - Fixes the W28 bug: passes `use_bal=use_bal` (NOT hard-coded `True`) even when `use_cfpo=True`!
    - Always scores the SAME target `vp['answer_ids']` under `vp['prefix_ids']` and `vn['prefix_ids']` for CFPO.
    - Returns exact loss components, compute counts (`fwd_bwd_passes`, `seq_tokens`, `sup_tokens`), and CFPO active/skip counts.
    """
    lam_cfpo = float(hp["lambda_cfpo"])
    gamma = float(hp["cfpo_gamma"])
    margin = float(hp["cfpo_margin"])
    lam_jepa = float(hp["lambda_jepa"])
    beta_jepa = float(hp["jepa_beta"])

    sft_vals: list[float] = []
    cfpo_vals: list[float] = []
    marg_vals: list[float] = []
    jepa_vals: list[float] = []
    cfpo_active = 0
    cfpo_skipped = 0
    fwd_bwd_passes = 0
    seq_tokens = 0
    sup_tokens = 0
    loss_tensors: list[torch.Tensor] = []

    if use_cfpo:
        for vp, vn, tp, tn in ((v0, v1, t0_star, t1_star), (v1, v0, t1_star, t0_star)):
            ans_ids = vp["answer_ids"]
            sp = vp["prefix_ids"] + ans_ids
            sn = vn["prefix_ids"] + ans_ids
            ml = max(len(sp), len(sn))
            ii = torch.full((2, ml), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((2, ml), dtype=torch.long, device=device)
            ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device)
            am[0, : len(sp)] = 1
            ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device)
            am[1, : len(sn)] = 1

            seq_tokens += len(sp) + len(sn)
            sup_tokens += len(ans_ids)
            fwd_bwd_passes += 1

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
            st_p = len(vp["prefix_ids"])
            st_n = len(vn["prefix_ids"])
            ce_p = F.cross_entropy(logits[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
            ce_n = F.cross_entropy(logits[1, st_n - 1 : st_n - 1 + len(ans_ids), :].float(), a_t, reduction="none")

            # CRITICAL FIX vs W28: independent `use_bal` boolean!
            l_sft = compute_sft_view_loss(ce_p, vp, use_bal=use_bal)
            l_cfpo, mv, is_act = compute_cfpo_loss(ce_p, ce_n, vp["delta_mask"], gamma=gamma, margin=margin)
            if is_act:
                cfpo_active += 1
                cfpo_vals.append(float(l_cfpo.item()))
                assert mv is not None
                marg_vals.append(mv)
            else:
                cfpo_skipped += 1

            tot = l_sft + lam_cfpo * l_cfpo
            if use_jepa and wrapper is not None:
                assert tp is not None and tn is not None and bv_pair is not None
                rh = wrapper._last_r_hat
                assert rh is not None
                l_pc = compute_jepa_loss(
                    rh[0:1], rh[1:2],
                    tp.unsqueeze(0).to(device=device, dtype=torch.float32),
                    tn.unsqueeze(0).to(device=device, dtype=torch.float32),
                    bv_pair.unsqueeze(0).to(device=device, dtype=torch.bool),
                    beta=beta_jepa,
                )["loss"]
                tot = tot + lam_jepa * l_pc
                jepa_vals.append(float(l_pc.item()))

            scaled = tot * (1.0 / float(eff_views))
            if do_backward:
                scaled.backward()
            else:
                loss_tensors.append(scaled)
            sft_vals.append(float(l_sft.item()))
    else:
        seqs = [v0["prefix_ids"] + v0["answer_ids"], v1["prefix_ids"] + v1["answer_ids"]]
        ml = max(len(s) for s in seqs)
        ii = torch.full((2, ml), int(pad_id), dtype=torch.long, device=device)
        am = torch.zeros((2, ml), dtype=torch.long, device=device)
        for bi, seq in enumerate(seqs):
            ii[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am[bi, : len(seq)] = 1

        seq_tokens += len(seqs[0]) + len(seqs[1])
        sup_tokens += len(v0["answer_ids"]) + len(v1["answer_ids"])
        fwd_bwd_passes += 1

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
            st = len(v["prefix_ids"])
            ce = F.cross_entropy(logits[bi, st - 1 : st - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
            ls.append(compute_sft_view_loss(ce, v, use_bal=use_bal))
        l_sft = torch.stack(ls).mean()
        tot = l_sft
        if use_jepa and wrapper is not None:
            assert t0_star is not None and t1_star is not None and bv_pair is not None
            rh = wrapper._last_r_hat
            assert rh is not None
            l_pc = compute_jepa_loss(
                rh[0:1], rh[1:2],
                t0_star.unsqueeze(0).to(device=device, dtype=torch.float32),
                t1_star.unsqueeze(0).to(device=device, dtype=torch.float32),
                bv_pair.unsqueeze(0).to(device=device, dtype=torch.bool),
                beta=beta_jepa,
            )["loss"]
            tot = tot + lam_jepa * l_pc
            jepa_vals.append(float(l_pc.item()))

        scaled = tot * (2.0 / float(eff_views))
        if do_backward:
            scaled.backward()
        else:
            loss_tensors.append(scaled)
        sft_vals.append(float(l_sft.item()))

    return {
        "sft_vals": sft_vals,
        "cfpo_vals": cfpo_vals,
        "marg_vals": marg_vals,
        "jepa_vals": jepa_vals,
        "cfpo_active": cfpo_active,
        "cfpo_skipped": cfpo_skipped,
        "fwd_bwd_passes": fwd_bwd_passes,
        "seq_tokens": seq_tokens,
        "sup_tokens": sup_tokens,
        "loss_tensors": loss_tensors,
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. Shared Lower-Layer Gradient Alignment Measurement (No Optimizer Update!)
# ----------------------------------------------------------------------------------------------------------------
def _param_layer_index(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return (int(m.group(1)) + 1) if m else None


def measure_shared_lower_grad_alignment(
    wrapper: W29AuxCRJEPAWrapper,
    diag_units: list[dict[str, Any]],
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    pad_id: int,
    device: str,
    use_bal: bool,
    hp: dict[str, Any],
    primary_layer: int,
    step_label: str,
) -> dict[str, Any]:
    """Measure per-loss gradients (`g_SFT`, `g_CFPO`, `g_JEPA`) over the EXACT shared trainable lower-layer LoRA
    parameters (`layer <= primary_layer`) on fixed diagnostic train pairs with NO optimizer update.
    Also verifies layers `> primary_layer` have exact zero JEPA gradient!
    """
    was_training = wrapper.training
    wrapper.train()  # keep gradient_checkpointing active (prevents OOM on 9B+ models!)
    dropout_states: list[tuple[nn.Module, bool]] = []
    for mod in wrapper.modules():
        if isinstance(mod, nn.Dropout):
            dropout_states.append((mod, mod.training))
            mod.eval()  # disable dropout only, for deterministic gradient geometry
    lam_cfpo = float(hp["lambda_cfpo"])
    lam_jepa = float(hp["lambda_jepa"])
    gamma = float(hp["cfpo_gamma"])
    margin = float(hp["cfpo_margin"])
    beta_jepa = float(hp["jepa_beta"])

    # Identify exact trainable LoRA params per layer
    lower_params: list[tuple[str, int, nn.Parameter]] = []
    upper_params: list[tuple[str, int, nn.Parameter]] = []
    for n, p in wrapper.llm.named_parameters():
        if not p.requires_grad:
            continue
        li = _param_layer_index(n)
        if li is None:
            continue
        if li <= primary_layer:
            lower_params.append((n, li, p))
        else:
            upper_params.append((n, li, p))

    all_lora = [p for _, _, p in lower_params] + [p for _, _, p in upper_params]
    lower_only = [p for _, _, p in lower_params]

    bands = {
        "all_lower": (1, primary_layer),
        "L1_8": (1, min(8, primary_layer)),
        "L9_12": (9, min(12, primary_layer)),
        "L13_16": (13, primary_layer),
    }

    per_pair_records: list[dict[str, Any]] = []
    upper_jepa_max_norm = 0.0

    def _flatten_by_indices(grads: tuple[torch.Tensor | None, ...], idxs: list[int]) -> torch.Tensor:
        chunks = []
        for idx in idxs:
            g = grads[idx]
            if g is None:
                chunks.append(torch.zeros(lower_only[idx].numel(), dtype=torch.float32))
            else:
                chunks.append(g.detach().float().reshape(-1).cpu())
        return torch.cat(chunks, dim=0) if chunks else torch.zeros(1, dtype=torch.float32)

    band_param_idxs = {
        bname: [i for i, (_, li, _) in enumerate(lower_params) if lo <= li <= hi]
        for bname, (lo, hi) in bands.items()
    }
    layer_param_idxs = {
        l: [i for i, (_, li, _) in enumerate(lower_params) if li == l]
        for l in range(1, primary_layer + 1)
    }

    for u in diag_units:
        v0, v1 = u["views"][0], u["views"][1]
        c0, c1 = v0["case_id"], v1["case_id"]
        if c0 not in r_star_map or c1 not in r_star_map:
            continue
        t0_s = r_star_map[c0].unsqueeze(0).to(device=device, dtype=torch.float32)
        t1_s = r_star_map[c1].unsqueeze(0).to(device=device, dtype=torch.float32)
        bv_p = (bv_map[c0] & bv_map[c1]).unsqueeze(0).to(device=device, dtype=torch.bool)

        # Accumulate exact per-loss gradients across BOTH views (v0 pos vs v1 neg, and v1 pos vs v0 neg)
        g_acc = {k: [torch.zeros_like(p, dtype=torch.float32, device="cpu") for p in lower_only] for k in ("sft", "cfpo", "jepa")}
        cfpo_valid_views = 0

        for vp, vn, tp, tn in ((v0, v1, t0_s, t1_s), (v1, v0, t1_s, t0_s)):
            ans_ids = vp["answer_ids"]
            sp, sn = vp["prefix_ids"] + ans_ids, vn["prefix_ids"] + ans_ids
            a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
            st_p, st_n = len(vp["prefix_ids"]), len(vn["prefix_ids"])

            # Pass 1: SFT gradient on positive view only (zero retain_graph, minimal VRAM!)
            ii_p = torch.tensor([sp], dtype=torch.long, device=device)
            am_p = torch.ones_like(ii_p)
            wrapper._capture_active = False
            lg_p = wrapper.llm(input_ids=ii_p, attention_mask=am_p, use_cache=False).logits
            ce_p_only = F.cross_entropy(lg_p[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
            l_sft = compute_sft_view_loss(ce_p_only, vp, use_bal=use_bal) * 0.5
            gs = torch.autograd.grad(l_sft, lower_only, retain_graph=False, allow_unused=True)
            for idx_p, g in enumerate(gs):
                if g is not None:
                    g_acc["sft"][idx_p] += g.detach().float().cpu()
            del lg_p, ce_p_only, l_sft, gs

            # Pass 2: CFPO gradient on 2-seq [pos, neg] microbatch (zero retain_graph!)
            dm_bool = torch.tensor(vp["delta_mask"], dtype=torch.bool, device=device)
            if bool(dm_bool.any().item()):
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), int(pad_id), dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am[1, : len(sn)] = 1
                wrapper._capture_active = False
                lg_c = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                ce_p = F.cross_entropy(lg_c[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                ce_n = F.cross_entropy(lg_c[1, st_n - 1 : st_n - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                l_cfpo, _, is_act = compute_cfpo_loss(ce_p, ce_n, dm_bool, gamma=gamma, margin=margin)
                if is_act:
                    cfpo_valid_views += 1
                    gc_ = torch.autograd.grad(l_cfpo * 0.5, lower_only, retain_graph=False, allow_unused=True)
                    for idx_p, g in enumerate(gc_):
                        if g is not None:
                            g_acc["cfpo"][idx_p] += g.detach().float().cpu()
                    del gc_
                del lg_c, ce_p, ce_n, l_cfpo, ii, am

            # Pass 3: JEPA gradient on prefix-only 2-seq batch (verifies upper >tap grad == 0, zero retain_graph!)
            ml_j = max(len(vp["prefix_ids"]), len(vn["prefix_ids"]))
            ii_j = torch.full((2, ml_j), int(pad_id), dtype=torch.long, device=device)
            am_j = torch.zeros((2, ml_j), dtype=torch.long, device=device)
            ii_j[0, : len(vp["prefix_ids"])] = torch.tensor(vp["prefix_ids"], dtype=torch.long, device=device); am_j[0, : len(vp["prefix_ids"])] = 1
            ii_j[1, : len(vn["prefix_ids"])] = torch.tensor(vn["prefix_ids"], dtype=torch.long, device=device); am_j[1, : len(vn["prefix_ids"])] = 1
            wrapper._capture_active = True
            wrapper._prefix_bounds = [(0, len(vp["prefix_ids"])), (0, len(vn["prefix_ids"]))]
            wrapper._doc_bins_batch = [vp["doc_bin_spans"], vn["doc_bin_spans"]]
            wrapper._slot_valid_batch = [vp["slot_valid"], vn["slot_valid"]]
            wrapper._last_r_hat = None
            try:
                _ = wrapper.llm(input_ids=ii_j, attention_mask=am_j, use_cache=False)
            finally:
                wrapper._capture_active = False
            rh = wrapper._last_r_hat
            assert rh is not None
            l_jepa = compute_jepa_loss(rh[0:1], rh[1:2], tp, tn, bv_p, beta=beta_jepa)["loss"] * 0.5
            gj_all = torch.autograd.grad(l_jepa, all_lora, retain_graph=False, allow_unused=True)
            for idx_p in range(len(lower_only)):
                g = gj_all[idx_p]
                if g is not None:
                    g_acc["jepa"][idx_p] += g.detach().float().cpu()
            for idx_u in range(len(lower_only), len(all_lora)):
                g = gj_all[idx_u]
                if g is not None:
                    upper_jepa_max_norm = max(upper_jepa_max_norm, float(g.detach().float().norm().item()))
            del l_jepa, gj_all, ii_j, am_j

        def _cos_and_norms(idxs: list[int]) -> dict[str, Any]:
            vs = _flatten_by_indices(tuple(g_acc["sft"]), idxs)
            vc = _flatten_by_indices(tuple(g_acc["cfpo"]), idxs)
            vj = _flatten_by_indices(tuple(g_acc["jepa"]), idxs)
            ns = float(vs.norm().item())
            nc = float(vc.norm().item())
            nj = float(vj.norm().item())

            def _cos(a: torch.Tensor, na: float, b: torch.Tensor, nb: float) -> float | None:
                if na < 1e-12 or nb < 1e-12:
                    return None
                return float(torch.dot(a, b).item() / (na * nb))

            return {
                "norm_sft_raw": ns,
                "norm_cfpo_raw": nc,
                "norm_jepa_raw": nj,
                "norm_cfpo_weighted": nc * lam_cfpo,
                "norm_jepa_weighted": nj * lam_jepa,
                "cos_cfpo_jepa": _cos(vc, nc, vj, nj),
                "cos_sft_jepa": _cos(vs, ns, vj, nj),
                "cos_sft_cfpo": _cos(vs, ns, vc, nc),
            }

        rec: dict[str, Any] = {
            "doc_id": u["doc_id"],
            "cfpo_valid_views": cfpo_valid_views,
            "bands": {b: _cos_and_norms(idxs) for b, idxs in band_param_idxs.items()},
            "layers": {str(l): _cos_and_norms(idxs) for l, idxs in layer_param_idxs.items()},
        }
        per_pair_records.append(rec)

    def _agg_dist(vals: list[float | None]) -> dict[str, Any]:
        valid = [v for v in vals if v is not None and math.isfinite(v)]
        n_zero = len(vals) - len(valid)
        if not valid:
            return {"n_valid": 0, "n_zero_omitted": n_zero, "mean": None, "median": None, "q25": None, "q75": None, "frac_neg": None}
        arr = np.array(valid, dtype=np.float64)
        return {
            "n_valid": len(valid),
            "n_zero_omitted": n_zero,
            "mean": round(float(np.mean(arr)), 5),
            "median": round(float(np.median(arr)), 5),
            "q25": round(float(np.percentile(arr, 25)), 5),
            "q75": round(float(np.percentile(arr, 75)), 5),
            "frac_neg": round(float(np.mean(arr < 0.0)), 4),
        }

    summary_bands: dict[str, Any] = {}
    for b in bands.keys():
        summary_bands[b] = {
            "cos_cfpo_jepa": _agg_dist([r["bands"][b]["cos_cfpo_jepa"] for r in per_pair_records]),
            "cos_sft_jepa": _agg_dist([r["bands"][b]["cos_sft_jepa"] for r in per_pair_records]),
            "cos_sft_cfpo": _agg_dist([r["bands"][b]["cos_sft_cfpo"] for r in per_pair_records]),
            "mean_norm_sft_raw": round(float(np.mean([r["bands"][b]["norm_sft_raw"] for r in per_pair_records])), 5),
            "mean_norm_cfpo_raw": round(float(np.mean([r["bands"][b]["norm_cfpo_raw"] for r in per_pair_records])), 5),
            "mean_norm_jepa_raw": round(float(np.mean([r["bands"][b]["norm_jepa_raw"] for r in per_pair_records])), 5),
            "mean_norm_cfpo_weighted": round(float(np.mean([r["bands"][b]["norm_cfpo_weighted"] for r in per_pair_records])), 5),
            "mean_norm_jepa_weighted": round(float(np.mean([r["bands"][b]["norm_jepa_weighted"] for r in per_pair_records])), 5),
        }

    summary_layers: dict[str, Any] = {}
    for l in range(1, primary_layer + 1):
        sl = str(l)
        summary_layers[sl] = {
            "cos_cfpo_jepa": _agg_dist([r["layers"][sl]["cos_cfpo_jepa"] for r in per_pair_records]),
            "cos_sft_jepa": _agg_dist([r["layers"][sl]["cos_sft_jepa"] for r in per_pair_records]),
            "cos_sft_cfpo": _agg_dist([r["layers"][sl]["cos_sft_cfpo"] for r in per_pair_records]),
            "mean_norm_sft_raw": round(float(np.mean([r["layers"][sl]["norm_sft_raw"] for r in per_pair_records])), 5),
            "mean_norm_cfpo_weighted": round(float(np.mean([r["layers"][sl]["norm_cfpo_weighted"] for r in per_pair_records])), 5),
            "mean_norm_jepa_weighted": round(float(np.mean([r["layers"][sl]["norm_jepa_weighted"] for r in per_pair_records])), 5),
        }

    for mod, st in dropout_states:
        mod.train(st)
    wrapper.train(was_training)
    torch.cuda.empty_cache()

    return {
        "step_label": step_label,
        "n_pairs": len(per_pair_records),
        "n_lower_lora_tensors": len(lower_params),
        "n_upper_lora_tensors": len(upper_params),
        "upper_jepa_max_grad_norm": round(upper_jepa_max_norm, 8),
        "bands": summary_bands,
        "layers": summary_layers,
        "per_pair": [
            {
                "doc_id": r["doc_id"],
                "all_lower_cos_cfpo_jepa": r["bands"]["all_lower"]["cos_cfpo_jepa"],
                "all_lower_cos_sft_jepa": r["bands"]["all_lower"]["cos_sft_jepa"],
                "all_lower_cos_sft_cfpo": r["bands"]["all_lower"]["cos_sft_cfpo"],
                "L13_16_cos_cfpo_jepa": r["bands"]["L13_16"]["cos_cfpo_jepa"],
            }
            for r in per_pair_records
        ],
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. Helpers: Config Resolution, LoRA Builder, Dataset Preparation, Val Latent Diagnostic
# ----------------------------------------------------------------------------------------------------------------
def build_w29_lora_config(mcfg: dict[str, Any], hp: dict[str, Any]) -> LoraConfig:
    kw: dict[str, Any] = dict(
        r=int(hp["lora_r"]),
        lora_alpha=int(hp["lora_alpha"]),
        lora_dropout=float(hp["lora_dropout"]),
        target_modules=list(mcfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    if mcfg.get("exclude_modules"):
        kw["exclude_modules"] = mcfg["exclude_modules"]
    return LoraConfig(**kw)


def resolve_w29_arm_lora(w29_proto: dict[str, Any], model_key: str, arm: str) -> Path:
    mcfg = w29_proto["models"][model_key]
    reuse = mcfg.get("reusable_matched_controls", {})
    if arm in reuse:
        p = ROOT / reuse[arm]["lora"]
        if (p / "adapter_config.json").exists():
            return p
    return ROOT / w29_proto["paths"]["checkpoints_dir"] / model_key / f"{arm}_s42" / "lora"


def eval_wrapper_val_latent(
    wrapper: W29AuxCRJEPAWrapper,
    w25_proto: dict[str, Any],
    tok,
    pad_id: int,
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    device: str,
) -> dict[str, float]:
    wrapper.eval()
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    pr = w25_proto["prompts"]
    k_slots = int(w25_proto["anchors_and_projection"]["k_slots"])
    vp_map: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for r in ql_tv["val"]:
            pl, bl, sl, cl = [], [], [], []
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                lp = C25.build_internal_prefix_with_doc_bins(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"],
                    r[ik], r["text"], k_slots=k_slots, max_prefix_len=2048,
                )
                pl.append(lp["prefix_ids"]); bl.append(lp["doc_bin_spans"]); sl.append(lp["slot_valid"])
                cl.append(f"quasileak__{r['id']}__{pv}")
            ml = max(len(x) for x in pl)
            ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((2, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(pl):
                ii[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, : len(x)] = 1
            wrapper._capture_active = True
            wrapper._prefix_bounds = [(0, len(x)) for x in pl]
            wrapper._doc_bins_batch = bl
            wrapper._slot_valid_batch = sl
            wrapper._last_r_hat = None
            _ = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
            wrapper._capture_active = False
            rh = wrapper._last_r_hat.float().cpu()
            vp_map[cl[0]] = rh[0]
            vp_map[cl[1]] = rh[1]
    return W28._eval_residual_skill(
        vp_map, r_star_map, bv_map,
        [(f"quasileak__{r['id']}__orig", f"quasileak__{r['id']}__reas") for r in ql_tv["val"]],
    )


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode A: Phase 0 Provenance & Config Audit Manifest
# ----------------------------------------------------------------------------------------------------------------
def run_audit_manifest(w29_proto: dict[str, Any]) -> None:
    ds = w29_proto["dataset"]
    manifest: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "git_commit": C25.get_git_commit(),
        "protocol_version": w29_proto["protocol_version"],
        "seed": int(w29_proto["seed"]),
        "datasets": {},
        "models": {},
        "audit_passed": True,
        "deviations_reconciled": [],
    }

    for k, rel, exp in [
        ("split_manifest", ds["split_manifest"], ds["expected_split_manifest_sha256_prefix"]),
        ("raw_train_file", ds["raw_train_file"], ds["expected_raw_train_sha256_prefix"]),
        ("reused_test_file", ds["reused_test_file"], ds["expected_reused_test_sha256_prefix"]),
    ]:
        fp = ROOT / rel
        got = sha256_file_prefix(fp, 24)
        ok = (got is not None) and got.startswith(exp)
        manifest["datasets"][k] = {"path": rel, "sha256_prefix": got, "expected": exp, "match": ok}
        if not ok:
            manifest["audit_passed"] = False

    hp = w29_proto["hyperparameters"]
    for mkey, mcfg in w29_proto["models"].items():
        tpath = ROOT / mcfg["targets_path"]
        tsha = sha256_file_prefix(tpath, 24)
        tok_ok = Path(mcfg["local_dir"]).exists()
        t_ok = (tsha is not None) and tsha.startswith(mcfg["expected_targets_sha256_prefix"])
        exp_mods = sorted(mcfg["lora_target_modules"])

        controls_audit = {}
        for arm, cinfo in mcfg.get("reusable_matched_controls", {}).items():
            lpath = ROOT / cinfo["lora"]
            ac_fp = lpath / "adapter_config.json"
            if not ac_fp.exists():
                controls_audit[arm] = {"status": "MISSING", "path": cinfo["lora"]}
                manifest["audit_passed"] = False
                continue
            ac = json.loads(ac_fp.read_text(encoding="utf-8"))
            got_mods = sorted(ac.get("target_modules", []))
            mod_ok = (got_mods == exp_mods) and (int(ac.get("r", -1)) == int(hp["lora_r"])) and (int(ac.get("lora_alpha", -1)) == int(hp["lora_alpha"]))
            san_o_val = ROOT / f"{cinfo['sanitized_prefix']}__ql_val_orig.jsonl"
            san_o_test = ROOT / f"{cinfo['sanitized_prefix']}__ql_test_orig.jsonl"
            controls_audit[arm] = {
                "lora_path": cinfo["lora"],
                "lora_r": ac.get("r"),
                "lora_alpha": ac.get("lora_alpha"),
                "n_target_modules": len(got_mods),
                "target_modules_match": mod_ok,
                "val_sanitized_exists": san_o_val.exists(),
                "test_sanitized_exists": san_o_test.exists(),
            }
            if not mod_ok:
                manifest["audit_passed"] = False

        unmatched_audit = {}
        for arm, cinfo in mcfg.get("historical_unmatched_audit_only", {}).items():
            lpath = ROOT / cinfo["lora"]
            ac = json.loads((lpath / "adapter_config.json").read_text(encoding="utf-8")) if (lpath / "adapter_config.json").exists() else {}
            unmatched_audit[arm] = {
                "lora_path": cinfo["lora"],
                "target_modules": sorted(ac.get("target_modules", [])),
                "deviation_note": cinfo["deviation_note"],
                "reconciled_by": "Matched rerun scheduled in Phase 1 under identical LoRA config",
            }
            manifest["deviations_reconciled"].append(f"{mkey}/{arm}: {cinfo['deviation_note']}")

        manifest["models"][mkey] = {
            "display_name": mcfg["display_name"],
            "model_dir_exists": tok_ok,
            "primary_layer": int(mcfg["primary_layer"]),
            "matched_lora_target_modules": exp_mods,
            "targets_sha256_prefix": tsha,
            "targets_match": t_ok,
            "reusable_matched_controls": controls_audit,
            "historical_unmatched_audit_only": unmatched_audit,
            "new_train_arms": list(mcfg["new_train_arms"]),
        }
        if not (tok_ok and t_ok):
            manifest["audit_passed"] = False

    out_fp = ROOT / w29_proto["paths"]["manifests_dir"] / "phase0_provenance.json"
    C25.write_json(out_fp, manifest)
    print(f"[PHASE 0 AUDIT] passed={manifest['audit_passed']} | deviations_reconciled={len(manifest['deviations_reconciled'])} -> {out_fp}", flush=True)
    if not manifest["audit_passed"]:
        raise RuntimeError(f"Phase 0 provenance audit FAILED! Check {out_fp}")


# ----------------------------------------------------------------------------------------------------------------
# 6. Mode B: Phase 0 Real-Backbone Smoke Check (Finite Losses, Grads, Tap Support, Greedy Gen)
# ----------------------------------------------------------------------------------------------------------------
def run_smoke_backbone(w29_proto: dict[str, Any], w25_proto: dict[str, Any], model_key: str, device: str) -> None:
    t0 = time.time()
    mcfg = w29_proto["models"][model_key]
    hp = w29_proto["hyperparameters"]
    sm = json.loads((ROOT / w29_proto["dataset"]["split_manifest"]).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    units = W28._prepare_ql_units_with_bins(tok, w25_proto, sm)[:2]
    tgt = torch.load(ROOT / mcfg["targets_path"], map_location="cpu", weights_only=False)
    r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]

    C25.seed_everything(int(w29_proto["seed"]))
    base = W28.load_backbone_model(mcfg, device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, build_w29_lora_config(mcfg, hp))
    wrapper = W29AuxCRJEPAWrapper(
        llm=llm, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
        k_slots=int(hp["k_slots"]), latent_dim=int(hp["latent_dim"]),
        predictor_width=int(hp["predictor_width"]), predictor_blocks=int(hp["predictor_blocks"]),
        predictor_heads=int(hp["predictor_heads"]), predictor_ffn_dim=int(hp["predictor_ffn_dim"]),
        predictor_dropout=float(hp["predictor_dropout"]),
    ).to(device)

    wrapper.train()  # REQUIRED so gradient_checkpointing is active during smoke forward-backward!
    results = {}
    u = units[0]
    v0, v1 = u["views"][0], u["views"][1]
    c0, c1 = v0["case_id"], v1["case_id"]
    bv_p = bv_map[c0] & bv_map[c1]

    for arm in ("U-C", "U-J", "U-CJ"):
        fcfg = w29_proto["factorial_arms"][arm]
        wrapper.zero_grad(set_to_none=True)
        out = forward_factorial_pair(
            llm=llm, wrapper=wrapper, v0=v0, v1=v1, pad_id=pad_id, device=device,
            use_bal=bool(fcfg["use_bal"]), use_cfpo=bool(fcfg["use_cfpo"]), use_jepa=bool(fcfg["use_jepa"]),
            hp=hp, t0_star=r_star_map[c0], t1_star=r_star_map[c1], bv_pair=bv_p, eff_views=8.0, do_backward=True,
        )
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in wrapper.parameters() if p.requires_grad], 1.0).item())
        assert math.isfinite(gn) and gn > 0.0, f"Invalid grad norm in smoke {model_key}/{arm}: {gn}"
        results[arm] = {
            "sft": [round(x, 4) for x in out["sft_vals"]],
            "cfpo": [round(x, 4) for x in out["cfpo_vals"]],
            "jepa": [round(x, 4) for x in out["jepa_vals"]],
            "grad_norm": round(gn, 4),
            "cfpo_active": out["cfpo_active"],
            "fwd_bwd_passes": out["fwd_bwd_passes"],
        }

    # Verify gradient-alignment diagnostic helper (zero OOM, upper_jepa_max_grad_norm == 0.0)!
    gsnap = measure_shared_lower_grad_alignment(
        wrapper=wrapper, diag_units=units[:1], r_star_map=r_star_map, bv_map=bv_map,
        pad_id=pad_id, device=device, use_bal=False, hp=hp,
        primary_layer=int(mcfg["primary_layer"]), step_label="smoke_check",
    )
    assert gsnap["upper_jepa_max_grad_norm"] == 0.0, f"Upper >tap JEPA grad nonzero: {gsnap['upper_jepa_max_grad_norm']}"
    results["grad_align_smoke"] = {
        "cos_cfpo_jepa": gsnap["bands"]["all_lower"]["cos_cfpo_jepa"]["mean"],
        "upper_jepa_max_grad_norm": gsnap["upper_jepa_max_grad_norm"],
    }

    # Check exact inference-mode greedy generation with `_capture_active = False`
    wrapper.eval()
    wrapper._capture_active = False
    wrapper._last_r_hat = None
    with torch.no_grad():
        ii = torch.tensor([v0["prefix_ids"]], dtype=torch.long, device=device)
        gen = llm.generate(input_ids=ii, max_new_tokens=24, do_sample=False, pad_token_id=pad_id)
    assert wrapper._last_r_hat is None, "JEPA capture leaked during inference!"
    gen_txt = tok.decode(gen[0, len(v0["prefix_ids"]) :], skip_special_tokens=True)
    assert len(gen_txt.strip()) > 0, f"Empty greedy smoke generation on {model_key}!"

    smoke_out = {
        "model_key": model_key, "status": "PASS", "arms": results,
        "gen_preview_len_chars": len(gen_txt), "elapsed_s": round(time.time() - t0, 1),
    }
    C25.write_json(ROOT / w29_proto["paths"]["manifests_dir"] / f"phase0_smoke_{model_key}.json", smoke_out)
    print(f"W29_SMOKE_PASS ({model_key}) in {smoke_out['elapsed_s']}s | {results}", flush=True)

    wrapper.remove_hook()
    del wrapper, llm, base
    gc.collect(); torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 7. Mode C: Phase 1 Factorial Training (Independent Flags + Compute Ledger + In-Training Grad Snapshots)
# ----------------------------------------------------------------------------------------------------------------
def train_w29_arm(
    w29_proto: dict[str, Any],
    w25_proto: dict[str, Any],
    model_key: str,
    arm: str,
    units: list[dict[str, Any]],
    tok,
    pad_id: int,
    device: str,
    force: bool = False,
) -> None:
    mcfg = w29_proto["models"][model_key]
    hp = w29_proto["hyperparameters"]
    fcfg = w29_proto["factorial_arms"][arm]
    use_bal = bool(fcfg["use_bal"])
    use_cfpo = bool(fcfg["use_cfpo"])
    use_jepa = bool(fcfg["use_jepa"])

    ckpt_dir = ROOT / w29_proto["paths"]["checkpoints_dir"] / model_key / f"{arm}_s42"
    lora_out = ckpt_dir / "lora"
    meta_out = ckpt_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP] {model_key} {arm} already trained -> {lora_out}", flush=True)
        return

    t0 = time.time()
    print(
        f"\n================ [W29 TRAIN {model_key} | {arm} "
        f"(use_bal={use_bal}, use_cfpo={use_cfpo}, use_jepa={use_jepa}, n_lora_mods={len(mcfg['lora_target_modules'])})] ================",
        flush=True,
    )

    r_star_map, bv_map = {}, {}
    if use_jepa:
        tgt = torch.load(ROOT / mcfg["targets_path"], map_location="cpu", weights_only=False)
        r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]

    C25.seed_everything(int(w29_proto["seed"]))
    base = W28.load_backbone_model(mcfg, device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, build_w29_lora_config(mcfg, hp))

    wrapper = None
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])}]
    head_params: list[nn.Parameter] = []
    if use_jepa:
        wrapper = W29AuxCRJEPAWrapper(
            llm=llm, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            k_slots=int(hp["k_slots"]), latent_dim=int(hp["latent_dim"]),
            predictor_width=int(hp["predictor_width"]), predictor_blocks=int(hp["predictor_blocks"]),
            predictor_heads=int(hp["predictor_heads"]), predictor_ffn_dim=int(hp["predictor_ffn_dim"]),
            predictor_dropout=float(hp["predictor_dropout"]),
        ).to(device)
        head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
        param_groups.append({"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])})

    opt = torch.optim.AdamW(param_groups)
    epochs = int(hp["epochs"])
    eff_views = int(hp["eff_batch_views"])
    total_steps = (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_steps))
    min_mult = float(hp["lr_min_mult"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (float(s + 1) / warmup)
        if s < warmup
        else (min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    # Fixed deterministic 16-pair diagnostic slice for in-training gradient alignment snapshots on U-CJ (no optimizer update!)
    snap_steps = set(int(s) for s in w29_proto["phase2_diagnostics"]["gradient_diagnostics"]["snapshot_steps"]) if (use_cfpo and use_jepa) else set()
    n_diag = int(w29_proto["phase2_diagnostics"]["gradient_diagnostics"]["n_fixed_train_pairs"])
    diag_rng = np.random.default_rng(29001)
    diag_indices = sorted(diag_rng.choice(len(units), size=min(n_diag, len(units)), replace=False).tolist())
    diag_units = [units[i] for i in diag_indices]
    grad_snapshots: list[dict[str, Any]] = []

    rng = np.random.default_rng(int(w29_proto["seed"]))
    (wrapper if wrapper is not None else llm).train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = accum = 0
    sft_h: list[float] = []
    cfpo_h: list[float] = []
    marg_h: list[float] = []
    pc_h: list[float] = []
    tot_fwd_bwd = tot_seq_toks = tot_sup_toks = tot_cfpo_act = tot_cfpo_skip = 0

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            c0, c1 = v0["case_id"], v1["case_id"]
            t0_s = r_star_map[c0] if use_jepa else None
            t1_s = r_star_map[c1] if use_jepa else None
            bv_p = (bv_map[c0] & bv_map[c1]) if use_jepa else None

            res = forward_factorial_pair(
                llm=llm, wrapper=wrapper, v0=v0, v1=v1, pad_id=pad_id, device=device,
                use_bal=use_bal, use_cfpo=use_cfpo, use_jepa=use_jepa, hp=hp,
                t0_star=t0_s, t1_star=t1_s, bv_pair=bv_p, eff_views=float(eff_views), do_backward=True,
            )
            sft_h.extend(res["sft_vals"])
            cfpo_h.extend(res["cfpo_vals"])
            marg_h.extend(res["marg_vals"])
            pc_h.extend(res["jepa_vals"])
            tot_fwd_bwd += res["fwd_bwd_passes"]
            tot_seq_toks += res["seq_tokens"]
            tot_sup_toks += res["sup_tokens"]
            tot_cfpo_act += res["cfpo_active"]
            tot_cfpo_skip += res["cfpo_skipped"]
            accum += 2

            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(hp["grad_clip_norm"])).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in {model_key} {arm} step={opt_step}")
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum = 0

                if opt_step in snap_steps and wrapper is not None:
                    snap = measure_shared_lower_grad_alignment(
                        wrapper=wrapper, diag_units=diag_units, r_star_map=r_star_map, bv_map=bv_map,
                        pad_id=pad_id, device=device, use_bal=use_bal, hp=hp,
                        primary_layer=int(mcfg["primary_layer"]), step_label=f"step_{opt_step}",
                    )
                    grad_snapshots.append(snap)
                    b_all = snap["bands"]["all_lower"]["cos_cfpo_jepa"]
                    print(
                        f"  [GRAD SNAP {model_key} {arm} step {opt_step}] "
                        f"cos(CFPO,JEPA) mean={b_all['mean']} med={b_all['median']} neg={b_all['frac_neg']} "
                        f"upper_jepa_max={snap['upper_jepa_max_grad_norm']}",
                        flush=True,
                    )
                    opt.zero_grad(set_to_none=True)

                if opt_step % 100 == 0 or opt_step == total_steps:
                    print(
                        f"  [{model_key} {arm:5s} step {opt_step:3d}/{total_steps}] "
                        f"sft={np.mean(sft_h[-32:]):.4f} "
                        f"cfpo={round(float(np.mean(cfpo_h[-32:])), 4) if cfpo_h else None} "
                        f"margin={round(float(np.mean(marg_h[-32:])), 3) if marg_h else None} "
                        f"pc={round(float(np.mean(pc_h[-32:])), 4) if pc_h else None}",
                        flush=True,
                    )

    val_lat = None
    if use_jepa and wrapper is not None:
        val_lat = eval_wrapper_val_latent(wrapper, w25_proto, tok, pad_id, r_star_map, bv_map, device)
        wrapper.save_jepa_head(ckpt_dir / "jepa_head.pt")

    if grad_snapshots:
        C25.write_json(ckpt_dir / "grad_snapshots.json", {"model_key": model_key, "arm": arm, "diag_doc_ids": [u["doc_id"] for u in diag_units], "snapshots": grad_snapshots})

    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "model_key": model_key,
        "arm": arm,
        "use_bal": use_bal,
        "use_cfpo": use_cfpo,
        "use_jepa": use_jepa,
        "lora_target_modules": list(mcfg["lora_target_modules"]),
        "seed": int(w29_proto["seed"]),
        "epochs": epochs,
        "opt_steps": opt_step,
        "n_train_units": len(units),
        "n_fwd_bwd_passes": tot_fwd_bwd,
        "total_seq_tokens": tot_seq_toks,
        "total_supervised_tokens": tot_sup_toks,
        "n_cfpo_active_views": tot_cfpo_act,
        "n_cfpo_skipped_views": tot_cfpo_skip,
        "final_sft_loss": round(float(np.mean(sft_h[-32:])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_h[-32:])), 5) if cfpo_h else None,
        "final_cfpo_margin_nats": round(float(np.mean(marg_h[-32:])), 4) if marg_h else None,
        "final_pc_loss": round(float(np.mean(pc_h[-32:])), 5) if pc_h else None,
        "val_latent_diag": val_lat,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "inference_extra_params": 0,
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED W29 {model_key} | {arm:5s}] {meta}", flush=True)

    if wrapper is not None:
        wrapper.remove_hook()
    del wrapper, llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


def run_train_list(w29_proto: dict[str, Any], w25_proto: dict[str, Any], model_key: str, arms_csv: str, device: str, force: bool = False) -> None:
    mcfg = w29_proto["models"][model_key]
    sm = json.loads((ROOT / w29_proto["dataset"]["split_manifest"]).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    units = W28._prepare_ql_units_with_bins(tok, w25_proto, sm)
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    for arm in arms:
        train_w29_arm(w29_proto, w25_proto, model_key, arm, units, tok, pad_id, device, force=force)
    print(f"W29_TRAIN_DONE ({model_key}: {arms})", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 8. Mode D: Stage Matched Controls & Native vLLM Greedy Decode on Val 200 (Primary) + Reused Test 500
# ----------------------------------------------------------------------------------------------------------------
def run_decode_w29(w29_proto: dict[str, Any], w25_proto: dict[str, Any], model_key: str, arms_csv: str, force: bool = False) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    mcfg = w29_proto["models"][model_key]
    pr = w25_proto["prompts"]
    sm = json.loads((ROOT / w29_proto["dataset"]["split_manifest"]).read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    ql = C23.load_quasileak_records(ROOT, sm)

    san_dir = ROOT / w29_proto["paths"]["sanitized_dir"] / model_key
    san_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]

    # Stage verified matched controls + historical audit-only arm (separately named!)
    if not force:
        for arm, cinfo in mcfg.get("reusable_matched_controls", {}).items():
            if arm in arms:
                for suf in ("ql_val_orig", "ql_val_reas", "ql_test_orig", "ql_test_reas"):
                    src = ROOT / f"{cinfo['sanitized_prefix']}__{suf}.jsonl"
                    dst = san_dir / f"{arm}__{suf}.jsonl"
                    if src.exists() and not dst.exists():
                        shutil.copy2(src, dst)
        for arm_hist, cinfo in mcfg.get("historical_unmatched_audit_only", {}).items():
            for suf in ("ql_val_orig", "ql_val_reas", "ql_test_orig", "ql_test_reas"):
                src = ROOT / f"{cinfo['sanitized_prefix']}__{suf}.jsonl"
                dst = san_dir / f"{arm_hist}__{suf}.jsonl"
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)

    todo = [
        a for a in arms
        if force
        or not (san_dir / f"{a}__ql_val_orig.jsonl").exists()
        or not (san_dir / f"{a}__ql_test_orig.jsonl").exists()
    ]
    if not todo:
        print(f"[SKIP W29 DECODE] {model_key} all requested arms already ready: {arms}", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(mcfg["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    max_len_model = 4096
    max_pre = max_len_model - 1280 - 32

    def _build_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                ids, _ = C24.build_internal_prefix_ids(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre
                )
                out.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})
        return out

    val_items = _build_items(ql_tv["val"])
    test_items = _build_items(ql["test"])

    def _decode_with_engine(llm_obj, arm: str, req=None):
        for sp_lbl, rows, its in (("val", ql_tv["val"], val_items), ("test", ql["test"], test_items)):
            po_fp = san_dir / f"{arm}__ql_{sp_lbl}_orig.jsonl"
            pr_fp = san_dir / f"{arm}__ql_{sp_lbl}_reas.jsonl"
            if not force and po_fp.exists() and pr_fp.exists():
                continue
            prompts = [{"prompt_token_ids": x["prompt_token_ids"]} for x in its]
            params = [SamplingParams(temperature=0.0, max_tokens=x["bgt"]) for x in its]
            outs = llm_obj.generate(prompts, params, lora_request=req, use_tqdm=False) if req is not None else llm_obj.generate(prompts, params, use_tqdm=False)
            recs = []
            for x, o in zip(its, outs):
                clean, flags = C24.clean_generated_sanitized_text(o.outputs[0].text)
                recs.append({"id": x["id"], "policy_view": x["policy_view"], "sanitized_text": clean, "is_empty": flags["is_empty"]})
            C25.write_jsonl(po_fp, [z for z in recs if z["policy_view"] == "orig"])
            C25.write_jsonl(pr_fp, [z for z in recs if z["policy_view"] == "reas"])
            sc = E15.score_quasileak(
                rows,
                {z["id"]: z for z in recs if z["policy_view"] == "orig"},
                {z["id"]: z for z in recs if z["policy_view"] == "reas"},
                n_boot=200,
            )
            print(
                f"  [W29 vLLM {model_key:9s} {arm:5s} {sp_lbl.upper():4s}] "
                f"JS={sc['joint_flip_selectivity_pct']['mean']:5.2f}% "
                f"Supp={sc['suppress_newly_hidden_group_pct']['mean']:5.2f}% "
                f"Surf={sc['surface_newly_permitted_group_pct']['mean']:5.2f}%",
                flush=True,
            )

    tp = int(mcfg.get("vllm_tp", 1))
    merge_mode = bool(mcfg.get("vllm_merge_lora", False))

    if not merge_mode:
        llm = LLM(
            model=mcfg["local_dir"], dtype="bfloat16", tensor_parallel_size=tp,
            max_model_len=max_len_model, gpu_memory_utilization=0.90,
            enable_lora=True, max_lora_rank=16, max_loras=2,
            enforce_eager=True, trust_remote_code=True,
        )
        for lid, arm in enumerate(todo, start=1):
            lp = resolve_w29_arm_lora(w29_proto, model_key, arm)
            assert (lp / "adapter_config.json").exists(), f"Missing LoRA for {model_key} {arm}: {lp}"
            _decode_with_engine(llm, arm, req=LoRARequest(f"w29_{model_key}_{arm}_{lid}", lid, str(lp)))
        del llm
        gc.collect(); torch.cuda.empty_cache()
    else:
        tmp_merge_dir = ROOT / w29_proto["paths"]["runs_dir"] / "tmp_merged" / f"{model_key}_{os.getpid()}"
        for arm in todo:
            lp = resolve_w29_arm_lora(w29_proto, model_key, arm)
            assert (lp / "adapter_config.json").exists(), f"Missing LoRA for {model_key} {arm}: {lp}"
            if tmp_merge_dir.exists():
                shutil.rmtree(tmp_merge_dir)
            tmp_merge_dir.mkdir(parents=True, exist_ok=True)
            print(f"  [W29 MERGE->vLLM {model_key} {arm}] Merging LoRA...", flush=True)
            bm = W28.load_backbone_model(mcfg, "cpu")
            pm = PeftModel.from_pretrained(bm, str(lp)).merge_and_unload()
            pm.save_pretrained(tmp_merge_dir)
            tok.save_pretrained(tmp_merge_dir)
            for fname in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
                sf = Path(mcfg["local_dir"]) / fname
                if sf.exists() and not (tmp_merge_dir / fname).exists():
                    shutil.copy2(sf, tmp_merge_dir / fname)
            del pm, bm
            gc.collect()
            llm = LLM(
                model=str(tmp_merge_dir), dtype="bfloat16", tensor_parallel_size=tp,
                max_model_len=max_len_model, gpu_memory_utilization=0.88,
                enforce_eager=True, trust_remote_code=True,
            )
            _decode_with_engine(llm, arm, req=None)
            del llm
            gc.collect(); torch.cuda.empty_cache()
            shutil.rmtree(tmp_merge_dir, ignore_errors=True)

    print(f"W29_DECODE_DONE ({model_key}: {todo}) in {round(time.time() - t0, 1)}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["audit_manifest", "smoke", "train", "decode"])
    ap.add_argument("--model-key", default="llama8b", choices=["llama8b", "qwen35_9b"])
    ap.add_argument("--arms", default="U-C,U-J,U-CJ")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    w29_proto = load_w29_protocol()
    w25_proto = C25.load_protocol()

    if args.mode == "audit_manifest":
        run_audit_manifest(w29_proto)
    elif args.mode == "smoke":
        run_smoke_backbone(w29_proto, w25_proto, args.model_key, args.device)
    elif args.mode == "train":
        run_train_list(w29_proto, w25_proto, args.model_key, args.arms, args.device, force=args.force)
    elif args.mode == "decode":
        run_decode_w29(w29_proto, w25_proto, args.model_key, args.arms, force=args.force)


if __name__ == "__main__":
    main()
