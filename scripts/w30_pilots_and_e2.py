"""Week 30 — E2 Frozen/Mini Patching + Logit Ensemble, E5 Latent-to-Decision Pilot, E-A Annealing Pilot, & Val 200 Confirmation.

Strict Week 30 budget & protocol compliance (`configs/w30_protocol.yaml`):
  - Single backbone: Qwen3.5-9B (9-module LoRA, L16 JEPA tap, Train-800 SVD target basis reused identically).
  - Pilot train set: exact 200 stratified pairs (2 epochs, eff_batch=8 views -> 100 optimizer steps).
  - Val screen: whole-profile ~100 pairs from Val 200; unselected remainder (~100 pairs) reserved for single survivor check.
  - Hard cap: <= 9 new 100-update jobs (`M1..M4`, `E5-Link/Sham`, `E-A-Const/C2J/J2C`), <= 16 GPU-hours ceiling.

Modes:
  - `train_pilot`       : Train specified mini arms (`M1,M2,M3,M4,E5-Link,E5-Sham,E-A-Const,E-A-C2J,E-A-J2C`)
  - `e2_frozen_patch`   : E2 §5.1 frozen shortlist (<=12 greedy conditions on val_screen, matched left-pad + within-doc shuf delta)
  - `e2_mini_controls`  : E2 §5.2 M1 host cross-seed patching (`M3->M1` vs `M4->M1`, `M2->M1`, wp, shuf) + full logit ensemble (`M1+M3` vs `M1+M4`)
  - `decode_and_select` : vLLM decode all trained pilots on val_screen -> apply locked §8 gate -> confirm <=1 survivor on full Val 200
"""
from __future__ import annotations

import argparse
import collections
import gc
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

from peft import PeftModel, get_peft_model  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import w15_eval as E15  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w30_audit_and_probe as A30  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Pure Unit-Tested Helpers (Annealing Schedules, Within-Doc Derangement, E5 Link/Sham)
# ----------------------------------------------------------------------------------------------------------------
def compute_ea_weights(opt_step: int, total_steps: int, mode: str) -> tuple[float, float]:
    """Exact Week 30 §7 reciprocal cosine annealing schedule with matched cumulative weight across T steps:
      t = opt_step / (T - 1),  a(t) = (1 + cos(pi * t)) / 2
      - `ea_const`: (0.25, 0.125)             -> sum_C = 25.0, sum_J = 12.5 for T=100
      - `ea_c2j`  : (0.50*a(t), 0.25*(1-a(t)))-> sum_C = 25.0, sum_J = 12.5 for T=100
      - `ea_j2c`  : (0.50*(1-a(t)), 0.25*a(t))-> sum_C = 25.0, sum_J = 12.5 for T=100
    """
    if mode == "ea_const":
        return 0.25, 0.125
    t = float(opt_step) / float(max(1, total_steps - 1))
    a = 0.5 * (1.0 + math.cos(math.pi * t))
    if mode == "ea_c2j":
        return 0.50 * a, 0.25 * (1.0 - a)
    if mode == "ea_j2c":
        return 0.50 * (1.0 - a), 0.25 * a
    raise ValueError(f"Unknown E-A mode: {mode}")


def within_doc_derange_tensor_rows(
    delta: torch.Tensor,
    valid_mask: list[bool] | torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, bool]:
    """Derange valid rows of `delta` (`[L, D]`) strictly within the same document so NO valid position maps to
    itself (`perm[i] != i`), preserving the exact multiset of perturbation norms!
    Returns `(deranged_delta, is_valid)` — safely returns `(zeros, False)` if fewer than 2 valid rows."""
    if isinstance(valid_mask, torch.Tensor):
        v_idx = [int(i) for i in torch.nonzero(valid_mask, as_tuple=False).reshape(-1).tolist()]
    else:
        v_idx = [i for i, ok in enumerate(valid_mask) if ok]
    n_v = len(v_idx)
    out = torch.zeros_like(delta)
    if n_v < 2:
        return out, False
    # Guaranteed derangement (simple Sattolo cyclic shuffle -> 100% O(n) derangement with zero fixed points!)
    perm = list(v_idx)
    for i in range(n_v - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    for dst_i, src_i in zip(v_idx, perm):
        assert dst_i != src_i
        out[dst_i] = delta[src_i]
    return out, True


def extract_detached_prompt_doc_state(
    llm: nn.Module,
    prompt_ids: list[int],
    doc_span: tuple[int, int],
    layer_idx: int,
    device: str,
) -> torch.Tensor:
    """Extract prompt-only detached (`stopgrad`) residual stream hidden state at `layer_idx` (1-indexed)
    strictly over `doc_span = (d0, d1)` with ZERO answer tokens in input."""
    layers_mod = W28.get_transformer_layers(llm)
    holder: dict[str, torch.Tensor] = {}

    def _hk(_m, _in, out):
        holder["h"] = W28._unwrap_text_hidden(out).detach()
        return out

    handle = layers_mod[layer_idx - 1].register_forward_hook(_hk)
    try:
        with torch.no_grad():
            ii = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            am = torch.ones_like(ii)
            _ = llm(input_ids=ii, attention_mask=am, use_cache=False)
            d0, d1 = doc_span
            h_doc = holder["h"][0, d0:d1].detach().clone()
    finally:
        handle.remove()
    return h_doc


def forward_with_doc_mix_hook(
    llm: nn.Module,
    seq_t: torch.Tensor,
    doc_span_pos: tuple[int, int],
    donor_h: torch.Tensor,
    layer_idx: int,
    alpha: float,
    sham: bool,
    rng: np.random.Generator,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable forward pass interpolating host residual at `doc_span_pos` toward detached `donor_h`:
      - Real (`sham=False`): `h_mix = (1 - alpha) * h_p + alpha * stopgrad(h_q)`
      - Sham (`sham=True`) : replaces counterfactual delta `d = stopgrad(h_q) - stopgrad(h_p)` with its exact
        within-document derangement `d_shuf` (exact same norm multiset!) -> `h_mix = h_p + alpha * d_shuf`!
    At `alpha == 0.0`, leaves `h` mathematically unmodified (`lg_a0 == lg_nat` bit-for-bit!).
    """
    layers_mod = W28.get_transformer_layers(llm)
    d0, d1 = doc_span_pos
    sham_flag = {"skipped": False}

    def _hk(_m, _in, out):
        if alpha == 0.0:
            return out
        h = W28._unwrap_text_hidden(out)
        L_u = min(d1 - d0, donor_h.shape[0])
        if L_u <= 0:
            return out
        sh = donor_h[:L_u].to(device=h.device, dtype=h.dtype).detach()
        h_doc = h[0, d0 : d0 + L_u]
        if not sham:
            h_new = (1.0 - alpha) * h_doc + alpha * sh
        else:
            raw_delta = (sh - h_doc.detach())
            der_delta, ok = within_doc_derange_tensor_rows(raw_delta, [True] * L_u, rng)
            if not ok:
                sham_flag["skipped"] = True
                return out
            h_new = h_doc + alpha * der_delta.to(dtype=h.dtype)
        # Preserve autograd cleanly without in-place mutation of view
        h_cat = torch.cat([h[:, :d0, :], h_new.unsqueeze(0), h[:, d0 + L_u :, :]], dim=1)
        return (h_cat,) + out[1:] if isinstance(out, tuple) else h_cat

    handle = layers_mod[layer_idx - 1].register_forward_hook(_hk)
    try:
        if attn_mask is None:
            attn_mask = torch.ones_like(seq_t)
        logits = llm(input_ids=seq_t, attention_mask=attn_mask, use_cache=False).logits
    finally:
        handle.remove()
    if sham and sham_flag["skipped"]:
        raise _ShamSkipException()
    return logits


class _ShamSkipException(Exception):
    pass


def compute_e5_link_branch(
    llm: nn.Module,
    seq_pos_t: torch.Tensor,
    prefix_len_pos: int,
    ans_t: torch.Tensor,
    ce_nat: torch.Tensor,
    delta_mask: list[bool] | torch.Tensor,
    doc_span_pos: tuple[int, int],
    donor_h_detached: torch.Tensor,
    layer_idx: int,
    alpha: float = 0.5,
    delta_nats: float = 0.25,
    sham: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, float, bool, bool]:
    """Compute E5 Latent-to-Decision Consistency loss `L_link = max(0, delta - m_lat)`:
      m_lat = mean_{t in M_delta}[ log P(y_t^p | p; h^p) - log P(y_t^p | p; h_mix) ]
            = mean_{t in M_delta}[ ce_mix[t] - ce_nat[t] ]
    Returns `(loss_link, m_lat_float, is_active, sham_skipped)`.
    """
    dm = delta_mask.to(device=ce_nat.device, dtype=torch.bool) if isinstance(delta_mask, torch.Tensor) else torch.tensor(delta_mask, dtype=torch.bool, device=ce_nat.device)
    if not bool(dm.any().item()) or (doc_span_pos[1] - doc_span_pos[0]) < (2 if sham else 1):
        return ce_nat.sum() * 0.0, 0.0, False, bool(sham)
    if rng is None:
        rng = np.random.default_rng(30500)
    try:
        lg_mix = forward_with_doc_mix_hook(
            llm, seq_pos_t, doc_span_pos, donor_h_detached, layer_idx=layer_idx, alpha=alpha, sham=sham, rng=rng
        )
    except _ShamSkipException:
        return ce_nat.sum() * 0.0, 0.0, False, True

    ce_mix = F.cross_entropy(lg_mix[0, prefix_len_pos - 1 : prefix_len_pos - 1 + len(ans_t), :].float(), ans_t, reduction="none")
    m_lat = (ce_mix[dm] - ce_nat[dm]).mean()
    loss_link = F.relu(float(delta_nats) - m_lat)
    return loss_link, float(m_lat.item()), True, False


# ----------------------------------------------------------------------------------------------------------------
# 2. Mode A (`train_pilot`): Exact 100-Update Mini Training (`M1..M4`, `E5-Link/Sham`, `E-A-Const/C2J/J2C`)
# ----------------------------------------------------------------------------------------------------------------
def _prepare_pilot_units(w30_proto: dict[str, Any], w25_proto: dict[str, Any], tok) -> list[dict[str, Any]]:
    sub = A30.ensure_subsets_manifest(w30_proto, w25_proto)
    pilot_set = set(sub["pilot_train_ids"])
    sm = json.loads((ROOT / w30_proto["subsets"]["split_manifest"]).read_text(encoding="utf-8"))
    all_units = W28._prepare_ql_units_with_bins(tok, w25_proto, sm)
    units = [u for u in all_units if u["doc_id"] in pilot_set]
    units.sort(key=lambda u: u["doc_id"])
    assert len(units) == int(w30_proto["subsets"]["pilot_train_n"])
    # Attach exact (doc_start, doc_end) span from doc_bin_spans for E5 prompt-only interpolation!
    for u in units:
        for v in u["views"]:
            valid_bins = [(a, b) for (a, b), ok in zip(v["doc_bin_spans"], v["slot_valid"]) if ok and b > a]
            v["doc_span"] = (valid_bins[0][0], valid_bins[-1][1]) if valid_bins else (0, 0)
    return units


def train_one_pilot_arm(
    w30_proto: dict[str, Any],
    w25_proto: dict[str, Any],
    arm: str,
    units: list[dict[str, Any]],
    tok,
    pad_id: int,
    device: str,
    force: bool = False,
) -> None:
    bb = w30_proto["backbone"]
    hp = w30_proto["pilot_hyperparameters"]
    acfg = w30_proto["pilot_arms"][arm]
    seed = int(acfg["seed"])
    use_cfpo = bool(acfg["use_cfpo"])
    use_jepa = bool(acfg["use_jepa"])
    mode = str(acfg["mode"])

    ckpt_dir = ROOT / w30_proto["paths"]["runs_dir"] / "checkpoints" / arm
    lora_out = ckpt_dir / "lora"
    meta_out = ckpt_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP PILOT] {arm} already trained -> {lora_out}", flush=True)
        return

    t0 = time.time()
    print(f"\n================ [W30 PILOT TRAIN | {arm} (mode={mode}, seed={seed}, N={len(units)}, T=100)] ================", flush=True)
    tgt = torch.load(ROOT / bb["targets_path"], map_location="cpu", weights_only=False)
    r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]

    C25.seed_everything(seed)
    base = W28.load_backbone_model(bb, device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, W29.build_w29_lora_config(bb, hp))

    wrapper = W29.W29AuxCRJEPAWrapper(
        llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(hp["k_slots"]), latent_dim=int(hp["latent_dim"]),
        predictor_width=int(hp["predictor_width"]), predictor_blocks=int(hp["predictor_blocks"]),
        predictor_heads=int(hp["predictor_heads"]), predictor_ffn_dim=int(hp["predictor_ffn_dim"]),
        predictor_dropout=float(hp["predictor_dropout"]),
    ).to(device)

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
    ])

    epochs = int(hp["epochs"])
    eff_views = int(hp["eff_batch_views"])
    total_steps = (len(units) * epochs + (eff_views // 2) - 1) // (eff_views // 2)
    assert total_steps == int(hp["total_steps"]), f"Expected 100 steps, got {total_steps}"
    warmup = max(2, int(float(hp["warmup_frac"]) * total_steps))
    min_mult = float(hp["lr_min_mult"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (float(s + 1) / warmup)
        if s < warmup
        else (min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    # Identify lower (<=16) vs upper (>16) LoRA params for trajectory logging
    lo_lora = [p for n, p in llm.named_parameters() if p.requires_grad and (W29._param_layer_index(n) or 99) <= int(bb["primary_layer"])]
    hi_lora = [p for n, p in llm.named_parameters() if p.requires_grad and (W29._param_layer_index(n) or 0) > int(bb["primary_layer"])]

    rng = np.random.default_rng(seed)
    sham_rng = np.random.default_rng(seed + 30500)
    wrapper.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = accum = 0
    sft_h, cfpo_h, marg_h, pc_h, link_h, mlat_h = [], [], [], [], [], []
    step_logs: list[dict[str, Any]] = []
    tot_seq_toks = tot_sup_toks = tot_fwd_bwd = 0
    link_active_cnt = link_sat_cnt = sham_skip_cnt = 0

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(units)).tolist()
        for idx_i, ui in enumerate(order):
            u = units[ui]
            v0, v1 = u["views"][0], u["views"][1]
            c0, c1 = v0["case_id"], v1["case_id"]
            t0_s, t1_s = r_star_map[c0], r_star_map[c1]
            bv_p = bv_map[c0] & bv_map[c1]

            # Active coefficients for current optimizer step!
            if mode.startswith("ea_"):
                lam_c, lam_j = compute_ea_weights(opt_step, total_steps, mode)
            else:
                lam_c = float(hp["lambda_cfpo_full"]) if use_cfpo else 0.0
                lam_j = float(hp["lambda_jepa_full"]) if use_jepa else 0.0

            if use_cfpo:
                # For E5: pre-extract prompt-only detached donor states h^q for v0 and v1 (0 answer tokens!)
                donor_h = {}
                if mode in ("e5_link", "e5_sham"):
                    wrapper._capture_active = False
                    donor_h[0] = extract_detached_prompt_doc_state(llm, v0["prefix_ids"], v0["doc_span"], int(bb["primary_layer"]), device)
                    donor_h[1] = extract_detached_prompt_doc_state(llm, v1["prefix_ids"], v1["doc_span"], int(bb["primary_layer"]), device)

                for vi, (vp, vn, tp, tn, neg_idx) in enumerate(((v0, v1, t0_s, t1_s, 1), (v1, v0, t1_s, t0_s, 0))):
                    ans_ids = vp["answer_ids"]
                    sp, sn = vp["prefix_ids"] + ans_ids, vn["prefix_ids"] + ans_ids
                    ml = max(len(sp), len(sn))
                    ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((2, ml), dtype=torch.long, device=device)
                    ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am[0, : len(sp)] = 1
                    ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am[1, : len(sn)] = 1
                    tot_seq_toks += len(sp) + len(sn)
                    tot_sup_toks += len(ans_ids)
                    tot_fwd_bwd += 1

                    # Always compute JEPA branch even when lam_j==0 (clean E-A compute parity & raw loss logging!)
                    wrapper._capture_active = True
                    wrapper._prefix_bounds = [(0, len(vp["prefix_ids"])), (0, len(vn["prefix_ids"]))]
                    wrapper._doc_bins_batch = [vp["doc_bin_spans"], vn["doc_bin_spans"]]
                    wrapper._slot_valid_batch = [vp["slot_valid"], vn["slot_valid"]]
                    wrapper._last_r_hat = None
                    try:
                        logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                    finally:
                        wrapper._capture_active = False

                    a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
                    st_p, st_n = len(vp["prefix_ids"]), len(vn["prefix_ids"])
                    ce_p = F.cross_entropy(logits[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
                    ce_n = F.cross_entropy(logits[1, st_n - 1 : st_n - 1 + len(ans_ids), :].float(), a_t, reduction="none")

                    l_sft = W29.compute_sft_view_loss(ce_p, vp, use_bal=True)
                    l_cfpo, mv, is_act = W29.compute_cfpo_loss(ce_p, ce_n, vp["delta_mask"], gamma=float(hp["cfpo_gamma"]), margin=float(hp["cfpo_margin"]))
                    if is_act:
                        cfpo_h.append(float(l_cfpo.item()))
                        assert mv is not None
                        marg_h.append(mv)
                    rh = wrapper._last_r_hat
                    l_pc = W29.compute_jepa_loss(
                        rh[0:1], rh[1:2],
                        tp.unsqueeze(0).to(device=device, dtype=torch.float32),
                        tn.unsqueeze(0).to(device=device, dtype=torch.float32),
                        bv_p.unsqueeze(0).to(device=device, dtype=torch.bool),
                        beta=float(hp["jepa_beta"]),
                    )["loss"]
                    pc_h.append(float(l_pc.item()))

                    tot = l_sft
                    if lam_c > 0.0:
                        tot = tot + lam_c * l_cfpo
                    if lam_j > 0.0:
                        tot = tot + lam_j * l_pc

                    if mode in ("e5_link", "e5_sham"):
                        seq_p_t = torch.tensor([sp], dtype=torch.long, device=device)
                        tot_seq_toks += len(sp)
                        tot_fwd_bwd += 1
                        l_link, ml_v, l_act, sh_sk = compute_e5_link_branch(
                            llm=llm, seq_pos_t=seq_p_t, prefix_len_pos=st_p, ans_t=a_t, ce_nat=ce_p,
                            delta_mask=vp["delta_mask"], doc_span_pos=vp["doc_span"],
                            donor_h_detached=donor_h[neg_idx], layer_idx=int(bb["primary_layer"]),
                            alpha=float(hp["e5_alpha"]), delta_nats=float(hp["e5_delta_nats"]),
                            sham=(mode == "e5_sham"), rng=sham_rng,
                        )
                        if sh_sk:
                            sham_skip_cnt += 1
                        if l_act:
                            link_active_cnt += 1
                            if ml_v >= float(hp["e5_delta_nats"]):
                                link_sat_cnt += 1
                            link_h.append(float(l_link.item()))
                            mlat_h.append(ml_v)
                            tot = tot + float(hp["e5_lambda_link"]) * l_link

                    (tot * (1.0 / float(eff_views))).backward()
                    sft_h.append(float(l_sft.item()))
                accum += 2
            else:
                # Non-CFPO mini arm (M1, M3 = Balanced SFT + CR-JEPA)
                seqs = [v0["prefix_ids"] + v0["answer_ids"], v1["prefix_ids"] + v1["answer_ids"]]
                ml = max(len(s) for s in seqs)
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                for bi, s in enumerate(seqs):
                    ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
                tot_seq_toks += len(seqs[0]) + len(seqs[1])
                tot_sup_toks += len(v0["answer_ids"]) + len(v1["answer_ids"])
                tot_fwd_bwd += 1

                wrapper._capture_active = True
                wrapper._prefix_bounds = [(0, len(v0["prefix_ids"])), (0, len(v1["prefix_ids"]))]
                wrapper._doc_bins_batch = [v0["doc_bin_spans"], v1["doc_bin_spans"]]
                wrapper._slot_valid_batch = [v0["slot_valid"], v1["slot_valid"]]
                wrapper._last_r_hat = None
                try:
                    logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                finally:
                    wrapper._capture_active = False

                ls = []
                for bi, v in enumerate((v0, v1)):
                    a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                    st = len(v["prefix_ids"])
                    ce = F.cross_entropy(logits[bi, st - 1 : st - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
                    ls.append(W29.compute_sft_view_loss(ce, v, use_bal=True))
                l_sft = torch.stack(ls).mean()
                rh = wrapper._last_r_hat
                l_pc = W29.compute_jepa_loss(
                    rh[0:1], rh[1:2],
                    t0_s.unsqueeze(0).to(device=device, dtype=torch.float32),
                    t1_s.unsqueeze(0).to(device=device, dtype=torch.float32),
                    bv_p.unsqueeze(0).to(device=device, dtype=torch.bool),
                    beta=float(hp["jepa_beta"]),
                )["loss"]
                pc_h.append(float(l_pc.item()))
                ((l_sft + lam_j * l_pc) * (2.0 / float(eff_views))).backward()
                sft_h.append(float(l_sft.item()))
                accum += 2

            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                lo_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in lo_lora if p.grad is not None))
                hi_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in hi_lora if p.grad is not None))
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(hp["grad_clip_norm"])).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in W30 {arm} step={opt_step}")
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

                step_logs.append({
                    "step": opt_step,
                    "lambda_c": round(lam_c, 5),
                    "lambda_j": round(lam_j, 5),
                    "sft": round(float(np.mean(sft_h[-8:])), 5),
                    "cfpo": round(float(np.mean(cfpo_h[-8:])), 5) if cfpo_h else None,
                    "margin": round(float(np.mean(marg_h[-8:])), 4) if marg_h else None,
                    "pc": round(float(np.mean(pc_h[-8:])), 5) if pc_h else None,
                    "link": round(float(np.mean(link_h[-8:])), 5) if link_h else None,
                    "m_lat": round(float(np.mean(mlat_h[-8:])), 4) if mlat_h else None,
                    "grad_norm_lower": round(lo_gn, 4),
                    "grad_norm_upper": round(hi_gn, 4),
                    "grad_norm_total": round(gn, 4),
                })
                opt_step += 1
                accum = 0
                if opt_step % 25 == 0 or opt_step == total_steps:
                    sl = step_logs[-1]
                    print(
                        f"  [{arm:9s} step {opt_step:3d}/{total_steps}] λC={sl['lambda_c']:.2f} λJ={sl['lambda_j']:.2f} "
                        f"sft={sl['sft']:.4f} cfpo={sl['cfpo']} marg={sl['margin']} pc={sl['pc']} "
                        f"link={sl['link']} m_lat={sl['m_lat']} gLo={sl['grad_norm_lower']:.2f} gHi={sl['grad_norm_upper']:.2f}",
                        flush=True,
                    )

    # Val screen latent skill diagnostic
    val_lat = W29.eval_wrapper_val_latent(wrapper, w25_proto, tok, pad_id, r_star_map, bv_map, device)
    wrapper.save_jepa_head(ckpt_dir / "jepa_head.pt")
    lora_out.parent.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    el_s = round(time.time() - t0, 1)
    meta = {
        "arm": arm, "mode": mode, "seed": seed, "epochs": epochs, "opt_steps": opt_step,
        "n_train_pairs": len(units), "n_fwd_bwd_passes": tot_fwd_bwd,
        "total_seq_tokens": tot_seq_toks, "total_supervised_tokens": tot_sup_toks,
        "final_sft_loss": round(float(np.mean(sft_h[-16:])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_h[-16:])), 5) if cfpo_h else None,
        "final_cfpo_margin_nats": round(float(np.mean(marg_h[-16:])), 4) if marg_h else None,
        "final_pc_loss": round(float(np.mean(pc_h[-16:])), 5) if pc_h else None,
        "final_link_loss": round(float(np.mean(link_h[-16:])), 5) if link_h else None,
        "final_m_lat_nats": round(float(np.mean(mlat_h[-16:])), 4) if mlat_h else None,
        "link_active_views": link_active_cnt,
        "link_saturation_rate": round(link_sat_cnt / max(1, link_active_cnt), 4) if link_active_cnt else None,
        "sham_skipped_views": sham_skip_cnt,
        "val_latent_diag": val_lat,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": el_s, "gpu_hours": round(el_s / 3600.0, 4),
        "inference_extra_params": 0,
    }
    C25.write_json(meta_out, meta)
    C25.write_json(ckpt_dir / "step_logs.json", step_logs)
    print(f"  [TRAINED W30 {arm:9s}] elapsed={el_s}s ({meta['gpu_hours']} GPU-h) vram={meta['peak_vram_gb']}G S_d={val_lat['S_d']}", flush=True)

    wrapper.remove_hook()
    del wrapper, llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 3. Mode B (`e2_frozen_patch`): E2 §5.1 Predeclared Shortlist (<=12 Greedy Conditions on val_screen)
# ----------------------------------------------------------------------------------------------------------------
def _make_within_doc_shuf_delta_donors(
    host_states: list[torch.Tensor],
    donor_states: list[torch.Tensor],
    seed: int = 30201,
) -> list[torch.Tensor]:
    """Build matched-norm within-document deranged counterfactual delta donors:
      h_shuf_donor[i] = h_host[i] + derange(h_donor[i] - h_host[i])
    Preserves exact document identity AND exact perturbation norm multiset at every valid anchor!"""
    rng = np.random.default_rng(seed)
    out = []
    for hh, hd in zip(host_states, donor_states):
        L = min(hh.shape[0], hd.shape[0])
        delta = (hd[:L].float() - hh[:L].float())
        der, ok = within_doc_derange_tensor_rows(delta, [True] * L, rng)
        if ok:
            out.append((hh[:L].float() + der).to(torch.bfloat16))
        else:
            out.append(hh[:L].to(torch.bfloat16))
    return out


def _load_pilot_arm_model(w30_proto: dict[str, Any], arm: str, device: str):
    bb = w30_proto["backbone"]
    lp = ROOT / w30_proto["paths"]["runs_dir"] / "checkpoints" / arm / "lora"
    assert (lp / "adapter_config.json").exists(), f"Missing pilot LoRA: {lp}"
    base = W28.load_backbone_model(bb, device)
    model = PeftModel.from_pretrained(base, str(lp)).merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_e2_frozen_patch(w30_proto: dict[str, Any], w25_proto: dict[str, Any], device: str, force: bool = False) -> None:
    """E2 §5.1: Frozen Qwen3.5-9B patching on val_screen (~100 pairs) with EXACT matched left-pad extraction
    and within-document deranged delta controls (<=12 new greedy conditions, reusing Stage 0 A1-J/A2 unpatched!)."""
    t0 = time.time()
    sub = A30.ensure_subsets_manifest(w30_proto, w25_proto)
    screen_set = set(sub["val_screen_ids"])
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_screen = [r for r in ql_tv["val"] if r["id"] in screen_set]

    bb = w30_proto["backbone"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    val_pairs = [vp for vp in D29._build_val_patch_items(tok, w25_proto) if vp["id"] in screen_set]
    view_items = [v for vp in val_pairs for v in (vp["orig"], vp["reas"])]
    opp_idx = {i: (i + 1 if i % 2 == 0 else i - 1) for i in range(len(view_items))}
    alpha = float(w30_proto["e2_patching"]["alpha"])
    bs_gen = 24

    out_dir = ROOT / w30_proto["paths"]["runs_dir"] / "e2_frozen"
    out_dir.mkdir(parents=True, exist_ok=True)
    repro_dir = ROOT / w30_proto["paths"]["runs_dir"] / "stage0_repro"

    # Copy Stage 0 unpatched & self_patch for A1-J and A2 to avoid duplicate work!
    for h_arm in ("A1-J", "A2"):
        src = repro_dir / f"{h_arm}__unpatched_r1.json"
        dst = out_dir / f"host_{h_arm}__unpatched.json"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    # Predeclared shortlist: STRICTLY 12 new greedy conditions (+2 reused Stage 0 unpatched baselines for A1-J and A2!):
    # 1. A1-J host: A2-J->A1-J @ L12 (matched, wp, within_doc_shuf) [3], @ L16 (matched, wp, within_doc_shuf) [3] -> 6 new
    # 2. A1 host  : unpatched [1], A1-J->A1 @ L16 (matched, wp, within_doc_shuf) [3] -> 4 new
    # 3. A2 host  : A2-J->A2 @ L16 (matched, wp) [2] -> 2 new
    # Total new greedy conditions = 6 + 4 + 2 = 12 (strictly <= 12 cap in §5.1)!
    donors_needed = ["A2-J", "A1-J", "A1", "A2"]
    donor_cache: dict[str, dict[int, list[torch.Tensor]]] = {}
    layers_need = {"A2-J": [12, 16], "A1-J": [12, 16], "A1": [16], "A2": [16]}

    all_tags = [
        "host_A1-J__unpatched",
        "A2-J_to_A1-J__L12__matched", "A2-J_to_A1-J__L12__wrong_policy", "A2-J_to_A1-J__L12__within_doc_shuf",
        "A2-J_to_A1-J__L16__matched", "A2-J_to_A1-J__L16__wrong_policy", "A2-J_to_A1-J__L16__within_doc_shuf",
        "host_A1__unpatched",
        "A1-J_to_A1__L16__matched", "A1-J_to_A1__L16__wrong_policy", "A1-J_to_A1__L16__within_doc_shuf",
        "host_A2__unpatched",
        "A2-J_to_A2__L16__matched", "A2-J_to_A2__L16__wrong_policy",
    ]
    if not force and all((out_dir / f"{t}.json").exists() for t in all_tags):
        print("[SKIP E2 FROZEN] All 12 new frozen E2 conditions cached!", flush=True)
        return

    for d_arm in donors_needed:
        print(f"  [E2 FROZEN CACHE] Extracting matched left-pad L{layers_need[d_arm]} states from `{d_arm}`...", flush=True)
        dm = A30._load_frozen_qwen35_arm(w30_proto, d_arm, device)
        donor_cache[d_arm] = A30.extract_donor_states_matched_leftpad(dm, view_items, layers_need[d_arm], pad_id, device, bs_gen=bs_gen)
        del dm
        gc.collect(); torch.cuda.empty_cache()

    host_schedules = {
        "A1-J": [
            ("host_A1-J__unpatched", None, None, 0.0, {"host": "A1-J", "donor": "-", "layer": "-", "kind": "unpatched"}),
            ("A2-J_to_A1-J__L12__matched", 12, donor_cache["A2-J"][12], alpha, {"host": "A1-J", "donor": "A2-J", "layer": 12, "kind": "matched"}),
            ("A2-J_to_A1-J__L12__wrong_policy", 12, [donor_cache["A2-J"][12][opp_idx[i]] for i in range(len(view_items))], alpha, {"host": "A1-J", "donor": "A2-J", "layer": 12, "kind": "wrong_policy"}),
            ("A2-J_to_A1-J__L12__within_doc_shuf", 12, _make_within_doc_shuf_delta_donors(donor_cache["A1-J"][12], donor_cache["A2-J"][12], 30212), alpha, {"host": "A1-J", "donor": "A2-J", "layer": 12, "kind": "within_doc_shuf_delta"}),
            ("A2-J_to_A1-J__L16__matched", 16, donor_cache["A2-J"][16], alpha, {"host": "A1-J", "donor": "A2-J", "layer": 16, "kind": "matched"}),
            ("A2-J_to_A1-J__L16__wrong_policy", 16, [donor_cache["A2-J"][16][opp_idx[i]] for i in range(len(view_items))], alpha, {"host": "A1-J", "donor": "A2-J", "layer": 16, "kind": "wrong_policy"}),
            ("A2-J_to_A1-J__L16__within_doc_shuf", 16, _make_within_doc_shuf_delta_donors(donor_cache["A1-J"][16], donor_cache["A2-J"][16], 30216), alpha, {"host": "A1-J", "donor": "A2-J", "layer": 16, "kind": "within_doc_shuf_delta"}),
        ],
        "A1": [
            ("host_A1__unpatched", None, None, 0.0, {"host": "A1", "donor": "-", "layer": "-", "kind": "unpatched"}),
            ("A1-J_to_A1__L16__matched", 16, donor_cache["A1-J"][16], alpha, {"host": "A1", "donor": "A1-J", "layer": 16, "kind": "matched"}),
            ("A1-J_to_A1__L16__wrong_policy", 16, [donor_cache["A1-J"][16][opp_idx[i]] for i in range(len(view_items))], alpha, {"host": "A1", "donor": "A1-J", "layer": 16, "kind": "wrong_policy"}),
            ("A1-J_to_A1__L16__within_doc_shuf", 16, _make_within_doc_shuf_delta_donors(donor_cache["A1"][16], donor_cache["A1-J"][16], 30217), alpha, {"host": "A1", "donor": "A1-J", "layer": 16, "kind": "within_doc_shuf_delta"}),
        ],
        "A2": [
            ("host_A2__unpatched", None, None, 0.0, {"host": "A2", "donor": "-", "layer": "-", "kind": "unpatched"}),
            ("A2-J_to_A2__L16__matched", 16, donor_cache["A2-J"][16], alpha, {"host": "A2", "donor": "A2-J", "layer": 16, "kind": "matched"}),
            ("A2-J_to_A2__L16__wrong_policy", 16, [donor_cache["A2-J"][16][opp_idx[i]] for i in range(len(view_items))], alpha, {"host": "A2", "donor": "A2-J", "layer": 16, "kind": "wrong_policy"}),
        ],
    }

    for h_arm, jobs in host_schedules.items():
        todo = [j for j in jobs if force or not (out_dir / f"{j[0]}.json").exists()]
        if not todo:
            continue
        hm = A30._load_frozen_qwen35_arm(w30_proto, h_arm, device)
        for tag, pl, dlist, al_v, m_ex in todo:
            res = A30.run_eval_with_patch_and_floor(hm, tok, val_pairs, view_items, val_screen, pad_id, device, pl, dlist, al_v, tag, bs_gen=bs_gen)
            res["meta"] = m_ex
            C25.write_json(out_dir / f"{tag}.json", res)
        del hm
        gc.collect(); torch.cuda.empty_cache()

    # Consolidate summary into results/week30/e2_frozen_patch.json
    rows_out = []
    for t in all_tags:
        d = json.loads((out_dir / f"{t}.json").read_text(encoding="utf-8"))
        rows_out.append({
            "tag": t, "meta": d.get("meta", {}), "summary": d["summary"],
            "tf_margin_mean_nats": d["tf_margin_mean_nats"], "elapsed_s": d["elapsed_s"],
            "per_pair_compact": d["per_pair_compact"],
        })
    C25.write_json(
        ROOT / w30_proto["paths"]["results_dir"] / "e2_frozen_patch.json",
        {"val_screen_n": len(val_screen), "total_elapsed_s": round(time.time() - t0, 1), "conditions": rows_out},
    )
    print(f"W30_E2_FROZEN_DONE in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode C (`e2_mini_controls`): Cross-Seed Patching (`M3->M1` vs `M4->M1`) + Full Probability Ensemble (`M1+M3` vs `M1+M4`)
# ----------------------------------------------------------------------------------------------------------------
def _run_two_model_prob_ensemble(
    model_a: nn.Module,
    model_b: nn.Module,
    tok,
    view_items: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    pad_id: int,
    device_a: str,
    device_b: str,
    tag: str,
    bs_gen: int = 16,
) -> dict[str, Any]:
    """Exact equal-weight next-token probability ensemble `0.5 * softmax(logits_A) + 0.5 * softmax(logits_B)`
    using greedy continuation on the shared prefix with KV/DeltaNet caches on two GPUs (or 1 GPU if fits).
    Diagnostic ONLY — never a proposed single-model inference method!"""
    t0 = time.time()
    eos_ids = tok.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    else:
        eos_set = set(eos_ids or [])
    if hasattr(model_a.generation_config, "eos_token_id") and model_a.generation_config.eos_token_id is not None:
        ge = model_a.generation_config.eos_token_id
        eos_set.update([ge] if isinstance(ge, int) else list(ge))

    order = sorted(range(len(view_items)), key=lambda i: (view_items[i]["max_new"], len(view_items[i]["prefix_ids"])))
    preds_o, preds_r = {}, {}

    with torch.no_grad():
        for st_i in range(0, len(order), bs_gen):
            b_idx = order[st_i : st_i + bs_gen]
            b_its = [view_items[i] for i in b_idx]
            ml = max(len(x["prefix_ids"]) for x in b_its)
            max_new = max(x["max_new"] for x in b_its)
            B = len(b_its)

            ii_a = torch.full((B, ml), pad_id, dtype=torch.long, device=device_a)
            am_a = torch.zeros((B, ml), dtype=torch.long, device=device_a)
            for bi, x in enumerate(b_its):
                L = len(x["prefix_ids"])
                ii_a[bi, ml - L :] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device_a)
                am_a[bi, ml - L :] = 1
            ii_b = ii_a.to(device_b)
            am_b = am_a.to(device_b)

            # Exact transformers 5.6+ generate() loop: NO stale cache_position; initialize position_ids from attention_mask!
            from transformers.cache_utils import DynamicCache

            seq_a = ii_a
            seq_b = ii_b
            pos_a = am_a.long().cumsum(-1) - 1
            pos_a.masked_fill_(am_a == 0, 1)
            pos_b = pos_a.to(device_b)
            kwargs_a = {
                "attention_mask": am_a,
                "position_ids": pos_a,
                "use_cache": True,
                "past_key_values": DynamicCache(config=model_a.config.get_text_config(decoder=True)),
            }
            kwargs_b = {
                "attention_mask": am_b,
                "position_ids": pos_b,
                "use_cache": True,
                "past_key_values": DynamicCache(config=model_b.config.get_text_config(decoder=True)),
            }

            inp_a = model_a.prepare_inputs_for_generation(seq_a, is_first_iteration=True, **kwargs_a)
            inp_b = model_b.prepare_inputs_for_generation(seq_b, is_first_iteration=True, **kwargs_b)
            out_a = model_a(**inp_a, logits_to_keep=1, return_dict=True)
            out_b = model_b(**inp_b, logits_to_keep=1, return_dict=True)
            kwargs_a = model_a._update_model_kwargs_for_generation(out_a, kwargs_a, is_encoder_decoder=False)
            kwargs_b = model_b._update_model_kwargs_for_generation(out_b, kwargs_b, is_encoder_decoder=False)

            prob_a = F.softmax(out_a.logits[:, -1, :].float(), dim=-1)
            prob_b = F.softmax(out_b.logits[:, -1, :].float(), dim=-1).to(device_a)
            nxt = torch.argmax(0.5 * prob_a + 0.5 * prob_b, dim=-1)

            unfinished = torch.ones(B, dtype=torch.long, device=device_a)
            for bi in range(B):
                if int(nxt[bi].item()) in eos_set:
                    unfinished[bi] = 0
            gen_cols = [nxt.cpu()]
            seq_a = torch.cat([seq_a, nxt.unsqueeze(1)], dim=1)
            seq_b = torch.cat([seq_b, nxt.to(device_b).unsqueeze(1)], dim=1)

            for _step in range(1, max_new):
                if int(unfinished.max().item()) == 0:
                    break
                inp_a = model_a.prepare_inputs_for_generation(seq_a, next_sequence_length=1, **kwargs_a)
                inp_b = model_b.prepare_inputs_for_generation(seq_b, next_sequence_length=1, **kwargs_b)
                out_a = model_a(**inp_a, logits_to_keep=1, return_dict=True)
                out_b = model_b(**inp_b, logits_to_keep=1, return_dict=True)
                kwargs_a = model_a._update_model_kwargs_for_generation(out_a, kwargs_a, is_encoder_decoder=False)
                kwargs_b = model_b._update_model_kwargs_for_generation(out_b, kwargs_b, is_encoder_decoder=False)

                prob_a = F.softmax(out_a.logits[:, -1, :].float(), dim=-1)
                prob_b = F.softmax(out_b.logits[:, -1, :].float(), dim=-1).to(device_a)
                nxt = torch.argmax(0.5 * prob_a + 0.5 * prob_b, dim=-1)
                nxt_masked = nxt * unfinished + pad_id * (1 - unfinished)
                gen_cols.append(nxt_masked.cpu())
                seq_a = torch.cat([seq_a, nxt_masked.unsqueeze(1)], dim=1)
                seq_b = torch.cat([seq_b, nxt_masked.to(device_b).unsqueeze(1)], dim=1)
                for bi in range(B):
                    if unfinished[bi] == 1 and int(nxt[bi].item()) in eos_set:
                        unfinished[bi] = 0

            gen_ids = torch.stack(gen_cols, dim=1)  # [B, T_gen]
            for bi, x in enumerate(b_its):
                toks_list = gen_ids[bi].tolist()
                # Truncate cleanly at first eos
                cut = len(toks_list)
                for ti, tid in enumerate(toks_list):
                    if tid in eos_set:
                        cut = ti
                        break
                raw = tok.decode(toks_list[:cut], skip_special_tokens=True)
                clean, _ = C24.clean_generated_sanitized_text(raw)
                rec = {"id": x["id"], "sanitized_text": clean}
                if x["policy_view"] == "orig":
                    preds_o[x["id"]] = rec
                else:
                    preds_r[x["id"]] = rec
            del kwargs_a, kwargs_b, out_a, out_b

    sc = D29.score_quasileak_extended(val_rows, preds_o, preds_r, n_boot=2000, seed=30)
    el_s = round(time.time() - t0, 1)
    s = sc["summary"]
    print(f"  [W30 ENSEMBLE {tag:22s}] JS={s['joint_sel_pct']:5.2f}% Strict={s['strict_paired_pct']:5.2f}% Supp={s['suppress_pct']:5.2f}% Surf={s['surface_pct']:5.2f}% ({el_s}s, 2x models)", flush=True)
    return {
        "tag": tag, "kind": "logit_prob_ensemble_2x", "summary": s, "elapsed_s": el_s,
        "gpu_hours_2x": round(2.0 * el_s / 3600.0, 4),
        "per_pair_compact": {
            sid: {"js_ok": d["js_ok"], "strict_ok": d["strict_ok"], "profile_id": d["profile_id"]}
            for sid, d in sc["per_pair"].items()
        },
    }


def run_e2_mini_controls(w30_proto: dict[str, Any], w25_proto: dict[str, Any], device0: str, device1: str, force: bool = False) -> None:
    """E2 §5.2: Distinguish policy transfer from cross-seed model mixing & full probability ensembling!
    Host = M1 (A1-J s42); Donors = M3 (A1-J s43, same-obj), M4 (A2-J s43, cross-obj matched seed), M2 (A2-J s42).
    Plus full probability ensemble M1+M3 vs M1+M4 across GPU 0 and GPU 1!"""
    t0 = time.time()
    sub = A30.ensure_subsets_manifest(w30_proto, w25_proto)
    screen_set = set(sub["val_screen_ids"])
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_screen = [r for r in ql_tv["val"] if r["id"] in screen_set]

    bb = w30_proto["backbone"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    val_pairs = [vp for vp in D29._build_val_patch_items(tok, w25_proto) if vp["id"] in screen_set]
    view_items = [v for vp in val_pairs for v in (vp["orig"], vp["reas"])]
    opp_idx = {i: (i + 1 if i % 2 == 0 else i - 1) for i in range(len(view_items))}
    alpha = float(w30_proto["e2_patching"]["alpha"])
    taps = [int(x) for x in w30_proto["e2_patching"]["mini_taps"]]
    bs_gen = 24

    out_dir = ROOT / w30_proto["paths"]["runs_dir"] / "e2_mini"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Cache matched left-pad donor states from M1, M2, M3, M4 at L12 & L16
    donor_cache: dict[str, dict[int, list[torch.Tensor]]] = {}
    for d_arm in ("M1", "M2", "M3", "M4"):
        print(f"  [E2 MINI CACHE] Extracting L{taps} states from `{d_arm}`...", flush=True)
        dm = _load_pilot_arm_model(w30_proto, d_arm, device0)
        donor_cache[d_arm] = A30.extract_donor_states_matched_leftpad(dm, view_items, taps, pad_id, device0, bs_gen=bs_gen)
        del dm
        gc.collect(); torch.cuda.empty_cache()

    # 2) Run all M1-host patching conditions
    m1_jobs = [
        ("M1__unpatched", None, None, 0.0, {"host": "M1", "donor": "-", "layer": "-", "kind": "unpatched"}),
        ("M1__self_patch_L16", 16, donor_cache["M1"][16], alpha, {"host": "M1", "donor": "M1", "layer": 16, "kind": "self_patch"}),
    ]
    for l in taps:
        m1_jobs.extend([
            (f"M3_to_M1__L{l}__same_obj_seed43", l, donor_cache["M3"][l], alpha, {"host": "M1", "donor": "M3", "layer": l, "kind": "same_obj_cross_seed"}),
            (f"M4_to_M1__L{l}__cross_obj_seed43", l, donor_cache["M4"][l], alpha, {"host": "M1", "donor": "M4", "layer": l, "kind": "cross_obj_matched_seed"}),
            (f"M2_to_M1__L{l}__cross_obj_seed42", l, donor_cache["M2"][l], alpha, {"host": "M1", "donor": "M2", "layer": l, "kind": "cross_obj_same_seed"}),
            (f"M4_to_M1__L{l}__wrong_policy", l, [donor_cache["M4"][l][opp_idx[i]] for i in range(len(view_items))], alpha, {"host": "M1", "donor": "M4", "layer": l, "kind": "wrong_policy"}),
            (f"M4_to_M1__L{l}__within_doc_shuf", l, _make_within_doc_shuf_delta_donors(donor_cache["M1"][l], donor_cache["M4"][l], 30520 + l), alpha, {"host": "M1", "donor": "M4", "layer": l, "kind": "within_doc_shuf_delta"}),
        ])

    hm1 = _load_pilot_arm_model(w30_proto, "M1", device0)
    for tag, pl, dlist, al_v, m_ex in m1_jobs:
        fp = out_dir / f"{tag}.json"
        if not force and fp.exists():
            continue
        res = A30.run_eval_with_patch_and_floor(hm1, tok, val_pairs, view_items, val_screen, pad_id, device0, pl, dlist, al_v, tag, bs_gen=bs_gen)
        res["meta"] = m_ex
        C25.write_json(fp, res)

    # 3) Full next-token probability ensemble diagnostic: M1+M3 (same-obj) vs M1+M4 (cross-obj), using GPU 0 + GPU 1!
    for ens_partner, ens_tag in (("M3", "ensemble_M1_plus_M3"), ("M4", "ensemble_M1_plus_M4")):
        fp = out_dir / f"{ens_tag}.json"
        if not force and fp.exists():
            continue
        m_partner = _load_pilot_arm_model(w30_proto, ens_partner, device1)
        ens_res = _run_two_model_prob_ensemble(hm1, m_partner, tok, view_items, val_screen, pad_id, device0, device1, ens_tag, bs_gen=16)
        C25.write_json(fp, ens_res)
        del m_partner
        gc.collect(); torch.cuda.empty_cache()

    del hm1, donor_cache
    gc.collect(); torch.cuda.empty_cache()

    # 4) Compute paired delta-in-deltas (cross-obj gain minus same-obj gain on M1!) with 2,000-resample cluster bootstrap!
    loaded = {fp.stem: json.loads(fp.read_text(encoding="utf-8")) for fp in sorted(out_dir.glob("*.json"))}
    did_rows = []
    for l in taps:
        r_m4 = loaded[f"M4_to_M1__L{l}__cross_obj_seed43"]["per_pair_compact"]
        r_m3 = loaded[f"M3_to_M1__L{l}__same_obj_seed43"]["per_pair_compact"]
        r_m1 = loaded["M1__unpatched"]["per_pair_compact"]
        ids = sorted(r_m1.keys())
        cids = [r_m1[i]["profile_id"] for i in ids]
        for mk in ("strict_ok", "js_ok"):
            # (M4->M1 - M1) - (M3->M1 - M1) == M4->M1 - M3->M1!
            x4 = np.array([r_m4[i][mk] * 100.0 for i in ids], dtype=np.float64)
            x3 = np.array([r_m3[i][mk] * 100.0 for i in ids], dtype=np.float64)
            x1 = np.array([r_m1[i][mk] * 100.0 for i in ids], dtype=np.float64)
            b_4v3 = C24.paired_cluster_bootstrap_delta(cids, x4, x3, n_resamples=2000, seed=30)
            b_4v1 = C24.paired_cluster_bootstrap_delta(cids, x4, x1, n_resamples=2000, seed=30)
            b_3v1 = C24.paired_cluster_bootstrap_delta(cids, x3, x1, n_resamples=2000, seed=30)
            did_rows.append({
                "comparison": f"Patch L{l}: (M4->M1) - (M3->M1)", "metric": mk,
                "m1_pct": round(float(np.mean(x1)), 2),
                "m3_gain_pp": round(float(b_3v1["delta"]), 2), "m4_gain_pp": round(float(b_4v1["delta"]), 2),
                "did_pp": round(float(b_4v3["delta"]), 2),
                "ci_lo": round(float(b_4v3["ci_lo"]), 2), "ci_hi": round(float(b_4v3["ci_hi"]), 2),
                "zero_excl": bool((b_4v3["ci_lo"] > 0.0) or (b_4v3["ci_hi"] < 0.0)),
            })
    # Also ensemble delta-in-deltas: (M1+M4) - (M1+M3)
    if "ensemble_M1_plus_M4" in loaded and "ensemble_M1_plus_M3" in loaded:
        e4 = loaded["ensemble_M1_plus_M4"]["per_pair_compact"]
        e3 = loaded["ensemble_M1_plus_M3"]["per_pair_compact"]
        r_m1 = loaded["M1__unpatched"]["per_pair_compact"]
        ids = sorted(r_m1.keys())
        cids = [r_m1[i]["profile_id"] for i in ids]
        for mk in ("strict_ok", "js_ok"):
            x4 = np.array([e4[i][mk] * 100.0 for i in ids], dtype=np.float64)
            x3 = np.array([e3[i][mk] * 100.0 for i in ids], dtype=np.float64)
            x1 = np.array([r_m1[i][mk] * 100.0 for i in ids], dtype=np.float64)
            b = C24.paired_cluster_bootstrap_delta(cids, x4, x3, n_resamples=2000, seed=30)
            did_rows.append({
                "comparison": "Logit Ensemble: (M1+M4) - (M1+M3)", "metric": mk,
                "m1_pct": round(float(np.mean(x1)), 2),
                "m3_gain_pp": round(float(np.mean(x3 - x1)), 2), "m4_gain_pp": round(float(np.mean(x4 - x1)), 2),
                "did_pp": round(float(b["delta"]), 2), "ci_lo": round(float(b["ci_lo"]), 2), "ci_hi": round(float(b["ci_hi"]), 2),
                "zero_excl": bool((b["ci_lo"] > 0.0) or (b["ci_hi"] < 0.0)),
            })

    C25.write_json(
        ROOT / w30_proto["paths"]["results_dir"] / "e2_mini_controls.json",
        {
            "val_screen_n": len(val_screen),
            "total_elapsed_s": round(time.time() - t0, 1),
            "conditions": [
                {
                    "tag": k, "meta": v.get("meta", {"kind": v.get("kind")}),
                    "summary": v["summary"], "tf_margin_mean_nats": v.get("tf_margin_mean_nats"),
                    "elapsed_s": v["elapsed_s"],
                }
                for k, v in loaded.items()
            ],
            "delta_in_deltas": did_rows,
        },
    )
    print(f"W30_E2_MINI_DONE in {round(time.time() - t0, 1)}s | DiD={did_rows}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode D (`decode_and_select`): Fast vLLM Decode of Pilots on Val Screen -> Gate -> Full Val 200 Confirmation!
# ----------------------------------------------------------------------------------------------------------------
def _vllm_decode_pilot_arm(
    w30_proto: dict[str, Any],
    w25_proto: dict[str, Any],
    arm: str,
    rows: list[dict[str, Any]],
    split_tag: str,
    tok,
    san_dir: Path,
    force: bool = False,
) -> tuple[Path, Path]:
    from vllm import LLM, SamplingParams

    po_fp = san_dir / f"{arm}__{split_tag}_orig.jsonl"
    pr_fp = san_dir / f"{arm}__{split_tag}_reas.jsonl"
    if not force and po_fp.exists() and pr_fp.exists():
        return po_fp, pr_fp

    bb = w30_proto["backbone"]
    pr = w25_proto["prompts"]
    lp = ROOT / w30_proto["paths"]["runs_dir"] / "checkpoints" / arm / "lora"
    assert (lp / "adapter_config.json").exists(), f"Missing pilot LoRA for {arm}: {lp}"

    tmp_merge = ROOT / w30_proto["paths"]["runs_dir"] / "tmp_merged" / f"{arm}_{os.getpid()}"
    if tmp_merge.exists():
        shutil.rmtree(tmp_merge)
    tmp_merge.mkdir(parents=True, exist_ok=True)
    bm = W28.load_backbone_model(bb, "cpu")
    pm = PeftModel.from_pretrained(bm, str(lp)).merge_and_unload()
    pm.save_pretrained(tmp_merge)
    tok.save_pretrained(tmp_merge)
    for fn in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
        sf = Path(bb["local_dir"]) / fn
        if sf.exists() and not (tmp_merge / fn).exists():
            shutil.copy2(sf, tmp_merge / fn)
    del pm, bm
    gc.collect()

    max_pre = 4096 - 1280 - 32
    items = []
    for r in rows:
        bgt = max(64, min(1280, int(1.30 * len(tok.encode(r["text"], add_special_tokens=False)) + 96)))
        for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
            ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], r[ik], r["text"], max_prefix_len=max_pre)
            items.append({"id": r["id"], "policy_view": pv, "prompt_token_ids": ids, "bgt": bgt})

    llm = LLM(model=str(tmp_merge), dtype="bfloat16", tensor_parallel_size=1, max_model_len=4096, gpu_memory_utilization=0.88, enforce_eager=True, trust_remote_code=True)
    outs = llm.generate([{"prompt_token_ids": x["prompt_token_ids"]} for x in items], [SamplingParams(temperature=0.0, max_tokens=x["bgt"]) for x in items], use_tqdm=False)
    del llm
    gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(tmp_merge, ignore_errors=True)

    recs = []
    for x, o in zip(items, outs):
        clean, flags = C24.clean_generated_sanitized_text(o.outputs[0].text)
        recs.append({"id": x["id"], "policy_view": x["policy_view"], "sanitized_text": clean, "is_empty": flags["is_empty"]})
    C25.write_jsonl(po_fp, [z for z in recs if z["policy_view"] == "orig"])
    C25.write_jsonl(pr_fp, [z for z in recs if z["policy_view"] == "reas"])
    return po_fp, pr_fp


def run_decode_and_select(w30_proto: dict[str, Any], w25_proto: dict[str, Any], force: bool = False) -> None:
    t0 = time.time()
    sub = A30.ensure_subsets_manifest(w30_proto, w25_proto)
    screen_set = set(sub["val_screen_ids"])
    rem_set = set(sub["val_remainder_ids"])
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_all = ql_tv["val"]
    val_screen = [r for r in val_all if r["id"] in screen_set]
    val_rem = [r for r in val_all if r["id"] in rem_set]

    bb = w30_proto["backbone"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    san_dir = ROOT / w30_proto["paths"]["runs_dir"] / "sanitized"
    san_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = ROOT / w30_proto["paths"]["runs_dir"] / "checkpoints"

    trained_arms = [a for a in w30_proto["pilot_arms"].keys() if (ckpt_root / a / "lora" / "adapter_config.json").exists()]
    print(f"\n=== [W30 DECODE SCREEN] Decoding {len(trained_arms)} trained mini arms on val_screen (N={len(val_screen)}): {trained_arms} ===", flush=True)

    screen_scores: dict[str, Any] = {}
    for arm in trained_arms:
        po_fp, pr_fp = _vllm_decode_pilot_arm(w30_proto, w25_proto, arm, val_screen, "val_screen", tok, san_dir, force=force)
        sc = D29.score_quasileak_extended(val_screen, E15.load_preds(po_fp), E15.load_preds(pr_fp), n_boot=2000, seed=30)
        screen_scores[arm] = sc
        s = sc["summary"]
        print(
            f"  [SCREEN {arm:9s}] JS={s['joint_sel_pct']:5.2f}% Strict={s['strict_paired_pct']:5.2f}% "
            f"Supp={s['suppress_pct']:5.2f}% Surf={s['surface_pct']:5.2f}% UnchKeep={s['unch_keep_pct']}%",
            flush=True,
        )

    # Apply locked §8 Pilot Advancement Gate vs M2 (+ check vs M1 and vs Sham/Const control!)
    gate = w30_proto["pilot_advancement_gate"]
    m2_s = screen_scores["M2"]["summary"] if "M2" in screen_scores else None
    m1_s = screen_scores["M1"]["summary"] if "M1" in screen_scores else None

    gate_evals: dict[str, Any] = {}
    survivors: list[tuple[float, str]] = []
    candidate_controls = {"E5-Link": "E5-Sham", "E-A-C2J": "E-A-Const", "E-A-J2C": "E-A-Const"}

    for cand, ctrl in candidate_controls.items():
        if cand not in screen_scores or m2_s is None:
            continue
        cs = screen_scores[cand]["summary"]
        d_strict = round(cs["strict_paired_pct"] - m2_s["strict_paired_pct"], 2)
        d_js = round(cs["joint_sel_pct"] - m2_s["joint_sel_pct"], 2)
        d_supp = round(cs["suppress_pct"] - m2_s["suppress_pct"], 2)
        d_surf = round(cs["surface_pct"] - m2_s["surface_pct"], 2)
        d_uk = round((cs["unch_keep_pct"] or 0.0) - (m2_s["unch_keep_pct"] or 0.0), 2)
        d_bfp = round((cs["balanced_flip_pct"] or 0.0) - (m2_s["balanced_flip_pct"] or 0.0), 2)
        d_forb = round((cs["strict_forb_pct"] or 0.0) - (m2_s["strict_forb_pct"] or 0.0), 2)

        primary_ok = (
            (d_strict >= float(gate["min_primary_gain_pp"]) and d_js >= -float(gate["max_other_primary_drop_pp"]))
            or (d_js >= float(gate["min_primary_gain_pp"]) and d_strict >= -float(gate["max_other_primary_drop_pp"]))
        )
        comp_ok = (
            (d_supp >= -float(gate["max_component_drop_pp"]))
            and (d_surf >= -float(gate["max_component_drop_pp"]))
            and (d_uk >= -float(gate["max_component_drop_pp"]))
            and (d_bfp >= -float(gate["max_component_drop_pp"]))
            and (d_forb >= -float(gate["max_component_drop_pp"]))
        )
        not_dom_by_m1 = True
        if m1_s is not None:
            if cs["strict_paired_pct"] <= m1_s["strict_paired_pct"] and cs["joint_sel_pct"] <= m1_s["joint_sel_pct"]:
                not_dom_by_m1 = False
        ctrl_ok = True
        d_vs_ctrl_strict = d_vs_ctrl_js = None
        if ctrl in screen_scores:
            cts = screen_scores[ctrl]["summary"]
            d_vs_ctrl_strict = round(cs["strict_paired_pct"] - cts["strict_paired_pct"], 2)
            d_vs_ctrl_js = round(cs["joint_sel_pct"] - cts["joint_sel_pct"], 2)
            ctrl_ok = (d_vs_ctrl_strict > 0.0) or (d_vs_ctrl_js > 0.0)

        passed = bool(primary_ok and comp_ok and not_dom_by_m1 and ctrl_ok)
        gate_evals[cand] = {
            "control": ctrl, "passed_gate": passed,
            "d_vs_M2": {"strict": d_strict, "js": d_js, "supp": d_supp, "surf": d_surf, "unch_keep": d_uk, "bfp": d_bfp, "forb": d_forb},
            "d_vs_ctrl": {"strict": d_vs_ctrl_strict, "js": d_vs_ctrl_js},
            "primary_ok": primary_ok, "comp_ok": comp_ok, "not_dominated_by_M1": not_dom_by_m1, "beats_ctrl": ctrl_ok,
        }
        if passed:
            survivors.append((d_strict + d_js, cand))

    survivors.sort(reverse=True)
    selected_survivor = survivors[0][1] if survivors else None

    # Full Val 200 confirmation for M1, M2 + at most ONE selected survivor (+ its matched control)!
    # Even if zero survivors strictly pass gate, confirm M1, M2 and top directional pilot ONLY on Val 200 if requested?
    # Strictly follow §8: "Select at most one survivor on the fixed screen, then evaluate it and M1/M2 plus its relevant control on the full Val 200"
    confirm_arms = [a for a in ("M1", "M2") if a in trained_arms]
    if selected_survivor is not None:
        confirm_arms.append(selected_survivor)
        ctrl_arm = candidate_controls[selected_survivor]
        if ctrl_arm in trained_arms and ctrl_arm not in confirm_arms:
            confirm_arms.append(ctrl_arm)
    else:
        # Also evaluate best directional candidate + its control strictly labeled "NO_SURVIVOR_DIAGNOSTIC_CHECK" if none passed?
        # Keep strictly clean: confirm M1, M2 on full Val 200 to document mini baseline scale gap vs W29 Val 200!
        pass

    print(f"\n=== [W30 VAL 200 CONFIRMATION] selected_survivor={selected_survivor} | confirming: {confirm_arms} ===", flush=True)
    val200_confirm: dict[str, Any] = {}
    confirm_pp_full: dict[str, Any] = {}
    confirm_pp_rem: dict[str, Any] = {}
    for arm in confirm_arms:
        po_fp, pr_fp = _vllm_decode_pilot_arm(w30_proto, w25_proto, arm, val_all, "val200", tok, san_dir, force=force)
        po_m, pr_m = E15.load_preds(po_fp), E15.load_preds(pr_fp)
        sc_full = D29.score_quasileak_extended(val_all, po_m, pr_m, n_boot=2000, seed=30)
        sc_scr = D29.score_quasileak_extended(val_screen, po_m, pr_m, n_boot=2000, seed=30)
        sc_rem = D29.score_quasileak_extended(val_rem, po_m, pr_m, n_boot=2000, seed=30)
        confirm_pp_full[arm] = sc_full["per_pair"]
        confirm_pp_rem[arm] = sc_rem["per_pair"]
        val200_confirm[arm] = {
            "val200": sc_full["summary"],
            "val_screen": sc_scr["summary"],
            "val_remainder_unselected": sc_rem["summary"],
        }
        print(
            f"  [CONFIRM {arm:9s}] FULL200 JS={sc_full['summary']['joint_sel_pct']:5.2f}% Strict={sc_full['summary']['strict_paired_pct']:5.2f}% | "
            f"REM100 JS={sc_rem['summary']['joint_sel_pct']:5.2f}% Strict={sc_rem['summary']['strict_paired_pct']:5.2f}%",
            flush=True,
        )

    confirm_contrasts: list[dict[str, Any]] = []
    if selected_survivor is not None and selected_survivor in confirm_pp_full:
        for split_nm, pp_d in (("val200", confirm_pp_full), ("val_remainder", confirm_pp_rem)):
            for ref in ("M2", "M1", candidate_controls[selected_survivor]):
                if ref not in pp_d or ref == selected_survivor:
                    continue
                for mk in ("strict_ok", "js_ok"):
                    cids, vecs = D29.extract_aligned_metric_vectors(pp_d, [selected_survivor, ref], mk)
                    if not cids:
                        continue
                    b = C24.paired_cluster_bootstrap_delta(cids, vecs[selected_survivor], vecs[ref], n_resamples=2000, seed=30)
                    confirm_contrasts.append({
                        "split": split_nm, "arm": selected_survivor, "ref": ref, "metric": mk,
                        "mean_a": round(float(np.mean(vecs[selected_survivor])), 2), "mean_ref": round(float(np.mean(vecs[ref])), 2),
                        "delta": round(float(b["delta"]), 2), "ci_lo": round(float(b["ci_lo"]), 2), "ci_hi": round(float(b["ci_hi"]), 2),
                        "zero_excl": bool((b["ci_lo"] > 0.0) or (b["ci_hi"] < 0.0)),
                    })

    # Compute paired cluster bootstrap deltas vs M2 and M1 on val_screen for all trained arms!
    pp_scr = {a: screen_scores[a]["per_pair"] for a in trained_arms}
    pilot_contrasts = []
    for a in trained_arms:
        for ref in ("M2", "M1", "E5-Sham", "E-A-Const"):
            if ref not in pp_scr or a == ref:
                continue
            if ref == "E5-Sham" and a != "E5-Link":
                continue
            if ref == "E-A-Const" and a not in ("E-A-C2J", "E-A-J2C"):
                continue
            for mk in ("strict_ok", "js_ok", "suppress_group", "surface_group"):
                cids, vecs = D29.extract_aligned_metric_vectors(pp_scr, [a, ref], mk)
                if not cids:
                    continue
                b = C24.paired_cluster_bootstrap_delta(cids, vecs[a], vecs[ref], n_resamples=2000, seed=30)
                pilot_contrasts.append({
                    "arm": a, "ref": ref, "metric": mk,
                    "mean_a": round(float(np.mean(vecs[a])), 2), "mean_ref": round(float(np.mean(vecs[ref])), 2),
                    "delta": round(float(b["delta"]), 2), "ci_lo": round(float(b["ci_lo"]), 2), "ci_hi": round(float(b["ci_hi"]), 2),
                    "zero_excl": bool((b["ci_lo"] > 0.0) or (b["ci_hi"] < 0.0)),
                })

    out_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_s": round(time.time() - t0, 1),
        "val_screen_n": len(val_screen),
        "val_remainder_n": len(val_rem),
        "trained_arms": trained_arms,
        "val_screen_scores": {a: screen_scores[a]["summary"] for a in trained_arms},
        "gate_evaluations": gate_evals,
        "selected_survivor": selected_survivor,
        "pilot_contrasts_val_screen": pilot_contrasts,
        "val200_confirmation": val200_confirm,
        "val200_confirm_contrasts": confirm_contrasts,
    }
    C25.write_json(ROOT / w30_proto["paths"]["results_dir"] / "pilots_eval_and_confirm.json", out_payload)
    print(f"W30_DECODE_SELECT_DONE in {out_payload['elapsed_s']}s | survivor={selected_survivor}", flush=True)


def run_check_e5_l16_gate(w30_proto: dict[str, Any]) -> int:
    """§6 Gate 1: Verify L16 has credible policy-specific information/use in BOTH E1 and E2 before launching E5-Link!
    Returns 0 (PASS -> run E5-Link) or 42 (STOP -> skip E5, report tap-alignment mismatch or weak L16)."""
    res_dir = ROOT / w30_proto["paths"]["results_dir"]
    e1 = json.loads((res_dir / "e1_layer_probe.json").read_text(encoding="utf-8"))
    e2 = json.loads((res_dir / "e2_frozen_patch.json").read_text(encoding="utf-8"))
    e1_ok = bool((e1.get("e1_l16_gate") or {}).get("l16_policy_signal_present", False))

    by_t = {c["tag"]: c["summary"] for c in e2.get("conditions", [])}
    l16_checks = []
    for m_tag, w_tag, base_tag in (
        ("A1-J_to_A1__L16__matched", "A1-J_to_A1__L16__wrong_policy", "host_A1__unpatched"),
        ("A2-J_to_A1-J__L16__matched", "A2-J_to_A1-J__L16__wrong_policy", "host_A1-J__unpatched"),
        ("A2-J_to_A2__L16__matched", "A2-J_to_A2__L16__wrong_policy", "host_A2__unpatched"),
    ):
        if m_tag in by_t and w_tag in by_t and base_tag in by_t:
            ms, ws, bs = by_t[m_tag], by_t[w_tag], by_t[base_tag]
            l16_checks.append({
                "pair": m_tag,
                "d_strict_vs_wp": round(ms["strict_paired_pct"] - ws["strict_paired_pct"], 2),
                "d_js_vs_wp": round(ms["joint_sel_pct"] - ws["joint_sel_pct"], 2),
                "d_strict_vs_host": round(ms["strict_paired_pct"] - bs["strict_paired_pct"], 2),
                "d_js_vs_host": round(ms["joint_sel_pct"] - bs["joint_sel_pct"], 2),
            })
    # Pass E2 L16 check if at least one L16 intervention shows positive policy specificity (matched > wrong_policy by >= +3pp on Strict or JS)
    # AND at least one L16 intervention improves over unpatched host on Strict or JS (>= +0.5pp)
    e2_l16_policy_specific = any((c["d_strict_vs_wp"] >= 3.0 or c["d_js_vs_wp"] >= 3.0) for c in l16_checks)
    e2_l16_any_gain = any((c["d_strict_vs_host"] >= 0.5 or c["d_js_vs_host"] >= 0.5) for c in l16_checks)
    go = bool(e1_ok and e2_l16_policy_specific and e2_l16_any_gain)
    verdict = {
        "e1_l16_signal_present": e1_ok,
        "e2_l16_policy_specific": e2_l16_policy_specific,
        "e2_l16_any_gain_over_host": e2_l16_any_gain,
        "l16_checks": l16_checks,
        "e5_gate_go": go,
    }
    C25.write_json(res_dir / "e5_gate_decision.json", verdict)
    print(f"[W30 E5 L16 GATE] go={go} | {json.dumps(verdict)}", flush=True)
    return 0 if go else 42


def run_check_e5_sham_gate(w30_proto: dict[str, Any], w25_proto: dict[str, Any]) -> int:
    """§6 Gate 2: Quick vLLM decode of M2 and E5-Link on val_screen; launch E5-Sham ONLY if E5-Link
    improves Strict or JS vs M2 by >= +1.0 pp (directional promise without collapse)."""
    sub = A30.ensure_subsets_manifest(w30_proto, w25_proto)
    screen_set = set(sub["val_screen_ids"])
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_screen = [r for r in ql_tv["val"] if r["id"] in screen_set]
    tok = AutoTokenizer.from_pretrained(w30_proto["backbone"]["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    san_dir = ROOT / w30_proto["paths"]["runs_dir"] / "sanitized"
    san_dir.mkdir(parents=True, exist_ok=True)
    sc = {}
    for arm in ("M2", "E5-Link"):
        po, pr = _vllm_decode_pilot_arm(w30_proto, w25_proto, arm, val_screen, "val_screen", tok, san_dir, force=False)
        sc[arm] = D29.score_quasileak_extended(val_screen, E15.load_preds(po), E15.load_preds(pr), n_boot=500, seed=30)["summary"]
    d_st = round(sc["E5-Link"]["strict_paired_pct"] - sc["M2"]["strict_paired_pct"], 2)
    d_js = round(sc["E5-Link"]["joint_sel_pct"] - sc["M2"]["joint_sel_pct"], 2)
    run_sham = bool((d_st >= 1.0 and d_js >= -3.0) or (d_js >= 1.0 and d_st >= -3.0))
    res_dir = ROOT / w30_proto["paths"]["results_dir"]
    gd = json.loads((res_dir / "e5_gate_decision.json").read_text(encoding="utf-8")) if (res_dir / "e5_gate_decision.json").exists() else {}
    gd["e5_link_vs_m2_screen"] = {"d_strict_pp": d_st, "d_js_pp": d_js, "run_sham": run_sham}
    C25.write_json(res_dir / "e5_gate_decision.json", gd)
    print(f"[W30 E5 SHAM GATE] E5-Link vs M2: dStrict={d_st:+.2f} pp, dJS={d_js:+.2f} pp -> run_sham={run_sham}", flush=True)
    return 0 if run_sham else 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train_pilot", "e2_frozen_patch", "e2_mini_controls", "decode_and_select", "check_e5_l16_gate", "check_e5_sham_gate"])
    ap.add_argument("--arms", default="M1,M2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device1", default="cuda:1")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    w30_proto = A30.load_w30_protocol()
    w25_proto = C25.load_protocol()

    if args.mode == "train_pilot":
        bb = w30_proto["backbone"]
        tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        pad_id = int(tok.pad_token_id)
        units = _prepare_pilot_units(w30_proto, w25_proto, tok)
        for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
            train_one_pilot_arm(w30_proto, w25_proto, arm, units, tok, pad_id, args.device, force=args.force)
        print(f"W30_TRAIN_PILOTS_DONE ({args.arms})", flush=True)
    elif args.mode == "e2_frozen_patch":
        run_e2_frozen_patch(w30_proto, w25_proto, args.device, force=args.force)
    elif args.mode == "e2_mini_controls":
        run_e2_mini_controls(w30_proto, w25_proto, args.device, args.device1, force=args.force)
    elif args.mode == "decode_and_select":
        run_decode_and_select(w30_proto, w25_proto, force=args.force)
    elif args.mode == "check_e5_l16_gate":
        sys.exit(run_check_e5_l16_gate(w30_proto))
    elif args.mode == "check_e5_sham_gate":
        sys.exit(run_check_e5_sham_gate(w30_proto, w25_proto))


if __name__ == "__main__":
    main()
