"""Week 32 — Latent-Mask Causal Non-Interference (LMC) Core Architecture & Losses.

Fixes every verified failure mode of Week 32 CPG v1 while unifying W31 #1 CNI-Idem:
  1. Prefill-Only L16 Hidden-State Policy Masking (~1.86M extra params, 0 ms per-token decode overhead):
       h_tilde_{16, i} = (1 - a_{i,H}) * h_{16, i} + a_{i,H} * e_hide + a_{i,K} * delta_keep
     - Physically erases forbidden span representations BEFORE entering L17..L32 (impossible for L17..L32
       to ignore, unlike CPG v1's 3-d output gate input).
     - Preserves rare KEEP entity identities verbatim ((1 - a_{i,H}) = 1) plus a zero-initialized permission
       tag delta_keep, and leaves OTHER background tokens at exact identity (h_tilde == h_16).
     - Strict NO-OP on KV-cached decode steps (seq_len == 1) -> full batched HF generate(bs=8) at 160+ tok/s,
       and native BPE punctuation/fluency/non-repetition from L17..L32 + LM head!
  2. Calibrated Source Policy Supervision (`L_src-cal`):
     - Replaces CPG v1's 1/3:1/3:1/3 class-balanced CE (which inflated HIDE prior 26x over OTHER) with
       standard token-weighted CE using mild calibrated class weights (w_K=2.0, w_H=2.5, w_O=1.0),
       paired with end-to-end Bal-SFT gradients through (1 - a_{i,H}) * h_{16, i} and L_trans (0.15).
  3. Full LMC (`LMC-Full`):
     - Adds proven W31 #1 CNI-Idem decoder-stream Non-Interference (JS-NI + Lat-NI over L20/24/28/32 + Idem)
       differentiated straight through L17..L32 into h_tilde_{16}, e_hide, delta_keep, and a_i — closing
       CNI-Idem's train-inference gap and scrubbing residual L1..L15 downstream context echoes!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w32_cpg as CPG  # noqa: E402
from w32_data_and_actions import (  # noqa: E402
    IGNORE_INDEX,
    SRC_HIDE,
    SRC_KEEP,
    SRC_OTHER,
)


def init_e_hide_from_model(
    llm: nn.Module,
    tok,
    primary_layer: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Compute mean L{primary_layer} hidden vector of `[REDACTED]` tokens on the pretrained backbone.
    Places `e_hide` directly on the backbone's L16 manifold so early hiding causes zero OOD activation shock.
    """
    sample = "Document:\nThe person [REDACTED] works at [REDACTED] in [REDACTED] and contacted [REDACTED]."
    enc = tok(sample, return_offsets_mapping=True, add_special_tokens=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]

    # Locate all char spans of "[REDACTED]"
    target = "[REDACTED]"
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        idx = sample.find(target, pos)
        if idx < 0:
            break
        spans.append((idx, idx + len(target)))
        pos = idx + len(target)

    red_tok_indices: list[int] = []
    for i, (a, b) in enumerate(offs):
        if b > a and any(min(int(b), sb) > max(int(a), sa) for sa, sb in spans):
            red_tok_indices.append(i)

    captured: dict[str, torch.Tensor] = {}
    layer_mod = W28.get_transformer_layers(llm)[int(primary_layer) - 1]

    def _cap_hook(_mod, _inp, out):
        captured["h"] = W28._unwrap_text_hidden(out).detach()
        return out

    hnd = layer_mod.register_forward_hook(_cap_hook)
    was_training = llm.training
    llm.eval()
    try:
        with torch.no_grad():
            ii = torch.tensor([ids], dtype=torch.long, device=device)
            am = torch.ones_like(ii)
            llm(input_ids=ii, attention_mask=am, use_cache=False)
    finally:
        hnd.remove()
        if was_training:
            llm.train()

    h = captured["h"][0].float()  # [T, D]
    if red_tok_indices:
        vec = h[red_tok_indices].mean(dim=0)
    else:
        vec = h.mean(dim=0)
    return vec.detach().clone().to(device=device, dtype=torch.float32)


class LMCSourceHead(nn.Module):
    """Lightweight prefill-only bidirectional document policy head + latent mask vectors (~1.86M params)."""

    def __init__(
        self,
        hidden_dim: int,
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.0,
        init_other_bias: float = 2.5,
        mask_gate_tau: float = 0.0,
        mask_gate_temp: float = 10.0,
        mask_mode: str = "linear",
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.src_proj_dim = int(src_proj_dim)
        self.src_heads = int(src_heads)
        self.src_ffn_dim = int(src_ffn_dim)
        self.src_dropout = float(src_dropout)
        self.mask_gate_tau = float(mask_gate_tau)
        self.mask_gate_temp = float(mask_gate_temp)
        self.mask_mode = str(mask_mode)

        self.src_proj = nn.Linear(self.hidden_dim, self.src_proj_dim)
        self.src_block = nn.TransformerEncoderLayer(
            d_model=self.src_proj_dim,
            nhead=self.src_heads,
            dim_feedforward=self.src_ffn_dim,
            dropout=self.src_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.src_cls = nn.Linear(self.src_proj_dim, 3)

        # Near-identity initialization: a_O ≈ 0.987, a_K ≈ 0.0066, a_H ≈ 0.0066
        with torch.no_grad():
            self.src_cls.weight.mul_(0.1)
            self.src_cls.bias.copy_(
                torch.tensor([-float(init_other_bias), -float(init_other_bias), float(init_other_bias)])
            )

        # Learned latent erasure vector & zero-initialized KEEP permission tag
        self.e_hide = nn.Parameter(torch.randn(self.hidden_dim, dtype=torch.float32) * 0.02)
        self.delta_keep = nn.Parameter(torch.zeros(self.hidden_dim, dtype=torch.float32))

    def set_e_hide_init(self, vec: torch.Tensor) -> None:
        with torch.no_grad():
            self.e_hide.copy_(vec.to(device=self.e_hide.device, dtype=self.e_hide.dtype))

    def set_prior_bias(self, counts: tuple[int, int, int]) -> list[float]:
        """Initialize `src_cls.bias` to training empirical log-prior log(pi_K, pi_H, pi_O).
        Eliminates step-1 loss spikes when class priors shift across benchmarks (e.g. RB vs QL/PEEP).
        """
        tot = max(1.0, float(sum(int(c) for c in counts)))
        probs = [max(1e-3, float(int(c)) / tot) for c in counts]
        s = sum(probs)
        log_p = [math.log(p / s) for p in probs]
        with torch.no_grad():
            self.src_cls.bias.copy_(
                torch.tensor(log_p, dtype=self.src_cls.bias.dtype, device=self.src_cls.bias.device)
            )
        return [round(p / s, 4) for p in probs]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_source(self, h_doc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode document-only hidden states `[N_doc, D]` -> `(a_logits [N_doc, 3], a_probs [N_doc, 3])` in FP32."""
        if h_doc.shape[0] == 0:
            z = h_doc.new_zeros((0, 3), dtype=torch.float32)
            return z, z
        x = self.src_proj(h_doc.float()).unsqueeze(0)  # [1, N_doc, 256]
        z = self.src_block(x).squeeze(0)               # [N_doc, 256]
        a_logits = self.src_cls(z)                     # [N_doc, 3]
        a_probs = F.softmax(a_logits, dim=-1)          # [N_doc, 3]
        return a_logits, a_probs

    def apply_latent_mask(self, h_doc: torch.Tensor, a_probs: torch.Tensor) -> torch.Tensor:
        """Compute masked document hidden states:
          - `margin` (parameter-free): m_h = a_H * ReLU(a_H - a_K), m_k = a_K * ReLU(a_K - a_H)
            Exact zero erasure whenever a_K >= a_H (mixed clauses / KEEP spans), smooth polynomial
            erasure on confident HIDE spans, zero extra hyperparameters.
          - `linear` (or `tau > 0` sigmoid gate): legacy modes for exact reproducibility.
        """
        if h_doc.shape[0] == 0:
            return h_doc
        h_f = h_doc.float()
        a_k = a_probs[:, SRC_KEEP : SRC_KEEP + 1]   # [N_doc, 1]
        a_h = a_probs[:, SRC_HIDE : SRC_HIDE + 1]   # [N_doc, 1]
        if self.mask_mode == "signed":
            # Signed policy margin delta = a_H - a_K in [-1, +1]:
            #   erasure = ReLU(a_H - a_K)   (full linear erasure on HIDE, exact 0 whenever a_K >= a_H)
            #   keep    = ReLU(a_K - a_H)   (mutually exclusive KEEP permission tag)
            m_h = F.relu(a_h - a_k)
            m_k = F.relu(a_k - a_h)
        elif self.mask_mode == "margin":
            m_h = a_h * F.relu(a_h - a_k)
            m_k = a_k * F.relu(a_k - a_h)
        elif self.mask_gate_tau > 0.0:
            m_h = a_h * torch.sigmoid(self.mask_gate_temp * (a_h - self.mask_gate_tau))
            m_k = a_k
        else:
            m_h = a_h
            m_k = a_k
        e_h = self.e_hide.to(device=h_f.device, dtype=torch.float32).unsqueeze(0)
        d_k = self.delta_keep.to(device=h_f.device, dtype=torch.float32).unsqueeze(0)
        h_tilde = (1.0 - m_h) * h_f + m_h * e_h + m_k * d_k
        return h_tilde.to(dtype=h_doc.dtype)


def compute_calibrated_src_loss(
    a_logits: torch.Tensor,
    src_labels: torch.Tensor,
    class_weights: tuple[float, float, float] = (2.0, 2.5, 1.0),
) -> dict[str, Any]:
    """Calibrated token-weighted cross-entropy over `{KEEP=0, HIDE=1, OTHER=2}`, ignoring `-100`.
    Avoids the ~26x HIDE prior inflation of 1/3:1/3:1/3 class-balanced CE.
    """
    zero = a_logits.sum() * 0.0
    if a_logits.shape[0] == 0:
        return {"loss": zero, "active": False, "n_valid": 0}
    valid = (src_labels != IGNORE_INDEX)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return {"loss": zero, "active": False, "n_valid": 0}

    lv = a_logits[valid].float()
    yv = src_labels[valid]
    w_tbl = torch.tensor(class_weights, dtype=torch.float32, device=lv.device)
    tok_w = w_tbl[yv]
    per_tok = F.cross_entropy(lv, yv, reduction="none")
    loss = (per_tok * tok_w).sum() / tok_w.sum().clamp(min=1e-6)
    return {"loss": loss, "active": True, "n_valid": n_valid}


def _group_bal_mean(per_tok: torch.Tensor, v: dict[str, Any], alpha_edit: float = 1.5, alpha_keep: float = 1.5) -> torch.Tensor:
    """Decision-stratified mean over Copy / Edit / Keep regimes (exact W26/W31 coefficients)."""
    dev = per_tok.device
    cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=dev)
    ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=dev)
    kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=dev)
    num = per_tok.new_zeros(())
    den = 0.0
    cs = float(cw.sum().item())
    es = float(ew.sum().item())
    ks = float(kw.sum().item())
    if cs > 0.0:
        num = num + (per_tok * cw).sum() / cw.sum().clamp(min=1e-6)
        den += 1.0
    if es > 0.0:
        num = num + float(alpha_edit) * ((per_tok * ew).sum() / ew.sum().clamp(min=1e-6))
        den += float(alpha_edit)
    if ks > 0.0:
        num = num + float(alpha_keep) * ((per_tok * kw).sum() / kw.sum().clamp(min=1e-6))
        den += float(alpha_keep)
    return num / max(1e-6, den)


def build_oracle_prefix_ids(tok, pr: dict[str, Any], view: dict[str, Any], max_pre: int) -> list[int] | None:
    """Build exact CNI-Idem oracle prefix `(p, x_orac)` where `x_orac = y_edit`.
    Returns None when `y_edit == text` (no forbidden spans -> oracle identical to real prefix) or exceeds `max_pre`.
    """
    if view.get("y_edit") == view.get("text"):
        return None
    user_content = pr["internal_user_template"].format(policy=view["policy"], document=view["y_edit"])
    msgs = [
        {"role": "system", "content": pr["internal_system_prompt"]},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
    if len(ids) > max_pre:
        return None
    return ids


class LMCModelWrapper(nn.Module):
    """Wraps any PEFT or merged HF causal LM with prefill-only L{primary_layer} hidden-state masking
    and optional upper-layer decoder capture (`lat_layers` strictly > `primary_layer`) for CNI-Idem.
    """

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        lat_layers: list[int] | None = None,
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.0,
        init_other_bias: float = 2.5,
        mask_gate_tau: float = 0.0,
        mask_gate_temp: float = 10.0,
        mask_mode: str = "linear",
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.lat_layers = sorted(int(L) for L in (lat_layers or []) if int(L) > self.primary_layer)
        self.head = LMCSourceHead(
            hidden_dim=self.hidden_dim,
            src_proj_dim=src_proj_dim,
            src_heads=src_heads,
            src_ffn_dim=src_ffn_dim,
            src_dropout=src_dropout,
            init_other_bias=init_other_bias,
            mask_gate_tau=mask_gate_tau,
            mask_gate_temp=mask_gate_temp,
            mask_mode=mask_mode,
        )

        # Runtime hook state (strictly reset after every forward/generate call)
        self._mask_mode: str = "bypass"  # {"train_mask", "oracle_off", "infer_mask", "bypass"}
        self._active_doc_positions: list[list[int]] = []
        self._infer_prefill_pending: bool = False
        self._infer_shuffle_seed: int | None = None
        self._infer_item_seeds: list[int] = []
        self._last_a_logits: list[torch.Tensor] = []
        self._last_a_probs: list[torch.Tensor] = []
        self._last_mask_stats: list[dict[str, Any]] = []

        self._capture_lat_active: bool = False
        self._captured_lat: dict[int, torch.Tensor] = {}

        t_layers = W28.get_transformer_layers(self.llm)
        # Ensure primary_layer itself is NOT re-executed inside checkpoint backward recomputation
        # (other 31 layers stay checkpointed; costs <0.2 GB VRAM and guarantees exact single-call hook autograd!)
        if hasattr(t_layers[self.primary_layer - 1], "gradient_checkpointing"):
            t_layers[self.primary_layer - 1].gradient_checkpointing = False
        self._mid_hook = t_layers[self.primary_layer - 1].register_forward_hook(self._on_mid_layer)
        self._lat_hooks = []
        for L in self.lat_layers:
            def _mk(lid: int):
                def _hk(_mod, _inp, out):
                    if self._capture_lat_active:
                        self._captured_lat[lid] = W28._unwrap_text_hidden(out)
                    return out
                return _hk
            self._lat_hooks.append(t_layers[L - 1].register_forward_hook(_mk(L)))

    def _on_mid_layer(self, _mod, _inp, out):
        mode = self._mask_mode
        if mode in ("bypass", "oracle_off"):
            return out

        h = W28._unwrap_text_hidden(out)
        if mode == "infer_mask":
            # Execute EXACTLY ONCE on prefill (`seq_len > 1`), strict NO-OP on decode steps (`seq_len == 1`)!
            if (not self._infer_prefill_pending) or h.shape[1] <= 1:
                return out
            self._infer_prefill_pending = False

        B = h.shape[0]
        if len(self._active_doc_positions) != B:
            return out

        # Functional clone — NEVER mutate autograd tensor in-place (100% safe with gradient checkpointing!)
        h_out = h.clone()
        a_logits_list: list[torch.Tensor] = []
        a_probs_list: list[torch.Tensor] = []
        stats_list: list[dict[str, Any]] = []
        head_dev = next(self.head.parameters()).device

        for b in range(B):
            pos = self._active_doc_positions[b]
            if not pos:
                empty = h.new_zeros((0, 3), dtype=torch.float32, device=head_dev)
                a_logits_list.append(empty)
                a_probs_list.append(empty)
                stats_list.append({
                    "n_doc": 0, "mean_a_K": 0.0, "mean_a_H": 0.0, "mean_a_O": 1.0,
                    "n_aH_gt_05": 0, "n_aK_gt_05": 0, "frac_aH_gt_05": 0.0,
                })
                continue

            pos_t = torch.tensor(pos, dtype=torch.long, device=h.device)
            h_doc = h[b, pos_t].to(head_dev)  # [N_doc, D]
            a_logits, a_probs = self.head.encode_source(h_doc)

            a_probs_apply = a_probs
            if mode == "infer_mask" and self._infer_shuffle_seed is not None and len(pos) > 1:
                # Deterministic within-document row permutation of a_i (causal ablation!)
                item_seed = self._infer_item_seeds[b] if b < len(self._infer_item_seeds) else b
                rng = np.random.default_rng(int(self._infer_shuffle_seed) * 100003 + int(item_seed) * 997 + len(pos))
                perm_np = rng.permutation(len(pos))
                if np.array_equal(perm_np, np.arange(len(pos))):
                    perm_np = np.roll(perm_np, 1)
                perm = torch.tensor(perm_np, dtype=torch.long, device=a_probs.device)
                a_probs_apply = a_probs[perm]

            h_tilde = self.head.apply_latent_mask(h_doc, a_probs_apply)
            h_out[b, pos_t] = h_tilde.to(device=h.device, dtype=h.dtype)

            a_logits_list.append(a_logits)
            a_probs_list.append(a_probs_apply)
            with torch.no_grad():
                ak = a_probs_apply[:, SRC_KEEP]
                ah = a_probs_apply[:, SRC_HIDE]
                ao = a_probs_apply[:, SRC_OTHER]
                n_h = int((ah > 0.5).sum().item())
                n_k = int((ak > 0.5).sum().item())
                stats_list.append({
                    "n_doc": len(pos),
                    "mean_a_K": round(float(ak.mean().item()), 4),
                    "mean_a_H": round(float(ah.mean().item()), 4),
                    "mean_a_O": round(float(ao.mean().item()), 4),
                    "n_aH_gt_05": n_h,
                    "n_aK_gt_05": n_k,
                    "frac_aH_gt_05": round(float(n_h) / float(len(pos)), 4),
                })

        self._last_a_logits = a_logits_list
        self._last_a_probs = a_probs_list
        self._last_mask_stats = stats_list

        if isinstance(out, tuple):
            return (h_out,) + out[1:]
        return h_out

    def remove_hooks(self) -> None:
        if self._mid_hook is not None:
            self._mid_hook.remove()
            self._mid_hook = None
        for h in self._lat_hooks:
            h.remove()
        self._lat_hooks = []

    def get_init_state_dict(self) -> dict[str, torch.Tensor]:
        """Exact trainable LoRA + LMCSourceHead tensors for init_hash parity across arms."""
        sd: dict[str, torch.Tensor] = {}
        for k, p in self.llm.named_parameters():
            if p.requires_grad:
                sd[f"lora.{k}"] = p.detach().cpu()
        for k, v in self.head.state_dict().items():
            sd[f"lmc_head.{k}"] = v.detach().cpu()
        return sd

    def save_lmc_head(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "primary_layer": self.primary_layer,
            "hidden_dim": self.hidden_dim,
            "lat_layers": self.lat_layers,
            "head_cfg": {
                "src_proj_dim": self.head.src_proj_dim,
                "src_heads": self.head.src_heads,
                "src_ffn_dim": self.head.src_ffn_dim,
                "src_dropout": self.head.src_dropout,
                "mask_gate_tau": self.head.mask_gate_tau,
                "mask_gate_temp": self.head.mask_gate_temp,
                "mask_mode": self.head.mask_mode,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load_lmc_head(self, path: Path, device: torch.device | str) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.head.load_state_dict(payload["state_dict"], strict=True)
        self.head.to(device)
        return payload

    def forward_oracle_pass(
        self,
        views: list[dict[str, Any]],
        orac_prefixes: dict[int, list[int]],
        pad_id: int,
        compute_idem: bool = True,
        need_logp: bool = True,
        need_lat: bool = True,
    ) -> dict[str, Any]:
        """Run CNI-Idem oracle pass `(p, x_orac, y*)` with L16 mask OFF (`mask_mode="oracle_off"`).
        Returns optional `loss_idem` (differentiable!) + detached BF16 `orac_logp` & `orac_h`.
        """
        orac_idx = sorted(orac_prefixes.keys())
        if not orac_idx:
            return {"loss_idem": None, "orac_logp": {}, "orac_h": {}, "n_orac": 0}

        emb_dev = next(self.llm.parameters()).device
        Bo = len(orac_idx)
        oseqs = [orac_prefixes[bi] + views[bi]["answer_ids"] for bi in orac_idx]
        oml = max(len(s) for s in oseqs)
        o_ii = torch.full((Bo, oml), int(pad_id), dtype=torch.long, device=emb_dev)
        o_am = torch.zeros((Bo, oml), dtype=torch.long, device=emb_dev)
        for oi, s in enumerate(oseqs):
            o_ii[oi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
            o_am[oi, : len(s)] = 1

        self._mask_mode = "oracle_off"
        self._capture_lat_active = bool(need_lat and self.lat_layers)
        self._captured_lat = {}

        ctx = torch.enable_grad() if compute_idem else torch.no_grad()
        orac_logp: dict[int, torch.Tensor] = {}
        orac_h: dict[int, dict[int, torch.Tensor]] = {}
        idem_losses: list[torch.Tensor] = []

        try:
            with ctx:
                o_logits = self.llm(input_ids=o_ii, attention_mask=o_am, use_cache=False).logits
                for oi, bi in enumerate(orac_idx):
                    v = views[bi]
                    oplen = len(orac_prefixes[bi])
                    alen = len(v["answer_ids"])
                    vl_o = o_logits[oi, oplen - 1 : oplen - 1 + alen, :].float()
                    if compute_idem:
                        tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl_o.device)
                        ce_o = F.cross_entropy(vl_o, tgt, reduction="none")
                        idem_losses.append(W29.compute_sft_view_loss(ce_o, v, use_bal=True))
                    with torch.no_grad():
                        if need_logp:
                            orac_logp[bi] = F.log_softmax(vl_o.detach(), dim=-1).to(torch.bfloat16)
                        if need_lat and self.lat_layers:
                            orac_h[bi] = {
                                L: self._captured_lat[L][oi, oplen - 1 : oplen - 1 + alen].detach().to(torch.bfloat16)
                                for L in self.lat_layers
                                if L in self._captured_lat
                            }
        finally:
            self._mask_mode = "bypass"
            self._capture_lat_active = False
            self._captured_lat = {}

        loss_idem = torch.stack(idem_losses).mean() if idem_losses else None
        return {"loss_idem": loss_idem, "orac_logp": orac_logp, "orac_h": orac_h, "n_orac": Bo}

    def forward_views_train(
        self,
        views: list[dict[str, Any]],
        pad_id: int,
        pair_align: dict[str, Any] | None = None,
        cpg_diff_valid: bool = False,
        class_weights: tuple[float, float, float] = (2.0, 2.5, 1.0),
        orac_logp: dict[int, torch.Tensor] | None = None,
        orac_h: dict[int, dict[int, torch.Tensor]] | None = None,
        lam_js: float = 0.0,
        lam_lat: float = 0.0,
        mask_active: bool = True,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run real forward pass with L16 hidden-state masking active and compute:
          - `l_sft`   : Exact W26/W31 `L_Bal-SFT(y* | h_tilde_16)`
          - `l_src`   : Calibrated token-weighted CE `L_src-cal(a, y)`
          - `l_trans` : Paired transformation loss `L_trans(a^A, a^B)`
          - `l_js`    : Optional chunked FP32 `D_JS(P_theta(. | h_tilde_16) || sg(P_theta(. | p, x_orac)))`
          - `l_lat`   : Optional `1 - cos(h_L(h_tilde_16), sg(h_L(p, x_orac)))` over `lat_layers`
        """
        B = len(views)
        emb_dev = next(self.llm.parameters()).device
        head_dev = next(self.head.parameters()).device
        orac_logp = orac_logp or {}
        orac_h = orac_h or {}

        seqs = [v["prefix_ids"] + v["answer_ids"] for v in views]
        max_l = max(len(s) for s in seqs)
        ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
        am = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
        for bi, s in enumerate(seqs):
            ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
            am[bi, : len(s)] = 1

        self._mask_mode = "train_mask" if mask_active else "bypass"
        self._active_doc_positions = [list(v["doc_tok_positions"]) for v in views]
        self._last_a_logits = []
        self._last_a_probs = []
        self._last_mask_stats = []
        self._capture_lat_active = bool(lam_lat > 0.0 and self.lat_layers and orac_h)
        self._captured_lat = {}

        try:
            logits = self.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            a_logits_list = list(self._last_a_logits)
            a_probs_list = list(self._last_a_probs)
            mask_stats = list(self._last_mask_stats)
            lat_caps = dict(self._captured_lat)
        finally:
            self._mask_mode = "bypass"
            self._active_doc_positions = []
            self._capture_lat_active = False
            self._captured_lat = {}

        sft_losses: list[torch.Tensor] = []
        src_losses: list[torch.Tensor] = []
        js_losses: list[torch.Tensor] = []
        lat_losses: list[torch.Tensor] = []
        diag_views: list[dict[str, Any]] = []

        for bi, v in enumerate(views):
            plen = len(v["prefix_ids"])
            alen = len(v["answer_ids"])
            vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
            tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
            ce = F.cross_entropy(vl, tgt, reduction="none")
            sft_losses.append(W29.compute_sft_view_loss(ce, v, use_bal=True))

            # Calibrated source policy supervision
            if mask_active and bi < len(a_logits_list):
                src_y = torch.tensor(v["src_labels"], dtype=torch.long, device=head_dev)
                sr = compute_calibrated_src_loss(a_logits_list[bi], src_y, class_weights=class_weights)
                src_losses.append(sr["loss"].to(vl.device))

            # Optional CNI-Idem JS-NI (chunked 256 toks in FP32 to cap peak VRAM!)
            if lam_js > 0.0 and bi in orac_logp:
                js_chunks = []
                for s0 in range(0, alen, 256):
                    s1 = min(alen, s0 + 256)
                    lp_r = F.log_softmax(vl[s0:s1], dim=-1)
                    p_r = lp_r.exp()
                    lp_o = orac_logp[bi][s0:s1].to(device=vl.device, dtype=torch.float32)
                    p_o = lp_o.exp()
                    log_m = torch.logaddexp(lp_r, lp_o) - math.log(2.0)
                    js_c = 0.5 * (p_r * (lp_r - log_m)).sum(dim=-1) + 0.5 * (p_o * (lp_o - log_m)).sum(dim=-1)
                    js_chunks.append(js_c)
                js_tok = torch.cat(js_chunks, dim=0)
                js_losses.append(_group_bal_mean(js_tok, v))

            # Optional CNI-Idem Lat-NI over decoder layers strictly above primary_layer
            if lam_lat > 0.0 and bi in orac_h and lat_caps:
                l_terms = []
                for L in self.lat_layers:
                    if L in lat_caps and L in orac_h[bi]:
                        hr_L = lat_caps[L][bi, plen - 1 : plen - 1 + alen].float()
                        ho_L = orac_h[bi][L].to(device=hr_L.device, dtype=torch.float32)
                        d_cos = 1.0 - F.cosine_similarity(hr_L, ho_L, dim=-1)
                        l_terms.append(_group_bal_mean(d_cos, v))
                if l_terms:
                    lat_losses.append(torch.stack(l_terms).mean().to(vl.device))

            if return_diagnostics and mask_active and bi < len(a_probs_list):
                diag_views.append({
                    "case_id": v["case_id"],
                    "a_probs": a_probs_list[bi].detach().cpu(),
                    "src_labels": list(v["src_labels"]),
                    "mask_stats": mask_stats[bi] if bi < len(mask_stats) else {},
                })

        l_sft = torch.stack(sft_losses).mean()
        if src_losses:
            l_src = torch.stack(src_losses).mean()
        else:
            l_src = l_sft * 0.0

        # Paired transformation loss L_trans (reusing exact W32 span-averaged L1 diff!)
        if mask_active and B == 2 and len(a_probs_list) == 2 and pair_align is not None:
            tr = CPG.compute_trans_loss_pair(
                a_probs_list[0], a_probs_list[1], pair_align.get("pair_trans_groups") or [], cpg_diff_valid
            )
            l_trans = tr["loss"].to(l_sft.device)
            trans_active = bool(tr["active"])
        else:
            l_trans = l_sft * 0.0
            trans_active = False

        l_js = torch.stack(js_losses).mean() if js_losses else None
        l_lat = torch.stack(lat_losses).mean() if lat_losses else None

        return {
            "l_sft": l_sft,
            "l_src": l_src,
            "l_trans": l_trans,
            "trans_active": trans_active,
            "l_js": l_js,
            "n_js": len(js_losses),
            "l_lat": l_lat,
            "n_lat": len(lat_losses),
            "mask_stats": mask_stats,
            "diag_views": diag_views,
        }

    @torch.no_grad()
    def generate_lmc_batched(
        self,
        prefixes: list[list[int]],
        doc_positions_list: list[list[int]],
        budgets: list[int],
        eos_ids: set[int],
        pad_id: int,
        device: str | torch.device,
        batch_size: int = 8,
        bypass_mask: bool = False,
        shuffle_mask_seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Ultra-fast length-sorted left-padded batched greedy decoding with prefill-only L16 hidden masking!
        Strictly shifts `doc_positions` by each item's left-padding offset `max_p - len(prefix_i)` so
        padding tokens are NEVER fed into `LMCSourceHead` and `bs>1` matches `bs=1` bit-for-bit!
        """
        n = len(prefixes)
        results: list[dict[str, Any] | None] = [None] * n
        order = sorted(range(n), key=lambda i: len(prefixes[i]))
        eos_list = sorted(eos_ids)

        for start in range(0, n, int(batch_size)):
            idxs = order[start : start + int(batch_size)]
            max_p = max(len(prefixes[i]) for i in idxs)
            max_b = max(budgets[i] for i in idxs)
            B = len(idxs)

            ii = torch.full((B, max_p), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((B, max_p), dtype=torch.long, device=device)
            shifted_doc_pos: list[list[int]] = []
            for bi, orig_i in enumerate(idxs):
                p = prefixes[orig_i]
                L = len(p)
                pad_shift = max_p - L
                ii[bi, pad_shift:] = torch.tensor(p, dtype=torch.long, device=device)
                am[bi, pad_shift:] = 1
                shifted_doc_pos.append([int(pos) + pad_shift for pos in doc_positions_list[orig_i]])

            self._mask_mode = "bypass" if bypass_mask else "infer_mask"
            self._active_doc_positions = shifted_doc_pos
            self._infer_prefill_pending = not bypass_mask
            self._infer_shuffle_seed = shuffle_mask_seed
            self._infer_item_seeds = list(idxs)
            self._last_mask_stats = []

            try:
                out_ids = self.llm.generate(
                    input_ids=ii,
                    attention_mask=am,
                    max_new_tokens=int(max_b),
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    eos_token_id=eos_list,
                    pad_token_id=int(pad_id),
                    use_cache=True,
                )
                batch_stats = list(self._last_mask_stats)
            finally:
                self._mask_mode = "bypass"
                self._active_doc_positions = []
                self._infer_prefill_pending = False
                self._infer_shuffle_seed = None
                self._infer_item_seeds = []

            gen_block = out_ids[:, max_p:].tolist()
            for bi, orig_i in enumerate(idxs):
                bud = int(budgets[orig_i])
                raw_seq = gen_block[bi]
                gen: list[int] = []
                hit_eos = False
                for tid in raw_seq[:bud]:
                    if int(tid) in eos_ids:
                        hit_eos = True
                        break
                    gen.append(int(tid))
                if not hit_eos and len(raw_seq) > bud and int(raw_seq[bud]) in eos_ids:
                    hit_eos = True
                results[orig_i] = {
                    "generated_ids": gen,
                    "n_gen_tokens": len(gen),
                    "truncated": (not hit_eos) and (len(gen) >= bud),
                    "hit_eos": hit_eos,
                    "mask_stats": batch_stats[bi] if bi < len(batch_stats) else None,
                }

        return [r for r in results if r is not None]

    @torch.no_grad()
    def generate_lmc_single(
        self,
        prefix_ids: list[int],
        doc_positions: list[int],
        eos_ids: set[int],
        pad_id: int,
        max_new_tokens: int,
        device: str | torch.device,
        bypass_mask: bool = False,
        shuffle_mask_seed: int | None = None,
        item_seed: int = 0,
    ) -> dict[str, Any]:
        """Single-item helper (used in Phase 0 bit-exact bs=1 vs bs>1 verification)."""
        ii = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        am = torch.ones_like(ii)
        self._mask_mode = "bypass" if bypass_mask else "infer_mask"
        self._active_doc_positions = [list(doc_positions)]
        self._infer_prefill_pending = not bypass_mask
        self._infer_shuffle_seed = shuffle_mask_seed
        self._infer_item_seeds = [int(item_seed)]
        self._last_mask_stats = []
        try:
            out_ids = self.llm.generate(
                input_ids=ii,
                attention_mask=am,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                eos_token_id=sorted(eos_ids),
                pad_token_id=int(pad_id),
                use_cache=True,
            )
            stats = self._last_mask_stats[0] if self._last_mask_stats else None
        finally:
            self._mask_mode = "bypass"
            self._active_doc_positions = []
            self._infer_prefill_pending = False
            self._infer_shuffle_seed = None
            self._infer_item_seeds = []

        raw_seq = out_ids[0, len(prefix_ids) :].tolist()
        gen: list[int] = []
        hit_eos = False
        for tid in raw_seq[: int(max_new_tokens)]:
            if int(tid) in eos_ids:
                hit_eos = True
                break
            gen.append(int(tid))
        return {
            "generated_ids": gen,
            "n_gen_tokens": len(gen),
            "truncated": (not hit_eos) and (len(gen) >= int(max_new_tokens)),
            "hit_eos": hit_eos,
            "mask_stats": stats,
        }
