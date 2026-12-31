"""Week 33 — Frozen 1-Vector LMC Core Module with Strictly Decoupled Head / Residual-Mask Switches
and Multi-Architecture Support (`llama8b`, `qwen35_9b`, `qwen4_35b` 4-stream Hyper-Connections).

Critical Week 33 engineering guarantees (Plan §§2 & 4):
  1. Decouples `compute_head` (forward-pass source head probability computation & gradient flow into
     `src_head` + lower LoRA) from `apply_mask` (modifying the middle-layer residual stream).
     - Arms `A2` and `A3` run with `compute_head=True, apply_mask=False`: the middle-layer residual
       stream is returned BIT-FOR-BIT UNTOUCHED in both training and decoding, while `L_src` (A2/A3)
       and `L_trans` (A3) remain differentiable into both `LMCSourceHead` and lower LoRA layers.
  2. Supports exact `freeze_delta_keep=True` (default champion `O` & all Table 2A arms + `M-Linear`):
     `delta_keep` is exact zero (`requires_grad=False`) and excluded from all optimizer param groups.
  3. Supports all Table 2B mask modes:
       - `signed`      : m_h = ReLU(a_H - a_K), m_k = ReLU(a_K - a_H) (0 when freeze_delta_keep=True)
       - `linear`      : m_h = a_H,             m_k = a_K             (0 when freeze_delta_keep=True)
       - `hard_latent` : m_h = 1[a_H > a_K],    m_k = 0               (inference-only diagnostic on O)
  4. Supports `use_bal_sft=True` (`L_Bal-SFT`) and `use_bal_sft=False` (exact valid target-token mean CE
     for `P0` and `A6`).
  5. Architecture-agnostic 3D `[B, T, D]` and 4D `[B, T, S, d_s]` Hyper-Connection round-trip handling
     and multi-GPU device placement (`emb_dev`, `layer_dev`, `logits.device`) for `qwen4_35b`.
  6. Deterministic within-document `shuffle_mask` strictly over valid document positions (never padding),
     preserving exact mask value multiset / histogram for seeds 31, 32, 33.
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
import w32_lmc as LMC32  # noqa: E402
from w32_data_and_actions import (  # noqa: E402
    IGNORE_INDEX,
    SRC_HIDE,
    SRC_KEEP,
    SRC_OTHER,
)


def flatten_text_hidden(h: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...] | None]:
    """Flatten 4D Hyper-Connection state `[B, T, S, d_s]` -> `[B, T, S*d_s]`, leaving 3D `[B, T, D]` untouched."""
    if h.dim() == 3:
        return h, None
    if h.dim() == 4:
        B, T, S, ds = h.shape
        return h.reshape(B, T, S * ds), (B, T, S, ds)
    raise ValueError(f"Unsupported middle-layer hidden tensor shape: {tuple(h.shape)}")


def unflatten_text_hidden(h_flat: torch.Tensor, orig_4d_shape: tuple[int, ...] | None) -> torch.Tensor:
    if orig_4d_shape is None:
        return h_flat
    return h_flat.reshape(orig_4d_shape)


def get_model_embed_device(llm: nn.Module) -> torch.device:
    m = llm
    if hasattr(m, "get_input_embeddings") and m.get_input_embeddings() is not None:
        try:
            return next(m.get_input_embeddings().parameters()).device
        except StopIteration:
            pass
    return next(llm.parameters()).device


def get_layer_device(llm: nn.Module, primary_layer: int) -> torch.device:
    lyr = W28.get_transformer_layers(llm)[int(primary_layer) - 1]
    try:
        return next(lyr.parameters()).device
    except StopIteration:
        return get_model_embed_device(llm)


def init_e_hide_from_model_universal(
    llm: nn.Module,
    tok,
    primary_layer: int,
) -> torch.Tensor:
    """Compute mean L{primary_layer} hidden vector of `[REDACTED]` tokens on any single-GPU or
    multi-GPU (`device_map="balanced"`) pretrained backbone, handling both 3D and 4D HC states."""
    sample = "Document:\nThe person [REDACTED] works at [REDACTED] in [REDACTED] and contacted [REDACTED]."
    enc = tok(sample, return_offsets_mapping=True, add_special_tokens=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]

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
    emb_dev = get_model_embed_device(llm)
    lyr_dev = get_layer_device(llm, primary_layer)

    def _cap_hook(_mod, _inp, out):
        h_raw = W28._unwrap_text_hidden(out).detach()
        h_flat, _ = flatten_text_hidden(h_raw)
        captured["h"] = h_flat
        return out

    hnd = layer_mod.register_forward_hook(_cap_hook)
    was_training = llm.training
    llm.eval()
    try:
        with torch.no_grad():
            ii = torch.tensor([ids], dtype=torch.long, device=emb_dev)
            am = torch.ones_like(ii)
            llm(input_ids=ii, attention_mask=am, use_cache=False)
    finally:
        hnd.remove()
        if was_training:
            llm.train()

    h = captured["h"][0].float()  # [T, D]
    vec = h[red_tok_indices].mean(dim=0) if red_tok_indices else h.mean(dim=0)
    return vec.detach().clone().to(device=lyr_dev, dtype=torch.float32)


class W33LMCSourceHead(nn.Module):
    """Exact W32/W33 bidirectional document source policy head + latent mask vectors.
    Compatible with W32 `lmc_head.pt` state_dicts (`src_proj`, `src_block`, `src_cls`, `e_hide`, `delta_keep`).
    """

    def __init__(
        self,
        hidden_dim: int,
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.0,
        init_other_bias: float = 2.5,
        mask_mode: str = "signed",
        freeze_delta_keep: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.src_proj_dim = int(src_proj_dim)
        self.src_heads = int(src_heads)
        self.src_ffn_dim = int(src_ffn_dim)
        self.src_dropout = float(src_dropout)
        self.mask_mode = str(mask_mode)
        self.freeze_delta_keep = bool(freeze_delta_keep)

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

        with torch.no_grad():
            self.src_cls.weight.mul_(0.1)
            self.src_cls.bias.copy_(
                torch.tensor([-float(init_other_bias), -float(init_other_bias), float(init_other_bias)])
            )

        self.e_hide = nn.Parameter(torch.randn(self.hidden_dim, dtype=torch.float32) * 0.02)
        self.delta_keep = nn.Parameter(
            torch.zeros(self.hidden_dim, dtype=torch.float32),
            requires_grad=(not self.freeze_delta_keep),
        )

    def set_e_hide_init(self, vec: torch.Tensor) -> None:
        with torch.no_grad():
            self.e_hide.copy_(vec.to(device=self.e_hide.device, dtype=self.e_hide.dtype))

    def set_prior_bias(self, counts: tuple[int, int, int]) -> list[float]:
        tot = max(1.0, float(sum(int(c) for c in counts)))
        probs = [max(1e-3, float(int(c)) / tot) for c in counts]
        s = sum(probs)
        log_p = [math.log(p / s) for p in probs]
        with torch.no_grad():
            self.src_cls.bias.copy_(
                torch.tensor(log_p, dtype=self.src_cls.bias.dtype, device=self.src_cls.bias.device)
            )
        return [round(p / s, 4) for p in probs]

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def encode_source(self, h_doc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if h_doc.shape[0] == 0:
            z = h_doc.new_zeros((0, 3), dtype=torch.float32)
            return z, z
        x = self.src_proj(h_doc.float()).unsqueeze(0)  # [1, N_doc, 256]
        z = self.src_block(x).squeeze(0)               # [N_doc, 256]
        a_logits = self.src_cls(z)                     # [N_doc, 3]
        a_probs = F.softmax(a_logits, dim=-1)          # [N_doc, 3]
        return a_logits, a_probs

    def compute_mask_magnitudes(
        self, a_probs: torch.Tensor, mask_mode_override: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(m_h, m_k)` each of shape `[N_doc, 1]`."""
        mode = str(mask_mode_override or self.mask_mode)
        a_k = a_probs[:, SRC_KEEP : SRC_KEEP + 1]
        a_h = a_probs[:, SRC_HIDE : SRC_HIDE + 1]
        if mode == "signed":
            m_h = F.relu(a_h - a_k)
            m_k = F.relu(a_k - a_h)
        elif mode == "linear":
            m_h = a_h
            m_k = a_k
        elif mode == "hard_latent":
            m_h = (a_h > a_k).to(dtype=a_probs.dtype)
            m_k = torch.zeros_like(m_h)
        elif mode == "margin":
            m_h = a_h * F.relu(a_h - a_k)
            m_k = a_k * F.relu(a_k - a_h)
        else:
            raise ValueError(f"Unknown mask_mode: {mode}")
        if self.freeze_delta_keep:
            m_k = torch.zeros_like(m_k)
        return m_h, m_k

    def apply_latent_mask(
        self,
        h_doc: torch.Tensor,
        a_probs: torch.Tensor,
        mask_mode_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h_doc.shape[0] == 0:
            return h_doc, h_doc.new_zeros((0,), dtype=torch.float32)
        h_f = h_doc.float()
        m_h, m_k = self.compute_mask_magnitudes(a_probs, mask_mode_override=mask_mode_override)
        e_h = self.e_hide.to(device=h_f.device, dtype=torch.float32).unsqueeze(0)
        if self.freeze_delta_keep or str(mask_mode_override or self.mask_mode) == "hard_latent":
            h_tilde = (1.0 - m_h) * h_f + m_h * e_h
        else:
            d_k = self.delta_keep.to(device=h_f.device, dtype=torch.float32).unsqueeze(0)
            h_tilde = (1.0 - m_h) * h_f + m_h * e_h + m_k * d_k
        return h_tilde.to(dtype=h_doc.dtype), m_h.squeeze(-1)


class W33LMCModelWrapper(nn.Module):
    """Unified Week 33 LMC wrapper with strictly decoupled `compute_head` vs `apply_mask` switches.

    Modes:
      - `compute_head=False, apply_mask=False`: strict NO-OP (exact native forward/generate).
      - `compute_head=True,  apply_mask=False`: runs `head.encode_source(h_doc)` cleanly with full
        differentiable gradients into `head` + lower LoRA layers (`A2`, `A3`), while returning the
        middle-layer output `out` BIT-FOR-BIT UNTOUCHED!
      - `compute_head=True,  apply_mask=True` : full latent intervention (`A4`, `A5`, `A6`, `O`, Table 2B).
    """

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.0,
        init_other_bias: float = 2.5,
        mask_mode: str = "signed",
        freeze_delta_keep: bool = True,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.head = W33LMCSourceHead(
            hidden_dim=self.hidden_dim,
            src_proj_dim=src_proj_dim,
            src_heads=src_heads,
            src_ffn_dim=src_ffn_dim,
            src_dropout=src_dropout,
            init_other_bias=init_other_bias,
            mask_mode=mask_mode,
            freeze_delta_keep=freeze_delta_keep,
        )

        # Runtime hook state (strictly reset in finally blocks)
        self._hook_mode: str = "bypass"  # {"train", "infer", "bypass"}
        self._compute_head: bool = False
        self._apply_mask: bool = False
        self._mask_mode_override: str | None = None
        self._active_doc_positions: list[list[int]] = []
        self._infer_prefill_pending: bool = False
        self._infer_shuffle_seed: int | None = None
        self._infer_item_seeds: list[int] = []
        self._last_a_logits: list[torch.Tensor] = []
        self._last_a_probs: list[torch.Tensor] = []
        self._last_m_h: list[torch.Tensor] = []
        self._last_mask_stats: list[dict[str, Any]] = []

        t_layers = W28.get_transformer_layers(self.llm)
        if hasattr(t_layers[self.primary_layer - 1], "gradient_checkpointing"):
            t_layers[self.primary_layer - 1].gradient_checkpointing = False
        self._mid_hook = t_layers[self.primary_layer - 1].register_forward_hook(self._on_mid_layer)

    def _on_mid_layer(self, _mod, _inp, out):
        if self._hook_mode == "bypass" or (not self._compute_head):
            return out

        h_raw = W28._unwrap_text_hidden(out)
        h_flat, orig_4d = flatten_text_hidden(h_raw)

        if self._hook_mode == "infer":
            # Execute EXACTLY ONCE on prefill (`seq_len > 1`); strict NO-OP on decode steps (`seq_len == 1`)!
            if (not self._infer_prefill_pending) or h_flat.shape[1] <= 1:
                return out
            self._infer_prefill_pending = False

        B = h_flat.shape[0]
        if len(self._active_doc_positions) != B:
            return out

        h_out = h_flat.clone() if self._apply_mask else None
        a_logits_list: list[torch.Tensor] = []
        a_probs_list: list[torch.Tensor] = []
        m_h_list: list[torch.Tensor] = []
        stats_list: list[dict[str, Any]] = []
        head_dev = next(self.head.parameters()).device

        for b in range(B):
            pos = self._active_doc_positions[b]
            if not pos:
                empty3 = h_flat.new_zeros((0, 3), dtype=torch.float32, device=head_dev)
                empty1 = h_flat.new_zeros((0,), dtype=torch.float32, device=head_dev)
                a_logits_list.append(empty3)
                a_probs_list.append(empty3)
                m_h_list.append(empty1)
                stats_list.append({
                    "n_doc": 0, "mean_a_K": 0.0, "mean_a_H": 0.0, "mean_a_O": 1.0,
                    "mean_m_h": 0.0, "n_aH_gt_05": 0, "n_aK_gt_05": 0, "frac_aH_gt_05": 0.0,
                })
                continue

            pos_t = torch.tensor(pos, dtype=torch.long, device=h_flat.device)
            h_doc = h_flat[b, pos_t].to(head_dev)  # [N_doc, D]
            a_logits, a_probs = self.head.encode_source(h_doc)

            a_probs_apply = a_probs
            if self._hook_mode == "infer" and self._apply_mask and self._infer_shuffle_seed is not None and len(pos) > 1:
                # Deterministic permutation strictly over valid document positions (preserves exact mask histogram!)
                item_seed = self._infer_item_seeds[b] if b < len(self._infer_item_seeds) else b
                rng = np.random.default_rng(int(self._infer_shuffle_seed) * 100003 + int(item_seed) * 997 + len(pos))
                perm_np = rng.permutation(len(pos))
                if np.array_equal(perm_np, np.arange(len(pos))):
                    perm_np = np.roll(perm_np, 1)
                perm = torch.tensor(perm_np, dtype=torch.long, device=a_probs.device)
                a_probs_apply = a_probs[perm]

            if self._apply_mask and h_out is not None:
                h_tilde, m_h = self.head.apply_latent_mask(
                    h_doc, a_probs_apply, mask_mode_override=self._mask_mode_override
                )
                h_out[b, pos_t] = h_tilde.to(device=h_flat.device, dtype=h_flat.dtype)
            else:
                with torch.no_grad():
                    m_h_raw, _ = self.head.compute_mask_magnitudes(
                        a_probs_apply, mask_mode_override=self._mask_mode_override
                    )
                    m_h = m_h_raw.squeeze(-1)

            a_logits_list.append(a_logits)
            a_probs_list.append(a_probs_apply)
            m_h_list.append(m_h.detach())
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
                    "mean_m_h": round(float(m_h.float().mean().item()), 4),
                    "n_aH_gt_05": n_h,
                    "n_aK_gt_05": n_k,
                    "frac_aH_gt_05": round(float(n_h) / float(len(pos)), 4),
                })

        self._last_a_logits = a_logits_list
        self._last_a_probs = a_probs_list
        self._last_m_h = m_h_list
        self._last_mask_stats = stats_list

        # Strictly untouched residual stream when apply_mask=False (A2, A3)!
        if (not self._apply_mask) or h_out is None:
            return out

        h_restored = unflatten_text_hidden(h_out, orig_4d)
        if isinstance(out, tuple):
            return (h_restored,) + out[1:]
        return h_restored

    def remove_hooks(self) -> None:
        if self._mid_hook is not None:
            self._mid_hook.remove()
            self._mid_hook = None

    def get_init_state_dict(self) -> dict[str, torch.Tensor]:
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
            "lat_layers": [],
            "head_cfg": {
                "src_proj_dim": self.head.src_proj_dim,
                "src_heads": self.head.src_heads,
                "src_ffn_dim": self.head.src_ffn_dim,
                "src_dropout": self.head.src_dropout,
                "mask_mode": self.head.mask_mode,
                "freeze_delta_keep": self.head.freeze_delta_keep,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load_lmc_head(self, path: Path, device: torch.device | str) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.head.load_state_dict(payload["state_dict"], strict=True)
        self.head.to(device)
        if self.head.freeze_delta_keep:
            self.head.delta_keep.requires_grad_(False)
        return payload

    def forward_views_train(
        self,
        views: list[dict[str, Any]],
        pad_id: int,
        pair_align: dict[str, Any] | None = None,
        cpg_diff_valid: bool = False,
        class_weights: tuple[float, float, float] = (2.0, 2.0, 1.0),
        use_bal_sft: bool = True,
        compute_head: bool = True,
        apply_mask: bool = True,
        mask_mode_override: str | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run one forward pass over `views` (typically 2 paired views `[vA, vB]`), supporting every
        Table 2A/2B arm cleanly via decoupled `(use_bal_sft, compute_head, apply_mask)`."""
        B = len(views)
        emb_dev = get_model_embed_device(self.llm)
        head_dev = next(self.head.parameters()).device

        seqs = [v["prefix_ids"] + v["answer_ids"] for v in views]
        max_l = max(len(s) for s in seqs)
        ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
        am = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
        for bi, s in enumerate(seqs):
            ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
            am[bi, : len(s)] = 1

        self._hook_mode = "train" if compute_head else "bypass"
        self._compute_head = bool(compute_head)
        self._apply_mask = bool(compute_head and apply_mask)
        self._mask_mode_override = mask_mode_override
        self._active_doc_positions = [list(v["doc_tok_positions"]) for v in views]
        self._last_a_logits = []
        self._last_a_probs = []
        self._last_m_h = []
        self._last_mask_stats = []

        try:
            logits = self.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            a_logits_list = list(self._last_a_logits)
            a_probs_list = list(self._last_a_probs)
            m_h_list = list(self._last_m_h)
            mask_stats = list(self._last_mask_stats)
        finally:
            self._hook_mode = "bypass"
            self._compute_head = False
            self._apply_mask = False
            self._mask_mode_override = None
            self._active_doc_positions = []

        sft_losses: list[torch.Tensor] = []
        src_losses: list[torch.Tensor] = []
        diag_views: list[dict[str, Any]] = []

        for bi, v in enumerate(views):
            plen = len(v["prefix_ids"])
            alen = len(v["answer_ids"])
            vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
            tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
            ce = F.cross_entropy(vl, tgt, reduction="none")
            sft_losses.append(W29.compute_sft_view_loss(ce, v, use_bal=bool(use_bal_sft)))

            if compute_head and bi < len(a_logits_list):
                src_y = torch.tensor(v["src_labels"], dtype=torch.long, device=head_dev)
                sr = LMC32.compute_calibrated_src_loss(a_logits_list[bi], src_y, class_weights=class_weights)
                src_losses.append(sr["loss"].to(vl.device))

            if return_diagnostics and compute_head and bi < len(a_probs_list):
                diag_views.append({
                    "case_id": v["case_id"],
                    "a_probs": a_probs_list[bi].detach().cpu(),
                    "m_h": m_h_list[bi].detach().cpu() if bi < len(m_h_list) else torch.zeros(0),
                    "src_labels": list(v["src_labels"]),
                    "mask_stats": mask_stats[bi] if bi < len(mask_stats) else {},
                })

        l_sft = torch.stack(sft_losses).mean()
        l_src = torch.stack(src_losses).mean() if src_losses else (l_sft * 0.0)

        # Decoupled L_trans: runs whenever compute_head=True (including A3 where apply_mask=False!)
        if compute_head and B == 2 and len(a_probs_list) == 2 and pair_align is not None:
            tr = CPG.compute_trans_loss_pair(
                a_probs_list[0], a_probs_list[1], pair_align.get("pair_trans_groups") or [], cpg_diff_valid
            )
            l_trans = tr["loss"].to(l_sft.device)
            trans_active = bool(tr["active"])
            l_trans_changed = tr.get("l_changed")
            l_trans_stable = tr.get("l_stable")
        else:
            l_trans = l_sft * 0.0
            trans_active = False
            l_trans_changed = None
            l_trans_stable = None

        return {
            "l_sft": l_sft,
            "l_src": l_src,
            "l_trans": l_trans,
            "trans_active": trans_active,
            "l_trans_changed": l_trans_changed,
            "l_trans_stable": l_trans_stable,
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
        batch_size: int = 8,
        apply_mask: bool = True,
        mask_mode_override: str | None = None,
        shuffle_mask_seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Left-padded length-sorted batched greedy decoding with prefill-only L_mid masking.
        Works identically on single-GPU (Llama/Qwen3.5) and 2-GPU balanced (Qwen4)."""
        emb_dev = get_model_embed_device(self.llm)
        n = len(prefixes)
        results: list[dict[str, Any] | None] = [None] * n
        order = sorted(range(n), key=lambda i: len(prefixes[i]))
        eos_list = sorted(eos_ids)

        def _run_chunk(idxs: list[int]) -> None:
            max_p = max(len(prefixes[i]) for i in idxs)
            max_b = max(budgets[i] for i in idxs)
            B = len(idxs)

            ii = torch.full((B, max_p), int(pad_id), dtype=torch.long, device=emb_dev)
            am = torch.zeros((B, max_p), dtype=torch.long, device=emb_dev)
            shifted_doc_pos: list[list[int]] = []
            for bi, orig_i in enumerate(idxs):
                p = prefixes[orig_i]
                L = len(p)
                pad_shift = max_p - L
                ii[bi, pad_shift:] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                am[bi, pad_shift:] = 1
                shifted_doc_pos.append([int(pos) + pad_shift for pos in doc_positions_list[orig_i]])

            self._hook_mode = "infer" if apply_mask else "bypass"
            self._compute_head = bool(apply_mask)
            self._apply_mask = bool(apply_mask)
            self._mask_mode_override = mask_mode_override
            self._active_doc_positions = shifted_doc_pos
            self._infer_prefill_pending = bool(apply_mask)
            self._infer_shuffle_seed = shuffle_mask_seed
            self._infer_item_seeds = list(idxs)
            self._last_mask_stats = []
            self._last_m_h = []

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
            except torch.cuda.OutOfMemoryError:
                del ii, am
                torch.cuda.empty_cache()
                if B <= 1:
                    raise
                mid = B // 2
                _run_chunk(idxs[:mid])
                _run_chunk(idxs[mid:])
                return
            finally:
                self._hook_mode = "bypass"
                self._compute_head = False
                self._apply_mask = False
                self._mask_mode_override = None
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

        for start in range(0, n, int(batch_size)):
            _run_chunk(order[start : start + int(batch_size)])

        return [r for r in results if r is not None]

    @torch.no_grad()
    def generate_lmc_single(
        self,
        prefix_ids: list[int],
        doc_positions: list[int],
        eos_ids: set[int],
        pad_id: int,
        max_new_tokens: int,
        apply_mask: bool = True,
        mask_mode_override: str | None = None,
        shuffle_mask_seed: int | None = None,
        item_seed: int = 0,
    ) -> dict[str, Any]:
        emb_dev = get_model_embed_device(self.llm)
        ii = torch.tensor([prefix_ids], dtype=torch.long, device=emb_dev)
        am = torch.ones_like(ii)
        self._hook_mode = "infer" if apply_mask else "bypass"
        self._compute_head = bool(apply_mask)
        self._apply_mask = bool(apply_mask)
        self._mask_mode_override = mask_mode_override
        self._active_doc_positions = [list(doc_positions)]
        self._infer_prefill_pending = bool(apply_mask)
        self._infer_shuffle_seed = shuffle_mask_seed
        self._infer_item_seeds = [int(item_seed)]
        self._last_mask_stats = []
        self._last_m_h = []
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
            m_h_out = self._last_m_h[0].detach().cpu().tolist() if self._last_m_h else []
        finally:
            self._hook_mode = "bypass"
            self._compute_head = False
            self._apply_mask = False
            self._mask_mode_override = None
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
            "m_h": m_h_out,
        }

