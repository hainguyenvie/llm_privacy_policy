"""Week 32 — Counterfactual Policy-Guided Generation (CPG) Modules, Exact Event Probabilities,
Losses (`L_bal`, `L_action`, `L_trans`) and KV-Cached Greedy Decoder.

Implements Week 32 Plan §§3 & 5 faithfully:
  - Source decisions: captures 1-based middle block (`primary_layer`) ONLY on document positions ->
    Linear(D -> 256) + 1 pre-norm bidirectional TransformerEncoderLayer (4 heads, FFN 1024, dropout 0.1) ->
    `z_i` [N_doc, 256] and `a_i = softmax(W_a z_i)` over KEEP (0), HIDE (1), OTHER (2).
  - Pointer & output gate: last decoder state `h_t` before next output token (captured via final norm hook,
    zero full-hidden-state memory bloat) -> `alpha_{ti} = softmax_i((W_q h_t)^T (W_k z_i) / sqrt(d_k))`,
    `r_t = sum_i alpha_{ti} a_i` (always predicted `a_i`, never gold!),
    `g_t = softmax(W_g [h_t, r_t])` over COPY (0), REDACT (1), GENERATE (2),
    `rho_t = softmax(W_rho [h_t, r_t])` over pre-encoded placeholder variants.
  - Exact disjoint event probabilities in FP32 log-sum-exp without ever materializing `[N_doc, V]`:
    gather-only during training, `scatter_add_` during greedy KV-cached decoding.
  - Exact `L_bal` (M0 uses W26 `_compute_sft_view_loss` unchanged; M1/M2 use event-weighted NLL),
    `L_action` (class-balanced source CE + class-balanced route CE + pointer NLL + variant CE),
    and `L_trans` (span-averaged L1 diff over transition types -> equal mass changed vs stable ->
    exact valid-pair normalization across microbatches, graph-safe zero if none).
  - Cached native Transformers greedy decoder with macro multi-token KV-cache continuation, budget
    boundary macro masking + renormalization, fallback to native on empty doc, `bypass_gate` exact
    native parity, and `shuffle_actions_seed` diagnostic ablation.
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

import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
from w32_data_and_actions import (  # noqa: E402
    IGNORE_INDEX,
    ROUTE_COPY,
    ROUTE_GENERATE,
    ROUTE_REDACT,
    SRC_HIDE,
    SRC_KEEP,
    SRC_OTHER,
)


def get_final_norm_module(model: nn.Module) -> nn.Module:
    """Locate the final decoder RMSNorm/LayerNorm right before `lm_head` across Llama, Qwen3.5, Qwen4."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "norm"):
        return m.model.language_model.norm
    if hasattr(m, "language_model") and hasattr(m.language_model, "norm"):
        return m.language_model.norm
    if hasattr(m, "model") and hasattr(m.model, "norm"):
        return m.model.norm
    raise AttributeError(f"Could not locate final decoder norm on {type(m).__name__}")


class CPGHeads(nn.Module):
    """Exact Week 32 CPG head stack (shared identically across M0, M1, and M2)."""

    def __init__(
        self,
        hidden_dim: int,
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.10,
        pointer_dim: int = 64,
        n_variants: int = 2,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.src_proj_dim = int(src_proj_dim)
        self.pointer_dim = int(pointer_dim)
        self.n_variants = int(n_variants)

        # §3.1 Source encoder & 3-way policy classifier (KEEP=0, HIDE=1, OTHER=2)
        self.src_proj = nn.Linear(self.hidden_dim, self.src_proj_dim)
        self.src_block = nn.TransformerEncoderLayer(
            d_model=self.src_proj_dim,
            nhead=int(src_heads),
            dim_feedforward=int(src_ffn_dim),
            dropout=float(src_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.src_cls = nn.Linear(self.src_proj_dim, 3)

        # §3.2 Pointer projections (d_k = 64)
        self.q_proj = nn.Linear(self.hidden_dim, self.pointer_dim)
        self.k_proj = nn.Linear(self.src_proj_dim, self.pointer_dim)

        # §3.2 Output gate (COPY=0, REDACT=1, GENERATE=2) & §3.3 Variant classifier
        self.gate_proj = nn.Linear(self.hidden_dim + 3, 3)
        self.variant_proj = nn.Linear(self.hidden_dim + 3, self.n_variants)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_source_single(self, h_doc: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode strictly the document tokens `[N_doc, D]` -> `z_doc`, `a_logits`, `a_probs`, `k_doc` in FP32.
        Completely isolated to the document slice (zero answer, padding, or cross-view leakage).
        """
        n_doc = h_doc.shape[0]
        if n_doc == 0:
            z = h_doc.new_zeros((0, self.src_proj_dim), dtype=torch.float32)
            a_logits = h_doc.new_zeros((0, 3), dtype=torch.float32)
            a_probs = h_doc.new_zeros((0, 3), dtype=torch.float32)
            k_doc = h_doc.new_zeros((0, self.pointer_dim), dtype=torch.float32)
            return {"z": z, "a_logits": a_logits, "a_probs": a_probs, "k_doc": k_doc}

        x = self.src_proj(h_doc.float()).unsqueeze(0)  # [1, N_doc, 256]
        z = self.src_block(x).squeeze(0)               # [N_doc, 256]
        a_logits = self.src_cls(z)                     # [N_doc, 3]
        a_probs = F.softmax(a_logits, dim=-1)          # [N_doc, 3]
        k_doc = self.k_proj(z)                         # [N_doc, d_k]
        return {"z": z, "a_logits": a_logits, "a_probs": a_probs, "k_doc": k_doc}

    def pointer_and_gate(
        self,
        h_dec: torch.Tensor,     # [T, D]
        k_doc: torch.Tensor,     # [N_doc, d_k]
        a_probs: torch.Tensor,   # [N_doc, 3] (always predicted, never gold!)
    ) -> dict[str, torch.Tensor]:
        """Compute pointer distribution `log_alpha`, read action `r_t`, gate logits `g_logits`,
        and variant logits `rho_logits` in FP32."""
        h_f = h_dec.float()
        q = self.q_proj(h_f)  # [T, d_k]
        attn_logits = (q @ k_doc.T) / math.sqrt(float(self.pointer_dim))  # [T, N_doc]
        log_alpha = F.log_softmax(attn_logits, dim=-1)                    # [T, N_doc]
        alpha = log_alpha.exp()                                           # [T, N_doc]
        r_t = alpha @ a_probs                                             # [T, 3]
        gate_in = torch.cat([h_f, r_t], dim=-1)                           # [T, D + 3]
        g_logits = self.gate_proj(gate_in)                                # [T, 3]
        rho_logits = self.variant_proj(gate_in)                           # [T, S]
        return {
            "attn_logits": attn_logits,
            "log_alpha": log_alpha,
            "alpha": alpha,
            "r_t": r_t,
            "g_logits": g_logits,
            "rho_logits": rho_logits,
        }


def compute_event_logprobs_train(
    logits_dec: torch.Tensor,     # [E, V]
    log_alpha: torch.Tensor,      # [E, N_doc]
    g_logits: torch.Tensor,       # [E, 3]  (COPY=0, REDACT=1, GENERATE=2)
    rho_logits: torch.Tensor,     # [E, S]
    doc_tok_ids: torch.Tensor,    # [N_doc] long
    event_is_macro: torch.Tensor, # [E] bool
    event_token_ids: torch.Tensor,# [E] long (-1 for macros)
    event_variant_ids: torch.Tensor, # [E] long (-1 for normal tokens)
) -> torch.Tensor:
    """Compute exact FP32 log P_t(event_e) for every event in a view WITHOUT materializing [N_doc, V].

    Normal vocab token v*:
      log P_t(v*) = logsumexp( log g_{t,G} + log P_LM(v*),
                               log g_{t,C} + log sum_{i: x_i = v*} alpha_{ti} )
    Macro placeholder R_s:
      log P_t(R_s) = log g_{t,R} + log rho_t(s)

    Gradient-safe: never passes -inf into backward paths that could create 0 * inf = NaN.
    """
    E = logits_dec.shape[0]
    dev = logits_dec.device
    log_p_lm = F.log_softmax(logits_dec.float(), dim=-1)  # [E, V]
    log_g = F.log_softmax(g_logits.float(), dim=-1)       # [E, 3]
    log_rho = F.log_softmax(rho_logits.float(), dim=-1)   # [E, S]

    # Gather target native LM log-prob (clamped safely for macro rows, masked out below)
    safe_tok = event_token_ids.clamp_min(0)
    lm_target_lp = log_p_lm.gather(dim=-1, index=safe_tok.unsqueeze(-1)).squeeze(-1)  # [E]
    log_term_gen = log_g[:, ROUTE_GENERATE] + lm_target_lp                            # [E]

    # Exact COPY mass over all source positions with doc_tok_id == target_tok_id
    n_doc = doc_tok_ids.shape[0]
    if n_doc > 0:
        m_eq = (doc_tok_ids.unsqueeze(0) == event_token_ids.unsqueeze(1)) & (~event_is_macro.unsqueeze(1))  # [E, N_doc]
        has_match = m_eq.any(dim=-1)  # [E]
        # Replace unmatched rows with position 0 in safe_mask so logsumexp never sees all -inf!
        safe_mask = m_eq.clone()
        if not bool(has_match.all().item()):
            safe_mask[~has_match, 0] = True
        masked_la = log_alpha.masked_fill(~safe_mask, -1e30)
        log_copy_mass = torch.logsumexp(masked_la, dim=-1)  # [E]
        log_term_copy = log_g[:, ROUTE_COPY] + log_copy_mass
        norm_lp = torch.where(has_match, torch.logaddexp(log_term_gen, log_term_copy), log_term_gen)
    else:
        norm_lp = log_term_gen

    # Macro event log-prob
    safe_var = event_variant_ids.clamp_min(0)
    rho_target_lp = log_rho.gather(dim=-1, index=safe_var.unsqueeze(-1)).squeeze(-1)  # [E]
    macro_lp = log_g[:, ROUTE_REDACT] + rho_target_lp                                 # [E]

    return torch.where(event_is_macro, macro_lp, norm_lp)


def compute_full_event_probs_step(
    logits_t: torch.Tensor,    # [V] or [B, V]
    alpha_t: torch.Tensor,     # [N_doc] or [B, N_doc]
    g_logits_t: torch.Tensor,  # [3] or [B, 3]
    rho_logits_t: torch.Tensor,# [S] or [B, S]
    doc_tok_ids: torch.Tensor, # [N_doc] long
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact disjoint event probabilities (p_vocab [V], p_macro [S]) in FP32 via scatter_add_.
    Never materializes an [N_doc, V] one-hot matrix.
    """
    squeeze = (logits_t.dim() == 1)
    if squeeze:
        logits_t = logits_t.unsqueeze(0)
        alpha_t = alpha_t.unsqueeze(0)
        g_logits_t = g_logits_t.unsqueeze(0)
        rho_logits_t = rho_logits_t.unsqueeze(0)

    p_lm = F.softmax(logits_t.float(), dim=-1)      # [B, V]
    g = F.softmax(g_logits_t.float(), dim=-1)       # [B, 3]
    rho = F.softmax(rho_logits_t.float(), dim=-1)   # [B, S]

    p_vocab = g[:, ROUTE_GENERATE : ROUTE_GENERATE + 1] * p_lm  # [B, V]
    if doc_tok_ids.numel() > 0:
        idx = doc_tok_ids.unsqueeze(0).expand(logits_t.shape[0], -1)  # [B, N_doc]
        src = g[:, ROUTE_COPY : ROUTE_COPY + 1] * alpha_t.float()     # [B, N_doc]
        p_vocab = p_vocab.scatter_add(dim=-1, index=idx, src=src)
    p_macro = g[:, ROUTE_REDACT : ROUTE_REDACT + 1] * rho             # [B, S]

    if squeeze:
        return p_vocab.squeeze(0), p_macro.squeeze(0), g.squeeze(0), p_lm.squeeze(0)
    return p_vocab, p_macro, g, p_lm


def _class_balanced_ce(logits: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor | None:
    """Average CE within each observed class first, then across observed classes (Plan §5)."""
    valid = (labels != IGNORE_INDEX)
    if not bool(valid.any().item()):
        return None
    lv = logits[valid].float()
    yv = labels[valid]
    per_tok = F.cross_entropy(lv, yv, reduction="none")
    cls_losses = []
    for c in range(n_classes):
        cm = (yv == c)
        if bool(cm.any().item()):
            cls_losses.append(per_tok[cm].mean())
    if not cls_losses:
        return None
    return torch.stack(cls_losses).mean()


def compute_balanced_event_loss(
    nll: torch.Tensor,
    copy_w: list[float] | torch.Tensor,
    edit_w: list[float] | torch.Tensor,
    keep_w: list[float] | torch.Tensor,
    alpha_edit: float = 1.5,
    alpha_keep: float = 1.5,
) -> torch.Tensor:
    """Exact Week 32 §5 balanced event NLL matching W26 `_compute_sft_view_loss` group coefficients."""
    dev = nll.device
    cw = copy_w if isinstance(copy_w, torch.Tensor) else torch.tensor(copy_w, dtype=torch.float32, device=dev)
    ew = edit_w if isinstance(edit_w, torch.Tensor) else torch.tensor(edit_w, dtype=torch.float32, device=dev)
    kw = keep_w if isinstance(keep_w, torch.Tensor) else torch.tensor(keep_w, dtype=torch.float32, device=dev)

    num = nll.new_tensor(0.0)
    den = 0.0
    cs = cw.sum()
    if float(cs.item()) > 0.0:
        num = num + (nll * cw).sum() / cs
        den += 1.0
    es = ew.sum()
    if float(es.item()) > 0.0:
        num = num + float(alpha_edit) * ((nll * ew).sum() / es)
        den += float(alpha_edit)
    ks = kw.sum()
    if float(ks.item()) > 0.0:
        num = num + float(alpha_keep) * ((nll * kw).sum() / ks)
        den += float(alpha_keep)
    return num / max(1e-6, den)


def compute_action_loss(
    a_logits: torch.Tensor,        # [N_doc, 3]
    src_labels: torch.Tensor,      # [N_doc] long
    g_logits: torch.Tensor,        # [E, 3]
    route_labels: torch.Tensor,    # [E] long
    log_alpha: torch.Tensor,       # [E, N_doc]
    ptr_targets: torch.Tensor,     # [E] long
    rho_logits: torch.Tensor,      # [E, S]
    variant_labels: torch.Tensor,  # [E] long
) -> dict[str, Any]:
    """Week 32 §5 Action supervision: average of active terms among source CE, route CE, pointer NLL, variant CE."""
    terms: list[torch.Tensor] = []
    out_vals: dict[str, float | None] = {"l_src": None, "l_route": None, "l_ptr": None, "l_var": None}

    if a_logits.shape[0] > 0:
        l_src = _class_balanced_ce(a_logits, src_labels, n_classes=3)
        if l_src is not None:
            terms.append(l_src)
            out_vals["l_src"] = float(l_src.item())

    if g_logits.shape[0] > 0:
        l_route = _class_balanced_ce(g_logits, route_labels, n_classes=3)
        if l_route is not None:
            terms.append(l_route)
            out_vals["l_route"] = float(l_route.item())

        pv = (ptr_targets != IGNORE_INDEX)
        if bool(pv.any().item()) and log_alpha.shape[1] > 0:
            sel_la = log_alpha[pv]
            sel_t = ptr_targets[pv]
            l_ptr = -sel_la.gather(dim=-1, index=sel_t.unsqueeze(-1)).squeeze(-1).mean()
            terms.append(l_ptr)
            out_vals["l_ptr"] = float(l_ptr.item())

        vv = (variant_labels != IGNORE_INDEX)
        if bool(vv.any().item()):
            l_var = F.cross_entropy(rho_logits[vv].float(), variant_labels[vv], reduction="mean")
            terms.append(l_var)
            out_vals["l_var"] = float(l_var.item())

    if terms:
        loss = torch.stack(terms).mean()
    else:
        # Graph-safe zero
        loss = (a_logits.sum() * 0.0) + (g_logits.sum() * 0.0) + (rho_logits.sum() * 0.0)
    return {"loss": loss, "n_active_terms": len(terms), **out_vals}


def compute_trans_loss_pair(
    a_probs_A: torch.Tensor,               # [N_doc_A, 3]
    a_probs_B: torch.Tensor,               # [N_doc_B, 3]
    pair_trans_groups: list[dict[str, Any]],
    cpg_diff_valid: bool,
) -> dict[str, Any]:
    """Week 32 §5 Paired Action Transformation Loss `L_trans` for one document pair.

    For matched KEEP/HIDE positions i:
      d_i = || (a_i^B - a_i^A) - (y_i^B - y_i^A) ||_1
    Average positions within each span -> average spans within each observed transition type
    (`K->H`, `H->K`, `K->K`, `H->H`) -> average present directions within `changed` and within `stable`
    -> equal mass to `changed` and `stable` when both occur.
    Returns graph-safe zero if `not cpg_diff_valid` or no supported change exists.
    """
    zero = (a_probs_A.sum() + a_probs_B.sum()) * 0.0
    if (not cpg_diff_valid) or (not pair_trans_groups):
        return {"loss": zero, "active": False, "l_changed": None, "l_stable": None}

    dev = a_probs_A.device
    by_ttype: dict[str, list[torch.Tensor]] = {"K->H": [], "H->K": [], "K->K": [], "H->H": []}

    for g in pair_trans_groups:
        idx_a = torch.tensor(g["idx_a"], dtype=torch.long, device=dev)
        idx_b = torch.tensor(g["idx_b"], dtype=torch.long, device=dev)
        pa = a_probs_A[idx_a]  # [M, 3]
        pb = a_probs_B[idx_b]  # [M, 3]
        ya = torch.zeros(3, dtype=torch.float32, device=dev)
        yb = torch.zeros(3, dtype=torch.float32, device=dev)
        ya[int(g["y_a"])] = 1.0
        yb[int(g["y_b"])] = 1.0
        target_diff = (yb - ya).unsqueeze(0)  # [1, 3]
        d_i = torch.abs((pb - pa) - target_diff).sum(dim=-1)  # [M]
        by_ttype[g["ttype"]].append(d_i.mean())

    changed_dirs = [torch.stack(by_ttype[k]).mean() for k in ("K->H", "H->K") if by_ttype[k]]
    if not changed_dirs:
        return {"loss": zero, "active": False, "l_changed": None, "l_stable": None}

    stable_dirs = [torch.stack(by_ttype[k]).mean() for k in ("K->K", "H->H") if by_ttype[k]]
    l_changed = torch.stack(changed_dirs).mean()
    if stable_dirs:
        l_stable = torch.stack(stable_dirs).mean()
        loss = 0.5 * (l_changed + l_stable)
        return {"loss": loss, "active": True, "l_changed": float(l_changed.item()), "l_stable": float(l_stable.item())}
    return {"loss": l_changed, "active": True, "l_changed": float(l_changed.item()), "l_stable": None}


class CPGModelWrapper(nn.Module):
    """Unified wrapper attaching `CPGHeads` + read-only mid-layer and final-norm hooks to any PEFT LLM."""

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        variants: list[dict[str, Any]],
        src_proj_dim: int = 256,
        src_heads: int = 4,
        src_ffn_dim: int = 1024,
        src_dropout: float = 0.10,
        pointer_dim: int = 64,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.variants = list(variants)
        self.heads = CPGHeads(
            hidden_dim=self.hidden_dim,
            src_proj_dim=src_proj_dim,
            src_heads=src_heads,
            src_ffn_dim=src_ffn_dim,
            src_dropout=src_dropout,
            pointer_dim=pointer_dim,
            n_variants=len(self.variants),
        )

        self._capture_mid_active: bool = False
        self._capture_last_active: bool = False
        self._captured_mid: torch.Tensor | None = None
        self._captured_last: torch.Tensor | None = None

        tgt_layer = W28.get_transformer_layers(self.llm)[self.primary_layer - 1]
        norm_mod = get_final_norm_module(self.llm)
        self._mid_hook = tgt_layer.register_forward_hook(self._on_mid_layer)
        self._last_hook = norm_mod.register_forward_hook(self._on_last_norm)

    def _on_mid_layer(self, _mod, _inp, out):
        if self._capture_mid_active:
            self._captured_mid = W28._unwrap_text_hidden(out)
        return out

    def _on_last_norm(self, _mod, _inp, out):
        if self._capture_last_active:
            self._captured_last = W28._unwrap_text_hidden(out)
        return out

    def remove_hooks(self) -> None:
        if self._mid_hook is not None:
            self._mid_hook.remove()
            self._mid_hook = None
        if self._last_hook is not None:
            self._last_hook.remove()
            self._last_hook = None

    def get_init_state_dict(self) -> dict[str, torch.Tensor]:
        """Return trainable LoRA + CPG head tensors for exact init_hash verification across M0/M1/M2."""
        sd: dict[str, torch.Tensor] = {}
        for k, p in self.llm.named_parameters():
            if p.requires_grad:
                sd[f"lora.{k}"] = p.detach().cpu()
        for k, v in self.heads.state_dict().items():
            sd[f"heads.{k}"] = v.detach().cpu()
        return sd

    def save_cpg_heads(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "primary_layer": self.primary_layer,
            "hidden_dim": self.hidden_dim,
            "variants": self.variants,
            "heads_cfg": {
                "src_proj_dim": self.heads.src_proj_dim,
                "pointer_dim": self.heads.pointer_dim,
                "n_variants": self.heads.n_variants,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.heads.state_dict().items()},
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load_cpg_heads(self, path: Path, device: torch.device | str) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.heads.load_state_dict(payload["state_dict"], strict=True)
        self.heads.to(device)
        return payload

    def forward_views_train(
        self,
        views: list[dict[str, Any]],
        pad_id: int,
        use_output_gate: bool,
        alpha_edit: float = 1.5,
        alpha_keep: float = 1.5,
        pair_align: dict[str, Any] | None = None,
        cpg_diff_valid: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run one forward pass over `views` (typically B=2 paired views of one document) and compute
        exact `l_bal`, `l_action`, and `l_trans` (with zero future/answer/padding/cross-view leakage).
        """
        B = len(views)
        emb_dev = next(self.llm.parameters()).device
        head_dev = next(self.heads.parameters()).device

        seqs = [v["prefix_ids"] + v["answer_ids"] for v in views]
        max_l = max(len(s) for s in seqs)
        input_ids = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
        attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
        for bi, seq in enumerate(seqs):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=emb_dev)
            attn_mask[bi, : len(seq)] = 1

        self._capture_mid_active = True
        self._capture_last_active = True
        self._captured_mid = None
        self._captured_last = None
        try:
            logits = self.llm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            h_mid = self._captured_mid
            h_last = self._captured_last
        finally:
            self._capture_mid_active = False
            self._capture_last_active = False

        assert h_mid is not None and h_last is not None, "CPG forward hooks did not capture hidden states!"
        ldev = logits.device

        bal_losses: list[torch.Tensor] = []
        act_losses: list[torch.Tensor] = []
        a_probs_list: list[torch.Tensor] = []
        diag_views: list[dict[str, Any]] = []
        act_details: list[dict[str, Any]] = []

        for bi, v in enumerate(views):
            P = len(v["prefix_ids"])
            doc_pos = v["doc_tok_positions"]
            n_doc = len(doc_pos)

            # Strictly gather ONLY document tokens from middle layer (causal prefix -> zero answer leakage!)
            if n_doc > 0:
                pos_t = torch.tensor(doc_pos, dtype=torch.long, device=h_mid.device)
                h_doc = h_mid[bi, pos_t, :].to(head_dev)
            else:
                h_doc = h_mid.new_zeros((0, self.hidden_dim), device=head_dev)

            src_out = self.heads.encode_source_single(h_doc)
            a_probs_list.append(src_out["a_probs"])

            ev_starts = v["event_pos_starts"]
            dec_pos = torch.tensor([P - 1 + s for s in ev_starts], dtype=torch.long, device=h_last.device)
            h_dec = h_last[bi, dec_pos, :].to(head_dev)  # [E, D]
            logits_dec = logits[bi, dec_pos.to(ldev), :] # [E, V]

            if n_doc > 0:
                pg = self.heads.pointer_and_gate(h_dec, src_out["k_doc"], src_out["a_probs"])
                log_alpha = pg["log_alpha"]
                g_logits = pg["g_logits"]
                rho_logits = pg["rho_logits"]
            else:
                # Fallback when no valid source tokens: gate/variant still receive zero r_t for graph safety
                E = h_dec.shape[0]
                log_alpha = h_dec.new_zeros((E, 0), dtype=torch.float32)
                zero_r = h_dec.new_zeros((E, 3), dtype=torch.float32)
                gate_in = torch.cat([h_dec.float(), zero_r], dim=-1)
                g_logits = self.heads.gate_proj(gate_in)
                rho_logits = self.heads.variant_proj(gate_in)

            # 1) Balanced generation loss L_bal
            if not use_output_gate:
                # M0: exact unmodified native balanced SFT (`W26._compute_sft_view_loss`)
                ans_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=ldev)
                sub_l = logits[bi, P - 1 : P - 1 + len(v["answer_ids"]), :].float()
                ce_native = F.cross_entropy(sub_l, ans_t, reduction="none")
                l_bal_v = W26._compute_sft_view_loss(ce_native, v, use_bal=True)
            else:
                # M1/M2: exact disjoint event-space mixture NLL with event-summed weights
                if n_doc > 0:
                    doc_ids_t = torch.tensor(v["doc_tok_ids"], dtype=torch.long, device=ldev)
                    ev_is_m = torch.tensor(v["event_is_macro"], dtype=torch.bool, device=ldev)
                    ev_tok_t = torch.tensor(v["event_token_ids"], dtype=torch.long, device=ldev)
                    ev_var_t = torch.tensor(v["event_variant_ids"], dtype=torch.long, device=ldev)
                    ev_lp = compute_event_logprobs_train(
                        logits_dec=logits_dec,
                        log_alpha=log_alpha.to(ldev),
                        g_logits=g_logits.to(ldev),
                        rho_logits=rho_logits.to(ldev),
                        doc_tok_ids=doc_ids_t,
                        event_is_macro=ev_is_m,
                        event_token_ids=ev_tok_t,
                        event_variant_ids=ev_var_t,
                    )
                    nll_ev = -ev_lp
                    l_bal_v = compute_balanced_event_loss(
                        nll_ev, v["event_copy_w"], v["event_edit_w"], v["event_keep_w"],
                        alpha_edit=alpha_edit, alpha_keep=alpha_keep,
                    )
                else:
                    # Fallback to native balanced SFT if document has 0 valid source tokens
                    ans_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=ldev)
                    sub_l = logits[bi, P - 1 : P - 1 + len(v["answer_ids"]), :].float()
                    ce_native = F.cross_entropy(sub_l, ans_t, reduction="none")
                    l_bal_v = W26._compute_sft_view_loss(ce_native, v, use_bal=True)
            bal_losses.append(l_bal_v)

            # 2) Auxiliary action loss L_action (identical in M0, M1, M2!)
            src_lbl_t = torch.tensor(v["src_labels"], dtype=torch.long, device=head_dev)
            rt_lbl_t = torch.tensor(v["event_route_labels"], dtype=torch.long, device=head_dev)
            ptr_t = torch.tensor(v["event_ptr_targets"], dtype=torch.long, device=head_dev)
            var_t = torch.tensor(v["event_variant_labels"], dtype=torch.long, device=head_dev)
            a_out = compute_action_loss(
                a_logits=src_out["a_logits"],
                src_labels=src_lbl_t,
                g_logits=g_logits,
                route_labels=rt_lbl_t,
                log_alpha=log_alpha,
                ptr_targets=ptr_t,
                rho_logits=rho_logits,
                variant_labels=var_t,
            )
            act_losses.append(a_out["loss"].to(ldev))
            act_details.append(a_out)

            if return_diagnostics:
                diag_views.append({
                    "case_id": v["case_id"],
                    "a_probs": src_out["a_probs"].detach().cpu(),
                    "src_labels": v["src_labels"],
                    "g_probs": F.softmax(g_logits.detach().float(), dim=-1).cpu(),
                    "route_labels": v["event_route_labels"],
                    "log_alpha": log_alpha.detach().cpu(),
                    "ptr_targets": v["event_ptr_targets"],
                    "rho_probs": F.softmax(rho_logits.detach().float(), dim=-1).cpu(),
                    "variant_labels": v["event_variant_labels"],
                })

        l_bal = torch.stack(bal_losses).mean()
        l_action = torch.stack(act_losses).mean()

        # 3) Paired action transformation loss L_trans
        if B == 2 and pair_align is not None:
            t_out = compute_trans_loss_pair(
                a_probs_list[0], a_probs_list[1],
                pair_trans_groups=pair_align.get("pair_trans_groups") or [],
                cpg_diff_valid=cpg_diff_valid,
            )
            l_trans = t_out["loss"].to(ldev)
            trans_active = bool(t_out["active"])
        else:
            l_trans = l_bal * 0.0
            trans_active = False
            t_out = {"l_changed": None, "l_stable": None}

        return {
            "l_bal": l_bal,
            "l_action": l_action,
            "l_trans": l_trans,
            "trans_active": trans_active,
            "trans_changed": t_out.get("l_changed"),
            "trans_stable": t_out.get("l_stable"),
            "act_details": act_details,
            "diag_views": diag_views if return_diagnostics else None,
        }

    @torch.no_grad()
    def generate_cpg_single(
        self,
        prefix_ids: list[int],
        doc_tok_positions: list[int],
        doc_tok_ids: list[int],
        eos_token_ids: set[int],
        max_new_tokens: int,
        bypass_gate: bool = False,
        shuffle_actions_seed: int | None = None,
        item_index: int = 0,
    ) -> dict[str, Any]:
        """Deterministic greedy KV-cached decoding for one document+policy.

        Guarantees:
          - When `bypass_gate=True`: exact greedy token agreement with native Transformers decoder.
          - When `bypass_gate=False`: picks highest-probability disjoint event across vocab tokens and
            placeholder macros `R_s`; emits full macro token IDs into the KV cache, counts every emitted
            ID toward `max_new_tokens`, masks macros that cannot fit remaining budget and renormalizes,
            falls back to native LM if `len(doc_tok_positions) == 0`.
          - When `shuffle_actions_seed` is set: permutes rows of predicted `a_probs` within the document
            holding `k_doc` and `doc_tok_ids` fixed (Week 32 Phase 1 diagnostic).
        """
        emb_dev = next(self.llm.parameters()).device
        head_dev = next(self.heads.parameters()).device

        ii = torch.tensor([prefix_ids], dtype=torch.long, device=emb_dev)
        self._capture_mid_active = (not bypass_gate)
        self._capture_last_active = (not bypass_gate)
        self._captured_mid = None
        self._captured_last = None
        try:
            out = self.llm(input_ids=ii, use_cache=True)
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1, :]  # [V]
            h_mid = self._captured_mid
            h_last_step = self._captured_last[0, -1, :] if self._captured_last is not None else None
        finally:
            self._capture_mid_active = False
            self._capture_last_active = False

        n_doc = len(doc_tok_positions)
        fallback_no_src = (not bypass_gate) and (n_doc == 0)
        use_gate_live = (not bypass_gate) and (not fallback_no_src)

        k_doc = a_probs = doc_ids_t = None
        if use_gate_live:
            assert h_mid is not None and h_last_step is not None
            pos_t = torch.tensor(doc_tok_positions, dtype=torch.long, device=h_mid.device)
            h_doc = h_mid[0, pos_t, :].to(head_dev)
            src_out = self.heads.encode_source_single(h_doc)
            k_doc = src_out["k_doc"]        # [N_doc, d_k]
            a_probs = src_out["a_probs"]    # [N_doc, 3]
            if shuffle_actions_seed is not None and n_doc > 1:
                rng = np.random.default_rng(int(shuffle_actions_seed) * 100003 + int(item_index))
                perm = torch.tensor(rng.permutation(n_doc), dtype=torch.long, device=a_probs.device)
                a_probs = a_probs[perm]
            doc_ids_t = torch.tensor(doc_tok_ids, dtype=torch.long, device=next_logits.device)

        gen_ids: list[int] = []
        n_decisions = 0
        n_macro_events = 0
        n_macro_by_var = [0] * len(self.variants)
        n_budget_masked = 0
        n_copy_dom = 0
        n_gen_dom = 0
        g_sums = [0.0, 0.0, 0.0]
        copy_contrib_sum = 0.0
        gen_contrib_sum = 0.0
        hit_eos = False

        while len(gen_ids) < int(max_new_tokens):
            rem = int(max_new_tokens) - len(gen_ids)
            n_decisions += 1

            if not use_gate_live:
                next_tok = int(torch.argmax(next_logits).item())
                if next_tok in eos_token_ids:
                    hit_eos = True
                    break
                emit_ids = [next_tok]
            else:
                assert h_last_step is not None and k_doc is not None and a_probs is not None and doc_ids_t is not None
                pg = self.heads.pointer_and_gate(h_last_step.to(head_dev).unsqueeze(0), k_doc, a_probs)
                alpha_t = pg["alpha"].squeeze(0).to(next_logits.device)
                g_logits_t = pg["g_logits"].squeeze(0).to(next_logits.device)
                rho_logits_t = pg["rho_logits"].squeeze(0).to(next_logits.device)

                p_vocab, p_macro, g_probs, p_lm = compute_full_event_probs_step(
                    next_logits, alpha_t, g_logits_t, rho_logits_t, doc_ids_t
                )
                g_sums[0] += float(g_probs[0].item())
                g_sums[1] += float(g_probs[1].item())
                g_sums[2] += float(g_probs[2].item())

                # Budget boundary macro masking + exact renormalization
                masked_any = False
                for s_idx, var in enumerate(self.variants):
                    if len(var["token_ids"]) > rem:
                        p_macro[s_idx] = 0.0
                        masked_any = True
                if masked_any:
                    n_budget_masked += 1
                    z_norm = float(p_vocab.sum().item() + p_macro.sum().item())
                    if z_norm > 1e-12:
                        p_vocab = p_vocab / z_norm
                        p_macro = p_macro / z_norm
                    else:
                        p_vocab = p_lm

                best_v_prob, best_v_idx = torch.max(p_vocab, dim=-1)
                best_m_prob, best_m_idx = torch.max(p_macro, dim=-1)

                if float(best_m_prob.item()) > float(best_v_prob.item()) and float(best_m_prob.item()) > 0.0:
                    s_win = int(best_m_idx.item())
                    emit_ids = list(self.variants[s_win]["token_ids"])
                    n_macro_events += 1
                    n_macro_by_var[s_win] += 1
                else:
                    v_win = int(best_v_idx.item())
                    # Descriptive COPY vs GENERATE attribution for emitted vocab token
                    gen_c = float((g_probs[ROUTE_GENERATE] * p_lm[v_win]).item())
                    copy_c = max(0.0, float(best_v_prob.item()) - gen_c)
                    copy_contrib_sum += copy_c
                    gen_contrib_sum += gen_c
                    if copy_c > gen_c:
                        n_copy_dom += 1
                    else:
                        n_gen_dom += 1
                    if v_win in eos_token_ids:
                        hit_eos = True
                        break
                    emit_ids = [v_win]

            gen_ids.extend(emit_ids)
            if len(gen_ids) >= int(max_new_tokens):
                break

            step_in = torch.tensor([emit_ids], dtype=torch.long, device=emb_dev)
            self._capture_mid_active = False
            self._capture_last_active = use_gate_live
            self._captured_last = None
            try:
                out = self.llm(input_ids=step_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_logits = out.logits[0, -1, :]
                h_last_step = self._captured_last[0, -1, :] if (use_gate_live and self._captured_last is not None) else None
            finally:
                self._capture_last_active = False

        denom = max(1, n_decisions)
        return {
            "generated_ids": gen_ids,
            "n_gen_tokens": len(gen_ids),
            "truncated": (not hit_eos) and (len(gen_ids) >= int(max_new_tokens)),
            "hit_eos": hit_eos,
            "trace": {
                "n_decisions": n_decisions,
                "n_macro_events": n_macro_events,
                "n_macro_by_var": n_macro_by_var,
                "n_budget_masked": n_budget_masked,
                "fallback_no_src": fallback_no_src,
                "n_copy_dom": n_copy_dom,
                "n_gen_dom": n_gen_dom,
                "mean_g_copy": round(g_sums[0] / denom, 5) if use_gate_live else None,
                "mean_g_redact": round(g_sums[1] / denom, 5) if use_gate_live else None,
                "mean_g_generate": round(g_sums[2] / denom, 5) if use_gate_live else None,
                "mean_copy_contrib": round(copy_contrib_sum / max(1, n_copy_dom + n_gen_dom), 5) if use_gate_live else None,
                "mean_gen_contrib": round(gen_contrib_sum / max(1, n_copy_dom + n_gen_dom), 5) if use_gate_live else None,
            },
        }
