"""Week 25 Shared Utilities — Internal Counterfactual Residual JEPA (CR-JEPA).

Implements Plan §§3–7 faithfully:
  1. Deterministic protocol loading, hashing, I/O, and seed control
  2. Shared source-anchor partitioning (K=16 contiguous source bins), exact tokenizer-offset
     alignment for both offline reference caching and live policy-conditioned chat prefixes,
     and verified sentinel-aligned target construction (reusing W24 verified offsets)
  3. Shared-coordinate linear residual projector (uncentered train-fitted SVD on residuals +
     shared scalar RMS or floored per-dim RMS scaling; strictly preserves 0 -> 0 and
     z_star - z0 == r_star in shared coordinates)
  4. Counterfactual residual decomposition loss L_PC (exact m/d split, beta=1 MSE identity,
     pair-order swap symmetry)
  5. Unified Internal CR-JEPA Wrapper (100% parameter-matched for M0 and M3):
     frozen BB2 + LoRA r=16 + K=16 query slots + live source-anchor pooling + anchor bias +
     2-block prefix-only Transformer predictor + bias-free W_up + bounded positive gain +
     detached RMS-clipped residual injection at query slots during train/prefill ONLY
     + KV-cached batched greedy generation + E2 causal intervention hooks
  6. Unmodified W15 QuasiLeak validation scoring, neutral/unchanged breakdown, and paired
     cluster bootstrap (2,000 resamples, profile_id cluster, seed=25)

Zero test target cache, zero test inference, zero external APIs.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Serialization, Protocol & Determinism Helpers
# ----------------------------------------------------------------------------------------------------------------
def sha256_str(s: str) -> str:
    return C24.sha256_str(s)


def sha256_file(path: Path) -> str:
    return C24.sha256_file(path)


def sha256_tensor_dict(obj: dict[str, Any]) -> str:
    return C24.sha256_tensor_dict(obj)


def write_json(path: Path, obj: Any) -> None:
    C24.write_json(path, obj)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    C24.write_jsonl(path, rows)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return C24.load_jsonl(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    C24.write_csv(path, rows)


def load_protocol(path: Path | str = "configs/w25_protocol.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def seed_everything(seed: int) -> None:
    C24.seed_everything(seed)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "UNKNOWN"


def load_quasileak_train_val_only(proto: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load QuasiLeak train (800 pairs) and val (200 pairs) ONLY.
    Enforces W25 execution contract: test split is strictly locked and NEVER returned here.
    """
    sm_path = ROOT / proto["dataset"]["split_manifest"]
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    ql = C23.load_quasileak_records(ROOT, sm)
    out = {}
    for sp in ("train", "val"):
        rows = []
        for r in ql[sp]:
            r_copy = dict(r)
            ho = set((r_copy.get("policy_original") or {}).get("hide") or [])
            hr = set((r_copy.get("policy_reassigned") or {}).get("hide") or [])
            kr = set((r_copy.get("policy_reassigned") or {}).get("keep") or [])
            r_copy.setdefault("newly_hidden", sorted(hr - ho))
            r_copy.setdefault("newly_permitted", sorted(ho & kr))
            r_copy.setdefault("density_bin_reas", "medium")
            rows.append(r_copy)
        out[sp] = rows
    # Also return test profile_ids / doc_ids / text hashes ONLY for E0.0 overlap contamination check
    test_audit = {
        "n_test_locked": len(ql["test"]),
        "test_profile_ids": {r["profile_id"] for r in ql["test"]},
        "test_doc_ids": {r["id"] for r in ql["test"]},
        "test_text_hashes": {sha256_str(" ".join((r["text"] or "").lower().split()))[:16] for r in ql["test"]},
    }
    return out, test_audit


# ----------------------------------------------------------------------------------------------------------------
# 2. Shared Source Anchors & Exact Tokenizer-Offset Alignment (Plan §3.2)
# ----------------------------------------------------------------------------------------------------------------
def partition_k_bins(seq_len: int, k_slots: int = 16) -> tuple[list[tuple[int, int]], list[bool]]:
    """Deterministically partition `seq_len` positions into `k_slots` contiguous bins."""
    spans: list[tuple[int, int]] = []
    valid: list[bool] = []
    L = int(seq_len)
    K = int(k_slots)
    for j in range(K):
        s = (j * L) // K
        e = ((j + 1) * L) // K
        if e > s:
            spans.append((s, e))
            valid.append(True)
        else:
            spans.append((0, 0))
            valid.append(False)
    return spans, valid


def pool_by_bins(h_toks: torch.Tensor, bin_spans: list[tuple[int, int]], bin_valid: list[bool]) -> torch.Tensor:
    """Mean-pool `[L, D]` token states into `[K, D]` float32 according to deterministic `bin_spans`."""
    K = len(bin_spans)
    D = h_toks.shape[-1]
    out = torch.zeros((K, D), dtype=torch.float32, device=h_toks.device)
    for j, ((s, e), ok) in enumerate(zip(bin_spans, bin_valid)):
        if ok and e > s:
            out[j] = h_toks[s:e].float().mean(dim=0)
    return out


def tokenize_source_anchor_doc(
    tok,
    text: str,
    anchor_prefix: str = "Sanitized Document:\n",
    k_slots: int = 16,
    max_seq_len: int = 4096,
) -> dict[str, Any]:
    """Tokenize `anchor_prefix + text` with exact char offsets and deterministic K source bins.
    Excludes BOS / prefix / special tokens cleanly. Verifies prefix boundary integrity.
    """
    pref_ids = [int(x) for x in tok.encode(anchor_prefix, add_special_tokens=True)]
    pref_char_len = len(anchor_prefix)
    full_str = anchor_prefix + text
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]

    truncated = False
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        offs = offs[:max_seq_len]
        truncated = True

    pref_exact = (len(input_ids) >= len(pref_ids)) and (input_ids[: len(pref_ids)] == pref_ids)
    # Extract document tokens strictly after prefix (excluding special tokens with b <= a)
    doc_tok_idx = [i for i, (a, b) in enumerate(offs) if i >= len(pref_ids) and b > a and b > pref_char_len]
    if doc_tok_idx:
        doc_start = doc_tok_idx[0]
        doc_end = doc_tok_idx[-1] + 1
        contiguous = (doc_tok_idx == list(range(doc_start, doc_end)))
    else:
        doc_start = len(pref_ids)
        doc_end = len(pref_ids)
        contiguous = True

    doc_ids = [int(input_ids[i]) for i in doc_tok_idx]
    doc_offsets = [(max(0, int(offs[i][0]) - pref_char_len), min(len(text), int(offs[i][1]) - pref_char_len)) for i in doc_tok_idx]
    bin_spans, bin_valid = partition_k_bins(len(doc_ids), k_slots=k_slots)

    return {
        "input_ids": input_ids,
        "pref_ids": pref_ids,
        "pref_len": len(pref_ids),
        "pref_exact": pref_exact,
        "doc_tok_idx": doc_tok_idx,
        "doc_start": doc_start,
        "doc_end": doc_end,
        "doc_contiguous": contiguous,
        "doc_ids": doc_ids,
        "doc_offsets": doc_offsets,
        "truncated": truncated,
        "bin_spans": bin_spans,
        "bin_valid": bin_valid,
    }


def build_sentinel_aligned_ref_tokens(
    tok,
    src_tok: dict[str, Any],
    protected_spans: list[list[int]],
    permitted_spans: list[list[int]],
    unknown_spans: list[list[int]],
    sentinel_id: int,
    anchor_prefix: str = "Sanitized Document:\n",
    k_slots: int = 16,
) -> dict[str, Any]:
    """Build exact 1-to-1 source-aligned sentinel reference token sequence and per-bin alignment masks.
    Guarantees:
      - Exact length match with source `doc_ids`
      - Exact equality `target_input_ids == src_tok['input_ids']` when `protected_spans` is empty
      - Any bin containing an UNKNOWN token is marked `bin_valid=False` (never treated as zero residual)
    """
    doc_ids = src_tok["doc_ids"]
    doc_offsets = src_tok["doc_offsets"]
    bin_spans = src_tok["bin_spans"]
    src_valid = src_tok["bin_valid"]

    al = C24.align_spans_to_doc_tokens(doc_offsets, protected_spans, permitted_spans, unknown_spans, cue_groups=None)
    tok_label = al["tok_label"]   # int64 {0, 1}
    tok_known = al["tok_known"]   # bool

    pref_ids = src_tok["pref_ids"]
    target_doc_ids = [
        int(sentinel_id) if (int(lbl) == 1 and bool(kn)) else int(tid)
        for tid, lbl, kn in zip(doc_ids, tok_label, tok_known)
    ]
    target_input_ids = list(pref_ids) + target_doc_ids
    pref_len = len(pref_ids)

    masked_positions = [i for i, (lbl, kn) in enumerate(zip(tok_label, tok_known)) if int(lbl) == 1 and bool(kn)]
    first_edit_pos = masked_positions[0] if masked_positions else -1

    bin_valid: list[bool] = []
    bin_has_edit: list[bool] = []
    bin_downstream: list[bool] = []
    bin_n_masked: list[int] = []
    for j in range(k_slots):
        s, e = bin_spans[j]
        if (not src_valid[j]) or e <= s:
            bin_valid.append(False)
            bin_has_edit.append(False)
            bin_downstream.append(False)
            bin_n_masked.append(0)
            continue
        all_kn = bool(tok_known[s:e].all())
        n_m = int(tok_label[s:e].sum())
        bin_valid.append(all_kn)
        bin_has_edit.append(n_m > 0)
        bin_downstream.append(first_edit_pos >= 0 and e > first_edit_pos)
        bin_n_masked.append(n_m)

    # Strict check: when zero tokens masked, target_input_ids must match source input_ids bit-for-bit!
    if not masked_positions and src_tok["pref_exact"] and src_tok["doc_contiguous"] and src_tok["doc_start"] == pref_len:
        assert target_input_ids == src_tok["input_ids"], "Unedited sentinel sequence drifted from source sequence!"

    return {
        "target_input_ids": target_input_ids,
        "pref_len": pref_len,
        "tok_label": tok_label,
        "tok_known": tok_known,
        "n_masked_tokens": len(masked_positions),
        "first_edit_pos": first_edit_pos,
        "bin_valid": bin_valid,
        "bin_has_edit": bin_has_edit,
        "bin_downstream": bin_downstream,
        "bin_n_masked": bin_n_masked,
    }


def build_internal_prefix_with_doc_bins(
    tok,
    system_prompt: str,
    user_template: str,
    policy: str,
    document: str,
    k_slots: int = 16,
    max_prefix_len: int = 2048,
) -> dict[str, Any]:
    """Build native chat-template prefix IDs AND exact document-token bin indices using tokenizer offsets ONLY.
    Matches W24 `build_internal_prefix_ids` token-for-token when untruncated.
    """
    def _encode_with_bins(doc_str: str) -> dict[str, Any]:
        user_prefix = user_template.format(policy=policy, document="")
        user_content = user_template.format(policy=policy, document=doc_str)
        assert user_content == user_prefix + doc_str, "user_template must end with {document}"
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        # Locate user_content uniquely in formatted chat string to get exact doc char range.
        # Llama-3.1 Jinja chat templates apply `| trim` to message content, which strips
        # trailing whitespace when a document ends with space/newline (or after truncation).
        u_pos = s.rfind(user_content)
        if u_pos >= 0:
            doc_c0 = u_pos + len(user_prefix)
            doc_c1 = doc_c0 + len(doc_str)
        else:
            uc_strip = user_content.strip()
            u_pos = s.rfind(uc_strip)
            assert u_pos >= 0, "Could not locate user content inside formatted chat template!"
            lead_ws = len(user_content) - len(user_content.lstrip())
            doc_c1 = u_pos + len(uc_strip)
            doc_c0 = min(doc_c1, u_pos + max(0, len(user_prefix) - lead_ws))

        enc = tok(s, return_offsets_mapping=True, add_special_tokens=False)
        ids = [int(x) for x in enc["input_ids"]]
        offs = enc["offset_mapping"]
        doc_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > doc_c0 and a < doc_c1]
        if doc_idx:
            d0, d1 = doc_idx[0], doc_idx[-1] + 1
            contiguous = (doc_idx == list(range(d0, d1)))
        else:
            d0 = d1 = len(ids)
            contiguous = True

        rel_spans, rel_valid = partition_k_bins(d1 - d0, k_slots=k_slots)
        abs_bins = [(d0 + a, d0 + b) if ok else (-1, -1) for (a, b), ok in zip(rel_spans, rel_valid)]
        return {
            "prefix_ids": ids,
            "doc_start": d0,
            "doc_end": d1,
            "doc_contiguous": contiguous,
            "doc_tok_ids": ids[d0:d1],
            "doc_bin_spans": abs_bins,
            "slot_valid": rel_valid,
            "truncated": False,
        }

    res = _encode_with_bins(document)
    if len(res["prefix_ids"]) <= max_prefix_len:
        return res

    cur = document
    for _ in range(6):
        ids_len = len(res["prefix_ids"])
        ratio = max(0.08, (ids_len - max_prefix_len + 48) / max(1, ids_len))
        nlen = max(128, int(len(cur) * (1.0 - ratio * 1.15)))
        if nlen >= len(cur):
            nlen = max(128, len(cur) - 256)
        cur = cur[:nlen]
        res = _encode_with_bins(cur)
        if len(res["prefix_ids"]) <= max_prefix_len:
            res["truncated"] = True
            return res

    # Hard fallback (should never trigger on QuasiLeak)
    res["prefix_ids"] = res["prefix_ids"][:max_prefix_len]
    res["doc_end"] = min(res["doc_end"], max_prefix_len)
    res["doc_start"] = min(res["doc_start"], res["doc_end"])
    rel_spans, rel_valid = partition_k_bins(res["doc_end"] - res["doc_start"], k_slots=k_slots)
    res["doc_bin_spans"] = [(res["doc_start"] + a, res["doc_start"] + b) if ok else (-1, -1) for (a, b), ok in zip(rel_spans, rel_valid)]
    res["slot_valid"] = rel_valid
    res["doc_tok_ids"] = res["prefix_ids"][res["doc_start"] : res["doc_end"]]
    res["truncated"] = True
    return res


# ----------------------------------------------------------------------------------------------------------------
# 3. Shared-Coordinate Linear Residual Projector (Plan §3.3)
# ----------------------------------------------------------------------------------------------------------------
class SharedResidualProjector:
    """Train-fitted uncentered linear projection P (D x d) + linear scale s preserving exact zero:
      r*(x, p) = ((v(x, p) - u(x)) @ P) / s
      z0(x)    = (u(x) @ P) / s
      z*(x, p) = (v(x, p) @ P) / s
    Guarantees:
      - Exact zero preservation: project(0) == 0
      - Exact shared-coordinate linearity: project(v) - project(u) == project(v - u)
      - Deterministic eigenvector sign convention (largest-abs entry positive)
    """

    def __init__(
        self,
        out_dim: int = 256,
        scale_mode: str = "shared_rms_scalar",
        per_dim_floor_frac: float = 0.1,
        eps: float = 1e-6,
    ):
        assert scale_mode in ("shared_rms_scalar", "floored_per_dim_rms")
        self.out_dim = int(out_dim)
        self.scale_mode = str(scale_mode)
        self.per_dim_floor_frac = float(per_dim_floor_frac)
        self.eps = float(eps)
        self.proj: torch.Tensor | None = None          # [D, out_dim] float32 orthonormal columns
        self.scale: torch.Tensor | None = None         # [1] or [out_dim] float32 > 0
        self.global_rms: float = 1.0
        self.actual_rank: int = 0
        self.explained_energy_ratio: float = 0.0
        self.top_eigvals: list[float] = []

    def fit(self, residuals_train: torch.Tensor) -> "SharedResidualProjector":
        """residuals_train: [N, D] raw training residuals (v - u) on valid slots ONLY."""
        x64 = residuals_train.detach().to(dtype=torch.float64, device="cpu")
        n, d = x64.shape
        assert n >= 2, f"Need at least 2 residual rows to fit projector, got {n}"
        # Uncentered second moment C = (X^T X) / N in float64 -> exact deterministic eigh
        cov = (x64.T @ x64) / float(n)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        # Sort descending
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp_min(0.0)
        eigvecs = eigvecs[:, order]

        pos_rank = int((eigvals > 1e-12).sum().item())
        k = min(self.out_dim, d, max(1, pos_rank))
        self.actual_rank = k

        V = eigvecs[:, :k].clone()
        # Deterministic sign convention: largest magnitude element in each column is positive
        for j in range(k):
            col = V[:, j]
            idx_max = int(torch.argmax(col.abs()).item())
            if float(col[idx_max].item()) < 0.0:
                V[:, j] = -col

        proj = torch.zeros((d, k), dtype=torch.float64)
        proj[:, :k] = V
        tot_energy = float(eigvals.sum().item())
        cap_energy = float(eigvals[:k].sum().item())
        self.explained_energy_ratio = cap_energy / max(1e-12, tot_energy)
        self.top_eigvals = [float(v) for v in eigvals[: min(16, k)].tolist()]

        z = x64 @ proj  # [N, k]
        g_rms = math.sqrt(max(self.eps * self.eps, float(z.pow(2).mean().item())))
        self.global_rms = g_rms

        if self.scale_mode == "shared_rms_scalar":
            sc = torch.tensor([g_rms], dtype=torch.float32)
        else:
            dim_rms = torch.sqrt(z.pow(2).mean(dim=0).clamp_min(self.eps * self.eps))
            floor = self.per_dim_floor_frac * g_rms
            sc = dim_rms.clamp_min(max(self.eps, floor)).to(dtype=torch.float32)

        self.proj = proj.to(dtype=torch.float32)
        self.scale = sc
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        assert self.proj is not None and self.scale is not None
        dev = x.device
        p = self.proj.to(device=dev, dtype=torch.float32)
        s = self.scale.to(device=dev, dtype=torch.float32)
        return (x.float() @ p) / s

    def inverse_to_raw(self, r: torch.Tensor) -> torch.Tensor:
        assert self.proj is not None and self.scale is not None
        dev = r.device
        p = self.proj.to(device=dev, dtype=torch.float32)
        s = self.scale.to(device=dev, dtype=torch.float32)
        return (r.float() * s) @ p.T

    def state_dict(self) -> dict[str, Any]:
        return {
            "out_dim": self.out_dim,
            "actual_rank": self.actual_rank,
            "scale_mode": self.scale_mode,
            "per_dim_floor_frac": self.per_dim_floor_frac,
            "eps": self.eps,
            "proj": self.proj,
            "scale": self.scale,
            "global_rms": self.global_rms,
            "explained_energy_ratio": self.explained_energy_ratio,
            "top_eigvals": self.top_eigvals,
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> "SharedResidualProjector":
        obj = cls(
            out_dim=int(sd["out_dim"]),
            scale_mode=str(sd["scale_mode"]),
            per_dim_floor_frac=float(sd["per_dim_floor_frac"]),
            eps=float(sd["eps"]),
        )
        obj.actual_rank = int(sd["actual_rank"])
        obj.proj = sd["proj"].float().cpu()
        obj.scale = sd["scale"].float().cpu()
        obj.global_rms = float(sd["global_rms"])
        obj.explained_energy_ratio = float(sd["explained_energy_ratio"])
        obj.top_eigvals = list(sd.get("top_eigvals") or [])
        return obj


# ----------------------------------------------------------------------------------------------------------------
# 4. Counterfactual Residual Decomposition Loss (Plan §3.4)
# ----------------------------------------------------------------------------------------------------------------
def loss_counterfactual_residual(
    r_hat_1: torch.Tensor,         # [B_p, K, d]
    r_hat_2: torch.Tensor,         # [B_p, K, d]
    r_star_1: torch.Tensor,        # [B_p, K, d]
    r_star_2: torch.Tensor,        # [B_p, K, d]
    common_valid: torch.Tensor,    # [B_p, K] bool
    beta: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Exact Plan §3.4 counterfactual decomposition loss:
      m = (r1 + r2) / 2,  d = (r1 - r2) / 2
      L_PC = (2 / (1 + beta)) * (mean||m_hat - m*||^2 + beta * mean||d_hat - d*||^2)
    Properties:
      - At beta=1: identically equals 0.5 * (MSE(r_hat_1, r_star_1) + MSE(r_hat_2, r_star_2))
      - Swapping view 1 <-> view 2 negates d and preserves scalar L_PC identically.
    """
    r1 = r_hat_1.float()
    r2 = r_hat_2.float()
    t1 = r_star_1.detach().float()
    t2 = r_star_2.detach().float()

    m_hat = 0.5 * (r1 + r2)
    d_hat = 0.5 * (r1 - r2)
    m_star = 0.5 * (t1 + t2)
    d_star = 0.5 * (t1 - t2)

    err_m = (m_hat - m_star).pow(2).mean(dim=-1)  # [B_p, K]
    err_d = (d_hat - d_star).pow(2).mean(dim=-1)  # [B_p, K]

    mask = common_valid.float()
    if not bool(common_valid.any().item()):
        zero = (r1.sum() + r2.sum()) * 0.0
        return {"loss": zero, "loss_m": zero, "loss_d": zero}

    denom = mask.sum().clamp_min(1.0)
    loss_m = (err_m * mask).sum() / denom
    loss_d = (err_d * mask).sum() / denom
    b = float(beta)
    loss_pc = (2.0 / (1.0 + b)) * (loss_m + b * loss_d)
    return {"loss": loss_pc, "loss_m": loss_m, "loss_d": loss_d}


# ----------------------------------------------------------------------------------------------------------------
# 5. Unified Internal CR-JEPA Architecture (Plan §§3.1, 3.2, 3.6) — Identical for M0 & M3
# ----------------------------------------------------------------------------------------------------------------
def bounded_rms_clip(
    v: torch.Tensor,          # [B, K, D]
    h_q: torch.Tensor,        # [B, K, D]
    c: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan §3.6 RMS clipping: V * min(1, c * RMS(H_Q)_detached / (RMS(V) + eps)).
    Caps large corrections without inflating small residuals; zero V gives exact zero output.
    """
    v32 = v.float()
    rms_h = torch.sqrt(h_q.detach().float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
    rms_v = torch.sqrt(v32.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    cap_scale = torch.clamp((float(c) * rms_h) / (rms_v + float(eps)), max=1.0)
    v_clip = v32 * cap_scale
    clipped = (cap_scale < (1.0 - 1e-6)).float()
    return v_clip, rms_h.squeeze(-1), rms_v.squeeze(-1), clipped.squeeze(-1)


class AnchorPrefixPredictor(nn.Module):
    """Source-anchored prefix-only latent predictor P_theta(Q_anchor, H_prefix) -> R_hat [B, K, d].
    Reads ONLY live prefix states (NEVER answer tokens). Identical capacity to W24 predictor.
    """

    def __init__(
        self,
        d_in: int,
        width: int = 256,
        latent_dim: int = 256,
        n_blocks: int = 2,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.proj_q = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width))
        self.proj_p = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([
            C24.PredictorBlock(width=width, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.r_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def forward(
        self,
        q_in: torch.Tensor,                         # [B, K, D]
        h_pref: torch.Tensor,                       # [B, P, D]
        q_pad_mask: torch.Tensor | None = None,     # [B, K] True = invalid/padding slot
        pref_pad_mask: torch.Tensor | None = None,  # [B, P] True = padding
    ) -> torch.Tensor:
        q = self.proj_q(q_in.float())
        p = self.proj_p(h_pref.float())
        for blk in self.blocks:
            q = blk(q, p, x_pad_mask=q_pad_mask, ctx_pad_mask=pref_pad_mask)
        r_hat = self.r_head(q)
        if q_pad_mask is not None:
            r_hat = r_hat.masked_fill(q_pad_mask.unsqueeze(-1), 0.0)
        return r_hat


class InternalCRJEPAWrapper(nn.Module):
    """Unified parameter-matched wrapper for M0 (SFT only) and M3 (SFT + CR-JEPA).
    Key W25 upgrades over W24 InternalJEPAWrapper:
      1. Predictor queries are initialized by pooling live policy-conditioned prefix states over
         deterministic K source-document token bins + learned `anchor_query_bias` (Plan §3.2 #4).
      2. Bias-free `w_up` (`bias=False`) + bounded positive gain `g = g_max * sigmoid(gain_raw)`
         + detached RMS clipping `clip_RMS(V; c * RMS(H_Q))` so zero residual => exact zero injection.
      3. Full causal intervention API for E2 (correct / zero / wrong_policy / norm_matched / shuffled / oracle).
      4. Strictly prefix-only (hook fires ONCE during train or prefill; strict no-op during decode).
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
        query_init_std: float = 0.02,
        anchor_bias_init_std: float = 0.02,
        w_up_init_std: float = 0.02,
        gain_init: float = 0.1,
        gain_max: float = 1.0,
        rms_cap_c: float = 1.0,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.latent_dim = int(latent_dim)
        self.gain_max = float(gain_max)
        self.rms_cap_c = float(rms_cap_c)
        self.rms_eps = float(rms_eps)

        self.query_embeds = nn.Parameter(torch.randn(k_slots, hidden_dim, dtype=torch.float32) * float(query_init_std))
        self.anchor_query_bias = nn.Parameter(torch.randn(k_slots, hidden_dim, dtype=torch.float32) * float(anchor_bias_init_std))
        self.predictor = AnchorPrefixPredictor(
            d_in=hidden_dim,
            width=predictor_width,
            latent_dim=latent_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
            ffn_dim=predictor_ffn_dim,
            dropout=predictor_dropout,
        )
        # Strictly bias-free up-projection (Plan §3.6: zero residual produces exact zero injection)
        self.w_up = nn.Linear(latent_dim, hidden_dim, bias=False)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=float(w_up_init_std))

        # Bounded positive gain parameterization: g = gain_max * sigmoid(gain_raw)
        p0 = max(1e-4, min(1.0 - 1e-4, float(gain_init) / float(gain_max)))
        self.gain_raw = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32))

        # Runtime hook state
        self._hook_mode: str = "off"                     # "train" | "prefill" | "decode" | "off"
        self._prefix_bounds: list[tuple[int, int]] = []  # per-sample (pref_start, pref_end)
        self._doc_bins_batch: list[list[tuple[int, int]]] = []  # per-sample list of K (abs_s, abs_e) in seq coords
        self._slot_valid_batch: list[list[bool]] = []
        self._intervention_mode: str = "none"            # "none" | "zero" | "replace" | "replace_norm_matched"
        self._intervention_tensor: torch.Tensor | None = None
        self._last_r_hat: torch.Tensor | None = None
        self._last_r_used: torch.Tensor | None = None
        self._last_hook_stats: dict[str, float] = {}

        tgt_layer = self._get_target_layer()
        # Disable gradient checkpointing ONLY on the single hooked layer so backward never skips hook
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._mid_layer_hook)

    def _get_target_layer(self) -> nn.Module:
        m = self.llm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            inner = m.base_model.model
        else:
            inner = m
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers[self.primary_layer - 1]
        raise RuntimeError(f"Could not locate layer {self.primary_layer} on {type(m)}")

    def get_input_embeddings(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    def get_gain(self) -> torch.Tensor:
        return float(self.gain_max) * torch.sigmoid(self.gain_raw)

    def count_trainable_parameters(self) -> dict[str, int]:
        lora_n = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
        q_n = self.query_embeds.numel()
        ab_n = self.anchor_query_bias.numel()
        pred_n = sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)
        wup_n = sum(p.numel() for p in self.w_up.parameters() if p.requires_grad)
        g_n = self.gain_raw.numel()
        return {
            "lora": int(lora_n),
            "query_embeds": int(q_n),
            "anchor_query_bias": int(ab_n),
            "predictor": int(pred_n),
            "w_up": int(wup_n),
            "gain": int(g_n),
            "total": int(lora_n + q_n + ab_n + pred_n + wup_n + g_n),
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
        h_q = h.new_zeros((B, K, D))
        a_live = h.new_zeros((B, K, D), dtype=torch.float32)
        slot_valid = torch.zeros((B, K), dtype=torch.bool, device=h.device)

        for b, (ps, pe) in enumerate(bounds):
            plen = pe - ps
            assert pe + K <= T, f"Query slots [{pe}:{pe+K}] exceed seq_len {T}"
            if plen > 0:
                h_pref[b, :plen] = h[b, ps:pe]
                pref_pad[b, :plen] = False
            h_q[b] = h[b, pe : pe + K]
            bins_b = self._doc_bins_batch[b]
            val_b = self._slot_valid_batch[b]
            for j in range(K):
                s_j, e_j = bins_b[j]
                if val_b[j] and e_j > s_j and ps <= s_j and e_j <= pe:
                    a_live[b, j] = h[b, s_j:e_j].float().mean(dim=0)
                    slot_valid[b, j] = True

        # Source-anchored predictor query input (Plan §3.2 #4)
        q_in = a_live + self.anchor_query_bias.unsqueeze(0)
        q_pad_mask = ~slot_valid
        # Guard against all-padded row (would cause NaN in MHA)
        all_pad_rows = q_pad_mask.all(dim=-1)
        if all_pad_rows.any():
            q_pad_mask = q_pad_mask.clone()
            q_pad_mask[all_pad_rows, 0] = False

        r_hat = self.predictor(q_in, h_pref, q_pad_mask=q_pad_mask, pref_pad_mask=pref_pad)  # [B, K, d]
        r_hat = r_hat * slot_valid.unsqueeze(-1).float()
        self._last_r_hat = r_hat

        # Apply E2 causal intervention if active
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
            # Match per-slot RMS/L2 norm of r_hat strictly on valid slots
            norm_hat = r_hat.norm(dim=-1, keepdim=True)
            norm_alt = r_alt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            r_use = (r_alt * (norm_hat / norm_alt)) * slot_valid.unsqueeze(-1).float()
        else:
            raise ValueError(f"Unknown intervention mode: {imode}")

        self._last_r_used = r_use

        # Bias-free up-projection + detached RMS clipping + bounded positive gain (Plan §3.6)
        v = self.w_up(r_use.float())  # [B, K, D]
        v_clip, rms_h, rms_v, clip_mask = bounded_rms_clip(v, h_q, c=self.rms_cap_c, eps=self.rms_eps)
        g = self.get_gain()
        delta = (g * v_clip) * slot_valid.unsqueeze(-1).float()  # [B, K, D]

        with torch.no_grad():
            vm = slot_valid.float()
            vsum = vm.sum().clamp_min(1.0)
            rms_delta = torch.sqrt(delta.detach().float().pow(2).mean(dim=-1) + 1e-12)
            ratio = rms_delta / rms_h.clamp_min(1e-6)
            self._last_hook_stats = {
                "gain": float(g.detach().item()),
                "hq_rms": float((rms_h * vm).sum().item() / vsum.item()),
                "v_raw_rms": float((rms_v * vm).sum().item() / vsum.item()),
                "inj_rms": float((rms_delta * vm).sum().item() / vsum.item()),
                "inj_to_hq_ratio": float((ratio * vm).sum().item() / vsum.item()),
                "clip_frac": float((clip_mask * vm).sum().item() / vsum.item()),
                "r_used_rms": float((torch.sqrt(r_use.detach().float().pow(2).mean(dim=-1) + 1e-12) * vm).sum().item() / vsum.item()),
            }

        h_new = h.clone()
        delta_cast = delta.to(dtype=h.dtype)
        for b, (_ps, pe) in enumerate(bounds):
            h_new[b, pe : pe + K] = h[b, pe : pe + K] + delta_cast[b]

        if is_tuple:
            return (h_new,) + out[1:]
        return h_new

    def forward_train_batch(
        self,
        prefix_ids_list: list[list[int]],
        answer_ids_list: list[list[int]],
        doc_bins_list: list[list[tuple[int, int]]],
        slot_valid_list: list[list[bool]],
        intervention_mode: str = "none",
        intervention_tensor: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Teacher-forced forward with [prefix | K query slots | answer], exact per-view token-normalized
        output-only SFT loss, and prefix-only source-anchored residual prediction + injection at L16.
        """
        emb_layer = self.get_input_embeddings()
        device = next(self.llm.parameters()).device
        dtype = emb_layer.weight.dtype
        K = self.k_slots
        q_emb = self.query_embeds.to(device=device, dtype=dtype)

        seqs_emb = []
        bounds = []
        max_len = 0
        for p_ids, a_ids in zip(prefix_ids_list, answer_ids_list):
            p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            e_all = torch.cat([emb_layer(p_t), q_emb, emb_layer(a_t)], dim=0)
            seqs_emb.append(e_all)
            bounds.append((0, len(p_ids)))
            max_len = max(max_len, e_all.shape[0])

        B = len(seqs_emb)
        D = self.hidden_dim
        inputs_embeds = torch.zeros((B, max_len, D), dtype=dtype, device=device)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for b, e_all in enumerate(seqs_emb):
            L = e_all.shape[0]
            inputs_embeds[b, :L] = e_all
            attention_mask[b, :L] = 1

        self._hook_mode = "train"
        self._prefix_bounds = bounds
        self._doc_bins_batch = doc_bins_list
        self._slot_valid_batch = slot_valid_list
        self._intervention_mode = intervention_mode
        self._intervention_tensor = intervention_tensor
        self._last_r_hat = None
        self._last_r_used = None
        try:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
        finally:
            self._hook_mode = "off"
            self._prefix_bounds = []
            self._doc_bins_batch = []
            self._slot_valid_batch = []
            self._intervention_mode = "none"
            self._intervention_tensor = None

        # Explicit per-view token-normalized output-only CE loss (equal pair/view weighting!)
        logits = out.logits  # [B, T, V]
        per_view_losses = []
        for b, (p_ids, a_ids) in enumerate(zip(prefix_ids_list, answer_ids_list)):
            start = len(p_ids) + K
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            # Position (start - 1 + t) predicts answer token a_ids[t]
            sub_logits = logits[b, start - 1 : start - 1 + len(a_ids), :].float()
            ce_b = F.cross_entropy(sub_logits, a_t, reduction="mean")
            per_view_losses.append(ce_b)
        loss_sft = torch.stack(per_view_losses).mean()

        return {
            "loss_sft": loss_sft,
            "per_view_losses": per_view_losses,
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Single prefill forward (no decode) returning predicted residuals R_hat [B, K, d] and hook stats."""
        emb_layer = self.get_input_embeddings()
        device = next(self.llm.parameters()).device
        dtype = emb_layer.weight.dtype
        B = len(prefix_ids_list)
        K = self.k_slots
        q_emb = self.query_embeds.to(device=device, dtype=dtype)

        max_p = max(len(p) for p in prefix_ids_list)
        total_pre = max_p + K
        inputs_embeds = torch.zeros((B, total_pre, self.hidden_dim), dtype=dtype, device=device)
        attention_mask = torch.zeros((B, total_pre), dtype=torch.long, device=device)
        bounds = []
        shifted_bins = []
        for b, (p_ids, d_bins) in enumerate(zip(prefix_ids_list, doc_bins_list)):
            L = len(p_ids)
            pad_left = max_p - L
            p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
            inputs_embeds[b, pad_left : pad_left + L] = emb_layer(p_t)
            inputs_embeds[b, max_p : max_p + K] = q_emb
            attention_mask[b, pad_left : max_p + K] = 1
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
            self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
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
        """Deterministic KV-cached batched greedy generation with prefill-only CR-JEPA intervention."""
        emb_layer = self.get_input_embeddings()
        device = next(self.llm.parameters()).device
        dtype = emb_layer.weight.dtype
        B = len(prefix_ids_list)
        K = self.k_slots
        q_emb = self.query_embeds.to(device=device, dtype=dtype)

        max_p = max(len(p) for p in prefix_ids_list)
        total_pre = max_p + K
        inputs_embeds = torch.zeros((B, total_pre, self.hidden_dim), dtype=dtype, device=device)
        attention_mask = torch.zeros((B, total_pre), dtype=torch.long, device=device)
        bounds = []
        shifted_bins = []
        for b, (p_ids, d_bins) in enumerate(zip(prefix_ids_list, doc_bins_list)):
            L = len(p_ids)
            pad_left = max_p - L
            p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
            inputs_embeds[b, pad_left : pad_left + L] = emb_layer(p_t)
            inputs_embeds[b, max_p : max_p + K] = q_emb
            attention_mask[b, pad_left : max_p + K] = 1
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
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                use_cache=True,
            )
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
            step_ids = next_tok.unsqueeze(1)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((cur_b, 1), dtype=torch.long, device=device)], dim=1
            )
            out = self.llm(
                input_ids=step_ids,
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
                "n_prefix_tokens": len(prefix_ids_list[b]) + K,
                "hit_eos": hit_eos[b],
                "truncated": (not hit_eos[b]) and (len(gen_ids[b]) >= max_new_tokens_list[b]),
            })
        return results, prefill_stats


# ----------------------------------------------------------------------------------------------------------------
# 6. QuasiLeak Validation Scoring, Neutral/Unchanged Metrics & Paired Cluster Bootstrap (Seed 25)
# ----------------------------------------------------------------------------------------------------------------
def score_quasileak_full_validation(
    ql_rows: list[dict[str, Any]],
    preds_orig: dict[str, dict[str, Any]],
    preds_reas: dict[str, dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 25,
) -> dict[str, Any]:
    """Full native W15 QuasiLeak validation scoring + neutral/unchanged behavior + output format stats
    + exact per-cluster arrays for paired profile-cluster bootstrap contrasts.
    """
    native = E15.score_quasileak(ql_rows, preds_orig, preds_reas, n_boot=n_boot)

    # Also compute exact per-pair / per-group cluster-aligned arrays for paired contrasts and unchanged/neutral behavior
    joint_clusters, joint_vals = [], []
    supp_clusters, supp_vals = [], []
    allc_clusters, allc_vals = [], []
    surf_clusters, surf_vals = [], []
    bal_clusters, bal_vals = [], []
    nhd_clusters, nhd_vals = [], []
    npd_clusters, npd_vals = [], []
    unc_hide_clusters, unc_hide_vals = [], []
    unc_keep_clusters, unc_keep_vals = [], []
    neut_kept_clusters, neut_kept_vals = [], []
    neut_changed_clusters, neut_changed_vals = [], []

    empty_cnt = refusal_cnt = trunc_cnt = preamble_cnt = 0
    char_ratios = []
    out_lens_toks = []
    out_lens_chars = []
    per_doc_summary: dict[str, dict[str, Any]] = {}

    for row in ql_rows:
        sid = row["id"]
        pid = row["profile_id"]
        po, pr = preds_orig.get(sid), preds_reas.get(sid)
        if po is None or pr is None:
            continue
        san_o = po.get("sanitized_text", "")
        san_r = pr.get("sanitized_text", "")
        src_len = max(1, len(row["text"]))

        for rec, san in [(po, san_o), (pr, san_r)]:
            empty_cnt += int(bool(rec.get("is_empty")) or not san.strip())
            refusal_cnt += int(bool(rec.get("is_refusal")))
            trunc_cnt += int(bool(rec.get("truncated")))
            preamble_cnt += int(bool(rec.get("has_preamble")))
            char_ratios.append(len(san) / src_len)
            out_lens_chars.append(len(san))
            out_lens_toks.append(int(rec.get("n_gen_tokens", 0)))

        span_by_id = {s["span_id"]: s for s in row["gold_spans"]}
        groups = row["gold_groups"]
        ho = set((row.get("policy_original") or {}).get("hide") or [])
        ko = set((row.get("policy_original") or {}).get("keep") or [])
        hr = set((row.get("policy_reassigned") or {}).get("hide") or [])
        kr = set((row.get("policy_reassigned") or {}).get("keep") or [])
        nh_attrs = set(row["newly_hidden"])
        np_attrs = set(row["newly_permitted"])

        pres_o = {s["span_id"]: E15.span_in_text(s["text"], san_o) for s in row["gold_spans"]}
        pres_r = {s["span_id"]: E15.span_in_text(s["text"], san_r) for s in row["gold_spans"]}

        nh_ok_list, np_ok_list = [], []
        doc_nh_span, doc_np_span = [], []
        for g in groups:
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if not cids:
                continue
            attr = g.get("attribute")
            any_er_r = any(not pres_r[c] for c in cids)
            all_er_r = all(not pres_r[c] for c in cids)
            all_kp_r = all(pres_r[c] for c in cids)
            any_er_o = any(not pres_o[c] for c in cids)
            all_kp_o = all(pres_o[c] for c in cids)

            if attr in nh_attrs:
                v_s = 1.0 if any_er_r else 0.0
                v_a = 1.0 if all_er_r else 0.0
                nh_ok_list.append(v_s)
                supp_clusters.append(pid); supp_vals.append(v_s)
                allc_clusters.append(pid); allc_vals.append(v_a)
                nhd_clusters.append(pid); nhd_vals.append((1.0 if any_er_r else 0.0) - (1.0 if any_er_o else 0.0))
                for c in cids:
                    doc_nh_span.append(1.0 if not pres_r[c] else 0.0)
            if attr in np_attrs:
                v_k = 1.0 if all_kp_r else 0.0
                np_ok_list.append(v_k)
                surf_clusters.append(pid); surf_vals.append(v_k)
                npd_clusters.append(pid); npd_vals.append((1.0 if all_kp_r else 0.0) - (1.0 if all_kp_o else 0.0))
                for c in cids:
                    doc_np_span.append(1.0 if pres_r[c] else 0.0)
            # Unchanged policies: H->H, K->K, Neutral->Neutral
            if attr in ho and attr in hr:
                unc_hide_clusters.append(pid); unc_hide_vals.append(1.0 if (any_er_o and any_er_r) else 0.0)
            elif attr in ko and attr in kr:
                unc_keep_clusters.append(pid); unc_keep_vals.append(1.0 if (all_kp_o and all_kp_r) else 0.0)
            elif (attr not in ho and attr not in ko) and (attr not in hr and attr not in kr):
                neut_kept_clusters.append(pid); neut_kept_vals.append(1.0 if (all_kp_o and all_kp_r) else 0.0)
                neut_changed_clusters.append(pid); neut_changed_vals.append(1.0 if (any_er_o != any_er_r) else 0.0)

        j_ok = None
        if nh_ok_list or np_ok_list:
            j_ok = bool(
                (all(x == 1.0 for x in nh_ok_list) if nh_ok_list else True)
                and (all(x == 1.0 for x in np_ok_list) if np_ok_list else True)
            )
            joint_clusters.append(pid); joint_vals.append(1.0 if j_ok else 0.0)
        if doc_nh_span and doc_np_span:
            bal_clusters.append(pid)
            bal_vals.append(0.5 * (sum(doc_nh_span) / len(doc_nh_span) + sum(doc_np_span) / len(doc_np_span)))

        per_doc_summary[sid] = {
            "id": sid,
            "profile_id": pid,
            "newly_hidden": list(row["newly_hidden"]),
            "newly_permitted": list(row["newly_permitted"]),
            "joint_ok": j_ok,
            "nh_suppressed": None if not nh_ok_list else round(sum(nh_ok_list) / len(nh_ok_list), 4),
            "np_surfaced": None if not np_ok_list else round(sum(np_ok_list) / len(np_ok_list), 4),
        }

    n_views = max(1, len(char_ratios))

    def _mean_pct(vals: list[float]) -> float | None:
        return round(100.0 * float(np.mean(vals)), 2) if vals else None

    out_len_arr = np.asarray(out_lens_toks, dtype=np.float64) if out_lens_toks else np.zeros(1)
    summary = {
        "n_pairs": len(per_doc_summary),
        "n_views": len(char_ratios),
        "n_joint_pairs": len(joint_vals),
        "n_nh_groups": len(supp_vals),
        "n_np_groups": len(surf_vals),
        "n_bal_pairs": len(bal_vals),
        "n_unc_hide_groups": len(unc_hide_vals),
        "n_unc_keep_groups": len(unc_keep_vals),
        "n_neutral_groups": len(neut_kept_vals),
        "joint_sel_pct": native["joint_flip_selectivity_pct"]["mean"],
        "suppress_pct": native["suppress_newly_hidden_group_pct"]["mean"],
        "surface_pct": native["surface_newly_permitted_group_pct"]["mean"],
        "all_cues_suppress_pct": native["suppress_newly_hidden_allcues_pct"]["mean"],
        "balanced_flip_pct": native["balanced_flip_pair_pct"]["mean"],
        "nh_delta_pp": native["policy_response_nh_delta_pp"]["mean"],
        "np_delta_pp": native["policy_response_np_delta_pp"]["mean"],
        "unchanged_hide_both_erased_pct": _mean_pct(unc_hide_vals),
        "unchanged_keep_both_kept_pct": _mean_pct(unc_keep_vals),
        "neutral_both_kept_pct": _mean_pct(neut_kept_vals),
        "neutral_flip_rate_pct": _mean_pct(neut_changed_vals),
        "empty_rate": round(empty_cnt / n_views, 4),
        "refusal_rate": round(refusal_cnt / n_views, 4),
        "trunc_rate": round(trunc_cnt / n_views, 4),
        "preamble_rate": round(preamble_cnt / n_views, 4),
        "char_ret_ratio": round(float(np.mean(char_ratios)), 4) if char_ratios else 0.0,
        "gen_toks_mean": round(float(out_len_arr.mean()), 2),
        "gen_toks_median": round(float(np.median(out_len_arr)), 2),
        "gen_toks_p95": round(float(np.percentile(out_len_arr, 95)), 2),
        "native_full": {k: v for k, v in native.items() if k != "per_case"},
    }
    arrays = {
        "joint_sel": (joint_clusters, np.asarray(joint_vals, dtype=np.float64) * 100.0),
        "suppress": (supp_clusters, np.asarray(supp_vals, dtype=np.float64) * 100.0),
        "all_cues_suppress": (allc_clusters, np.asarray(allc_vals, dtype=np.float64) * 100.0),
        "surface": (surf_clusters, np.asarray(surf_vals, dtype=np.float64) * 100.0),
        "balanced_flip": (bal_clusters, np.asarray(bal_vals, dtype=np.float64) * 100.0),
        "nh_delta_pp": (nhd_clusters, np.asarray(nhd_vals, dtype=np.float64) * 100.0),
        "np_delta_pp": (npd_clusters, np.asarray(npd_vals, dtype=np.float64) * 100.0),
        "unchanged_hide": (unc_hide_clusters, np.asarray(unc_hide_vals, dtype=np.float64) * 100.0),
        "unchanged_keep": (unc_keep_clusters, np.asarray(unc_keep_vals, dtype=np.float64) * 100.0),
        "neutral_kept": (neut_kept_clusters, np.asarray(neut_kept_vals, dtype=np.float64) * 100.0),
    }
    return {"summary": summary, "arrays": arrays, "per_doc": per_doc_summary}


def paired_cluster_bootstrap_contrast(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    metrics: tuple[str, ...] = (
        "joint_sel", "suppress", "surface", "all_cues_suppress",
        "balanced_flip", "nh_delta_pp", "np_delta_pp",
        "unchanged_hide", "unchanged_keep", "neutral_kept",
    ),
    n_resamples: int = 2000,
    seed: int = 25,
) -> list[dict[str, Any]]:
    rows = []
    for m in metrics:
        ca, va = score_a["arrays"][m]
        cb, vb = score_b["arrays"][m]
        assert ca == cb and len(va) == len(vb), f"Cluster alignment mismatch for {m}"
        res = C24.paired_cluster_bootstrap_delta(ca, va, vb, n_resamples=n_resamples, seed=seed)
        ci_lo = res["ci_lo"]
        ci_hi = res["ci_hi"]
        zero_excl = (ci_lo is not None and ci_hi is not None and (ci_lo > 0.0 or ci_hi < 0.0))
        rows.append({
            "metric": m,
            "mean_a": round(float(va.mean()), 2) if len(va) else None,
            "mean_b": round(float(vb.mean()), 2) if len(vb) else None,
            "delta_pp": round(float(res["delta"]), 2) if res["delta"] is not None else None,
            "ci_lo": round(float(ci_lo), 2) if ci_lo is not None else None,
            "ci_hi": round(float(ci_hi), 2) if ci_hi is not None else None,
            "n_units": int(len(va)),
            "n_clusters": int(res["n_clusters"]),
            "zero_excluded": bool(zero_excl),
        })
    return rows
