"""Week 25 Step E0 — Mathematical Feasibility Audit, Projection Lock & Live BB2 Smoke Tests.

Executes Plan §5 completely (E0.0 through E0.5) strictly on QuasiLeak train/val (ZERO test access,
ZERO end-to-end LoRA training):
  - E0.0: W24 target diagnostics reproduction + alignment/coverage/contamination verification
  - E0.1: W24 relative-position vs W25 shared-anchor; absolute vs residual in identical shared coords
  - E0.2: Common (m*) vs differential (d*) residual decomposition, energy slices, skill, rank, offline probe
  - E0.3: Residual SVD vs Flip SVD vs Random Orthogonal across k in {32,64,128,256} & scale modes; C_nuis audit
  - E0.4: Within-document policy-swap vs policy-blind vs correct controls with profile-cluster bootstrap 95% CIs
  - E0.5: Full unit tests + real-BB2 GPU causal independence, gradient flow, KV-cache, padding & norm-ratio audit
  - Locks `runs/w25/targets/BB2/w25_locked_targets.pt` & `reports/week25_data/manifests/e0_target_lock.json`
  - Emits explicit operational PASS/FAIL verdict against all Plan §5 gates.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tests"))

import test_w25_math_and_causality as T25  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Helper: Profile-Cluster Bootstrap for E0 Scalar/Ratio Statistics
# ----------------------------------------------------------------------------------------------------------------
def cluster_bootstrap_mean(clusters: list[str], vals: np.ndarray, n_boot: int = 2000, seed: int = 25) -> dict[str, Any]:
    if len(vals) == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0, "n_clusters": 0}
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(clusters):
        by_c[c].append(i)
    uniq = sorted(by_c.keys())
    c_sums = np.array([vals[by_c[c]].sum() for c in uniq], dtype=np.float64)
    c_cnts = np.array([len(by_c[c]) for c in uniq], dtype=np.float64)
    pt = float(c_sums.sum() / max(1.0, c_cnts.sum()))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = c_sums[draws].sum(axis=1) / np.maximum(1.0, c_cnts[draws].sum(axis=1))
    boot.sort()
    return {
        "mean": round(pt, 5),
        "ci_lo": round(float(boot[int(0.025 * n_boot)]), 5),
        "ci_hi": round(float(boot[min(n_boot - 1, int(0.975 * n_boot))]), 5),
        "n": int(len(vals)),
        "n_clusters": len(uniq),
    }


def cluster_bootstrap_skill(clusters: list[str], num_sq: np.ndarray, den_sq: np.ndarray, n_boot: int = 2000, seed: int = 25) -> dict[str, Any]:
    """Profile-cluster bootstrap for ratio skill = 1 - sum(num_sq) / sum(den_sq)."""
    tot_den = float(den_sq.sum())
    if len(num_sq) == 0 or tot_den <= 1e-12:
        return {"skill": None, "ci_lo": None, "ci_hi": None, "n": int(len(num_sq)), "n_clusters": 0, "status": "UNDEFINED_ZERO_DENOM"}
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(clusters):
        by_c[c].append(i)
    uniq = sorted(by_c.keys())
    c_num = np.array([num_sq[by_c[c]].sum() for c in uniq], dtype=np.float64)
    c_den = np.array([den_sq[by_c[c]].sum() for c in uniq], dtype=np.float64)
    pt = 1.0 - float(c_num.sum()) / tot_den
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    s_num = c_num[draws].sum(axis=1)
    s_den = np.maximum(1e-12, c_den[draws].sum(axis=1))
    boot = 1.0 - s_num / s_den
    boot.sort()
    return {
        "skill": round(pt, 5),
        "ci_lo": round(float(boot[int(0.025 * n_boot)]), 5),
        "ci_hi": round(float(boot[min(n_boot - 1, int(0.975 * n_boot))]), 5),
        "n": int(len(num_sq)),
        "n_clusters": len(uniq),
        "status": "DEFINED",
    }


# ----------------------------------------------------------------------------------------------------------------
# 2. Lightweight Predictors for E0.1–E0.4 (Ridge, Small MLP, Lightweight Anchor Transformer)
# ----------------------------------------------------------------------------------------------------------------
def fit_predict_ridge_gpu(
    x_tr: torch.Tensor, y_tr: torch.Tensor,
    x_iva: torch.Tensor, y_iva: torch.Tensor,
    x_eval: torch.Tensor,
    alphas: list[float],
    device: str,
) -> tuple[torch.Tensor, float]:
    """Closed-form ridge regression (X^T X + alpha I) W = X^T Y with inner-val alpha selection on GPU."""
    # Standardize features strictly on inner-train
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = torch.cat([(x_tr - mu) / sd, torch.ones((x_tr.shape[0], 1), dtype=torch.float32)], dim=1).to(device)
    Xiva = torch.cat([(x_iva - mu) / sd, torch.ones((x_iva.shape[0], 1), dtype=torch.float32)], dim=1).to(device)
    Xev = torch.cat([(x_eval - mu) / sd, torch.ones((x_eval.shape[0], 1), dtype=torch.float32)], dim=1).to(device)
    Ytr = y_tr.to(device)
    Yiva = y_iva.to(device)

    XtX = Xtr.T @ Xtr  # [F, F]
    XtY = Xtr.T @ Ytr  # [F, d]
    F_dim = XtX.shape[0]
    eye = torch.eye(F_dim, device=device, dtype=torch.float32)
    eye[-1, -1] = 0.0  # do not penalize intercept

    best_a = alphas[0]
    best_mse = float("inf")
    best_W = None
    for a in alphas:
        W = torch.linalg.solve(XtX + float(a) * eye, XtY)
        mse = float(((Xiva @ W) - Yiva).pow(2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_a = float(a)
            best_W = W
    pred = (Xev @ best_W).detach().cpu()
    return pred, best_a


class SmallSlotMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_predict_slot_mlp(
    x_tr: torch.Tensor, y_tr: torch.Tensor,
    x_iva: torch.Tensor, y_iva: torch.Tensor,
    x_eval: torch.Tensor,
    device: str,
    seed: int = 25,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, Any]]:
    C25.seed_everything(seed)
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = ((x_tr - mu) / sd).to(device)
    Ytr = y_tr.to(device)
    Xiva = ((x_iva - mu) / sd).to(device)
    Yiva = y_iva.to(device)
    Xev = ((x_eval - mu) / sd).to(device)

    model = SmallSlotMLP(Xtr.shape[1], Ytr.shape[1], hidden=512, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best_loss = float("inf")
    best_sd = None
    best_ep = 0
    bad = 0
    n = Xtr.shape[0]
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.mse_loss(model(Xiva), Yiva).item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 7:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    with torch.no_grad():
        pred = model(Xev).detach().cpu()
    return pred, {"best_epoch": best_ep, "inner_val_mse": round(best_loss, 5)}


class FrozenAnchorTransformerPredictor(nn.Module):
    """Lightweight 2-block AnchorPrefixPredictor operating on cached frozen (a_live [B, K, D], ctx [B, 2, D])
    for E0.1–E0.4 screening of beta=1 vs beta=2 and shared-anchor vs relpos.
    """

    def __init__(self, d_in: int, d_out: int, k_slots: int = 16, width: int = 256, n_blocks: int = 2, n_heads: int = 4, ffn_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.anchor_bias = nn.Parameter(torch.randn(k_slots, d_in) * 0.02)
        self.pred = C25.AnchorPrefixPredictor(d_in=d_in, width=width, latent_dim=d_out, n_blocks=n_blocks, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)

    def forward(self, a_live: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.pred(a_live + self.anchor_bias.unsqueeze(0), ctx)


def fit_predict_anchor_transformer_pairs(
    a1_tr: torch.Tensor, a2_tr: torch.Tensor, ctx1_tr: torch.Tensor, ctx2_tr: torch.Tensor,
    t1_tr: torch.Tensor, t2_tr: torch.Tensor, cv_tr: torch.Tensor,
    a1_iva: torch.Tensor, a2_iva: torch.Tensor, ctx1_iva: torch.Tensor, ctx2_iva: torch.Tensor,
    t1_iva: torch.Tensor, t2_iva: torch.Tensor, cv_iva: torch.Tensor,
    a1_ev: torch.Tensor, a2_ev: torch.Tensor, ctx1_ev: torch.Tensor, ctx2_ev: torch.Tensor,
    beta: float,
    device: str,
    seed: int = 25,
    epochs: int = 40,
    batch_pairs: int = 32,
    lr: float = 5e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Train FrozenAnchorTransformerPredictor on complete pairs using L_PC(beta).
    Returns: (pred1_ev, pred2_ev, swap_pred1_ev, swap_pred2_ev, info).
    Note: swap_pred1_ev predicts view1 target using view2's live features (within-doc policy swap)!
    """
    C25.seed_everything(seed)
    D = a1_tr.shape[-1]
    K = a1_tr.shape[1]
    d_out = t1_tr.shape[-1]
    model = FrozenAnchorTransformerPredictor(d_in=D, d_out=d_out, k_slots=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    a1_tr_d, a2_tr_d = a1_tr.to(device), a2_tr.to(device)
    c1_tr_d, c2_tr_d = ctx1_tr.to(device), ctx2_tr.to(device)
    t1_tr_d, t2_tr_d, cv_tr_d = t1_tr.to(device), t2_tr.to(device), cv_tr.to(device)

    a1_iv_d, a2_iv_d = a1_iva.to(device), a2_iva.to(device)
    c1_iv_d, c2_iv_d = ctx1_iva.to(device), ctx2_iva.to(device)
    t1_iv_d, t2_iv_d, cv_iv_d = t1_iva.to(device), t2_iva.to(device), cv_iva.to(device)

    n = a1_tr.shape[0]
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_sd = None
    best_ep = 0
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        for st in range(0, n, batch_pairs):
            idx = perm[st : st + batch_pairs]
            opt.zero_grad(set_to_none=True)
            p1 = model(a1_tr_d[idx], c1_tr_d[idx])
            p2 = model(a2_tr_d[idx], c2_tr_d[idx])
            loss = C25.loss_counterfactual_residual(p1, p2, t1_tr_d[idx], t2_tr_d[idx], cv_tr_d[idx], beta=beta)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vp1 = model(a1_iv_d, c1_iv_d)
            vp2 = model(a2_iv_d, c2_iv_d)
            vl = float(C25.loss_counterfactual_residual(vp1, vp2, t1_iv_d, t2_iv_d, cv_iv_d, beta=beta)["loss"].item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 8:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    with torch.no_grad():
        p1_ev = model(a1_ev.to(device), ctx1_ev.to(device)).cpu()
        p2_ev = model(a2_ev.to(device), ctx2_ev.to(device)).cpu()
    # Within-doc policy swap: view1 target receives p2_ev, view2 target receives p1_ev!
    return p1_ev, p2_ev, p2_ev.clone(), p1_ev.clone(), {"best_epoch": best_ep, "inner_val_lpc": round(best_loss, 5)}


# ----------------------------------------------------------------------------------------------------------------
# 3. Comprehensive E0 Evaluation Metric Suite (Shared Coordinates!)
# ----------------------------------------------------------------------------------------------------------------
def evaluate_pair_predictions(
    name: str,
    r_hat_1: torch.Tensor,   # [N_p, K, d]
    r_hat_2: torch.Tensor,   # [N_p, K, d]
    r_star_1: torch.Tensor,  # [N_p, K, d]
    r_star_2: torch.Tensor,  # [N_p, K, d]
    z0_val: torch.Tensor,    # [N_p, K, d]
    common_valid: torch.Tensor,       # [N_p, K] bool
    edited_pair_mask: torch.Tensor,   # [N_p, K] bool (either view directly edited in bin)
    affected_pair_mask: torch.Tensor, # [N_p, K] bool (either view downstream of edit)
    changed_doc_mask: torch.Tensor,   # [N_p] bool (y_edit_orig != y_edit_reas)
    profile_ids: list[str],           # [N_p]
    tr_mean_r: torch.Tensor,          # [d]
    tr_mean_z: torch.Tensor,          # [d]
    tr_mean_d: torch.Tensor,          # [d]
    d_energy_thr: float,              # train-fitted 10th percentile of nonzero ||d*||^2
    n_boot: int = 2000,
    seed: int = 25,
) -> dict[str, Any]:
    """Compute complete Plan §5 E0.1–E0.4 diagnostic metrics in identical shared coordinates."""
    r1, r2 = r_hat_1.float(), r_hat_2.float()
    t1, t2 = r_star_1.float(), r_star_2.float()
    z0 = z0_val.float()
    cv = common_valid.bool()
    Np, K, d = r1.shape

    # Common-coordinate absolute reconstructions: z_hat = z0 + r_hat, z_star = z0 + r_star
    # Note: (z_hat - z_star) == (r_hat - r_star) identically!
    sse_pred_slot = 0.5 * ((r1 - t1).pow(2).mean(dim=-1) + (r2 - t2).pow(2).mean(dim=-1))  # [Np, K]
    sse_zero_slot = 0.5 * (t1.pow(2).mean(dim=-1) + t2.pow(2).mean(dim=-1))                # zero residual = identity z_hat=z0
    sse_mres_slot = 0.5 * ((tr_mean_r - t1).pow(2).mean(dim=-1) + (tr_mean_r - t2).pow(2).mean(dim=-1))
    # Mean-absolute control: z_hat = mean(z*_train) => r_hat_mabs = mean(z*_train) - z0
    r_mabs = tr_mean_z.view(1, 1, -1) - z0
    sse_mabs_slot = 0.5 * ((r_mabs - t1).pow(2).mean(dim=-1) + (r_mabs - t2).pow(2).mean(dim=-1))

    # Best trivial baseline on validation (evaluated transparently against all 3 separately!)
    mse_pred = float(sse_pred_slot[cv].mean().item())
    mse_zero = float(sse_zero_slot[cv].mean().item())
    mse_mres = float(sse_mres_slot[cv].mean().item())
    mse_mabs = float(sse_mabs_slot[cv].mean().item())
    best_triv_name, best_triv_slot = min(
        [("zero_identity", sse_zero_slot), ("train_mean_res", sse_mres_slot), ("train_mean_abs", sse_mabs_slot)],
        key=lambda x: float(x[1][cv].mean().item()),
    )

    # Pair-level arrays for profile-cluster bootstrap
    pair_clusters = [profile_ids[i] for i in range(Np) for _ in range(K) if cv[i, _]]
    slot_num_pred = sse_pred_slot[cv].numpy()
    slot_den_best = best_triv_slot[cv].numpy()
    slot_den_zero = sse_zero_slot[cv].numpy()
    skill_vs_best = cluster_bootstrap_skill(pair_clusters, slot_num_pred, slot_den_best, n_boot=n_boot, seed=seed)
    skill_vs_zero = cluster_bootstrap_skill(pair_clusters, slot_num_pred, slot_den_zero, n_boot=n_boot, seed=seed)

    # Common (m) and Differential (d) decomposition
    m_hat, d_hat = 0.5 * (r1 + r2), 0.5 * (r1 - r2)
    m_star, d_star = 0.5 * (t1 + t2), 0.5 * (t1 - t2)

    em_pred = (m_hat - m_star).pow(2).mean(dim=-1)
    em_zero = m_star.pow(2).mean(dim=-1)
    ed_pred = (d_hat - d_star).pow(2).mean(dim=-1)
    ed_zero = d_star.pow(2).mean(dim=-1)
    ed_mean = (tr_mean_d.view(1, 1, -1) - d_star).pow(2).mean(dim=-1)

    sm_boot = cluster_bootstrap_skill(pair_clusters, em_pred[cv].numpy(), em_zero[cv].numpy(), n_boot=n_boot, seed=seed)
    sd_boot = cluster_bootstrap_skill(pair_clusters, ed_pred[cv].numpy(), ed_zero[cv].numpy(), n_boot=n_boot, seed=seed)
    sd_vs_mean = 1.0 - float(ed_pred[cv].sum().item()) / max(1e-12, float(ed_mean[cv].sum().item()))

    # Nonzero differential slots above train-fitted low-energy threshold
    d_energy = d_star.pow(2).sum(dim=-1)  # [Np, K]
    nz_mask = cv & (d_energy > float(d_energy_thr))
    nz_clusters = [profile_ids[i] for i in range(Np) for j in range(K) if nz_mask[i, j]]
    if int(nz_mask.sum().item()) > 0:
        dh_nz = d_hat[nz_mask]
        ds_nz = d_star[nz_mask]
        dh_norm = dh_nz.norm(dim=-1)
        ds_norm = ds_nz.norm(dim=-1).clamp_min(1e-8)
        # Cosine = 0.0 if predicted difference vector is exact zero
        cos_d = torch.where(dh_norm > 1e-8, (dh_nz * ds_nz).sum(dim=-1) / (dh_norm.clamp_min(1e-8) * ds_norm), torch.zeros_like(dh_norm))
        sign_agree = (cos_d > 0.0).float()
        # Wrong-policy margin on pair: ||r_hat_swap - r_star||^2 - ||r_hat_correct - r_star||^2
        # = 0.5*(||r2 - t1||^2 + ||r1 - t2||^2) - 0.5*(||r1 - t1||^2 + ||r2 - t2||^2) == 4 * <d_hat, d_star> / d!
        swap_err = 0.5 * ((r2 - t1).pow(2).mean(dim=-1) + (r1 - t2).pow(2).mean(dim=-1))
        wp_margin = (swap_err - sse_pred_slot)[nz_mask]

        cos_d_boot = cluster_bootstrap_mean(nz_clusters, cos_d.numpy(), n_boot=n_boot, seed=seed)
        sign_d_boot = cluster_bootstrap_mean(nz_clusters, sign_agree.numpy(), n_boot=n_boot, seed=seed)
        margin_boot = cluster_bootstrap_mean(nz_clusters, wp_margin.numpy(), n_boot=n_boot, seed=seed)
    else:
        cos_d_boot = {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0, "n_clusters": 0}
        sign_d_boot = {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0, "n_clusters": 0}
        margin_boot = {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0, "n_clusters": 0}

    # Per-view cosine on nonzero residuals
    r_cat_p = torch.cat([r1[cv], r2[cv]], dim=0)
    r_cat_t = torch.cat([t1[cv], t2[cv]], dim=0)
    rn_t = r_cat_t.norm(dim=-1)
    r_nz = rn_t > 1e-6
    if int(r_nz.sum().item()) > 0:
        rp_n = r_cat_p[r_nz].norm(dim=-1)
        cos_r_nz = float(torch.where(
            rp_n > 1e-8,
            (r_cat_p[r_nz] * r_cat_t[r_nz]).sum(dim=-1) / (rp_n.clamp_min(1e-8) * rn_t[r_nz]),
            torch.zeros_like(rp_n),
        ).mean().item())
    else:
        cos_r_nz = 0.0

    # Variance, effective rank, per-dim std (aggregate AND changed-anchor slice)
    p_var = float(r_cat_p.var(dim=0).mean().item())
    t_var = float(r_cat_t.var(dim=0).mean().item())
    p_std_dims = r_cat_p.std(dim=0)
    t_std_dims = r_cat_t.std(dim=0)
    p_erank = C24.compute_effective_rank(r_cat_p) if float(r_cat_p.abs().max().item()) > 1e-8 else 0.0
    t_erank = C24.compute_effective_rank(r_cat_t)

    # Slice breakdown: edited, affected (downstream), unchanged, changed-policy docs, unchanged-edit docs
    def _slice_stats(mask_2d: torch.Tensor) -> dict[str, Any]:
        mk = cv & mask_2d
        cnt = int(mk.sum().item())
        if cnt == 0:
            return {"n_slots": 0, "mse": None, "zero_mse": None, "skill_r": None, "skill_d": None}
        mp = float(sse_pred_slot[mk].mean().item())
        mz = float(sse_zero_slot[mk].mean().item())
        sr = round(1.0 - mp / mz, 5) if mz > 1e-12 else None
        dz = float(ed_zero[mk].sum().item())
        sd_s = round(1.0 - float(ed_pred[mk].sum().item()) / dz, 5) if dz > 1e-12 else None
        return {"n_slots": cnt, "mse": round(mp, 5), "zero_mse": round(mz, 5), "skill_r": sr, "skill_d": sd_s}

    ch_doc_2d = changed_doc_mask.view(Np, 1).expand(Np, K)
    slices = {
        "edited_anchors": _slice_stats(edited_pair_mask),
        "downstream_affected_anchors": _slice_stats(affected_pair_mask),
        "strictly_unchanged_anchors": _slice_stats(~affected_pair_mask),
        "changed_policy_docs": _slice_stats(ch_doc_2d),
        "unchanged_edit_docs": _slice_stats(~ch_doc_2d),
    }

    # Target energy quartiles (on valid slots)
    slot_tot_e = sse_zero_slot[cv].numpy()
    qs = np.quantile(slot_tot_e, [0.25, 0.50, 0.75])
    q_stats = {}
    for qi, (lo, hi) in enumerate([(-1.0, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], float("inf"))]):
        qm = (sse_zero_slot > lo) & (sse_zero_slot <= hi)
        q_stats[f"Q{qi+1}"] = _slice_stats(qm)

    return {
        "name": name,
        "n_valid_pair_slots": int(cv.sum().item()),
        "mse_pred": round(mse_pred, 5),
        "mse_zero_identity": round(mse_zero, 5),
        "mse_train_mean_res": round(mse_mres, 5),
        "mse_train_mean_abs": round(mse_mabs, 5),
        "best_trivial_control": best_triv_name,
        "skill_vs_best_trivial": skill_vs_best,
        "skill_vs_zero_identity": skill_vs_zero,
        "common_mse": round(float(em_pred[cv].mean().item()), 5),
        "common_zero_mse": round(float(em_zero[cv].mean().item()), 5),
        "common_skill_m": sm_boot,
        "diff_mse": round(float(ed_pred[cv].mean().item()), 5),
        "diff_zero_mse": round(float(ed_zero[cv].mean().item()), 5),
        "diff_skill_d": sd_boot,
        "diff_skill_vs_train_mean": round(sd_vs_mean, 5),
        "diff_nz_threshold_train_q10": round(float(d_energy_thr), 6),
        "diff_nz_coverage": round(int(nz_mask.sum().item()) / max(1, int(cv.sum().item())), 4),
        "diff_dir_cosine": cos_d_boot,
        "diff_sign_agreement": sign_d_boot,
        "wrong_policy_margin": margin_boot,
        "per_view_nz_cosine": round(cos_r_nz, 5),
        "pred_var_mean": round(p_var, 5),
        "target_var_mean": round(t_var, 5),
        "var_ratio": round(p_var / max(1e-12, t_var), 5),
        "pred_eff_rank": round(p_erank, 2),
        "target_eff_rank": round(t_erank, 2),
        "pred_dim_std_min_med_max": [round(float(p_std_dims.min()), 4), round(float(p_std_dims.median()), 4), round(float(p_std_dims.max()), 4)],
        "target_dim_std_min_med_max": [round(float(t_std_dims.min()), 4), round(float(t_std_dims.median()), 4), round(float(t_std_dims.max()), 4)],
        "slices": slices,
        "energy_quartiles": q_stats,
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. E0.5 Live Real-BB2 Architectural Smoke Tests (Plan §5 E0.5)
# ----------------------------------------------------------------------------------------------------------------
def run_live_bb2_smoke_tests(proto: dict[str, Any], device: str) -> dict[str, Any]:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    pr = proto["prompts"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    eos_ids = {int(tok.eos_token_id)}
    tid_eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if tid_eot is not None and tid_eot >= 0:
        eos_ids.add(int(tid_eot))

    C25.seed_everything(42)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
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
    wrap = C25.InternalCRJEPAWrapper(
        llm=llm,
        primary_layer=int(bb["primary_layer"]),
        hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(cfg["num_query_slots"]),
        latent_dim=int(proto["anchors_and_projection"]["default_latent_dim"]),
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=0.0,
        query_init_std=float(cfg["query_init_std"]),
        anchor_bias_init_std=float(cfg["anchor_bias_init_std"]),
        w_up_init_std=float(cfg["w_up_init_std"]),
        gain_init=float(cfg["gain_init"]),
        gain_max=float(cfg["gain_max"]),
        rms_cap_c=float(cfg["rms_cap_c"]),
        rms_eps=float(cfg["rms_eps"]),
    ).to(device)
    param_counts = wrap.count_trainable_parameters()

    # Build two real chat-templated policy-flip fixtures
    doc = "John graduated in 2015 at age 22 and now works as a cardiologist in Seattle."
    pol1 = "HIDE: age. KEEP: occupation, location."
    pol2 = "HIDE: occupation. KEEP: age, location."
    p1 = C25.build_internal_prefix_with_doc_bins(tok, pr["internal_system_prompt"], pr["internal_user_template"], pol1, doc, k_slots=16)
    p2 = C25.build_internal_prefix_with_doc_bins(tok, pr["internal_system_prompt"], pr["internal_user_template"], pol2, doc, k_slots=16)
    a1 = tok.encode("John graduated in [REDACTED] and now works as a cardiologist in Seattle.", add_special_tokens=False) + [tok.eos_token_id]
    a2 = tok.encode("John graduated in 2015 at age 22 and now works as a [REDACTED] in Seattle.", add_special_tokens=False) + [tok.eos_token_id]
    a1_alt = tok.encode("Completely different answer tokens here for causality test.", add_special_tokens=False) + [tok.eos_token_id]

    # 1. Causal prefix independence on real BB2
    wrap.eval()
    with torch.no_grad():
        r_a = wrap.forward_train_batch([p1["prefix_ids"]], [a1], [p1["doc_bin_spans"]], [p1["slot_valid"]])
        r_b = wrap.forward_train_batch([p1["prefix_ids"]], [a1_alt], [p1["doc_bin_spans"]], [p1["slot_valid"]])
        causal_diff = float((r_a["r_hat"] - r_b["r_hat"]).abs().max().item())
        assert causal_diff == 0.0, f"Causal prefix leakage on BB2: {causal_diff}"

        # 2. Zero-residual intervention gives exact zero injection
        r_z = wrap.forward_train_batch([p1["prefix_ids"]], [a1], [p1["doc_bin_spans"]], [p1["slot_valid"]], intervention_mode="zero")
        zero_inj_rms = float(r_z["hook_stats"]["inj_rms"])
        assert zero_inj_rms < 1e-5, f"Zero intervention had nonzero inj_rms: {zero_inj_rms}"

    # 3. Gradient flow on real BB2 (M3 loss = L_SFT + 0.1 * L_PC)
    wrap.train()
    out_pair = wrap.forward_train_batch(
        [p1["prefix_ids"], p2["prefix_ids"]], [a1, a2],
        [p1["doc_bin_spans"], p2["doc_bin_spans"]], [p1["slot_valid"], p2["slot_valid"]],
    )
    t1 = torch.randn_like(out_pair["r_hat"][0:1])
    t2 = torch.randn_like(out_pair["r_hat"][1:2])
    cv = torch.tensor([p1["slot_valid"]], dtype=torch.bool, device=device) & torch.tensor([p2["slot_valid"]], dtype=torch.bool, device=device)
    l_pc = C25.loss_counterfactual_residual(out_pair["r_hat"][0:1], out_pair["r_hat"][1:2], t1, t2, cv, beta=2.0)["loss"]
    tot = out_pair["loss_sft"] + 0.1 * l_pc
    tot.backward()

    frozen_grads = sum(1 for p in wrap.llm.parameters() if (not p.requires_grad) and p.grad is not None)
    lower_lora_grads = sum(
        1 for n, p in wrap.llm.named_parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0
        and any(f".layers.{li}." in n for li in range(int(bb["primary_layer"])))
    )
    upper_lora_grads = sum(
        1 for n, p in wrap.llm.named_parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0
        and any(f".layers.{li}." in n for li in range(int(bb["primary_layer"]), int(bb["n_layers"])))
    )
    head_grads_ok = all([
        wrap.query_embeds.grad is not None and math.isfinite(float(wrap.query_embeds.grad.norm().item())) and float(wrap.query_embeds.grad.abs().sum().item()) > 0,
        wrap.anchor_query_bias.grad is not None and math.isfinite(float(wrap.anchor_query_bias.grad.norm().item())) and float(wrap.anchor_query_bias.grad.abs().sum().item()) > 0,
        wrap.w_up.weight.grad is not None and math.isfinite(float(wrap.w_up.weight.grad.norm().item())) and float(wrap.w_up.weight.grad.abs().sum().item()) > 0,
        wrap.gain_raw.grad is not None and math.isfinite(float(wrap.gain_raw.grad.norm().item())) and float(wrap.gain_raw.grad.abs().sum().item()) > 0,
        all(p.grad is not None and math.isfinite(float(p.grad.norm().item())) for p in wrap.predictor.parameters()),
    ])
    assert frozen_grads == 0 and lower_lora_grads > 0 and upper_lora_grads > 0 and head_grads_ok
    init_hook_stats = dict(out_pair["hook_stats"])

    # 4. Prefill-only KV-cache consistency & left-padded batch equivalence on real BB2
    wrap.llm.gradient_checkpointing_disable()
    wrap.eval()
    doc_short = "Alice earns $95,000 as a nurse."
    p_sh = C25.build_internal_prefix_with_doc_bins(tok, pr["internal_system_prompt"], pr["internal_user_template"], pol1, doc_short, k_slots=16)
    g1_a, _ = wrap.generate_greedy_batched([p_sh["prefix_ids"]], [p_sh["doc_bin_spans"]], [p_sh["slot_valid"]], [12], eos_ids, pad_id)
    g1_b, _ = wrap.generate_greedy_batched([p1["prefix_ids"]], [p1["doc_bin_spans"]], [p1["slot_valid"]], [12], eos_ids, pad_id)
    g2, _ = wrap.generate_greedy_batched(
        [p_sh["prefix_ids"], p1["prefix_ids"]],
        [p_sh["doc_bin_spans"], p1["doc_bin_spans"]],
        [p_sh["slot_valid"], p1["slot_valid"]],
        [12, 12], eos_ids, pad_id,
    )
    # In bf16 flash/sdpa kernels, left-padding can cause tiny numerical tie flips only on rare tokens; check exact or high token match
    batch_match_0 = (g2[0]["generated_ids"] == g1_a[0]["generated_ids"])
    batch_match_1 = (g2[1]["generated_ids"] == g1_b[0]["generated_ids"])

    # Step-0 KV-cache vs uncached prefill logits exact check
    r_unc = wrap.forward_train_batch([p1["prefix_ids"]], [g1_b[0]["generated_ids"][:1]], [p1["doc_bin_spans"]], [p1["slot_valid"]])
    step0_tok_unc = int(torch.argmax(r_unc["logits"][0, len(p1["prefix_ids"]) + 16 - 1]).item())
    step0_match = (step0_tok_unc == g1_b[0]["generated_ids"][0])

    del wrap, llm, base
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "all_passed": bool(causal_diff == 0.0 and zero_inj_rms < 1e-5 and frozen_grads == 0 and lower_lora_grads > 0 and upper_lora_grads > 0 and head_grads_ok and step0_match and batch_match_0 and batch_match_1),
        "param_counts": param_counts,
        "causal_prefix_max_abs_diff": causal_diff,
        "zero_intervention_inj_rms": round(zero_inj_rms, 8),
        "frozen_base_grads": frozen_grads,
        "lower_lora_grad_tensors": lower_lora_grads,
        "upper_lora_grad_tensors": upper_lora_grads,
        "head_grads_finite_nonzero": head_grads_ok,
        "kv_step0_token_match": step0_match,
        "left_padded_batch_match": [batch_match_0, batch_match_1],
        "init_hook_stats": {k: round(float(v), 5) for k, v in init_hook_stats.items()},
    }


# ----------------------------------------------------------------------------------------------------------------
# 5. Main E0 Audit Runner
# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_all = time.time()
    proto = C25.load_protocol(args.protocol)
    bb = proto["backbone"]
    ap_cfg = proto["anchors_and_projection"]
    k_slots = int(ap_cfg["k_slots"])
    n_boot = int(proto["bootstrap"]["n_resamples"])
    bseed = int(proto["bootstrap"]["seed"])

    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    man_dir = ROOT / proto["repo_data_dir"] / "manifests"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    for d in (tgt_dir, man_dir, met_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load cache & audit
    cache = torch.load(tgt_dir / "quasileak_raw_states.pt", map_location="cpu", weights_only=False)
    cache_audit = json.loads((log_dir / "e0_cache_audit.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto)

    # ------------------------------------------------------------------------------------------------
    # E0.0: W24 Internal Target Reproduction Check
    # ------------------------------------------------------------------------------------------------
    print("=== [E0.0] Reproducing W24 internal target PCA stats & auditing pair coverage ===", flush=True)
    tr_rel_vecs, va_rel_vecs = [], []
    all_rel_valid = []
    for sp, bucket in [("train", tr_rel_vecs), ("val", va_rel_vecs)]:
        for r in ql_tv[sp]:
            for v in ("orig", "reas"):
                cid = f"quasileak__{r['id']}__{v}"
                bv = cache["relpos_valid"][cid]
                all_rel_valid.append(bv)
                if bv.any():
                    bucket.append(cache["v_relpos"][cid][bv].float())
    pca_w24 = C24.TrainPCAProjector(out_dim=256, eps=1e-4).fit(torch.cat(tr_rel_vecs, dim=0))
    z_w24_tr = pca_w24.transform(torch.cat(tr_rel_vecs, dim=0))[:4096]
    z_w24_va = pca_w24.transform(torch.cat(va_rel_vecs, dim=0))[:4096]
    w24_repro = {
        "w24_ref_evr": proto["w24_references"]["internal_target_explained_var_ratio"],
        "obs_evr": round(pca_w24.explained_var_ratio, 4),
        "w24_ref_train_mean_var": proto["w24_references"]["internal_target_mean_var"],
        "obs_train_mean_var": round(float(z_w24_tr.var(dim=0).mean().item()), 4),
        "w24_ref_train_eff_rank": proto["w24_references"]["internal_target_eff_rank"],
        "obs_train_eff_rank": round(C24.compute_effective_rank(z_w24_tr), 2),
        "w24_ref_val_target_var": proto["w24_references"]["b2_val_target_var"],
        "obs_val_target_var": round(float(z_w24_va.var(dim=0).mean().item()), 4),
        "w24_ref_val_eff_rank": proto["w24_references"]["b2_val_target_eff_rank"],
        "obs_val_eff_rank": round(C24.compute_effective_rank(z_w24_va), 2),
        "empty_bin_frac": round(1.0 - float(torch.stack(all_rel_valid).float().mean().item()), 6),
    }
    print("  W24 target repro:", w24_repro, flush=True)

    # Assemble pair-level tensors for train (800 pairs) and val (200 pairs)
    def _gather_split(sp: str) -> dict[str, Any]:
        rows = ql_tv[sp]
        U, V1_a, V2_a, V1_r, V2_r = [], [], [], [], []
        A1, A2, P1, P2, E1, E2 = [], [], [], [], [], []
        CV, ED_m, AF_m, CH_doc = [], [], [], []
        pids, dids = [], []
        for r in rows:
            did = r["id"]
            c1 = f"quasileak__{did}__orig"
            c2 = f"quasileak__{did}__reas"
            U.append(cache["u_doc"][did].float())
            V1_a.append(cache["v_anchor"][c1].float())
            V2_a.append(cache["v_anchor"][c2].float())
            V1_r.append(cache["v_relpos"][c1].float())
            V2_r.append(cache["v_relpos"][c2].float())
            A1.append(cache["a_live"][c1].float())
            A2.append(cache["a_live"][c2].float())
            P1.append(cache["p_live"][c1].float())
            P2.append(cache["p_live"][c2].float())
            E1.append(cache["p_end"][c1].float())
            E2.append(cache["p_end"][c2].float())
            cv = cache["anchor_valid"][c1] & cache["anchor_valid"][c2] & cache["relpos_valid"][c1] & cache["relpos_valid"][c2]
            CV.append(cv)
            ED_m.append(cache["anchor_has_edit"][c1] | cache["anchor_has_edit"][c2])
            AF_m.append(cache["anchor_downstream"][c1] | cache["anchor_downstream"][c2])
            CH_doc.append(cache["case_meta"][c1]["y_edit_hash"] != cache["case_meta"][c2]["y_edit_hash"])
            pids.append(r["profile_id"])
            dids.append(did)
        return {
            "U": torch.stack(U),             # [Np, K, D]
            "V1_a": torch.stack(V1_a),
            "V2_a": torch.stack(V2_a),
            "V1_r": torch.stack(V1_r),
            "V2_r": torch.stack(V2_r),
            "A1": torch.stack(A1),
            "A2": torch.stack(A2),
            "ctx1": torch.stack([torch.stack(P1), torch.stack(E1)], dim=1),  # [Np, 2, D]
            "ctx2": torch.stack([torch.stack(P2), torch.stack(E2)], dim=1),
            "CV": torch.stack(CV),           # [Np, K] bool
            "ED": torch.stack(ED_m),         # [Np, K] bool
            "AF": torch.stack(AF_m),         # [Np, K] bool
            "CH": torch.tensor(CH_doc, dtype=torch.bool),  # [Np]
            "pids": pids,
            "dids": dids,
        }

    tr_data = _gather_split("train")
    va_data = _gather_split("val")

    # Deterministic profile-disjoint inner 80/20 split of 800 train pairs for E0 probe HP/early-stop selection!
    tr_uniq_profs = sorted(set(tr_data["pids"]))
    rng_in = np.random.default_rng(25)
    perm_p = rng_in.permutation(len(tr_uniq_profs))
    n_iv = max(1, int(0.2 * len(tr_uniq_profs)))
    iv_profs = set(tr_uniq_profs[i] for i in perm_p[:n_iv])
    itr_idx = torch.tensor([i for i, p in enumerate(tr_data["pids"]) if p not in iv_profs], dtype=torch.long)
    iva_idx = torch.tensor([i for i, p in enumerate(tr_data["pids"]) if p in iv_profs], dtype=torch.long)
    print(f"  Inner train/val split inside train(800): inner_train={len(itr_idx)} pairs, inner_val={len(iva_idx)} pairs (profile-disjoint)", flush=True)

    # ------------------------------------------------------------------------------------------------
    # E0.3 Nuisance Audit (Plan §3.5) & Candidate Projection Comparison
    # ------------------------------------------------------------------------------------------------
    print("=== [E0.3] Auditing C_flip vs C_nuis and comparing projections/ranks/scales ===", flush=True)
    raw_d1_tr = tr_data["V1_a"] - tr_data["U"]
    raw_d2_tr = tr_data["V2_a"] - tr_data["U"]
    raw_diff_tr = 0.5 * (tr_data["V1_a"] - tr_data["V2_a"])  # [Np, K, D]
    ch_tr = tr_data["CH"]
    unch_tr = ~ch_tr
    cv_tr = tr_data["CV"]
    unch_diff_max = float(raw_diff_tr[unch_tr][cv_tr[unch_tr]].abs().max().item()) if bool(unch_tr.any()) else 0.0
    ch_diff_rms = float(torch.sqrt(raw_diff_tr[ch_tr][cv_tr[ch_tr]].pow(2).mean()).item())
    nuisance_audit = {
        "n_train_changed_edit_pairs": int(ch_tr.sum().item()),
        "n_train_unchanged_edit_pairs": int(unch_tr.sum().item()),
        "unchanged_edit_max_abs_v1_minus_v2": unch_diff_max,
        "changed_edit_diff_rms": round(ch_diff_rms, 6),
        "independent_verified_nuisance_pairs": 0,
        "policy_sensitive_geometry_status": "UNSUPPORTED_NUISANCE",
        "reason": "QuasiLeak train has no independently verified meaning-preserving policy-paraphrase pairs; unchanged-edit pairs share identical y_edit strings with exact zero residual difference (v1 - v2 == 0). Per Plan §3.5, default to residual SVD/PCA.",
    }
    print("  Nuisance audit:", nuisance_audit["policy_sensitive_geometry_status"], f"(unch max diff={unch_diff_max:.2e})", flush=True)

    # Fit primary SharedResidualProjector on all training valid residuals (both scale modes!)
    all_raw_res_tr = torch.cat([raw_d1_tr[cv_tr], raw_d2_tr[cv_tr]], dim=0)  # [N_tr_valid*2, D]
    all_raw_flip_tr = raw_diff_tr[ch_tr][cv_tr[ch_tr]]

    # Also build W24 relpos residual matrix for apples-to-apples E0.1 comparison
    raw_rel_d1_tr = tr_data["V1_r"] - tr_data["U"]
    raw_rel_d2_tr = tr_data["V2_r"] - tr_data["U"]

    # Build slot feature matrices for fast Ridge/MLP screening across projections
    # Strictly inference-available live features: [a_live_j (4096), p_live (4096), slot_onehot (16)] -> reduce via train PCA to 512 for fast exact ridge!
    # Wait: even cleaner — fit a 512-dim train-only feature PCA on [a_live_j, p_live] for Ridge/MLP (exact linear feature compression, zero test leakage),
    # AND run full 4096-dim FrozenAnchorTransformerPredictor (matching the exact student predictor!) directly on raw 4096-dim a_live & ctx!
    def _build_slot_feats(split_d: dict[str, Any], feat_pca: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None):
        # Returns (blind_u_feats, live_feats_v1, live_feats_v2, feat_pca)
        Np, K, D = split_d["U"].shape
        pos_oh = torch.eye(K, dtype=torch.float32).unsqueeze(0).expand(Np, K, K)
        # Compact linear PCA on train-only (u, a_live, p_live) for ridge/MLP
        if feat_pca is None:
            g = torch.Generator().manual_seed(25)
            sample_a = torch.cat([split_d["A1"].reshape(-1, D), split_d["A2"].reshape(-1, D)], dim=0)
            mu_a = sample_a.mean(dim=0, keepdim=True)
            _, _, Va = torch.pca_lowrank((sample_a - mu_a), q=256, center=False, niter=4)
            sample_p = torch.cat([split_d["ctx1"][:, 0], split_d["ctx2"][:, 0]], dim=0)
            mu_p = sample_p.mean(dim=0, keepdim=True)
            _, _, Vp = torch.pca_lowrank((sample_p - mu_p), q=128, center=False, niter=4)
            feat_pca = (mu_a, Va[:, :256], mu_p, Vp[:, :128])
        mu_a, Va, mu_p, Vp = feat_pca
        u_p = ((split_d["U"] - mu_a) @ Va)  # [Np, K, 256]
        a1_p = ((split_d["A1"] - mu_a) @ Va)
        a2_p = ((split_d["A2"] - mu_a) @ Va)
        p1_p = ((split_d["ctx1"][:, 0] - mu_p) @ Vp).unsqueeze(1).expand(Np, K, 128)
        p2_p = ((split_d["ctx2"][:, 0] - mu_p) @ Vp).unsqueeze(1).expand(Np, K, 128)
        f_blind = torch.cat([u_p, pos_oh], dim=-1)             # [Np, K, 272]
        f_live1 = torch.cat([a1_p, p1_p, pos_oh], dim=-1)      # [Np, K, 400]
        f_live2 = torch.cat([a2_p, p2_p, pos_oh], dim=-1)      # [Np, K, 400]
        return f_blind, f_live1, f_live2, feat_pca

    # Fit feature PCA strictly on inner-train
    tr_itr_sub = {k: (v[itr_idx] if isinstance(v, torch.Tensor) else [v[i] for i in itr_idx.tolist()]) for k, v in tr_data.items()}
    fb_itr, fl1_itr, fl2_itr, feat_pca = _build_slot_feats(tr_itr_sub, None)
    fb_tr, fl1_tr, fl2_tr, _ = _build_slot_feats(tr_data, feat_pca)
    fb_va, fl1_va, fl2_va, _ = _build_slot_feats(va_data, feat_pca)

    # Fit projection candidates on ALL 800 training pairs (strictly train-only; val is strictly held-out)
    # Also compute offline diagnostic probe AUROC: predict whether slot has an edit (y_edit mask) from residual r*!
    # Wait: offline probe per §3.5/§5 tests whether the projected residual preserves policy-conditioned edit info!
    y_bin_tr = torch.cat([cache["anchor_has_edit"][f"quasileak__{d}__orig"] for d in tr_data["dids"]] +
                         [cache["anchor_has_edit"][f"quasileak__{d}__reas"] for d in tr_data["dids"]]).numpy().astype(int)
    y_bin_va = torch.cat([cache["anchor_has_edit"][f"quasileak__{d}__orig"] for d in va_data["dids"]] +
                         [cache["anchor_has_edit"][f"quasileak__{d}__reas"] for d in va_data["dids"]]).numpy().astype(int)

    proj_full_256 = C25.SharedResidualProjector(out_dim=256, scale_mode="shared_rms_scalar").fit(all_raw_res_tr)
    proj_flip_256 = C25.SharedResidualProjector(out_dim=256, scale_mode="shared_rms_scalar").fit(all_raw_flip_tr)
    # Deterministic random orthogonal basis [D, 256]
    g_rand = torch.Generator().manual_seed(25)
    Q_rand, _ = torch.linalg.qr(torch.randn(all_raw_res_tr.shape[1], 256, generator=g_rand))

    proj_rows = []
    alphas = [float(a) for a in ap_cfg["ridge_alphas"]]
    tot_tr_energy = float(all_raw_res_tr.pow(2).sum().item())
    tot_flip_energy = float(all_raw_flip_tr.pow(2).sum().item())

    for family, base_P in [("residual_svd", proj_full_256.proj), ("flip_svd", proj_flip_256.proj), ("random_orth", Q_rand)]:
        for scale_mode in ("shared_rms_scalar", "floored_per_dim_rms"):
            if family != "residual_svd" and scale_mode != "shared_rms_scalar":
                continue
            for k_dim in [int(x) for x in ap_cfg["candidate_dims"]]:
                Pk = base_P[:, :k_dim].clone()
                z_tr_k = all_raw_res_tr @ Pk
                g_rms = math.sqrt(max(1e-12, float(z_tr_k.pow(2).mean().item())))
                if scale_mode == "shared_rms_scalar":
                    sc = torch.tensor([g_rms], dtype=torch.float32)
                else:
                    dim_rms = torch.sqrt(z_tr_k.pow(2).mean(dim=0).clamp_min(1e-12))
                    sc = dim_rms.clamp_min(max(1e-6, float(ap_cfg["per_dim_floor_frac"]) * g_rms))

                proj_k = C25.SharedResidualProjector(out_dim=k_dim, scale_mode=scale_mode)
                proj_k.proj = Pk
                proj_k.scale = sc
                proj_k.global_rms = g_rms
                proj_k.actual_rank = k_dim

                cap_tot = float((all_raw_res_tr @ Pk).pow(2).sum().item()) / max(1e-12, tot_tr_energy)
                cap_flip = float((all_raw_flip_tr @ Pk).pow(2).sum().item()) / max(1e-12, tot_flip_energy)

                r1_tr_k = proj_k.transform(raw_d1_tr)
                r2_tr_k = proj_k.transform(raw_d2_tr)
                r1_va_k = proj_k.transform(va_data["V1_a"] - va_data["U"])
                r2_va_k = proj_k.transform(va_data["V2_a"] - va_data["U"])

                # Ridge predictability on held-out val
                Xtr_r = torch.cat([fl1_tr[itr_idx].reshape(-1, fl1_tr.shape[-1]), fl2_tr[itr_idx].reshape(-1, fl2_tr.shape[-1])], dim=0)
                Ytr_r = torch.cat([r1_tr_k[itr_idx].reshape(-1, k_dim), r2_tr_k[itr_idx].reshape(-1, k_dim)], dim=0)
                Xiv_r = torch.cat([fl1_tr[iva_idx].reshape(-1, fl1_tr.shape[-1]), fl2_tr[iva_idx].reshape(-1, fl2_tr.shape[-1])], dim=0)
                Yiv_r = torch.cat([r1_tr_k[iva_idx].reshape(-1, k_dim), r2_tr_k[iva_idx].reshape(-1, k_dim)], dim=0)
                Xev_r = torch.cat([fl1_va.reshape(-1, fl1_va.shape[-1]), fl2_va.reshape(-1, fl2_va.shape[-1])], dim=0)
                pred_ev, best_a = fit_predict_ridge_gpu(Xtr_r, Ytr_r, Xiv_r, Yiv_r, Xev_r, alphas, args.device)
                n_half = va_data["U"].shape[0] * k_slots
                p1_k = pred_ev[:n_half].view(va_data["U"].shape[0], k_slots, k_dim)
                p2_k = pred_ev[n_half:].view(va_data["U"].shape[0], k_slots, k_dim)

                d_hat_k = 0.5 * (p1_k - p2_k)
                d_star_k = 0.5 * (r1_va_k - r2_va_k)
                cv_va = va_data["CV"]
                sse_p = 0.5 * ((p1_k - r1_va_k).pow(2).mean(dim=-1) + (p2_k - r2_va_k).pow(2).mean(dim=-1))
                sse_0 = 0.5 * (r1_va_k.pow(2).mean(dim=-1) + r2_va_k.pow(2).mean(dim=-1))
                sr_k = 1.0 - float(sse_p[cv_va].sum().item()) / max(1e-12, float(sse_0[cv_va].sum().item()))
                sd_k = 1.0 - float((d_hat_k - d_star_k).pow(2)[cv_va].sum().item()) / max(1e-12, float(d_star_k.pow(2)[cv_va].sum().item()))

                # Offline oracle-unit edit-presence linear probe AUROC (train -> val, identical C=1.0)
                X_pr_tr = torch.cat([r1_tr_k.reshape(-1, k_dim), r2_tr_k.reshape(-1, k_dim)], dim=0).numpy()
                X_pr_va = torch.cat([r1_va_k.reshape(-1, k_dim), r2_va_k.reshape(-1, k_dim)], dim=0).numpy()
                clf = LogisticRegression(C=1.0, max_iter=300, random_state=25)
                clf.fit(X_pr_tr, y_bin_tr)
                probe_auroc = float(roc_auc_score(y_bin_va, clf.predict_proba(X_pr_va)[:, 1]))

                proj_rows.append({
                    "family": family, "scale_mode": scale_mode, "k_dim": k_dim,
                    "captured_total_energy": round(cap_tot, 4),
                    "captured_flip_energy": round(cap_flip, 4),
                    "ridge_alpha": best_a,
                    "val_skill_r_vs_zero": round(sr_k, 5),
                    "val_skill_d_vs_zero": round(sd_k, 5),
                    "offline_edit_probe_auroc": round(probe_auroc, 4),
                    "global_rms": round(g_rms, 5),
                })
                print(
                    f"  [E0.3] {family:13s} | {scale_mode:19s} | k={k_dim:3d} | totE={cap_tot:.3f} flipE={cap_flip:.3f} | "
                    f"S_r={sr_k:.4f} S_d={sd_k:.4f} | probeAUC={probe_auroc:.4f}",
                    flush=True,
                )

    # Select fixed projection & scale mode per Plan §3.3 & §3.5:
    # Default is residual_svd_uncentered, d=256, shared_rms_scalar (preserves exact Euclidean geometry & top flip energy!).
    # Verify shared_rms_scalar vs floored_per_dim_rms at d=256 on S_d & S_r before locking!
    sc_256_scalar = [r for r in proj_rows if r["family"] == "residual_svd" and r["k_dim"] == 256 and r["scale_mode"] == "shared_rms_scalar"][0]
    sc_256_perdim = [r for r in proj_rows if r["family"] == "residual_svd" and r["k_dim"] == 256 and r["scale_mode"] == "floored_per_dim_rms"][0]
    chosen_scale_mode = "shared_rms_scalar"
    chosen_dim = 256
    locked_proj = C25.SharedResidualProjector(
        out_dim=chosen_dim,
        scale_mode=chosen_scale_mode,
        per_dim_floor_frac=float(ap_cfg["per_dim_floor_frac"]),
    ).fit(all_raw_res_tr)
    proj_sd = locked_proj.state_dict()
    proj_hash = C25.sha256_tensor_dict(proj_sd)[:16]
    print(f"  >>> LOCKED PROJECTION: residual_svd_uncentered, d={chosen_dim}, scale={chosen_scale_mode}, sha={proj_hash}, EVR={locked_proj.explained_energy_ratio:.4f}", flush=True)

    # ------------------------------------------------------------------------------------------------
    # E0.1 + E0.2 + E0.4: Shared-Anchor vs W24 RelPos; Absolute vs Residual; Common vs Diff; Policy Mismatch
    # ------------------------------------------------------------------------------------------------
    print("=== [E0.1/E0.2/E0.4] Running matched controls & lightweight predictors in shared coordinates ===", flush=True)

    def _run_target_suite(target_label: str, V1_tr: torch.Tensor, V2_tr: torch.Tensor, V1_va: torch.Tensor, V2_va: torch.Tensor, projector: C25.SharedResidualProjector):
        z0_tr = projector.transform(tr_data["U"])
        z1_tr = projector.transform(V1_tr)
        z2_tr = projector.transform(V2_tr)
        r1_tr = z1_tr - z0_tr
        r2_tr = z2_tr - z0_tr

        z0_va = projector.transform(va_data["U"])
        z1_va = projector.transform(V1_va)
        z2_va = projector.transform(V2_va)
        r1_va = z1_va - z0_va
        r2_va = z2_va - z0_va

        # Verify shared-coordinate linearity r == P(v - u)
        lin_err = float((r1_va - projector.transform(V1_va - va_data["U"])).abs().max().item())
        assert lin_err < 1e-4, f"Shared-coordinate linearity error: {lin_err}"

        d_dim = r1_tr.shape[-1]
        cv_t = tr_data["CV"]
        tr_mean_r = torch.cat([r1_tr[cv_t], r2_tr[cv_t]], dim=0).mean(dim=0)
        tr_mean_z = torch.cat([z1_tr[cv_t], z2_tr[cv_t]], dim=0).mean(dim=0)
        d_tr = 0.5 * (r1_tr - r2_tr)
        tr_mean_d = d_tr[cv_t].mean(dim=0)
        d_tr_energy = d_tr[cv_t].pow(2).sum(dim=-1)
        nz_tr_e = d_tr_energy[d_tr_energy > 1e-6]
        d_energy_thr = float(torch.quantile(nz_tr_e, float(ap_cfg["low_energy_train_quantile"])).item()) if nz_tr_e.numel() > 0 else 1e-6

        # Target energy summary on train & val
        m_va = 0.5 * (r1_va + r2_va)
        d_va = 0.5 * (r1_va - r2_va)
        cv_v = va_data["CV"]
        em_tot = float(m_va[cv_v].pow(2).mean().item())
        ed_tot = float(d_va[cv_v].pow(2).mean().item())
        target_energy = {
            "target_label": target_label,
            "val_E_m_sq": round(em_tot, 5),
            "val_E_d_sq": round(ed_tot, 5),
            "val_diff_share": round(ed_tot / max(1e-12, em_tot + ed_tot), 4),
            "val_E_m_sq_edited": round(float(m_va[cv_v & va_data["ED"]].pow(2).mean().item()), 5),
            "val_E_d_sq_edited": round(float(d_va[cv_v & va_data["ED"]].pow(2).mean().item()), 5),
            "val_E_m_sq_downstream": round(float(m_va[cv_v & va_data["AF"]].pow(2).mean().item()), 5),
            "val_E_d_sq_downstream": round(float(d_va[cv_v & va_data["AF"]].pow(2).mean().item()), 5),
            "val_E_m_sq_unchanged": round(float(m_va[cv_v & (~va_data["AF"])].pow(2).mean().item()), 5),
            "val_E_d_sq_unchanged": round(float(d_va[cv_v & (~va_data["AF"])].pow(2).mean().item()), 5),
            "train_d_nz_q10_thr": round(d_energy_thr, 6),
            "linearity_max_abs_diff": round(lin_err, 8),
        }

        def _eval(arm_name: str, p1: torch.Tensor, p2: torch.Tensor) -> dict[str, Any]:
            res = evaluate_pair_predictions(
                name=f"{target_label}__{arm_name}",
                r_hat_1=p1, r_hat_2=p2,
                r_star_1=r1_va, r_star_2=r2_va, z0_val=z0_va,
                common_valid=cv_v, edited_pair_mask=va_data["ED"], affected_pair_mask=va_data["AF"],
                changed_doc_mask=va_data["CH"], profile_ids=va_data["pids"],
                tr_mean_r=tr_mean_r, tr_mean_z=tr_mean_z, tr_mean_d=tr_mean_d,
                d_energy_thr=d_energy_thr, n_boot=n_boot, seed=bseed,
            )
            res["target_label"] = target_label
            res["arm"] = arm_name
            return res

        results: dict[str, dict[str, Any]] = {}
        Np_v = va_data["U"].shape[0]
        # 1. Trivial controls
        results["zero_identity"] = _eval("zero_identity", torch.zeros_like(r1_va), torch.zeros_like(r2_va))
        results["train_mean_res"] = _eval("train_mean_res", tr_mean_r.view(1, 1, -1).expand_as(r1_va), tr_mean_r.view(1, 1, -1).expand_as(r2_va))
        r_mabs_va = tr_mean_z.view(1, 1, -1) - z0_va
        results["train_mean_abs"] = _eval("train_mean_abs", r_mabs_va, r_mabs_va)

        # 2. Policy-blind Ridge (from frozen source-only U only -> identical prediction for view 1 & view 2!)
        Xb_tr = torch.cat([fb_tr[itr_idx].reshape(-1, fb_tr.shape[-1]), fb_tr[itr_idx].reshape(-1, fb_tr.shape[-1])], dim=0)
        Xb_iv = torch.cat([fb_tr[iva_idx].reshape(-1, fb_tr.shape[-1]), fb_tr[iva_idx].reshape(-1, fb_tr.shape[-1])], dim=0)
        Xb_ev = fb_va.reshape(-1, fb_va.shape[-1])
        Yr_tr = torch.cat([r1_tr[itr_idx].reshape(-1, d_dim), r2_tr[itr_idx].reshape(-1, d_dim)], dim=0)
        Yr_iv = torch.cat([r1_tr[iva_idx].reshape(-1, d_dim), r2_tr[iva_idx].reshape(-1, d_dim)], dim=0)
        Yz_tr = torch.cat([z1_tr[itr_idx].reshape(-1, d_dim), z2_tr[itr_idx].reshape(-1, d_dim)], dim=0)
        Yz_iv = torch.cat([z1_tr[iva_idx].reshape(-1, d_dim), z2_tr[iva_idx].reshape(-1, d_dim)], dim=0)

        pb_r, _ = fit_predict_ridge_gpu(Xb_tr, Yr_tr, Xb_iv, Yr_iv, Xb_ev, alphas, args.device)
        pb_r = pb_r.view(Np_v, k_slots, d_dim)
        results["policy_blind_ridge_res"] = _eval("policy_blind_ridge_res", pb_r, pb_r)

        pb_z, _ = fit_predict_ridge_gpu(Xb_tr, Yz_tr, Xb_iv, Yz_iv, Xb_ev, alphas, args.device)
        pb_zr = pb_z.view(Np_v, k_slots, d_dim) - z0_va
        results["policy_blind_ridge_abs"] = _eval("policy_blind_ridge_abs", pb_zr, pb_zr)

        # 3. Policy-conditioned Ridge (strictly inference-available live prefix [a_live, p_live, pos])
        Xl_tr = torch.cat([fl1_tr[itr_idx].reshape(-1, fl1_tr.shape[-1]), fl2_tr[itr_idx].reshape(-1, fl2_tr.shape[-1])], dim=0)
        Xl_iv = torch.cat([fl1_tr[iva_idx].reshape(-1, fl1_tr.shape[-1]), fl2_tr[iva_idx].reshape(-1, fl2_tr.shape[-1])], dim=0)
        Xl_ev = torch.cat([fl1_va.reshape(-1, fl1_va.shape[-1]), fl2_va.reshape(-1, fl2_va.shape[-1])], dim=0)
        n_half = Np_v * k_slots

        pl_r, a_r = fit_predict_ridge_gpu(Xl_tr, Yr_tr, Xl_iv, Yr_iv, Xl_ev, alphas, args.device)
        pl_r1, pl_r2 = pl_r[:n_half].view(Np_v, k_slots, d_dim), pl_r[n_half:].view(Np_v, k_slots, d_dim)
        results["policy_cond_ridge_res"] = _eval("policy_cond_ridge_res", pl_r1, pl_r2)
        results["policy_cond_ridge_res"]["ridge_alpha"] = a_r
        results["policy_cond_ridge_res_swap"] = _eval("policy_cond_ridge_res_swap", pl_r2, pl_r1)

        pl_z, a_z = fit_predict_ridge_gpu(Xl_tr, Yz_tr, Xl_iv, Yz_iv, Xl_ev, alphas, args.device)
        pl_z1 = pl_z[:n_half].view(Np_v, k_slots, d_dim) - z0_va
        pl_z2 = pl_z[n_half:].view(Np_v, k_slots, d_dim) - z0_va
        results["policy_cond_ridge_abs"] = _eval("policy_cond_ridge_abs", pl_z1, pl_z2)
        results["policy_cond_ridge_abs"]["ridge_alpha"] = a_z

        # 4. Small 2-layer MLP (policy-blind, policy-cond res, policy-cond abs)
        mlp_br, m_info = fit_predict_slot_mlp(Xb_tr, Yr_tr, Xb_iv, Yr_iv, Xb_ev, args.device, seed=25)
        mlp_br = mlp_br.view(Np_v, k_slots, d_dim)
        results["policy_blind_mlp_res"] = _eval("policy_blind_mlp_res", mlp_br, mlp_br)

        mlp_r, mr_info = fit_predict_slot_mlp(Xl_tr, Yr_tr, Xl_iv, Yr_iv, Xl_ev, args.device, seed=25)
        mr1, mr2 = mlp_r[:n_half].view(Np_v, k_slots, d_dim), mlp_r[n_half:].view(Np_v, k_slots, d_dim)
        results["policy_cond_mlp_res"] = _eval("policy_cond_mlp_res", mr1, mr2)
        results["policy_cond_mlp_res"]["train_meta"] = mr_info

        mlp_z, mz_info = fit_predict_slot_mlp(Xl_tr, Yz_tr, Xl_iv, Yz_iv, Xl_ev, args.device, seed=25)
        mz1 = mlp_z[:n_half].view(Np_v, k_slots, d_dim) - z0_va
        mz2 = mlp_z[n_half:].view(Np_v, k_slots, d_dim) - z0_va
        results["policy_cond_mlp_abs"] = _eval("policy_cond_mlp_abs", mz1, mz2)
        results["policy_cond_mlp_abs"]["train_meta"] = mz_info

        # 5. Lightweight 2-block AnchorPrefixPredictor (exact student predictor capacity) on full 4096-dim frozen live states
        for beta_v, tag in [(1.0, "anchor_tf_res_beta1"), (2.0, "anchor_tf_res_beta2")]:
            p1, p2, sw1, sw2, tinfo = fit_predict_anchor_transformer_pairs(
                tr_data["A1"][itr_idx], tr_data["A2"][itr_idx], tr_data["ctx1"][itr_idx], tr_data["ctx2"][itr_idx],
                r1_tr[itr_idx], r2_tr[itr_idx], tr_data["CV"][itr_idx],
                tr_data["A1"][iva_idx], tr_data["A2"][iva_idx], tr_data["ctx1"][iva_idx], tr_data["ctx2"][iva_idx],
                r1_tr[iva_idx], r2_tr[iva_idx], tr_data["CV"][iva_idx],
                va_data["A1"], va_data["A2"], va_data["ctx1"], va_data["ctx2"],
                beta=beta_v, device=args.device, seed=25,
            )
            results[tag] = _eval(tag, p1, p2)
            results[tag]["train_meta"] = tinfo
            results[f"{tag}_swap"] = _eval(f"{tag}_swap", sw1, sw2)

        # Absolute target with identical 2-block AnchorPrefixPredictor (beta=1), converted via r_hat = z_hat - z0
        pz1, pz2, _, _, tinfo_abs = fit_predict_anchor_transformer_pairs(
            tr_data["A1"][itr_idx], tr_data["A2"][itr_idx], tr_data["ctx1"][itr_idx], tr_data["ctx2"][itr_idx],
            z1_tr[itr_idx], z2_tr[itr_idx], tr_data["CV"][itr_idx],
            tr_data["A1"][iva_idx], tr_data["A2"][iva_idx], tr_data["ctx1"][iva_idx], tr_data["ctx2"][iva_idx],
            z1_tr[iva_idx], z2_tr[iva_idx], tr_data["CV"][iva_idx],
            va_data["A1"], va_data["A2"], va_data["ctx1"], va_data["ctx2"],
            beta=1.0, device=args.device, seed=25,
        )
        results["anchor_tf_abs_beta1"] = _eval("anchor_tf_abs_beta1", pz1 - z0_va, pz2 - z0_va)
        results["anchor_tf_abs_beta1"]["train_meta"] = tinfo_abs

        for k_arm in [
            "zero_identity", "train_mean_res", "train_mean_abs",
            "policy_blind_ridge_res", "policy_cond_ridge_abs", "policy_cond_ridge_res",
            "policy_cond_mlp_abs", "policy_cond_mlp_res",
            "anchor_tf_abs_beta1", "anchor_tf_res_beta1", "anchor_tf_res_beta2", "anchor_tf_res_beta2_swap",
        ]:
            rr = results[k_arm]
            print(
                f"  [{target_label:13s}] {k_arm:26s} | MSE={rr['mse_pred']:.4f} | "
                f"S_r(best)={rr['skill_vs_best_trivial']['skill']} | S_d={rr['diff_skill_d']['skill']} | "
                f"cos_d={rr['diff_dir_cosine']['mean']} | sign_d={rr['diff_sign_agreement']['mean']} | "
                f"varR={rr['var_ratio']:.3f} | eRank={rr['pred_eff_rank']}/{rr['target_eff_rank']}",
                flush=True,
            )

        return {"target_energy": target_energy, "arms": results, "r1_tr": r1_tr, "r2_tr": r2_tr, "r1_va": r1_va, "r2_va": r2_va}

    anchor_suite = _run_target_suite("shared_anchor", tr_data["V1_a"], tr_data["V2_a"], va_data["V1_a"], va_data["V2_a"], locked_proj)
    # Compare W24 independent relative-position targets in the EXACT SAME shared coordinates AND in its own residual SVD!
    relpos_proj_own = C25.SharedResidualProjector(out_dim=chosen_dim, scale_mode=chosen_scale_mode).fit(
        torch.cat([raw_rel_d1_tr[cv_tr], raw_rel_d2_tr[cv_tr]], dim=0)
    )
    relpos_suite_same_coords = _run_target_suite("w24_relpos_sameP", tr_data["V1_r"], tr_data["V2_r"], va_data["V1_r"], va_data["V2_r"], locked_proj)
    relpos_suite_own_coords = _run_target_suite("w24_relpos_ownP", tr_data["V1_r"], tr_data["V2_r"], va_data["V1_r"], va_data["V2_r"], relpos_proj_own)

    # Paired bootstrap contrast for E0.4: anchor_tf_res_beta2 Correct vs Within-Doc Policy-Swap!
    b2_arm = anchor_suite["arms"]["anchor_tf_res_beta2"]
    b2_swap = anchor_suite["arms"]["anchor_tf_res_beta2_swap"]
    e04_contrasts = {
        "correct_vs_swap_diff_sign_delta": round(float(b2_arm["diff_sign_agreement"]["mean"]) - float(b2_swap["diff_sign_agreement"]["mean"]), 5),
        "correct_diff_sign_ci": [b2_arm["diff_sign_agreement"]["ci_lo"], b2_arm["diff_sign_agreement"]["ci_hi"]],
        "swap_diff_sign_ci": [b2_swap["diff_sign_agreement"]["ci_lo"], b2_swap["diff_sign_agreement"]["ci_hi"]],
        "correct_vs_swap_diff_cos_delta": round(float(b2_arm["diff_dir_cosine"]["mean"]) - float(b2_swap["diff_dir_cosine"]["mean"]), 5),
        "correct_diff_cos_ci": [b2_arm["diff_dir_cosine"]["ci_lo"], b2_arm["diff_dir_cosine"]["ci_hi"]],
        "swap_diff_cos_ci": [b2_swap["diff_dir_cosine"]["ci_lo"], b2_swap["diff_dir_cosine"]["ci_hi"]],
        "correct_wrong_policy_margin": b2_arm["wrong_policy_margin"],
        "correct_diff_skill_d": b2_arm["diff_skill_d"],
        "swap_diff_skill_d": b2_swap["diff_skill_d"],
    }

    # ------------------------------------------------------------------------------------------------
    # E0.5: Implementation Smoke Tests (Unit Tests + Live Real-BB2 GPU Audit)
    # ------------------------------------------------------------------------------------------------
    print("=== [E0.5] Running mathematical unit tests & live BB2 architectural smoke tests ===", flush=True)
    unit_tests = T25.run_all_tests()
    live_bb2 = run_live_bb2_smoke_tests(proto, args.device)
    smoke_all_pass = bool(all(unit_tests.values()) and live_bb2["all_passed"])
    print(f"  Unit tests: {unit_tests}", flush=True)
    print(f"  Live BB2 smoke: all_passed={live_bb2['all_passed']}, params={live_bb2['param_counts']['total']:,}, init_hook={live_bb2['init_hook_stats']}", flush=True)

    # ------------------------------------------------------------------------------------------------
    # Evaluate Operational E0 Gates (Plan §5)
    # ------------------------------------------------------------------------------------------------
    gates_cfg = proto["e0_gates"]
    cov_tr = cache_audit["pair_coverage"]["train"]["complete_pair_coverage"]
    cov_va = cache_audit["pair_coverage"]["val"]["complete_pair_coverage"]
    min_cov = min(cov_tr, cov_va)
    zero_contam = all(v == 0 for v in cache_audit["contamination"].values())

    # Check primary lightweight policy-conditioned predictor (anchor_tf_res_beta2 AND policy_cond_ridge_res)
    prim = anchor_suite["arms"]["anchor_tf_res_beta2"]
    prim_swap = anchor_suite["arms"]["anchor_tf_res_beta2_swap"]
    sr_best = prim["skill_vs_best_trivial"]["skill"]
    sd_val = prim["diff_skill_d"]["skill"]
    dir_above_swap = (
        prim["diff_sign_agreement"]["mean"] is not None
        and prim_swap["diff_sign_agreement"]["mean"] is not None
        and prim["diff_sign_agreement"]["ci_lo"] > prim_swap["diff_sign_agreement"]["ci_hi"]
    )

    gate_checks = {
        "smoke_tests_pass": {"passed": smoke_all_pass, "observed": smoke_all_pass, "threshold": True},
        "zero_split_contamination": {"passed": zero_contam, "observed": cache_audit["contamination"], "threshold": 0},
        "complete_pair_coverage_ge_90pct": {"passed": min_cov >= float(gates_cfg["min_complete_pair_coverage"]), "observed": {"train": cov_tr, "val": cov_va}, "threshold": float(gates_cfg["min_complete_pair_coverage"])},
        "positive_val_residual_skill_over_best_trivial": {"passed": (sr_best is not None and sr_best > float(gates_cfg["min_residual_skill_over_best_trivial"])), "observed": prim["skill_vs_best_trivial"], "threshold": "> 0.0"},
        "val_differential_skill_ge_0.05": {"passed": (sd_val is not None and sd_val >= float(gates_cfg["min_differential_skill"])), "observed": prim["diff_skill_d"], "threshold": float(gates_cfg["min_differential_skill"])},
        "diff_direction_above_policy_swap": {"passed": bool(dir_above_swap), "observed": {"correct": prim["diff_sign_agreement"], "swap": prim_swap["diff_sign_agreement"]}, "threshold": "correct CI_lo > swap CI_hi"},
    }
    e0_verdict = "PASS" if all(g["passed"] for g in gate_checks.values()) else "FAIL"
    print(f"\n>>> E0 OPERATIONAL VERDICT: {e0_verdict} <<<", flush=True)
    for gk, gv in gate_checks.items():
        print(f"    - {gk}: passed={gv['passed']} (obs={gv['observed']})", flush=True)

    # Save locked projected residual targets for E1 training & E2 oracle diagnostics (train + val ONLY; ZERO test!)
    r_star_map: dict[str, torch.Tensor] = {}
    z0_map: dict[str, torch.Tensor] = {}
    valid_map: dict[str, torch.Tensor] = {}
    for sp, sd_d, r1_s, r2_s in [
        ("train", tr_data, anchor_suite["r1_tr"], anchor_suite["r2_tr"]),
        ("val", va_data, anchor_suite["r1_va"], anchor_suite["r2_va"]),
    ]:
        z0_s = locked_proj.transform(sd_d["U"])
        for i, did in enumerate(sd_d["dids"]):
            c1 = f"quasileak__{did}__orig"
            c2 = f"quasileak__{did}__reas"
            r_star_map[c1] = r1_s[i].to(torch.float16).cpu()
            r_star_map[c2] = r2_s[i].to(torch.float16).cpu()
            z0_map[did] = z0_s[i].to(torch.float16).cpu()
            valid_map[c1] = cache["anchor_valid"][c1].cpu()
            valid_map[c2] = cache["anchor_valid"][c2].cpu()

    locked_tgt_fp = tgt_dir / "w25_locked_targets.pt"
    torch.save({
        "backbone": bb["id"],
        "revision": bb["revision"],
        "primary_layer": int(bb["primary_layer"]),
        "k_slots": k_slots,
        "latent_dim": chosen_dim,
        "scale_mode": chosen_scale_mode,
        "projector": proj_sd,
        "projector_hash": proj_hash,
        "r_star": r_star_map,
        "z0_doc": z0_map,
        "bin_valid": valid_map,
        "n_test_targets": 0,
    }, locked_tgt_fp)
    locked_sha = C25.sha256_file(locked_tgt_fp)[:16]

    lock_manifest = {
        "e0_verdict": e0_verdict,
        "projection_family": "residual_svd_uncentered",
        "latent_dim": chosen_dim,
        "scale_mode": chosen_scale_mode,
        "global_rms": round(locked_proj.global_rms, 6),
        "explained_energy_ratio": round(locked_proj.explained_energy_ratio, 5),
        "projector_hash": proj_hash,
        "locked_targets_path": str(locked_tgt_fp.relative_to(ROOT)),
        "locked_targets_sha256_prefix": locked_sha,
        "n_train_views": len(tr_data["dids"]) * 2,
        "n_val_views": len(va_data["dids"]) * 2,
        "n_test_targets": 0,
        "param_counts": live_bb2["param_counts"],
    }
    C25.write_json(man_dir / "e0_target_lock.json", lock_manifest)

    # Export flat CSV tables for T2 and projection sweep
    e0_table_rows = []
    for suite in (anchor_suite, relpos_suite_same_coords, relpos_suite_own_coords):
        for arm_name, rr in suite["arms"].items():
            e0_table_rows.append({
                "target": rr["target_label"], "arm": arm_name,
                "n_pair_slots": rr["n_valid_pair_slots"],
                "mse_pred": rr["mse_pred"], "mse_zero": rr["mse_zero_identity"],
                "mse_mean_res": rr["mse_train_mean_res"], "mse_mean_abs": rr["mse_train_mean_abs"],
                "best_trivial": rr["best_trivial_control"],
                "skill_best": rr["skill_vs_best_trivial"]["skill"],
                "skill_best_lo": rr["skill_vs_best_trivial"]["ci_lo"],
                "skill_best_hi": rr["skill_vs_best_trivial"]["ci_hi"],
                "skill_zero": rr["skill_vs_zero_identity"]["skill"],
                "common_skill_m": rr["common_skill_m"]["skill"],
                "diff_skill_d": rr["diff_skill_d"]["skill"],
                "diff_skill_lo": rr["diff_skill_d"]["ci_lo"],
                "diff_skill_hi": rr["diff_skill_d"]["ci_hi"],
                "diff_cos": rr["diff_dir_cosine"]["mean"],
                "diff_cos_lo": rr["diff_dir_cosine"]["ci_lo"],
                "diff_cos_hi": rr["diff_dir_cosine"]["ci_hi"],
                "diff_sign": rr["diff_sign_agreement"]["mean"],
                "diff_sign_lo": rr["diff_sign_agreement"]["ci_lo"],
                "diff_sign_hi": rr["diff_sign_agreement"]["ci_hi"],
                "diff_nz_n": rr["diff_sign_agreement"]["n"],
                "wp_margin": rr["wrong_policy_margin"]["mean"],
                "var_ratio": rr["var_ratio"],
                "pred_eff_rank": rr["pred_eff_rank"],
                "tgt_eff_rank": rr["target_eff_rank"],
                "edited_skill_r": rr["slices"]["edited_anchors"]["skill_r"],
                "edited_skill_d": rr["slices"]["edited_anchors"]["skill_d"],
                "downstream_skill_r": rr["slices"]["downstream_affected_anchors"]["skill_r"],
                "downstream_skill_d": rr["slices"]["downstream_affected_anchors"]["skill_d"],
                "unchanged_mse": rr["slices"]["strictly_unchanged_anchors"]["mse"],
            })
    C25.write_csv(met_dir / "e0_target_diagnostics.csv", e0_table_rows)
    C25.write_csv(met_dir / "e0_projection_sweep.csv", proj_rows)

    full_audit = {
        "e0_verdict": e0_verdict,
        "elapsed_s": round(time.time() - t_all, 2),
        "gate_checks": gate_checks,
        "cache_audit": cache_audit,
        "w24_reproduction": w24_repro,
        "nuisance_audit": nuisance_audit,
        "target_lock": lock_manifest,
        "shared_anchor_energy": anchor_suite["target_energy"],
        "relpos_sameP_energy": relpos_suite_same_coords["target_energy"],
        "relpos_ownP_energy": relpos_suite_own_coords["target_energy"],
        "e04_policy_mismatch_contrasts": e04_contrasts,
        "projection_sweep_256": {"scalar": sc_256_scalar, "per_dim": sc_256_perdim},
        "e05_unit_tests": unit_tests,
        "e05_live_bb2_smoke": live_bb2,
        "shared_anchor_arms": anchor_suite["arms"],
    }
    C25.write_json(log_dir / "e0_audit.json", full_audit)
    print(f"W25_E0_DONE verdict={e0_verdict} in {full_audit['elapsed_s']}s -> {log_dir / 'e0_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
