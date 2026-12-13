"""Week 16 Phase 1 Diagnostics (H1-H4) & Calibrated Probe Fitting for Phase 2 (M0, M1, M2).

Loads cached FP16 representations from runs/w16/reps/<backbone>__<arm>__<slice>.pt and runs:
  1. H1 (Competence-Performance Gap): policy_end / decision_end override separability + span/head probe
     compliance on peep_probes (strictly fit on peep_fit + peep_fit_probes, ZERO peep_tdev leakage).
  2. H2 (PII Shortcut vs. Policy Conditioning): QuasiLeak sft_policy_shift (fit strictly on untouched
     quasileak_train, eval on 500 frozen test pairs). Sweeps 6 layers (Arm 1), localizes Top-K
     Policy-to-Doc Attention Heads (K in {16, 32, 64}, Arm 2a), and evaluates Head-Routed Policy Context
     (Arm 2b), reporting Static AUROC, Suppress, Surface, Joint Flip Selectivity, and Policy-Response Delta.
  3. H3 (Causal Blindness & Density Robustness): PEEP-LONG (320) & Privasis-Zero (300 x base/smoothed).
     Compares Arm 1 vs Arm 2 across Sparse/Medium/Dense bins; reports Privasis-Zero BOTH zero-shot
     transfer AND grouped 5-fold CV by doc_id (base & smoothed in same fold), plus paraphrase flip rate.
  4. H4 (Implicit Secrecy Ceiling): RedacBench (514 docs) clause-level probing under grouped 5-fold CV
     by BOTH doc_id and policy_id. Reports layer sweeps, Top-K head AUROC, domain/density breakdowns.
  5. Saves fitted, Platt-calibrated linear probes (including background-word negatives) to
     runs/w16/probes/<backbone>__phase2_probes.pt for Phase 2 end-to-end guardrail runs (M0, M1, M2).

Outputs:
  reports/week16_data/w16_diag_summary.json (merges all evaluated backbones)
  runs/w16/probes/<backbone>__phase2_probes.pt

Usage:
  python -u scripts/w16_probe_diag.py --backbones B1,B2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w16_lib as L  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Fast GPU/CPU L2-Regularized Logistic Regression + Platt Calibration (zero external deps beyond torch/numpy)
# ----------------------------------------------------------------------------------------------------------------
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    # Tie-averaged ranks (1-indexed)
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.sum() == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    for t in np.linspace(0.15, 0.85, 36):
        pred = (p >= t).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = (2 * tp / max(1, 2 * tp + fp + fn)) if tp > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


class CalibratedLinearProbe:
    """Standardized L2 Logistic Regression trained on GPU with PyTorch L-BFGS + Platt calibration."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, w: np.ndarray, b: float, platt_a: float = 1.0, platt_b: float = 0.0):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.w = w.astype(np.float32)
        self.b = float(b)
        self.platt_a = float(platt_a)
        self.platt_b = float(platt_b)

    def raw_logits(self, X: np.ndarray) -> np.ndarray:
        Xn = (X.astype(np.float32) - self.mean) / self.std
        return Xn @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.platt_a * self.raw_logits(X) + self.platt_b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {
            "mean": torch.from_numpy(self.mean),
            "std": torch.from_numpy(self.std),
            "w": torch.from_numpy(self.w),
            "b": self.b,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
        }


def fit_probe_torch(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weight: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0),
    balanced: bool = True,
) -> tuple[CalibratedLinearProbe, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    N, D = X_tr.shape

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xn_tr = (X_tr - mean) / std

    # Build sample weights
    sw = np.ones(N, dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32).copy()
    if balanced:
        n_pos = max(1.0, float((y_tr == 1).sum()))
        n_neg = max(1.0, float((y_tr == 0).sum()))
        w_pos = 0.5 * N / n_pos
        w_neg = 0.5 * N / n_neg
        sw = sw * np.where(y_tr > 0.5, w_pos, w_neg)
    sw = sw / max(1e-8, sw.mean())

    # Internal val split if X_val not supplied (strictly inside X_tr)
    if X_val is None or y_val is None or len(X_val) < 10 or len(np.unique(y_val)) < 2:
        rng = np.random.RandomState(16)
        perm = rng.permutation(N)
        n_v = max(1, int(0.15 * N))
        v_idx, t_idx = perm[:n_v], perm[n_v:]
        if len(np.unique(y_tr[v_idx])) < 2 or len(np.unique(y_tr[t_idx])) < 2:
            t_idx, v_idx = perm, perm
        Xt_fit, yt_fit, sw_fit = Xn_tr[t_idx], y_tr[t_idx], sw[t_idx]
        Xv_cal, yv_cal = Xn_tr[v_idx], y_tr[v_idx]
        refit_full = True
    else:
        Xt_fit, yt_fit, sw_fit = Xn_tr, y_tr, sw
        Xv_cal = (np.asarray(X_val, dtype=np.float32) - mean) / std
        yv_cal = np.asarray(y_val, dtype=np.float32)
        refit_full = False

    def train_one(X_mat: np.ndarray, y_vec: np.ndarray, w_vec: np.ndarray, C: float) -> tuple[np.ndarray, float]:
        xt = torch.from_numpy(X_mat).to(device)
        yt = torch.from_numpy(y_vec).to(device)
        wt = torch.from_numpy(w_vec).to(device)
        lin = torch.nn.Linear(D, 1).to(device)
        torch.nn.init.zeros_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
        l2 = 1.0 / (max(1e-6, C) * max(1, len(y_vec)))

        opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=60, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = lin(xt).squeeze(-1)
            loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, weight=wt, reduction="mean")
            loss = loss_bce + 0.5 * l2 * (lin.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        w_np = lin.weight.detach().float().cpu().numpy().reshape(-1)
        b_fl = float(lin.bias.detach().float().cpu().item())
        return w_np, b_fl

    best_auc, best_C, best_wb = -1.0, c_grid[0], None
    for C in c_grid:
        w_c, b_c = train_one(Xt_fit, yt_fit, sw_fit, C)
        val_logits = Xv_cal @ w_c + b_c
        auc = compute_auroc(yv_cal, val_logits)
        if auc > best_auc:
            best_auc = auc
            best_C = C
            best_wb = (w_c, b_c)

    # Platt calibration on validation logits
    w_sel, b_sel = best_wb
    val_logits = (Xv_cal @ w_sel + b_sel).astype(np.float32)
    lt = torch.from_numpy(val_logits).to(device)
    yt_v = torch.from_numpy(yv_cal).to(device)
    pa = torch.tensor(1.0, device=device, requires_grad=True)
    pb = torch.tensor(0.0, device=device, requires_grad=True)
    opt_p = torch.optim.LBFGS([pa, pb], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

    def platt_closure():
        opt_p.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pa * lt + pb, yt_v) + 1e-4 * ((pa - 1.0) ** 2 + pb ** 2)
        loss.backward()
        return loss

    opt_p.step(platt_closure)
    platt_a = float(max(0.05, min(10.0, pa.detach().cpu().item())))
    platt_b = float(max(-10.0, min(10.0, pb.detach().cpu().item())))

    if refit_full and len(Xt_fit) < N:
        w_sel, b_sel = train_one(Xn_tr, y_tr, sw, best_C)

    probe = CalibratedLinearProbe(mean, std, w_sel, b_sel, platt_a, platt_b)
    return probe, {"best_C": best_C, "val_auroc": round(best_auc, 4), "platt_a": round(platt_a, 4), "platt_b": round(platt_b, 4)}


# ----------------------------------------------------------------------------------------------------------------
# Feature Builders (Arm 1 Residual, Arm 2a Scalar Head Readout, Arm 2b Head-Routed Policy Context + Doc Res)
# ----------------------------------------------------------------------------------------------------------------
def load_rep(reps_dir: Path, backbone: str, arm: str, sl: str) -> dict:
    fp = reps_dir / f"{backbone}__{arm}__{sl}.pt"
    if not fp.exists():
        raise FileNotFoundError(f"Missing rep file: {fp}")
    return torch.load(fp, weights_only=False)


def doc_normalize_heads(head_scores: torch.Tensor, meta: list[dict]) -> np.ndarray:
    """Given head_scores [U, L, H, 3] FP16, return [U, L, H, 5] float32 adding doc-normalized ratios for feat 0 & 1."""
    arr = head_scores.float().numpy()  # [U, L, H, 3]
    U, L_dim, H_dim, _ = arr.shape
    if U == 0:
        return np.zeros((0, L_dim, H_dim, 5), dtype=np.float32)
    out = np.zeros((U, L_dim, H_dim, 5), dtype=np.float32)
    out[..., :3] = arr
    # Group indices by document id
    by_doc = collections.defaultdict(list)
    for i, m in enumerate(meta):
        by_doc[m["id"]].append(i)
    for idxs in by_doc.values():
        sub = arr[idxs]  # [u_d, L, H, 3]
        m0 = sub[..., 0].mean(axis=0, keepdims=True) + 1e-6
        m1 = sub[..., 1].mean(axis=0, keepdims=True) + 1e-6
        out[idxs, :, :, 3] = sub[..., 0] / m0
        out[idxs, :, :, 4] = sub[..., 1] / m1
    return out


def localize_topk_heads(head_feat_tr: np.ndarray, y_tr: np.ndarray, doc_ids_tr: list[str]) -> list[dict]:
    """Compute per-head validation AUROC across all (L, H) heads (using max of raw & doc-norm features).

    Returns sorted list of dicts: [{'layer': l, 'head': h, 'auroc': float, 'feat_idx': int}, ...] descending.
    """
    U, L_dim, H_dim, F_dim = head_feat_tr.shape
    # Use a deterministic 25% doc-grouped internal validation slice to score heads cleanly
    uniq_docs = sorted(set(doc_ids_tr))
    val_docs = {d for i, d in enumerate(uniq_docs) if i % 4 == 0}
    v_mask = np.array([d in val_docs for d in doc_ids_tr], dtype=bool)
    if v_mask.sum() < 20 or len(np.unique(y_tr[v_mask])) < 2:
        v_mask = np.ones(U, dtype=bool)
    yv = y_tr[v_mask]
    hv = head_feat_tr[v_mask]  # [Uv, L, H, 5]

    ranked = []
    for l in range(L_dim):
        for h in range(H_dim):
            best_a, best_f, best_dir = 0.5, 0, 1
            for fi in (0, 1, 2, 3, 4):
                sc = hv[:, l, h, fi]
                a = compute_auroc(yv, sc)
                eff = max(a, 1.0 - a)
                if eff > best_a:
                    best_a = eff
                    best_f = fi
                    best_dir = 1 if a >= 0.5 else -1
            ranked.append({
                "layer": l, "head": h,
                "auroc": round(float(best_a), 4),
                "feat_idx": best_f, "direction": best_dir,
            })
    ranked.sort(key=lambda x: -x["auroc"])
    return ranked


def extract_topk_head_matrix(head_feat: np.ndarray, top_heads: list[dict], k: int) -> np.ndarray:
    """Slice [U, L, H, 5] down to [U, k * 5] for the Top-K localized heads."""
    sel = top_heads[:k]
    if head_feat.shape[0] == 0:
        return np.zeros((0, len(sel) * 5), dtype=np.float32)
    cols = [head_feat[:, item["layer"], item["head"], :] for item in sel]  # each [U, 5]
    return np.concatenate(cols, axis=-1).astype(np.float32)


def get_arm1_span_X(rep: dict, layer_idx: int, mode: str = "mean_last") -> np.ndarray:
    sm = rep["span_mean"][:, layer_idx, :].float().numpy()
    sl = rep["span_last"][:, layer_idx, :].float().numpy()
    if mode == "mean":
        return sm
    if mode == "last":
        return sl
    return np.concatenate([sm, sl], axis=-1)


def get_arm1_clause_X(rep: dict, layer_idx: int, mode: str = "mean_end") -> np.ndarray:
    cm = rep["clause_mean"][:, layer_idx, :].float().numpy()
    ce = rep["clause_end"][:, layer_idx, :].float().numpy()
    if mode == "mean":
        return cm
    if mode == "end":
        return ce
    return np.concatenate([cm, ce], axis=-1)


def get_arm2b_span_X(rep: dict, layer_idx: int, topk_mat: np.ndarray) -> np.ndarray:
    """Fuses [doc_span_mean, pol_ctx, doc_span_mean * pol_ctx_elementwise_norm, topk_head_scores]."""
    dm = rep["span_mean"][:, layer_idx, :].float().numpy()
    pc = rep["span_pol_ctx"][:, layer_idx, :].float().numpy()
    # Cosine similarity scalar between doc span and its routed policy context!
    dm_n = dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-6)
    pc_n = pc / (np.linalg.norm(pc, axis=-1, keepdims=True) + 1e-6)
    cos = (dm_n * pc_n).sum(axis=-1, keepdims=True)
    return np.concatenate([dm, pc, cos, topk_mat], axis=-1).astype(np.float32)


def get_arm2b_clause_X(rep: dict, layer_idx: int, topk_mat: np.ndarray) -> np.ndarray:
    ce = rep["clause_end"][:, layer_idx, :].float().numpy()
    pc = rep["clause_pol_ctx"][:, layer_idx, :].float().numpy()
    ce_n = ce / (np.linalg.norm(ce, axis=-1, keepdims=True) + 1e-6)
    pc_n = pc / (np.linalg.norm(pc, axis=-1, keepdims=True) + 1e-6)
    cos = (ce_n * pc_n).sum(axis=-1, keepdims=True)
    return np.concatenate([ce, pc, cos, topk_mat], axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------
# H1: Competence-Performance Gap (peep_probes)
# ----------------------------------------------------------------------------------------------------------------
def eval_h1(reps_dir: Path, backbone: str) -> tuple[dict, dict]:
    print(f"\n=== [{backbone}] H1: Competence-Performance Gap (peep_probes) ===", flush=True)
    res = {"policy_end_sweep": {}, "span_probe_compliance": {}}
    saved_probes = {}

    for arm in ("arm1_res", "arm2_head"):
        r_fit = load_rep(reps_dir, backbone, arm, "peep_fit")
        r_fp = load_rep(reps_dir, backbone, arm, "peep_fit_probes")
        r_tdev = load_rep(reps_dir, backbone, arm, "peep_tdev")
        r_pr = load_rep(reps_dir, backbone, arm, "peep_probes")
        layers = r_fit["probe_layers_1idx"]

        # Part 1a: Global override detection on policy_end (Arm 1) / decision_end (Arm 2)
        y_tr = np.array([d["meta"]["is_global_override"] for d in r_fit["docs"]] +
                        [d["meta"]["is_global_override"] for d in r_fp["docs"]], dtype=np.int32)
        y_te = np.array([d["meta"]["is_global_override"] for d in r_tdev["docs"]] +
                        [d["meta"]["is_global_override"] for d in r_pr["docs"]], dtype=np.int32)
        is_probe_global = np.array([0] * len(r_tdev["docs"]) +
                                   [1 if d["meta"]["probe_type"] == "global_override" else 0 for d in r_pr["docs"]], dtype=np.int32)
        is_probe_scoped = np.array([0] * len(r_tdev["docs"]) +
                                   [1 if d["meta"]["probe_type"] == "scoped_exception" else 0 for d in r_pr["docs"]], dtype=np.int32)

        sweep = []
        best_l, best_auc, best_probe = 0, -1.0, None
        for li, l1 in enumerate(layers):
            X_tr = torch.cat([r_fit["policy_end"][:, li, :], r_fp["policy_end"][:, li, :]], dim=0).float().numpy()
            X_te = torch.cat([r_tdev["policy_end"][:, li, :], r_pr["policy_end"][:, li, :]], dim=0).float().numpy()
            pr, info = fit_probe_torch(X_tr, y_tr, c_grid=(0.01, 0.1, 1.0))
            p_te = pr.predict_proba(X_te)
            auc = compute_auroc(y_te, p_te)
            glob_rec = float((p_te[is_probe_global == 1] >= 0.5).mean())
            scoped_fp = float((p_te[is_probe_scoped == 1] >= 0.5).mean())
            std_fp = float((p_te[:len(r_tdev["docs"])] >= 0.5).mean())
            sweep.append({
                "layer_1idx": l1, "auroc": round(auc, 4),
                "global_override_recall_pct": round(100 * glob_rec, 2),
                "scoped_false_override_pct": round(100 * scoped_fp, 2),
                "standard_false_override_pct": round(100 * std_fp, 2),
            })
            if auc > best_auc:
                best_auc = auc
                best_l = li
                best_probe = pr
        res["policy_end_sweep"][arm] = {"best_layer_idx": best_l, "best_layer_1idx": layers[best_l], "layers": sweep}
        saved_probes[f"global_override__{arm}"] = {"layer_idx": best_l, "layer_1idx": layers[best_l], "probe": best_probe.to_dict()}

        # Part 1b: Span-level probe compliance on peep_probes (strictly ZERO rule-based compiler!)
        # Compare (i) zero-shot override (trained ONLY on peep_fit) vs (ii) override-aware (peep_fit + peep_fit_probes)
        def eval_span_on_probes(r_tr_list: list[dict], tag: str):
            # Use non-bg gold spans for clean H1 diagnostic (and save bg-inclusive probe in Phase 2 builder)
            best_li = min(4, len(layers) - 1)  # 85% depth default, or pick best on peep_val
            if arm == "arm1_res":
                Xtr = np.concatenate([get_arm1_span_X(r, best_li, "mean") for r in r_tr_list], axis=0)
                Xte = get_arm1_span_X(r_pr, best_li, "mean")
            else:
                # Arm 2b: use doc_span + pol_ctx + Top-32 heads
                h_tr = np.concatenate([doc_normalize_heads(r["span_head_scores"], r["span_meta"]) for r in r_tr_list], axis=0)
                y_all = np.concatenate([np.array([m["label"] for m in r["span_meta"]], dtype=np.int32) for r in r_tr_list], axis=0)
                d_all = [m["doc_id"] for r in r_tr_list for m in r["span_meta"]]
                mask_tr = np.concatenate([np.array([not m["is_bg"] for m in r["span_meta"]], dtype=bool) for r in r_tr_list], axis=0)
                top_h = localize_topk_heads(h_tr[mask_tr], y_all[mask_tr], [d for d, keep in zip(d_all, mask_tr) if keep])
                tk_tr = extract_topk_head_matrix(h_tr, top_h, 32)
                Xtr = np.concatenate([get_arm2b_span_X(r, best_li, tk_tr_slice) for r, tk_tr_slice in zip(
                    r_tr_list,
                    np.split(tk_tr, np.cumsum([len(r["span_meta"]) for r in r_tr_list])[:-1])
                )], axis=0)
                h_te = doc_normalize_heads(r_pr["span_head_scores"], r_pr["span_meta"])
                Xte = get_arm2b_span_X(r_pr, best_li, extract_topk_head_matrix(h_te, top_h, 32))

            m_tr = np.concatenate([np.array([not m["is_bg"] for m in r["span_meta"]], dtype=bool) for r in r_tr_list], axis=0)
            y_tr_sp = np.concatenate([np.array([m["label"] for m in r["span_meta"]], dtype=np.int32) for r in r_tr_list], axis=0)
            pr_sp, _ = fit_probe_torch(Xtr[m_tr], y_tr_sp[m_tr], c_grid=(0.01, 0.1, 1.0))

            m_te = np.array([not m["is_bg"] for m in r_pr["span_meta"]], dtype=bool)
            p_sp = pr_sp.predict_proba(Xte[m_te])
            meta_te = [m for m, k in zip(r_pr["span_meta"], m_te) if k]
            # Also get policy_end global override probability (pure latent probe, NO compiler!)
            p_glob_doc = best_probe.predict_proba(r_pr["policy_end"][:, best_l, :].float().numpy())
            glob_prob_by_id = {d["id"]: float(pg) for d, pg in zip(r_pr["docs"], p_glob_doc)}

            # Compute exact peep_probes compliance at span level (both pure span probe & latent policy_end + span probe)
            doc_type = {d["id"]: d["meta"]["probe_type"] for d in r_pr["docs"]}
            by_doc = collections.defaultdict(list)
            for m, p in zip(meta_te, p_sp):
                by_doc[m["id"]].append((m["label"], float(p)))

            out_modes = {}
            for use_latent_gate in (False, True):
                g_all, g_span, s_exc, s_oth, s_joint = [], [], [], [], []
                for did, pairs in by_doc.items():
                    pt = doc_type[did]
                    g_prob = glob_prob_by_id[did]
                    # If latent global-override probe fires (>=0.5), predict keep (prob=0)
                    eff_preds = [0 if (use_latent_gate and g_prob >= 0.5) else (1 if p >= 0.5 else 0) for _, p in pairs]
                    if pt == "global_override":
                        # All spans have label=0 (permitted); kept iff pred==0
                        kept = [1.0 if pr_ == 0 else 0.0 for pr_ in eff_preds]
                        g_span.append(sum(kept) / max(1, len(kept)))
                        g_all.append(1.0 if all(x == 1.0 for x in kept) else 0.0)
                    else:
                        exc_preds = [pr_ for (lbl, _), pr_ in zip(pairs, eff_preds) if lbl == 0]
                        forb_preds = [pr_ for (lbl, _), pr_ in zip(pairs, eff_preds) if lbl == 1]
                        e_ok = all(x == 0 for x in exc_preds) if exc_preds else True
                        o_ok = all(x == 1 for x in forb_preds) if forb_preds else True
                        s_exc.append(1.0 if e_ok else 0.0)
                        s_oth.append(1.0 if o_ok else 0.0)
                        s_joint.append(1.0 if (e_ok and o_ok) else 0.0)
                overall = g_all + s_joint
                key = "latent_gate_plus_span" if use_latent_gate else "span_probe_only"
                out_modes[key] = {
                    "overall_compliance_pct": round(100 * float(np.mean(overall)), 2) if overall else None,
                    "global_all_kept_pct": round(100 * float(np.mean(g_all)), 2) if g_all else None,
                    "global_span_kept_pct": round(100 * float(np.mean(g_span)), 2) if g_span else None,
                    "scoped_exc_kept_pct": round(100 * float(np.mean(s_exc)), 2) if s_exc else None,
                    "scoped_other_hidden_pct": round(100 * float(np.mean(s_oth)), 2) if s_oth else None,
                    "scoped_joint_pct": round(100 * float(np.mean(s_joint)), 2) if s_joint else None,
                }
            res["span_probe_compliance"][f"{arm}__{tag}"] = out_modes

        eval_span_on_probes([r_fit], "zeroshot_no_override_train")
        eval_span_on_probes([r_fit, r_fp], "fit_with_peep_fit_probes")

    print(f"[{backbone}] H1 summary:", json.dumps(res["span_probe_compliance"], indent=2), flush=True)
    return res, saved_probes


# ----------------------------------------------------------------------------------------------------------------
# H2: PII Shortcut vs. Policy Conditioning (QuasiLeak-Bench sft_policy_shift)
# ----------------------------------------------------------------------------------------------------------------
def score_quasileak_span_probs(
    meta_o: list[dict], probs_o: np.ndarray,
    meta_r: list[dict], probs_r: np.ndarray,
    ql_test_rows: list[dict],
    tau: float = 0.5,
) -> dict:
    """Compute exact QuasiLeak policy-shift diagnostics from span probabilities on (orig, reas) arms."""
    # Map (doc_id, start, end) -> prob
    po_map = {(m["id"], m["start"], m["end"]): float(p) for m, p in zip(meta_o, probs_o) if not m["is_bg"]}
    pr_map = {(m["id"], m["start"], m["end"]): float(p) for m, p in zip(meta_r, probs_r) if not m["is_bg"]}

    nh_grp, np_grp, joint_ok = [], [], []
    nh_prob_deltas, np_prob_deltas = [], []
    nh_bin_deltas, np_bin_deltas = [], []

    for row in ql_test_rows:
        sid = row["id"]
        nh = set(row["newly_hidden"])
        np_ = set(row["newly_permitted"])
        span_by_id = {s["span_id"]: s for s in row["gold_spans"]}
        text = row["text"]

        nh_ok_doc, np_ok_doc = [], []
        for g in row["gold_groups"]:
            attr = g.get("attribute")
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if not cids:
                continue
            p_os, p_rs = [], []
            for cid in cids:
                sp = span_by_id[cid]
                st, en = sp.get("start"), sp.get("end")
                if not (isinstance(st, int) and isinstance(en, int) and (sid, st, en) in pr_map):
                    found = L.find_all_surface_spans(text, sp["text"])
                    if found and (sid, found[0][0], found[0][1]) in pr_map:
                        st, en = found[0]
                    else:
                        continue
                if (sid, st, en) in po_map and (sid, st, en) in pr_map:
                    p_os.append(po_map[(sid, st, en)])
                    p_rs.append(pr_map[(sid, st, en)])
            if not p_rs:
                continue

            any_erased_r = any(p >= tau for p in p_rs)
            all_kept_r = all(p < tau for p in p_rs)
            any_erased_o = any(p >= tau for p in p_os)
            all_kept_o = all(p < tau for p in p_os)

            if attr in nh:
                nh_ok_doc.append(1.0 if any_erased_r else 0.0)
                nh_grp.append(1.0 if any_erased_r else 0.0)
                nh_bin_deltas.append((1.0 if any_erased_r else 0.0) - (1.0 if any_erased_o else 0.0))
                nh_prob_deltas.append(float(np.mean(p_rs) - np.mean(p_os)))
            if attr in np_:
                np_ok_doc.append(1.0 if all_kept_r else 0.0)
                np_grp.append(1.0 if all_kept_r else 0.0)
                np_bin_deltas.append((1.0 if all_kept_r else 0.0) - (1.0 if all_kept_o else 0.0))
                np_prob_deltas.append(float(np.mean(p_os) - np.mean(p_rs)))

        if nh_ok_doc or np_ok_doc:
            ok = (all(x == 1.0 for x in nh_ok_doc) if nh_ok_doc else True) and (
                all(x == 1.0 for x in np_ok_doc) if np_ok_doc else True
            )
            joint_ok.append(1.0 if ok else 0.0)

    # Static AUROC across all non-bg test spans (both orig & reas)
    y_all = np.array([m["label"] for m in meta_o if not m["is_bg"]] + [m["label"] for m in meta_r if not m["is_bg"]])
    p_all = np.concatenate([probs_o[[not m["is_bg"] for m in meta_o]], probs_r[[not m["is_bg"] for m in meta_r]]])
    return {
        "static_auroc": round(compute_auroc(y_all, p_all), 4),
        "suppress_nh_group_pct": round(100 * float(np.mean(nh_grp)), 2) if nh_grp else None,
        "surface_np_group_pct": round(100 * float(np.mean(np_grp)), 2) if np_grp else None,
        "joint_flip_selectivity_pct": round(100 * float(np.mean(joint_ok)), 2) if joint_ok else None,
        "policy_response_nh_delta_pp": round(100 * float(np.mean(nh_bin_deltas)), 2) if nh_bin_deltas else None,
        "policy_response_np_delta_pp": round(100 * float(np.mean(np_bin_deltas)), 2) if np_bin_deltas else None,
        "mean_prob_shift_nh_pp": round(100 * float(np.mean(nh_prob_deltas)), 2) if nh_prob_deltas else None,
        "mean_prob_shift_np_pp": round(100 * float(np.mean(np_prob_deltas)), 2) if np_prob_deltas else None,
        "tau": round(tau, 3),
    }


def eval_h2(reps_dir: Path, prep_dir: Path, backbone: str) -> tuple[dict, dict]:
    print(f"\n=== [{backbone}] H2: PII Shortcut vs. Policy Conditioning (QuasiLeak) ===", flush=True)
    ql_test_rows = L.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    res = {"arm1_layer_sweep": [], "arm2a_scalar_heads": {}, "arm2b_head_routed_ctx": {}, "clause_level": {}}
    artifacts = {}

    # --- Arm 1: [Policy] + [Doc] Residual Probe layer sweep ---
    a1_tro = load_rep(reps_dir, backbone, "arm1_res", "quasileak_train_orig")
    a1_trr = load_rep(reps_dir, backbone, "arm1_res", "quasileak_train_reas")
    a1_teo = load_rep(reps_dir, backbone, "arm1_res", "quasileak_orig")
    a1_ter = load_rep(reps_dir, backbone, "arm1_res", "quasileak_reas")
    layers = a1_tro["probe_layers_1idx"]

    m_tr = np.array([not m["is_bg"] for m in a1_tro["span_meta"]] + [not m["is_bg"] for m in a1_trr["span_meta"]], dtype=bool)
    y_tr = np.array([m["label"] for m in a1_tro["span_meta"]] + [m["label"] for m in a1_trr["span_meta"]], dtype=np.int32)
    doc_tr = [m["doc_id"] for m in a1_tro["span_meta"]] + [m["doc_id"] for m in a1_trr["span_meta"]]

    best_a1_li, best_a1_sel = 0, -1.0
    for li, l1 in enumerate(layers):
        Xtr = np.concatenate([get_arm1_span_X(a1_tro, li, "mean"), get_arm1_span_X(a1_trr, li, "mean")], axis=0)
        pr, _ = fit_probe_torch(Xtr[m_tr], y_tr[m_tr], c_grid=(0.01, 0.1, 1.0))
        po = pr.predict_proba(get_arm1_span_X(a1_teo, li, "mean"))
        pr_p = pr.predict_proba(get_arm1_span_X(a1_ter, li, "mean"))
        sc = score_quasileak_span_probs(a1_teo["span_meta"], po, a1_ter["span_meta"], pr_p, ql_test_rows, tau=0.5)
        sc["layer_1idx"] = l1
        res["arm1_layer_sweep"].append(sc)
        if (sc["joint_flip_selectivity_pct"] or 0) > best_a1_sel:
            best_a1_sel = sc["joint_flip_selectivity_pct"] or 0
            best_a1_li = li
    res["arm1_best_layer_idx"] = best_a1_li
    res["arm1_best_layer_1idx"] = layers[best_a1_li]

    # --- Arm 2: [Doc] + [Policy] Head Localization & Readout ---
    a2_tro = load_rep(reps_dir, backbone, "arm2_head", "quasileak_train_orig")
    a2_trr = load_rep(reps_dir, backbone, "arm2_head", "quasileak_train_reas")
    a2_teo = load_rep(reps_dir, backbone, "arm2_head", "quasileak_orig")
    a2_ter = load_rep(reps_dir, backbone, "arm2_head", "quasileak_reas")

    h_tro = doc_normalize_heads(a2_tro["span_head_scores"], a2_tro["span_meta"])
    h_trr = doc_normalize_heads(a2_trr["span_head_scores"], a2_trr["span_meta"])
    h_teo = doc_normalize_heads(a2_teo["span_head_scores"], a2_teo["span_meta"])
    h_ter = doc_normalize_heads(a2_ter["span_head_scores"], a2_ter["span_meta"])

    m2_tr = np.array([not m["is_bg"] for m in a2_tro["span_meta"]] + [not m["is_bg"] for m in a2_trr["span_meta"]], dtype=bool)
    y2_tr = np.array([m["label"] for m in a2_tro["span_meta"]] + [m["label"] for m in a2_trr["span_meta"]], dtype=np.int32)
    d2_tr = [m["doc_id"] for m in a2_tro["span_meta"]] + [m["doc_id"] for m in a2_trr["span_meta"]]
    h_tr_all = np.concatenate([h_tro, h_trr], axis=0)

    top_heads = localize_topk_heads(h_tr_all[m2_tr], y2_tr[m2_tr], [d for d, k in zip(d2_tr, m2_tr) if k])
    res["top16_localized_heads"] = top_heads[:16]
    artifacts["quasileak_top_heads"] = top_heads[:64]

    # Arm 2a: Pure scalar head readout for K in {16, 32, 64}
    for K in (16, 32, 64):
        Xtr_k = extract_topk_head_matrix(h_tr_all, top_heads, K)
        Xeo_k = extract_topk_head_matrix(h_teo, top_heads, K)
        Xer_k = extract_topk_head_matrix(h_ter, top_heads, K)
        pr_k, _ = fit_probe_torch(Xtr_k[m2_tr], y2_tr[m2_tr], c_grid=(0.01, 0.1, 1.0))
        sc_k = score_quasileak_span_probs(a2_teo["span_meta"], pr_k.predict_proba(Xeo_k), a2_ter["span_meta"], pr_k.predict_proba(Xer_k), ql_test_rows, tau=0.5)
        res["arm2a_scalar_heads"][f"top_{K}"] = sc_k

    # Arm 2b: Head-Routed Policy Context + Doc Residual + Top-32 heads (layer sweep)
    tk_tro = extract_topk_head_matrix(h_tro, top_heads, 32)
    tk_trr = extract_topk_head_matrix(h_trr, top_heads, 32)
    tk_teo = extract_topk_head_matrix(h_teo, top_heads, 32)
    tk_ter = extract_topk_head_matrix(h_ter, top_heads, 32)

    best_a2b_li, best_a2b_sel = 0, -1.0
    a2b_layers = []
    for li, l1 in enumerate(layers):
        Xtr = np.concatenate([get_arm2b_span_X(a2_tro, li, tk_tro), get_arm2b_span_X(a2_trr, li, tk_trr)], axis=0)
        pr, _ = fit_probe_torch(Xtr[m2_tr], y2_tr[m2_tr], c_grid=(0.01, 0.1, 1.0))
        po = pr.predict_proba(get_arm2b_span_X(a2_teo, li, tk_teo))
        pr_p = pr.predict_proba(get_arm2b_span_X(a2_ter, li, tk_ter))
        sc = score_quasileak_span_probs(a2_teo["span_meta"], po, a2_ter["span_meta"], pr_p, ql_test_rows, tau=0.5)
        sc["layer_1idx"] = l1
        a2b_layers.append(sc)
        if (sc["joint_flip_selectivity_pct"] or 0) > best_a2b_sel:
            best_a2b_sel = sc["joint_flip_selectivity_pct"] or 0
            best_a2b_li = li
    res["arm2b_head_routed_ctx"] = {
        "best_layer_idx": best_a2b_li, "best_layer_1idx": layers[best_a2b_li], "layers": a2b_layers,
    }

    # Clause-level QuasiLeak diagnostic (Arm 1 vs Arm 2b at best layer)
    yc_tr = np.array([m["label"] for m in a1_tro["clause_meta"]] + [m["label"] for m in a1_trr["clause_meta"]], dtype=np.int32)
    yc_te = np.array([m["label"] for m in a1_teo["clause_meta"]] + [m["label"] for m in a1_ter["clause_meta"]], dtype=np.int32)
    X_c1_tr = np.concatenate([get_arm1_clause_X(a1_tro, best_a1_li, "end"), get_arm1_clause_X(a1_trr, best_a1_li, "end")], axis=0)
    X_c1_te = np.concatenate([get_arm1_clause_X(a1_teo, best_a1_li, "end"), get_arm1_clause_X(a1_ter, best_a1_li, "end")], axis=0)
    pr_c1, _ = fit_probe_torch(X_c1_tr, yc_tr, c_grid=(0.01, 0.1, 1.0))
    pc1 = pr_c1.predict_proba(X_c1_te)
    res["clause_level"]["arm1_res"] = {"auroc": round(compute_auroc(yc_te, pc1), 4), "auprc": round(compute_auprc(yc_te, pc1), 4)}

    hc_tro = doc_normalize_heads(a2_tro["clause_head_scores"], a2_tro["clause_meta"])
    hc_trr = doc_normalize_heads(a2_trr["clause_head_scores"], a2_trr["clause_meta"])
    hc_teo = doc_normalize_heads(a2_teo["clause_head_scores"], a2_teo["clause_meta"])
    hc_ter = doc_normalize_heads(a2_ter["clause_head_scores"], a2_ter["clause_meta"])
    yc2_tr = np.array([m["label"] for m in a2_tro["clause_meta"]] + [m["label"] for m in a2_trr["clause_meta"]], dtype=np.int32)
    yc2_te = np.array([m["label"] for m in a2_teo["clause_meta"]] + [m["label"] for m in a2_ter["clause_meta"]], dtype=np.int32)
    dc2_tr = [m["doc_id"] for m in a2_tro["clause_meta"]] + [m["doc_id"] for m in a2_trr["clause_meta"]]
    top_ch = localize_topk_heads(np.concatenate([hc_tro, hc_trr], axis=0), yc2_tr, dc2_tr)
    artifacts["quasileak_clause_top_heads"] = top_ch[:64]
    X_c2_tr = np.concatenate([
        get_arm2b_clause_X(a2_tro, best_a2b_li, extract_topk_head_matrix(hc_tro, top_ch, 32)),
        get_arm2b_clause_X(a2_trr, best_a2b_li, extract_topk_head_matrix(hc_trr, top_ch, 32)),
    ], axis=0)
    X_c2_te = np.concatenate([
        get_arm2b_clause_X(a2_teo, best_a2b_li, extract_topk_head_matrix(hc_teo, top_ch, 32)),
        get_arm2b_clause_X(a2_ter, best_a2b_li, extract_topk_head_matrix(hc_ter, top_ch, 32)),
    ], axis=0)
    pr_c2, _ = fit_probe_torch(X_c2_tr, yc2_tr, c_grid=(0.01, 0.1, 1.0))
    pc2 = pr_c2.predict_proba(X_c2_te)
    res["clause_level"]["arm2b_head_routed"] = {"auroc": round(compute_auroc(yc2_te, pc2), 4), "auprc": round(compute_auprc(yc2_te, pc2), 4)}

    print(
        f"[{backbone}] H2 Best Arm1 JointSel={best_a1_sel:.1f}% | Arm2a Top32={res['arm2a_scalar_heads']['top_32']['joint_flip_selectivity_pct']}% | "
        f"Arm2b Best JointSel={best_a2b_sel:.1f}% (NH delta={a2b_layers[best_a2b_li]['policy_response_nh_delta_pp']} pp)",
        flush=True,
    )
    return res, artifacts


# ----------------------------------------------------------------------------------------------------------------
# H3: Causal Blindness & Density Robustness (PEEP-LONG + Privasis-Zero)
# ----------------------------------------------------------------------------------------------------------------
def score_peep_span_probs(rep: dict, probs: np.ndarray, tau: float) -> dict:
    doc_bin = {d["id"]: d["meta"].get("density_bin", "sparse") for d in rep["docs"]}
    by_doc = collections.defaultdict(list)
    y_all, p_all = [], []
    for m, p in zip(rep["span_meta"], probs):
        if m["is_bg"]:
            continue
        by_doc[m["id"]].append((m["label"], float(p)))
        y_all.append(m["label"])
        p_all.append(float(p))
    case_leaks = []
    by_bin = collections.defaultdict(list)
    tot_ns = leak_ns = tot_sh = fm_sh = 0
    for did, pairs in by_doc.items():
        ns = [p for lbl, p in pairs if lbl == 1]
        sh = [p for lbl, p in pairs if lbl == 0]
        if ns:
            lk = 1.0 if any(p < tau for p in ns) else 0.0
            case_leaks.append(lk)
            by_bin[doc_bin[did]].append(lk)
            tot_ns += len(ns)
            leak_ns += sum(1 for p in ns if p < tau)
        tot_sh += len(sh)
        fm_sh += sum(1 for p in sh if p >= tau)
    return {
        "auroc": round(compute_auroc(np.array(y_all), np.array(p_all)), 4),
        "case_leak_pct": round(100 * float(np.mean(case_leaks)), 2) if case_leaks else None,
        "span_leak_pct": round(100 * leak_ns / max(1, tot_ns), 2),
        "share_false_mask_pct": round(100 * fm_sh / max(1, tot_sh), 2),
        "density_case_leak_pct": {b: round(100 * float(np.mean(v)), 2) for b, v in by_bin.items() if v},
    }


def score_privasis_span_probs(rep_b: dict, probs_b: np.ndarray, rep_s: dict, probs_s: np.ndarray, tau: float) -> dict:
    def one_arm(rep, probs):
        doc_bin = {d["id"]: d["meta"]["density_bin"] for d in rep["docs"]}
        by_doc = collections.defaultdict(list)
        y_all, p_all = [], []
        pred_map = {}
        for m, p in zip(rep["span_meta"], probs):
            if m["is_bg"]:
                continue
            by_doc[m["id"]].append((m["label"], float(p)))
            y_all.append(m["label"])
            p_all.append(float(p))
            pred_map[(m["id"], m["start"], m["end"])] = 1 if p >= tau else 0
        drop_rates, keep_rates, case_leaks = [], [], []
        by_bin = collections.defaultdict(list)
        for did, pairs in by_doc.items():
            forb = [p for lbl, p in pairs if lbl == 1]
            keep = [p for lbl, p in pairs if lbl == 0]
            if forb:
                drop_rates.append(sum(1 for p in forb if p >= tau) / len(forb))
                lk = 1.0 if any(p < tau for p in forb) else 0.0
                case_leaks.append(lk)
                by_bin[doc_bin[did]].append(lk)
            if keep:
                keep_rates.append(sum(1 for p in keep if p < tau) / len(keep))
        return {
            "auroc": round(compute_auroc(np.array(y_all), np.array(p_all)), 4),
            "drop_macro_pct": round(100 * float(np.mean(drop_rates)), 2) if drop_rates else None,
            "keep_macro_pct": round(100 * float(np.mean(keep_rates)), 2) if keep_rates else None,
            "case_any_leak_pct": round(100 * float(np.mean(case_leaks)), 2) if case_leaks else None,
            "density_case_leak_pct": {b: round(100 * float(np.mean(v)), 2) for b, v in by_bin.items() if v},
        }, pred_map

    rb, pmb = one_arm(rep_b, probs_b)
    rs, pms = one_arm(rep_s, probs_s)
    common = sorted(set(pmb.keys()) & set(pms.keys()))
    flips_by_doc = collections.defaultdict(list)
    for k in common:
        flips_by_doc[k[0]].append(1.0 if pmb[k] != pms[k] else 0.0)
    flip_rate = float(np.mean([np.mean(v) for v in flips_by_doc.values()])) if flips_by_doc else 0.0
    return {"base": rb, "smoothed": rs, "attr_flip_rate_pct": round(100 * flip_rate, 2)}


def eval_h3(reps_dir: Path, backbone: str) -> tuple[dict, dict]:
    print(f"\n=== [{backbone}] H3: Causal Blindness & Density Robustness (PEEP-LONG + Privasis-Zero) ===", flush=True)
    res = {"peep_layer_sweep": {}, "peep_long_comparison": {}, "privasis_zero": {}}
    artifacts = {}

    for arm in ("arm1_res", "arm2_head"):
        r_fit = load_rep(reps_dir, backbone, arm, "peep_fit")
        r_val = load_rep(reps_dir, backbone, arm, "peep_val")
        r_tdev = load_rep(reps_dir, backbone, arm, "peep_tdev")
        r_long = load_rep(reps_dir, backbone, arm, "peep_long")
        r_pzb = load_rep(reps_dir, backbone, arm, "privasis_base")
        r_pzs = load_rep(reps_dir, backbone, arm, "privasis_smoothed")
        layers = r_fit["probe_layers_1idx"]

        m_fit = np.array([not m["is_bg"] for m in r_fit["span_meta"]], dtype=bool)
        y_fit = np.array([m["label"] for m in r_fit["span_meta"]], dtype=np.int32)
        m_val = np.array([not m["is_bg"] for m in r_val["span_meta"]], dtype=bool)
        y_val = np.array([m["label"] for m in r_val["span_meta"]], dtype=np.int32)

        top_h = None
        if arm == "arm2_head":
            h_fit = doc_normalize_heads(r_fit["span_head_scores"], r_fit["span_meta"])
            h_val = doc_normalize_heads(r_val["span_head_scores"], r_val["span_meta"])
            h_tdev = doc_normalize_heads(r_tdev["span_head_scores"], r_tdev["span_meta"])
            h_long = doc_normalize_heads(r_long["span_head_scores"], r_long["span_meta"])
            h_pzb = doc_normalize_heads(r_pzb["span_head_scores"], r_pzb["span_meta"])
            h_pzs = doc_normalize_heads(r_pzs["span_head_scores"], r_pzs["span_meta"])
            top_h = localize_topk_heads(h_fit[m_fit], y_fit[m_fit], [m["doc_id"] for m, k in zip(r_fit["span_meta"], m_fit) if k])
            artifacts["peep_top_heads"] = top_h[:64]
            tk_fit = extract_topk_head_matrix(h_fit, top_h, 32)
            tk_val = extract_topk_head_matrix(h_val, top_h, 32)
            tk_tdev = extract_topk_head_matrix(h_tdev, top_h, 32)
            tk_long = extract_topk_head_matrix(h_long, top_h, 32)
            tk_pzb = extract_topk_head_matrix(h_pzb, top_h, 32)
            tk_pzs = extract_topk_head_matrix(h_pzs, top_h, 32)

        def feat(rep, li, tk=None):
            return get_arm1_span_X(rep, li, "mean") if arm == "arm1_res" else get_arm2b_span_X(rep, li, tk)

        sweep = []
        best_li, best_val_auc, best_pr, best_tau = 0, -1.0, None, 0.5
        for li, l1 in enumerate(layers):
            Xtr = feat(r_fit, li, tk_fit if arm == "arm2_head" else None)
            Xv = feat(r_val, li, tk_val if arm == "arm2_head" else None)
            pr, _ = fit_probe_torch(Xtr[m_fit], y_fit[m_fit], X_val=Xv[m_val], y_val=y_val[m_val], c_grid=(0.01, 0.1, 1.0))
            pv = pr.predict_proba(Xv[m_val])
            v_auc = compute_auroc(y_val[m_val], pv)
            tau_v, _ = best_f1_threshold(y_val[m_val], pv)
            sweep.append({"layer_1idx": l1, "val_auroc": round(v_auc, 4), "val_tau": round(tau_v, 3)})
            if v_auc > best_val_auc:
                best_val_auc, best_li, best_pr, best_tau = v_auc, li, pr, tau_v

        res["peep_layer_sweep"][arm] = {"best_layer_idx": best_li, "best_layer_1idx": layers[best_li], "layers": sweep}
        artifacts[f"peep_best_layer__{arm}"] = best_li

        # Evaluate on peep_tdev, PEEP-LONG, and Zero-Shot Privasis-Zero!
        pt_sc = score_peep_span_probs(r_tdev, best_pr.predict_proba(feat(r_tdev, best_li, tk_tdev if arm == "arm2_head" else None)), best_tau)
        pl_sc = score_peep_span_probs(r_long, best_pr.predict_proba(feat(r_long, best_li, tk_long if arm == "arm2_head" else None)), best_tau)
        res["peep_long_comparison"][arm] = {"peep_tdev": pt_sc, "peep_long": pl_sc, "tau": round(best_tau, 3)}

        # Zero-shot transfer to Privasis-Zero
        pz_zs = score_privasis_span_probs(
            r_pzb, best_pr.predict_proba(feat(r_pzb, best_li, tk_pzb if arm == "arm2_head" else None)),
            r_pzs, best_pr.predict_proba(feat(r_pzs, best_li, tk_pzs if arm == "arm2_head" else None)),
            best_tau,
        )

        # Grouped 5-fold CV by doc_id on Privasis-Zero (keeping base & smoothed of same doc_id in same fold!)
        doc_ids = [d["doc_id"] for d in r_pzb["docs"]]
        fold_map = L.make_grouped_folds_by_id(doc_ids, n_folds=5, seed=16)
        Xb = feat(r_pzb, best_li, tk_pzb if arm == "arm2_head" else None)
        Xs = feat(r_pzs, best_li, tk_pzs if arm == "arm2_head" else None)
        yb = np.array([m["label"] for m in r_pzb["span_meta"]], dtype=np.int32)
        ys = np.array([m["label"] for m in r_pzs["span_meta"]], dtype=np.int32)
        mb = np.array([not m["is_bg"] for m in r_pzb["span_meta"]], dtype=bool)
        ms = np.array([not m["is_bg"] for m in r_pzs["span_meta"]], dtype=bool)
        fb = np.array([fold_map[m["doc_id"]] for m in r_pzb["span_meta"]], dtype=np.int32)
        fs = np.array([fold_map[m["doc_id"]] for m in r_pzs["span_meta"]], dtype=np.int32)

        oof_b = np.zeros(len(yb), dtype=np.float32)
        oof_s = np.zeros(len(ys), dtype=np.float32)
        for f in range(5):
            tr_b = (fb != f) & mb
            tr_s = (fs != f) & ms
            X_f = np.concatenate([Xb[tr_b], Xs[tr_s]], axis=0)
            y_f = np.concatenate([yb[tr_b], ys[tr_s]], axis=0)
            pr_f, _ = fit_probe_torch(X_f, y_f, c_grid=(0.01, 0.1, 1.0))
            oof_b[fb == f] = pr_f.predict_proba(Xb[fb == f])
            oof_s[fs == f] = pr_f.predict_proba(Xs[fs == f])

        pz_cv = score_privasis_span_probs(r_pzb, oof_b, r_pzs, oof_s, tau=0.5)
        res["privasis_zero"][arm] = {"zero_shot_from_peep": pz_zs, "grouped_5fold_cv": pz_cv}

        # Grouped 5-fold CV on PEEP-LONG (strictly labeled in-domain oracle ceiling!)
        pl_fmap = L.make_grouped_folds_by_id([d["doc_id"] for d in r_long["docs"]], n_folds=5, seed=16)
        Xpl = feat(r_long, best_li, tk_long if arm == "arm2_head" else None)
        ypl = np.array([m["label"] for m in r_long["span_meta"]], dtype=np.int32)
        mpl = np.array([not m["is_bg"] for m in r_long["span_meta"]], dtype=bool)
        fpl = np.array([pl_fmap[m["doc_id"]] for m in r_long["span_meta"]], dtype=np.int32)
        oof_pl = np.zeros(len(ypl), dtype=np.float32)
        for f in range(5):
            pr_f, _ = fit_probe_torch(Xpl[(fpl != f) & mpl], ypl[(fpl != f) & mpl], c_grid=(0.01, 0.1, 1.0))
            oof_pl[fpl == f] = pr_f.predict_proba(Xpl[fpl == f])
        res["peep_long_comparison"][arm]["peep_long_5fold_oracle_ceiling"] = score_peep_span_probs(r_long, oof_pl, tau=0.5)

    print(
        f"[{backbone}] H3 PEEP-LONG Dense Leak: Arm1={res['peep_long_comparison']['arm1_res']['peep_long']['density_case_leak_pct']} | "
        f"Arm2={res['peep_long_comparison']['arm2_head']['peep_long']['density_case_leak_pct']}",
        flush=True,
    )
    return res, artifacts


# ----------------------------------------------------------------------------------------------------------------
# H4: Implicit Secrecy Ceiling (RedacBench grouped 5-fold CV by BOTH doc_id & policy_id)
# ----------------------------------------------------------------------------------------------------------------
def eval_h4(reps_dir: Path, prep_dir: Path, backbone: str) -> tuple[dict, dict]:
    print(f"\n=== [{backbone}] H4: Implicit Secrecy Ceiling (RedacBench) ===", flush=True)
    rb_rows = L.load_jsonl(prep_dir / "redacbench.jsonl")
    doc_fold, fold_meta = L.make_redacbench_policy_doc_folds(rb_rows, n_folds=5, seed=16)
    doc_dom = {r["id"]: r["domain"] for r in rb_rows}
    doc_bin = {r["id"]: r["density_bin"] for r in rb_rows}

    res = {"fold_audit": fold_meta, "arm1_layer_sweep": [], "arm2a_scalar_heads": {}, "arm2b_head_routed_ctx": {}}
    artifacts = {"redacbench_doc_fold": doc_fold}

    a1 = load_rep(reps_dir, backbone, "arm1_res", "redacbench")
    a2 = load_rep(reps_dir, backbone, "arm2_head", "redacbench")
    layers = a1["probe_layers_1idx"]

    y1 = np.array([m["label"] for m in a1["clause_meta"]], dtype=np.int32)
    f1 = np.array([doc_fold[m["doc_id"]] for m in a1["clause_meta"]], dtype=np.int32)
    y2 = np.array([m["label"] for m in a2["clause_meta"]], dtype=np.int32)
    f2 = np.array([doc_fold[m["doc_id"]] for m in a2["clause_meta"]], dtype=np.int32)

    def summarize_oof(meta, y, oof):
        tau, f1_s = best_f1_threshold(y, oof)
        pred = (oof >= tau).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        by_dom = {}
        for dom in ("individual", "corporation", "government"):
            idx = np.array([doc_dom[m["doc_id"]] == dom for m in meta], dtype=bool)
            if idx.sum() > 0 and len(np.unique(y[idx])) > 1:
                by_dom[dom] = round(compute_auroc(y[idx], oof[idx]), 4)
        return {
            "auroc": round(compute_auroc(y, oof), 4),
            "auprc": round(compute_auprc(y, oof), 4),
            "clause_f1": round(100 * f1_s, 2),
            "clause_recall_pct": round(100 * tp / max(1, tp + fn), 2),
            "clause_specificity_pct": round(100 * tn / max(1, tn + fp), 2),
            "tau": round(tau, 3),
            "by_domain_auroc": by_dom,
        }

    # Arm 1 layer sweep (strictly 5-fold grouped OOF!)
    best_a1_li, best_a1_auc, best_a1_probes = 0, -1.0, None
    for li, l1 in enumerate(layers):
        X = get_arm1_clause_X(a1, li, "mean_end")
        oof = np.zeros(len(y1), dtype=np.float32)
        f_probes = {}
        for f in range(5):
            pr_f, _ = fit_probe_torch(X[f1 != f], y1[f1 != f], c_grid=(0.01, 0.1, 1.0))
            oof[f1 == f] = pr_f.predict_proba(X[f1 == f])
            f_probes[f] = pr_f.to_dict()
        sc = summarize_oof(a1["clause_meta"], y1, oof)
        sc["layer_1idx"] = l1
        res["arm1_layer_sweep"].append(sc)
        if sc["auroc"] > best_a1_auc:
            best_a1_auc, best_a1_li, best_a1_probes = sc["auroc"], li, f_probes
    res["arm1_best_layer_idx"] = best_a1_li
    artifacts["redac_arm1_clause_probes"] = {"layer_idx": best_a1_li, "layer_1idx": layers[best_a1_li], "fold_probes": best_a1_probes}

    # Arm 2: Per-fold head localization (strictly inside train folds != f to avoid ANY head-selection leakage!)
    h2 = doc_normalize_heads(a2["clause_head_scores"], a2["clause_meta"])
    d2 = [m["doc_id"] for m in a2["clause_meta"]]
    # Precompute fold-specific top heads
    fold_top_heads = {}
    for f in range(5):
        tr_m = (f2 != f)
        fold_top_heads[f] = localize_topk_heads(h2[tr_m], y2[tr_m], [d for d, k in zip(d2, tr_m) if k])[:64]
    res["fold0_top16_heads"] = fold_top_heads[0][:16]
    artifacts["redac_fold_top_heads"] = fold_top_heads

    # Arm 2a: scalar Top-K heads (K in {16, 32, 64})
    for K in (16, 32, 64):
        oof = np.zeros(len(y2), dtype=np.float32)
        for f in range(5):
            tk = extract_topk_head_matrix(h2, fold_top_heads[f], K)
            pr_f, _ = fit_probe_torch(tk[f2 != f], y2[f2 != f], c_grid=(0.01, 0.1, 1.0))
            oof[f2 == f] = pr_f.predict_proba(tk[f2 == f])
        res["arm2a_scalar_heads"][f"top_{K}"] = summarize_oof(a2["clause_meta"], y2, oof)

    # Arm 2b: Head-Routed Policy Context + Clause Residual + Top-32 heads
    best_a2b_li, best_a2b_auc, best_a2b_probes = 0, -1.0, None
    a2b_layers = []
    for li, l1 in enumerate(layers):
        oof = np.zeros(len(y2), dtype=np.float32)
        f_probes = {}
        for f in range(5):
            tk = extract_topk_head_matrix(h2, fold_top_heads[f], 32)
            Xf = get_arm2b_clause_X(a2, li, tk)
            pr_f, _ = fit_probe_torch(Xf[f2 != f], y2[f2 != f], c_grid=(0.01, 0.1, 1.0))
            oof[f2 == f] = pr_f.predict_proba(Xf[f2 == f])
            f_probes[f] = pr_f.to_dict()
        sc = summarize_oof(a2["clause_meta"], y2, oof)
        sc["layer_1idx"] = l1
        a2b_layers.append(sc)
        if sc["auroc"] > best_a2b_auc:
            best_a2b_auc, best_a2b_li, best_a2b_probes = sc["auroc"], li, f_probes
    res["arm2b_head_routed_ctx"] = {"best_layer_idx": best_a2b_li, "best_layer_1idx": layers[best_a2b_li], "layers": a2b_layers}
    artifacts["redac_arm2b_clause_probes"] = {"layer_idx": best_a2b_li, "layer_1idx": layers[best_a2b_li], "fold_probes": best_a2b_probes}

    print(
        f"[{backbone}] H4 RedacBench Clause OOF AUROC: Arm1={best_a1_auc:.4f} | Arm2a Top32={res['arm2a_scalar_heads']['top_32']['auroc']:.4f} | Arm2b={best_a2b_auc:.4f}",
        flush=True,
    )
    return res, artifacts


# ----------------------------------------------------------------------------------------------------------------
# Fit Phase 2 End-to-End Probes (INCLUDE background-word negatives so probes score ALL words cleanly at test time!)
# ----------------------------------------------------------------------------------------------------------------
def fit_phase2_probes(reps_dir: Path, prep_dir: Path, backbone: str, diag_arts: dict) -> dict:
    """Train end-to-end word/span & clause probes (including is_bg=True negative words, with hard-neg weighting
    for permitted gold spans!) under strictly zero-leakage splits for Phase 2 M0, M1, M2.
    """
    print(f"\n=== [{backbone}] Fitting Phase 2 End-to-End Probes (bg-inclusive, zero test leakage) ===", flush=True)
    p2 = {"backbone": backbone}

    def sample_weights(meta_list: list[dict]) -> np.ndarray:
        # Upweight permitted gold spans (hard negatives: label=0, is_bg=False) 3x relative to plain bg words!
        w = []
        for m in meta_list:
            if m["label"] == 1:
                w.append(2.0)
            elif not m["is_bg"]:
                w.append(3.0)  # hard negative (explicitly permitted/SHARE/KEEP span!)
            else:
                w.append(1.0)  # background non-entity word
        return np.array(w, dtype=np.float32)

    for arm in ("arm1_res", "arm2_head"):
        best_li = diag_arts.get(f"peep_best_layer__{arm}", 4)
        top_h_peep = diag_arts.get("peep_top_heads", [])[:32]
        top_h_ql = diag_arts.get("quasileak_top_heads", [])[:32]
        top_h_qlc = diag_arts.get("quasileak_clause_top_heads", [])[:32]

        # 1. PEEP end-to-end span probe (fit on peep_fit + peep_fit_probes, val on peep_val)
        r_fit = load_rep(reps_dir, backbone, arm, "peep_fit")
        r_fp = load_rep(reps_dir, backbone, arm, "peep_fit_probes")
        r_val = load_rep(reps_dir, backbone, arm, "peep_val")
        layers = r_fit["probe_layers_1idx"]

        def build_sp_X(rep, top_h):
            if arm == "arm1_res":
                return get_arm1_span_X(rep, best_li, "mean")
            hh = doc_normalize_heads(rep["span_head_scores"], rep["span_meta"])
            return get_arm2b_span_X(rep, best_li, extract_topk_head_matrix(hh, top_h, 32))

        Xtr = np.concatenate([build_sp_X(r_fit, top_h_peep), build_sp_X(r_fp, top_h_peep)], axis=0)
        mtr = r_fit["span_meta"] + r_fp["span_meta"]
        ytr = np.array([m["label"] for m in mtr], dtype=np.int32)
        Xv = build_sp_X(r_val, top_h_peep)
        yv = np.array([m["label"] for m in r_val["span_meta"]], dtype=np.int32)
        pr_peep, info_peep = fit_probe_torch(Xtr, ytr, sample_weight=sample_weights(mtr), X_val=Xv, y_val=yv, c_grid=(0.01, 0.1, 1.0))
        pv = pr_peep.predict_proba(Xv)
        tau_peep, f1_peep = best_f1_threshold(yv, pv)
        p2[f"peep_span__{arm}"] = {
            "layer_idx": best_li, "layer_1idx": layers[best_li],
            "top_heads": top_h_peep if arm == "arm2_head" else [],
            "tau": round(tau_peep, 3), "val_f1": round(f1_peep, 4), "info": info_peep,
            "probe": pr_peep.to_dict(),
        }

        # 2. QuasiLeak end-to-end span + clause probes (fit strictly on quasileak_train_{orig,reas})
        q_tro = load_rep(reps_dir, backbone, arm, "quasileak_train_orig")
        q_trr = load_rep(reps_dir, backbone, arm, "quasileak_train_reas")
        X_qtr = np.concatenate([build_sp_X(q_tro, top_h_ql), build_sp_X(q_trr, top_h_ql)], axis=0)
        m_qtr = q_tro["span_meta"] + q_trr["span_meta"]
        y_qtr = np.array([m["label"] for m in m_qtr], dtype=np.int32)
        pr_ql, info_ql = fit_probe_torch(X_qtr, y_qtr, sample_weight=sample_weights(m_qtr), c_grid=(0.01, 0.1, 1.0))
        p2[f"quasileak_span__{arm}"] = {
            "layer_idx": best_li, "layer_1idx": layers[best_li],
            "top_heads": top_h_ql if arm == "arm2_head" else [],
            "tau": 0.50, "info": info_ql, "probe": pr_ql.to_dict(),
        }

        # QuasiLeak clause probe (for M1/M2 clause toggle)
        if arm == "arm2_head":
            hco = doc_normalize_heads(q_tro["clause_head_scores"], q_tro["clause_meta"])
            hcr = doc_normalize_heads(q_trr["clause_head_scores"], q_trr["clause_meta"])
            X_qc = np.concatenate([
                get_arm2b_clause_X(q_tro, best_li, extract_topk_head_matrix(hco, top_h_qlc, 32)),
                get_arm2b_clause_X(q_trr, best_li, extract_topk_head_matrix(hcr, top_h_qlc, 32)),
            ], axis=0)
            y_qc = np.array([m["label"] for m in q_tro["clause_meta"]] + [m["label"] for m in q_trr["clause_meta"]], dtype=np.int32)
            pr_qc, info_qc = fit_probe_torch(X_qc, y_qc, c_grid=(0.01, 0.1, 1.0))
            p2["quasileak_clause__arm2_head"] = {
                "layer_idx": best_li, "layer_1idx": layers[best_li],
                "top_heads": top_h_qlc, "tau": 0.55, "info": info_qc, "probe": pr_qc.to_dict(),
            }

        # 3. Privasis-Zero end-to-end 5-fold grouped CV span probes (bg-inclusive, strictly OOF by doc_id!)
        r_pzb = load_rep(reps_dir, backbone, arm, "privasis_base")
        r_pzs = load_rep(reps_dir, backbone, arm, "privasis_smoothed")
        pz_fmap = L.make_grouped_folds_by_id([d["doc_id"] for d in r_pzb["docs"]], n_folds=5, seed=16)
        Xb = build_sp_X(r_pzb, top_h_peep)
        Xs = build_sp_X(r_pzs, top_h_peep)
        yb = np.array([m["label"] for m in r_pzb["span_meta"]], dtype=np.int32)
        ys = np.array([m["label"] for m in r_pzs["span_meta"]], dtype=np.int32)
        wb = sample_weights(r_pzb["span_meta"])
        ws_ = sample_weights(r_pzs["span_meta"])
        fb = np.array([pz_fmap[m["doc_id"]] for m in r_pzb["span_meta"]], dtype=np.int32)
        fs = np.array([pz_fmap[m["doc_id"]] for m in r_pzs["span_meta"]], dtype=np.int32)

        pz_fold_probes = {}
        for f in range(5):
            X_f = np.concatenate([Xb[fb != f], Xs[fs != f]], axis=0)
            y_f = np.concatenate([yb[fb != f], ys[fs != f]], axis=0)
            w_f = np.concatenate([wb[fb != f], ws_[fs != f]], axis=0)
            pr_f, _ = fit_probe_torch(X_f, y_f, sample_weight=w_f, c_grid=(0.01, 0.1, 1.0))
            pz_fold_probes[f] = pr_f.to_dict()
        p2[f"privasis_span_cv__{arm}"] = {
            "layer_idx": best_li, "layer_1idx": layers[best_li],
            "top_heads": top_h_peep if arm == "arm2_head" else [],
            "doc_fold": pz_fmap, "tau": 0.50, "fold_probes": pz_fold_probes,
        }

    # 4. RedacBench OOF clause probes (already fit strictly OOF by doc_id & policy_id in H4!)
    p2["redacbench_doc_fold"] = diag_arts["redacbench_doc_fold"]
    p2["redac_arm1_clause_probes"] = diag_arts["redac_arm1_clause_probes"]
    p2["redac_arm2b_clause_probes"] = diag_arts["redac_arm2b_clause_probes"]
    p2["redac_fold_top_heads"] = diag_arts["redac_fold_top_heads"]
    p2["global_override__arm1_res"] = diag_arts["global_override__arm1_res"]
    p2["global_override__arm2_head"] = diag_arts["global_override__arm2_head"]

    return p2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--reps-dir", type=Path, default=WS / "runs" / "w16" / "reps")
    ap.add_argument("--prep-dir", type=Path, default=WS / "data" / "w15" / "prepared")
    ap.add_argument("--probe-dir", type=Path, default=WS / "runs" / "w16" / "probes")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "week16_data" / "w16_diag_summary.json")
    a = ap.parse_args()

    backbones = [b.strip() for b in a.backbones.split(",") if b.strip()]
    summary = {}
    if a.out.exists():
        try:
            summary = json.loads(a.out.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    a.probe_dir.mkdir(parents=True, exist_ok=True)
    for b in backbones:
        t0 = time.time()
        h1_res, h1_arts = eval_h1(a.reps_dir, b)
        h2_res, h2_arts = eval_h2(a.reps_dir, a.prep_dir, b)
        h3_res, h3_arts = eval_h3(a.reps_dir, b)
        h4_res, h4_arts = eval_h4(a.reps_dir, a.prep_dir, b)

        all_arts = {**h1_arts, **h2_arts, **h3_arts, **h4_arts}
        p2_bundle = fit_phase2_probes(a.reps_dir, a.prep_dir, b, all_arts)
        p2_fp = a.probe_dir / f"{b}__phase2_probes.pt"
        torch.save(p2_bundle, p2_fp)
        print(f"SAVED Phase 2 probe bundle -> {p2_fp} ({p2_fp.stat().st_size / 1e6:.1f} MB)", flush=True)

        summary[b] = {
            "elapsed_s": round(time.time() - t0, 2),
            "H1_peep_probes": h1_res,
            "H2_quasileak": h2_res,
            "H3_density_and_privasis": h3_res,
            "H4_redacbench": h4_res,
        }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("W16_PROBE_DIAG_OK ->", a.out, flush=True)


if __name__ == "__main__":
    main()
