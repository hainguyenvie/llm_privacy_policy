"""Week 18 Step E1b — Native Geometry Measurements (Probes, Displacements, SVD, CKA & Transformation Fits).

Produces:
  reports/week18_data/native_probes.csv
  reports/week18_data/native_geometry.csv
  reports/week18_data/native_transform_fits.csv
  reports/week18_data/e1_details.json  (PCA coords with fixed train basis, full SVD spectra, perm nulls, best layer selection)
"""
from __future__ import annotations

import argparse
import collections
import csv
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
import yaml
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C  # noqa: E402


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    seen = set(fieldnames)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------------------------
# 1. Native Probing Utilities (LogReg, Cosine Prototype, Small MLP on identical features)
# ----------------------------------------------------------------------------------------------------------------
def fit_predict_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray,
    c_grid: list[float],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Exact strictly-convex L2-regularized balanced logistic regression.
    Uses PyTorch L-BFGS (strong_wolfe) on GPU when device starts with 'cuda', matching sklearn's
    exact objective: sum(w_i * BCE(z_i, y_i)) + (1/(2*C)) * ||w||_2^2.
    """
    if device.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        xtr = torch.from_numpy(X_tr.astype(np.float32)).to(dev)
        xva = torch.from_numpy(X_va.astype(np.float32)).to(dev)
        xte = torch.from_numpy(X_te.astype(np.float32)).to(dev)
        mu = xtr.mean(dim=0, keepdim=True)
        sd = xtr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        xtr = (xtr - mu) / sd
        xva = (xva - mu) / sd
        xte = (xte - mu) / sd

        ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
        n_tot = float(len(y_tr))
        n_pos = max(1.0, float(np.sum(y_tr == 1)))
        n_neg = max(1.0, float(np.sum(y_tr == 0)))
        w_pos = n_tot / (2.0 * n_pos)
        w_neg = n_tot / (2.0 * n_neg)
        sw = torch.where(ytr_t > 0.5, w_pos, w_neg)
        D = xtr.shape[1]

        best_f1 = -1.0
        best_c = c_grid[0]
        best_thr = 0.5
        best_pva = None
        best_pte = None

        for c in c_grid:
            w = torch.zeros(D, dtype=torch.float32, device=dev, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=True)
            l2_coef = 0.5 / (float(c) * n_tot)
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                logits = xtr @ w + b
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr_t, weight=sw, reduction="mean")
                loss = bce + l2_coef * (w @ w)
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                p_va = torch.sigmoid(xva @ w + b).cpu().numpy()
                thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
                if f1 > best_f1 + 1e-12:
                    best_f1 = f1
                    best_c = c
                    best_thr = thr
                    best_pva = p_va
                    best_pte = torch.sigmoid(xte @ w + b).cpu().numpy()

        return best_pva, best_pte, best_thr, {"C": best_c, "val_macro_f1": best_f1, "solver": "torch_lbfgs_gpu"}

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)
    Xte_s = scaler.transform(X_te)

    best_f1 = -1.0
    best_c = c_grid[0]
    best_thr = 0.5
    best_clf = None
    for c in c_grid:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=500, tol=1e-4, random_state=18)
        clf.fit(Xtr_s, y_tr)
        p_va = clf.predict_proba(Xva_s)[:, 1]
        thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_c = c
            best_thr = thr
            best_clf = clf

    p_va = best_clf.predict_proba(Xva_s)[:, 1]
    p_te = best_clf.predict_proba(Xte_s)[:, 1]
    return p_va, p_te, best_thr, {"C": best_c, "val_macro_f1": best_f1, "solver": "lbfgs"}


def fit_predict_cosine_proto(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)
    Xte_s = scaler.transform(X_te)

    mu_pos = Xtr_s[y_tr == 1].mean(axis=0)
    mu_neg = Xtr_s[y_tr == 0].mean(axis=0)
    mu_pos = mu_pos / (np.linalg.norm(mu_pos) + 1e-8)
    mu_neg = mu_neg / (np.linalg.norm(mu_neg) + 1e-8)

    def score_cos(X):
        nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        Xn = X / nrm
        return Xn @ mu_pos - Xn @ mu_neg

    s_tr = score_cos(Xtr_s)[:, None]
    s_va = score_cos(Xva_s)[:, None]
    s_te = score_cos(Xte_s)[:, None]

    # Calibrate 1-D cosine difference to probability via logistic Platt scaling on train
    platt = LogisticRegression(C=10.0, class_weight="balanced", solver="lbfgs", max_iter=500, random_state=18)
    platt.fit(s_tr, y_tr)
    p_va = platt.predict_proba(s_va)[:, 1]
    thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
    p_te = platt.predict_proba(s_te)[:, 1]
    return p_va, p_te, thr, {"val_macro_f1": f1, "calibration": "platt_1d"}


def fit_predict_small_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray,
    hidden: int = 64,
    pca_dim: int = 64,
    seed: int = 18,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)
    Xte_s = scaler.transform(X_te)

    k = min(pca_dim, Xtr_s.shape[0] - 1, Xtr_s.shape[1])
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    Ztr = pca.fit_transform(Xtr_s).astype(np.float32)
    Zva = pca.transform(Xva_s).astype(np.float32)
    Zte = pca.transform(Xte_s).astype(np.float32)

    torch.manual_seed(seed)
    dev = torch.device(device)
    net = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, 1)).to(dev)

    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    pos_w = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Ztr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    Xva_t = torch.from_numpy(Zva).to(dev)
    Xte_t = torch.from_numpy(Zte).to(dev)

    best_f1 = -1.0
    best_state = None
    best_thr = 0.5
    bad = 0
    bs = 128
    rng = np.random.default_rng(seed)

    for ep in range(40):
        net.train()
        perm = rng.permutation(len(Ztr))
        for i in range(0, len(Ztr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            logits = net(Xtr_t[idx]).squeeze(-1)
            loss = loss_fn(logits, ytr_t[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(Xva_t).squeeze(-1)).cpu().numpy()
        thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1 = f1
            best_thr = thr
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(net(Xva_t).squeeze(-1)).cpu().numpy()
        p_te = torch.sigmoid(net(Xte_t).squeeze(-1)).cpu().numpy()
    return p_va, p_te, best_thr, {"pca_dim": k, "hidden": hidden, "val_macro_f1": best_f1}


def select_top_k_heads_train(head_scores_tr: np.ndarray, y_tr: np.ndarray, k: int = 32) -> list[tuple[int, int]]:
    """Select top-K (layer, head) pairs by univariate ROC-AUC strictly on training split."""
    # head_scores_tr: [N, L, H, 3] -> use channel 0 (max_pol_sum) + mean across 3 for ranking
    from sklearn.metrics import roc_auc_score
    N, L, H, _ = head_scores_tr.shape
    scored = []
    if len(np.unique(y_tr)) < 2:
        return [(0, h) for h in range(min(k, H))]
    for li in range(L):
        for hi in range(H):
            sc = head_scores_tr[:, li, hi, 0]
            if np.std(sc) < 1e-8:
                auc = 0.5
            else:
                auc = float(roc_auc_score(y_tr, sc))
                auc = max(auc, 1.0 - auc)
            scored.append((auc, li, hi))
    scored.sort(reverse=True)
    return [(li, hi) for _, li, hi in scored[:k]]


def extract_top_k_head_matrix(head_scores: np.ndarray, top_heads: list[tuple[int, int]]) -> np.ndarray:
    cols = [head_scores[:, li, hi, :] for (li, hi) in top_heads]
    return np.concatenate(cols, axis=1).astype(np.float32)  # [N, 3*K]


# ----------------------------------------------------------------------------------------------------------------
# 2. Pair Extraction & Geometry Math (Displacements, SVD, Effective Rank, Gram Distortion, Linear CKA)
# ----------------------------------------------------------------------------------------------------------------
def build_paired_index_map(meta: list[dict], unit_type: str, arm_a: str, arm_b: str, split_filter=None):
    """Return matched index pairs (idx_a, idx_b, meta_a, meta_b) for identical unit_ids across two arms."""
    by_uid_arm: dict[tuple[str, str], int] = {}
    for i, m in enumerate(meta):
        if m["unit_type"] != unit_type or not m["valid_all_layouts"]:
            continue
        if split_filter is not None and not split_filter(m):
            continue
        by_uid_arm[(m["unit_id"], m["policy_arm"])] = i

    uids = sorted({uid for (uid, arm) in by_uid_arm.keys() if arm == arm_a and (uid, arm_b) in by_uid_arm})
    idx_a = [by_uid_arm[(u, arm_a)] for u in uids]
    idx_b = [by_uid_arm[(u, arm_b)] for u in uids]
    ma = [meta[i] for i in idx_a]
    mb = [meta[i] for i in idx_b]
    return np.array(idx_a, dtype=np.int64), np.array(idx_b, dtype=np.int64), ma, mb


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float | None:
    """Linear CKA between [N, D] matrices X and Y; returns None if zero variance or N < 3."""
    if X.shape[0] < 3:
        return None
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    # Use dual/primal whichever is smaller: D x D or N x N
    nx = np.linalg.norm(Xc.T @ Xc, ord="fro")
    ny = np.linalg.norm(Yc.T @ Yc, ord="fro")
    if nx < 1e-12 or ny < 1e-12:
        return None
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    return float(num / (nx * ny))


def within_doc_structure_metrics(
    Ha: np.ndarray, Hb: np.ndarray, doc_ids: list[str]
) -> dict[str, float | None]:
    """Within-document pairwise Euclidean distance distortion and normalized centered Gram difference."""
    by_doc = collections.defaultdict(list)
    for i, d in enumerate(doc_ids):
        by_doc[d].append(i)
    dist_distortions = []
    gram_diffs = []
    n_docs_ge2 = 0
    for did, idxs in by_doc.items():
        if len(idxs) < 2:
            continue
        n_docs_ge2 += 1
        Xa = Ha[idxs].astype(np.float64)
        Xb = Hb[idxs].astype(np.float64)
        # Pairwise Euclidean distances
        da = np.sqrt(np.maximum(0.0, np.sum((Xa[:, None, :] - Xa[None, :, :]) ** 2, axis=-1)))
        db = np.sqrt(np.maximum(0.0, np.sum((Xb[:, None, :] - Xb[None, :, :]) ** 2, axis=-1)))
        iu = np.triu_indices(len(idxs), k=1)
        mean_da = float(np.mean(da[iu]))
        if mean_da > 1e-8:
            dist_distortions.append(float(np.mean(np.abs(db[iu] - da[iu])) / mean_da))
        # Centered Gram matrix difference
        Xac = Xa - Xa.mean(axis=0, keepdims=True)
        Xbc = Xb - Xb.mean(axis=0, keepdims=True)
        Ga = Xac @ Xac.T
        Gb = Xbc @ Xbc.T
        n_ga = float(np.linalg.norm(Ga, ord="fro"))
        if n_ga > 1e-8:
            gram_diffs.append(float(np.linalg.norm(Gb - Ga, ord="fro") / n_ga))
    return {
        "n_docs_ge2_units": n_docs_ge2,
        "within_doc_dist_distortion_mean": float(np.mean(dist_distortions)) if dist_distortions else None,
        "within_doc_gram_diff_mean": float(np.mean(gram_diffs)) if gram_diffs else None,
    }


def svd_subspace_metrics(
    D_tr: np.ndarray,
    D_te: np.ndarray | None,
    ranks: list[int],
    centered: bool = False,
) -> dict[str, Any]:
    """Compute SVD spectrum, captured energy at ranks, effective rank, and held-out projection energy."""
    Xtr = D_tr.astype(np.float64)
    Xte = D_te.astype(np.float64) if (D_te is not None and len(D_te) > 0) else None
    if centered:
        mu = Xtr.mean(axis=0, keepdims=True)
        Xtr = Xtr - mu
        if Xte is not None:
            Xte = Xte - mu

    tot_tr = float(np.sum(Xtr ** 2))
    if Xtr.shape[0] < 2 or tot_tr < 1e-12:
        return {"effective_rank": None, "train_energy": {r: None for r in ranks}, "heldout_energy": {r: None for r in ranks}, "singular_values_top32": []}

    _, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    s2 = s ** 2
    q = s2 / max(1e-15, float(np.sum(s2)))
    q_nz = q[q > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(q_nz * np.log(q_nz)))))

    tr_en = {}
    te_en = {}
    tot_te = float(np.sum(Xte ** 2)) if Xte is not None else 0.0
    for r in ranks:
        rr = min(r, len(s))
        tr_en[r] = float(np.sum(s2[:rr]) / max(1e-15, float(np.sum(s2))))
        if Xte is not None and tot_te > 1e-12:
            Vr = Vt[:rr, :].T  # [D, rr]
            proj = Xte @ Vr
            te_en[r] = float(np.sum(proj ** 2) / tot_te)
        else:
            te_en[r] = None
    return {
        "effective_rank": eff_rank,
        "train_energy": tr_en,
        "heldout_energy": te_en,
        "singular_values_top32": [float(x) for x in s[:32]],
    }


def compute_displacement_stats(
    Ha: np.ndarray, Hb: np.ndarray,
    D_train_ref: np.ndarray | None,
    ranks: list[int],
    max_cos_n: int = 1000,
    seed: int = 18,
    perm_repeats: int = 50,
    doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compute displacement norms, direction consistency, train-direction alignment, SVD, CKA & perm null.
    Displacement is defined as D = Hb - Ha.
    """
    Ha_f = Ha.astype(np.float64)
    Hb_f = Hb.astype(np.float64)
    D = Hb_f - Ha_f
    n = int(D.shape[0])
    if n == 0:
        return {"n": 0}

    norms = np.linalg.norm(D, axis=1)
    base_norms = 0.5 * (np.linalg.norm(Ha_f, axis=1) + np.linalg.norm(Hb_f, axis=1)) + 1e-8
    rel_norms = norms / base_norms
    nz_mask = norms > 1e-6
    zero_pct = float(100.0 * np.mean(~nz_mask))

    # Pairwise cosine on nonzero displacements (deterministically capped)
    D_nz = D[nz_mask]
    if len(D_nz) >= 2:
        if len(D_nz) > max_cos_n:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(D_nz), size=max_cos_n, replace=False)
            Ds = D_nz[sel]
        else:
            Ds = D_nz
        Dn = Ds / (np.linalg.norm(Ds, axis=1, keepdims=True) + 1e-12)
        Cmat = Dn @ Dn.T
        iu = np.triu_indices(len(Dn), k=1)
        cos_vals = Cmat[iu]
        mean_pcos = float(np.mean(cos_vals))
        med_pcos = float(np.median(cos_vals))
    else:
        mean_pcos, med_pcos = None, None

    # Train-derived mean direction alignment & SVD
    heldout_cos_mean = None
    heldout_cos_med = None
    heldout_pos_frac = None
    perm_null_cos_mean = None
    perm_null_cos_sd = None
    perm_null_r1_mean = None
    perm_null_r1_sd = None

    if D_train_ref is not None and len(D_train_ref) >= 2:
        Dtr_f = D_train_ref.astype(np.float64)
        mu_tr = Dtr_f.mean(axis=0)
        mu_norm = float(np.linalg.norm(mu_tr))
        if mu_norm > 1e-8 and len(D_nz) > 0:
            u_tr = mu_tr / mu_norm
            projs = D_nz @ u_tr
            cos_to_tr = projs / (np.linalg.norm(D_nz, axis=1) + 1e-12)
            heldout_cos_mean = float(np.mean(cos_to_tr))
            heldout_cos_med = float(np.median(cos_to_tr))
            heldout_pos_frac = float(np.mean(projs > 0))
            # Label-permutation null on train (random sign flips on train displacements)
            rng_p = np.random.default_rng(seed + 777)
            null_cos = []
            null_r1 = []
            D_nz_unit = D_nz / (np.linalg.norm(D_nz, axis=1, keepdims=True) + 1e-12)
            tot_te = float(np.sum(D ** 2))
            for _ in range(perm_repeats):
                signs = rng_p.choice([-1.0, 1.0], size=(len(Dtr_f), 1))
                mu_null = (Dtr_f * signs).mean(axis=0)
                mn = float(np.linalg.norm(mu_null))
                if mn > 1e-12:
                    u_null = mu_null / mn
                    null_cos.append(float(np.mean(D_nz_unit @ u_null)))
                    if tot_te > 1e-12:
                        null_r1.append(float(np.sum((D @ u_null) ** 2) / tot_te))
            if null_cos:
                perm_null_cos_mean = float(np.mean(null_cos))
                perm_null_cos_sd = float(np.std(null_cos))
            if null_r1:
                perm_null_r1_mean = float(np.mean(null_r1))
                perm_null_r1_sd = float(np.std(null_r1))
        svd_unc = svd_subspace_metrics(Dtr_f, D, ranks, centered=False)
        svd_cen = svd_subspace_metrics(Dtr_f, D, ranks, centered=True)
    else:
        svd_unc = svd_subspace_metrics(D, None, ranks, centered=False)
        svd_cen = svd_subspace_metrics(D, None, ranks, centered=True)

    cka_val = linear_cka(Ha_f, Hb_f)
    wd_struct = within_doc_structure_metrics(Ha_f, Hb_f, doc_ids) if doc_ids is not None else {}

    return {
        "n": n,
        "mean_disp_norm": float(np.mean(norms)),
        "median_disp_norm": float(np.median(norms)),
        "std_disp_norm": float(np.std(norms)),
        "mean_rel_norm_change": float(np.mean(rel_norms)),
        "zero_disp_pct": zero_pct,
        "mean_pairwise_cos": mean_pcos,
        "median_pairwise_cos": med_pcos,
        "heldout_cos_to_train_dir_mean": heldout_cos_mean,
        "heldout_cos_to_train_dir_median": heldout_cos_med,
        "heldout_pos_proj_frac": heldout_pos_frac,
        "perm_null_cos_mean": perm_null_cos_mean,
        "perm_null_cos_sd": perm_null_cos_sd,
        "perm_null_r1_mean": perm_null_r1_mean,
        "perm_null_r1_sd": perm_null_r1_sd,
        "svd_uncentered": svd_unc,
        "svd_centered": svd_cen,
        "linear_cka": cka_val,
        **wd_struct,
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. Native Transformation Fits (Table 4: Identity, Translation, Orthogonal Procrustes, Ridge Affine, Residual MLP)
# ----------------------------------------------------------------------------------------------------------------
def fit_eval_native_transforms(
    H_src_tr: np.ndarray, H_tgt_tr: np.ndarray,
    H_src_va: np.ndarray, H_tgt_va: np.ndarray,
    H_src_te: np.ndarray, H_tgt_te: np.ndarray,
    doc_ids_te: list[str],
    pca_dim: int,
    ridge_grid: list[float],
    seed: int = 18,
    device: str = "cpu",
) -> list[dict]:
    if len(H_src_tr) < 10 or len(H_src_te) < 5:
        return []
    k = min(pca_dim, H_src_tr.shape[0] - 1, H_src_tr.shape[1])
    # Fit shared PCA on train source+target strictly on train split
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    pca.fit(np.concatenate([H_src_tr, H_tgt_tr], axis=0).astype(np.float64))
    Xs_tr = pca.transform(H_src_tr.astype(np.float64))
    Xt_tr = pca.transform(H_tgt_tr.astype(np.float64))
    Xs_va = pca.transform(H_src_va.astype(np.float64))
    Xt_va = pca.transform(H_tgt_va.astype(np.float64))
    Xs_te = pca.transform(H_src_te.astype(np.float64))
    Xt_te = pca.transform(H_tgt_te.astype(np.float64))

    # Train-fixed scaling denominator for normalized RMSE
    mu_t_tr = Xt_tr.mean(axis=0, keepdims=True)
    scale_denom = float(np.sqrt(np.mean(np.sum((Xt_tr - mu_t_tr) ** 2, axis=1)))) + 1e-12

    def eval_pred(pred_tr: np.ndarray, pred_te: np.ndarray, tname: str, extra: dict) -> dict:
        tr_rmse = float(np.sqrt(np.mean(np.sum((pred_tr - Xt_tr) ** 2, axis=1))))
        te_rmse = float(np.sqrt(np.mean(np.sum((pred_te - Xt_te) ** 2, axis=1))))
        wd = within_doc_structure_metrics(Xs_te, pred_te, doc_ids_te)
        return {
            "transformation": tname,
            "pca_dim": k,
            "fit_n": int(len(Xs_tr)),
            "heldout_n": int(len(Xs_te)),
            "train_norm_rmse": tr_rmse / scale_denom,
            "heldout_norm_rmse": te_rmse / scale_denom,
            "heldout_raw_rmse": te_rmse,
            "distance_distortion": wd["within_doc_dist_distortion_mean"],
            "status": "COMPLETE",
            **extra,
        }

    out = []
    # 1. Identity
    out.append(eval_pred(Xs_tr, Xs_te, "identity", {"notes": "T(h)=h"}))

    # 2. Translation: h' = h + b
    b_tr = (Xt_tr - Xs_tr).mean(axis=0, keepdims=True)
    out.append(eval_pred(Xs_tr + b_tr, Xs_te + b_tr, "translation", {"notes": "h+b"}))

    # 3. Orthogonal Procrustes: h' = h @ R  (R^T R = I)
    R, _ = orthogonal_procrustes(Xs_tr, Xt_tr)
    orth_err = float(np.linalg.norm(R.T @ R - np.eye(k), ord="fro"))
    out.append(eval_pred(Xs_tr @ R, Xs_te @ R, "orthogonal_procrustes", {"notes": f"orth_err={orth_err:.2e}"}))

    # 4. Regularized Affine: h' = h @ A + b (ridge selected on val)
    X_aug_tr = np.concatenate([Xs_tr, np.ones((len(Xs_tr), 1))], axis=1)
    X_aug_va = np.concatenate([Xs_va, np.ones((len(Xs_va), 1))], axis=1)
    X_aug_te = np.concatenate([Xs_te, np.ones((len(Xs_te), 1))], axis=1)
    reg_eye = np.eye(k + 1)
    reg_eye[-1, -1] = 0.0  # do not regularize intercept

    best_lam = ridge_grid[0]
    best_va_err = float("inf")
    best_W = None
    for lam in ridge_grid:
        W = np.linalg.solve(X_aug_tr.T @ X_aug_tr + lam * reg_eye, X_aug_tr.T @ Xt_tr)
        va_err = float(np.sqrt(np.mean(np.sum((X_aug_va @ W - Xt_va) ** 2, axis=1))))
        if va_err < best_va_err:
            best_va_err = va_err
            best_lam = lam
            best_W = W
    out.append(eval_pred(X_aug_tr @ best_W, X_aug_te @ best_W, "affine_ridge", {"notes": f"lambda={best_lam}"}))

    # 5. Nonlinear residual MLP: h' = h + MLP(h) (N-H5 check)
    torch.manual_seed(seed)
    dev = torch.device(device)
    mlp = nn.Sequential(nn.Linear(k, 64), nn.GELU(), nn.Linear(64, k)).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    xs_tr_t = torch.from_numpy(Xs_tr.astype(np.float32)).to(dev)
    xt_tr_t = torch.from_numpy(Xt_tr.astype(np.float32)).to(dev)
    xs_va_t = torch.from_numpy(Xs_va.astype(np.float32)).to(dev)
    xt_va_t = torch.from_numpy(Xt_va.astype(np.float32)).to(dev)
    xs_te_t = torch.from_numpy(Xs_te.astype(np.float32)).to(dev)

    best_va_loss = float("inf")
    best_st = None
    bad = 0
    rng = np.random.default_rng(seed)
    for _ in range(60):
        mlp.train()
        perm = rng.permutation(len(Xs_tr))
        for i in range(0, len(Xs_tr), 128):
            idx = perm[i : i + 128]
            opt.zero_grad()
            pred = xs_tr_t[idx] + mlp(xs_tr_t[idx])
            loss = torch.mean((pred - xt_tr_t[idx]) ** 2)
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            vl = float(torch.mean((xs_va_t + mlp(xs_va_t) - xt_va_t) ** 2).item())
        if vl < best_va_loss - 1e-6:
            best_va_loss = vl
            best_st = {kk: vv.detach().cpu().clone() for kk, vv in mlp.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 6:
                break
    if best_st is not None:
        mlp.load_state_dict(best_st)
    mlp.eval()
    with torch.no_grad():
        p_tr = (xs_tr_t + mlp(xs_tr_t)).cpu().numpy().astype(np.float64)
        p_te = (xs_te_t + mlp(xs_te_t)).cpu().numpy().astype(np.float64)
    out.append(eval_pred(p_tr, p_te, "nonlinear_residual_mlp", {"notes": "h+MLP64(h)"}))
    return out


# ----------------------------------------------------------------------------------------------------------------
# 4. Main E1b Driver
# ----------------------------------------------------------------------------------------------------------------
def run_e1_for_backbone(bkey: str, manifest: dict, ws: Path, device: str):
    e1_cfg = manifest["e1_native_geometry"]
    ranks = list(e1_cfg["svd_ranks"])
    c_grid = list(e1_cfg["probe_logreg_c_grid"])
    ridge_grid = list(e1_cfg["transform_ridge_grid"])
    pca_dim = int(e1_cfg["transform_pca_dim"])
    perm_rep = int(e1_cfg["perm_null_repeats"])
    max_cos = int(e1_cfg["max_pairwise_cos_samples"])

    probe_rows: list[dict] = []
    geom_rows: list[dict] = []
    trans_rows: list[dict] = []
    details: dict[str, Any] = {"pca_viz": {}, "svd_spectra": {}, "cross_attr_direction": {}, "selected_common_layers": {}}

    feat_dir = ws / "runs/w18/features"

    # =========================================================================
    # A. QUASILEAK (Primary: group; Secondary granularity: span)
    # =========================================================================
    ql_p = feat_dir / f"{bkey}__quasileak.pt"
    if ql_p.exists():
        print(f"[E1b/{bkey}] Processing QuasiLeak...", flush=True)
        ql = torch.load(ql_p, map_location="cpu", weights_only=False)
        meta = ql["meta"]
        ext_layers = ql["extracted_layers"]  # [0, l25, l50, l65, l75, l85, l100]
        probe_layers = ql["probe_layers_1idx"]
        rel_labels = ["emb_0%"] + ["25%", "50%", "65%", "75%", "85%", "100%"]

        for utype in ("group", "span"):
            # Build paired index maps for train, val, test
            tr_o, tr_r, tr_mo, tr_mr = build_paired_index_map(meta, utype, "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, va_mr = build_paired_index_map(meta, utype, "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = build_paired_index_map(meta, utype, "orig", "reas", lambda m: m["split"] == "test")

            tr_idx = np.concatenate([tr_o, tr_r])
            va_idx = np.concatenate([va_o, va_r])
            te_idx = np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_idx], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_idx], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_idx], dtype=int)
            n_te_o = len(te_o)

            # A1. Native layer-wise probing (Table 2)
            for layout in ("N0", "N1", "N2", "N3_ctx"):
                layer_list = ext_layers if layout != "N3_ctx" else probe_layers
                for k_i, li in enumerate(layer_list):
                    rel_d = rel_labels[k_i] if layout != "N3_ctx" else rel_labels[k_i + 1]
                    if layout == "N3_ctx":
                        # Concatenate N2 doc residual + N3 attention-routed policy context (matching W16 Arm 2b)
                        X_all = np.concatenate([
                            ql["N2"][:, k_i + 1, :].float().numpy(),
                            ql["N3_pol_ctx"][:, k_i, :].float().numpy(),
                        ], axis=1)
                    else:
                        X_all = ql[layout][:, k_i, :].float().numpy()

                    # Which probes to run? logreg on ALL; cosine_proto & mlp_small on primary group + non-emb layers of N0/N1/N3_ctx
                    probes_to_run = ["logreg"]
                    if utype == "group" and li > 0 and layout in ("N0", "N1", "N3_ctx"):
                        probes_to_run.extend(["cosine_proto", "mlp_small"])

                    for ptype in probes_to_run:
                        if ptype == "logreg":
                            p_va, p_te, thr, pinfo = fit_predict_logreg(X_all[tr_idx], y_tr, X_all[va_idx], y_va, X_all[te_idx], c_grid, device=device)
                        elif ptype == "cosine_proto":
                            p_va, p_te, thr, pinfo = fit_predict_cosine_proto(X_all[tr_idx], y_tr, X_all[va_idx], y_va, X_all[te_idx])
                        else:
                            p_va, p_te, thr, pinfo = fit_predict_small_mlp(X_all[tr_idx], y_tr, X_all[va_idx], y_va, X_all[te_idx], hidden=int(e1_cfg["probe_mlp_hidden"]), device=device)

                        p1 = C.compute_p1_metrics(y_te, p_te, thr)
                        pm = C.compute_quasileak_paired_metrics(te_mo, p_te[:n_te_o], te_mr, p_te[n_te_o:], thr)
                        probe_rows.append({
                            "backbone": bkey, "dataset": "quasileak", "unit_type": utype,
                            "layout": layout, "layer": li, "rel_depth": rel_d, "probe": ptype,
                            "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
                            "balanced_acc": p1["balanced_acc"], "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
                            "paired_flip": pm["paired_flip_acc"], "k2h_acc": pm["k2h_paired_acc"], "h2k_acc": pm["h2k_paired_acc"],
                            "nh_delta_pp": pm["nh_delta_pp"], "np_delta_pp": pm["np_delta_pp"], "joint_flip_sel": pm["joint_flip_selectivity"],
                            "paraphrase_flip": None, "paraphrase_both_correct": None,
                            "unaffected_stability": pm["unaffected_stability"], "unaffected_both_correct": pm["unaffected_both_correct"],
                            "n": p1["n"], "n_pos": p1["n_pos"], "n_neg": p1["n_neg"],
                            "val_macro_f1": pinfo.get("val_macro_f1"), "threshold": thr,
                        })

            # N3 Top-32 scalar heads (train-only head selection!)
            if ql.get("N3_head_scores") is not None:
                hs_all = ql["N3_head_scores"].float().numpy()
                top_h = select_top_k_heads_train(hs_all[tr_idx], y_tr, k=int(manifest["extraction"]["n3_top_k_heads"]))
                X_h = extract_top_k_head_matrix(hs_all, top_h)
                p_va, p_te, thr, pinfo = fit_predict_logreg(X_h[tr_idx], y_tr, X_h[va_idx], y_va, X_h[te_idx], c_grid, device=device)
                p1 = C.compute_p1_metrics(y_te, p_te, thr)
                pm = C.compute_quasileak_paired_metrics(te_mo, p_te[:n_te_o], te_mr, p_te[n_te_o:], thr)
                probe_rows.append({
                    "backbone": bkey, "dataset": "quasileak", "unit_type": utype,
                    "layout": "N3_top32_heads", "layer": -1, "rel_depth": "all_layers_top32", "probe": "logreg",
                    "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
                    "balanced_acc": p1["balanced_acc"], "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
                    "paired_flip": pm["paired_flip_acc"], "k2h_acc": pm["k2h_paired_acc"], "h2k_acc": pm["h2k_paired_acc"],
                    "nh_delta_pp": pm["nh_delta_pp"], "np_delta_pp": pm["np_delta_pp"], "joint_flip_sel": pm["joint_flip_selectivity"],
                    "paraphrase_flip": None, "paraphrase_both_correct": None,
                    "unaffected_stability": pm["unaffected_stability"], "unaffected_both_correct": pm["unaffected_both_correct"],
                    "n": p1["n"], "n_pos": p1["n_pos"], "n_neg": p1["n_neg"],
                    "val_macro_f1": pinfo.get("val_macro_f1"), "threshold": thr,
                })

            # A2. Native Geometry & Transformation Fits on primary unit_type="group"
            if utype != "group":
                continue

            # Identify changed (oriented PERMIT->PROTECT), K2H, H2K, unchanged, and n_changed_in_doc strata
            def split_pair_masks(mo, mr):
                yo = np.array([m["label"] for m in mo], dtype=int)
                yr = np.array([m["label"] for m in mr], dtype=int)
                k2h = (yo == 0) & (yr == 1)
                h2k = (yo == 1) & (yr == 0)
                chg = k2h | h2k
                unch = (yo == yr)
                unch_h = (yo == 1) & (yr == 1)
                unch_k = (yo == 0) & (yr == 0)
                # Count changed units per doc
                doc_chg_cnt = collections.Counter()
                for i, m in enumerate(mo):
                    if chg[i]:
                        doc_chg_cnt[m["doc_id"]] += 1
                chg_1 = np.array([chg[i] and doc_chg_cnt[m["doc_id"]] == 1 for i, m in enumerate(mo)], dtype=bool)
                chg_2p = np.array([chg[i] and doc_chg_cnt[m["doc_id"]] >= 2 for i, m in enumerate(mo)], dtype=bool)
                return {
                    "changed_oriented": chg, "changed_K2H": k2h, "changed_H2K": h2k,
                    "changed_doc_1rule": chg_1, "changed_doc_2plus_rules": chg_2p,
                    "unchanged_all": unch, "unchanged_PROTECT": unch_h, "unchanged_PERMIT": unch_k,
                }

            tr_masks = split_pair_masks(tr_mo, tr_mr)
            va_masks = split_pair_masks(va_mo, va_mr)
            te_masks = split_pair_masks(te_mo, te_mr)

            # Helper to orient changed pairs so Ha = PERMIT, Hb = PROTECT (D = h_PROTECT - h_PERMIT)
            def get_pair_vecs(X_arr, idx_o, idx_r, mo, mr, ptype_key):
                masks = split_pair_masks(mo, mr)
                m = masks[ptype_key]
                io, ir = idx_o[m], idx_r[m]
                dids = [mo[i]["doc_id"] for i in np.where(m)[0]]
                attrs = [mo[i]["attr"] for i in np.where(m)[0]]
                if ptype_key.startswith("changed"):
                    yo = np.array([mo[i]["label"] for i in np.where(m)[0]], dtype=int)
                    # If yo==0 -> orig is PERMIT (a), reas is PROTECT (b); if yo==1 -> reas is PERMIT (a), orig is PROTECT (b)
                    idx_perm = np.where(yo == 0, io, ir)
                    idx_prot = np.where(yo == 0, ir, io)
                    return X_arr[idx_perm], X_arr[idx_prot], dids, attrs
                else:
                    return X_arr[io], X_arr[ir], dids, attrs

            for layout in ("N1", "N2", "N3_pol_ctx"):
                layer_list = ext_layers if layout != "N3_pol_ctx" else probe_layers
                for k_i, li in enumerate(layer_list):
                    rel_d = rel_labels[k_i] if layout != "N3_pol_ctx" else rel_labels[k_i + 1]
                    X_arr = ql[layout][:, k_i, :].float().numpy()

                    # Train changed oriented displacements for N-H1 / N-H2 reference
                    tr_ha, tr_hb, _, tr_attrs = get_pair_vecs(X_arr, tr_o, tr_r, tr_mo, tr_mr, "changed_oriented")
                    D_tr_chg = tr_hb - tr_ha

                    pkeys = ["changed_oriented", "changed_K2H", "changed_H2K", "changed_doc_1rule", "changed_doc_2plus_rules", "unchanged_all", "unchanged_PROTECT", "unchanged_PERMIT"] if (layout == "N1" and li > 0) else ["changed_oriented", "unchanged_all"]
                    for pk in pkeys:
                        te_ha, te_hb, te_dids, te_attrs = get_pair_vecs(X_arr, te_o, te_r, te_mo, te_mr, pk)
                        D_ref = D_tr_chg if pk.startswith("changed") else None
                        st = compute_displacement_stats(te_ha, te_hb, D_ref, ranks, max_cos_n=max_cos, seed=18, perm_repeats=perm_rep if (layout == "N1" and pk == "changed_oriented") else 10, doc_ids=te_dids)
                        su = st.get("svd_uncentered", {})
                        sc = st.get("svd_centered", {})
                        geom_rows.append({
                            "backbone": bkey, "dataset": "quasileak", "layout": layout, "layer": li, "rel_depth": rel_d,
                            "pair_type": pk, "n": st["n"],
                            "mean_disp_norm": st.get("mean_disp_norm"), "median_disp_norm": st.get("median_disp_norm"),
                            "std_disp_norm": st.get("std_disp_norm"), "mean_rel_norm_change": st.get("mean_rel_norm_change"),
                            "zero_disp_pct": st.get("zero_disp_pct"),
                            "mean_pairwise_cos": st.get("mean_pairwise_cos"), "median_pairwise_cos": st.get("median_pairwise_cos"),
                            "heldout_cos_train_dir_mean": st.get("heldout_cos_to_train_dir_mean"),
                            "heldout_cos_train_dir_med": st.get("heldout_cos_to_train_dir_median"),
                            "heldout_pos_proj_frac": st.get("heldout_pos_proj_frac"),
                            "perm_null_cos_mean": st.get("perm_null_cos_mean"), "perm_null_cos_sd": st.get("perm_null_cos_sd"),
                            "perm_null_r1_mean": st.get("perm_null_r1_mean"), "perm_null_r1_sd": st.get("perm_null_r1_sd"),
                            **{f"unc_tr_r{r}": (su.get("train_energy") or {}).get(r) for r in ranks},
                            **{f"unc_te_r{r}": (su.get("heldout_energy") or {}).get(r) for r in ranks},
                            "unc_eff_rank": su.get("effective_rank"),
                            **{f"cen_tr_r{r}": (sc.get("train_energy") or {}).get(r) for r in ranks},
                            **{f"cen_te_r{r}": (sc.get("heldout_energy") or {}).get(r) for r in ranks},
                            "cen_eff_rank": sc.get("effective_rank"),
                            "within_doc_dist_distortion": st.get("within_doc_dist_distortion_mean"),
                            "within_doc_gram_diff": st.get("within_doc_gram_diff_mean"),
                            "linear_cka": st.get("linear_cka"),
                        })
                        if layout == "N1" and pk == "changed_oriented" and li in (probe_layers[1], probe_layers[3], probe_layers[-1]):
                            details["svd_spectra"][f"{bkey}__quasileak__N1__L{li}"] = {
                                "uncentered": su, "centered": sc,
                                "disp_norms_sample": np.linalg.norm(te_hb - te_ha, axis=1).tolist(),
                            }
                        if layout == "N1" and pk == "unchanged_all" and li in (probe_layers[1], probe_layers[3], probe_layers[-1]):
                            details["svd_spectra"][f"{bkey}__quasileak__N1__L{li}__unchanged_norms"] = np.linalg.norm(te_hb - te_ha, axis=1).tolist()

                    # Cross-attribute direction transfer on N1 middle/deep layers
                    if layout == "N1" and li > 0:
                        te_ha, te_hb, _, te_attrs = get_pair_vecs(X_arr, te_o, te_r, te_mo, te_mr, "changed_oriented")
                        D_te_chg = te_hb - te_ha
                        fold_res = []
                        for f_attrs in manifest["datasets"]["quasileak"]["unseen_attribute_folds"]:
                            fset = set(f_attrs)
                            tr_m = np.array([a not in fset for a in tr_attrs], dtype=bool)
                            te_m = np.array([a in fset for a in te_attrs], dtype=bool)
                            if tr_m.sum() > 5 and te_m.sum() > 5:
                                mu_f = D_tr_chg[tr_m].mean(axis=0)
                                u_f = mu_f / (np.linalg.norm(mu_f) + 1e-12)
                                D_sub = D_te_chg[te_m]
                                projs = D_sub @ u_f
                                cos_s = projs / (np.linalg.norm(D_sub, axis=1) + 1e-12)
                                fold_res.append({"heldout_attrs": f_attrs, "n": int(te_m.sum()), "mean_cos": float(np.mean(cos_s)), "pos_frac": float(np.mean(projs > 0))})
                        details["cross_attr_direction"][f"{bkey}__quasileak__N1__L{li}"] = fold_res

                    # A3. Native Transformation Fits (Table 4) on N1 non-emb layers
                    if layout == "N1" and li > 0:
                        # Family 1: Oriented PERMIT -> PROTECT
                        va_ha, va_hb, _, _ = get_pair_vecs(X_arr, va_o, va_r, va_mo, va_mr, "changed_oriented")
                        te_ha, te_hb, te_dids, _ = get_pair_vecs(X_arr, te_o, te_r, te_mo, te_mr, "changed_oriented")
                        for row in fit_eval_native_transforms(tr_ha, tr_hb, va_ha, va_hb, te_ha, te_hb, te_dids, pca_dim, ridge_grid, seed=18, device=device):
                            trans_rows.append({"backbone": bkey, "dataset": "quasileak", "layout": "N1", "layer": li, "rel_depth": rel_d, "transition_family": "PERMIT_to_PROTECT_oriented", **row})

                        # Family 2: Reverse PROTECT -> PERMIT (kept separate from PERMIT->PROTECT!)
                        for row in fit_eval_native_transforms(tr_hb, tr_ha, va_hb, va_ha, te_hb, te_ha, te_dids, pca_dim, ridge_grid, seed=18, device=device):
                            trans_rows.append({"backbone": bkey, "dataset": "quasileak", "layout": "N1", "layer": li, "rel_depth": rel_d, "transition_family": "PROTECT_to_PERMIT_oriented", **row})

                        # Family 3: Unchanged orig -> reas control
                        tr_ua, tr_ub, _, _ = get_pair_vecs(X_arr, tr_o, tr_r, tr_mo, tr_mr, "unchanged_all")
                        va_ua, va_ub, _, _ = get_pair_vecs(X_arr, va_o, va_r, va_mo, va_mr, "unchanged_all")
                        te_ua, te_ub, te_udids, _ = get_pair_vecs(X_arr, te_o, te_r, te_mo, te_mr, "unchanged_all")
                        for row in fit_eval_native_transforms(tr_ua, tr_ub, va_ua, va_ub, te_ua, te_ub, te_udids, pca_dim, ridge_grid, seed=18, device=device):
                            trans_rows.append({"backbone": bkey, "dataset": "quasileak", "layout": "N1", "layer": li, "rel_depth": rel_d, "transition_family": "unchanged_orig_to_reas", **row})

                        # Save 2D train-fitted PCA coords for visualization at 50% and 75% depth
                        if li in (probe_layers[1], probe_layers[3]):
                            pca2 = PCA(n_components=2, random_state=18)
                            pca2.fit(np.concatenate([tr_ha, tr_hb], axis=0).astype(np.float64))
                            c_perm = pca2.transform(te_ha[:120].astype(np.float64)).tolist()
                            c_prot = pca2.transform(te_hb[:120].astype(np.float64)).tolist()
                            details["pca_viz"][f"{bkey}__quasileak__N1__L{li}"] = {
                                "explained_var_ratio": pca2.explained_variance_ratio_.tolist(),
                                "n_plotted": len(c_perm),
                                "permit_xy": c_perm,
                                "protect_xy": c_prot,
                            }

    # =========================================================================
    # B. PRIVASIS-ZERO (Primary: 5-fold grouped OOF by doc_id, base + smoothed)
    # =========================================================================
    pz_p = feat_dir / f"{bkey}__privasis.pt"
    if pz_p.exists():
        print(f"[E1b/{bkey}] Processing Privasis-Zero (5-fold OOF)...", flush=True)
        pz = torch.load(pz_p, map_location="cpu", weights_only=False)
        meta = pz["meta"]
        ext_layers = pz["extracted_layers"]
        probe_layers = pz["probe_layers_1idx"]
        rel_labels = ["emb_0%"] + ["25%", "50%", "65%", "75%", "85%", "100%"]

        idx_b, idx_s, mb, ms = build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        y_unit = np.array([m["label"] for m in mb], dtype=int)
        folds_unit = np.array([m["fold"] for m in mb], dtype=int)
        dids_unit = [m["doc_id"] for m in mb]

        # B1. Native layer-wise OOF probing (Table 2)
        for layout in ("N0", "N1", "N2", "N3_ctx"):
            layer_list = ext_layers if layout != "N3_ctx" else probe_layers
            for k_i, li in enumerate(layer_list):
                rel_d = rel_labels[k_i] if layout != "N3_ctx" else rel_labels[k_i + 1]
                if layout == "N3_ctx":
                    X_all = np.concatenate([
                        pz["N2"][:, k_i + 1, :].float().numpy(),
                        pz["N3_pol_ctx"][:, k_i, :].float().numpy(),
                    ], axis=1)
                else:
                    X_all = pz[layout][:, k_i, :].float().numpy()

                probes_to_run = ["logreg"]
                if li > 0 and layout in ("N0", "N1", "N3_ctx"):
                    probes_to_run.extend(["cosine_proto", "mlp_small"])

                for ptype in probes_to_run:
                    oof_pb = np.zeros(len(idx_b), dtype=np.float64)
                    oof_ps = np.zeros(len(idx_s), dtype=np.float64)
                    fold_thrs = []
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m = (folds_unit == f)
                        va_m = (folds_unit == va_f)
                        tr_m = (~te_m) & (~va_m)

                        tr_i = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
                        va_i = np.concatenate([idx_b[va_m], idx_s[va_m]])
                        te_i = np.concatenate([idx_b[te_m], idx_s[te_m]])
                        y_tr = np.concatenate([y_unit[tr_m], y_unit[tr_m]])
                        y_va = np.concatenate([y_unit[va_m], y_unit[va_m]])

                        if ptype == "logreg":
                            _, p_te, thr, _ = fit_predict_logreg(X_all[tr_i], y_tr, X_all[va_i], y_va, X_all[te_i], c_grid, device=device)
                        elif ptype == "cosine_proto":
                            _, p_te, thr, _ = fit_predict_cosine_proto(X_all[tr_i], y_tr, X_all[va_i], y_va, X_all[te_i])
                        else:
                            _, p_te, thr, _ = fit_predict_small_mlp(X_all[tr_i], y_tr, X_all[va_i], y_va, X_all[te_i], hidden=int(e1_cfg["probe_mlp_hidden"]), seed=18 + f, device=device)

                        nte_f = int(te_m.sum())
                        # Apply each fold's locked threshold via logit-aligned / fold decision, and store probs
                        oof_pb[te_m] = p_te[:nte_f]
                        oof_ps[te_m] = p_te[nte_f:]
                        fold_thrs.append(thr)

                    thr_med = float(np.median(fold_thrs))
                    # P1 evaluated on base arm (and combined base+smoothed also logged via paraphrase metrics)
                    p1_b = C.compute_p1_metrics(y_unit, oof_pb, thr_med)
                    p3 = C.compute_privasis_paraphrase_metrics(y_unit, oof_pb, oof_ps, thr_med)
                    probe_rows.append({
                        "backbone": bkey, "dataset": "privasis", "unit_type": "attribute_occurrence",
                        "layout": layout, "layer": li, "rel_depth": rel_d, "probe": ptype,
                        "auroc": p1_b["auroc"], "auprc": p1_b["auprc"], "macro_f1": p1_b["macro_f1"],
                        "balanced_acc": p1_b["balanced_acc"], "protect_recall": p1_b["protect_recall"], "permit_recall": p1_b["permit_recall"],
                        "paired_flip": None, "k2h_acc": None, "h2k_acc": None,
                        "nh_delta_pp": None, "np_delta_pp": None, "joint_flip_sel": None,
                        "paraphrase_flip": p3["paraphrase_flip_rate"], "paraphrase_both_correct": p3["paraphrase_both_correct"],
                        "unaffected_stability": None, "unaffected_both_correct": None,
                        "n": p1_b["n"], "n_pos": p1_b["n_pos"], "n_neg": p1_b["n_neg"],
                        "val_macro_f1": None, "threshold": thr_med,
                    })

        # N3 Top-32 scalar heads OOF
        if pz.get("N3_head_scores") is not None:
            hs_all = pz["N3_head_scores"].float().numpy()
            oof_pb = np.zeros(len(idx_b), dtype=np.float64)
            oof_ps = np.zeros(len(idx_s), dtype=np.float64)
            fold_thrs = []
            for f in range(5):
                va_f = (f + 1) % 5
                te_m = (folds_unit == f)
                va_m = (folds_unit == va_f)
                tr_m = (~te_m) & (~va_m)
                tr_i = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
                va_i = np.concatenate([idx_b[va_m], idx_s[va_m]])
                te_i = np.concatenate([idx_b[te_m], idx_s[te_m]])
                y_tr = np.concatenate([y_unit[tr_m], y_unit[tr_m]])
                y_va = np.concatenate([y_unit[va_m], y_unit[va_m]])
                top_h = select_top_k_heads_train(hs_all[tr_i], y_tr, k=int(manifest["extraction"]["n3_top_k_heads"]))
                X_h = extract_top_k_head_matrix(hs_all, top_h)
                _, p_te, thr, _ = fit_predict_logreg(X_h[tr_i], y_tr, X_h[va_i], y_va, X_h[te_i], c_grid, device=device)
                nte_f = int(te_m.sum())
                oof_pb[te_m] = p_te[:nte_f]
                oof_ps[te_m] = p_te[nte_f:]
                fold_thrs.append(thr)
            thr_med = float(np.median(fold_thrs))
            p1_b = C.compute_p1_metrics(y_unit, oof_pb, thr_med)
            p3 = C.compute_privasis_paraphrase_metrics(y_unit, oof_pb, oof_ps, thr_med)
            probe_rows.append({
                "backbone": bkey, "dataset": "privasis", "unit_type": "attribute_occurrence",
                "layout": "N3_top32_heads", "layer": -1, "rel_depth": "all_layers_top32", "probe": "logreg",
                "auroc": p1_b["auroc"], "auprc": p1_b["auprc"], "macro_f1": p1_b["macro_f1"],
                "balanced_acc": p1_b["balanced_acc"], "protect_recall": p1_b["protect_recall"], "permit_recall": p1_b["permit_recall"],
                "paired_flip": None, "k2h_acc": None, "h2k_acc": None,
                "nh_delta_pp": None, "np_delta_pp": None, "joint_flip_sel": None,
                "paraphrase_flip": p3["paraphrase_flip_rate"], "paraphrase_both_correct": p3["paraphrase_both_correct"],
                "unaffected_stability": None, "unaffected_both_correct": None,
                "n": p1_b["n"], "n_pos": p1_b["n_pos"], "n_neg": p1_b["n_neg"],
                "val_macro_f1": None, "threshold": thr_med,
            })

        # B2. Privasis Paraphrase Geometry & Transformation Fit (base -> smoothed)
        for layout in ("N1", "N2", "N3_pol_ctx"):
            layer_list = ext_layers if layout != "N3_pol_ctx" else probe_layers
            for k_i, li in enumerate(layer_list):
                rel_d = rel_labels[k_i] if layout != "N3_pol_ctx" else rel_labels[k_i + 1]
                X_arr = pz[layout][:, k_i, :].float().numpy()
                Hb_all = X_arr[idx_b]
                Hs_all = X_arr[idx_s]
                # Use folds 1-4 as train ref and fold 0 as held-out for held-out SVD/direction, and also report full OOF norms
                tr_m = folds_unit != 0
                te_m = folds_unit == 0
                D_tr_ref = Hs_all[tr_m] - Hb_all[tr_m]
                st = compute_displacement_stats(Hb_all[te_m], Hs_all[te_m], D_tr_ref, ranks, max_cos_n=max_cos, seed=18, perm_repeats=10, doc_ids=[dids_unit[i] for i in np.where(te_m)[0]])
                su = st.get("svd_uncentered", {})
                sc = st.get("svd_centered", {})
                geom_rows.append({
                    "backbone": bkey, "dataset": "privasis", "layout": layout, "layer": li, "rel_depth": rel_d,
                    "pair_type": "paraphrase_base_to_smoothed_fold0", "n": st["n"],
                    "mean_disp_norm": st.get("mean_disp_norm"), "median_disp_norm": st.get("median_disp_norm"),
                    "std_disp_norm": st.get("std_disp_norm"), "mean_rel_norm_change": st.get("mean_rel_norm_change"),
                    "zero_disp_pct": st.get("zero_disp_pct"),
                    "mean_pairwise_cos": st.get("mean_pairwise_cos"), "median_pairwise_cos": st.get("median_pairwise_cos"),
                    "heldout_cos_train_dir_mean": st.get("heldout_cos_to_train_dir_mean"),
                    "heldout_cos_train_dir_med": st.get("heldout_cos_to_train_dir_median"),
                    "heldout_pos_proj_frac": st.get("heldout_pos_proj_frac"),
                    "perm_null_cos_mean": st.get("perm_null_cos_mean"), "perm_null_cos_sd": st.get("perm_null_cos_sd"),
                    "perm_null_r1_mean": st.get("perm_null_r1_mean"), "perm_null_r1_sd": st.get("perm_null_r1_sd"),
                    **{f"unc_tr_r{r}": (su.get("train_energy") or {}).get(r) for r in ranks},
                    **{f"unc_te_r{r}": (su.get("heldout_energy") or {}).get(r) for r in ranks},
                    "unc_eff_rank": su.get("effective_rank"),
                    **{f"cen_tr_r{r}": (sc.get("train_energy") or {}).get(r) for r in ranks},
                    **{f"cen_te_r{r}": (sc.get("heldout_energy") or {}).get(r) for r in ranks},
                    "cen_eff_rank": sc.get("effective_rank"),
                    "within_doc_dist_distortion": st.get("within_doc_dist_distortion_mean"),
                    "within_doc_gram_diff": st.get("within_doc_gram_diff_mean"),
                    "linear_cka": st.get("linear_cka"),
                })
                if layout == "N1" and li in (probe_layers[1], probe_layers[3], probe_layers[-1]):
                    details["svd_spectra"][f"{bkey}__privasis__N1__L{li}__paraphrase_norms"] = np.linalg.norm(Hs_all - Hb_all, axis=1).tolist()

                # Native transform fit base -> smoothed (fold 0 held-out, fold 1 val, folds 2-4 train)
                if layout == "N1" and li > 0:
                    tr_t = (folds_unit >= 2)
                    va_t = (folds_unit == 1)
                    te_t = (folds_unit == 0)
                    for row in fit_eval_native_transforms(
                        Hb_all[tr_t], Hs_all[tr_t], Hb_all[va_t], Hs_all[va_t], Hb_all[te_t], Hs_all[te_t],
                        [dids_unit[i] for i in np.where(te_t)[0]], pca_dim, ridge_grid, seed=18, device=device,
                    ):
                        trans_rows.append({"backbone": bkey, "dataset": "privasis", "layout": "N1", "layer": li, "rel_depth": rel_d, "transition_family": "paraphrase_base_to_smoothed", **row})

    # =========================================================================
    # C. SECONDARY DIAGNOSTICS: PEEP (train/val/test_historical) & REDACBENCH (5-fold OOF)
    # =========================================================================
    peep_p = feat_dir / f"{bkey}__peep.pt"
    if peep_p.exists():
        print(f"[E1b/{bkey}] Processing PEEP (secondary diagnostic)...", flush=True)
        pp = torch.load(peep_p, map_location="cpu", weights_only=False)
        meta = pp["meta"]
        ext_layers = pp["extracted_layers"]
        probe_layers = pp["probe_layers_1idx"]
        rel_labels = ["emb_0%"] + ["25%", "50%", "65%", "75%", "85%", "100%"]
        tr_idx = np.array([i for i, m in enumerate(meta) if m["split"] == "train" and m["valid_all_layouts"]], dtype=np.int64)
        va_idx = np.array([i for i, m in enumerate(meta) if m["split"] == "val" and m["valid_all_layouts"]], dtype=np.int64)
        te_idx = np.array([i for i, m in enumerate(meta) if m["split"] == "test_historical" and m["valid_all_layouts"]], dtype=np.int64)
        y_tr = np.array([meta[i]["label"] for i in tr_idx], dtype=int)
        y_va = np.array([meta[i]["label"] for i in va_idx], dtype=int)
        y_te = np.array([meta[i]["label"] for i in te_idx], dtype=int)

        for layout in ("N0", "N1", "N2", "N3_ctx"):
            layer_list = ext_layers if layout != "N3_ctx" else probe_layers
            for k_i, li in enumerate(layer_list):
                rel_d = rel_labels[k_i] if layout != "N3_ctx" else rel_labels[k_i + 1]
                if layout == "N3_ctx":
                    X_all = np.concatenate([pp["N2"][:, k_i + 1, :].float().numpy(), pp["N3_pol_ctx"][:, k_i, :].float().numpy()], axis=1)
                else:
                    X_all = pp[layout][:, k_i, :].float().numpy()
                _, p_te, thr, pinfo = fit_predict_logreg(X_all[tr_idx], y_tr, X_all[va_idx], y_va, X_all[te_idx], c_grid, device=device)
                p1 = C.compute_p1_metrics(y_te, p_te, thr)
                probe_rows.append({
                    "backbone": bkey, "dataset": "peep", "unit_type": "span",
                    "layout": layout, "layer": li, "rel_depth": rel_d, "probe": "logreg",
                    "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
                    "balanced_acc": p1["balanced_acc"], "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
                    "paired_flip": None, "k2h_acc": None, "h2k_acc": None, "nh_delta_pp": None, "np_delta_pp": None, "joint_flip_sel": None,
                    "paraphrase_flip": None, "paraphrase_both_correct": None, "unaffected_stability": None, "unaffected_both_correct": None,
                    "n": p1["n"], "n_pos": p1["n_pos"], "n_neg": p1["n_neg"],
                    "val_macro_f1": pinfo.get("val_macro_f1"), "threshold": thr,
                })

    rb_p = feat_dir / f"{bkey}__redacbench.pt"
    if rb_p.exists():
        print(f"[E1b/{bkey}] Processing RedacBench (secondary diagnostic, 5-fold OOF)...", flush=True)
        rb = torch.load(rb_p, map_location="cpu", weights_only=False)
        meta = rb["meta"]
        ext_layers = rb["extracted_layers"]
        probe_layers = rb["probe_layers_1idx"]
        rel_labels = ["emb_0%"] + ["25%", "50%", "65%", "75%", "85%", "100%"]
        valid_idx = np.array([i for i, m in enumerate(meta) if m["valid_all_layouts"]], dtype=np.int64)
        y_all = np.array([meta[i]["label"] for i in valid_idx], dtype=int)
        folds_all = np.array([meta[i]["fold"] for i in valid_idx], dtype=int)

        for layout in ("N0", "N1", "N2", "N3_ctx"):
            layer_list = ext_layers if layout != "N3_ctx" else probe_layers
            for k_i, li in enumerate(layer_list):
                rel_d = rel_labels[k_i] if layout != "N3_ctx" else rel_labels[k_i + 1]
                if layout == "N3_ctx":
                    X_all = np.concatenate([rb["N2"][:, k_i + 1, :].float().numpy(), rb["N3_pol_ctx"][:, k_i, :].float().numpy()], axis=1)
                else:
                    X_all = rb[layout][:, k_i, :].float().numpy()
                X_v = X_all[valid_idx]
                oof_p = np.zeros(len(valid_idx), dtype=np.float64)
                fold_thrs = []
                for f in range(5):
                    va_f = (f + 1) % 5
                    te_m = folds_all == f
                    va_m = folds_all == va_f
                    tr_m = (~te_m) & (~va_m)
                    _, p_te, thr, _ = fit_predict_logreg(X_v[tr_m], y_all[tr_m], X_v[va_m], y_all[va_m], X_v[te_m], c_grid, device=device)
                    oof_p[te_m] = p_te
                    fold_thrs.append(thr)
                thr_med = float(np.median(fold_thrs))
                p1 = C.compute_p1_metrics(y_all, oof_p, thr_med)
                probe_rows.append({
                    "backbone": bkey, "dataset": "redacbench", "unit_type": "aligned_clause",
                    "layout": layout, "layer": li, "rel_depth": rel_d, "probe": "logreg",
                    "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
                    "balanced_acc": p1["balanced_acc"], "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
                    "paired_flip": None, "k2h_acc": None, "h2k_acc": None, "nh_delta_pp": None, "np_delta_pp": None, "joint_flip_sel": None,
                    "paraphrase_flip": None, "paraphrase_both_correct": None, "unaffected_stability": None, "unaffected_both_correct": None,
                    "n": p1["n"], "n_pos": p1["n_pos"], "n_neg": p1["n_neg"],
                    "val_macro_f1": None, "threshold": thr_med,
                })

    return probe_rows, geom_rows, trans_rows, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w18_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (WS / "reports/week18_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = args.device if torch.cuda.is_available() else "cpu"

    all_probes, all_geoms, all_trans = [], [], []
    all_details = {"pca_viz": {}, "svd_spectra": {}, "cross_attr_direction": {}}

    for bkey in [b.strip() for b in args.backbones.split(",") if b.strip()]:
        pr, gr, tr, det = run_e1_for_backbone(bkey, manifest, WS, dev)
        all_probes.extend(pr)
        all_geoms.extend(gr)
        all_trans.extend(tr)
        for k in ("pca_viz", "svd_spectra", "cross_attr_direction"):
            all_details[k].update(det[k])

    write_csv(out_dir / "native_probes.csv", all_probes)
    write_csv(out_dir / "native_geometry.csv", all_geoms)
    write_csv(out_dir / "native_transform_fits.csv", all_trans)
    (out_dir / "e1_details.json").write_text(json.dumps(all_details, indent=2), encoding="utf-8")
    print(f"[E1b] COMPLETE in {time.time() - t0:.1f}s | probes={len(all_probes)} geom={len(all_geoms)} trans={len(all_trans)}", flush=True)


if __name__ == "__main__":
    main()
