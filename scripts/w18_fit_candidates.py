"""Week 18 Steps E2a & E2b — Candidate Geometry Comparison, Controls, Unseen-Family & Secondary Panels.

Fits and evaluates:
  - Controls: CTRL-D, CTRL-P, CTRL-CAT, CTRL-MLP, CTRL-SHUFFLE, CTRL-IDENTITY
  - Primary geometries (6): G1, G2, G3 (with rank sweep r=1,4,8,16,32), G7, G8, G10
  - Locked optional geometries (4, separate panel): G4, G5, G6, G9
  - Primary input panel: N0 (document-only) + Q (standalone policy) at val-selected common layer (PCA k=64)
  - Separate optional panel: N1 + Q (explicitly separated from policy-independent N0+Q)
  - Unseen attribute-family generalization panel (QuasiLeak 4-fold leave-2-attributes-out; Privasis if supported)
  - Secondary diagnostic panels: PEEP (historical tdev) and RedacBench (5-fold OOF aligned clauses)

Produces:
  reports/week18_data/candidate_metrics.csv
  reports/week18_data/paired_metrics.csv
  reports/week18_data/transform_diagnostics.csv
  reports/week18_data/e2_details.json
  runs/w18/predictions/<backbone>__<dataset>__<panel>.jsonl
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C  # noqa: E402
from w18_native_geometry import build_paired_index_map, within_doc_structure_metrics, write_csv  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Train-Only PCA + Standardization Preprocessing
# ----------------------------------------------------------------------------------------------------------------
class SharedFeaturePreprocessor:
    """Fits StandardScaler + PCA(k) + StandardScaler strictly on training features for h and q separately."""

    def __init__(self, pca_dim: int = 64, seed: int = 18):
        self.pca_dim = pca_dim
        self.seed = seed
        self.h_sc1 = StandardScaler()
        self.q_sc1 = StandardScaler()
        self.h_pca = None
        self.q_pca = None
        self.h_sc2 = StandardScaler()
        self.q_sc2 = StandardScaler()
        self.d_out = pca_dim

    def fit(self, H_tr: np.ndarray, Q_tr: np.ndarray) -> "SharedFeaturePreprocessor":
        Hs = self.h_sc1.fit_transform(H_tr.astype(np.float32))
        Qs = self.q_sc1.fit_transform(Q_tr.astype(np.float32))
        # Deduplicate Q_tr rows for PCA so repeated policies don't collapse rank artificially
        Q_uniq = np.unique(Qs, axis=0)
        k_h = min(self.pca_dim, Hs.shape[0] - 1, Hs.shape[1])
        k_q = min(self.pca_dim, max(1, Q_uniq.shape[0] - 1), Qs.shape[1])
        k = max(2, min(k_h, k_q))
        # Ensure even dimension for G8 Givens planes
        if k % 2 == 1 and k > 2:
            k -= 1
        self.d_out = k
        self.h_pca = PCA(n_components=k, svd_solver="randomized", random_state=self.seed)
        self.q_pca = PCA(n_components=k, svd_solver="randomized", random_state=self.seed)
        Hp = self.h_pca.fit_transform(Hs)
        self.q_pca.fit(Q_uniq if len(Q_uniq) >= k + 2 else Qs)
        Qp = self.q_pca.transform(Qs)
        self.h_sc2.fit(Hp)
        self.q_sc2.fit(Qp)
        return self

    def transform(self, H: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Hp = self.h_pca.transform(self.h_sc1.transform(H.astype(np.float32)))
        Qp = self.q_pca.transform(self.q_sc1.transform(Q.astype(np.float32)))
        return (
            self.h_sc2.transform(Hp).astype(np.float32),
            self.q_sc2.transform(Qp).astype(np.float32),
        )


# ----------------------------------------------------------------------------------------------------------------
# 2. Training & Tuning Loops (PyTorch Candidates + Classical Linear Controls)
# ----------------------------------------------------------------------------------------------------------------
def train_torch_candidate(
    model_name: str,
    d: int,
    H_tr: np.ndarray, Q_tr: np.ndarray, y_tr: np.ndarray,
    H_va: np.ndarray, Q_va: np.ndarray, y_va: np.ndarray,
    lr: float, wd: float, seed: int,
    max_epochs: int = 50, patience: int = 5, batch_size: int = 128,
    device: str = "cuda:0",
    **model_kwargs,
) -> tuple[nn.Module, float, float, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model = C.make_candidate_model(model_name, d, **model_kwargs).to(dev)

    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    pos_w = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    htr = torch.from_numpy(H_tr).to(dev)
    qtr = torch.from_numpy(Q_tr).to(dev)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva = torch.from_numpy(H_va).to(dev)
    qva = torch.from_numpy(Q_va).to(dev)

    best_f1 = -1.0
    best_thr = 0.5
    best_state = None
    best_ep = 0
    bad = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(H_tr))
        for i in range(0, len(H_tr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits = model(htr[idx], qtr[idx])
            loss = loss_fn(logits, ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(hva, qva)).cpu().numpy()
        thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1 = f1
            best_thr = thr
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_thr, best_f1, best_ep


@torch.no_grad()
def predict_torch_candidate(model: nn.Module, H: np.ndarray, Q: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    dev = torch.device(device)
    model.eval()
    out = []
    bs = 1024
    for i in range(0, len(H), bs):
        hb = torch.from_numpy(H[i : i + bs]).to(dev)
        qb = torch.from_numpy(Q[i : i + bs]).to(dev)
        out.append(torch.sigmoid(model(hb, qb)).cpu().numpy())
    return np.concatenate(out, axis=0)


def fit_classical_control(
    ctrl_name: str,
    H_tr: np.ndarray, Q_tr: np.ndarray, y_tr: np.ndarray,
    H_va: np.ndarray, Q_va: np.ndarray, y_va: np.ndarray,
    c_grid: list[float],
):
    def make_x(H, Q):
        if ctrl_name == "CTRL-D":
            return H
        if ctrl_name == "CTRL-P":
            return Q
        if ctrl_name == "CTRL-CAT":
            return np.concatenate([H, Q], axis=1)
        raise ValueError(ctrl_name)

    Xtr = make_x(H_tr, Q_tr)
    Xva = make_x(H_va, Q_va)
    best_f1 = -1.0
    best_thr = 0.5
    best_c = c_grid[0]
    best_clf = None
    for c in c_grid:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=1000, tol=1e-4, random_state=18)
        clf.fit(Xtr, y_tr)
        p_va = clf.predict_proba(Xva)[:, 1]
        thr, f1 = C.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_thr = thr
            best_c = c
            best_clf = clf
    n_params = int(best_clf.coef_.size + best_clf.intercept_.size)
    return best_clf, best_thr, best_f1, best_c, n_params, make_x


def select_common_layer_val(
    H_layers_tr: np.ndarray, Q_layers_tr: np.ndarray, y_tr: np.ndarray,
    H_layers_va: np.ndarray, Q_layers_va: np.ndarray, y_va: np.ndarray,
    probe_layers_1idx: list[int],
    pca_dim: int,
    device: str,
) -> tuple[int, dict]:
    """Select one common relative layer (among the 6 probe layers) using validation macro-F1 of G2."""
    layer_scores = {}
    best_k = 0
    best_f1 = -1.0
    for k_i, li in enumerate(probe_layers_1idx):
        # Note: index k_i+1 skips embedding layer 0
        prep = SharedFeaturePreprocessor(pca_dim=pca_dim, seed=18).fit(H_layers_tr[:, k_i + 1, :], Q_layers_tr[:, k_i + 1, :])
        htr, qtr = prep.transform(H_layers_tr[:, k_i + 1, :], Q_layers_tr[:, k_i + 1, :])
        hva, qva = prep.transform(H_layers_va[:, k_i + 1, :], Q_layers_va[:, k_i + 1, :])
        _, _, f1, _ = train_torch_candidate("G2", prep.d_out, htr, qtr, y_tr, hva, qva, y_va, lr=1e-3, wd=1e-4, seed=15, max_epochs=35, patience=5, device=device)
        layer_scores[str(li)] = round(float(f1), 6)
        if f1 > best_f1 + 1e-6:
            best_f1 = f1
            best_k = k_i
    return best_k, {"selected_layer_1idx": probe_layers_1idx[best_k], "selected_probe_idx": best_k, "val_g2_macro_f1_by_layer": layer_scores}


def make_nonidentity_policy_permutation(q_indices: np.ndarray, seed: int = 18) -> tuple[np.ndarray, int]:
    """Fixed non-identity derangement over unique policy indices in the split; returns (permuted_q_indices, collision_count)."""
    uniq = sorted(set(int(x) for x in q_indices))
    if len(uniq) <= 1:
        return q_indices.copy(), int(len(q_indices))
    rng = np.random.default_rng(seed)
    perm_u = list(uniq)
    for _ in range(50):
        rng.shuffle(perm_u)
        if all(a != b for a, b in zip(uniq, perm_u)):
            break
    else:
        # Cyclic shift guarantees zero fixed points
        perm_u = uniq[1:] + uniq[:1]
    mp = dict(zip(uniq, perm_u))
    out = np.array([mp[int(x)] for x in q_indices], dtype=np.int64)
    collisions = int(np.sum(out == q_indices))
    return out, collisions


@torch.no_grad()
def compute_transform_diagnostics(
    model_name: str,
    model: nn.Module,
    H_te: np.ndarray, Q_te: np.ndarray,
    doc_ids_te: list[str],
    device: str,
) -> dict[str, Any]:
    """Measure displacement norm, pairwise distance distortion, orthogonality error (G8), and real-vector equivalence."""
    if not hasattr(model, "transform"):
        return {}
    dev = torch.device(device)
    model.eval()
    ht = torch.from_numpy(H_te).to(dev)
    qt = torch.from_numpy(Q_te).to(dev)
    zt = model.transform(ht, qt)
    Z = zt.cpu().numpy().astype(np.float64)
    H = H_te.astype(np.float64)

    disp = np.linalg.norm(Z - H, axis=1)
    h_norm = np.linalg.norm(H, axis=1) + 1e-8
    rel_disp = float(np.mean(disp / h_norm))
    mean_disp = float(np.mean(disp))
    wd = within_doc_structure_metrics(H, Z, doc_ids_te)

    orth_err = None
    equiv_err = None
    if model_name == "G8":
        # Check exact orthogonality & hyperplane equivalence across up to 20 real held-out policies
        o_errs, eq_errs = [], []
        w = model.head.weight.squeeze(0)
        b = model.head.bias.squeeze(0)
        step = max(1, len(H_te) // 20)
        for i in range(0, len(H_te), step):
            qi = qt[i]
            R = model.build_matrix_for_policy(qi)
            o_errs.append(float(torch.linalg.matrix_norm(R.T @ R - torch.eye(model.d, device=dev), ord="fro").item()))
            hi = ht[i : i + 1]
            s_dir = model(hi, qi.unsqueeze(0)).item()
            s_eq = float((hi @ (R.T @ w) + b).item())
            eq_errs.append(abs(s_dir - s_eq))
        orth_err = float(max(o_errs))
        equiv_err = float(max(eq_errs))
    elif model_name == "G7":
        w = model.head.weight.squeeze(0)
        b = model.head.bias.squeeze(0)
        s_dir = model(ht, qt)
        s_eq = (ht @ w) + (model.b_q(qt) @ w) + b
        equiv_err = float(torch.max(torch.abs(s_dir - s_eq)).item())
    elif model_name == "G9":
        w = model.head.weight.squeeze(0)
        b = model.head.bias.squeeze(0)
        s_dir = model(ht[:64], qt[:64])
        # Compute equivalent per-sample A_q^T w + w^T b_q
        g_val = model.g_q(qt[:64])  # [B, r]
        # (I + V diag(g) U^T) w = w + V (g * (U^T w))
        uw = model.U.T @ w  # [r]
        w_eff = w.unsqueeze(0) + (g_val * uw.unsqueeze(0)) @ model.V.T  # [B, d]
        s_eq = (w_eff * ht[:64]).sum(dim=-1) + (model.b_q(qt[:64]) @ w) + b
        equiv_err = float(torch.max(torch.abs(s_dir - s_eq)).item())

    return {
        "orthogonality_err": orth_err,
        "real_vec_hyperplane_equiv_err": equiv_err,
        "mean_disp_norm": mean_disp,
        "rel_disp_norm": rel_disp,
        "pairwise_dist_distortion": wd["within_doc_dist_distortion_mean"],
    }


def get_tuning_grid(name: str, cfg: dict) -> list[dict]:
    lrs = cfg["lr_grid"]
    wds = cfg["wd_grid"]
    if name in ("G1", "G2", "G7", "G8", "G4", "G5", "G6"):
        return [{"lr": lr, "wd": wd} for lr in lrs for wd in wds]
    if name == "G3":
        # 5 ranks x 2 lrs x 1 wd (1e-4) = 10 trials <= 12
        return [{"rank": r, "lr": lr, "wd": 1e-4} for r in cfg["g3_rank_sweep"] for lr in lrs]
    if name == "G9":
        return [{"rank": r, "lr": lr, "wd": wd} for r in cfg["g9_rank_grid"] for lr in lrs for wd in wds]
    if name == "G10":
        return [{"hidden": h, "lr": lr, "wd": wd} for h in cfg["g10_hidden_grid"] for lr in lrs for wd in wds]
    if name == "CTRL-MLP":
        # Parameter-matched to G10 hidden {64, 128} -> {85, 170}
        return [{"hidden": h, "lr": lr, "wd": wd} for h in [85, 170] for lr in lrs for wd in wds]
    raise ValueError(name)


def tune_and_run_fixed_split(
    cand_names: list[str],
    H_tr_raw: np.ndarray, Q_tr_raw: np.ndarray, y_tr: np.ndarray,
    H_va_raw: np.ndarray, Q_va_raw: np.ndarray, y_va: np.ndarray,
    H_te_raw: np.ndarray, Q_te_raw: np.ndarray, y_te: np.ndarray,
    Q_te_shuf_raw: np.ndarray | None,
    doc_ids_te: list[str],
    cfg: dict,
    device: str,
    run_g3_sweep: bool = True,
) -> tuple[dict[str, dict], dict]:
    """Fit shared PCA on train, tune each candidate on val, run all 3 seeds, evaluate on test & shuffle control."""
    prep = SharedFeaturePreprocessor(pca_dim=int(cfg["pca_dim"]), seed=18).fit(H_tr_raw, Q_tr_raw)
    Htr, Qtr = prep.transform(H_tr_raw, Q_tr_raw)
    Hva, Qva = prep.transform(H_va_raw, Q_va_raw)
    Hte, Qte = prep.transform(H_te_raw, Q_te_raw)
    Qte_shuf = prep.transform(H_te_raw, Q_te_shuf_raw)[1] if Q_te_shuf_raw is not None else None
    d = prep.d_out

    seeds = list(cfg["seeds"])
    c_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    out: dict[str, dict] = {}
    g3_rank_curve = {}

    for name in cand_names:
        if name in ("CTRL-D", "CTRL-P", "CTRL-CAT"):
            clf, thr, va_f1, best_c, n_params, make_x = fit_classical_control(name, Htr, Qtr, y_tr, Hva, Qva, y_va, c_grid)
            p_te = clf.predict_proba(make_x(Hte, Qte))[:, 1]
            p_shuf = clf.predict_proba(make_x(Hte, Qte_shuf))[:, 1] if Qte_shuf is not None else None
            out[name] = {
                "seed_probs": [p_te],
                "seed_thrs": [thr],
                "seed_probs_shuf": [p_shuf] if p_shuf is not None else [],
                "params": n_params,
                "seed_count": 1,
                "best_cfg": {"C": best_c, "solver": "lbfgs"},
                "val_macro_f1": va_f1,
                "train_epochs_mean": None,
                "transform_diag": {},
                "trials_run": len(c_grid),
            }
            continue

        grid = get_tuning_grid(name, cfg)
        assert len(grid) <= int(cfg["max_trials_per_family"]), f"{name} exceeded max_trials"
        best_f1 = -1.0
        best_trial = grid[0]
        rank_best_trial: dict[int, tuple[float, dict]] = {}

        for trl in grid:
            mk = {k: v for k, v in trl.items() if k not in ("lr", "wd")}
            _, _, va_f1, _ = train_torch_candidate(
                name, d, Htr, Qtr, y_tr, Hva, Qva, y_va,
                lr=trl["lr"], wd=trl["wd"], seed=seeds[0],
                max_epochs=int(cfg["max_epochs"]), patience=int(cfg["patience"]),
                batch_size=int(cfg["batch_size"]), device=device, **mk,
            )
            if va_f1 > best_f1 + 1e-6:
                best_f1 = va_f1
                best_trial = trl
            if name == "G3":
                r = int(trl["rank"])
                if r not in rank_best_trial or va_f1 > rank_best_trial[r][0]:
                    rank_best_trial[r] = (va_f1, trl)

        # Final 3-seed fit with locked hyperparameters
        mk_best = {k: v for k, v in best_trial.items() if k not in ("lr", "wd")}
        seed_probs, seed_thrs, seed_shufs, epochs_list = [], [], [], []
        n_params = 0
        tdiag_list = []

        for sd in seeds:
            mod, thr, _, ep = train_torch_candidate(
                name, d, Htr, Qtr, y_tr, Hva, Qva, y_va,
                lr=best_trial["lr"], wd=best_trial["wd"], seed=sd,
                max_epochs=int(cfg["max_epochs"]), patience=int(cfg["patience"]),
                batch_size=int(cfg["batch_size"]), device=device, **mk_best,
            )
            n_params = C.count_params(mod)
            seed_probs.append(predict_torch_candidate(mod, Hte, Qte, device=device))
            seed_thrs.append(thr)
            epochs_list.append(ep)
            if Qte_shuf is not None:
                seed_shufs.append(predict_torch_candidate(mod, Hte, Qte_shuf, device=device))
            if hasattr(mod, "transform"):
                tdiag_list.append(compute_transform_diagnostics(name, mod, Hte, Qte, doc_ids_te, device=device))

        # Aggregate transform diagnostics across seeds
        tdiag = {}
        if tdiag_list:
            for k in tdiag_list[0].keys():
                vals = [x[k] for x in tdiag_list if x[k] is not None]
                tdiag[k] = float(np.mean(vals)) if vals else None

        out[name] = {
            "seed_probs": seed_probs,
            "seed_thrs": seed_thrs,
            "seed_probs_shuf": seed_shufs,
            "params": n_params,
            "seed_count": len(seeds),
            "best_cfg": best_trial,
            "val_macro_f1": best_f1,
            "train_epochs_mean": float(np.mean(epochs_list)),
            "transform_diag": tdiag,
            "trials_run": len(grid),
        }

        # G3 full rank sweep r in {1, 4, 8, 16, 32} evaluated on test for rank-sweep reporting
        if name == "G3" and run_g3_sweep:
            for r, (rf1, rtrl) in sorted(rank_best_trial.items()):
                r_probs, r_thrs = [], []
                r_params = 0
                for sd in seeds:
                    rmod, rthr, _, _ = train_torch_candidate(
                        "G3", d, Htr, Qtr, y_tr, Hva, Qva, y_va,
                        lr=rtrl["lr"], wd=rtrl["wd"], seed=sd,
                        max_epochs=int(cfg["max_epochs"]), patience=int(cfg["patience"]),
                        batch_size=int(cfg["batch_size"]), device=device, rank=r,
                    )
                    r_params = C.count_params(rmod)
                    r_probs.append(predict_torch_candidate(rmod, Hte, Qte, device=device))
                    r_thrs.append(rthr)
                g3_rank_curve[str(r)] = {
                    "rank": r, "params": r_params, "val_macro_f1": rf1,
                    "seed_probs": r_probs, "seed_thrs": r_thrs,
                }

    return out, {"pca_dim_used": d, "g3_rank_curve": g3_rank_curve}


def tune_and_run_oof(
    cand_names: list[str],
    H_all_raw: np.ndarray, Q_all_raw: np.ndarray, y_all: np.ndarray,
    folds_all: np.ndarray,
    Q_shuf_raw: np.ndarray | None,
    doc_ids_all: list[str],
    cfg: dict,
    device: str,
    n_folds: int = 5,
    paired_two_arm: bool = False,
) -> tuple[dict[str, dict], dict]:
    """5-fold grouped OOF fitting & evaluation.
    If paired_two_arm=True (Privasis): H_all_raw has shape [2*N, D] where first N are base and second N are smoothed,
    with identical fold assignment folds_all[:N] == folds_all[N:].
    """
    seeds = list(cfg["seeds"])
    c_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    N_tot = len(H_all_raw)

    # Pre-fit fold preprocessors strictly inside each outer train split
    fold_data = []
    for f in range(n_folds):
        va_f = (f + 1) % n_folds
        te_m = (folds_all == f)
        va_m = (folds_all == va_f)
        tr_m = (~te_m) & (~va_m)
        prep = SharedFeaturePreprocessor(pca_dim=int(cfg["pca_dim"]), seed=18 + f).fit(H_all_raw[tr_m], Q_all_raw[tr_m])
        Htr, Qtr = prep.transform(H_all_raw[tr_m], Q_all_raw[tr_m])
        Hva, Qva = prep.transform(H_all_raw[va_m], Q_all_raw[va_m])
        Hte, Qte = prep.transform(H_all_raw[te_m], Q_all_raw[te_m])
        Qte_s = prep.transform(H_all_raw[te_m], Q_shuf_raw[te_m])[1] if Q_shuf_raw is not None else None
        fold_data.append({
            "f": f, "te_m": te_m, "d": prep.d_out,
            "Htr": Htr, "Qtr": Qtr, "ytr": y_all[tr_m],
            "Hva": Hva, "Qva": Qva, "yva": y_all[va_m],
            "Hte": Hte, "Qte": Qte, "Qte_s": Qte_s,
            "dids_te": [doc_ids_all[i] for i in np.where(te_m)[0]],
        })

    out: dict[str, dict] = {}
    for name in cand_names:
        if name in ("CTRL-D", "CTRL-P", "CTRL-CAT"):
            oof_p = np.zeros(N_tot, dtype=np.float64)
            oof_ps = np.zeros(N_tot, dtype=np.float64) if Q_shuf_raw is not None else None
            thrs, cs = [], []
            n_params = 0
            for fd in fold_data:
                clf, thr, _, bc, np_c, make_x = fit_classical_control(name, fd["Htr"], fd["Qtr"], fd["ytr"], fd["Hva"], fd["Qva"], fd["yva"], c_grid)
                n_params = np_c
                oof_p[fd["te_m"]] = clf.predict_proba(make_x(fd["Hte"], fd["Qte"]))[:, 1]
                if oof_ps is not None:
                    oof_ps[fd["te_m"]] = clf.predict_proba(make_x(fd["Hte"], fd["Qte_s"]))[:, 1]
                thrs.append(thr)
                cs.append(bc)
            out[name] = {
                "seed_probs": [oof_p],
                "seed_thrs": [float(np.median(thrs))],
                "seed_probs_shuf": [oof_ps] if oof_ps is not None else [],
                "params": n_params,
                "seed_count": 1,
                "best_cfg": {"C_by_fold": cs, "solver": "lbfgs"},
                "val_macro_f1": None,
                "train_epochs_mean": None,
                "transform_diag": {},
                "trials_run": len(c_grid),
            }
            continue

        grid = get_tuning_grid(name, cfg)
        # Tune strictly on fold 0's inner validation (or mean inner-val macro-F1 across all 5 folds — strictly zero outer test touched!)
        best_f1 = -1.0
        best_trial = grid[0]
        for trl in grid:
            mk = {k: v for k, v in trl.items() if k not in ("lr", "wd")}
            f1s = []
            for fd in fold_data:
                _, _, vf1, _ = train_torch_candidate(
                    name, fd["d"], fd["Htr"], fd["Qtr"], fd["ytr"], fd["Hva"], fd["Qva"], fd["yva"],
                    lr=trl["lr"], wd=trl["wd"], seed=seeds[0] + fd["f"],
                    max_epochs=int(cfg["max_epochs"]), patience=int(cfg["patience"]),
                    batch_size=int(cfg["batch_size"]), device=device, **mk,
                )
                f1s.append(vf1)
            mf1 = float(np.mean(f1s))
            if mf1 > best_f1 + 1e-6:
                best_f1 = mf1
                best_trial = trl

        mk_best = {k: v for k, v in best_trial.items() if k not in ("lr", "wd")}
        seed_probs, seed_thrs, seed_shufs, epochs_list, tdiag_list = [], [], [], [], []
        n_params = 0

        for sd in seeds:
            oof_p = np.zeros(N_tot, dtype=np.float64)
            oof_ps = np.zeros(N_tot, dtype=np.float64) if Q_shuf_raw is not None else None
            fold_thrs = []
            for fd in fold_data:
                mod, thr, _, ep = train_torch_candidate(
                    name, fd["d"], fd["Htr"], fd["Qtr"], fd["ytr"], fd["Hva"], fd["Qva"], fd["yva"],
                    lr=best_trial["lr"], wd=best_trial["wd"], seed=sd * 10 + fd["f"],
                    max_epochs=int(cfg["max_epochs"]), patience=int(cfg["patience"]),
                    batch_size=int(cfg["batch_size"]), device=device, **mk_best,
                )
                n_params = C.count_params(mod)
                oof_p[fd["te_m"]] = predict_torch_candidate(mod, fd["Hte"], fd["Qte"], device=device)
                if oof_ps is not None:
                    oof_ps[fd["te_m"]] = predict_torch_candidate(mod, fd["Hte"], fd["Qte_s"], device=device)
                fold_thrs.append(thr)
                epochs_list.append(ep)
                if hasattr(mod, "transform"):
                    tdiag_list.append(compute_transform_diagnostics(name, mod, fd["Hte"], fd["Qte"], fd["dids_te"], device=device))
            seed_probs.append(oof_p)
            seed_thrs.append(float(np.median(fold_thrs)))
            if oof_ps is not None:
                seed_shufs.append(oof_ps)

        tdiag = {}
        if tdiag_list:
            for k in tdiag_list[0].keys():
                vals = [x[k] for x in tdiag_list if x[k] is not None]
                tdiag[k] = float(np.mean(vals)) if vals else None

        out[name] = {
            "seed_probs": seed_probs,
            "seed_thrs": seed_thrs,
            "seed_probs_shuf": seed_shufs,
            "params": n_params,
            "seed_count": len(seeds),
            "best_cfg": best_trial,
            "val_macro_f1": best_f1,
            "train_epochs_mean": float(np.mean(epochs_list)),
            "transform_diag": tdiag,
            "trials_run": len(grid),
        }

    return out, {"pca_dim_used": fold_data[0]["d"]}


# ----------------------------------------------------------------------------------------------------------------
# 3. Metric Aggregation Across Seeds + Document-Cluster Bootstrap CIs
# ----------------------------------------------------------------------------------------------------------------
def summarize_quasileak_candidate(
    res: dict,
    te_mo: list[dict], te_mr: list[dict],
    n_boot: int = 2000,
    boot_seed: int = 18,
    do_bootstrap: bool = True,
) -> tuple[dict, dict]:
    n_o = len(te_mo)
    y_all = np.array([m["label"] for m in te_mo] + [m["label"] for m in te_mr], dtype=int)
    dids_all = [m["doc_id"] for m in te_mo] + [m["doc_id"] for m in te_mr]
    dids_o = [m["doc_id"] for m in te_mo]

    per_seed_p1, per_seed_pm, per_seed_shuf = [], [], []
    for si, (p_te, thr) in enumerate(zip(res["seed_probs"], res["seed_thrs"])):
        per_seed_p1.append(C.compute_p1_metrics(y_all, p_te, thr))
        per_seed_pm.append(C.compute_quasileak_paired_metrics(te_mo, p_te[:n_o], te_mr, p_te[n_o:], thr))
        if res["seed_probs_shuf"]:
            ps = res["seed_probs_shuf"][si]
            per_seed_shuf.append(C.compute_p1_metrics(y_all, ps, thr))

    def agg(lst, key):
        vals = [x[key] for x in lst if x.get(key) is not None]
        if not vals:
            return None, None
        return float(np.mean(vals)), (float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0)

    # Ensemble/mean probability across seeds for document-cluster bootstrap CI
    p_mean = np.mean(np.stack(res["seed_probs"], axis=0), axis=0)
    thr_mean = float(np.mean(res["seed_thrs"]))
    ci_map = {}
    if do_bootstrap:
        def boot_fn(doc_idx):
            # doc_idx indexes into 0..n_o-1 (paired units)
            p_o = p_mean[:n_o][doc_idx]
            p_r = p_mean[n_o:][doc_idx]
            mo_b = [te_mo[i] for i in doc_idx]
            mr_b = [te_mr[i] for i in doc_idx]
            y_b = np.array([m["label"] for m in mo_b] + [m["label"] for m in mr_b], dtype=int)
            p1_b = C.compute_p1_metrics(y_b, np.concatenate([p_o, p_r]), thr_mean, compute_auprc=False)
            pm_b = C.compute_quasileak_paired_metrics(mo_b, p_o, mr_b, p_r, thr_mean)
            return {
                "auroc": p1_b["auroc"],
                "macro_f1": p1_b["macro_f1"],
                "paired_flip": pm_b["paired_flip_acc"],
                "joint_flip_sel": pm_b["joint_flip_selectivity"],
                "unaffected_both_correct": pm_b["unaffected_both_correct"],
            }
        ci_map = C.doc_cluster_bootstrap_ci(dids_o, boot_fn, n_boot=n_boot, seed=boot_seed)

    main_row = {}
    for k in ("auroc", "auprc", "macro_f1", "balanced_acc", "protect_recall", "permit_recall"):
        m, s = agg(per_seed_p1, k)
        main_row[k] = m
        main_row[f"{k}_sd"] = s
    for k, out_k in [
        ("paired_flip_acc", "paired_flip"),
        ("joint_flip_selectivity", "joint_flip_sel"),
        ("unaffected_stability", "stability"),
        ("unaffected_both_correct", "unaffected_both_correct"),
    ]:
        m, s = agg(per_seed_pm, k)
        main_row[out_k] = m
        main_row[f"{out_k}_sd"] = s
    main_row["paraphrase_flip"] = None
    main_row["paraphrase_both_correct"] = None
    main_row["n"] = per_seed_p1[0]["n"]
    main_row["n_pos"] = per_seed_p1[0]["n_pos"]
    main_row["n_neg"] = per_seed_p1[0]["n_neg"]
    main_row["params"] = res["params"]
    main_row["seed_count"] = res["seed_count"]
    main_row["coverage"] = f"{per_seed_p1[0]['n']}/{per_seed_p1[0]['n']} (100%)"
    for ck in ("auroc", "macro_f1", "paired_flip", "joint_flip_sel", "unaffected_both_correct"):
        ci = ci_map.get(ck)
        main_row[f"{ck}_ci_lo"] = ci[0] if ci else None
        main_row[f"{ck}_ci_hi"] = ci[1] if ci else None

    shuf_auc, _ = agg(per_seed_shuf, "auroc") if per_seed_shuf else (None, None)
    shuf_f1, _ = agg(per_seed_shuf, "macro_f1") if per_seed_shuf else (None, None)
    paired_row = {
        "n_changed": per_seed_pm[0]["n_changed"],
        "n_k2h": per_seed_pm[0]["n_k2h"],
        "n_h2k": per_seed_pm[0]["n_h2k"],
        "n_joint_flip_docs": per_seed_pm[0]["n_joint_flip_docs"],
        "n_unchanged": per_seed_pm[0]["n_unchanged"],
        "k2h_paired_acc": agg(per_seed_pm, "k2h_paired_acc")[0],
        "h2k_paired_acc": agg(per_seed_pm, "h2k_paired_acc")[0],
        "nh_delta_pp": agg(per_seed_pm, "nh_delta_pp")[0],
        "np_delta_pp": agg(per_seed_pm, "np_delta_pp")[0],
        "mean_signed_response": agg(per_seed_pm, "mean_signed_response")[0],
        "unaffected_protect_both_correct": agg(per_seed_pm, "unaffected_protect_both_correct")[0],
        "unaffected_permit_both_correct": agg(per_seed_pm, "unaffected_permit_both_correct")[0],
        "permit_false_mask_orig": agg(per_seed_pm, "permit_false_mask_orig")[0],
        "permit_false_mask_reas": agg(per_seed_pm, "permit_false_mask_reas")[0],
        "shuffled_policy_auroc": shuf_auc,
        "shuffled_policy_macro_f1": shuf_f1,
    }
    return main_row, paired_row


def summarize_privasis_candidate(
    res: dict,
    mb: list[dict],
    n_boot: int = 2000,
    boot_seed: int = 18,
    do_bootstrap: bool = True,
    total_expected: int | None = None,
) -> tuple[dict, dict]:
    n_u = len(mb)
    y_u = np.array([m["label"] for m in mb], dtype=int)
    dids_u = [m["doc_id"] for m in mb]

    per_seed_p1, per_seed_p3, per_seed_shuf = [], [], []
    for si, (p_all, thr) in enumerate(zip(res["seed_probs"], res["seed_thrs"])):
        pb = p_all[:n_u]
        ps = p_all[n_u:]
        per_seed_p1.append(C.compute_p1_metrics(y_u, pb, thr))
        per_seed_p3.append(C.compute_privasis_paraphrase_metrics(y_u, pb, ps, thr))
        if res["seed_probs_shuf"]:
            psh = res["seed_probs_shuf"][si][:n_u]
            per_seed_shuf.append(C.compute_p1_metrics(y_u, psh, thr))

    def agg(lst, key):
        vals = [x[key] for x in lst if x.get(key) is not None]
        if not vals:
            return None, None
        return float(np.mean(vals)), (float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0)

    p_mean = np.mean(np.stack(res["seed_probs"], axis=0), axis=0)
    thr_mean = float(np.mean(res["seed_thrs"]))
    ci_map = {}
    if do_bootstrap:
        def boot_fn(idx):
            p1_b = C.compute_p1_metrics(y_u[idx], p_mean[:n_u][idx], thr_mean, compute_auprc=False)
            p3_b = C.compute_privasis_paraphrase_metrics(y_u[idx], p_mean[:n_u][idx], p_mean[n_u:][idx], thr_mean)
            return {
                "auroc": p1_b["auroc"],
                "macro_f1": p1_b["macro_f1"],
                "paraphrase_flip": p3_b["paraphrase_flip_rate"],
                "paraphrase_both_correct": p3_b["paraphrase_both_correct"],
            }
        ci_map = C.doc_cluster_bootstrap_ci(dids_u, boot_fn, n_boot=n_boot, seed=boot_seed)

    main_row = {}
    for k in ("auroc", "auprc", "macro_f1", "balanced_acc", "protect_recall", "permit_recall"):
        m, s = agg(per_seed_p1, k)
        main_row[k] = m
        main_row[f"{k}_sd"] = s
    main_row["paired_flip"] = None
    main_row["joint_flip_sel"] = None
    main_row["paraphrase_flip"], main_row["paraphrase_flip_sd"] = agg(per_seed_p3, "paraphrase_flip_rate")
    main_row["paraphrase_both_correct"], main_row["paraphrase_both_correct_sd"] = agg(per_seed_p3, "paraphrase_both_correct")
    main_row["stability"] = None
    main_row["unaffected_both_correct"] = None
    main_row["n"] = per_seed_p1[0]["n"]
    main_row["n_pos"] = per_seed_p1[0]["n_pos"]
    main_row["n_neg"] = per_seed_p1[0]["n_neg"]
    main_row["params"] = res["params"]
    main_row["seed_count"] = res["seed_count"]
    denom = total_expected if total_expected is not None else n_u
    main_row["coverage"] = f"{n_u}/{denom} ({100.0 * n_u / max(1, denom):.1f}%)"
    for ck in ("auroc", "macro_f1", "paraphrase_flip", "paraphrase_both_correct"):
        ci = ci_map.get(ck)
        main_row[f"{ck}_ci_lo"] = ci[0] if ci else None
        main_row[f"{ck}_ci_hi"] = ci[1] if ci else None

    shuf_auc, _ = agg(per_seed_shuf, "auroc") if per_seed_shuf else (None, None)
    shuf_f1, _ = agg(per_seed_shuf, "macro_f1") if per_seed_shuf else (None, None)
    paired_row = {
        "n_pairs": n_u,
        "mean_abs_prob_diff": agg(per_seed_p3, "mean_abs_prob_diff")[0],
        "shuffled_policy_auroc": shuf_auc,
        "shuffled_policy_macro_f1": shuf_f1,
    }
    return main_row, paired_row


def summarize_single_arm_candidate(
    res: dict, y_te: np.ndarray, dids_te: list[str], n_boot: int = 2000, boot_seed: int = 18
) -> dict:
    per_seed_p1 = [C.compute_p1_metrics(y_te, p, thr) for p, thr in zip(res["seed_probs"], res["seed_thrs"])]
    def agg(k):
        vals = [x[k] for x in per_seed_p1 if x.get(k) is not None]
        return (float(np.mean(vals)), float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0) if vals else (None, None)

    p_mean = np.mean(np.stack(res["seed_probs"], axis=0), axis=0)
    thr_mean = float(np.mean(res["seed_thrs"]))
    ci_map = C.doc_cluster_bootstrap_ci(
        dids_te,
        lambda idx: {k: v for k, v in C.compute_p1_metrics(y_te[idx], p_mean[idx], thr_mean, compute_auprc=False).items() if k in ("auroc", "macro_f1")},
        n_boot=n_boot, seed=boot_seed,
    )
    row = {}
    for k in ("auroc", "auprc", "macro_f1", "balanced_acc", "protect_recall", "permit_recall"):
        row[k], row[f"{k}_sd"] = agg(k)
    row["n"] = per_seed_p1[0]["n"]
    row["n_pos"] = per_seed_p1[0]["n_pos"]
    row["n_neg"] = per_seed_p1[0]["n_neg"]
    row["params"] = res["params"]
    row["seed_count"] = res["seed_count"]
    row["coverage"] = f"{per_seed_p1[0]['n']}/{per_seed_p1[0]['n']} (100%)"
    for ck in ("auroc", "macro_f1"):
        ci = ci_map.get(ck)
        row[f"{ck}_ci_lo"] = ci[0] if ci else None
        row[f"{ck}_ci_hi"] = ci[1] if ci else None
    return row


# ----------------------------------------------------------------------------------------------------------------
# 4. Main E2 Driver
# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w18_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    cfg = dict(manifest["e2_candidates"])
    cfg["seeds"] = manifest["seeds"]
    n_boot = int(manifest["bootstrap_resamples"])
    boot_seed = int(manifest["bootstrap_seed"])
    dev = args.device if torch.cuda.is_available() else "cpu"

    base_data_dir = WS / "reports/week18_data"
    out_dir = Path(args.out_dir) if args.out_dir else base_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = WS / "runs/w18/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = WS / "runs/w18/features"

    split_manifest = json.loads((base_data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    primary_cands = list(cfg["primary_controls"]) + list(cfg["primary_geometries"])
    optional_cands = list(cfg["optional_geometries_locked"])
    all_cands = primary_cands + optional_cands

    cand_rows: list[dict] = []
    paired_rows: list[dict] = []
    diag_rows: list[dict] = []
    e2_details: dict[str, Any] = {
        "selected_layers": {},
        "g3_rank_sweeps": {},
        "shuffle_collisions": {},
        "unseen_family_status": {},
    }

    for bkey in [b.strip() for b in args.backbones.split(",") if b.strip()]:
        # =====================================================================
        # 1. QUASILEAK (Primary: group; Primary panel N0+Q + Optional N1+Q + Unseen-Attr-Family)
        # =====================================================================
        ql_p = feat_dir / f"{bkey}__quasileak.pt"
        if ql_p.exists():
            print(f"[E2/{bkey}] QuasiLeak...", flush=True)
            ql = torch.load(ql_p, map_location="cpu", weights_only=False)
            meta = ql["meta"]
            probe_layers = ql["probe_layers_1idx"]
            q_idx_all = ql["q_indices"].numpy()
            Q_table = ql["Q"].float().numpy()

            tr_o, tr_r, tr_mo, tr_mr = build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, va_mr = build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")

            tr_i = np.concatenate([tr_o, tr_r])
            va_i = np.concatenate([va_o, va_r])
            te_i = np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
            dids_te = [meta[i]["doc_id"] for i in te_i]

            # Shuffle policy indices on held-out test
            te_q_idx = q_idx_all[te_i]
            te_q_shuf_idx, n_coll = make_nonidentity_policy_permutation(te_q_idx, seed=18)
            e2_details["shuffle_collisions"][f"{bkey}__quasileak"] = {"collisions": n_coll, "eligible_n": int(len(te_q_idx))}

            # Select common layer strictly on (train, val) using N0 + Q
            N0_all = ql["N0"].float().numpy()
            Q_tr_layers = Q_table[q_idx_all[tr_i]]
            Q_va_layers = Q_table[q_idx_all[va_i]]
            best_k, l_info = select_common_layer_val(N0_all[tr_i], Q_tr_layers, y_tr, N0_all[va_i], Q_va_layers, y_va, probe_layers, int(cfg["pca_dim"]), dev)
            sel_layer = probe_layers[best_k]
            e2_details["selected_layers"][f"{bkey}__quasileak"] = l_info
            print(f"  [{bkey}/quasileak] Selected common layer L{sel_layer} (val G2 F1={l_info['val_g2_macro_f1_by_layer'][str(sel_layer)]:.4f})", flush=True)

            panels = [("N0_plus_Q", "N0", all_cands)]
            if cfg.get("run_optional_n1_panel"):
                panels.append(("N1_plus_Q_matched", "N1", primary_cands))

            for panel_name, h_key, c_list in panels:
                H_lay = ql[h_key][:, best_k + 1, :].float().numpy()
                Q_lay = Q_table[:, best_k + 1, :]
                res_map, extra = tune_and_run_fixed_split(
                    c_list,
                    H_lay[tr_i], Q_lay[q_idx_all[tr_i]], y_tr,
                    H_lay[va_i], Q_lay[q_idx_all[va_i]], y_va,
                    H_lay[te_i], Q_lay[te_q_idx], y_te,
                    Q_lay[te_q_shuf_idx], dids_te, cfg, dev, run_g3_sweep=(panel_name == "N0_plus_Q"),
                )

                # Save G3 rank sweep metrics
                if extra.get("g3_rank_curve"):
                    sweep_out = {}
                    for r_str, rv in extra["g3_rank_curve"].items():
                        m_r, p_r = summarize_quasileak_candidate(
                            {"seed_probs": rv["seed_probs"], "seed_thrs": rv["seed_thrs"], "seed_probs_shuf": [], "params": rv["params"], "seed_count": len(rv["seed_probs"])},
                            te_mo, te_mr, do_bootstrap=False,
                        )
                        sweep_out[r_str] = {**m_r, "val_macro_f1": rv["val_macro_f1"], "k2h_acc": p_r["k2h_paired_acc"], "h2k_acc": p_r["h2k_paired_acc"]}
                    e2_details["g3_rank_sweeps"][f"{bkey}__quasileak__{panel_name}"] = sweep_out

                # Record metrics & save predictions JSONL
                pred_records = []
                for cname, cres in res_map.items():
                    panel_group = "optional_ext" if cname in optional_cands else "primary"
                    mrow, prow = summarize_quasileak_candidate(cres, te_mo, te_mr, n_boot=n_boot, boot_seed=boot_seed, do_bootstrap=(panel_name == "N0_plus_Q"))
                    cand_rows.append({
                        "backbone": bkey, "dataset": "quasileak", "unit_type": "group",
                        "input_panel": panel_name, "panel_group": panel_group, "layer": sel_layer,
                        "geometry": cname, **mrow,
                    })
                    paired_rows.append({
                        "backbone": bkey, "dataset": "quasileak", "unit_type": "group",
                        "input_panel": panel_name, "slice": "all_test", "layer": sel_layer,
                        "geometry": cname, **prow,
                    })
                    td = cres["transform_diag"]
                    diag_rows.append({
                        "backbone": bkey, "dataset": "quasileak", "input_panel": panel_name, "layer": sel_layer,
                        "candidate": cname,
                        "rank_or_width": cres["best_cfg"].get("rank") or cres["best_cfg"].get("hidden") or "full",
                        "params": cres["params"], "seed_count": cres["seed_count"],
                        "train_epochs_mean": cres["train_epochs_mean"],
                        "orthogonality_err": td.get("orthogonality_err"),
                        "real_vec_equiv_err": td.get("real_vec_hyperplane_equiv_err"),
                        "mean_disp_norm": td.get("mean_disp_norm"),
                        "rel_disp_norm": td.get("rel_disp_norm"),
                        "pairwise_dist_distortion": td.get("pairwise_dist_distortion"),
                        "val_settings": json.dumps(cres["best_cfg"]),
                        "trials_run": cres["trials_run"],
                        "status": "COMPLETE",
                    })
                    if panel_name == "N0_plus_Q":
                        p_mean = np.mean(np.stack(cres["seed_probs"], axis=0), axis=0)
                        thr_m = float(np.mean(cres["seed_thrs"]))
                        for ui, m in enumerate(te_mo + te_mr):
                            pred_records.append({
                                "geometry": cname, "doc_id": m["doc_id"], "unit_id": m["unit_id"],
                                "arm": m["policy_arm"], "label": m["label"],
                                "prob_mean": round(float(p_mean[ui]), 6), "pred": int(p_mean[ui] >= thr_m),
                            })
                if pred_records:
                    C.write_jsonl(pred_dir / f"{bkey}__quasileak__{panel_name}.jsonl", pred_records)

            # Unseen attribute-family 4-fold slice on QuasiLeak (N0 + Q, primary candidates)
            print(f"  [{bkey}/quasileak] Running 4-fold unseen attribute-family slice...", flush=True)
            H_lay = ql["N0"][:, best_k + 1, :].float().numpy()
            Q_lay = Q_table[:, best_k + 1, :]
            afolds = manifest["datasets"]["quasileak"]["unseen_attribute_folds"]
            # Collect held-out predictions across all 4 attribute folds (covers 100% of test units when unseen!)
            uaf_probs_by_cand: dict[str, list[np.ndarray]] = {c: [np.zeros(len(te_i), dtype=np.float64) for _ in range(1 if c in ("CTRL-D", "CTRL-P", "CTRL-CAT") else len(cfg["seeds"]))] for c in primary_cands}
            uaf_thrs_by_cand: dict[str, list[list[float]]] = {c: [] for c in primary_cands}
            uaf_params: dict[str, int] = {}
            tr_attrs = np.array([meta[i]["attr"] for i in tr_i])
            va_attrs = np.array([meta[i]["attr"] for i in va_i])
            te_attrs = np.array([meta[i]["attr"] for i in te_i])

            for f_attrs in afolds:
                fset = set(f_attrs)
                m_tr = np.array([a not in fset for a in tr_attrs], dtype=bool)
                m_va = np.array([a not in fset for a in va_attrs], dtype=bool)
                m_te = np.array([a in fset for a in te_attrs], dtype=bool)
                rmap, _ = tune_and_run_fixed_split(
                    primary_cands,
                    H_lay[tr_i[m_tr]], Q_lay[q_idx_all[tr_i[m_tr]]], y_tr[m_tr],
                    H_lay[va_i[m_va]], Q_lay[q_idx_all[va_i[m_va]]], y_va[m_va],
                    H_lay[te_i[m_te]], Q_lay[q_idx_all[te_i[m_te]]], y_te[m_te],
                    None, [dids_te[j] for j in np.where(m_te)[0]], cfg, dev, run_g3_sweep=False,
                )
                for cname, cres in rmap.items():
                    uaf_params[cname] = cres["params"]
                    for si, sp in enumerate(cres["seed_probs"]):
                        uaf_probs_by_cand[cname][si][m_te] = sp
                    uaf_thrs_by_cand[cname].append(cres["seed_thrs"])

            for cname in primary_cands:
                n_s = len(uaf_probs_by_cand[cname])
                med_thrs = [float(np.median([ft[si] for ft in uaf_thrs_by_cand[cname]])) for si in range(n_s)]
                syn_res = {"seed_probs": uaf_probs_by_cand[cname], "seed_thrs": med_thrs, "seed_probs_shuf": [], "params": uaf_params[cname], "seed_count": n_s}
                mrow, prow = summarize_quasileak_candidate(syn_res, te_mo, te_mr, do_bootstrap=False)
                paired_rows.append({
                    "backbone": bkey, "dataset": "quasileak", "unit_type": "group",
                    "input_panel": "N0_plus_Q", "slice": "unseen_attribute_family_4fold", "layer": sel_layer,
                    "geometry": cname, "auroc": mrow["auroc"], "macro_f1": mrow["macro_f1"],
                    "paired_flip": mrow["paired_flip"], **prow,
                })
            e2_details["unseen_family_status"][f"{bkey}__quasileak"] = "COMPLETE (4-fold leave-2-attributes-out)"

        # =====================================================================
        # 2. PRIVASIS-ZERO (Primary: 5-fold grouped OOF, N0+Q primary + Optional N1+Q)
        # =====================================================================
        pz_p = feat_dir / f"{bkey}__privasis.pt"
        if pz_p.exists():
            print(f"[E2/{bkey}] Privasis-Zero (5-fold OOF)...", flush=True)
            pz = torch.load(pz_p, map_location="cpu", weights_only=False)
            meta = pz["meta"]
            probe_layers = pz["probe_layers_1idx"]
            q_idx_all = pz["q_indices"].numpy()
            Q_table = pz["Q"].float().numpy()

            idx_b, idx_s, mb, ms = build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2arm = np.concatenate([folds_u, folds_u])
            dids_2arm = [m["doc_id"] for m in mb] + [m["doc_id"] for m in ms]

            # Shuffle policy indices within held-out split
            q_2arm_idx = q_idx_all[idx_2arm]
            q_shuf_idx, n_coll = make_nonidentity_policy_permutation(q_2arm_idx, seed=18)
            e2_details["shuffle_collisions"][f"{bkey}__privasis"] = {"collisions": n_coll, "eligible_n": int(len(q_2arm_idx))}

            # Select common layer strictly using outer-fold-0 inner train/val (folds 2,3,4 train / fold 1 val)
            N0_all = pz["N0"].float().numpy()
            tr0 = folds_2arm >= 2
            va0 = folds_2arm == 1
            best_k, l_info = select_common_layer_val(
                N0_all[idx_2arm[tr0]], Q_table[q_2arm_idx[tr0]], y_2arm[tr0],
                N0_all[idx_2arm[va0]], Q_table[q_2arm_idx[va0]], y_2arm[va0],
                probe_layers, int(cfg["pca_dim"]), dev,
            )
            sel_layer = probe_layers[best_k]
            e2_details["selected_layers"][f"{bkey}__privasis"] = l_info
            print(f"  [{bkey}/privasis] Selected common layer L{sel_layer} (inner-val G2 F1={l_info['val_g2_macro_f1_by_layer'][str(sel_layer)]:.4f})", flush=True)

            panels = [("N0_plus_Q", "N0", all_cands)]
            if cfg.get("run_optional_n1_panel"):
                panels.append(("N1_plus_Q_matched", "N1", primary_cands))

            for panel_name, h_key, c_list in panels:
                H_lay = pz[h_key][:, best_k + 1, :].float().numpy()
                Q_lay = Q_table[:, best_k + 1, :]
                res_map, _ = tune_and_run_oof(
                    c_list,
                    H_lay[idx_2arm], Q_lay[q_2arm_idx], y_2arm, folds_2arm,
                    Q_lay[q_shuf_idx], dids_2arm, cfg, dev, n_folds=5, paired_two_arm=True,
                )

                pred_records = []
                n_u = len(mb)
                for cname, cres in res_map.items():
                    panel_group = "optional_ext" if cname in optional_cands else "primary"
                    mrow, prow = summarize_privasis_candidate(cres, mb, n_boot=n_boot, boot_seed=boot_seed, do_bootstrap=(panel_name == "N0_plus_Q"), total_expected=1413)
                    cand_rows.append({
                        "backbone": bkey, "dataset": "privasis", "unit_type": "attribute_occurrence",
                        "input_panel": panel_name, "panel_group": panel_group, "layer": sel_layer,
                        "geometry": cname, **mrow,
                    })
                    paired_rows.append({
                        "backbone": bkey, "dataset": "privasis", "unit_type": "attribute_occurrence",
                        "input_panel": panel_name, "slice": "oof_5fold", "layer": sel_layer,
                        "geometry": cname, **prow,
                    })
                    td = cres["transform_diag"]
                    diag_rows.append({
                        "backbone": bkey, "dataset": "privasis", "input_panel": panel_name, "layer": sel_layer,
                        "candidate": cname,
                        "rank_or_width": cres["best_cfg"].get("rank") or cres["best_cfg"].get("hidden") or "full",
                        "params": cres["params"], "seed_count": cres["seed_count"],
                        "train_epochs_mean": cres["train_epochs_mean"],
                        "orthogonality_err": td.get("orthogonality_err"),
                        "real_vec_equiv_err": td.get("real_vec_hyperplane_equiv_err"),
                        "mean_disp_norm": td.get("mean_disp_norm"),
                        "rel_disp_norm": td.get("rel_disp_norm"),
                        "pairwise_dist_distortion": td.get("pairwise_dist_distortion"),
                        "val_settings": json.dumps(cres["best_cfg"]),
                        "trials_run": cres["trials_run"],
                        "status": "COMPLETE",
                    })
                    if panel_name == "N0_plus_Q":
                        p_mean = np.mean(np.stack(cres["seed_probs"], axis=0), axis=0)
                        thr_m = float(np.mean(cres["seed_thrs"]))
                        for ui, m in enumerate(mb):
                            pred_records.append({
                                "geometry": cname, "doc_id": m["doc_id"], "unit_id": m["unit_id"],
                                "label": m["label"],
                                "prob_base": round(float(p_mean[ui]), 6),
                                "prob_smooth": round(float(p_mean[n_u + ui]), 6),
                                "pred_base": int(p_mean[ui] >= thr_m),
                                "pred_smooth": int(p_mean[n_u + ui] >= thr_m),
                            })
                if pred_records:
                    C.write_jsonl(pred_dir / f"{bkey}__privasis__{panel_name}.jsonl", pred_records)

            # Unseen attribute-family split on Privasis (only if supported in split_manifest)
            pz_uf_stat = split_manifest["privasis"]["unseen_attribute_family_status"]
            e2_details["unseen_family_status"][f"{bkey}__privasis"] = pz_uf_stat
            if pz_uf_stat == "SUPPORTED":
                qual_fams = split_manifest["privasis"]["qualifying_families"]
                print(f"  [{bkey}/privasis] Running unseen attribute-family slice across {qual_fams}...", flush=True)
                H_lay = pz["N0"][:, best_k + 1, :].float().numpy()
                Q_lay = Q_table[:, best_k + 1, :]
                fams_u = np.array([m["attr_family"] for m in mb])
                fams_2 = np.concatenate([fams_u, fams_u])
                qual_mask_u = np.array([f in set(qual_fams) for f in fams_u], dtype=bool)
                n_u = len(mb)

                uf_probs = {c: [np.zeros(2 * n_u, dtype=np.float64) for _ in range(1 if c in ("CTRL-D", "CTRL-P", "CTRL-CAT") else len(cfg["seeds"]))] for c in primary_cands}
                uf_thrs = {c: [] for c in primary_cands}
                uf_params = {}
                for fam in qual_fams:
                    te_m = (fams_2 == fam)
                    # Hold out docs with inner val fold == 0 among non-fam units
                    rem_m = ~te_m
                    va_m = rem_m & (folds_2arm == 0)
                    tr_m = rem_m & (folds_2arm != 0)
                    rmap, _ = tune_and_run_fixed_split(
                        primary_cands,
                        H_lay[idx_2arm[tr_m]], Q_lay[q_2arm_idx[tr_m]], y_2arm[tr_m],
                        H_lay[idx_2arm[va_m]], Q_lay[q_2arm_idx[va_m]], y_2arm[va_m],
                        H_lay[idx_2arm[te_m]], Q_lay[q_2arm_idx[te_m]], y_2arm[te_m],
                        None, [dids_2arm[j] for j in np.where(te_m)[0]], cfg, dev, run_g3_sweep=False,
                    )
                    for cname, cres in rmap.items():
                        uf_params[cname] = cres["params"]
                        for si, sp in enumerate(cres["seed_probs"]):
                            uf_probs[cname][si][te_m] = sp
                        uf_thrs[cname].append(cres["seed_thrs"])

                mb_sub = [mb[i] for i in np.where(qual_mask_u)[0]]
                idx_sub = np.concatenate([np.where(qual_mask_u)[0], n_u + np.where(qual_mask_u)[0]])
                for cname in primary_cands:
                    n_s = len(uf_probs[cname])
                    med_thrs = [float(np.median([ft[si] for ft in uf_thrs[cname]])) for si in range(n_s)]
                    syn_res = {"seed_probs": [p[idx_sub] for p in uf_probs[cname]], "seed_thrs": med_thrs, "seed_probs_shuf": [], "params": uf_params[cname], "seed_count": n_s}
                    mrow, prow = summarize_privasis_candidate(syn_res, mb_sub, do_bootstrap=False)
                    paired_rows.append({
                        "backbone": bkey, "dataset": "privasis", "unit_type": "attribute_occurrence",
                        "input_panel": "N0_plus_Q", "slice": "unseen_attribute_family_qualifying", "layer": sel_layer,
                        "geometry": cname, "auroc": mrow["auroc"], "macro_f1": mrow["macro_f1"],
                        "paraphrase_flip": mrow["paraphrase_flip"], "paraphrase_both_correct": mrow["paraphrase_both_correct"],
                        **prow,
                    })

        # =====================================================================
        # 3. SECONDARY DIAGNOSTICS: PEEP (historical tdev) & REDACBENCH (5-fold OOF)
        # =====================================================================
        peep_p = feat_dir / f"{bkey}__peep.pt"
        if peep_p.exists():
            print(f"[E2/{bkey}] PEEP (secondary historical diagnostic)...", flush=True)
            pp = torch.load(peep_p, map_location="cpu", weights_only=False)
            meta = pp["meta"]
            probe_layers = pp["probe_layers_1idx"]
            q_idx_all = pp["q_indices"].numpy()
            Q_table = pp["Q"].float().numpy()

            tr_i = np.array([i for i, m in enumerate(meta) if m["split"] == "train" and m["valid_all_layouts"]], dtype=np.int64)
            va_i = np.array([i for i, m in enumerate(meta) if m["split"] == "val" and m["valid_all_layouts"]], dtype=np.int64)
            te_i = np.array([i for i, m in enumerate(meta) if m["split"] == "test_historical" and m["valid_all_layouts"]], dtype=np.int64)
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
            dids_te = [meta[i]["doc_id"] for i in te_i]

            N0_all = pp["N0"].float().numpy()
            best_k, l_info = select_common_layer_val(N0_all[tr_i], Q_table[q_idx_all[tr_i]], y_tr, N0_all[va_i], Q_table[q_idx_all[va_i]], y_va, probe_layers, int(cfg["pca_dim"]), dev)
            sel_layer = probe_layers[best_k]
            e2_details["selected_layers"][f"{bkey}__peep"] = l_info

            H_lay = N0_all[:, best_k + 1, :]
            Q_lay = Q_table[:, best_k + 1, :]
            res_map, _ = tune_and_run_fixed_split(
                primary_cands,
                H_lay[tr_i], Q_lay[q_idx_all[tr_i]], y_tr,
                H_lay[va_i], Q_lay[q_idx_all[va_i]], y_va,
                H_lay[te_i], Q_lay[q_idx_all[te_i]], y_te,
                None, dids_te, cfg, dev, run_g3_sweep=False,
            )
            for cname, cres in res_map.items():
                mrow = summarize_single_arm_candidate(cres, y_te, dids_te, n_boot=n_boot, boot_seed=boot_seed)
                cand_rows.append({
                    "backbone": bkey, "dataset": "peep", "unit_type": "span",
                    "input_panel": "N0_plus_Q", "panel_group": "secondary", "layer": sel_layer,
                    "geometry": cname, **mrow,
                })

        rb_p = feat_dir / f"{bkey}__redacbench.pt"
        if rb_p.exists():
            print(f"[E2/{bkey}] RedacBench (secondary 5-fold OOF aligned clauses)...", flush=True)
            rb = torch.load(rb_p, map_location="cpu", weights_only=False)
            meta = rb["meta"]
            probe_layers = rb["probe_layers_1idx"]
            q_idx_all = rb["q_indices"].numpy()
            Q_table = rb["Q"].float().numpy()

            vi = np.array([i for i, m in enumerate(meta) if m["valid_all_layouts"]], dtype=np.int64)
            y_all = np.array([meta[i]["label"] for i in vi], dtype=int)
            folds_all = np.array([meta[i]["fold"] for i in vi], dtype=int)
            dids_all = [meta[i]["doc_id"] for i in vi]
            q_vi = q_idx_all[vi]

            N0_all = rb["N0"].float().numpy()
            tr0 = folds_all >= 2
            va0 = folds_all == 1
            best_k, l_info = select_common_layer_val(
                N0_all[vi[tr0]], Q_table[q_vi[tr0]], y_all[tr0],
                N0_all[vi[va0]], Q_table[q_vi[va0]], y_all[va0],
                probe_layers, int(cfg["pca_dim"]), dev,
            )
            sel_layer = probe_layers[best_k]
            e2_details["selected_layers"][f"{bkey}__redacbench"] = l_info

            H_lay = N0_all[:, best_k + 1, :]
            Q_lay = Q_table[:, best_k + 1, :]
            res_map, _ = tune_and_run_oof(
                primary_cands, H_lay[vi], Q_lay[q_vi], y_all, folds_all,
                None, dids_all, cfg, dev, n_folds=5, paired_two_arm=False,
            )
            for cname, cres in res_map.items():
                mrow = summarize_single_arm_candidate(cres, y_all, dids_all, n_boot=n_boot, boot_seed=boot_seed)
                cand_rows.append({
                    "backbone": bkey, "dataset": "redacbench", "unit_type": "aligned_clause",
                    "input_panel": "N0_plus_Q", "panel_group": "secondary", "layer": sel_layer,
                    "geometry": cname, **mrow,
                })

    write_csv(out_dir / "candidate_metrics.csv", cand_rows)
    write_csv(out_dir / "paired_metrics.csv", paired_rows)
    write_csv(out_dir / "transform_diagnostics.csv", diag_rows)
    (out_dir / "e2_details.json").write_text(json.dumps(e2_details, indent=2), encoding="utf-8")
    print(f"[E2] COMPLETE in {time.time() - t0:.1f}s | cand_rows={len(cand_rows)} paired_rows={len(paired_rows)} diag_rows={len(diag_rows)}", flush=True)


if __name__ == "__main__":
    main()
