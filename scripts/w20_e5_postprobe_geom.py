"""Week 20 Step E5 — Post-Training Fresh Probes, Descriptive Geometry Diagnostics,
Paired Cluster Bootstrap Comparisons (2,000 resamples), and Shard Merging.

Reads per-backbone shards and E5 bundles from runs/w20/bundles/, writes:
  reports/week20_data/headroom_probe_metrics.csv   (merged B1+B2)
  reports/week20_data/geometry_screen_metrics.csv  (merged B1+B2)
  reports/week20_data/combination_metrics.csv      (merged B1+B2)
  reports/week20_data/transfer_metrics.csv         (merged B1+B2)
  reports/week20_data/counterfactual_metrics.csv   (merged B1+B2)
  reports/week20_data/training_curves.csv          (merged B1+B2)
  reports/week20_data/counterfactual_train_manifest.jsonl (merged B1+B2)
  reports/week20_data/posttraining_probe_metrics.csv
  reports/week20_data/geometry_diagnostics.csv
  reports/week20_data/bootstrap_deltas.csv
  reports/week20_data/resource_metrics.csv
  reports/week20_data/e5_plot_data.json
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
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w20_common as C20  # noqa: E402


def read_csv_rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merge_shards(out_dir: Path):
    """Merge per-backbone CSV and JSONL shards into unified Week 20 tables."""
    for base in (
        "headroom_probe_metrics",
        "geometry_screen_metrics",
        "combination_metrics",
        "transfer_metrics",
        "counterfactual_metrics",
        "training_curves",
    ):
        all_rows = []
        for bk in ("B1", "B2"):
            all_rows.extend(read_csv_rows(out_dir / f"{base}_{bk}.csv"))
        if all_rows:
            C19.write_csv(out_dir / f"{base}.csv", all_rows)

    cf_m = []
    for bk in ("B1", "B2"):
        cf_m.extend(C18.load_jsonl(out_dir / f"counterfactual_train_manifest_{bk}.jsonl"))
    if cf_m:
        C18.write_jsonl(out_dir / "counterfactual_train_manifest.jsonl", cf_m)


# ----------------------------------------------------------------------------------------------------------------
# 1. Fresh Post-Training Probes on Frozen Transformed Embeddings (Z, V)
# ----------------------------------------------------------------------------------------------------------------
def run_fresh_post_probes(
    bkey: str, dname: str, arm_id: str,
    Ztr, Vtr, Atr, Mtr, Gtr, y_tr,
    Zva, Vva, Ava, Mva, y_va,
    Zte, Vte, Ate, Mte, Gte, y_te,
    device: str,
) -> list[dict]:
    """Fit identical fresh probes (fixed_cosine, linear_pair, bilinear_pair, matched_mlp, knn_k5)
    strictly on train-only frozen embeddings (Z, V) of width r=8.
    """
    dev = torch.device(device)
    r = Ztr.shape[1]
    rows = []

    ztr_t, vtr_t, atr_t, mtr_t, gtr_t = torch.from_numpy(Ztr).to(dev), torch.from_numpy(Vtr).to(dev), torch.from_numpy(Atr).to(dev), torch.from_numpy(Mtr).to(dev), torch.from_numpy(Gtr.astype(np.float32)).to(dev)
    zva_t, vva_t, ava_t, mva_t = torch.from_numpy(Zva).to(dev), torch.from_numpy(Vva).to(dev), torch.from_numpy(Ava).to(dev), torch.from_numpy(Mva).to(dev)
    zte_t, vte_t, ate_t, mte_t = torch.from_numpy(Zte).to(dev), torch.from_numpy(Vte).to(dev), torch.from_numpy(Ate).to(dev), torch.from_numpy(Mte).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)

    class FreshProbe(nn.Module):
        def __init__(self, kind: str, dim: int):
            super().__init__()
            self.kind = kind
            if kind == "fixed_cosine":
                self.temp = nn.Parameter(torch.tensor(3.0))
            elif kind == "linear_pair":
                self.fc = nn.Linear(2 * dim, 1)
            elif kind == "bilinear_pair":
                self.W = nn.Linear(dim, dim, bias=False)
                self.b = nn.Parameter(torch.tensor(0.0))
            elif kind == "matched_mlp":
                self.net = nn.Sequential(nn.Linear(2 * dim, 16), nn.GELU(), nn.Linear(16, 1))

        def forward(self, z, v, a, m):
            B, M, d = v.shape
            if self.kind == "fixed_cosine":
                zn = F.normalize(z, dim=-1, eps=1e-8)
                vn = F.normalize(v, dim=-1, eps=1e-8)
                rl = (vn * zn.unsqueeze(1)).sum(dim=-1) * self.temp.clamp(0.1, 30.0)
            elif self.kind == "linear_pair":
                x = torch.cat([z.unsqueeze(1).expand(B, M, d), v], dim=-1)
                rl = self.fc(x).squeeze(-1)
            elif self.kind == "bilinear_pair":
                wz = self.W(z)
                rl = (v * wz.unsqueeze(1)).sum(dim=-1) / math.sqrt(d) + self.b
            elif self.kind == "matched_mlp":
                x = torch.cat([z.unsqueeze(1).expand(B, M, d), v], dim=-1)
                rl = self.net(x).squeeze(-1)
            al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
            al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
            s = (al * a).sum(dim=-1)
            return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), rl

    for pkind in ("fixed_cosine", "linear_pair", "bilinear_pair", "matched_mlp"):
        torch.manual_seed(20)
        mod = FreshProbe(pkind, r).to(dev)
        npar = C18.count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-2 if pkind == "fixed_cosine" else 5e-3, weight_decay=1e-4)
        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(20)
        for _ in range(35):
            mod.train()
            perm = rng.permutation(len(Ztr))
            for i in range(0, len(Ztr), 128):
                idx = perm[i : i + 128]
                opt.zero_grad()
                p, rl = mod(ztr_t[idx], vtr_t[idx], atr_t[idx], mtr_t[idx])
                loss = F.binary_cross_entropy(p, ytr_t[idx])
                tgt = gtr_t[idx]
                ht = tgt.sum(dim=-1) > 0
                if ht.any():
                    tn = tgt[ht] / tgt[ht].sum(dim=-1, keepdim=True).clamp_min(1.0)
                    la = F.log_softmax(rl[ht].masked_fill(~mtr_t[idx][ht], -1e9), dim=-1)
                    loss = loss - (tn * la).sum(dim=-1).mean()
                loss.backward()
                opt.step()
            mod.eval()
            with torch.no_grad():
                pva, _ = mod(zva_t, vva_t, ava_t, mva_t)
            thr, f1 = C18.select_threshold_macro_f1(y_va, pva.cpu().numpy())
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    break
        if best_st:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            pte, rte = mod(zte_t, vte_t, ate_t, mte_t)
        p_np, r_np = pte.cpu().numpy(), rte.cpu().numpy()
        m_dec = C18.compute_p1_metrics(y_te, p_np, best_thr)
        m_app = C19.compute_applicability_metrics(r_np, Mte, Gte)
        rows.append({
            "backbone": bkey, "dataset": dname, "projector_arm": arm_id, "latent_dim": r,
            "fresh_probe": pkind, "probe_params": npar, "n": int(len(y_te)),
            "dec_auroc": round(m_dec["auroc"], 6) if m_dec["auroc"] is not None else None,
            "dec_macro_f1": round(m_dec["macro_f1"], 6) if m_dec["macro_f1"] is not None else None,
            "app_auroc": round(m_app["app_auroc"], 6) if m_app.get("app_auroc") is not None else None,
            "app_auprc": round(m_app["app_auprc"], 6) if m_app.get("app_auprc") is not None else None,
            "top1_acc": round(m_app["top1_acc"], 6) if m_app.get("top1_acc") is not None else None,
            "mrr": round(m_app["mrr"], 6) if m_app.get("mrr") is not None else None,
        })

    # Optional kNN (k=5) non-parametric pair probe on normalized concatenated [z, v]
    pos_tr = Mtr & (Gtr > 0.5)
    neg_tr = Mtr & (Gtr <= 0.5) & ((Gtr * Mtr).sum(axis=1, keepdims=True) > 0.5)
    if np.any(pos_tr) and np.any(neg_tr):
        Zn_tr = Ztr / np.maximum(1e-8, np.linalg.norm(Ztr, axis=-1, keepdims=True))
        Vn_tr = Vtr / np.maximum(1e-8, np.linalg.norm(Vtr, axis=-1, keepdims=True))
        Zn_te = Zte / np.maximum(1e-8, np.linalg.norm(Zte, axis=-1, keepdims=True))
        Vn_te = Vte / np.maximum(1e-8, np.linalg.norm(Vte, axis=-1, keepdims=True))

        def make_pair_vecs(Zn, Vn, m_idx):
            ii, jj = np.where(m_idx)
            x = np.concatenate([Zn[ii], Vn[ii, jj]], axis=1)
            return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))

        X_pos = make_pair_vecs(Zn_tr, Vn_tr, pos_tr)
        X_neg = make_pair_vecs(Zn_tr, Vn_tr, neg_tr)
        rng_k = np.random.default_rng(20)
        if len(X_pos) > 1500:
            X_pos = X_pos[rng_k.choice(len(X_pos), 1500, replace=False)]
        if len(X_neg) > 1500:
            X_neg = X_neg[rng_k.choice(len(X_neg), 1500, replace=False)]
        X_ref = np.vstack([X_pos, X_neg]).astype(np.float32)
        y_ref = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.float32)

        rel_knn = np.full(Mte.shape, -1e9, dtype=np.float32)
        ii_te, jj_te = np.where(Mte)
        X_q = np.concatenate([Zn_te[ii_te], Vn_te[ii_te, jj_te]], axis=1).astype(np.float32)
        X_q /= np.maximum(1e-8, np.linalg.norm(X_q, axis=1, keepdims=True))
        # Batched cosine top-5 on GPU
        X_ref_t = torch.from_numpy(X_ref).to(dev)
        y_ref_t = torch.from_numpy(y_ref).to(dev)
        sc_q = []
        with torch.no_grad():
            for i in range(0, len(X_q), 2048):
                sim = torch.from_numpy(X_q[i : i + 2048]).to(dev) @ X_ref_t.T
                topv, topi = torch.topk(sim, k=min(5, len(X_ref)), dim=-1)
                vote = y_ref_t[topi].mean(dim=-1)
                sc_q.append(vote.cpu().numpy())
        rel_knn[ii_te, jj_te] = np.concatenate(sc_q, axis=0)
        m_app_k = C19.compute_applicability_metrics(rel_knn, Mte, Gte)
        # Convert kNN relevance to decision via softmax temp=5.0
        rl_t = torch.from_numpy(rel_knn)
        al_k = F.softmax((rl_t * 5.0).masked_fill(~torch.from_numpy(Mte), -1e9), dim=-1).numpy()
        p_k = np.clip(((al_k * Ate).sum(axis=-1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
        m_dec_k = C18.compute_p1_metrics(y_te, p_k, 0.5)
        rows.append({
            "backbone": bkey, "dataset": dname, "projector_arm": arm_id, "latent_dim": r,
            "fresh_probe": "knn_k5", "probe_params": 0, "n": int(len(y_te)),
            "dec_auroc": round(m_dec_k["auroc"], 6) if m_dec_k["auroc"] is not None else None,
            "dec_macro_f1": round(m_dec_k["macro_f1"], 6) if m_dec_k["macro_f1"] is not None else None,
            "app_auroc": round(m_app_k["app_auroc"], 6) if m_app_k.get("app_auroc") is not None else None,
            "app_auprc": round(m_app_k["app_auprc"], 6) if m_app_k.get("app_auprc") is not None else None,
            "top1_acc": round(m_app_k["top1_acc"], 6) if m_app_k.get("top1_acc") is not None else None,
            "mrr": round(m_app_k["mrr"], 6) if m_app_k.get("mrr") is not None else None,
        })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# 2. Descriptive Geometry Diagnostics + Principal Angles + Plot Data
# ----------------------------------------------------------------------------------------------------------------
def compute_geometry_diagnostics(bkey: str, dname: str, bundle: dict) -> tuple[list[dict], dict]:
    rows = []
    plot_data: dict[str, Any] = {"spectra": {}, "distances": {}, "anchors": {}, "gauss_vars": {}}
    Mte = bundle["Mask_te"]
    Gte = bundle["Gapp_te"]
    ph_basis = bundle.get("ph_basis")
    ph_sc2 = bundle.get("ph_sc2_scale")

    for arm_id, aobj in bundle["arms"].items():
        Z = aobj["Z_te"]
        V = aobj["V_te"]
        rel = aobj["rel_te"]
        # Deduplicate Z and valid V rows so repeated identical units/scopes don't distort covariance
        Zu = np.unique(np.round(Z, 5), axis=0)
        Vu = np.unique(np.round(V[Mte], 5), axis=0) if np.any(Mte) else np.zeros((0, Z.shape[1]), dtype=np.float32)

        hz = C20.compute_repr_health(Zu, prefix="z")
        hv = C20.compute_repr_health(Vu, prefix="v") if len(Vu) >= 2 else {}
        pd = C20.compute_pair_distance_stats(Z, V, Mte, Gte, rel_logits=rel)

        # Subspace principal angles across seeds in ambient coordinate system
        pa_cos_mean = pa_grass = None
        U_seeds = aobj.get("U_h_seeds", [])
        if len(U_seeds) >= 2 and ph_basis is not None and ph_sc2 is not None and aobj["layout"] == "N0":
            inv_sd = (1.0 / np.maximum(1e-6, ph_sc2))[:, None]
            U_ambs = [ph_basis.astype(np.float64) @ (U.astype(np.float64) * inv_sd) for U in U_seeds]
            c_vals, g_vals = [], []
            for i in range(len(U_ambs)):
                for j in range(i + 1, len(U_ambs)):
                    pa = C20.principal_angle_cosines(U_ambs[i], U_ambs[j])
                    c_vals.append(pa["mean_cos"]); g_vals.append(pa["grassmann_proj_dist"])
            pa_cos_mean = round(float(np.mean(c_vals)), 6)
            pa_grass = round(float(np.mean(g_vals)), 6)

        row = {
            "backbone": bkey, "dataset": dname, "arm_id": arm_id, "regime": aobj["regime"], "layout": aobj["layout"],
            "z_eff_rank": hz["z_eff_rank"], "z_off_cov_rms": hz["z_off_cov_rms"],
            "z_var_min": hz["z_var_min"], "z_var_med": hz["z_var_median"], "z_var_max": hz["z_var_max"],
            "z_norm_p50": hz["z_norm_p50"], "z_near_zero": hz["z_near_zero_norm"], "z_nonfinite": hz["z_nonfinite"],
            "z_proj_gauss_err": hz["z_proj_gauss_cf_err"],
            "v_eff_rank": hv.get("v_eff_rank"), "v_off_cov_rms": hv.get("v_off_cov_rms"),
            "v_proj_gauss_err": hv.get("v_proj_gauss_cf_err"),
            "dist_pos_mean": pd["norm_dist_pos_mean"], "dist_neg_mean": pd["norm_dist_neg_mean"],
            "dist_gap": pd["norm_dist_gap"], "cos_pos_mean": pd["cos_pos_mean"], "cos_neg_mean": pd["cos_neg_mean"],
            "seed_subspace_mean_cos": pa_cos_mean, "seed_subspace_grassmann": pa_grass,
        }

        # G2 Anchor / Intersection diagnostics
        anc = aobj.get("anchor_te")
        if anc is not None:
            Zn = Z / np.maximum(1e-8, np.linalg.norm(Z, axis=-1, keepdims=True))
            Vn = V / np.maximum(1e-8, np.linalg.norm(V, axis=-1, keepdims=True))
            Cn = anc / np.maximum(1e-8, np.linalg.norm(anc, axis=-1, keepdims=True))
            d = Vn - Zn[:, None, :]
            d_sq = np.sum(d ** 2, axis=-1)
            seg_len = np.sqrt(d_sq + 1e-8)
            t_raw = np.sum((Cn - Zn[:, None, :]) * d, axis=-1) / (d_sq + 1e-6)
            t_clip = np.clip(t_raw, 0.2, 0.8) if "midpoint" not in arm_id else np.full_like(t_raw, 0.5)
            d_seg = np.sqrt(np.sum((Cn - (Zn[:, None, :] + t_clip[:, :, None] * d)) ** 2, axis=-1) + 1e-8)
            pos_m = Mte & (Gte > 0.5)
            neg_m = Mte & (Gte <= 0.5) & ((Gte * Mte).sum(axis=1, keepdims=True) > 0.5)
            anc_u = np.unique(np.round(anc[Mte], 5), axis=0)
            anc_h = C20.compute_repr_health(anc_u, prefix="a") if len(anc_u) >= 2 else {}
            row.update({
                "g2_seg_len_p50": round(float(np.median(seg_len[Mte])), 6),
                "g2_degen_seg_count": int(np.sum(Mte & (d_sq <= 1e-4))),
                "g2_t_interior_frac": round(float(np.mean((t_raw[pos_m] > 0.2) & (t_raw[pos_m] < 0.8))), 6) if np.any(pos_m) else None,
                "g2_t_p50_pos": round(float(np.median(t_clip[pos_m])), 6) if np.any(pos_m) else None,
                "g2_anc_resid_pos": round(float(np.mean(d_seg[pos_m])), 6) if np.any(pos_m) else None,
                "g2_anc_resid_neg": round(float(np.mean(d_seg[neg_m])), 6) if np.any(neg_m) else None,
                "g2_anc_eff_rank": anc_h.get("a_eff_rank"),
            })
            if arm_id in ("G2_segment", "G2_midpoint", "G2_anchor_ctrl"):
                plot_data["anchors"][arm_id] = {
                    "seg_len_pos": [round(float(x), 4) for x in seg_len[pos_m][:400]],
                    "d_seg_pos": [round(float(x), 4) for x in d_seg[pos_m][:400]],
                    "d_seg_neg": [round(float(x), 4) for x in d_seg[neg_m][:400]],
                    "t_raw_pos": [round(float(x), 4) for x in np.clip(t_raw[pos_m], -0.5, 1.5)[:400]],
                }

        # G3 Gaussian variance diagnostics
        lv = aobj.get("logvar_te")
        if lv is not None:
            var = np.exp(np.clip(lv, -4.0, 4.0))
            v_valid = var[Mte]
            cond_p = np.max(v_valid, axis=-1) / np.maximum(1e-6, np.min(v_valid, axis=-1))
            maha = np.sqrt(np.sum(((Z[:, None, :] - V) ** 2) / var, axis=-1) + 1e-8)
            pos_m = Mte & (Gte > 0.5)
            neg_m = Mte & (Gte <= 0.5) & ((Gte * Mte).sum(axis=1, keepdims=True) > 0.5)
            row.update({
                "g3_var_p10": round(float(np.quantile(v_valid, 0.10)), 6),
                "g3_var_p50": round(float(np.median(v_valid)), 6),
                "g3_var_p90": round(float(np.quantile(v_valid, 0.90)), 6),
                "g3_cond_p50": round(float(np.median(cond_p)), 6),
                "g3_maha_pos_mean": round(float(np.mean(maha[pos_m])), 6) if np.any(pos_m) else None,
                "g3_maha_neg_mean": round(float(np.mean(maha[neg_m])), 6) if np.any(neg_m) else None,
            })
            if arm_id in ("G3_diag_gauss_W", "G3_diag_gauss_A"):
                plot_data["gauss_vars"][arm_id] = [round(float(x), 4) for x in v_valid.reshape(-1)[:1000]]

        rows.append(row)

        # Save spectra and distance distributions for key arms for figures
        if arm_id in ("G0_F3_W", "G0_F3_A", "G1_dist_margin", "G1_infonce", "G2_segment", "G3_diag_gauss_W", "G5_vc", "G6_all", "G8a_ns_all", "C1_G1_plus_G6"):
            plot_data["spectra"][arm_id] = hz["z_eigvals_top8"]
            Zn = Z / np.maximum(1e-8, np.linalg.norm(Z, axis=-1, keepdims=True))
            Vn = V / np.maximum(1e-8, np.linalg.norm(V, axis=-1, keepdims=True))
            dn = np.linalg.norm(Vn - Zn[:, None, :], axis=-1)
            pos_m = Mte & (Gte > 0.5)
            neg_m = Mte & (Gte <= 0.5) & ((Gte * Mte).sum(axis=1, keepdims=True) > 0.5)
            plot_data["distances"][arm_id] = {
                "pos": [round(float(x), 4) for x in dn[pos_m][:500]],
                "neg": [round(float(x), 4) for x in dn[neg_m][:500]],
            }

    return rows, plot_data


# ----------------------------------------------------------------------------------------------------------------
# 3. 2,000-Replicate Paired Cluster Bootstrap Contrasts & Ensemble CIs
# ----------------------------------------------------------------------------------------------------------------
def run_paired_bootstrap(bkey: str, dname: str, bundle: dict, n_boot: int = 2000, seed: int = 20) -> list[dict]:
    preds = bundle["preds"]
    rows = []

    CONTRASTS = [
        ("G0_F3_A", "G0_F3_W"),
        ("G0_F3_W", "G0_N1_logreg"),
        ("G0_F3_W", "G0_P2"),
        ("G1_dist_margin", "G0_F3_A"),
        ("G1_infonce", "G0_F3_A"),
        ("G1_norm_ctrl", "G0_F3_A"),
        ("G2_segment", "G2_anchor_ctrl"),
        ("G2_midpoint", "G2_anchor_ctrl"),
        ("G3_diag_gauss_W", "G3_cap_ctrl_W"),
        ("G3_diag_gauss_W", "G0_F3_W"),
        ("G3_diag_gauss_A", "G0_F3_A"),
        ("G4_rel_disp", "G0_F3_A"),
        ("G5_vc", "G0_F3_W"),
        ("G5_moment", "G0_F3_W"),
        ("G5_rp_gauss", "G0_F3_W"),
        ("G6_all", "G6_bce_aug_ctrl"),
        ("G6_flip", "G6_bce_aug_ctrl"),
        ("G6_inv", "G6_bce_aug_ctrl"),
        ("G6_sel", "G6_bce_aug_ctrl"),
        ("G8a_ns_all", "G0_F3_W"),
        ("G8b_late_fusion", "G0_F3_W"),
        ("G8b_late_fusion", "G0_N1_logreg"),
        ("C1_G1_plus_G6", "C1_ctrl_bce_app"),
        ("C2_G2_plus_G5", "G2_anchor_ctrl"),
        ("C3_G3_plus_G6inv", "G6_bce_aug_ctrl"),
        ("C4_G8a_plus_G1", "C4_ns_all_A"),
    ]

    if dname == "quasileak":
        te_mo, te_mr = bundle["te_mo"], bundle["te_mr"]
        n_o = len(te_mo)
        prof_o = [C19.profile_id(m["doc_id"]) for m in te_mo]
        yo = np.array([m["label"] for m in te_mo], dtype=int)
        yr = np.array([m["label"] for m in te_mr], dtype=int)
        chg = yo != yr
        unc = ~chg

        for ma, mb_n in CONTRASTS:
            if ma not in preds or mb_n not in preds:
                continue
            pa, ta = preds[ma]["probs"], float(preds[ma]["thr"])
            pb, tb = preds[mb_n]["probs"], float(preds[mb_n]["thr"])
            po_a, pr_a = pa[:n_o], pa[n_o:]
            po_b, pr_b = pb[:n_o], pb[n_o:]
            oka = ((po_a >= ta).astype(int) == yo) & ((pr_a >= ta).astype(int) == yr)
            okb = ((po_b >= tb).astype(int) == yo) & ((pr_b >= tb).astype(int) == yr)

            def diff_fn(idx_o, po_a=po_a, pr_a=pr_a, ta=ta, po_b=po_b, pr_b=pr_b, tb=tb, oka=oka, okb=okb):
                yb = np.concatenate([yo[idx_o], yr[idx_o]])
                m1a = C18.compute_p1_metrics(yb, np.concatenate([po_a[idx_o], pr_a[idx_o]]), ta, compute_auprc=False)
                m1b = C18.compute_p1_metrics(yb, np.concatenate([po_b[idx_o], pr_b[idx_o]]), tb, compute_auprc=False)
                cm, um = chg[idx_o], unc[idx_o]
                return {
                    "ens_auroc_a": m1a["auroc"],
                    "delta_auroc": m1a["auroc"] - m1b["auroc"],
                    "delta_macro_f1": m1a["macro_f1"] - m1b["macro_f1"],
                    "delta_paired_flip": float(np.mean(oka[idx_o][cm]) - np.mean(okb[idx_o][cm])) if np.any(cm) else None,
                    "delta_ubc": float(np.mean(oka[idx_o][um]) - np.mean(okb[idx_o][um])) if np.any(um) else None,
                }

            bs = C19.paired_cluster_bootstrap_ci(prof_o, diff_fn, n_boot=n_boot, seed=seed)
            row = {"backbone": bkey, "dataset": dname, "model_a": ma, "model_b": mb_n, "cluster_unit": "profile_id", "n_boot": n_boot, "n": 2 * n_o}
            for k in ("ens_auroc_a", "delta_auroc", "delta_macro_f1", "delta_paired_flip", "delta_ubc"):
                row[k] = round(bs[k]["point"], 6) if bs[k]["point"] is not None else None
                row[f"{k}_ci_lo"] = round(bs[k]["ci_lo"], 6) if bs[k]["ci_lo"] is not None else None
                row[f"{k}_ci_hi"] = round(bs[k]["ci_hi"], 6) if bs[k]["ci_hi"] is not None else None
            rows.append(row)
    else:
        mb = bundle["mb"]
        y_u = bundle["y_u"]
        n_u = len(mb)
        dids = [m["doc_id"] for m in mb]

        for ma, mb_n in CONTRASTS:
            if ma not in preds or mb_n not in preds:
                continue
            pa, ta = preds[ma]["probs"], float(preds[ma]["thr"])
            pb, tb = preds[mb_n]["probs"], float(preds[mb_n]["thr"])

            def diff_fn_pz(idx, pa=pa, ta=ta, pb=pb, tb=tb):
                m1a = C18.compute_p1_metrics(y_u[idx], pa[:n_u][idx], ta, compute_auprc=False)
                m1b = C18.compute_p1_metrics(y_u[idx], pb[:n_u][idx], tb, compute_auprc=False)
                p3a = C18.compute_privasis_paraphrase_metrics(y_u[idx], pa[:n_u][idx], pa[n_u:][idx], ta)
                p3b = C18.compute_privasis_paraphrase_metrics(y_u[idx], pb[:n_u][idx], pb[n_u:][idx], tb)
                return {
                    "ens_auroc_a": m1a["auroc"],
                    "delta_auroc": m1a["auroc"] - m1b["auroc"],
                    "delta_macro_f1": m1a["macro_f1"] - m1b["macro_f1"],
                    "delta_para_flip": p3a["paraphrase_flip_rate"] - p3b["paraphrase_flip_rate"],
                    "delta_para_bc": p3a["paraphrase_both_correct"] - p3b["paraphrase_both_correct"],
                }

            bs = C19.paired_cluster_bootstrap_ci(dids, diff_fn_pz, n_boot=n_boot, seed=seed)
            row = {"backbone": bkey, "dataset": dname, "model_a": ma, "model_b": mb_n, "cluster_unit": "doc_id", "n_boot": n_boot, "n": n_u}
            for k in ("ens_auroc_a", "delta_auroc", "delta_macro_f1", "delta_para_flip", "delta_para_bc"):
                row[k] = round(bs[k]["point"], 6) if bs[k]["point"] is not None else None
                row[f"{k}_ci_lo"] = round(bs[k]["ci_lo"], 6) if bs[k]["ci_lo"] is not None else None
                row[f"{k}_ci_hi"] = round(bs[k]["ci_hi"], 6) if bs[k]["ci_hi"] is not None else None
            rows.append(row)

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / manifest["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir = WS / manifest["runs_dir"] / "bundles"
    feat_dir = WS / manifest["runs_dir"] / "features"

    print("[E5] Merging B1+B2 per-backbone shards...", flush=True)
    merge_shards(out_dir)

    pp_rows, geom_rows, boot_rows, res_rows = [], [], [], []
    all_plot_data: dict[str, Any] = {}

    POST_ARMS = [
        "G0_F3_W", "G0_F3_A", "G1_dist_margin", "G1_infonce", "G2_segment", "G2_midpoint",
        "G3_diag_gauss_W", "G3_diag_gauss_A", "G4_rel_disp", "G5_vc", "G5_moment", "G5_rp_gauss",
        "G6_bce_aug_ctrl", "G6_all", "G8a_ns_all", "C1_G1_plus_G6", "C2_G2_plus_G5", "C3_G3_plus_G6inv", "C4_G8a_plus_G1",
    ]

    for bkey in ("B1", "B2"):
        # Load extraction resource stats
        ex_p = feat_dir / f"extraction_stats_{bkey}.json"
        if ex_p.exists():
            ex = json.loads(ex_p.read_text(encoding="utf-8"))
            for dname, dst in ex.get("datasets", {}).items():
                for stage_k, st_v in dst.items():
                    if isinstance(st_v, dict):
                        res_rows.append({
                            "backbone": bkey, "dataset": dname, "stage": f"extract_{stage_k}",
                            "n_fwd": st_v.get("n_fwd"), "elapsed_sec": st_v.get("sec"),
                            "peak_gpu_mem_gb": ex.get("peak_gpu_mem_gb"),
                            "details": json.dumps({k: v for k, v in st_v.items() if k not in ("n_fwd", "sec")}),
                        })

        for dname in ("quasileak", "privasis"):
            bp = bundles_dir / f"{bkey}__{dname}__e5_bundle.pt"
            if not bp.exists():
                print(f"  [E5] WARNING missing {bp}", flush=True)
                continue
            bundle = torch.load(bp, map_location="cpu", weights_only=False)

            # 1. Original PCA-r8 baseline for post-training probe comparison
            Htr_r, Hva_r, Hte_r = bundle["H_tr_raw"], bundle["H_va_raw"], bundle["H_te_raw"]
            Str_r, Sva_r, Ste_r = bundle["S_tr_raw"], bundle["S_va_raw"], bundle["S_te_raw"]
            r_lat = int(bundle["arms"]["G0_F3_W"]["Z_tr"].shape[1]) if "G0_F3_W" in bundle["arms"] else 8
            # Slice top-r_lat principal components (pad if S has fewer than 8 PCs, e.g. QL has 7)
            def pad_r(X, r_t):
                if X.shape[-1] >= r_t:
                    return X[..., :r_t]
                pad = np.zeros((*X.shape[:-1], r_t - X.shape[-1]), dtype=np.float32)
                return np.concatenate([X, pad], axis=-1)

            pp_rows.extend(run_fresh_post_probes(
                bkey, dname, "ORIG_PCA_r8",
                pad_r(Htr_r, r_lat), pad_r(Str_r, r_lat), bundle["Act_tr"], bundle["Mask_tr"], bundle["Gapp_tr"], bundle["y_tr"],
                pad_r(Hva_r, r_lat), pad_r(Sva_r, r_lat), bundle["Act_va"], bundle["Mask_va"], bundle["y_va"],
                pad_r(Hte_r, r_lat), pad_r(Ste_r, r_lat), bundle["Act_te"], bundle["Mask_te"], bundle["Gapp_te"], bundle["y_te"],
                args.device,
            ))

            for aid in POST_ARMS:
                if aid not in bundle["arms"]:
                    continue
                ao = bundle["arms"][aid]
                pp_rows.extend(run_fresh_post_probes(
                    bkey, dname, aid,
                    ao["Z_tr"], ao["V_tr"], bundle["Act_tr"], bundle["Mask_tr"], bundle["Gapp_tr"], bundle["y_tr"],
                    ao["Z_va"], ao["V_va"], bundle["Act_va"], bundle["Mask_va"], bundle["y_va"],
                    ao["Z_te"], ao["V_te"], bundle["Act_te"], bundle["Mask_te"], bundle["Gapp_te"], bundle["y_te"],
                    args.device,
                ))

            # 2. Descriptive geometry diagnostics
            gr, pdata = compute_geometry_diagnostics(bkey, dname, bundle)
            geom_rows.extend(gr)
            pdata["cf_dists"] = bundle.get("cf_dists", {})
            all_plot_data[f"{bkey}__{dname}"] = pdata

            # 3. 2,000-replicate paired cluster bootstrap
            br = run_paired_bootstrap(bkey, dname, bundle, n_boot=int(manifest["bootstrap_resamples"]), seed=int(manifest["bootstrap_seed"]))
            boot_rows.extend(br)
            print(f"  [E5/{bkey}/{dname}] done | pp={len(pp_rows)} geom={len(geom_rows)} boot={len(boot_rows)}", flush=True)

    C19.write_csv(out_dir / "posttraining_probe_metrics.csv", pp_rows)
    C19.write_csv(out_dir / "geometry_diagnostics.csv", geom_rows)
    C19.write_csv(out_dir / "bootstrap_deltas.csv", boot_rows)
    C19.write_csv(out_dir / "resource_metrics.csv", res_rows)
    C20.write_json(out_dir / "e5_plot_data.json", all_plot_data)
    print(f"[E5] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
