"""Week 20 Steps E2, E3 & E4 — Single-Objective Geometry Screening (G0-G8),
Training-Only Counterfactuals (G6), Transfer Splits, Predeclared Combinations (C1-C4),
and Synthetic Counterfactual Panel Evaluation.

Runs per backbone in parallel on 2x L40S:
  python -u scripts/w20_e3_e4_screen.py --backbone B1 --device cuda:0
  python -u scripts/w20_e3_e4_screen.py --backbone B2 --device cuda:1

Outputs (per-backbone shards merged cleanly into reports/week20_data/):
  geometry_screen_metrics_{bkey}.csv
  combination_metrics_{bkey}.csv
  transfer_metrics_{bkey}.csv
  counterfactual_metrics_{bkey}.csv
  training_curves_{bkey}.csv
  counterfactual_train_manifest_{bkey}.jsonl
  runs/w20/bundles/{bkey}__{dname}__e5_bundle.pt  (frozen projectors, embeddings, predictions, cf dists for E5)
"""
from __future__ import annotations

import argparse
import collections
import copy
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e1_compression as E1_19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w19_e5_shortcuts_cf as E5_19  # noqa: E402
import w20_common as C20  # noqa: E402
import w20_e1_headroom as E1_20  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Training-Only Counterfactual Pair Construction (ZERO test sources!)
# ----------------------------------------------------------------------------------------------------------------
def build_train_cf_pairs(
    dname: str,
    meta: list[dict],
    indices: np.ndarray,
    H_proj: np.ndarray,
    S_proj: np.ndarray,
    S_para_proj: np.ndarray,
    Act: np.ndarray,
    Mask: np.ndarray,
    Gapp: np.ndarray,
    y: np.ndarray,
    seed: int = 20,
    split_label: str = "train",
) -> tuple[dict[str, Any], list[dict]]:
    """Construct verified training/validation-only counterfactual pairs strictly within `indices`.
    Returns:
      cf_bundle: dict containing paired arrays for:
        - flip:  (idx_a, S_b, Act_b, Mask_b, y_a, y_b)
        - inv:   (idx_a, S_b, Act_b, Mask_b, y_a)
        - sel:   (idx_a, S_b, Act_b, Mask_b, y_a)
      manifest_rows: provenance log rows (no raw private text exported).
    """
    rng = np.random.default_rng(seed)
    N = len(indices)
    M = S_proj.shape[1]
    d_k = S_proj.shape[2]
    M_ext = M + 1  # extra slot for irrelevant rule addition

    # Map (doc_id, unit_id) -> list of local positions in indices (to pair orig<->reas or base<->smoothed)
    by_du: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for loc_i, gi in enumerate(indices):
        m = meta[gi]
        by_du[(m["doc_id"], m["unit_id"])].append(loc_i)

    flip_list, inv_list, sel_list = [], [], []
    manifest_rows = []
    counts = collections.Counter()

    # (A) Real paired arms inside train/val (QuasiLeak orig<->reas; Privasis base<->smoothed)
    for (did, uid), locs in sorted(by_du.items()):
        if len(locs) < 2:
            continue
        i0, i1 = locs[0], locs[1]
        if dname == "quasileak":
            if y[i0] != y[i1]:
                # Real verified action flip
                flip_list.append((i0, S_proj[i1], Act[i1], Mask[i1], int(y[i0]), int(y[i1])))
                counts["real_action_flip"] += 1
            else:
                # Real verified unaffected unit while other attributes in policy changed
                sel_list.append((i0, S_proj[i1], Act[i1], Mask[i1], int(y[i0])))
                counts["real_unaffected_other_flip"] += 1
        else:
            # Privasis: real equivalent paraphrase (base <-> smoothed)
            inv_list.append((i0, S_proj[i1], Act[i1], Mask[i1], int(y[i0])))
            counts["real_equiv_paraphrase"] += 1

    # (B) Deterministic synthetic single-action flips on train/val units with uniquely matched explicit rule
    for i in range(N):
        ga = Gapp[i]
        m = Mask[i]
        pos_js = np.where(m & (ga > 0.5))[0]
        if len(pos_js) == 1:
            j = int(pos_js[0])
            a_orig = float(Act[i, j])
            if a_orig in (-1.0, 1.0):
                act_fl = Act[i].copy()
                act_fl[j] = -a_orig
                y_fl = 1 - int(y[i])
                flip_list.append((i, S_proj[i], act_fl, Mask[i], int(y[i]), y_fl))
                counts["synth_single_action_flip"] += 1

        # (C) Deterministic scope-paraphrase invariance (for QuasiLeak + extra Privasis coverage)
        if dname == "quasileak":
            inv_list.append((i, S_para_proj[i], Act[i], Mask[i], int(y[i])))
            counts["synth_equiv_scope_paraphrase"] += 1

    # (D) Irrelevant rule addition (sample a scope vector from another unit's non-matching rule in train/val)
    all_valid_scopes = S_proj[Mask]
    if len(all_valid_scopes) > 0:
        # Subsample up to min(N, 800) deterministic pairs for irrelevant-rule selectivity
        sel_ids = sorted(rng.choice(N, size=min(N, 800), replace=False).tolist())
        for i in sel_ids:
            # Pad to M_ext by adding 1 irrelevant rule with random action in {-1, +1}
            # Choose an irrelevant scope from a non-matching valid slot of another doc
            other_i = (i + 37) % N
            cand_js = np.where(Mask[other_i] & (Gapp[other_i] <= 0.5))[0]
            if len(cand_js) == 0:
                continue
            j_irr = int(cand_js[0])
            s_irr = S_proj[other_i, j_irr]
            s_new = np.zeros((M_ext, d_k), dtype=np.float32)
            a_new = np.zeros(M_ext, dtype=np.float32)
            m_new = np.zeros(M_ext, dtype=bool)
            s_new[:M] = S_proj[i]; a_new[:M] = Act[i]; m_new[:M] = Mask[i]
            s_new[M] = s_irr; a_new[M] = 1.0 if (i % 2 == 0) else -1.0; m_new[M] = True
            sel_list.append((i, s_new, a_new, m_new, int(y[i])))
            counts["synth_irrel_rule_addition"] += 1

    def pad_pack(lst, has_yb=False):
        if not lst:
            return None
        K_n = len(lst)
        idx_a = np.array([x[0] for x in lst], dtype=np.int64)
        Sb = np.zeros((K_n, M_ext, d_k), dtype=np.float32)
        Ab = np.zeros((K_n, M_ext), dtype=np.float32)
        Mb = np.zeros((K_n, M_ext), dtype=bool)
        for ci, x in enumerate(lst):
            L = x[1].shape[0]
            Sb[ci, :L] = x[1]; Ab[ci, :L] = x[2]; Mb[ci, :L] = x[3]
        ya = np.array([x[4] for x in lst], dtype=np.int64)
        d = {"idx_a": idx_a, "S_b": Sb, "Act_b": Ab, "Mask_b": Mb, "y_a": ya}
        if has_yb:
            d["y_b"] = np.array([x[5] for x in lst], dtype=np.int64)
        return d

    for pt, cnt in sorted(counts.items()):
        manifest_rows.append({
            "dataset": dname, "split": split_label, "pair_type": pt,
            "verified_count": int(cnt),
            "provenance": "source_train_val_only_zero_test_overlap",
        })

    return {
        "flip": pad_pack(flip_list, has_yb=True),
        "inv": pad_pack(inv_list, has_yb=False),
        "sel": pad_pack(sel_list, has_yb=False),
        "counts": dict(counts),
        "M_ext": M_ext,
    }, manifest_rows


# ----------------------------------------------------------------------------------------------------------------
# 2. Unified Trainer for G0-G8 & C1-C4 (with Optional Lambda Sweep & Training Curve Logging)
# ----------------------------------------------------------------------------------------------------------------
def train_single_geometry_model(
    arm_id: str,
    Htr, Str, Atr, Mtr, Gtr, y_tr, Uid_tr, Sid_tr,
    Hva, Sva, Ava, Mva, y_va,
    seed: int,
    opt_cfg: dict,
    geo_cfg: dict,
    device: str,
    regime: str,           # 'W', 'A', 'C', 'A+C'
    scorer_type: str,      # 'bilinear', 'bilinear_norm', 'euclid', 'diag_gauss', 'bilinear_cap'
    geo_losses: list[str], # subset of ['g1_dist', 'g1_infonce', 'g2_seg', 'g2_mid', 'g2_floor_only', 'g4_rel', 'g5_vc', 'g5_mom', 'g5_rp', 'g6_flip', 'g6_inv', 'g6_sel']
    lam_geo: float,
    rank: int = 8,
    cf_train: dict | None = None,
    use_cf_bce_aug: bool = False,
    log_curves: bool = False,
) -> tuple[C20.UnifiedFactorizedGeometry, float, float, list[dict]]:
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)

    use_anchor = any(g in geo_losses for g in ("g2_seg", "g2_mid", "g2_floor_only"))
    mod = C20.UnifiedFactorizedGeometry(
        Htr.shape[1], Str.shape[2], rank=rank, scorer_type=scorer_type,
        use_anchor=use_anchor, logvar_clip=tuple(geo_cfg["g3_logvar_clip"]),
    ).to(dev)

    htr_t = torch.from_numpy(Htr).to(dev)
    str_t = torch.from_numpy(Str).to(dev)
    atr_t = torch.from_numpy(Atr).to(dev)
    mtr_t = torch.from_numpy(Mtr).to(dev)
    gtr_t = torch.from_numpy(Gtr.astype(np.float32)).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    uid_t = torch.from_numpy(Uid_tr.astype(np.int64)).to(dev)
    sid_t = torch.from_numpy(Sid_tr.astype(np.int64)).to(dev)

    hva_t = torch.from_numpy(Hva).to(dev)
    sva_t = torch.from_numpy(Sva).to(dev)
    ava_t = torch.from_numpy(Ava).to(dev)
    mva_t = torch.from_numpy(Mva).to(dev)

    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    sw_t = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

    # Fixed random directions for G5 RP-Gaussianity approximation
    rp_rng = np.random.default_rng(2020)
    rp_dirs_np = rp_rng.standard_normal((mod.rank, int(geo_cfg["g5_rp_directions"]))).astype(np.float32)
    rp_dirs_np /= np.maximum(1e-8, np.linalg.norm(rp_dirs_np, axis=0, keepdims=True))
    rp_dirs = torch.from_numpy(rp_dirs_np).to(dev)
    rp_tgrid = torch.tensor(geo_cfg["g5_rp_t_grid"], dtype=torch.float32, device=dev)

    # Pre-move CF training tensors to GPU if needed
    cf_gpu: dict[str, Any] = {}
    if cf_train is not None and (use_cf_bce_aug or any(g.startswith("g6_") for g in geo_losses)):
        for ck in ("flip", "inv", "sel"):
            cb = cf_train.get(ck)
            if cb is not None and len(cb["idx_a"]) > 0:
                cf_gpu[ck] = {
                    "idx_a": torch.from_numpy(cb["idx_a"]).to(dev),
                    "S_b": torch.from_numpy(cb["S_b"]).to(dev),
                    "Act_b": torch.from_numpy(cb["Act_b"]).to(dev),
                    "Mask_b": torch.from_numpy(cb["Mask_b"]).to(dev),
                    "y_a": torch.from_numpy(cb["y_a"].astype(np.float32)).to(dev),
                    "y_b": torch.from_numpy(cb["y_b"].astype(np.float32)).to(dev) if "y_b" in cb else None,
                }

    opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
    bs = int(opt_cfg["batch_size"])
    max_ep = int(opt_cfg["max_epochs"])
    pat = int(opt_cfg["patience"])
    rng = np.random.default_rng(seed)

    best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
    curves: list[dict] = []

    for ep in range(max_ep):
        mod.train()
        perm = rng.permutation(len(Htr))
        ep_dec, ep_app, ep_geo, ep_gn, n_b = 0.0, 0.0, 0.0, 0.0, 0

        for i in range(0, len(Htr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            out = mod.forward_full(htr_t[idx], str_t[idx], atr_t[idx], mtr_t[idx])
            l_dec = (F.binary_cross_entropy(out["prob"], ytr_t[idx], reduction="none") * sw_t[idx]).mean()
            l_app = htr_t.new_tensor(0.0)
            l_geo = htr_t.new_tensor(0.0)

            # Annotated applicability supervision (Regime A or A+C)
            if regime in ("A", "A+C"):
                tgt = gtr_t[idx]
                ht = tgt.sum(dim=-1) > 0
                if ht.any():
                    tn = tgt[ht] / tgt[ht].sum(dim=-1, keepdim=True).clamp_min(1.0)
                    la = F.log_softmax(out["rel_logits"][ht].masked_fill(~mtr_t[idx][ht], -1e9), dim=-1)
                    l_app = -(tn * la).sum(dim=-1).mean()

            # Diagonal Gaussian small logvar regularization
            if scorer_type == "diag_gauss" and out["logvar"] is not None:
                l_geo = l_geo + float(geo_cfg["g3_logvar_reg"]) * (out["logvar"][mtr_t[idx]] ** 2).mean()

            # Geometry objectives
            if "g1_dist" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g1_distance(out["z"], out["v"], mtr_t[idx], gtr_t[idx], margin=float(geo_cfg["g1_margin"]))
            if "g1_infonce" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g1_infonce(out["z"], out["v"], mtr_t[idx], gtr_t[idx], temp=float(geo_cfg["g1_infonce_temp"]))
            if "g2_seg" in geo_losses:
                lg2, _ = C20.loss_g2_intersection(out["z"], out["v"], out["anchor"], mtr_t[idx], gtr_t[idx], margin=float(geo_cfg["g2_margin"]), midpoint=False)
                l_geo = l_geo + lam_geo * lg2
            if "g2_mid" in geo_losses:
                lg2, _ = C20.loss_g2_intersection(out["z"], out["v"], out["anchor"], mtr_t[idx], gtr_t[idx], margin=float(geo_cfg["g2_margin"]), midpoint=True)
                l_geo = l_geo + lam_geo * lg2
            if "g2_floor_only" in geo_losses:
                l_geo = l_geo + float(geo_cfg["g2_var_floor_weight"]) * (
                    C20.loss_var_floor(out["z"]) + C20.loss_var_floor(out["v"][mtr_t[idx]]) + C20.loss_var_floor(out["anchor"][mtr_t[idx]])
                )
            if "g4_rel" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g4_relational_displacement(out["z"], out["v"], mtr_t[idx], gtr_t[idx], sid_t[idx], margin=1.0)
            if "g5_vc" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g5_vc(out["z"], out["v"], mtr_t[idx], uid_t[idx], sid_t[idx], eps=float(geo_cfg["g5_eps"]))
            if "g5_mom" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g5_moment(out["z"], out["v"], mtr_t[idx], uid_t[idx], sid_t[idx])
            if "g5_rp" in geo_losses:
                l_geo = l_geo + lam_geo * C20.loss_g5_rp_gaussianity(out["z"], out["v"], mtr_t[idx], uid_t[idx], sid_t[idx], rp_dirs, rp_tgrid)

            # Counterfactual Regime C: sample mini-batch of CF pairs & apply matched BCE-aug + optional G6 losses
            if cf_gpu:
                cf_bs = 64
                for ck in ("flip", "inv", "sel"):
                    if ck not in cf_gpu:
                        continue
                    cb = cf_gpu[ck]
                    nc = len(cb["idx_a"])
                    cidx = torch.randint(0, nc, (min(cf_bs, nc),), device=dev)
                    ia = cb["idx_a"][cidx]
                    oa = mod.forward_full(htr_t[ia], str_t[ia], atr_t[ia], mtr_t[ia])
                    ob = mod.forward_full(htr_t[ia], cb["S_b"][cidx], cb["Act_b"][cidx], cb["Mask_b"][cidx])
                    yb = cb["y_b"][cidx] if cb["y_b"] is not None else cb["y_a"][cidx]
                    if use_cf_bce_aug:
                        l_dec = l_dec + 0.33 * F.binary_cross_entropy(ob["prob"], yb)
                    sa, sb = oa["s_signed"], ob["s_signed"]
                    if ck == "flip" and "g6_flip" in geo_losses:
                        y_sign = 2.0 * yb - 1.0  # +1 if flipped to PROTECT, -1 if flipped to PERMIT
                        l_geo = l_geo + lam_geo * F.relu(float(geo_cfg["g6_flip_margin"]) - y_sign * (sb - sa)).mean()
                    if ck == "inv" and "g6_inv" in geo_losses:
                        l_geo = l_geo + lam_geo * ((sb - sa) ** 2).mean()
                    if ck == "sel" and "g6_sel" in geo_losses:
                        l_geo = l_geo + lam_geo * ((sb - sa) ** 2).mean()

            loss = l_dec + l_app + l_geo
            if not torch.isfinite(loss):
                break
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(mod.parameters(), float(opt_cfg["grad_clip"])).item())
            opt.step()
            ep_dec += float(l_dec.item()); ep_app += float(l_app.item()); ep_geo += float(l_geo.item()); ep_gn += gn; n_b += 1

        mod.eval()
        with torch.no_grad():
            p_va = mod.forward_full(hva_t, sva_t, ava_t, mva_t)["prob"].cpu().numpy()
        thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
        if log_curves and (ep % 5 == 0 or ep == max_ep - 1):
            curves.append({
                "arm_id": arm_id, "seed": seed, "epoch": ep,
                "loss_dec": round(ep_dec / max(1, n_b), 6),
                "loss_app": round(ep_app / max(1, n_b), 6),
                "loss_geo": round(ep_geo / max(1, n_b), 6),
                "grad_norm": round(ep_gn / max(1, n_b), 4),
                "val_macro_f1": round(f1, 6),
            })
        if f1 > best_f1 + 1e-6:
            best_f1, best_thr = f1, thr
            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= pat:
                break

    if best_st:
        mod.load_state_dict(best_st)
    mod.eval()
    return mod, best_thr, best_f1, curves


def select_lambda_and_train_seeds(
    arm_id: str,
    Htr, Str, Atr, Mtr, Gtr, y_tr, Uid_tr, Sid_tr,
    Hva, Sva, Ava, Mva, y_va,
    Hte, Ste, Ate, Mte,
    seeds: list[int], opt_cfg: dict, geo_cfg: dict, device: str,
    regime: str, scorer_type: str, geo_losses: list[str],
    rank: int = 8, cf_train: dict | None = None, use_cf_bce_aug: bool = False,
    sweep_lambda: bool = True, fixed_lam: float | None = None,
    log_curves: bool = False,
) -> dict[str, Any]:
    dev = torch.device(device)
    if fixed_lam is not None:
        best_lam = fixed_lam
        n_trials = 1
    elif sweep_lambda and geo_losses and geo_losses != ["g2_floor_only"]:
        lgrid = [float(x) for x in geo_cfg["lambda_geo_grid"]]
        best_lam, best_vf1 = lgrid[0], -1.0
        for lam in lgrid:
            _, _, vf1, _ = train_single_geometry_model(
                arm_id, Htr, Str, Atr, Mtr, Gtr, y_tr, Uid_tr, Sid_tr, Hva, Sva, Ava, Mva, y_va,
                seeds[0], opt_cfg, geo_cfg, device, regime, scorer_type, geo_losses, lam,
                rank=rank, cf_train=cf_train, use_cf_bce_aug=use_cf_bce_aug, log_curves=False,
            )
            if vf1 > best_vf1 + 1e-6:
                best_vf1, best_lam = vf1, lam
        n_trials = len(lgrid)
    else:
        best_lam = 0.0
        n_trials = 1

    hte_t, ste_t, ate_t, mte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Ste).to(dev), torch.from_numpy(Ate).to(dev), torch.from_numpy(Mte).to(dev)
    s_probs, s_thrs, s_rels, s_alps, s_mods, s_vf1s, all_curves = [], [], [], [], [], [], []
    n_params = 0
    for si, sd in enumerate(seeds):
        mod, thr, vf1, crv = train_single_geometry_model(
            arm_id, Htr, Str, Atr, Mtr, Gtr, y_tr, Uid_tr, Sid_tr, Hva, Sva, Ava, Mva, y_va,
            sd, opt_cfg, geo_cfg, device, regime, scorer_type, geo_losses, best_lam,
            rank=rank, cf_train=cf_train, use_cf_bce_aug=use_cf_bce_aug, log_curves=(log_curves and si == 0),
        )
        n_params = C18.count_params(mod)
        with torch.no_grad():
            o = mod.forward_full(hte_t, ste_t, ate_t, mte_t)
            s_probs.append(o["prob"].cpu().numpy())
            s_rels.append(o["rel_logits"].cpu().numpy())
            s_alps.append(o["alpha"].cpu().numpy())
        s_thrs.append(thr); s_vf1s.append(vf1); s_mods.append((mod, thr))
        all_curves.extend(crv)

    return {
        "probs": s_probs, "thrs": s_thrs, "rel_logits": s_rels, "alphas": s_alps,
        "mods": s_mods, "params": n_params, "best_lam": best_lam, "val_trials": n_trials,
        "val_macro_f1": float(np.mean(s_vf1s)), "curves": all_curves,
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. Synthetic Counterfactual Evaluation Helper (v2 clean parser + v1 audit row)
# ----------------------------------------------------------------------------------------------------------------
def eval_cf_panel_metrics(
    bkey: str, dname: str, arm_id: str, parser_ver: str,
    sc_A: np.ndarray, sc_B: np.ndarray, pr_A: np.ndarray, pr_B: np.ndarray, thr: float,
    variants_order: list[str],
    rel_A: np.ndarray | None = None, rel_B: np.ndarray | None = None,
    alp_A: np.ndarray | None = None, alp_B: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    vi = {v: i for i, v in enumerate(variants_order)}
    n_docs = sc_A.shape[0]
    pred_A = (pr_A >= thr).astype(int)
    pred_B = (pr_B >= thr).astype(int)

    tgt_ok, unaff_st, unaff_bc, ds_t_l, ds_u_l, did_l = [], [], [], [], [], []
    for v0, v1, tgt, ulbl in [("KH", "HH", "A", 1), ("KK", "HK", "A", 0), ("HK", "HH", "B", 1), ("KK", "KH", "B", 0)]:
        i0, i1 = vi[v0], vi[v1]
        if tgt == "A":
            tgt_ok.append((pred_A[:, i0] == 0) & (pred_A[:, i1] == 1))
            unaff_st.append(pred_B[:, i0] == pred_B[:, i1])
            unaff_bc.append((pred_B[:, i0] == ulbl) & (pred_B[:, i1] == ulbl))
            dt = sc_A[:, i1] - sc_A[:, i0]; du = sc_B[:, i1] - sc_B[:, i0]
        else:
            tgt_ok.append((pred_B[:, i0] == 0) & (pred_B[:, i1] == 1))
            unaff_st.append(pred_A[:, i0] == pred_A[:, i1])
            unaff_bc.append((pred_A[:, i0] == ulbl) & (pred_A[:, i1] == ulbl))
            dt = sc_B[:, i1] - sc_B[:, i0]; du = sc_A[:, i1] - sc_A[:, i0]
        ds_t_l.append(dt); ds_u_l.append(du); did_l.append(dt - du)

    ds_t = np.concatenate(ds_t_l); ds_u = np.concatenate(ds_u_l); did = np.concatenate(did_l)
    iHK, iKH, iHKp, iKHp, iHKi = vi["HK"], vi["KH"], vi["HK_para"], vi["KH_para"], vi["HK_irrel"]
    swap_ok = (pred_A[:, iHK] == 1) & (pred_B[:, iHK] == 0) & (pred_A[:, iKH] == 0) & (pred_B[:, iKH] == 1)
    swap_did = (sc_A[:, iHK] - sc_A[:, iKH]) - (sc_B[:, iHK] - sc_B[:, iKH])

    para_flip = np.concatenate([pred_A[:, iHK] != pred_A[:, iHKp], pred_B[:, iHK] != pred_B[:, iHKp], pred_A[:, iKH] != pred_A[:, iKHp], pred_B[:, iKH] != pred_B[:, iKHp]])
    para_bc = np.concatenate([(pred_A[:, iHK] == 1) & (pred_A[:, iHKp] == 1), (pred_B[:, iHK] == 0) & (pred_B[:, iHKp] == 0), (pred_A[:, iKH] == 0) & (pred_A[:, iKHp] == 0), (pred_B[:, iKH] == 1) & (pred_B[:, iKHp] == 1)])
    para_dp = np.concatenate([np.abs(pr_A[:, iHK] - pr_A[:, iHKp]), np.abs(pr_B[:, iHK] - pr_B[:, iHKp]), np.abs(pr_A[:, iKH] - pr_A[:, iKHp]), np.abs(pr_B[:, iKH] - pr_B[:, iKHp])])

    irrel_st = np.concatenate([pred_A[:, iHK] == pred_A[:, iHKi], pred_B[:, iHK] == pred_B[:, iHKi]])
    irrel_bc = np.concatenate([(pred_A[:, iHK] == 1) & (pred_A[:, iHKi] == 1), (pred_B[:, iHK] == 0) & (pred_B[:, iHKi] == 0)])
    irrel_dp = np.concatenate([np.abs(pr_A[:, iHK] - pr_A[:, iHKi]), np.abs(pr_B[:, iHK] - pr_B[:, iHKi])])

    y_4 = np.concatenate([np.ones(n_docs), np.ones(n_docs), np.ones(n_docs), np.zeros(n_docs), np.zeros(n_docs), np.ones(n_docs), np.zeros(n_docs), np.zeros(n_docs)]).astype(int)
    p_4 = np.concatenate([pr_A[:, vi["HH"]], pr_B[:, vi["HH"]], pr_A[:, iHK], pr_B[:, iHK], pr_A[:, iKH], pr_B[:, iKH], pr_A[:, vi["KK"]], pr_B[:, vi["KK"]]])
    p1_4 = C18.compute_p1_metrics(y_4, p_4, thr)

    # Relevance distribution shift on action flip (HK vs KH) & paraphrase (HK vs HK_para) & irrel rule (HK vs HK_irrel)
    rel_flip_l1 = rel_para_l1 = irrel_new_mass = None
    if alp_A is not None and alp_B is not None:
        # alp_A: [n_docs, V, 3]
        rel_flip_l1 = round(float(0.5 * (np.mean(np.abs(alp_A[:, iHK, :2] - alp_A[:, iKH, :2]).sum(axis=-1)) + np.mean(np.abs(alp_B[:, iHK, :2] - alp_B[:, iKH, :2]).sum(axis=-1)))), 6)
        # Note HK_para reverses rule order (B first, A second), so compare slot 0 of HK vs slot 1 of HK_para
        rel_para_l1 = round(float(0.5 * (np.mean(np.abs(alp_A[:, iHK, 0] - alp_A[:, iHKp, 1]) + np.abs(alp_A[:, iHK, 1] - alp_A[:, iHKp, 0])) + np.mean(np.abs(alp_B[:, iHK, 0] - alp_B[:, iHKp, 1]) + np.abs(alp_B[:, iHK, 1] - alp_B[:, iHKp, 0])))), 6)
        irrel_new_mass = round(float(0.5 * (np.mean(alp_A[:, iHKi, 2]) + np.mean(alp_B[:, iHKi, 2]))), 6)

    row = {
        "backbone": bkey, "dataset": dname, "panel": "synthetic_cf_7var", "parser_version": parser_ver,
        "arm_id": arm_id, "n_docs": n_docs, "n_pairs": 4 * n_docs,
        "auroc_4combo": round(p1_4["auroc"], 6), "macro_f1_4combo": round(p1_4["macro_f1"], 6),
        "targeted_flip_acc": round(float(np.mean(np.concatenate(tgt_ok))), 6),
        "unaffected_stability": round(float(np.mean(np.concatenate(unaff_st))), 6),
        "unaffected_both_correct": round(float(np.mean(np.concatenate(unaff_bc))), 6),
        "action_swap_joint_flip": round(float(np.mean(swap_ok)), 6),
        "paraphrase_flip": round(float(np.mean(para_flip)), 6),
        "paraphrase_both_correct": round(float(np.mean(para_bc)), 6),
        "paraphrase_mean_abs_dp": round(float(np.mean(para_dp)), 6),
        "irrel_stability": round(float(np.mean(irrel_st)), 6),
        "irrel_both_correct": round(float(np.mean(irrel_bc)), 6),
        "irrel_mean_abs_dp": round(float(np.mean(irrel_dp)), 6),
        "mean_ds_target": round(float(np.mean(ds_t)), 6),
        "mean_ds_unaffected": round(float(np.mean(ds_u)), 6),
        "did_mean": round(float(np.mean(did)), 6), "did_sd": round(float(np.std(did)), 6),
        "swap_did_mean": round(float(np.mean(swap_did)), 6),
        "rel_flip_l1": rel_flip_l1, "rel_para_l1": rel_para_l1, "irrel_new_rule_mass": irrel_new_mass,
    }
    dist = {
        "ds_target": [round(float(x), 4) for x in ds_t[:400]],
        "ds_unaffected": [round(float(x), 4) for x in ds_u[:400]],
        "did": [round(float(x), 4) for x in did[:400]],
    }
    return row, dist


# ----------------------------------------------------------------------------------------------------------------
# 4. Main Backbone Screening Runner (E3 + E4 + Transfer + CF + E5 Bundle Export)
# ----------------------------------------------------------------------------------------------------------------
def run_screen_for_backbone(bkey: str, manifest: dict, ws: Path, device: str):
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    h_layers = bcfg["headroom_layers_1idx"]
    l_mid_pos = h_layers.index(prim_mid)
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    geo_cfg = manifest["geometry_screen"]
    rank = int(geo_cfg["primary_rank"])
    c_grid = manifest["headroom_probes"]["logreg_c_grid"]
    ql_unseen_folds = manifest["datasets"]["quasileak"]["unseen_attribute_folds"]
    dev = torch.device(device)

    screen_rows, combo_rows, transfer_rows, cf_rows, curve_rows, cf_train_mf = [], [], [], [], [], []
    bundles_dir = ws / manifest["runs_dir"] / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    # Single-objective geometry arm definitions (matched N0+S k=256 r=8 scaffold unless noted)
    CORE_GEO_SPECS = [
        # (arm_id, regime, control_id, scorer_type, geo_losses, layout, use_cf_aug)
        ("G0_F3_W",         "W",   "SELF",            "bilinear",      [],                  "N0",     False),
        ("G0_F3_A",         "A",   "SELF",            "bilinear",      [],                  "N0",     False),
        ("G1_norm_ctrl",    "A",   "G0_F3_A",         "bilinear_norm", [],                  "N0",     False),
        ("G1_dist_margin",  "A",   "G0_F3_A",         "bilinear",      ["g1_dist"],         "N0",     False),
        ("G1_infonce",      "A",   "G0_F3_A",         "bilinear",      ["g1_infonce"],      "N0",     False),
        ("G2_anchor_ctrl",  "A",   "G0_F3_A",         "bilinear",      ["g2_floor_only"],   "N0",     False),
        ("G2_segment",      "A",   "G2_anchor_ctrl",  "bilinear",      ["g2_seg"],          "N0",     False),
        ("G2_midpoint",     "A",   "G2_anchor_ctrl",  "bilinear",      ["g2_mid"],          "N0",     False),
        ("G3_euclid_W",     "W",   "G0_F3_W",         "euclid",        [],                  "N0",     False),
        ("G3_cap_ctrl_W",   "W",   "G0_F3_W",         "bilinear_cap",  [],                  "N0",     False),
        ("G3_diag_gauss_W", "W",   "G3_cap_ctrl_W",   "diag_gauss",    [],                  "N0",     False),
        ("G3_diag_gauss_A", "A",   "G0_F3_A",         "diag_gauss",    [],                  "N0",     False),
        ("G4_rel_disp",     "A",   "G0_F3_A",         "bilinear",      ["g4_rel"],          "N0",     False),
        ("G5_vc",           "W",   "G0_F3_W",         "bilinear",      ["g5_vc"],           "N0",     False),
        ("G5_moment",       "W",   "G0_F3_W",         "bilinear",      ["g5_mom"],          "N0",     False),
        ("G5_rp_gauss",     "W",   "G0_F3_W",         "bilinear",      ["g5_rp"],           "N0",     False),
        ("G6_bce_aug_ctrl", "C",   "G0_F3_W",         "bilinear",      [],                  "N0",     True),
        ("G6_flip",         "C",   "G6_bce_aug_ctrl", "bilinear",      ["g6_flip"],         "N0",     True),
        ("G6_inv",          "C",   "G6_bce_aug_ctrl", "bilinear",      ["g6_inv"],          "N0",     True),
        ("G6_sel",          "C",   "G6_bce_aug_ctrl", "bilinear",      ["g6_sel"],          "N0",     True),
        ("G6_all",          "C",   "G6_bce_aug_ctrl", "bilinear",      ["g6_flip", "g6_inv", "g6_sel"], "N0", True),
        ("G8a_ns_all",      "W",   "G0_F3_W",         "bilinear",      [],                  "NS_all", False),
    ]

    COMBO_SPECS = [
        # (cid, regime, ctrl_id, scorer_type, geo_losses, layout, use_cf_aug, fixed_lam_key)
        ("C1_ctrl_bce_app", "A+C", "SELF",            "bilinear",   [],                                        "N0",     True,  None),
        ("C1_g1_only",      "A+C", "C1_ctrl_bce_app", "bilinear",   ["g1_dist"],                               "N0",     True,  "G1_dist_margin"),
        ("C1_g6_only",      "A+C", "C1_ctrl_bce_app", "bilinear",   ["g6_flip", "g6_inv", "g6_sel"],           "N0",     True,  "G6_all"),
        ("C1_G1_plus_G6",   "A+C", "C1_ctrl_bce_app", "bilinear",   ["g1_dist", "g6_flip", "g6_inv", "g6_sel"],"N0",     True,  "C1"),
        ("C2_g5_A_only",    "A",   "G2_anchor_ctrl",  "bilinear",   ["g5_vc", "g2_floor_only"],                "N0",     False, "G5_vc"),
        ("C2_G2_plus_G5",   "A",   "G2_anchor_ctrl",  "bilinear",   ["g2_seg", "g5_vc"],                       "N0",     False, "C2"),
        ("C3_g3_C_only",    "C",   "G6_bce_aug_ctrl", "diag_gauss", [],                                        "N0",     True,  None),
        ("C3_G3_plus_G6inv","C",   "G6_bce_aug_ctrl", "diag_gauss", ["g6_inv"],                                "N0",     True,  "G6_inv"),
        ("C4_ns_all_A",     "A",   "G0_F3_A",         "bilinear",   [],                                        "NS_all", False, None),
        ("C4_G8a_plus_G1",  "A",   "C4_ns_all_A",     "bilinear",   ["g1_dist"],                               "NS_all", False, "G1_dist_margin"),
    ]

    for dname in ("quasileak", "privasis"):
        t_ds = time.time()
        w18 = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        rf19 = torch.load(ws / f"runs/w19/rule_features/{bkey}__{dname}__L{prim_mid}_rules.pt", map_location="cpu", weights_only=False)
        ns_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__ns_all.pt", map_location="cpu", weights_only=False)
        ml_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__ml_scopes.pt", map_location="cpu", weights_only=False)
        tok_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__tokens.pt", map_location="cpu", weights_only=False)
        cf_pt = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__cf_panel.pt", map_location="cpu", weights_only=False)

        meta = w18["meta"]
        k_ext = w18["extracted_layers"].index(prim_mid)
        H_n0 = w18["N0"][:, k_ext, :].float().numpy()
        H_n1 = w18["N1"][:, k_ext, :].float().numpy()
        H_ns = ns_obj["NS_all"][:, l_mid_pos, :].float().numpy()
        Q_lay = w18["Q"][:, k_ext, :].float().numpy()
        q_idx = w18["q_indices"].numpy()
        uniq_pols = w18["unique_policies"]
        src_docs = E34_19.load_source_docs_map(ws, dname)

        rt = E34_19.build_policy_rule_tensors(dname, meta, q_idx, rf19, src_docs, enc_mode="independent", include_default_slot=(dname == "privasis"))
        # Build matching scope-paraphrase tensor S_para (variant 1) + unique integer unit_ids and scope_ids
        sc_to_id = ml_obj["scope_to_id"]
        ml_vecs = ml_obj["vecs"][:, l_mid_pos, :].float().numpy()
        S_para_all = np.zeros_like(rt["S_vecs"])
        Sid_all = np.full(rt["mask"].shape, -1, dtype=np.int64)
        pols_19 = rf19["policies"]
        for i, m in enumerate(meta):
            pid = int(q_idx[i])
            rmeta = pols_19[pid]["rules_meta"]
            for j, rm in enumerate(rmeta):
                st = rm["scope_text"]
                Sid_all[i, j] = sc_to_id.get(st, j)
                sp1 = C20.make_scope_paraphrase(st, dname, 1)
                S_para_all[i, j] = ml_vecs[sc_to_id[sp1]] if sp1 in sc_to_id else rt["S_vecs"][i, j]
            if dname == "privasis":
                nr = len(rmeta)
                Sid_all[i, nr] = sc_to_id[E34_19.DEFAULT_SCOPE_TEXT]
                sp1 = C20.make_scope_paraphrase(E34_19.DEFAULT_SCOPE_TEXT, dname, 1)
                S_para_all[i, nr] = ml_vecs[sc_to_id[sp1]]

        # Unique integer unit ID per (doc_id, unit_id)
        du_map: dict[tuple[str, str], int] = {}
        Uid_all = np.zeros(len(meta), dtype=np.int64)
        for i, m in enumerate(meta):
            kdu = (m["doc_id"], m["unit_id"])
            if kdu not in du_map:
                du_map[kdu] = len(du_map)
            Uid_all[i] = du_map[kdu]

        # Surface stats (W20 v2 fixed!)
        surf_v2 = np.stack([C20.extract_policy_surface_stats_v2(dname, p, is_bulleted=("\n" in p)) for p in uniq_pols], axis=0)

        # Store bundle for E5 (post-training probes, geometry diagnostics, bootstrap deltas)
        e5_bundle: dict[str, Any] = {
            "backbone": bkey, "dataset": dname, "layer": prim_mid,
            "arms": {}, "cf_dists": {}, "preds": {},
        }

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
            n_o = len(te_mo)

            ph = C19.FlexibleProjector("pca", 256, seed=20).fit(H_n0[tr_i])
            pns = C19.FlexibleProjector("pca", 256, seed=20).fit(H_ns[tr_i])
            pq = C19.FlexibleProjector("pca", 256, seed=20).fit(C20.dedup_rows_fast(Q_lay[q_idx[tr_i]], q_idx[tr_i]), dedup=False)
            pr = C19.FlexibleProjector("pca", 256, seed=20).fit(C20.dedup_rows_fast(rt["R_vecs"][tr_i][rt["mask"][tr_i]]), dedup=False)
            ps = C19.FlexibleProjector("pca", 256, seed=20).fit(C20.dedup_rows_fast(rt["S_vecs"][tr_i][rt["mask"][tr_i]], Sid_all[tr_i][rt["mask"][tr_i]]), dedup=False)
            ph64 = C19.FlexibleProjector("pca", 64, seed=20).fit(H_n0[tr_i])
            pq64 = C19.FlexibleProjector("pca", 64, seed=20).fit(C20.dedup_rows_fast(Q_lay[q_idx[tr_i]], q_idx[tr_i]), dedup=False)

            Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
            HNtr, HNva, HNte = pns.transform(H_ns[tr_i]), pns.transform(H_ns[va_i]), pns.transform(H_ns[te_i])
            kmq = min(ph.d_out, pq.d_out)
            Qtr, Qva, Qte = pq.transform(Q_lay[q_idx[tr_i]])[:, :kmq], pq.transform(Q_lay[q_idx[va_i]])[:, :kmq], pq.transform(Q_lay[q_idx[te_i]])[:, :kmq]
            Rtr, Rva, Rte = E34_19.project_3d(pr, rt["R_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(pr, rt["R_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(pr, rt["R_vecs"][te_i], rt["mask"][te_i])
            Str, Sva, Ste = E34_19.project_3d(ps, rt["S_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(ps, rt["S_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(ps, rt["S_vecs"][te_i], rt["mask"][te_i])
            Sp_tr = E34_19.project_3d(ps, S_para_all[tr_i], rt["mask"][tr_i])

            # Build training-only & validation-only CF pairs (ZERO test sources!)
            cf_tr, mf_tr = build_train_cf_pairs(dname, meta, tr_i, Htr, Str, Sp_tr, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, seed=20, split_label="train")
            cf_train_mf.extend([{"backbone": bkey, **r} for r in mf_tr])

            def eval_ql_full(arm_id, reg, ctrl, cfg_str, r_val, sp, st, npar, rlist=None, lam=0.0, vtrials=1, is_ora=False, k_lbl="256", extra=None):
                m_all = E1_19.eval_quasileak_probs(sp, st, te_mo, te_mr, do_boot=False)
                p_ens = np.mean(np.stack(sp, axis=0), axis=0)
                t_ens = float(np.mean(st))
                det = E5_19.eval_detailed_ql(p_ens, t_ens, te_mo, te_mr)
                app = {}
                if rlist is not None:
                    rm = np.mean(np.stack(rlist, axis=0), axis=0) if isinstance(rlist, list) else rlist
                    app = C19.compute_applicability_metrics(rm, rt["mask"][te_i], rt["gold_app"][te_i])
                row = {
                    "backbone": bkey, "dataset": dname, "arm_id": arm_id, "regime": reg, "control_id": ctrl,
                    "config": cfg_str, "k_dim": k_lbl, "rank": r_val, "params": npar, "lambda_geo": lam,
                    "val_trials": vtrials, "is_oracle": is_ora, "status": "COMPLETED",
                    "auroc": m_all["auroc"], "auroc_sd": m_all["auroc_sd"], "ens_auroc": det["auroc"],
                    "auprc": m_all["auprc"], "macro_f1": m_all["macro_f1"], "macro_f1_sd": m_all["macro_f1_sd"],
                    "ens_macro_f1": det["macro_f1"], "protect_recall": det["protect_recall"], "permit_recall": det["permit_recall"],
                    "false_mask_permit": det["false_mask_rate_permit"],
                    "wp_auroc_macro": det["within_policy_auroc_macro"], "bal_auroc": det["balanced_auroc"],
                    "paired_flip": m_all["paired_flip"], "paired_flip_sd": m_all["paired_flip_sd"], "ens_paired_flip": det["paired_flip"],
                    "k2h_acc": det["keep_to_hide_acc"], "h2k_acc": det["hide_to_keep_acc"], "joint_flip_sel": det["joint_flip_sel"],
                    "stability": det["stability"], "unaff_bc": m_all["unaffected_both_correct"], "ens_unaff_bc": det["unaffected_both_correct"],
                    "ubc_protect": det["ubc_true_protect"], "ubc_permit": det["ubc_true_permit"],
                    "strict_hk_auroc": det["strict_hk_auroc"], "strict_hk_f1": det["strict_hk_macro_f1"],
                    "app_auroc": app.get("app_auroc"), "app_auprc": app.get("app_auprc"),
                    "top1_acc": app.get("top1_acc"), "recall_at_3": app.get("recall_at_3"), "mrr": app.get("mrr"),
                    "n": det["n"], "per_seed_auroc": [round(float(C18.compute_p1_metrics(y_te, p, t, compute_auprc=False)["auroc"]), 6) for p, t in zip(sp, st)],
                }
                if extra:
                    row.update(extra)
                e5_bundle["preds"][arm_id] = {"probs": p_ens.astype(np.float32), "thr": t_ens, "seed_probs": [p.astype(np.float32) for p in sp], "seed_thrs": st}
                return row

            # ---- G0 Non-Factorized Baselines & Controls ----
            _, p_n1, t_n1, info_n1 = C19.fit_predict_logreg_gpu(H_n1[tr_i], y_tr, H_n1[va_i], y_va, H_n1[te_i], c_grid, device=device, return_weights=True)
            _, p_cp, t_cp, info_cp = C19.fit_predict_logreg_gpu(Qtr, y_tr, Qva, y_va, Qte, c_grid, device=device, return_weights=True)
            _, p_cd, t_cd, _ = C19.fit_predict_logreg_gpu(Htr, y_tr, Hva, y_va, Hte, c_grid, device=device)
            _, p_sf, t_sf, _ = C19.fit_predict_logreg_gpu(surf_v2[q_idx[tr_i]], y_tr, surf_v2[q_idx[va_i]], y_va, surf_v2[q_idx[te_i]], [1e-2, 1e-1, 1.0, 10.0], device=device)
            screen_rows.append(eval_ql_full("G0_N1_logreg", "W", "SELF", "N1_full_logreg", 0, [p_n1], [t_n1], info_n1["n_params"], k_lbl="full"))
            screen_rows.append(eval_ql_full("G0_CTRL_P", "W", "SELF", "Q_only_logreg", 0, [p_cp], [t_cp], info_cp["n_params"]))
            screen_rows.append(eval_ql_full("G0_CTRL_D", "W", "SELF", "N0_only_logreg", 0, [p_cd], [t_cd], Htr.shape[1] + 1))
            screen_rows.append(eval_ql_full("G0_CTRL_PRIOR_surface_v2", "W", "SELF", "surface_stats_v2_logreg", 0, [p_sf], [t_sf], 9, k_lbl="8"))

            # G0_G3_k64, G0_G3_k256, G0_CTRL_MLP, G0_P2, G0_F1, G0_F2, G0_F3_direct
            sp_g3_64, st_g3_64, np_g3_64 = E1_19.fit_eval_cand_fixed("G3", ph64.transform(H_n0[tr_i]), pq64.transform(Q_lay[q_idx[tr_i]]), y_tr, ph64.transform(H_n0[va_i]), pq64.transform(Q_lay[q_idx[va_i]]), y_va, ph64.transform(H_n0[te_i]), pq64.transform(Q_lay[q_idx[te_i]]), seeds, opt_cfg, device, rank=rank)
            screen_rows.append(eval_ql_full("G0_G3_k64", "W", "SELF", "G3_whole_policy_k64", rank, sp_g3_64, st_g3_64, np_g3_64, k_lbl="64"))
            sp_g3, st_g3, np_g3 = E1_19.fit_eval_cand_fixed("G3", Htr[:, :kmq], Qtr, y_tr, Hva[:, :kmq], Qva, y_va, Hte[:, :kmq], Qte, seeds, opt_cfg, device, rank=rank)
            screen_rows.append(eval_ql_full("G0_G3_k256", "W", "SELF", "G3_whole_policy_k256", rank, sp_g3, st_g3, np_g3))
            sp_mlp, st_mlp, np_mlp = E1_19.fit_eval_cand_fixed("CTRL-MLP", Htr[:, :kmq], Qtr, y_tr, Hva[:, :kmq], Qva, y_va, Hte[:, :kmq], Qte, seeds, opt_cfg, device, hidden=128)
            screen_rows.append(eval_ql_full("G0_CTRL_MLP", "W", "SELF", "MLP_whole_policy_k256", 128, sp_mlp, st_mlp, np_mlp))

            p2_ps, p2_ts, p2_ms, p2_rels = [], [], [], []
            for sd in seeds:
                m2, t2, np_p2 = E5_19.fit_single_p2_model(Htr, Rtr, rt["mask"][tr_i], y_tr, Hva, Rva, rt["mask"][va_i], y_va, sd, opt_cfg, device, rank=rank)
                with torch.no_grad():
                    s_te, _, rel_te, _ = m2.forward_with_details(torch.from_numpy(Hte).to(dev), torch.from_numpy(Rte).to(dev), torch.from_numpy(rt["mask"][te_i]).to(dev))
                    p2_ps.append(torch.sigmoid(s_te).cpu().numpy()); p2_rels.append(rel_te.cpu().numpy())
                p2_ts.append(t2); p2_ms.append((m2, t2))
            screen_rows.append(eval_ql_full("G0_P2", "W", "SELF", "P2_rule_set_k256", rank, p2_ps, p2_ts, np_p2, rlist=p2_rels))

            sp_f1, st_f1, np_f1, rel_f1, _ = E34_19.train_eval_f3(Htr, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte, Ste, rt["act_parsed"][te_i], rt["mask"][te_i], seeds, opt_cfg, device, mode="uniform", rank=rank)
            screen_rows.append(eval_ql_full("G0_F1_uniform", "W", "SELF", "F1_uniform_x_text_act", 0, sp_f1, st_f1, np_f1, rlist=rel_f1))
            dm_c = min(Htr.shape[1], Str.shape[2])
            sp_f2, st_f2, np_f2, rel_f2, _ = E34_19.train_eval_f3(Htr[:, :dm_c], Str[:, :, :dm_c], rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva[:, :dm_c], Sva[:, :, :dm_c], rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte[:, :dm_c], Ste[:, :, :dm_c], rt["act_parsed"][te_i], rt["mask"][te_i], seeds, opt_cfg, device, mode="cosine", rank=rank)
            screen_rows.append(eval_ql_full("G0_F2_cosine", "W", "SELF", "F2_cosine_x_text_act", 0, sp_f2, st_f2, np_f2, rlist=rel_f2))
            sp_f3d, st_f3d, np_f3d, rel_f3d, _ = E34_19.train_eval_f3(Htr, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte, Ste, rt["act_parsed"][te_i], rt["mask"][te_i], seeds, opt_cfg, device, mode="learned", rank=rank, direct_app_tr=rt["gold_app"][tr_i])
            screen_rows.append(eval_ql_full("G0_F3_direct", "A", "G0_F3_A", "F3_direct_L_app_only", rank, sp_f3d, st_f3d, np_f3d, rlist=rel_f3d))

            # Separate Oracle diagnostics
            ga_te = rt["gold_app"][te_i]
            ga_w = ga_te / np.maximum(1e-8, ga_te.sum(axis=1, keepdims=True))
            p_o1 = np.clip(((ga_w * rt["act_parsed"][te_i]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
            screen_rows.append(eval_ql_full("O1_oracle_ge05", "ORACLE", "NONE", "gold_rule_x_text_act_ge05", 0, [p_o1], [0.5], 0, rlist=ga_te, is_ora=True))
            screen_rows.append(eval_ql_full("O1_oracle_gt05", "ORACLE", "NONE", "gold_rule_x_text_act_gt05", 0, [p_o1], [0.5 + 1e-4], 0, rlist=ga_te, is_ora=True))

            # ---- Core Single-Objective Geometry Arms (G0_F3_W/A, G1-G6, G8a) ----
            fitted_geo: dict[str, dict] = {}
            best_lams: dict[str, float] = {}
            for arm_id, reg, ctrl_id, stype, glosses, lay, use_aug in CORE_GEO_SPECS:
                Htr_u, Hva_u, Hte_u = (HNtr, HNva, HNte) if lay == "NS_all" else (Htr, Hva, Hte)
                res = select_lambda_and_train_seeds(
                    arm_id, Htr_u, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, Uid_all[tr_i], Sid_all[tr_i],
                    Hva_u, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va,
                    Hte_u, Ste, rt["act_parsed"][te_i], rt["mask"][te_i],
                    seeds, opt_cfg, geo_cfg, device, reg, stype, glosses, rank=rank,
                    cf_train=cf_tr if (use_aug or any(g.startswith("g6_") for g in glosses)) else None,
                    use_cf_bce_aug=use_aug, sweep_lambda=True, log_curves=True,
                )
                fitted_geo[arm_id] = res
                best_lams[arm_id] = res["best_lam"]
                curve_rows.extend([{"backbone": bkey, "dataset": dname, **c} for c in res["curves"]])
                screen_rows.append(eval_ql_full(arm_id, reg, ctrl_id, f"{lay}__{stype}__{'+'.join(glosses) if glosses else 'none'}", rank, res["probs"], res["thrs"], res["params"], rlist=res["rel_logits"], lam=res["best_lam"], vtrials=res["val_trials"]))

                # Save seed-0 embeddings & all-seed U_h weights into E5 bundle for core arms
                m0 = res["mods"][0][0]
                with torch.no_grad():
                    o_tr = m0.forward_full(torch.from_numpy(Htr_u).to(dev), torch.from_numpy(Str).to(dev), torch.from_numpy(rt["act_parsed"][tr_i]).to(dev), torch.from_numpy(rt["mask"][tr_i]).to(dev))
                    o_va = m0.forward_full(torch.from_numpy(Hva_u).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(rt["act_parsed"][va_i]).to(dev), torch.from_numpy(rt["mask"][va_i]).to(dev))
                    o_te = m0.forward_full(torch.from_numpy(Hte_u).to(dev), torch.from_numpy(Ste).to(dev), torch.from_numpy(rt["act_parsed"][te_i]).to(dev), torch.from_numpy(rt["mask"][te_i]).to(dev))
                e5_bundle["arms"][arm_id] = {
                    "regime": reg, "layout": lay, "scorer_type": stype, "geo_losses": glosses,
                    "Z_tr": o_tr["z"].cpu().numpy().astype(np.float32), "V_tr": o_tr["v"].cpu().numpy().astype(np.float32),
                    "Z_va": o_va["z"].cpu().numpy().astype(np.float32), "V_va": o_va["v"].cpu().numpy().astype(np.float32),
                    "Z_te": o_te["z"].cpu().numpy().astype(np.float32), "V_te": o_te["v"].cpu().numpy().astype(np.float32),
                    "rel_te": o_te["rel_logits"].cpu().numpy().astype(np.float32),
                    "anchor_te": o_te["anchor"].cpu().numpy().astype(np.float32) if o_te["anchor"] is not None else None,
                    "logvar_te": o_te["logvar"].cpu().numpy().astype(np.float32) if o_te["logvar"] is not None else None,
                    "U_h_seeds": [m.U_h.weight.detach().cpu().numpy().T.astype(np.float32) for m, _ in res["mods"]],
                    "prob_te": np.mean(np.stack(res["probs"], axis=0), axis=0).astype(np.float32),
                    "thr_te": float(np.mean(res["thrs"])),
                }

            # ---- G8b Late Fusion (N1 + F3) & G8c (P2 + F3) ----
            # Validation predictions for beta selection
            _, p_n1_va, _, _ = C19.fit_predict_logreg_gpu(H_n1[tr_i], y_tr, H_n1[va_i], y_va, H_n1[va_i], c_grid, device=device)
            with torch.no_grad():
                p_f3_va = np.mean([m.forward_full(torch.from_numpy(Hva).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(rt["act_parsed"][va_i]).to(dev), torch.from_numpy(rt["mask"][va_i]).to(dev))["prob"].cpu().numpy() for m, _ in fitted_geo["G0_F3_W"]["mods"]], axis=0)
                p_p2_va = np.mean([torch.sigmoid(m(torch.from_numpy(Hva).to(dev), torch.from_numpy(Rva).to(dev), torch.from_numpy(rt["mask"][va_i]).to(dev))).cpu().numpy() for m, _ in p2_ms], axis=0)
            p_f3_te = np.mean(np.stack(fitted_geo["G0_F3_W"]["probs"], axis=0), axis=0)
            p_p2_te = np.mean(np.stack(p2_ps, axis=0), axis=0)
            print(f"  [E3/E4/{bkey}/{dname}] core 22 geo arms done ({time.time() - t_ds:.1f}s)", flush=True)

            for fname, p_a_va, p_a_te, p_b_va, p_b_te, npar_f in [
                ("G8b_late_fusion", p_n1_va, p_n1, p_f3_va, p_f3_te, info_n1["n_params"] + fitted_geo["G0_F3_W"]["params"]),
                ("G8c_p2_f3_fusion", p_p2_va, p_p2_te, p_f3_va, p_f3_te, np_p2 + fitted_geo["G0_F3_W"]["params"]),
            ]:
                best_b, best_f1_b, best_t_b = 0.5, -1.0, 0.5
                for beta in geo_cfg["g8b_betas"]:
                    pv = beta * p_a_va + (1.0 - beta) * p_b_va
                    tv, fv = C18.select_threshold_macro_f1(y_va, pv)
                    if fv > best_f1_b + 1e-6:
                        best_f1_b, best_b, best_t_b = fv, float(beta), tv
                pt_best = best_b * p_a_te + (1.0 - best_b) * p_b_te
                screen_rows.append(eval_ql_full(fname, "W", "G0_F3_W", f"beta={best_b}", 0, [pt_best], [best_t_b], npar_f, vtrials=len(geo_cfg["g8b_betas"])))
                if fname == "G8b_late_fusion":
                    t50, _ = C18.select_threshold_macro_f1(y_va, 0.5 * p_a_va + 0.5 * p_b_va)
                    screen_rows.append(eval_ql_full("G8b_fixed_0_5_ctrl", "W", "G0_F3_W", "beta=0.5_fixed", 0, [0.5 * p_a_te + 0.5 * p_b_te], [t50], npar_f))

            # ---- G7 Token-level Alignment / Optimal Transport (PCA-64 tokens) ----
            du_to_row = tok_obj["du_to_row"]; sc_to_row = tok_obj["scope_to_row"]
            u_toks_raw = tok_obj["unit_toks"].float().numpy(); u_lens = tok_obj["unit_lens"].numpy()
            s_toks_raw = tok_obj["scope_toks"].float().numpy(); s_lens = tok_obj["scope_lens"].numpy()
            parsed_pols = [C19.parse_quasileak_policy_rules(p) for p in uniq_pols]
            tr_ur = sorted(set(du_to_row[(meta[i]["doc_id"], meta[i]["unit_id"])] for i in tr_i))
            ut_fit = np.concatenate([u_toks_raw[r, : u_lens[r]] for r in tr_ur if u_lens[r] > 0], axis=0)
            tr_sr = sorted(set(sc_to_row[rl["scope_text"]] for i in tr_i for rl in parsed_pols[int(q_idx[i])]["rules"]))
            st_fit = np.concatenate([s_toks_raw[r, : s_lens[r]] for r in tr_sr if s_lens[r] > 0], axis=0)
            pu_t = C19.FlexibleProjector("pca", 64, seed=20).fit(ut_fit)
            ps_t = C19.FlexibleProjector("pca", 64, seed=20).fit(C20.dedup_rows_fast(st_fit), dedup=False)

            def gather_ql_toks(idxs):
                Ns, Tu, Ts, M = len(idxs), u_toks_raw.shape[1], s_toks_raw.shape[1], rt["M"]
                Uo, UMo = np.zeros((Ns, Tu, pu_t.d_out), dtype=np.float32), np.zeros((Ns, Tu), dtype=bool)
                So, SMo = np.zeros((Ns, M, Ts, ps_t.d_out), dtype=np.float32), np.zeros((Ns, M, Ts), dtype=bool)
                stab = np.zeros((len(s_toks_raw), Ts, ps_t.d_out), dtype=np.float32)
                for si in range(len(s_toks_raw)):
                    L = int(s_lens[si])
                    if L > 0:
                        stab[si, :L] = ps_t.transform(s_toks_raw[si, :L])
                for ii, mi in enumerate(idxs):
                    ur = du_to_row[(meta[mi]["doc_id"], meta[mi]["unit_id"])]
                    Lu = int(u_lens[ur])
                    if Lu > 0:
                        Uo[ii, :Lu] = pu_t.transform(u_toks_raw[ur, :Lu]); UMo[ii, :Lu] = True
                    for j, rl in enumerate(parsed_pols[int(q_idx[mi])]["rules"]):
                        sr = sc_to_row[rl["scope_text"]]; Ls = int(s_lens[sr])
                        if Ls > 0:
                            So[ii, j, :Ls] = stab[sr, :Ls]; SMo[ii, j, :Ls] = True
                return Uo, UMo, So, SMo

            Utr_t, UMtr_t, Str_t, SMtr_t = gather_ql_toks(tr_i)
            Uva_t, UMva_t, Sva_t, SMva_t = gather_ql_toks(va_i)
            Ute_t, UMte_t, Ste_t, SMte_t = gather_ql_toks(te_i)
            for tm, g7_id in [("mean_ctrl", "G7_mean_ctrl"), ("tok_attn", "G7_tok_attn"), ("ot_bal", "G7_ot_bal"), ("ot_unbal", "G7_ot_unbal")]:
                for sup in ("W", "A"):
                    rtok = E1_20.fit_eval_token_probe(tm, Utr_t, UMtr_t, Str_t, SMtr_t, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, Uva_t, UMva_t, Sva_t, SMva_t, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Ute_t, UMte_t, Ste_t, SMte_t, rt["act_parsed"][te_i], rt["mask"][te_i], sup, seeds, opt_cfg, device, rank=rank)
                    ex_ot = {"ot_mass_mean": rtok.get("ot_mass_mean"), "ot_resid_mean": rtok.get("ot_resid_mean")} if rtok.get("ot_mass_mean") is not None else None
                    screen_rows.append(eval_ql_full(f"{g7_id}_{sup}", sup, f"G7_mean_ctrl_{sup}", f"token_{tm}", rank, rtok["probs"], rtok["thrs"], rtok["params"], rlist=rtok["rel_logits"], k_lbl="64_tok", extra=ex_ot))

            # ---- Sensitivity Panel: k=64 & rank={16, 32} on core subset ----
            ps64 = C19.FlexibleProjector("pca", 64, seed=20).fit(C20.dedup_rows_fast(rt["S_vecs"][tr_i][rt["mask"][tr_i]], Sid_all[tr_i][rt["mask"][tr_i]]), dedup=False)
            Htr64, Hva64, Hte64 = ph64.transform(H_n0[tr_i]), ph64.transform(H_n0[va_i]), ph64.transform(H_n0[te_i])
            Str64, Sva64, Ste64 = E34_19.project_3d(ps64, rt["S_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(ps64, rt["S_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(ps64, rt["S_vecs"][te_i], rt["mask"][te_i])
            for aid, reg, stype, gl, lam_k in [("G0_F3_W", "W", "bilinear", [], 0.0), ("G0_F3_A", "A", "bilinear", [], 0.0), ("G1_dist_margin", "A", "bilinear", ["g1_dist"], best_lams["G1_dist_margin"]), ("G3_diag_gauss_W", "W", "diag_gauss", [], 0.0), ("G5_vc", "W", "bilinear", ["g5_vc"], best_lams["G5_vc"])]:
                r64 = select_lambda_and_train_seeds(f"{aid}_k64", Htr64, Str64, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, Uid_all[tr_i], Sid_all[tr_i], Hva64, Sva64, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte64, Ste64, rt["act_parsed"][te_i], rt["mask"][te_i], seeds, opt_cfg, geo_cfg, device, reg, stype, gl, rank=rank, fixed_lam=lam_k)
                screen_rows.append(eval_ql_full(f"{aid}__k64", reg, f"G0_F3_{reg}__k64", "k64_sensitivity", rank, r64["probs"], r64["thrs"], r64["params"], rlist=r64["rel_logits"], lam=lam_k, k_lbl="64"))

            for r_sens in (16, 32):
                for aid, reg, stype, gl, lam_k in [("G0_F3_W", "W", "bilinear", [], 0.0), ("G1_dist_margin", "A", "bilinear", ["g1_dist"], best_lams["G1_dist_margin"]), ("G3_diag_gauss_W", "W", "diag_gauss", [], 0.0), ("G5_vc", "W", "bilinear", ["g5_vc"], best_lams["G5_vc"])]:
                    rr = select_lambda_and_train_seeds(f"{aid}_r{r_sens}", Htr, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, Uid_all[tr_i], Sid_all[tr_i], Hva, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte, Ste, rt["act_parsed"][te_i], rt["mask"][te_i], seeds, opt_cfg, geo_cfg, device, reg, stype, gl, rank=r_sens, fixed_lam=lam_k)
                    screen_rows.append(eval_ql_full(f"{aid}__r{r_sens}", reg, f"G0_F3_{reg}", f"rank_{r_sens}_sensitivity", r_sens, rr["probs"], rr["thrs"], rr["params"], rlist=rr["rel_logits"], lam=lam_k))

            # ---- E4 Predeclared Combinations (C1-C4) ----
            fitted_combos: dict[str, dict] = {}
            for cid, reg, ctrl_id, stype, glosses, lay, use_aug, lkey in COMBO_SPECS:
                Htr_u, Hva_u, Hte_u = (HNtr, HNva, HNte) if lay == "NS_all" else (Htr, Hva, Hte)
                flam = 0.0 if lkey is None else (0.1 if lkey in ("C1", "C2") else best_lams.get(lkey, 0.1))
                rc = select_lambda_and_train_seeds(
                    cid, Htr_u, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], rt["gold_app"][tr_i], y_tr, Uid_all[tr_i], Sid_all[tr_i],
                    Hva_u, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va,
                    Hte_u, Ste, rt["act_parsed"][te_i], rt["mask"][te_i],
                    seeds, opt_cfg, geo_cfg, device, reg, stype, glosses, rank=rank,
                    cf_train=cf_tr if (use_aug or any(g.startswith("g6_") for g in glosses)) else None,
                    use_cf_bce_aug=use_aug, fixed_lam=flam,
                )
                fitted_combos[cid] = rc
                combo_rows.append(eval_ql_full(cid, reg, ctrl_id, f"combo__{lay}__{stype}__{'+'.join(glosses) if glosses else 'none'}", rank, rc["probs"], rc["thrs"], rc["params"], rlist=rc["rel_logits"], lam=flam, vtrials=1))
                m0 = rc["mods"][0][0]
                with torch.no_grad():
                    o_tr = m0.forward_full(torch.from_numpy(Htr_u).to(dev), torch.from_numpy(Str).to(dev), torch.from_numpy(rt["act_parsed"][tr_i]).to(dev), torch.from_numpy(rt["mask"][tr_i]).to(dev))
                    o_va = m0.forward_full(torch.from_numpy(Hva_u).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(rt["act_parsed"][va_i]).to(dev), torch.from_numpy(rt["mask"][va_i]).to(dev))
                    o_te = m0.forward_full(torch.from_numpy(Hte_u).to(dev), torch.from_numpy(Ste).to(dev), torch.from_numpy(rt["act_parsed"][te_i]).to(dev), torch.from_numpy(rt["mask"][te_i]).to(dev))
                e5_bundle["arms"][cid] = {
                    "regime": reg, "layout": lay, "scorer_type": stype, "geo_losses": glosses,
                    "Z_tr": o_tr["z"].cpu().numpy().astype(np.float32), "V_tr": o_tr["v"].cpu().numpy().astype(np.float32),
                    "Z_va": o_va["z"].cpu().numpy().astype(np.float32), "V_va": o_va["v"].cpu().numpy().astype(np.float32),
                    "Z_te": o_te["z"].cpu().numpy().astype(np.float32), "V_te": o_te["v"].cpu().numpy().astype(np.float32),
                    "rel_te": o_te["rel_logits"].cpu().numpy().astype(np.float32),
                    "anchor_te": o_te["anchor"].cpu().numpy().astype(np.float32) if o_te["anchor"] is not None else None,
                    "logvar_te": o_te["logvar"].cpu().numpy().astype(np.float32) if o_te["logvar"] is not None else None,
                    "U_h_seeds": [m.U_h.weight.detach().cpu().numpy().T.astype(np.float32) for m, _ in rc["mods"]],
                    "prob_te": np.mean(np.stack(rc["probs"], axis=0), axis=0).astype(np.float32),
                    "thr_te": float(np.mean(rc["thrs"])),
                }

            # ---- Synthetic Counterfactual Panel Evaluation (100 QL docs x 7 variants, v2 clean + v1 F3 audit) ----
            v_ord = cf_pt["variants"]
            n_cfd, V_cf = cf_pt["N1_A"].shape[0], cf_pt["N1_A"].shape[1]
            # N1_logreg
            w_n1, b_n1, mu_n1, sd_n1 = info_n1["wb"]
            scA_n1 = (((cf_pt["N1_A"].float().numpy().reshape(-1, H_n1.shape[1]) - mu_n1) / sd_n1) @ w_n1 + b_n1).reshape(n_cfd, V_cf)
            scB_n1 = (((cf_pt["N1_B"].float().numpy().reshape(-1, H_n1.shape[1]) - mu_n1) / sd_n1) @ w_n1 + b_n1).reshape(n_cfd, V_cf)
            r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, "G0_N1_logreg", "native_N1", scA_n1, scB_n1, 1.0 / (1.0 + np.exp(-scA_n1)), 1.0 / (1.0 + np.exp(-scB_n1)), t_n1, v_ord)
            cf_rows.append(r_cf); e5_bundle["cf_dists"]["G0_N1_logreg"] = d_cf

            # Project CF N0, NS_all, R_v2, S_v2, S_v1
            HA0 = np.repeat(ph.transform(cf_pt["N0_A"].float().numpy())[:, None, :], V_cf, axis=1).reshape(-1, ph.d_out)
            HB0 = np.repeat(ph.transform(cf_pt["N0_B"].float().numpy())[:, None, :], V_cf, axis=1).reshape(-1, ph.d_out)
            HA_ns = pns.transform(cf_pt["NS_A"].float().numpy().reshape(-1, H_ns.shape[1]))
            HB_ns = pns.transform(cf_pt["NS_B"].float().numpy().reshape(-1, H_ns.shape[1]))
            M_cf = cf_pt["Msk_v2"].shape[2]
            R_cf_p = E34_19.project_3d(pr, cf_pt["R_v2"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v2"].numpy().reshape(-1, M_cf))
            S_cf_p2 = E34_19.project_3d(ps, cf_pt["S_v2"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v2"].numpy().reshape(-1, M_cf))
            S_cf_p1 = E34_19.project_3d(ps, cf_pt["S_v1"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v1"].numpy().reshape(-1, M_cf))
            Act_v2_t = torch.from_numpy(cf_pt["Act_v2"].numpy().reshape(-1, M_cf)).to(dev)
            Msk_v2_t = torch.from_numpy(cf_pt["Msk_v2"].numpy().reshape(-1, M_cf)).to(dev)
            Act_v1_t = torch.from_numpy(cf_pt["Act_v1"].numpy().reshape(-1, M_cf)).to(dev)
            Msk_v1_t = torch.from_numpy(cf_pt["Msk_v1"].numpy().reshape(-1, M_cf)).to(dev)
            HA0_t, HB0_t = torch.from_numpy(HA0).to(dev), torch.from_numpy(HB0).to(dev)
            HAns_t, HBns_t = torch.from_numpy(HA_ns).to(dev), torch.from_numpy(HB_ns).to(dev)
            S_v2_t, S_v1_t = torch.from_numpy(S_cf_p2).to(dev), torch.from_numpy(S_cf_p1).to(dev)
            R_v2_t = torch.from_numpy(R_cf_p).to(dev)

            # P2 on CF (v2)
            sAl, sBl, pAl, pBl, tl = [], [], [], [], []
            for mod, thr in p2_ms:
                with torch.no_grad():
                    sa = mod(HA0_t, R_v2_t, Msk_v2_t).cpu().numpy().reshape(n_cfd, V_cf)
                    sb = mod(HB0_t, R_v2_t, Msk_v2_t).cpu().numpy().reshape(n_cfd, V_cf)
                sAl.append(sa); sBl.append(sb); pAl.append(1.0 / (1.0 + np.exp(-sa))); pBl.append(1.0 / (1.0 + np.exp(-sb))); tl.append(thr)
            r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, "G0_P2", "w20_cf_parser_v2", np.mean(sAl, 0), np.mean(sBl, 0), np.mean(pAl, 0), np.mean(pBl, 0), float(np.mean(tl)), v_ord)
            cf_rows.append(r_cf); e5_bundle["cf_dists"]["G0_P2"] = d_cf

            # All fitted factorized models on CF (v2) + G0_F3_W on v1 (audit continuity!)
            eval_cf_arms = list(fitted_geo.items()) + [("C1_G1_plus_G6", fitted_combos["C1_G1_plus_G6"]), ("C2_G2_plus_G5", fitted_combos["C2_G2_plus_G5"]), ("C3_G3_plus_G6inv", fitted_combos["C3_G3_plus_G6inv"]), ("C4_G8a_plus_G1", fitted_combos["C4_G8a_plus_G1"])]
            for aid, res_obj in eval_cf_arms:
                use_ns = aid in ("G8a_ns_all", "C4_ns_all_A", "C4_G8a_plus_G1")
                ha_u, hb_u = (HAns_t, HBns_t) if use_ns else (HA0_t, HB0_t)
                for pver, st_u, at_u, mt_u in ([("w20_cf_parser_v2", S_v2_t, Act_v2_t, Msk_v2_t), ("w19_parser_v1_audit", S_v1_t, Act_v1_t, Msk_v1_t)] if aid == "G0_F3_W" else [("w20_cf_parser_v2", S_v2_t, Act_v2_t, Msk_v2_t)]):
                    sAl, sBl, pAl, pBl, aAl, aBl, tl = [], [], [], [], [], [], []
                    for mod, thr in res_obj["mods"]:
                        with torch.no_grad():
                            oa = mod.forward_full(ha_u, st_u, at_u, mt_u)
                            ob = mod.forward_full(hb_u, st_u, at_u, mt_u)
                        sAl.append(oa["s_signed"].cpu().numpy().reshape(n_cfd, V_cf))
                        sBl.append(ob["s_signed"].cpu().numpy().reshape(n_cfd, V_cf))
                        pAl.append(oa["prob"].cpu().numpy().reshape(n_cfd, V_cf))
                        pBl.append(ob["prob"].cpu().numpy().reshape(n_cfd, V_cf))
                        aAl.append(oa["alpha"].cpu().numpy().reshape(n_cfd, V_cf, M_cf))
                        aBl.append(ob["alpha"].cpu().numpy().reshape(n_cfd, V_cf, M_cf))
                        tl.append(thr)
                    r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, aid if pver == "w20_cf_parser_v2" else f"{aid}__w19_v1", pver, np.mean(sAl, 0), np.mean(sBl, 0), np.mean(pAl, 0), np.mean(pBl, 0), float(np.mean(tl)), v_ord, alp_A=np.mean(aAl, 0), alp_B=np.mean(aBl, 0))
                    cf_rows.append(r_cf)
                    if pver == "w20_cf_parser_v2":
                        e5_bundle["cf_dists"][aid] = d_cf

            # ---- Transfer Splits on QuasiLeak (unseen_unit_label & unseen_strict_doc_unit_excl) ----
            transfer_rows.append({"backbone": bkey, "dataset": dname, "transfer_regime": "unseen_strict_policy_text_excl", "arm_id": "ALL", "status": "UNSUPPORTED_SPLIT", "note": "0 train docs remain because all 8 attributes appear in every policy"})
            xfer_arms = [s for s in CORE_GEO_SPECS if s[0] in ("G0_F3_W", "G0_F3_A", "G1_dist_margin", "G1_infonce", "G2_segment", "G3_diag_gauss_W", "G3_diag_gauss_A", "G4_rel_disp", "G5_vc", "G6_bce_aug_ctrl", "G6_all", "G8a_ns_all")]
            for u_reg in ("unseen_unit_label", "unseen_strict_doc_unit_excl"):
                agg_x: dict[str, list[dict]] = collections.defaultdict(list)
                for fi, held in enumerate(ql_unseen_folds):
                    hset = set(held)
                    if u_reg == "unseen_unit_label":
                        m_tr = np.array([m["attr"] not in hset for m in tr_mo], dtype=bool)
                        m_va = np.array([m["attr"] not in hset for m in va_mo], dtype=bool)
                    else:
                        tr_hd = set(m["doc_id"] for m in tr_mo if m["attr"] in hset)
                        va_hd = set(m["doc_id"] for m in va_mo if m["attr"] in hset)
                        m_tr = np.array([m["doc_id"] not in tr_hd for m in tr_mo], dtype=bool)
                        m_va = np.array([m["doc_id"] not in va_hd for m in va_mo], dtype=bool)
                    m_te = np.array([m["attr"] in hset for m in te_mo], dtype=bool)
                    tri, vai, tei = np.concatenate([tr_o[m_tr], tr_r[m_tr]]), np.concatenate([va_o[m_va], va_r[m_va]]), np.concatenate([te_o[m_te], te_r[m_te]])
                    ytr_f = np.array([meta[i]["label"] for i in tri], dtype=int)
                    yva_f = np.array([meta[i]["label"] for i in vai], dtype=int)
                    te_mo_f = [te_mo[i] for i in np.where(m_te)[0]]
                    te_mr_f = [te_mr[i] for i in np.where(m_te)[0]]

                    ph_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_n0[tri])
                    pns_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_ns[tri])
                    ps_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(C20.dedup_rows_fast(rt["S_vecs"][tri][rt["mask"][tri]], Sid_all[tri][rt["mask"][tri]]), dedup=False)
                    Htr_f, Hva_f, Hte_f = ph_f.transform(H_n0[tri]), ph_f.transform(H_n0[vai]), ph_f.transform(H_n0[tei])
                    HNtr_f, HNva_f, HNte_f = pns_f.transform(H_ns[tri]), pns_f.transform(H_ns[vai]), pns_f.transform(H_ns[tei])
                    Str_f, Sva_f, Ste_f = E34_19.project_3d(ps_f, rt["S_vecs"][tri], rt["mask"][tri]), E34_19.project_3d(ps_f, rt["S_vecs"][vai], rt["mask"][vai]), E34_19.project_3d(ps_f, rt["S_vecs"][tei], rt["mask"][tei])
                    Sp_f = E34_19.project_3d(ps_f, S_para_all[tri], rt["mask"][tri])
                    cf_f, _ = build_train_cf_pairs(dname, meta, tri, Htr_f, Str_f, Sp_f, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], ytr_f, seed=20 + fi, split_label=f"{u_reg}_f{fi}")

                    # Native N1 logreg transfer comparator
                    _, pn1_f, tn1_f, _ = C19.fit_predict_logreg_gpu(H_n1[tri], ytr_f, H_n1[vai], yva_f, H_n1[tei], c_grid, device=device)
                    agg_x["G0_N1_logreg"].append(E1_19.eval_quasileak_probs([pn1_f], [tn1_f], te_mo_f, te_mr_f, do_boot=False))

                    for aid, reg, _, stype, gl, lay, uaug in xfer_arms:
                        Hu_tr, Hu_va, Hu_te = (HNtr_f, HNva_f, HNte_f) if lay == "NS_all" else (Htr_f, Hva_f, Hte_f)
                        rx = select_lambda_and_train_seeds(aid, Hu_tr, Str_f, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], ytr_f, Uid_all[tri], Sid_all[tri], Hu_va, Sva_f, rt["act_parsed"][vai], rt["mask"][vai], yva_f, Hu_te, Ste_f, rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, geo_cfg, device, reg, stype, gl, rank=rank, cf_train=cf_f if (uaug or any(g.startswith("g6_") for g in gl)) else None, use_cf_bce_aug=uaug, fixed_lam=best_lams.get(aid, 0.0))
                        m_dec = E1_19.eval_quasileak_probs(rx["probs"], rx["thrs"], te_mo_f, te_mr_f, do_boot=False)
                        m_app = C19.compute_applicability_metrics(np.mean(np.stack(rx["rel_logits"], 0), 0), rt["mask"][tei], rt["gold_app"][tei])
                        agg_x[aid].append({**m_dec, **m_app})

                for aid, flist in agg_x.items():
                    row = {"backbone": bkey, "dataset": dname, "transfer_regime": u_reg, "arm_id": aid, "status": "COMPLETED", "n_folds": len(flist), "n": int(sum(x["n"] for x in flist))}
                    for mk in ("auroc", "macro_f1", "within_policy_auroc", "paired_flip", "unaffected_both_correct", "app_auroc", "top1_acc", "mrr"):
                        vs = [x[mk] for x in flist if x.get(mk) is not None]
                        row[mk] = round(float(np.mean(vs)), 6) if vs else None
                        row[f"{mk}_sd"] = round(float(np.std(vs)), 6) if len(vs) > 1 else 0.0
                    transfer_rows.append(row)

            # Save metadata & projectors in E5 bundle
            e5_bundle.update({
                "H_tr_raw": Htr.astype(np.float32), "H_va_raw": Hva.astype(np.float32), "H_te_raw": Hte.astype(np.float32),
                "S_tr_raw": Str.astype(np.float32), "S_va_raw": Sva.astype(np.float32), "S_te_raw": Ste.astype(np.float32),
                "Act_tr": rt["act_parsed"][tr_i], "Act_va": rt["act_parsed"][va_i], "Act_te": rt["act_parsed"][te_i],
                "Mask_tr": rt["mask"][tr_i], "Mask_va": rt["mask"][va_i], "Mask_te": rt["mask"][te_i],
                "Gapp_tr": rt["gold_app"][tr_i], "Gapp_va": rt["gold_app"][va_i], "Gapp_te": rt["gold_app"][te_i],
                "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "te_mo": te_mo, "te_mr": te_mr,
                "q_idx_te": q_idx[te_i], "surf_v2": surf_v2, "ph_basis": ph.basis, "ph_sc2_scale": ph.sc2.scale_,
            })

        else:
            # ================================================================================================
            # PRIVASIS 5-FOLD OOF + UNSEEN 6-FAMILY TRANSFER + SYNTHETIC CF PANEL
            # ================================================================================================
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            n_u = len(mb)
            fam_docs: dict[str, set[str]] = collections.defaultdict(set)
            for m in mb:
                fam_docs[m["attr_family"]].add(m["doc_id"])
            pz_fams = sorted([f for f, ds in fam_docs.items() if len(ds) >= 10])

            def eval_pz_full(arm_id, reg, ctrl, cfg_str, r_val, oof_sp, oof_st, npar, oof_rel=None, lam=0.0, vtrials=1, is_ora=False, k_lbl="256", extra=None):
                med_t = [float(np.median(tl)) if isinstance(tl, list) else float(tl) for tl in oof_st]
                m_all = E1_19.eval_privasis_probs(oof_sp, med_t, mb, do_boot=False)
                p_ens = np.mean(np.stack(oof_sp, axis=0), axis=0)
                t_ens = float(np.mean(med_t))
                det = E5_19.eval_detailed_pz(p_ens, t_ens, mb)
                app = C19.compute_applicability_metrics(oof_rel[:n_u], rt["mask"][idx_b], rt["gold_app"][idx_b]) if oof_rel is not None else {}
                row = {
                    "backbone": bkey, "dataset": dname, "arm_id": arm_id, "regime": reg, "control_id": ctrl,
                    "config": cfg_str, "k_dim": k_lbl, "rank": r_val, "params": npar, "lambda_geo": lam,
                    "val_trials": vtrials, "is_oracle": is_ora, "status": "COMPLETED",
                    "auroc": m_all["auroc"], "auroc_sd": m_all["auroc_sd"], "ens_auroc": det["auroc"],
                    "auprc": m_all["auprc"], "macro_f1": m_all["macro_f1"], "macro_f1_sd": m_all["macro_f1_sd"],
                    "ens_macro_f1": det["macro_f1"], "protect_recall": det["protect_recall"], "permit_recall": det["permit_recall"],
                    "false_mask_permit": det["false_mask_rate_permit"],
                    "wp_auroc_macro": det["within_policy_auroc_macro"], "bal_auroc": det["balanced_auroc"],
                    "paraphrase_flip": m_all["paraphrase_flip"], "paraphrase_flip_sd": m_all["paraphrase_flip_sd"], "ens_paraphrase_flip": det["paraphrase_flip"],
                    "paraphrase_bc": m_all["paraphrase_both_correct"], "ens_paraphrase_bc": det["paraphrase_both_correct"],
                    "paraphrase_mean_abs_dp": det["paraphrase_mean_abs_dp"],
                    "app_auroc": app.get("app_auroc"), "app_auprc": app.get("app_auprc"),
                    "top1_acc": app.get("top1_acc"), "recall_at_3": app.get("recall_at_3"), "mrr": app.get("mrr"),
                    "n": det["n"], "per_seed_auroc": [round(float(C18.compute_p1_metrics(y_u, p[:n_u], t, compute_auprc=False)["auroc"]), 6) for p, t in zip(oof_sp, med_t)],
                }
                if extra:
                    row.update(extra)
                e5_bundle["preds"][arm_id] = {"probs": p_ens.astype(np.float32), "thr": t_ens, "seed_probs": [p.astype(np.float32) for p in oof_sp], "seed_thrs": med_t}
                return row

            # Precompute fold-0..4 projectors & CF training pairs
            fold_data = []
            for f in range(5):
                va_f = (f + 1) % 5
                te_m, va_m = folds_2 == f, folds_2 == va_f
                tr_m = (~te_m) & (~va_m)
                tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                ytr_f, yva_f = y_2arm[tr_m], y_2arm[va_m]
                ph = C19.FlexibleProjector("pca", 256, seed=20 + f).fit(H_n0[tri])
                pns = C19.FlexibleProjector("pca", 256, seed=20 + f).fit(H_ns[tri])
                pq = C19.FlexibleProjector("pca", 256, seed=20 + f).fit(C20.dedup_rows_fast(Q_lay[q_idx[tri]], q_idx[tri]), dedup=False)
                pr = C19.FlexibleProjector("pca", 256, seed=20 + f).fit(C20.dedup_rows_fast(rt["R_vecs"][tri][rt["mask"][tri]]), dedup=False)
                ps = C19.FlexibleProjector("pca", 256, seed=20 + f).fit(C20.dedup_rows_fast(rt["S_vecs"][tri][rt["mask"][tri]], Sid_all[tri][rt["mask"][tri]]), dedup=False)
                Htr, Hva, Hte = ph.transform(H_n0[tri]), ph.transform(H_n0[vai]), ph.transform(H_n0[tei])
                HNtr, HNva, HNte = pns.transform(H_ns[tri]), pns.transform(H_ns[vai]), pns.transform(H_ns[tei])
                kmq = min(ph.d_out, pq.d_out)
                Qtr, Qva, Qte = pq.transform(Q_lay[q_idx[tri]])[:, :kmq], pq.transform(Q_lay[q_idx[vai]])[:, :kmq], pq.transform(Q_lay[q_idx[tei]])[:, :kmq]
                Rtr, Rva, Rte = E34_19.project_3d(pr, rt["R_vecs"][tri], rt["mask"][tri]), E34_19.project_3d(pr, rt["R_vecs"][vai], rt["mask"][vai]), E34_19.project_3d(pr, rt["R_vecs"][tei], rt["mask"][tei])
                Str, Sva, Ste = E34_19.project_3d(ps, rt["S_vecs"][tri], rt["mask"][tri]), E34_19.project_3d(ps, rt["S_vecs"][vai], rt["mask"][vai]), E34_19.project_3d(ps, rt["S_vecs"][tei], rt["mask"][tei])
                Sp_tr = E34_19.project_3d(ps, S_para_all[tri], rt["mask"][tri])
                cf_f, mf_f = build_train_cf_pairs(dname, meta, tri, Htr, Str, Sp_tr, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], ytr_f, seed=20 + f, split_label=f"fold{f}_train")
                if f == 0:
                    cf_train_mf.extend([{"backbone": bkey, **r} for r in mf_f])
                fold_data.append({
                    "f": f, "te_m": te_m, "va_m": va_m, "tr_m": tr_m, "tri": tri, "vai": vai, "tei": tei, "ytr": ytr_f, "yva": yva_f,
                    "ph": ph, "pns": pns, "pq": pq, "pr": pr, "ps": ps, "kmq": kmq,
                    "Htr": Htr, "Hva": Hva, "Hte": Hte, "HNtr": HNtr, "HNva": HNva, "HNte": HNte,
                    "Qtr": Qtr, "Qva": Qva, "Qte": Qte, "Rtr": Rtr, "Rva": Rva, "Rte": Rte, "Str": Str, "Sva": Sva, "Ste": Ste, "cf": cf_f,
                })

            # Non-factorized G0 controls across 5 folds
            g0_oof = {k: [np.zeros(2 * n_u, dtype=np.float64) for _ in (seeds if k in ("G0_G3_k256", "G0_CTRL_MLP", "G0_P2", "G0_F2_cosine", "G0_F3_direct") else [0])] for k in ("G0_N1_logreg", "G0_CTRL_P", "G0_CTRL_D", "G0_CTRL_PRIOR_surface_v2", "G0_G3_k256", "G0_CTRL_MLP", "G0_P2", "G0_F1_uniform", "G0_F2_cosine", "G0_F3_direct", "O1_oracle_ge05")}
            g0_thr = {k: [[] for _ in g0_oof[k]] for k in g0_oof}
            g0_rel = {k: np.zeros((2 * n_u, rt["M"]), dtype=np.float32) for k in ("G0_P2", "G0_F1_uniform", "G0_F2_cosine", "G0_F3_direct")}
            g0_par = {}
            f4_aux = {}

            for fd in fold_data:
                tri, vai, tei, te_m, ytr_f, yva_f = fd["tri"], fd["vai"], fd["tei"], fd["te_m"], fd["ytr"], fd["yva"]
                _, pn1, tn1, in1 = C19.fit_predict_logreg_gpu(H_n1[tri], ytr_f, H_n1[vai], yva_f, H_n1[tei], c_grid, device=device, return_weights=True)
                g0_oof["G0_N1_logreg"][0][te_m] = pn1; g0_thr["G0_N1_logreg"][0].append(tn1); g0_par["G0_N1_logreg"] = in1["n_params"]
                _, pcp, tcp, icp = C19.fit_predict_logreg_gpu(fd["Qtr"], ytr_f, fd["Qva"], yva_f, fd["Qte"], c_grid, device=device, return_weights=True)
                g0_oof["G0_CTRL_P"][0][te_m] = pcp; g0_thr["G0_CTRL_P"][0].append(tcp); g0_par["G0_CTRL_P"] = icp["n_params"]
                _, pcd, tcd, _ = C19.fit_predict_logreg_gpu(fd["Htr"], ytr_f, fd["Hva"], yva_f, fd["Hte"], c_grid, device=device)
                g0_oof["G0_CTRL_D"][0][te_m] = pcd; g0_thr["G0_CTRL_D"][0].append(tcd); g0_par["G0_CTRL_D"] = fd["Htr"].shape[1] + 1
                _, psf, tsf, _ = C19.fit_predict_logreg_gpu(surf_v2[q_idx[tri]], ytr_f, surf_v2[q_idx[vai]], yva_f, surf_v2[q_idx[tei]], [1e-2, 1e-1, 1.0, 10.0], device=device)
                g0_oof["G0_CTRL_PRIOR_surface_v2"][0][te_m] = psf; g0_thr["G0_CTRL_PRIOR_surface_v2"][0].append(tsf); g0_par["G0_CTRL_PRIOR_surface_v2"] = 9

                kmq = fd["kmq"]
                spg, stg, g0_par["G0_G3_k256"] = E1_19.fit_eval_cand_fixed("G3", fd["Htr"][:, :kmq], fd["Qtr"], ytr_f, fd["Hva"][:, :kmq], fd["Qva"], yva_f, fd["Hte"][:, :kmq], fd["Qte"], seeds, opt_cfg, device, rank=rank)
                spm, stm, g0_par["G0_CTRL_MLP"] = E1_19.fit_eval_cand_fixed("CTRL-MLP", fd["Htr"][:, :kmq], fd["Qtr"], ytr_f, fd["Hva"][:, :kmq], fd["Qva"], yva_f, fd["Hte"][:, :kmq], fd["Qte"], seeds, opt_cfg, device, hidden=128)
                sp2, st2, g0_par["G0_P2"], r2 = E34_19.train_eval_p2(fd["Htr"], fd["Rtr"], rt["mask"][tri], ytr_f, fd["Hva"], fd["Rva"], rt["mask"][vai], yva_f, fd["Hte"], fd["Rte"], rt["mask"][tei], seeds, opt_cfg, device, rank=rank)
                sf1, tf1, g0_par["G0_F1_uniform"], rf1, _ = E34_19.train_eval_f3(fd["Htr"], fd["Str"], rt["act_parsed"][tri], rt["mask"][tri], ytr_f, fd["Hva"], fd["Sva"], rt["act_parsed"][vai], rt["mask"][vai], yva_f, fd["Hte"], fd["Ste"], rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, device, mode="uniform", rank=rank)
                dmc = min(fd["Htr"].shape[1], fd["Str"].shape[2])
                sf2, tf2, g0_par["G0_F2_cosine"], rf2, _ = E34_19.train_eval_f3(fd["Htr"][:, :dmc], fd["Str"][:, :, :dmc], rt["act_parsed"][tri], rt["mask"][tri], ytr_f, fd["Hva"][:, :dmc], fd["Sva"][:, :, :dmc], rt["act_parsed"][vai], rt["mask"][vai], yva_f, fd["Hte"][:, :dmc], fd["Ste"][:, :, :dmc], rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, device, mode="cosine", rank=rank)
                sfd, tfd, g0_par["G0_F3_direct"], rfd, _ = E34_19.train_eval_f3(fd["Htr"], fd["Str"], rt["act_parsed"][tri], rt["mask"][tri], ytr_f, fd["Hva"], fd["Sva"], rt["act_parsed"][vai], rt["mask"][vai], yva_f, fd["Hte"], fd["Ste"], rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, device, mode="learned", rank=rank, direct_app_tr=rt["gold_app"][tri])

                for k, sp, st in [("G0_G3_k256", spg, stg), ("G0_CTRL_MLP", spm, stm), ("G0_P2", sp2, st2), ("G0_F1_uniform", sf1, tf1), ("G0_F2_cosine", sf2, tf2), ("G0_F3_direct", sfd, tfd)]:
                    for si in range(len(sp)):
                        g0_oof[k][si][te_m] = sp[si]; g0_thr[k][si].append(st[si])
                g0_rel["G0_P2"][te_m] = np.mean(np.stack(r2, 0), 0); g0_rel["G0_F1_uniform"][te_m] = rf1[0]
                g0_rel["G0_F2_cosine"][te_m] = np.mean(np.stack(rf2, 0), 0); g0_rel["G0_F3_direct"][te_m] = np.mean(np.stack(rfd, 0), 0)

                ga_f = rt["gold_app"][tei]
                ga_wf = ga_f / np.maximum(1e-8, ga_f.sum(axis=1, keepdims=True))
                g0_oof["O1_oracle_ge05"][0][te_m] = np.clip(((ga_wf * rt["act_parsed"][tei]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
                g0_thr["O1_oracle_ge05"][0].append(0.5); g0_par["O1_oracle_ge05"] = 0

                if fd["f"] == 4:
                    p2_m4 = [E5_19.fit_single_p2_model(fd["Htr"], fd["Rtr"], rt["mask"][tri], ytr_f, fd["Hva"], fd["Rva"], rt["mask"][vai], yva_f, sd, opt_cfg, device, rank=rank)[:2] for sd in seeds]
                    f4_aux = {"info_n1": in1, "t_n1": tn1, "p2_ms": p2_m4, "fd": fd}

            for k, reg, ctrl, cfg, rv, is_o in [
                ("G0_N1_logreg", "W", "SELF", "N1_full_logreg", 0, False), ("G0_CTRL_P", "W", "SELF", "Q_only_logreg", 0, False),
                ("G0_CTRL_D", "W", "SELF", "N0_only_logreg", 0, False), ("G0_CTRL_PRIOR_surface_v2", "W", "SELF", "surface_stats_v2_logreg", 0, False),
                ("G0_G3_k256", "W", "SELF", "G3_whole_policy_k256", rank, False), ("G0_CTRL_MLP", "W", "SELF", "MLP_whole_policy_k256", 128, False),
                ("G0_P2", "W", "SELF", "P2_rule_set_k256", rank, False), ("G0_F1_uniform", "W", "SELF", "F1_uniform_x_text_act", 0, False),
                ("G0_F2_cosine", "W", "SELF", "F2_cosine_x_text_act", 0, False), ("G0_F3_direct", "A", "G0_F3_A", "F3_direct_L_app_only", rank, False),
                ("O1_oracle_ge05", "ORACLE", "NONE", "gold_rule_x_text_act_ge05", 0, True),
            ]:
                screen_rows.append(eval_pz_full(k, reg, ctrl, cfg, rv, g0_oof[k], g0_thr[k], g0_par[k], oof_rel=(rt["gold_app"][idx_2arm] if is_o else g0_rel.get(k)), is_ora=is_o, k_lbl=("full" if k == "G0_N1_logreg" else "256")))

            # ---- Core Single-Objective Geometry Arms across 5 folds (strict inner-val lambda per outer fold!) ----
            best_lams = {}
            f4_geo_mods: dict[str, list] = {}
            for arm_id, reg, ctrl_id, stype, glosses, lay, use_aug in CORE_GEO_SPECS:
                oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in seeds]
                oof_t = [[] for _ in seeds]
                oof_r = np.zeros((2 * n_u, rt["M"]), dtype=np.float32)
                npar = 0
                fold_lams = []
                vtrials = len(geo_cfg["lambda_geo_grid"]) if (glosses and glosses != ["g2_floor_only"]) else 1
                for fd in fold_data:
                    tri, vai, tei, te_m = fd["tri"], fd["vai"], fd["tei"], fd["te_m"]
                    Hu_tr, Hu_va, Hu_te = (fd["HNtr"], fd["HNva"], fd["HNte"]) if lay == "NS_all" else (fd["Htr"], fd["Hva"], fd["Hte"])
                    res = select_lambda_and_train_seeds(arm_id, Hu_tr, fd["Str"], rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], fd["ytr"], Uid_all[tri], Sid_all[tri], Hu_va, fd["Sva"], rt["act_parsed"][vai], rt["mask"][vai], fd["yva"], Hu_te, fd["Ste"], rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, geo_cfg, device, reg, stype, glosses, rank=rank, cf_train=fd["cf"] if (use_aug or any(g.startswith("g6_") for g in glosses)) else None, use_cf_bce_aug=use_aug, sweep_lambda=True, log_curves=(fd["f"] == 0))
                    npar = res["params"]
                    fold_lams.append(res["best_lam"])
                    if fd["f"] == 0:
                        curve_rows.extend([{"backbone": bkey, "dataset": dname, **c} for c in res["curves"]])
                    for si in range(len(seeds)):
                        oof_p[si][te_m] = res["probs"][si]; oof_t[si].append(res["thrs"][si])
                    oof_r[te_m] = np.mean(np.stack(res["rel_logits"], 0), 0)
                    if fd["f"] == 4:
                        f4_geo_mods[arm_id] = res["mods"]
                        m0 = res["mods"][0][0]
                        with torch.no_grad():
                            o_tr = m0.forward_full(torch.from_numpy(Hu_tr).to(dev), torch.from_numpy(fd["Str"]).to(dev), torch.from_numpy(rt["act_parsed"][tri]).to(dev), torch.from_numpy(rt["mask"][tri]).to(dev))
                            o_va = m0.forward_full(torch.from_numpy(Hu_va).to(dev), torch.from_numpy(fd["Sva"]).to(dev), torch.from_numpy(rt["act_parsed"][vai]).to(dev), torch.from_numpy(rt["mask"][vai]).to(dev))
                            o_te = m0.forward_full(torch.from_numpy(Hu_te).to(dev), torch.from_numpy(fd["Ste"]).to(dev), torch.from_numpy(rt["act_parsed"][tei]).to(dev), torch.from_numpy(rt["mask"][tei]).to(dev))
                        e5_bundle["arms"][arm_id] = {
                            "regime": reg, "layout": lay, "scorer_type": stype, "geo_losses": glosses,
                            "Z_tr": o_tr["z"].cpu().numpy().astype(np.float32), "V_tr": o_tr["v"].cpu().numpy().astype(np.float32),
                            "Z_va": o_va["z"].cpu().numpy().astype(np.float32), "V_va": o_va["v"].cpu().numpy().astype(np.float32),
                            "Z_te": o_te["z"].cpu().numpy().astype(np.float32), "V_te": o_te["v"].cpu().numpy().astype(np.float32),
                            "rel_te": o_te["rel_logits"].cpu().numpy().astype(np.float32),
                            "anchor_te": o_te["anchor"].cpu().numpy().astype(np.float32) if o_te["anchor"] is not None else None,
                            "logvar_te": o_te["logvar"].cpu().numpy().astype(np.float32) if o_te["logvar"] is not None else None,
                            "U_h_seeds": [m.U_h.weight.detach().cpu().numpy().T.astype(np.float32) for m, _ in res["mods"]],
                        }

                med_lam = float(np.median(fold_lams))
                best_lams[arm_id] = med_lam
                screen_rows.append(eval_pz_full(arm_id, reg, ctrl_id, f"{lay}__{stype}__{'+'.join(glosses) if glosses else 'none'}", rank, oof_p, oof_t, npar, oof_rel=oof_r, lam=med_lam, vtrials=vtrials))
            print(f"  [E3/E4/{bkey}/{dname}] core 22 geo arms done ({time.time() - t_ds:.1f}s)", flush=True)

            # G8b Late Fusion (N1 + F3) & G8c (P2 + F3) via OOF fold-0..4 inner validation
            p_n1_all = e5_bundle["preds"]["G0_N1_logreg"]["probs"]
            p_f3_all = e5_bundle["preds"]["G0_F3_W"]["probs"]
            p_p2_all = e5_bundle["preds"]["G0_P2"]["probs"]
            for fname, pa_all, pb_all, npar_f in [("G8b_late_fusion", p_n1_all, p_f3_all, g0_par["G0_N1_logreg"] + 4098), ("G8c_p2_f3_fusion", p_p2_all, p_f3_all, g0_par["G0_P2"] + 4098)]:
                oof_fu = np.zeros(2 * n_u, dtype=np.float64); th_fu = []; betas_sel = []
                for fd in fold_data:
                    va_m, te_m = fd["va_m"], fd["te_m"]
                    bb, bf, bt = 0.5, -1.0, 0.5
                    for beta in geo_cfg["g8b_betas"]:
                        tv, fv = C18.select_threshold_macro_f1(y_2arm[va_m], beta * pa_all[va_m] + (1.0 - beta) * pb_all[va_m])
                        if fv > bf + 1e-6:
                            bf, bb, bt = fv, float(beta), tv
                    oof_fu[te_m] = bb * pa_all[te_m] + (1.0 - bb) * pb_all[te_m]; th_fu.append(bt); betas_sel.append(bb)
                screen_rows.append(eval_pz_full(fname, "W", "G0_F3_W", f"betas={betas_sel}", 0, [oof_fu], [th_fu], npar_f, vtrials=len(geo_cfg["g8b_betas"])))
                if fname == "G8b_late_fusion":
                    t50 = [C18.select_threshold_macro_f1(y_2arm[fd["va_m"]], 0.5 * pa_all[fd["va_m"]] + 0.5 * pb_all[fd["va_m"]])[0] for fd in fold_data]
                    screen_rows.append(eval_pz_full("G8b_fixed_0_5_ctrl", "W", "G0_F3_W", "beta=0.5_fixed", 0, [0.5 * pa_all + 0.5 * pb_all], [t50], npar_f))

            # G7 Token-level Alignment / OT on Privasis (5-fold OOF)
            du_to_row = tok_obj["du_to_row"]; sc_to_row = tok_obj["scope_to_row"]
            u_toks_raw = tok_obj["unit_toks"].float().numpy(); u_lens = tok_obj["unit_lens"].numpy()
            s_toks_raw = tok_obj["scope_toks"].float().numpy(); s_lens = tok_obj["scope_lens"].numpy()
            parsed_pols = [C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)) for p in uniq_pols]

            def gather_pz_toks(idxs, pu_t, ps_t):
                Ns, Tu, Ts, M = len(idxs), u_toks_raw.shape[1], s_toks_raw.shape[1], rt["M"]
                Uo, UMo = np.zeros((Ns, Tu, pu_t.d_out), dtype=np.float32), np.zeros((Ns, Tu), dtype=bool)
                So, SMo = np.zeros((Ns, M, Ts, ps_t.d_out), dtype=np.float32), np.zeros((Ns, M, Ts), dtype=bool)
                stab = np.zeros((len(s_toks_raw), Ts, ps_t.d_out), dtype=np.float32)
                for si in range(len(s_toks_raw)):
                    L = int(s_lens[si])
                    if L > 0:
                        stab[si, :L] = ps_t.transform(s_toks_raw[si, :L])
                for ii, mi in enumerate(idxs):
                    ur = du_to_row[(meta[mi]["doc_id"], meta[mi]["unit_id"])]
                    Lu = int(u_lens[ur])
                    if Lu > 0:
                        Uo[ii, :Lu] = pu_t.transform(u_toks_raw[ur, :Lu]); UMo[ii, :Lu] = True
                    rules = parsed_pols[int(q_idx[mi])]["rules"]
                    for j, rl in enumerate(rules):
                        sr = sc_to_row[rl["scope_text"]]; Ls = int(s_lens[sr])
                        if Ls > 0:
                            So[ii, j, :Ls] = stab[sr, :Ls]; SMo[ii, j, :Ls] = True
                    sr = sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]; Ls = int(s_lens[sr]); nr = len(rules)
                    if Ls > 0:
                        So[ii, nr, :Ls] = stab[sr, :Ls]; SMo[ii, nr, :Ls] = True
                return Uo, UMo, So, SMo

            # Precompute fold token tensors once across all 4 G7 modes
            fold_toks = []
            for fd in fold_data:
                tri, vai, tei = fd["tri"], fd["vai"], fd["tei"]
                tr_ur = sorted(set(du_to_row[(meta[i]["doc_id"], meta[i]["unit_id"])] for i in tri))
                ut_fit = np.concatenate([u_toks_raw[r, : u_lens[r]] for r in tr_ur if u_lens[r] > 0], axis=0)
                tr_sr = sorted(set(sc_to_row[rl["scope_text"]] for i in tri for rl in parsed_pols[int(q_idx[i])]["rules"]) | {sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]})
                st_fit = np.concatenate([s_toks_raw[r, : s_lens[r]] for r in tr_sr if s_lens[r] > 0], axis=0)
                pu_t = C19.FlexibleProjector("pca", 64, seed=20 + fd["f"]).fit(ut_fit)
                ps_t = C19.FlexibleProjector("pca", 64, seed=20 + fd["f"]).fit(C20.dedup_rows_fast(st_fit), dedup=False)
                fold_toks.append((gather_pz_toks(tri, pu_t, ps_t), gather_pz_toks(vai, pu_t, ps_t), gather_pz_toks(tei, pu_t, ps_t)))

            for tm, g7_id in [("mean_ctrl", "G7_mean_ctrl"), ("tok_attn", "G7_tok_attn"), ("ot_bal", "G7_ot_bal"), ("ot_unbal", "G7_ot_unbal")]:
                for sup in ("W", "A"):
                    oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in seeds]
                    oof_t = [[] for _ in seeds]
                    oof_r = np.zeros((2 * n_u, rt["M"]), dtype=np.float32)
                    npar = 0
                    ot_masses, ot_resids = [], []
                    for fd, (tr_t, va_t, te_t) in zip(fold_data, fold_toks):
                        tri, vai, tei, te_m = fd["tri"], fd["vai"], fd["tei"], fd["te_m"]
                        rtok = E1_20.fit_eval_token_probe(tm, *tr_t, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], fd["ytr"], *va_t, rt["act_parsed"][vai], rt["mask"][vai], fd["yva"], *te_t, rt["act_parsed"][tei], rt["mask"][tei], sup, seeds, opt_cfg, device, rank=rank)
                        npar = rtok["params"]
                        if rtok.get("ot_mass_mean") is not None:
                            ot_masses.append(rtok["ot_mass_mean"]); ot_resids.append(rtok["ot_resid_mean"])
                        for si in range(len(seeds)):
                            oof_p[si][te_m] = rtok["probs"][si]; oof_t[si].append(rtok["thrs"][si])
                        oof_r[te_m] = np.mean(np.stack(rtok["rel_logits"], 0), 0)
                    ex_ot = {"ot_mass_mean": float(np.mean(ot_masses)), "ot_resid_mean": float(np.mean(ot_resids))} if ot_masses else None
                    screen_rows.append(eval_pz_full(f"{g7_id}_{sup}", sup, f"G7_mean_ctrl_{sup}", f"token_{tm}", rank, oof_p, oof_t, npar, oof_rel=oof_r, k_lbl="64_tok", extra=ex_ot))

            # ---- E4 Predeclared Combinations (C1-C4) on Privasis ----
            f4_combo_mods: dict[str, list] = {}
            for cid, reg, ctrl_id, stype, glosses, lay, use_aug, lkey in COMBO_SPECS:
                flam = 0.0 if lkey is None else (0.1 if lkey in ("C1", "C2") else best_lams.get(lkey, 0.1))
                oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in seeds]
                oof_t = [[] for _ in seeds]
                oof_r = np.zeros((2 * n_u, rt["M"]), dtype=np.float32)
                npar = 0
                for fd in fold_data:
                    tri, vai, tei, te_m = fd["tri"], fd["vai"], fd["tei"], fd["te_m"]
                    Hu_tr, Hu_va, Hu_te = (fd["HNtr"], fd["HNva"], fd["HNte"]) if lay == "NS_all" else (fd["Htr"], fd["Hva"], fd["Hte"])
                    rc = select_lambda_and_train_seeds(cid, Hu_tr, fd["Str"], rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], fd["ytr"], Uid_all[tri], Sid_all[tri], Hu_va, fd["Sva"], rt["act_parsed"][vai], rt["mask"][vai], fd["yva"], Hu_te, fd["Ste"], rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, geo_cfg, device, reg, stype, glosses, rank=rank, cf_train=fd["cf"] if (use_aug or any(g.startswith("g6_") for g in glosses)) else None, use_cf_bce_aug=use_aug, fixed_lam=flam)
                    npar = rc["params"]
                    for si in range(len(seeds)):
                        oof_p[si][te_m] = rc["probs"][si]; oof_t[si].append(rc["thrs"][si])
                    oof_r[te_m] = np.mean(np.stack(rc["rel_logits"], 0), 0)
                    if fd["f"] == 4:
                        f4_combo_mods[cid] = rc["mods"]
                        m0 = rc["mods"][0][0]
                        with torch.no_grad():
                            o_tr = m0.forward_full(torch.from_numpy(Hu_tr).to(dev), torch.from_numpy(fd["Str"]).to(dev), torch.from_numpy(rt["act_parsed"][tri]).to(dev), torch.from_numpy(rt["mask"][tri]).to(dev))
                            o_va = m0.forward_full(torch.from_numpy(Hu_va).to(dev), torch.from_numpy(fd["Sva"]).to(dev), torch.from_numpy(rt["act_parsed"][vai]).to(dev), torch.from_numpy(rt["mask"][vai]).to(dev))
                            o_te = m0.forward_full(torch.from_numpy(Hu_te).to(dev), torch.from_numpy(fd["Ste"]).to(dev), torch.from_numpy(rt["act_parsed"][tei]).to(dev), torch.from_numpy(rt["mask"][tei]).to(dev))
                        e5_bundle["arms"][cid] = {
                            "regime": reg, "layout": lay, "scorer_type": stype, "geo_losses": glosses,
                            "Z_tr": o_tr["z"].cpu().numpy().astype(np.float32), "V_tr": o_tr["v"].cpu().numpy().astype(np.float32),
                            "Z_va": o_va["z"].cpu().numpy().astype(np.float32), "V_va": o_va["v"].cpu().numpy().astype(np.float32),
                            "Z_te": o_te["z"].cpu().numpy().astype(np.float32), "V_te": o_te["v"].cpu().numpy().astype(np.float32),
                            "rel_te": o_te["rel_logits"].cpu().numpy().astype(np.float32),
                            "anchor_te": o_te["anchor"].cpu().numpy().astype(np.float32) if o_te["anchor"] is not None else None,
                            "logvar_te": o_te["logvar"].cpu().numpy().astype(np.float32) if o_te["logvar"] is not None else None,
                            "U_h_seeds": [m.U_h.weight.detach().cpu().numpy().T.astype(np.float32) for m, _ in rc["mods"]],
                        }
                combo_rows.append(eval_pz_full(cid, reg, ctrl_id, f"combo__{lay}__{stype}__{'+'.join(glosses) if glosses else 'none'}", rank, oof_p, oof_t, npar, oof_rel=oof_r, lam=flam, vtrials=1))

            # ---- Synthetic CF Panel on Privasis (fold-4 fitted models -> 100 PZ docs x 7 variants) ----
            v_ord = cf_pt["variants"]
            n_cfd, V_cf = cf_pt["N1_A"].shape[0], cf_pt["N1_A"].shape[1]
            fd4 = f4_aux["fd"]
            w_n1, b_n1, mu_n1, sd_n1 = f4_aux["info_n1"]["wb"]
            scA_n1 = (((cf_pt["N1_A"].float().numpy().reshape(-1, H_n1.shape[1]) - mu_n1) / sd_n1) @ w_n1 + b_n1).reshape(n_cfd, V_cf)
            scB_n1 = (((cf_pt["N1_B"].float().numpy().reshape(-1, H_n1.shape[1]) - mu_n1) / sd_n1) @ w_n1 + b_n1).reshape(n_cfd, V_cf)
            r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, "G0_N1_logreg", "native_N1", scA_n1, scB_n1, 1.0 / (1.0 + np.exp(-scA_n1)), 1.0 / (1.0 + np.exp(-scB_n1)), f4_aux["t_n1"], v_ord)
            cf_rows.append(r_cf); e5_bundle["cf_dists"]["G0_N1_logreg"] = d_cf

            HA0 = np.repeat(fd4["ph"].transform(cf_pt["N0_A"].float().numpy())[:, None, :], V_cf, axis=1).reshape(-1, fd4["ph"].d_out)
            HB0 = np.repeat(fd4["ph"].transform(cf_pt["N0_B"].float().numpy())[:, None, :], V_cf, axis=1).reshape(-1, fd4["ph"].d_out)
            HA_ns = fd4["pns"].transform(cf_pt["NS_A"].float().numpy().reshape(-1, H_ns.shape[1]))
            HB_ns = fd4["pns"].transform(cf_pt["NS_B"].float().numpy().reshape(-1, H_ns.shape[1]))
            M_cf = cf_pt["Msk_v2"].shape[2]
            R_cf_p = E34_19.project_3d(fd4["pr"], cf_pt["R_v2"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v2"].numpy().reshape(-1, M_cf))
            S_cf_p2 = E34_19.project_3d(fd4["ps"], cf_pt["S_v2"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v2"].numpy().reshape(-1, M_cf))
            S_cf_p1 = E34_19.project_3d(fd4["ps"], cf_pt["S_v1"].float().numpy().reshape(-1, M_cf, H_n0.shape[1]), cf_pt["Msk_v1"].numpy().reshape(-1, M_cf))
            Act_v2_t, Msk_v2_t = torch.from_numpy(cf_pt["Act_v2"].numpy().reshape(-1, M_cf)).to(dev), torch.from_numpy(cf_pt["Msk_v2"].numpy().reshape(-1, M_cf)).to(dev)
            Act_v1_t, Msk_v1_t = torch.from_numpy(cf_pt["Act_v1"].numpy().reshape(-1, M_cf)).to(dev), torch.from_numpy(cf_pt["Msk_v1"].numpy().reshape(-1, M_cf)).to(dev)
            HA0_t, HB0_t, HAns_t, HBns_t = torch.from_numpy(HA0).to(dev), torch.from_numpy(HB0).to(dev), torch.from_numpy(HA_ns).to(dev), torch.from_numpy(HB_ns).to(dev)
            S_v2_t, S_v1_t, R_v2_t = torch.from_numpy(S_cf_p2).to(dev), torch.from_numpy(S_cf_p1).to(dev), torch.from_numpy(R_cf_p).to(dev)

            sAl, sBl, pAl, pBl, tl = [], [], [], [], []
            for mod, thr in f4_aux["p2_ms"]:
                with torch.no_grad():
                    sa = mod(HA0_t, R_v2_t, Msk_v2_t).cpu().numpy().reshape(n_cfd, V_cf)
                    sb = mod(HB0_t, R_v2_t, Msk_v2_t).cpu().numpy().reshape(n_cfd, V_cf)
                sAl.append(sa); sBl.append(sb); pAl.append(1.0 / (1.0 + np.exp(-sa))); pBl.append(1.0 / (1.0 + np.exp(-sb))); tl.append(thr)
            r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, "G0_P2", "w20_cf_parser_v2", np.mean(sAl, 0), np.mean(sBl, 0), np.mean(pAl, 0), np.mean(pBl, 0), float(np.mean(tl)), v_ord)
            cf_rows.append(r_cf); e5_bundle["cf_dists"]["G0_P2"] = d_cf

            for aid, mlist in list(f4_geo_mods.items()) + [(k, f4_combo_mods[k]) for k in ("C1_G1_plus_G6", "C2_G2_plus_G5", "C3_G3_plus_G6inv", "C4_G8a_plus_G1")]:
                use_ns = aid in ("G8a_ns_all", "C4_ns_all_A", "C4_G8a_plus_G1")
                ha_u, hb_u = (HAns_t, HBns_t) if use_ns else (HA0_t, HB0_t)
                for pver, st_u, at_u, mt_u in ([("w20_cf_parser_v2", S_v2_t, Act_v2_t, Msk_v2_t), ("w19_parser_v1_audit", S_v1_t, Act_v1_t, Msk_v1_t)] if aid == "G0_F3_W" else [("w20_cf_parser_v2", S_v2_t, Act_v2_t, Msk_v2_t)]):
                    sAl, sBl, pAl, pBl, aAl, aBl, tl = [], [], [], [], [], [], []
                    for mod, thr in mlist:
                        with torch.no_grad():
                            oa = mod.forward_full(ha_u, st_u, at_u, mt_u)
                            ob = mod.forward_full(hb_u, st_u, at_u, mt_u)
                        sAl.append(oa["s_signed"].cpu().numpy().reshape(n_cfd, V_cf)); sBl.append(ob["s_signed"].cpu().numpy().reshape(n_cfd, V_cf))
                        pAl.append(oa["prob"].cpu().numpy().reshape(n_cfd, V_cf)); pBl.append(ob["prob"].cpu().numpy().reshape(n_cfd, V_cf))
                        aAl.append(oa["alpha"].cpu().numpy().reshape(n_cfd, V_cf, M_cf)); aBl.append(ob["alpha"].cpu().numpy().reshape(n_cfd, V_cf, M_cf))
                        tl.append(thr)
                    r_cf, d_cf = eval_cf_panel_metrics(bkey, dname, aid if pver == "w20_cf_parser_v2" else f"{aid}__w19_v1", pver, np.mean(sAl, 0), np.mean(sBl, 0), np.mean(pAl, 0), np.mean(pBl, 0), float(np.mean(tl)), v_ord, alp_A=np.mean(aAl, 0), alp_B=np.mean(aBl, 0))
                    cf_rows.append(r_cf)
                    if pver == "w20_cf_parser_v2":
                        e5_bundle["cf_dists"][aid] = d_cf

            # ---- Privasis 6-Family Strict-Doc-Exclusion Transfer ----
            xfer_arms = [s for s in CORE_GEO_SPECS if s[0] in ("G0_F3_W", "G0_F3_A", "G1_dist_margin", "G1_infonce", "G2_segment", "G3_diag_gauss_W", "G3_diag_gauss_A", "G4_rel_disp", "G5_vc", "G6_bce_aug_ctrl", "G6_all", "G8a_ns_all")]
            agg_x = collections.defaultdict(list)
            for fi, fam in enumerate(pz_fams):
                excl = fam_docs[fam]
                te_u = np.array([m["attr_family"] == fam for m in mb], dtype=bool)
                non_ex = np.array([m["doc_id"] not in excl for m in mb], dtype=bool)
                rem_d = sorted(set(mb[i]["doc_id"] for i in np.where(non_ex)[0]))
                va_d = set(rem_d[::5])
                tr_u = non_ex & np.array([m["doc_id"] not in va_d for m in mb], dtype=bool)
                va_u = non_ex & np.array([m["doc_id"] in va_d for m in mb], dtype=bool)
                tri, vai, tei = np.concatenate([idx_b[tr_u], idx_s[tr_u]]), np.concatenate([idx_b[va_u], idx_s[va_u]]), np.concatenate([idx_b[te_u], idx_s[te_u]])
                ytr_f, yva_f = np.concatenate([y_u[tr_u], y_u[tr_u]]), np.concatenate([y_u[va_u], y_u[va_u]])
                mb_f = [mb[i] for i in np.where(te_u)[0]]
                ntu = len(mb_f)

                ph_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_n0[tri])
                pns_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_ns[tri])
                ps_f = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(C20.dedup_rows_fast(rt["S_vecs"][tri][rt["mask"][tri]], Sid_all[tri][rt["mask"][tri]]), dedup=False)
                Htr_f, Hva_f, Hte_f = ph_f.transform(H_n0[tri]), ph_f.transform(H_n0[vai]), ph_f.transform(H_n0[tei])
                HNtr_f, HNva_f, HNte_f = pns_f.transform(H_ns[tri]), pns_f.transform(H_ns[vai]), pns_f.transform(H_ns[tei])
                Str_f, Sva_f, Ste_f = E34_19.project_3d(ps_f, rt["S_vecs"][tri], rt["mask"][tri]), E34_19.project_3d(ps_f, rt["S_vecs"][vai], rt["mask"][vai]), E34_19.project_3d(ps_f, rt["S_vecs"][tei], rt["mask"][tei])
                Sp_f = E34_19.project_3d(ps_f, S_para_all[tri], rt["mask"][tri])
                cf_f, _ = build_train_cf_pairs(dname, meta, tri, Htr_f, Str_f, Sp_f, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], ytr_f, seed=20 + fi, split_label=f"pz_unseen_{fam}")

                _, pn1_f, tn1_f, _ = C19.fit_predict_logreg_gpu(H_n1[tri], ytr_f, H_n1[vai], yva_f, H_n1[tei], c_grid, device=device)
                agg_x["G0_N1_logreg"].append(E1_19.eval_privasis_probs([pn1_f], [tn1_f], mb_f, do_boot=False))

                for aid, reg, _, stype, gl, lay, uaug in xfer_arms:
                    Hu_tr, Hu_va, Hu_te = (HNtr_f, HNva_f, HNte_f) if lay == "NS_all" else (Htr_f, Hva_f, Hte_f)
                    rx = select_lambda_and_train_seeds(aid, Hu_tr, Str_f, rt["act_parsed"][tri], rt["mask"][tri], rt["gold_app"][tri], ytr_f, Uid_all[tri], Sid_all[tri], Hu_va, Sva_f, rt["act_parsed"][vai], rt["mask"][vai], yva_f, Hu_te, Ste_f, rt["act_parsed"][tei], rt["mask"][tei], seeds, opt_cfg, geo_cfg, device, reg, stype, gl, rank=rank, cf_train=cf_f if (uaug or any(g.startswith("g6_") for g in gl)) else None, use_cf_bce_aug=uaug, fixed_lam=best_lams.get(aid, 0.0))
                    m_dec = E1_19.eval_privasis_probs(rx["probs"], rx["thrs"], mb_f, do_boot=False)
                    m_app = C19.compute_applicability_metrics(np.mean(np.stack(rx["rel_logits"], 0), 0)[:ntu], rt["mask"][idx_b[te_u]], rt["gold_app"][idx_b[te_u]])
                    agg_x[aid].append({**m_dec, **m_app})

            for aid, flist in agg_x.items():
                row = {"backbone": bkey, "dataset": dname, "transfer_regime": "unseen_strict_doc_excl", "arm_id": aid, "status": "COMPLETED", "n_folds": len(flist), "n": int(sum(x["n"] for x in flist))}
                for mk in ("auroc", "macro_f1", "within_policy_auroc", "paraphrase_flip", "paraphrase_both_correct", "app_auroc", "top1_acc", "mrr"):
                    vs = [x[mk] for x in flist if x.get(mk) is not None]
                    row[mk] = round(float(np.mean(vs)), 6) if vs else None
                    row[f"{mk}_sd"] = round(float(np.std(vs)), 6) if len(vs) > 1 else 0.0
                transfer_rows.append(row)

            # Save fold-4 raw/proj arrays & full OOF metadata in E5 bundle
            e5_bundle.update({
                "H_tr_raw": fd4["Htr"].astype(np.float32), "H_va_raw": fd4["Hva"].astype(np.float32), "H_te_raw": fd4["Hte"].astype(np.float32),
                "S_tr_raw": fd4["Str"].astype(np.float32), "S_va_raw": fd4["Sva"].astype(np.float32), "S_te_raw": fd4["Ste"].astype(np.float32),
                "Act_tr": rt["act_parsed"][fd4["tri"]], "Act_va": rt["act_parsed"][fd4["vai"]], "Act_te": rt["act_parsed"][fd4["tei"]],
                "Mask_tr": rt["mask"][fd4["tri"]], "Mask_va": rt["mask"][fd4["vai"]], "Mask_te": rt["mask"][fd4["tei"]],
                "Gapp_tr": rt["gold_app"][fd4["tri"]], "Gapp_va": rt["gold_app"][fd4["vai"]], "Gapp_te": rt["gold_app"][fd4["tei"]],
                "y_tr": fd4["ytr"], "y_va": fd4["yva"], "y_te": y_2arm[fd4["te_m"]],
                "mb": mb, "y_u": y_u, "ph_basis": fd4["ph"].basis, "ph_sc2_scale": fd4["ph"].sc2.scale_,
            })

        torch.save(e5_bundle, bundles_dir / f"{bkey}__{dname}__e5_bundle.pt")
        print(f"  [E3/E4/{bkey}/{dname}] COMPLETE in {time.time() - t_ds:.1f}s | screen={len(screen_rows)} combo={len(combo_rows)} xfer={len(transfer_rows)} cf={len(cf_rows)}", flush=True)

    return screen_rows, combo_rows, transfer_rows, cf_rows, curve_rows, cf_train_mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / manifest["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    sc, cb, xf, cf, crv, cfm = run_screen_for_backbone(args.backbone, manifest, WS, args.device)
    C19.write_csv(out_dir / f"geometry_screen_metrics_{args.backbone}.csv", sc)
    C19.write_csv(out_dir / f"combination_metrics_{args.backbone}.csv", cb)
    C19.write_csv(out_dir / f"transfer_metrics_{args.backbone}.csv", xf)
    C19.write_csv(out_dir / f"counterfactual_metrics_{args.backbone}.csv", cf)
    C19.write_csv(out_dir / f"training_curves_{args.backbone}.csv", crv)
    C18.write_jsonl(out_dir / f"counterfactual_train_manifest_{args.backbone}.jsonl", cfm)
    print(f"[E3/E4/{args.backbone}] ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
