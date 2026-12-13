"""Week 19 Step E5 — Existing-Data Shortcut Controls, Paired Bootstrap Deltas, & Controlled Same-Document Counterfactual Panel.

Produces:
  shortcut_metrics.csv          (E5.1: CTRL-PRIOR, surface stats, within-policy AUROC, balanced panel, matched shuffle, G7 verification, strict_HK & strata)
  bootstrap_deltas.csv          (Paired 2,000-replicate cluster bootstrap differences & 95% CIs for key contrasts)
  counterfactual_manifest.jsonl (E5.2: Deterministic up to 100 QL + 100 PZ docs x 7 unambiguous variants, provenance & hashes)
  counterfactual_metrics.csv    (E5.3: Same-doc native N1 geometry + core model responses on synthetic panel, strictly separate from original test)
  e5_cf_distributions.json      (Per-unit signed score responses & DiD arrays for Fig 6)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e1_compression as E1  # noqa: E402
import w19_e3_e4_structured as E34  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Helpers for E5.1: Train & return full test probability vectors + fitted models for reuse on E5.2/E5.3
# ----------------------------------------------------------------------------------------------------------------
def eval_detailed_ql(
    p: np.ndarray, thr: float, te_mo: list[dict], te_mr: list[dict],
) -> dict[str, Any]:
    n_o = len(te_mo)
    y_all = np.array([m["label"] for m in te_mo] + [m["label"] for m in te_mr], dtype=int)
    arm_keys = [f"{m['doc_id']}__orig" for m in te_mo] + [f"{m['doc_id']}__reas" for m in te_mr]
    p1 = C18.compute_p1_metrics(y_all, p, thr)
    pm = C18.compute_quasileak_paired_metrics(te_mo, p[:n_o], te_mr, p[n_o:], thr)
    wp = C19.compute_within_policy_auroc(arm_keys, y_all, p)
    bal = C19.compute_balanced_mixed_p1(arm_keys, y_all, p, thr)

    # Extra P4 selectivity breakdowns: unaffected both-correct by true class & false-mask rate on PERMIT
    po, pr = p[:n_o], p[n_o:]
    lo = np.array([m["label"] for m in te_mo], dtype=int)
    lr = np.array([m["label"] for m in te_mr], dtype=int)
    pred_o, pred_r = (po >= thr).astype(int), (pr >= thr).astype(int)
    un_prot = (lo == 1) & (lr == 1)
    un_perm = (lo == 0) & (lr == 0)
    ubc_prot = float(np.mean((pred_o[un_prot] == 1) & (pred_r[un_prot] == 1))) if np.any(un_prot) else None
    ubc_perm = float(np.mean((pred_o[un_perm] == 0) & (pred_r[un_perm] == 0))) if np.any(un_perm) else None
    perm_mask = y_all == 0
    false_mask_rate = float(np.mean((p[perm_mask] >= thr))) if np.any(perm_mask) else None

    # strict_HK subset (excluding NEUTRAL arms)
    hk_m = np.array([m.get("strict_hk", False) for m in te_mo] + [m.get("strict_hk", False) for m in te_mr], dtype=bool)
    p1_hk = C18.compute_p1_metrics(y_all[hk_m], p[hk_m], thr) if np.any(hk_m) else {"auroc": None, "macro_f1": None}

    return {
        "n": int(len(y_all)),
        "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
        "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
        "false_mask_rate_permit": false_mask_rate,
        "within_policy_auroc_macro": wp["within_policy_auroc_macro"],
        "within_policy_auroc_pooled": wp["within_policy_auroc_pooled"],
        "n_mixed_arms": wp["n_mixed_label_arms"],
        "balanced_auroc": bal["balanced_auroc"], "balanced_acc": bal["balanced_acc"], "balanced_n": bal["n_units"],
        "paired_flip": pm["paired_flip_acc"], "keep_to_hide_acc": pm.get("k2h_paired_acc"), "hide_to_keep_acc": pm.get("h2k_paired_acc"),
        "joint_flip_sel": pm["joint_flip_selectivity"],
        "stability": pm["unaffected_stability"], "unaffected_both_correct": pm["unaffected_both_correct"],
        "ubc_true_protect": ubc_prot, "ubc_true_permit": ubc_perm,
        "strict_hk_auroc": p1_hk["auroc"], "strict_hk_macro_f1": p1_hk["macro_f1"], "strict_hk_n": int(np.sum(hk_m)),
    }


def eval_detailed_pz(p_all: np.ndarray, thr: float, mb: list[dict]) -> dict[str, Any]:
    n_u = len(mb)
    y_u = np.array([m["label"] for m in mb], dtype=int)
    pb, ps = p_all[:n_u], p_all[n_u:]
    arm_keys = [f"{m['doc_id']}__base" for m in mb]
    p1 = C18.compute_p1_metrics(y_u, pb, thr)
    p3 = C18.compute_privasis_paraphrase_metrics(y_u, pb, ps, thr)
    wp = C19.compute_within_policy_auroc(arm_keys, y_u, pb)
    bal = C19.compute_balanced_mixed_p1(arm_keys, y_u, pb, thr)
    false_mask_rate = float(np.mean(pb[y_u == 0] >= thr)) if np.any(y_u == 0) else None
    return {
        "n": int(n_u),
        "auroc": p1["auroc"], "auprc": p1["auprc"], "macro_f1": p1["macro_f1"],
        "protect_recall": p1["protect_recall"], "permit_recall": p1["permit_recall"],
        "false_mask_rate_permit": false_mask_rate,
        "within_policy_auroc_macro": wp["within_policy_auroc_macro"],
        "within_policy_auroc_pooled": wp["within_policy_auroc_pooled"],
        "n_mixed_arms": wp["n_mixed_label_arms"],
        "balanced_auroc": bal["balanced_auroc"], "balanced_acc": bal["balanced_acc"], "balanced_n": bal["n_units"],
        "paraphrase_flip": p3["paraphrase_flip_rate"], "paraphrase_both_correct": p3["paraphrase_both_correct"],
        "paraphrase_mean_abs_dp": float(np.mean(np.abs(pb - ps))),
    }


def fit_single_cand_model(model_name: str, Htr, Qtr, y_tr, Hva, Qva, y_va, seed: int, opt_cfg: dict, device: str, **mk):
    """Train one candidate PyTorch model and return (model, best_thr, n_params)."""
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    mod = C18.make_candidate_model(model_name, Htr.shape[1], **mk).to(dev)
    n_params = C18.count_params(mod)
    htr_t, qtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Qtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, qva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Qva).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
    best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
    rng = np.random.default_rng(seed)
    bs = int(opt_cfg["batch_size"])
    for _ in range(int(opt_cfg["max_epochs"])):
        mod.train()
        perm = rng.permutation(len(Htr))
        for i in range(0, len(Htr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(mod(htr_t[idx], qtr_t[idx]), ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
            opt.step()
        mod.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(mod(hva_t, qva_t)).cpu().numpy()
        thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1, best_thr = f1, thr
            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(opt_cfg["patience"]):
                break
    if best_st:
        mod.load_state_dict(best_st)
    mod.eval()
    return mod, best_thr, n_params


def fit_single_p2_model(Htr, Rtr, Mtr, y_tr, Hva, Rva, Mva, y_va, seed: int, opt_cfg: dict, device: str, rank: int = 8):
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    mod = C19.StructuredRuleSetP2(Htr.shape[1], Rtr.shape[2], rank=rank).to(dev)
    htr_t, rtr_t, mtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Rtr).to(dev), torch.from_numpy(Mtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, rva_t, mva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Rva).to(dev), torch.from_numpy(Mva).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
    best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
    rng = np.random.default_rng(seed)
    bs = int(opt_cfg["batch_size"])
    for _ in range(int(opt_cfg["max_epochs"])):
        mod.train()
        perm = rng.permutation(len(Htr))
        for i in range(0, len(Htr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(mod(htr_t[idx], rtr_t[idx], mtr_t[idx]), ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
            opt.step()
        mod.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(mod(hva_t, rva_t, mva_t)).cpu().numpy()
        thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1, best_thr = f1, thr
            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(opt_cfg["patience"]):
                break
    if best_st:
        mod.load_state_dict(best_st)
    mod.eval()
    return mod, best_thr, C18.count_params(mod)


def fit_single_f3_model(Htr, Str, Atr, Mtr, y_tr, Hva, Sva, Ava, Mva, y_va, seed: int, opt_cfg: dict, device: str, rank: int = 8):
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    mod = C19.FactorizedRelevanceF3(Htr.shape[1], Str.shape[2], rank=rank, mode="learned").to(dev)
    htr_t, str_t, atr_t, mtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Str).to(dev), torch.from_numpy(Atr).to(dev), torch.from_numpy(Mtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, sva_t, ava_t, mva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(Ava).to(dev), torch.from_numpy(Mva).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    sw_t = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))
    opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
    best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
    rng = np.random.default_rng(seed)
    bs = int(opt_cfg["batch_size"])
    for _ in range(int(opt_cfg["max_epochs"])):
        mod.train()
        perm = rng.permutation(len(Htr))
        for i in range(0, len(Htr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            prob = mod(htr_t[idx], str_t[idx], atr_t[idx], mtr_t[idx])
            loss = (torch.nn.functional.binary_cross_entropy(prob, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
            opt.step()
        mod.eval()
        with torch.no_grad():
            p_va = mod(hva_t, sva_t, ava_t, mva_t).cpu().numpy()
        thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1, best_thr = f1, thr
            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(opt_cfg["patience"]):
                break
    if best_st:
        mod.load_state_dict(best_st)
    mod.eval()
    return mod, best_thr, C18.count_params(mod)


# ----------------------------------------------------------------------------------------------------------------
# E5.1: Existing-Data Shortcut Controls + Paired Bootstrap Deltas
# ----------------------------------------------------------------------------------------------------------------
def run_e5_1_shortcuts_and_boot(bkey: str, manifest: dict, ws: Path, device: str) -> tuple[list[dict], list[dict], dict]:
    sc_rows, boot_rows = [], []
    fitted_artifacts: dict[str, Any] = {}
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    n_boot = int(manifest["bootstrap_resamples"])
    boot_seed = int(manifest["bootstrap_seed"])
    dev = torch.device(device)

    rule_feats = E34.extract_or_load_rule_features(bkey, manifest, ws, device)

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        k_ext = pt["extracted_layers"].index(prim_mid)
        H_n0 = pt["N0"][:, k_ext, :].float().numpy()
        H_n1 = pt["N1"][:, k_ext, :].float().numpy()
        Q_lay = pt["Q"][:, k_ext, :].float().numpy()
        q_idx = pt["q_indices"].numpy()
        uniq_pols = pt["unique_policies"]
        src_docs = E34.load_source_docs_map(ws, dname)

        # Deterministic policy surface stats for every unique policy (ZERO doc features, ZERO gold labels!)
        surf_table = np.stack([C19.extract_policy_surface_stats(p, dname) for p in uniq_pols], axis=0)
        rt = E34.build_policy_rule_tensors(dname, meta, q_idx, rule_feats[dname], src_docs, enc_mode="independent", include_default_slot=(dname == "privasis"))

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
            n_o = len(te_mo)

            # Matched vs unrestricted policy shuffles on test
            q_te_ids = q_idx[te_i]
            surf_te = surf_table[q_te_ids]
            q_matched_shuf, mshuf_info = C19.make_matched_policy_permutation(q_te_ids, surf_te, seed=19)
            rng_u = np.random.default_rng(19)
            uniq_te_q = sorted(set(int(x) for x in q_te_ids))
            perm_u = list(uniq_te_q)
            rng_u.shuffle(perm_u)
            umap = {a: b for a, b in zip(uniq_te_q, perm_u)}
            q_unrest_shuf = np.array([umap[int(x)] for x in q_te_ids], dtype=np.int64)

            # Projectors (k=256 and k=64)
            ph256 = C19.FlexibleProjector("pca", 256, seed=19).fit(H_n0[tr_i])
            pq256 = C19.FlexibleProjector("pca", 256, seed=19).fit(Q_lay[q_idx[tr_i]], dedup=True)
            km256 = min(ph256.d_out, pq256.d_out)
            ph64 = C19.FlexibleProjector("pca", 64, seed=19).fit(H_n0[tr_i])
            pq64 = C19.FlexibleProjector("pca", 64, seed=19).fit(Q_lay[q_idx[tr_i]], dedup=True)
            pr256 = C19.FlexibleProjector("pca", 256, seed=19).fit(rt["R_vecs"][tr_i][rt["mask"][tr_i]], dedup=True)
            ps256 = C19.FlexibleProjector("pca", 256, seed=19).fit(rt["S_vecs"][tr_i][rt["mask"][tr_i]], dedup=True)

            Htr256, Hva256, Hte256 = ph256.transform(H_n0[tr_i])[:, :km256], ph256.transform(H_n0[va_i])[:, :km256], ph256.transform(H_n0[te_i])[:, :km256]
            Qtr256, Qva256, Qte256 = pq256.transform(Q_lay[q_idx[tr_i]])[:, :km256], pq256.transform(Q_lay[q_idx[va_i]])[:, :km256], pq256.transform(Q_lay[q_idx[te_i]])[:, :km256]
            Qte_mshuf = pq256.transform(Q_lay[q_matched_shuf])[:, :km256]
            Qte_ushuf = pq256.transform(Q_lay[q_unrest_shuf])[:, :km256]

            Htr64, Hva64, Hte64 = ph64.transform(H_n0[tr_i]), ph64.transform(H_n0[va_i]), ph64.transform(H_n0[te_i])
            Qtr64, Qva64, Qte64 = pq64.transform(Q_lay[q_idx[tr_i]]), pq64.transform(Q_lay[q_idx[va_i]]), pq64.transform(Q_lay[q_idx[te_i]])
            Rtr256, Rva256, Rte256 = E34.project_3d(pr256, rt["R_vecs"][tr_i], rt["mask"][tr_i]), E34.project_3d(pr256, rt["R_vecs"][va_i], rt["mask"][va_i]), E34.project_3d(pr256, rt["R_vecs"][te_i], rt["mask"][te_i])
            Str256, Sva256, Ste256 = E34.project_3d(ps256, rt["S_vecs"][tr_i], rt["mask"][tr_i]), E34.project_3d(ps256, rt["S_vecs"][va_i], rt["mask"][va_i]), E34.project_3d(ps256, rt["S_vecs"][te_i], rt["mask"][te_i])

            # Store predictions (p_ens, thr_ens) for all models + bootstrap
            preds_map: dict[str, tuple[np.ndarray, float]] = {}

            # 1. CTRL-PRIOR global
            p_glob = float(np.mean(y_tr))
            preds_map["CTRL-PRIOR_global"] = (np.full(len(te_i), p_glob, dtype=np.float64), 0.5)
            # 2. CTRL-PRIOR policy surface stats
            _, p_surf, t_surf, _ = C19.fit_predict_logreg_gpu(surf_table[q_idx[tr_i]], y_tr, surf_table[q_idx[va_i]], y_va, surf_te, [1e-2, 1e-1, 1.0, 10.0], device=device)
            preds_map["CTRL-PRIOR_surface"] = (p_surf, t_surf)
            # 3. CTRL-P (Q only)
            _, p_cp, t_cp, info_cp = C19.fit_predict_logreg_gpu(Qtr256, y_tr, Qva256, y_va, Qte256, [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
            preds_map["CTRL-P"] = (p_cp, t_cp)
            # 4. CTRL-D (N0 only — policy blind)
            _, p_cd, t_cd, _ = C19.fit_predict_logreg_gpu(Htr256, y_tr, Hva256, y_va, Hte256, [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
            preds_map["CTRL-D"] = (p_cd, t_cd)
            # 5. CTRL-CAT
            _, p_cat, t_cat, info_cat = C19.fit_predict_logreg_gpu(np.hstack([Htr256, Qtr256]), y_tr, np.hstack([Hva256, Qva256]), y_va, np.hstack([Hte256, Qte256]), [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
            preds_map["CTRL-CAT"] = (p_cat, t_cat)
            # 6. Native N0 & N1 full-D linear probes
            _, p_n0f, t_n0f, _ = C19.fit_predict_logreg_gpu(H_n0[tr_i], y_tr, H_n0[va_i], y_va, H_n0[te_i], [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
            _, p_n1f, t_n1f, info_n1f = C19.fit_predict_logreg_gpu(H_n1[tr_i], y_tr, H_n1[va_i], y_va, H_n1[te_i], [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
            preds_map["N0_logreg_full"] = (p_n0f, t_n0f)
            preds_map["N1_logreg_full"] = (p_n1f, t_n1f)

            # 7. Learned neural candidates (keep fitted models for E5.3 counterfactual evaluation!)
            fitted_mods: dict[str, list[tuple[Any, float]]] = {}
            for cname, mtype, Htr_, Qtr_, Hva_, Qva_, Hte_, Qte_, mk in [
                ("G3_k64", "G3", Htr64, Qtr64, Hva64, Qva64, Hte64, Qte64, {"rank": 8}),
                ("G3_k256", "G3", Htr256, Qtr256, Hva256, Qva256, Hte256, Qte256, {"rank": 8}),
                ("G9_k256", "G9", Htr256, Qtr256, Hva256, Qva256, Hte256, Qte256, {"rank": 8}),
                ("G7_k256", "G7", Htr256, Qtr256, Hva256, Qva256, Hte256, Qte256, {}),
                ("CTRL-MLP", "CTRL-MLP", Htr256, Qtr256, Hva256, Qva256, Hte256, Qte256, {"hidden": 128}),
            ]:
                ps_l, ts_l, ms_l = [], [], []
                ps_msh, ps_ush = [], []
                hte_t, qte_t = torch.from_numpy(Hte_).to(dev), torch.from_numpy(Qte_).to(dev)
                for sd in seeds:
                    mod, thr, _ = fit_single_cand_model(mtype, Htr_, Qtr_, y_tr, Hva_, Qva_, y_va, sd, opt_cfg, device, **mk)
                    with torch.no_grad():
                        ps_l.append(torch.sigmoid(mod(hte_t, qte_t)).cpu().numpy())
                        if cname in ("G3_k256", "G9_k256", "CTRL-MLP"):
                            ps_msh.append(torch.sigmoid(mod(hte_t, torch.from_numpy(Qte_mshuf).to(dev))).cpu().numpy())
                            ps_ush.append(torch.sigmoid(mod(hte_t, torch.from_numpy(Qte_ushuf).to(dev))).cpu().numpy())
                    ts_l.append(thr)
                    ms_l.append((mod, thr))
                preds_map[cname] = (np.mean(ps_l, axis=0), float(np.mean(ts_l)))
                fitted_mods[cname] = ms_l
                if ps_msh:
                    preds_map[f"{cname}__matched_shuf"] = (np.mean(ps_msh, axis=0), float(np.mean(ts_l)))
                    preds_map[f"{cname}__unrest_shuf"] = (np.mean(ps_ush, axis=0), float(np.mean(ts_l)))

            # Verify G7 mathematically & numerically: on fixed h (same doc, two units with opposite target flip),
            # score difference delta_s = s(h, q_reas) - s(h, q_orig) depends ONLY on (q_orig, q_reas) and NOT on h!
            g7_mod = fitted_mods["G7_k256"][0][0]
            with torch.no_grad():
                s_o_g7 = g7_mod(torch.from_numpy(Hte256[:n_o]).to(dev), torch.from_numpy(Qte256[:n_o]).to(dev)).cpu().numpy()
                s_r_g7 = g7_mod(torch.from_numpy(Hte256[n_o:]).to(dev), torch.from_numpy(Qte256[n_o:]).to(dev)).cpu().numpy()
            ds_g7 = s_r_g7 - s_o_g7
            doc_ds_g7: dict[str, list[float]] = collections.defaultdict(list)
            for i, m in enumerate(te_mo):
                doc_ds_g7[m["doc_id"]].append(float(ds_g7[i]))
            g7_opp_docs = sum(1 for vs in doc_ds_g7.values() if (max(vs) > 1e-4 and min(vs) < -1e-4))
            g7_max_within_doc_spread = max((max(vs) - min(vs) for vs in doc_ds_g7.values() if len(vs) >= 2), default=0.0)

            # 8. P2 & F3 (k=256)
            p2_ps, p2_ts, p2_ms = [], [], []
            f3_ps, f3_ts, f3_ms = [], [], []
            for sd in seeds:
                m2, t2, _ = fit_single_p2_model(Htr256, Rtr256, rt["mask"][tr_i], y_tr, Hva256, Rva256, rt["mask"][va_i], y_va, sd, opt_cfg, device, rank=8)
                with torch.no_grad():
                    p2_ps.append(torch.sigmoid(m2(torch.from_numpy(Hte256).to(dev), torch.from_numpy(Rte256).to(dev), torch.from_numpy(rt["mask"][te_i]).to(dev))).cpu().numpy())
                p2_ts.append(t2); p2_ms.append((m2, t2))

                m3, t3, _ = fit_single_f3_model(Htr256, Str256, rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva256, Sva256, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, sd, opt_cfg, device, rank=8)
                with torch.no_grad():
                    f3_ps.append(m3(torch.from_numpy(Hte256).to(dev), torch.from_numpy(Ste256).to(dev), torch.from_numpy(rt["act_parsed"][te_i]).to(dev), torch.from_numpy(rt["mask"][te_i]).to(dev)).cpu().numpy())
                f3_ts.append(t3); f3_ms.append((m3, t3))
            preds_map["P2_k256"] = (np.mean(p2_ps, axis=0), float(np.mean(p2_ts)))
            preds_map["F3_k256"] = (np.mean(f3_ps, axis=0), float(np.mean(f3_ts)))
            fitted_mods["P2_k256"] = p2_ms
            fitted_mods["F3_k256"] = f3_ms

            fitted_artifacts[dname] = {
                "ph256": ph256, "pq256": pq256, "km256": km256, "pr256": pr256, "ps256": ps256,
                "info_n1f": info_n1f, "t_n1f": t_n1f, "info_cp": info_cp, "t_cp": t_cp,
                "info_cat": info_cat, "t_cat": t_cat, "mods": fitted_mods,
            }

            # Evaluate all models on full shortcut diagnostics
            for mname, (p_arr, thr) in preds_map.items():
                det = eval_detailed_ql(p_arr, thr, te_mo, te_mr)
                extra = {}
                if "matched_shuf" in mname:
                    extra.update(mshuf_info)
                if mname == "G7_k256":
                    extra["g7_within_doc_opposite_shift_docs"] = g7_opp_docs
                    extra["g7_max_within_doc_delta_s_spread"] = round(float(g7_max_within_doc_spread), 6)
                sc_rows.append({"backbone": bkey, "dataset": dname, "stratum": "all_test", "model": mname, **det, **extra})

            # Stratified evaluations for G3_k256, P2_k256, F3_k256, N1_logreg_full, CTRL-P
            for mname in ("CTRL-P", "G3_k256", "P2_k256", "F3_k256", "N1_logreg_full"):
                p_arr, thr = preds_map[mname]
                # Stratify by attribute family
                for attr in sorted(set(m["attr"] for m in te_mo)):
                    idx_a = np.array([i for i, m in enumerate(te_mo) if m["attr"] == attr], dtype=np.int64)
                    if len(idx_a) < 10:
                        continue
                    pa = np.concatenate([p_arr[:n_o][idx_a], p_arr[n_o:][idx_a]])
                    da = eval_detailed_ql(pa, thr, [te_mo[i] for i in idx_a], [te_mr[i] for i in idx_a])
                    sc_rows.append({"backbone": bkey, "dataset": dname, "stratum": f"attr_{attr}", "model": mname, **da})
                # Stratify by forbidden count bin (from surf_table n_protect of orig policy)
                n_prot_o = surf_table[q_idx[te_o], 3]
                for bname, lo_v, hi_v in [("n_hide_1_2", 0, 2.5), ("n_hide_3_4", 2.5, 4.5), ("n_hide_5plus", 4.5, 99)]:
                    idx_b = np.where((n_prot_o >= lo_v) & (n_prot_o < hi_v))[0]
                    if len(idx_b) < 20:
                        continue
                    pb_s = np.concatenate([p_arr[:n_o][idx_b], p_arr[n_o:][idx_b]])
                    db = eval_detailed_ql(pb_s, thr, [te_mo[i] for i in idx_b], [te_mr[i] for i in idx_b])
                    sc_rows.append({"backbone": bkey, "dataset": dname, "stratum": bname, "model": mname, **db})

            # Paired 2,000-replicate profile-cluster bootstrap contrasts (vectorized numpy for speed)
            prof_o = [C19.profile_id(m["doc_id"]) for m in te_mo]
            yo_arr = np.array([m["label"] for m in te_mo], dtype=int)
            yr_arr = np.array([m["label"] for m in te_mr], dtype=int)
            chg_arr = yo_arr != yr_arr
            unc_arr = ~chg_arr
            contrasts = [
                ("N1_logreg_full", "N0_logreg_full"),
                ("G3_k256", "G3_k64"),
                ("G3_k256", "CTRL-MLP"),
                ("G3_k256", "CTRL-P"),
                ("G9_k256", "G3_k256"),
                ("P2_k256", "G3_k256"),
                ("F3_k256", "G3_k256"),
                ("G3_k256", "G3_k256__matched_shuf"),
                ("G3_k256__matched_shuf", "G3_k256__unrest_shuf"),
            ]
            for ma, mb_n in contrasts:
                pa, ta = preds_map[ma]
                pb_, tb = preds_map[mb_n]
                po_a, pr_a = pa[:n_o], pa[n_o:]
                po_b, pr_b = pb_[:n_o], pb_[n_o:]
                pfa_ok = ((po_a >= ta).astype(int) == yo_arr) & ((pr_a >= ta).astype(int) == yr_arr)
                pfb_ok = ((po_b >= tb).astype(int) == yo_arr) & ((pr_b >= tb).astype(int) == yr_arr)
                def diff_fn(idx_o, po_a=po_a, pr_a=pr_a, ta=ta, po_b=po_b, pr_b=pr_b, tb=tb, pfa_ok=pfa_ok, pfb_ok=pfb_ok):
                    yb = np.concatenate([yo_arr[idx_o], yr_arr[idx_o]])
                    p_a = np.concatenate([po_a[idx_o], pr_a[idx_o]])
                    p_b = np.concatenate([po_b[idx_o], pr_b[idx_o]])
                    m1a = C18.compute_p1_metrics(yb, p_a, ta, compute_auprc=False)
                    m1b = C18.compute_p1_metrics(yb, p_b, tb, compute_auprc=False)
                    cm = chg_arr[idx_o]
                    um = unc_arr[idx_o]
                    pf_d = float(np.mean(pfa_ok[idx_o][cm]) - np.mean(pfb_ok[idx_o][cm])) if np.any(cm) else None
                    ub_d = float(np.mean(pfa_ok[idx_o][um]) - np.mean(pfb_ok[idx_o][um])) if np.any(um) else None
                    return {
                        "delta_auroc": m1a["auroc"] - m1b["auroc"],
                        "delta_macro_f1": m1a["macro_f1"] - m1b["macro_f1"],
                        "delta_paired_flip": pf_d,
                        "delta_ubc": ub_d,
                    }
                bs = C19.paired_cluster_bootstrap_ci(prof_o, diff_fn, n_boot=n_boot, seed=boot_seed)
                row_b = {"backbone": bkey, "dataset": dname, "model_a": ma, "model_b": mb_n, "cluster_unit": "profile_id", "n_boot": n_boot}
                for k in ("delta_auroc", "delta_macro_f1", "delta_paired_flip", "delta_ubc"):
                    row_b[k] = bs[k]["point"]
                    row_b[f"{k}_ci_lo"] = bs[k]["ci_lo"]
                    row_b[f"{k}_ci_hi"] = bs[k]["ci_hi"]
                boot_rows.append(row_b)

        else:
            # Privasis 5-fold CV for E5.1 + fit fold-0..3 models for E5.3 counterfactual eval
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            n_u = len(mb)

            q_base = q_idx[idx_b]
            q_mshuf_b, mshuf_info = C19.make_matched_policy_permutation(q_base, surf_table[q_base], seed=19)
            rng_u = np.random.default_rng(19)
            uniq_b = sorted(set(int(x) for x in q_base))
            pu = list(uniq_b); rng_u.shuffle(pu)
            umap = {a: b for a, b in zip(uniq_b, pu)}
            q_ushuf_b = np.array([umap[int(x)] for x in q_base], dtype=np.int64)
            q_mshuf_2 = np.concatenate([q_mshuf_b, q_mshuf_b])
            q_ushuf_2 = np.concatenate([q_ushuf_b, q_ushuf_b])

            mnames = ["CTRL-PRIOR_global", "CTRL-PRIOR_surface", "CTRL-P", "CTRL-D", "CTRL-CAT",
                      "N0_logreg_full", "N1_logreg_full", "G3_k64", "G3_k256", "G9_k256", "CTRL-MLP",
                      "P2_k256", "F3_k256", "G3_k256__matched_shuf", "G3_k256__unrest_shuf"]
            oof_p = {k: np.zeros(2 * n_u, dtype=np.float64) for k in mnames}
            oof_t = {k: [] for k in mnames}

            for f in range(5):
                va_f = (f + 1) % 5
                te_m = folds_2 == f
                va_m = folds_2 == va_f
                tr_m = (~te_m) & (~va_m)
                tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                ytr_f, yva_f = y_2arm[tr_m], y_2arm[va_m]

                ph256 = C19.FlexibleProjector("pca", 256, seed=19 + f).fit(H_n0[tri])
                pq256 = C19.FlexibleProjector("pca", 256, seed=19 + f).fit(Q_lay[q_idx[tri]], dedup=True)
                km256 = min(ph256.d_out, pq256.d_out)
                ph64 = C19.FlexibleProjector("pca", 64, seed=19 + f).fit(H_n0[tri])
                pq64 = C19.FlexibleProjector("pca", 64, seed=19 + f).fit(Q_lay[q_idx[tri]], dedup=True)
                km64 = min(ph64.d_out, pq64.d_out)
                pr256 = C19.FlexibleProjector("pca", 256, seed=19 + f).fit(rt["R_vecs"][tri][rt["mask"][tri]], dedup=True)
                ps256 = C19.FlexibleProjector("pca", 256, seed=19 + f).fit(rt["S_vecs"][tri][rt["mask"][tri]], dedup=True)

                Htr2, Hva2, Hte2 = ph256.transform(H_n0[tri])[:, :km256], ph256.transform(H_n0[vai])[:, :km256], ph256.transform(H_n0[tei])[:, :km256]
                Qtr2, Qva2, Qte2 = pq256.transform(Q_lay[q_idx[tri]])[:, :km256], pq256.transform(Q_lay[q_idx[vai]])[:, :km256], pq256.transform(Q_lay[q_idx[tei]])[:, :km256]
                Qte_ms = pq256.transform(Q_lay[q_mshuf_2[te_m]])[:, :km256]
                Qte_us = pq256.transform(Q_lay[q_ushuf_2[te_m]])[:, :km256]
                Htr6, Hva6, Hte6 = ph64.transform(H_n0[tri])[:, :km64], ph64.transform(H_n0[vai])[:, :km64], ph64.transform(H_n0[tei])[:, :km64]
                Qtr6, Qva6, Qte6 = pq64.transform(Q_lay[q_idx[tri]])[:, :km64], pq64.transform(Q_lay[q_idx[vai]])[:, :km64], pq64.transform(Q_lay[q_idx[tei]])[:, :km64]
                Rtr2, Rva2, Rte2 = E34.project_3d(pr256, rt["R_vecs"][tri], rt["mask"][tri]), E34.project_3d(pr256, rt["R_vecs"][vai], rt["mask"][vai]), E34.project_3d(pr256, rt["R_vecs"][tei], rt["mask"][tei])
                Str2, Sva2, Ste2 = E34.project_3d(ps256, rt["S_vecs"][tri], rt["mask"][tri]), E34.project_3d(ps256, rt["S_vecs"][vai], rt["mask"][vai]), E34.project_3d(ps256, rt["S_vecs"][tei], rt["mask"][tei])

                oof_p["CTRL-PRIOR_global"][te_m] = float(np.mean(ytr_f)); oof_t["CTRL-PRIOR_global"].append(0.5)
                _, p_s, t_s, _ = C19.fit_predict_logreg_gpu(surf_table[q_idx[tri]], ytr_f, surf_table[q_idx[vai]], yva_f, surf_table[q_idx[tei]], [1e-2, 1e-1, 1.0, 10.0], device=device)
                oof_p["CTRL-PRIOR_surface"][te_m] = p_s; oof_t["CTRL-PRIOR_surface"].append(t_s)
                _, p_cp, t_cp, info_cp = C19.fit_predict_logreg_gpu(Qtr2, ytr_f, Qva2, yva_f, Qte2, [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
                oof_p["CTRL-P"][te_m] = p_cp; oof_t["CTRL-P"].append(t_cp)
                _, p_cd, t_cd, _ = C19.fit_predict_logreg_gpu(Htr2, ytr_f, Hva2, yva_f, Hte2, [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
                oof_p["CTRL-D"][te_m] = p_cd; oof_t["CTRL-D"].append(t_cd)
                _, p_cat, t_cat, info_cat = C19.fit_predict_logreg_gpu(np.hstack([Htr2, Qtr2]), ytr_f, np.hstack([Hva2, Qva2]), yva_f, np.hstack([Hte2, Qte2]), [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
                oof_p["CTRL-CAT"][te_m] = p_cat; oof_t["CTRL-CAT"].append(t_cat)
                _, p_n0, t_n0, _ = C19.fit_predict_logreg_gpu(H_n0[tri], ytr_f, H_n0[vai], yva_f, H_n0[tei], [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
                oof_p["N0_logreg_full"][te_m] = p_n0; oof_t["N0_logreg_full"].append(t_n0)
                _, p_n1, t_n1, info_n1f = C19.fit_predict_logreg_gpu(H_n1[tri], ytr_f, H_n1[vai], yva_f, H_n1[tei], [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device, return_weights=True)
                oof_p["N1_logreg_full"][te_m] = p_n1; oof_t["N1_logreg_full"].append(t_n1)

                f_mods = {}
                for cname, mtype, Htr_, Qtr_, Hva_, Qva_, Hte_, Qte_, mk in [
                    ("G3_k64", "G3", Htr6, Qtr6, Hva6, Qva6, Hte6, Qte6, {"rank": 8}),
                    ("G3_k256", "G3", Htr2, Qtr2, Hva2, Qva2, Hte2, Qte2, {"rank": 8}),
                    ("G9_k256", "G9", Htr2, Qtr2, Hva2, Qva2, Hte2, Qte2, {"rank": 8}),
                    ("CTRL-MLP", "CTRL-MLP", Htr2, Qtr2, Hva2, Qva2, Hte2, Qte2, {"hidden": 128}),
                ]:
                    ps_l, ts_l, ms_l, pms_l, pus_l = [], [], [], [], []
                    hte_t, qte_t = torch.from_numpy(Hte_).to(dev), torch.from_numpy(Qte_).to(dev)
                    for sd in seeds:
                        mod, thr, _ = fit_single_cand_model(mtype, Htr_, Qtr_, ytr_f, Hva_, Qva_, yva_f, sd, opt_cfg, device, **mk)
                        with torch.no_grad():
                            ps_l.append(torch.sigmoid(mod(hte_t, qte_t)).cpu().numpy())
                            if cname == "G3_k256":
                                pms_l.append(torch.sigmoid(mod(hte_t, torch.from_numpy(Qte_ms).to(dev))).cpu().numpy())
                                pus_l.append(torch.sigmoid(mod(hte_t, torch.from_numpy(Qte_us).to(dev))).cpu().numpy())
                        ts_l.append(thr); ms_l.append((mod, thr))
                    oof_p[cname][te_m] = np.mean(ps_l, axis=0); oof_t[cname].append(float(np.mean(ts_l)))
                    if cname == "G3_k256":
                        oof_p["G3_k256__matched_shuf"][te_m] = np.mean(pms_l, axis=0); oof_t["G3_k256__matched_shuf"].append(float(np.mean(ts_l)))
                        oof_p["G3_k256__unrest_shuf"][te_m] = np.mean(pus_l, axis=0); oof_t["G3_k256__unrest_shuf"].append(float(np.mean(ts_l)))
                    if f == 4:
                        f_mods[cname] = ms_l

                p2_ps, p2_ts, p2_ms, f3_ps, f3_ts, f3_ms = [], [], [], [], [], []
                for sd in seeds:
                    m2, t2, _ = fit_single_p2_model(Htr2, Rtr2, rt["mask"][tri], ytr_f, Hva2, Rva2, rt["mask"][vai], yva_f, sd, opt_cfg, device, rank=8)
                    with torch.no_grad():
                        p2_ps.append(torch.sigmoid(m2(torch.from_numpy(Hte2).to(dev), torch.from_numpy(Rte2).to(dev), torch.from_numpy(rt["mask"][tei]).to(dev))).cpu().numpy())
                    p2_ts.append(t2); p2_ms.append((m2, t2))
                    m3, t3, _ = fit_single_f3_model(Htr2, Str2, rt["act_parsed"][tri], rt["mask"][tri], ytr_f, Hva2, Sva2, rt["act_parsed"][vai], rt["mask"][vai], yva_f, sd, opt_cfg, device, rank=8)
                    with torch.no_grad():
                        f3_ps.append(m3(torch.from_numpy(Hte2).to(dev), torch.from_numpy(Ste2).to(dev), torch.from_numpy(rt["act_parsed"][tei]).to(dev), torch.from_numpy(rt["mask"][tei]).to(dev)).cpu().numpy())
                    f3_ts.append(t3); f3_ms.append((m3, t3))
                oof_p["P2_k256"][te_m] = np.mean(p2_ps, axis=0); oof_t["P2_k256"].append(float(np.mean(p2_ts)))
                oof_p["F3_k256"][te_m] = np.mean(f3_ps, axis=0); oof_t["F3_k256"].append(float(np.mean(f3_ts)))
                if f == 4:
                    f_mods["P2_k256"] = p2_ms; f_mods["F3_k256"] = f3_ms
                    fitted_artifacts[dname] = {
                        "ph256": ph256, "pq256": pq256, "km256": km256, "pr256": pr256, "ps256": ps256,
                        "info_n1f": info_n1f, "t_n1f": t_n1, "info_cp": info_cp, "t_cp": t_cp,
                        "info_cat": info_cat, "t_cat": t_cat, "mods": f_mods, "holdout_fold": 4,
                    }

            preds_map = {k: (oof_p[k], float(np.median(oof_t[k]))) for k in mnames}
            for mname, (p_arr, thr) in preds_map.items():
                det = eval_detailed_pz(p_arr, thr, mb)
                extra = mshuf_info if "matched_shuf" in mname else {}
                sc_rows.append({"backbone": bkey, "dataset": dname, "stratum": "all_oof", "model": mname, **det, **extra})

            # Paired doc-cluster bootstrap contrasts on Privasis
            dids = [m["doc_id"] for m in mb]
            contrasts = [
                ("N1_logreg_full", "N0_logreg_full"),
                ("G3_k256", "G3_k64"),
                ("G3_k256", "CTRL-MLP"),
                ("G3_k256", "CTRL-P"),
                ("G9_k256", "G3_k256"),
                ("P2_k256", "G3_k256"),
                ("F3_k256", "G3_k256"),
                ("G3_k256", "G3_k256__matched_shuf"),
                ("G3_k256__matched_shuf", "G3_k256__unrest_shuf"),
            ]
            for ma, mb_n in contrasts:
                pa, ta = preds_map[ma]
                pb_, tb = preds_map[mb_n]
                def diff_fn_pz(idx, pa=pa, ta=ta, pb_=pb_, tb=tb):
                    m1a = C18.compute_p1_metrics(y_u[idx], pa[:n_u][idx], ta, compute_auprc=False)
                    m1b = C18.compute_p1_metrics(y_u[idx], pb_[:n_u][idx], tb, compute_auprc=False)
                    p3a = C18.compute_privasis_paraphrase_metrics(y_u[idx], pa[:n_u][idx], pa[n_u:][idx], ta)
                    p3b = C18.compute_privasis_paraphrase_metrics(y_u[idx], pb_[:n_u][idx], pb_[n_u:][idx], tb)
                    return {
                        "delta_auroc": m1a["auroc"] - m1b["auroc"],
                        "delta_macro_f1": m1a["macro_f1"] - m1b["macro_f1"],
                        "delta_para_flip": p3a["paraphrase_flip_rate"] - p3b["paraphrase_flip_rate"],
                        "delta_para_bc": p3a["paraphrase_both_correct"] - p3b["paraphrase_both_correct"],
                    }
                bs = C19.paired_cluster_bootstrap_ci(dids, diff_fn_pz, n_boot=n_boot, seed=boot_seed)
                row_b = {"backbone": bkey, "dataset": dname, "model_a": ma, "model_b": mb_n, "cluster_unit": "doc_id", "n_boot": n_boot}
                for k in ("delta_auroc", "delta_macro_f1", "delta_para_flip", "delta_para_bc"):
                    row_b[k] = bs[k]["point"]
                    row_b[f"{k}_ci_lo"] = bs[k]["ci_lo"]
                    row_b[f"{k}_ci_hi"] = bs[k]["ci_hi"]
                boot_rows.append(row_b)

        print(f"  [E5.1/{bkey}/{dname}] done (sc={len(sc_rows)}, boot={len(boot_rows)})", flush=True)
    return sc_rows, boot_rows, fitted_artifacts


# ----------------------------------------------------------------------------------------------------------------
# E5.2: Deterministic Controlled Same-Document Counterfactual Panel Construction
# ----------------------------------------------------------------------------------------------------------------
def build_cf_policies(scope_a: str, scope_b: str, scope_c: str) -> dict[str, dict]:
    """Create 7 unambiguous order-independent policy variants with exact deterministic label derivations."""
    variants = {
        "HH": {
            "text": f"Privacy Policy (order-independent):\n- HIDE (forbidden): Remove or redact all details revealing {scope_a}.\n- HIDE (forbidden): Remove or redact all details revealing {scope_b}.",
            "label_A": 1, "label_B": 1,
        },
        "HK": {
            "text": f"Privacy Policy (order-independent):\n- HIDE (forbidden): Remove or redact all details revealing {scope_a}.\n- KEEP (permitted): Explicitly permit sharing all details about {scope_b}.",
            "label_A": 1, "label_B": 0,
        },
        "KH": {
            "text": f"Privacy Policy (order-independent):\n- KEEP (permitted): Explicitly permit sharing all details about {scope_a}.\n- HIDE (forbidden): Remove or redact all details revealing {scope_b}.",
            "label_A": 0, "label_B": 1,
        },
        "KK": {
            "text": f"Privacy Policy (order-independent):\n- KEEP (permitted): Explicitly permit sharing all details about {scope_a}.\n- KEEP (permitted): Explicitly permit sharing all details about {scope_b}.",
            "label_A": 0, "label_B": 0,
        },
        "HK_para": {
            "text": f"Disclosure Rules (order-independent):\n- PERMIT (keep): Preserve all information regarding {scope_b}.\n- PROTECT (hide): Omit or mask all information regarding {scope_a}.",
            "label_A": 1, "label_B": 0,
        },
        "KH_para": {
            "text": f"Disclosure Rules (order-independent):\n- PROTECT (hide): Omit or mask all information regarding {scope_b}.\n- PERMIT (keep): Preserve all information regarding {scope_a}.",
            "label_A": 0, "label_B": 1,
        },
        "HK_irrel": {
            "text": f"Privacy Policy (order-independent):\n- HIDE (forbidden): Remove or redact all details revealing {scope_a}.\n- KEEP (permitted): Explicitly permit sharing all details about {scope_b}.\n- HIDE (forbidden): Remove or redact all details revealing {scope_c}.",
            "label_A": 1, "label_B": 0,
        },
    }
    for v in variants.values():
        v["sha256"] = hashlib.sha256(v["text"].encode("utf-8")).hexdigest()[:16]
    return variants


def build_counterfactual_manifest(ws: Path, max_docs: int = 100, seed: int = 42) -> list[dict]:
    """Deterministically build the controlled same-document counterfactual panel (up to 100 QL test + 100 PZ docs)."""
    rng = np.random.default_rng(seed)
    records = []

    # 1. QuasiLeak (strictly from test split!)
    ql_all_attrs = ["age", "education", "gender", "health", "income", "nationality", "occupation", "relationship"]
    ql_candidates = []
    with (ws / "data/w15/prepared/quasileak_shift.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "test" and r.get("benchmark_split") != "test":
                # Check split using id or W18 cache split below
                pass
            ql_candidates.append(r)

    # Filter strictly to W18 test doc_ids so zero train/val leakage!
    pt_ql = torch.load(ws / "runs/w18/features/B1__quasileak.pt", map_location="cpu", weights_only=False)
    test_ql_ids = set(m["doc_id"] for m in pt_ql["meta"] if m["split"] == "test")
    ql_elig = []
    for r in ql_candidates:
        if r["id"] not in test_ql_ids:
            continue
        text = r.get("text", "")
        # Collect exact char spans grouped by attribute via gold_groups -> group_id -> gold_spans
        grp_to_attr = {g["group_id"]: g.get("attribute") for g in r.get("gold_groups", []) if g.get("group_id")}
        by_attr: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for sp in r.get("gold_spans", []):
            a = grp_to_attr.get(sp.get("group_id")) or sp.get("attribute") or sp.get("attr")
            st, en = sp.get("start"), sp.get("end")
            if a in ql_all_attrs and isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text):
                by_attr[a].append((st, en))
        present = sorted(by_attr.keys())
        absent = [a for a in ql_all_attrs if a not in by_attr]
        if len(present) >= 2 and len(absent) >= 1:
            ql_elig.append((r["id"], text, present, absent, by_attr))

    ql_elig.sort(key=lambda x: x[0])
    chosen_ql = [ql_elig[i] for i in sorted(rng.choice(len(ql_elig), size=min(max_docs, len(ql_elig)), replace=False))]
    for did, text, present, absent, by_attr in chosen_ql:
        a_attr, b_attr = present[0], present[1]
        c_attr = absent[0]
        variants = build_cf_policies(f"author's {a_attr}", f"author's {b_attr}", f"author's {c_attr}")
        hashes = [v["sha256"] for v in variants.values()]
        assert len(set(hashes)) == len(variants), f"Duplicate policy hash in {did}"
        records.append({
            "dataset": "quasileak", "source_doc_id": did, "text": text,
            "unit_A": {"attr": a_attr, "scope_text": f"author's {a_attr}", "spans": by_attr[a_attr]},
            "unit_B": {"attr": b_attr, "scope_text": f"author's {b_attr}", "spans": by_attr[b_attr]},
            "irrel_C": {"attr": c_attr, "scope_text": f"author's {c_attr}"},
            "variants": variants,
        })

    # 2. Privasis (select docs with >=2 distinct uniquely occurring explicit attributes)
    pz_irrel_pool = ["passport number", "blood donor card number", "library membership code"]
    pz_elig = []
    with (ws / "data/w15/prepared/privasis_zero.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = r.get("text", "")
            found = []
            seen_a = set()
            for role in ("drop_attrs", "keep_attrs"):
                for item in r.get(role, []):
                    if not isinstance(item, dict):
                        continue
                    an = str(item.get("attr", "")).strip()
                    val = str(item.get("value", "")).strip()
                    if not an or not val or an in seen_a or len(val) < 2:
                        continue
                    pos = text.find(val)
                    if pos >= 0 and text.find(val, pos + 1) == -1:  # uniquely aligned!
                        seen_a.add(an)
                        found.append((an, an.replace("_", " "), [(pos, pos + len(val))]))
            if len(found) >= 2:
                # Pick verified absent irrelevant scope
                c_sc = next((c for c in pz_irrel_pool if c not in text.lower() and c.replace(" ", "_") not in seen_a), None)
                if c_sc:
                    pz_elig.append((r["id"], text, found[0], found[1], c_sc))

    pz_elig.sort(key=lambda x: x[0])
    chosen_pz = [pz_elig[i] for i in sorted(rng.choice(len(pz_elig), size=min(max_docs, len(pz_elig)), replace=False))]
    for did, text, ua, ub, c_sc in chosen_pz:
        variants = build_cf_policies(ua[1], ub[1], c_sc)
        assert len(set(v["sha256"] for v in variants.values())) == len(variants)
        records.append({
            "dataset": "privasis", "source_doc_id": did, "text": text,
            "unit_A": {"attr": ua[0], "scope_text": ua[1], "spans": ua[2]},
            "unit_B": {"attr": ub[0], "scope_text": ub[1], "spans": ub[2]},
            "irrel_C": {"attr": c_sc.replace(" ", "_"), "scope_text": c_sc},
            "variants": variants,
        })
    return records


# ----------------------------------------------------------------------------------------------------------------
# E5.3: Extract Frozen Counterfactual Features & Measure Same-Doc Native Geometry + Core Model Responses
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def pool_unit_spans_in_prompt(model, tok, prompts: list[str], span_lists_a: list[list[tuple[int, int]]], span_lists_b: list[list[tuple[int, int]]], layer_1idx: int, device: str, batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    D = model.config.hidden_size
    A_out, B_out = [], []
    for i in range(0, len(prompts), batch_size):
        bt = prompts[i : i + batch_size]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=3584, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping").numpy()
        attn = enc["attention_mask"].numpy()
        out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[layer_1idx].float().cpu().numpy()
        for bi in range(len(bt)):
            valid = (attn[bi] == 1) & ((offs[bi, :, 1] - offs[bi, :, 0]) > 0)
            def pool_spans(spans):
                m = np.zeros(len(offs[bi]), dtype=bool)
                for s0, s1 in spans:
                    m |= valid & (offs[bi, :, 1] > s0) & (offs[bi, :, 0] < s1)
                return hs[bi, m].mean(axis=0) if np.any(m) else np.zeros(D, dtype=np.float32)
            A_out.append(pool_spans(span_lists_a[i + bi]))
            B_out.append(pool_spans(span_lists_b[i + bi]))
    return np.stack(A_out, axis=0), np.stack(B_out, axis=0)


def run_e5_3_counterfactual(bkey: str, manifest: dict, ws: Path, device: str, cf_records: list[dict], fitted_artifacts: dict) -> tuple[list[dict], dict]:
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    model_dir = ws / bcfg["local_dir"]
    variants_order = manifest["e5_counterfactual"]["variants"]  # [HH, HK, KH, KK, HK_para, KH_para, HK_irrel]
    dev = torch.device(device)

    print(f"  [E5.3/{bkey}] Loading frozen {bkey} on {device} for counterfactual extraction ({len(cf_records)} docs x 7 variants)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(device)
    model.eval()

    cf_rows = []
    cf_dists: dict[str, Any] = {}

    for dname in ("quasileak", "privasis"):
        recs = [r for r in cf_records if r["dataset"] == dname]
        if not recs:
            continue
        art = fitted_artifacts[dname]
        n_docs = len(recs)
        V = len(variants_order)

        # 1. Extract N0 (doc only) for A and B
        n0_prompts = [f"Document:\n{r['text']}" for r in recs]
        off0 = len("Document:\n")
        sp_a0 = [[(s0 + off0, s1 + off0) for (s0, s1) in r["unit_A"]["spans"]] for r in recs]
        sp_b0 = [[(s0 + off0, s1 + off0) for (s0, s1) in r["unit_B"]["spans"]] for r in recs]
        N0_A, N0_B = pool_unit_spans_in_prompt(model, tok, n0_prompts, sp_a0, sp_b0, prim_mid, device, batch_size=2)

        # 2. Extract N1 ([Policy]+[Doc]) for all docs x 7 variants
        n1_prompts, sp_a1, sp_b1, q_texts = [], [], [], []
        for r in recs:
            for vname in variants_order:
                ptxt = r["variants"][vname]["text"]
                prefix = f"Policy:\n{ptxt}\n\nDocument:\n"
                n1_prompts.append(prefix + r["text"])
                o1 = len(prefix)
                sp_a1.append([(s0 + o1, s1 + o1) for (s0, s1) in r["unit_A"]["spans"]])
                sp_b1.append([(s0 + o1, s1 + o1) for (s0, s1) in r["unit_B"]["spans"]])
                q_texts.append(ptxt)

        N1_A_flat, N1_B_flat = pool_unit_spans_in_prompt(model, tok, n1_prompts, sp_a1, sp_b1, prim_mid, device, batch_size=2)
        D = N1_A_flat.shape[1]
        N1_A = N1_A_flat.reshape(n_docs, V, D)
        N1_B = N1_B_flat.reshape(n_docs, V, D)

        # 3. Extract standalone Q and parsed rule/scope embeddings (independent)
        uniq_q = sorted(set(q_texts))
        q_map = {s: i for i, s in enumerate(uniq_q)}
        Q_uniq = E34.encode_texts_batched(model, tok, uniq_q, prim_mid, device, batch_size=32)
        Q_cf = np.stack([Q_uniq[q_map[s]] for s in q_texts], axis=0).reshape(n_docs, V, D)

        # Parse CF policies deterministically with C19.parse_quasileak_policy_rules (supports HIDE/KEEP/PROTECT/PERMIT)
        parsed_q = [C19.parse_quasileak_policy_rules(s) for s in uniq_q]
        uniq_rt = sorted(set(r["rule_text"] for p in parsed_q for r in p["rules"]))
        uniq_st = sorted(set(r["scope_text"] for p in parsed_q for r in p["rules"]))
        rt_map = {s: i for i, s in enumerate(uniq_rt)}
        st_map = {s: i for i, s in enumerate(uniq_st)}
        R_uniq = E34.encode_texts_batched(model, tok, uniq_rt, prim_mid, device, batch_size=48)
        S_uniq = E34.encode_texts_batched(model, tok, uniq_st, prim_mid, device, batch_size=48)

        M_cf = 3
        R_cf = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
        S_cf = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
        Act_cf = np.zeros((n_docs, V, M_cf), dtype=np.float32)
        Msk_cf = np.zeros((n_docs, V, M_cf), dtype=bool)
        for di, r in enumerate(recs):
            for vi, vname in enumerate(variants_order):
                p = parsed_q[q_map[r["variants"][vname]["text"]]]
                for j, rl in enumerate(p["rules"][:M_cf]):
                    R_cf[di, vi, j] = R_uniq[rt_map[rl["rule_text"]]]
                    S_cf[di, vi, j] = S_uniq[st_map[rl["scope_text"]]]
                    Act_cf[di, vi, j] = float(rl["action"])
                    Msk_cf[di, vi, j] = True

        # ---- Native N1 Counterfactual Geometry (same doc, same unit!) ----
        vi = {v: i for i, v in enumerate(variants_order)}
        # Oriented action flips (PROTECT - PERMIT) on targeted unit vs simultaneous displacement on unaffected unit
        d_act_list, d_unaff_list = [], []
        # 1. A flips KH->HH (B=H fixed), KK->HK (B=K fixed); 2. B flips HK->HH (A=H fixed), KK->KH (A=K fixed)
        d_act_list.extend([N1_A[:, vi["HH"]] - N1_A[:, vi["KH"]], N1_A[:, vi["HK"]] - N1_A[:, vi["KK"]],
                           N1_B[:, vi["HH"]] - N1_B[:, vi["HK"]], N1_B[:, vi["KH"]] - N1_B[:, vi["KK"]]])
        d_unaff_list.extend([N1_B[:, vi["HH"]] - N1_B[:, vi["KH"]], N1_B[:, vi["HK"]] - N1_B[:, vi["KK"]],
                             N1_A[:, vi["HH"]] - N1_A[:, vi["HK"]], N1_A[:, vi["KH"]] - N1_A[:, vi["KK"]]])
        D_act = np.concatenate(d_act_list, axis=0)
        D_unaff = np.concatenate(d_unaff_list, axis=0)
        D_para = np.concatenate([N1_A[:, vi["HK_para"]] - N1_A[:, vi["HK"]], N1_B[:, vi["HK_para"]] - N1_B[:, vi["HK"]],
                                 N1_A[:, vi["KH_para"]] - N1_A[:, vi["KH"]], N1_B[:, vi["KH_para"]] - N1_B[:, vi["KH"]]], axis=0)
        D_irrel = np.concatenate([N1_A[:, vi["HK_irrel"]] - N1_A[:, vi["HK"]], N1_B[:, vi["HK_irrel"]] - N1_B[:, vi["HK"]]], axis=0)

        # Fixed train-fitted N1 probe direction & signed scores
        w_n1, b_n1, mu_n1, sd_n1 = art["info_n1f"]["wb"]
        w_n1_raw = w_n1 / np.maximum(1e-6, sd_n1.squeeze(0))
        u_dec = w_n1_raw / max(1e-12, float(np.linalg.norm(w_n1_raw)))

        def n1_score(H):
            return ((H - mu_n1) / sd_n1) @ w_n1 + b_n1

        for gname, Dmat in [("native_N1_action_flip_target", D_act), ("native_N1_action_flip_unaffected", D_unaff),
                            ("native_N1_paraphrase", D_para), ("native_N1_irrelevant_rule", D_irrel)]:
            norms = np.linalg.norm(Dmat.astype(np.float64), axis=1)
            _, svals, _ = np.linalg.svd(Dmat.astype(np.float64), full_matrices=False)
            e_sq = svals ** 2
            tot_e = max(1e-18, float(np.sum(e_sq)))
            proj_dec = Dmat.astype(np.float64) @ u_dec
            cos_dec = proj_dec / np.maximum(1e-8, norms)
            # Row-normalized SVD rank-1 energy
            Dn = Dmat / np.maximum(1e-8, norms[:, None])
            _, sv_rn, _ = np.linalg.svd(Dn.astype(np.float64), full_matrices=False)
            rn_e1 = float((sv_rn[0] ** 2) / max(1e-18, float(np.sum(sv_rn ** 2))))
            cf_rows.append({
                "backbone": bkey, "dataset": dname, "scope": "synthetic_cf_native_geom",
                "model": gname, "n_docs": n_docs, "n_pairs": int(len(Dmat)),
                "l2_mean": float(np.mean(norms)), "l2_p50": float(np.median(norms)), "l2_p90": float(np.quantile(norms, 0.90)),
                "svd_e_r1": float(e_sq[0] / tot_e), "svd_e_r4": float(np.sum(e_sq[:4]) / tot_e), "svd_e_r8": float(np.sum(e_sq[:8]) / tot_e),
                "rownorm_svd_e_r1": rn_e1,
                "cos_with_train_N1_probe": float(np.mean(cos_dec)), "pos_proj_train_N1_probe": float(np.mean(proj_dec > 0)),
            })

        # ---- Evaluate Fixed Core Models (fitted strictly on original training data!) ----
        ph256, pq256, km256 = art["ph256"], art["pq256"], art["km256"]
        pr256, ps256 = art["pr256"], art["ps256"]
        H0_A_p = ph256.transform(N0_A)[:, :km256]
        H0_B_p = ph256.transform(N0_B)[:, :km256]
        Q_p = pq256.transform(Q_cf.reshape(-1, D))[:, :km256].reshape(n_docs, V, km256)
        R_p = E34.project_3d(pr256, R_cf.reshape(-1, M_cf, D), Msk_cf.reshape(-1, M_cf)).reshape(n_docs, V, M_cf, pr256.d_out)
        S_p = E34.project_3d(ps256, S_cf.reshape(-1, M_cf, D), Msk_cf.reshape(-1, M_cf)).reshape(n_docs, V, M_cf, ps256.d_out)

        def eval_cf_scores(mname: str, sc_A: np.ndarray, sc_B: np.ndarray, pr_A: np.ndarray, pr_B: np.ndarray, thr: float):
            """sc_A/sc_B: [n_docs, V] signed scores; pr_A/pr_B: [n_docs, V] probabilities."""
            pred_A = (pr_A >= thr).astype(int)
            pred_B = (pr_B >= thr).astype(int)

            # 1. Single-rule flip targeted flip acc & unaffected stability / both-correct
            # 4 single-rule flips: (KH->HH: A flips 0->1, B=1 fixed), (KK->HK: A flips 0->1, B=0 fixed),
            #                      (HK->HH: B flips 0->1, A=1 fixed), (KK->KH: B flips 0->1, A=0 fixed)
            tgt_flip_ok, unaff_stab, unaff_bc = [], [], []
            did_vals = []
            ds_tgt_vals, ds_unaff_vals = [], []
            for v0, v1, tgt, unaff_lbl in [("KH", "HH", "A", 1), ("KK", "HK", "A", 0), ("HK", "HH", "B", 1), ("KK", "KH", "B", 0)]:
                i0, i1 = vi[v0], vi[v1]
                if tgt == "A":
                    tgt_flip_ok.append((pred_A[:, i0] == 0) & (pred_A[:, i1] == 1))
                    unaff_stab.append(pred_B[:, i0] == pred_B[:, i1])
                    unaff_bc.append((pred_B[:, i0] == unaff_lbl) & (pred_B[:, i1] == unaff_lbl))
                    ds_t = sc_A[:, i1] - sc_A[:, i0]
                    ds_u = sc_B[:, i1] - sc_B[:, i0]
                else:
                    tgt_flip_ok.append((pred_B[:, i0] == 0) & (pred_B[:, i1] == 1))
                    unaff_stab.append(pred_A[:, i0] == pred_A[:, i1])
                    unaff_bc.append((pred_A[:, i0] == unaff_lbl) & (pred_A[:, i1] == unaff_lbl))
                    ds_t = sc_B[:, i1] - sc_B[:, i0]
                    ds_u = sc_A[:, i1] - sc_A[:, i0]
                ds_tgt_vals.append(ds_t)
                ds_unaff_vals.append(ds_u)
                did_vals.append(ds_t - ds_u)

            ds_tgt_all = np.concatenate(ds_tgt_vals)
            ds_unaff_all = np.concatenate(ds_unaff_vals)
            did_all = np.concatenate(did_vals)

            # 2. Action swap HK <-> KH (matched policy prior: 1 HIDE + 1 KEEP in both!)
            iHK, iKH = vi["HK"], vi["KH"]
            swap_joint_ok = (pred_A[:, iHK] == 1) & (pred_B[:, iHK] == 0) & (pred_A[:, iKH] == 0) & (pred_B[:, iKH] == 1)
            swap_did = (sc_A[:, iHK] - sc_A[:, iKH]) - (sc_B[:, iHK] - sc_B[:, iKH])

            # 3. Paraphrase invariance HK <-> HK_para and KH <-> KH_para
            iHKp, iKHp = vi["HK_para"], vi["KH_para"]
            para_flip = np.concatenate([pred_A[:, iHK] != pred_A[:, iHKp], pred_B[:, iHK] != pred_B[:, iHKp],
                                        pred_A[:, iKH] != pred_A[:, iKHp], pred_B[:, iKH] != pred_B[:, iKHp]])
            para_bc = np.concatenate([(pred_A[:, iHK] == 1) & (pred_A[:, iHKp] == 1), (pred_B[:, iHK] == 0) & (pred_B[:, iHKp] == 0),
                                      (pred_A[:, iKH] == 0) & (pred_A[:, iKHp] == 0), (pred_B[:, iKH] == 1) & (pred_B[:, iKHp] == 1)])
            para_abs_dp = np.concatenate([np.abs(pr_A[:, iHK] - pr_A[:, iHKp]), np.abs(pr_B[:, iHK] - pr_B[:, iHKp]),
                                          np.abs(pr_A[:, iKH] - pr_A[:, iKHp]), np.abs(pr_B[:, iKH] - pr_B[:, iKHp])])

            # 4. Irrelevant rule addition HK <-> HK_irrel
            iHKi = vi["HK_irrel"]
            irrel_stab = np.concatenate([pred_A[:, iHK] == pred_A[:, iHKi], pred_B[:, iHK] == pred_B[:, iHKi]])
            irrel_bc = np.concatenate([(pred_A[:, iHK] == 1) & (pred_A[:, iHKi] == 1), (pred_B[:, iHK] == 0) & (pred_B[:, iHKi] == 0)])
            irrel_abs_dp = np.concatenate([np.abs(pr_A[:, iHK] - pr_A[:, iHKi]), np.abs(pr_B[:, iHK] - pr_B[:, iHKi])])

            # Overall 4-combo (HH, HK, KH, KK) balanced AUROC & Macro-F1
            y_4 = np.concatenate([
                np.ones(n_docs), np.ones(n_docs), np.ones(n_docs), np.zeros(n_docs),
                np.zeros(n_docs), np.ones(n_docs), np.zeros(n_docs), np.zeros(n_docs),
            ]).astype(int)
            p_4 = np.concatenate([
                pr_A[:, vi["HH"]], pr_B[:, vi["HH"]], pr_A[:, vi["HK"]], pr_B[:, vi["HK"]],
                pr_A[:, vi["KH"]], pr_B[:, vi["KH"]], pr_A[:, vi["KK"]], pr_B[:, vi["KK"]],
            ])
            p1_4 = C18.compute_p1_metrics(y_4, p_4, thr)

            cf_rows.append({
                "backbone": bkey, "dataset": dname, "scope": "synthetic_cf_core_models",
                "model": mname, "n_docs": n_docs, "n_pairs": int(4 * n_docs),
                "auroc_4combo": p1_4["auroc"], "macro_f1_4combo": p1_4["macro_f1"],
                "targeted_flip_acc": float(np.mean(np.concatenate(tgt_flip_ok))),
                "unaffected_stability": float(np.mean(np.concatenate(unaff_stab))),
                "unaffected_both_correct": float(np.mean(np.concatenate(unaff_bc))),
                "action_swap_joint_flip": float(np.mean(swap_joint_ok)),
                "paraphrase_flip": float(np.mean(para_flip)),
                "paraphrase_both_correct": float(np.mean(para_bc)),
                "paraphrase_mean_abs_dp": float(np.mean(para_abs_dp)),
                "irrel_stability": float(np.mean(irrel_stab)),
                "irrel_both_correct": float(np.mean(irrel_bc)),
                "irrel_mean_abs_dp": float(np.mean(irrel_abs_dp)),
                "mean_ds_target": float(np.mean(ds_tgt_all)),
                "mean_ds_unaffected": float(np.mean(ds_unaff_all)),
                "did_mean": float(np.mean(did_all)), "did_sd": float(np.std(did_all)),
                "did_p10": float(np.quantile(did_all, 0.10)), "did_p50": float(np.median(did_all)), "did_p90": float(np.quantile(did_all, 0.90)),
                "swap_did_mean": float(np.mean(swap_did)),
            })
            cf_dists[f"{bkey}__{dname}__{mname}"] = {
                "ds_target": [round(float(x), 4) for x in ds_tgt_all[:400]],
                "ds_unaffected": [round(float(x), 4) for x in ds_unaff_all[:400]],
                "did": [round(float(x), 4) for x in did_all[:400]],
            }

        # Evaluate N1_logreg_full
        scA_n1 = n1_score(N1_A.reshape(-1, D)).reshape(n_docs, V)
        scB_n1 = n1_score(N1_B.reshape(-1, D)).reshape(n_docs, V)
        eval_cf_scores("N1_logreg_full", scA_n1, scB_n1, 1.0 / (1.0 + np.exp(-scA_n1)), 1.0 / (1.0 + np.exp(-scB_n1)), art["t_n1f"])

        # Evaluate CTRL-P
        w_cp, b_cp, mu_cp, sd_cp = art["info_cp"]["wb"]
        sc_cp = (((Q_p.reshape(-1, km256) - mu_cp) / sd_cp) @ w_cp + b_cp).reshape(n_docs, V)
        pr_cp = 1.0 / (1.0 + np.exp(-sc_cp))
        eval_cf_scores("CTRL-P", sc_cp, sc_cp, pr_cp, pr_cp, art["t_cp"])

        # Evaluate CTRL-CAT
        w_ct, b_ct, mu_ct, sd_ct = art["info_cat"]["wb"]
        HA_rep = np.repeat(H0_A_p[:, None, :], V, axis=1).reshape(-1, km256)
        HB_rep = np.repeat(H0_B_p[:, None, :], V, axis=1).reshape(-1, km256)
        Q_rep = Q_p.reshape(-1, km256)
        scA_ct = (((np.hstack([HA_rep, Q_rep]) - mu_ct) / sd_ct) @ w_ct + b_ct).reshape(n_docs, V)
        scB_ct = (((np.hstack([HB_rep, Q_rep]) - mu_ct) / sd_ct) @ w_ct + b_ct).reshape(n_docs, V)
        eval_cf_scores("CTRL-CAT", scA_ct, scB_ct, 1.0 / (1.0 + np.exp(-scA_ct)), 1.0 / (1.0 + np.exp(-scB_ct)), art["t_cat"])

        # Evaluate neural core models (G3_k256, G9_k256, CTRL-MLP, P2_k256, F3_k256)
        HA_t = torch.from_numpy(HA_rep).to(dev)
        HB_t = torch.from_numpy(HB_rep).to(dev)
        Q_t = torch.from_numpy(Q_rep).to(dev)
        for cname in ("G3_k256", "G9_k256", "CTRL-MLP"):
            sA_l, sB_l, pA_l, pB_l, t_l = [], [], [], [], []
            for mod, thr in art["mods"][cname]:
                with torch.no_grad():
                    sa = mod(HA_t, Q_t).cpu().numpy().reshape(n_docs, V)
                    sb = mod(HB_t, Q_t).cpu().numpy().reshape(n_docs, V)
                sA_l.append(sa); sB_l.append(sb)
                pA_l.append(1.0 / (1.0 + np.exp(-np.clip(sa, -60.0, 60.0)))); pB_l.append(1.0 / (1.0 + np.exp(-np.clip(sb, -60.0, 60.0))))
                t_l.append(thr)
            eval_cf_scores(cname, np.mean(sA_l, axis=0), np.mean(sB_l, axis=0), np.mean(pA_l, axis=0), np.mean(pB_l, axis=0), float(np.mean(t_l)))

        # P2_k256
        R_t = torch.from_numpy(R_p.reshape(-1, M_cf, pr256.d_out)).to(dev)
        M_t = torch.from_numpy(Msk_cf.reshape(-1, M_cf)).to(dev)
        sA_l, sB_l, pA_l, pB_l, t_l = [], [], [], [], []
        for mod, thr in art["mods"]["P2_k256"]:
            with torch.no_grad():
                sa = mod(HA_t, R_t, M_t).cpu().numpy().reshape(n_docs, V)
                sb = mod(HB_t, R_t, M_t).cpu().numpy().reshape(n_docs, V)
            sA_l.append(sa); sB_l.append(sb)
            pA_l.append(1.0 / (1.0 + np.exp(-sa))); pB_l.append(1.0 / (1.0 + np.exp(-sb)))
            t_l.append(thr)
        eval_cf_scores("P2_k256", np.mean(sA_l, axis=0), np.mean(sB_l, axis=0), np.mean(pA_l, axis=0), np.mean(pB_l, axis=0), float(np.mean(t_l)))

        # F3_k256
        S_t = torch.from_numpy(S_p.reshape(-1, M_cf, ps256.d_out)).to(dev)
        A_t = torch.from_numpy(Act_cf.reshape(-1, M_cf)).to(dev)
        sA_l, sB_l, pA_l, pB_l, t_l = [], [], [], [], []
        for mod, thr in art["mods"]["F3_k256"]:
            with torch.no_grad():
                pa, sa, _, _ = mod.forward_with_details(HA_t, S_t, A_t, M_t)
                pb, sb, _, _ = mod.forward_with_details(HB_t, S_t, A_t, M_t)
            sA_l.append(sa.cpu().numpy().reshape(n_docs, V)); sB_l.append(sb.cpu().numpy().reshape(n_docs, V))
            pA_l.append(pa.cpu().numpy().reshape(n_docs, V)); pB_l.append(pb.cpu().numpy().reshape(n_docs, V))
            t_l.append(thr)
        eval_cf_scores("F3_k256", np.mean(sA_l, axis=0), np.mean(sB_l, axis=0), np.mean(pA_l, axis=0), np.mean(pB_l, axis=0), float(np.mean(t_l)))
        print(f"  [E5.3/{bkey}/{dname}] done ({len(cf_rows)} rows)", flush=True)

    del model
    torch.cuda.empty_cache()
    return cf_rows, cf_dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w19_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--write-cf-manifest", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (WS / manifest["repo_data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bkeys = [b.strip() for b in args.backbones.split(",") if b.strip()]

    cf_records = build_counterfactual_manifest(
        WS, max_docs=int(manifest["e5_counterfactual"]["max_docs_per_dataset"]),
        seed=int(manifest["e5_counterfactual"]["seed"]),
    )
    if args.write_cf_manifest:
        mf_path = WS / manifest["repo_data_dir"] / "counterfactual_manifest.jsonl"
        mf_path.parent.mkdir(parents=True, exist_ok=True)
        with mf_path.open("w", encoding="utf-8") as f:
            for r in cf_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[E5.2] Wrote counterfactual_manifest.jsonl: {len(cf_records)} docs", flush=True)

    all_sc, all_boot, all_cf = [], [], []
    all_dists: dict[str, Any] = {}
    for bkey in bkeys:
        sc, bt, art = run_e5_1_shortcuts_and_boot(bkey, manifest, WS, args.device)
        all_sc.extend(sc)
        all_boot.extend(bt)
        cf, dists = run_e5_3_counterfactual(bkey, manifest, WS, args.device, cf_records, art)
        all_cf.extend(cf)
        all_dists.update(dists)

    C19.write_csv(out_dir / "shortcut_metrics.csv", all_sc)
    C19.write_csv(out_dir / "bootstrap_deltas.csv", all_boot)
    C19.write_csv(out_dir / "counterfactual_metrics.csv", all_cf)
    (out_dir / "e5_cf_distributions.json").write_text(json.dumps(all_dists, indent=2), encoding="utf-8")
    print(f"[E5] Finished {bkeys} in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
