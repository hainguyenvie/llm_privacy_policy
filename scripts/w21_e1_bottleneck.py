"""Week 21 Checkpoints D1 & D2 (Step E1) — Representation Bottleneck Localization (E1.1–E1.4).

Runs per-backbone on dedicated GPU (B1 on cuda:0, B2 on cuda:1 in parallel) and saves shard JSON +
matched test predictions under runs/w21/predictions/e1/, then --merge combines shards into:
  - reports/week21_data/compression_metrics.csv
  - reports/week21_data/pair_geometry.csv
  - reports/week21_data/pooling_metrics.csv
  - reports/week21_data/truncation_coverage.csv
  - reports/week21_data/readout_metrics.csv
  - reports/week21_data/layout_metrics.csv
  - reports/week21_data/w21_feature_manifest.json

Usage:
  python -u scripts/w21_e1_bottleneck.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_e1_bottleneck.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w21_e1_bottleneck.py --protocol configs/w21_protocol.yaml --merge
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
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e1_compression as E1_19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w20_common as C20  # noqa: E402
import w20_e1_headroom as E1_20  # noqa: E402
import w21_common as C21  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Shared Evaluation & Prediction Utilities
# ----------------------------------------------------------------------------------------------------------------
def _balanced_accuracy(pr: float | None, nr: float | None) -> float | None:
    if pr is None or nr is None:
        return None
    return 0.5 * (float(pr) + float(nr))


def _default_05_f1(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None, None
    r_ge = C18.compute_p1_metrics(y, p, 0.5, compute_auprc=False)["macro_f1"]
    pred_gt = (p > 0.5).astype(int)
    from sklearn.metrics import f1_score
    r_gt = float(f1_score(y, pred_gt, average="macro", zero_division=0))
    return float(r_ge), float(r_gt)


def eval_panel_metrics(
    dname: str,
    seed_probs: list[np.ndarray],
    seed_thrs: list[float],
    eval_meta_pack: dict[str, Any],
    seed_rel: list[np.ndarray] | None = None,
    gapp_eval: np.ndarray | None = None,
    mask_eval: np.ndarray | None = None,
    subset_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all §7 decision, within-policy, paired, strict-HK, and applicability metrics on matched evaluation IDs."""
    out: dict[str, Any] = {}
    p_ens = np.mean(np.stack(seed_probs, axis=0), axis=0)
    thr_ens = float(np.median(seed_thrs))

    if dname == "quasileak":
        te_mo = eval_meta_pack["te_mo"]
        te_mr = eval_meta_pack["te_mr"]
        n_o = len(te_mo)
        if subset_mask is not None:
            # subset_mask is over 2*n_o arms; restrict to paired units where both arms pass OR compute decision-only
            m_pair = subset_mask[:n_o] & subset_mask[n_o:]
            te_mo_use = [te_mo[i] for i in np.where(m_pair)[0]]
            te_mr_use = [te_mr[i] for i in np.where(m_pair)[0]]
            idx_2 = np.concatenate([np.where(m_pair)[0], n_o + np.where(m_pair)[0]])
            sp_use = [p[idx_2] for p in seed_probs]
            p_ens_use = p_ens[idx_2]
            rel_use = [r[idx_2] for r in seed_rel] if seed_rel is not None else None
            gapp_u = gapp_eval[idx_2] if gapp_eval is not None else None
            msk_u = mask_eval[idx_2] if mask_eval is not None else None
        else:
            te_mo_use, te_mr_use = te_mo, te_mr
            sp_use, p_ens_use = seed_probs, p_ens
            rel_use, gapp_u, msk_u = seed_rel, gapp_eval, mask_eval

        if len(te_mo_use) == 0:
            return {"n": 0, "status": "EMPTY_SUBSET"}

        y_all = np.array([m["label"] for m in te_mo_use + te_mr_use], dtype=int)
        if len(np.unique(y_all)) < 2:
            return {"n": int(len(y_all)), "n_protect": int((y_all == 1).sum()), "n_permit": int((y_all == 0).sum()), "status": "SINGLE_CLASS"}

        base = E1_19.eval_quasileak_probs(sp_use, seed_thrs, te_mo_use, te_mr_use, do_boot=False)
        out.update(base)
        out["balanced_accuracy"] = _balanced_accuracy(out.get("protect_recall"), out.get("permit_recall"))
        out["threshold"] = round(thr_ens, 6)
        out["n_protect"] = int((y_all == 1).sum())
        out["n_permit"] = int((y_all == 0).sum())

        # Ensemble point estimate explicitly separate from seed mean
        ens_p1 = C18.compute_p1_metrics(y_all, p_ens_use, thr_ens, compute_auprc=False)
        out["ens_auroc"] = float(ens_p1["auroc"])
        out["ens_macro_f1"] = float(ens_p1["macro_f1"])
        f1_ge, f1_gt = _default_05_f1(y_all, p_ens_use)
        out["default_05_ge_macro_f1"] = f1_ge
        out["default_05_gt_macro_f1"] = f1_gt

        # Strict H/K panel vs neutral count
        hk = C21.compute_strict_hk_metrics(te_mo_use + te_mr_use, p_ens_use, thr_ens)
        out.update(hk)
        out["n_neutral"] = int(len(y_all) - hk["n_strict_hk"])

        # Eligible mixed-label policy count
        arm_keys = [f"{m['doc_id']}__{m['policy_arm']}" for m in te_mo_use + te_mr_use]
        wp_info = C19.compute_within_policy_auroc(arm_keys, y_all, p_ens_use)
        out["n_eligible_mixed_policies"] = int(wp_info.get("n_valid_policies", 0))

    else:
        mb = eval_meta_pack["mb"]
        n_u = len(mb)
        if subset_mask is not None:
            # subset_mask may be length n_u or 2*n_u
            m_u = subset_mask[:n_u]
            mb_use = [mb[i] for i in np.where(m_u)[0]]
            idx_2 = np.concatenate([np.where(m_u)[0], n_u + np.where(m_u)[0]])
            sp_use = [p[idx_2] for p in seed_probs]
            p_ens_use = p_ens[idx_2]
            rel_use = [r[idx_2] for r in seed_rel] if seed_rel is not None else None
            gapp_u = gapp_eval[idx_2] if gapp_eval is not None else None
            msk_u = mask_eval[idx_2] if mask_eval is not None else None
        else:
            mb_use = mb
            sp_use, p_ens_use = seed_probs, p_ens
            rel_use, gapp_u, msk_u = seed_rel, gapp_eval, mask_eval

        if len(mb_use) == 0:
            return {"n": 0, "status": "EMPTY_SUBSET"}
        y_u = np.array([m["label"] for m in mb_use], dtype=int)
        if len(np.unique(y_u)) < 2:
            return {"n": int(len(y_u)), "n_protect": int((y_u == 1).sum()), "n_permit": int((y_u == 0).sum()), "status": "SINGLE_CLASS"}

        base = E1_19.eval_privasis_probs(sp_use, seed_thrs, mb_use, do_boot=False)
        out.update(base)
        out["balanced_accuracy"] = _balanced_accuracy(out.get("protect_recall"), out.get("permit_recall"))
        out["threshold"] = round(thr_ens, 6)
        out["n_protect"] = int((y_u == 1).sum())
        out["n_permit"] = int((y_u == 0).sum())

        pb_ens = p_ens_use[: len(mb_use)]
        ens_p1 = C18.compute_p1_metrics(y_u, pb_ens, thr_ens, compute_auprc=False)
        out["ens_auroc"] = float(ens_p1["auroc"])
        out["ens_macro_f1"] = float(ens_p1["macro_f1"])
        f1_ge, f1_gt = _default_05_f1(y_u, pb_ens)
        out["default_05_ge_macro_f1"] = f1_ge
        out["default_05_gt_macro_f1"] = f1_gt
        out["n_strict_hk"] = int(len(y_u))
        out["auroc_strict_hk"] = out["ens_auroc"]
        out["macro_f1_strict_hk"] = out["ens_macro_f1"]
        out["n_neutral"] = 0

        arm_keys = [f"{m['doc_id']}__base" for m in mb_use]
        wp_info = C19.compute_within_policy_auroc(arm_keys, y_u, pb_ens)
        out["n_eligible_mixed_policies"] = int(wp_info.get("n_valid_policies", 0))

    # Applicability metrics (base arm for Privasis to match W20 n_auditable=1410, all 2*n_o for QuasiLeak)
    if rel_use is not None and gapp_u is not None and msk_u is not None:
        if dname == "privasis":
            n_b = len(mb_use)
            rel_eval_list = [r[:n_b] for r in rel_use]
            ga_e, mk_e = gapp_u[:n_b], msk_u[:n_b]
        else:
            rel_eval_list = rel_use
            ga_e, mk_e = gapp_u, msk_u

        apps = [C19.compute_applicability_metrics(r, mk_e, ga_e) for r in rel_eval_list]
        for ak in ("app_auroc", "app_auprc", "top1_acc", "recall_at_1", "recall_at_3", "mrr"):
            vs = [x[ak] for x in apps if x.get(ak) is not None]
            out[ak] = float(np.mean(vs)) if vs else None
            out[f"{ak}_sd"] = float(np.std(vs, ddof=0)) if len(vs) > 1 else 0.0
        out["n_auditable_units"] = int(apps[0].get("n_auditable_units", 0)) if apps else 0
        out["n_rule_unit_pairs"] = int(apps[0].get("n_rule_unit_pairs", 0)) if apps else 0
        out["mean_cand_rules"] = round(float(mk_e.sum(axis=1).mean()), 4) if len(mk_e) else 0.0
        # Ensemble applicability
        rel_ens = np.mean(np.stack(rel_eval_list, axis=0), axis=0)
        app_ens = C19.compute_applicability_metrics(rel_ens, mk_e, ga_e)
        out["ens_app_auroc"] = app_ens.get("app_auroc")
        out["ens_top1_acc"] = app_ens.get("top1_acc")
        out["ens_mrr"] = app_ens.get("mrr")

    out["status"] = "COMPLETED"
    return out


def save_pred_npz(pred_dir: Path, name: str, probs_ens: np.ndarray, thr: float, rel_ens: np.ndarray | None = None):
    pred_dir.mkdir(parents=True, exist_ok=True)
    d = {"probs": probs_ens.astype(np.float32), "thr": np.array([thr], dtype=np.float32)}
    if rel_ens is not None:
        d["rel_logits"] = rel_ens.astype(np.float32)
    np.savez_compressed(pred_dir / f"{name}.npz", **d)


def load_dataset_splits(ws: Path, proto: dict, bkey: str, dname: str, layer: int) -> dict[str, Any]:
    """Load W18 features + W20 multi-layer scope tensors + split indices for a given (backbone, dataset, layer)."""
    w18 = torch.load(ws / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
    ml = torch.load(ws / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
    k_ext = w18["extracted_layers"].index(layer)
    l_pos = ml["layers_1idx"].index(layer)
    meta = w18["meta"]
    q_idx = w18["q_indices"].numpy()
    uniq_pols = w18["unique_policies"]
    src_docs = E34_19.load_source_docs_map(ws, dname)

    H_n0 = w18["N0"][:, k_ext, :].float().numpy()
    H_n1 = w18["N1"][:, k_ext, :].float().numpy()
    H_n2 = w18["N2"][:, k_ext, :].float().numpy()
    rt = E1_20.build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml, l_pos, src_docs)

    # Audit which policy scopes have zero action leakage (deep scope audit)
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    pol_clean = []
    for p in uniq_pols:
        rules = parser(p)["rules"]
        clean = all(C21.audit_single_scope_deep(r["scope_text"])["is_audited_action_free"] for r in rules)
        pol_clean.append(clean)
    meta_action_free = np.array([pol_clean[int(q_idx[i])] for i in range(len(meta))], dtype=bool)

    pack: dict[str, Any] = {
        "w18": w18, "ml": ml, "meta": meta, "q_idx": q_idx, "uniq_pols": uniq_pols, "src_docs": src_docs,
        "H_n0": H_n0, "H_n1": H_n1, "H_n2": H_n2, "rt": rt,
        "S_all": rt["S_vecs"], "Act": rt["act_parsed"], "Msk": rt["mask"], "Gapp": rt["gold_app"],
        "scope_ids": rt["scope_text_ids"], "meta_action_free": meta_action_free,
    }

    if dname == "quasileak":
        tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_i = np.concatenate([tr_o, tr_r])
        va_i = np.concatenate([va_o, va_r])
        te_i = np.concatenate([te_o, te_r])
        pack["splits"] = [{
            "fold": 0, "tr_i": tr_i, "va_i": va_i, "te_i": te_i,
            "y_tr": np.array([meta[i]["label"] for i in tr_i], dtype=int),
            "y_va": np.array([meta[i]["label"] for i in va_i], dtype=int),
            "y_te": np.array([meta[i]["label"] for i in te_i], dtype=int),
            "te_pos_in_eval": np.arange(len(te_i), dtype=np.int64),
        }]
        pack["eval_len"] = len(te_i)
        pack["eval_indices"] = te_i
        pack["eval_meta_pack"] = {"te_mo": te_mo, "te_mr": te_mr}
    else:
        idx_b, idx_s, mb, ms = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        idx_2 = np.concatenate([idx_b, idx_s])
        y_u = np.array([m["label"] for m in mb], dtype=int)
        y_2 = np.concatenate([y_u, y_u])
        folds_u = np.array([m["fold"] for m in mb], dtype=int)
        folds_2 = np.concatenate([folds_u, folds_u])
        splits = []
        for f in range(5):
            va_f = (f + 1) % 5
            te_m = folds_2 == f
            va_m = folds_2 == va_f
            tr_m = (~te_m) & (~va_m)
            splits.append({
                "fold": f, "tr_i": idx_2[tr_m], "va_i": idx_2[va_m], "te_i": idx_2[te_m],
                "y_tr": y_2[tr_m], "y_va": y_2[va_m], "y_te": y_2[te_m],
                "te_pos_in_eval": np.where(te_m)[0],
            })
        pack["splits"] = splits
        pack["eval_len"] = len(idx_2)
        pack["eval_indices"] = idx_2
        pack["eval_meta_pack"] = {"mb": mb, "ms": ms}
    return pack


def _dedup_train_h(H: np.ndarray, meta: list[dict], tr_i: np.ndarray) -> np.ndarray:
    """Deduplicate unit vectors H on (doc_id, unit_id) so identical N0 vectors across arms aren't double-counted."""
    seen = set()
    keep = []
    for pos, gi in enumerate(tr_i):
        k = (meta[int(gi)]["doc_id"], meta[int(gi)]["unit_id"])
        if k not in seen:
            seen.add(k)
            keep.append(pos)
    return H[keep]


def eval_cosine_similarity_across_splits(
    dname: str, pack: dict[str, Any], sim_fn_per_split,
    temp_mode: str = "adam_bce_val_f1", fixed_temp: float | None = None,
    device: str = "cuda:0",
) -> tuple[np.ndarray, float, np.ndarray, list[dict[str, Any]]]:
    """Run any cosine/similarity scorer across 1 split (QuasiLeak) or 5 folds (Privasis) with strict train/val temp fitting."""
    N_ev = pack["eval_len"]
    M = pack["Msk"].shape[1]
    oof_p = np.zeros(N_ev, dtype=np.float64)
    oof_rel = np.zeros((N_ev, M), dtype=np.float32)
    oof_sim = np.zeros((N_ev, M), dtype=np.float32)
    thrs, temps, extras = [], [], []
    Act, Msk = pack["Act"], pack["Msk"]

    for sp in pack["splits"]:
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        sim_tr, sim_va, sim_te, info = sim_fn_per_split(sp)
        if fixed_temp is not None:
            t_best = float(fixed_temp)
            p_va, _, _, _ = C21.aggregate_similarity_to_probs(sim_va, Act[va_i], Msk[va_i], temp=t_best)
            thr, vf1 = C18.select_threshold_macro_f1(sp["y_va"], p_va)
        else:
            t_best, thr, vf1 = C21.fit_scalar_temp_on_train_val(
                sim_tr, Act[tr_i], Msk[tr_i], sp["y_tr"],
                sim_va, Act[va_i], Msk[va_i], sp["y_va"],
                mode=temp_mode, device=device,
            )
        p_te, _, _, rl_te = C21.aggregate_similarity_to_probs(sim_te, Act[te_i], Msk[te_i], temp=t_best)
        pos = sp["te_pos_in_eval"]
        oof_p[pos] = p_te
        oof_rel[pos] = rl_te
        oof_sim[pos] = sim_te
        thrs.append(float(thr))
        temps.append(float(t_best))
        info = dict(info)
        info["temp"] = round(float(t_best), 4)
        info["val_macro_f1"] = round(float(vf1), 6)
        extras.append(info)

    return oof_p, float(np.median(thrs)), oof_rel, oof_sim, extras


# ----------------------------------------------------------------------------------------------------------------
# E1.1: Matched Native Cosine & Compression Sweep + Pair Geometry + Residual Probe
# ----------------------------------------------------------------------------------------------------------------
def run_e1_1_compression(
    bkey: str, dname: str, layer: int, is_primary: bool,
    pack: dict[str, Any], proto: dict, device: str, pred_dir: Path,
) -> tuple[list[dict], list[dict]]:
    comp_rows: list[dict] = []
    geom_rows: list[dict] = []

    H_n0, S_all, Act, Msk, Gapp = pack["H_n0"], pack["S_all"], pack["Act"], pack["Msk"], pack["Gapp"]
    sc_ids, meta = pack["scope_ids"], pack["meta"]
    ev_i = pack["eval_indices"]
    D = H_n0.shape[1]

    # Reference R1 raw cosine similarity on evaluation set (for pairwise correlation & rank delta)
    sim_r1_ref, z_r1 = C21.compute_cosine_matrix(H_n0[ev_i], S_all[ev_i], Msk[ev_i])

    def _record_arm(arm_id: str, family: str, width_req: str, centering: str, basis_type: str,
                    oof_p: np.ndarray, thr: float, oof_rel: np.ndarray, oof_sim: np.ndarray,
                    extras: list[dict], params: int, fit_sec: float,
                    subset_tag: str = "all_parsed", subset_mask: np.ndarray | None = None,
                    save_key: str | None = None):
        met = eval_panel_metrics(dname, [oof_p], [thr], pack["eval_meta_pack"], [oof_rel], Gapp[ev_i], Msk[ev_i], subset_mask=subset_mask)
        if save_key and subset_tag == "all_parsed" and is_primary:
            save_pred_npz(pred_dir, save_key, oof_p, thr, oof_rel)

        # Pair geometry diagnostics on evaluation set (base arm for Privasis, all for QuasiLeak)
        ev_slice = slice(0, len(pack["eval_meta_pack"]["mb"])) if dname == "privasis" else slice(None)
        pg = C21.compute_pair_geometry_diagnostics(
            oof_sim[ev_slice], Msk[ev_i][ev_slice], Gapp[ev_i][ev_slice],
            ref_sim=sim_r1_ref[ev_slice],
        )

        # Average scalar extras across folds
        def mean_ex(k):
            vs = [x[k] for x in extras if x.get(k) is not None]
            return round(float(np.mean(vs)), 6) if vs else None

        row = {
            "backbone": bkey, "dataset": dname, "layer": layer, "is_primary_layer": is_primary,
            "subset_tag": subset_tag, "arm_id": arm_id, "arm_family": family,
            "width_req": str(width_req), "k_actual": int(round(mean_ex("k_actual") or D)),
            "train_rank": int(round(mean_ex("train_rank") or D)),
            "centering": centering, "basis_type": basis_type,
            "params": int(params), "fitted_temp": mean_ex("temp"), "val_macro_f1": mean_ex("val_macro_f1"),
            "fit_sec": round(fit_sec, 3),
            **met,
            "evr_total": mean_ex("evr_total"), "evr_h": mean_ex("evr_h"), "evr_s": mean_ex("evr_s"),
            "recon_err_h": mean_ex("recon_err_h"), "recon_err_s": mean_ex("recon_err_s"),
            "zero_norm_h": int(sum(x.get("n_zero_norm_h", 0) for x in extras)),
            "zero_norm_s": int(sum(x.get("n_zero_norm_s", 0) for x in extras)),
            "spearman_vs_r1": pg.get("spearman_vs_R1"), "pearson_vs_r1": pg.get("pearson_vs_R1"),
            "cos_pos_mean": pg.get("sim_pos_mean"), "cos_neg_mean": pg.get("sim_neg_mean"),
            "cos_gap": pg.get("sim_gap"), "matched_rank_delta_vs_r1": pg.get("mean_gold_rank"),
        }
        comp_rows.append(row)
        if subset_tag == "all_parsed" and is_primary:
            geom_rows.append({
                "backbone": bkey, "dataset": dname, "layer": layer, "arm_id": arm_id,
                "k_actual": row["k_actual"], "centering": centering, "basis_type": basis_type,
                **pg,
                "evr_total": row["evr_total"], "evr_h": row["evr_h"], "evr_s": row["evr_s"],
                "recon_err_h": row["recon_err_h"], "recon_err_s": row["recon_err_s"],
            })

    # Precompute shared PCA full SVD ONCE per split (huge speedup: slices k=64, 128, 256, 512, full_rank!)
    t_pca0 = time.time()
    shared_pca_full_by_fold = {}
    for sp in pack["splits"]:
        tr_i = sp["tr_i"]
        H_u = _dedup_train_h(H_n0[tr_i], meta, tr_i)
        S_u = C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])
        proj_full = C21.SharedSpaceProjector("R3_shared_pca", k="full_rank", center=True, weighting="balanced_50_50", seed=21).fit(H_u, S_u)
        shared_pca_full_by_fold[sp["fold"]] = (proj_full, H_u, S_u)

    # 1. R1 raw cosine (val-fitted temp & fixed temp=5.0) — run on BOTH primary and compact early/late layers
    t0 = time.time()
    def fn_r1(sp):
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        s_tr, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
        s_va, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
        s_te, zte = C21.compute_cosine_matrix(H_n0[te_i], S_all[te_i], Msk[te_i])
        return s_tr, s_va, s_te, {"k_actual": D, "train_rank": D, "evr_total": 1.0, "evr_h": 1.0, "evr_s": 1.0, "recon_err_h": 0.0, "recon_err_s": 0.0, **zte}

    p_r1, thr_r1, rel_r1, sim_r1, ex_r1 = eval_cosine_similarity_across_splits(dname, pack, fn_r1, temp_mode="adam_bce_val_f1", device=device)
    _record_arm("R1_raw_cos_val_temp", "R1", "full", "none", "identity", p_r1, thr_r1, rel_r1, sim_r1, ex_r1, 1, time.time() - t0, save_key=f"{bkey}__{dname}__e1_R1_raw_cos")

    # Action-free audited scope subset check on Privasis (or whenever some scopes flagged)
    af_mask = pack["meta_action_free"][ev_i]
    if is_primary and not np.all(af_mask):
        _record_arm("R1_raw_cos_val_temp", "R1", "full", "none", "identity", p_r1, thr_r1, rel_r1, sim_r1, ex_r1, 1, 0.0, subset_tag="audited_action_free", subset_mask=af_mask)

    # R3-256 (needed for compact early/late layers AND primary layer!)
    def _run_r3_k(k_req):
        t_k = time.time()
        def fn_r3(sp):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            pf, H_u, S_u = shared_pca_full_by_fold[sp["fold"]]
            k_act = pf.train_rank if k_req == "full_rank" else min(int(k_req), pf.train_rank, D)
            V = pf.basis[:, :k_act]  # [D, k_act]
            mu = pf.mu.astype(np.float32)
            def tr_2d(X): return (X - mu) @ V
            def tr_3d(X3, mk):
                out = np.zeros((X3.shape[0], X3.shape[1], k_act), dtype=np.float32)
                if np.any(mk):
                    out[mk] = (X3[mk] - mu) @ V
                return out
            Htr_p, Hva_p, Hte_p = tr_2d(H_n0[tr_i]), tr_2d(H_n0[va_i]), tr_2d(H_n0[te_i])
            Str_p, Sva_p, Ste_p = tr_3d(S_all[tr_i], Msk[tr_i]), tr_3d(S_all[va_i], Msk[va_i]), tr_3d(S_all[te_i], Msk[te_i])
            s_tr, _ = C21.compute_cosine_matrix(Htr_p, Str_p, Msk[tr_i])
            s_va, _ = C21.compute_cosine_matrix(Hva_p, Sva_p, Msk[va_i])
            s_te, zte = C21.compute_cosine_matrix(Hte_p, Ste_p, Msk[te_i])
            # Reconstruction error & EVR on held-out eval
            Hte_c = H_n0[te_i] - mu
            Ste_c = S_all[te_i][Msk[te_i]] - mu
            rec_h = float(np.sum((Hte_c - (Hte_c @ V) @ V.T) ** 2) / max(1e-12, np.sum(Hte_c ** 2)))
            rec_s = float(np.sum((Ste_c - (Ste_c @ V) @ V.T) ** 2) / max(1e-12, np.sum(Ste_c ** 2)))
            Hu_c = H_u - mu
            Su_c = S_u - mu
            evr_h = float(np.sum((Hu_c @ V) ** 2) / max(1e-12, np.sum(Hu_c ** 2)))
            evr_s = float(np.sum((Su_c @ V) ** 2) / max(1e-12, np.sum(Su_c ** 2)))
            return s_tr, s_va, s_te, {
                "k_actual": k_act, "train_rank": pf.train_rank,
                "evr_total": 0.5 * (evr_h + evr_s), "evr_h": evr_h, "evr_s": evr_s,
                "recon_err_h": rec_h, "recon_err_s": rec_s, **zte,
            }
        p, thr, rel, sim, ex = eval_cosine_similarity_across_splits(dname, pack, fn_r3, temp_mode="adam_bce_val_f1", device=device)
        klbl = str(k_req)
        _record_arm(
            f"R3_shared_pca_{klbl}", "R3", klbl, "shared_bal_50_50", "shared_pca",
            p, thr, rel, sim, ex, 1, time.time() - t_k,
            save_key=f"{bkey}__{dname}__e1_R3_shared_pca_{klbl}",
        )
        if is_primary and k_req == 256 and not np.all(af_mask):
            _record_arm(f"R3_shared_pca_{klbl}", "R3", klbl, "shared_bal_50_50", "shared_pca", p, thr, rel, sim, ex, 1, 0.0, subset_tag="audited_action_free", subset_mask=af_mask)

    if not is_primary:
        # Compact early/late layer replication: R1 & R3-256 only
        _run_r3_k(256)
        return comp_rows, geom_rows

    # Primary layer full sweep:
    # 1b. R1 fixed temp=5.0
    t0 = time.time()
    p_r1f, thr_r1f, rel_r1f, sim_r1f, ex_r1f = eval_cosine_similarity_across_splits(dname, pack, fn_r1, fixed_temp=5.0, device=device)
    _record_arm("R1_raw_cos_fixed_t5", "R1", "full", "none", "identity", p_r1f, thr_r1f, rel_r1f, sim_r1f, ex_r1f, 0, time.time() - t0)

    # 2. R0 historical Q0_cos exact code path (separate per-modality StandardScaler + learned temp)
    t0 = time.time()
    def fn_r0(sp):
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        ph = C19.FlexibleProjector("full", None, seed=20 + sp["fold"]).fit(H_n0[tr_i])
        ps = C19.FlexibleProjector("full", None, seed=20 + sp["fold"]).fit(
            C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False
        )
        Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
        Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
        s_tr, _ = C21.compute_cosine_matrix(Htr, Str, Msk[tr_i])
        s_va, _ = C21.compute_cosine_matrix(Hva, Sva, Msk[va_i])
        s_te, zte = C21.compute_cosine_matrix(Hte, Ste, Msk[te_i])
        return s_tr, s_va, s_te, {"k_actual": D, "train_rank": D, "evr_total": 1.0, "evr_h": 1.0, "evr_s": 1.0, "recon_err_h": 0.0, "recon_err_s": 0.0, **zte}
    p_r0, thr_r0, rel_r0, sim_r0, ex_r0 = eval_cosine_similarity_across_splits(dname, pack, fn_r0, temp_mode="adam_bce_val_f1", device=device)
    _record_arm("R0_hist_Q0_cos", "R0", "full", "separate_zscore_modality", "separate_identity", p_r0, thr_r0, rel_r0, sim_r0, ex_r0, 1, time.time() - t0, save_key=f"{bkey}__{dname}__e1_R0_hist_Q0_cos")

    # 3. R2 shared train-fitted centering (balanced 50/50 AND unweighted)
    for w_mode, tag in [("balanced_50_50", "R2_shared_center_bal"), ("unweighted", "R2_shared_center_unw")]:
        t0 = time.time()
        def fn_r2(sp, wm=w_mode):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            H_u = _dedup_train_h(H_n0[tr_i], meta, tr_i)
            S_u = C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])
            proj = C21.SharedSpaceProjector("R2_shared_center", center=True, weighting=wm, seed=21).fit(H_u, S_u)
            s_tr, _ = C21.compute_cosine_matrix(proj.transform(H_n0[tr_i]), proj.transform_3d(S_all[tr_i], Msk[tr_i]), Msk[tr_i])
            s_va, _ = C21.compute_cosine_matrix(proj.transform(H_n0[va_i]), proj.transform_3d(S_all[va_i], Msk[va_i]), Msk[va_i])
            s_te, zte = C21.compute_cosine_matrix(proj.transform(H_n0[te_i]), proj.transform_3d(S_all[te_i], Msk[te_i]), Msk[te_i])
            return s_tr, s_va, s_te, {"k_actual": D, "train_rank": proj.train_rank, "evr_total": 1.0, "evr_h": 1.0, "evr_s": 1.0, "recon_err_h": 0.0, "recon_err_s": 0.0, **zte}
        p, thr, rel, sim, ex = eval_cosine_similarity_across_splits(dname, pack, fn_r2, temp_mode="adam_bce_val_f1", device=device)
        _record_arm(tag, "R2", "full", f"shared_{w_mode}", "identity", p, thr, rel, sim, ex, 1, time.time() - t0, save_key=(f"{bkey}__{dname}__e1_{tag}" if w_mode == "balanced_50_50" else None))

    # 4. R3 shared PCA across [64, 128, 256, 512, full_rank]
    for k_req in [64, 128, 256, 512, "full_rank"]:
        _run_r3_k(k_req)

    # 4b. Held-out orthogonal PCA-256 residual probe (cosine on residual + linear decision probe on residual)
    t0 = time.time()
    def fn_r3_res(sp):
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        pf, _, _ = shared_pca_full_by_fold[sp["fold"]]
        k_act = min(256, pf.train_rank, D)
        V = pf.basis[:, :k_act]
        mu = pf.mu.astype(np.float32)
        def res_2d(X):
            Xc = X - mu
            return Xc - (Xc @ V) @ V.T
        def res_3d(X3, mk):
            out = np.zeros_like(X3, dtype=np.float32)
            if np.any(mk):
                out[mk] = res_2d(X3[mk])
            return out
        s_tr, _ = C21.compute_cosine_matrix(res_2d(H_n0[tr_i]), res_3d(S_all[tr_i], Msk[tr_i]), Msk[tr_i])
        s_va, _ = C21.compute_cosine_matrix(res_2d(H_n0[va_i]), res_3d(S_all[va_i], Msk[va_i]), Msk[va_i])
        s_te, zte = C21.compute_cosine_matrix(res_2d(H_n0[te_i]), res_3d(S_all[te_i], Msk[te_i]), Msk[te_i])
        return s_tr, s_va, s_te, {"k_actual": D - k_act, "train_rank": pf.train_rank, **zte}
    p_res, thr_res, rel_res, sim_res, ex_res = eval_cosine_similarity_across_splits(dname, pack, fn_r3_res, temp_mode="adam_bce_val_f1", device=device)
    _record_arm("R3_pca256_residual_cos", "R3_residual", "D-256", "shared_bal_50_50", "orth_residual_256", p_res, thr_res, rel_res, sim_res, ex_res, 1, time.time() - t0)

    # Also native linear logistic probe on N0 PCA-256 residual
    t0 = time.time()
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    oof_p_rl = np.zeros(pack["eval_len"], dtype=np.float64)
    thrs_rl = []
    for sp in pack["splits"]:
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        pf, _, _ = shared_pca_full_by_fold[sp["fold"]]
        k_act = min(256, pf.train_rank, D)
        V = pf.basis[:, :k_act]
        mu = pf.mu.astype(np.float32)
        def res_2d(X):
            Xc = X - mu
            return Xc - (Xc @ V) @ V.T
        _, pte_rl, t_rl, _ = C19.fit_predict_logreg_gpu(res_2d(H_n0[tr_i]), sp["y_tr"], res_2d(H_n0[va_i]), sp["y_va"], res_2d(H_n0[te_i]), c_grid, device=device)
        oof_p_rl[sp["te_pos_in_eval"]] = pte_rl
        thrs_rl.append(float(t_rl))
    met_rl = eval_panel_metrics(dname, [oof_p_rl], [float(np.median(thrs_rl))], pack["eval_meta_pack"])
    comp_rows.append({
        "backbone": bkey, "dataset": dname, "layer": layer, "is_primary_layer": True,
        "subset_tag": "all_parsed", "arm_id": "R3_pca256_residual_logreg_N0", "arm_family": "R3_residual",
        "width_req": "D-256", "k_actual": D - 256, "train_rank": D,
        "centering": "shared_bal_50_50", "basis_type": "orth_residual_logreg",
        "params": D + 1, "fitted_temp": None, "val_macro_f1": None, "fit_sec": round(time.time() - t0, 3), **met_rl,
    })

    # 5. R4 shared random orthonormal projection across [64, 128, 256, 512] (uncentered) + centered at 256
    for k_req, cent, cname in [(64, False, "R4_shared_rand_64"), (128, False, "R4_shared_rand_128"),
                               (256, False, "R4_shared_rand_256"), (256, True, "R4_shared_rand_256_centered"),
                               (512, False, "R4_shared_rand_512")]:
        t0 = time.time()
        def fn_r4(sp, kr=k_req, ct=cent):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            H_u = _dedup_train_h(H_n0[tr_i], meta, tr_i)
            S_u = C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])
            proj = C21.SharedSpaceProjector("R4_shared_rand", k=kr, center=ct, weighting="balanced_50_50", seed=21 + sp["fold"]).fit(H_u, S_u)
            s_tr, _ = C21.compute_cosine_matrix(proj.transform(H_n0[tr_i]), proj.transform_3d(S_all[tr_i], Msk[tr_i]), Msk[tr_i])
            s_va, _ = C21.compute_cosine_matrix(proj.transform(H_n0[va_i]), proj.transform_3d(S_all[va_i], Msk[va_i]), Msk[va_i])
            s_te, zte = C21.compute_cosine_matrix(proj.transform(H_n0[te_i]), proj.transform_3d(S_all[te_i], Msk[te_i]), Msk[te_i])
            return s_tr, s_va, s_te, {
                "k_actual": proj.d_out, "train_rank": proj.train_rank,
                "evr_total": proj.explained_var_total, "evr_h": proj.explained_var_h, "evr_s": proj.explained_var_s, **zte,
            }
        p, thr, rel, sim, ex = eval_cosine_similarity_across_splits(dname, pack, fn_r4, temp_mode="adam_bce_val_f1", device=device)
        _record_arm(cname, "R4", str(k_req), ("shared_bal_50_50" if cent else "none"), "shared_rand_orth", p, thr, rel, sim, ex, 1, time.time() - t0, save_key=(f"{bkey}__{dname}__e1_{cname}" if k_req == 256 else None))

    # 6. R5 historical separate-modality PCA compression path (64, 256, full)
    for k_req, klbl in [(64, "64"), (256, "256"), (None, "full")]:
        t0 = time.time()
        pm = "full" if k_req is None else "pca"
        def fn_r5(sp, kr=k_req, pmode=pm):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            ph = C19.FlexibleProjector(pmode, kr, seed=20 + sp["fold"]).fit(H_n0[tr_i])
            ps = C19.FlexibleProjector(pmode, kr, seed=20 + sp["fold"]).fit(
                C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False
            )
            Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
            Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
            dm = min(Htr.shape[1], Str.shape[2])
            s_tr, _ = C21.compute_cosine_matrix(Htr[:, :dm], Str[:, :, :dm], Msk[tr_i])
            s_va, _ = C21.compute_cosine_matrix(Hva[:, :dm], Sva[:, :, :dm], Msk[va_i])
            s_te, zte = C21.compute_cosine_matrix(Hte[:, :dm], Ste[:, :, :dm], Msk[te_i])
            return s_tr, s_va, s_te, {"k_actual": dm, "train_rank": dm, **zte}
        p, thr, rel, sim, ex = eval_cosine_similarity_across_splits(dname, pack, fn_r5, temp_mode="adam_bce_val_f1", device=device)
        _record_arm(f"R5_hist_sep_pca_{klbl}", "R5", klbl, "separate_zscore_modality", "separate_pca_unaligned", p, thr, rel, sim, ex, 1, time.time() - t0, save_key=(f"{bkey}__{dname}__e1_R5_hist_sep_pca_{klbl}" if klbl == "256" else None))

    # 7. R6 shared full-space orthogonal rotation (exact cosine invariance verification!)
    t0 = time.time()
    proj_r6 = C21.SharedSpaceProjector("R6_shared_orth_rot", seed=21).fit(H_n0[:2], S_all[0, :2])
    def fn_r6(sp):
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        s_tr, _ = C21.compute_cosine_matrix(proj_r6.transform(H_n0[tr_i]), proj_r6.transform_3d(S_all[tr_i], Msk[tr_i]), Msk[tr_i])
        s_va, _ = C21.compute_cosine_matrix(proj_r6.transform(H_n0[va_i]), proj_r6.transform_3d(S_all[va_i], Msk[va_i]), Msk[va_i])
        s_te, zte = C21.compute_cosine_matrix(proj_r6.transform(H_n0[te_i]), proj_r6.transform_3d(S_all[te_i], Msk[te_i]), Msk[te_i])
        return s_tr, s_va, s_te, {"k_actual": D, "train_rank": D, "evr_total": 1.0, "evr_h": 1.0, "evr_s": 1.0, "recon_err_h": 0.0, "recon_err_s": 0.0, **zte}
    p_r6, thr_r6, rel_r6, sim_r6, ex_r6 = eval_cosine_similarity_across_splits(dname, pack, fn_r6, temp_mode="adam_bce_val_f1", device=device)
    _record_arm("R6_shared_orth_rot", "R6", "full", "none", "shared_haar_orth_rot", p_r6, thr_r6, rel_r6, sim_r6, ex_r6, 1, time.time() - t0, save_key=f"{bkey}__{dname}__e1_R6_shared_orth_rot")

    return comp_rows, geom_rows


# ----------------------------------------------------------------------------------------------------------------
# E1.2: Pooling & Token-Level Interaction (P0–P7, untruncated vs W20 truncated, coverage & strata)
# ----------------------------------------------------------------------------------------------------------------
def _build_pooled_tensors_from_w21(pt_pool: dict, pack: dict, layer_k: int, mode_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Map unique unit/scope pooled vectors (u_p1..u_p4, s_p1..s_p4) to full [N_meta, D] and [N_meta, M, D]."""
    meta = pack["meta"]
    q_idx = pack["q_idx"]
    uniq_pols = pack["uniq_pols"]
    dname = pt_pool["dataset"]
    prim_utype = pt_pool["prim_unit_type"]
    du_to_row = pt_pool["du_to_row"]
    sc_to_row = pt_pool["scope_to_row"]
    U_tab = pt_pool[f"u_{mode_key}"][:, layer_k, :].float().numpy()
    S_tab = pt_pool[f"s_{mode_key}"][:, layer_k, :].float().numpy()
    D = U_tab.shape[1]
    N_meta = len(meta)
    M = pack["Msk"].shape[1]

    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]
    def_sr = sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]

    H = np.zeros((N_meta, D), dtype=np.float32)
    S = np.zeros((N_meta, M, D), dtype=np.float32)
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        ur = du_to_row.get((m["doc_id"], m["unit_id"]))
        if ur is not None:
            H[mi] = U_tab[ur]
        rules = parsed_pols[int(q_idx[mi])]["rules"]
        for j, rl in enumerate(rules):
            S[mi, j] = S_tab[sc_to_row[rl["scope_text"]]]
        if dname == "privasis":
            S[mi, len(rules)] = S_tab[def_sr]
    return H, S


def _run_q6_learned_token_probes(
    bkey: str, dname: str, pack: dict, ws: Path, proto: dict, device: str,
    pt_pool_w21: dict, cache_source: str,  # 'w20_trunc' or 'w21_untrunc'
) -> list[dict]:
    """Run P7 learned 64-D token probes (Q6_mean_ctrl, Q6_max_cos, Q6_tok_attn) with W and A separately."""
    rows: list[dict] = []
    meta = pack["meta"]
    q_idx = pack["q_idx"]
    uniq_pols = pack["uniq_pols"]
    Act, Msk, Gapp = pack["Act"], pack["Msk"], pack["Gapp"]
    ev_i = pack["eval_indices"]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]
    seeds = proto["seeds"]
    opt_cfg = proto["optimization"]
    dev = torch.device(device)

    # Load token table & build dense padded per-row arrays capped to observed max len
    if cache_source == "w20_trunc":
        t_obj = torch.load(ws / proto["datasets"][dname]["w20_tokens_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
        du_to_row = {tuple(k): i for i, k in enumerate(t_obj["uniq_units"])}
        sc_to_row = {s: i for i, s in enumerate(t_obj["scope_texts"])}
        U_toks_all = t_obj["unit_toks"].float().numpy()  # [Nu, Tu, D]
        U_lens_all = t_obj["unit_lens"].numpy()
        S_toks_all = t_obj["scope_toks"].float().numpy()  # [Ns, Ts, D]
        S_lens_all = t_obj["scope_lens"].numpy()
        Tu_max, Ts_max = U_toks_all.shape[1], S_toks_all.shape[1]
    else:
        du_to_row = pt_pool_w21["du_to_row"]
        sc_to_row = pt_pool_w21["scope_to_row"]
        U_lens_all = pt_pool_w21["u_lens"].numpy()
        S_lens_all = pt_pool_w21["s_lens"].numpy()
        u_flat = pt_pool_w21["u_flat_mid"].float().numpy()
        u_off = pt_pool_w21["u_offsets_mid"].numpy()
        s_flat = pt_pool_w21["s_flat_mid"].float().numpy()
        s_off = pt_pool_w21["s_offsets_mid"].numpy()
        Tu_max = int(min(128, max(1, U_lens_all.max())))
        Ts_max = int(min(128, max(1, S_lens_all.max())))
        D_raw = u_flat.shape[1]
        U_toks_all = np.zeros((len(U_lens_all), Tu_max, D_raw), dtype=np.float32)
        for r in range(len(U_lens_all)):
            L = min(Tu_max, int(U_lens_all[r]))
            if L > 0:
                U_toks_all[r, :L] = u_flat[u_off[r] : u_off[r] + L]
        S_toks_all = np.zeros((len(S_lens_all), Ts_max, D_raw), dtype=np.float32)
        for r in range(len(S_lens_all)):
            L = min(Ts_max, int(S_lens_all[r]))
            if L > 0:
                S_toks_all[r, :L] = s_flat[s_off[r] : s_off[r] + L]

    # Map every meta row to u_row and [M] s_rows
    N_meta = len(meta)
    M = Msk.shape[1]
    row_u = np.zeros(N_meta, dtype=np.int64)
    row_s = np.zeros((N_meta, M), dtype=np.int64)
    def_sr = sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        row_u[mi] = du_to_row[(m["doc_id"], m["unit_id"])]
        rules = parsed_pols[int(q_idx[mi])]["rules"]
        for j, rl in enumerate(rules):
            row_s[mi, j] = sc_to_row[rl["scope_text"]]
        if dname == "privasis":
            row_s[mi, len(rules)] = def_sr

    # Pre-project token tables per split to 64-D (same W20 Q6 64-D setup using train-only PCA on tokens!)
    split_proj_tables = {}
    for sp in pack["splits"]:
        tr_i = sp["tr_i"]
        u_tr_ids = np.unique(row_u[tr_i])
        s_tr_ids = np.unique(row_s[tr_i][Msk[tr_i]])
        u_tr_toks = np.concatenate([U_toks_all[r, : min(Tu_max, int(U_lens_all[r]))] for r in u_tr_ids if U_lens_all[r] > 0], axis=0)
        s_tr_toks = np.concatenate([S_toks_all[r, : min(Ts_max, int(S_lens_all[r]))] for r in s_tr_ids if S_lens_all[r] > 0], axis=0)
        ph = C19.FlexibleProjector("pca", 64, seed=21 + sp["fold"]).fit(u_tr_toks)
        ps = C19.FlexibleProjector("pca", 64, seed=21 + sp["fold"]).fit(s_tr_toks)
        # Transform unique tables once -> [Nu, Tu, 64] & [Ns, Ts, 64]
        Nu, Ns = U_toks_all.shape[0], S_toks_all.shape[0]
        U_p = ph.transform(U_toks_all.reshape(-1, U_toks_all.shape[-1])).reshape(Nu, Tu_max, -1).astype(np.float32)
        S_p = ps.transform(S_toks_all.reshape(-1, S_toks_all.shape[-1])).reshape(Ns, Ts_max, -1).astype(np.float32)
        Um = np.arange(Tu_max)[None, :] < np.minimum(Tu_max, U_lens_all)[:, None]
        Sm = np.arange(Ts_max)[None, :] < np.minimum(Ts_max, S_lens_all)[:, None]
        split_proj_tables[sp["fold"]] = (
            torch.from_numpy(U_p).to(dev), torch.from_numpy(Um).to(dev),
            torch.from_numpy(S_p).to(dev), torch.from_numpy(Sm).to(dev),
        )

    for mode_k in ("mean_ctrl", "max_cos", "tok_attn"):
        for sup in ("W", "A"):
            t0 = time.time()
            seed_oof_p = [np.zeros(pack["eval_len"], dtype=np.float64) for _ in seeds]
            seed_oof_rel = [np.zeros((pack["eval_len"], M), dtype=np.float32) for _ in seeds]
            seed_thrs_acc = [[] for _ in seeds]
            n_params = 0

            for sp in pack["splits"]:
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                U_tab, Um_tab, S_tab, Sm_tab = split_proj_tables[sp["fold"]]
                d_u, d_s = U_tab.shape[-1], S_tab.shape[-1]

                ru_tr, rs_tr = torch.from_numpy(row_u[tr_i]).to(dev), torch.from_numpy(row_s[tr_i]).to(dev)
                ru_va, rs_va = torch.from_numpy(row_u[va_i]).to(dev), torch.from_numpy(row_s[va_i]).to(dev)
                ru_te, rs_te = torch.from_numpy(row_u[te_i]).to(dev), torch.from_numpy(row_s[te_i]).to(dev)
                atr_t, mtr_t, gtr_t = torch.from_numpy(Act[tr_i]).to(dev), torch.from_numpy(Msk[tr_i]).to(dev), torch.from_numpy(Gapp[tr_i]).to(dev)
                ava_t, mva_t = torch.from_numpy(Act[va_i]).to(dev), torch.from_numpy(Msk[va_i]).to(dev)
                ate_t, mte_t = torch.from_numpy(Act[te_i]).to(dev), torch.from_numpy(Msk[te_i]).to(dev)
                ytr_t = torch.from_numpy(sp["y_tr"].astype(np.float32)).to(dev)
                n_pos, n_neg = max(1, int((sp["y_tr"] == 1).sum())), max(1, int((sp["y_tr"] == 0).sum()))
                sw_t = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

                bs = 64  # compact batch for token tensors on L40S
                for si, sd in enumerate(seeds):
                    torch.manual_seed(sd); np.random.seed(sd)
                    mod = C20.TokenAlignmentScorer(d_u, d_s, rank=8, mode=mode_k).to(dev)
                    n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
                    opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
                    best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0

                    def _infer(ru_x, rs_x, ax, mx):
                        ps_l, rl_l = [], []
                        with torch.no_grad():
                            for b0 in range(0, len(ru_x), bs):
                                sl = slice(b0, b0 + bs)
                                out_f = mod.forward_full(U_tab[ru_x[sl]], Um_tab[ru_x[sl]], S_tab[rs_x[sl]], Sm_tab[rs_x[sl]], ax[sl], mx[sl])
                                ps_l.append(out_f["prob"].cpu().numpy()); rl_l.append(out_f["rel_logits"].cpu().numpy())
                        return np.concatenate(ps_l, axis=0), np.concatenate(rl_l, axis=0)

                    for ep in range(int(opt_cfg["max_epochs"])):
                        mod.train()
                        perm = torch.randperm(len(tr_i), device=dev)
                        for b0 in range(0, len(tr_i), bs):
                            idx = perm[b0 : b0 + bs]
                            opt.zero_grad()
                            out_f = mod.forward_full(U_tab[ru_tr[idx]], Um_tab[ru_tr[idx]], S_tab[rs_tr[idx]], Sm_tab[rs_tr[idx]], atr_t[idx], mtr_t[idx])
                            pr, rl = out_f["prob"], out_f["rel_logits"]
                            loss = (F.binary_cross_entropy(pr, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
                            if sup == "A":
                                g_b = gtr_t[idx]; m_b = mtr_t[idx]
                                has_g = (g_b.sum(dim=-1) > 0.5)
                                if has_g.any():
                                    lp = F.log_softmax(rl[has_g].masked_fill(~m_b[has_g], -1e9), dim=-1)
                                    gt = g_b[has_g] / g_b[has_g].sum(dim=-1, keepdim=True).clamp_min(1.0)
                                    loss = loss + 0.5 * (-(gt * lp).sum(dim=-1).mean())
                            loss.backward(); opt.step()
                        mod.eval()
                        pva, _ = _infer(ru_va, rs_va, ava_t, mva_t)
                        thr_e, vf1 = C18.select_threshold_macro_f1(sp["y_va"], pva)
                        if vf1 > best_f1 + 1e-5:
                            best_f1, best_thr = vf1, thr_e
                            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                            bad = 0
                        else:
                            bad += 1
                            if bad >= int(opt_cfg["patience"]):
                                break
                    if best_st is not None:
                        mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
                    mod.eval()
                    pte, rl_te = _infer(ru_te, rs_te, ate_t, mte_t)
                    seed_oof_p[si][sp["te_pos_in_eval"]] = pte
                    seed_oof_rel[si][sp["te_pos_in_eval"]] = rl_te
                    seed_thrs_acc[si].append(float(best_thr))

            med_thrs = [float(np.median(tl)) for tl in seed_thrs_acc]
            met = eval_panel_metrics(dname, seed_oof_p, med_thrs, pack["eval_meta_pack"], seed_oof_rel, Gapp[ev_i], Msk[ev_i])
            rows.append({
                "backbone": bkey, "dataset": dname, "layer": int(pt_pool_w21["primary_layer"]),
                "is_primary_layer": True, "panel": "learned_token_64d",
                "coverage_panel": cache_source, "stratum": "all",
                "arm_id": f"P7_Q6_{mode_k}_{sup}_{cache_source}", "supervision": sup,
                "params": n_params, "fit_sec": round(time.time() - t0, 3), **met,
            })
    return rows


def run_e1_2_pooling(
    bkey: str, dname: str, ws: Path, proto: dict, device: str, pred_dir: Path,
    pack_prim: dict[str, Any],
) -> tuple[list[dict], list[dict]]:
    pool_rows: list[dict] = []
    trunc_rows: list[dict] = []

    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    comp_layers = bcfg["compact_layers_1idx"]
    pt_pool = torch.load(ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__pooling_tokens.pt", map_location="cpu", weights_only=False)
    t_w20 = torch.load(ws / proto["datasets"][dname]["w20_tokens_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)

    # 1. Truncation & coverage audit table (truncation_coverage.csv)
    u_orig = pt_pool["u_orig_lens"].numpy()
    s_orig = pt_pool["s_orig_lens"].numpy()
    w20_u_cap = int(t_w20["unit_toks"].shape[1])
    w20_s_cap = int(t_w20["scope_toks"].shape[1])
    trunc_rows.append({
        "backbone": bkey, "dataset": dname, "layer": prim_l,
        "n_uniq_units": int(len(u_orig)), "u_len_p50": float(np.median(u_orig)), "u_len_p95": float(np.percentile(u_orig, 95)), "u_len_max": int(u_orig.max()),
        "w20_u_cap": w20_u_cap, "w20_n_u_trunc": int(t_w20["n_unit_trunc"]), "w21_n_u_trunc": int(pt_pool["n_u_trunc"]),
        "n_uniq_scopes": int(len(s_orig)), "s_len_p50": float(np.median(s_orig)), "s_len_p95": float(np.percentile(s_orig, 95)), "s_len_max": int(s_orig.max()),
        "w20_s_cap": w20_s_cap, "w20_n_s_trunc": int(t_w20["n_scope_trunc"]), "w21_n_s_trunc": int(pt_pool["n_s_trunc"]),
    })

    # Build per-eval-row masks for common untruncated-in-W20 panel & strata
    meta = pack_prim["meta"]
    q_idx = pack_prim["q_idx"]
    uniq_pols = pack_prim["uniq_pols"]
    ev_i = pack_prim["eval_indices"]
    Msk, Gapp = pack_prim["Msk"], pack_prim["Gapp"]
    du_to_row = pt_pool["du_to_row"]
    sc_to_row = pt_pool["scope_to_row"]
    u_spans = pt_pool["u_span_counts"].numpy()
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]

    ev_u_len = np.zeros(len(ev_i), dtype=np.int32)
    ev_u_spans = np.zeros(len(ev_i), dtype=np.int32)
    ev_max_s_len = np.zeros(len(ev_i), dtype=np.int32)
    ev_w20_untrunc = np.ones(len(ev_i), dtype=bool)
    ev_lex_high = np.zeros(len(ev_i), dtype=bool)
    doc_texts = {d["doc_id"]: d["text"] for d in C18.load_jsonl(ws / "runs/w18/canonical_docs.jsonl") if d["dataset"] == dname}

    for pos, gi in enumerate(ev_i):
        m = meta[int(gi)]
        ur = du_to_row[(m["doc_id"], m["unit_id"])]
        ev_u_len[pos] = int(u_orig[ur])
        ev_u_spans[pos] = int(u_spans[ur])
        rules = parsed_pols[int(q_idx[gi])]["rules"]
        slens = [int(s_orig[sc_to_row[rl["scope_text"]]]) for rl in rules]
        ev_max_s_len[pos] = max(slens) if slens else 0
        if ev_u_len[pos] > w20_u_cap or ev_max_s_len[pos] > w20_s_cap:
            ev_w20_untrunc[pos] = False
        # Lexical overlap between unit text and gold-applicable scope
        txt = doc_texts.get(m["doc_id"], "")
        u_txt = " ".join(txt[a:b] for a, b in m.get("char_spans", []))
        utoks = set(C21.tokenize_lexical(u_txt))
        best_ov = 0.0
        for j, rl in enumerate(rules):
            if Gapp[gi, j] > 0.5:
                stoks = set(C21.tokenize_lexical(rl["scope_text"]))
                if utoks and stoks:
                    best_ov = max(best_ov, len(utoks & stoks) / max(1, min(len(utoks), len(stoks))))
        ev_lex_high[pos] = best_ov >= 0.5

    strata_defs = {
        "single_tok_unit": ev_u_len == 1,
        "multi_tok_unit": ev_u_len > 1,
        "single_span_group": ev_u_spans <= 1,
        "multi_span_group": ev_u_spans > 1,
        "scope_len_le8": ev_max_s_len <= 8,
        "scope_len_9_16": (ev_max_s_len >= 9) & (ev_max_s_len <= 16),
        "scope_len_gt16": ev_max_s_len > 16,
        "lex_overlap_high": ev_lex_high,
        "lex_overlap_low": ~ev_lex_high,
        "w20_truncated_case": ~ev_w20_untrunc,
        "w20_untruncated_case": ev_w20_untrunc,
    }

    # Evaluate across all 3 compact layers (full P0-P6 on primary; P1, P2, P6 on early/late)
    for ki, lay in enumerate(comp_layers):
        is_prim = (lay == prim_l)
        pack_l = pack_prim if is_prim else load_dataset_splits(ws, proto, bkey, dname, lay)
        ev_l = pack_l["eval_indices"]

        def _eval_and_log(arm_id: str, panel_type: str, oof_p: np.ndarray, thr: float, oof_rel: np.ndarray, fit_sec: float, do_strata: bool = False):
            met = eval_panel_metrics(dname, [oof_p], [thr], pack_l["eval_meta_pack"], [oof_rel], pack_l["Gapp"][ev_l], pack_l["Msk"][ev_l])
            pool_rows.append({
                "backbone": bkey, "dataset": dname, "layer": lay, "is_primary_layer": is_prim,
                "panel": panel_type, "coverage_panel": "all_valid", "stratum": "all",
                "arm_id": arm_id, "supervision": "W", "params": 1, "fit_sec": round(fit_sec, 3), **met,
            })
            if is_prim:
                save_pred_npz(pred_dir, f"{bkey}__{dname}__e1_{arm_id}", oof_p, thr, oof_rel)
                # Common untruncated-in-W20 panel
                met_un = eval_panel_metrics(dname, [oof_p], [thr], pack_l["eval_meta_pack"], [oof_rel], pack_l["Gapp"][ev_l], pack_l["Msk"][ev_l], subset_mask=ev_w20_untrunc)
                pool_rows.append({
                    "backbone": bkey, "dataset": dname, "layer": lay, "is_primary_layer": True,
                    "panel": panel_type, "coverage_panel": "common_untruncated_in_w20", "stratum": "all",
                    "arm_id": arm_id, "supervision": "W", "params": 1, "fit_sec": 0.0, **met_un,
                })
                if do_strata:
                    for sname, smask in strata_defs.items():
                        ms = eval_panel_metrics(dname, [oof_p], [thr], pack_l["eval_meta_pack"], [oof_rel], pack_l["Gapp"][ev_l], pack_l["Msk"][ev_l], subset_mask=smask)
                        pool_rows.append({
                            "backbone": bkey, "dataset": dname, "layer": lay, "is_primary_layer": True,
                            "panel": panel_type, "coverage_panel": "all_valid", "stratum": sname,
                            "arm_id": arm_id, "supervision": "W", "params": 1, "fit_sec": 0.0, **ms,
                        })

        # P0 historical (W18 N0 + W20 ml_scopes) at primary layer
        if is_prim:
            t0 = time.time()
            def fn_p0(sp):
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                return (
                    C21.compute_cosine_matrix(pack_l["H_n0"][tr_i], pack_l["S_all"][tr_i], pack_l["Msk"][tr_i])[0],
                    C21.compute_cosine_matrix(pack_l["H_n0"][va_i], pack_l["S_all"][va_i], pack_l["Msk"][va_i])[0],
                    C21.compute_cosine_matrix(pack_l["H_n0"][te_i], pack_l["S_all"][te_i], pack_l["Msk"][te_i])[0],
                    {},
                )
            p0, t_p0, r0, _, _ = eval_cosine_similarity_across_splits(dname, pack_l, fn_p0, temp_mode="adam_bce_val_f1", device=device)
            _eval_and_log("P0_hist_w18_w20", "pure_pooling", p0, t_p0, r0, time.time() - t0, do_strata=False)

        # P1–P4 pure pooling modes
        p_modes = [("p1", "P1_mean", True), ("p2", "P2_last", True), ("p3", "P3_first", False), ("p4", "P4_norm_mean", True)]
        if not is_prim:
            p_modes = [("p1", "P1_mean", False), ("p2", "P2_last", False)]
        for mk, aname, do_st in p_modes:
            t0 = time.time()
            Hp, Sp = _build_pooled_tensors_from_w21(pt_pool, pack_l, ki, mk)
            def fn_pm(sp, H_use=Hp, S_use=Sp):
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                return (
                    C21.compute_cosine_matrix(H_use[tr_i], S_use[tr_i], pack_l["Msk"][tr_i])[0],
                    C21.compute_cosine_matrix(H_use[va_i], S_use[va_i], pack_l["Msk"][va_i])[0],
                    C21.compute_cosine_matrix(H_use[te_i], S_use[te_i], pack_l["Msk"][te_i])[0],
                    {},
                )
            pp, tp, rp, _, _ = eval_cosine_similarity_across_splits(dname, pack_l, fn_pm, temp_mode="adam_bce_val_f1", device=device)
            _eval_and_log(aname, "pure_pooling", pp, tp, rp, time.time() - t0, do_strata=do_st)

        # P5 & P6 token-interaction panel (separate panel!)
        ti_modes = [("p5_sim", "P5_all_pair_mean_cos", False), ("p6_sim", "P6_bidir_mean_max_cos", True)]
        if not is_prim:
            ti_modes = [("p6_sim", "P6_bidir_mean_max_cos", False)]
        for tkey, aname, do_st in ti_modes:
            t0 = time.time()
            sim_mat = pt_pool[tkey][:, ki, :].float().numpy()  # [N_meta, M]
            def fn_ti(sp, sm=sim_mat):
                return sm[sp["tr_i"]], sm[sp["va_i"]], sm[sp["te_i"]], {}
            pp, tp, rp, _, _ = eval_cosine_similarity_across_splits(dname, pack_l, fn_ti, temp_mode="adam_bce_val_f1", device=device)
            _eval_and_log(aname, "token_interaction", pp, tp, rp, time.time() - t0, do_strata=do_st)

    # P7 learned 64-D Q6 token probes on BOTH historical truncated W20 cache and W21 untruncated cache
    for src_tag in ("w20_trunc", "w21_untrunc"):
        q6_rows = _run_q6_learned_token_probes(bkey, dname, pack_prim, ws, proto, device, pt_pool, src_tag)
        pool_rows.extend(q6_rows)

    return pool_rows, trunc_rows


# ----------------------------------------------------------------------------------------------------------------
# E1.3: Learned Projection & Relevance Readout (L0–L6, geometry & fresh post-probes)
# ----------------------------------------------------------------------------------------------------------------
def _train_custom_readout(
    mod_builder, Htr, Str, Atr, Mtr, Gtr, y_tr,
    Hva, Sva, Ava, Mva, Gva, y_va,
    Hte, Ste, Ate, Mte,
    sup: str, seeds: list[int], opt_cfg: dict, device: str,
    perm_labels: bool = False, frozen_proj: bool = False,
) -> dict[str, Any]:
    dev = torch.device(device)
    htr_t, str_t, atr_t, mtr_t, gtr_t = [torch.from_numpy(x).to(dev) for x in (Htr, Str, Atr, Mtr, Gtr.astype(np.float32))]
    hva_t, sva_t, ava_t, mva_t = [torch.from_numpy(x).to(dev) for x in (Hva, Sva, Ava, Mva)]
    hte_t, ste_t, ate_t, mte_t = [torch.from_numpy(x).to(dev) for x in (Hte, Ste, Ate, Mte)]

    ytr_use = y_tr.copy()
    gtr_use = gtr_t.clone()
    if perm_labels:
        rng_p = np.random.default_rng(21)
        ytr_use = rng_p.permutation(ytr_use)
        gtr_use = gtr_t[torch.from_numpy(rng_p.permutation(len(Gtr))).to(dev)]

    ytr_t = torch.from_numpy(ytr_use.astype(np.float32)).to(dev)
    n_pos, n_neg = max(1, int((ytr_use == 1).sum())), max(1, int((ytr_use == 0).sum()))
    sw_t = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))
    bs = int(opt_cfg["batch_size"])

    probs_l, thrs_l, rels_l, z_tr_l, z_va_l, z_te_l, v_te_l = [], [], [], [], [], [], []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = mod_builder(sd).to(dev)
        if frozen_proj:
            for n, p in mod.named_parameters():
                if n != "temp":
                    p.requires_grad = False
        n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        lr = 5e-2 if frozen_proj else float(opt_cfg["fixed_lr"])
        wd = 0.0 if frozen_proj else float(opt_cfg["fixed_wd"])
        opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=lr, weight_decay=wd)

        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = torch.randperm(len(ytr_use), device=dev)
            for b0 in range(0, len(ytr_use), bs):
                idx = perm[b0 : b0 + bs]
                opt.zero_grad()
                pr, _, _, rl, _, _ = mod.forward_with_details(htr_t[idx], str_t[idx], atr_t[idx], mtr_t[idx])
                loss = (F.binary_cross_entropy(pr, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
                if sup == "A":
                    gb = gtr_use[idx]; mb = mtr_t[idx]
                    hg = gb.sum(dim=-1) > 0.5
                    if hg.any():
                        lp = F.log_softmax(rl[hg].masked_fill(~mb[hg], -1e9), dim=-1)
                        gt = gb[hg] / gb[hg].sum(dim=-1, keepdim=True).clamp_min(1.0)
                        loss = loss + 0.5 * (-(gt * lp).sum(dim=-1).mean())
                loss.backward(); opt.step()
            mod.eval()
            with torch.no_grad():
                pva, _, _, _, _, _ = mod.forward_with_details(hva_t, sva_t, ava_t, mva_t)
            thr_e, vf1 = C18.select_threshold_macro_f1(y_va, pva.cpu().numpy())
            if vf1 > best_f1 + 1e-5:
                best_f1, best_thr = vf1, thr_e
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st is not None:
            mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
        mod.eval()
        with torch.no_grad():
            pte, _, _, rl_te, z_te, v_te = mod.forward_with_details(hte_t, ste_t, ate_t, mte_t)
            _, _, _, _, z_tr, _ = mod.forward_with_details(htr_t, str_t, atr_t, mtr_t)
            _, _, _, _, z_va, _ = mod.forward_with_details(hva_t, sva_t, ava_t, mva_t)
        probs_l.append(pte.cpu().numpy().astype(np.float64))
        thrs_l.append(float(best_thr))
        rels_l.append(rl_te.cpu().numpy().astype(np.float32))
        z_tr_l.append(z_tr.cpu().numpy().astype(np.float32))
        z_va_l.append(z_va.cpu().numpy().astype(np.float32))
        z_te_l.append(z_te.cpu().numpy().astype(np.float32))
        v_te_l.append(v_te.cpu().numpy().astype(np.float32))

    return {
        "probs": probs_l, "thrs": thrs_l, "rel_logits": rels_l, "params": n_params,
        "z_tr": z_tr_l[0], "z_va": z_va_l[0], "z_te": z_te_l[0], "v_te": v_te_l[0],
    }


def _family_distance_stats(Z: np.ndarray, fams: list[str]) -> tuple[float | None, float | None]:
    """Mean cosine similarity of unit embeddings within same family vs between different families (subsampled <=500)."""
    if len(Z) < 4:
        return None, None
    idx = np.linspace(0, len(Z) - 1, min(len(Z), 500), dtype=int)
    Zn = Z[idx].astype(np.float64)
    Zn = Zn / np.maximum(1e-8, np.linalg.norm(Zn, axis=1, keepdims=True))
    C = Zn @ Zn.T
    f_arr = np.array([fams[i] for i in idx])
    same = (f_arr[:, None] == f_arr[None, :]) & (~np.eye(len(idx), dtype=bool))
    diff = (f_arr[:, None] != f_arr[None, :])
    w_c = float(np.mean(C[same])) if np.any(same) else None
    b_c = float(np.mean(C[diff])) if np.any(diff) else None
    return (round(w_c, 6) if w_c is not None else None), (round(b_c, 6) if b_c is not None else None)


def run_e1_3_readout(
    bkey: str, dname: str, pack: dict[str, Any], proto: dict, device: str, pred_dir: Path,
) -> list[dict]:
    rows: list[dict] = []
    H_n0, S_all, Act, Msk, Gapp = pack["H_n0"], pack["S_all"], pack["Act"], pack["Msk"], pack["Gapp"]
    sc_ids, meta = pack["scope_ids"], pack["meta"]
    ev_i = pack["eval_indices"]
    D = H_n0.shape[1]
    M = Msk.shape[1]
    seeds = proto["seeds"]
    opt_cfg = proto["optimization"]
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    prim_l = int(proto["backbones"][bkey]["primary_layer"])

    # Reference R1 raw cosine on eval
    sim_r1_ref, _ = C21.compute_cosine_matrix(H_n0[ev_i], S_all[ev_i], Msk[ev_i])
    ev_slice = slice(0, len(pack["eval_meta_pack"]["mb"])) if dname == "privasis" else slice(None)
    ev_fams = [meta[int(i)].get("attr_family", meta[int(i)].get("attr", "unk")) for i in ev_i]

    # Pre-fit shared PCA-256 and separate PCA-64/256 per fold
    split_bases = {}
    for sp in pack["splits"]:
        tr_i = sp["tr_i"]
        H_u = _dedup_train_h(H_n0[tr_i], meta, tr_i)
        S_u = C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])
        p_sh256 = C21.SharedSpaceProjector("R3_shared_pca", k=256, center=True, weighting="balanced_50_50", seed=21).fit(H_u, S_u)
        p_sh64 = C21.SharedSpaceProjector("R3_shared_pca", k=64, center=True, weighting="balanced_50_50", seed=21).fit(H_u, S_u)
        ph_64 = C19.FlexibleProjector("pca", 64, seed=20 + sp["fold"]).fit(H_n0[tr_i])
        ps_64 = C19.FlexibleProjector("pca", 64, seed=20 + sp["fold"]).fit(S_u, dedup=False)
        ph_256 = C19.FlexibleProjector("pca", 256, seed=20 + sp["fold"]).fit(H_n0[tr_i])
        ps_256 = C19.FlexibleProjector("pca", 256, seed=20 + sp["fold"]).fit(S_u, dedup=False)
        ph_full = C19.FlexibleProjector("full", None, seed=20 + sp["fold"]).fit(H_n0[tr_i])
        ps_full = C19.FlexibleProjector("full", None, seed=20 + sp["fold"]).fit(S_u, dedup=False)
        split_bases[sp["fold"]] = {
            "sh64": p_sh64, "sh256": p_sh256,
            "sep64": (ph_64, ps_64), "sep256": (ph_256, ps_256), "sepfull": (ph_full, ps_full),
        }

    def _run_readout_arm(
        arm_id: str, family: str, scorer: str, input_width: str, out_rank: int, sup: str,
        runner_per_split, n_seeds: int, save_key: str | None = None, run_fresh_post_probe: bool = False,
    ):
        t0 = time.time()
        oof_p = [np.zeros(pack["eval_len"], dtype=np.float64) for _ in range(n_seeds)]
        oof_rel = [np.zeros((pack["eval_len"], M), dtype=np.float32) for _ in range(n_seeds)]
        oof_thrs = [[] for _ in range(n_seeds)]
        z_ev_full = None
        z_splits = {}
        n_params = 0

        for sp in pack["splits"]:
            res = runner_per_split(sp)
            n_params = int(res["params"])
            pos = sp["te_pos_in_eval"]
            for si in range(n_seeds):
                oof_p[si][pos] = res["probs"][si]
                oof_rel[si][pos] = res["rel_logits"][si]
                oof_thrs[si].append(float(res["thrs"][si]))
            if "z_te" in res and res["z_te"] is not None:
                if z_ev_full is None:
                    z_ev_full = np.zeros((pack["eval_len"], res["z_te"].shape[1]), dtype=np.float32)
                z_ev_full[pos] = res["z_te"]
                z_splits[sp["fold"]] = (res["z_tr"], res["z_va"], res["z_te"])

        med_thrs = [float(np.median(tl)) for tl in oof_thrs]
        met = eval_panel_metrics(dname, oof_p, med_thrs, pack["eval_meta_pack"], oof_rel, Gapp[ev_i], Msk[ev_i])
        p_ens = np.mean(np.stack(oof_p, axis=0), axis=0)
        rel_ens = np.mean(np.stack(oof_rel, axis=0), axis=0)
        if save_key:
            save_pred_npz(pred_dir, save_key, p_ens, float(np.median(med_thrs)), rel_ens)

        pg = C21.compute_pair_geometry_diagnostics(rel_ens[ev_slice], Msk[ev_i][ev_slice], Gapp[ev_i][ev_slice], ref_sim=sim_r1_ref[ev_slice])
        wf_cos, bf_cos, eff_rk = None, None, None
        if z_ev_full is not None:
            wf_cos, bf_cos = _family_distance_stats(z_ev_full[ev_slice], ev_fams[ev_slice])
            eff_rk = round(C21.compute_effective_rank(z_ev_full[ev_slice]), 4)

        rows.append({
            "backbone": bkey, "dataset": dname, "layer": prim_l,
            "arm_id": arm_id, "arm_family": family, "scorer": scorer,
            "input_width": input_width, "output_rank": out_rank, "supervision": sup,
            "params": n_params, "fit_sec": round(time.time() - t0, 3), **met,
            "spearman_vs_r1": pg.get("spearman_vs_R1"), "pearson_vs_r1": pg.get("pearson_vs_R1"),
            "score_pos_mean": pg.get("sim_pos_mean"), "score_neg_mean": pg.get("sim_neg_mean"),
            "score_gap": pg.get("sim_gap"), "matched_rank_delta_vs_r1": pg.get("mean_gold_rank"),
            "within_family_cos": wf_cos, "between_family_cos": bf_cos, "eff_rank_z": eff_rk,
        })

        # L6 fresh linear logistic decision probe on frozen transformed embeddings z!
        if run_fresh_post_probe and len(z_splits) == len(pack["splits"]):
            t1 = time.time()
            oof_fp = np.zeros(pack["eval_len"], dtype=np.float64)
            fp_thrs = []
            for sp in pack["splits"]:
                ztr, zva, zte = z_splits[sp["fold"]]
                _, pf, tf, _ = C19.fit_predict_logreg_gpu(ztr, sp["y_tr"], zva, sp["y_va"], zte, c_grid, device=device)
                oof_fp[sp["te_pos_in_eval"]] = pf
                fp_thrs.append(float(tf))
            met_fp = eval_panel_metrics(dname, [oof_fp], [float(np.median(fp_thrs))], pack["eval_meta_pack"])
            rows.append({
                "backbone": bkey, "dataset": dname, "layer": prim_l,
                "arm_id": f"L6_fresh_logreg_on_{arm_id}", "arm_family": "L6_fresh_post_probe",
                "scorer": "logreg_on_frozen_z", "input_width": str(z_ev_full.shape[1]),
                "output_rank": 1, "supervision": sup,
                "params": int(z_ev_full.shape[1]) + 1, "fit_sec": round(time.time() - t1, 3), **met_fp,
                "within_family_cos": wf_cos, "between_family_cos": bf_cos, "eff_rank_z": eff_rk,
            })

    # L0: Identity cosine + val-fitted scalar temp
    def run_l0(sp):
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        str_c, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
        ste_c, _ = C21.compute_cosine_matrix(H_n0[te_i], S_all[te_i], Msk[te_i])
        t_b, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], sp["y_tr"], sva_c, Act[va_i], Msk[va_i], sp["y_va"], device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=t_b)
        return {"probs": [pte], "thrs": [thr], "rel_logits": [rle], "params": 1, "z_tr": H_n0[tr_i], "z_va": H_n0[va_i], "z_te": H_n0[te_i]}
    _run_readout_arm("L0_id_cos_val_temp", "L0", "cosine_temp", "full", D, "W", run_l0, 1, save_key=f"{bkey}__{dname}__e1_L0_id_cos", run_fresh_post_probe=True)

    # L1: Shared trainable orthogonal-initialized projection (r=8, r=64) + low-rank residual around full identity (r=8), W & A
    for r_out in (8, 64):
        for sup in ("W", "A"):
            def run_l1(sp, rk=r_out, sp_mode=sup):
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                init_b = split_bases[sp["fold"]]["sh64"].basis[:, :rk]
                def bld(_sd):
                    return C21.SharedOrthCosineReadout(D, rk, init_basis=init_b, residual_full=False)
                return _train_custom_readout(bld, H_n0[tr_i], S_all[tr_i], Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                             H_n0[va_i], S_all[va_i], Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                             H_n0[te_i], S_all[te_i], Act[te_i], Msk[te_i], sp_mode, seeds, opt_cfg, device)
            _run_readout_arm(f"L1_shared_orth_cos_r{r_out}_{sup}", "L1_shared", "cosine_shared_proj", "full", r_out, sup, run_l1, len(seeds),
                             save_key=(f"{bkey}__{dname}__e1_L1_shared_r{r_out}_{sup}" if r_out == 64 else None),
                             run_fresh_post_probe=(r_out == 64 and sup == "W"))

    for sup in ("W", "A"):
        def run_l1_res(sp, sp_mode=sup):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            def bld(_sd):
                return C21.SharedOrthCosineReadout(D, 8, residual_full=True)
            return _train_custom_readout(bld, H_n0[tr_i], S_all[tr_i], Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                         H_n0[va_i], S_all[va_i], Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                         H_n0[te_i], S_all[te_i], Act[te_i], Msk[te_i], sp_mode, seeds, opt_cfg, device)
        _run_readout_arm(f"L1_shared_resid_full_r8_{sup}", "L1_shared_resid", "cosine_shared_resid", "full", D, sup, run_l1_res, len(seeds))

    # L2: Separate unit/scope projections at matched output width (r=8, r=64), cosine scorer, W & A
    for r_out in (8, 64):
        for sup in ("W", "A"):
            def run_l2(sp, rk=r_out, sp_mode=sup):
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                init_b = split_bases[sp["fold"]]["sh64"].basis[:, :rk]
                def bld(_sd):
                    return C21.SeparateCosineReadout(D, D, rk, init_basis_h=init_b, init_basis_k=init_b)
                return _train_custom_readout(bld, H_n0[tr_i], S_all[tr_i], Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                             H_n0[va_i], S_all[va_i], Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                             H_n0[te_i], S_all[te_i], Act[te_i], Msk[te_i], sp_mode, seeds, opt_cfg, device)
            _run_readout_arm(f"L2_sep_proj_cos_r{r_out}_{sup}", "L2_separate", "cosine_sep_proj", "full", r_out, sup, run_l2, len(seeds),
                             save_key=(f"{bkey}__{dname}__e1_L2_sep_r{r_out}_{sup}" if r_out == 64 else None),
                             run_fresh_post_probe=(r_out == 64 and sup == "W"))

    # L3: Historical Q2/Q4 bilinear F3 path (dot product, rank=8) at 64_sep, 256_sep, 256_shared, full; W & A
    for wtag in ("64_sep", "256_sep", "256_shared", "full"):
        for sup in ("W", "A"):
            def run_l3(sp, wt=wtag, sp_mode=sup):
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                sb = split_bases[sp["fold"]]
                if wt == "256_shared":
                    p = sb["sh256"]
                    Htr, Hva, Hte = p.transform(H_n0[tr_i]), p.transform(H_n0[va_i]), p.transform(H_n0[te_i])
                    Str, Sva, Ste = p.transform_3d(S_all[tr_i], Msk[tr_i]), p.transform_3d(S_all[va_i], Msk[va_i]), p.transform_3d(S_all[te_i], Msk[te_i])
                else:
                    ph, ps = sb["sep64"] if wt == "64_sep" else (sb["sep256"] if wt == "256_sep" else sb["sepfull"])
                    Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
                    Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
                # Wrap FactorizedRelevanceF3 so we also export z_tr/z_va/z_te!
                d_h, d_k = Htr.shape[1], Str.shape[2]
                class _F3Wrap(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.core = C19.FactorizedRelevanceF3(d_h, d_k, rank=8, mode="learned")
                    def forward_with_details(self, h, k_r, a, m):
                        pr, s, al, rl = self.core.forward_with_details(h, k_r, a, m)
                        return pr, s, al, rl, self.core.U_h(h), self.core.U_k(k_r)
                return _train_custom_readout(lambda _sd: _F3Wrap(), Htr, Str, Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                             Hva, Sva, Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                             Hte, Ste, Act[te_i], Msk[te_i], sp_mode, seeds, opt_cfg, device)
            _run_readout_arm(
                f"L3_f3_bilinear_{wtag}_{sup}", "L3_f3_bilinear", "dot_bilinear_r8", wtag, 8, sup, run_l3, len(seeds),
                save_key=f"{bkey}__{dname}__e1_L3_f3_{wtag}_{sup}",
                run_fresh_post_probe=(wtag == "full"),
            )

    # L4: Parameter-matched random frozen orthogonal projection (r=8, r=64)
    for r_out in (8, 64):
        def run_l4(sp, rk=r_out):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            def bld(_sd):
                return C21.SeparateCosineReadout(D, D, rk)
            return _train_custom_readout(bld, H_n0[tr_i], S_all[tr_i], Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                         H_n0[va_i], S_all[va_i], Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                         H_n0[te_i], S_all[te_i], Act[te_i], Msk[te_i], "W", seeds, opt_cfg, device, frozen_proj=True)
        _run_readout_arm(f"L4_rand_frozen_proj_r{r_out}", "L4_control", "cosine_rand_frozen", "full", r_out, "W", run_l4, len(seeds))

    # L5: Shuffled-label control (preserving class support, seed=21) on F3 256_sep W & A
    for sup in ("W", "A"):
        def run_l5(sp, sp_mode=sup):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            ph, ps = split_bases[sp["fold"]]["sep256"]
            Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
            Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
            d_h, d_k = Htr.shape[1], Str.shape[2]
            class _F3Wrap(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.core = C19.FactorizedRelevanceF3(d_h, d_k, rank=8, mode="learned")
                def forward_with_details(self, h, k_r, a, m):
                    pr, s, al, rl = self.core.forward_with_details(h, k_r, a, m)
                    return pr, s, al, rl, self.core.U_h(h), self.core.U_k(k_r)
            return _train_custom_readout(lambda _sd: _F3Wrap(), Htr, Str, Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                                         Hva, Sva, Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                                         Hte, Ste, Act[te_i], Msk[te_i], sp_mode, [seeds[0]], opt_cfg, device, perm_labels=True)
        _run_readout_arm(f"L5_shuffled_labels_f3_256_{sup}", "L5_control", "dot_bilinear_r8_shuffled", "256_sep", 8, sup, run_l5, 1)

    return rows


# ----------------------------------------------------------------------------------------------------------------
# E1.4: Contextual Interaction & Layout Controls (Panel 1 Native Linear; Panel 2 Rule Matching N0+S / NS_all+S / NS_pair+S)
# ----------------------------------------------------------------------------------------------------------------
def _load_ns_pair_3d(ws: Path, proto: dict, bkey: str, dname: str, pack: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Assemble [N_meta, M, D] contextual unit states H_pair[i, j] for each candidate rule scope j from ns_pair.pt."""
    p = ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__ns_pair.pt"
    obj = torch.load(p, map_location="cpu", weights_only=False)
    k2r = obj["key_to_row"]
    vecs = obj["vecs"].float().numpy()
    valid = obj["valid"].numpy()
    meta = pack["meta"]
    q_idx = pack["q_idx"]
    uniq_pols = pack["uniq_pols"]
    M = pack["Msk"].shape[1]
    D = vecs.shape[1]
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda s: C19.parse_privasis_policy_rules(s, is_bulleted=("\n" in s)))
    parsed_pols = [parser(s) for s in uniq_pols]

    H_pair = np.zeros((len(meta), M, D), dtype=np.float32)
    n_tot, n_hit = 0, 0
    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        did, uid = m["doc_id"], m["unit_id"]
        rules = parsed_pols[int(q_idx[mi])]["rules"]
        for j, rl in enumerate(rules):
            n_tot += 1
            r = k2r.get((did, uid, rl["scope_text"]))
            if r is not None and valid[r]:
                H_pair[mi, j] = vecs[r]
                n_hit += 1
        if dname == "privasis":
            n_tot += 1
            r = k2r.get((did, uid, E34_19.DEFAULT_SCOPE_TEXT))
            if r is not None and valid[r]:
                H_pair[mi, len(rules)] = vecs[r]
                n_hit += 1
    return H_pair, float(n_hit / max(1, n_tot))


def run_e1_4_layout(
    bkey: str, dname: str, ws: Path, proto: dict, device: str, pred_dir: Path,
    pack_prim: dict[str, Any],
) -> list[dict]:
    rows: list[dict] = []
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    comp_layers = bcfg["compact_layers_1idx"]
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    seeds = proto["seeds"]
    opt_cfg = proto["optimization"]

    # Load NS_all, N1_controls, NS_pair, and extraction cost stats
    ns_all_pt = torch.load(ws / proto["datasets"][dname]["w20_ns_all_cache"].format(backbone=bkey, layer=prim_l), map_location="cpu", weights_only=False)
    H_ns_all = ns_all_pt["NS_all"][:, ns_all_pt["layers_1idx"].index(prim_l), :].float().numpy()
    n1_ctrl_pt = torch.load(ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__n1_controls.pt", map_location="cpu", weights_only=False)
    H_n1_reord = n1_ctrl_pt["N1_reordered"].float().numpy()
    H_n1_irrel = n1_ctrl_pt["N1_irrel_policy"].float().numpy()
    H_ns_pair, ns_pair_cov = _load_ns_pair_3d(ws, proto, bkey, dname, pack_prim)

    stats_path = ws / proto["runs_dir"] / "features" / f"w21_extraction_stats_{bkey}.json"
    ext_stats = json.loads(stats_path.read_text(encoding="utf-8"))["datasets"][dname] if stats_path.exists() else {}

    # ---------------- Panel 1: Native Decision Linear Probes ----------------
    def _run_native_logreg(layout_name: str, X_arr: np.ndarray, pack_l: dict, layer: int, width: str,
                           X_alt_eval: np.ndarray | None = None, eval_mode: str = "matched_layout", save_key: str | None = None):
        t0 = time.time()
        oof_p = np.zeros(pack_l["eval_len"], dtype=np.float64)
        thrs = []
        d_eff = X_arr.shape[1]
        for sp in pack_l["splits"]:
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            Xtr, Xva = X_arr[tr_i], X_arr[va_i]
            Xte = (X_alt_eval[te_i] if X_alt_eval is not None else X_arr[te_i])
            if width == "256":
                ph = C19.FlexibleProjector("pca", 256, seed=21 + sp["fold"]).fit(Xtr)
                Xtr, Xva, Xte = ph.transform(Xtr), ph.transform(Xva), ph.transform(Xte)
                d_eff = Xtr.shape[1]
            _, pf, tf, _ = C19.fit_predict_logreg_gpu(Xtr, sp["y_tr"], Xva, sp["y_va"], Xte, c_grid, device=device)
            oof_p[sp["te_pos_in_eval"]] = pf
            thrs.append(float(tf))
        thr_m = float(np.median(thrs))
        met = eval_panel_metrics(dname, [oof_p], [thr_m], pack_l["eval_meta_pack"])
        if save_key:
            save_pred_npz(pred_dir, save_key, oof_p, thr_m)
        rows.append({
            "backbone": bkey, "dataset": dname, "layer": layer, "is_primary_layer": (layer == prim_l),
            "panel": "native_linear_probe", "layout": layout_name, "arm_id": f"P1_logreg_{layout_name}_{width}",
            "width": width, "eval_mode": eval_mode, "supervision": "W", "params": int(d_eff) + 1,
            "coverage_frac": 1.0, "fit_sec": round(time.time() - t0, 3), **met,
        })

    # Primary layer full & 256-D for N0, N2, N1, NS_all + N1 controls
    for lname, X_raw in [("N0", pack_prim["H_n0"]), ("N2", pack_prim["H_n2"]), ("N1", pack_prim["H_n1"]), ("NS_all", H_ns_all)]:
        for wlbl in ("full", "256"):
            skey = f"{bkey}__{dname}__e1_logreg_{lname}_{wlbl}" if wlbl == "full" else None
            _run_native_logreg(lname, X_raw, pack_prim, prim_l, wlbl, save_key=skey)
    # Apply fitted N1 full probe to N1_reordered and N1_irrel_policy
    _run_native_logreg("N1_reordered", pack_prim["H_n1"], pack_prim, prim_l, "full", X_alt_eval=H_n1_reord, eval_mode="apply_fitted_N1_probe", save_key=f"{bkey}__{dname}__e1_logreg_N1_reordered")
    _run_native_logreg("N1_irrel_policy", pack_prim["H_n1"], pack_prim, prim_l, "full", X_alt_eval=H_n1_irrel, eval_mode="apply_fitted_N1_probe", save_key=f"{bkey}__{dname}__e1_logreg_N1_irrel")

    # Compact early/late layer replication for native N0 & N1 (full width)
    for lay in comp_layers:
        if lay == prim_l:
            continue
        pack_l = load_dataset_splits(ws, proto, bkey, dname, lay)
        _run_native_logreg("N0", pack_l["H_n0"], pack_l, lay, "full")
        _run_native_logreg("N1", pack_l["H_n1"], pack_l, lay, "full")

    # ---------------- Panel 2: Action-Free Rule Matching (N0+S vs NS_all+S vs NS_pair+S) ----------------
    S_all, Act, Msk, Gapp = pack_prim["S_all"], pack_prim["Act"], pack_prim["Msk"], pack_prim["Gapp"]
    ev_i = pack_prim["eval_indices"]
    M = Msk.shape[1]
    D = pack_prim["H_n0"].shape[1]

    def _compute_pair_cosine(H3: np.ndarray, S3: np.ndarray, mk: np.ndarray) -> np.ndarray:
        hn = H3 / np.maximum(1e-8, np.linalg.norm(H3, axis=-1, keepdims=True))
        sn = S3 / np.maximum(1e-8, np.linalg.norm(S3, axis=-1, keepdims=True))
        return np.where(mk, np.sum(hn * sn, axis=-1), 0.0).astype(np.float32)

    # 2a. Fixed raw cosine for N0+S, NS_all+S, NS_pair+S
    for ltag, is_3d, H_src, cov_f, cost_info in [
        ("N0+S", False, pack_prim["H_n0"], 1.0, {"n_fwd_total": None, "total_tokens": None}),
        ("NS_all+S", False, H_ns_all, 1.0, {"n_fwd_total": None, "total_tokens": None}),
        ("NS_pair+S", True, H_ns_pair, ns_pair_cov, ext_stats.get("ns_pair", {})),
    ]:
        t0 = time.time()
        def fn_mc(sp, h_s=H_src, d3=is_3d):
            tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
            if d3:
                return _compute_pair_cosine(h_s[tr_i], S_all[tr_i], Msk[tr_i]), _compute_pair_cosine(h_s[va_i], S_all[va_i], Msk[va_i]), _compute_pair_cosine(h_s[te_i], S_all[te_i], Msk[te_i]), {}
            return (
                C21.compute_cosine_matrix(h_s[tr_i], S_all[tr_i], Msk[tr_i])[0],
                C21.compute_cosine_matrix(h_s[va_i], S_all[va_i], Msk[va_i])[0],
                C21.compute_cosine_matrix(h_s[te_i], S_all[te_i], Msk[te_i])[0],
                {},
            )
        pp, tp, rp, _, _ = eval_cosine_similarity_across_splits(dname, pack_prim, fn_mc, temp_mode="adam_bce_val_f1", device=device)
        met = eval_panel_metrics(dname, [pp], [tp], pack_prim["eval_meta_pack"], [rp], Gapp[ev_i], Msk[ev_i])
        save_pred_npz(pred_dir, f"{bkey}__{dname}__e1_match_{ltag.replace('+', '_')}_cos", pp, tp, rp)
        rows.append({
            "backbone": bkey, "dataset": dname, "layer": prim_l, "is_primary_layer": True,
            "panel": "rule_matching_layout", "layout": ltag, "arm_id": f"P2_cos_{ltag}",
            "width": "full", "eval_mode": "action_free_scopes", "supervision": "W", "params": 1,
            "coverage_frac": round(cov_f, 6), "fit_sec": round(time.time() - t0, 3),
            "n_doc_scope_pairs": cost_info.get("n_doc_scope_pairs"),
            "n_fwd_batches": cost_info.get("n_fwd_batches"),
            "total_tokens": cost_info.get("total_tokens"),
            "extract_sec": cost_info.get("sec"), **met,
        })

    # 2b. Learned F3 bilinear (full input width, rank=8) for N0+S, NS_all+S, NS_pair+S (W & A separately)
    class _PairF3Bilinear(nn.Module):
        def __init__(self, d_h: int, d_k: int, rank: int = 8):
            super().__init__()
            self.rank = rank
            self.U_h = nn.Linear(d_h, rank, bias=False)
            self.U_k = nn.Linear(d_k, rank, bias=False)
            self.temp = nn.Parameter(torch.tensor(1.0))
            self.b_R = nn.Parameter(torch.tensor(0.0))
        def forward_with_details(self, h, k_r, a, m):
            uh = self.U_h(h)   # [B, M, r] if 3D else [B, r]
            uk = self.U_k(k_r) # [B, M, r]
            if uh.ndim == 2:
                uh = uh.unsqueeze(1)
            rl = ((uk * uh).sum(dim=-1) / math.sqrt(self.rank)) * self.temp.clamp(0.1, 20.0) + self.b_R
            al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
            al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
            s = (al * a).sum(dim=-1)
            return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl, uh, uk

    for ltag, is_3d, H_src, cov_f, cost_info in [
        ("N0+S", False, pack_prim["H_n0"], 1.0, {}),
        ("NS_all+S", False, H_ns_all, 1.0, {}),
        ("NS_pair+S", True, H_ns_pair, ns_pair_cov, ext_stats.get("ns_pair", {})),
    ]:
        for sup in ("W", "A"):
            t0 = time.time()
            oof_p = [np.zeros(pack_prim["eval_len"], dtype=np.float64) for _ in seeds]
            oof_rel = [np.zeros((pack_prim["eval_len"], M), dtype=np.float32) for _ in seeds]
            oof_t = [[] for _ in seeds]
            n_params = 0
            for sp in pack_prim["splits"]:
                tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
                # Standardize using train-only mean/std matching full-width F3
                if is_3d:
                    mu_h = H_src[tr_i][Msk[tr_i]].mean(axis=0, keepdims=True)
                    sd_h = np.maximum(1e-6, H_src[tr_i][Msk[tr_i]].std(axis=0, keepdims=True))
                    Htr = np.where(Msk[tr_i][:, :, None], (H_src[tr_i] - mu_h) / sd_h, 0.0).astype(np.float32)
                    Hva = np.where(Msk[va_i][:, :, None], (H_src[va_i] - mu_h) / sd_h, 0.0).astype(np.float32)
                    Hte = np.where(Msk[te_i][:, :, None], (H_src[te_i] - mu_h) / sd_h, 0.0).astype(np.float32)
                else:
                    ph = C19.FlexibleProjector("full", None, seed=21 + sp["fold"]).fit(H_src[tr_i])
                    Htr, Hva, Hte = ph.transform(H_src[tr_i]), ph.transform(H_src[va_i]), ph.transform(H_src[te_i])
                ps = C19.FlexibleProjector("full", None, seed=21 + sp["fold"]).fit(
                    C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], pack_prim["scope_ids"][tr_i][Msk[tr_i]]), dedup=False
                )
                Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
                res = _train_custom_readout(
                    lambda _sd: _PairF3Bilinear(D, D, rank=8), Htr, Str, Act[tr_i], Msk[tr_i], Gapp[tr_i], sp["y_tr"],
                    Hva, Sva, Act[va_i], Msk[va_i], Gapp[va_i], sp["y_va"],
                    Hte, Ste, Act[te_i], Msk[te_i], sup, seeds, opt_cfg, device,
                )
                n_params = int(res["params"])
                for si in range(len(seeds)):
                    oof_p[si][sp["te_pos_in_eval"]] = res["probs"][si]
                    oof_rel[si][sp["te_pos_in_eval"]] = res["rel_logits"][si]
                    oof_t[si].append(float(res["thrs"][si]))
            med_t = [float(np.median(tl)) for tl in oof_t]
            met = eval_panel_metrics(dname, oof_p, med_t, pack_prim["eval_meta_pack"], oof_rel, Gapp[ev_i], Msk[ev_i])
            p_ens = np.mean(np.stack(oof_p, axis=0), axis=0)
            rel_ens = np.mean(np.stack(oof_rel, axis=0), axis=0)
            save_pred_npz(pred_dir, f"{bkey}__{dname}__e1_match_{ltag.replace('+', '_')}_f3_full_{sup}", p_ens, float(np.median(med_t)), rel_ens)
            rows.append({
                "backbone": bkey, "dataset": dname, "layer": prim_l, "is_primary_layer": True,
                "panel": "rule_matching_layout", "layout": ltag, "arm_id": f"P2_f3_full_{ltag}_{sup}",
                "width": "full", "eval_mode": "action_free_scopes", "supervision": sup, "params": n_params,
                "coverage_frac": round(cov_f, 6), "fit_sec": round(time.time() - t0, 3),
                "n_doc_scope_pairs": cost_info.get("n_doc_scope_pairs"),
                "n_fwd_batches": cost_info.get("n_fwd_batches"),
                "total_tokens": cost_info.get("total_tokens"),
                "extract_sec": cost_info.get("sec"), **met,
            })

    return rows


def write_csv_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--backbone", choices=["B1", "B2"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    shard_dir = WS / proto["runs_dir"] / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = WS / proto["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        keys = ["compression", "pair_geometry", "pooling", "truncation_coverage", "readout", "layout"]
        merged = {k: [] for k in keys}
        feat_manifest = {"week": 21, "backbones": {}}
        for bkey in ("B1", "B2"):
            sp = shard_dir / f"e1_{bkey}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                for k in keys:
                    merged[k].extend(d.get(k, []))
                feat_manifest["backbones"][bkey] = d.get("feature_manifest", {})
        write_csv_rows(out_dir / "compression_metrics.csv", merged["compression"])
        write_csv_rows(out_dir / "pair_geometry.csv", merged["pair_geometry"])
        write_csv_rows(out_dir / "pooling_metrics.csv", merged["pooling"])
        write_csv_rows(out_dir / "truncation_coverage.csv", merged["truncation_coverage"])
        write_csv_rows(out_dir / "readout_metrics.csv", merged["readout"])
        write_csv_rows(out_dir / "layout_metrics.csv", merged["layout"])
        C21.write_json(out_dir / "w21_feature_manifest.json", feat_manifest)
        print(f"[W21 E1 Merge] Wrote all 7 E1 artifacts under {out_dir}: " + ", ".join(f"{k}={len(merged[k])}" for k in keys), flush=True)
        return

    assert args.backbone in ("B1", "B2"), "--backbone required unless --merge"
    t0 = time.time()
    bkey = args.backbone
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    comp_layers = bcfg["compact_layers_1idx"]
    pred_dir = WS / proto["runs_dir"] / "predictions" / "e1"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    all_comp, all_geom, all_pool, all_trunc, all_read, all_lay = [], [], [], [], [], []
    fman: dict[str, Any] = {}

    for dname in ("quasileak", "privasis"):
        print(f"[W21 E1/{bkey}/{dname}] Loading primary layer L{prim_l}...", flush=True)
        pack_prim = load_dataset_splits(ws=WS, proto=proto, bkey=bkey, dname=dname, layer=prim_l)
        fman[dname] = {
            "primary_layer": prim_l, "compact_layers": comp_layers,
            "eval_len": pack_prim["eval_len"], "n_meta": len(pack_prim["meta"]),
            "n_action_free_eval": int(pack_prim["meta_action_free"][pack_prim["eval_indices"]].sum()),
        }

        print(f"[W21 E1.1/{bkey}/{dname}] Compression & cosine sweep (L{prim_l} + compact layers)...", flush=True)
        c_p, g_p = run_e1_1_compression(bkey, dname, prim_l, True, pack_prim, proto, args.device, pred_dir)
        all_comp.extend(c_p); all_geom.extend(g_p)
        for lay in comp_layers:
            if lay == prim_l:
                continue
            pack_l = load_dataset_splits(WS, proto, bkey, dname, lay)
            c_l, g_l = run_e1_1_compression(bkey, dname, lay, False, pack_l, proto, args.device, pred_dir)
            all_comp.extend(c_l); all_geom.extend(g_l)

        print(f"[W21 E1.2/{bkey}/{dname}] Pooling & token-level interaction...", flush=True)
        pl_r, tr_r = run_e1_2_pooling(bkey, dname, WS, proto, args.device, pred_dir, pack_prim)
        all_pool.extend(pl_r); all_trunc.extend(tr_r)

        print(f"[W21 E1.3/{bkey}/{dname}] Readout & projection geometry...", flush=True)
        rd_r = run_e1_3_readout(bkey, dname, pack_prim, proto, args.device, pred_dir)
        all_read.extend(rd_r)

        print(f"[W21 E1.4/{bkey}/{dname}] Contextual layout controls (N0/N1/N2/NS_all/NS_pair)...", flush=True)
        ly_r = run_e1_4_layout(bkey, dname, WS, proto, args.device, pred_dir, pack_prim)
        all_lay.extend(ly_r)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    fman["elapsed_sec"] = elapsed
    fman["peak_gpu_mem_gb"] = peak_gb

    C21.write_json(shard_dir / f"e1_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "feature_manifest": fman,
        "compression": all_comp, "pair_geometry": all_geom,
        "pooling": all_pool, "truncation_coverage": all_trunc,
        "readout": all_read, "layout": all_lay,
    })
    print(f"[W21 E1/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | rows: comp={len(all_comp)} pool={len(all_pool)} read={len(all_read)} lay={len(all_lay)}", flush=True)


if __name__ == "__main__":
    main()
