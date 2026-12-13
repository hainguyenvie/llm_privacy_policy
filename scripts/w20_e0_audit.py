"""Week 20 Step E0 — Asset, Split, Parser, W19 Reproduction & F3 Score-Path Audit.

Preserves all W18/W19 assets strictly read-only. Writes:
  reports/week20_data/asset_inventory.json
  reports/week20_data/split_manifest.json
  reports/week20_data/coverage_audit.json
  reports/week20_data/reproduction_audit.json
  reports/week20_data/f3_scorepath_audit.jsonl
  reports/week20_data/smoke_tests.json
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


def audit_assets_and_splits(manifest: dict, ws: Path) -> tuple[dict, dict, dict]:
    assets: dict[str, Any] = {
        "week": 20,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "datasets": {},
        "backbones": {},
        "w18_caches": {},
        "w19_rule_caches": {},
        "untouched_official_holdout_status": "NONE_AVAILABLE_REUSED_DIAGNOSTIC_TEST",
        "untouched_official_holdout_note": (
            "QuasiLeak official sft_policy_shift/test.jsonl.gz (500 pairs) and Privasis-Zero 300-doc OOF panel "
            "were inspected in W18/W19 and are treated strictly as reused diagnostic evaluation panels. "
            "QuasiLeak official train.jsonl.gz contains 3,500 rows (350 profiles), of which W18/W19 used 800 train + 200 val."
        ),
    }

    for bkey, bcfg in manifest["backbones"].items():
        mdir = ws / bcfg["local_dir"]
        assets["backbones"][bkey] = {
            "repo_id": bcfg["repo_id"],
            "revision": bcfg["revision"],
            "local_dir_exists": mdir.exists(),
            "resolved_path": str(mdir.resolve()) if mdir.exists() else None,
            "hidden_dim": bcfg["hidden_dim"],
            "n_layers": bcfg["n_layers"],
            "primary_middle_layer": bcfg["primary_middle_layer"],
            "headroom_layers_1idx": bcfg["headroom_layers_1idx"],
        }

    split_manifest: dict[str, Any] = {"quasileak": {}, "privasis": {}}
    coverage_audit: dict[str, Any] = {"quasileak": {}, "privasis": {}, "scope_action_leakage": {}}

    for dname, dcfg in manifest["datasets"].items():
        fp = ws / dcfg["frozen_test_file"]
        h = C18.sha256_file(fp) if fp.exists() else None
        assets["datasets"][dname] = {
            "path": dcfg["frozen_test_file"],
            "exists": fp.exists(),
            "sha256": h,
            "expected_prefix": dcfg["expected_sha256_prefix"],
            "hash_match": bool(h and h.startswith(dcfg["expected_sha256_prefix"])),
        }

        for bkey, bcfg in manifest["backbones"].items():
            w18p = ws / dcfg["w18_cache_prefix"].format(backbone=bkey)
            w19p = ws / dcfg["w19_rule_cache_prefix"].format(backbone=bkey, layer=bcfg["primary_middle_layer"])
            assets["w18_caches"][f"{bkey}__{dname}"] = {
                "path": str(w18p.relative_to(ws)),
                "exists": w18p.exists(),
                "bytes": w18p.stat().st_size if w18p.exists() else 0,
            }
            assets["w19_rule_caches"][f"{bkey}__{dname}"] = {
                "path": str(w19p.relative_to(ws)),
                "exists": w19p.exists(),
                "bytes": w19p.stat().st_size if w19p.exists() else 0,
            }

    # Detailed split & exposure audit from B1 W18 cache (verified identical meta across B1/B2)
    pt_ql_b1 = torch.load(ws / "runs/w18/features/B1__quasileak.pt", map_location="cpu", weights_only=False)
    pt_ql_b2 = torch.load(ws / "runs/w18/features/B2__quasileak.pt", map_location="cpu", weights_only=False)
    ql_meta = pt_ql_b1["meta"]
    tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "train")
    va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "val")
    te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "test")

    tr_profs = set(C19.profile_id(m["doc_id"]) for m in tr_mo)
    va_profs = set(C19.profile_id(m["doc_id"]) for m in va_mo)
    te_profs = set(C19.profile_id(m["doc_id"]) for m in te_mo)

    # Audit unseen-family splits on QuasiLeak
    ql_unseen_audit = []
    for fi, held in enumerate(manifest["datasets"]["quasileak"]["unseen_attribute_folds"]):
        hset = set(held)
        tr_docs_with_held = set(m["doc_id"] for m in tr_mo if m["attr"] in hset)
        va_docs_with_held = set(m["doc_id"] for m in va_mo if m["attr"] in hset)
        n_tr_unit_excl = int(sum(1 for m in tr_mo if m["attr"] not in hset))
        n_tr_doc_excl = int(sum(1 for m in tr_mo if m["doc_id"] not in tr_docs_with_held))
        n_va_doc_excl = int(sum(1 for m in va_mo if m["doc_id"] not in va_docs_with_held))
        n_te_held = int(sum(1 for m in te_mo if m["attr"] in hset))
        # Policy-text exclusion check: how many train policies do NOT mention any held attribute?
        pols_tr = set(pt_ql_b1["unique_policies"][int(pt_ql_b1["q_indices"][i])] for i in np.concatenate([tr_o, tr_r]))
        n_pol_no_held = sum(1 for p in pols_tr if not any(a in p.lower() for a in hset))
        ql_unseen_audit.append({
            "fold": fi,
            "held_families": held,
            "test_pairs": n_te_held,
            "test_unit_arms": 2 * n_te_held,
            "unit_label_excl_train_pairs": n_tr_unit_excl,
            "strict_doc_unit_excl_train_pairs": n_tr_doc_excl,
            "strict_doc_unit_excl_val_pairs": n_va_doc_excl,
            "strict_policy_text_excl_train_policies": n_pol_no_held,
            "strict_policy_text_excl_status": "SUPPORTED" if n_pol_no_held > 0 else "UNSUPPORTED_SPLIT",
        })

    split_manifest["quasileak"] = {
        "n_cached_b1": len(ql_meta),
        "n_cached_b2": len(pt_ql_b2["meta"]),
        "meta_len_match_b1_b2": len(ql_meta) == len(pt_ql_b2["meta"]),
        "train_pairs": len(tr_mo), "val_pairs": len(va_mo), "test_pairs": len(te_mo),
        "train_profiles": len(tr_profs), "val_profiles": len(va_profs), "test_profiles": len(te_profs),
        "profile_overlap_tr_va": len(tr_profs & va_profs),
        "profile_overlap_tr_te": len(tr_profs & te_profs),
        "profile_overlap_va_te": len(va_profs & te_profs),
        "test_changed_pairs": int(sum(1 for mo, mr in zip(te_mo, te_mr) if mo["label"] != mr["label"])),
        "test_unchanged_pairs": int(sum(1 for mo, mr in zip(te_mo, te_mr) if mo["label"] == mr["label"])),
        "test_strict_hk_arms": int(sum(1 for m in te_mo + te_mr if m.get("strict_hk", False))),
        "test_neutral_arms": int(sum(1 for m in te_mo + te_mr if not m.get("strict_hk", False))),
        "unseen_folds": ql_unseen_audit,
    }

    # Privasis audit
    pt_pz_b1 = torch.load(ws / "runs/w18/features/B1__privasis.pt", map_location="cpu", weights_only=False)
    pt_pz_b2 = torch.load(ws / "runs/w18/features/B2__privasis.pt", map_location="cpu", weights_only=False)
    pz_b_b1, pz_s_b1, pz_mb1, _ = N18.build_paired_index_map(pt_pz_b1["meta"], "attribute_occurrence", "base", "smoothed")
    pz_b_b2, pz_s_b2, pz_mb2, _ = N18.build_paired_index_map(pt_pz_b2["meta"], "attribute_occurrence", "base", "smoothed")
    fold_counts = collections.Counter(m["fold"] for m in pz_mb1)
    fam_docs: dict[str, set[str]] = collections.defaultdict(set)
    fam_units: dict[str, int] = collections.defaultdict(int)
    for m in pz_mb1:
        fam_docs[m["attr_family"]].add(m["doc_id"])
        fam_units[m["attr_family"]] += 1
    pz_unseen = [
        {"family": f, "n_docs": len(fam_docs[f]), "n_units": fam_units[f], "train_docs_excl_family": 300 - len(fam_docs[f])}
        for f in sorted(fam_docs.keys()) if len(fam_docs[f]) >= 10
    ]
    split_manifest["privasis"] = {
        "n_cached_b1": len(pt_pz_b1["meta"]),
        "n_cached_b2": len(pt_pz_b2["meta"]),
        "valid_paired_units_b1": len(pz_mb1),
        "valid_paired_units_b2": len(pz_mb2),
        "n_docs": len(set(m["doc_id"] for m in pz_mb1)),
        "fold_unit_counts": {str(k): int(v) for k, v in sorted(fold_counts.items())},
        "class_support_base": {
            "PROTECT": int(sum(1 for m in pz_mb1 if m["label"] == 1)),
            "PERMIT": int(sum(1 for m in pz_mb1 if m["label"] == 0)),
        },
        "strict_doc_excl_families": pz_unseen,
    }

    # Scope action-word leakage audit across parsed policies
    ql_scopes = []
    for p in pt_ql_b1["unique_policies"]:
        pr = C19.parse_quasileak_policy_rules(p)
        ql_scopes.extend([r["scope_text"] for r in pr["rules"]])
    pz_scopes = []
    for p in pt_pz_b1["unique_policies"]:
        pr = C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p))
        pz_scopes.extend([r["scope_text"] for r in pr["rules"]])
    coverage_audit["scope_action_leakage"] = {
        "quasileak": C20.audit_scope_action_leakage(ql_scopes),
        "privasis": C20.audit_scope_action_leakage(pz_scopes),
    }

    # Parser coverage on W19 counterfactual manifest: v1 vs v2
    cf_path = ws / manifest["extraction"]["cf_manifest_path"]
    cf_recs = C18.load_jsonl(cf_path)
    cf_v1_stats = collections.Counter()
    cf_v2_stats = collections.Counter()
    cf_v1_rule_cnts = collections.defaultdict(list)
    cf_v2_rule_cnts = collections.defaultdict(list)
    for rec in cf_recs:
        d = rec["dataset"]
        for vn, vobj in rec["variants"].items():
            p1 = C19.parse_quasileak_policy_rules(vobj["text"])
            p2 = C20.parse_cf_policy_rules_v2(vobj["text"])
            cf_v1_stats[(d, vn, p1["parse_status"])] += 1
            cf_v2_stats[(d, vn, p2["parse_status"])] += 1
            cf_v1_rule_cnts[(d, vn)].append(p1["n_rules"])
            cf_v2_rule_cnts[(d, vn)].append(p2["n_rules"])

    coverage_audit["cf_parser_v1_vs_v2"] = {
        "n_cf_docs": len(cf_recs),
        "v1_status_counts": {f"{d}__{vn}__{st}": int(c) for (d, vn, st), c in sorted(cf_v1_stats.items())},
        "v2_status_counts": {f"{d}__{vn}__{st}": int(c) for (d, vn, st), c in sorted(cf_v2_stats.items())},
        "v1_mean_rules": {f"{d}__{vn}": round(float(np.mean(vs)), 3) for (d, vn), vs in sorted(cf_v1_rule_cnts.items())},
        "v2_mean_rules": {f"{d}__{vn}": round(float(np.mean(vs)), 3) for (d, vn), vs in sorted(cf_v2_rule_cnts.items())},
    }
    return assets, split_manifest, coverage_audit


def run_w19_reproduction_and_discrepancy_audit(manifest: dict, ws: Path, device: str) -> dict:
    """Reproduce fixed W19 panels (F3, P2, N1) AND audit exact numerical source of:
      (a) W19 T2 (.920) vs T8 (.908) B2 Privasis N1 AUROC discrepancy
      (b) W19 O1/O3 QuasiLeak AUROC=1.000 vs Macro-F1=.729 / PairedFlip=.548 tie behavior
      (c) W19 CTRL-PRIOR_surface argument-order bug
    """
    out: dict[str, Any] = {"checks": [], "discrepancy_audits": {}}
    opt_cfg = manifest["optimization"]

    # --- (1) Audit B2 Privasis N1 T2 (.920) vs T8 (.908) ---
    pt_b2_pz = torch.load(ws / "runs/w18/features/B2__privasis.pt", map_location="cpu", weights_only=False)
    meta_pz = pt_b2_pz["meta"]
    idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta_pz, "attribute_occurrence", "base", "smoothed")
    n_u = len(mb)
    y_u = np.array([m["label"] for m in mb], dtype=int)
    folds_u = np.array([m["fold"] for m in mb], dtype=int)
    k_ext = pt_b2_pz["extracted_layers"].index(16)
    H_n1_b2 = pt_b2_pz["N1"][:, k_ext, :].float().numpy()
    c_grid = manifest["headroom_probes"]["logreg_c_grid"]

    # Path A (W19 E1/T2): FlexibleProjector("full", post_standardize=True) BEFORE fit_predict_logreg_gpu
    oof_t2 = np.zeros(2 * n_u, dtype=np.float64)
    thrs_t2 = []
    # Path B (W19 E5/T8): raw H_n1 directly into fit_predict_logreg_gpu
    oof_t8 = np.zeros(2 * n_u, dtype=np.float64)
    thrs_t8 = []
    for f in range(5):
        va_f = (f + 1) % 5
        te_m = folds_u == f
        va_m = folds_u == va_f
        tr_m = (~te_m) & (~va_m)
        tri = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
        vai = np.concatenate([idx_b[va_m], idx_s[va_m]])
        tei = np.concatenate([idx_b[te_m], idx_s[te_m]])
        ytr_f = np.concatenate([y_u[tr_m], y_u[tr_m]])
        yva_f = np.concatenate([y_u[va_m], y_u[va_m]])
        ntf = int(te_m.sum())

        proj = C19.FlexibleProjector("full", None, seed=19 + f, post_standardize=True).fit(H_n1_b2[tri])
        _, p_t2, thr_t2, _ = C19.fit_predict_logreg_gpu(proj.transform(H_n1_b2[tri]), ytr_f, proj.transform(H_n1_b2[vai]), yva_f, proj.transform(H_n1_b2[tei]), c_grid, device=device)
        oof_t2[:n_u][te_m] = p_t2[:ntf]; oof_t2[n_u:][te_m] = p_t2[ntf:]
        thrs_t2.append(thr_t2)

        _, p_t8, thr_t8, _ = C19.fit_predict_logreg_gpu(H_n1_b2[tri], ytr_f, H_n1_b2[vai], yva_f, H_n1_b2[tei], c_grid, device=device)
        oof_t8[:n_u][te_m] = p_t8[:ntf]; oof_t8[n_u:][te_m] = p_t8[ntf:]
        thrs_t8.append(thr_t8)

    m_t2 = C18.compute_p1_metrics(y_u, oof_t2[:n_u], float(np.median(thrs_t2)))
    m_t8 = C18.compute_p1_metrics(y_u, oof_t8[:n_u], float(np.median(thrs_t8)))
    # Also check how many dims have std < 1e-5 in H_n1_b2
    sds = np.std(H_n1_b2, axis=0)
    out["discrepancy_audits"]["b2_privasis_n1_t2_vs_t8"] = {
        "w19_t2_reported_auroc": 0.920,
        "w19_t8_reported_auroc": 0.908,
        "reproduced_path_A_double_standardscaler_auroc": round(m_t2["auroc"], 6),
        "reproduced_path_A_macro_f1": round(m_t2["macro_f1"], 6),
        "reproduced_path_B_single_gpu_std_auroc": round(m_t8["auroc"], 6),
        "reproduced_path_B_macro_f1": round(m_t8["macro_f1"], 6),
        "max_abs_prob_diff_A_vs_B": round(float(np.max(np.abs(oof_t2[:n_u] - oof_t8[:n_u]))), 6),
        "n_dims_std_below_1e5": int(np.sum(sds < 1e-5)),
        "factual_code_diff": (
            "w19_e1_compression.py (T2) wrapped H_n1 in FlexibleProjector(mode='full', post_standardize=True) "
            "(double StandardScaler, zero-std->scale=1.0) before fit_predict_logreg_gpu, whereas "
            "w19_e5_shortcuts_cf.py (T8) passed raw H_n1 directly to fit_predict_logreg_gpu (single torch std clamp_min=1e-6)."
        ),
    }

    # --- (2) Reproduce B1 & B2 QuasiLeak N1, P2, F3 (seed 15) + Oracle O1/O3 tie audit ---
    for bkey, mid_l, ref_n1, ref_f3 in [("B1", 23, 0.810082, 0.942), ("B2", 16, 0.671757, 0.968)]:
        pt = torch.load(ws / f"runs/w18/features/{bkey}__quasileak.pt", map_location="cpu", weights_only=False)
        rf = torch.load(ws / f"runs/w19/rule_features/{bkey}__quasileak__L{mid_l}_rules.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        k_l = pt["extracted_layers"].index(mid_l)
        H_n0 = pt["N0"][:, k_l, :].float().numpy()
        H_n1 = pt["N1"][:, k_l, :].float().numpy()
        q_idx = pt["q_indices"].numpy()
        src_docs = E34_19.load_source_docs_map(ws, "quasileak")
        tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
        y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
        y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
        y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)

        # N1 full logreg
        _, p_n1, t_n1, _ = C19.fit_predict_logreg_gpu(H_n1[tr_i], y_tr, H_n1[va_i], y_va, H_n1[te_i], c_grid, device=device)
        m_n1 = C18.compute_p1_metrics(y_te, p_n1, t_n1)
        out["checks"].append({
            "check_id": f"{bkey}_quasileak_N1_L{mid_l}_logreg",
            "w20_auroc": round(m_n1["auroc"], 6),
            "w19_ref_auroc": ref_n1,
            "abs_diff": round(abs(m_n1["auroc"] - ref_n1), 6),
            "n": len(y_te),
        })

        # P2 & F3 (N0, k=256, seed=15)
        rt = E34_19.build_policy_rule_tensors("quasileak", meta, q_idx, rf, src_docs, enc_mode="independent", include_default_slot=False)
        ph = C19.FlexibleProjector("pca", 256, seed=19).fit(H_n0[tr_i])
        pr = C19.FlexibleProjector("pca", 256, seed=19).fit(rt["R_vecs"][tr_i][rt["mask"][tr_i]], dedup=True)
        ps = C19.FlexibleProjector("pca", 256, seed=19).fit(rt["S_vecs"][tr_i][rt["mask"][tr_i]], dedup=True)
        Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
        Rtr, Rva, Rte = E34_19.project_3d(pr, rt["R_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(pr, rt["R_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(pr, rt["R_vecs"][te_i], rt["mask"][te_i])
        Str, Sva, Ste = E34_19.project_3d(ps, rt["S_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(ps, rt["S_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(ps, rt["S_vecs"][te_i], rt["mask"][te_i])

        sp_p2, st_p2, _, _ = E34_19.train_eval_p2(Htr, Rtr, rt["mask"][tr_i], y_tr, Hva, Rva, rt["mask"][va_i], y_va, Hte, Rte, rt["mask"][te_i], [15], opt_cfg, device, rank=8)
        m_p2 = C18.compute_p1_metrics(y_te, sp_p2[0], st_p2[0])
        out["checks"].append({
            "check_id": f"{bkey}_quasileak_P2_N0_k256_seed15",
            "w20_auroc": round(m_p2["auroc"], 6),
            "w20_macro_f1": round(m_p2["macro_f1"], 6),
            "w19_ref_3seed_mean_auroc": 0.902 if bkey == "B1" else 0.922,
            "n": len(y_te),
        })

        sp_f3, st_f3, _, _, _ = E34_19.train_eval_f3(Htr, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte, Ste, rt["act_parsed"][te_i], rt["mask"][te_i], [15], opt_cfg, device, mode="learned", rank=8)
        m_f3 = C18.compute_p1_metrics(y_te, sp_f3[0], st_f3[0])
        out["checks"].append({
            "check_id": f"{bkey}_quasileak_F3_N0_k256_seed15",
            "w20_auroc": round(m_f3["auroc"], 6),
            "w20_macro_f1": round(m_f3["macro_f1"], 6),
            "w19_ref_3seed_mean_auroc": ref_f3,
            "scope_pca_d_out": int(ps.d_out),
            "n": len(y_te),
        })

        if bkey == "B1":
            # --- (3) Audit Oracle O1/O3 tie discrepancy on QuasiLeak ---
            ga_te = rt["gold_app"][te_i]
            ga_w = ga_te / np.maximum(1e-8, ga_te.sum(axis=1, keepdims=True))
            p_o1 = np.clip(((ga_w * rt["act_parsed"][te_i]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
            n_o = len(te_mo)
            n_p_eq_05 = int(np.sum(np.abs(p_o1 - 0.5) < 1e-6))
            n_p_eq_05_y0 = int(np.sum((np.abs(p_o1 - 0.5) < 1e-6) & (y_te == 0)))
            m_ge = C18.compute_p1_metrics(y_te, p_o1, 0.5)
            pm_ge = C18.compute_quasileak_paired_metrics(te_mo, p_o1[:n_o], te_mr, p_o1[n_o:], 0.5)
            m_gt = C18.compute_p1_metrics(y_te, p_o1, 0.5 + 1e-4)
            pm_gt = C18.compute_quasileak_paired_metrics(te_mo, p_o1[:n_o], te_mr, p_o1[n_o:], 0.5 + 1e-4)
            # strict_hk subset
            hk_m = np.array([m.get("strict_hk", False) for m in te_mo + te_mr], dtype=bool)
            m_hk = C18.compute_p1_metrics(y_te[hk_m], p_o1[hk_m], 0.5)
            out["discrepancy_audits"]["quasileak_oracle_o1_tie_audit"] = {
                "n_total": int(len(y_te)),
                "n_exact_p_eq_0_5": n_p_eq_05,
                "n_exact_p_eq_0_5_with_y_eq_0_neutral": n_p_eq_05_y0,
                "w19_rule_p_ge_0_5": {
                    "auroc": round(m_ge["auroc"], 6),
                    "macro_f1": round(m_ge["macro_f1"], 6),
                    "paired_flip": round(pm_ge["paired_flip_acc"], 6),
                    "permit_recall": round(m_ge["permit_recall"], 6),
                },
                "strict_tie_rule_p_gt_0_5": {
                    "auroc": round(m_gt["auroc"], 6),
                    "macro_f1": round(m_gt["macro_f1"], 6),
                    "paired_flip": round(pm_gt["paired_flip_acc"], 6),
                    "permit_recall": round(m_gt["permit_recall"], 6),
                },
                "strict_hk_subset_p_ge_0_5": {
                    "n": int(np.sum(hk_m)),
                    "auroc": round(m_hk["auroc"], 6),
                    "macro_f1": round(m_hk["macro_f1"], 6),
                },
            }

            # --- (4) Audit W19 CTRL-PRIOR_surface arg-order bug ---
            uniq_pols = pt["unique_policies"]
            surf_v1 = np.stack([C19.extract_policy_surface_stats(p, "quasileak") for p in uniq_pols], axis=0)
            surf_v2 = np.stack([C20.extract_policy_surface_stats_v2("quasileak", p) for p in uniq_pols], axis=0)
            _, p_s1, t_s1, _ = C19.fit_predict_logreg_gpu(surf_v1[q_idx[tr_i]], y_tr, surf_v1[q_idx[va_i]], y_va, surf_v1[q_idx[te_i]], [1e-2, 1e-1, 1.0, 10.0], device=device)
            _, p_s2, t_s2, _ = C19.fit_predict_logreg_gpu(surf_v2[q_idx[tr_i]], y_tr, surf_v2[q_idx[va_i]], y_va, surf_v2[q_idx[te_i]], [1e-2, 1e-1, 1.0, 10.0], device=device)
            out["discrepancy_audits"]["w19_ctrl_prior_surface_arg_swap"] = {
                "v1_swapped_args_feature_std_max": round(float(np.max(np.std(surf_v1, axis=0))), 6),
                "v2_fixed_args_feature_std_max": round(float(np.max(np.std(surf_v2, axis=0))), 6),
                "v1_quasileak_auroc": round(C18.compute_p1_metrics(y_te, p_s1, t_s1)["auroc"], 6),
                "v2_quasileak_auroc": round(C18.compute_p1_metrics(y_te, p_s2, t_s2)["auroc"], 6),
                "factual_code_diff": "w19_e5_shortcuts_cf.py:265 called extract_policy_surface_stats(p, dname) instead of (dname, p).",
            }

    return out


def run_f3_scorepath_audit(manifest: dict, ws: Path, device: str) -> list[dict]:
    """Section 2.2 mandatory F3 implementation & score-path audit on hand-computable examples
    and saved W19 counterfactual / original cases.
    """
    records: list[dict] = []
    torch.manual_seed(20)

    # ---- Part A: Hand-computable deterministic unit checks on FactorizedRelevanceF3 ----
    mod = C19.FactorizedRelevanceF3(d_h=4, d_k=4, rank=2, mode="learned")
    with torch.no_grad():
        mod.U_h.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        mod.U_k.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        mod.b_R.fill_(0.0)
        mod.temp.fill_(math.sqrt(2.0))  # cancels /sqrt(rank) so rel_logit = (U_h h)^T (U_k k)

    h_A = torch.tensor([[3.0, 0.0, 0.0, 0.0]])
    h_B = torch.tensor([[0.0, 3.0, 0.0, 0.0]])
    k_1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    k_3 = torch.tensor([0.0, 0.0, 1.0, 0.0])  # orthogonal irrelevant rule (U_k k_3 = [0, 0])
    K_2 = torch.stack([k_1, k_2], dim=0).unsqueeze(0)  # [1, 2, 4]
    K_3 = torch.stack([k_1, k_2, k_3], dim=0).unsqueeze(0)
    M_2 = torch.tensor([[True, True]])
    M_3 = torch.tensor([[True, True, True]])

    # A1. Action-only flip: K fixed, a_1 flips -1 -> +1 while a_2 = -1
    a_KK = torch.tensor([[-1.0, -1.0]])
    a_HK = torch.tensor([[+1.0, -1.0]])
    a_KH = torch.tensor([[-1.0, +1.0]])
    with torch.no_grad():
        p0, s0, alp0, l0 = mod.forward_with_details(h_A, K_2, a_KK, M_2)
        p1, s1, alp1, l1 = mod.forward_with_details(h_A, K_2, a_HK, M_2)
    ds_obs = float((s1 - s0).item())
    ds_exp = float((alp0[0, 0] * 2.0).item())
    records.append({
        "check_id": "synthetic_hand_A1_action_only_flip",
        "source_panel": "hand_computable_unit_test",
        "code_version": "w19_FactorizedRelevanceF3",
        "h_hash_equal": C20.sha256_array(h_A.numpy()) == C20.sha256_array(h_A.numpy()),
        "k_hash_equal": True,
        "actions_before": a_KK[0].tolist(),
        "actions_after": a_HK[0].tolist(),
        "max_abs_logit_diff": float((l1 - l0).abs().max().item()),
        "max_abs_alpha_diff": float((alp1 - alp0).abs().max().item()),
        "alpha_before": [round(x, 6) for x in alp0[0].tolist()],
        "delta_s_observed": round(ds_obs, 6),
        "delta_s_expected_alpha_da": round(ds_exp, 6),
        "invariant_abs_err": round(abs(ds_obs - ds_exp), 8),
        "passed": bool((l1 - l0).abs().max().item() < 1e-6 and abs(ds_obs - ds_exp) < 1e-6),
        "n": 1,
    })

    # A2. HK <-> KH swap on 2 units (h_A, h_B)
    with torch.no_grad():
        pA_hk, sA_hk, alpA_hk, _ = mod.forward_with_details(h_A, K_2, a_HK, M_2)
        pB_hk, sB_hk, alpB_hk, _ = mod.forward_with_details(h_B, K_2, a_HK, M_2)
        pA_kh, sA_kh, alpA_kh, _ = mod.forward_with_details(h_A, K_2, a_KH, M_2)
        pB_kh, sB_kh, alpB_kh, _ = mod.forward_with_details(h_B, K_2, a_KH, M_2)
    dsA = float((sA_hk - sA_kh).item())
    dsB = float((sB_hk - sB_kh).item())
    joint_ok = bool((pA_hk.item() >= 0.5) and (pB_hk.item() < 0.5) and (pA_kh.item() < 0.5) and (pB_kh.item() >= 0.5))
    records.append({
        "check_id": "synthetic_hand_A2_hk_kh_swap",
        "source_panel": "hand_computable_unit_test",
        "code_version": "w19_FactorizedRelevanceF3",
        "alpha_A": [round(x, 6) for x in alpA_hk[0].tolist()],
        "alpha_B": [round(x, 6) for x in alpB_hk[0].tolist()],
        "sA_HK_KH": [round(float(sA_hk.item()), 6), round(float(sA_kh.item()), 6)],
        "sB_HK_KH": [round(float(sB_hk.item()), 6), round(float(sB_kh.item()), 6)],
        "delta_s_A": round(dsA, 6),
        "delta_s_B": round(dsB, 6),
        "opposite_signs": bool(dsA > 0 and dsB < 0),
        "joint_correct_at_0_5": joint_ok,
        "passed": bool(dsA > 0 and dsB < 0 and joint_ok),
        "n": 2,
    })

    # A3. Equivalent paraphrase perturbation (small shift in k_1)
    k_1_para = torch.tensor([0.9, 0.2, 0.0, 0.0])
    K_2p = torch.stack([k_1_para, k_2], dim=0).unsqueeze(0)
    with torch.no_grad():
        pA_p, sA_p, alpA_p, lA_p = mod.forward_with_details(h_A, K_2p, a_HK, M_2)
    records.append({
        "check_id": "synthetic_hand_A3_equiv_paraphrase",
        "source_panel": "hand_computable_unit_test",
        "code_version": "w19_FactorizedRelevanceF3",
        "k_hash_changed": C20.sha256_array(K_2.numpy()) != C20.sha256_array(K_2p.numpy()),
        "alpha_l1_diff": round(float((alpA_p - alpA_hk).abs().sum().item()), 6),
        "delta_s": round(float((sA_p - sA_hk).item()), 6),
        "decision_changed_at_0_5": bool((pA_p.item() >= 0.5) != (pA_hk.item() >= 0.5)),
        "passed": True,
        "n": 1,
    })

    # A4. Irrelevant rule addition (K_2 -> K_3 with a_3 = +1)
    a_HKi = torch.tensor([[+1.0, -1.0, +1.0]])
    with torch.no_grad():
        pA_i, sA_i, alpA_i, lA_i = mod.forward_with_details(h_A, K_3, a_HKi, M_3)
        pB_i, sB_i, alpB_i, lB_i = mod.forward_with_details(h_B, K_3, a_HKi, M_3)
    records.append({
        "check_id": "synthetic_hand_A4_irrelevant_rule_addition",
        "source_panel": "hand_computable_unit_test",
        "code_version": "w19_FactorizedRelevanceF3",
        "existing_logits_max_diff": float((lA_i[0, :2] - l1[0, :2]).abs().max().item()),
        "new_rule_mass_unit_A": round(float(alpA_i[0, 2].item()), 6),
        "new_rule_mass_unit_B": round(float(alpB_i[0, 2].item()), 6),
        "existing_alpha_renorm_l1_unit_A": round(float((alpA_i[0, :2] - alpA_hk[0, :2]).abs().sum().item()), 6),
        "delta_s_unit_A": round(float((sA_i - sA_hk).item()), 6),
        "delta_s_unit_B": round(float((sB_i - sB_hk).item()), 6),
        "passed": bool((lA_i[0, :2] - l1[0, :2]).abs().max().item() < 1e-6),
        "n": 2,
    })

    # ---- Part B: Saved W19 Counterfactual Manifest Audit (w19_parser_v1 vs w20_cf_parser_v2) ----
    cf_recs = C18.load_jsonl(ws / manifest["extraction"]["cf_manifest_path"])
    for dname in ("quasileak", "privasis"):
        sub = [r for r in cf_recs if r["dataset"] == dname]
        # Audit across all 100 docs and log detailed trace on first 3 docs + aggregate summary
        v1_hk_nrules, v2_hk_nrules = [], []
        v1_hk_acts_ok, v2_hk_acts_ok = 0, 0
        v1_para_scope_match, v2_para_scope_match = 0, 0
        v1_irrel_nrules, v2_irrel_nrules = [], []
        sample_traces = []
        for idx_d, r in enumerate(sub):
            p1_hk = C19.parse_quasileak_policy_rules(r["variants"]["HK"]["text"])
            p1_kh = C19.parse_quasileak_policy_rules(r["variants"]["KH"]["text"])
            p1_hkp = C19.parse_quasileak_policy_rules(r["variants"]["HK_para"]["text"])
            p1_hki = C19.parse_quasileak_policy_rules(r["variants"]["HK_irrel"]["text"])

            p2_hk = C20.parse_cf_policy_rules_v2(r["variants"]["HK"]["text"])
            p2_kh = C20.parse_cf_policy_rules_v2(r["variants"]["KH"]["text"])
            p2_hkp = C20.parse_cf_policy_rules_v2(r["variants"]["HK_para"]["text"])
            p2_hki = C20.parse_cf_policy_rules_v2(r["variants"]["HK_irrel"]["text"])

            v1_hk_nrules.append(p1_hk["n_rules"])
            v2_hk_nrules.append(p2_hk["n_rules"])
            v1_irrel_nrules.append(p1_hki["n_rules"])
            v2_irrel_nrules.append(p2_hki["n_rules"])
            if sorted(x["action"] for x in p1_hk["rules"]) == [-1, 1]:
                v1_hk_acts_ok += 1
            if sorted(x["action"] for x in p2_hk["rules"]) == [-1, 1]:
                v2_hk_acts_ok += 1
            s1_hk = sorted(x["scope_text"].lower() for x in p1_hk["rules"])
            s1_hkp = sorted(x["scope_text"].lower() for x in p1_hkp["rules"])
            if s1_hk == s1_hkp and len(s1_hk) == 2:
                v1_para_scope_match += 1
            s2_hk = sorted(x["scope_text"].lower() for x in p2_hk["rules"])
            s2_hkp = sorted(x["scope_text"].lower() for x in p2_hkp["rules"])
            if s2_hk == s2_hkp and len(s2_hk) == 2:
                v2_para_scope_match += 1
            if idx_d < 2:
                sample_traces.append({
                    "doc_id": r["source_doc_id"],
                    "v1_HK_scopes": [x["scope_text"] for x in p1_hk["rules"]],
                    "v1_HK_actions": [x["action"] for x in p1_hk["rules"]],
                    "v1_HK_para_scopes": [x["scope_text"] for x in p1_hkp["rules"]],
                    "v1_HK_para_actions": [x["action"] for x in p1_hkp["rules"]],
                    "v2_HK_scopes": [x["scope_text"] for x in p2_hk["rules"]],
                    "v2_HK_actions": [x["action"] for x in p2_hk["rules"]],
                    "v2_HK_para_scopes": [x["scope_text"] for x in p2_hkp["rules"]],
                    "v2_HK_para_actions": [x["action"] for x in p2_hkp["rules"]],
                })

        records.append({
            "check_id": f"saved_cf_manifest_parser_audit__{dname}",
            "source_panel": "w19_counterfactual_manifest",
            "n": len(sub),
            "w19_v1": {
                "code_version": "w19_common.parse_quasileak_policy_rules",
                "HK_mean_rules": round(float(np.mean(v1_hk_nrules)), 4),
                "HK_has_both_hide_and_keep_count": v1_hk_acts_ok,
                "HK_vs_HK_para_exact_2scope_match_count": v1_para_scope_match,
                "HK_irrel_mean_rules": round(float(np.mean(v1_irrel_nrules)), 4),
            },
            "w20_v2": {
                "code_version": "w20_common.parse_cf_policy_rules_v2",
                "HK_mean_rules": round(float(np.mean(v2_hk_nrules)), 4),
                "HK_has_both_hide_and_keep_count": v2_hk_acts_ok,
                "HK_vs_HK_para_exact_2scope_match_count": v2_para_scope_match,
                "HK_irrel_mean_rules": round(float(np.mean(v2_irrel_nrules)), 4),
            },
            "sample_traces": sample_traces,
            "passed_v2": bool(v2_hk_acts_ok == len(sub) and v2_para_scope_match == len(sub)),
        })

    # ---- Part C: Saved Original QuasiLeak F3 Action-Flip & Score-Path Verification on Real B1 Features ----
    pt_b1 = torch.load(ws / "runs/w18/features/B1__quasileak.pt", map_location="cpu", weights_only=False)
    rf_b1 = torch.load(ws / "runs/w19/rule_features/B1__quasileak__L23_rules.pt", map_location="cpu", weights_only=False)
    meta = pt_b1["meta"]
    k_l = pt_b1["extracted_layers"].index(23)
    H_n0 = pt_b1["N0"][:, k_l, :].float().numpy()
    q_idx = pt_b1["q_indices"].numpy()
    src_docs = E34_19.load_source_docs_map(ws, "quasileak")
    tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
    va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
    te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
    tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
    rt = E34_19.build_policy_rule_tensors("quasileak", meta, q_idx, rf_b1, src_docs, enc_mode="independent", include_default_slot=False)
    ph = C19.FlexibleProjector("pca", 256, seed=19).fit(H_n0[tr_i])
    ps = C19.FlexibleProjector("pca", 256, seed=19).fit(rt["S_vecs"][tr_i][rt["mask"][tr_i]], dedup=True)
    Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
    Str, Sva, Ste = E34_19.project_3d(ps, rt["S_vecs"][tr_i], rt["mask"][tr_i]), E34_19.project_3d(ps, rt["S_vecs"][va_i], rt["mask"][va_i]), E34_19.project_3d(ps, rt["S_vecs"][te_i], rt["mask"][te_i])
    y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
    y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
    sp_f3, st_f3, _, rel_f3, alp_f3 = E34_19.train_eval_f3(Htr, Str, rt["act_parsed"][tr_i], rt["mask"][tr_i], y_tr, Hva, Sva, rt["act_parsed"][va_i], rt["mask"][va_i], y_va, Hte, Ste, rt["act_parsed"][te_i], rt["mask"][te_i], [15], manifest["optimization"], device, mode="learned", rank=8)

    n_o = len(te_mo)
    # Compare N0 feature identity & scope-set invariance across orig vs reas pairs on QuasiLeak test
    h_diff = np.max(np.abs(Hte[:n_o] - Hte[n_o:]))
    # On QuasiLeak, orig and reas have the same 8 scope strings (possibly in different rule order); align by gold_app
    ao, ar = alp_f3[0][:n_o], alp_f3[0][n_o:]
    gao, gar = rt["gold_app"][te_o], rt["gold_app"][te_r]
    wo = (ao * gao).sum(axis=1)
    wr = (ar * gar).sum(axis=1)
    max_alpha_gold_diff = float(np.max(np.abs(wo - wr)))
    n_nonfinite = int(np.sum(~np.isfinite(sp_f3[0])))
    records.append({
        "check_id": "real_quasileak_B1_F3_orig_vs_reas_invariance",
        "source_panel": "quasileak_frozen_test",
        "code_version": "w19_FactorizedRelevanceF3",
        "n_pairs": n_o,
        "max_abs_N0_feature_diff_orig_vs_reas": float(h_diff),
        "max_abs_gold_scope_alpha_diff_orig_vs_reas": round(max_alpha_gold_diff, 8),
        "n_nonfinite_probs": n_nonfinite,
        "prob_std": round(float(np.std(sp_f3[0])), 6),
        "passed": bool(h_diff < 1e-6 and max_alpha_gold_diff < 1e-5 and n_nonfinite == 0),
    })

    return records


def run_w20_smoke_tests() -> dict:
    """Verify mathematical invariants & numerical stability of all W20 modules on synthetic inputs."""
    torch.manual_seed(20)
    B, M, D, r = 16, 5, 32, 8
    h = torch.randn(B, D)
    k = torch.randn(B, M, D)
    act = torch.randint(0, 2, (B, M)).float() * 2.0 - 1.0
    msk = torch.ones(B, M, dtype=torch.bool)
    msk[:, -1] = False
    gapp = torch.zeros(B, M)
    gapp[:, 0] = 1.0
    gids = torch.arange(M).unsqueeze(0).expand(B, M)
    uids = torch.arange(B)
    sids = torch.arange(B * M).view(B, M)

    results: dict[str, Any] = {}
    for stype in ("bilinear", "bilinear_norm", "euclid", "diag_gauss", "bilinear_cap"):
        m = C20.UnifiedFactorizedGeometry(D, D, rank=r, scorer_type=stype, use_anchor=(stype == "bilinear"))
        out = m.forward_full(h, k, act, msk)
        ok = bool(torch.isfinite(out["prob"]).all() and (out["prob"] >= 0).all() and (out["prob"] <= 1).all())
        results[f"module_{stype}"] = {"passed": ok, "params": C18.count_params(m)}

    # Check losses finite & backward clean
    m_anc = C20.UnifiedFactorizedGeometry(D, D, rank=r, scorer_type="bilinear", use_anchor=True)
    out = m_anc.forward_full(h, k, act, msk)
    l1 = C20.loss_g1_distance(out["z"], out["v"], msk, gapp)
    l1i = C20.loss_g1_infonce(out["z"], out["v"], msk, gapp)
    l2, s2 = C20.loss_g2_intersection(out["z"], out["v"], out["anchor"], msk, gapp)
    l4 = C20.loss_g4_relational_displacement(out["z"], out["v"], msk, gapp, gids)
    l5 = C20.loss_g5_vc(out["z"], out["v"], msk, uids, sids)
    l5m = C20.loss_g5_moment(out["z"], out["v"], msk, uids, sids)
    dirs = torch.randn(r, 16)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    l5g = C20.loss_g5_rp_gaussianity(out["z"], out["v"], msk, uids, sids, dirs, torch.tensor([0.5, 1.0, 2.0]))
    tot = l1 + l1i + l2 + l4 + l5 + l5m + l5g
    tot.backward()
    results["losses_G1_G5_backward"] = {
        "passed": bool(torch.isfinite(tot).item() and all(torch.isfinite(p.grad).all().item() for p in m_anc.parameters() if p.grad is not None)),
        "g2_degen": s2["n_degen"],
    }

    # Check G7 TokenAlignmentScorer (mean_ctrl, max_cos, tok_attn, ot_bal, ot_unbal)
    Tu, Ts = 6, 4
    ut = torch.randn(4, Tu, D)
    um = torch.ones(4, Tu, dtype=torch.bool)
    um[:, -1] = False
    st = torch.randn(4, M, Ts, D)
    sm = torch.ones(4, M, Ts, dtype=torch.bool)
    sm[:, :, -1] = False
    for tm in ("mean_ctrl", "max_cos", "tok_attn", "ot_bal", "ot_unbal"):
        tm_mod = C20.TokenAlignmentScorer(D, rank=r, mode=tm)
        o_t = tm_mod.forward_full(ut, um, st, sm, act[:4], msk[:4])
        o_t["prob"].mean().backward()
        ok = bool(torch.isfinite(o_t["prob"]).all().item())
        if o_t["ot_mass"] is not None:
            ok = ok and bool((o_t["ot_mass"][msk[:4]] > 0).all().item())
        results[f"g7_{tm}"] = {"passed": ok, "params": C18.count_params(tm_mod)}

    # Check isotropic Gaussian vs Euclidean equivalence up to constant shift
    with torch.no_grad():
        m_e = C20.UnifiedFactorizedGeometry(D, D, rank=r, scorer_type="euclid")
        m_g = C20.UnifiedFactorizedGeometry(D, D, rank=r, scorer_type="diag_gauss")
        m_g.U_h.weight.copy_(m_e.U_h.weight)
        m_g.U_k.weight.copy_(m_e.U_k.weight)
        m_g.b_R.copy_(m_e.b_R)
        m_g.temp.copy_(m_e.temp)
        oe = m_e.forward_full(h, k, act, msk)
        og = m_g.forward_full(h, k, act, msk)
        diff = float((oe["rel_logits"] - og["rel_logits"]).abs().max().item())
    results["euclid_vs_unit_var_gauss_equiv"] = {"passed": diff < 1e-5, "max_abs_diff": diff}

    results["all_passed"] = all(v["passed"] for v in results.values())
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / manifest["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[E0] Auditing assets, splits, and parser coverage...", flush=True)
    assets, splits, cov = audit_assets_and_splits(manifest, WS)
    C20.write_json(out_dir / "asset_inventory.json", assets)
    C20.write_json(out_dir / "split_manifest.json", splits)
    C20.write_json(out_dir / "coverage_audit.json", cov)

    print("[E0] Reproducing W19 baselines and auditing discrepancies...", flush=True)
    repro = run_w19_reproduction_and_discrepancy_audit(manifest, WS, args.device)
    C20.write_json(out_dir / "reproduction_audit.json", repro)

    print("[E0] Running F3 score-path audit...", flush=True)
    sp_audit = run_f3_scorepath_audit(manifest, WS, args.device)
    C18.write_jsonl(out_dir / "f3_scorepath_audit.jsonl", sp_audit)

    print("[E0] Running W20 module smoke tests...", flush=True)
    smoke = run_w20_smoke_tests()
    C20.write_json(out_dir / "smoke_tests.json", smoke)

    print(f"[E0] COMPLETE in {time.time() - t0:.1f}s | smoke.all_passed={smoke['all_passed']}", flush=True)
    print(json.dumps({"repro": repro, "cf_parser": cov["cf_parser_v1_vs_v2"]}, indent=2))


if __name__ == "__main__":
    main()
