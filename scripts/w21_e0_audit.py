"""Week 21 Checkpoint D0 (Step E0) — Reproduction, Assets, Splits, Layout Spec, Deep Scope Audit & Smoke Tests.

Preserves all W18-W20 assets strictly read-only. Writes under reports/week21_data/:
  - asset_inventory.json
  - split_manifest.json
  - layout_spec.json
  - scope_audit.jsonl
  - smoke_tests.json
  - reproduction_audit.json
"""
from __future__ import annotations

import argparse
import collections
import csv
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
import transformers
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
import w20_e1_headroom as E1_20  # noqa: E402
import w21_common as C21  # noqa: E402


def build_layout_spec() -> dict[str, Any]:
    """Exact code-derived specification of every layout, pooling, normalization, and scorer path."""
    return {
        "layouts": {
            "N0": {
                "builder": "w18_common.build_layout_N0",
                "template": "Document:\\n{text}",
                "policy_present": False,
                "max_seq_len": 4096,
            },
            "N1": {
                "builder": "w18_common.build_layout_N1",
                "template": "Disclosure Policy:\\n{policy}\\n\\nDocument:\\n{text}",
                "policy_present": True,
                "order": "policy_before_document",
                "max_seq_len": 4096,
                "w20_cf_panel_note": (
                    "w20_extract_features.py:348 used prefix 'Policy:\\n{ptxt}\\n\\nDocument:\\n' with max_length=3584 "
                    "on synthetic cf_panel, whereas w18_common.build_layout_N1 used 'Disclosure Policy:\\n...\\n\\nDocument:\\n' "
                    "with max_len=4096. Week 21 E3 uses exact build_layout_N1 consistently and keeps W20 cf_panel read-only."
                ),
            },
            "N2": {
                "builder": "w18_common.build_layout_N2",
                "template": "Document:\\n{text}\\n\\nDisclosure Policy:\\n{policy}\\n\\nDecision:",
                "policy_present": True,
                "order": "document_before_policy_causal_negative_control",
                "prefix_matched_to_N0": True,
                "max_seq_len": 4096,
            },
            "S": {
                "builder": "w20_extract_features.encode_texts_multilayer",
                "template": "{scope_text} (standalone, action-free, no prefix)",
                "pooling": "mean over non-padding attention_mask tokens at layer l",
                "max_seq_len_w20_pooled": 256,
                "max_toks_w20_token_cache": 16,
                "max_toks_w21_untrunc_cache": 256,
            },
            "NS_all": {
                "builder": "w20_common.build_layout_NS_all",
                "template": "Disclosure Scopes:\\n- {sorted_unique_scopes...}\\n\\nDocument:\\n{text}",
                "scope_ordering": "case_insensitive_alphabetical_independent_of_actions",
                "max_seq_len": 4096,
            },
            "NS_pair": {
                "builder": "w21_extract_features.build_layout_NS_pair",
                "template": "Disclosure Scope:\\n- {single_scope_text}\\n\\nDocument:\\n{text}",
                "rule_enumeration": "all_candidate_parsed_rules_no_gold_filtering",
                "max_seq_len": 4096,
            },
        },
        "pooling_historical": {
            "unit_alignment": "w18_common.char_spans_to_token_indices (sorted unique tokens overlapping any char span in unit['char_spans'])",
            "pooling_fn": "unweighted arithmetic mean across all aligned unit tokens in FP32, stored as FP16",
            "multi_span_groups": "union of token indices across constituent spans; no inter-span tokens inserted",
        },
        "Q0_cos_exact_historical_code_path": {
            "source_files": ["scripts/w20_e1_headroom.py:426-437,518-539", "scripts/w19_common.py:561-635,704-749"],
            "preprocessing_full_width": (
                "Separate per-modality FlexibleProjector('full', None, post_standardize=True) fitted on H_n0[tr_i] "
                "and deduplicated S_all[tr_i][mask] respectively (each applies StandardScaler -> separate mu_h/sd_h and mu_s/sd_s)."
            ),
            "preprocessing_compressed_width_256": (
                "Separate per-modality FlexibleProjector('pca', 256, post_standardize=True) fitted independently on H_n0[tr_i] "
                "and S_all[tr_i] (yielding DIFFERENT unaligned PCA coordinate frames), then cosine taken on truncated first min(d_h, d_k) dims."
            ),
            "similarity_and_aggregation": (
                "hn = normalize(h); kn = normalize(k_j); rel_logit_ij = (hn . kn) * clamp(temp, 0.1, 50.0); "
                "alpha_ij = softmax_j(rel_logit_ij over valid mask); s_i = sum_j(alpha_ij * a_j) in [-1, 1]; "
                "prob_i = clamp((s_i + 1)/2, 1e-5, 1-1e-5). Scalar temp initialized at 5.0 and fitted by AdamW (lr=5e-2, "
                "balanced BCE on train, early stop by val macro-F1, patience=5, max_epochs=50)."
            ),
            "threshold_and_tie_rule": "val macro-F1 grid search (tie: closest to 0.5 then lower); discrete pred = (prob >= thr).",
        },
        "locked_w21_native_logreg_preprocessing": {
            "standardization": "single train-only z-score (mean, std.clamp_min(1e-6)) inside C19.fit_predict_logreg_gpu",
            "w19_t2_double_scaler_status": "preserved_historically_not_used_as_default",
        },
    }


def run_smoke_tests(proto: dict, ws: Path) -> dict[str, Any]:
    """Run all Section 3.3 numerical, causal-mask, alignment, norm, and hand-computable fixture checks."""
    tests: dict[str, Any] = {}

    # 1. Hand-computable toy fixture (pooling, cosine, R6 Haar orth invariance, softmax, action agg, action-flip identity)
    rng = np.random.default_rng(21)
    toks_u = np.array([[1.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    h_mean = toks_u.mean(axis=0)  # [2, 0, 0, 0]
    s_rules = np.array([
        [1.0, 0.0, 0.0, 0.0],   # cos = 1.0
        [0.0, 1.0, 0.0, 0.0],   # cos = 0.0
    ], dtype=np.float32)
    sim, zinfo = C21.compute_cosine_matrix(h_mean[None, :], s_rules[None, :, :], np.array([[True, True]]))
    assert abs(float(sim[0, 0]) - 1.0) < 1e-6 and abs(float(sim[0, 1]) - 0.0) < 1e-6
    # Exact softmax & action agg with temp=2.0, actions=[+1, -1]
    a1 = np.array([[+1.0, -1.0]], dtype=np.float32)
    a2 = np.array([[-1.0, -1.0]], dtype=np.float32)
    m = np.array([[True, True]])
    p1, s1, al1, _ = C21.aggregate_similarity_to_probs(sim, a1, m, temp=2.0)
    p2, s2, al2, _ = C21.aggregate_similarity_to_probs(sim, a2, m, temp=2.0)
    expected_al0 = math.exp(2.0) / (math.exp(2.0) + 1.0)
    expected_s1 = expected_al0 * 1.0 + (1.0 - expected_al0) * (-1.0)
    delta_s_obs = float(s2[0] - s1[0])
    delta_s_exact = float(np.sum(al1[0] * (a2[0] - a1[0])))
    # R6 Haar orthogonal invariance check on random 64-D vectors
    H_toy = rng.standard_normal((16, 64)).astype(np.float32)
    S_toy = rng.standard_normal((16, 4, 64)).astype(np.float32)
    M_toy = np.ones((16, 4), dtype=bool)
    sim_raw, _ = C21.compute_cosine_matrix(H_toy, S_toy, M_toy)
    r6 = C21.SharedSpaceProjector("R6_shared_orth_rot", seed=21).fit(H_toy, S_toy.reshape(-1, 64))
    sim_rot, _ = C21.compute_cosine_matrix(r6.transform(H_toy), r6.transform_3d(S_toy, M_toy), M_toy)
    r6_max_diff = float(np.max(np.abs(sim_raw - sim_rot)))
    r6_orth_err = float(np.linalg.norm(r6.basis.T @ r6.basis - np.eye(64), ord="fro"))
    tests["hand_computable_fixture"] = {
        "cos_exact_err": round(float(abs(sim[0, 0] - 1.0) + abs(sim[0, 1])), 10),
        "softmax_exact_err": round(float(abs(al1[0, 0] - expected_al0)), 10),
        "score_exact_err": round(float(abs(s1[0] - expected_s1)), 10),
        "action_flip_identity_err": round(float(abs(delta_s_obs - delta_s_exact)), 10),
        "r6_cosine_invariance_max_diff": round(r6_max_diff, 10),
        "r6_orthogonality_fro_err": round(r6_orth_err, 10),
        "passed": bool(
            abs(al1[0, 0] - expected_al0) < 1e-6
            and abs(delta_s_obs - delta_s_exact) < 1e-6
            and r6_max_diff < 1e-5
            and r6_orth_err < 1e-4
        ),
    }

    # 2. Multi-span group alignment & padding exclusion unit test
    offs = [(0, 0), (0, 9), (9, 10), (10, 15), (16, 21), (22, 26), (27, 32), (0, 0)]
    # doc_char_start = 10, doc_char_end = 32; two disjoint spans [0,5) and [17,22) -> global [10,15) and [27,32)
    t_idx = C18.char_spans_to_token_indices(offs, 10, 32, [[0, 5], [17, 22]])
    tests["multi_span_alignment"] = {
        "returned_tokens": t_idx,
        "expected_tokens": [3, 6],
        "excludes_inter_span_and_special_tokens": t_idx == [3, 6],
        "passed": t_idx == [3, 6],
    }

    # 3. Real cached tensor checks across B1 & B2 x QuasiLeak & Privasis:
    #    N0 equality across arms, N2 == N0 causal-mask equality, finite & nonzero norms
    cache_checks = {}
    for bkey, bcfg in proto["backbones"].items():
        prim_l = int(bcfg["primary_layer"])
        for dname in ("quasileak", "privasis"):
            pt = torch.load(ws / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            k_ext = pt["extracted_layers"].index(prim_l)
            meta = pt["meta"]
            N0 = pt["N0"][:, k_ext, :].float().numpy()
            N1 = pt["N1"][:, k_ext, :].float().numpy()
            N2 = pt["N2"][:, k_ext, :].float().numpy()

            ut = "group" if dname == "quasileak" else "attribute_occurrence"
            a0, a1 = ("orig", "reas") if dname == "quasileak" else ("base", "smoothed")
            i0, i1, _, _ = N18.build_paired_index_map(meta, ut, a0, a1)
            n0_arm_diff = float(np.max(np.abs(N0[i0] - N0[i1])))
            n2_vs_n0_diff = float(np.max(np.abs(N2[i0] - N0[i0])))
            n1_vs_n0_diff = float(np.max(np.abs(N1[i0] - N0[i0])))

            # Causal-mask invariance diagnostics: cross-arm N2(orig/base) vs N2(reas/smoothed) & N2 vs N0 cosine
            n2_norm0 = np.maximum(np.linalg.norm(N2[i0], axis=1), 1e-8)
            n2_norm1 = np.maximum(np.linalg.norm(N2[i1], axis=1), 1e-8)
            n0_norm0 = np.maximum(np.linalg.norm(N0[i0], axis=1), 1e-8)
            n2_arm_rel = np.linalg.norm(N2[i0] - N2[i1], axis=1) / n2_norm0
            n2_arm_cos = np.sum(N2[i0] * N2[i1], axis=1) / (n2_norm0 * n2_norm1)
            n2_n0_cos = np.sum(N2[i0] * N0[i0], axis=1) / (n2_norm0 * n0_norm0)

            n_nonfinite = int(np.sum(~np.isfinite(N0)) + np.sum(~np.isfinite(N1)) + np.sum(~np.isfinite(N2)))
            n_zero_n0 = int(np.sum(np.linalg.norm(N0[i0], axis=1) < 1e-6))
            n_zero_n1 = int(np.sum(np.linalg.norm(N1[i0], axis=1) < 1e-6))
            n_zero_n2 = int(np.sum(np.linalg.norm(N2[i0], axis=1) < 1e-6))

            # Check scope cache finite/nonzero norms
            ml = torch.load(ws / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            ml_pos = ml["layers_1idx"].index(prim_l)
            S_v = ml["vecs"][:, ml_pos, :].float().numpy()
            n_nonfinite_s = int(np.sum(~np.isfinite(S_v)))
            n_zero_s = int(np.sum(np.linalg.norm(S_v, axis=1) < 1e-6))

            passed = bool(
                n0_arm_diff == 0.0
                and float(np.median(n2_arm_rel)) == 0.0
                and float(np.mean(n2_arm_cos)) > 0.999
                and float(np.mean(n2_n0_cos)) > 0.999
                and n1_vs_n0_diff > 0.1
                and n_nonfinite == 0
                and n_nonfinite_s == 0
                and n_zero_n0 == 0
                and n_zero_n1 == 0
                and n_zero_n2 == 0
                and n_zero_s == 0
            )
            cache_checks[f"{bkey}__{dname}"] = {
                "n_paired_units": int(len(i0)),
                "n0_cross_arm_max_abs_diff": round(n0_arm_diff, 8),
                "n2_cross_arm_med_rel_l2": round(float(np.median(n2_arm_rel)), 8),
                "n2_cross_arm_p99_rel_l2": round(float(np.percentile(n2_arm_rel, 99)), 6),
                "n2_cross_arm_mean_cos": round(float(np.mean(n2_arm_cos)), 8),
                "n2_vs_n0_max_abs_diff": round(n2_vs_n0_diff, 8),
                "n2_vs_n0_mean_abs_diff": round(float(np.mean(np.abs(N2[i0] - N0[i0]))), 8),
                "n2_vs_n0_mean_cos": round(float(np.mean(n2_n0_cos)), 8),
                "n2_vs_n0_n_cos_lt_099": int(np.sum(n2_n0_cos < 0.99)),
                "n1_vs_n0_max_abs_diff": round(n1_vs_n0_diff, 6),
                "nonfinite_units": n_nonfinite,
                "zero_norm_n0": n_zero_n0,
                "zero_norm_n1": n_zero_n1,
                "zero_norm_n2": n_zero_n2,
                "nonfinite_scopes": n_nonfinite_s,
                "zero_norm_scopes": n_zero_s,
                "passed": passed,
            }
    tests["cached_feature_invariants"] = cache_checks
    tests["all_passed"] = bool(
        tests["hand_computable_fixture"]["passed"]
        and tests["multi_span_alignment"]["passed"]
        and all(v["passed"] for v in cache_checks.values())
    )
    return tests


def run_asset_split_scope_audit(proto: dict, ws: Path) -> tuple[dict, dict, list[dict]]:
    assets: dict[str, Any] = {
        "week": 21,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "untouched_official_holdout_status": "NONE_AVAILABLE_REUSED_DIAGNOSTIC_TEST",
        "backbones": {},
        "datasets": {},
        "caches": {},
    }

    for bkey, bcfg in proto["backbones"].items():
        mdir = ws / bcfg["local_dir"]
        tok_cfg_p = mdir / "tokenizer_config.json"
        tok_cls = None
        if tok_cfg_p.exists():
            try:
                tok_cls = json.loads(tok_cfg_p.read_text(encoding="utf-8")).get("tokenizer_class")
            except Exception:
                tok_cls = None
        assets["backbones"][bkey] = {
            "repo_id": bcfg["repo_id"],
            "revision": bcfg["revision"],
            "local_dir_exists": mdir.exists(),
            "tokenizer_class": tok_cls,
            "hidden_dim": bcfg["hidden_dim"],
            "n_layers": bcfg["n_layers"],
            "primary_layer": bcfg["primary_layer"],
            "compact_layers_1idx": bcfg["compact_layers_1idx"],
        }

    for dname, dcfg in proto["datasets"].items():
        fp = ws / dcfg["frozen_test_file"]
        h = C18.sha256_file(fp) if fp.exists() else None
        assets["datasets"][dname] = {
            "path": dcfg["frozen_test_file"],
            "exists": fp.exists(),
            "sha256": h,
            "expected_prefix": dcfg["expected_sha256_prefix"],
            "hash_match": bool(h and h.startswith(dcfg["expected_sha256_prefix"])),
        }
        for bkey, bcfg in proto["backbones"].items():
            for ck in ("w18_cache", "w19_rule_cache", "w20_ns_all_cache", "w20_ml_scopes_cache", "w20_tokens_cache", "w20_cf_panel_cache"):
                cp = ws / dcfg[ck].format(backbone=bkey, layer=bcfg["primary_layer"])
                assets["caches"][f"{bkey}__{dname}__{ck}"] = {
                    "path": str(cp.relative_to(ws)),
                    "exists": cp.exists(),
                    "bytes": cp.stat().st_size if cp.exists() else 0,
                }

    # Split manifest + deep scope audit + W20 token truncation audit
    split_manifest: dict[str, Any] = {"quasileak": {}, "privasis": {}, "w20_token_truncation": {}}
    scope_audit_rows: list[dict] = []

    pt_ql = torch.load(ws / "runs/w18/features/B1__quasileak.pt", map_location="cpu", weights_only=False)
    pt_pz = torch.load(ws / "runs/w18/features/B1__privasis.pt", map_location="cpu", weights_only=False)

    # QuasiLeak splits
    ql_meta = pt_ql["meta"]
    tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "train")
    va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "val")
    te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(ql_meta, "group", "orig", "reas", lambda m: m["split"] == "test")
    tr_p = set(C19.profile_id(m["doc_id"]) for m in tr_mo)
    va_p = set(C19.profile_id(m["doc_id"]) for m in va_mo)
    te_p = set(C19.profile_id(m["doc_id"]) for m in te_mo)

    ql_folds = []
    for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
        hset = set(held)
        tr_hd = set(m["doc_id"] for m in tr_mo if m["attr"] in hset)
        va_hd = set(m["doc_id"] for m in va_mo if m["attr"] in hset)
        tr_hp = set(C19.profile_id(d) for d in tr_hd)
        pols_tr = set(pt_ql["unique_policies"][int(pt_ql["q_indices"][i])] for i in np.concatenate([tr_o, tr_r]))
        n_pol_excl = sum(1 for p in pols_tr if not any(a in p.lower() for a in hset))
        ql_folds.append({
            "fold": fi, "held_families": held,
            "test_pairs": int(sum(1 for m in te_mo if m["attr"] in hset)),
            "test_arms": int(2 * sum(1 for m in te_mo if m["attr"] in hset)),
            "u_label_train_pairs": int(sum(1 for m in tr_mo if m["attr"] not in hset)),
            "u_doc_train_pairs": int(sum(1 for m in tr_mo if m["doc_id"] not in tr_hd)),
            "u_doc_val_pairs": int(sum(1 for m in va_mo if m["doc_id"] not in va_hd)),
            "u_profile_train_pairs": int(sum(1 for m in tr_mo if C19.profile_id(m["doc_id"]) not in tr_hp)),
            "u_text_train_policies_remaining": n_pol_excl,
            "u_text_status": "SUPPORTED" if n_pol_excl > 0 else "UNSUPPORTED_SPLIT",
        })

    split_manifest["quasileak"] = {
        "train_pairs": len(tr_mo), "val_pairs": len(va_mo), "test_pairs": len(te_mo),
        "test_unit_arms": 2 * len(te_mo),
        "train_profiles": len(tr_p), "val_profiles": len(va_p), "test_profiles": len(te_p),
        "profile_overlaps": {"tr_va": len(tr_p & va_p), "tr_te": len(tr_p & te_p), "va_te": len(va_p & te_p)},
        "test_class_counts": {
            "PROTECT": int(sum(1 for m in te_mo + te_mr if m["label"] == 1)),
            "PERMIT": int(sum(1 for m in te_mo + te_mr if m["label"] == 0)),
        },
        "test_strict_hk_arms": int(sum(1 for m in te_mo + te_mr if m.get("strict_hk", False))),
        "test_neutral_arms": int(sum(1 for m in te_mo + te_mr if not m.get("strict_hk", False))),
        "unseen_folds": ql_folds,
    }

    # Privasis splits & U-TEXT feasibility audit
    pz_b, pz_s, pz_mb, _ = N18.build_paired_index_map(pt_pz["meta"], "attribute_occurrence", "base", "smoothed")
    fold_cnt = collections.Counter(m["fold"] for m in pz_mb)
    fam_docs: dict[str, set[str]] = collections.defaultdict(set)
    fam_units: dict[str, int] = collections.defaultdict(int)
    doc_pols: dict[str, list[str]] = collections.defaultdict(list)
    for bi, si, m in zip(pz_b, pz_s, pz_mb):
        fam_docs[m["attr_family"]].add(m["doc_id"])
        fam_units[m["attr_family"]] += 1
        doc_pols[m["doc_id"]].append(pt_pz["unique_policies"][int(pt_pz["q_indices"][bi])].lower())
        doc_pols[m["doc_id"]].append(pt_pz["unique_policies"][int(pt_pz["q_indices"][si])].lower())
    pz_fams = []
    all_pz_docs = sorted(doc_pols.keys())
    for f in sorted(fam_docs.keys()):
        if len(fam_docs[f]) >= 10:
            f_kw = f.replace("_", " ").lower()
            docs_with_text = {d for d in all_pz_docs if any(f_kw in p for p in doc_pols[d])}
            rem_u_text = len(set(all_pz_docs) - fam_docs[f] - docs_with_text)
            pz_fams.append({
                "family": f, "n_docs": len(fam_docs[f]), "n_units": fam_units[f],
                "u_doc_train_docs": len(all_pz_docs) - len(fam_docs[f]),
                "u_text_train_docs_remaining": rem_u_text,
                "u_text_status": "SUPPORTED" if rem_u_text >= 30 else "UNSUPPORTED_SPLIT",
            })
    split_manifest["privasis"] = {
        "n_docs": len(all_pz_docs), "n_paired_units": len(pz_mb),
        "fold_unit_counts": {str(k): int(v) for k, v in sorted(fold_cnt.items())},
        "class_counts_base": {
            "PROTECT": int(sum(1 for m in pz_mb if m["label"] == 1)),
            "PERMIT": int(sum(1 for m in pz_mb if m["label"] == 0)),
        },
        "unseen_families": pz_fams,
    }

    # Deep scope audit (QuasiLeak + Privasis)
    ql_scopes = [r["scope_text"] for p in pt_ql["unique_policies"] for r in C19.parse_quasileak_policy_rules(p)["rules"]]
    pz_scopes = [
        r["scope_text"]
        for p in pt_pz["unique_policies"]
        for r in C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p))["rules"]
    ]
    ql_sum, ql_recs = C21.audit_scope_list_summary(ql_scopes)
    pz_sum, pz_recs = C21.audit_scope_list_summary(pz_scopes)
    split_manifest["deep_scope_audit"] = {"quasileak": ql_sum, "privasis": pz_sum}
    for r in ql_recs:
        scope_audit_rows.append({"dataset": "quasileak", **r})
    for r in pz_recs:
        scope_audit_rows.append({"dataset": "privasis", **r})

    # Audit W20 token truncation counts
    for bkey in proto["backbones"].keys():
        for dname in ("quasileak", "privasis"):
            tp = ws / proto["datasets"][dname]["w20_tokens_cache"].format(backbone=bkey)
            if tp.exists():
                tobj = torch.load(tp, map_location="cpu", weights_only=False)
                split_manifest["w20_token_truncation"][f"{bkey}__{dname}"] = {
                    "n_uniq_units": int(len(tobj["unit_lens"])),
                    "n_unit_trunc_w20": int(tobj["n_unit_trunc"]),
                    "max_unit_len_w20": int(tobj["unit_toks"].shape[1]),
                    "n_uniq_scopes": int(len(tobj["scope_lens"])),
                    "n_scope_trunc_w20": int(tobj["n_scope_trunc"]),
                    "max_scope_len_w20": int(tobj["scope_toks"].shape[1]),
                }

    return assets, split_manifest, scope_audit_rows


def load_w20_reference_map(ws: Path, proto: dict) -> tuple[dict, dict]:
    hmap = {}
    with (ws / proto["e0_audit"]["w20_headroom_csv"]).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["backbone"], r["dataset"], r["regime_split"], int(r["layer"]), r["width"], r["probe"], r["supervision"])
            hmap[key] = float(r["auroc"]) if r.get("auroc") not in (None, "", "None") else None
    tmap = {}
    with (ws / proto["e0_audit"]["w20_transfer_csv"]).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["backbone"], r["dataset"], r["transfer_regime"], r["arm_id"])
            tmap[key] = float(r["auroc"]) if r.get("auroc") not in (None, "", "None") else None
    return hmap, tmap


def run_w20_reproduction(proto: dict, ws: Path, device: str) -> dict[str, Any]:
    """Reproduce W20 Q0_cos (full), Q1_logreg_N0/N1, Q2_bilinear (W/A), Q4_bilinear_full (W/A),
    and F3_A strict doc-unit exclusion transfer on primary layers (B1 L23, B2 L16) for both datasets.
    """
    hmap, tmap = load_w20_reference_map(ws, proto)
    tol = float(proto["locked_preprocessing"]["reproduction_auroc_abs_tol"])
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    opt_cfg = proto["optimization"]
    seeds = proto["seeds"]
    checks = []

    for bkey, bcfg in proto["backbones"].items():
        prim_l = int(bcfg["primary_layer"])
        for dname in ("quasileak", "privasis"):
            w18 = torch.load(ws / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            ml = torch.load(ws / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            k_ext = w18["extracted_layers"].index(prim_l)
            l_pos = ml["layers_1idx"].index(prim_l)
            meta = w18["meta"]
            q_idx = w18["q_indices"].numpy()
            uniq_pols = w18["unique_policies"]
            src_docs = E34_19.load_source_docs_map(ws, dname)

            H_n0 = w18["N0"][:, k_ext, :].float().numpy()
            H_n1 = w18["N1"][:, k_ext, :].float().numpy()
            rt = E1_20.build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml, l_pos, src_docs)
            S_all, Act_all, Msk_all, Gapp_all = rt["S_vecs"], rt["act_parsed"], rt["mask"], rt["gold_app"]

            if dname == "quasileak":
                tr_o, tr_r, tr_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
                va_o, va_r, va_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
                te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
                tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
                y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
                y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)

                # Deterministic native N0, N1 logreg
                for lname, X_raw in [("N0", H_n0), ("N1", H_n1)]:
                    _, p_te, thr, _ = C19.fit_predict_logreg_gpu(X_raw[tr_i], y_tr, X_raw[va_i], y_va, X_raw[te_i], c_grid, device=device)
                    au = float(E1_19.eval_quasileak_probs([p_te], [thr], te_mo, te_mr, do_boot=False)["auroc"])
                    ref = hmap.get((bkey, dname, "regular", prim_l, "full", f"Q1_logreg_{lname}", "W"))
                    diff = abs(au - ref) if ref is not None else None
                    checks.append({
                        "check_id": f"{bkey}_{dname}_Q1_logreg_{lname}", "deterministic": True,
                        "w21_auroc": round(au, 6), "w20_ref_auroc": round(ref, 6) if ref is not None else None,
                        "abs_diff": round(diff, 6) if diff is not None else None,
                        "within_tol": bool(diff is not None and diff <= tol), "n": 2 * len(te_mo),
                    })

                # Full-width Q0_cos & Q4_bilinear_full (W, A) + 256-D Q2_bilinear (W, A)
                for k_req, w_lbl in [(None, "full"), (256, "256")]:
                    pm = "full" if k_req is None else "pca"
                    ph = C19.FlexibleProjector(pm, k_req, seed=20).fit(H_n0[tr_i])
                    ps = C19.FlexibleProjector(pm, k_req, seed=20).fit(
                        C20.dedup_rows_fast(S_all[tr_i][Msk_all[tr_i]], rt["scope_text_ids"][tr_i][Msk_all[tr_i]]), dedup=False
                    )
                    Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
                    Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk_all[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk_all[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk_all[te_i])

                    if w_lbl == "full":
                        r0 = E1_20.fit_eval_pair_probe("Q0_cos", Htr, Str, Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva, Sva, Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte, Ste, Act_all[te_i], Msk_all[te_i], "W", seeds, opt_cfg, device, rank=8)
                        au0 = float(E1_19.eval_quasileak_probs(r0["probs"], r0["thrs"], te_mo, te_mr, do_boot=False)["auroc"])
                        ref0 = hmap.get((bkey, dname, "regular", prim_l, "full", "Q0_cos", "W"))
                        diff0 = abs(au0 - ref0) if ref0 is not None else None
                        checks.append({
                            "check_id": f"{bkey}_{dname}_Q0_cos_full", "deterministic": True,
                            "w21_auroc": round(au0, 6), "w20_ref_auroc": round(ref0, 6) if ref0 is not None else None,
                            "abs_diff": round(diff0, 6) if diff0 is not None else None,
                            "within_tol": bool(diff0 is not None and diff0 <= tol), "n": 2 * len(te_mo),
                        })

                    pname = "Q4_bilinear_full" if w_lbl == "full" else "Q2_bilinear"
                    for sup in ("W", "A"):
                        rb = E1_20.fit_eval_pair_probe("Q2_bilinear", Htr, Str, Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva, Sva, Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte, Ste, Act_all[te_i], Msk_all[te_i], sup, seeds, opt_cfg, device, rank=8)
                        aub = float(E1_19.eval_quasileak_probs(rb["probs"], rb["thrs"], te_mo, te_mr, do_boot=False)["auroc"])
                        refb = hmap.get((bkey, dname, "regular", prim_l, w_lbl, pname, sup))
                        diffb = abs(aub - refb) if refb is not None else None
                        checks.append({
                            "check_id": f"{bkey}_{dname}_{pname}_{sup}", "deterministic": False,
                            "w21_auroc": round(aub, 6), "w20_ref_auroc": round(refb, 6) if refb is not None else None,
                            "abs_diff": round(diffb, 6) if diffb is not None else None,
                            "within_tol": bool(diffb is not None and diffb <= 0.008), "n": 2 * len(te_mo),
                        })

                # Unseen strict doc-unit exclusion transfer (F3_A)
                f_aucs = []
                for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
                    hset = set(held)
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
                    ph = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_n0[tri])
                    ps = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(
                        C20.dedup_rows_fast(S_all[tri][Msk_all[tri]], rt["scope_text_ids"][tri][Msk_all[tri]]), dedup=False
                    )
                    res_f = E1_20.fit_eval_pair_probe(
                        "Q2_bilinear", ph.transform(H_n0[tri]), E34_19.project_3d(ps, S_all[tri], Msk_all[tri]), Act_all[tri], Msk_all[tri], Gapp_all[tri], ytr_f,
                        ph.transform(H_n0[vai]), E34_19.project_3d(ps, S_all[vai], Msk_all[vai]), Act_all[vai], Msk_all[vai], Gapp_all[vai], yva_f,
                        ph.transform(H_n0[tei]), E34_19.project_3d(ps, S_all[tei], Msk_all[tei]), Act_all[tei], Msk_all[tei],
                        "A", seeds, opt_cfg, device, rank=8,
                    )
                    f_aucs.append(float(E1_19.eval_quasileak_probs(res_f["probs"], res_f["thrs"], te_mo_f, te_mr_f, do_boot=False)["auroc"]))
                au_tr = float(np.mean(f_aucs))
                ref_tr = hmap.get((bkey, dname, "unseen_strict_doc_unit_excl", prim_l, "256", "Q2_bilinear", "A"))
                if ref_tr is None:
                    ref_tr = tmap.get((bkey, dname, "unseen_strict_doc_unit_excl", "G0_F3_A"))
                diff_tr = abs(au_tr - ref_tr) if ref_tr is not None else None
                checks.append({
                    "check_id": f"{bkey}_{dname}_unseen_strict_doc_F3_A", "deterministic": False,
                    "w21_auroc": round(au_tr, 6), "w20_ref_auroc": round(ref_tr, 6) if ref_tr is not None else None,
                    "abs_diff": round(diff_tr, 6) if diff_tr is not None else None,
                    "within_tol": bool(diff_tr is not None and diff_tr <= 0.01), "n": 2 * len(te_mo),
                })

            else:
                # Privasis 5-fold OOF reproduction
                idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
                idx_2 = np.concatenate([idx_b, idx_s])
                y_u = np.array([m["label"] for m in mb], dtype=int)
                y_2 = np.concatenate([y_u, y_u])
                folds_u = np.array([m["fold"] for m in mb], dtype=int)
                folds_2 = np.concatenate([folds_u, folds_u])
                n_u = len(mb)

                for lname, X_raw in [("N0", H_n0), ("N1", H_n1)]:
                    oof_p = np.zeros(2 * n_u, dtype=np.float64)
                    thrs_f = []
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m, va_m = folds_u == f, folds_u == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = np.concatenate([idx_b[tr_m], idx_s[tr_m]]), np.concatenate([idx_b[va_m], idx_s[va_m]]), np.concatenate([idx_b[te_m], idx_s[te_m]])
                        ytr_f, yva_f = np.concatenate([y_u[tr_m], y_u[tr_m]]), np.concatenate([y_u[va_m], y_u[va_m]])
                        _, pf, tf, _ = C19.fit_predict_logreg_gpu(X_raw[tri], ytr_f, X_raw[vai], yva_f, X_raw[tei], c_grid, device=device)
                        ntf = int(te_m.sum())
                        oof_p[:n_u][te_m] = pf[:ntf]; oof_p[n_u:][te_m] = pf[ntf:]
                        thrs_f.append(tf)
                    au = float(E1_19.eval_privasis_probs([oof_p], [float(np.median(thrs_f))], mb, do_boot=False)["auroc"])
                    ref = hmap.get((bkey, dname, "regular", prim_l, "full", f"Q1_logreg_{lname}", "W"))
                    diff = abs(au - ref) if ref is not None else None
                    checks.append({
                        "check_id": f"{bkey}_{dname}_Q1_logreg_{lname}", "deterministic": True,
                        "w21_auroc": round(au, 6), "w20_ref_auroc": round(ref, 6) if ref is not None else None,
                        "abs_diff": round(diff, 6) if diff is not None else None,
                        "within_tol": bool(diff is not None and diff <= tol), "n": n_u,
                    })

                # Full Q0_cos + Q4_bilinear_full (W/A) + 256-D Q2_bilinear (W/A)
                for k_req, w_lbl in [(None, "full"), (256, "256")]:
                    pm = "full" if k_req is None else "pca"
                    fold_data = []
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m, va_m = folds_2 == f, folds_2 == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = idx_2[tr_m], idx_2[va_m], idx_2[te_m]
                        ph = C19.FlexibleProjector(pm, k_req, seed=20 + f).fit(H_n0[tri])
                        ps = C19.FlexibleProjector(pm, k_req, seed=20 + f).fit(
                            C20.dedup_rows_fast(S_all[tri][Msk_all[tri]], rt["scope_text_ids"][tri][Msk_all[tri]]), dedup=False
                        )
                        fold_data.append((
                            tr_m, va_m, te_m, tri, vai, tei,
                            ph.transform(H_n0[tri]), ph.transform(H_n0[vai]), ph.transform(H_n0[tei]),
                            E34_19.project_3d(ps, S_all[tri], Msk_all[tri]), E34_19.project_3d(ps, S_all[vai], Msk_all[vai]), E34_19.project_3d(ps, S_all[tei], Msk_all[tei]),
                        ))

                    run_list = [("Q0_cos", "Q0_cos", "W", True)] if w_lbl == "full" else []
                    pname = "Q4_bilinear_full" if w_lbl == "full" else "Q2_bilinear"
                    run_list.extend([(pname, "Q2_bilinear", "W", False), (pname, "Q2_bilinear", "A", False)])

                    for lbl_p, pk, sup, is_det in run_list:
                        ns = 1 if pk == "Q0_cos" else len(seeds)
                        oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in range(ns)]
                        oof_t = [[] for _ in range(ns)]
                        for tr_m, va_m, te_m, tri, vai, tei, Htr, Hva, Hte, Str, Sva, Ste in fold_data:
                            res = E1_20.fit_eval_pair_probe(pk, Htr, Str, Act_all[tri], Msk_all[tri], Gapp_all[tri], y_2[tr_m], Hva, Sva, Act_all[vai], Msk_all[vai], Gapp_all[vai], y_2[va_m], Hte, Ste, Act_all[tei], Msk_all[tei], sup, seeds, opt_cfg, device, rank=8)
                            for si in range(ns):
                                oof_p[si][te_m] = res["probs"][si]
                                oof_t[si].append(res["thrs"][si])
                        au = float(E1_19.eval_privasis_probs(oof_p, [float(np.median(tl)) for tl in oof_t], mb, do_boot=False)["auroc"])
                        ref = hmap.get((bkey, dname, "regular", prim_l, w_lbl, lbl_p, sup))
                        diff = abs(au - ref) if ref is not None else None
                        checks.append({
                            "check_id": f"{bkey}_{dname}_{lbl_p}_{sup}", "deterministic": is_det,
                            "w21_auroc": round(au, 6), "w20_ref_auroc": round(ref, 6) if ref is not None else None,
                            "abs_diff": round(diff, 6) if diff is not None else None,
                            "within_tol": bool(diff is not None and diff <= (tol if is_det else 0.01)), "n": n_u,
                        })

    det_ok = all(c["within_tol"] for c in checks if c["deterministic"])
    all_ok = all(c["within_tol"] for c in checks)
    return {
        "auroc_abs_tol_deterministic": tol,
        "all_deterministic_passed": det_ok,
        "all_checks_passed": all_ok,
        "checks": checks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    out_dir = WS / proto["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[W21 E0] Running asset, split, and deep scope audit...", flush=True)
    assets, splits, scope_rows = run_asset_split_scope_audit(proto, WS)
    C21.write_json(out_dir / "asset_inventory.json", assets)
    C21.write_json(out_dir / "split_manifest.json", splits)
    C21.write_json(out_dir / "layout_spec.json", build_layout_spec())
    C21.write_jsonl(out_dir / "scope_audit.jsonl", scope_rows)

    print("[W21 E0] Running smoke tests...", flush=True)
    smoke = run_smoke_tests(proto, WS)
    C21.write_json(out_dir / "smoke_tests.json", smoke)
    print(f"  smoke all_passed={smoke['all_passed']}", flush=True)

    print("[W21 E0] Running W20 reproduction audit...", flush=True)
    repro = run_w20_reproduction(proto, WS, args.device)
    C21.write_json(out_dir / "reproduction_audit.json", repro)
    print(
        f"[W21 E0] COMPLETE in {time.time() - t0:.1f}s | det_ok={repro['all_deterministic_passed']} | all_ok={repro['all_checks_passed']} | checks={len(repro['checks'])}",
        flush=True,
    )
    for c in repro["checks"]:
        print(f"  {c['check_id']:42s} w21={c['w21_auroc']:.6f} ref={c['w20_ref_auroc']} diff={c['abs_diff']} ok={c['within_tol']}", flush=True)


if __name__ == "__main__":
    main()
