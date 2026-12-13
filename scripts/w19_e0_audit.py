"""Week 19 Step E0 — Asset Audit, W18 Reproduction Check, Split/Exposure Audit, Rule Parser Audit & Smoke Tests.

Produces (under reports/week19_data/):
  asset_inventory.json
  split_manifest.json
  alignment_coverage.json
  rule_parse_audit.json
  smoke_tests.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_fit_candidates as F18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402


def audit_quasileak_splits_and_exposure(ql_pt: dict, w18_split: dict, canonical_docs: list[dict]) -> dict:
    meta = ql_pt["meta"]
    tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
    va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
    te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")

    # Strict explicit PROTECT/PERMIT panel (excluding neutral in either arm)
    def count_strict_hk(mo, mr):
        c = collections.Counter()
        for a, b in zip(mo, mr):
            if a["policy_role"] == "neutral" or b["policy_role"] == "neutral":
                c["excluded_neutral_pair"] += 1
                continue
            c["eligible_pairs"] += 1
            c[f"{a['policy_role']}->{b['policy_role']}"] += 1
        return dict(c)

    strict_hk_counts = {
        "train": count_strict_hk(tr_mo, tr_mr),
        "val": count_strict_hk(va_mo, va_mr),
        "test": count_strict_hk(te_mo, te_mr),
    }

    # Audit unseen-family exposure in train/val docs
    ql_docs = {d["doc_id"]: d for d in canonical_docs if d["dataset"] == "quasileak"}
    tr_doc_ids = sorted({m["doc_id"] for m in tr_mo})
    va_doc_ids = sorted({m["doc_id"] for m in va_mo})
    doc_attrs = collections.defaultdict(set)
    for m in tr_mo + va_mo:
        doc_attrs[m["doc_id"]].add(m["attr"])

    afolds = w18_split["quasileak"]["unseen_attribute_folds"]
    fold_audits = []
    for fi, f_attrs in enumerate(afolds):
        fset = set(f_attrs)
        tr_docs_with_unit_in_f = sum(1 for d in tr_doc_ids if doc_attrs[d] & fset)
        va_docs_with_unit_in_f = sum(1 for d in va_doc_ids if doc_attrs[d] & fset)
        tr_docs_with_pol_mention = 0
        for d in tr_doc_ids:
            p_txt = (ql_docs[d]["arms"]["orig"]["policy"] + " " + ql_docs[d]["arms"]["reas"]["policy"]).lower()
            if any(a.lower() in p_txt for a in fset):
                tr_docs_with_pol_mention += 1
        # Test support
        te_in_f = [m for m in te_mo if m["attr"] in fset]
        te_chg = sum(1 for a, b in zip(te_mo, te_mr) if a["attr"] in fset and a["label"] != b["label"])
        fold_audits.append({
            "fold": fi,
            "heldout_attrs": f_attrs,
            "n_train_docs_total": len(tr_doc_ids),
            "n_train_docs_containing_heldout_unit": tr_docs_with_unit_in_f,
            "n_train_docs_remaining_after_doc_unit_exclusion": len(tr_doc_ids) - tr_docs_with_unit_in_f,
            "n_val_docs_remaining_after_doc_unit_exclusion": len(va_doc_ids) - va_docs_with_unit_in_f,
            "n_train_docs_mentioning_heldout_in_policy_text": tr_docs_with_pol_mention,
            "n_train_docs_remaining_after_strict_policy_exclusion": len(tr_doc_ids) - tr_docs_with_pol_mention,
            "strict_doc_unit_exclusion_supported": (len(tr_doc_ids) - tr_docs_with_unit_in_f >= 50 and len(va_doc_ids) - va_docs_with_unit_in_f >= 15),
            "strict_policy_text_exclusion_supported": (len(tr_doc_ids) - tr_docs_with_pol_mention >= 50),
            "n_test_groups_per_arm": len(te_in_f),
            "n_test_changed_pairs": te_chg,
        })

    return {
        "strict_hk_excluding_neutral": strict_hk_counts,
        "unseen_family_exposure_audit": fold_audits,
        "strict_doc_unit_exclusion_overall_status": "SUPPORTED" if all(x["strict_doc_unit_exclusion_supported"] for x in fold_audits) else "UNSUPPORTED_SPLIT",
        "strict_policy_text_exclusion_overall_status": "SUPPORTED" if all(x["strict_policy_text_exclusion_supported"] for x in fold_audits) else "UNSUPPORTED_SPLIT",
    }


def audit_privasis_splits_and_exposure(pz_pt_b1: dict, pz_pt_b2: dict, w18_split: dict, canonical_docs: list[dict]) -> dict:
    _, _, mb1, _ = N18.build_paired_index_map(pz_pt_b1["meta"], "attribute_occurrence", "base", "smoothed")
    _, _, mb2, _ = N18.build_paired_index_map(pz_pt_b2["meta"], "attribute_occurrence", "base", "smoothed")
    uids1 = {m["unit_id"] for m in mb1}
    uids2 = {m["unit_id"] for m in mb2}
    common = uids1 & uids2

    qual_fams = w18_split["privasis"]["qualifying_families"]
    doc_fams = collections.defaultdict(set)
    for m in mb1:
        doc_fams[m["doc_id"]].add(m["attr_family"])
    all_docs = sorted(doc_fams.keys())
    fam_audit = []
    for fam in qual_fams:
        docs_with_fam = sum(1 for d in all_docs if fam in doc_fams[d])
        u_in_fam = [m for m in mb1 if m["attr_family"] == fam]
        fam_audit.append({
            "family": fam,
            "n_units_per_arm": len(u_in_fam),
            "n_pos": sum(1 for m in u_in_fam if m["label"] == 1),
            "n_neg": sum(1 for m in u_in_fam if m["label"] == 0),
            "n_docs_containing_family": docs_with_fam,
            "n_docs_remaining_after_strict_doc_exclusion": len(all_docs) - docs_with_fam,
            "strict_doc_exclusion_supported": (len(all_docs) - docs_with_fam >= 60),
        })

    return {
        "b1_valid_pairs": len(uids1),
        "b2_valid_pairs": len(uids2),
        "common_b1_b2_valid_pairs": len(common),
        "b1_only_uids": sorted(uids1 - uids2),
        "b2_only_uids": sorted(uids2 - uids1),
        "unseen_family_exposure_audit": fam_audit,
        "strict_doc_exclusion_overall_status": "SUPPORTED" if all(x["strict_doc_exclusion_supported"] for x in fam_audit) else "UNSUPPORTED_SPLIT",
    }


def audit_rule_parsers(canonical_docs: list[dict], ws: Path) -> dict:
    # 1. QuasiLeak parser audit across all docs/arms
    ql_stat = collections.Counter()
    ql_exact_pol_match = 0
    ql_tot_pol = 0
    ql_rule_counts = []
    for d in canonical_docs:
        if d["dataset"] != "quasileak":
            continue
        for arm_name, aobj in d["arms"].items():
            ql_tot_pol += 1
            parsed = C19.parse_quasileak_policy_rules(aobj["policy"])
            ql_stat[parsed["parse_status"]] += 1
            ql_rule_counts.append(parsed["n_rules"])
            # Audit parsed (scope, action) against official policy_dict
            pdict = aobj.get("policy_dict") or {}
            exp_h = set(x.lower() for x in (pdict.get("hide") or []))
            exp_k = set(x.lower() for x in (pdict.get("keep") or []))
            exp_n = set(x.lower() for x in (pdict.get("neutral") or []))
            got_h = {r["scope_text"].lower() for r in parsed["rules"] if r["action"] == +1}
            got_k = {r["scope_text"].lower() for r in parsed["rules"] if r["action"] == -1}
            got_n = {r["scope_text"].lower() for r in parsed["rules"] if r["action"] == 0}
            if got_h == exp_h and got_k == exp_k and got_n == exp_n:
                ql_exact_pol_match += 1

    # 2. Privasis parser audit (base vs smoothed separately)
    pz_raw = {r["id"]: r for r in C18.load_jsonl(ws / "data/w15/prepared/privasis_zero.jsonl")}
    pz_audit = {}
    for arm_name, is_bul in [("base", True), ("smoothed", False)]:
        st_c = collections.Counter()
        act_c = collections.Counter()
        n_unres = 0
        n_rules_list = []
        n_with_bin = 0
        for d in canonical_docs:
            if d["dataset"] != "privasis":
                continue
            pol = d["arms"][arm_name]["policy"]
            parsed = C19.parse_privasis_policy_rules(pol, is_bulleted=is_bul)
            st_c[parsed["parse_status"]] += 1
            n_unres += parsed["n_unresolved"]
            n_rules_list.append(parsed["n_rules"])
            if parsed["n_binary_rules"] > 0:
                n_with_bin += 1
            for r in parsed["rules"]:
                act_c[r["action_label"]] += 1
        pz_audit[arm_name] = {
            "n_policies": sum(st_c.values()),
            "parse_status_counts": dict(st_c),
            "n_policies_with_binary_rules": n_with_bin,
            "total_parsed_rules": int(sum(n_rules_list)),
            "mean_rules_per_policy": round(float(np.mean(n_rules_list)), 2) if n_rules_list else 0.0,
            "total_unresolved_clauses": n_unres,
            "action_label_counts": dict(act_c),
        }

    return {
        "quasileak": {
            "n_policy_arms": ql_tot_pol,
            "parse_status_counts": dict(ql_stat),
            "exact_match_with_policy_dict": ql_exact_pol_match,
            "exact_match_rate": round(ql_exact_pol_match / max(1, ql_tot_pol), 6),
            "mean_rules_per_policy": round(float(np.mean(ql_rule_counts)), 2) if ql_rule_counts else 0.0,
        },
        "privasis": pz_audit,
    }


def reproduce_w18_panel(ql_b1: dict, ql_b2: dict, ws: Path, device: str) -> dict:
    """Reproduce small W18 reference panel (native N0/N1 logreg + E2 CTRL-P & G3) and log exact numeric deltas."""
    w18_probes = list(csv.DictReader((ws / "reports/week18_data/native_probes.csv").open()))
    w18_cands = list(csv.DictReader((ws / "reports/week18_data/candidate_metrics.csv").open()))

    repro = {}
    for bk, ql, lay_1idx in [("B1", ql_b1, 23), ("B2", ql_b2, 16)]:
        meta = ql["meta"]
        ext_layers = ql["extracted_layers"]
        k_i = ext_layers.index(lay_1idx)
        tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_i = np.concatenate([tr_o, tr_r])
        va_i = np.concatenate([va_o, va_r])
        te_i = np.concatenate([te_o, te_r])
        y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
        y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
        y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)

        for lay in ("N0", "N1"):
            X = ql[lay][:, k_i, :].float().numpy()
            _, p_te, thr, _ = C19.fit_predict_logreg_gpu(X[tr_i], y_tr, X[va_i], y_va, X[te_i], [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
            p1 = C18.compute_p1_metrics(y_te, p_te, thr)
            ref = next(r for r in w18_probes if r["backbone"] == bk and r["dataset"] == "quasileak" and r["unit_type"] == "group" and r["layout"] == lay and int(r["layer"]) == lay_1idx and r["probe"] == "logreg")
            repro[f"{bk}_quasileak_{lay}_L{lay_1idx}_logreg"] = {
                "w18_auroc": float(ref["auroc"]),
                "w19_repro_auroc": round(p1["auroc"], 6),
                "abs_diff_auroc": round(abs(p1["auroc"] - float(ref["auroc"])), 6),
                "w18_macro_f1": float(ref["macro_f1"]),
                "w19_repro_macro_f1": round(p1["macro_f1"], 6),
                "abs_diff_macro_f1": round(abs(p1["macro_f1"] - float(ref["macro_f1"])), 6),
            }

        # Reproduce CTRL-P & G3 (seed 15, rank 8) at W18 selected layer
        w18_sel_lay = 23 if bk == "B1" else 8
        sk = ext_layers.index(w18_sel_lay)
        q_idx = ql["q_indices"].numpy()
        Q_lay = ql["Q"][:, sk, :].float().numpy()
        H_lay = ql["N0"][:, sk, :].float().numpy()
        prep = F18.SharedFeaturePreprocessor(pca_dim=64, seed=18).fit(H_lay[tr_i], Q_lay[q_idx[tr_i]])
        htr, qtr = prep.transform(H_lay[tr_i], Q_lay[q_idx[tr_i]])
        hva, qva = prep.transform(H_lay[va_i], Q_lay[q_idx[va_i]])
        hte, qte = prep.transform(H_lay[te_i], Q_lay[q_idx[te_i]])

        clf, thr, _, _, _, make_x = F18.fit_classical_control("CTRL-P", htr, qtr, y_tr, hva, qva, y_va, [1e-3, 1e-2, 1e-1, 1.0, 10.0])
        p_cp = clf.predict_proba(make_x(hte, qte))[:, 1]
        p1_cp = C18.compute_p1_metrics(y_te, p_cp, thr)
        ref_cp = next(r for r in w18_cands if r["backbone"] == bk and r["dataset"] == "quasileak" and r["input_panel"] == "N0_plus_Q" and r["geometry"] == "CTRL-P")
        repro[f"{bk}_quasileak_CTRL-P_L{w18_sel_lay}"] = {
            "w18_auroc": float(ref_cp["auroc"]),
            "w19_repro_auroc": round(p1_cp["auroc"], 6),
            "abs_diff_auroc": round(abs(p1_cp["auroc"] - float(ref_cp["auroc"])), 6),
        }

        mod_g3, thr_g3, _, _ = F18.train_torch_candidate("G3", prep.d_out, htr, qtr, y_tr, hva, qva, y_va, lr=1e-3, wd=1e-4, seed=15, device=device, rank=8)
        p_g3 = F18.predict_torch_candidate(mod_g3, hte, qte, device=device)
        p1_g3 = C18.compute_p1_metrics(y_te, p_g3, thr_g3)
        ref_g3 = next(r for r in w18_cands if r["backbone"] == bk and r["dataset"] == "quasileak" and r["input_panel"] == "N0_plus_Q" and r["geometry"] == "G3")
        repro[f"{bk}_quasileak_G3_r8_seed15_L{w18_sel_lay}"] = {
            "w18_3seed_mean_auroc": float(ref_g3["auroc"]),
            "w18_3seed_sd_auroc": float(ref_g3["auroc_sd"]),
            "w19_seed15_auroc": round(p1_g3["auroc"], 6),
            "abs_diff_from_3seed_mean": round(abs(p1_g3["auroc"] - float(ref_g3["auroc"])), 6),
        }
    return repro


def run_e0_smoke_tests() -> dict:
    # 1. Within-policy AUROC: constant policy-only = 0.5000, perfect = 1.0000
    arms = ["d1_a", "d1_a", "d1_a", "d2_a", "d2_a"]
    y = np.array([1, 0, 0, 1, 0])
    wp_const = C19.compute_within_policy_auroc(arms, y, np.array([0.8, 0.8, 0.8, 0.2, 0.2]))
    wp_perf = C19.compute_within_policy_auroc(arms, y, np.array([0.9, 0.2, 0.1, 0.8, 0.3]))
    wp_ok = abs(wp_const["within_policy_auroc_macro"] - 0.5) < 1e-12 and abs(wp_perf["within_policy_auroc_macro"] - 1.0) < 1e-12

    # 2. Balanced mixed-label P1
    bm = C19.compute_balanced_mixed_p1(arms, y, np.array([0.9, 0.2, 0.1, 0.8, 0.3]), 0.5)
    bm_ok = abs(bm["balanced_auroc"] - 1.0) < 1e-12 and abs(bm["balanced_acc"] - 1.0) < 1e-12

    # 3. Matched policy shuffle
    pids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    sstats = np.array([[100, 20, 4, 2, 2, 0, 0.5, 0.5]] * 8, dtype=np.float32)
    perm_ids, perm_meta = C19.make_matched_policy_permutation(pids, sstats, seed=19)
    shuf_ok = perm_meta["exact_id_collisions"] == 0 and perm_meta["exact_action_count_match_frac"] == 1.0

    # 4. Paired cluster bootstrap
    cl = ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"]
    y_b = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p_b = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    bs_res = C19.paired_cluster_bootstrap_ci(cl, lambda idx: {"acc": float(np.mean((p_b[idx] >= 0.5) == y_b[idx]))}, n_boot=200, seed=19)
    bs_ok = abs(bs_res["acc"]["point"] - 1.0) < 1e-12 and abs(bs_res["acc"]["ci_lo"] - 1.0) < 1e-12

    # 5. FactorizedRelevanceF3 & G7 opposite-sign zero check
    torch.manual_seed(19)
    f3 = C19.FactorizedRelevanceF3(16, 16, rank=4, mode="learned")
    h = torch.randn(4, 16)
    k = torch.randn(4, 3, 16)
    act = torch.tensor([[1.0, -1.0, 0.0]] * 4)
    msk = torch.tensor([[True, True, False]] * 4)
    prob, s_sgn, alpha, _ = f3.forward_with_details(h, k, act, msk)
    f3_ok = bool((prob >= 0.0).all() and (prob <= 1.0).all() and torch.max(torch.abs(alpha.sum(dim=-1) - 1.0)).item() < 1e-5)

    # G7 same-document opposite-sign impossibility check: s(h_A, q2)-s(h_A, q1) == s(h_B, q2)-s(h_B, q1)
    g7 = C18.GeometryG7Translation(16)
    q1 = torch.randn(1, 16).expand(4, -1)
    q2 = torch.randn(1, 16).expand(4, -1)
    ds = g7(h, q2) - g7(h, q1)
    g7_same_delta_err = float(torch.max(torch.abs(ds - ds[0])).item())
    g7_ok = g7_same_delta_err < 1e-5

    return {
        "within_policy_auroc": {"passed": wp_ok, "const_val": wp_const["within_policy_auroc_macro"], "perf_val": wp_perf["within_policy_auroc_macro"]},
        "balanced_mixed_p1": {"passed": bm_ok},
        "matched_policy_shuffle": {"passed": shuf_ok, "meta": perm_meta},
        "paired_cluster_bootstrap": {"passed": bs_ok},
        "factorized_f3_and_g7_check": {"passed": (f3_ok and g7_ok), "g7_cross_unit_delta_diff": g7_same_delta_err},
        "all_passed": bool(wp_ok and bm_ok and shuf_ok and bs_ok and f3_ok and g7_ok),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w19_manifest.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / manifest["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (WS / manifest["runs_dir"]).mkdir(parents=True, exist_ok=True)

    # 1. Verify hashes & cached W18 features
    ds_hashes = {}
    all_hash_ok = True
    for dname, dcfg in manifest["datasets"].items():
        p = WS / dcfg["frozen_test_file"]
        sha = C18.sha256_file(p) if p.exists() else None
        ok = bool(sha and sha.startswith(dcfg["expected_sha256_prefix"]))
        all_hash_ok = all_hash_ok and ok
        ds_hashes[dname] = {"path": str(p), "sha256": sha, "expected_prefix": dcfg["expected_sha256_prefix"], "hash_match": ok}

    w18_caches = {}
    for bk in ("B1", "B2"):
        for dname in ("quasileak", "privasis"):
            cp = WS / f"runs/w18/features/{bk}__{dname}.pt"
            w18_caches[f"{bk}__{dname}"] = {"path": str(cp), "exists": cp.exists(), "size_mb": round(cp.stat().st_size / (1024 * 1024), 2) if cp.exists() else 0.0}

    print("[W19 E0] Loading W18 feature caches and manifests...", flush=True)
    w18_split = json.loads((WS / "reports/week18_data/split_manifest.json").read_text())
    canonical_docs = C18.load_jsonl(WS / "runs/w18/canonical_docs.jsonl")
    ql_b1 = torch.load(WS / "runs/w18/features/B1__quasileak.pt", map_location="cpu", weights_only=False)
    ql_b2 = torch.load(WS / "runs/w18/features/B2__quasileak.pt", map_location="cpu", weights_only=False)
    pz_b1 = torch.load(WS / "runs/w18/features/B1__privasis.pt", map_location="cpu", weights_only=False)
    pz_b2 = torch.load(WS / "runs/w18/features/B2__privasis.pt", map_location="cpu", weights_only=False)

    print("[W19 E0] Auditing splits, exposure, and rule parsers...", flush=True)
    ql_audit = audit_quasileak_splits_and_exposure(ql_b1, w18_split, canonical_docs)
    pz_audit = audit_privasis_splits_and_exposure(pz_b1, pz_b2, w18_split, canonical_docs)
    parser_audit = audit_rule_parsers(canonical_docs, WS)

    print("[W19 E0] Reproducing W18 reference panel...", flush=True)
    repro = reproduce_w18_panel(ql_b1, ql_b2, WS, args.device)

    print("[W19 E0] Running hand-computable smoke tests...", flush=True)
    smoke = run_e0_smoke_tests()

    # Save E0 artifacts
    import matplotlib, scipy, sklearn, transformers
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []

    asset_inv = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "gpus": gpu_names,
        },
        "all_frozen_hashes_match": all_hash_ok,
        "datasets": ds_hashes,
        "w18_feature_caches": w18_caches,
        "w18_reproduction_check": repro,
        "smoke_tests_all_passed": smoke["all_passed"],
    }
    (out_dir / "asset_inventory.json").write_text(json.dumps(asset_inv, indent=2), encoding="utf-8")
    (out_dir / "split_manifest.json").write_text(json.dumps({"w18_base_splits": w18_split, "quasileak_w19_audit": ql_audit, "privasis_w19_audit": pz_audit}, indent=2), encoding="utf-8")
    (out_dir / "alignment_coverage.json").write_text(json.dumps({"quasileak": ql_audit["strict_hk_excluding_neutral"], "privasis": {"b1_valid": pz_audit["b1_valid_pairs"], "b2_valid": pz_audit["b2_valid_pairs"], "common_valid": pz_audit["common_b1_b2_valid_pairs"], "b1_only": pz_audit["b1_only_uids"], "b2_only": pz_audit["b2_only_uids"]}}, indent=2), encoding="utf-8")
    (out_dir / "rule_parse_audit.json").write_text(json.dumps(parser_audit, indent=2), encoding="utf-8")
    (out_dir / "smoke_tests.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")

    print(f"[W19 E0] DONE in {time.time() - t0:.1f}s | hashes={all_hash_ok} | smoke={smoke['all_passed']}", flush=True)
    print("W18 REPRO:", json.dumps(repro, indent=2), flush=True)
    print("PARSER AUDIT:", json.dumps(parser_audit, indent=2), flush=True)
    print("EXPOSURE STATUS:", {
        "ql_strict_doc_unit_excl": ql_audit["strict_doc_unit_exclusion_overall_status"],
        "ql_strict_policy_excl": ql_audit["strict_policy_text_exclusion_overall_status"],
        "pz_strict_doc_excl": pz_audit["strict_doc_exclusion_overall_status"],
    }, flush=True)
    if not (all_hash_ok and smoke["all_passed"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
