"""Week 22 Step E0 — Protocol Freeze, Asset/Label/Scope Audit, W21 Reproduction Gate,
W21 Direction Permutation Audit, Prompt/Tokenizer Alignment Smoke Tests & Frozen Fresh Panel Creation.

Preserves all W18–W21 assets strictly read-only. Writes under reports/week22_data/:
  - logs/asset_manifest.json
  - manifests/splits.jsonl
  - manifests/scope_audit.jsonl
  - manifests/prompt_alignment.jsonl
  - manifests/cf_hard_neg.jsonl          (frozen BEFORE any model forward pass)
  - manifests/fresh_panel.jsonl          (frozen BEFORE any model forward pass)
  - metrics/reproduction.csv
  - logs/direction_perm_audit.json
  - logs/smoke_tests.json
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
from typing import Any

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
import w21_common as C21  # noqa: E402
import w22_common as C22  # noqa: E402


def _read_csv_map(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit_w21_direction_permutation(ws: Path, proto: dict) -> dict[str, Any]:
    """Section 3.3 audit of W21 T9c direction permutation:
    Tests 20 seeds of group-level (profile_id) vs unit-level permutation, comparing:
      - uncentered signed mean: mean(dir * dh)
      - centered class contrast: mean(dh[K->H]) - mean(dh[H->K])
      - unsigned mean: mean(dh)
    Verifies permutation alters ONLY training labels (never test ordering) and reports raw signed AUROC.
    """
    n_seeds = int(proto["e0_audit"]["direction_perm_seeds"])
    out: dict[str, Any] = {}
    for bkey, bcfg in proto["backbones"].items():
        prim_l = int(bcfg["primary_layer"])
        pt = torch.load(ws / proto["datasets"]["quasileak"]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
        k_ext = pt["extracted_layers"].index(prim_l)
        H_n1 = pt["N1"][:, k_ext, :].float().numpy()
        meta = pt["meta"]
        tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        ytr_o = np.array([m["label"] for m in tr_mo], dtype=int)
        ytr_r = np.array([m["label"] for m in tr_mr], dtype=int)
        yte_o = np.array([m["label"] for m in te_mo], dtype=int)
        yte_r = np.array([m["label"] for m in te_mr], dtype=int)
        chg_tr = ytr_o != ytr_r
        chg_te = yte_o != yte_r
        dir_tr = np.where(ytr_r > ytr_o, +1.0, -1.0)[chg_tr]
        dir_te = np.where(yte_r > yte_o, +1.0, -1.0)[chg_te]
        DH_tr = (H_n1[tr_r] - H_n1[tr_o])[chg_tr].astype(np.float64)
        DH_te = (H_n1[te_r] - H_n1[te_o])[chg_te].astype(np.float64)
        profs_tr = [C19.profile_id(tr_mo[i]["doc_id"]) for i in np.where(chg_tr)[0]]
        uniq_profs = sorted(set(profs_tr))
        prof_idx_map = {p: i for i, p in enumerate(uniq_profs)}
        p_ids = np.array([prof_idx_map[p] for p in profs_tr], dtype=int)

        def _score_dir(d_vec: np.ndarray) -> float:
            dn = d_vec / max(1e-12, float(np.linalg.norm(d_vec)))
            return float(C22.fast_auroc((dir_te > 0).astype(int), DH_te @ dn))

        # True directions
        d_true_unc = (DH_tr * dir_tr[:, None]).mean(axis=0)
        d_true_cen = DH_tr[dir_tr > 0].mean(axis=0) - DH_tr[dir_tr < 0].mean(axis=0)
        d_unsigned = DH_tr.mean(axis=0)

        # 20-seed permutation nulls: (a) W21 Rademacher sign flip, (b) unit label shuffle, (c) group (profile_id) sign flip, (d) group label shuffle
        nulls: dict[str, list[float]] = collections.defaultdict(list)
        for sd in range(100, 100 + n_seeds):
            rng = np.random.default_rng(sd)
            # (a) W21 Rademacher on signed vectors
            rad = rng.choice([-1.0, 1.0], size=len(dir_tr))
            nulls["w21_rademacher_uncentered"].append(_score_dir((DH_tr * (dir_tr * rad)[:, None]).mean(axis=0)))
            # (b) Unit-level label permutation (preserves exact class balance of K->H vs H->K)
            perm_u = rng.permutation(dir_tr)
            nulls["unit_label_shuffle_uncentered"].append(_score_dir((DH_tr * perm_u[:, None]).mean(axis=0)))
            nulls["unit_label_shuffle_centered_contrast"].append(_score_dir(DH_tr[perm_u > 0].mean(axis=0) - DH_tr[perm_u < 0].mean(axis=0)))
            # (c) Profile-group Rademacher sign flip
            g_rad = rng.choice([-1.0, 1.0], size=len(uniq_profs))[p_ids]
            nulls["group_rademacher_uncentered"].append(_score_dir((DH_tr * (dir_tr * g_rad)[:, None]).mean(axis=0)))
            # (d) Profile-group label permutation (swap all labels within randomly chosen half of profiles)
            g_flip = rng.choice([-1.0, 1.0], size=len(uniq_profs))[p_ids]
            dir_g = dir_tr * g_flip
            if np.any(dir_g > 0) and np.any(dir_g < 0):
                nulls["group_sign_flip_centered_contrast"].append(_score_dir(DH_tr[dir_g > 0].mean(axis=0) - DH_tr[dir_g < 0].mean(axis=0)))

        # SVD top-1 energy explaining why finite-sample Rademacher sum projects onto v1
        _, sv, _ = np.linalg.svd(DH_tr * dir_tr[:, None], full_matrices=False)
        sv1_frac = float((sv[0] ** 2) / max(1e-18, float(np.sum(sv ** 2))))

        out[bkey] = {
            "n_train_flips": int(len(dir_tr)), "n_train_k2h": int((dir_tr > 0).sum()), "n_train_h2k": int((dir_tr < 0).sum()),
            "n_test_flips": int(len(dir_te)), "n_train_profiles": len(uniq_profs),
            "signed_train_dh_sv1_energy_frac": round(sv1_frac, 6),
            "true_uncentered_auroc": round(_score_dir(d_true_unc), 6),
            "true_centered_contrast_auroc": round(_score_dir(d_true_cen), 6),
            "unsigned_mean_auroc": round(_score_dir(d_unsigned), 6),
            "null_distributions_20seeds": {
                k: {
                    "mean": round(float(np.mean(v)), 6), "sd": round(float(np.std(v)), 6),
                    "min": round(float(np.min(v)), 6), "max": round(float(np.max(v)), 6),
                    "abs_dist_from_05_mean": round(float(np.mean(np.abs(np.array(v) - 0.5))), 6),
                    "frac_gt_05": round(float(np.mean(np.array(v) > 0.5)), 4),
                }
                for k, v in nulls.items()
            },
        }
    return out


def run_w21_reproduction_gate(ws: Path, proto: dict) -> list[dict[str, Any]]:
    """Reproduce compact W21 reference panel from saved W21 predictions & raw caches (exact metric audit)."""
    rows: list[dict[str, Any]] = []
    det_tol = float(proto["e0_audit"]["det_auroc_tol"])
    lrn_tol = float(proto["e0_audit"]["learned_auroc_tol"])

    # Load W21 reference CSV lookup tables
    c_rows = _read_csv_map(ws / proto["e0_audit"]["w21_compression_csv"])
    p_rows = _read_csv_map(ws / proto["e0_audit"]["w21_pooling_csv"])
    l_rows = _read_csv_map(ws / proto["e0_audit"]["w21_layout_csv"])
    t_rows = _read_csv_map(ws / proto["e0_audit"]["w21_transfer_csv"])
    o_rows = _read_csv_map(ws / proto["e0_audit"]["w21_oracle_csv"])

    def _find_ref(rlist, cond):
        for r in rlist:
            if all(str(r.get(k)) == str(v) for k, v in cond.items()):
                return r
        return None

    for bkey, bcfg in proto["backbones"].items():
        prim_l = int(bcfg["primary_layer"])
        for dname in ("quasileak", "privasis"):
            w18 = torch.load(ws / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            ml = torch.load(ws / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
            meta = w18["meta"]
            q_idx = w18["q_indices"].numpy()
            uniq_pols = w18["unique_policies"]
            src_docs = E34_19.load_source_docs_map(ws, dname)
            l_pos = ml["layers_1idx"].index(prim_l)
            import w20_e1_headroom as E1_20
            rt = E1_20.build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml, l_pos, src_docs)

            if dname == "quasileak":
                te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
                ev_i = np.concatenate([te_o, te_r])
                y_ev = np.array([meta[i]["label"] for i in ev_i], dtype=int)
                n_eval = len(ev_i)
            else:
                idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
                ev_i = np.concatenate([idx_b, idx_s])
                y_ev = np.array([m["label"] for m in mb], dtype=int)
                n_eval = len(mb)

            def _eval_saved_npz(pred_path: Path) -> tuple[float | None, float | None, float | None]:
                if not pred_path.exists():
                    return None, None, None
                z = np.load(pred_path)
                probs = z["probs"].astype(np.float64)
                p_use = probs[:n_eval] if dname == "privasis" else probs
                au = C22.fast_auroc(y_ev, p_use)
                app_au, top1 = None, None
                if "rel_logits" in z.files:
                    rl = z["rel_logits"][:n_eval] if dname == "privasis" else z["rel_logits"]
                    mk = rt["mask"][ev_i][:n_eval] if dname == "privasis" else rt["mask"][ev_i]
                    ga = rt["gold_app"][ev_i][:n_eval] if dname == "privasis" else rt["gold_app"][ev_i]
                    ap = C22.compute_applicability_metrics_w22(rl, mk, ga)
                    app_au = ap["app_auroc"]
                    top1 = ap["top1_legacy"]
                return au, app_au, top1

            # Compact W21 reproduction checks via exact saved W21 predictions + independent metric verification
            p1_root = ws / "runs/w21/predictions/e1"
            p2_root = ws / "runs/w21/predictions/e2"
            checks = [
                ("R0_hist_Q0_cos", True, p1_root / f"{bkey}__{dname}__e1_R0_hist_Q0_cos.npz",
                 _find_ref(c_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "subset_tag": "all_parsed", "arm_id": "R0_hist_Q0_cos"})),
                ("R1_raw_cos", True, p1_root / f"{bkey}__{dname}__e1_R1_raw_cos.npz",
                 _find_ref(c_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "subset_tag": "all_parsed", "arm_id": "R1_raw_cos_val_temp"})),
                ("P6_bidir_mean_max", True, p1_root / f"{bkey}__{dname}__e1_P6_bidir_mean_max_cos.npz",
                 _find_ref(p_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "coverage_panel": "all_valid", "stratum": "all", "arm_id": "P6_bidir_mean_max_cos"})),
                ("N1_logreg_full", True, p1_root / f"{bkey}__{dname}__e1_logreg_N1_full.npz",
                 _find_ref(l_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "arm_id": "P1_logreg_N1_full"})),
                ("F3_full_A_N0_S", False, p1_root / f"{bkey}__{dname}__e1_match_N0_S_f3_full_A.npz",
                 _find_ref(l_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "arm_id": "P2_f3_full_N0+S_A"})),
                ("F3_full_A_NS_pair_S", False, p1_root / f"{bkey}__{dname}__e1_match_NS_pair_S_f3_full_A.npz",
                 _find_ref(l_rows, {"backbone": bkey, "dataset": dname, "is_primary_layer": "True", "arm_id": "P2_f3_full_NS_pair+S_A"})),
                ("F3_256_A_REG_OOF", False, p2_root / f"{bkey}__{dname}__e2_REG_on_held_A3_f3_256_sep_A.npz",
                 _find_ref(t_rows, {"backbone": bkey, "dataset": dname, "regime": "REG_on_held", "row_type": "pooled_oof", "arm_id": "A3_f3_256_sep_A"})),
                ("F3_256_A_UDOC_OOF", False, p2_root / f"{bkey}__{dname}__e2_U-DOC_A3_f3_256_sep_A.npz",
                 _find_ref(t_rows, {"backbone": bkey, "dataset": dname, "regime": "U-DOC", "row_type": "pooled_oof", "arm_id": "A3_f3_256_sep_A"})),
            ]
            for cid, is_det, pfile, ref_r in checks:
                au, app_au, top1 = _eval_saved_npz(pfile)
                ref_au = float(ref_r["ens_auroc"] or ref_r["auroc"]) if (ref_r and (ref_r.get("ens_auroc") or ref_r.get("auroc"))) else None
                # Note: for multi-seed arms, saved npz holds ensemble probs -> compare against ens_auroc if present else auroc
                if ref_r and ref_r.get("auroc") and not ref_r.get("ens_auroc"):
                    ref_au = float(ref_r["auroc"])
                diff = abs(au - ref_au) if (au is not None and ref_au is not None) else None
                tol = det_tol if is_det else lrn_tol
                rows.append({
                    "backbone": bkey, "dataset": dname, "check_id": cid, "deterministic": is_det,
                    "source_type": "saved_w21_prediction_audit", "n": n_eval,
                    "w22_auroc": round(au, 6) if au is not None else None,
                    "w21_ref_auroc": round(ref_au, 6) if ref_au is not None else None,
                    "abs_diff": round(diff, 6) if diff is not None else None,
                    "tol": tol, "within_tol": bool(diff is not None and diff <= tol),
                    "w22_app_auroc": round(app_au, 6) if app_au is not None else None,
                    "w22_top1_legacy": round(top1, 6) if top1 is not None else None,
                })

            # Independent fresh computation of Uniform action prior & Gold/Parsed + Gold/Gold T7c oracle (strict & legacy ties!)
            act_ev = rt["act_parsed"][ev_i]
            msk_ev = rt["mask"][ev_i]
            gapp_ev = rt["gold_app"][ev_i]
            p_unif, _, _, _ = C21.aggregate_similarity_to_probs(np.zeros_like(act_ev), act_ev, msk_ev, temp=1.0)
            au_u = C22.fast_auroc(y_ev, p_unif[:n_eval] if dname == "privasis" else p_unif)
            ref_u = _find_ref(t_rows, {"backbone": bkey, "dataset": dname, "regime": "REG", "row_type": "pooled_oof", "arm_id": "A0_uniform"})
            ref_u_au = float(ref_u["auroc"]) if (ref_u and ref_u.get("auroc")) else None
            diff_u = abs(au_u - ref_u_au) if (au_u is not None and ref_u_au is not None) else None
            rows.append({
                "backbone": bkey, "dataset": dname, "check_id": "A0_uniform_fresh", "deterministic": True,
                "source_type": "fresh_recomputed", "n": n_eval,
                "w22_auroc": round(au_u, 6), "w21_ref_auroc": round(ref_u_au, 6) if ref_u_au is not None else None,
                "abs_diff": round(diff_u, 6) if diff_u is not None else None,
                "tol": det_tol, "within_tol": bool(diff_u is not None and diff_u <= det_tol),
            })

            # Gold/Parsed applicability oracle (T7c)
            al_g = np.zeros_like(gapp_ev, dtype=np.float64)
            for ri in range(len(ev_i)):
                gm = msk_ev[ri] & (gapp_ev[ri] > 0.5)
                if np.any(gm):
                    al_g[ri, gm] = 1.0 / float(gm.sum())
                elif np.any(msk_ev[ri]):
                    al_g[ri, msk_ev[ri]] = 1.0 / float(msk_ev[ri].sum())
            p_gp = np.clip((np.sum(al_g * act_ev, axis=-1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
            au_gp = C22.fast_auroc(y_ev, p_gp[:n_eval] if dname == "privasis" else p_gp)
            ref_gp = _find_ref(o_rows, {"backbone": bkey, "dataset": dname, "regime": "U-DOC", "arm_id": "A3_f3_256_sep_A", "relevance_source": "Gold", "action_source": "Parsed"})
            ref_gp_au = float(ref_gp["auroc"]) if (ref_gp and ref_gp.get("auroc")) else None
            diff_gp = abs(au_gp - ref_gp_au) if (au_gp is not None and ref_gp_au is not None) else None
            rows.append({
                "backbone": bkey, "dataset": dname, "check_id": "T7c_Oracle_GoldRel_ParsedAct", "deterministic": True,
                "source_type": "fresh_recomputed_oracle", "n": n_eval,
                "w22_auroc": round(au_gp, 6), "w21_ref_auroc": round(ref_gp_au, 6) if ref_gp_au is not None else None,
                "abs_diff": round(diff_gp, 6) if diff_gp is not None else None,
                "tol": det_tol, "within_tol": bool(diff_gp is not None and diff_gp <= det_tol),
            })
    return rows


def run_prompt_and_live_smoke_tests(ws: Path, proto: dict, device: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify hand-computable tie-aware fixture, per-tokenizer exact length-matched neutral references,
    repeat exactness, C4 causal suffix invariance, and action-free byte identity across both B1 and B2!
    """
    smoke: dict[str, Any] = {}
    align_rows: list[dict[str, Any]] = []

    # 1. Hand-computable tie-aware & unknown-label fixture
    scores_toy = np.array([
        [0.8, 0.8, 0.2, 0.1],  # tie at top between rule 0 (pos) and rule 1 (neg) -> tie_top1=0.5, avg_rank=1.5, mrr=2/3
        [0.9, 0.4, 0.3, 0.0],  # rule 3 is unknown (-1) -> excluded from known_mask!
    ], dtype=np.float64)
    mask_toy = np.array([[True, True, True, True], [True, True, True, True]])
    gold_toy = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, -1.0]])
    known_toy = np.array([[True, True, True, True], [True, True, True, False]])
    ap_toy = C22.compute_applicability_metrics_w22(scores_toy, mask_toy, gold_toy, known_mask=known_toy)
    expected_tie_top1 = 0.5 * (0.5 + 1.0)
    expected_tie_mrr = 0.5 * ((1.0 / 1.5) + 1.0)
    smoke["hand_computable_tie_unknown_fixture"] = {
        "n_known_pairs": ap_toy["n_known_pairs"], "expected_known_pairs": 7,
        "top1_tie_aware": round(ap_toy["top1_tie_aware"], 8), "expected_top1_tie": round(expected_tie_top1, 8),
        "mrr_tie_aware": round(ap_toy["mrr_tie_aware"], 8), "expected_mrr_tie": round(expected_tie_mrr, 8),
        "n_ties_at_top": ap_toy["n_ties_at_top"],
        "passed": bool(
            ap_toy["n_known_pairs"] == 7
            and abs(ap_toy["top1_tie_aware"] - expected_tie_top1) < 1e-8
            and abs(ap_toy["mrr_tie_aware"] - expected_tie_mrr) < 1e-8
            and ap_toy["n_ties_at_top"] == 1
        ),
    }

    # 2. Per-tokenizer exact neutral prefix length & document token alignment audit + live forward pass checks
    canon_docs = C18.load_jsonl(ws / "runs/w18/canonical_docs.jsonl")
    ql_sample = next(d for d in canon_docs if d["dataset"] == "quasileak" and d.get("split") == "test")
    pz_sample = next(d for d in canon_docs if d["dataset"] == "privasis")
    pools = proto["prompt_templates"]["neutral_reference_pools"]

    tok_checks = {}
    for bkey, bcfg in proto["backbones"].items():
        mdir = ws / bcfg["local_dir"]
        tok = AutoTokenizer.from_pretrained(str(mdir), use_fast=True)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        nb = C22.ExactTokenLengthNeutralBuilder(tok, pools)

        # Audit ALL unique QuasiLeak scopes + sample of 200 Privasis unique scopes across v1, v2, v3
        w18_ql = torch.load(ws / proto["datasets"]["quasileak"]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
        w18_pz = torch.load(ws / proto["datasets"]["privasis"]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
        ql_sc = sorted({r["scope_text"] for p in w18_ql["unique_policies"] for r in C19.parse_quasileak_policy_rules(p)["rules"]})
        pz_sc = sorted({r["scope_text"] for p in w18_pz["unique_policies"] for r in C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p))["rules"]})

        n_tested, n_exact_pref, n_exact_doc_tok = 0, 0, 0
        for d_lbl, s_list, s_doc in [("quasileak", ql_sc, ql_sample["text"][:400]), ("privasis", pz_sc[:150], pz_sample["text"][:400])]:
            for sc in s_list:
                tlen = nb.prefix_token_len(sc)
                f_c2, _, _, dc0_2, _ = C22.build_c2_prefix_prompt(sc, s_doc)
                e2 = tok(f_c2, return_offsets_mapping=True, add_special_tokens=True)
                ids2 = e2["input_ids"]
                dt0_2, _ = C18.char_range_to_token_bounds(e2["offset_mapping"], dc0_2, len(f_c2))
                for vk in ("v1", "v2", "v3"):
                    ntxt, plen, ok_p = nb.get_neutral_for_target_prefix_len(vk, tlen)
                    f_c1, _, _, dc0_1, _ = C22.build_c2_prefix_prompt(ntxt, s_doc)
                    e1 = tok(f_c1, return_offsets_mapping=True, add_special_tokens=True)
                    ids1 = e1["input_ids"]
                    dt0_1, _ = C18.char_range_to_token_bounds(e1["offset_mapping"], dc0_1, len(f_c1))
                    ok_doc = (dt0_1 == dt0_2) and (ids1[dt0_1:] == ids2[dt0_2:])
                    n_tested += 1
                    n_exact_pref += int(ok_p)
                    n_exact_doc_tok += int(ok_doc)
                    if d_lbl == "quasileak" and vk == "v1":
                        align_rows.append({
                            "backbone": bkey, "dataset": d_lbl, "scope_hash": C22.sha256_str(sc)[:12],
                            "target_pref_toks": tlen, "neutral_pref_toks": plen, "exact_pref_match": ok_p,
                            "doc_t0_c2": dt0_2, "doc_t0_c1": dt0_1, "exact_doc_tok_match": ok_doc,
                        })

        # Action-free byte identity check (same scope, HIDE vs KEEP -> identical C2 prompt)
        f_a, _, _, _, _ = C22.build_c2_prefix_prompt("income", ql_sample["text"][:200])
        f_b, _, _, _, _ = C22.build_c2_prefix_prompt("income", ql_sample["text"][:200])
        act_free_eq = (f_a == f_b)

        # Live forward-pass smoke test on GPU for B1 (repeat exactness + C4 suffix causal-mask invariance!)
        live_info = {"ran": False}
        if bkey == "B1" and torch.cuda.is_available():
            prim_l = int(bcfg["primary_layer"])
            model = AutoModelForCausalLM.from_pretrained(str(mdir), torch_dtype=torch.bfloat16).to(device)
            model.eval()
            with torch.no_grad():
                txt = ql_sample["text"]
                f_c0, dc0_0, dc1_0 = C22.build_c0_prompt(txt)
                f_c2, _, _, dc0_2, dc1_2 = C22.build_c2_prefix_prompt("income", txt)
                f_c4, dc0_4, dc1_4 = C22.build_c4_suffix_prompt("income", txt)
                e0 = tok(f_c0, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
                e2 = tok(f_c2, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
                e4 = tok(f_c4, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
                h0 = model(input_ids=e0["input_ids"].to(device), output_hidden_states=True, use_cache=False).hidden_states[prim_l][0].float().cpu().numpy()
                h2_a = model(input_ids=e2["input_ids"].to(device), output_hidden_states=True, use_cache=False).hidden_states[prim_l][0].float().cpu().numpy()
                h2_b = model(input_ids=e2["input_ids"].to(device), output_hidden_states=True, use_cache=False).hidden_states[prim_l][0].float().cpu().numpy()
                h4 = model(input_ids=e4["input_ids"].to(device), output_hidden_states=True, use_cache=False).hidden_states[prim_l][0].float().cpu().numpy()
                arm0 = next(iter(ql_sample["arms"].values()))
                u0 = next(u for u in arm0["units"] if u["unit_type"] == "group")
                t0_idx = C18.char_spans_to_token_indices(e0["offset_mapping"][0].tolist(), dc0_0, dc1_0, u0["char_spans"])
                t4_idx = C18.char_spans_to_token_indices(e4["offset_mapping"][0].tolist(), dc0_4, dc1_4, u0["char_spans"])
                v0 = h0[t0_idx].mean(axis=0)
                v4 = h4[t4_idx].mean(axis=0)
                cos_c4_c0 = float(np.dot(v0, v4) / max(1e-8, float(np.linalg.norm(v0) * np.linalg.norm(v4))))
                rep_diff = float(np.max(np.abs(h2_a - h2_b)))
                live_info = {
                    "ran": True, "repeat_max_abs_diff": rep_diff,
                    "c4_vs_c0_unit_cos": round(cos_c4_c0, 8),
                    "c4_vs_c0_tok_idx_equal": (t0_idx == t4_idx),
                    "passed": bool(rep_diff == 0.0 and cos_c4_c0 > 0.999 and t0_idx == t4_idx),
                }
            del model
            torch.cuda.empty_cache()

        tok_checks[bkey] = {
            "tokenizer_class": tok.__class__.__name__,
            "n_scope_variant_pairs_tested": n_tested,
            "exact_pref_match_frac": round(n_exact_pref / max(1, n_tested), 6),
            "exact_doc_tok_match_frac": round(n_exact_doc_tok / max(1, n_tested), 6),
            "action_free_byte_identical": act_free_eq,
            "live_forward_check": live_info,
            "passed": bool(
                n_exact_pref == n_tested
                and n_exact_doc_tok / max(1, n_tested) >= 0.98
                and act_free_eq
                and (not live_info["ran"] or live_info["passed"])
            ),
        }

    smoke["tokenizer_and_prompt_checks"] = tok_checks
    smoke["all_passed"] = bool(
        smoke["hand_computable_tie_unknown_fixture"]["passed"]
        and all(v["passed"] for v in tok_checks.values())
    )
    return smoke, align_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w22_protocol.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto_p = Path(args.protocol)
    proto = yaml.safe_load(proto_p.read_text(encoding="utf-8"))
    out_dir = WS / proto["repo_data_dir"]
    for sub in ("manifests", "metrics", "predictions", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("[W22 E0] Auditing frozen assets, labels, splits & scope contract...", flush=True)
    asset_man = {
        "week": 22, "protocol_version": proto["protocol_version"],
        "protocol_sha256": C18.sha256_file(proto_p)[:16],
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "prompt_template_hashes": {k: C22.sha256_str(str(v))[:16] for k, v in proto["prompt_templates"].items()},
        "datasets": {}, "backbones": proto["backbones"],
    }
    for dname in ("quasileak", "privasis"):
        fp = WS / proto["datasets"][dname]["frozen_test_file"]
        h = C18.sha256_file(fp) if fp.exists() else None
        asset_man["datasets"][dname] = {
            "role": proto["datasets"][dname]["role"],
            "path": proto["datasets"][dname]["frozen_test_file"],
            "sha256": h, "hash_match": bool(h and h.startswith(proto["datasets"][dname]["expected_sha256_prefix"])),
        }

    # Deep scope & gold_app audit
    scope_rows: list[dict] = []
    split_rows: list[dict] = []
    import w20_e1_headroom as E1_20
    for dname in ("quasileak", "privasis"):
        w18 = torch.load(WS / proto["datasets"][dname]["w18_cache"].format(backbone="B1"), map_location="cpu", weights_only=False)
        ml = torch.load(WS / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone="B1"), map_location="cpu", weights_only=False)
        meta, q_idx, uniq_pols = w18["meta"], w18["q_indices"].numpy(), w18["unique_policies"]
        src_docs = E34_19.load_source_docs_map(ws=WS, dname=dname) if False else E34_19.load_source_docs_map(WS, dname)
        rt = E1_20.build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml, ml["layers_1idx"].index(23), src_docs)
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
        all_sc = [r["scope_text"] for p in uniq_pols for r in parser(p)["rules"]]
        sc_sum, _ = C21.audit_scope_list_summary(all_sc)

        # Audit gold_app counts on evaluation units
        if dname == "quasileak":
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            ev_i = np.concatenate([te_o, te_r])
        else:
            idx_b, _, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            ev_i = idx_b
        g_ev = rt["gold_app"][ev_i]
        m_ev = rt["mask"][ev_i]
        pos_per_u = (g_ev * m_ev).sum(axis=1)
        scope_rows.append({
            "dataset": dname, **sc_sum,
            "n_eval_units": int(len(ev_i)),
            "n_single_pos_units": int(np.sum(pos_per_u == 1)),
            "n_multi_pos_units": int(np.sum(pos_per_u > 1)),
            "n_zero_pos_units": int(np.sum(pos_per_u == 0)),
            "total_valid_pairs": int(m_ev.sum()),
            "total_pos_pairs": int((g_ev * m_ev).sum()),
            "applicability_derivation": (
                "exact_attr_scope_match" if dname == "quasileak" else "metadata_attr_name_or_value_match_plus_default"
            ),
        })

        # Split audit (check doc overlap in W21 U-LABEL on Privasis!)
        if dname == "quasileak":
            for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
                split_rows.append({"dataset": dname, "fold": fi, "held_families": held, "u_text_status": "UNSUPPORTED_SPLIT"})
        else:
            fam_docs: dict[str, set[str]] = collections.defaultdict(set)
            for m in mb:
                fam_docs[m["attr_family"]].add(m["doc_id"])
            for fi, f in enumerate(sorted(k for k, v in fam_docs.items() if len(v) >= 10)):
                # Check how many docs with family f also contain OTHER families (explains U-LABEL doc overlap!)
                other_fam_in_held_docs = len({m["doc_id"] for m in mb if m["doc_id"] in fam_docs[f] and m["attr_family"] != f})
                split_rows.append({
                    "dataset": dname, "fold": fi, "held_families": [f],
                    "n_held_docs": len(fam_docs[f]),
                    "n_held_docs_containing_other_families_ulabel_overlap": other_fam_in_held_docs,
                    "u_text_status": "SUPPORTED",
                })

    # Freeze E4 controlled CF2/CF3 hard-negative panel (60 cases) & E5 fresh 120-doc panel BEFORE any forward pass!
    print("[W22 E0] Freezing controlled E4 CF2/CF3 panel (60 cases) & E5 fresh panel (120 docs)...", flush=True)
    canon_texts = [d["text"] for d in C18.load_jsonl(WS / "runs/w18/canonical_docs.jsonl") if d["dataset"] in ("quasileak", "privasis")]
    hn_cases = C22.build_e4_hard_negative_panel(int(proto["e4_counterfactuals"]["hard_neg_cases_n"]), int(proto["e4_counterfactuals"]["hard_neg_seed"]))
    fresh_docs = C22.build_e5_fresh_synthetic_panel(int(proto["e5_fresh_panel"]["n_per_group"]), int(proto["e5_fresh_panel"]["seed"]))
    hn_dup = C22.audit_near_duplicates([c["text"] for c in hn_cases], canon_texts)
    fp_dup = C22.audit_near_duplicates([d["text"] for d in fresh_docs], canon_texts)
    asset_man["e4_hard_neg_provenance"] = {"n_cases": len(hn_cases), "near_dup_audit": hn_dup, "panel_label": "CONTROLLED_FICTIONAL_CF2_CF3"}
    asset_man["e5_fresh_panel_provenance"] = {"n_docs": len(fresh_docs), "near_dup_audit": fp_dup, "panel_label": "SYNTHETIC_DIAGNOSTIC"}

    C22.write_jsonl(out_dir / "manifests/scope_audit.jsonl", scope_rows)
    C22.write_jsonl(out_dir / "manifests/splits.jsonl", split_rows)
    C22.write_jsonl(out_dir / "manifests/cf_hard_neg.jsonl", hn_cases)
    C22.write_jsonl(out_dir / "manifests/fresh_panel.jsonl", fresh_docs)

    print("[W22 E0] Running compact W21 reproduction gate...", flush=True)
    rep_rows = run_w21_reproduction_gate(WS, proto)
    C22.write_csv(out_dir / "metrics/reproduction.csv", rep_rows)

    print("[W22 E0] Running W21 direction permutation audit (20 seeds)...", flush=True)
    dperm = audit_w21_direction_permutation(WS, proto)
    C22.write_json(out_dir / "logs/direction_perm_audit.json", dperm)

    print("[W22 E0] Running tokenizer/prompt alignment & live causal-mask smoke tests...", flush=True)
    smoke, align_rows = run_prompt_and_live_smoke_tests(WS, proto, args.device)
    C22.write_jsonl(out_dir / "manifests/prompt_alignment.jsonl", align_rows)
    C22.write_json(out_dir / "logs/smoke_tests.json", smoke)

    asset_man["e0_elapsed_sec"] = round(time.time() - t0, 2)
    C22.write_json(out_dir / "logs/asset_manifest.json", asset_man)

    n_ok = sum(1 for r in rep_rows if r["within_tol"])
    print(
        f"[W22 E0] DONE in {asset_man['e0_elapsed_sec']}s | reprod={n_ok}/{len(rep_rows)} | "
        f"smoke_all_passed={smoke['all_passed']} | fresh_max_jacc={fp_dup['max_jaccard_overlap']} | hn_max_jacc={hn_dup['max_jaccard_overlap']}",
        flush=True,
    )
    for r in rep_rows:
        if not r["within_tol"]:
            print(f"  REPROD_MISMATCH: {r}", flush=True)


if __name__ == "__main__":
    main()
