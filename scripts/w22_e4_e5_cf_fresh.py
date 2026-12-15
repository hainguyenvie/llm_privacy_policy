"""Week 22 E4 (Semantic Counterfactuals & Hard Negatives) and E5 (Fresh 120-Doc Synthetic Panel).

Strictly uses frozen REG models saved by w22_e1_e2_e3_analysis.py (zero fitting or tuning on E4/E5).
Evaluates:
  - E4 Part A: Reused W21 10-variant counterfactual panel (CF0, CF1, CF4, CF5, CF6) with parser v2 audit,
    raw relevance logit vs normalized weight separation, and STRUCTURAL_INVARIANCE tagging for action-free arms.
  - E4 Part B: Controlled 60-case CF2/CF3 hard-negative panel (entity_ownership, role_qualifier, time_qualifier)
    across zero-shot delta/geometry, YesNo_frozen_v1, M0_lexical_bm25, and frozen QL/PZ REG readouts.
  - E5: Frozen 120-doc SYNTHETIC_DIAGNOSTIC panel across 4 scenario groups (30 docs each), evaluated with
    zero-shot arms and frozen QL-trained / PZ-trained REG heads separately (zero refitting).

Runs per-backbone in parallel (B1 on cuda:0, B2 on cuda:1), then --merge writes:
  - reports/week22_data/metrics/counterfactuals.csv
  - reports/week22_data/metrics/fresh_panel.csv
  - reports/week22_data/predictions/ (pseudonymous numeric arrays only; zero sensitive source text)

Usage:
  python -u scripts/w22_e4_e5_cf_fresh.py --protocol configs/w22_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w22_e4_e5_cf_fresh.py --protocol configs/w22_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w22_e4_e5_cf_fresh.py --protocol configs/w22_protocol.yaml --merge
"""
from __future__ import annotations

import argparse
import collections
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w20_common as C20  # noqa: E402
import w21_common as C21  # noqa: E402
import w22_common as C22  # noqa: E402
import w22_e1_e2_e3_analysis as E123  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _cos_pairs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    an = np.maximum(1e-8, np.linalg.norm(A, axis=-1))
    bn = np.maximum(1e-8, np.linalg.norm(B, axis=-1))
    return (np.sum(A * B, axis=-1) / (an * bn)).astype(np.float32)


def _rel_delta(A: np.ndarray, B: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    num = np.linalg.norm(A - B, axis=-1)
    den = np.maximum(eps, np.linalg.norm(B, axis=-1))
    return (num / den).astype(np.float32)


def _score_frozen_reg_model_on_pairs(
    arm_id: str,
    model_pack: dict[str, Any],
    H0: np.ndarray,
    Hctx: np.ndarray,
    Href1: np.ndarray | None,
    HrefA: np.ndarray | None,
    S: np.ndarray,
    device: str,
) -> tuple[np.ndarray, float, float]:
    """Score pair arrays [N_pairs, D] using a frozen saved REG model. Returns (raw_logits [N_pairs], temp, thr)."""
    mtype = model_pack["type"]
    if mtype == "linear_pair":
        fk = model_pack["feat_kind"]
        if fk == "M2_h0_s":
            X = np.concatenate([H0, S], axis=-1)
        elif fk == "M3_ctx_s":
            X = np.concatenate([Hctx, S], axis=-1)
        elif fk == "M4_draw_s":
            X = np.concatenate([Hctx - H0, S], axis=-1)
        elif fk == "M5_dpos_s":
            assert Href1 is not None
            X = np.concatenate([Hctx - Href1, S], axis=-1)
        elif fk == "M5_davg_s":
            assert HrefA is not None
            X = np.concatenate([Hctx - HrefA, S], axis=-1)
        elif fk == "M6_href_s":
            assert Href1 is not None
            X = np.concatenate([Href1, S], axis=-1)
        elif fk == "M7_dpos":
            assert Href1 is not None
            X = Hctx - Href1
        elif fk == "M8_hctx":
            X = Hctx
        elif fk == "M8_href":
            assert Href1 is not None
            X = Href1
        elif fk == "M10_h0_hctx":
            X = np.concatenate([H0, Hctx], axis=-1)
        elif fk == "M10_h0_dpos":
            assert Href1 is not None
            X = np.concatenate([H0, Hctx - Href1], axis=-1)
        elif fk == "M10_h0_href":
            assert Href1 is not None
            X = np.concatenate([H0, Href1], axis=-1)
        else:
            raise ValueError(f"Unsupported linear_pair feat_kind: {fk}")
        logits = (X.astype(np.float64) @ model_pack["w_eff"].astype(np.float64) + float(model_pack["b_eff"])).astype(np.float32)
        return logits, float(model_pack["temp"]), float(model_pack["thr"])

    if mtype == "f3_bilinear":
        aid = model_pack["arm_id"]
        if "f3_n0" in aid:
            H_in = H0
        elif "f3_ctx" in aid:
            H_in = Hctx
        elif "f3_dpos" in aid:
            assert Href1 is not None
            H_in = Hctx - Href1
        elif "f3_href" in aid:
            assert Href1 is not None
            H_in = Href1
        else:
            raise ValueError(aid)
        mu_h, sd_h = model_pack["mu_h"], model_pack["sd_h"]
        mu_s, sd_s = model_pack["mu_s"], model_pack["sd_s"]
        Hn = ((H_in - mu_h) / sd_h).astype(np.float32)
        Sn = ((S - mu_s) / sd_s).astype(np.float32)
        d_h, d_k = int(model_pack["d_h"]), int(model_pack["d_k"])
        rank = int(model_pack["state_dict"]["U_h.weight"].shape[0])
        mod = E123._PairF3Bilinear(d_h, d_k, rank=rank).to(device)
        mod.load_state_dict(model_pack["state_dict"])
        mod.eval()
        with torch.no_grad():
            ht = torch.from_numpy(Hn).to(device)
            st = torch.from_numpy(Sn).to(device)
            uh = mod.U_h(ht)
            uk = mod.U_k(st)
            rl = ((uh * uk).sum(dim=-1) / math.sqrt(rank)) * mod.temp.clamp(0.1, 20.0) + mod.b_R
            logits = rl.cpu().numpy().astype(np.float32)
        return logits, 1.0, float(model_pack["thr"])

    raise ValueError(f"Unsupported model type for pair scoring: {mtype}")


# ----------------------------------------------------------------------------------------------------------------
# Part A: E4 Reused W21 Counterfactual Panel (CF0, CF1, CF4, CF5, CF6)
# ----------------------------------------------------------------------------------------------------------------
def run_e4_part_a_w21_cf(
    bkey: str, dname: str, proto: dict, reg_models: dict[str, Any], device: str, pred_dir: Path,
) -> list[dict]:
    """Evaluate frozen REG models on reused W21 10-variant counterfactuals (CF0, CF1, CF4, CF5, CF6)."""
    rows: list[dict] = []
    cf_path = WS / proto["datasets"][dname]["w21_cf_cache"].format(backbone=bkey)
    cf_manifest = C18.load_jsonl(WS / "reports/week21_data/counterfactual_manifest.jsonl")
    cf_recs = [r for r in cf_manifest if r["dataset"] == dname]
    if not cf_path.exists() or not cf_recs:
        return [{"backbone": bkey, "dataset": dname, "panel": "E4_W21_reused", "status": "MISSING_W21_CF"}]

    cf_pt = torch.load(cf_path, map_location="cpu", weights_only=False)
    variants = cf_pt["variants"]
    v2i = {v: i for i, v in enumerate(variants)}
    all_layers = cf_pt["all_layers"]
    prim_l = int(cf_pt["primary_layer"])
    mid_k = all_layers.index(prim_l)

    n_docs, V, M_cf, D = cf_pt["S_v2"].shape
    S_cf = cf_pt["S_v2"].float().numpy()
    Act_cf = cf_pt["Act_v2"].numpy()
    Msk_cf = cf_pt["Msk_v2"].numpy()
    Gapp_A = cf_pt["Gapp_A"].numpy()
    Gapp_B = cf_pt["Gapp_B"].numpy()
    slot_map = cf_pt["Scope_slot_map"].numpy()
    N0_A = cf_pt["N0_A"][:, mid_k, :].float().numpy()
    N0_B = cf_pt["N0_B"][:, mid_k, :].float().numpy()
    N1_A = cf_pt["N1_A"][:, :, mid_k, :].float().numpy()
    N1_B = cf_pt["N1_B"][:, :, mid_k, :].float().numpy()
    NSp_A_raw = cf_pt["NS_pair_A"].float().numpy()
    NSp_B_raw = cf_pt["NS_pair_B"].float().numpy()

    # Map NS_pair slots -> [N, V, M_cf, D]
    NSp_A = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
    NSp_B = np.zeros((n_docs, V, M_cf, D), dtype=np.float32)
    for di in range(n_docs):
        for vi in range(V):
            for j in range(M_cf):
                sl = int(slot_map[di, vi, j])
                if sl >= 0 and Msk_cf[di, vi, j]:
                    NSp_A[di, vi, j] = NSp_A_raw[di, sl]
                    NSp_B[di, vi, j] = NSp_B_raw[di, sl]

    # Strict unambiguous docs on HK (parser v2 clean & disjoint A/B gold rules)
    hk_vi = v2i["HK"]
    clean_doc = np.zeros(n_docs, dtype=bool)
    for di in range(n_docs):
        ma = (Gapp_A[di, hk_vi] > 0.5) & Msk_cf[di, hk_vi]
        mb = (Gapp_B[di, hk_vi] > 0.5) & Msk_cf[di, hk_vi]
        if np.any(ma) and np.any(mb) and not np.any(ma & mb):
            clean_doc[di] = True
    n_clean = int(clean_doc.sum())

    # Flatten valid (doc, variant, rule) pairs for fast batch scoring on unit A and unit B
    def _eval_arm_w21_cf(arm_id: str):
        if arm_id == "N1_logreg_decision_ref":
            mp = reg_models["N1_logreg_decision_ref"]
            w_eff, b_eff, thr = mp["w_eff"].astype(np.float64), float(mp["b_eff"]), float(mp["thr"])
            sA = (N1_A.astype(np.float64) @ w_eff + b_eff).astype(np.float32)
            sB = (N1_B.astype(np.float64) @ w_eff + b_eff).astype(np.float32)
            return {"pA": _sigmoid(sA), "pB": _sigmoid(sB), "sA": sA, "sB": sB, "rlA": None, "rlB": None, "alA": None, "alB": None, "thr": thr, "action_free": False}

        di_m, vi_m, rj_m = np.where(Msk_cf)
        h0A_p = N0_A[di_m]; h0B_p = N0_B[di_m]
        hcA_p = NSp_A[di_m, vi_m, rj_m]; hcB_p = NSp_B[di_m, vi_m, rj_m]
        s_p = S_cf[di_m, vi_m, rj_m]

        if arm_id == "D0_raw":
            rA_f, rB_f = _cos_pairs(h0A_p, s_p), _cos_pairs(h0B_p, s_p)
            tb, thr = float(reg_models.get("M1_cos_raw", {}).get("temp", 1.0)), float(reg_models.get("M1_cos_raw", {}).get("thr", 0.5))
        elif arm_id == "D1_ctx_raw":
            rA_f, rB_f = _cos_pairs(hcA_p, s_p), _cos_pairs(hcB_p, s_p)
            tb, thr = 1.0, 0.5
        elif arm_id == "D2_rel_delta_raw":
            rA_f, rB_f = _rel_delta(hcA_p, h0A_p), _rel_delta(hcB_p, h0B_p)
            tb, thr = 1.0, 0.5
        elif arm_id in reg_models:
            mp = reg_models[arm_id]
            rA_f, tb, thr = _score_frozen_reg_model_on_pairs(arm_id, mp, h0A_p, hcA_p, None, None, s_p, device)
            rB_f, _, _ = _score_frozen_reg_model_on_pairs(arm_id, mp, h0B_p, hcB_p, None, None, s_p, device)
        else:
            return None

        rlA = np.zeros((n_docs, V, M_cf), dtype=np.float32); rlB = np.zeros((n_docs, V, M_cf), dtype=np.float32)
        rlA[di_m, vi_m, rj_m] = rA_f; rlB[di_m, vi_m, rj_m] = rB_f

        # Aggregate raw relevance logits -> normalized weights alpha & decision probs
        NV = n_docs * V
        pA_f, _, alA_f, _ = C21.aggregate_similarity_to_probs(rlA.reshape(NV, M_cf), Act_cf.reshape(NV, M_cf), Msk_cf.reshape(NV, M_cf), temp=tb)
        pB_f, _, alB_f, _ = C21.aggregate_similarity_to_probs(rlB.reshape(NV, M_cf), Act_cf.reshape(NV, M_cf), Msk_cf.reshape(NV, M_cf), temp=tb)
        pA, pB = pA_f.reshape(n_docs, V), pB_f.reshape(n_docs, V)
        alA, alB = alA_f.reshape(n_docs, V, M_cf), alB_f.reshape(n_docs, V, M_cf)
        return {"pA": pA, "pB": pB, "sA": np.log(np.clip(pA, 1e-5, 1 - 1e-5) / (1 - np.clip(pA, 1e-5, 1 - 1e-5))),
                "sB": np.log(np.clip(pB, 1e-5, 1 - 1e-5) / (1 - np.clip(pB, 1e-5, 1 - 1e-5))),
                "rlA": rlA, "rlB": rlB, "alA": alA, "alB": alB, "thr": thr, "action_free": True}

    # Precompute N1 state displacement on clean_doc for separate reporting
    def _n1_disp(v_from: str, v_to: str, tgt: str) -> tuple[float | None, float | None]:
        i0, i1 = v2i[v_from], v2i[v_to]
        rA = _rel_delta(N1_A[clean_doc, i1], N1_A[clean_doc, i0])
        rB = _rel_delta(N1_B[clean_doc, i1], N1_B[clean_doc, i0])
        if tgt == "A": return float(rA.mean()), float(rB.mean())
        if tgt == "B": return float(rB.mean()), float(rA.mean())
        if tgt == "both": return float(np.concatenate([rA, rB]).mean()), None
        return None, float(np.concatenate([rA, rB]).mean())

    # W22 E4 Table 7.1 taxonomy mapped cleanly onto W21 transitions
    transitions = [
        ("CF0_exact_repeat", "CF0", "HK", "HK_repeat", "none", None, None),
        ("CF1_equiv_paraphrase", "CF1", "HK", "HK_para", "none", None, None),
        ("CF4_add_irrel_scope", "CF4", "HK", "HK_irrel", "none", None, None),
        ("CF4_reorder_candidates", "CF4", "HK", "HK_reorder", "none", None, None),
        ("CF5_flip_H2K_B", "CF5", "HH", "HK", "B", (1, 0), 1),
        ("CF5_flip_K2H_A", "CF5", "KK", "HK", "A", (0, 1), 0),
        ("CF5_flip_H2K_A", "CF5", "HH", "KH", "A", (1, 0), 1),
        ("CF5_flip_K2H_B", "CF5", "KK", "KH", "B", (0, 1), 0),
        ("CF5_swap_HK_to_KH", "CF5", "HK", "KH", "both", None, None),
        ("CF6_neutral_edit", "CF6", "HK", "HK_neutral_edit", "none", None, None),
    ]

    arm_ids = ["D0_raw", "D1_ctx_raw", "D2_rel_delta_raw", "M2_h0_s", "M3_ctx_s", "M4_draw_s", "M8_hctx", "M9_f3_n0_A", "M9_f3_ctx_A", "N1_logreg_decision_ref"]
    for aid in arm_ids:
        res = _eval_arm_w21_cf(aid)
        if res is None:
            continue
        thr = res["thr"]
        pA, pB, rlA, rlB, alA, alB = res["pA"], res["pB"], res["rlA"], res["rlB"], res["alA"], res["alB"]

        for tid, w22_cat, vf, vt, tgt_u, tgt_gold, unaff_gold in transitions:
            i0, i1 = v2i[vf], v2i[vt]
            sm = clean_doc
            tgt_sd, unaff_sd = _n1_disp(vf, vt, tgt_u)

            # Raw pair relevance logit drift vs normalized weight alpha drift (for factorized/pair arms!)
            raw_rl_drift = None
            norm_al_drift = None
            rank_agree = None
            inv_note = "NONE"

            if rlA is not None:
                if w22_cat == "CF5" and res["action_free"]:
                    inv_note = "STRUCTURAL_INVARIANCE"
                if w22_cat == "CF4" and tid == "CF4_add_irrel_scope":
                    inv_note = "NORMALIZATION_ALGEBRA_APPLIES_TO_ALPHA"
                # Compare common rule slots (first min(n_r0, n_r1) valid slots; for reorder, sort by scope slot_map!)
                d_rls, d_als, rk_ag = [], [], []
                for di in np.where(sm)[0]:
                    m0 = Msk_cf[di, i0]; m1 = Msk_cf[di, i1]
                    if tid == "CF4_reorder_candidates":
                        # Align by slot_map ID so we compare identical candidate rules before/after reorder!
                        s0 = {int(slot_map[di, i0, j]): j for j in np.where(m0)[0] if int(slot_map[di, i0, j]) >= 0}
                        s1 = {int(slot_map[di, i1, j]): j for j in np.where(m1)[0] if int(slot_map[di, i1, j]) >= 0}
                        common = sorted(set(s0.keys()) & set(s1.keys()))
                        for u_rl, u_al in ((rlA, alA), (rlB, alB)):
                            if common:
                                j0 = [s0[k] for k in common]; j1 = [s1[k] for k in common]
                                d_rls.extend(np.abs(u_rl[di, i1, j1] - u_rl[di, i0, j0]).tolist())
                                d_als.extend(np.abs(u_al[di, i1, j1] - u_al[di, i0, j0]).tolist())
                                rk_ag.append(float(int(np.argmax(u_rl[di, i0, j0])) == int(np.argmax(u_rl[di, i1, j1]))))
                    else:
                        mc = m0 & m1
                        if np.any(mc):
                            for u_rl, u_al in ((rlA, alA), (rlB, alB)):
                                d_rls.extend(np.abs(u_rl[di, i1, mc] - u_rl[di, i0, mc]).tolist())
                                d_als.extend(np.abs(u_al[di, i1, mc] - u_al[di, i0, mc]).tolist())
                                rk_ag.append(float(int(np.argmax(u_rl[di, i0, mc])) == int(np.argmax(u_rl[di, i1, mc]))))
                if d_rls:
                    raw_rl_drift = float(np.mean(d_rls))
                    norm_al_drift = float(np.mean(d_als))
                    rank_agree = float(np.mean(rk_ag))

            # Decision metrics (target flip both-correct, unaffected balanced correctness, unchanged pred frac)
            pA0, pA1 = pA[sm, i0], pA[sm, i1]
            pB0, pB1 = pB[sm, i0], pB[sm, i1]
            yA0, yA1 = (pA0 >= thr).astype(int), (pA1 >= thr).astype(int)
            yB0, yB1 = (pB0 >= thr).astype(int), (pB1 >= thr).astype(int)

            tgt_flip_bc = None
            unaff_bc = None
            unaff_abs_dp = None
            unchanged_pred = None

            if tgt_u in ("A", "B"):
                yT0, yT1 = (yA0, yA1) if tgt_u == "A" else (yB0, yB1)
                yU0, yU1 = (yB0, yB1) if tgt_u == "A" else (yA0, yA1)
                pU0, pU1 = (pB0, pB1) if tgt_u == "A" else (pA0, pA1)
                g0, g1 = tgt_gold
                tgt_flip_bc = float(np.mean((yT0 == g0) & (yT1 == g1)))
                unaff_bc = float(np.mean((yU0 == unaff_gold) & (yU1 == unaff_gold)))
                unaff_abs_dp = float(np.mean(np.abs(pU1 - pU0)))
                unchanged_pred = float(np.mean(yU0 == yU1))
            elif tgt_u == "both":
                # HK -> KH: A goes 1->0, B goes 0->1
                tgt_flip_bc = float(0.5 * (np.mean((yA0 == 1) & (yA1 == 0)) + np.mean((yB0 == 0) & (yB1 == 1))))
            else:
                # Invariance edits (CF0, CF1, CF4, CF6): both A & B unchanged; on HK A=1, B=0
                unaff_abs_dp = float(0.5 * (np.mean(np.abs(pA1 - pA0)) + np.mean(np.abs(pB1 - pB0))))
                unchanged_pred = float(0.5 * (np.mean(yA0 == yA1) + np.mean(yB0 == yB1)))
                unaff_bc = float(0.5 * (np.mean((yA0 == 1) & (yA1 == 1)) + np.mean((yB0 == 0) & (yB1 == 0))))

            rows.append({
                "backbone": bkey, "dataset": dname, "panel": "E4_W21_reused_cf",
                "source_train_dataset": dname, "cf_category": w22_cat, "transition_id": tid,
                "arm_id": aid, "invariance_note": inv_note, "n_cases": n_clean,
                "raw_rel_logit_abs_drift": round(raw_rl_drift, 6) if raw_rl_drift is not None else None,
                "norm_weight_alpha_abs_drift": round(norm_al_drift, 6) if norm_al_drift is not None else None,
                "within_unit_top1_rank_agree": round(rank_agree, 6) if rank_agree is not None else None,
                "decision_unchanged_frac": round(unchanged_pred, 6) if unchanged_pred is not None else None,
                "tgt_flip_both_correct": round(tgt_flip_bc, 6) if tgt_flip_bc is not None else None,
                "unaff_both_correct": round(unaff_bc, 6) if unaff_bc is not None else None,
                "unaff_abs_prob_drift": round(unaff_abs_dp, 6) if unaff_abs_dp is not None else None,
                "n1_state_rel_disp_tgt": round(tgt_sd, 6) if tgt_sd is not None else None,
                "n1_state_rel_disp_unaff": round(unaff_sd, 6) if unaff_sd is not None else None,
            })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# Part B: E4 New Controlled 60-Case CF2/CF3 Hard-Negative Panel
# ----------------------------------------------------------------------------------------------------------------
def _score_bundle_all_arms(
    bundle: dict[str, Any],
    doc_texts_by_key: dict[tuple, tuple[str, str]],
    reg_models_by_src: dict[str, dict[str, Any]],
    prim_k: int,
    device: str,
) -> list[tuple[str, str, np.ndarray, float, float]]:
    """Compute raw pair scores [Np] for zero-shot arms + all frozen QL/PZ REG heads on an extracted bundle."""
    H0 = bundle["H0"][:, prim_k, :].float().numpy()
    Hctx = bundle["Hctx"][:, prim_k, :].float().numpy()
    Href1 = bundle["Href_v1"][:, prim_k, :].float().numpy()
    HrefA = bundle["Href_avg"][:, prim_k, :].float().numpy()
    Hc3 = bundle["H_c3"][:, prim_k, :].float().numpy()
    Hc4 = bundle["H_c4"][:, prim_k, :].float().numpy()
    S = bundle["S"][:, prim_k, :].float().numpy()
    D7 = bundle["D7_tok"].float().numpy()
    yn1 = bundle["yesno_v1"].float().numpy()
    pkeys = bundle["pair_keys"]

    # Zero-shot & geometry arms
    out: list[tuple[str, str, np.ndarray, float, float]] = [
        ("zero_shot", "D0_raw", _cos_pairs(H0, S), 1.0, 0.5),
        ("zero_shot", "D1_ctx_raw", _cos_pairs(Hctx, S), 1.0, 0.5),
        ("zero_shot", "D2_rel_delta_raw", _rel_delta(Hctx, H0), 1.0, 0.5),
        ("zero_shot", "D3_rel_delta_pos", _rel_delta(Hctx, Href1), 1.0, 0.5),
        ("zero_shot", "D3_rel_delta_avg", _rel_delta(Hctx, HrefA), 1.0, 0.5),
        ("zero_shot", "D4_cos_dist_pos", (1.0 - _cos_pairs(Hctx, Href1)).astype(np.float32), 1.0, 0.5),
        ("zero_shot", "D6_cos_diff", (_cos_pairs(Hctx, S) - _cos_pairs(Href1, S)).astype(np.float32), 1.0, 0.5),
        ("zero_shot", "D7_tok_rel_mean", D7[:, 2].astype(np.float32), 1.0, 0.5),
        ("zero_shot", "CTRL_C3_shuf_D3_rel", _rel_delta(Hc3, Href1), 1.0, 0.5),
        ("zero_shot", "CTRL_C4_suffix_D2_rel", _rel_delta(Hc4, H0), 1.0, 0.5),
        ("zero_shot", "YesNo_frozen_v1", yn1.astype(np.float32), 1.0, 0.5),
    ]

    # Lexical BM25 + token overlap zero-shot baseline (fitted on candidate scopes of source or zero-shot)
    bm_zero = C21.LexicalBM25Matcher().fit([doc_texts_by_key[k][1] for k in pkeys])
    s_lex = np.array([sum(bm_zero.score_pair(*doc_texts_by_key[k])) for k in pkeys], dtype=np.float32)
    out.append(("zero_shot", "M0_lexical_bm25", s_lex, 1.0, 0.5))

    # Frozen source-trained REG models (QuasiLeak and Privasis separately — ZERO fitting on E4/E5!)
    frozen_arms = [
        "M2_h0_s", "M3_ctx_s", "M4_draw_s", "M5_dpos_s", "M5_davg_s", "M6_href_s",
        "M7_dpos", "M8_hctx", "M8_href",
        "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A", "M9_f3_href_A",
    ]
    for src_ds, rmods in reg_models_by_src.items():
        for aid in frozen_arms:
            if aid not in rmods:
                continue
            sc, tb, thr = _score_frozen_reg_model_on_pairs(aid, rmods[aid], H0, Hctx, Href1, HrefA, S, device)
            out.append((src_ds, aid, sc, tb, thr))
    return out


def run_e4_part_b_hard_neg(
    bkey: str, proto: dict, b_hn: dict[str, Any], hn_cases: list[dict],
    reg_models_by_src: dict[str, dict[str, Any]], prim_k: int, device: str, pred_dir: Path,
) -> list[dict]:
    rows: list[dict] = []
    pk_to_row = b_hn["pk_to_row"]
    doc_texts_by_key: dict[tuple, tuple[str, str]] = {}
    for c in hn_cases:
        did = c["doc_id"]
        for u in (c["unit_A"], c["unit_B"]):
            for sc in c["scopes"]:
                doc_texts_by_key[(did, u["unit_id"], sc["scope_text"])] = (u["text"], sc["scope_text"])

    # Compute lexical overlap statistics across scA, scB, scA_para, scIrrel for audit!
    lex_ov = collections.defaultdict(list)
    for c in hn_cases:
        utA = set(C21.tokenize_lexical(c["unit_A"]["text"]))
        utB = set(C21.tokenize_lexical(c["unit_B"]["text"]))
        for sc in c["scopes"]:
            st = set(C21.tokenize_lexical(sc["scope_text"]))
            lex_ov[(sc["scope_id"], "uA")].append(len(utA & st) / max(1, len(utA)))
            lex_ov[(sc["scope_id"], "uB")].append(len(utB & st) / max(1, len(utB)))
    lex_audit = {
        "lex_ov_pos_mean": round(float(np.mean(lex_ov[("scA", "uA")] + lex_ov[("scB", "uB")])), 4),
        "lex_ov_hardneg_mean": round(float(np.mean(lex_ov[("scB", "uA")] + lex_ov[("scA", "uB")])), 4),
        "lex_ov_irrel_mean": round(float(np.mean(lex_ov[("scIrrel", "uA")] + lex_ov[("scIrrel", "uB")])), 4),
    }

    scored = _score_bundle_all_arms(b_hn, doc_texts_by_key, reg_models_by_src, prim_k, device)
    n_cases = len(hn_cases)
    case_ids = np.array([c["case_id"] for c in hn_cases])
    ctypes = np.array([c["contrast_type"] for c in hn_cases])
    ex_pos_frac = float(b_hn["exact_pos_ok"].float().mean().item())

    # Save index for bootstrap
    np.savez_compressed(pred_dir / f"{bkey}__e4_hn__index.npz", case_ids=case_ids, contrast_types=ctypes)

    for src_ds, aid, sc_all, _tb, _thr in scored:
        # Build [n_cases, 2, 4] score matrix: unit (0=A, 1=B) x scope (0=scA, 1=scB, 2=scA_para, 3=scIrrel)
        Smat = np.zeros((n_cases, 2, 4), dtype=np.float32)
        for ci, c in enumerate(hn_cases):
            did = c["doc_id"]
            for ui, u in enumerate((c["unit_A"], c["unit_B"])):
                for si, sc in enumerate(c["scopes"]):
                    Smat[ci, ui, si] = sc_all[pk_to_row[(did, u["unit_id"], sc["scope_text"])]]

        # CF2 (Cross-family: target vs scIrrel): (uA: scA vs scIrrel) & (uB: scB vs scIrrel)
        cf2_pos = np.concatenate([Smat[:, 0, 0], Smat[:, 1, 1]])
        cf2_neg = np.concatenate([Smat[:, 0, 3], Smat[:, 1, 3]])
        cf2_y = np.concatenate([np.ones_like(cf2_pos), np.zeros_like(cf2_neg)])
        cf2_s = np.concatenate([cf2_pos, cf2_neg])
        cf2_auroc = float(roc_auc_score(cf2_y, cf2_s))
        cf2_auprc = float(average_precision_score(cf2_y, cf2_s))
        cf2_win_case = 0.5 * ((Smat[:, 0, 0] > Smat[:, 0, 3]).astype(np.float32) + 0.5 * (Smat[:, 0, 0] == Smat[:, 0, 3]).astype(np.float32)
                              + (Smat[:, 1, 1] > Smat[:, 1, 3]).astype(np.float32) + 0.5 * (Smat[:, 1, 1] == Smat[:, 1, 3]).astype(np.float32))

        # CF3 (Same-family hard-negative: target vs wrong-referent same-family scope!)
        cf3_pos = np.concatenate([Smat[:, 0, 0], Smat[:, 1, 1]])
        cf3_neg = np.concatenate([Smat[:, 0, 1], Smat[:, 1, 0]])
        cf3_y = np.concatenate([np.ones_like(cf3_pos), np.zeros_like(cf3_neg)])
        cf3_s = np.concatenate([cf3_pos, cf3_neg])
        cf3_auroc = float(roc_auc_score(cf3_y, cf3_s))
        cf3_auprc = float(average_precision_score(cf3_y, cf3_s))
        wA = (Smat[:, 0, 0] > Smat[:, 0, 1]).astype(np.float32) + 0.5 * (Smat[:, 0, 0] == Smat[:, 0, 1]).astype(np.float32)
        wB = (Smat[:, 1, 1] > Smat[:, 1, 0]).astype(np.float32) + 0.5 * (Smat[:, 1, 1] == Smat[:, 1, 0]).astype(np.float32)
        cf3_win_case = 0.5 * (wA + wB)
        cf3_both_win = ((Smat[:, 0, 0] > Smat[:, 0, 1]) & (Smat[:, 1, 1] > Smat[:, 1, 0])).astype(np.float32)

        # CF1 paraphrase on hard-neg panel: scA vs scA_para drift & paraphrase win vs scB
        cf1_drift = np.abs(Smat[:, 0, 2] - Smat[:, 0, 0])
        cf1_para_win = (Smat[:, 0, 2] > Smat[:, 0, 1]).astype(np.float32) + 0.5 * (Smat[:, 0, 2] == Smat[:, 0, 1]).astype(np.float32)

        # Save per-case numeric arrays for bootstrap & Fig 4
        if aid in ("D0_raw", "D3_rel_delta_pos", "D6_cos_diff", "D7_tok_rel_mean", "M0_lexical_bm25", "YesNo_frozen_v1",
                   "M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M6_href_s", "M7_dpos", "M8_hctx", "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A"):
            np.savez_compressed(
                pred_dir / f"{bkey}__e4_hn__{src_ds}__{aid}.npz",
                Smat=Smat, cf2_win_case=cf2_win_case, cf3_win_case=cf3_win_case, cf3_both_win=cf3_both_win, cf1_drift=cf1_drift,
            )

        # Overall + per-contrast-type rows
        for ctag, cmask in [("ALL_60", np.ones(n_cases, dtype=bool))] + [(ct, ctypes == ct) for ct in sorted(set(ctypes.tolist()))]:
            sm_c = Smat[cmask]
            c2_p = np.concatenate([sm_c[:, 0, 0], sm_c[:, 1, 1]]); c2_n = np.concatenate([sm_c[:, 0, 3], sm_c[:, 1, 3]])
            c3_p = np.concatenate([sm_c[:, 0, 0], sm_c[:, 1, 1]]); c3_n = np.concatenate([sm_c[:, 0, 1], sm_c[:, 1, 0]])
            rows.append({
                "backbone": bkey, "dataset": "E4_CF_HARDNEG_60", "panel": f"E4_CF2_CF3__{ctag}",
                "source_train_dataset": src_ds, "cf_category": "CF2_CF3_HARDNEG", "transition_id": ctag,
                "arm_id": aid, "invariance_note": "SYNTHETIC_CONTROLLED_ACTION_FREE",
                "n_cases": int(cmask.sum()), "exact_pos_match_frac": round(ex_pos_frac, 6),
                "cf2_cross_fam_app_auroc": round(float(roc_auc_score(np.concatenate([np.ones_like(c2_p), np.zeros_like(c2_n)]), np.concatenate([c2_p, c2_n]))), 6),
                "cf2_cross_fam_app_auprc": round(float(average_precision_score(np.concatenate([np.ones_like(c2_p), np.zeros_like(c2_n)]), np.concatenate([c2_p, c2_n]))), 6),
                "cf2_cross_fam_win_rate": round(float(cf2_win_case[cmask].mean()), 6),
                "cf2_mean_margin": round(float(np.mean(c2_p - c2_n)), 6),
                "cf3_same_fam_app_auroc": round(float(roc_auc_score(np.concatenate([np.ones_like(c3_p), np.zeros_like(c3_n)]), np.concatenate([c3_p, c3_n]))), 6),
                "cf3_same_fam_app_auprc": round(float(average_precision_score(np.concatenate([np.ones_like(c3_p), np.zeros_like(c3_n)]), np.concatenate([c3_p, c3_n]))), 6),
                "cf3_same_fam_win_rate": round(float(cf3_win_case[cmask].mean()), 6),
                "cf3_both_units_win_rate": round(float(cf3_both_win[cmask].mean()), 6),
                "cf3_mean_margin": round(float(np.mean(c3_p - c3_n)), 6),
                "cf1_paraphrase_abs_drift": round(float(cf1_drift[cmask].mean()), 6),
                "cf1_paraphrase_win_vs_hardneg": round(float(cf1_para_win[cmask].mean()), 6),
                **lex_audit,
            })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# E5: Fresh 120-Doc Controlled Synthetic Diagnostic Panel
# ----------------------------------------------------------------------------------------------------------------
def run_e5_fresh_panel(
    bkey: str, proto: dict, b_fr: dict[str, Any], fresh_docs: list[dict],
    reg_models_by_src: dict[str, dict[str, Any]], prim_k: int, device: str, pred_dir: Path,
) -> list[dict]:
    rows: list[dict] = []
    pk_to_row = b_fr["pk_to_row"]
    doc_texts_by_key: dict[tuple, tuple[str, str]] = {}

    # Flatten units across all 120 docs into [N_units, M_max=4] arrays
    M_max = max(len(d["candidate_rules"]) for d in fresh_docs)
    unit_records = []
    for d in fresh_docs:
        did = d["doc_id"]
        sg = d["scenario_group"]
        crs = d["candidate_rules"]
        for u in d["units"]:
            s0, s1 = u["char_spans"][0]
            utxt = d["text"][s0:s1]
            unit_records.append({
                "doc_id": did, "unit_id": u["unit_id"], "scenario_group": sg,
                "family": u["family"], "label": int(u["label"]),
                "gold_app": u["gold_app"], "cand_rules": crs,
            })
            for cr in crs:
                doc_texts_by_key[(did, u["unit_id"], cr["scope_text"])] = (utxt, cr["scope_text"])

    Nu = len(unit_records)
    Msk = np.zeros((Nu, M_max), dtype=bool)
    Gapp = np.zeros((Nu, M_max), dtype=np.float32)
    Act = np.zeros((Nu, M_max), dtype=np.float32)
    y_dec = np.zeros(Nu, dtype=int)
    doc_ids = np.array([u["doc_id"] for u in unit_records])
    sgroups = np.array([u["scenario_group"] for u in unit_records])
    ufams = np.array([u["family"] for u in unit_records])
    for ui, u in enumerate(unit_records):
        y_dec[ui] = u["label"]
        for j, cr in enumerate(u["cand_rules"]):
            Msk[ui, j] = True
            Gapp[ui, j] = float(u["gold_app"][j])
            Act[ui, j] = float(cr["action"])

    ex_pos_frac = float(b_fr["exact_pos_ok"].float().mean().item())
    np.savez_compressed(
        pred_dir / f"{bkey}__e5_fresh__index.npz",
        doc_ids=doc_ids, scenario_groups=sgroups, families=ufams,
        labels=y_dec.astype(np.int32), mask=Msk, gold_app=Gapp, act=Act,
    )

    scored = _score_bundle_all_arms(b_fr, doc_texts_by_key, reg_models_by_src, prim_k, device)
    group_defs = [("ALL_120_DOCS", np.ones(Nu, dtype=bool))] + [(g, sgroups == g) for g in sorted(set(sgroups.tolist()))]

    for src_ds, aid, sc_all, tb, thr in scored:
        Rmat = np.zeros((Nu, M_max), dtype=np.float32)
        for ui, u in enumerate(unit_records):
            for j, cr in enumerate(u["cand_rules"]):
                Rmat[ui, j] = sc_all[pk_to_row[(u["doc_id"], u["unit_id"], cr["scope_text"])]]

        probs, _, _, _ = C21.aggregate_similarity_to_probs(Rmat, Act, Msk, temp=tb)

        if aid in ("D0_raw", "D3_rel_delta_pos", "D6_cos_diff", "D7_tok_rel_mean", "M0_lexical_bm25", "YesNo_frozen_v1",
                   "M2_h0_s", "M3_ctx_s", "M5_dpos_s", "M6_href_s", "M7_dpos", "M8_hctx", "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A"):
            np.savez_compressed(
                pred_dir / f"{bkey}__e5_fresh__{src_ds}__{aid}.npz",
                rel_logits=Rmat, probs=probs.astype(np.float32), thr=np.array([thr], dtype=np.float32),
            )

        for gtag, gmk in group_defs:
            ap = C22.compute_applicability_metrics_w22(Rmat[gmk], Msk[gmk], Gapp[gmk])
            yg = y_dec[gmk]; pg = probs[gmk]
            dec_auroc = float(roc_auc_score(yg, pg)) if len(set(yg.tolist())) > 1 else None
            dec_f1 = float(f1_score(yg, (pg >= thr).astype(int), average="macro", zero_division=0))

            # Extra group-specific diagnostics
            nomatch_t1 = None
            lex_ctrl_win = None
            if gtag in ("ALL_120_DOCS", "mixed_familiar_novel_rules"):
                nm_m = gmk & (ufams == "no_match_default")
                if np.any(nm_m):
                    nm_ap = C22.compute_applicability_metrics_w22(Rmat[nm_m], Msk[nm_m], Gapp[nm_m])
                    nomatch_t1 = nm_ap["top1_tie_aware"]
            if gtag in ("ALL_120_DOCS", "paraphrase_lexical_controls"):
                lc_m = gmk & (sgroups == "paraphrase_lexical_controls")
                if np.any(lc_m):
                    # For u0: col 0 is semantic match, col 1 is high-overlap distractor; for u1: col 2 is semantic match, col 3 is high-overlap distractor
                    ws = []
                    for ri in np.where(lc_m)[0]:
                        if ufams[ri] == "lex_control_a":
                            s_p, s_d = Rmat[ri, 0], Rmat[ri, 1]
                        else:
                            s_p, s_d = Rmat[ri, 2], Rmat[ri, 3]
                        ws.append(1.0 if s_p > s_d else (0.5 if s_p == s_d else 0.0))
                    lex_ctrl_win = float(np.mean(ws))

            rows.append({
                "backbone": bkey, "panel_label": "SYNTHETIC_DIAGNOSTIC",
                "scenario_group": gtag, "source_train_dataset": src_ds, "arm_id": aid,
                "n_docs": int(len(set(doc_ids[gmk].tolist()))), "n_units": int(gmk.sum()),
                "exact_pos_match_frac": round(ex_pos_frac, 6),
                "dec_auroc": round(dec_auroc, 6) if dec_auroc is not None else None,
                "dec_macro_f1": round(dec_f1, 6),
                "no_match_default_top1": round(nomatch_t1, 6) if nomatch_t1 is not None else None,
                "lex_distractor_win_rate": round(lex_ctrl_win, 6) if lex_ctrl_win is not None else None,
                **ap,
            })

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w22_protocol.yaml"))
    ap.add_argument("--backbone", choices=["B1", "B2"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    shard_dir = WS / proto["runs_dir"] / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = WS / proto["repo_data_dir"]
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    if args.merge:
        cf_rows, fr_rows = [], []
        for bk in ("B1", "B2"):
            sp = shard_dir / f"e45_{bk}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                cf_rows.extend(d.get("counterfactuals", []))
                fr_rows.extend(d.get("fresh_panel", []))
        C22.write_csv(out_dir / "metrics/counterfactuals.csv", cf_rows)
        C22.write_csv(out_dir / "metrics/fresh_panel.csv", fr_rows)
        print(f"[W22 E4/E5 Merge] Wrote counterfactuals.csv ({len(cf_rows)} rows), fresh_panel.csv ({len(fr_rows)} rows)", flush=True)
        return

    assert args.backbone in ("B1", "B2")
    t0 = time.time()
    bkey = args.backbone
    pred_dir = out_dir / "predictions"
    fit_dir = WS / proto["runs_dir"] / "fitted_reg"
    feat_dir = WS / proto["runs_dir"] / "features"

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    reg_models_by_src: dict[str, dict[str, Any]] = {}
    for dname in ("quasileak", "privasis"):
        mp = fit_dir / f"{bkey}__{dname}__reg_models.pt"
        reg_models_by_src[dname] = torch.load(mp, map_location="cpu", weights_only=False)

    cf_rows: list[dict] = []
    # E4 Part A: Reused W21 counterfactuals on QuasiLeak and Privasis
    for dname in ("quasileak", "privasis"):
        print(f"[W22 E4-A/{bkey}/{dname}] Evaluating frozen REG models on reused W21 CF0/CF1/CF4/CF5/CF6...", flush=True)
        cf_rows.extend(run_e4_part_a_w21_cf(bkey, dname, proto, reg_models_by_src[dname], args.device, pred_dir))

    # Load extracted E4_HN + E5_Fresh features
    ext = torch.load(feat_dir / f"{bkey}__e4_hn_and_e5_fresh.pt", map_location="cpu", weights_only=False)
    prim_k = ext["compact_layers"].index(int(ext["primary_layer"]))
    hn_cases = C18.load_jsonl(out_dir / "manifests/cf_hard_neg.jsonl")
    fresh_docs = C18.load_jsonl(out_dir / "manifests/fresh_panel.jsonl")

    print(f"[W22 E4-B/{bkey}] Evaluating 60-case controlled CF2/CF3 hard-negative panel...", flush=True)
    cf_rows.extend(run_e4_part_b_hard_neg(bkey, proto, ext["e4_hn"], hn_cases, reg_models_by_src, prim_k, args.device, pred_dir))

    print(f"[W22 E5/{bkey}] Evaluating 120-doc SYNTHETIC_DIAGNOSTIC fresh panel...", flush=True)
    fr_rows = run_e5_fresh_panel(bkey, proto, ext["e5_fresh"], fresh_docs, reg_models_by_src, prim_k, args.device, pred_dir)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C22.write_json(shard_dir / f"e45_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "counterfactuals": cf_rows, "fresh_panel": fr_rows,
    })
    print(f"[W22 E4/E5/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | cf={len(cf_rows)} fresh={len(fr_rows)}", flush=True)


if __name__ == "__main__":
    main()
