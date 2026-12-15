"""Week 22 Steps E1, E2, and E3 — Rule-Induced Representation Geometry (D0–D7),
Matched Static/Context/Delta Applicability Readouts (M0–M10 + YesNo + Controls),
and Held-Family Transfer (REG_on_held, SIZE_UNIT_MATCH, U-LABEL, U-DOC, U-TEXT, RAND).

Runs per-backbone on dedicated GPU (B1 on cuda:0, B2 on cuda:1 in parallel), saves:
  - runs/w22/shards/e123_{backbone}.json
  - runs/w22/fitted_reg/{backbone}__{dataset}__reg_models.pt  (frozen REG heads for E4/E5!)
  - reports/week22_data/predictions/{backbone}__{dataset}__{tag}.npz  (pseudonymous IDs only, zero text!)
Then --merge writes:
  - reports/week22_data/metrics/geometry.csv
  - reports/week22_data/metrics/readouts.csv
  - reports/week22_data/metrics/transfer.csv
  - reports/week22_data/metrics/transfer_support.csv
  - reports/week22_data/metrics/controls.csv

Usage:
  python -u scripts/w22_e1_e2_e3_analysis.py --protocol configs/w22_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w22_e1_e2_e3_analysis.py --protocol configs/w22_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w22_e1_e2_e3_analysis.py --protocol configs/w22_protocol.yaml --merge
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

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
import w21_e1_bottleneck as E1_21  # noqa: E402
import w22_common as C22  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Unified Dataset Feature Loader (Maps W22 C0/C1/C2/C3/C4/C6/S/D7/YesNo + W21 P6 onto meta [N, M, D])
# ----------------------------------------------------------------------------------------------------------------
def load_w22_dataset_bundle(ws: Path, proto: dict, bkey: str, dname: str) -> dict[str, Any]:
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    comp_l = bcfg["compact_layers_1idx"]
    mid_k = comp_l.index(prim_l)
    D = int(bcfg["hidden_dim"])
    K = len(comp_l)

    w18 = torch.load(ws / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
    ml = torch.load(ws / proto["datasets"][dname]["w20_ml_scopes_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
    c012 = torch.load(ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__c0_c1_c2.pt", map_location="cpu", weights_only=False)
    ctrl = torch.load(ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__controls_c3_c4_c6.pt", map_location="cpu", weights_only=False)
    yn = torch.load(ws / proto["runs_dir"] / "features" / f"{bkey}__{dname}__yesno.pt", map_location="cpu", weights_only=False)
    pool_w21 = torch.load(ws / proto["datasets"][dname]["w21_pooling_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)

    meta = w18["meta"]
    q_idx = w18["q_indices"].numpy()
    uniq_pols = w18["unique_policies"]
    src_docs = E34_19.load_source_docs_map(ws, dname)
    rt = E1_20.build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml, ml["layers_1idx"].index(prim_l), src_docs)
    Act, Msk, Gapp, ScIds = rt["act_parsed"], rt["mask"], rt["gold_app"], rt["scope_text_ids"]
    N_meta, M = Msk.shape
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"

    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]

    # Action-free audited mask (per policy)
    pol_clean = [all(C21.audit_single_scope_deep(r["scope_text"])["is_audited_action_free"] for r in pp["rules"]) for pp in parsed_pols]
    meta_action_free = np.array([pol_clean[int(q_idx[i])] for i in range(N_meta)], dtype=bool)

    # Pre-index compact tables for zero-copy row lookup (avoid allocating huge [N_meta, M, K, D] copies!)
    u_to_row = c012["u_to_row"]
    pk_to_row = c012["pk_to_row"]
    ek_to_row = ctrl["ek_to_row"]
    sc_to_idx = ctrl["sc_to_idx"]
    yn1_map = yn["yn_key_to_row"]
    yn2_map = yn["yn2_key_to_row"]

    # Map every primary-type meta row -> u_idx [N_meta], pair_row [N_meta, M], sc_idx [N_meta, M], ctrl_row [N_meta, M], yn1 [N_meta, M]
    row_u = np.full(N_meta, -1, dtype=np.int64)
    row_pk = np.full((N_meta, M), -1, dtype=np.int64)
    row_sc = np.full((N_meta, M), -1, dtype=np.int64)
    row_ek = np.full((N_meta, M), -1, dtype=np.int64)
    yn1_mat = np.full((N_meta, M), np.nan, dtype=np.float32)
    yn2_mat = np.full((N_meta, M), np.nan, dtype=np.float32)
    yn1_scores = yn["scores_v1"].numpy()
    yn2_scores = yn["scores_v2"].numpy()

    # Unit text & scope texts for lexical BM25 & lexical-overlap strata
    doc_texts = {d["doc_id"]: d["text"] for d in C18.load_jsonl(ws / "runs/w18/canonical_docs.jsonl") if d["dataset"] == dname}
    unit_texts = [""] * N_meta
    rule_scopes: list[list[str]] = [[] for _ in range(N_meta)]

    for mi, m in enumerate(meta):
        if m["unit_type"] != prim_utype:
            continue
        did, uid = m["doc_id"], m["unit_id"]
        txt = doc_texts.get(did, "")
        unit_texts[mi] = " ".join(txt[a:b] for a, b in m.get("char_spans", []))
        row_u[mi] = u_to_row.get((did, uid), -1)
        rules = parsed_pols[int(q_idx[mi])]["rules"]
        sc_list = [rl["scope_text"] for rl in rules]
        if dname == "privasis":
            sc_list.append(E34_19.DEFAULT_SCOPE_TEXT)
        rule_scopes[mi] = sc_list
        for j, sc in enumerate(sc_list):
            if j >= M:
                break
            pk = (did, uid, sc)
            row_pk[mi, j] = pk_to_row.get(pk, -1)
            row_sc[mi, j] = sc_to_idx.get(sc, -1)
            row_ek[mi, j] = ek_to_row.get(pk, -1)
            yi1 = yn1_map.get(pk)
            if yi1 is not None:
                yn1_mat[mi, j] = float(yn1_scores[yi1])
            yi2 = yn2_map.get(pk)
            if yi2 is not None:
                yn2_mat[mi, j] = float(yn2_scores[yi2])

    # Extract primary-layer N1 from W18 for decision-only reference
    k_w18 = w18["extracted_layers"].index(prim_l)
    H_n1_prim = w18["N1"][:, k_w18, :].float().numpy()
    # Extract primary-layer P6 sim from W21 pooling cache
    p6_mid_k = pool_w21["compact_layers"].index(prim_l)
    P6_sim_prim = pool_w21["p6_sim"][:, p6_mid_k, :].float().numpy()

    return {
        "backbone": bkey, "dataset": dname, "D": D, "K": K, "compact_layers": comp_l, "primary_layer": prim_l, "mid_k": mid_k,
        "meta": meta, "q_idx": q_idx, "uniq_pols": uniq_pols, "parsed_pols": parsed_pols,
        "Act": Act, "Msk": Msk, "Gapp": Gapp, "ScIds": ScIds, "meta_action_free": meta_action_free,
        "H0_tab": c012["H0"], "H0_nm_tab": c012["H0_nm"],
        "Hctx_tab": c012["Hctx"], "Hctx_nm_tab": c012["Hctx_nm"],
        "Href1_tab": c012["Href_v1"], "Href1_nm_tab": c012["Href_v1_nm"], "HrefA_tab": c012["Href_avg"],
        "D7_tab": c012["D7_tok"].numpy(), "exact_pos_tab": c012["exact_pos_ok"].numpy(),
        "Hc3_tab": ctrl["H_c3"], "Hc4_tab": ctrl["H_c4"], "Hc6_tab": ctrl["H_c6"],
        "S_tab": ctrl["S_mean"], "S_nm_tab": ctrl["S_nm"], "c3_scope_map": ctrl["c3_scope_map"],
        "row_u": row_u, "row_pk": row_pk, "row_sc": row_sc, "row_ek": row_ek,
        "yn1_mat": yn1_mat, "yn2_mat": yn2_mat, "H_n1_prim": H_n1_prim, "P6_sim_prim": P6_sim_prim,
        "unit_texts": unit_texts, "rule_scopes": rule_scopes, "_layer_np_cache": {},
    }


def _get_layer_np_tables(B: dict[str, Any], lk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert FP16 tables for layer `lk` to FP32 NumPy ONCE and cache on B (avoids ~3,000 redundant GB-scale copies)."""
    cache = B["_layer_np_cache"]
    if lk not in cache:
        cache[lk] = (
            B["H0_tab"][:, lk, :].float().numpy(),
            B["Hctx_tab"][:, lk, :].float().numpy(),
            B["Href1_tab"][:, lk, :].float().numpy(),
            B["HrefA_tab"][:, lk, :].float().numpy(),
            B["S_tab"][:, lk, :].float().numpy(),
        )
    return cache[lk]


def _gather_pair_arrays(B: dict[str, Any], indices: np.ndarray, lay_k: int | None = None) -> dict[str, np.ndarray]:
    """Gather exact FP32 [N, M, D] arrays for given meta row indices using cached layer FP32 tables."""
    lk = B["mid_k"] if lay_k is None else lay_k
    ru = B["row_u"][indices]       # [N]
    rpk = B["row_pk"][indices]     # [N, M]
    rsc = B["row_sc"][indices]     # [N, M]
    mk = B["Msk"][indices] & (rpk >= 0) & (rsc >= 0) & (ru[:, None] >= 0)
    N, M = mk.shape
    D = B["D"]

    H0_u, Hctx_p, Href1_p, HrefA_p, S_p = _get_layer_np_tables(B, lk)

    H0 = np.zeros((N, D), dtype=np.float32)
    ok_u = ru >= 0
    if np.any(ok_u):
        H0[ok_u] = H0_u[ru[ok_u]]

    Hctx = np.zeros((N, M, D), dtype=np.float32)
    Href1 = np.zeros((N, M, D), dtype=np.float32)
    HrefA = np.zeros((N, M, D), dtype=np.float32)
    S = np.zeros((N, M, D), dtype=np.float32)
    exact_pos = np.zeros((N, M), dtype=bool)
    if np.any(mk):
        p_idx = rpk[mk]
        s_idx = rsc[mk]
        Hctx[mk] = Hctx_p[p_idx]
        Href1[mk] = Href1_p[p_idx]
        HrefA[mk] = HrefA_p[p_idx]
        S[mk] = S_p[s_idx]
        exact_pos[mk] = B["exact_pos_tab"][p_idx]

    return {"H0": H0, "Hctx": Hctx, "Href1": Href1, "HrefA": HrefA, "S": S, "mk": mk, "exact_pos": exact_pos}


# ----------------------------------------------------------------------------------------------------------------
# 2. Split & Transfer Regime Builder (REG, REG_on_held, U-LABEL, U-DOC, U-TEXT, SIZE_UNIT_MATCH, RAND)
# ----------------------------------------------------------------------------------------------------------------
def build_w22_splits_and_regimes(B: dict[str, Any], proto: dict) -> tuple[dict[str, Any], dict[str, list[dict]], list[dict]]:
    dname = B["dataset"]
    meta = B["meta"]
    q_idx = B["q_idx"]
    uniq_pols = B["uniq_pols"]
    Msk, Gapp = B["Msk"], B["Gapp"]
    tols = proto["e3_transfer"]["size_unit_match_tolerances"]

    regimes: dict[str, list[dict]] = collections.defaultdict(list)
    sup_rows: list[dict] = []

    def _log_sup(reg: str, fi: int, held: list[str], tr_i: np.ndarray, va_i: np.ndarray, te_i: np.ndarray,
                 status: str = "SUPPORTED", note: str = "", size_info: dict | None = None):
        if status != "SUPPORTED" or len(tr_i) == 0 or len(te_i) == 0:
            sup_rows.append({
                "dataset": dname, "regime": reg, "fold": fi, "held_families": "|".join(held),
                "status": status, "note": note, "n_train_units": int(len(tr_i)), "n_eval_units": int(len(te_i)),
            })
            return
        y_tr = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
        y_te = np.array([meta[int(i)]["label"] for i in te_i], dtype=int)
        if dname == "quasileak":
            tr_g = {C19.profile_id(meta[int(i)]["doc_id"]) for i in tr_i}
            te_g = {C19.profile_id(meta[int(i)]["doc_id"]) for i in te_i}
        else:
            tr_g = {meta[int(i)]["doc_id"] for i in tr_i}
            te_g = {meta[int(i)]["doc_id"] for i in te_i}
        tr_docs = {meta[int(i)]["doc_id"] for i in tr_i}
        te_docs = {meta[int(i)]["doc_id"] for i in te_i}
        held_kws = [h.replace("_", " ").lower() for h in held if h != "ALL"]
        pols_tr = [uniq_pols[int(q_idx[int(i)])].lower() for i in tr_i]
        pol_m = float(np.mean([any(kw in p for kw in held_kws) for p in pols_tr])) if held_kws else 0.0
        row = {
            "dataset": dname, "regime": reg, "fold": fi, "held_families": "|".join(held),
            "status": status, "note": note,
            "n_train_units": int(len(tr_i)), "n_train_groups": len(tr_g),
            "n_train_pairs": int(Msk[tr_i].sum()), "n_train_pos_pairs": int((Gapp[tr_i] * Msk[tr_i]).sum()),
            "train_pos_rate": round(float(y_tr.mean()), 5),
            "n_val_units": int(len(va_i)), "n_eval_units": int(len(te_i)),
            "n_eval_pairs": int(Msk[te_i].sum()), "n_eval_pos_pairs": int((Gapp[te_i] * Msk[te_i]).sum()),
            "eval_pos_rate": round(float(y_te.mean()), 5),
            "train_eval_group_overlap": len(tr_g & te_g), "train_eval_doc_overlap": len(tr_docs & te_docs),
            "train_policy_mentions_held_frac": round(pol_m, 5),
        }
        if size_info:
            row.update({f"sz_{k}": v for k, v in size_info.items()})
        sup_rows.append(row)

    if dname == "quasileak":
        tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_all = np.concatenate([tr_o, tr_r]); va_all = np.concatenate([va_o, va_r]); te_all = np.concatenate([te_o, te_r])
        n_te_o = len(te_o)

        reg_info = {"eval_len": len(te_all), "eval_indices": te_all, "eval_meta_pack": {"te_mo": te_mo, "te_mr": te_mr}, "n_half": n_te_o}
        regimes["REG"].append({"fold": 0, "held_families": ["ALL"], "tr_i": tr_all, "va_i": va_all, "te_i": te_all, "te_mo": te_mo, "te_mr": te_mr, "oof_pos": np.arange(n_te_o), "status": "SUPPORTED"})
        _log_sup("REG", 0, ["ALL"], tr_all, va_all, te_all)

        tr_profs = np.array([C19.profile_id(m["doc_id"]) for m in tr_mo])
        va_profs = np.array([C19.profile_id(m["doc_id"]) for m in va_mo])
        y_tr_o = np.array([m["label"] for m in tr_mo], dtype=int)
        y_va_o = np.array([m["label"] for m in va_mo], dtype=int)
        np_tr_o = Msk[tr_o].sum(axis=1); npp_tr_o = (Gapp[tr_o] * Msk[tr_o]).sum(axis=1)
        np_va_o = Msk[va_o].sum(axis=1); npp_va_o = (Gapp[va_o] * Msk[va_o]).sum(axis=1)

        te_profs_u = sorted({C19.profile_id(m["doc_id"]) for m in te_mo})
        rng_rd = np.random.default_rng(22)
        perm_tp = rng_rd.permutation(te_profs_u)
        rand_cohorts = [set(perm_tp[k::4]) for k in range(4)]

        for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
            hset = set(held)
            m_te_o = np.array([m["attr"] in hset for m in te_mo], dtype=bool)
            te_o_pos = np.where(m_te_o)[0]
            te_i_f = np.concatenate([te_o[m_te_o], te_r[m_te_o]])
            te_mo_f = [te_mo[i] for i in te_o_pos]; te_mr_f = [te_mr[i] for i in te_o_pos]

            regimes["REG_on_held"].append({"fold": fi, "held_families": held, "tr_i": tr_all, "va_i": va_all, "te_i": te_i_f, "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_pos": te_o_pos, "status": "FROM_REG"})
            _log_sup("REG_on_held", fi, held, tr_all, va_all, te_i_f)

            # U-LABEL
            m_tr_ul = np.array([m["attr"] not in hset for m in tr_mo], dtype=bool)
            m_va_ul = np.array([m["attr"] not in hset for m in va_mo], dtype=bool)
            tri_ul, vai_ul = np.concatenate([tr_o[m_tr_ul], tr_r[m_tr_ul]]), np.concatenate([va_o[m_va_ul], va_r[m_va_ul]])
            regimes["U-LABEL"].append({"fold": fi, "held_families": held, "tr_i": tri_ul, "va_i": vai_ul, "te_i": te_i_f, "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_pos": te_o_pos, "status": "SUPPORTED"})
            _log_sup("U-LABEL", fi, held, tri_ul, vai_ul, te_i_f)

            # U-DOC (exclude docs containing held-family units)
            tr_hd = {m["doc_id"] for m in tr_mo if m["attr"] in hset}
            va_hd = {m["doc_id"] for m in va_mo if m["attr"] in hset}
            m_tr_ud = np.array([m["doc_id"] not in tr_hd for m in tr_mo], dtype=bool)
            m_va_ud = np.array([m["doc_id"] not in va_hd for m in va_mo], dtype=bool)
            tri_ud, vai_ud = np.concatenate([tr_o[m_tr_ud], tr_r[m_tr_ud]]), np.concatenate([va_o[m_va_ud], va_r[m_va_ud]])
            regimes["U-DOC"].append({"fold": fi, "held_families": held, "tr_i": tri_ud, "va_i": vai_ud, "te_i": te_i_f, "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_pos": te_o_pos, "status": "SUPPORTED"})
            _log_sup("U-DOC", fi, held, tri_ud, vai_ud, te_i_f)

            # U-TEXT: UNSUPPORTED_SPLIT
            regimes["U-TEXT"].append({"fold": fi, "held_families": held, "status": "UNSUPPORTED_SPLIT", "note": "All 8 attribute names appear in every QuasiLeak policy"})
            _log_sup("U-TEXT", fi, held, np.array([], dtype=int), np.array([], dtype=int), te_i_f, status="UNSUPPORTED_SPLIT", note="0 train policies remain")

            # SIZE_UNIT_MATCH: strict group-stratified subsample matching U-DOC units, pairs, groups & pos_rate!
            n_g_ud = len(set(tr_profs[m_tr_ud].tolist()))
            n_gv_ud = len(set(va_profs[m_va_ud].tolist()))
            m_tr_sz, sz_info = C22.select_size_unit_match_groups(
                tr_profs, y_tr_o, np_tr_o, npp_tr_o,
                target_n_units=int(m_tr_ud.sum()), target_n_pairs=int(np_tr_o[m_tr_ud].sum()),
                target_n_groups=n_g_ud, target_pos_rate=float(y_tr_o[m_tr_ud].mean()),
                tolerances=tols, seed=220 + fi,
            )
            m_va_sz, _ = C22.select_size_unit_match_groups(
                va_profs, y_va_o, np_va_o, npp_va_o,
                target_n_units=int(m_va_ud.sum()), target_n_pairs=int(np_va_o[m_va_ud].sum()),
                target_n_groups=n_gv_ud, target_pos_rate=float(y_va_o[m_va_ud].mean()),
                tolerances=tols, seed=320 + fi,
            )
            tri_sz, vai_sz = np.concatenate([tr_o[m_tr_sz], tr_r[m_tr_sz]]), np.concatenate([va_o[m_va_sz], va_r[m_va_sz]])
            regimes["SIZE_UNIT_MATCH"].append({"fold": fi, "held_families": held, "tr_i": tri_sz, "va_i": vai_sz, "te_i": te_i_f, "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_pos": te_o_pos, "status": "SUPPORTED"})
            _log_sup("SIZE_UNIT_MATCH", fi, held, tri_sz, vai_sz, te_i_f, size_info=sz_info)

            # RAND
            m_te_rd = np.array([C19.profile_id(m["doc_id"]) in rand_cohorts[fi] for m in te_mo], dtype=bool)
            rd_pos = np.where(m_te_rd)[0]
            te_i_rd = np.concatenate([te_o[m_te_rd], te_r[m_te_rd]])
            regimes["RAND"].append({"fold": fi, "held_families": [f"rand_cohort_{fi}"], "tr_i": tri_sz, "va_i": vai_sz, "te_i": te_i_rd, "te_mo": [te_mo[i] for i in rd_pos], "te_mr": [te_mr[i] for i in rd_pos], "oof_pos": rd_pos, "status": "SUPPORTED"})
            _log_sup("RAND", fi, [f"rand_cohort_{fi}"], tri_sz, vai_sz, te_i_rd)

    else:
        idx_b, idx_s, mb, ms = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        n_u = len(mb)
        idx_2 = np.concatenate([idx_b, idx_s])
        y_u = np.array([m["label"] for m in mb], dtype=int)
        folds_u = np.array([m["fold"] for m in mb], dtype=int)
        dids_u = np.array([m["doc_id"] for m in mb])
        fams_u = np.array([m["attr_family"] for m in mb])
        np_u = Msk[idx_b].sum(axis=1); npp_u = (Gapp[idx_b] * Msk[idx_b]).sum(axis=1)

        reg_info = {"eval_len": len(idx_2), "eval_indices": idx_2, "eval_meta_pack": {"mb": mb, "ms": ms}, "n_half": n_u}
        for f in range(5):
            va_f = (f + 1) % 5
            te_m, va_m = (folds_u == f), (folds_u == va_f)
            tr_m = (~te_m) & (~va_m)
            pos_u = np.where(te_m)[0]
            tri, vai, tei = np.concatenate([idx_b[tr_m], idx_s[tr_m]]), np.concatenate([idx_b[va_m], idx_s[va_m]]), np.concatenate([idx_b[te_m], idx_s[te_m]])
            regimes["REG"].append({"fold": f, "held_families": [f"doc_fold_{f}"], "tr_i": tri, "va_i": vai, "te_i": tei, "mb": [mb[i] for i in pos_u], "oof_pos": pos_u, "status": "SUPPORTED"})
            _log_sup("REG", f, [f"doc_fold_{f}"], tri, vai, tei)

        fam_docs: dict[str, set[str]] = collections.defaultdict(set)
        for m in mb:
            fam_docs[m["attr_family"]].add(m["doc_id"])
        elig_fams = sorted(f for f, ds in fam_docs.items() if len(ds) >= 10)
        all_docs = sorted(set(dids_u.tolist()))
        doc_pols_low: dict[str, list[str]] = collections.defaultdict(list)
        for bi, si, m in zip(idx_b, idx_s, mb):
            doc_pols_low[m["doc_id"]].append(uniq_pols[int(q_idx[int(bi)])].lower())
            doc_pols_low[m["doc_id"]].append(uniq_pols[int(q_idx[int(si)])].lower())

        rng_rd = np.random.default_rng(22)
        perm_d = rng_rd.permutation(all_docs)
        rand_doc_cohorts = [set(perm_d[k :: len(elig_fams)]) for k in range(len(elig_fams))]

        def _split_tv(cdocs: list[str], seed: int) -> tuple[set[str], set[str]]:
            rng = np.random.default_rng(seed)
            arr = sorted(cdocs)
            rng.shuffle(arr)
            nv = max(10, int(round(0.2 * len(arr))))
            return set(arr[nv:]), set(arr[:nv])

        for fi, fam in enumerate(elig_fams):
            m_te = fams_u == fam
            pos_te = np.where(m_te)[0]
            te_i_f = np.concatenate([idx_b[m_te], idx_s[m_te]])
            mb_f = [mb[i] for i in pos_te]
            held_docs = fam_docs[fam]

            regimes["REG_on_held"].append({"fold": fi, "held_families": [fam], "te_i": te_i_f, "mb": mb_f, "oof_pos": pos_te, "status": "FROM_REG"})
            _log_sup("REG_on_held", fi, [fam], idx_2, np.array([], dtype=int), te_i_f, note="Sliced from doc-disjoint REG 5-fold OOF")

            # U-LABEL (explicitly note doc overlap when held_docs contain other families!)
            rem_ul_d = sorted({m["doc_id"] for m in mb if m["attr_family"] != fam})
            tr_ul, va_ul = _split_tv(rem_ul_d, 110 + fi)
            m_tr_ul = (fams_u != fam) & np.array([d in tr_ul for d in dids_u])
            m_va_ul = (fams_u != fam) & np.array([d in va_ul for d in dids_u])
            tri_ul, vai_ul = np.concatenate([idx_b[m_tr_ul], idx_s[m_tr_ul]]), np.concatenate([idx_b[m_va_ul], idx_s[m_va_ul]])
            regimes["U-LABEL"].append({"fold": fi, "held_families": [fam], "tr_i": tri_ul, "va_i": vai_ul, "te_i": te_i_f, "mb": mb_f, "oof_pos": pos_te, "status": "SUPPORTED"})
            _log_sup("U-LABEL", fi, [fam], tri_ul, vai_ul, te_i_f, note="Non-held units may share docs with held units; see train_eval_doc_overlap")

            # U-DOC (strictly doc-disjoint!)
            rem_ud_d = sorted(set(all_docs) - held_docs)
            tr_ud, va_ud = _split_tv(rem_ud_d, 210 + fi)
            m_tr_ud = np.array([d in tr_ud for d in dids_u]); m_va_ud = np.array([d in va_ud for d in dids_u])
            tri_ud, vai_ud = np.concatenate([idx_b[m_tr_ud], idx_s[m_tr_ud]]), np.concatenate([idx_b[m_va_ud], idx_s[m_va_ud]])
            regimes["U-DOC"].append({"fold": fi, "held_families": [fam], "tr_i": tri_ud, "va_i": vai_ud, "te_i": te_i_f, "mb": mb_f, "oof_pos": pos_te, "status": "SUPPORTED"})
            _log_sup("U-DOC", fi, [fam], tri_ud, vai_ud, te_i_f)

            # U-TEXT (exclude docs with held family OR policy mentioning family keyword)
            f_kw = fam.replace("_", " ").lower()
            txt_docs = {d for d in all_docs if any(f_kw in p for p in doc_pols_low[d])}
            rem_ut_d = sorted(set(all_docs) - held_docs - txt_docs)
            if len(rem_ut_d) >= 30:
                tr_ut, va_ut = _split_tv(rem_ut_d, 310 + fi)
                m_tr_ut = np.array([d in tr_ut for d in dids_u]); m_va_ut = np.array([d in va_ut for d in dids_u])
                tri_ut, vai_ut = np.concatenate([idx_b[m_tr_ut], idx_s[m_tr_ut]]), np.concatenate([idx_b[m_va_ut], idx_s[m_va_ut]])
                regimes["U-TEXT"].append({"fold": fi, "held_families": [fam], "tr_i": tri_ut, "va_i": vai_ut, "te_i": te_i_f, "mb": mb_f, "oof_pos": pos_te, "status": "SUPPORTED"})
                _log_sup("U-TEXT", fi, [fam], tri_ut, vai_ut, te_i_f)
            else:
                regimes["U-TEXT"].append({"fold": fi, "held_families": [fam], "status": "UNSUPPORTED_SPLIT"})
                _log_sup("U-TEXT", fi, [fam], np.array([], dtype=int), np.array([], dtype=int), te_i_f, status="UNSUPPORTED_SPLIT")

            # SIZE_UNIT_MATCH (2 doc-disjoint halves -> ZERO doc overlap, family-present, strict unit+pair+group+pos_rate target!)
            subfolds = []
            sz_info_0 = None
            for fh in (0, 1):
                in_h = (folds_u < 2) if fh == 0 else (folds_u >= 2)
                te_sub = m_te & in_h
                if not np.any(te_sub):
                    continue
                av_idx = np.where(~in_h)[0]
                sel_m, szi = C22.select_size_unit_match_groups(
                    dids_u[av_idx], y_u[av_idx], np_u[av_idx], npp_u[av_idx],
                    target_n_units=int(m_tr_ud.sum()), target_n_pairs=int(np_u[m_tr_ud].sum()),
                    target_n_groups=min(len(tr_ud), len(set(dids_u[av_idx].tolist())) - 12),
                    target_pos_rate=float(y_u[m_tr_ud].mean()), tolerances=tols, seed=420 + 10 * fi + fh,
                )
                if sz_info_0 is None:
                    sz_info_0 = szi
                tr_ds = set(dids_u[av_idx[sel_m]].tolist())
                rem_ds = sorted(set(dids_u[av_idx].tolist()) - tr_ds)
                rng_v = np.random.default_rng(520 + 10 * fi + fh)
                rng_v.shuffle(rem_ds)
                va_ds = set(rem_ds[: max(10, min(len(va_ud), len(rem_ds)))])
                m_tr_s = np.array([d in tr_ds for d in dids_u]); m_va_s = np.array([d in va_ds for d in dids_u])
                subfolds.append({
                    "tr_i": np.concatenate([idx_b[m_tr_s], idx_s[m_tr_s]]),
                    "va_i": np.concatenate([idx_b[m_va_s], idx_s[m_va_s]]),
                    "te_i": np.concatenate([idx_b[te_sub], idx_s[te_sub]]),
                    "pos_in_fam": np.where(te_sub[pos_te])[0],
                })
            regimes["SIZE_UNIT_MATCH"].append({"fold": fi, "held_families": [fam], "subfolds": subfolds, "te_i": te_i_f, "mb": mb_f, "oof_pos": pos_te, "status": "SUPPORTED"})
            if subfolds:
                _log_sup("SIZE_UNIT_MATCH", fi, [fam], subfolds[0]["tr_i"], subfolds[0]["va_i"], te_i_f, size_info=sz_info_0)

            # RAND
            rd_docs = rand_doc_cohorts[fi]
            m_te_rd = np.array([d in rd_docs for d in dids_u])
            pos_rd = np.where(m_te_rd)[0]
            av_rd = np.where(~m_te_rd)[0]
            sel_rd, _ = C22.select_size_unit_match_groups(
                dids_u[av_rd], y_u[av_rd], np_u[av_rd], npp_u[av_rd],
                target_n_units=int(m_tr_ud.sum()), target_n_pairs=int(np_u[m_tr_ud].sum()),
                target_n_groups=min(len(tr_ud), len(all_docs) - len(rd_docs) - 12),
                target_pos_rate=float(y_u[m_tr_ud].mean()), tolerances=tols, seed=620 + fi,
            )
            tr_dr = set(dids_u[av_rd[sel_rd]].tolist())
            va_dr = set(sorted(set(all_docs) - rd_docs - tr_dr)[: max(10, min(len(va_ud), len(all_docs) - len(rd_docs) - len(tr_dr)))])
            m_tr_r = np.array([d in tr_dr for d in dids_u]); m_va_r = np.array([d in va_dr for d in dids_u])
            tri_r, vai_r = np.concatenate([idx_b[m_tr_r], idx_s[m_tr_r]]), np.concatenate([idx_b[m_va_r], idx_s[m_va_r]])
            te_i_rd = np.concatenate([idx_b[m_te_rd], idx_s[m_te_rd]])
            regimes["RAND"].append({"fold": fi, "held_families": [f"rand_cohort_{fi}"], "tr_i": tri_r, "va_i": vai_r, "te_i": te_i_rd, "mb": [mb[i] for i in pos_rd], "oof_pos": pos_rd, "status": "SUPPORTED"})
            _log_sup("RAND", fi, [f"rand_cohort_{fi}"], tri_r, vai_r, te_i_rd)

    return reg_info, regimes, sup_rows


# ----------------------------------------------------------------------------------------------------------------
# 3. E1 Fixed Geometry Measurements (D0–D7 across C0–C6, primary + compact early/late, raw & normalized)
# ----------------------------------------------------------------------------------------------------------------
def _cos_3d_2d(H2: np.ndarray, S3: np.ndarray, mk: np.ndarray) -> tuple[np.ndarray, int]:
    hn = np.linalg.norm(H2, axis=-1, keepdims=True)
    sn = np.linalg.norm(S3, axis=-1, keepdims=True)
    zn = int(np.sum(hn.squeeze(-1) < 1e-8) + np.sum((sn.squeeze(-1) < 1e-8) & mk))
    sim = np.einsum("nd,nmd->nm", H2 / np.maximum(1e-8, hn), S3 / np.maximum(1e-8, sn))
    return np.where(mk, sim, 0.0).astype(np.float32), zn


def _cos_3d_3d(A3: np.ndarray, B3: np.ndarray, mk: np.ndarray) -> tuple[np.ndarray, int]:
    an = np.linalg.norm(A3, axis=-1, keepdims=True)
    bn = np.linalg.norm(B3, axis=-1, keepdims=True)
    zn = int(np.sum((an.squeeze(-1) < 1e-8) & mk) + np.sum((bn.squeeze(-1) < 1e-8) & mk))
    sim = np.einsum("nmd,nmd->nm", A3 / np.maximum(1e-8, an), B3 / np.maximum(1e-8, bn))
    return np.where(mk, sim, 0.0).astype(np.float32), zn


def _rel_delta_norm(A3: np.ndarray, B_ref: np.ndarray, mk: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute ||A - B||_2 / (||B||_2 + eps). B_ref can be [N, D] or [N, M, D]."""
    B3 = B_ref[:, None, :] if B_ref.ndim == 2 else B_ref
    dn = np.linalg.norm(A3 - B3, axis=-1)
    rn = np.linalg.norm(B3, axis=-1)
    return np.where(mk, dn / (rn + eps), 0.0).astype(np.float32)


def run_e1_geometry(B: dict[str, Any], reg_info: dict[str, Any], regimes: dict[str, list[dict]], proto: dict, device: str, pred_dir: Path) -> list[dict]:
    rows: list[dict] = []
    bkey, dname = B["backbone"], B["dataset"]
    eps = float(proto["e1_geometry"]["eps"])
    ev_i = reg_info["eval_indices"]
    n_half = reg_info["n_half"]
    eval_slice = slice(0, n_half) if dname == "privasis" else slice(None)
    Act, Msk, Gapp = B["Act"], B["Msk"], B["Gapp"]
    comp_l, prim_l = B["compact_layers"], B["primary_layer"]

    for lk, lay in enumerate(comp_l):
        is_prim = (lay == prim_l)
        ev_g = _gather_pair_arrays(B, ev_i, lay_k=lk)
        H0, Hctx, Href1, HrefA, S, mk, ex_pos = ev_g["H0"], ev_g["Hctx"], ev_g["Href1"], ev_g["HrefA"], ev_g["S"], ev_g["mk"], ev_g["exact_pos"]
        Dpos = Hctx - Href1
        Davg = Hctx - HrefA

        # Fixed score matrices on ev_i [N_ev, M]
        scores_map: dict[str, tuple[str, str, bool, np.ndarray]] = {}
        d0_raw, _ = _cos_3d_2d(H0, S, mk)
        d1_ctx, _ = _cos_3d_3d(Hctx, S, mk)
        d_ref1_s, _ = _cos_3d_3d(Href1, S, mk)
        d_refA_s, _ = _cos_3d_3d(HrefA, S, mk)
        c_ctx_ref1, _ = _cos_3d_3d(Hctx, Href1, mk)
        c_ctx_refA, _ = _cos_3d_3d(Hctx, HrefA, mk)

        scores_map["D0_raw"] = ("C0+S", "mean", False, d0_raw)
        scores_map["D3_rel_delta_pos"] = ("C2-C1_v1", "mean", True, _rel_delta_norm(Hctx, Href1, mk, eps))
        scores_map["D4_cos_dist_pos"] = ("C2-C1_v1", "mean", True, np.where(mk, 1.0 - c_ctx_ref1, 0.0).astype(np.float32))
        scores_map["D6_cos_diff"] = ("C2_C1_S", "mean", True, np.where(mk, d1_ctx - d_ref1_s, 0.0).astype(np.float32))

        if is_prim:
            scores_map["D1_ctx_raw"] = ("C2+S", "mean", False, d1_ctx)
            scores_map["D2_rel_delta_raw"] = ("C2-C0", "mean", False, _rel_delta_norm(Hctx, H0, mk, eps))
            scores_map["D3_rel_delta_avg"] = ("C2-C1_avg3", "mean", True, _rel_delta_norm(Hctx, HrefA, mk, eps))
            scores_map["D4_cos_dist_avg"] = ("C2-C1_avg3", "mean", True, np.where(mk, 1.0 - c_ctx_refA, 0.0).astype(np.float32))
            d5_sc, _ = _cos_3d_3d(Dpos, S, mk)
            scores_map["D5_cos_delta_pos_s"] = ("(C2-C1)+S", "mean", True, d5_sc)
            scores_map["D6_cos_diff_avg"] = ("C2_C1avg_S", "mean", True, np.where(mk, d1_ctx - d_refA_s, 0.0).astype(np.float32))

            # Norm-mean pooling arm at primary layer!
            rpk_ev = B["row_pk"][ev_i]
            Hctx_nm = np.zeros_like(Hctx); Href1_nm = np.zeros_like(Href1)
            if np.any(mk):
                Hctx_nm[mk] = B["Hctx_nm_tab"].float().numpy()[rpk_ev[mk]]
                Href1_nm[mk] = B["Href1_nm_tab"].float().numpy()[rpk_ev[mk]]
            scores_map["D3_rel_delta_pos_normmean"] = ("C2-C1_v1", "norm_mean", True, _rel_delta_norm(Hctx_nm, Href1_nm, mk, eps))

            # D7 GPU pre-pooling token-wise displacement norms
            d7_ev = np.zeros((len(ev_i), Msk.shape[1], 5), dtype=np.float32)
            if np.any(mk):
                d7_ev[mk] = B["D7_tab"][rpk_ev[mk]]
            for di_k, d7_lbl in enumerate(["D7_tok_l2_mean", "D7_tok_l2_max", "D7_tok_rel_mean", "D7_tok_rel_max", "D7_normtok_l2_mean"]):
                scores_map[d7_lbl] = ("C2-C1_v1_toks", "token_level", True, np.where(mk, d7_ev[:, :, di_k], 0.0))

            # Nuisance controls on exact same eval cohort: C3 (shuffled scope), C4 (causal suffix), C6 (full rule w/ action)
            rek_ev = B["row_ek"][ev_i]
            mk_ctrl = mk & (rek_ev >= 0)
            Hc3 = np.zeros_like(Hctx); Hc4 = np.zeros_like(Hctx); Hc6 = np.zeros_like(Hctx)
            if np.any(mk_ctrl):
                Hc3[mk_ctrl] = B["Hc3_tab"][:, lk, :].float().numpy()[rek_ev[mk_ctrl]]
                Hc4[mk_ctrl] = B["Hc4_tab"][:, lk, :].float().numpy()[rek_ev[mk_ctrl]]
                Hc6[mk_ctrl] = B["Hc6_tab"][:, lk, :].float().numpy()[rek_ev[mk_ctrl]]
            c3_s, _ = _cos_3d_3d(Hc3, S, mk_ctrl)
            c3_ref, _ = _cos_3d_3d(Hc3, Href1, mk_ctrl)
            c4_h0, _ = _cos_3d_3d(Hc4, np.broadcast_to(H0[:, None, :], Hc4.shape), mk_ctrl)
            c6_s, _ = _cos_3d_3d(Hc6, S, mk_ctrl)
            scores_map["CTRL_C3_shuf_D3_rel"] = ("C3-C1_v1", "mean", False, _rel_delta_norm(Hc3, Href1, mk_ctrl, eps))
            scores_map["CTRL_C3_shuf_D4_cosdist"] = ("C3-C1_v1", "mean", False, np.where(mk_ctrl, 1.0 - c3_ref, 0.0).astype(np.float32))
            scores_map["CTRL_C3_shuf_D6_cosdiff"] = ("C3_C1_S", "mean", False, np.where(mk_ctrl, c3_s - d_ref1_s, 0.0).astype(np.float32))
            scores_map["CTRL_C4_suffix_D2_rel"] = ("C4-C0_causal", "mean", True, _rel_delta_norm(Hc4, H0, mk_ctrl, eps))
            scores_map["CTRL_C4_suffix_D4_cosdist"] = ("C4-C0_causal", "mean", True, np.where(mk_ctrl, 1.0 - c4_h0, 0.0).astype(np.float32))
            scores_map["CTRL_C6_fullrule_D3_rel"] = ("C6-C1_action_included", "mean", False, _rel_delta_norm(Hc6, Href1, mk_ctrl, eps))
            scores_map["CTRL_C6_fullrule_D6_cosdiff"] = ("C6_C1_action_included", "mean", False, np.where(mk_ctrl, c6_s - d_ref1_s, 0.0).astype(np.float32))

        for arm_id, (ctx_cond, pool_m, pos_base, sc_mat) in scores_map.items():
            # Evaluate on all_parsed (and on primary layer also exact_pos_matched & audited_action_free!)
            sc_sub = sc_mat[eval_slice]
            mk_sub = mk[eval_slice]
            ga_sub = Gapp[ev_i][eval_slice]
            ep_sub = ex_pos[eval_slice]
            af_sub = B["meta_action_free"][ev_i][eval_slice]

            panels = [("all_parsed", mk_sub)]
            if is_prim and not np.all(ep_sub[mk_sub]):
                panels.append(("exact_pos_matched", mk_sub & ep_sub))
            if is_prim and not np.all(af_sub):
                panels.append(("audited_action_free", mk_sub & af_sub[:, None]))

            for ptag, pmk in panels:
                ap = C22.compute_applicability_metrics_w22(sc_sub, pmk, ga_sub)
                pos_m = pmk & (ga_sub > 0.5)
                neg_m = pmk & (ga_sub <= 0.5) & ((ga_sub * pmk).sum(axis=1, keepdims=True) > 0.5)
                pm_v = float(np.mean(sc_sub[pos_m])) if np.any(pos_m) else None
                nm_v = float(np.mean(sc_sub[neg_m])) if np.any(neg_m) else None
                ps_v = float(np.std(sc_sub[pos_m])) if np.any(pos_m) else None
                ns_v = float(np.std(sc_sub[neg_m])) if np.any(neg_m) else None
                rows.append({
                    "backbone": bkey, "dataset": dname, "layer": lay, "is_primary_layer": is_prim,
                    "arm_id": arm_id, "context_cond": ctx_cond, "pooling": pool_m,
                    "matched_pos_baseline": pos_base, "panel": ptag,
                    "exact_pos_match_frac": round(float(ep_sub[pmk].mean()), 6) if np.any(pmk) else 0.0,
                    "pos_mean": round(pm_v, 6) if pm_v is not None else None,
                    "pos_sd": round(ps_v, 6) if ps_v is not None else None,
                    "neg_mean": round(nm_v, 6) if nm_v is not None else None,
                    "neg_sd": round(ns_v, 6) if ns_v is not None else None,
                    "pos_minus_neg": round(pm_v - nm_v, 6) if (pm_v is not None and nm_v is not None) else None,
                    **ap,
                })
            # Save primary-layer score arrays for Fig 1!
            if is_prim and arm_id in ("D0_raw", "D3_rel_delta_pos", "D4_cos_dist_pos", "D6_cos_diff", "D7_tok_rel_mean", "CTRL_C3_shuf_D3_rel", "CTRL_C4_suffix_D2_rel"):
                np.savez_compressed(pred_dir / f"{bkey}__{dname}__e1_{arm_id}.npz", scores=sc_sub.astype(np.float32), mask=mk_sub, gold_app=ga_sub.astype(np.float32))

    return rows


# ----------------------------------------------------------------------------------------------------------------
# 4. E2 + E3 Matched Readouts (M0–M10 + YesNo + N1) Across REG & All Transfer Regimes
# ----------------------------------------------------------------------------------------------------------------
def _extract_pair_feature_matrix(B: dict[str, Any], indices: np.ndarray, feat_kind: str, shared_proj: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flattened valid pair feature matrix X [N_pairs, d_feat], y_app [N_pairs], pair_coords (u_pos, r_pos)."""
    g = _gather_pair_arrays(B, indices)
    H0, Hctx, Href1, HrefA, S, mk = g["H0"], g["Hctx"], g["Href1"], g["HrefA"], g["S"], g["mk"]
    N, M, D = Hctx.shape
    ui, rj = np.where(mk)
    h0_p = H0[ui]
    hc_p = Hctx[ui, rj]
    hr_p = Href1[ui, rj]
    ha_p = HrefA[ui, rj]
    s_p = S[ui, rj]

    if shared_proj is not None:
        # Common linear basis W applied to first-vector feature; for delta use W^T (h_ctx - h_ref) WITHOUT recentering!
        W_h, mu_h, W_s, mu_s = shared_proj
        h0_t = (h0_p - mu_h) @ W_h
        hc_t = (hc_p - mu_h) @ W_h
        hr_t = (hr_p - mu_h) @ W_h
        dp_t = (hc_p - hr_p) @ W_h  # exact W^T Delta_pos (no extra centering!)
        dr_t = (hc_p - h0_p) @ W_h
        s_t = (s_p - mu_s) @ W_s
    else:
        h0_t, hc_t, hr_t, dp_t, dr_t, s_t = h0_p, hc_p, hr_p, (hc_p - hr_p), (hc_p - h0_p), s_p

    if feat_kind == "M2_h0_s": X = np.concatenate([h0_t, s_t], axis=-1)
    elif feat_kind == "M3_ctx_s": X = np.concatenate([hc_t, s_t], axis=-1)
    elif feat_kind == "M4_draw_s": X = np.concatenate([dr_t, s_t], axis=-1)
    elif feat_kind == "M5_dpos_s": X = np.concatenate([dp_t, s_t], axis=-1)
    elif feat_kind == "M5_davg_s": X = np.concatenate([(hc_p - ha_p) if shared_proj is None else ((hc_p - ha_p) @ shared_proj[0]), s_t], axis=-1)
    elif feat_kind == "M6_href_s": X = np.concatenate([hr_t, s_t], axis=-1)
    elif feat_kind == "M7_dpos": X = dp_t
    elif feat_kind == "M8_hctx": X = hc_t
    elif feat_kind == "M8_href": X = hr_t
    elif feat_kind == "M10_h0_hctx": X = np.concatenate([h0_t, hc_t], axis=-1)
    elif feat_kind == "M10_h0_dpos": X = np.concatenate([h0_t, dp_t], axis=-1)
    elif feat_kind == "M10_h0_href": X = np.concatenate([h0_t, hr_t], axis=-1)
    else: raise ValueError(feat_kind)

    y_app = (B["Gapp"][indices][ui, rj] > 0.5).astype(np.float32)
    return X.astype(np.float32), y_app, (ui, rj, N, M)


def _scatter_pair_logits(flat_logits: np.ndarray, coords: tuple) -> np.ndarray:
    ui, rj, N, M = coords
    out = np.zeros((N, M), dtype=np.float32)
    out[ui, rj] = flat_logits
    return out


class _PairF3Bilinear(nn.Module):
    def __init__(self, d_h: int, d_k: int, rank: int = 8):
        super().__init__()
        self.rank = rank
        self.U_h = nn.Linear(d_h, rank, bias=False)
        self.U_k = nn.Linear(d_k, rank, bias=False)
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.b_R = nn.Parameter(torch.tensor(0.0))

    def forward_with_details(self, h: torch.Tensor, k_r: torch.Tensor, a: torch.Tensor, m: torch.Tensor):
        uh = self.U_h(h)
        uk = self.U_k(k_r)
        if uh.ndim == 2:
            uh = uh.unsqueeze(1)
        rl = ((uk * uh).sum(dim=-1) / math.sqrt(self.rank)) * self.temp.clamp(0.1, 20.0) + self.b_R
        al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
        al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
        s = (al * a).sum(dim=-1)
        return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl, uh, uk


_W22_SPLIT_CACHE: dict[tuple, Any] = {}


def _fit_shared_pca256_for_split(B: dict[str, Any], tr_i: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (B["dataset"], "sh256", np.ascontiguousarray(tr_i, dtype=np.int64).tobytes())
    if key in _W22_SPLIT_CACHE:
        return _W22_SPLIT_CACHE[key]
    g = _gather_pair_arrays(B, tr_i)
    mk = g["mk"]
    # Pool training context & reference states (subsampled <=3000 rows for fast exact SVD!)
    hc_flat = g["Hctx"][mk]; hr_flat = g["Href1"][mk]
    step = max(1, len(hc_flat) // 1500)
    H_pool = np.concatenate([hc_flat[::step], hr_flat[::step]], axis=0).astype(np.float64)
    mu_h = H_pool.mean(axis=0, keepdims=True)
    _, _, Vt_h = np.linalg.svd(H_pool - mu_h, full_matrices=False)
    k_h = min(256, Vt_h.shape[0])
    W_h = Vt_h[:k_h].T.astype(np.float32)

    S_uniq = C20.dedup_rows_fast(g["S"][mk], B["ScIds"][tr_i][mk]).astype(np.float64)
    mu_s = S_uniq.mean(axis=0, keepdims=True)
    _, _, Vt_s = np.linalg.svd(S_uniq - mu_s, full_matrices=False)
    k_s = min(256, Vt_s.shape[0])
    W_s = Vt_s[:k_s].T.astype(np.float32)

    val = (W_h, mu_h.astype(np.float32), W_s, mu_s.astype(np.float32))
    _W22_SPLIT_CACHE[key] = val
    return val


def _fit_n1_raw_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, c_grid: list[float], device: str):
    """Fit locked single-z-score N1 decision logistic probe on GPU L-BFGS and return raw-space (w_eff, b_eff, thr, val_f1)."""
    dev = torch.device(device)
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float64)
    sd = np.maximum(1e-6, X_tr.std(axis=0, keepdims=True)).astype(np.float64)
    Xtr_s = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Xva_s = torch.from_numpy(((X_va - mu) / sd).astype(np.float32)).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    n_pos, n_neg = max(1, int((y_tr == 1).sum())), max(1, int((y_tr == 0).sum()))
    sw = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

    best_f1, best_thr, best_w, best_b = -1.0, 0.5, None, 0.0
    D = X_tr.shape[1]
    for C_val in c_grid:
        w = torch.zeros(D, device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
        lam = 1.0 / (float(C_val) * max(1, len(y_tr)))
        def closure():
            opt.zero_grad()
            logits = Xtr_s @ w + b
            loss = (F.binary_cross_entropy_with_logits(logits, ytr_t, reduction="none") * sw).mean() + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pva = torch.sigmoid(Xva_s @ w + b).cpu().numpy()
        thr, vf1 = C18.select_threshold_macro_f1(y_va, pva)
        if vf1 > best_f1 + 1e-6:
            best_f1, best_thr = vf1, thr
            best_w = w.detach().cpu().numpy().astype(np.float64)
            best_b = float(b.detach().cpu().item())

    w_eff = best_w / sd.squeeze(0)
    b_eff = best_b - float(np.dot(w_eff, mu.squeeze(0)))
    return w_eff, b_eff, float(best_thr), float(best_f1)


def _fit_predict_w22_arm(
    arm_id: str, B: dict[str, Any], tr_i: np.ndarray, va_i: np.ndarray, te_i: np.ndarray,
    proto: dict, device: str, fold_seed: int,
    save_model_slot: dict | None = None, shuffle_seed: int | None = None,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray] | None, int, dict[str, Any]]:
    """Unified runner for M0–M10, YesNo, and N1 across any split (tr_i, va_i, te_i)."""
    meta, Act, Msk, Gapp = B["meta"], B["Act"], B["Msk"], B["Gapp"]
    y_tr = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
    y_va = np.array([meta[int(i)]["label"] for i in va_i], dtype=int)
    c_grid = proto["e2_readouts"]["logreg_c_grid"]
    opt_cfg = proto["e2_readouts"]["optimization"]
    seeds = proto["seeds"]

    # --- Fixed Controls M0, M1, YesNo, N1 ---
    if arm_id == "M0_uniform":
        z_va = np.zeros_like(Act[va_i], dtype=np.float32)
        z_te = np.zeros_like(Act[te_i], dtype=np.float32)
        pva, _, _, _ = C21.aggregate_similarity_to_probs(z_va, Act[va_i], Msk[va_i], temp=1.0)
        thr, _ = C18.select_threshold_macro_f1(y_va, pva)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(z_te, Act[te_i], Msk[te_i], temp=1.0)
        return [pte], [float(thr)], [rle], 0, {}

    if arm_id == "M0_lexical_bm25":
        tr_sc = [s for gi in tr_i for s in B["rule_scopes"][int(gi)] if s]
        matcher = C21.LexicalBM25Matcher().fit(tr_sc)
        def _lm(idxs):
            out = np.zeros((len(idxs), Msk.shape[1]), dtype=np.float32)
            for ri, gi in enumerate(idxs):
                ut = B["unit_texts"][int(gi)]
                for j, sc in enumerate(B["rule_scopes"][int(gi)]):
                    if j < Msk.shape[1] and Msk[int(gi), j]:
                        bm, ov = matcher.score_pair(ut, sc)
                        out[ri, j] = bm + ov
            return out
        s_tr, s_va, s_te = _lm(tr_i), _lm(va_i), _lm(te_i)
        pte, thr, tb = C22.calibrate_pair_logits_to_decision(s_tr, Act[tr_i], Msk[tr_i], y_tr, s_va, Act[va_i], Msk[va_i], y_va, s_te, Act[te_i], Msk[te_i], device)
        if save_model_slot is not None:
            save_model_slot[arm_id] = {"type": "lexical_bm25", "train_scopes": tr_sc, "temp": float(tb), "thr": float(thr)}
        return [pte], [thr], [s_te], 1, {"temp": tb}

    if arm_id == "M1_cos_raw":
        gtr, gva, gte = _gather_pair_arrays(B, tr_i), _gather_pair_arrays(B, va_i), _gather_pair_arrays(B, te_i)
        s_tr, _ = _cos_3d_2d(gtr["H0"], gtr["S"], gtr["mk"])
        s_va, _ = _cos_3d_2d(gva["H0"], gva["S"], gva["mk"])
        s_te, _ = _cos_3d_2d(gte["H0"], gte["S"], gte["mk"])
        pte, thr, tb = C22.calibrate_pair_logits_to_decision(s_tr, Act[tr_i], Msk[tr_i], y_tr, s_va, Act[va_i], Msk[va_i], y_va, s_te, Act[te_i], Msk[te_i], device)
        if save_model_slot is not None:
            save_model_slot[arm_id] = {"type": "scalar_temp", "temp": float(tb), "thr": float(thr)}
        return [pte], [thr], [s_te], 1, {"temp": tb}

    if arm_id == "M1_cos_hist":
        gtr, gva, gte = _gather_pair_arrays(B, tr_i), _gather_pair_arrays(B, va_i), _gather_pair_arrays(B, te_i)
        ph = C19.FlexibleProjector("full", None, seed=fold_seed).fit(gtr["H0"])
        ps = C19.FlexibleProjector("full", None, seed=fold_seed).fit(C20.dedup_rows_fast(gtr["S"][gtr["mk"]], B["ScIds"][tr_i][gtr["mk"]]), dedup=False)
        s_tr, _ = _cos_3d_2d(ph.transform(gtr["H0"]), E34_19.project_3d(ps, gtr["S"], gtr["mk"]), gtr["mk"])
        s_va, _ = _cos_3d_2d(ph.transform(gva["H0"]), E34_19.project_3d(ps, gva["S"], gva["mk"]), gva["mk"])
        s_te, _ = _cos_3d_2d(ph.transform(gte["H0"]), E34_19.project_3d(ps, gte["S"], gte["mk"]), gte["mk"])
        pte, thr, tb = C22.calibrate_pair_logits_to_decision(s_tr, Act[tr_i], Msk[tr_i], y_tr, s_va, Act[va_i], Msk[va_i], y_va, s_te, Act[te_i], Msk[te_i], device)
        return [pte], [thr], [s_te], 1, {"temp": tb}

    if arm_id == "M1_P6_token_cos":
        s_tr, s_va, s_te = B["P6_sim_prim"][tr_i], B["P6_sim_prim"][va_i], B["P6_sim_prim"][te_i]
        pte, thr, tb = C22.calibrate_pair_logits_to_decision(s_tr, Act[tr_i], Msk[tr_i], y_tr, s_va, Act[va_i], Msk[va_i], y_va, s_te, Act[te_i], Msk[te_i], device)
        if save_model_slot is not None:
            save_model_slot[arm_id] = {"type": "scalar_temp", "temp": float(tb), "thr": float(thr)}
        return [pte], [thr], [s_te], 1, {"temp": tb}

    if arm_id == "YesNo_frozen_v1":
        # Zero-training frozen LM reference (scalar calibration only when val has YesNo scores, else temp=1.0, thr=0.5)
        s_te = np.nan_to_num(B["yn1_mat"][te_i], nan=0.0)
        s_va = B["yn1_mat"][va_i]
        if not np.all(np.isnan(s_va)):
            s_va_c = np.nan_to_num(s_va, nan=0.0)
            s_tr_c = np.nan_to_num(B["yn1_mat"][tr_i], nan=0.0)
            pte, thr, tb = C22.calibrate_pair_logits_to_decision(s_tr_c, Act[tr_i], Msk[tr_i], y_tr, s_va_c, Act[va_i], Msk[va_i], y_va, s_te, Act[te_i], Msk[te_i], device)
        else:
            pte, _, _, _ = C21.aggregate_similarity_to_probs(s_te, Act[te_i], Msk[te_i], temp=1.0)
            thr, tb = 0.5, 1.0
        return [pte], [thr], [s_te], 0, {"temp": tb}

    if arm_id == "N1_logreg_decision_ref":
        w_eff, b_eff, thr, _ = _fit_n1_raw_logreg(B["H_n1_prim"][tr_i], y_tr, B["H_n1_prim"][va_i], y_va, c_grid, device)
        logits_te = B["H_n1_prim"][te_i].astype(np.float64) @ w_eff + b_eff
        pte = 1.0 / (1.0 + np.exp(-np.clip(logits_te, -40.0, 40.0)))
        if save_model_slot is not None:
            save_model_slot[arm_id] = {"type": "n1_linear", "w_eff": w_eff.astype(np.float32), "b_eff": float(b_eff), "thr": float(thr)}
        return [pte], [float(thr)], None, B["D"] + 1, {}

    # --- Linear Pair Probes M2–M8, M10 (Direct Applicability A supervision, deterministic L-BFGS on GPU!) ---
    if arm_id.startswith(("M2_", "M3_", "M4_", "M5_", "M6_", "M7_", "M8_", "M10_")):
        use_pca = arm_id.endswith("_pca256")
        base_kind = arm_id[:-7] if use_pca else arm_id
        sh_proj = _fit_shared_pca256_for_split(B, tr_i, fold_seed) if use_pca else None
        Xtr, ytr_a, ctr = _extract_pair_feature_matrix(B, tr_i, base_kind, sh_proj)
        Xva, yva_a, cva = _extract_pair_feature_matrix(B, va_i, base_kind, sh_proj)
        Xte, _, cte = _extract_pair_feature_matrix(B, te_i, base_kind, sh_proj)

        if shuffle_seed is not None:
            rng_s = np.random.default_rng(shuffle_seed)
            ytr_a = rng_s.permutation(ytr_a)

        fit = C22.fit_predict_binary_pair_logreg_gpu(Xtr, ytr_a, Xva, yva_a, [Xtr, Xte], c_grid, device=device, seed=fold_seed)
        rl_tr = _scatter_pair_logits(fit["te_logits"][0], ctr)
        rl_va = _scatter_pair_logits(fit["va_logits"], cva)
        rl_te = _scatter_pair_logits(fit["te_logits"][1], cte)
        pte, thr, tb = C22.calibrate_pair_logits_to_decision(rl_tr, Act[tr_i], Msk[tr_i], y_tr, rl_va, Act[va_i], Msk[va_i], y_va, rl_te, Act[te_i], Msk[te_i], device)

        if save_model_slot is not None and not use_pca and shuffle_seed is None:
            save_model_slot[arm_id] = {
                "type": "linear_pair", "feat_kind": base_kind,
                "w_eff": fit["w_eff"].astype(np.float32), "b_eff": float(fit["b_eff"]),
                "temp": float(tb), "thr": float(thr),
            }
        return [pte], [thr], [rl_te], fit["params"], {"best_c": fit["best_c"], "temp": tb}

    # --- Rank-8 Bilinear F3 Arms M9 (N0+S, NS_pair+S, Delta_pos+S, h_ref+S; A & W panels; native, sh256, hist_sep256) ---
    if arm_id.startswith("M9_"):
        sup = "A" if arm_id.endswith("_A") else "W"
        gtr, gva, gte = _gather_pair_arrays(B, tr_i), _gather_pair_arrays(B, va_i), _gather_pair_arrays(B, te_i)
        is_sh256 = "_sh256_" in arm_id
        is_sep256 = "_sep256_" in arm_id

        def _get_h(g):
            if "f3_n0" in arm_id: return g["H0"], False
            if "f3_ctx" in arm_id: return g["Hctx"], True
            if "f3_dpos" in arm_id: return (g["Hctx"] - g["Href1"]), True
            if "f3_href" in arm_id: return g["Href1"], True
            raise ValueError(arm_id)

        Htr_r, is3d = _get_h(gtr); Hva_r, _ = _get_h(gva); Hte_r, _ = _get_h(gte)
        if is_sh256:
            W_h, mu_h, W_s, mu_s = _fit_shared_pca256_for_split(B, tr_i, fold_seed)
            use_c = (0.0 if "f3_dpos" in arm_id else mu_h)
            def _ph(X, mk):
                if not is3d: return ((X - use_c) @ W_h).astype(np.float32)
                o = np.zeros((X.shape[0], X.shape[1], W_h.shape[1]), dtype=np.float32)
                if np.any(mk): o[mk] = (X[mk] - use_c) @ W_h
                return o
            def _ps(X3, mk):
                o = np.zeros((X3.shape[0], X3.shape[1], W_s.shape[1]), dtype=np.float32)
                if np.any(mk): o[mk] = (X3[mk] - mu_s) @ W_s
                return o
            Htr, Hva, Hte = _ph(Htr_r, gtr["mk"]), _ph(Hva_r, gva["mk"]), _ph(Hte_r, gte["mk"])
            Str, Sva, Ste = _ps(gtr["S"], gtr["mk"]), _ps(gva["S"], gva["mk"]), _ps(gte["S"], gte["mk"])
        elif is_sep256:
            # Historical W20/W21 separate-modality PCA-256 control
            ph = C19.FlexibleProjector("pca", 256, seed=fold_seed).fit(Htr_r[gtr["mk"]] if is3d else Htr_r)
            ps = C19.FlexibleProjector("pca", 256, seed=fold_seed).fit(C20.dedup_rows_fast(gtr["S"][gtr["mk"]], B["ScIds"][tr_i][gtr["mk"]]), dedup=False)
            Htr = E34_19.project_3d(ph, Htr_r, gtr["mk"]) if is3d else ph.transform(Htr_r)
            Hva = E34_19.project_3d(ph, Hva_r, gva["mk"]) if is3d else ph.transform(Hva_r)
            Hte = E34_19.project_3d(ph, Hte_r, gte["mk"]) if is3d else ph.transform(Hte_r)
            Str, Sva, Ste = E34_19.project_3d(ps, gtr["S"], gtr["mk"]), E34_19.project_3d(ps, gva["S"], gva["mk"]), E34_19.project_3d(ps, gte["S"], gte["mk"])
        else:
            # Native width D with train-only z-score (note: for delta_pos, scale by std without re-centering!)
            if is3d:
                vals = Htr_r[gtr["mk"]]
                mu_h = np.zeros((1, vals.shape[1]), dtype=np.float32) if "f3_dpos" in arm_id else vals.mean(axis=0, keepdims=True)
                sd_h = np.maximum(1e-6, vals.std(axis=0, keepdims=True))
                Htr = np.where(gtr["mk"][:, :, None], (Htr_r - mu_h) / sd_h, 0.0).astype(np.float32)
                Hva = np.where(gva["mk"][:, :, None], (Hva_r - mu_h) / sd_h, 0.0).astype(np.float32)
                Hte = np.where(gte["mk"][:, :, None], (Hte_r - mu_h) / sd_h, 0.0).astype(np.float32)
            else:
                mu_h = Htr_r.mean(axis=0, keepdims=True); sd_h = np.maximum(1e-6, Htr_r.std(axis=0, keepdims=True))
                Htr, Hva, Hte = ((Htr_r - mu_h) / sd_h).astype(np.float32), ((Hva_r - mu_h) / sd_h).astype(np.float32), ((Hte_r - mu_h) / sd_h).astype(np.float32)
            s_u = C20.dedup_rows_fast(gtr["S"][gtr["mk"]], B["ScIds"][tr_i][gtr["mk"]])
            mu_s = s_u.mean(axis=0, keepdims=True); sd_s = np.maximum(1e-6, s_u.std(axis=0, keepdims=True))
            Str = np.where(gtr["mk"][:, :, None], (gtr["S"] - mu_s) / sd_s, 0.0).astype(np.float32)
            Sva = np.where(gva["mk"][:, :, None], (gva["S"] - mu_s) / sd_s, 0.0).astype(np.float32)
            Ste = np.where(gte["mk"][:, :, None], (gte["S"] - mu_s) / sd_s, 0.0).astype(np.float32)

        d_h, d_k = Htr.shape[-1], Str.shape[-1]
        # Train 3-seed rank-8 bilinear F3 & capture seed-0 state dict for E4/E5 frozen evaluation!
        built_mods = []
        def _bld(sd):
            m = _PairF3Bilinear(d_h, d_k, rank=int(proto["e2_readouts"]["f3_rank"]))
            built_mods.append(m)
            return m
        res = E1_21._train_custom_readout(
            _bld, Htr, Str, Act[tr_i], gtr["mk"], Gapp[tr_i], y_tr,
            Hva, Sva, Act[va_i], gva["mk"], Gapp[va_i], y_va,
            Hte, Ste, Act[te_i], gte["mk"], sup, seeds, opt_cfg, device,
        )
        if save_model_slot is not None and not is_sh256 and not is_sep256:
            save_model_slot[arm_id] = {
                "type": "f3_bilinear", "arm_id": arm_id, "d_h": d_h, "d_k": d_k,
                "mu_h": mu_h.astype(np.float32), "sd_h": sd_h.astype(np.float32),
                "mu_s": mu_s.astype(np.float32), "sd_s": sd_s.astype(np.float32),
                "state_dict": {k: v.detach().cpu() for k, v in built_mods[0].state_dict().items()},
                "thr": float(np.median(res["thrs"])),
            }
        return res["probs"], res["thrs"], res["rel_logits"], int(res["params"]), {}

    raise ValueError(f"Unknown arm_id: {arm_id}")


def _eval_fold_both(dname: str, fspec: dict, seed_p: list[np.ndarray], seed_t: list[float], seed_r: list[np.ndarray] | None,
                    B: dict[str, Any]) -> dict[str, Any]:
    """Compute BOTH tie-aware + legacy applicability metrics AND decision metrics cleanly."""
    te_i = fspec["te_i"]
    emp = {"te_mo": fspec["te_mo"], "te_mr": fspec["te_mr"]} if dname == "quasileak" else {"mb": fspec["mb"]}
    dec = E1_21.eval_panel_metrics(dname, seed_p, seed_t, emp, None, None, None)

    if seed_r is not None:
        n_b = len(fspec["mb"]) if dname == "privasis" else len(te_i)
        rel_l = [r[:n_b] for r in seed_r]
        mk_e = B["Msk"][te_i][:n_b]
        ga_e = B["Gapp"][te_i][:n_b]
        aps = [C22.compute_applicability_metrics_w22(r, mk_e, ga_e) for r in rel_l]
        for k in ("app_auroc", "app_auprc", "within_unit_rank_acc", "top1_tie_aware", "mrr_tie_aware", "recall_at_3_tie_aware", "top1_legacy", "mrr_legacy", "recall_at_3_legacy"):
            vs = [x[k] for x in aps if x.get(k) is not None]
            dec[k] = float(np.mean(vs)) if vs else None
            dec[f"{k}_sd"] = float(np.std(vs, ddof=0)) if len(vs) > 1 else 0.0
        dec["n_auditable_units"] = aps[0]["n_auditable_units"]
        dec["n_known_pairs"] = aps[0]["n_known_pairs"]
        dec["pair_pos_prior"] = aps[0]["pair_pos_prior"]
        dec["n_ties_at_top"] = aps[0]["n_ties_at_top"]
        # Ensemble applicability
        ap_ens = C22.compute_applicability_metrics_w22(np.mean(np.stack(rel_l, axis=0), axis=0), mk_e, ga_e)
        dec["ens_app_auroc"] = ap_ens["app_auroc"]
        dec["ens_top1_tie_aware"] = ap_ens["top1_tie_aware"]
    return dec


# ----------------------------------------------------------------------------------------------------------------
# 5. E2.3 Controls (Shuffled Labels, Scope Permutation, Family Probes on h0/h_ctx/Delta_pos, 2x2 Oracle, Learning Curves)
# ----------------------------------------------------------------------------------------------------------------
def run_e2_controls(B: dict[str, Any], reg_info: dict[str, Any], regimes: dict[str, list[dict]], saved_oof: dict, proto: dict, device: str) -> list[dict]:
    rows: list[dict] = []
    bkey, dname = B["backbone"], B["dataset"]
    ev_i = reg_info["eval_indices"]
    n_half = reg_info["n_half"]
    meta, Act, Msk, Gapp = B["meta"], B["Act"], B["Msk"], B["Gapp"]
    M = Msk.shape[1]
    reg_folds = regimes["REG"]

    # 1. Multi-seed shuffled training labels on M3_ctx_s, M5_dpos_s, M7_dpos
    for aid in ("M3_ctx_s", "M5_dpos_s", "M7_dpos"):
        au_s, t1_s = [], []
        for s_sd in proto["e2_readouts"]["shuffled_label_seeds"]:
            oof_p = np.zeros(reg_info["eval_len"], dtype=np.float64)
            oof_r = np.zeros((reg_info["eval_len"], M), dtype=np.float32)
            thrs = []
            for fs in reg_folds:
                ps, ts, rs, _, _ = _fit_predict_w22_arm(aid, B, fs["tr_i"], fs["va_i"], fs["te_i"], proto, device, 22 + fs["fold"], shuffle_seed=s_sd * 10 + fs["fold"])
                pos = fs["oof_pos"]; idx2 = np.concatenate([pos, n_half + pos])
                oof_p[idx2] = ps[0]; oof_r[idx2] = rs[0]; thrs.append(ts[0])
            met = _eval_fold_both(dname, {"te_i": ev_i, **reg_info["eval_meta_pack"]}, [oof_p], [float(np.median(thrs))], [oof_r], B)
            if met.get("app_auroc") is not None: au_s.append(met["app_auroc"])
            if met.get("top1_tie_aware") is not None: t1_s.append(met["top1_tie_aware"])
        rows.append({
            "backbone": bkey, "dataset": dname, "panel": "shuffled_label_null", "control_id": f"SHUF_{aid}",
            "is_oracle": False, "n_seeds": len(au_s),
            "app_auroc": round(float(np.mean(au_s)), 6) if au_s else None, "app_auroc_sd": round(float(np.std(au_s)), 6) if len(au_s) > 1 else 0.0,
            "top1_tie_aware": round(float(np.mean(t1_s)), 6) if t1_s else None, "n": n_half if dname == "privasis" else reg_info["eval_len"],
        })

    # 2. Scope-to-unit permutation control on saved REG M5_dpos_s & M3_ctx_s (derange valid rule slots per unit!)
    rng_p = np.random.default_rng(22)
    for aid in ("M3_ctx_s", "M5_dpos_s"):
        ent = saved_oof.get(("REG", aid))
        if ent is None or ent["rel_ens"] is None:
            continue
        rl = ent["rel_ens"].copy()
        n_changed, n_tot, n_acc_pos = 0, 0, 0
        for ri in range(len(ev_i)):
            vj = np.where(Msk[ev_i[ri]])[0]
            if len(vj) > 1:
                perm = np.roll(vj, 1)  # guaranteed derangement!
                rl[ri, vj] = rl[ri, perm]
                n_changed += len(vj)
                n_acc_pos += int(np.sum((Gapp[ev_i[ri], vj] > 0.5) & (Gapp[ev_i[ri], perm] > 0.5)))
            n_tot += len(vj)
        p_pm, _, _, _ = C21.aggregate_similarity_to_probs(rl, Act[ev_i], Msk[ev_i], temp=1.0)
        met = _eval_fold_both(dname, {"te_i": ev_i, **reg_info["eval_meta_pack"]}, [p_pm], [0.5], [rl], B)
        rows.append({
            "backbone": bkey, "dataset": dname, "panel": "scope_permutation_null", "control_id": f"SCOPE_PERM_{aid}",
            "is_oracle": False, "non_identity_frac": round(n_changed / max(1, n_tot), 6),
            "accidental_pos_frac": round(n_acc_pos / max(1, n_tot), 6), **met,
        })

    # 3. Descriptive multiclass family classifier from h0, h_ctx(gold), h_ref(gold), Delta_pos(gold) on grouped held-out docs!
    fam_key = "attr" if dname == "quasileak" else "attr_family"
    all_fams = [m.get(fam_key, "other") for m in meta]
    for fspace in ("h0", "h_ctx_pos", "h_ref_pos", "Delta_pos_pos"):
        yt_all, yp_all = [], []
        for fs in reg_folds:
            tru = fs["tr_i"][: len(fs["tr_i"]) // 2]
            teu = fs["te_i"][: len(fs["te_i"]) // 2]
            def _get_f(idxs):
                g = _gather_pair_arrays(B, idxs)
                if fspace == "h0":
                    return g["H0"]
                out = np.zeros((len(idxs), B["D"]), dtype=np.float32)
                for ii in range(len(idxs)):
                    gm = g["mk"][ii] & (Gapp[idxs[ii]] > 0.5)
                    if not np.any(gm): gm = g["mk"][ii]
                    if np.any(gm):
                        if fspace == "h_ctx_pos": out[ii] = g["Hctx"][ii, gm].mean(axis=0)
                        elif fspace == "h_ref_pos": out[ii] = g["Href1"][ii, gm].mean(axis=0)
                        else: out[ii] = (g["Hctx"][ii, gm] - g["Href1"][ii, gm]).mean(axis=0)
                return out
            Xtr, Xte = _get_f(tru), _get_f(teu)
            ytr = [all_fams[int(i)] for i in tru]; yte = [all_fams[int(i)] for i in teu]
            seen = set(ytr); keep = [k for k, c in enumerate(yte) if c in seen]
            if not keep or len(seen) < 2: continue
            mu = Xtr.mean(axis=0, keepdims=True); sd = np.maximum(1e-6, Xtr.std(axis=0, keepdims=True))
            clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=22)
            clf.fit((Xtr - mu) / sd, ytr)
            yp = clf.predict((Xte[keep] - mu) / sd)
            yt_all.extend([yte[k] for k in keep]); yp_all.extend(yp.tolist())
        if yt_all:
            rows.append({
                "backbone": bkey, "dataset": dname, "panel": "descriptive_family_probe", "control_id": f"FAM_PROBE_{fspace}",
                "is_oracle": False, "n": len(yt_all), "n_classes": len(set(yt_all)),
                "balanced_accuracy": round(float(balanced_accuracy_score(yt_all, yp_all)), 6),
                "macro_f1": round(float(f1_score(yt_all, yp_all, average="macro", zero_division=0)), 6),
            })

    # 4. YesNo prompt sensitivity v1 vs v2 on deterministic 200-unit subset
    yn1_ev = B["yn1_mat"][ev_i][: (n_half if dname == "privasis" else len(ev_i))]
    yn2_ev = B["yn2_mat"][ev_i][: (n_half if dname == "privasis" else len(ev_i))]
    mk_ev = B["Msk"][ev_i][: (n_half if dname == "privasis" else len(ev_i))]
    ga_ev = B["Gapp"][ev_i][: (n_half if dname == "privasis" else len(ev_i))]
    has_v2 = mk_ev & (~np.isnan(yn2_ev))
    if np.any(has_v2):
        ap1 = C22.compute_applicability_metrics_w22(np.nan_to_num(yn1_ev, nan=0.0), has_v2, ga_ev)
        ap2 = C22.compute_applicability_metrics_w22(np.nan_to_num(yn2_ev, nan=0.0), has_v2, ga_ev)
        rows.append({"backbone": bkey, "dataset": dname, "panel": "yesno_prompt_sensitivity", "control_id": "YesNo_v1_on_v2_subset", "is_oracle": False, **ap1})
        rows.append({"backbone": bkey, "dataset": dname, "panel": "yesno_prompt_sensitivity", "control_id": "YesNo_v2_on_v2_subset", "is_oracle": False, **ap2})

    # 5a. Policy/action-only prior (zero document features) & offline metadata family-lookup oracle
    act_p = Act[ev_i]; msk_f = Msk[ev_i]; gapp_f = Gapp[ev_i]
    prior_s = np.where(msk_f, act_p, 0.0).sum(axis=-1) / np.maximum(1.0, msk_f.sum(axis=-1))
    prior_p = np.clip((prior_s + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
    met_prior = E1_21.eval_panel_metrics(dname, [prior_p], [0.5], reg_info["eval_meta_pack"])
    rows.append({
        "backbone": bkey, "dataset": dname, "panel": "policy_action_prior",
        "control_id": "POLICY_ACTION_ONLY_PRIOR", "is_oracle": False, **met_prior,
    })

    # Offline metadata family-lookup oracle (uses unit gold metadata family string vs candidate scope family string!)
    fam_lookup_rl = np.zeros_like(gapp_f, dtype=np.float32)
    for ri, gi in enumerate(ev_i):
        uf = meta[int(gi)].get(fam_key, "")
        for j, sc in enumerate(B["rule_scopes"][int(gi)]):
            if j < M and msk_f[ri, j]:
                if dname == "quasileak":
                    hit = uf.replace("_", " ").lower() in sc.lower()
                else:
                    hit = C22.scope_mentions_family(sc, uf)
                fam_lookup_rl[ri, j] = 1.0 if hit else 0.0
    p_fl, _, _, _ = C21.aggregate_similarity_to_probs(fam_lookup_rl * 10.0, act_p, msk_f, temp=1.0)
    met_fl = _eval_fold_both(dname, {"te_i": ev_i, **reg_info["eval_meta_pack"]}, [p_fl], [0.5], [fam_lookup_rl], B)
    rows.append({
        "backbone": bkey, "dataset": dname, "panel": "offline_family_lookup_oracle",
        "control_id": "META_FAMILY_LOOKUP_ORACLE", "is_oracle": True, **met_fl,
    })

    # 5b. Separate Offline 2x2 Applicability x Action Oracle Panel (REG & U-DOC)
    y_ev = np.array([meta[int(i)]["label"] for i in ev_i], dtype=int)
    act_g = act_p.copy()
    g_u_act = (2.0 * y_ev - 1.0).astype(np.float32)
    al_g = np.zeros_like(gapp_f, dtype=np.float64)
    for ri in range(len(ev_i)):
        gm = msk_f[ri] & (gapp_f[ri] > 0.5)
        if np.any(gm):
            act_g[ri, gm] = g_u_act[ri]
            al_g[ri, gm] = 1.0 / float(gm.sum())
        elif np.any(msk_f[ri]):
            al_g[ri, msk_f[ri]] = 1.0 / float(msk_f[ri].sum())

    for reg_t in ("REG", "U-DOC"):
        for aid in ("M3_ctx_s", "M5_dpos_s", "M9_f3_dpos_A", "YesNo_frozen_v1"):
            ent = saved_oof.get((reg_t, aid))
            if ent is None or ent["rel_ens"] is None: continue
            rl = ent["rel_ens"].astype(np.float64)
            rl_m = np.where(msk_f, rl, -1e9)
            mx = np.max(rl_m, axis=-1, keepdims=True)
            ex = np.where(msk_f, np.exp(np.clip(rl_m - mx, -80.0, 80.0)), 0.0)
            al_p = ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))
            for rs_lbl, as_lbl, is_or, al_u, ac_u in [
                ("Predicted", "Parsed", False, al_p, act_p),
                ("Gold", "Parsed", True, al_g, act_p),
                ("Predicted", "Gold", True, al_p, act_g),
                ("Gold", "Gold", True, al_g, act_g),
            ]:
                pr = np.clip((np.sum(al_u * ac_u, axis=-1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
                met = E1_21.eval_panel_metrics(dname, [pr], [ent["thr"] if not is_or else 0.5], reg_info["eval_meta_pack"])
                rows.append({
                    "backbone": bkey, "dataset": dname, "panel": "offline_2x2_oracle",
                    "control_id": f"{reg_t}__{aid}__{rs_lbl}_{as_lbl}", "is_oracle": is_or,
                    "regime": reg_t, "arm_id": aid, "rel_source": rs_lbl, "act_source": as_lbl, **met,
                })

    # 6. Optional 25/50/100% learning curve on REG for M3_ctx_s, M5_dpos_s, M9_f3_dpos_A
    for frac in proto["e3_transfer"]["learning_curve_fracs"]:
        for aid in ("M3_ctx_s", "M5_dpos_s", "M9_f3_dpos_A"):
            if frac == 1.0 and ("REG", aid) in saved_oof:
                met_lc = saved_oof[("REG", aid)]["met"]
                ntr = int(np.mean([len(fs["tr_i"]) for fs in reg_folds]))
            else:
                oof_p = np.zeros(reg_info["eval_len"], dtype=np.float64)
                oof_r = np.zeros((reg_info["eval_len"], M), dtype=np.float32)
                thrs, ntrs = [], []
                for fs in reg_folds:
                    tr_i = fs["tr_i"]
                    gids = np.array([C19.profile_id(meta[int(i)]["doc_id"]) if dname == "quasileak" else meta[int(i)]["doc_id"] for i in tr_i])
                    uniq_g = sorted(set(gids.tolist()))
                    rng_lc = np.random.default_rng(800 + int(frac * 100) + fs["fold"])
                    keep_g = set(rng_lc.choice(uniq_g, size=max(4, int(round(len(uniq_g) * frac))), replace=False).tolist())
                    tr_sub = tr_i[np.array([g in keep_g for g in gids])]
                    ntrs.append(len(tr_sub))
                    ps, ts, rs, _, _ = _fit_predict_w22_arm(aid, B, tr_sub, fs["va_i"], fs["te_i"], proto, device, 80 + fs["fold"])
                    pos = fs["oof_pos"]; idx2 = np.concatenate([pos, n_half + pos])
                    oof_p[idx2] = np.mean(np.stack(ps, axis=0), axis=0)
                    oof_r[idx2] = np.mean(np.stack(rs, axis=0), axis=0)
                    thrs.append(float(np.median(ts)))
                met_lc = _eval_fold_both(dname, {"te_i": ev_i, **reg_info["eval_meta_pack"]}, [oof_p], [float(np.median(thrs))], [oof_r], B)
                ntr = int(round(np.mean(ntrs)))
            rows.append({
                "backbone": bkey, "dataset": dname, "panel": "learning_curve",
                "control_id": f"LC_{aid}", "is_oracle": False, "train_frac": frac, "n_train_units": ntr, **met_lc,
            })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# Main Execution per Backbone & Merge
# ----------------------------------------------------------------------------------------------------------------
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
    for sub in ("metrics", "manifests", "predictions", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    if args.merge:
        keys = ["geometry", "readouts", "transfer", "transfer_support", "controls"]
        merged = {k: [] for k in keys}
        for bk in ("B1", "B2"):
            sp = shard_dir / f"e123_{bk}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                for k in keys:
                    if k == "transfer_support" and bk == "B2":
                        continue
                    merged[k].extend(d.get(k, []))
        C22.write_csv(out_dir / "metrics/geometry.csv", merged["geometry"])
        C22.write_csv(out_dir / "metrics/readouts.csv", merged["readouts"])
        C22.write_csv(out_dir / "metrics/transfer.csv", merged["transfer"])
        C22.write_csv(out_dir / "metrics/transfer_support.csv", merged["transfer_support"])
        C22.write_csv(out_dir / "metrics/controls.csv", merged["controls"])
        print("[W22 E1-E3 Merge] Wrote CSVs: " + ", ".join(f"{k}={len(merged[k])}" for k in keys), flush=True)
        return

    assert args.backbone in ("B1", "B2")
    t0 = time.time()
    bkey = args.backbone
    prim_l = int(proto["backbones"][bkey]["primary_layer"])
    pred_dir = out_dir / "predictions"
    fit_dir = WS / proto["runs_dir"] / "fitted_reg"
    fit_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    all_geom, all_read, all_trans, all_sup, all_ctrl = [], [], [], [], []

    # Predeclared E2 REG readout arms (native + compact shared PCA-256 + W panel)
    e2_reg_only_arms = [
        "M2_h0_s_pca256", "M3_ctx_s_pca256", "M5_dpos_s_pca256", "M6_href_s_pca256",
        "M7_dpos_pca256", "M8_hctx_pca256", "M8_href_pca256",
        "M5_davg_s", "M10_h0_hctx", "M10_h0_dpos", "M10_h0_href",
        "M9_f3_n0_sh256_A", "M9_f3_ctx_sh256_A", "M9_f3_dpos_sh256_A",
        "M9_f3_n0_sep256_A", "M9_f3_dpos_sep256_A",
    ]
    # Core transfer arms run across ALL regimes (REG, REG_on_held, U-LABEL, U-DOC, U-TEXT, SIZE_UNIT_MATCH, RAND)
    e3_transfer_arms = [
        "M0_uniform", "M0_lexical_bm25", "M1_cos_raw", "M1_cos_hist", "M1_P6_token_cos",
        "M2_h0_s", "M3_ctx_s", "M4_draw_s", "M5_dpos_s", "M6_href_s",
        "M7_dpos", "M8_hctx", "M8_href",
        "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A", "M9_f3_href_A",
        "M9_f3_n0_W", "M9_f3_ctx_W", "M9_f3_dpos_W",
        "YesNo_frozen_v1", "N1_logreg_decision_ref",
    ]
    save_pred_arms = {
        "M0_lexical_bm25", "M1_cos_raw", "M1_cos_hist", "M1_P6_token_cos",
        "M2_h0_s", "M3_ctx_s", "M4_draw_s", "M5_dpos_s", "M6_href_s",
        "M7_dpos", "M8_hctx", "M8_href",
        "M9_f3_n0_A", "M9_f3_ctx_A", "M9_f3_dpos_A", "M9_f3_href_A",
        "YesNo_frozen_v1", "N1_logreg_decision_ref",
    }

    for dname in ("quasileak", "privasis"):
        ds_shard = shard_dir / f"e123_{bkey}__{dname}.json"
        if ds_shard.exists():
            print(f"[W22 E1-E3/{bkey}/{dname}] Resuming from saved dataset shard {ds_shard.name}", flush=True)
            sd_d = json.loads(ds_shard.read_text(encoding="utf-8"))
            all_geom.extend(sd_d.get("geometry", []))
            all_read.extend(sd_d.get("readouts", []))
            all_trans.extend(sd_d.get("transfer", []))
            all_sup.extend(sd_d.get("transfer_support", []))
            all_ctrl.extend(sd_d.get("controls", []))
            continue
        _W22_SPLIT_CACHE.clear()
        print(f"[W22 E1-E3/{bkey}/{dname}] Loading bundle & building splits...", flush=True)
        B = load_w22_dataset_bundle(WS, proto, bkey, dname)
        ds_geom, ds_read, ds_trans, ds_sup, ds_ctrl = [], [], [], [], []
        reg_info, regimes, sup_r = build_w22_splits_and_regimes(B, proto)
        ds_sup.extend(sup_r)

        print(f"[W22 E1/{bkey}/{dname}] Running fixed geometry D0–D7 + C3/C4/C6 controls...", flush=True)
        g_r = run_e1_geometry(B, reg_info, regimes, proto, args.device, pred_dir)
        ds_geom.extend(g_r)

        N_ev, n_half, M = reg_info["eval_len"], reg_info["n_half"], B["Msk"].shape[1]
        ev_i = reg_info["eval_indices"]
        saved_oof: dict[tuple[str, str], dict] = {}
        frozen_reg_models: dict[str, Any] = {}

        # Save pseudonymous numeric evaluation index for fast vectorized paired cluster bootstrap (zero raw text!)
        ev_gids = [
            C22.sha256_str(C19.profile_id(B["meta"][int(i)]["doc_id"]))[:12] if dname == "quasileak"
            else C22.sha256_str(B["meta"][int(i)]["doc_id"])[:12]
            for i in ev_i[:n_half]
        ]
        ev_fams = [B["meta"][int(i)].get("attr" if dname == "quasileak" else "attr_family", "other") for i in ev_i[:n_half]]
        np.savez_compressed(
            pred_dir / f"{bkey}__{dname}__eval_index.npz",
            group_hashes=np.array(ev_gids),
            families=np.array(ev_fams),
            labels=np.array([B["meta"][int(i)]["label"] for i in ev_i], dtype=np.int32),
            mask=B["Msk"][ev_i],
            gold_app=B["Gapp"][ev_i].astype(np.float32),
            act=B["Act"][ev_i].astype(np.float32),
            n_half=np.array([n_half], dtype=np.int32),
        )

        # Run all arms across E2 (REG) and E3 (transfer regimes)
        all_arm_order = list(dict.fromkeys(e3_transfer_arms + e2_reg_only_arms))
        for arm_id in all_arm_order:
            t_a = time.time()
            reg_list = ["REG", "REG_on_held", "U-LABEL", "U-DOC", "U-TEXT", "SIZE_UNIT_MATCH", "RAND"] if arm_id in e3_transfer_arms else ["REG"]
            reg_full_oof: dict[str, Any] = {}
            arm_params = 0

            for rname in reg_list:
                flist = regimes[rname]
                if all(f.get("status") == "UNSUPPORTED_SPLIT" for f in flist):
                    ds_trans.append({"backbone": bkey, "dataset": dname, "layer": prim_l, "regime": rname, "row_type": "fold_mean_sd", "fold": "ALL", "held_families": "ALL", "arm_id": arm_id, "status": "UNSUPPORTED_SPLIT"})
                    continue

                fold_mets = []
                oof_p = np.full(N_ev, np.nan, dtype=np.float64)
                oof_r = np.full((N_ev, M), np.nan, dtype=np.float32)
                has_r = False
                thrs_p = []

                for fspec in flist:
                    fi = fspec["fold"]
                    hstr = "|".join(fspec.get("held_families", []))
                    if fspec.get("status") == "UNSUPPORTED_SPLIT":
                        ds_trans.append({"backbone": bkey, "dataset": dname, "layer": prim_l, "regime": rname, "row_type": "fold", "fold": fi, "held_families": hstr, "arm_id": arm_id, "status": "UNSUPPORTED_SPLIT"})
                        continue

                    if rname == "REG_on_held" and reg_full_oof:
                        pos = fspec["oof_pos"]; idx2 = np.concatenate([pos, n_half + pos])
                        ps = [p[idx2] for p in reg_full_oof["sp"]]
                        ts = reg_full_oof["st"]
                        rs = [r[idx2] for r in reg_full_oof["sr"]] if reg_full_oof["sr"] is not None else None
                    elif rname == "SIZE_UNIT_MATCH" and dname == "privasis":
                        n_fam = len(fspec["oof_pos"])
                        ns = len(proto["seeds"]) if arm_id.startswith("M9_") else 1
                        ps = [np.zeros(2 * n_fam, dtype=np.float64) for _ in range(ns)]
                        rs_a = [np.zeros((2 * n_fam, M), dtype=np.float32) for _ in range(ns)]
                        hr_s = False; ts_a = [[] for _ in range(ns)]
                        for sbi, sf in enumerate(fspec["subfolds"]):
                            p_s, t_s, r_s, prm, _ = _fit_predict_w22_arm(arm_id, B, sf["tr_i"], sf["va_i"], sf["te_i"], proto, args.device, 900 + 20 * fi + sbi)
                            arm_params = prm
                            pf = sf["pos_in_fam"]; nf = len(pf)
                            for si in range(len(p_s)):
                                ps[si][pf] = p_s[si][:nf]; ps[si][n_fam + pf] = p_s[si][nf:]
                                ts_a[si].append(t_s[si])
                                if r_s is not None:
                                    hr_s = True
                                    rs_a[si][pf] = r_s[si][:nf]; rs_a[si][n_fam + pf] = r_s[si][nf:]
                        ts = [float(np.median(tl)) for tl in ts_a]
                        rs = rs_a if hr_s else None
                    else:
                        # Save fold-0 REG model for E4/E5 frozen evaluation!
                        slot = frozen_reg_models if (rname == "REG" and fi == 0) else None
                        ps, ts, rs, prm, _ = _fit_predict_w22_arm(arm_id, B, fspec["tr_i"], fspec["va_i"], fspec["te_i"], proto, args.device, 22 + 10 * fi, save_model_slot=slot)
                        arm_params = prm

                    fmet = _eval_fold_both(dname, fspec, ps, ts, rs, B)
                    fold_mets.append(fmet)
                    if arm_id in e3_transfer_arms:
                        ds_trans.append({
                            "backbone": bkey, "dataset": dname, "layer": prim_l, "regime": rname,
                            "row_type": "fold", "fold": fi, "held_families": hstr, "arm_id": arm_id, "params": arm_params, **fmet,
                        })

                    pos = fspec["oof_pos"]; idx2 = np.concatenate([pos, n_half + pos])
                    oof_p[idx2] = np.mean(np.stack(ps, axis=0), axis=0)
                    thrs_p.append(float(np.median(ts)))
                    if rs is not None:
                        has_r = True
                        oof_r[idx2] = np.mean(np.stack(rs, axis=0), axis=0)

                    if rname == "REG":
                        if not reg_full_oof:
                            reg_full_oof = {
                                "sp": [np.zeros(N_ev, dtype=np.float64) for _ in ps],
                                "st_a": [[] for _ in ps],
                                "sr": ([np.zeros((N_ev, M), dtype=np.float32) for _ in rs] if rs is not None else None),
                            }
                        for si in range(len(ps)):
                            reg_full_oof["sp"][si][idx2] = ps[si]
                            reg_full_oof["st_a"][si].append(ts[si])
                            if rs is not None and reg_full_oof["sr"] is not None:
                                reg_full_oof["sr"][si][idx2] = rs[si]

                if rname == "REG" and reg_full_oof:
                    reg_full_oof["st"] = [float(np.median(tl)) for tl in reg_full_oof["st_a"]]

                # Fold mean +- SD summary
                if fold_mets and arm_id in e3_transfer_arms:
                    srow = {
                        "backbone": bkey, "dataset": dname, "layer": prim_l, "regime": rname,
                        "row_type": "fold_mean_sd", "fold": f"MEAN_{len(fold_mets)}", "held_families": "ALL_FOLDS",
                        "arm_id": arm_id, "params": arm_params, "status": "COMPLETED",
                        "n": int(sum(x.get("n", 0) for x in fold_mets)),
                    }
                    for mk in ("app_auroc", "app_auprc", "within_unit_rank_acc", "top1_tie_aware", "mrr_tie_aware", "recall_at_3_tie_aware", "top1_legacy", "mrr_legacy",
                               "auroc", "macro_f1", "within_policy_auroc", "auroc_strict_hk", "paired_flip", "unaffected_both_correct", "paraphrase_both_correct"):
                        vs = [x[mk] for x in fold_mets if x.get(mk) is not None]
                        if vs:
                            srow[mk] = float(np.mean(vs))
                            srow[f"{mk}_sd"] = float(np.std(vs, ddof=0))
                    ds_trans.append(srow)

                # Pooled OOF row (unique disjoint evaluation IDs; supports full or partial fold coverage e.g. U-TEXT!)
                cov_half = ~np.isnan(oof_p[:n_half])
                if np.any(cov_half):
                    thr_m = float(np.median(thrs_p))
                    if np.all(cov_half):
                        pmet = _eval_fold_both(dname, {"te_i": ev_i, **reg_info["eval_meta_pack"]}, [oof_p], [thr_m], ([oof_r] if has_r else None), B)
                        fold_tag = "POOLED_OOF"
                    else:
                        cpos = np.where(cov_half)[0]
                        cidx2 = np.concatenate([cpos, n_half + cpos])
                        emp_c = (
                            {"te_mo": [reg_info["eval_meta_pack"]["te_mo"][k] for k in cpos], "te_mr": [reg_info["eval_meta_pack"]["te_mr"][k] for k in cpos]}
                            if dname == "quasileak"
                            else {"mb": [reg_info["eval_meta_pack"]["mb"][k] for k in cpos]}
                        )
                        pmet = _eval_fold_both(dname, {"te_i": ev_i[cidx2], **emp_c}, [oof_p[cidx2]], [thr_m], ([oof_r[cidx2]] if has_r else None), B)
                        fold_tag = f"POOLED_OOF_PARTIAL_{int(cov_half.sum())}of{n_half}"
                    if rname == "REG":
                        sup_lbl = "W" if arm_id.endswith("_W") else ("none" if arm_id.startswith(("M0_", "M1_", "YesNo_")) else ("W_decision" if arm_id == "N1_logreg_decision_ref" else "A"))
                        width_lbl = "256_shared" if ("_pca256" in arm_id or "_sh256_" in arm_id) else ("256_sep" if "_sep256_" in arm_id else "native_full")
                        ds_read.append({
                            "backbone": bkey, "dataset": dname, "layer": prim_l, "arm_id": arm_id,
                            "width": width_lbl, "supervision": sup_lbl, "params": arm_params,
                            "decision_only_ref": (arm_id == "N1_logreg_decision_ref"), **pmet,
                        })
                    if arm_id in e3_transfer_arms:
                        ds_trans.append({
                            "backbone": bkey, "dataset": dname, "layer": prim_l, "regime": rname,
                            "row_type": "pooled_oof", "fold": fold_tag, "held_families": "ALL_DISJOINT",
                            "arm_id": arm_id, "params": arm_params, **pmet,
                        })
                    if rname in ("REG", "REG_on_held", "U-DOC", "U-LABEL", "U-TEXT", "SIZE_UNIT_MATCH"):
                        saved_oof[(rname, arm_id)] = {"probs_ens": oof_p.copy(), "thr": thr_m, "rel_ens": (oof_r.copy() if has_r else None), "met": pmet}
                        if arm_id in save_pred_arms and rname in ("REG_on_held", "U-DOC", "U-TEXT", "SIZE_UNIT_MATCH"):
                            # Export ONLY numeric arrays + valid mask (zero sensitive text!)
                            d_sv = {"probs": oof_p.astype(np.float32), "thr": np.array([thr_m], dtype=np.float32), "valid_half": cov_half}
                            if has_r:
                                d_sv["rel_logits"] = oof_r.astype(np.float32)
                            np.savez_compressed(pred_dir / f"{bkey}__{dname}__{rname}__{arm_id}.npz", **d_sv)

            print(f"  [E2/E3/{bkey}/{dname}] {arm_id} done in {time.time() - t_a:.1f}s", flush=True)

        # Save frozen REG models for E4 & E5!
        torch.save(frozen_reg_models, fit_dir / f"{bkey}__{dname}__reg_models.pt")

        print(f"[W22 Controls/{bkey}/{dname}] Shuffled labels, scope perm, family probes, YesNo sensitivity, 2x2 oracle & LC...", flush=True)
        c_r = run_e2_controls(B, reg_info, regimes, saved_oof, proto, args.device)
        ds_ctrl.extend(c_r)

        # Save per-dataset shard immediately!
        C22.write_json(ds_shard, {
            "backbone": bkey, "dataset": dname,
            "geometry": ds_geom, "readouts": ds_read, "transfer": ds_trans,
            "transfer_support": ds_sup, "controls": ds_ctrl,
        })
        all_geom.extend(ds_geom); all_read.extend(ds_read); all_trans.extend(ds_trans)
        all_sup.extend(ds_sup); all_ctrl.extend(ds_ctrl)
        B["_layer_np_cache"].clear()

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C22.write_json(shard_dir / f"e123_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "geometry": all_geom, "readouts": all_read, "transfer": all_trans,
        "transfer_support": all_sup, "controls": all_ctrl,
    })
    print(f"[W22 E1-E3/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | geom={len(all_geom)} read={len(all_read)} trans={len(all_trans)} ctrl={len(all_ctrl)}", flush=True)


if __name__ == "__main__":
    main()
