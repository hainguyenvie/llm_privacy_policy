"""Week 21 Checkpoints D3 & D4 (Step E2) — Generalization Failure & Diagnostic Suite (E2.1–E2.4).

Runs per-backbone on dedicated GPU (B1 on cuda:0, B2 on cuda:1 in parallel), saves pooled OOF
held-family predictions under runs/w21/predictions/e2/, and --merge emits all 7 E2 artifacts:
  - reports/week21_data/transfer_metrics.csv
  - reports/week21_data/transfer_fold_manifest.json
  - reports/week21_data/training_support.csv
  - reports/week21_data/family_probe_metrics.csv
  - reports/week21_data/shortcut_controls.csv
  - reports/week21_data/rule_ranking_strata.csv
  - reports/week21_data/oracle_factorial_metrics.csv

Usage:
  python -u scripts/w21_e2_generalization.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_e2_generalization.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w21_e2_generalization.py --protocol configs/w21_protocol.yaml --merge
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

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
import w21_e1_bottleneck as E1_21  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Exact Transfer Regime & Fold Builder (REG, REG_on_held, U-LABEL, U-DOC, U-TEXT, SIZE, RAND)
# ----------------------------------------------------------------------------------------------------------------
def _scope_vocab_jaccard(pols_tr: set[str], pols_te: set[str], parser) -> float:
    s_tr = {r["scope_text"].lower() for p in pols_tr for r in parser(p)["rules"]}
    s_te = {r["scope_text"].lower() for p in pols_te for r in parser(p)["rules"]}
    if not s_tr and not s_te:
        return 0.0
    return float(len(s_tr & s_te) / max(1, len(s_tr | s_te)))


def build_transfer_folds(
    dname: str, pack: dict[str, Any], proto: dict,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Construct exact fold definitions for REG, U-LABEL, U-DOC, U-TEXT, SIZE, RAND + training_support rows."""
    meta = pack["meta"]
    q_idx = pack["q_idx"]
    uniq_pols = pack["uniq_pols"]
    Gapp, Msk = pack["Gapp"], pack["Msk"]
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))

    regimes: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    support_rows: list[dict[str, Any]] = []

    def _log_support(regime: str, fi: int, held: list[str], tr_i: np.ndarray, va_i: np.ndarray, te_i: np.ndarray, status: str = "SUPPORTED", note: str = ""):
        if status != "SUPPORTED" or len(tr_i) == 0 or len(te_i) == 0:
            support_rows.append({
                "dataset": dname, "regime": regime, "fold": fi, "held_families": "|".join(held),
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
        held_kws = [h.replace("_", " ").lower() for h in held]
        pols_tr_list = [uniq_pols[int(q_idx[int(i)])] for i in tr_i]
        pols_te_set = {uniq_pols[int(q_idx[int(i)])] for i in te_i}
        pol_mention_frac = float(np.mean([any(kw in p.lower() for kw in held_kws) for p in pols_tr_list])) if held_kws else 0.0
        n_pos_p = int((Gapp[tr_i] * Msk[tr_i]).sum())
        n_neg_p = int(((1.0 - Gapp[tr_i]) * Msk[tr_i]).sum())
        support_rows.append({
            "dataset": dname, "regime": regime, "fold": fi, "held_families": "|".join(held),
            "status": status, "note": note,
            "n_train_units": int(len(tr_i)), "n_train_groups": int(len(tr_g)),
            "n_train_protect": int((y_tr == 1).sum()), "n_train_permit": int((y_tr == 0).sum()),
            "train_pos_rate": round(float(y_tr.mean()), 6),
            "n_train_pos_pairs": n_pos_p, "n_train_neg_pairs": n_neg_p,
            "n_val_units": int(len(va_i)), "n_eval_units": int(len(te_i)),
            "n_eval_protect": int((y_te == 1).sum()), "n_eval_permit": int((y_te == 0).sum()),
            "train_policy_text_mentions_held_frac": round(pol_mention_frac, 6),
            "train_eval_group_overlap": int(len(tr_g & te_g)),
            "scope_vocab_overlap_jaccard": round(_scope_vocab_jaccard(set(pols_tr_list), pols_te_set, parser), 6),
        })

    if dname == "quasileak":
        tr_o, tr_r, tr_mo, tr_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
        va_o, va_r, va_mo, va_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
        te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
        tr_all = np.concatenate([tr_o, tr_r])
        va_all = np.concatenate([va_o, va_r])
        te_all = np.concatenate([te_o, te_r])
        n_te_o = len(te_o)

        # REG full test (1 fold)
        regimes["REG"].append({
            "fold": 0, "held_families": ["ALL"], "tr_i": tr_all, "va_i": va_all, "te_i": te_all,
            "te_mo": te_mo, "te_mr": te_mr, "oof_te_o_pos": np.arange(n_te_o), "status": "SUPPORTED",
        })
        _log_support("REG", 0, ["ALL"], tr_all, va_all, te_all)

        tr_profs_o = np.array([C19.profile_id(m["doc_id"]) for m in tr_mo])
        va_profs_o = np.array([C19.profile_id(m["doc_id"]) for m in va_mo])
        y_tr_o = np.array([m["label"] for m in tr_mo], dtype=int)
        y_va_o = np.array([m["label"] for m in va_mo], dtype=int)

        # Partition test profiles into 4 disjoint random cohorts for RAND matched to the 4 folds
        te_profs_u = sorted({C19.profile_id(m["doc_id"]) for m in te_mo})
        rng_rand = np.random.default_rng(21)
        perm_tp = rng_rand.permutation(te_profs_u)
        rand_cohorts = [set(perm_tp[k::4]) for k in range(4)]

        for fi, held in enumerate(proto["datasets"]["quasileak"]["unseen_attribute_folds"]):
            hset = set(held)
            m_te_o = np.array([m["attr"] in hset for m in te_mo], dtype=bool)
            te_o_pos = np.where(m_te_o)[0]
            te_i_f = np.concatenate([te_o[m_te_o], te_r[m_te_o]])
            te_mo_f = [te_mo[i] for i in te_o_pos]
            te_mr_f = [te_mr[i] for i in te_o_pos]

            # REG_on_held: same full train/val evaluated strictly on held-family test IDs
            regimes["REG_on_held"].append({
                "fold": fi, "held_families": held, "tr_i": tr_all, "va_i": va_all, "te_i": te_i_f,
                "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_te_o_pos": te_o_pos, "status": "SUPPORTED",
            })
            _log_support("REG_on_held", fi, held, tr_all, va_all, te_i_f)

            # U-LABEL: exclude labeled units of held-out family
            m_tr_ul = np.array([m["attr"] not in hset for m in tr_mo], dtype=bool)
            m_va_ul = np.array([m["attr"] not in hset for m in va_mo], dtype=bool)
            tri_ul = np.concatenate([tr_o[m_tr_ul], tr_r[m_tr_ul]])
            vai_ul = np.concatenate([va_o[m_va_ul], va_r[m_va_ul]])
            regimes["U-LABEL"].append({
                "fold": fi, "held_families": held, "tr_i": tri_ul, "va_i": vai_ul, "te_i": te_i_f,
                "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_te_o_pos": te_o_pos, "status": "SUPPORTED",
            })
            _log_support("U-LABEL", fi, held, tri_ul, vai_ul, te_i_f)

            # U-DOC: exclude documents containing held-out units (exact W20 strict doc-unit exclusion)
            tr_hd = {m["doc_id"] for m in tr_mo if m["attr"] in hset}
            va_hd = {m["doc_id"] for m in va_mo if m["attr"] in hset}
            m_tr_ud = np.array([m["doc_id"] not in tr_hd for m in tr_mo], dtype=bool)
            m_va_ud = np.array([m["doc_id"] not in va_hd for m in va_mo], dtype=bool)
            tri_ud = np.concatenate([tr_o[m_tr_ud], tr_r[m_tr_ud]])
            vai_ud = np.concatenate([va_o[m_va_ud], va_r[m_va_ud]])
            regimes["U-DOC"].append({
                "fold": fi, "held_families": held, "tr_i": tri_ud, "va_i": vai_ud, "te_i": te_i_f,
                "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_te_o_pos": te_o_pos, "status": "SUPPORTED",
            })
            _log_support("U-DOC", fi, held, tri_ud, vai_ud, te_i_f)

            # U-TEXT: UNSUPPORTED_SPLIT on QuasiLeak (0 train policies remain)
            regimes["U-TEXT"].append({
                "fold": fi, "held_families": held, "status": "UNSUPPORTED_SPLIT",
                "note": "0 train policies remain because all 8 attributes appear in every QuasiLeak policy",
            })
            _log_support("U-TEXT", fi, held, np.array([], dtype=int), np.array([], dtype=int), te_i_f, status="UNSUPPORTED_SPLIT", note="0 train policies remain")

            # SIZE: family-present profile-stratified subsample matched to U-DOC train/val counts & pos_rate on exact held-family test IDs!
            n_g_ud = len({C19.profile_id(meta[int(i)]["doc_id"]) for i in tri_ud})
            n_g_va_ud = len({C19.profile_id(meta[int(i)]["doc_id"]) for i in vai_ud})
            pos_ud = float(np.mean([meta[int(i)]["label"] for i in tri_ud]))
            pos_va_ud = float(np.mean([meta[int(i)]["label"] for i in vai_ud]))
            m_tr_sz = C21.select_size_matched_groups(tr_profs_o, y_tr_o, int(m_tr_ud.sum()), n_g_ud, pos_ud, seed=210 + fi)
            m_va_sz = C21.select_size_matched_groups(va_profs_o, y_va_o, int(m_va_ud.sum()), n_g_va_ud, pos_va_ud, seed=310 + fi)
            tri_sz = np.concatenate([tr_o[m_tr_sz], tr_r[m_tr_sz]])
            vai_sz = np.concatenate([va_o[m_va_sz], va_r[m_va_sz]])
            regimes["SIZE"].append({
                "fold": fi, "held_families": held, "tr_i": tri_sz, "va_i": vai_sz, "te_i": te_i_f,
                "te_mo": te_mo_f, "te_mr": te_mr_f, "oof_te_o_pos": te_o_pos, "status": "SUPPORTED",
            })
            _log_support("SIZE", fi, held, tri_sz, vai_sz, te_i_f)

            # RAND: random profile-held-out evaluation cohort with SIZE-matched training support
            m_te_rd = np.array([C19.profile_id(m["doc_id"]) in rand_cohorts[fi] for m in te_mo], dtype=bool)
            rd_pos = np.where(m_te_rd)[0]
            te_i_rd = np.concatenate([te_o[m_te_rd], te_r[m_te_rd]])
            te_mo_rd = [te_mo[i] for i in rd_pos]
            te_mr_rd = [te_mr[i] for i in rd_pos]
            regimes["RAND"].append({
                "fold": fi, "held_families": [f"rand_cohort_{fi}"], "tr_i": tri_sz, "va_i": vai_sz, "te_i": te_i_rd,
                "te_mo": te_mo_rd, "te_mr": te_mr_rd, "oof_te_o_pos": rd_pos, "status": "SUPPORTED",
            })
            _log_support("RAND", fi, [f"rand_cohort_{fi}"], tri_sz, vai_sz, te_i_rd)

    else:
        # Privasis: 300 docs (293 with paired units), 7 eligible families
        idx_b, idx_s, mb, ms = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
        n_u = len(mb)
        y_u = np.array([m["label"] for m in mb], dtype=int)
        folds_u = np.array([m["fold"] for m in mb], dtype=int)
        dids_u = np.array([m["doc_id"] for m in mb])
        fams_u = np.array([m["attr_family"] for m in mb])

        # REG: 5-fold doc-grouped OOF
        for f in range(5):
            va_f = (f + 1) % 5
            te_m = folds_u == f
            va_m = folds_u == va_f
            tr_m = (~te_m) & (~va_m)
            tri = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
            vai = np.concatenate([idx_b[va_m], idx_s[va_m]])
            tei = np.concatenate([idx_b[te_m], idx_s[te_m]])
            pos_u = np.where(te_m)[0]
            regimes["REG"].append({
                "fold": f, "held_families": [f"doc_fold_{f}"], "tr_i": tri, "va_i": vai, "te_i": tei,
                "mb": [mb[i] for i in pos_u], "oof_u_pos": pos_u, "status": "SUPPORTED",
            })
            _log_support("REG", f, [f"doc_fold_{f}"], tri, vai, tei)

        # Eligible families (>=10 docs)
        fam_docs: dict[str, set[str]] = collections.defaultdict(set)
        for m in mb:
            fam_docs[m["attr_family"]].add(m["doc_id"])
        elig_fams = sorted(f for f, ds in fam_docs.items() if len(ds) >= 10)
        all_docs = sorted(set(dids_u.tolist()))

        # 7 random disjoint doc cohorts for RAND
        rng_rd = np.random.default_rng(21)
        perm_d = rng_rd.permutation(all_docs)
        rand_doc_cohorts = [set(perm_d[k :: len(elig_fams)]) for k in range(len(elig_fams))]

        # Precompute doc -> policy texts lower
        doc_pols_low: dict[str, list[str]] = collections.defaultdict(list)
        for bi, si, m in zip(idx_b, idx_s, mb):
            doc_pols_low[m["doc_id"]].append(uniq_pols[int(q_idx[int(bi)])].lower())
            doc_pols_low[m["doc_id"]].append(uniq_pols[int(q_idx[int(si)])].lower())

        def _split_docs_train_val(cand_docs: list[str], seed: int) -> tuple[set[str], set[str]]:
            rng = np.random.default_rng(seed)
            arr = list(sorted(cand_docs))
            rng.shuffle(arr)
            n_va = max(10, int(round(0.2 * len(arr))))
            return set(arr[n_va:]), set(arr[:n_va])

        for fi, fam in enumerate(elig_fams):
            m_te = fams_u == fam
            pos_te = np.where(m_te)[0]
            te_i_f = np.concatenate([idx_b[m_te], idx_s[m_te]])
            mb_f = [mb[i] for i in pos_te]
            held_docs = fam_docs[fam]

            # REG_on_held is derived by slicing REG 5-fold OOF predictions onto pos_te!
            # We still record a manifest entry so REG_on_held has identical structure.
            regimes["REG_on_held"].append({
                "fold": fi, "held_families": [fam], "oof_u_pos": pos_te, "mb": mb_f, "status": "FROM_REG_OOF",
            })
            _log_support("REG_on_held", fi, [fam], np.concatenate([idx_b, idx_s]), np.array([], dtype=int), te_i_f, note="Evaluated from REG 5-fold OOF")

            # U-LABEL: exclude labeled units of held family (docs may remain via other units; keep test docs out of train/val!)
            # Note: to avoid doc text leakage when evaluating held-family units on held_docs, U-LABEL excludes units of fam
            # from non-held-unit positions; specifically keep all units where attr_family != fam & doc_id not in held_docs?
            # Wait: W20 U-LABEL excludes units of held family across ALL docs (even held_docs have other families' units in train!).
            # We follow exact W20 U-LABEL definition: train/val units = {u : u.attr_family != fam}, grouped by doc_id into 80/20!
            rem_ul_docs = sorted({m["doc_id"] for m in mb if m["attr_family"] != fam})
            tr_d_ul, va_d_ul = _split_docs_train_val(rem_ul_docs, 100 + fi)
            m_tr_ul = (fams_u != fam) & np.array([d in tr_d_ul for d in dids_u])
            m_va_ul = (fams_u != fam) & np.array([d in va_d_ul for d in dids_u])
            tri_ul = np.concatenate([idx_b[m_tr_ul], idx_s[m_tr_ul]])
            vai_ul = np.concatenate([idx_b[m_va_ul], idx_s[m_va_ul]])
            regimes["U-LABEL"].append({
                "fold": fi, "held_families": [fam], "tr_i": tri_ul, "va_i": vai_ul, "te_i": te_i_f,
                "mb": mb_f, "oof_u_pos": pos_te, "status": "SUPPORTED",
            })
            _log_support("U-LABEL", fi, [fam], tri_ul, vai_ul, te_i_f)

            # U-DOC: exclude ALL documents containing any held-family unit
            rem_ud_docs = sorted(set(all_docs) - held_docs)
            tr_d_ud, va_d_ud = _split_docs_train_val(rem_ud_docs, 200 + fi)
            m_tr_ud = np.array([d in tr_d_ud for d in dids_u])
            m_va_ud = np.array([d in va_d_ud for d in dids_u])
            tri_ud = np.concatenate([idx_b[m_tr_ud], idx_s[m_tr_ud]])
            vai_ud = np.concatenate([idx_b[m_va_ud], idx_s[m_va_ud]])
            regimes["U-DOC"].append({
                "fold": fi, "held_families": [fam], "tr_i": tri_ud, "va_i": vai_ud, "te_i": te_i_f,
                "mb": mb_f, "oof_u_pos": pos_te, "status": "SUPPORTED",
            })
            _log_support("U-DOC", fi, [fam], tri_ud, vai_ud, te_i_f)

            # U-TEXT: exclude docs with held family OR policy text mentioning family keyword
            f_kw = fam.replace("_", " ").lower()
            text_docs = {d for d in all_docs if any(f_kw in p for p in doc_pols_low[d])}
            rem_ut_docs = sorted(set(all_docs) - held_docs - text_docs)
            if len(rem_ut_docs) >= 30:
                tr_d_ut, va_d_ut = _split_docs_train_val(rem_ut_docs, 300 + fi)
                m_tr_ut = np.array([d in tr_d_ut for d in dids_u])
                m_va_ut = np.array([d in va_d_ut for d in dids_u])
                tri_ut = np.concatenate([idx_b[m_tr_ut], idx_s[m_tr_ut]])
                vai_ut = np.concatenate([idx_b[m_va_ut], idx_s[m_va_ut]])
                regimes["U-TEXT"].append({
                    "fold": fi, "held_families": [fam], "tr_i": tri_ut, "va_i": vai_ut, "te_i": te_i_f,
                    "mb": mb_f, "oof_u_pos": pos_te, "status": "SUPPORTED",
                })
                _log_support("U-TEXT", fi, [fam], tri_ut, vai_ut, te_i_f)
            else:
                regimes["U-TEXT"].append({"fold": fi, "held_families": [fam], "status": "UNSUPPORTED_SPLIT"})
                _log_support("U-TEXT", fi, [fam], np.array([], dtype=int), np.array([], dtype=int), te_i_f, status="UNSUPPORTED_SPLIT")

            # SIZE: family-present doc-stratified subsample matched to U-DOC train/val doc counts & class balance!
            # Wait: on Privasis every doc is in 1 of 5 CV folds. To evaluate SIZE on the EXACT same held-family units (pos_te)
            # WITHOUT doc leakage (never putting test doc in train!), we do a clean 2-way split of held_docs OR 5-fold CV where
            # inside each fold f, we subsample from ALL non-fold-f docs (which include held-family docs!) to match U-DOC's size!
            # That guarantees ZERO doc overlap AND family-present training AND exact held-family evaluation on all pos_te!
            size_subfolds = []
            for f_half in (0, 1):
                in_half = (folds_u < 2) if f_half == 0 else (folds_u >= 2)
                te_m_sub = m_te & in_half
                if not np.any(te_m_sub):
                    continue
                avail_m = ~in_half
                avail_idx = np.where(avail_m)[0]
                sel_tr_sub = C21.select_size_matched_groups(
                    dids_u[avail_idx], y_u[avail_idx],
                    target_n_units=int(m_tr_ud.sum()), target_n_groups=min(len(tr_d_ud), len(set(dids_u[avail_idx].tolist())) - 12),
                    target_pos_rate=float(y_u[m_tr_ud].mean()), seed=400 + 10 * fi + f_half,
                )
                tr_docs_sub = set(dids_u[avail_idx[sel_tr_sub]].tolist())
                rem_avail = [i for i in avail_idx if dids_u[i] not in tr_docs_sub]
                rem_docs_sub = sorted(set(dids_u[rem_avail].tolist()))
                rng_v = np.random.default_rng(500 + 10 * fi + f_half)
                rng_v.shuffle(rem_docs_sub)
                va_docs_sub = set(rem_docs_sub[: max(10, min(len(va_d_ud), len(rem_docs_sub)))])
                m_tr_s = np.array([d in tr_docs_sub for d in dids_u])
                m_va_s = np.array([d in va_docs_sub for d in dids_u])
                size_subfolds.append({
                    "tr_i": np.concatenate([idx_b[m_tr_s], idx_s[m_tr_s]]),
                    "va_i": np.concatenate([idx_b[m_va_s], idx_s[m_va_s]]),
                    "te_i": np.concatenate([idx_b[te_m_sub], idx_s[te_m_sub]]),
                    "pos_in_fam": np.where(te_m_sub[pos_te])[0],
                })
            regimes["SIZE"].append({
                "fold": fi, "held_families": [fam], "subfolds": size_subfolds,
                "mb": mb_f, "oof_u_pos": pos_te, "te_i": te_i_f, "status": "SUPPORTED",
            })
            if size_subfolds:
                _log_support("SIZE", fi, [fam], size_subfolds[0]["tr_i"], size_subfolds[0]["va_i"], te_i_f, note="2-half doc-disjoint family-present size-matched")

            # RAND: random doc cohort held out, trained on U-DOC-sized random subsample of remaining docs
            rd_docs = rand_doc_cohorts[fi]
            m_te_rd = np.array([d in rd_docs for d in dids_u])
            pos_rd = np.where(m_te_rd)[0]
            te_i_rd = np.concatenate([idx_b[m_te_rd], idx_s[m_te_rd]])
            avail_rd = np.where(~m_te_rd)[0]
            sel_rd = C21.select_size_matched_groups(
                dids_u[avail_rd], y_u[avail_rd],
                target_n_units=int(m_tr_ud.sum()), target_n_groups=min(len(tr_d_ud), len(all_docs) - len(rd_docs) - 15),
                target_pos_rate=float(y_u[m_tr_ud].mean()), seed=600 + fi,
            )
            tr_d_rd = set(dids_u[avail_rd[sel_rd]].tolist())
            va_cand_rd = sorted(set(all_docs) - rd_docs - tr_d_rd)
            va_d_rd = set(va_cand_rd[: max(10, min(len(va_d_ud), len(va_cand_rd)))])
            m_tr_rd = np.array([d in tr_d_rd for d in dids_u])
            m_va_rd = np.array([d in va_d_rd for d in dids_u])
            tri_rd = np.concatenate([idx_b[m_tr_rd], idx_s[m_tr_rd]])
            vai_rd = np.concatenate([idx_b[m_va_rd], idx_s[m_va_rd]])
            regimes["RAND"].append({
                "fold": fi, "held_families": [f"rand_cohort_{fi}"], "tr_i": tri_rd, "va_i": vai_rd, "te_i": te_i_rd,
                "mb": [mb[i] for i in pos_rd], "oof_u_pos": pos_rd, "status": "SUPPORTED",
            })
            _log_support("RAND", fi, [f"rand_cohort_{fi}"], tri_rd, vai_rd, te_i_rd)

    return regimes, support_rows


# ----------------------------------------------------------------------------------------------------------------
# 2. Predeclared Predictive Arm Runner (A0–A7, refitted strictly per fold)
# ----------------------------------------------------------------------------------------------------------------
def _eval_fold_output(
    dname: str, fold_spec: dict, seed_probs: list[np.ndarray], seed_thrs: list[float],
    seed_rel: list[np.ndarray] | None, Gapp: np.ndarray, Msk: np.ndarray,
) -> dict[str, Any]:
    te_i = fold_spec["te_i"]
    if dname == "quasileak":
        emp = {"te_mo": fold_spec["te_mo"], "te_mr": fold_spec["te_mr"]}
    else:
        emp = {"mb": fold_spec["mb"]}
    return E1_21.eval_panel_metrics(dname, seed_probs, seed_thrs, emp, seed_rel, Gapp[te_i], Msk[te_i])


_PROJ_CACHE: dict[tuple, Any] = {}


def _tr_key(tr_i: np.ndarray) -> bytes:
    return np.ascontiguousarray(tr_i, dtype=np.int64).tobytes()


def _get_cached_proj(key: tuple, builder):
    if key not in _PROJ_CACHE:
        _PROJ_CACHE[key] = builder()
    return _PROJ_CACHE[key]


def _fit_predict_arm_on_split(
    arm_id: str, dname: str, tr_i: np.ndarray, va_i: np.ndarray, te_i: np.ndarray,
    pack: dict[str, Any], H_ns_all: np.ndarray, H_ns_pair: np.ndarray,
    unit_texts: list[str], rule_scope_texts: list[list[str]],
    proto: dict, device: str, fold_seed: int,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray] | None, dict[str, Any]]:
    """Fit any predeclared arm A0–A7 strictly on (tr_i, va_i) and predict on te_i."""
    meta = pack["meta"]
    H_n0, H_n1, S_all = pack["H_n0"], pack["H_n1"], pack["S_all"]
    Act, Msk, Gapp, sc_ids = pack["Act"], pack["Msk"], pack["Gapp"], pack["scope_ids"]
    y_tr = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
    y_va = np.array([meta[int(i)]["label"] for i in va_i], dtype=int)
    seeds = proto["seeds"]
    opt_cfg = proto["optimization"]
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]
    D = H_n0.shape[1]

    if arm_id == "A0_prior":
        p_pos = float(np.mean(y_tr))
        pte = np.full(len(te_i), p_pos, dtype=np.float64)
        return [pte], [0.5], None, {}

    if arm_id == "A0_uniform":
        zero_tr = np.zeros_like(Act[tr_i], dtype=np.float32)
        zero_va = np.zeros_like(Act[va_i], dtype=np.float32)
        zero_te = np.zeros_like(Act[te_i], dtype=np.float32)
        pva, _, _, _ = C21.aggregate_similarity_to_probs(zero_va, Act[va_i], Msk[va_i], temp=1.0)
        thr, _ = C18.select_threshold_macro_f1(y_va, pva)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(zero_te, Act[te_i], Msk[te_i], temp=1.0)
        return [pte], [float(thr)], [rle], {}

    if arm_id == "A1_cos_raw":
        str_c, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
        ste_c, _ = C21.compute_cosine_matrix(H_n0[te_i], S_all[te_i], Msk[te_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb}

    if arm_id == "A1_cos_hist":
        tk = _tr_key(tr_i)
        ph, ps = _get_cached_proj(("full_n0", tk, fold_seed), lambda: (
            C19.FlexibleProjector("full", None, seed=fold_seed).fit(H_n0[tr_i]),
            C19.FlexibleProjector("full", None, seed=fold_seed).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False),
        ))
        str_c, _ = C21.compute_cosine_matrix(ph.transform(H_n0[tr_i]), E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(ph.transform(H_n0[va_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), Msk[va_i])
        ste_c, _ = C21.compute_cosine_matrix(ph.transform(H_n0[te_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i]), Msk[te_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb}

    if arm_id in ("A2_shared_pca256_cos", "A2_shared_rand256_cos"):
        mode_p = "R3_shared_pca" if "pca" in arm_id else "R4_shared_rand"
        tk = _tr_key(tr_i)
        proj = _get_cached_proj((mode_p, tk, fold_seed), lambda: C21.SharedSpaceProjector(
            mode_p, k=256, center=("pca" in arm_id), weighting="balanced_50_50", seed=fold_seed
        ).fit(E1_21._dedup_train_h(H_n0[tr_i], meta, tr_i), C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])))
        str_c, _ = C21.compute_cosine_matrix(proj.transform(H_n0[tr_i]), proj.transform_3d(S_all[tr_i], Msk[tr_i]), Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(proj.transform(H_n0[va_i]), proj.transform_3d(S_all[va_i], Msk[va_i]), Msk[va_i])
        ste_c, _ = C21.compute_cosine_matrix(proj.transform(H_n0[te_i]), proj.transform_3d(S_all[te_i], Msk[te_i]), Msk[te_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb, "k_actual": proj.d_out}

    if arm_id == "A5_n1_logreg":
        _, pte, thr, _ = C19.fit_predict_logreg_gpu(H_n1[tr_i], y_tr, H_n1[va_i], y_va, H_n1[te_i], c_grid, device=device)
        return [pte], [float(thr)], None, {}

    if arm_id == "A7_lexical_bm25":
        tr_scopes = [s for gi in tr_i for s in rule_scope_texts[int(gi)] if s]
        matcher = C21.LexicalBM25Matcher().fit(tr_scopes)
        def _lex_mat(indices):
            M = Msk.shape[1]
            out = np.zeros((len(indices), M), dtype=np.float32)
            for r_i, gi in enumerate(indices):
                ut = unit_texts[int(gi)]
                scs = rule_scope_texts[int(gi)]
                for j, sc in enumerate(scs):
                    if Msk[int(gi), j]:
                        bm, ov = matcher.score_pair(ut, sc)
                        out[r_i, j] = bm + ov
            return out
        str_l, sva_l, ste_l = _lex_mat(tr_i), _lex_mat(va_i), _lex_mat(te_i)
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_l, Act[tr_i], Msk[tr_i], y_tr, sva_l, Act[va_i], Msk[va_i], y_va, mode="val_grid", device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_l, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb}

    # F3 bilinear arms (A3_f3_256_sep, A3_f3_256_shared, A4_f3_full) and A6 (NS_all, NS_pair)
    if arm_id.startswith("A6_ns_all_cos"):
        str_c, _ = C21.compute_cosine_matrix(H_ns_all[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(H_ns_all[va_i], S_all[va_i], Msk[va_i])
        ste_c, _ = C21.compute_cosine_matrix(H_ns_all[te_i], S_all[te_i], Msk[te_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb}

    if arm_id.startswith("A6_ns_pair_cos"):
        def _pcos(H3, S3, mk):
            hn = H3 / np.maximum(1e-8, np.linalg.norm(H3, axis=-1, keepdims=True))
            sn = S3 / np.maximum(1e-8, np.linalg.norm(S3, axis=-1, keepdims=True))
            return np.where(mk, np.sum(hn * sn, axis=-1), 0.0).astype(np.float32)
        str_c = _pcos(H_ns_pair[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c = _pcos(H_ns_pair[va_i], S_all[va_i], Msk[va_i])
        ste_c = _pcos(H_ns_pair[te_i], S_all[te_i], Msk[te_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=device)
        pte, _, _, rle = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)
        return [pte], [float(thr)], [rle], {"temp": tb}

    # Learned F3 variants
    sup = "A" if arm_id.endswith("_A") else "W"
    if arm_id.startswith("A6_ns_pair_f3"):
        mu_h = H_ns_pair[tr_i][Msk[tr_i]].mean(axis=0, keepdims=True)
        sd_h = np.maximum(1e-6, H_ns_pair[tr_i][Msk[tr_i]].std(axis=0, keepdims=True))
        Htr = np.where(Msk[tr_i][:, :, None], (H_ns_pair[tr_i] - mu_h) / sd_h, 0.0).astype(np.float32)
        Hva = np.where(Msk[va_i][:, :, None], (H_ns_pair[va_i] - mu_h) / sd_h, 0.0).astype(np.float32)
        Hte = np.where(Msk[te_i][:, :, None], (H_ns_pair[te_i] - mu_h) / sd_h, 0.0).astype(np.float32)
        ps = C19.FlexibleProjector("full", None, seed=fold_seed).fit(
            C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False
        )
        Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
        class _PairF3(nn.Module):
            def __init__(self):
                super().__init__()
                self.U_h = nn.Linear(D, 8, bias=False); self.U_k = nn.Linear(D, 8, bias=False)
                self.temp = nn.Parameter(torch.tensor(1.0)); self.b_R = nn.Parameter(torch.tensor(0.0))
            def forward_with_details(self, h, k_r, a, m):
                uh, uk = self.U_h(h), self.U_k(k_r)
                rl = ((uk * uh).sum(dim=-1) / math.sqrt(8.0)) * self.temp.clamp(0.1, 20.0) + self.b_R
                al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
                al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
                s = (al * a).sum(dim=-1)
                return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl, uh, uk
        res = E1_21._train_custom_readout(lambda _sd: _PairF3(), Htr, Str, Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                                          Hva, Sva, Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                                          Hte, Ste, Act[te_i], Msk[te_i], sup, seeds, opt_cfg, device)
        return res["probs"], res["thrs"], res["rel_logits"], {}

    H_src = H_ns_all if arm_id.startswith("A6_ns_all") else H_n0
    h_tag = "ns_all" if arm_id.startswith("A6_ns_all") else "n0"
    tk = _tr_key(tr_i)
    if "256_shared" in arm_id:
        proj = _get_cached_proj(("R3_shared_pca" if h_tag == "n0" else "R3_sh_nsa", tk, fold_seed), lambda: C21.SharedSpaceProjector(
            "R3_shared_pca", k=256, center=True, weighting="balanced_50_50", seed=fold_seed
        ).fit(E1_21._dedup_train_h(H_src[tr_i], meta, tr_i), C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]])))
        Htr, Hva, Hte = proj.transform(H_src[tr_i]), proj.transform(H_src[va_i]), proj.transform(H_src[te_i])
        Str, Sva, Ste = proj.transform_3d(S_all[tr_i], Msk[tr_i]), proj.transform_3d(S_all[va_i], Msk[va_i]), proj.transform_3d(S_all[te_i], Msk[te_i])
    elif "256_sep" in arm_id:
        ph, ps = _get_cached_proj((f"sep256_{h_tag}", tk, fold_seed), lambda: (
            C19.FlexibleProjector("pca", 256, seed=fold_seed).fit(H_src[tr_i]),
            C19.FlexibleProjector("pca", 256, seed=fold_seed).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False),
        ))
        Htr, Hva, Hte = ph.transform(H_src[tr_i]), ph.transform(H_src[va_i]), ph.transform(H_src[te_i])
        Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
    else:
        ph, ps = _get_cached_proj((f"full_{h_tag}", tk, fold_seed), lambda: (
            C19.FlexibleProjector("full", None, seed=fold_seed).fit(H_src[tr_i]),
            C19.FlexibleProjector("full", None, seed=fold_seed).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False),
        ))
        Htr, Hva, Hte = ph.transform(H_src[tr_i]), ph.transform(H_src[va_i]), ph.transform(H_src[te_i])
        Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])

    d_h, d_k = Htr.shape[1], Str.shape[2]
    class _F3W(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = C19.FactorizedRelevanceF3(d_h, d_k, rank=8, mode="learned")
        def forward_with_details(self, h, k_r, a, m):
            pr, s, al, rl = self.core.forward_with_details(h, k_r, a, m)
            return pr, s, al, rl, self.core.U_h(h), self.core.U_k(k_r)

    res = E1_21._train_custom_readout(lambda _sd: _F3W(), Htr, Str, Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                                      Hva, Sva, Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                                      Hte, Ste, Act[te_i], Msk[te_i], sup, seeds, opt_cfg, device)
    return res["probs"], res["thrs"], res["rel_logits"], {"z_tr": res["z_tr"], "z_te": res["z_te"]}


# ----------------------------------------------------------------------------------------------------------------
# 3. E2.3 Family Probes, Hard-Negative Strata, Policy/Action Shortcut Controls & Learning Curves
# ----------------------------------------------------------------------------------------------------------------
def run_e2_3_diagnostics(
    bkey: str, dname: str, pack: dict[str, Any], H_ns_all: np.ndarray, H_ns_pair: np.ndarray,
    unit_texts: list[str], rule_scope_texts: list[list[str]],
    saved_oof_cache: dict[tuple[str, str], dict[str, Any]],
    proto: dict, device: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    fam_rows: list[dict] = []
    ctrl_rows: list[dict] = []
    strata_rows: list[dict] = []

    meta = pack["meta"]
    H_n0, H_n1, S_all = pack["H_n0"], pack["H_n1"], pack["S_all"]
    Act, Msk, Gapp, sc_ids = pack["Act"], pack["Msk"], pack["Gapp"], pack["scope_ids"]
    uniq_pols, q_idx = pack["uniq_pols"], pack["q_idx"]
    ev_i = pack["eval_indices"]
    prim_l = int(proto["backbones"][bkey]["primary_layer"])
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]

    # 3.1 Multiclass Family Identity Probes on N0, S_gold, Shared_PCA256, F3_full_W_z, F3_full_A_z, F3_256_sep_W_z, F3_256_sep_A_z
    fam_key = "attr" if dname == "quasileak" else "attr_family"
    all_fams = [m.get(fam_key, "other") for m in meta]

    # Gold applicable scope vector per unit (mean of gold scopes)
    S_gold = np.zeros_like(H_n0, dtype=np.float32)
    for i in range(len(meta)):
        gm = Msk[i] & (Gapp[i] > 0.5)
        if np.any(gm):
            S_gold[i] = S_all[i, gm].mean(axis=0)

    def _fit_eval_multiclass(feat_name: str, get_tr_te_fn):
        y_true_all, y_pred_all = [], []
        for sp in pack["splits"]:
            tr_i, te_i = sp["tr_i"], sp["te_i"]
            # Deduplicate to 1 arm per unit (base / orig)
            tr_u = tr_i[: len(tr_i) // 2]
            te_u = te_i[: len(te_i) // 2]
            Xtr, Xte = get_tr_te_fn(sp, tr_u, te_u)
            ytr = [all_fams[int(i)] for i in tr_u]
            yte = [all_fams[int(i)] for i in te_u]
            seen_cls = set(ytr)
            keep = [k for k, c in enumerate(yte) if c in seen_cls]
            if not keep or len(seen_cls) < 2:
                continue
            mu = Xtr.mean(axis=0, keepdims=True)
            sd = np.maximum(1e-6, Xtr.std(axis=0, keepdims=True))
            clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=21)
            clf.fit((Xtr - mu) / sd, ytr)
            yp = clf.predict((Xte[keep] - mu) / sd)
            y_true_all.extend([yte[k] for k in keep])
            y_pred_all.extend(yp.tolist())
        if not y_true_all:
            return
        bacc = float(balanced_accuracy_score(y_true_all, y_pred_all))
        mf1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
        acc = float(np.mean([a == b for a, b in zip(y_true_all, y_pred_all)]))
        # Top-3 confusion pairs
        conf = collections.Counter((t, p) for t, p in zip(y_true_all, y_pred_all) if t != p).most_common(3)
        fam_rows.append({
            "backbone": bkey, "dataset": dname, "layer": prim_l,
            "feature_space": feat_name, "n_classes": len(set(y_true_all)), "n_eval_units": len(y_true_all),
            "balanced_accuracy": round(bacc, 6), "macro_f1": round(mf1, 6), "top1_acc": round(acc, 6),
            "top_confusions": "; ".join(f"{t}->{p}:{c}" for (t, p), c in conf),
        })

    _fit_eval_multiclass("N0_full", lambda sp, tru, teu: (H_n0[tru], H_n0[teu]))
    _fit_eval_multiclass("S_gold_scope_full", lambda sp, tru, teu: (S_gold[tru], S_gold[teu]))
    def _pca256_feat(sp, tru, teu):
        H_u = E1_21._dedup_train_h(H_n0[sp["tr_i"]], meta, sp["tr_i"])
        S_u = C20.dedup_rows_fast(S_all[sp["tr_i"]][Msk[sp["tr_i"]]], sc_ids[sp["tr_i"]][Msk[sp["tr_i"]]])
        p = C21.SharedSpaceProjector("R3_shared_pca", k=256, center=True, seed=21).fit(H_u, S_u)
        return p.transform(H_n0[tru]), p.transform(H_n0[teu])
    _fit_eval_multiclass("Shared_PCA256_N0", _pca256_feat)

    # Also family probe on F3 transformed z (full W/A & 256_sep W/A)
    for f3_name in ("A3_f3_256_sep_W", "A3_f3_256_sep_A", "A4_f3_full_W", "A4_f3_full_A"):
        def _f3_z_feat(sp, tru, teu, aid=f3_name):
            _, _, _, ex = _fit_predict_arm_on_split(aid, dname, sp["tr_i"], sp["va_i"], sp["te_i"], pack, H_ns_all, H_ns_pair, unit_texts, rule_scope_texts, proto, device, 21 + sp["fold"])
            return ex["z_tr"][: len(tru)], ex["z_te"][: len(teu)]
        _fit_eval_multiclass(f"{f3_name}_z", _f3_z_feat)

    # 3.2 Hard-negative rule relevance & matched strata on REG and U-DOC pooled predictions
    # Determine train-defined cutpoints on first split
    tr0 = pack["splits"][0]["tr_i"]
    tr_slens = [len(C21.tokenize_lexical(sc)) for gi in tr0 for sc in rule_scope_texts[int(gi)] if sc]
    cut_slen = float(np.median(tr_slens)) if tr_slens else 4.0
    tr_nrules = [int(Msk[int(gi)].sum()) for gi in tr0]
    cut_nrules = float(np.median(tr_nrules)) if tr_nrules else 4.0

    # For Privasis hard-negative detection: check which candidate rule scopes belong to the SAME attr_family
    # Using canonical dataset metadata (only for offline audit of same-family wrong-scope vs cross-family wrong-scope!)
    fam_kw_map = {
        "contact_location": ["address", "city", "state", "country", "phone", "email", "zip", "location", "street", "place"],
        "demographic_org": ["company", "employer", "organization", "school", "university", "gender", "race", "religion", "nationality", "occupation"],
        "financial_id": ["salary", "income", "bank", "account", "card", "ssn", "social security", "credit", "financial", "tax", "passport", "license"],
        "identity_name": ["name", "username", "handle", "signature", "alias"],
        "medical_health": ["medical", "health", "diagnosis", "disease", "medication", "doctor", "hospital", "treatment", "condition", "symptom"],
        "temporal_age": ["age", "birth", "dob", "date", "year", "birthday"],
    }
    def _infer_scope_fam_audit(scope_str: str) -> str | None:
        sl = scope_str.lower()
        for f, kws in fam_kw_map.items():
            if any(k in sl for k in kws):
                return f
        return None

    ev_slice = slice(0, len(pack["eval_meta_pack"]["mb"])) if dname == "privasis" else slice(None)
    ev_i_sub = ev_i[ev_slice]
    ev_u_spans = np.array([len(meta[int(gi)].get("char_spans", [])) for gi in ev_i_sub])
    ev_nrules = np.array([int(Msk[int(gi)].sum()) for gi in ev_i_sub])
    ev_act_bal = np.array([abs(float(Act[int(gi), Msk[int(gi)]].mean())) <= 0.35 if Msk[int(gi)].any() else False for gi in ev_i_sub])
    ev_max_slen = np.array([max([len(C21.tokenize_lexical(s)) for s in rule_scope_texts[int(gi)]] or [0]) for gi in ev_i_sub])
    ev_lex_hi = np.zeros(len(ev_i_sub), dtype=bool)
    for pos, gi in enumerate(ev_i_sub):
        ut = set(C21.tokenize_lexical(unit_texts[int(gi)]))
        b_ov = 0.0
        for j, sc in enumerate(rule_scope_texts[int(gi)]):
            if Gapp[int(gi), j] > 0.5:
                st = set(C21.tokenize_lexical(sc))
                if ut and st:
                    b_ov = max(b_ov, len(ut & st) / max(1, min(len(ut), len(st))))
        ev_lex_hi[pos] = b_ov >= 0.5

    strata_masks = {
        "lex_overlap_high": ev_lex_hi, "lex_overlap_low": ~ev_lex_hi,
        f"scope_len_le_{int(cut_slen)}": ev_max_slen <= cut_slen, f"scope_len_gt_{int(cut_slen)}": ev_max_slen > cut_slen,
        "group_spans_1": ev_u_spans <= 1, "group_spans_gt1": ev_u_spans > 1,
        "action_balanced": ev_act_bal, "action_skewed": ~ev_act_bal,
        f"n_rules_le_{int(cut_nrules)}": ev_nrules <= cut_nrules, f"n_rules_gt_{int(cut_nrules)}": ev_nrules > cut_nrules,
    }

    for reg_tag in ("REG", "U-DOC"):
        for arm_id in ("A1_cos_raw", "A3_f3_256_sep_W", "A3_f3_256_sep_A", "A4_f3_full_W", "A4_f3_full_A", "A7_lexical_bm25"):
            ent = saved_oof_cache.get((reg_tag, arm_id))
            if ent is None or ent.get("rel_ens") is None:
                continue
            p_ens = ent["probs_ens"]
            thr = ent["thr"]
            rel_ens = ent["rel_ens"]
            rel_sub = rel_ens[ev_slice]
            gapp_sub = Gapp[ev_i_sub]
            msk_sub = Msk[ev_i_sub]

            # Hard-negative analysis: gold pos vs same-family wrong-scope vs cross-family wrong-scope
            pos_sc, same_fam_neg, cross_fam_neg = [], [], []
            for pos_idx, gi in enumerate(ev_i_sub):
                ufam = all_fams[int(gi)]
                scs = rule_scope_texts[int(gi)]
                for j in range(len(scs)):
                    if not msk_sub[pos_idx, j]:
                        continue
                    val = float(rel_sub[pos_idx, j])
                    if gapp_sub[pos_idx, j] > 0.5:
                        pos_sc.append(val)
                    else:
                        if dname == "quasileak":
                            # QuasiLeak has 1 rule per attribute -> 0 same-family wrong-scope rules
                            cross_fam_neg.append(val)
                        else:
                            sf = _infer_scope_fam_audit(scs[j])
                            if sf is not None and sf == ufam:
                                same_fam_neg.append(val)
                            else:
                                cross_fam_neg.append(val)

            au_same = float(roc_auc_score([1] * len(pos_sc) + [0] * len(same_fam_neg), pos_sc + same_fam_neg)) if (pos_sc and same_fam_neg) else None
            au_cross = float(roc_auc_score([1] * len(pos_sc) + [0] * len(cross_fam_neg), pos_sc + cross_fam_neg)) if (pos_sc and cross_fam_neg) else None
            strata_rows.append({
                "backbone": bkey, "dataset": dname, "regime": reg_tag, "arm_id": arm_id,
                "panel": "hard_negative_audit", "stratum": "all",
                "n_pos_pairs": len(pos_sc), "n_same_fam_neg": len(same_fam_neg), "n_cross_fam_neg": len(cross_fam_neg),
                "mean_pos_score": round(float(np.mean(pos_sc)), 6) if pos_sc else None,
                "mean_same_fam_neg": round(float(np.mean(same_fam_neg)), 6) if same_fam_neg else None,
                "mean_cross_fam_neg": round(float(np.mean(cross_fam_neg)), 6) if cross_fam_neg else None,
                "auroc_pos_vs_same_fam_neg": round(au_same, 6) if au_same is not None else None,
                "auroc_pos_vs_cross_fam_neg": round(au_cross, 6) if au_cross is not None else None,
            })

            # Matched strata
            for sname, sm in strata_masks.items():
                full_sm = np.concatenate([sm, sm]) if dname == "privasis" else sm
                ms = E1_21.eval_panel_metrics(dname, [p_ens], [thr], pack["eval_meta_pack"], [rel_ens], Gapp[ev_i], Msk[ev_i], subset_mask=full_sm)
                strata_rows.append({
                    "backbone": bkey, "dataset": dname, "regime": reg_tag, "arm_id": arm_id,
                    "panel": "matched_stratum", "stratum": sname,
                    "n": ms.get("n"), "n_protect": ms.get("n_protect"), "n_permit": ms.get("n_permit"),
                    "auroc": ms.get("auroc"), "macro_f1": ms.get("macro_f1"),
                    "app_auroc": ms.get("app_auroc"), "top1_acc": ms.get("top1_acc"), "mrr": ms.get("mrr"),
                    "status": ms.get("status"),
                })

    # 3.3 Policy & action shortcut controls + Oracle family lookup + Learning curves (25%, 50%, 100%)
    # Policy surface stats v2 (corrected argument order!)
    pol_surf = np.stack([C20.extract_policy_surface_stats_v2(dname, p, is_bulleted=("\n" in p)) for p in uniq_pols], axis=0).astype(np.float32)
    X_surf = pol_surf[q_idx]

    # Action distribution only features: [mean_act, frac_pos, frac_neg, frac_zero, n_rules]
    X_act_dist = np.zeros((len(meta), 5), dtype=np.float32)
    for i in range(len(meta)):
        mk = Msk[i]
        if np.any(mk):
            a = Act[i, mk]
            X_act_dist[i] = [float(a.mean()), float((a > 0).mean()), float((a < 0).mean()), float((a == 0).mean()), float(mk.sum())]

    # Policy embedding only (mean of rule scope embeddings weighted by action sign)
    X_pol_emb = np.zeros_like(H_n0, dtype=np.float32)
    for i in range(len(meta)):
        mk = Msk[i]
        if np.any(mk):
            X_pol_emb[i] = (S_all[i, mk] * Act[i, mk][:, None]).mean(axis=0)

    def _run_ctrl_logreg(cid: str, X_arr: np.ndarray, is_oracle: bool = False, extra_meta: dict | None = None):
        oof_p = np.zeros(pack["eval_len"], dtype=np.float64)
        thrs = []
        for sp in pack["splits"]:
            _, pf, tf, _ = C19.fit_predict_logreg_gpu(X_arr[sp["tr_i"]], sp["y_tr"], X_arr[sp["va_i"]], sp["y_va"], X_arr[sp["te_i"]], c_grid, device=device)
            oof_p[sp["te_pos_in_eval"]] = pf
            thrs.append(float(tf))
        met = E1_21.eval_panel_metrics(dname, [oof_p], [float(np.median(thrs))], pack["eval_meta_pack"])
        ctrl_rows.append({
            "backbone": bkey, "dataset": dname, "panel": "shortcut_control",
            "control_id": cid, "is_oracle": is_oracle, "train_frac": 1.0,
            **(extra_meta or {}), **met,
        })

    _run_ctrl_logreg("CTRL_PRIOR_surface_v2", X_surf)
    _run_ctrl_logreg("CTRL_ACTION_DIST", X_act_dist)
    _run_ctrl_logreg("CTRL_P_signed_scope_mean", X_pol_emb)

    # CTRL_MATCHED_SHUFFLE: shuffle policies across docs matched by n_rules & n_protect_rules, evaluate with R1_cos_raw!
    rng_sh = np.random.default_rng(21)
    shuf_p = np.zeros(pack["eval_len"], dtype=np.float64)
    shuf_thrs = []
    n_unchanged_tot, n_eval_tot, act_dist_list = 0, 0, []
    for sp in pack["splits"]:
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        str_c, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], sp["y_tr"], sva_c, Act[va_i], Msk[va_i], sp["y_va"], device=device)
        # Group eval docs by (n_rules, n_pos_rules) bucket and derange policies across docs!
        ev_docs = sorted({meta[int(i)]["doc_id"] for i in te_i})
        doc_to_pol_idx = {}
        for i in te_i:
            doc_to_pol_idx.setdefault(meta[int(i)]["doc_id"], int(i))
        buckets: dict[tuple[int, int], list[str]] = collections.defaultdict(list)
        for d in ev_docs:
            ri = doc_to_pol_idx[d]
            mk = Msk[ri]
            buckets[(int(mk.sum()), int((Act[ri, mk] > 0).sum()))].append(d)
        doc_swap: dict[str, str] = {}
        for _, dlist in buckets.items():
            if len(dlist) > 1:
                perm = list(dlist)
                rng_sh.shuffle(perm)
                # Ensure derangement where possible
                for k_d in range(len(dlist)):
                    if perm[k_d] == dlist[k_d]:
                        perm[k_d], perm[(k_d + 1) % len(dlist)] = perm[(k_d + 1) % len(dlist)], perm[k_d]
                for orig_d, new_d in zip(dlist, perm):
                    doc_swap[orig_d] = new_d
            else:
                # Fallback swap with random other doc
                other = rng_sh.choice(ev_docs)
                doc_swap[dlist[0]] = str(other)
        S_sh = np.zeros_like(S_all[te_i])
        A_sh = np.zeros_like(Act[te_i])
        M_sh = np.zeros_like(Msk[te_i])
        for loc_k, gi in enumerate(te_i):
            d_o = meta[int(gi)]["doc_id"]
            d_n = doc_swap[d_o]
            src_i = doc_to_pol_idx[d_n]
            S_sh[loc_k] = S_all[src_i]; A_sh[loc_k] = Act[src_i]; M_sh[loc_k] = Msk[src_i]
            n_eval_tot += 1
            if q_idx[int(gi)] == q_idx[src_i]:
                n_unchanged_tot += 1
            act_dist_list.append(abs(float((Act[int(gi), Msk[int(gi)]] > 0).sum()) - float((Act[src_i, Msk[src_i]] > 0).sum())))
        ste_sh, _ = C21.compute_cosine_matrix(H_n0[te_i], S_sh, M_sh)
        pte_sh, _, _, _ = C21.aggregate_similarity_to_probs(ste_sh, A_sh, M_sh, temp=tb)
        shuf_p[sp["te_pos_in_eval"]] = pte_sh
        shuf_thrs.append(float(thr))
    met_sh = E1_21.eval_panel_metrics(dname, [shuf_p], [float(np.median(shuf_thrs))], pack["eval_meta_pack"])
    ctrl_rows.append({
        "backbone": bkey, "dataset": dname, "panel": "shortcut_control",
        "control_id": "CTRL_MATCHED_SHUFFLE_on_R1_cos", "is_oracle": False, "train_frac": 1.0,
        "unchanged_frac": round(n_unchanged_tot / max(1, n_eval_tot), 6),
        "mean_pos_rule_count_dist": round(float(np.mean(act_dist_list)), 6) if act_dist_list else 0.0, **met_sh,
    })

    # CTRL_SCOPE_PERM: permute scope embeddings across valid rule slots within each policy while keeping actions fixed
    rng_sp = np.random.default_rng(21)
    perm_p = np.zeros(pack["eval_len"], dtype=np.float64)
    perm_thrs = []
    for sp in pack["splits"]:
        tr_i, va_i, te_i = sp["tr_i"], sp["va_i"], sp["te_i"]
        str_c, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
        sva_c, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
        tb, thr, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], sp["y_tr"], sva_c, Act[va_i], Msk[va_i], sp["y_va"], device=device)
        S_pm = S_all[te_i].copy()
        for loc_k in range(len(te_i)):
            valid_j = np.where(Msk[te_i[loc_k]])[0]
            if len(valid_j) > 1:
                S_pm[loc_k, valid_j] = S_pm[loc_k, rng_sp.permutation(valid_j)]
        ste_pm, _ = C21.compute_cosine_matrix(H_n0[te_i], S_pm, Msk[te_i])
        pte_pm, _, _, _ = C21.aggregate_similarity_to_probs(ste_pm, Act[te_i], Msk[te_i], temp=tb)
        perm_p[sp["te_pos_in_eval"]] = pte_pm
        perm_thrs.append(float(thr))
    met_pm = E1_21.eval_panel_metrics(dname, [perm_p], [float(np.median(perm_thrs))], pack["eval_meta_pack"])
    ctrl_rows.append({
        "backbone": bkey, "dataset": dname, "panel": "shortcut_control",
        "control_id": "CTRL_SCOPE_PERM_on_R1_cos", "is_oracle": False, "train_frac": 1.0, **met_pm,
    })

    # ORACLE_FAMILY_LOOKUP (explicitly labeled is_oracle=True, offline reference only!)
    p_orac = np.zeros(pack["eval_len"], dtype=np.float64)
    for pos_k, gi in enumerate(ev_i):
        gm = Msk[int(gi)] & (Gapp[int(gi)] > 0.5)
        s_val = float(Act[int(gi), gm].mean()) if np.any(gm) else 0.0
        p_orac[pos_k] = np.clip((s_val + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
    met_or = E1_21.eval_panel_metrics(dname, [p_orac], [0.5], pack["eval_meta_pack"])
    ctrl_rows.append({
        "backbone": bkey, "dataset": dname, "panel": "offline_oracle_reference",
        "control_id": "ORACLE_FAMILY_LOOKUP", "is_oracle": True, "train_frac": 1.0, **met_or,
    })

    # Learning curves (25%, 50%, 100%) on REG for A1_cos_raw, A3_f3_256_sep_W/A, A4_f3_full_W/A, A5_n1_logreg
    for frac in (0.25, 0.50, 1.00):
        for arm_id in ("A1_cos_raw", "A3_f3_256_sep_W", "A3_f3_256_sep_A", "A4_f3_full_W", "A4_f3_full_A", "A5_n1_logreg"):
            if frac == 1.00 and ("REG", arm_id) in saved_oof_cache:
                ent = saved_oof_cache[("REG", arm_id)]
                met_lc = ent["met"]
                n_tr_tot = int(np.mean([len(sp["tr_i"]) for sp in pack["splits"]]))
            else:
                n_s = 1 if arm_id in ("A1_cos_raw", "A5_n1_logreg") else len(proto["seeds"])
                oof_p = [np.zeros(pack["eval_len"], dtype=np.float64) for _ in range(n_s)]
                oof_rel = [np.zeros((pack["eval_len"], Msk.shape[1]), dtype=np.float32) for _ in range(n_s)] if arm_id != "A5_n1_logreg" else None
                thrs_acc = [[] for _ in range(n_s)]
                tr_counts = []
                for sp in pack["splits"]:
                    tr_i = sp["tr_i"]
                    if frac < 0.999:
                        gids = np.array([C19.profile_id(meta[int(i)]["doc_id"]) if dname == "quasileak" else meta[int(i)]["doc_id"] for i in tr_i])
                        n_g_tot = len(set(gids.tolist()))
                        y_tr_s = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
                        sel = C21.select_size_matched_groups(gids, y_tr_s, int(round(len(tr_i) * frac)), max(2, int(round(n_g_tot * frac))), float(y_tr_s.mean()), seed=700 + int(frac * 100) + sp["fold"])
                        tr_use = tr_i[sel]
                    else:
                        tr_use = tr_i
                    tr_counts.append(len(tr_use))
                    ps_l, ts_l, rs_l, _ = _fit_predict_arm_on_split(arm_id, dname, tr_use, sp["va_i"], sp["te_i"], pack, H_ns_all, H_ns_pair, unit_texts, rule_scope_texts, proto, device, 70 + sp["fold"])
                    for si in range(n_s):
                        oof_p[si][sp["te_pos_in_eval"]] = ps_l[si]
                        thrs_acc[si].append(ts_l[si])
                        if oof_rel is not None and rs_l is not None:
                            oof_rel[si][sp["te_pos_in_eval"]] = rs_l[si]
                med_t = [float(np.median(tl)) for tl in thrs_acc]
                met_lc = E1_21.eval_panel_metrics(dname, oof_p, med_t, pack["eval_meta_pack"], oof_rel, Gapp[ev_i], Msk[ev_i])
                n_tr_tot = int(round(np.mean(tr_counts)))
            ctrl_rows.append({
                "backbone": bkey, "dataset": dname, "panel": "learning_curve",
                "control_id": f"LC_{arm_id}", "is_oracle": False, "train_frac": frac,
                "n_train_units": n_tr_tot, **met_lc,
            })

    return fam_rows, ctrl_rows, strata_rows


# ----------------------------------------------------------------------------------------------------------------
# 4. E2.4 Offline 2x2 Applicability x Action Factorial Oracle Diagnostic
# ----------------------------------------------------------------------------------------------------------------
def run_e2_4_oracle_factorial(
    bkey: str, dname: str, pack: dict[str, Any], saved_oof_cache: dict[tuple[str, str], dict[str, Any]],
) -> list[dict]:
    rows: list[dict] = []
    meta = pack["meta"]
    Act, Msk, Gapp = pack["Act"], pack["Msk"], pack["Gapp"]
    ev_i = pack["eval_indices"]
    deriv_note = (
        "metadata_derived_exact_attr_scope_match"
        if dname == "quasileak"
        else "metadata_derived_attr_name_or_value_substring_match_plus_default_rule"
    )

    # Gold rule action array: on gold-applicable rules set action to verified unit gold action (2*y - 1);
    # non-applicable rules keep parsed action.
    y_ev = np.array([meta[int(i)]["label"] for i in ev_i], dtype=int)
    act_parsed_ev = Act[ev_i]
    msk_ev = Msk[ev_i]
    gapp_ev = Gapp[ev_i]
    act_gold_ev = act_parsed_ev.copy()
    gold_unit_act = (2.0 * y_ev - 1.0).astype(np.float32)
    for r_i in range(len(ev_i)):
        gm = msk_ev[r_i] & (gapp_ev[r_i] > 0.5)
        if np.any(gm):
            act_gold_ev[r_i, gm] = gold_unit_act[r_i]

    # Gold normalized applicability weights alpha_gold (uniform across multiple applicable rules when >1 apply)
    alpha_gold = np.zeros_like(gapp_ev, dtype=np.float64)
    n_multi_gold = 0
    n_no_gold = 0
    for r_i in range(len(ev_i)):
        gm = msk_ev[r_i] & (gapp_ev[r_i] > 0.5)
        cnt = int(gm.sum())
        if cnt > 1:
            n_multi_gold += 1
        if cnt > 0:
            alpha_gold[r_i, gm] = 1.0 / float(cnt)
        else:
            n_no_gold += 1
            vc = int(msk_ev[r_i].sum())
            if vc > 0:
                alpha_gold[r_i, msk_ev[r_i]] = 1.0 / float(vc)

    for reg_tag in ("REG", "U-DOC"):
        for arm_id in ("A1_cos_raw", "A3_f3_256_sep_W", "A3_f3_256_sep_A", "A4_f3_full_W", "A4_f3_full_A", "A7_lexical_bm25"):
            ent = saved_oof_cache.get((reg_tag, arm_id))
            if ent is None or ent.get("rel_ens") is None:
                continue
            rel_ens = ent["rel_ens"]
            thr = float(ent["thr"])
            # Predicted alpha from rel_ens via exact softmax
            rl_m = np.where(msk_ev, rel_ens.astype(np.float64), -1e9)
            mx = np.max(rl_m, axis=-1, keepdims=True)
            ex = np.where(msk_ev, np.exp(np.clip(rl_m - mx, -80.0, 80.0)), 0.0)
            alpha_pred = ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))

            base_auroc = None
            for rel_src, act_src, scope_lbl, is_orac, al_use, act_use in [
                ("Predicted", "Parsed", "Non-oracle baseline", False, alpha_pred, act_parsed_ev),
                ("Gold", "Parsed", "Offline applicability oracle (metadata-derived)", True, alpha_gold, act_parsed_ev),
                ("Predicted", "Gold", "Offline action oracle", True, alpha_pred, act_gold_ev),
                ("Gold", "Gold", "Offline joint reference (metadata-derived)", True, alpha_gold, act_gold_ev),
            ]:
                s_signed = np.sum(al_use * act_use, axis=-1)
                probs = np.clip((s_signed + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
                thr_use = thr if not is_orac else 0.5
                met = E1_21.eval_panel_metrics(dname, [probs], [thr_use], pack["eval_meta_pack"])
                if rel_src == "Predicted" and act_src == "Parsed":
                    base_auroc = met.get("auroc")
                delta_au = (round(met["auroc"] - base_auroc, 6) if (base_auroc is not None and met.get("auroc") is not None) else None)
                rows.append({
                    "backbone": bkey, "dataset": dname, "regime": reg_tag, "arm_id": arm_id,
                    "relevance_source": rel_src, "action_source": act_src, "scope_label": scope_lbl,
                    "is_oracle": is_orac, "applicability_derivation": deriv_note,
                    "n_multi_gold_units": n_multi_gold, "n_no_gold_units": n_no_gold,
                    "delta_auroc_vs_pred_parsed": delta_au, **met,
                })
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Main Execution per Backbone & Merge
# ----------------------------------------------------------------------------------------------------------------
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
        keys = ["transfer", "training_support", "family_probe", "shortcut_controls", "rule_ranking_strata", "oracle_factorial"]
        merged = {k: [] for k in keys}
        fold_manifest = {"week": 21, "datasets": {}}
        for bkey in ("B1", "B2"):
            sp = shard_dir / f"e2_{bkey}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                for k in keys:
                    if k == "training_support" and bkey == "B2":
                        continue  # training_support is backbone-independent (dataset splits)
                    merged[k].extend(d.get(k, []))
                if bkey == "B1":
                    fold_manifest["datasets"] = d.get("fold_manifest", {})
        E1_21.write_csv_rows(out_dir / "transfer_metrics.csv", merged["transfer"])
        E1_21.write_csv_rows(out_dir / "training_support.csv", merged["training_support"])
        E1_21.write_csv_rows(out_dir / "family_probe_metrics.csv", merged["family_probe"])
        E1_21.write_csv_rows(out_dir / "shortcut_controls.csv", merged["shortcut_controls"])
        E1_21.write_csv_rows(out_dir / "rule_ranking_strata.csv", merged["rule_ranking_strata"])
        E1_21.write_csv_rows(out_dir / "oracle_factorial_metrics.csv", merged["oracle_factorial"])
        C21.write_json(out_dir / "transfer_fold_manifest.json", fold_manifest)
        print(f"[W21 E2 Merge] Wrote all 7 E2 artifacts under {out_dir}: " + ", ".join(f"{k}={len(merged[k])}" for k in keys), flush=True)
        return

    assert args.backbone in ("B1", "B2"), "--backbone required unless --merge"
    t0 = time.time()
    bkey = args.backbone
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    pred_dir = WS / proto["runs_dir"] / "predictions" / "e2"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    all_transfer, all_support, all_fam, all_ctrl, all_strata, all_oracle = [], [], [], [], [], []
    fold_manifest_out = {}

    arms_all = [
        "A0_prior", "A0_uniform", "A1_cos_raw", "A1_cos_hist",
        "A2_shared_pca256_cos", "A2_shared_rand256_cos",
        "A3_f3_256_sep_W", "A3_f3_256_sep_A", "A3_f3_256_shared_W", "A3_f3_256_shared_A",
        "A4_f3_full_W", "A4_f3_full_A", "A5_n1_logreg",
        "A6_ns_all_cos", "A6_ns_all_f3_W", "A6_ns_all_f3_A",
        "A6_ns_pair_cos", "A6_ns_pair_f3_W", "A6_ns_pair_f3_A",
        "A7_lexical_bm25",
    ]
    save_pred_arms = {
        "A1_cos_raw", "A1_cos_hist", "A2_shared_pca256_cos", "A3_f3_256_sep_W", "A3_f3_256_sep_A",
        "A3_f3_256_shared_A", "A4_f3_full_W", "A4_f3_full_A", "A5_n1_logreg",
        "A6_ns_all_cos", "A6_ns_all_f3_A", "A6_ns_pair_cos", "A6_ns_pair_f3_A", "A7_lexical_bm25",
    }

    for dname in ("quasileak", "privasis"):
        _PROJ_CACHE.clear()
        print(f"[W21 E2/{bkey}/{dname}] Loading features & building transfer folds...", flush=True)
        pack = E1_21.load_dataset_splits(WS, proto, bkey, dname, prim_l)
        ns_all_pt = torch.load(WS / proto["datasets"][dname]["w20_ns_all_cache"].format(backbone=bkey, layer=prim_l), map_location="cpu", weights_only=False)
        H_ns_all = ns_all_pt["NS_all"][:, ns_all_pt["layers_1idx"].index(prim_l), :].float().numpy()
        H_ns_pair, _ = E1_21._load_ns_pair_3d(WS, proto, bkey, dname, pack)

        # Precompute unit texts & parsed scope texts per meta row for A7 lexical matcher & strata
        doc_texts = {d["doc_id"]: d["text"] for d in C18.load_jsonl(WS / "runs/w18/canonical_docs.jsonl") if d["dataset"] == dname}
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda s: C19.parse_privasis_policy_rules(s, is_bulleted=("\n" in s)))
        parsed_pols = [parser(p) for p in pack["uniq_pols"]]
        unit_texts, rule_scope_texts = [], []
        for mi, m in enumerate(pack["meta"]):
            txt = doc_texts.get(m["doc_id"], "")
            unit_texts.append(" ".join(txt[a:b] for a, b in m.get("char_spans", [])))
            scs = [rl["scope_text"] for rl in parsed_pols[int(pack["q_idx"][mi])]["rules"]]
            if dname == "privasis":
                scs.append(E34_19.DEFAULT_SCOPE_TEXT)
            rule_scope_texts.append(scs)

        regimes, sup_rows = build_transfer_folds(dname, pack, proto)
        all_support.extend(sup_rows)
        fold_manifest_out[dname] = {
            reg: [{"fold": f["fold"], "held_families": f.get("held_families"), "status": f.get("status")} for f in flist]
            for reg, flist in regimes.items()
        }

        Gapp, Msk, ev_i = pack["Gapp"], pack["Msk"], pack["eval_indices"]
        M = Msk.shape[1]
        N_ev = pack["eval_len"]
        n_half_ev = N_ev // 2
        saved_oof_cache: dict[tuple[str, str], dict[str, Any]] = {}

        # Run every arm across REG, REG_on_held, U-LABEL, U-DOC, U-TEXT, SIZE, RAND
        reg_order = ["REG", "REG_on_held", "U-LABEL", "U-DOC", "U-TEXT", "SIZE", "RAND"]
        for arm_id in arms_all:
            t_arm = time.time()
            reg_full_oof: dict[str, Any] = {}  # stores REG OOF probs/rel for slicing Privasis REG_on_held & QuasiLeak REG_on_held

            for reg_name in reg_order:
                flist = regimes[reg_name]
                if all(f.get("status") == "UNSUPPORTED_SPLIT" for f in flist):
                    all_transfer.append({
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "regime": reg_name, "row_type": "fold_mean_sd", "fold": "ALL", "held_families": "ALL",
                        "arm_id": arm_id, "status": "UNSUPPORTED_SPLIT", "note": flist[0].get("note", ""),
                    })
                    continue

                fold_metrics_list = []
                # Pooled OOF assembly (disjoint across all folds!)
                can_pool = reg_name in ("REG", "REG_on_held", "U-LABEL", "U-DOC", "U-TEXT", "SIZE", "RAND")
                oof_p_pool = np.full(N_ev, np.nan, dtype=np.float64)
                oof_rel_pool = np.full((N_ev, M), np.nan, dtype=np.float32)
                has_rel = False
                thrs_pool = []

                for fspec in flist:
                    fi = fspec["fold"]
                    held_str = "|".join(fspec.get("held_families", []))
                    if fspec.get("status") == "UNSUPPORTED_SPLIT":
                        all_transfer.append({
                            "backbone": bkey, "dataset": dname, "layer": prim_l,
                            "regime": reg_name, "row_type": "fold", "fold": fi, "held_families": held_str,
                            "arm_id": arm_id, "status": "UNSUPPORTED_SPLIT",
                        })
                        continue

                    # Fast exact reuse of REG predictions for REG_on_held (exact same trained REG model!)
                    if reg_name == "REG_on_held" and reg_full_oof:
                        pos_h = fspec["oof_te_o_pos"] if dname == "quasileak" else fspec["oof_u_pos"]
                        idx2 = np.concatenate([pos_h, n_half_ev + pos_h])
                        ps_l = [p[idx2] for p in reg_full_oof["seed_probs"]]
                        ts_l = reg_full_oof["seed_thrs"]
                        rs_l = [r[idx2] for r in reg_full_oof["seed_rel"]] if reg_full_oof["seed_rel"] is not None else None
                        # Map back to fspec['te_i'] for applicability metrics
                        fspec_eval = dict(fspec)
                        if "te_i" not in fspec_eval:
                            fspec_eval["te_i"] = ev_i[idx2]
                    elif reg_name == "SIZE" and dname == "privasis":
                        # Privasis SIZE uses 5 doc-disjoint subfolds so test docs NEVER appear in train while family IS present
                        n_fam = len(fspec["oof_u_pos"])
                        n_s = 1 if arm_id in ("A0_prior", "A0_uniform", "A1_cos_raw", "A1_cos_hist", "A2_shared_pca256_cos", "A2_shared_rand256_cos", "A5_n1_logreg", "A6_ns_all_cos", "A6_ns_pair_cos", "A7_lexical_bm25") else len(proto["seeds"])
                        ps_l = [np.zeros(2 * n_fam, dtype=np.float64) for _ in range(n_s)]
                        rs_l_acc = [np.zeros((2 * n_fam, M), dtype=np.float32) for _ in range(n_s)]
                        has_r_sub = False
                        ts_acc = [[] for _ in range(n_s)]
                        for sbi, sf in enumerate(fspec["subfolds"]):
                            p_s, t_s, r_s, _ = _fit_predict_arm_on_split(arm_id, dname, sf["tr_i"], sf["va_i"], sf["te_i"], pack, H_ns_all, H_ns_pair, unit_texts, rule_scope_texts, proto, args.device, 900 + 20 * fi + sbi)
                            pf_pos = sf["pos_in_fam"]
                            nf_sub = len(pf_pos)
                            for si in range(len(p_s)):
                                ps_l[si][pf_pos] = p_s[si][:nf_sub]
                                ps_l[si][n_fam + pf_pos] = p_s[si][nf_sub:]
                                ts_acc[si].append(t_s[si])
                                if r_s is not None:
                                    has_r_sub = True
                                    rs_l_acc[si][pf_pos] = r_s[si][:nf_sub]
                                    rs_l_acc[si][n_fam + pf_pos] = r_s[si][nf_sub:]
                        ts_l = [float(np.median(tl)) for tl in ts_acc]
                        rs_l = rs_l_acc if has_r_sub else None
                        fspec_eval = fspec
                    else:
                        ps_l, ts_l, rs_l, _ = _fit_predict_arm_on_split(arm_id, dname, fspec["tr_i"], fspec["va_i"], fspec["te_i"], pack, H_ns_all, H_ns_pair, unit_texts, rule_scope_texts, proto, args.device, 21 + 10 * fi)
                        fspec_eval = fspec

                    fmet = _eval_fold_output(dname, fspec_eval, ps_l, ts_l, rs_l, Gapp, Msk)
                    fold_metrics_list.append(fmet)
                    all_transfer.append({
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "regime": reg_name, "row_type": "fold", "fold": fi, "held_families": held_str,
                        "arm_id": arm_id, **fmet,
                    })

                    # Scatter into pooled OOF array
                    if can_pool:
                        pos_h = fspec["oof_te_o_pos"] if dname == "quasileak" else fspec["oof_u_pos"]
                        idx2 = np.concatenate([pos_h, n_half_ev + pos_h])
                        p_ens_f = np.mean(np.stack(ps_l, axis=0), axis=0)
                        oof_p_pool[idx2] = p_ens_f
                        thrs_pool.append(float(np.median(ts_l)))
                        if rs_l is not None:
                            has_rel = True
                            oof_rel_pool[idx2] = np.mean(np.stack(rs_l, axis=0), axis=0)

                    # Store REG full predictions across folds for REG_on_held reuse
                    if reg_name == "REG":
                        if not reg_full_oof:
                            reg_full_oof = {
                                "seed_probs": [np.zeros(N_ev, dtype=np.float64) for _ in ps_l],
                                "seed_thrs_acc": [[] for _ in ps_l],
                                "seed_rel": ([np.zeros((N_ev, M), dtype=np.float32) for _ in rs_l] if rs_l is not None else None),
                            }
                        pos_h = fspec["oof_te_o_pos"] if dname == "quasileak" else fspec["oof_u_pos"]
                        idx2 = np.concatenate([pos_h, n_half_ev + pos_h])
                        for si in range(len(ps_l)):
                            reg_full_oof["seed_probs"][si][idx2] = ps_l[si]
                            reg_full_oof["seed_thrs_acc"][si].append(ts_l[si])
                            if rs_l is not None and reg_full_oof["seed_rel"] is not None:
                                reg_full_oof["seed_rel"][si][idx2] = rs_l[si]

                if reg_name == "REG" and reg_full_oof:
                    reg_full_oof["seed_thrs"] = [float(np.median(tl)) for tl in reg_full_oof["seed_thrs_acc"]]

                # Emit fold mean +- SD summary row
                if fold_metrics_list:
                    summary_r: dict[str, Any] = {
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "regime": reg_name, "row_type": "fold_mean_sd", "fold": f"MEAN_{len(fold_metrics_list)}",
                        "held_families": "ALL_FOLDS", "arm_id": arm_id, "status": "COMPLETED",
                        "n": int(sum(x.get("n", 0) for x in fold_metrics_list)),
                    }
                    for mk in ("auroc", "auprc", "macro_f1", "balanced_accuracy", "within_policy_auroc", "auroc_strict_hk",
                               "paired_flip", "unaffected_both_correct", "paraphrase_flip", "paraphrase_both_correct",
                               "app_auroc", "app_auprc", "top1_acc", "recall_at_3", "mrr"):
                        vs = [x[mk] for x in fold_metrics_list if x.get(mk) is not None]
                        if vs:
                            summary_r[mk] = float(np.mean(vs))
                            summary_r[f"{mk}_sd"] = float(np.std(vs, ddof=0))
                    all_transfer.append(summary_r)

                # Emit pooled OOF row (exact disjoint coverage over evaluation IDs!)
                if can_pool and not np.any(np.isnan(oof_p_pool)):
                    thr_p = float(np.median(thrs_pool))
                    rel_p_arg = [oof_rel_pool] if has_rel else None
                    pmet = E1_21.eval_panel_metrics(dname, [oof_p_pool], [thr_p], pack["eval_meta_pack"], rel_p_arg, Gapp[ev_i], Msk[ev_i])
                    all_transfer.append({
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "regime": reg_name, "row_type": "pooled_oof", "fold": "POOLED_OOF",
                        "held_families": "ALL_DISJOINT", "arm_id": arm_id, **pmet,
                    })
                    if reg_name in ("REG", "REG_on_held", "U-DOC", "U-LABEL", "U-TEXT", "SIZE"):
                        saved_oof_cache[(reg_name, arm_id)] = {
                            "probs_ens": oof_p_pool.copy(), "thr": thr_p,
                            "rel_ens": (oof_rel_pool.copy() if has_rel else None), "met": pmet,
                        }
                        if arm_id in save_pred_arms:
                            E1_21.save_pred_npz(pred_dir, f"{bkey}__{dname}__e2_{reg_name}_{arm_id}", oof_p_pool, thr_p, (oof_rel_pool if has_rel else None))

            print(f"  [E2/{bkey}/{dname}] {arm_id} done in {time.time() - t_arm:.1f}s", flush=True)

        # E2.3 Family probes, hard-negative strata, shortcut controls & learning curves
        print(f"[W21 E2.3/{bkey}/{dname}] Family probes, strata, shortcut controls & learning curves...", flush=True)
        fr, cr, sr = run_e2_3_diagnostics(bkey, dname, pack, H_ns_all, H_ns_pair, unit_texts, rule_scope_texts, saved_oof_cache, proto, args.device)
        all_fam.extend(fr); all_ctrl.extend(cr); all_strata.extend(sr)

        # E2.4 Offline 2x2 applicability x action factorial
        print(f"[W21 E2.4/{bkey}/{dname}] Offline 2x2 applicability x action factorial...", flush=True)
        orac_r = run_e2_4_oracle_factorial(bkey, dname, pack, saved_oof_cache)
        all_oracle.extend(orac_r)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C21.write_json(shard_dir / f"e2_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "fold_manifest": fold_manifest_out,
        "transfer": all_transfer, "training_support": all_support,
        "family_probe": all_fam, "shortcut_controls": all_ctrl,
        "rule_ranking_strata": all_strata, "oracle_factorial": all_oracle,
    })
    print(f"[W21 E2/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | rows: transfer={len(all_transfer)} fam={len(all_fam)} ctrl={len(all_ctrl)} oracle={len(all_oracle)}", flush=True)


if __name__ == "__main__":
    main()
