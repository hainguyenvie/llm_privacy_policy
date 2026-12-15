"""Week 23 GPU Training, Screening, Ablations, Sanitization Generation & Diagnostics (E1–E9).

Runs once per backbone (B1 on session 1, B2 on session 2 in parallel) using cached features from
runs/w23/features/{backbone}/. Strictly enforces:
  - Validation-only hyperparameter, layout, objective, and threshold selection (NEVER test-selected)
  - Train-only standardization and train-only PCA-128 target projections
  - Strict separation of gold-unit decision metrics, ORACLE_UNIT_SANITIZATION, and AUTO_UNIT_SANITIZATION
  - Preservation of all attempted arms (including negative/null results and controls)
  - Zero raw sensitive text exported in predictions/logs (pseudonymous IDs + metrics only)

Outputs under runs/w23/results/{backbone}/ and runs/w23/sanitized/{backbone}/:
  - e1_layout_and_targets.json
  - e2_predictive.json
  - e3_geometry.json
  - e4_implicit_group.json
  - e5_distribution.json
  - e6_combos.json
  - e7_sanitization_metrics.json + sanitized/{backbone}/{arm}__{proto}__{slice}.jsonl
  - e8_diagnostics.json
  - e9_unseen_family.json
  - checkpoints/{arm}.pt
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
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
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w22_common as C22  # noqa: E402
import w23_common as C23  # noqa: E402


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------------------------
# 1. Dataset Pack Builders (Flattened Unit Tensors + View Pairs + Doc-Group Indices)
# ----------------------------------------------------------------------------------------------------------------
def build_quasileak_pack(sp_pt: dict, tc_pt: dict | None, layout: str = "L1", include_teachers: bool = True) -> dict[str, Any]:
    """Assemble QuasiLeak cue-level tensors across train/val/test x (orig, reas), plus paired views & doc groups."""
    meta_docs = sp_pt["meta"]
    L_map = sp_pt[layout]
    ro_map = sp_pt["L1_reord"]
    ir_map = sp_pt["L1_irrel"]

    M_max = max(len(d["canon_scopes"]) for d in meta_docs)
    D = next(iter(L_map.values()))["H"].shape[1]

    H_list, V_list, H_ro_list, V_ro_list, H_ir_list, V_ir_list = [], [], [], [], [], []
    act_list, rmsk_list, app_list, kn_list, y_list = [], [], [], [], []
    c0_list, c1v1_list, c1avg_list, c2_list, d7_list, yn_list = [], [], [], [], [], []
    c3_list, c4_list = [], []
    u_meta: list[dict[str, Any]] = []
    doc_arm_units: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    pair_orig_to_reas: dict[int, int] = {}

    for dr in meta_docs:
        did = dr["id"]
        sp = dr["split"]
        U = len(dr["units"])
        if U == 0:
            continue
        if layout == "N1":
            lo_o = L_map[f"{did}__orig"]
            lo_r = L_map[f"{did}__reas"]
            H_o = lo_o["H"].astype(np.float16)
            H_r = lo_r["H"].astype(np.float16)
            # N1 has 1 whole-policy vector -> broadcast across M scopes so shapes match
            V_o = np.repeat(lo_o["V"].astype(np.float16), len(dr["canon_scopes"]), axis=0)
            V_r = np.repeat(lo_r["V"].astype(np.float16), len(dr["canon_scopes"]), axis=0)
        else:
            lo = L_map[did]
            H_o = H_r = lo["H"].astype(np.float16)
            V_o = V_r = lo["V"].astype(np.float16)

        ro = ro_map[did]
        ir = ir_map[did]
        H_ro = ro["H"].astype(np.float16)
        V_ro_rev = ro["V"].astype(np.float16)[::-1].copy()  # un-reverse scope order so slot j matches canon scope j!
        H_ir = ir["H"].astype(np.float16)
        V_ir = ir["V"].astype(np.float16)[: len(dr["canon_scopes"])]  # first M slots match canon scopes

        has_c34 = False
        if include_teachers and tc_pt is not None:
            t_c0 = tc_pt["C0"][did].astype(np.float16)
            t_v1 = tc_pt["C1_v1"][did].astype(np.float16)
            t_avg = tc_pt["C1_avg"][did].astype(np.float16)
            t_c2 = tc_pt["C2"][did].astype(np.float16)
            t_d7 = tc_pt["D7"][did].astype(np.float32)
            t_yn = tc_pt["yesno"][did].astype(np.float32)
            has_c34 = did in tc_pt["C3"]
            t_c3 = tc_pt["C3"][did].astype(np.float16) if has_c34 else np.zeros_like(t_c2)
            t_c4 = tc_pt["C4"][did].astype(np.float16) if has_c34 else np.zeros_like(t_c2)

        M = len(dr["canon_scopes"])
        orig_idxs = []
        for arm in ("orig", "reas"):
            H_arm = H_o if arm == "orig" else H_r
            V_arm = V_o if arm == "orig" else V_r
            acts = dr["actions_orig"] if arm == "orig" else dr["actions_reas"]
            for ui, u in enumerate(dr["units"]):
                g_idx = len(u_meta)
                if arm == "orig":
                    orig_idxs.append(g_idx)
                else:
                    pair_orig_to_reas[orig_idxs[ui]] = g_idx

                doc_arm_units[(did, arm)].append(g_idx)
                H_list.append(H_arm[ui])
                H_ro_list.append(H_ro[ui])
                H_ir_list.append(H_ir[ui])

                vp = np.zeros((M_max, D), dtype=np.float16); vp[:M] = V_arm
                vro = np.zeros((M_max, D), dtype=np.float16); vro[:M] = V_ro_rev
                vir = np.zeros((M_max, D), dtype=np.float16); vir[:M] = V_ir
                V_list.append(vp); V_ro_list.append(vro); V_ir_list.append(vir)

                ap = np.zeros(M_max, dtype=np.float32); ap[:M] = acts
                rm = np.zeros(M_max, dtype=bool); rm[:M] = True
                ga = np.full(M_max, -1.0, dtype=np.float32)
                km = np.zeros(M_max, dtype=bool)
                fam = u["family"].lower()
                for j, sc in enumerate(dr["canon_scopes"]):
                    ga[j] = 1.0 if sc.lower() == fam else 0.0
                    km[j] = True
                act_list.append(ap); rmsk_list.append(rm); app_list.append(ga); kn_list.append(km)
                y_val = int(u["label"]) if arm == "orig" else int(dr["y_reas"][ui])
                y_list.append(y_val)

                if include_teachers and tc_pt is not None:
                    c0_list.append(t_c0[ui])
                    for arr_out, src in [(c1v1_list, t_v1[ui]), (c1avg_list, t_avg[ui]), (c2_list, t_c2[ui]), (c3_list, t_c3[ui]), (c4_list, t_c4[ui])]:
                        tmp = np.zeros((M_max, D), dtype=np.float16); tmp[:M] = src
                        arr_out.append(tmp)
                    d7p = np.zeros((M_max, 5), dtype=np.float32); d7p[:M] = t_d7[ui]
                    ynp = np.zeros(M_max, dtype=np.float32); ynp[:M] = t_yn[ui]
                    d7_list.append(d7p); yn_list.append(ynp)

                u_meta.append({
                    "idx": g_idx, "doc_id": did, "profile_id": dr["profile_id"], "split": sp, "arm": arm,
                    "arm_key": f"{did}__{arm}", "group_id": u["group_id"], "cue_id": u["cue_id"],
                    "family": fam, "label": y_val,
                    "is_neutral": bool(u["is_neutral"] if arm == "orig" else dr["is_neutral_reas"][ui]),
                    "is_verified_conjunctive": bool(u["is_verified_conjunctive"]),
                    "start": u["start"], "end": u["end"], "unit_pos_in_doc": ui / max(1.0, float(U - 1)),
                    "has_c34": has_c34,
                })

    # Build doc-arm verified group structures for E4 G0-G3
    doc_arm_groups = []
    for (did, arm), uidxs in doc_arm_units.items():
        by_gid = collections.defaultdict(list)
        for local_i, gi in enumerate(uidxs):
            by_gid[u_meta[gi]["group_id"]].append((local_i, gi))
        grps = []
        for gid, pairs in by_gid.items():
            l_idxs = [p[0] for p in pairs]
            g0 = u_meta[pairs[0][1]]
            grps.append({
                "group_id": gid,
                "family": g0["family"],
                "unit_indices": l_idxs,
                "global_indices": [p[1] for p in pairs],
                "is_hide": bool(g0["label"] == 1),
                "is_verified_conjunctive": bool(g0["is_verified_conjunctive"]),
            })
        doc_arm_groups.append({
            "doc_id": did, "arm": arm, "split": u_meta[uidxs[0]]["split"],
            "profile_id": u_meta[uidxs[0]]["profile_id"],
            "global_indices": uidxs, "groups": grps,
        })

    orig_idx = np.array(sorted(pair_orig_to_reas.keys()), dtype=np.int64)
    reas_idx = np.array([pair_orig_to_reas[i] for i in orig_idx], dtype=np.int64)

    pack = {
        "dataset": "quasileak", "layout": layout, "D": D, "M_max": M_max,
        "protect_only": False, "abstract_as_protect": False,
        "H": np.stack(H_list), "V": np.stack(V_list),
        "H_reord": np.stack(H_ro_list), "V_reord": np.stack(V_ro_list),
        "H_irrel": np.stack(H_ir_list), "V_irrel": np.stack(V_ir_list),
        "actions": np.stack(act_list), "rule_mask": np.stack(rmsk_list),
        "gold_app": np.stack(app_list), "known_mask": np.stack(kn_list),
        "y_dec": np.array(y_list, dtype=np.int64),
        "meta": u_meta, "doc_arm_groups": doc_arm_groups,
        "pair_orig_idx": orig_idx, "pair_reas_idx": reas_idx,
        "raw_meta_docs": meta_docs,
    }
    if include_teachers and tc_pt is not None:
        pack.update({
            "C0": np.stack(c0_list), "C1_v1": np.stack(c1v1_list), "C1_avg": np.stack(c1avg_list),
            "C2": np.stack(c2_list), "C3": np.stack(c3_list), "C4": np.stack(c4_list),
            "D7": np.stack(d7_list), "yesno": np.stack(yn_list),
        })
    return pack


def build_privasis_pack(sp_pt: dict, tc_pt: dict | None, layout: str = "L1", include_teachers: bool = True) -> dict[str, Any]:
    """Assemble Privasis-Zero unit tensors across 300 docs x (base, smoothed) with 5-fold doc CV metadata."""
    meta_docs = sp_pt["meta"]
    L_map = sp_pt[layout]
    ro_map = sp_pt["L1_reord"]
    ir_map = sp_pt["L1_irrel"]

    M_max = max(max(len(d["scopes_base"]), len(d["scopes_smoothed"])) for d in meta_docs)
    D = next(iter(L_map.values()))["H"].shape[1]

    H_list, V_list, H_ro_list, V_ro_list, H_ir_list, V_ir_list = [], [], [], [], [], []
    act_list, rmsk_list, app_list, kn_list, y_list = [], [], [], [], []
    c0_list, c1v1_list, c1avg_list, c2_list, d7_list, yn_list = [], [], [], [], [], []
    c3_list, c4_list = [], []
    u_meta: list[dict[str, Any]] = []
    pair_base_to_smooth: dict[int, int] = {}

    for dr in meta_docs:
        did = dr["id"]
        U = len(dr["units"])
        if U == 0:
            continue
        t_c0 = tc_pt["C0"][did].astype(np.float16) if (include_teachers and tc_pt is not None) else None
        base_idxs = []
        for arm in ("base", "smoothed"):
            ak = f"{did}__{arm}"
            lo = L_map[ak]
            H_arm = lo["H"].astype(np.float16)
            scs = dr[f"scopes_{arm}"]
            M = len(scs)
            if layout == "N1":
                V_arm = np.repeat(lo["V"].astype(np.float16), M, axis=0)
            else:
                V_arm = lo["V"].astype(np.float16)
            acts = dr[f"actions_{arm}"]
            apps = dr[f"app_{arm}"]
            kns = dr[f"known_{arm}"]

            ro = ro_map[did]
            ir = ir_map[did]
            H_ro = ro["H"].astype(np.float16) if arm == "base" else H_arm
            V_ro = ro["V"].astype(np.float16)[::-1].copy() if arm == "base" else V_arm
            H_ir = ir["H"].astype(np.float16) if arm == "base" else H_arm
            V_ir = ir["V"].astype(np.float16)[:M] if arm == "base" else V_arm

            has_c34 = False
            if include_teachers and tc_pt is not None:
                t_v1 = tc_pt["C1_v1"][ak].astype(np.float16)
                t_avg = tc_pt["C1_avg"][ak].astype(np.float16)
                t_c2 = tc_pt["C2"][ak].astype(np.float16)
                t_d7 = tc_pt["D7"][ak].astype(np.float32)
                t_yn = tc_pt["yesno"][ak].astype(np.float32)
                has_c34 = ak in tc_pt["C3"]
                t_c3 = tc_pt["C3"][ak].astype(np.float16) if has_c34 else np.zeros_like(t_c2)
                t_c4 = tc_pt["C4"][ak].astype(np.float16) if has_c34 else np.zeros_like(t_c2)

            for ui, u in enumerate(dr["units"]):
                g_idx = len(u_meta)
                if arm == "base":
                    base_idxs.append(g_idx)
                else:
                    pair_base_to_smooth[base_idxs[ui]] = g_idx
                H_list.append(H_arm[ui]); H_ro_list.append(H_ro[ui]); H_ir_list.append(H_ir[ui])
                vp = np.zeros((M_max, D), dtype=np.float16); vp[:M] = V_arm
                vro = np.zeros((M_max, D), dtype=np.float16); vro[:M] = V_ro[:M]
                vir = np.zeros((M_max, D), dtype=np.float16); vir[:M] = V_ir[:M]
                V_list.append(vp); V_ro_list.append(vro); V_ir_list.append(vir)

                ap = np.zeros(M_max, dtype=np.float32); ap[:M] = acts
                rm = np.zeros(M_max, dtype=bool); rm[:M] = True
                ga = np.full(M_max, -1.0, dtype=np.float32)
                km = np.zeros(M_max, dtype=bool)
                n_a = min(M, len(apps[ui]))
                if n_a > 0:
                    ga[:n_a] = apps[ui][:n_a]
                    km[:n_a] = kns[ui][:n_a]
                act_list.append(ap); rmsk_list.append(rm); app_list.append(ga); kn_list.append(km)
                y_list.append(int(u["label"]))

                if include_teachers and tc_pt is not None:
                    c0_list.append(t_c0[ui])
                    for arr_out, src in [(c1v1_list, t_v1[ui]), (c1avg_list, t_avg[ui]), (c2_list, t_c2[ui]), (c3_list, t_c3[ui]), (c4_list, t_c4[ui])]:
                        tmp = np.zeros((M_max, D), dtype=np.float16); tmp[:M] = src
                        arr_out.append(tmp)
                    d7p = np.zeros((M_max, 5), dtype=np.float32); d7p[:M] = t_d7[ui]
                    ynp = np.zeros(M_max, dtype=np.float32); ynp[:M] = t_yn[ui]
                    d7_list.append(d7p); yn_list.append(ynp)

                u_meta.append({
                    "idx": g_idx, "doc_id": did, "fold": int(dr["fold"]), "arm": arm,
                    "arm_key": ak, "family": u["family"], "privasis_kind": u["privasis_kind"],
                    "label": int(u["label"]), "start": u["start"], "end": u["end"],
                    "has_c34": has_c34,
                })

    base_idx = np.array(sorted(pair_base_to_smooth.keys()), dtype=np.int64)
    smooth_idx = np.array([pair_base_to_smooth[i] for i in base_idx], dtype=np.int64)

    pack = {
        "dataset": "privasis", "layout": layout, "D": D, "M_max": M_max,
        "protect_only": False, "abstract_as_protect": True,
        "H": np.stack(H_list), "V": np.stack(V_list),
        "H_reord": np.stack(H_ro_list), "V_reord": np.stack(V_ro_list),
        "H_irrel": np.stack(H_ir_list), "V_irrel": np.stack(V_ir_list),
        "actions": np.stack(act_list), "rule_mask": np.stack(rmsk_list),
        "gold_app": np.stack(app_list), "known_mask": np.stack(kn_list),
        "y_dec": np.array(y_list, dtype=np.int64),
        "meta": u_meta,
        "pair_base_idx": base_idx, "pair_smooth_idx": smooth_idx,
        "raw_meta_docs": meta_docs,
    }
    if include_teachers and tc_pt is not None:
        pack.update({
            "C0": np.stack(c0_list), "C1_v1": np.stack(c1v1_list), "C1_avg": np.stack(c1avg_list),
            "C2": np.stack(c2_list), "C3": np.stack(c3_list), "C4": np.stack(c4_list),
            "D7": np.stack(d7_list), "yesno": np.stack(yn_list),
        })
    return pack


def build_simple_sp_pack(bench: str, sp_pt: dict, layout: str = "L1") -> dict[str, Any]:
    """Assemble RedacBench or PEEP single-pass pack."""
    meta_docs = sp_pt["meta"]
    L_map = sp_pt[layout]
    M_max = max(len(d["scopes"]) for d in meta_docs)
    D = next(iter(L_map.values()))["H"].shape[1]

    H_list, V_list, act_list, rmsk_list, app_list, kn_list, y_list, u_meta = [], [], [], [], [], [], [], []
    for dr in meta_docs:
        did = dr["id"]
        U = len(dr["units"])
        if U == 0:
            continue
        lo = L_map[did]
        H_arm = lo["H"].astype(np.float32)
        M = len(dr["scopes"])
        V_arm = np.repeat(lo["V"].astype(np.float32), M, axis=0) if layout == "N1" else lo["V"].astype(np.float32)
        for ui, u in enumerate(dr["units"]):
            H_list.append(H_arm[ui])
            vp = np.zeros((M_max, D), dtype=np.float32); vp[:M] = V_arm
            V_list.append(vp)
            ap = np.zeros(M_max, dtype=np.float32); ap[:M] = dr["actions"]
            rm = np.zeros(M_max, dtype=bool); rm[:M] = True
            ga = np.full(M_max, -1.0, dtype=np.float32)
            km = np.zeros(M_max, dtype=bool)
            n_a = min(M, len(dr["app"][ui]))
            if n_a > 0:
                ga[:n_a] = dr["app"][ui][:n_a]
                km[:n_a] = dr["known"][ui][:n_a]
            act_list.append(ap); rmsk_list.append(rm); app_list.append(ga); kn_list.append(km)
            y_list.append(int(u["label"]))
            u_meta.append({
                "idx": len(u_meta), "doc_id": did,
                "fold": int(dr.get("fold", -1)), "split": dr.get("split", "oof"),
                "arm_key": did, "label": int(u["label"]),
                "start": u["start"], "end": u["end"],
                "family": u.get("family", ""),
            })
    return {
        "dataset": bench, "layout": layout, "D": D, "M_max": M_max,
        "protect_only": (bench == "redacbench"), "abstract_as_protect": False,
        "H": np.stack(H_list), "V": np.stack(V_list),
        "actions": np.stack(act_list), "rule_mask": np.stack(rmsk_list),
        "gold_app": np.stack(app_list), "known_mask": np.stack(kn_list),
        "y_dec": np.array(y_list, dtype=np.int64),
        "meta": u_meta, "raw_meta_docs": meta_docs,
    }


# ----------------------------------------------------------------------------------------------------------------
# 2. Train-Only Standardization & Train-Only Teacher Target Projection (Zero Leakage!)
# ----------------------------------------------------------------------------------------------------------------
class TrainOnlyPreprocessor:
    """Fits standardization on H, V AND PCA-128 projections on detached teacher targets using TRAIN indices ONLY."""

    def __init__(self, target_dim: int = 128):
        self.target_dim = target_dim
        self.h_mu: np.ndarray | None = None
        self.h_sd: np.ndarray | None = None
        self.v_mu: np.ndarray | None = None
        self.v_sd: np.ndarray | None = None
        self.target_proj: dict[str, dict[str, Any]] = {}
        self._tcache: dict[tuple[int, str], np.ndarray] = {}
        self._hv_gpu_cache: collections.OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = collections.OrderedDict()

    def fit(self, pack: dict[str, Any], tr_idx: np.ndarray, fit_teachers: bool = True, target_subset: set[str] | None = None):
        H_tr = pack["H"][tr_idx].astype(np.float32)
        self.h_mu = H_tr.mean(axis=0, keepdims=True).astype(np.float32)
        self.h_sd = np.maximum(1e-5, H_tr.std(axis=0, keepdims=True)).astype(np.float32)

        rm_tr = pack["rule_mask"][tr_idx]
        V_tr = pack["V"][tr_idx][rm_tr].astype(np.float32)
        self.v_mu = V_tr.mean(axis=0, keepdims=True).astype(np.float32)
        self.v_sd = np.maximum(1e-5, V_tr.std(axis=0, keepdims=True)).astype(np.float32)

        if fit_teachers and "C2" in pack:
            want = target_subset if target_subset is not None else {"h_ctx", "delta_raw", "delta_pos", "delta_avg"}
            c1v1 = pack["C1_v1"][tr_idx].astype(np.float32)
            c2 = pack["C2"][tr_idx].astype(np.float32)
            raw_targets: dict[str, np.ndarray] = {}
            if "h_ctx" in want:
                raw_targets["h_ctx"] = c2[rm_tr]
            if "delta_raw" in want:
                c0 = pack["C0"][tr_idx].astype(np.float32)[:, None, :]
                raw_targets["delta_raw"] = (c2 - c0)[rm_tr]
            if "delta_pos" in want:
                raw_targets["delta_pos"] = (c2 - c1v1)[rm_tr]
            if "delta_avg" in want:
                c1avg = pack["C1_avg"][tr_idx].astype(np.float32)
                raw_targets["delta_avg"] = (c2 - c1avg)[rm_tr]
            for tname, X in raw_targets.items():
                if len(X) > 10000:
                    rng = np.random.default_rng(23)
                    sel = rng.choice(len(X), size=10000, replace=False)
                    X_fit = X[sel]
                else:
                    X_fit = X
                k = min(self.target_dim, X_fit.shape[0] - 1, X_fit.shape[1])
                if torch.cuda.is_available():
                    xt = torch.from_numpy(X_fit.astype(np.float32)).cuda()
                    mu_t = xt.mean(dim=0, keepdim=True)
                    xc = xt - mu_t
                    tot_var = float((xc * xc).sum().item())
                    _, S_t, V_t = torch.pca_lowrank(xc, q=k, center=False, niter=4)
                    comp = V_t[:, :k].T  # [k, D]
                    Z_t = xc @ comp.T
                    z_sd = Z_t.std(dim=0, keepdim=True).clamp_min(1e-5)
                    exp_var = float((S_t[:k] ** 2).sum().item() / max(1e-12, tot_var))
                    self.target_proj[tname] = {
                        "mean": mu_t.squeeze(0).cpu().numpy().astype(np.float32),
                        "components": comp.cpu().numpy().astype(np.float32),
                        "z_sd": z_sd.cpu().numpy().astype(np.float32),
                        "exp_var": exp_var,
                    }
                    del xt, mu_t, xc, S_t, V_t, comp, Z_t, z_sd
                else:
                    pca = PCA(n_components=k, svd_solver="randomized", random_state=23)
                    Z = pca.fit_transform(X_fit.astype(np.float32))
                    z_sd = np.maximum(1e-5, Z.std(axis=0, keepdims=True)).astype(np.float32)
                    self.target_proj[tname] = {
                        "mean": pca.mean_.astype(np.float32),
                        "components": pca.components_.astype(np.float32),
                        "z_sd": z_sd,
                        "exp_var": float(pca.explained_variance_ratio_.sum()),
                    }
            # Scalar magnitude & 5-dim token profile standardization
            dpos = c2 - c1v1
            mag = (np.linalg.norm(dpos, axis=-1) / np.maximum(1e-8, np.linalg.norm(c1v1, axis=-1)))[rm_tr]
            self.target_proj["magnitude"] = {"mu": float(mag.mean()), "sd": float(max(1e-5, mag.std()))}
            d7 = pack["D7"][tr_idx][rm_tr]
            self.target_proj["token_profile"] = {
                "mu": d7.mean(axis=0).astype(np.float32),
                "sd": np.maximum(1e-5, d7.std(axis=0)).astype(np.float32),
            }
        return self

    def transform_hv(self, H: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Hn = (H.astype(np.float32) - self.h_mu) / self.h_sd
        Vn = (V.astype(np.float32) - self.v_mu[:, None, :]) / self.v_sd[:, None, :]
        return Hn.astype(np.float32), Vn.astype(np.float32)

    def get_hv_tensors(self, pack: dict[str, Any], idxs: np.ndarray, view: str, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached GPU fp16 standardized (H, V) tensors for (pack, idxs, view) — zero redundant CPU/PCIe work!"""
        ck = (id(pack), view, len(idxs), int(idxs[0]) if len(idxs) else -1, int(idxs[-1]) if len(idxs) else -1, str(dev))
        if ck in self._hv_gpu_cache:
            self._hv_gpu_cache.move_to_end(ck)
            return self._hv_gpu_cache[ck]
        hk = "H_reord" if view == "reord" else ("H_irrel" if view == "irrel" else "H")
        vk = "V_reord" if view == "reord" else ("V_irrel" if view == "irrel" else "V")
        # Standardize in chunks on GPU so CPU RAM & time stay tiny!
        N = len(idxs)
        h_mu_t = torch.from_numpy(self.h_mu).to(dev)
        h_sd_t = torch.from_numpy(self.h_sd).to(dev)
        v_mu_t = torch.from_numpy(self.v_mu[:, None, :]).to(dev)
        v_sd_t = torch.from_numpy(self.v_sd[:, None, :]).to(dev)
        H_out = torch.empty((N, pack["D"]), dtype=torch.float16, device=dev)
        V_out = torch.empty((N, pack["M_max"], pack["D"]), dtype=torch.float16, device=dev)
        for s in range(0, N, 1024):
            sl = idxs[s : s + 1024]
            ht = torch.from_numpy(pack[hk][sl]).to(dev, dtype=torch.float32)
            vt = torch.from_numpy(pack[vk][sl]).to(dev, dtype=torch.float32)
            H_out[s : s + len(sl)] = ((ht - h_mu_t) / h_sd_t).to(torch.float16)
            V_out[s : s + len(sl)] = ((vt - v_mu_t) / v_sd_t).to(torch.float16)
        max_entries = 12 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 35 * 1024**3) else 4
        while len(self._hv_gpu_cache) >= max_entries:
            self._hv_gpu_cache.popitem(last=False)
        self._hv_gpu_cache[ck] = (H_out, V_out)
        return H_out, V_out

    def transform_teacher(self, pack: dict[str, Any], idxs: np.ndarray, target_name: str) -> np.ndarray:
        ck = (id(pack), target_name)
        if ck not in self._tcache:
            N_all = len(pack["meta"])
            M = pack["M_max"]
            if target_name == "yesno":
                full = pack["yesno"][..., None].astype(np.float32)
            elif target_name == "token_profile":
                st = self.target_proj["token_profile"]
                full = ((pack["D7"] - st["mu"]) / st["sd"]).astype(np.float32)
            elif target_name == "magnitude":
                st = self.target_proj["magnitude"]
                full = np.empty((N_all, M, 1), dtype=np.float32)
                for s in range(0, N_all, 1024):
                    c2s = pack["C2"][s:s+1024].astype(np.float32)
                    c1s = pack["C1_v1"][s:s+1024].astype(np.float32)
                    mag = np.linalg.norm(c2s - c1s, axis=-1) / np.maximum(1e-8, np.linalg.norm(c1s, axis=-1))
                    full[s:s+1024, :, 0] = (mag - st["mu"]) / st["sd"]
            elif target_name == "direction":
                pr = self.target_proj["delta_pos"]
                k = pr["components"].shape[0]
                full = np.empty((N_all, M, k), dtype=np.float32)
                compT = pr["components"].T
                for s in range(0, N_all, 1024):
                    raw = pack["C2"][s:s+1024].astype(np.float32) - pack["C1_v1"][s:s+1024].astype(np.float32)
                    proj = (raw - pr["mean"]) @ compT
                    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
                    full[s:s+1024] = proj / np.maximum(1e-6, norms)
            elif target_name in ("h_ctx", "delta_raw", "delta_pos", "delta_avg"):
                pr = self.target_proj[target_name]
                k = pr["components"].shape[0]
                full = np.empty((N_all, M, k), dtype=np.float32)
                compT = pr["components"].T
                for s in range(0, N_all, 1024):
                    c2s = pack["C2"][s:s+1024].astype(np.float32)
                    if target_name == "h_ctx":
                        raw = c2s
                    elif target_name == "delta_raw":
                        raw = c2s - pack["C0"][s:s+1024].astype(np.float32)[:, None, :]
                    elif target_name == "delta_pos":
                        raw = c2s - pack["C1_v1"][s:s+1024].astype(np.float32)
                    else:
                        raw = c2s - pack["C1_avg"][s:s+1024].astype(np.float32)
                    full[s:s+1024] = ((raw - pr["mean"]) @ compT) / pr["z_sd"]
            else:
                raise ValueError(target_name)
            self._tcache[ck] = full
        return self._tcache[ck][idxs]


# ----------------------------------------------------------------------------------------------------------------
# 3. E1 Teacher Target Audit (Zero Training — Fixed Geometry, Neutral Sensitivity, Controls, Spectrum)
# ----------------------------------------------------------------------------------------------------------------
def run_e1_teacher_audit(pack: dict[str, Any], eval_idx: np.ndarray) -> list[dict[str, Any]]:
    """Measure fixed teacher target properties (h_ctx, delta_raw, delta_pos, delta_avg, D7, YesNo, C3, C4)."""
    rm = pack["rule_mask"][eval_idx]
    ga = pack["gold_app"][eval_idx]
    km = pack["known_mask"][eval_idx]

    c0 = pack["C0"][eval_idx].astype(np.float32)[:, None, :]
    c1v1 = pack["C1_v1"][eval_idx].astype(np.float32)
    c1avg = pack["C1_avg"][eval_idx].astype(np.float32)
    c2 = pack["C2"][eval_idx].astype(np.float32)
    c3 = pack["C3"][eval_idx].astype(np.float32)
    c4 = pack["C4"][eval_idx].astype(np.float32)
    d7 = pack["D7"][eval_idx].astype(np.float32)
    yn = pack["yesno"][eval_idx].astype(np.float32)

    def _rel_norm(a, b):
        return np.linalg.norm(a - b, axis=-1) / np.maximum(1e-8, np.linalg.norm(b, axis=-1))

    def _cos_dist(a, b):
        an = a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))
        bn = b / np.maximum(1e-8, np.linalg.norm(b, axis=-1, keepdims=True))
        return 1.0 - np.sum(an * bn, axis=-1)

    # Raw cosine between L1 unit and scope
    h_l1 = pack["H"][eval_idx].astype(np.float32)[:, None, :]
    v_l1 = pack["V"][eval_idx].astype(np.float32)
    raw_cos = np.sum(
        (h_l1 / np.maximum(1e-8, np.linalg.norm(h_l1, axis=-1, keepdims=True)))
        * (v_l1 / np.maximum(1e-8, np.linalg.norm(v_l1, axis=-1, keepdims=True))),
        axis=-1,
    )

    score_dict = {
        "L1_raw_cos": (raw_cos, None),
        "delta_raw_rel_norm": (_rel_norm(c2, c0), c2 - c0),
        "delta_pos_rel_norm": (_rel_norm(c2, c1v1), c2 - c1v1),
        "delta_pos_cos_dist": (_cos_dist(c2, c1v1), c2 - c1v1),
        "delta_avg_rel_norm": (_rel_norm(c2, c1avg), c2 - c1avg),
        "token_profile_D7_rel_mean": (d7[:, :, 2], None),
        "token_profile_D7_rel_max": (d7[:, :, 3], None),
        "yesno_v1_logits": (yn, None),
        "ctrl_C3_shuffled_rel_norm": (_rel_norm(c3, c1v1), c3 - c1v1),
        "ctrl_C4_suffix_rel_norm": (_rel_norm(c4, c0), c4 - c0),
        "ctrl_neutral_v1_vs_avg": (_rel_norm(c1v1, c1avg), c1v1 - c1avg),
    }

    rows = []
    for tname, (sc, vec) in score_dict.items():
        # Filter to has_c34 if C3/C4
        if tname.startswith("ctrl_C3") or tname.startswith("ctrl_C4"):
            has = np.array([pack["meta"][i].get("has_c34", False) for i in eval_idx], dtype=bool)
            sc_u, rm_u, ga_u, km_u = sc[has], rm[has], ga[has], km[has]
            vec_u = vec[has] if vec is not None else None
        else:
            sc_u, rm_u, ga_u, km_u, vec_u = sc, rm, ga, km, vec
        am = C22.compute_applicability_metrics_w22(sc_u, rm_u, ga_u, km_u)
        rel_pos = sc_u[km_u & (ga_u > 0.5)]
        rel_neg = sc_u[km_u & (ga_u <= 0.5)]
        geom = {"eff_rank": None, "mean_norm": None}
        if vec_u is not None:
            flat_v = vec_u[rm_u]
            if len(flat_v) > 2000:
                flat_v = flat_v[:: max(1, len(flat_v) // 2000)]
            geom = C23.compute_effective_rank_and_cov(flat_v)
        rows.append({
            "dataset": pack["dataset"], "target": tname,
            "app_auroc": round(am["app_auroc"], 6) if am["app_auroc"] is not None else None,
            "app_auprc": round(am["app_auprc"], 6) if am["app_auprc"] is not None else None,
            "top1_tie_aware": round(am["top1_tie_aware"], 6) if am["top1_tie_aware"] is not None else None,
            "mrr_tie_aware": round(am["mrr_tie_aware"], 6) if am["mrr_tie_aware"] is not None else None,
            "within_unit_rank_acc": round(am["within_unit_rank_acc"], 6) if am["within_unit_rank_acc"] is not None else None,
            "mean_score_pos": round(float(rel_pos.mean()), 6) if len(rel_pos) else None,
            "mean_score_neg": round(float(rel_neg.mean()), 6) if len(rel_neg) else None,
            "eff_rank": geom["eff_rank"], "mean_norm": geom["mean_norm"],
            "n_known_pairs": am["n_known_pairs"], "n_auditable_units": am["n_auditable_units"],
        })
    return rows


# ----------------------------------------------------------------------------------------------------------------
# 4. Unified Trainer for Matched Single-Pass Student (E1/E2/E3/E4/E5/E6)
# ----------------------------------------------------------------------------------------------------------------
def train_single_pass_arm(
    pack: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    arm_cfg: dict[str, Any],
    proto: dict[str, Any],
    device: str = "cuda:0",
    seed: int = 42,
    preproc: TrainOnlyPreprocessor | None = None,
) -> dict[str, Any]:
    """Train one single-pass student arm on (tr_idx, va_idx) with early stopping on validation objective.
    Supports ALL E2 predictive targets, E3 geometric/behavioral losses, E5 distributional constraints,
    and E6 combinations under the EXACT same student trunk!
    """
    set_all_seeds(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    opt_cfg = proto["optimization"]
    arch_cfg = proto["student_architecture"]
    latent_dim = int(arch_cfg["latent_dim"])
    hidden_dim = int(arch_cfg["hidden_dim"])
    dropout = float(arch_cfg["dropout"])
    beta_dec = float(arch_cfg["beta_dec"])
    lr = float(arm_cfg.get("lr", 1e-3))
    wd = float(opt_cfg["weight_decay"])
    max_epochs = int(arm_cfg.get("max_epochs", opt_cfg["max_epochs"]))
    patience = int(arm_cfg.get("patience", opt_cfg["patience"]))
    bs = int(opt_cfg["batch_size_units"])

    if preproc is None:
        pt = arm_cfg.get("pred_type")
        dt = arm_cfg.get("dist_type")
        tsub: set[str] = set()
        if pt in ("h_ctx", "delta_raw", "delta_pos", "delta_avg"):
            tsub.add(pt)
        elif pt in ("direction", "shuf_dpos", "teacher_gram"):
            tsub.add("delta_pos")
        if dt == "tmom":
            tsub.add("delta_pos")
        need_t = ("C2" in pack) and (bool(tsub) or pt in ("magnitude", "token_profile"))
        preproc = TrainOnlyPreprocessor(target_dim=int(arch_cfg["target_pca_dim"])).fit(pack, tr_idx, fit_teachers=need_t, target_subset=tsub)

    H_tr, V_tr = preproc.get_hv_tensors(pack, tr_idx, "base", dev)
    H_va, V_va = preproc.get_hv_tensors(pack, va_idx, "base", dev)
    act_tr = torch.from_numpy(pack["actions"][tr_idx]).to(dev)
    rm_tr = torch.from_numpy(pack["rule_mask"][tr_idx]).to(dev)
    ga_tr = torch.from_numpy(pack["gold_app"][tr_idx]).to(dev)
    km_tr = torch.from_numpy(pack["known_mask"][tr_idx]).to(dev)
    y_tr = torch.from_numpy(pack["y_dec"][tr_idx].astype(np.float32)).to(dev)

    act_va = torch.from_numpy(pack["actions"][va_idx]).to(dev)
    rm_va = torch.from_numpy(pack["rule_mask"][va_idx]).to(dev)
    ga_va = torch.from_numpy(pack["gold_app"][va_idx]).to(dev)
    km_va = torch.from_numpy(pack["known_mask"][va_idx]).to(dev)
    y_va_np = pack["y_dec"][va_idx]
    ga_va_np = pack["gold_app"][va_idx]
    km_va_np = pack["known_mask"][va_idx]

    # Optional augmented/counterfactual view tensors (strictly from train indices!)
    use_views = bool(arm_cfg.get("use_views", False))
    H_ro_tr = V_ro_tr = H_ir_tr = V_ir_tr = None
    pair_partner_tr = None  # maps local train idx i -> local train partner idx (orig<->reas or base<->smoothed)
    if use_views and "H_reord" in pack:
        H_ro_tr, V_ro_tr = preproc.get_hv_tensors(pack, tr_idx, "reord", dev)
        H_ir_tr, V_ir_tr = preproc.get_hv_tensors(pack, tr_idx, "irrel", dev)
        glob_to_loc = {int(g): loc for loc, g in enumerate(tr_idx)}
        partner = np.full(len(tr_idx), -1, dtype=np.int64)
        if "pair_orig_idx" in pack:
            for o, r in zip(pack["pair_orig_idx"], pack["pair_reas_idx"]):
                if int(o) in glob_to_loc and int(r) in glob_to_loc:
                    partner[glob_to_loc[int(o)]] = glob_to_loc[int(r)]
                    partner[glob_to_loc[int(r)]] = glob_to_loc[int(o)]
        elif "pair_base_idx" in pack:
            for b, s in zip(pack["pair_base_idx"], pack["pair_smooth_idx"]):
                if int(b) in glob_to_loc and int(s) in glob_to_loc:
                    partner[glob_to_loc[int(b)]] = glob_to_loc[int(s)]
                    partner[glob_to_loc[int(s)]] = glob_to_loc[int(b)]
        pair_partner_tr = torch.from_numpy(partner).to(dev)

    # Family IDs for train-only same-family hard-neg / semantic Gram
    fam_strs = [pack["meta"][i].get("family", "") for i in tr_idx]
    uniq_fams = sorted(set(fam_strs))
    fam_map = {f: idx for idx, f in enumerate(uniq_fams)}
    fam_tr = torch.tensor([fam_map[f] for f in fam_strs], dtype=torch.long, device=dev)

    # Optional predictive target tensors (strictly train-fitted, detached!)
    pred_type = arm_cfg.get("pred_type")  # None, h_ctx, delta_raw, delta_pos, delta_avg, magnitude, direction, token_profile, teacher_gram, yesno, shuf_dpos
    pred_w = float(arm_cfg.get("pred_w", 0.0))
    T_tr = T_va = None
    Q_head = None
    if pred_type is not None and pred_w > 0.0 and "C2" in pack:
        t_src = "delta_pos" if pred_type in ("shuf_dpos", "teacher_gram") else pred_type
        T_tr_np = preproc.transform_teacher(pack, tr_idx, t_src)
        T_va_np = preproc.transform_teacher(pack, va_idx, t_src)
        if pred_type == "shuf_dpos":
            # A10: deterministic train-only permutation preserving exact marginal distribution & capacity!
            rng_p = np.random.default_rng(seed + 999)
            perm = rng_p.permutation(len(T_tr_np))
            T_tr_np = T_tr_np[perm].copy()
        T_tr = torch.from_numpy(T_tr_np).to(dev)
        T_va = torch.from_numpy(T_va_np).to(dev)
        if pred_type not in ("teacher_gram", "yesno"):
            Q_head = C23.TrainingOnlyTargetHead(latent_dim, T_tr.shape[-1]).to(dev)

    # Optional teacher vectors for C5 second-moment matching
    dist_type = arm_cfg.get("dist_type")  # None, var, cov, vicreg, sigreg_ep, tmom
    dist_w = float(arm_cfg.get("dist_w", 0.0))
    T_mom_tr = None
    if dist_type == "tmom" and dist_w > 0.0 and "C2" in pack:
        T_mom_tr = torch.from_numpy(preproc.transform_teacher(pack, tr_idx, "delta_pos")).to(dev)

    # Build model (or control architecture)
    arch_type = arm_cfg.get("arch_type", "student")
    agg_mode = arm_cfg.get("aggregation", arch_cfg["aggregation_primary"])
    if arch_type == "f3_rank8":
        model = C23.Rank8BilinearControl(pack["D"], rank=8).to(dev)
    elif arch_type == "direct_mlp":
        model = C23.DirectMLPControl(pack["D"], hidden_dim=hidden_dim, dropout=dropout).to(dev)
    else:
        model = C23.SinglePassPairStudent(pack["D"], latent_dim=latent_dim, hidden_dim=hidden_dim, dropout=dropout, aggregation=agg_mode).to(dev)

    params = list(model.parameters()) + (list(Q_head.parameters()) if Q_head is not None else [])
    n_inf_params = sum(p.numel() for p in model.parameters())
    n_aux_params = sum(p.numel() for p in Q_head.parameters()) if Q_head is not None else 0
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    # Class weights computed strictly on train split
    n_pos_d = max(1.0, float((y_tr > 0.5).sum().item()))
    n_neg_d = max(1.0, float((y_tr <= 0.5).sum().item()))
    pos_w_dec = torch.tensor([n_neg_d / n_pos_d], device=dev)

    km_pos = float((km_tr & (ga_tr > 0.5)).sum().item())
    km_neg = float((km_tr & (ga_tr <= 0.5)).sum().item())
    pos_w_app = torch.tensor([max(1.0, km_neg) / max(1.0, km_pos)], device=dev)

    geom_type = arm_cfg.get("geom_type")  # None, rank, para, para_lat, hardneg, flip, select, semgram, score_ctrl, cfgram, comb_behav
    geom_w = float(arm_cfg.get("geom_w", 0.0))
    protect_only = bool(pack["protect_only"])
    abs_as_prot = bool(pack["abstract_as_protect"])

    sig_gen = torch.Generator(device=dev)
    sig_gen.manual_seed(seed + 1337)

    best_val_sc = -1e9
    best_state = None
    best_q_state = None
    best_epoch = 0
    bad_epochs = 0
    grad_norms = {"task": [], "aux": []}
    N_tr = len(tr_idx)

    for epoch in range(max_epochs):
        model.train()
        if Q_head is not None:
            Q_head.train()
        perm = torch.randperm(N_tr, device=dev)
        for st in range(0, N_tr, bs):
            b = perm[st : st + bs]
            optimizer.zero_grad()

            if arch_type == "direct_mlp":
                d_log = model(H_tr[b].float(), V_tr[b].float(), rm_tr[b])
                l_task = F.binary_cross_entropy_with_logits(d_log, y_tr[b], pos_weight=pos_w_dec)
                l_aux = d_log.sum() * 0.0
            else:
                out = model(H_tr[b].float(), V_tr[b].float(), act_tr[b], rm_tr[b], protect_only=protect_only, abstract_as_protect=abs_as_prot)
                z_b, r_b, d_b = out["z"], out["r_logits"], out["d_logits"]

                # Task loss: L_app on valid annotated pairs + beta * L_dec on valid units
                l_dec = F.binary_cross_entropy_with_logits(d_b, y_tr[b], pos_weight=pos_w_dec)
                km_b = km_tr[b]
                if km_b.any():
                    l_app = F.binary_cross_entropy_with_logits(r_b[km_b], ga_tr[b][km_b], pos_weight=pos_w_app)
                else:
                    l_app = l_dec * 0.0
                l_task = l_app + beta_dec * l_dec

                # B0-aug / augmented view task supervision when use_views=True (exact control!)
                if use_views and H_ro_tr is not None:
                    out_ro = model(H_ro_tr[b].float(), V_ro_tr[b].float(), act_tr[b], rm_tr[b], protect_only=protect_only, abstract_as_protect=abs_as_prot)
                    out_ir = model(H_ir_tr[b].float(), V_ir_tr[b].float(), act_tr[b], rm_tr[b], protect_only=protect_only, abstract_as_protect=abs_as_prot)
                    l_dec_v = 0.5 * (
                        F.binary_cross_entropy_with_logits(out_ro["d_logits"], y_tr[b], pos_weight=pos_w_dec)
                        + F.binary_cross_entropy_with_logits(out_ir["d_logits"], y_tr[b], pos_weight=pos_w_dec)
                    )
                    if km_b.any():
                        l_app_v = 0.5 * (
                            F.binary_cross_entropy_with_logits(out_ro["r_logits"][km_b], ga_tr[b][km_b], pos_weight=pos_w_app)
                            + F.binary_cross_entropy_with_logits(out_ir["r_logits"][km_b], ga_tr[b][km_b], pos_weight=pos_w_app)
                        )
                    else:
                        l_app_v = l_dec_v * 0.0
                    l_task = 0.5 * l_task + 0.5 * (l_app_v + beta_dec * l_dec_v)
                else:
                    out_ro = out_ir = None

                l_aux = l_task * 0.0

                # --- E2 Predictive Auxiliary Loss ---
                if pred_type is not None and pred_w > 0.0 and T_tr is not None:
                    rm_b = rm_tr[b]
                    if rm_b.any():
                        zf = z_b[rm_b]
                        tf = T_tr[b][rm_b]
                        if pred_type == "yesno":
                            # A9: temperature-scaled BCE/KL distillation from frozen Yes/No logits
                            temp = float(opt_cfg["distill_temp"])
                            t_prob = torch.sigmoid(tf.squeeze(-1) / temp)
                            l_pred = F.binary_cross_entropy_with_logits(r_b[rm_b] / temp, t_prob) * (temp ** 2)
                        elif pred_type == "teacher_gram":
                            # A8: normalized Gram alignment on detached teacher delta_pos vectors
                            if zf.shape[0] > 256:
                                idx_s = torch.randperm(zf.shape[0], device=dev)[:256]
                                l_pred = C23.loss_teacher_gram(zf[idx_s], tf[idx_s])
                            else:
                                l_pred = C23.loss_teacher_gram(zf, tf)
                        elif pred_type == "direction":
                            pred_v = Q_head(zf)
                            # Mask near-zero targets
                            tnorm = tf.norm(dim=-1)
                            valid_d = tnorm > 0.1
                            if valid_d.any():
                                cos_s = F.cosine_similarity(pred_v[valid_d], tf[valid_d], dim=-1)
                                l_pred = (1.0 - cos_s).mean()
                            else:
                                l_pred = l_task * 0.0
                        else:
                            pred_v = Q_head(zf)
                            l_pred = F.smooth_l1_loss(pred_v, tf)
                        l_aux = l_aux + pred_w * l_pred

                # --- E3 Geometric & Behavioral Loss ---
                if geom_type is not None and geom_w > 0.0:
                    l_g = l_task * 0.0
                    margin_r = float(opt_cfg["margin_ranking"])
                    margin_f = float(opt_cfg["margin_flip"])
                    if geom_type == "rank":
                        l_g = C23.loss_applicability_ranking(r_b, ga_tr[b], km_b, margin=margin_r)
                    elif geom_type in ("para", "para_lat"):
                        # Match equivalent scope views (reordered + irrelevant-added + Privasis base<->smoothed!)
                        terms = []
                        if out_ro is not None and rm_tr[b].any():
                            m_b = rm_tr[b]
                            if geom_type == "para":
                                terms.append(F.mse_loss(torch.sigmoid(r_b[m_b]), torch.sigmoid(out_ro["r_logits"][m_b])))
                                terms.append(F.mse_loss(torch.sigmoid(r_b[m_b]), torch.sigmoid(out_ir["r_logits"][m_b])))
                            else:
                                terms.append((1.0 - F.cosine_similarity(z_b[m_b], out_ro["z"][m_b], dim=-1)).mean())
                                terms.append((1.0 - F.cosine_similarity(z_b[m_b], out_ir["z"][m_b], dim=-1)).mean())
                        if pack["dataset"] == "privasis" and pair_partner_tr is not None:
                            pt_idx = pair_partner_tr[b]
                            has_p = pt_idx >= 0
                            if has_p.any():
                                bp = pt_idx[has_p]
                                out_p = model(H_tr[bp].float(), V_tr[bp].float(), act_tr[bp], rm_tr[bp], protect_only=protect_only, abstract_as_protect=abs_as_prot)
                                if geom_type == "para":
                                    terms.append(F.mse_loss(torch.sigmoid(d_b[has_p]), torch.sigmoid(out_p["d_logits"])))
                                else:
                                    # Mean pooled latent across active rules
                                    zb1 = (z_b[has_p] * rm_tr[b][has_p].float().unsqueeze(-1)).sum(1) / rm_tr[b][has_p].float().sum(1, keepdim=True).clamp_min(1.0)
                                    zb2 = (out_p["z"] * rm_tr[bp].float().unsqueeze(-1)).sum(1) / rm_tr[bp].float().sum(1, keepdim=True).clamp_min(1.0)
                                    terms.append((1.0 - F.cosine_similarity(zb1, zb2, dim=-1)).mean())
                        if terms:
                            l_g = torch.stack(terms).mean()
                    elif geom_type == "hardneg":
                        # B3: Hard-negative separation (same-unit hardest neg + same-family cross-unit negative contrast)
                        l_in = C23.loss_applicability_ranking(r_b, ga_tr[b], km_b, margin=margin_r)
                        # Cross-unit same-family contrast: pick positive pairs and negative pairs from units sharing family
                        f_b = fam_tr[b]
                        same_f = (f_b[:, None] == f_b[None, :]) & (~torch.eye(len(b), dtype=torch.bool, device=dev))
                        pos_s = (r_b * (km_b & (ga_tr[b] > 0.5)).float()).sum(1) / (km_b & (ga_tr[b] > 0.5)).float().sum(1).clamp_min(1.0)
                        has_pos_u = (km_b & (ga_tr[b] > 0.5)).any(1)
                        # Compare positive rule logit vs hardest negative logit
                        neg_r = r_b.masked_fill(~(km_b & (ga_tr[b] <= 0.5)), -1e4)
                        hard_neg = neg_r.max(dim=1).values
                        has_neg_u = (km_b & (ga_tr[b] <= 0.5)).any(1)
                        ok_hn = has_pos_u & has_neg_u
                        l_hn = F.relu(margin_r - (pos_s[ok_hn] - hard_neg[ok_hn])).mean() if ok_hn.any() else (l_in * 0.0)
                        l_g = 0.5 * l_in + 0.5 * l_hn
                    elif geom_type in ("flip", "select", "comb_behav"):
                        terms = []
                        if pair_partner_tr is not None:
                            pt_idx = pair_partner_tr[b]
                            has_p = pt_idx >= 0
                            if has_p.any():
                                bp = pt_idx[has_p]
                                out_p = model(H_tr[bp].float(), V_tr[bp].float(), act_tr[bp], rm_tr[bp], protect_only=protect_only, abstract_as_protect=abs_as_prot)
                                l_fl, l_sl = C23.loss_policy_flip_and_selectivity(d_b[has_p], out_p["d_logits"], y_tr[b][has_p], y_tr[bp], margin=margin_f)
                                if geom_type in ("flip", "comb_behav"):
                                    terms.append(l_fl)
                                if geom_type in ("select", "comb_behav"):
                                    terms.append(l_sl)
                        if pack["dataset"] == "privasis" and geom_type in ("flip", "comb_behav"):
                            # Train-only action-sign flip counterfactual on Privasis training docs (strictly train-only!)
                            act_flip = -act_tr[b]
                            d_flip = model.aggregate_decision(r_b, act_flip, rm_tr[b], protect_only=False, abstract_as_protect=False)
                            y_flip = 1.0 - y_tr[b]
                            l_fl2, _ = C23.loss_policy_flip_and_selectivity(d_b, d_flip, y_tr[b], y_flip, margin=margin_f)
                            terms.append(l_fl2)
                        if out_ir is not None and geom_type in ("select", "comb_behav"):
                            s1 = 2.0 * torch.sigmoid(d_b) - 1.0
                            s2 = 2.0 * torch.sigmoid(out_ir["d_logits"]) - 1.0
                            terms.append(((s1 - s2) ** 2).mean())
                        if out_ro is not None and geom_type == "comb_behav":
                            m_b = rm_tr[b]
                            if m_b.any():
                                terms.append(F.mse_loss(torch.sigmoid(r_b[m_b]), torch.sigmoid(out_ro["r_logits"][m_b])))
                        if terms:
                            l_g = torch.stack(terms).mean()
                    elif geom_type in ("semgram", "score_ctrl", "cfgram"):
                        # B6/B7: Pairwise semantic Gram on known pairs (positives same-unit vs contrasting pairs, + equivalent views!)
                        if km_b.any():
                            u_idx, m_idx = torch.where(km_b)
                            if len(u_idx) > 192:
                                sel = torch.randperm(len(u_idx), device=dev)[:192]
                                u_idx, m_idx = u_idx[sel], m_idx[sel]
                            zf = z_b[u_idx, m_idx]
                            rf = r_b[u_idx, m_idx]
                            gf = ga_tr[b][u_idx, m_idx]
                            # Build partial target matrix K and mask M strictly from verified annotations!
                            # Same unit: pos-vs-neg -> K=-0.5, pos-vs-pos -> K=+1.0; plus equivalent view pairs -> K=+1.0
                            same_u = (u_idx[:, None] == u_idx[None, :])
                            not_diag = ~torch.eye(len(u_idx), dtype=torch.bool, device=dev)
                            pos_pos = same_u & not_diag & (gf[:, None] > 0.5) & (gf[None, :] > 0.5)
                            pos_neg = same_u & ((gf[:, None] > 0.5) != (gf[None, :] > 0.5))
                            # Cross-unit same-family positive pairs -> K=+0.8
                            f_pair = fam_tr[b][u_idx]
                            same_fam_pos = (f_pair[:, None] == f_pair[None, :]) & not_diag & (gf[:, None] > 0.5) & (gf[None, :] > 0.5)
                            M_mat = pos_pos | pos_neg | same_fam_pos
                            K_mat = torch.zeros_like(M_mat, dtype=torch.float32)
                            K_mat[pos_pos] = 1.0
                            K_mat[same_fam_pos] = 0.8
                            K_mat[pos_neg] = -0.5

                            if geom_type == "score_ctrl":
                                # Matched score-level relationship objective
                                pf = 2.0 * torch.sigmoid(rf) - 1.0
                                sc_mat = pf[:, None] * pf[None, :]
                                l_g = (((sc_mat - K_mat) ** 2) * M_mat.float()).sum() / M_mat.float().sum().clamp_min(1.0)
                            else:
                                l_g = C23.loss_gram_alignment(zf, K_mat, M_mat)

                            if geom_type == "cfgram" and out_ro is not None and out_ir is not None:
                                # Preserve pairwise relations across equivalent views (reord & irrel)
                                z_ro_f = out_ro["z"][u_idx, m_idx]
                                z_ir_f = out_ir["z"][u_idx, m_idx]
                                l_cf = 0.5 * (
                                    (1.0 - F.cosine_similarity(zf, z_ro_f, dim=-1)).mean()
                                    + (1.0 - F.cosine_similarity(zf, z_ir_f, dim=-1)).mean()
                                )
                                l_g = 0.5 * l_g + 0.5 * l_cf
                    l_aux = l_aux + geom_w * l_g

                # --- E5 Distributional Regularizer on z (unique-pair balanced sampling!) ---
                if dist_type is not None and dist_w > 0.0:
                    rm_b = rm_tr[b]
                    if rm_b.any():
                        # Sample unique (unit, rule) pairs cleanly (cap 256 so batch stats stay balanced)
                        zf = z_b[rm_b]
                        if zf.shape[0] > 256:
                            sel = torch.randperm(zf.shape[0], device=dev)[:256]
                            zf_u = zf[sel]
                            tf_u = T_mom_tr[b][rm_b][sel] if T_mom_tr is not None else None
                        else:
                            zf_u = zf
                            tf_u = T_mom_tr[b][rm_b] if T_mom_tr is not None else None

                        if dist_type == "var":
                            l_d = C23.loss_variance_floor(zf_u)
                        elif dist_type == "cov":
                            l_d = C23.loss_offdiag_covariance(zf_u)
                        elif dist_type == "vicreg":
                            l_d = C23.loss_variance_floor(zf_u) + C23.loss_offdiag_covariance(zf_u)
                        elif dist_type == "sigreg_ep":
                            l_d = C23.loss_sigreg_epps_pulley(
                                zf_u,
                                n_slices=int(opt_cfg["sigreg_n_slices"]),
                                n_knots=int(opt_cfg["sigreg_n_knots"]),
                                t_max=float(opt_cfg["sigreg_t_max"]),
                                generator=sig_gen,
                            )
                        elif dist_type == "tmom" and tf_u is not None:
                            l_d = C23.loss_teacher_second_moment(zf_u, tf_u)
                        else:
                            l_d = l_task * 0.0
                        l_aux = l_aux + dist_w * l_d

            loss = l_task + l_aux
            if not torch.isfinite(loss):
                return {"status": "NUMERICAL_FAILURE", "arm_cfg": arm_cfg}
            loss.backward()
            if epoch == 0 and st == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip_norm"])).item())
                grad_norms["task"].append(round(gn, 4))
                grad_norms["aux"].append(round(float(l_aux.detach().item()), 6))
            else:
                torch.nn.utils.clip_grad_norm_(params, float(opt_cfg["grad_clip_norm"]))
            optimizer.step()

        # Validation evaluation (strictly val split ONLY — fast exact GPU batcheval + exact fast_auroc!)
        model.eval()
        with torch.no_grad():
            if arch_type == "direct_mlp":
                d_va = model(H_va.float(), V_va.float(), rm_va).cpu().numpy()
                r_va = None
            else:
                out_va = model(H_va.float(), V_va.float(), act_va, rm_va, protect_only=protect_only, abstract_as_protect=abs_as_prot)
                d_va = out_va["d_logits"].cpu().numpy()
                r_va = out_va["r_logits"].cpu().numpy()
        p_va = 1.0 / (1.0 + np.exp(-np.clip(d_va, -30.0, 30.0)))
        _, val_mf1 = C18.select_threshold_macro_f1(y_va_np, p_va)
        val_auc = C22.fast_auroc(y_va_np, p_va) or 0.5
        val_app = 0.5
        if r_va is not None and km_va_np.any():
            a_v = C22.fast_auroc(ga_va_np[km_va_np], r_va[km_va_np])
            if a_v is not None:
                val_app = a_v
        # Validation early-stopping score combines decision Macro-F1 + AUROC + applicability AUROC
        val_score = 0.45 * val_mf1 + 0.35 * val_auc + 0.20 * val_app
        if val_score > best_val_sc + 1e-5:
            best_val_sc = val_score
            best_state = copy.deepcopy(model.state_dict())
            best_q_state = copy.deepcopy(Q_head.state_dict()) if Q_head is not None else None
            best_epoch = epoch + 1
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    if Q_head is not None and best_q_state is not None:
        Q_head.load_state_dict(best_q_state)
    model.eval()

    # Freeze operating threshold strictly on validation split
    with torch.no_grad():
        if arch_type == "direct_mlp":
            d_va = model(H_va.float(), V_va.float(), rm_va).cpu().numpy()
            z_va = None; r_va = None
        else:
            out_va = model(H_va.float(), V_va.float(), act_va, rm_va, protect_only=protect_only, abstract_as_protect=abs_as_prot)
            d_va = out_va["d_logits"].cpu().numpy()
            z_va = out_va["z"]; r_va = out_va["r_logits"].cpu().numpy()
    p_va = 1.0 / (1.0 + np.exp(-np.clip(d_va, -30.0, 30.0)))
    thr_va, val_mf1_best = C18.select_threshold_macro_f1(y_va_np, p_va)
    val_rec_at_80, _ = C23.recall_at_matched_permit_retention(y_va_np, p_va, permit_floor=float(proto["selection_protocol"]["permit_retention_floor"]))

    # Compute validation prediction error if Q_head exists (logged independently of task metrics!)
    val_pred_err = None
    if Q_head is not None and T_va is not None and z_va is not None:
        Q_head.eval()
        with torch.no_grad():
            if rm_va.any():
                pv = Q_head(z_va[rm_va])
                tv = T_va[rm_va]
                if pred_type == "direction":
                    val_pred_err = round(float((1.0 - F.cosine_similarity(pv, tv, dim=-1)).mean().item()), 6)
                else:
                    val_pred_err = round(float(F.smooth_l1_loss(pv, tv).item()), 6)

    return {
        "status": "COMPLETED",
        "model": model,
        "Q_head": Q_head,
        "preproc": preproc,
        "threshold": float(thr_va),
        "val_score": round(float(best_val_sc), 6),
        "val_macro_f1": round(float(val_mf1_best), 6),
        "val_auroc": round(float(C22.fast_auroc(y_va_np, p_va) or 0.5), 6),
        "val_recall_at_80_permit": val_rec_at_80,
        "val_pred_err": val_pred_err,
        "best_epoch": best_epoch,
        "n_inf_params": n_inf_params,
        "n_aux_params": n_aux_params,
        "grad_init_norm": grad_norms["task"][0] if grad_norms["task"] else None,
        "aux_init_loss": grad_norms["aux"][0] if grad_norms["aux"] else None,
        "arch_type": arch_type,
        "pred_type": pred_type,
        "arm_cfg": arm_cfg,
    }


@torch.no_grad()
def predict_pack(
    trained: dict[str, Any],
    pack: dict[str, Any],
    idxs: np.ndarray,
    device: str = "cuda:0",
    use_reord: bool = False,
    use_irrel: bool = False,
    group_head: nn.Module | None = None,
    doc_arm_groups_subset: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run inference-only single-pass prediction (NEVER invokes Q_head or teacher!)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = trained["model"].eval()
    preproc: TrainOnlyPreprocessor = trained["preproc"]
    arch_type = trained["arch_type"]

    view = "reord" if use_reord else ("irrel" if use_irrel else "base")
    H_t, V_t = preproc.get_hv_tensors(pack, idxs, view, dev)
    act_t = torch.from_numpy(pack["actions"][idxs]).to(dev)
    rm_t = torch.from_numpy(pack["rule_mask"][idxs]).to(dev)

    if arch_type == "direct_mlp":
        d_log = model(H_t.float(), V_t.float(), rm_t).cpu().numpy()
        r_log = None
        z_arr = None
    else:
        out = model(H_t.float(), V_t.float(), act_t, rm_t, protect_only=pack["protect_only"], abstract_as_protect=pack["abstract_as_protect"])
        z_t = out["z"]
        r_t = out["r_logits"]
        if group_head is not None and doc_arm_groups_subset is not None:
            group_head.eval()
            glob_to_loc = {int(g): l for l, g in enumerate(idxs)}
            r_ref = r_t.clone()
            for dg in doc_arm_groups_subset:
                locs = [glob_to_loc[g] for g in dg["global_indices"] if g in glob_to_loc]
                if not locs:
                    continue
                li_t = torch.tensor(locs, dtype=torch.long, device=dev)
                u_ord = torch.linspace(0.0, 1.0, len(locs), device=dev)
                rr, _ = group_head(z_t[li_t], r_t[li_t], u_ord)
                r_ref[li_t] = rr
            r_t = r_ref
            d_t = model.aggregate_decision(r_t, act_t, rm_t, protect_only=pack["protect_only"], abstract_as_protect=pack["abstract_as_protect"])
        else:
            d_t = out["d_logits"]
        d_log = d_t.cpu().numpy()
        r_log = r_t.cpu().numpy()
        z_arr = z_t.cpu().numpy()

    probs = 1.0 / (1.0 + np.exp(-np.clip(d_log, -30.0, 30.0)))
    return {"d_logits": d_log, "probs": probs, "r_logits": r_log, "z": z_arr}


def evaluate_predictions_full(
    pack: dict[str, Any],
    ev_idx: np.ndarray,
    pred: dict[str, Any],
    threshold: float,
    pred_reord: dict[str, Any] | None = None,
    pred_irrel: dict[str, Any] | None = None,
    trained: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive disclosure, applicability, policy-flip, paraphrase, selectivity,
    calibration, implicit/conjunctive survival, and latent geometry metrics on ev_idx!
    """
    y = pack["y_dec"][ev_idx]
    p = pred["probs"]
    p1 = C18.compute_p1_metrics(y, p, threshold)
    cal = C23.compute_calibration_metrics(y, p)
    arm_keys = [pack["meta"][i]["arm_key"] for i in ev_idx]
    wp = C19.compute_within_policy_auroc(arm_keys, y, p)
    rec80, _ = C23.recall_at_matched_permit_retention(y, p, permit_floor=0.80)

    out: dict[str, Any] = {
        "n_units": int(len(ev_idx)),
        "threshold": round(float(threshold), 4),
        "dec_auroc": round(p1["auroc"], 6) if p1["auroc"] is not None else None,
        "dec_auprc": round(p1["auprc"], 6) if p1["auprc"] is not None else None,
        "macro_f1": round(p1["macro_f1"], 6) if p1["macro_f1"] is not None else None,
        "protect_recall": round(p1["protect_recall"], 6) if p1["protect_recall"] is not None else None,
        "permit_recall": round(p1["permit_recall"], 6) if p1["permit_recall"] is not None else None,
        "recall_at_80_permit": rec80,
        "wp_auroc_macro": round(wp["within_policy_auroc_macro"], 6) if wp["within_policy_auroc_macro"] is not None else None,
        "brier": cal["brier"], "ece": cal["ece"],
    }

    if pred["r_logits"] is not None:
        am = C22.compute_applicability_metrics_w22(
            pred["r_logits"], pack["rule_mask"][ev_idx], pack["gold_app"][ev_idx], pack["known_mask"][ev_idx]
        )
        out.update({
            "app_auroc": round(am["app_auroc"], 6) if am["app_auroc"] is not None else None,
            "app_auprc": round(am["app_auprc"], 6) if am["app_auprc"] is not None else None,
            "top1_tie_aware": round(am["top1_tie_aware"], 6) if am["top1_tie_aware"] is not None else None,
            "mrr_tie_aware": round(am["mrr_tie_aware"], 6) if am["mrr_tie_aware"] is not None else None,
            "within_unit_rank_acc": round(am["within_unit_rank_acc"], 6) if am["within_unit_rank_acc"] is not None else None,
        })

    # Paired metrics (QuasiLeak orig<->reas flip & conjunctive survival; Privasis base<->smoothed paraphrase!)
    glob_to_loc = {int(g): loc for loc, g in enumerate(ev_idx)}
    if pack["dataset"] == "quasileak":
        mo, mr, po, pr = [], [], [], []
        for oi, ri in zip(pack["pair_orig_idx"], pack["pair_reas_idx"]):
            if int(oi) in glob_to_loc and int(ri) in glob_to_loc:
                mo.append(pack["meta"][int(oi)])
                mr.append(pack["meta"][int(ri)])
                po.append(p[glob_to_loc[int(oi)]])
                pr.append(p[glob_to_loc[int(ri)]])
        if mo:
            pm = C18.compute_quasileak_paired_metrics(mo, np.array(po), mr, np.array(pr), threshold)
            out.update({
                "paired_flip_acc": round(pm["paired_flip_acc"], 6) if pm["paired_flip_acc"] is not None else None,
                "k2h_flip_acc": round(pm["k2h_paired_acc"], 6) if pm["k2h_paired_acc"] is not None else None,
                "h2k_flip_acc": round(pm["h2k_paired_acc"], 6) if pm["h2k_paired_acc"] is not None else None,
                "joint_flip_selectivity": round(pm["joint_flip_selectivity"], 6) if pm.get("joint_flip_selectivity") is not None else None,
                "unaff_both_correct": round(pm["unaffected_both_correct"], 6) if pm.get("unaffected_both_correct") is not None else None,
                "unaff_drift": round(float(np.mean(np.abs(np.array(pr) - np.array(po))[np.array([m["label"] for m in mo]) == np.array([m["label"] for m in mr])])), 6),
                "nh_delta_pp": round(pm["nh_delta_pp"], 3) if pm["nh_delta_pp"] is not None else None,
                "np_delta_pp": round(pm["np_delta_pp"], 3) if pm["np_delta_pp"] is not None else None,
            })
        # Conjunctive group-level survival diagnostic (soft R_S & hard any-erased / all-erased on HIDE groups!)
        ev_set = set(int(i) for i in ev_idx)
        any_er, all_er, soft_rs = [], [], []
        for dg in pack["doc_arm_groups"]:
            if not all(g in ev_set for g in dg["global_indices"]):
                continue
            for grp in dg["groups"]:
                if grp["is_hide"] and grp["is_verified_conjunctive"]:
                    gp = np.array([p[glob_to_loc[g]] for g in grp["global_indices"]])
                    gpred = gp >= threshold
                    any_er.append(1.0 if np.any(gpred) else 0.0)
                    all_er.append(1.0 if np.all(gpred) else 0.0)
                    soft_rs.append(float(np.prod(1.0 - gp)))
        if any_er:
            out["conj_hide_any_erased"] = round(float(np.mean(any_er)), 6)
            out["conj_hide_all_erased"] = round(float(np.mean(all_er)), 6)
            out["conj_hide_mean_soft_RS"] = round(float(np.mean(soft_rs)), 6)
            out["n_conj_hide_groups"] = len(any_er)

    elif pack["dataset"] == "privasis":
        pb_l, ps_l, yb_l = [], [], []
        for bi, si in zip(pack["pair_base_idx"], pack["pair_smooth_idx"]):
            if int(bi) in glob_to_loc and int(si) in glob_to_loc:
                pb_l.append(p[glob_to_loc[int(bi)]])
                ps_l.append(p[glob_to_loc[int(si)]])
                yb_l.append(pack["y_dec"][int(bi)])
        if pb_l:
            pb_a, ps_a, yb_a = np.array(pb_l), np.array(ps_l), np.array(yb_l)
            pr_b = (pb_a >= threshold).astype(int)
            pr_s = (ps_a >= threshold).astype(int)
            out["para_both_correct"] = round(float(np.mean((pr_b == yb_a) & (pr_s == yb_a))), 6)
            out["para_flip_rate"] = round(float(np.mean(pr_b != pr_s)), 6)
            out["para_score_drift"] = round(float(np.mean(np.abs(pb_a - ps_a))), 6)
        # Explicit drop vs abstract vs keep breakdown
        for kind in ("drop", "abstract", "keep"):
            km_k = np.array([pack["meta"][i].get("privasis_kind") == kind for i in ev_idx], dtype=bool)
            if km_k.any():
                pred_k = (p[km_k] >= threshold).astype(int)
                out[f"priv_{kind}_acc"] = round(float(np.mean(pred_k == y[km_k])), 6)

    # Rule reordering & irrelevant rule invariance/selectivity
    if pred_reord is not None:
        pr_ro = pred_reord["probs"]
        out["reord_flip_rate"] = round(float(np.mean((p >= threshold) != (pr_ro >= threshold))), 6)
        out["reord_score_drift"] = round(float(np.mean(np.abs(p - pr_ro))), 6)
    if pred_irrel is not None:
        pr_ir = pred_irrel["probs"]
        out["irrel_flip_rate"] = round(float(np.mean((p >= threshold) != (pr_ir >= threshold))), 6)
        out["irrel_score_drift"] = round(float(np.mean(np.abs(p - pr_ir))), 6)

    # Latent geometry effective rank & covariance on active pairs
    if pred["z"] is not None:
        zf = pred["z"][pack["rule_mask"][ev_idx]]
        if len(zf) > 2000:
            zf = zf[:: max(1, len(zf) // 2000)]
        gstats = C23.compute_effective_rank_and_cov(zf)
        out["z_eff_rank"] = gstats["eff_rank"]
        out["z_offdiag_cov_rms"] = gstats["offdiag_cov_rms"]
        out["z_min_dim_std"] = gstats["min_dim_std"]

    if trained is not None:
        out["n_inf_params"] = trained.get("n_inf_params")
        out["n_aux_params"] = trained.get("n_aux_params")
        out["val_pred_err"] = trained.get("val_pred_err")
        out["grad_init_norm"] = trained.get("grad_init_norm")
        out["aux_init_loss"] = trained.get("aux_init_loss")

    return out


# ----------------------------------------------------------------------------------------------------------------
# 5. Privasis 5-Fold OOF Wrapper (Exact W16-W22 Doc-Grouped Folds, Inner Val = (f+1)%5)
# ----------------------------------------------------------------------------------------------------------------
def run_privasis_5fold_oof(
    pack: dict[str, Any],
    arm_cfg: dict[str, Any],
    proto: dict[str, Any],
    device: str = "cuda:0",
    seed: int = 42,
    return_fold_models: bool = False,
    preprocs: dict[int, TrainOnlyPreprocessor] | None = None,
) -> dict[str, Any]:
    folds = np.array([m["fold"] for m in pack["meta"]], dtype=int)
    N = len(folds)
    oof_d = np.zeros(N, dtype=np.float32)
    oof_p = np.zeros(N, dtype=np.float32)
    oof_r = np.zeros((N, pack["M_max"]), dtype=np.float32)
    oof_z = np.zeros((N, pack["M_max"], int(proto["student_architecture"]["latent_dim"])), dtype=np.float32)
    oof_p_ro = np.zeros(N, dtype=np.float32)
    oof_p_ir = np.zeros(N, dtype=np.float32)
    oof_thrs = []
    val_scores, val_mf1s, val_perrs = [], [], []
    fold_models = {}
    has_r = True

    for f in range(5):
        va_f = (f + 1) % 5
        te_idx = np.where(folds == f)[0]
        va_idx = np.where(folds == va_f)[0]
        tr_idx = np.where((folds != f) & (folds != va_f))[0]
        res = train_single_pass_arm(pack, tr_idx, va_idx, arm_cfg, proto, device=device, seed=seed + f, preproc=(preprocs[f] if preprocs is not None else None))
        if res["status"] != "COMPLETED":
            return {"status": res["status"], "arm_cfg": arm_cfg}
        pr = predict_pack(res, pack, te_idx, device=device)
        pr_ro = predict_pack(res, pack, te_idx, device=device, use_reord=True)
        pr_ir = predict_pack(res, pack, te_idx, device=device, use_irrel=True)
        oof_d[te_idx] = pr["d_logits"]
        oof_p[te_idx] = pr["probs"]
        oof_p_ro[te_idx] = pr_ro["probs"]
        oof_p_ir[te_idx] = pr_ir["probs"]
        if pr["r_logits"] is not None:
            oof_r[te_idx] = pr["r_logits"]
            if pr["z"] is not None and pr["z"].shape[-1] == oof_z.shape[-1]:
                oof_z[te_idx] = pr["z"]
        else:
            has_r = False
        oof_thrs.append(res["threshold"])
        val_scores.append(res["val_score"])
        val_mf1s.append(res["val_macro_f1"])
        if res["val_pred_err"] is not None:
            val_perrs.append(res["val_pred_err"])
        if return_fold_models:
            fold_models[f] = res

    thr_mean = float(np.mean(oof_thrs))
    all_idx = np.arange(N, dtype=np.int64)
    pred_oof = {
        "d_logits": oof_d, "probs": oof_p,
        "r_logits": oof_r if has_r else None,
        "z": oof_z if (has_r and arm_cfg.get("arch_type", "student") == "student") else None,
    }
    met = evaluate_predictions_full(
        pack, all_idx, pred_oof, thr_mean,
        pred_reord={"probs": oof_p_ro}, pred_irrel={"probs": oof_p_ir},
        trained={"n_inf_params": res["n_inf_params"], "n_aux_params": res["n_aux_params"], "val_pred_err": round(float(np.mean(val_perrs)), 6) if val_perrs else None, "grad_init_norm": res["grad_init_norm"], "aux_init_loss": res["aux_init_loss"]},
    )
    met["val_score_mean"] = round(float(np.mean(val_scores)), 6)
    met["val_macro_f1_mean"] = round(float(np.mean(val_mf1s)), 6)
    met["status"] = "COMPLETED"
    out = {"metrics": met, "oof_pred": pred_oof, "oof_probs": oof_p, "oof_thrs": oof_thrs, "thr_mean": thr_mean}
    if return_fold_models:
        out["fold_models"] = fold_models
    return out


# ----------------------------------------------------------------------------------------------------------------
# 6. E4 Multi-Unit Group Models (G0_max, G0_noisyor, G1_deepsets, G1_setattn, G2_grp_bce, G3_conj_risk)
# ----------------------------------------------------------------------------------------------------------------
def run_e4_group_models(
    ql_pack: dict[str, Any],
    base_trained: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    proto: dict[str, Any],
    device: str = "cuda:0",
    seed: int = 42,
    tag_prefix: str = "",
) -> dict[str, Any]:
    """Train & evaluate E4 Section 7.2 group heads on QuasiLeak verified conjunctive groups."""
    set_all_seeds(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    latent_dim = int(proto["student_architecture"]["latent_dim"])

    tr_dgs = [dg for dg in ql_pack["doc_arm_groups"] if dg["split"] == "train"]
    va_dgs = [dg for dg in ql_pack["doc_arm_groups"] if dg["split"] == "val"]
    te_dgs = [dg for dg in ql_pack["doc_arm_groups"] if dg["split"] == "test"]

    # G0 baselines (independent, score-max, noisy-OR group risk diagnostics)
    pr_te_base = predict_pack(base_trained, ql_pack, te_idx, device=device)
    g0_indep_met = evaluate_predictions_full(ql_pack, te_idx, pr_te_base, base_trained["threshold"], trained=base_trained)

    # Evaluate simple group-level risk baselines (G0_max, G0_noisyor) on verified revealing-all vs nonleaking-singleton subsets!
    glob_to_te = {int(g): loc for loc, g in enumerate(te_idx)}
    max_y, max_s, nor_s, prod_s = [], [], [], []
    for dg in te_dgs:
        for grp in dg["groups"]:
            if not grp["is_hide"] or not grp["is_verified_conjunctive"]:
                continue
            gp = np.array([pr_te_base["probs"][glob_to_te[g]] for g in grp["global_indices"]])
            # Positive subset: all cues retained (jointly revealing); Negative subsets: singletons (verified nonleaking)
            max_y.append(1); max_s.append(float(np.max(gp)))
            nor_s.append(float(1.0 - np.prod(1.0 - gp)))
            prod_s.append(float(np.prod(gp)))
            for s_p in gp:
                max_y.append(0); max_s.append(float(s_p))
                nor_s.append(float(s_p))
                prod_s.append(float(s_p))
    g0_baselines = {
        f"{tag_prefix}G0_indep": {**g0_indep_met, "group_subset_auroc": round(float(C22.fast_auroc(np.array(max_y), np.array(prod_s)) or 0.5), 6)},
        f"{tag_prefix}G0_max": {"group_subset_auroc": round(float(C22.fast_auroc(np.array(max_y), np.array(max_s)) or 0.5), 6), "n_subsets": len(max_y)},
        f"{tag_prefix}G0_noisyor": {"group_subset_auroc": round(float(C22.fast_auroc(np.array(max_y), np.array(nor_s)) or 0.5), 6), "n_subsets": len(max_y)},
    }

    # Trainable group heads: G1_deepsets, G1_setattn, G2_grp_bce, G3_conj_risk
    preproc: TrainOnlyPreprocessor = base_trained["preproc"]
    H_all, V_all = preproc.transform_hv(ql_pack["H"], ql_pack["V"])
    H_t = torch.from_numpy(H_all).to(dev)
    V_t = torch.from_numpy(V_all).to(dev)
    act_t = torch.from_numpy(ql_pack["actions"]).to(dev)
    rm_t = torch.from_numpy(ql_pack["rule_mask"]).to(dev)
    ga_t = torch.from_numpy(ql_pack["gold_app"]).to(dev)
    km_t = torch.from_numpy(ql_pack["known_mask"]).to(dev)
    y_t = torch.from_numpy(ql_pack["y_dec"].astype(np.float32)).to(dev)

    results_g = dict(g0_baselines)
    trained_heads = {}

    for gname, mode, use_g_bce, use_conj_rs in [
        (f"{tag_prefix}G1_deepsets", "deepsets", False, False),
        (f"{tag_prefix}G1_setattn", "setattn", False, False),
        (f"{tag_prefix}G2_grp_bce", "deepsets", True, False),
        (f"{tag_prefix}G3_conj_risk", "deepsets", True, True),
    ]:
        set_all_seeds(seed)
        # Jointly refine a copy of base student + lightweight group head so group gradients improve representations cleanly!
        student_g = copy.deepcopy(base_trained["model"]).to(dev)
        gh = C23.GroupInteractionHead(latent_dim=latent_dim, mode=mode).to(dev)
        opt = torch.optim.AdamW(list(student_g.parameters()) + list(gh.parameters()), lr=5e-4, weight_decay=1e-4)

        best_va, best_st_s, best_st_g = -1e9, None, None
        bad = 0
        for ep in range(20):
            student_g.train(); gh.train()
            rng = np.random.default_rng(seed + ep)
            order = rng.permutation(len(tr_dgs))
            # Accumulate over mini-batches of 16 doc-arms for clean gradients
            opt.zero_grad()
            acc_loss = None
            cnt = 0
            for idx_o in order:
                dg = tr_dgs[int(idx_o)]
                gi = torch.tensor(dg["global_indices"], dtype=torch.long, device=dev)
                out = student_g(H_t[gi], V_t[gi], act_t[gi], rm_t[gi])
                u_ord = torch.linspace(0.0, 1.0, len(gi), device=dev)
                r_ref, g_risk = gh(out["z"], out["r_logits"], u_ord)
                d_ref = student_g.aggregate_decision(r_ref, act_t[gi], rm_t[gi])

                l_app = F.binary_cross_entropy_with_logits(r_ref[km_t[gi]], ga_t[gi][km_t[gi]])
                l_dec = F.binary_cross_entropy_with_logits(d_ref, y_t[gi])
                l_doc = l_app + l_dec

                if use_g_bce:
                    # G2: verified group risk BCE on full revealing group (y=1) vs verified nonleaking singletons (y=0)
                    # Evaluate group head on all units -> target y_rule=1 if rule j has a HIDE group present in doc else 0
                    hide_fams = {g["family"] for g in dg["groups"] if g["is_hide"]}
                    # Find rule slots for doc
                    canon_sc = ql_pack["raw_meta_docs"][0]["canon_scopes"]
                    g_tgt = torch.tensor([1.0 if sc in hide_fams else 0.0 for sc in canon_sc], device=dev)
                    l_gbce = F.binary_cross_entropy_with_logits(g_risk[: len(canon_sc)], g_tgt)
                    # Also evaluate verified singleton subsets (each singleton cue alone is verified nonleaking -> target 0!)
                    if len(gi) >= 2:
                        s_idx = int(rng.integers(0, len(gi)))
                        _, g_risk_sing = gh(out["z"][s_idx : s_idx + 1], out["r_logits"][s_idx : s_idx + 1], torch.tensor([0.5], device=dev))
                        l_sing = F.binary_cross_entropy_with_logits(g_risk_sing[: len(canon_sc)], torch.zeros_like(g_tgt))
                        l_gbce = 0.5 * l_gbce + 0.5 * l_sing
                    l_doc = l_doc + 0.5 * l_gbce

                if use_conj_rs:
                    # G3: verified conjunctive survival risk R_S = prod(1 - p_i) on HIDE groups + permit retention penalty
                    is_perm = (y_t[gi] < 0.5)
                    l_rs = C23.loss_conjunctive_residual_risk(d_ref, dg["groups"], is_perm, permit_weight=0.5)
                    l_doc = l_doc + 0.5 * l_rs

                acc_loss = l_doc if acc_loss is None else (acc_loss + l_doc)
                cnt += 1
                if cnt >= 16:
                    (acc_loss / float(cnt)).backward()
                    torch.nn.utils.clip_grad_norm_(list(student_g.parameters()) + list(gh.parameters()), 1.0)
                    opt.step()
                    opt.zero_grad()
                    acc_loss = None; cnt = 0
            if cnt > 0 and acc_loss is not None:
                (acc_loss / float(cnt)).backward()
                torch.nn.utils.clip_grad_norm_(list(student_g.parameters()) + list(gh.parameters()), 1.0)
                opt.step()
                opt.zero_grad()

            # Val check
            tr_tmp = {**base_trained, "model": student_g}
            pr_va = predict_pack(tr_tmp, ql_pack, va_idx, device=device, group_head=gh, doc_arm_groups_subset=va_dgs)
            _, va_mf1 = C18.select_threshold_macro_f1(ql_pack["y_dec"][va_idx], pr_va["probs"])
            va_rec80, _ = C23.recall_at_matched_permit_retention(ql_pack["y_dec"][va_idx], pr_va["probs"], 0.80)
            va_sc = 0.5 * va_mf1 + 0.5 * (va_rec80 or 0.0)
            if va_sc > best_va + 1e-5:
                best_va = va_sc
                best_st_s = copy.deepcopy(student_g.state_dict())
                best_st_g = copy.deepcopy(gh.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= 4:
                    break

        student_g.load_state_dict(best_st_s)
        gh.load_state_dict(best_st_g)
        tr_fin = {**base_trained, "model": student_g, "n_inf_params": sum(p.numel() for p in student_g.parameters()) + sum(p.numel() for p in gh.parameters())}
        pr_va = predict_pack(tr_fin, ql_pack, va_idx, device=device, group_head=gh, doc_arm_groups_subset=va_dgs)
        thr_g, _ = C18.select_threshold_macro_f1(ql_pack["y_dec"][va_idx], pr_va["probs"])
        tr_fin["threshold"] = float(thr_g)
        pr_te = predict_pack(tr_fin, ql_pack, te_idx, device=device, group_head=gh, doc_arm_groups_subset=te_dgs)
        met = evaluate_predictions_full(ql_pack, te_idx, pr_te, thr_g, trained=tr_fin)
        met["val_group_score"] = round(float(best_va), 6)
        met["status"] = "COMPLETED"
        results_g[gname] = met
        trained_heads[gname] = {"trained": tr_fin, "group_head": gh, "te_pred": pr_te}

    return {"metrics": results_g, "trained_heads": trained_heads}


# ----------------------------------------------------------------------------------------------------------------
# 7. E8 Diagnostics (60-Case CF2/CF3 Hard-Neg, 120-Doc Fresh, Family Probe, Lexical, Scope Permutation)
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_cf_and_fresh(trained_models: dict[str, dict[str, Any]], diag_pt: dict[str, Any], device: str = "cuda:0") -> dict[str, Any]:
    """Evaluate single-pass trained students AND frozen teacher references on reused 60-case CF2/CF3 & 120-doc fresh panels."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    cf_meta = diag_pt["cf_hn_meta"]
    fr_meta = diag_pt["fresh_meta"]
    L1_map = diag_pt["L1"]
    T_map = diag_pt["teacher"]

    out = {"cf_hard_neg_60": {}, "fresh_panel_120": {}}

    def _eval_cf_scores(score_fn_name: str, get_scores_fn):
        # CF2: scA vs scB + scIrrel for A & B; CF3: same-family hard-neg win rate (A prefers scA>scB AND B prefers scB>scA!)
        all_s, all_y, pair_wins, both_wins = [], [], [], []
        by_ctype = collections.defaultdict(lambda: {"s": [], "y": [], "bw": []})
        para_diffs = []
        for c in cf_meta:
            sc_mat = get_scores_fn(c)  # [2, 4] (rows: unit A, unit B; cols: scA, scB, scA_para, scIrrel)
            # Same-family contrast A: scA(pos) vs scB(neg); B: scB(pos) vs scA(neg)
            wA = 1.0 if sc_mat[0, 0] > sc_mat[0, 1] else (0.5 if abs(sc_mat[0, 0] - sc_mat[0, 1]) <= 1e-9 else 0.0)
            wB = 1.0 if sc_mat[1, 1] > sc_mat[1, 0] else (0.5 if abs(sc_mat[1, 1] - sc_mat[1, 0]) <= 1e-9 else 0.0)
            bw = 1.0 if (wA == 1.0 and wB == 1.0) else 0.0
            pair_wins.extend([wA, wB]); both_wins.append(bw)
            para_diffs.append(abs(float(sc_mat[0, 0] - sc_mat[0, 2])))
            s_flat = [sc_mat[0, 0], sc_mat[0, 1], sc_mat[0, 3], sc_mat[1, 0], sc_mat[1, 1], sc_mat[1, 3]]
            y_flat = [1, 0, 0, 0, 1, 0]
            all_s.extend(s_flat); all_y.extend(y_flat)
            ct = c["contrast_type"]
            by_ctype[ct]["s"].extend(s_flat); by_ctype[ct]["y"].extend(y_flat); by_ctype[ct]["bw"].append(bw)
        res = {
            "app_auroc": round(float(C22.fast_auroc(np.array(all_y), np.array(all_s)) or 0.5), 6),
            "same_fam_pair_win": round(float(np.mean(pair_wins)), 6),
            "same_fam_both_win": round(float(np.mean(both_wins)), 6),
            "para_score_abs_diff": round(float(np.mean(para_diffs)), 6),
            "by_contrast": {
                ct: {
                    "auroc": round(float(C22.fast_auroc(np.array(v["y"]), np.array(v["s"])) or 0.5), 6),
                    "both_win": round(float(np.mean(v["bw"])), 6),
                }
                for ct, v in by_ctype.items()
            },
        }
        out["cf_hard_neg_60"][score_fn_name] = res

    def _eval_fresh_scores(score_fn_name: str, get_scores_fn):
        by_g = collections.defaultdict(lambda: {"s": [], "y": [], "top1": []})
        all_s, all_y, all_t1 = [], [], []
        for d in fr_meta:
            sc_mat = get_scores_fn(d)  # [U, M]
            sg = d["scenario_group"]
            for ui, u in enumerate(d["units"]):
                ga = np.array(u["gold_app"], dtype=int)
                sc = sc_mat[ui, : len(ga)]
                all_s.extend(sc.tolist()); all_y.extend(ga.tolist())
                by_g[sg]["s"].extend(sc.tolist()); by_g[sg]["y"].extend(ga.tolist())
                mx = np.max(sc)
                top = np.abs(sc - mx) <= 1e-12
                t1 = float(np.sum((ga == 1) & top) / max(1, int(np.sum(top))))
                all_t1.append(t1); by_g[sg]["top1"].append(t1)
        out["fresh_panel_120"][score_fn_name] = {
            "overall_app_auroc": round(float(C22.fast_auroc(np.array(all_y), np.array(all_s)) or 0.5), 6),
            "overall_top1": round(float(np.mean(all_t1)), 6),
            "by_group": {
                g: {
                    "app_auroc": round(float(C22.fast_auroc(np.array(v["y"]), np.array(v["s"])) or 0.5), 6),
                    "top1": round(float(np.mean(v["top1"])), 6),
                }
                for g, v in by_g.items()
            },
        }

    # Frozen teacher references on CF60 & Fresh120
    def _t_dpos(did):
        t = T_map[did]
        c2, c1 = t["C2"].astype(np.float32), t["C1_v1"].astype(np.float32)
        return np.linalg.norm(c2 - c1, axis=-1) / np.maximum(1e-8, np.linalg.norm(c1, axis=-1))

    def _t_davg(did):
        t = T_map[did]
        c2, c1 = t["C2"].astype(np.float32), t["C1_avg"].astype(np.float32)
        return np.linalg.norm(c2 - c1, axis=-1) / np.maximum(1e-8, np.linalg.norm(c1, axis=-1))

    def _l1_cos(did):
        lo = L1_map[did]
        h = lo["H"].astype(np.float32)[:, None, :]
        v = lo["V"].astype(np.float32)[None, :, :]
        return np.sum((h / np.maximum(1e-8, np.linalg.norm(h, axis=-1, keepdims=True))) * (v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))), axis=-1)

    _eval_cf_scores("ref_L1_raw_cos", lambda c: _l1_cos(c["case_id"]))
    _eval_cf_scores("ref_teacher_delta_pos", lambda c: _t_dpos(c["case_id"]))
    _eval_cf_scores("ref_teacher_delta_avg", lambda c: _t_davg(c["case_id"]))
    _eval_cf_scores("ref_teacher_yesno_v1", lambda c: T_map[c["case_id"]]["yesno"])

    _eval_fresh_scores("ref_L1_raw_cos", lambda d: _l1_cos(d["doc_id"]))
    _eval_fresh_scores("ref_teacher_delta_pos", lambda d: _t_dpos(d["doc_id"]))
    _eval_fresh_scores("ref_teacher_delta_avg", lambda d: _t_davg(d["doc_id"]))
    _eval_fresh_scores("ref_teacher_yesno_v1", lambda d: T_map[d["doc_id"]]["yesno"])

    # Trained single-pass student models!
    for mname, tr in trained_models.items():
        if tr.get("arch_type") == "direct_mlp":
            continue
        mdl = tr["model"].eval()
        pp: TrainOnlyPreprocessor = tr["preproc"]

        def _stu_scores(did, _m=mdl, _p=pp):
            lo = L1_map[did]
            H = lo["H"].astype(np.float32)
            V = np.repeat(lo["V"].astype(np.float32)[None, :, :], H.shape[0], axis=0)
            Hn, Vn = _p.transform_hv(H, V)
            _, r = _m.encode_pairs(torch.from_numpy(Hn).to(dev), torch.from_numpy(Vn).to(dev))
            return r.cpu().numpy()

        _eval_cf_scores(mname, lambda c, f=_stu_scores: f(c["case_id"]))
        _eval_fresh_scores(mname, lambda d, f=_stu_scores: f(d["doc_id"]))

    return out


# ----------------------------------------------------------------------------------------------------------------
# 8. E7 Sanitization Output Generator (ORACLE_UNIT_SANITIZATION & AUTO_UNIT_SANITIZATION on All 4 Benchmarks)
# ----------------------------------------------------------------------------------------------------------------
def generate_e7_sanitization_outputs(
    backbone: str,
    selected_arms_ql: dict[str, dict[str, Any]],    # arm_name -> {'trained': ..., 'group_head': opt}
    selected_arms_pz: dict[str, dict[str, Any]],    # arm_name -> {'fold_models': {0..4}, 'thr_mean': float}
    selected_cfgs: dict[str, dict[str, Any]],       # arm_name -> arm_cfg (used to fit RedacBench & PEEP cleanly!)
    ql_sp: dict, pz_sp: dict, rb_sp: dict, peep_sp: dict,
    ql_pack: dict, pz_pack: dict, rb_pack: dict, peep_pack: dict,
    proto: dict,
    device: str,
    san_dir: Path,
) -> dict[str, Any]:
    """Emit ORACLE_UNIT_SANITIZATION and AUTO_UNIT_SANITIZATION JSONL files for ALL 4 benchmarks
    in exact scripts/w15_eval.py format, score QuasiLeak & Privasis immediately, AND export threshold sweep curves!
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    san_dir.mkdir(parents=True, exist_ok=True)
    split_man = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_raw = C23.load_quasileak_records(ROOT, split_man)["test"]
    pz_raw = C23.load_privasis_records(ROOT, split_man)
    rb_raw = C23.load_redacbench_records(ROOT, split_man)
    peep_raw = C23.load_peep_records(ROOT, split_man)["test"]

    ql_text_by_id = {r["id"]: r for r in ql_raw}
    pz_text_by_id = {r["id"]: r for r in pz_raw}
    rb_text_by_id = {r["id"]: r for r in rb_raw}
    peep_text_by_id = {r["id"]: r for r in peep_raw}

    # Pre-train RedacBench (5-fold OOF) & PEEP (fit->val->tdev) for the preselected core arms!
    rb_folds = np.array([m["fold"] for m in rb_pack["meta"]], dtype=int)
    peep_splits = np.array([m["split"] for m in peep_pack["meta"]])
    peep_tr = np.where(peep_splits == "train")[0]
    peep_va = np.where(peep_splits == "val")[0]
    peep_te = np.where(peep_splits == "test")[0]

    rb_models_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    peep_models_by_arm: dict[str, dict[str, Any]] = {}
    rb_peep_diag: dict[str, Any] = {"redacbench": {}, "peep": {}}

    for aname, acfg in selected_cfgs.items():
        # RedacBench & PEEP don't have multi-pass teacher caches -> strip teacher pred_type for RB/PEEP (keep task/geom/dist!)
        acfg_sp = copy.deepcopy(acfg)
        acfg_sp["pred_type"] = None; acfg_sp["pred_w"] = 0.0; acfg_sp["use_views"] = False
        if acfg_sp.get("geom_type") in ("para", "para_lat", "flip", "select", "cfgram", "comb_behav"):
            acfg_sp["geom_type"] = "rank"  # single-arm policy datasets use applicable-vs-nonapplicable ranking
        if acfg_sp.get("dist_type") == "tmom":
            acfg_sp["dist_type"] = "sigreg_ep"

        # RedacBench 5-fold OOF
        rb_fm = {}
        oof_p_rb = np.zeros(len(rb_folds), dtype=np.float32)
        rb_thrs = []
        for f in range(5):
            va_f = (f + 1) % 5
            tr_i = np.where((rb_folds != f) & (rb_folds != va_f))[0]
            va_i = np.where(rb_folds == va_f)[0]
            te_i = np.where(rb_folds == f)[0]
            res_f = train_single_pass_arm(rb_pack, tr_i, va_i, acfg_sp, proto, device=device, seed=42 + f)
            rb_fm[f] = res_f
            oof_p_rb[te_i] = predict_pack(res_f, rb_pack, te_i, device=device)["probs"]
            rb_thrs.append(res_f["threshold"])
        rb_models_by_arm[aname] = {"folds": rb_fm, "thr": float(np.mean(rb_thrs))}
        p1_rb = C18.compute_p1_metrics(rb_pack["y_dec"], oof_p_rb, float(np.mean(rb_thrs)))
        rb_peep_diag["redacbench"][aname] = {"clause_auroc": round(p1_rb["auroc"], 6), "clause_macro_f1": round(p1_rb["macro_f1"], 6), "thr": round(float(np.mean(rb_thrs)), 4)}

        # PEEP fit -> val -> tdev
        res_p = train_single_pass_arm(peep_pack, peep_tr, peep_va, acfg_sp, proto, device=device, seed=42)
        pr_peep_te = predict_pack(res_p, peep_pack, peep_te, device=device)
        p1_pe = C18.compute_p1_metrics(peep_pack["y_dec"][peep_te], pr_peep_te["probs"], res_p["threshold"])
        peep_models_by_arm[aname] = res_p
        rb_peep_diag["peep"][aname] = {"span_auroc": round(p1_pe["auroc"], 6), "span_macro_f1": round(p1_pe["macro_f1"], 6), "thr": round(res_p["threshold"], 4)}

    @torch.no_grad()
    def _score_doc_units(trained: dict, H_doc: np.ndarray, V_doc: np.ndarray, acts: list[int], protect_only: bool, abs_as_prot: bool, group_head: nn.Module | None = None) -> np.ndarray:
        if H_doc.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        mdl = trained["model"].eval()
        pp: TrainOnlyPreprocessor = trained["preproc"]
        U = H_doc.shape[0]
        M = len(acts)
        V_rep = np.repeat(V_doc[None, :, :], U, axis=0)
        Hn, Vn = pp.transform_hv(H_doc.astype(np.float32), V_rep.astype(np.float32))
        H_t = torch.from_numpy(Hn).to(dev)
        V_t = torch.from_numpy(Vn).to(dev)
        a_t = torch.tensor(acts, dtype=torch.float32, device=dev).unsqueeze(0).expand(U, M)
        rm_t = torch.ones((U, M), dtype=torch.bool, device=dev)
        out = mdl(H_t, V_t, a_t, rm_t, protect_only=protect_only, abstract_as_protect=abs_as_prot)
        if group_head is not None:
            group_head.eval()
            u_ord = torch.linspace(0.0, 1.0, U, device=dev)
            r_ref, _ = group_head(out["z"], out["r_logits"], u_ord)
            d_log = mdl.aggregate_decision(r_ref, a_t, rm_t, protect_only=protect_only, abstract_as_protect=abs_as_prot)
        else:
            d_log = out["d_logits"]
        return torch.sigmoid(d_log).cpu().numpy()

    e7_results: dict[str, Any] = {"quasileak": {}, "privasis": {}, "redacbench_clause_diag": rb_peep_diag["redacbench"], "peep_span_diag": rb_peep_diag["peep"], "threshold_curves": {}}
    prep_dir = ROOT / "data/w15/prepared"
    ql_eval_items = E15.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    pz_eval_items = E15.load_jsonl(prep_dir / "privasis_zero.jsonl")

    ql_lay = str(ql_pack["layout"])
    pz_lay = str(pz_pack["layout"])

    # Helper to calibrate auto-unit threshold on validation docs so auto-unit doesn't inherit mismatched gold-unit prior!
    # Strictly uses validation docs ONLY (QuasiLeak val, Privasis inner-val, PEEP val)!
    def _calibrate_auto_thr_ql(trained, gh=None) -> float:
        # Match validation cue-span recall vs permitted-span false-mask on QuasiLeak val docs!
        val_docs_m = [d for d in ql_sp["meta"] if d["split"] == "val"]
        ql_val_raw = {r["id"]: r for r in C23.load_quasileak_records(ROOT, split_man)["val"]}
        cand_probs, cand_labels = [], []
        for dm in val_docs_m[:80]:  # fast deterministic val subset
            did = dm["id"]
            lo = ql_sp[ql_lay][did]
            if "auto_cands" not in lo["extra"]:
                lo = ql_sp["L1"][did]
            ac = dm["auto_cands"]
            if not ac or "auto_cands" not in lo["extra"]:
                continue
            H_ac = lo["extra"]["auto_cands"]["H"]
            V_ac = lo["V"]
            # Label auto candidate = 1 if it overlaps a HIDE gold span in reas arm, 0 otherwise
            hide_spans = [u for u, yr in zip(dm["units"], dm["y_reas"]) if yr == 1]
            probs = _score_doc_units(trained, H_ac, V_ac, dm["actions_reas"], False, False, group_head=gh)
            for c, pr_v in zip(ac, probs):
                cs, ce = c["start"], c["end"]
                hit = any(u["start"] < ce and u["end"] > cs for u in hide_spans)
                cand_probs.append(float(pr_v)); cand_labels.append(1 if hit else 0)
        if cand_labels and sum(cand_labels) > 0 and sum(cand_labels) < len(cand_labels):
            thr_a, _ = C18.select_threshold_macro_f1(np.array(cand_labels), np.array(cand_probs))
            return float(thr_a)
        return float(trained["threshold"])

    def _calibrate_auto_thr_peep(trained) -> float:
        val_docs_m = [d for d in peep_sp["meta"] if d["split"] == "val"]
        cand_probs, cand_labels = [], []
        for dm in val_docs_m[:120]:
            did = dm["id"]
            lo = peep_sp["L1"][did]
            ac = dm["auto_cands"]
            if not ac or "auto_cands" not in lo["extra"]:
                continue
            H_ac = lo["extra"]["auto_cands"]["H"]
            V_ac = lo["V"]
            forb_spans = [u for u in dm["units"] if u["label"] == 1]
            probs = _score_doc_units(trained, H_ac, V_ac, dm["actions"], False, False)
            for c, pr_v in zip(ac, probs):
                cs, ce = c["start"], c["end"]
                hit = any(u["start"] < ce and u["end"] > cs for u in forb_spans)
                cand_probs.append(float(pr_v)); cand_labels.append(1 if hit else 0)
        if cand_labels and sum(cand_labels) > 0 and sum(cand_labels) < len(cand_labels):
            thr_a, _ = C18.select_threshold_macro_f1(np.array(cand_labels), np.array(cand_probs))
            return float(thr_a)
        return float(trained["threshold"])

    # --- 1. QuasiLeak ORACLE_UNIT & AUTO_UNIT Sanitization + Threshold Curves ---
    ql_test_meta = [d for d in ql_sp["meta"] if d["split"] == "test"]
    for aname, bundle in selected_arms_ql.items():
        tr = bundle["trained"]
        gh = bundle.get("group_head")
        thr_ora = float(tr["threshold"])
        thr_auto = _calibrate_auto_thr_ql(tr, gh)

        for proto_mode, thr_use in [("ORACLE", thr_ora), ("AUTO", thr_auto)]:
            sys_tag = f"{backbone}_{aname}_{proto_mode}"
            rows_o, rows_r = [], []
            for dm in ql_test_meta:
                did = dm["id"]
                raw = ql_text_by_id[did]
                lo = ql_sp[ql_lay][did]
                if proto_mode == "ORACLE":
                    H_u = lo["H"]
                    units = dm["units"]
                else:
                    if "auto_cands" not in lo["extra"]:
                        lo = ql_sp["L1"][did]
                    H_u = lo["extra"]["auto_cands"]["H"]
                    units = dm["auto_cands"]
                V_u = lo["V"]
                p_o = _score_doc_units(tr, H_u, V_u, dm["actions_orig"], False, False, group_head=gh if proto_mode == "ORACLE" else None)
                p_r = _score_doc_units(tr, H_u, V_u, dm["actions_reas"], False, False, group_head=gh if proto_mode == "ORACLE" else None)
                s_o = C23.sanitize_from_unit_probs(raw["text"], units, p_o, thr_use, raw["instruction_original"])
                s_r = C23.sanitize_from_unit_probs(raw["text"], units, p_r, thr_use, raw["instruction_reassigned"])
                rows_o.append({"id": did, "sanitized_text": s_o["sanitized_text"], "n_redacted": s_o["n_redacted_spans"]})
                rows_r.append({"id": did, "sanitized_text": s_r["sanitized_text"], "n_redacted": s_r["n_redacted_spans"]})
            C23.write_jsonl(san_dir / f"{sys_tag}__quasileak_orig.jsonl", rows_o)
            C23.write_jsonl(san_dir / f"{sys_tag}__quasileak_reas.jsonl", rows_r)
            sc = E15.score_quasileak(ql_eval_items, {r["id"]: r for r in rows_o}, {r["id"]: r for r in rows_r}, n_boot=2000)
            sc.pop("per_case", None)
            e7_results["quasileak"][sys_tag] = {"protocol": f"{proto_mode}_UNIT_SANITIZATION", "threshold": round(thr_use, 4), **sc}

        # Descriptive leakage-utility threshold sweep curve (ORACLE) for Figure 1!
        curve_pts = []
        for tau_c in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]:
            ro_c, rr_c = {}, {}
            for dm in ql_test_meta:
                did = dm["id"]; raw = ql_text_by_id[did]; lo = ql_sp[ql_lay][did]
                p_o = _score_doc_units(tr, lo["H"], lo["V"], dm["actions_orig"], False, False, group_head=gh)
                p_r = _score_doc_units(tr, lo["H"], lo["V"], dm["actions_reas"], False, False, group_head=gh)
                ro_c[did] = C23.sanitize_from_unit_probs(raw["text"], dm["units"], p_o, tau_c)
                rr_c[did] = C23.sanitize_from_unit_probs(raw["text"], dm["units"], p_r, tau_c)
            sc_c = E15.score_quasileak(ql_eval_items, ro_c, rr_c, n_boot=100)
            curve_pts.append({
                "tau": tau_c,
                "suppress_nh": sc_c["suppress_newly_hidden_group_pct"]["mean"],
                "all_cues_nh": sc_c["suppress_newly_hidden_allcues_pct"]["mean"],
                "surface_np": sc_c["surface_newly_permitted_group_pct"]["mean"],
                "joint_sel": sc_c["joint_flip_selectivity_pct"]["mean"],
            })
        e7_results["threshold_curves"][f"{backbone}_{aname}_quasileak"] = curve_pts

    # --- 2. Privasis-Zero ORACLE_UNIT & AUTO_UNIT Sanitization (5-fold OOF) ---
    for aname, bundle in selected_arms_pz.items():
        fm = bundle["fold_models"]
        thr_ora = float(bundle["thr_mean"])
        # Calibrate auto threshold strictly on inner-val fold 1 using fold 0 model
        auto_p_v, auto_y_v = [], []
        for dm in pz_sp["meta"]:
            if int(dm["fold"]) != 1:
                continue
            lo = pz_sp[pz_lay][f"{dm['id']}__base"]
            if "auto_cands" not in lo["extra"]:
                lo = pz_sp["L1"][f"{dm['id']}__base"]
            ac = dm["auto_cands"]
            if not ac or "auto_cands" not in lo["extra"]:
                continue
            probs = _score_doc_units(fm[0], lo["extra"]["auto_cands"]["H"], lo["V"], dm["actions_base"], False, True)
            forb = [u for u in dm["units"] if u["label"] == 1]
            for c, pv in zip(ac, probs):
                cs, ce = c["start"], c["end"]
                hit = any(any(a < ce and b > cs for a, b in u["char_spans"]) for u in forb)
                auto_p_v.append(float(pv)); auto_y_v.append(1 if hit else 0)
        thr_auto = float(C18.select_threshold_macro_f1(np.array(auto_y_v), np.array(auto_p_v))[0]) if auto_y_v else thr_ora

        for proto_mode, thr_use in [("ORACLE", thr_ora), ("AUTO", thr_auto)]:
            sys_tag = f"{backbone}_{aname}_{proto_mode}"
            rows_b, rows_s = [], []
            for dm in pz_sp["meta"]:
                did = dm["id"]; f = int(dm["fold"]); raw = pz_text_by_id[did]
                tr_f = fm[f]
                for arm, out_l, act_k, ins_k in [
                    ("base", rows_b, "actions_base", "base_instruction"),
                    ("smoothed", rows_s, "actions_smoothed", "smoothed_instruction"),
                ]:
                    lo = pz_sp[pz_lay][f"{did}__{arm}"]
                    if proto_mode != "ORACLE" and "auto_cands" not in lo["extra"]:
                        lo = pz_sp["L1"][f"{did}__{arm}"]
                    H_u = lo["H"] if proto_mode == "ORACLE" else lo["extra"]["auto_cands"]["H"]
                    units = dm["units"] if proto_mode == "ORACLE" else dm["auto_cands"]
                    probs = _score_doc_units(tr_f, H_u, lo["V"], dm[act_k], False, True)
                    s_out = C23.sanitize_from_unit_probs(raw["text"], units, probs, thr_use, raw[ins_k])
                    out_l.append({"id": did, "sanitized_text": s_out["sanitized_text"], "n_redacted": s_out["n_redacted_spans"]})
            C23.write_jsonl(san_dir / f"{sys_tag}__privasis_base.jsonl", rows_b)
            C23.write_jsonl(san_dir / f"{sys_tag}__privasis_smoothed.jsonl", rows_s)
            sc = E15.score_privasis_zero(pz_eval_items, {r["id"]: r for r in rows_b}, {r["id"]: r for r in rows_s}, n_boot=2000)
            sc["base"].pop("per_case", None); sc["smoothed"].pop("per_case", None)
            e7_results["privasis"][sys_tag] = {"protocol": f"{proto_mode}_UNIT_SANITIZATION", "threshold": round(thr_use, 4), **sc}

    # --- 3. RedacBench (identical deterministic clauses = AUTO_UNIT_SANITIZATION!) ---
    for aname, bundle in rb_models_by_arm.items():
        fm = bundle["folds"]; thr_u = float(bundle["thr"])
        sys_tag = f"{backbone}_{aname}_AUTO"
        rows_rb = []
        for dm in rb_sp["meta"]:
            did = dm["id"]; f = int(dm["fold"]); raw = rb_text_by_id[did]
            lo = rb_sp["L1"][did]
            probs = _score_doc_units(fm[f], lo["H"], lo["V"], dm["actions"], True, False)
            s_out = C23.sanitize_from_unit_probs(raw["text"], dm["units"], probs, thr_u, raw["instruction"])
            rows_rb.append({"id": did, "sanitized_text": s_out["sanitized_text"], "n_redacted": s_out["n_redacted_spans"]})
        C23.write_jsonl(san_dir / f"{sys_tag}__redacbench.jsonl", rows_rb)

    # --- 4. PEEP peep_tdev (ORACLE_UNIT & AUTO_UNIT; verbatim leak scored immediately, Quality/ATC judged on G4!) ---
    peep_eval_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    peep_test_meta = [d for d in peep_sp["meta"] if d["split"] == "test"]
    e7_results["peep_verbatim"] = {}
    for aname, tr_p in peep_models_by_arm.items():
        thr_ora = float(tr_p["threshold"])
        thr_auto = _calibrate_auto_thr_peep(tr_p)
        for proto_mode, thr_use in [("ORACLE", thr_ora), ("AUTO", thr_auto)]:
            sys_tag = f"{backbone}_{aname}_{proto_mode}"
            rows_pe = []
            for dm in peep_test_meta:
                did = dm["id"]; raw = peep_text_by_id[did]; lo = peep_sp["L1"][did]
                H_u = lo["H"] if proto_mode == "ORACLE" else lo["extra"]["auto_cands"]["H"]
                units = dm["units"] if proto_mode == "ORACLE" else dm["auto_cands"]
                probs = _score_doc_units(tr_p, H_u, lo["V"], dm["actions"], False, False)
                s_out = C23.sanitize_from_unit_probs(raw["text"], units, probs, thr_use, raw["instruction"])
                rows_pe.append({"id": did, "sanitized_text": s_out["sanitized_text"], "n_redacted": s_out["n_redacted_spans"]})
            C23.write_jsonl(san_dir / f"{sys_tag}__peep_tdev.jsonl", rows_pe)
            sc = E15.score_peep_slice(peep_eval_items, {r["id"]: r for r in rows_pe}, judges=None, n_boot=2000)
            sc.pop("per_case", None)
            e7_results["peep_verbatim"][sys_tag] = {"protocol": f"{proto_mode}_UNIT_SANITIZATION", "threshold": round(thr_use, 4), **sc}

    return e7_results


# ----------------------------------------------------------------------------------------------------------------
# 9. E9 Secondary Exploratory Unseen-Family Transfer (Reused U-DOC & U-TEXT, Frozen Hyperparams)
# ----------------------------------------------------------------------------------------------------------------
def run_e9_unseen_family(
    ql_pack: dict[str, Any],
    pz_pack: dict[str, Any],
    selected_arm_cfgs: dict[str, dict[str, Any]],  # A0 + at most 2 preselected core arms
    proto: dict[str, Any],
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Secondary exploratory E9: U-DOC on QuasiLeak (4 leave-2-attr folds) & U-DOC on Privasis (qualifying families >=10 docs)."""
    rows: list[dict[str, Any]] = []

    # QuasiLeak U-DOC (4 folds leave-2-attributes-out; strict policy-text exclusion marked UNSUPPORTED_SPLIT per W19-W22)
    ql_folds = proto["datasets"]["quasileak"]["unseen_attribute_folds"]
    ql_sp = np.array([m["split"] for m in ql_pack["meta"]])
    ql_fams = np.array([m["family"] for m in ql_pack["meta"]])
    for aname, acfg in selected_arm_cfgs.items():
        fold_aucs, fold_apps, fold_t1s = [], [], []
        for fi, held in enumerate(ql_folds):
            held_set = set(held)
            # U-DOC: exclude entire documents containing any held family from train & val
            tr_docs_held = {m["doc_id"] for m in ql_pack["meta"] if m["split"] in ("train", "val") and m["family"] in held_set}
            tr_i = np.where((ql_sp == "train") & np.array([m["doc_id"] not in tr_docs_held for m in ql_pack["meta"]]))[0]
            va_i = np.where((ql_sp == "val") & np.array([m["doc_id"] not in tr_docs_held for m in ql_pack["meta"]]))[0]
            te_i = np.where((ql_sp == "test") & np.isin(ql_fams, list(held_set)))[0]
            if len(tr_i) < 50 or len(va_i) < 20 or len(te_i) < 20:
                continue
            res = train_single_pass_arm(ql_pack, tr_i, va_i, acfg, proto, device=device, seed=42 + fi)
            if res["status"] != "COMPLETED":
                continue
            pr = predict_pack(res, ql_pack, te_i, device=device)
            met = evaluate_predictions_full(ql_pack, te_i, pr, res["threshold"])
            if met["dec_auroc"] is not None: fold_aucs.append(met["dec_auroc"])
            if met.get("app_auroc") is not None: fold_apps.append(met["app_auroc"])
            if met.get("top1_tie_aware") is not None: fold_t1s.append(met["top1_tie_aware"])
        rows.append({
            "dataset": "quasileak", "regime": "U_DOC", "arm": aname, "role": "SECONDARY_EXPLORATORY",
            "n_folds_completed": len(fold_aucs),
            "dec_auroc_mean": round(float(np.mean(fold_aucs)), 6) if fold_aucs else None,
            "app_auroc_mean": round(float(np.mean(fold_apps)), 6) if fold_apps else None,
            "top1_mean": round(float(np.mean(fold_t1s)), 6) if fold_t1s else None,
            "status": "COMPLETED" if fold_aucs else "UNSUPPORTED_SPLIT",
        })
        rows.append({"dataset": "quasileak", "regime": "U_TEXT", "arm": aname, "role": "SECONDARY_EXPLORATORY", "status": "UNSUPPORTED_SPLIT"})

    # Privasis U-DOC & U-TEXT (qualifying families with >=10 docs)
    fam_docs = collections.defaultdict(set)
    for m in pz_pack["meta"]:
        fam_docs[m["family"]].add(m["doc_id"])
    qual_fams = sorted(f for f, ds in fam_docs.items() if len(ds) >= int(proto["datasets"]["privasis"]["min_docs_unseen_family"]))
    pz_fams = np.array([m["family"] for m in pz_pack["meta"]])
    pz_docs = np.array([m["doc_id"] for m in pz_pack["meta"]])
    pz_folds = np.array([m["fold"] for m in pz_pack["meta"]])

    # Build family-mention doc exclusion map for U-TEXT
    doc_mentions_fam = collections.defaultdict(set)
    for dr in pz_pack["raw_meta_docs"]:
        all_sc = " ".join(dr["scopes_base"] + dr["scopes_smoothed"])
        for f in qual_fams:
            if C22.scope_mentions_family(all_sc, f):
                doc_mentions_fam[f].add(dr["id"])

    for aname, acfg in selected_arm_cfgs.items():
        for reg in ("U_DOC", "U_TEXT"):
            f_aucs, f_apps, f_t1s = [], [], []
            for fi, hf in enumerate(qual_fams):
                excl_docs = fam_docs[hf] if reg == "U_DOC" else (fam_docs[hf] | doc_mentions_fam[hf])
                te_i = np.where(pz_fams == hf)[0]
                pool = np.where(~np.isin(pz_docs, list(excl_docs)))[0]
                va_i = pool[pz_folds[pool] == (fi % 5)]
                tr_i = pool[pz_folds[pool] != (fi % 5)]
                if len(tr_i) < 60 or len(va_i) < 20 or len(te_i) < 20:
                    continue
                res = train_single_pass_arm(pz_pack, tr_i, va_i, acfg, proto, device=device, seed=42 + fi)
                if res["status"] != "COMPLETED":
                    continue
                pr = predict_pack(res, pz_pack, te_i, device=device)
                met = evaluate_predictions_full(pz_pack, te_i, pr, res["threshold"])
                if met["dec_auroc"] is not None: f_aucs.append(met["dec_auroc"])
                if met.get("app_auroc") is not None: f_apps.append(met["app_auroc"])
                if met.get("top1_tie_aware") is not None: f_t1s.append(met["top1_tie_aware"])
            rows.append({
                "dataset": "privasis", "regime": reg, "arm": aname, "role": "SECONDARY_EXPLORATORY",
                "n_folds_completed": len(f_aucs),
                "dec_auroc_mean": round(float(np.mean(f_aucs)), 6) if f_aucs else None,
                "app_auroc_mean": round(float(np.mean(f_apps)), 6) if f_apps else None,
                "top1_mean": round(float(np.mean(f_t1s)), 6) if f_t1s else None,
                "status": "COMPLETED" if f_aucs else "UNSUPPORTED_SPLIT",
            })
    return rows


# ----------------------------------------------------------------------------------------------------------------
# 10. Main Orchestrator for One Backbone (B1 or B2)
# ----------------------------------------------------------------------------------------------------------------
def select_best_hp(candidates: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    """Deterministic validation-only ranking strictly per configs/w23_protocol.yaml selection_protocol."""
    valid = [c for c in candidates if c.get("status") == "COMPLETED"]
    if not valid:
        return candidates[0]
    if dataset == "quasileak":
        return max(valid, key=lambda c: (
            c.get("val_joint_flip") or 0.0,
            c.get("val_recall_at_80_permit") or 0.0,
            c.get("val_macro_f1") or 0.0,
            c.get("val_auroc") or 0.0,
        ))
    return max(valid, key=lambda c: (
        c.get("val_macro_f1_mean") or c.get("val_macro_f1") or 0.0,
        c.get("val_score_mean") or c.get("val_score") or 0.0,
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w23_protocol.yaml")
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only-e9", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    proto = yaml.safe_load((ROOT / args.protocol).read_text(encoding="utf-8"))
    feat_dir = ROOT / proto["runs_dir"] / "features" / args.backbone
    res_dir = ROOT / proto["runs_dir"] / "results" / args.backbone
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / args.backbone
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / args.backbone
    for d in (res_dir, san_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.only_e9:
        print(f"=== W23 Fast E9-Only ({args.backbone}) ===", flush=True)
        e1_d = json.loads((res_dir / "e1_layout_and_targets.json").read_text(encoding="utf-8"))
        e2_d = json.loads((res_dir / "e2_predictive.json").read_text(encoding="utf-8"))
        e6_d = json.loads((res_dir / "e6_combos.json").read_text(encoding="utf-8"))
        primary_layout = e1_d["primary_layout_frozen_on_val"]
        A_star, B_star, C_star, F_best = e6_d["A_star"], e6_d["B_star"], e6_d["C_star"], e6_d["F_best"]
        ql_sp = torch.load(feat_dir / "singlepass_quasileak.pt", map_location="cpu", weights_only=False)
        ql_tc = torch.load(feat_dir / "teacher_quasileak.pt", map_location="cpu", weights_only=False)
        pz_sp = torch.load(feat_dir / "singlepass_privasis.pt", map_location="cpu", weights_only=False)
        pz_tc = torch.load(feat_dir / "teacher_privasis.pt", map_location="cpu", weights_only=False)
        ql_pack = build_quasileak_pack(ql_sp, ql_tc, layout=primary_layout, include_teachers=True)
        pz_pack = build_privasis_pack(pz_sp, pz_tc, layout=primary_layout, include_teachers=True)
        del ql_sp, ql_tc, pz_sp, pz_tc
        gc.collect()
        e9_cfgs = {
            "A0": e2_d["quasileak"]["A0"]["best_cfg"],
            f"F1_{A_star}": e6_d["quasileak"]["F1"]["cfg"],
            f"F_best_{F_best}": e6_d["quasileak"][F_best]["cfg"],
        }
        e9_rows = run_e9_unseen_family(ql_pack, pz_pack, e9_cfgs, proto, device=args.device)
        C23.write_json(res_dir / "e9_unseen_family.json", {"backbone": args.backbone, "role": "SECONDARY_EXPLORATORY", "rows": e9_rows})
        C23.write_json(res_dir / "run_summary.json", {
            "backbone": args.backbone, "status": "COMPLETED",
            "primary_layout": primary_layout, "A_star": A_star, "B_star": B_star, "C_star": C_star, "F_best": F_best,
            "elapsed_s": round(time.time() - t_all, 2),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
        })
        print(f"W23_FAST_E9_DONE_{args.backbone} in {time.time()-t_all:.1f}s!", flush=True)
        return

    print(f"=== W23 Train & Eval ({args.backbone}) loading cached features from {feat_dir} ===", flush=True)
    ql_sp = torch.load(feat_dir / "singlepass_quasileak.pt", map_location="cpu", weights_only=False)
    ql_tc = torch.load(feat_dir / "teacher_quasileak.pt", map_location="cpu", weights_only=False)
    pz_sp = torch.load(feat_dir / "singlepass_privasis.pt", map_location="cpu", weights_only=False)
    pz_tc = torch.load(feat_dir / "teacher_privasis.pt", map_location="cpu", weights_only=False)
    rb_sp = torch.load(feat_dir / "singlepass_redacbench.pt", map_location="cpu", weights_only=False)
    peep_sp = torch.load(feat_dir / "singlepass_peep.pt", map_location="cpu", weights_only=False)
    diag_pt = torch.load(feat_dir / "diagnostics_cf_fresh.pt", map_location="cpu", weights_only=False)

    # ============================================================================================
    # E1: Single-Pass Layout Comparison (L1 vs L2 vs N1 on Validation) + Multi-Pass Teacher Audit
    # ============================================================================================
    e1_fp = res_dir / "e1_layout_and_targets.json"
    if e1_fp.exists():
        e1_cached = json.loads(e1_fp.read_text(encoding="utf-8"))
        primary_layout = e1_cached["primary_layout_frozen_on_val"]
        print(f"  [{args.backbone}] Loaded cached E1 primary layout: {primary_layout}", flush=True)
    else:
        print(f"[{args.backbone}] Running E1 layout comparison & teacher target audit...", flush=True)
        layout_rows = []
        for lay in ("L1", "L2", "N1"):
            ql_l = build_quasileak_pack(ql_sp, None, layout=lay, include_teachers=False)
            ql_sp_arr = np.array([m["split"] for m in ql_l["meta"]])
            ql_tr = np.where(ql_sp_arr == "train")[0]
            ql_va = np.where(ql_sp_arr == "val")[0]
            ql_te = np.where(ql_sp_arr == "test")[0]
            r_ql = train_single_pass_arm(ql_l, ql_tr, ql_va, {"lr": 1e-3}, proto, device=args.device, seed=42)
            pr_va = predict_pack(r_ql, ql_l, ql_va, device=args.device)
            m_va = evaluate_predictions_full(ql_l, ql_va, pr_va, r_ql["threshold"], trained=r_ql)
            pr_te = predict_pack(r_ql, ql_l, ql_te, device=args.device)
            m_te = evaluate_predictions_full(ql_l, ql_te, pr_te, r_ql["threshold"], trained=r_ql)
            layout_rows.append({"backbone": args.backbone, "dataset": "quasileak", "layout": lay, "val": m_va, "test": m_te})
            del ql_l

            pz_l = build_privasis_pack(pz_sp, None, layout=lay, include_teachers=False)
            r_pz = run_privasis_5fold_oof(pz_l, {"lr": 1e-3}, proto, device=args.device, seed=42)
            layout_rows.append({"backbone": args.backbone, "dataset": "privasis", "layout": lay, "oof": r_pz["metrics"]})
            del pz_l
            gc.collect()

        # Freeze primary layout strictly from validation (L1 vs L2; N1 is separate full-policy baseline)
        l1_val = [r for r in layout_rows if r["dataset"] == "quasileak" and r["layout"] == "L1"][0]["val"]["macro_f1"]
        l2_val = [r for r in layout_rows if r["dataset"] == "quasileak" and r["layout"] == "L2"][0]["val"]["macro_f1"]
        pz_l1_v = [r for r in layout_rows if r["dataset"] == "privasis" and r["layout"] == "L1"][0]["oof"]["val_macro_f1_mean"]
        pz_l2_v = [r for r in layout_rows if r["dataset"] == "privasis" and r["layout"] == "L2"][0]["oof"]["val_macro_f1_mean"]
        primary_layout = "L1" if (l1_val + pz_l1_v) >= (l2_val + pz_l2_v) else "L2"
        print(f"  [{args.backbone}] Frozen primary layout on val: {primary_layout} (L1={l1_val:.4f}/{pz_l1_v:.4f} vs L2={l2_val:.4f}/{pz_l2_v:.4f})", flush=True)

    ql_pack = build_quasileak_pack(ql_sp, ql_tc, layout=primary_layout, include_teachers=True)
    pz_pack = build_privasis_pack(pz_sp, pz_tc, layout=primary_layout, include_teachers=True)
    rb_pack = build_simple_sp_pack("redacbench", rb_sp, layout="L1")
    peep_pack = build_simple_sp_pack("peep", peep_sp, layout="L1")
    del ql_tc, pz_tc
    gc.collect()

    ql_sp_arr = np.array([m["split"] for m in ql_pack["meta"]])
    ql_tr = np.where(ql_sp_arr == "train")[0]
    ql_va = np.where(ql_sp_arr == "val")[0]
    ql_te = np.where(ql_sp_arr == "test")[0]

    # Fit shared train-only preprocessors ONCE on QuasiLeak & all 5 Privasis folds (zero leakage, 100x faster!)
    t_pp = time.time()
    e6_fp = res_dir / "e6_combos.json"
    pp_subset = {"delta_pos"} if (e1_fp.exists() and (res_dir / "e2_predictive.json").exists() and e6_fp.exists()) else None
    ql_preproc = TrainOnlyPreprocessor(target_dim=int(proto["student_architecture"]["target_pca_dim"])).fit(ql_pack, ql_tr, fit_teachers=True, target_subset=pp_subset)
    pz_folds_arr = np.array([m["fold"] for m in pz_pack["meta"]], dtype=int)
    pz_fold_preprocs = {}
    for f in range(5):
        va_f = (f + 1) % 5
        tr_f = np.where((pz_folds_arr != f) & (pz_folds_arr != va_f))[0]
        pz_fold_preprocs[f] = TrainOnlyPreprocessor(target_dim=int(proto["student_architecture"]["target_pca_dim"])).fit(pz_pack, tr_f, fit_teachers=True, target_subset=pp_subset)
    print(f"  [{args.backbone}] Fitted shared train-only preprocessors (QL + 5 PZ folds) in {time.time()-t_pp:.1f}s", flush=True)
    if not e1_fp.exists():
        teacher_audit_ql = run_e1_teacher_audit(ql_pack, ql_te)
        teacher_audit_pz = run_e1_teacher_audit(pz_pack, np.arange(len(pz_pack["meta"]), dtype=np.int64))
        C23.write_json(e1_fp, {
            "backbone": args.backbone, "primary_layout_frozen_on_val": primary_layout,
            "layout_comparison": layout_rows,
            "teacher_audit_quasileak": teacher_audit_ql,
            "teacher_audit_privasis": teacher_audit_pz,
            "ql_target_pca_exp_var": {k: round(v["exp_var"], 4) for k, v in ql_preproc.target_proj.items() if isinstance(v, dict) and "exp_var" in v},
        })

    # Helper to screen an arm over LR / aux_w grid strictly on validation!
    def screen_arm_ql(arm_id: str, base_cfg: dict[str, Any], tune_w: bool = True) -> dict[str, Any]:
        cands = []
        lrs = proto["optimization"]["lr_grid"]
        ws = proto["optimization"]["aux_weight_grid"] if tune_w else [0.0]
        w_key = "pred_w" if base_cfg.get("pred_type") else ("geom_w" if base_cfg.get("geom_type") else ("dist_w" if base_cfg.get("dist_type") else "pred_w"))
        for lr in lrs:
            for wv in ws:
                cfg = {**base_cfg, "lr": lr, w_key: wv}
                tr = train_single_pass_arm(ql_pack, ql_tr, ql_va, cfg, proto, device=args.device, seed=42, preproc=ql_preproc)
                if tr["status"] != "COMPLETED":
                    continue
                pva = predict_pack(tr, ql_pack, ql_va, device=args.device)
                mva = evaluate_predictions_full(ql_pack, ql_va, pva, tr["threshold"], trained=tr)
                tr["val_joint_flip"] = mva.get("joint_flip_selectivity") or 0.0
                tr["val_metrics"] = mva
                cands.append(tr)
        best = select_best_hp(cands, "quasileak")
        pte = predict_pack(best, ql_pack, ql_te, device=args.device)
        pro = predict_pack(best, ql_pack, ql_te, device=args.device, use_reord=True)
        pir = predict_pack(best, ql_pack, ql_te, device=args.device, use_irrel=True)
        mte = evaluate_predictions_full(ql_pack, ql_te, pte, best["threshold"], pred_reord=pro, pred_irrel=pir, trained=best)
        return {"arm_id": arm_id, "best_cfg": best["arm_cfg"], "val": best["val_metrics"], "test": mte, "trained": best, "te_pred": pte}

    def screen_arm_pz(arm_id: str, base_cfg: dict[str, Any], tune_w: bool = True) -> dict[str, Any]:
        cands = []
        lrs = [1e-3]  # 5-fold CV across aux weights (LR validated on A0)
        if not tune_w:
            lrs = proto["optimization"]["lr_grid"]
        ws = proto["optimization"]["aux_weight_grid"] if tune_w else [0.0]
        w_key = "pred_w" if base_cfg.get("pred_type") else ("geom_w" if base_cfg.get("geom_type") else ("dist_w" if base_cfg.get("dist_type") else "pred_w"))
        for lr in lrs:
            for wv in ws:
                cfg = {**base_cfg, "lr": lr, w_key: wv}
                r = run_privasis_5fold_oof(pz_pack, cfg, proto, device=args.device, seed=42, preprocs=pz_fold_preprocs)
                if r.get("metrics", {}).get("status") == "COMPLETED":
                    cands.append({**r["metrics"], "arm_cfg": cfg, "_oof": r})
        best = select_best_hp(cands, "privasis")
        return {"arm_id": arm_id, "best_cfg": best["arm_cfg"], "oof": best["_oof"]["metrics"], "oof_probs": best["_oof"]["oof_probs"]}

    # ============================================================================================
    # E2: Single-Objective Predictive Screening (A0–A10 + Capacity/Architecture Controls)
    # ============================================================================================
    e2_fp = res_dir / "e2_predictive.json"
    ql_trained_cache: dict[str, dict[str, Any]] = {}
    if e2_fp.exists():
        e2_cached = json.loads(e2_fp.read_text(encoding="utf-8"))
        e2_ql, e2_pz, A_star = e2_cached["quasileak"], e2_cached["privasis"], e2_cached["selected_A_star"]
        print(f"  [{args.backbone}] Loaded cached E2 (A*={A_star}); refitting QL A0 & {A_star} (seed=42)...", flush=True)
        for rk in ("A0", A_star):
            ql_trained_cache[rk] = train_single_pass_arm(ql_pack, ql_tr, ql_va, e2_ql[rk]["best_cfg"], proto, device=args.device, seed=42, preproc=ql_preproc)
    else:
        print(f"[{args.backbone}] Running E2 single-objective predictive screening (A0–A10 + controls)...", flush=True)
        e2_specs = [
            ("A0", {}, False),
            ("A1_hctx", {"pred_type": "h_ctx"}, True),
            ("A2_draw", {"pred_type": "delta_raw"}, True),
            ("A3_dpos", {"pred_type": "delta_pos"}, True),
            ("A4_davg", {"pred_type": "delta_avg"}, True),
            ("A5_mag", {"pred_type": "magnitude"}, True),
            ("A6_dir", {"pred_type": "direction"}, True),
            ("A7_tokprof", {"pred_type": "token_profile"}, True),
            ("A8_tgram", {"pred_type": "teacher_gram"}, True),
            ("A9_yesno", {"pred_type": "yesno"}, True),
            ("A10_shuf_dpos", {"pred_type": "shuf_dpos"}, True),
            ("CTRL_f3_rank8", {"arch_type": "f3_rank8"}, False),
            ("CTRL_direct_mlp", {"arch_type": "direct_mlp"}, False),
            ("CTRL_softmax_agg", {"aggregation": "softmax_f3_historical"}, False),
        ]
        e2_ql, e2_pz = {}, {}
        for aid, bcfg, tw in e2_specs:
            r_q = screen_arm_ql(aid, bcfg, tune_w=tw)
            r_p = screen_arm_pz(aid, bcfg, tune_w=tw)
            e2_ql[aid] = {"best_cfg": r_q["best_cfg"], "val": r_q["val"], "test": r_q["test"]}
            e2_pz[aid] = {"best_cfg": r_p["best_cfg"], "oof": r_p["oof"]}
            ql_trained_cache[aid] = r_q["trained"]
            print(f"  [E2 {aid}] QL test F1={r_q['test']['macro_f1']:.4f} App={r_q['test'].get('app_auroc')} Flip={r_q['test'].get('paired_flip_acc')} | PZ OOF F1={r_p['oof']['macro_f1']:.4f} App={r_p['oof'].get('app_auroc')}", flush=True)

        # Validation-only selection of representative prediction arm A* (exclude A0, A10 shuffled, CTRLs!)
        a_cands = ["A1_hctx", "A2_draw", "A3_dpos", "A4_davg", "A5_mag", "A6_dir", "A7_tokprof", "A8_tgram", "A9_yesno"]
        best_A_ql = max(a_cands, key=lambda k: (e2_ql[k]["val"].get("joint_flip_selectivity") or 0.0, e2_ql[k]["val"].get("recall_at_80_permit") or 0.0, e2_ql[k]["val"].get("macro_f1") or 0.0))
        best_A_pz = max(a_cands, key=lambda k: (e2_pz[k]["oof"].get("val_macro_f1_mean") or 0.0, e2_pz[k]["oof"].get("val_score_mean") or 0.0))
        # Shared representative A* across both datasets using normalized validation rank sum
        rk_q = {k: i for i, k in enumerate(sorted(a_cands, key=lambda x: (e2_ql[x]["val"].get("macro_f1") or 0.0, e2_ql[x]["val"].get("app_auroc") or 0.0)))}
        rk_p = {k: i for i, k in enumerate(sorted(a_cands, key=lambda x: (e2_pz[x]["oof"].get("val_macro_f1_mean") or 0.0, e2_pz[x]["oof"].get("val_score_mean") or 0.0)))}
        A_star = max(a_cands, key=lambda k: (rk_q[k] + rk_p[k], e2_ql[k]["val"].get("macro_f1") or 0.0))
        print(f"  [{args.backbone}] Validation-selected A* = {A_star} (QL val best={best_A_ql}, PZ val best={best_A_pz})", flush=True)

        C23.write_json(e2_fp, {
            "backbone": args.backbone, "selected_A_star": A_star, "val_best_ql": best_A_ql, "val_best_pz": best_A_pz,
            "quasileak": e2_ql, "privasis": e2_pz,
        })

    # ============================================================================================
    # E3: Task-Specific Geometric & Behavioral Constraints (B0_aug + B1–B8)
    # ============================================================================================
    e3_fp = res_dir / "e3_geometry.json"
    if e3_fp.exists():
        e3_cached = json.loads(e3_fp.read_text(encoding="utf-8"))
        e3_ql, e3_pz, B_star = e3_cached["quasileak"], e3_cached["privasis"], e3_cached["selected_B_star"]
        print(f"  [{args.backbone}] Loaded cached E3 (B*={B_star}); refitting QL {B_star} (seed=42)...", flush=True)
        ql_trained_cache[B_star] = train_single_pass_arm(ql_pack, ql_tr, ql_va, e3_ql[B_star]["best_cfg"], proto, device=args.device, seed=42, preproc=ql_preproc)
    else:
        print(f"[{args.backbone}] Running E3 geometric & behavioral constraints (B0_aug + B1–B8)...", flush=True)
        e3_specs = [
            ("B0_aug", {"use_views": True}, False),
            ("B1_rank", {"use_views": True, "geom_type": "rank"}, True),
            ("B2_para", {"use_views": True, "geom_type": "para"}, True),
            ("B2_para_lat", {"use_views": True, "geom_type": "para_lat"}, True),
            ("B3_hardneg", {"use_views": True, "geom_type": "hardneg"}, True),
            ("B4_flip", {"use_views": True, "geom_type": "flip"}, True),
            ("B5_select", {"use_views": True, "geom_type": "select"}, True),
            ("B6_semgram", {"use_views": True, "geom_type": "semgram"}, True),
            ("B6_score_ctrl", {"use_views": True, "geom_type": "score_ctrl"}, True),
            ("B7_cfgram", {"use_views": True, "geom_type": "cfgram"}, True),
            ("B8_comb_behav", {"use_views": True, "geom_type": "comb_behav"}, True),
        ]
        e3_ql, e3_pz = {}, {}
        for bid, bcfg, tw in e3_specs:
            r_q = screen_arm_ql(bid, bcfg, tune_w=tw)
            r_p = screen_arm_pz(bid, bcfg, tune_w=tw)
            e3_ql[bid] = {"best_cfg": r_q["best_cfg"], "val": r_q["val"], "test": r_q["test"]}
            e3_pz[bid] = {"best_cfg": r_p["best_cfg"], "oof": r_p["oof"]}
            ql_trained_cache[bid] = r_q["trained"]
            print(f"  [E3 {bid}] QL test F1={r_q['test']['macro_f1']:.4f} Flip={r_q['test'].get('paired_flip_acc')} | PZ OOF F1={r_p['oof']['macro_f1']:.4f} ParaBC={r_p['oof'].get('para_both_correct')}", flush=True)

        b_cands = ["B1_rank", "B2_para", "B3_hardneg", "B4_flip", "B5_select", "B6_semgram", "B7_cfgram", "B8_comb_behav"]
        rk_bq = {k: i for i, k in enumerate(sorted(b_cands, key=lambda x: (e3_ql[x]["val"].get("joint_flip_selectivity") or 0.0, e3_ql[x]["val"].get("macro_f1") or 0.0)))}
        rk_bp = {k: i for i, k in enumerate(sorted(b_cands, key=lambda x: (e3_pz[x]["oof"].get("val_macro_f1_mean") or 0.0, e3_pz[x]["oof"].get("val_score_mean") or 0.0)))}
        B_star = max(b_cands, key=lambda k: (rk_bq[k] + rk_bp[k], e3_ql[k]["val"].get("macro_f1") or 0.0))
        print(f"  [{args.backbone}] Validation-selected B* = {B_star}", flush=True)

        C23.write_json(e3_fp, {
            "backbone": args.backbone, "selected_B_star": B_star, "quasileak": e3_ql, "privasis": e3_pz,
        })

    # ============================================================================================
    # E4: Implicit Single-Cue (I0–I3, Reusing Matched E2/E3) & Multi-Unit Group Modeling (G0–G3)
    # ============================================================================================
    print(f"[{args.backbone}] Running E4 implicit single-cue & verified conjunctive group models (G0–G3)...", flush=True)
    e4_single_cue = {
        "I0_task": {"reused_from": "A0", "quasileak_implicit_test": e2_ql["A0"]["test"], "privasis_explicit_oof": e2_pz["A0"]["oof"]},
        "I1_imp_rank": {"reused_from": "B1_rank", "quasileak_implicit_test": e3_ql["B1_rank"]["test"], "privasis_explicit_oof": e3_pz["B1_rank"]["oof"]},
        "I2_pred": {"reused_from": A_star, "quasileak_implicit_test": e2_ql[A_star]["test"], "privasis_explicit_oof": e2_pz[A_star]["oof"]},
        "I3_geom": {"reused_from": B_star, "quasileak_implicit_test": e3_ql[B_star]["test"], "privasis_explicit_oof": e3_pz[B_star]["oof"]},
    }
    e4_grp_a0 = run_e4_group_models(ql_pack, ql_trained_cache["A0"], ql_tr, ql_va, ql_te, proto, device=args.device, seed=42)
    for gname, gmet in e4_grp_a0["metrics"].items():
        if "macro_f1" in gmet:
            print(f"  [E4 {gname}] QL F1={gmet['macro_f1']:.4f} ConjAny={gmet.get('conj_hide_any_erased')} ConjAll={gmet.get('conj_hide_all_erased')} SoftRS={gmet.get('conj_hide_mean_soft_RS')}", flush=True)

    # ============================================================================================
    # E5: Distributional Constraint Screening on Latent z (C0–C5)
    # ============================================================================================
    e5_fp = res_dir / "e5_distribution.json"
    if e5_fp.exists():
        e5_cached = json.loads(e5_fp.read_text(encoding="utf-8"))
        e5_ql, e5_pz, C_star = e5_cached["quasileak"], e5_cached["privasis"], e5_cached["selected_C_star"]
        print(f"  [{args.backbone}] Loaded cached E5 (C*={C_star})", flush=True)
    else:
        print(f"[{args.backbone}] Running E5 distributional constraints (C0–C5 incl. SIGReg_EppsPulley_CF)...", flush=True)
        e5_specs = [
            ("C0_none", {}, False),
            ("C1_var", {"dist_type": "var"}, True),
            ("C2_cov", {"dist_type": "cov"}, True),
            ("C3_vicreg", {"dist_type": "vicreg"}, True),
            ("C4_sigreg_ep", {"dist_type": "sigreg_ep"}, True),
            ("C5_tmom", {"dist_type": "tmom"}, True),
        ]
        e5_ql, e5_pz = {}, {}
        for cid, bcfg, tw in e5_specs:
            if cid == "C0_none":
                e5_ql[cid] = e2_ql["A0"]; e5_pz[cid] = e2_pz["A0"]
                continue
            r_q = screen_arm_ql(cid, bcfg, tune_w=tw)
            r_p = screen_arm_pz(cid, bcfg, tune_w=tw)
            e5_ql[cid] = {"best_cfg": r_q["best_cfg"], "val": r_q["val"], "test": r_q["test"]}
            e5_pz[cid] = {"best_cfg": r_p["best_cfg"], "oof": r_p["oof"]}
            ql_trained_cache[cid] = r_q["trained"]
            print(f"  [E5 {cid}] QL F1={r_q['test']['macro_f1']:.4f} effRank={r_q['test'].get('z_eff_rank')} | PZ F1={r_p['oof']['macro_f1']:.4f} effRank={r_p['oof'].get('z_eff_rank')}", flush=True)

        c_cands = ["C1_var", "C2_cov", "C3_vicreg", "C4_sigreg_ep", "C5_tmom"]
        rk_cq = {k: i for i, k in enumerate(sorted(c_cands, key=lambda x: (e5_ql[x]["val"].get("macro_f1") or 0.0, e5_ql[x]["val"].get("app_auroc") or 0.0)))}
        rk_cp = {k: i for i, k in enumerate(sorted(c_cands, key=lambda x: (e5_pz[x]["oof"].get("val_macro_f1_mean") or 0.0, e5_pz[x]["oof"].get("val_score_mean") or 0.0)))}
        C_star = max(c_cands, key=lambda k: (rk_cq[k] + rk_cp[k], e5_ql[k]["val"].get("macro_f1") or 0.0))
        print(f"  [{args.backbone}] Validation-selected C* = {C_star}", flush=True)

        C23.write_json(e5_fp, {
            "backbone": args.backbone, "selected_C_star": C_star, "quasileak": e5_ql, "privasis": e5_pz,
        })

    # ============================================================================================
    # E6: Validation-Selected 2^3 Factorial (F0–F7, 3 Seeds {15,42,67}) & Targeted Combinations
    # ============================================================================================
    print(f"[{args.backbone}] Running E6 2^3 factorial (F0–F7 x 3 seeds) & targeted combos...", flush=True)
    cfg_A = e2_ql[A_star]["best_cfg"]
    cfg_B = e3_ql[B_star]["best_cfg"]
    cfg_C = e5_ql[C_star]["best_cfg"]
    base_lr = float(e2_ql["A0"]["best_cfg"].get("lr", 1e-3))

    def _merge_cfg(use_a: bool, use_b: bool, use_c: bool, override_b: dict | None = None, override_c: dict | None = None) -> dict[str, Any]:
        c: dict[str, Any] = {"lr": base_lr, "use_views": True}  # identical augmented views across ALL F0-F7!
        if use_a:
            c["pred_type"] = cfg_A["pred_type"]; c["pred_w"] = cfg_A["pred_w"]
        if use_b:
            src_b = override_b or cfg_B
            c["geom_type"] = src_b["geom_type"]; c["geom_w"] = src_b["geom_w"]
        if use_c:
            src_c = override_c or cfg_C
            c["dist_type"] = src_c["dist_type"]; c["dist_w"] = src_c["dist_w"]
        return c

    factorial_specs = {
        "F0": _merge_cfg(False, False, False),
        "F1": _merge_cfg(True, False, False),
        "F2": _merge_cfg(False, True, False),
        "F3": _merge_cfg(False, False, True),
        "F4": _merge_cfg(True, True, False),
        "F5": _merge_cfg(True, False, True),
        "F6": _merge_cfg(False, True, True),
        "F7": _merge_cfg(True, True, True),
        "T1_pred_hardneg": _merge_cfg(True, True, False, override_b=e3_ql["B3_hardneg"]["best_cfg"]),
        "T2_pred_behav": _merge_cfg(True, True, False, override_b=e3_ql["B8_comb_behav"]["best_cfg"]),
        "T3_pred_semgram": _merge_cfg(True, True, False, override_b=e3_ql["B6_semgram"]["best_cfg"]),
        "T4_pred_sigreg": _merge_cfg(True, False, True, override_c=e5_ql["C4_sigreg_ep"]["best_cfg"]),
    }

    seeds = [int(s) for s in proto["seeds"]]
    e6_ql, e6_pz = {}, {}
    e6_ql_preds_ens, e6_pz_preds_ens = {}, {}
    e6_ql_seed42_trained, e6_pz_seed42_folds = {}, {}

    if e6_fp.exists() and (res_dir / "e4_implicit_group.json").exists():
        e6_cached = json.loads(e6_fp.read_text(encoding="utf-8"))
        F_best = e6_cached["F_best"]
        print(f"  [{args.backbone}] Loaded cached E4 & E6 (F_best={F_best}); refitting seed=42 core models for E7/E8...", flush=True)
        for fk in sorted({"F0", "F1", "F2", "F4", F_best}):
            e6_ql_seed42_trained[fk] = train_single_pass_arm(ql_pack, ql_tr, ql_va, factorial_specs[fk], proto, device=args.device, seed=42, preproc=ql_preproc)
        for fk in sorted({"F1", "F2", F_best}):
            e6_pz_seed42_folds[fk] = run_privasis_5fold_oof(pz_pack, factorial_specs[fk], proto, device=args.device, seed=42, return_fold_models=True, preprocs=pz_fold_preprocs)
    else:
        for fname, fcfg in factorial_specs.items():
            q_seed_mets, q_va_mets, q_te_probs, q_thrs = [], [], [], []
            p_seed_mets, p_oof_probs, p_thrs = [], [], []
            for sd in seeds:
                tr_q = train_single_pass_arm(ql_pack, ql_tr, ql_va, fcfg, proto, device=args.device, seed=sd, preproc=ql_preproc)
                pva = predict_pack(tr_q, ql_pack, ql_va, device=args.device)
                pte = predict_pack(tr_q, ql_pack, ql_te, device=args.device)
                pro = predict_pack(tr_q, ql_pack, ql_te, device=args.device, use_reord=True)
                pir = predict_pack(tr_q, ql_pack, ql_te, device=args.device, use_irrel=True)
                q_va_mets.append(evaluate_predictions_full(ql_pack, ql_va, pva, tr_q["threshold"], trained=tr_q))
                q_seed_mets.append(evaluate_predictions_full(ql_pack, ql_te, pte, tr_q["threshold"], pred_reord=pro, pred_irrel=pir, trained=tr_q))
                q_te_probs.append(pte["probs"]); q_thrs.append(tr_q["threshold"])
                if sd == 42:
                    e6_ql_seed42_trained[fname] = tr_q

                need_fm = (sd == 42 and fname in ("F0", "F1", "F2", "F4", "F7"))
                r_p = run_privasis_5fold_oof(pz_pack, fcfg, proto, device=args.device, seed=sd, return_fold_models=need_fm, preprocs=pz_fold_preprocs)
                p_seed_mets.append(r_p["metrics"])
                p_oof_probs.append(r_p["oof_probs"]); p_thrs.append(r_p["thr_mean"])
                if need_fm:
                    e6_pz_seed42_folds[fname] = r_p

            def _agg_seeds(mlist):
                keys = ["dec_auroc", "macro_f1", "protect_recall", "permit_recall", "recall_at_80_permit", "wp_auroc_macro", "app_auroc", "top1_tie_aware", "paired_flip_acc", "joint_flip_selectivity", "unaff_both_correct", "conj_hide_any_erased", "conj_hide_all_erased", "para_both_correct", "para_flip_rate", "reord_flip_rate", "irrel_flip_rate", "z_eff_rank"]
                out_a = {}
                for k in keys:
                    vals = [m[k] for m in mlist if m.get(k) is not None]
                    if vals:
                        out_a[f"{k}_mean"] = round(float(np.mean(vals)), 6)
                        out_a[f"{k}_sd"] = round(float(np.std(vals)), 6)
                return out_a

            e6_ql[fname] = {"cfg": fcfg, "val_mean": _agg_seeds(q_va_mets), "test_mean_sd": _agg_seeds(q_seed_mets), "per_seed": q_seed_mets}
            e6_pz[fname] = {"cfg": fcfg, "oof_mean_sd": _agg_seeds(p_seed_mets), "per_seed": p_seed_mets}
            e6_ql_preds_ens[fname] = {"probs": np.mean(q_te_probs, axis=0).tolist(), "thr": float(np.mean(q_thrs))}
            e6_pz_preds_ens[fname] = {"probs": np.mean(p_oof_probs, axis=0).tolist(), "thr": float(np.mean(p_thrs))}
            print(f"  [E6 {fname}] QL 3-seed F1={e6_ql[fname]['test_mean_sd'].get('macro_f1_mean')}±{e6_ql[fname]['test_mean_sd'].get('macro_f1_sd')} | PZ 3-seed F1={e6_pz[fname]['oof_mean_sd'].get('macro_f1_mean')}±{e6_pz[fname]['oof_mean_sd'].get('macro_f1_sd')}", flush=True)

        # Pick F_best strictly on validation (among F1..F7)!
        f_non0 = ["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
        F_best = max(f_non0, key=lambda k: (e6_ql[k]["val_mean"].get("joint_flip_selectivity_mean") or 0.0, e6_ql[k]["val_mean"].get("macro_f1_mean") or 0.0))
        print(f"  [{args.backbone}] Validation-selected F_best = {F_best}", flush=True)
        if F_best not in e6_pz_seed42_folds:
            e6_pz_seed42_folds[F_best] = run_privasis_5fold_oof(pz_pack, factorial_specs[F_best], proto, device=args.device, seed=42, return_fold_models=True, preprocs=pz_fold_preprocs)

        # Targeted T5: G3 conjunctive group head WITH F4 (A*+B*) vs WITHOUT (A0)!
        e4_grp_f4 = run_e4_group_models(ql_pack, e6_ql_seed42_trained["F4"], ql_tr, ql_va, ql_te, proto, device=args.device, seed=42, tag_prefix="F4_")
        C23.write_json(res_dir / "e4_implicit_group.json", {
            "backbone": args.backbone, "single_cue": e4_single_cue,
            "group_from_A0": e4_grp_a0["metrics"], "group_from_F4_AB": e4_grp_f4["metrics"],
        })

        # Paired 2,000-cluster bootstrap contrasts vs F0 on QuasiLeak & Privasis!
        ql_te_clusters = [ql_pack["meta"][i]["profile_id"] for i in ql_te]
        ql_te_y = ql_pack["y_dec"][ql_te]
        pz_clusters = [m["doc_id"] for m in pz_pack["meta"]]
        pz_y = pz_pack["y_dec"]
        boot_contrasts = []
        for cmp_arm in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "T1_pred_hardneg", "T2_pred_behav"):
            p_a = np.array(e6_ql_preds_ens[cmp_arm]["probs"]); t_a = e6_ql_preds_ens[cmp_arm]["thr"]
            p_0 = np.array(e6_ql_preds_ens["F0"]["probs"]); t_0 = e6_ql_preds_ens["F0"]["thr"]
            b_ql_f1 = C23.grouped_cluster_bootstrap_diff(
                ql_te_clusters,
                lambda ix: C18.compute_p1_metrics(ql_te_y[ix], p_a[ix], t_a, False)["macro_f1"] - C18.compute_p1_metrics(ql_te_y[ix], p_0[ix], t_0, False)["macro_f1"],
                n_resamples=2000, seed=23,
            )
            b_ql_auc = C23.grouped_cluster_bootstrap_diff(
                ql_te_clusters,
                lambda ix: (C22.fast_auroc(ql_te_y[ix], p_a[ix]) or 0.5) - (C22.fast_auroc(ql_te_y[ix], p_0[ix]) or 0.5),
                n_resamples=2000, seed=23,
            )
            pa_p = np.array(e6_pz_preds_ens[cmp_arm]["probs"]); ta_p = e6_pz_preds_ens[cmp_arm]["thr"]
            p0_p = np.array(e6_pz_preds_ens["F0"]["probs"]); t0_p = e6_pz_preds_ens["F0"]["thr"]
            b_pz_f1 = C23.grouped_cluster_bootstrap_diff(
                pz_clusters,
                lambda ix: C18.compute_p1_metrics(pz_y[ix], pa_p[ix], ta_p, False)["macro_f1"] - C18.compute_p1_metrics(pz_y[ix], p0_p[ix], t0_p, False)["macro_f1"],
                n_resamples=2000, seed=23,
            )
            boot_contrasts.append({
                "backbone": args.backbone, "contrast": f"{cmp_arm}_minus_F0",
                "ql_delta_macro_f1": b_ql_f1, "ql_delta_auroc": b_ql_auc, "pz_delta_macro_f1": b_pz_f1,
            })

        C23.write_json(e6_fp, {
            "backbone": args.backbone, "A_star": A_star, "B_star": B_star, "C_star": C_star, "F_best": F_best,
            "quasileak": e6_ql, "privasis": e6_pz, "bootstrap_contrasts": boot_contrasts,
        })

    # Save checkpoints for core arms (inference-only student weights + preproc stats!)
    for ck_name, tr_obj in [("A0", ql_trained_cache["A0"]), ("F0", e6_ql_seed42_trained["F0"]), ("F1", e6_ql_seed42_trained["F1"]), ("F2", e6_ql_seed42_trained["F2"]), ("F4", e6_ql_seed42_trained["F4"]), ("F_best", e6_ql_seed42_trained[F_best])]:
        torch.save({"state_dict": tr_obj["model"].state_dict(), "threshold": tr_obj["threshold"], "arm_cfg": tr_obj["arm_cfg"]}, ckpt_dir / f"{ck_name}_ql.pt")

    # ============================================================================================
    # E7: Output-Level Sanitization on ALL 4 Benchmarks (ORACLE_UNIT & AUTO_UNIT)
    # ============================================================================================
    print(f"[{args.backbone}] Running E7 sanitization generation across ALL 4 benchmarks...", flush=True)
    # Core validation-selected arms for full 4-benchmark output sanitization (incl. G4 judging!)
    selected_ql_e7 = {
        "A0": {"trained": ql_trained_cache["A0"], "group_head": None},
        "F1_pred": {"trained": e6_ql_seed42_trained["F1"], "group_head": None},
        "F2_geom": {"trained": e6_ql_seed42_trained["F2"], "group_head": None},
        "F_best": {"trained": e6_ql_seed42_trained[F_best], "group_head": None},
        "G3_conj": {"trained": e4_grp_a0["trained_heads"]["G3_conj_risk"]["trained"], "group_head": e4_grp_a0["trained_heads"]["G3_conj_risk"]["group_head"]},
    }
    selected_pz_e7 = {
        "A0": run_privasis_5fold_oof(pz_pack, e2_pz["A0"]["best_cfg"], proto, device=args.device, seed=42, return_fold_models=True, preprocs=pz_fold_preprocs),
        "F1_pred": e6_pz_seed42_folds["F1"],
        "F2_geom": e6_pz_seed42_folds["F2"],
        "F_best": e6_pz_seed42_folds[F_best],
    }
    selected_cfgs_rb_peep = {
        "A0": e2_ql["A0"]["best_cfg"],
        "F1_pred": factorial_specs["F1"],
        "F2_geom": factorial_specs["F2"],
        "F_best": factorial_specs[F_best],
    }
    e7_met = generate_e7_sanitization_outputs(
        args.backbone, selected_ql_e7, selected_pz_e7, selected_cfgs_rb_peep,
        ql_sp, pz_sp, rb_sp, peep_sp,
        ql_pack, pz_pack, rb_pack, peep_pack,
        proto, args.device, san_dir,
    )
    C23.write_json(res_dir / "e7_sanitization_metrics.json", e7_met)
    print(f"  [{args.backbone}] E7 QuasiLeak & Privasis native scoring complete; RedacBench & PEEP outputs ready for G4 judging!", flush=True)

    # ============================================================================================
    # E8: Representation & Counterfactual Diagnostics (CF60, Fresh120, Family Probe, Lexical, Scope Perm)
    # ============================================================================================
    print(f"[{args.backbone}] Running E8 diagnostics (CF60, Fresh120, family probe, scope permutation)...", flush=True)
    e8_models = {
        "QL_A0": ql_trained_cache["A0"],
        f"QL_{A_star}": ql_trained_cache[A_star],
        f"QL_{B_star}": ql_trained_cache[B_star],
        f"QL_{F_best}": e6_ql_seed42_trained[F_best],
        "PZ_A0_f0": selected_pz_e7["A0"]["fold_models"][0],
        f"PZ_{F_best}_f0": selected_pz_e7["F_best"]["fold_models"][0],
    }
    cf_fresh_res = evaluate_cf_and_fresh(e8_models, diag_pt, device=args.device)

    # Family probe (descriptive) & scope-permutation control on QuasiLeak test
    from sklearn.linear_model import LogisticRegression
    fam_probe_res = {}
    for pname, tr_m in [("A0", ql_trained_cache["A0"]), (A_star, ql_trained_cache[A_star]), (F_best, e6_ql_seed42_trained[F_best])]:
        p_tr_z = predict_pack(tr_m, ql_pack, ql_tr, device=args.device)["z"]
        p_te_z = predict_pack(tr_m, ql_pack, ql_te, device=args.device)["z"]
        # Pool z per unit across valid rules -> predict 8-class family (descriptive only!)
        Xtr_f = p_tr_z.mean(axis=1); ytr_f = np.array([ql_pack["meta"][i]["family"] for i in ql_tr])
        Xte_f = p_te_z.mean(axis=1); yte_f = np.array([ql_pack["meta"][i]["family"] for i in ql_te])
        clf = LogisticRegression(max_iter=300, C=1.0).fit(Xtr_f, ytr_f)
        fam_probe_res[pname] = {"ql_8fam_test_acc": round(float(clf.score(Xte_f, yte_f)), 6)}

    # Scope-permutation control (permute scope vectors V across rules on QuasiLeak test -> AUROC should collapse to ~0.5!)
    scope_perm_res = {}
    rng_sp = np.random.default_rng(23)
    ql_perm_pack = copy.copy(ql_pack)
    V_shuf = ql_pack["V"].copy()
    for i in ql_te:
        V_shuf[i] = V_shuf[i, rng_sp.permutation(V_shuf.shape[1])]
    ql_perm_pack["V"] = V_shuf
    for pname, tr_m in [("A0", ql_trained_cache["A0"]), (F_best, e6_ql_seed42_trained[F_best])]:
        pr_sp = predict_pack(tr_m, ql_perm_pack, ql_te, device=args.device)
        m_sp = evaluate_predictions_full(ql_pack, ql_te, pr_sp, tr_m["threshold"])
        scope_perm_res[pname] = {"perm_dec_auroc": m_sp["dec_auroc"], "perm_app_auroc": m_sp.get("app_auroc")}

    C23.write_json(res_dir / "e8_diagnostics.json", {
        "backbone": args.backbone, **cf_fresh_res,
        "family_probe_descriptive": fam_probe_res,
        "scope_permutation_control": scope_perm_res,
    })

    # ============================================================================================
    # E9: Secondary Exploratory Unseen-Family Transfer (A0 + 2 Preselected Core Arms)
    # ============================================================================================
    print(f"[{args.backbone}] Running E9 secondary exploratory unseen-family transfer...", flush=True)
    e9_cfgs = {"A0": e2_ql["A0"]["best_cfg"], f"F1_{A_star}": factorial_specs["F1"], f"F_best_{F_best}": factorial_specs[F_best]}
    e9_rows = run_e9_unseen_family(ql_pack, pz_pack, e9_cfgs, proto, device=args.device)
    C23.write_json(res_dir / "e9_unseen_family.json", {"backbone": args.backbone, "role": "SECONDARY_EXPLORATORY", "rows": e9_rows})

    C23.write_json(res_dir / "run_summary.json", {
        "backbone": args.backbone, "status": "COMPLETED",
        "primary_layout": primary_layout, "A_star": A_star, "B_star": B_star, "C_star": C_star, "F_best": F_best,
        "elapsed_s": round(time.time() - t_all, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
    })
    print(f"W23_TRAIN_EVAL_DONE_{args.backbone} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
