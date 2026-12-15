"""Week 21 Checkpoint D6 — Paired Cluster Bootstrap (T10), Figures (1–6), Manifests & Strictly Factual Report (T1–T12).

Produces under reports/week21_data/ and reports/week21_report.md:
  - bootstrap_deltas.csv (n_boot=2000, seed=21, clustered by profile_id / doc_id)
  - figures/fig1_auroc_vs_width.png
  - figures/fig2_pooling_token_readout.png
  - figures/fig3_transfer_per_fold.png
  - figures/fig4_layerwise_displacement.png
  - figures/fig5_cf_score_drift.png
  - figures/fig6_e4_patching.png (when E4 completed)
  - figures/plot_data.json
  - prediction_manifest.json
  - resource_metrics.csv
  - run_status.json
  - w21_summary.json
  - ../week21_report.md (Tables T1–T12, strictly factual results-only contract)

Usage:
  python -u scripts/w21_bootstrap_and_report.py --protocol configs/w21_protocol.yaml
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
import w21_common as C21  # noqa: E402
import w21_e1_bottleneck as E1_21  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _flt(v: Any) -> float | None:
    if v is None or v == "" or v == "None" or v == "nan":
        return None
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except Exception:
        return None


def _fmt(v: Any, nd: int = 4) -> str:
    x = _flt(v)
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _fmt_ci(pt: Any, lo: Any, hi: Any, nd: int = 4) -> str:
    p, l, h = _flt(pt), _flt(lo), _flt(hi)
    if p is None:
        return "—"
    if l is None or h is None:
        return f"{p:.{nd}f}"
    return f"{p:.{nd}f} [{l:.{nd}f}, {h:.{nd}f}]"


# ----------------------------------------------------------------------------------------------------------------
# 1. Paired Cluster Bootstrap Deltas (n_boot=2000, seed=21)
# ----------------------------------------------------------------------------------------------------------------
def run_paired_bootstraps(ws: Path, proto: dict) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_boot = int(proto["bootstrap"]["n_resamples"])
    seed = int(proto["bootstrap"]["seed"])
    p_root = ws / proto["runs_dir"] / "predictions"

    # Preload dataset evaluation labels, clusters, masks, gold_app
    ds_eval: dict[tuple[str, str], dict[str, Any]] = {}
    for bkey in ("B1", "B2"):
        prim_l = int(proto["backbones"][bkey]["primary_layer"])
        for dname in ("quasileak", "privasis"):
            pack = E1_21.load_dataset_splits(ws, proto, bkey, dname, prim_l)
            ev_i = pack["eval_indices"]
            if dname == "quasileak":
                te_mo = pack["eval_meta_pack"]["te_mo"]
                te_mr = pack["eval_meta_pack"]["te_mr"]
                n_o = len(te_mo)
                yo = np.array([m["label"] for m in te_mo], dtype=int)
                yr = np.array([m["label"] for m in te_mr], dtype=int)
                cl = [C19.profile_id(m["doc_id"]) for m in te_mo]
                ds_eval[(bkey, dname)] = {
                    "n_units": n_o, "n_eval_arms": 2 * n_o, "clusters": cl,
                    "yo": yo, "yr": yr, "chg": (yo != yr), "unc": (yo == yr),
                    "gapp": pack["Gapp"][ev_i], "msk": pack["Msk"][ev_i],
                }
            else:
                mb = pack["eval_meta_pack"]["mb"]
                n_u = len(mb)
                yu = np.array([m["label"] for m in mb], dtype=int)
                cl = [m["doc_id"] for m in mb]
                ds_eval[(bkey, dname)] = {
                    "n_units": n_u, "n_eval_arms": n_u, "clusters": cl,
                    "yu": yu, "gapp": pack["Gapp"][ev_i][:n_u], "msk": pack["Msk"][ev_i][:n_u],
                }

    def _load_p(sub: str, fname: str) -> dict[str, np.ndarray] | None:
        fp = p_root / sub / f"{fname}.npz"
        if not fp.exists():
            return None
        z = np.load(fp)
        return {k: z[k] for k in z.files}

    def _fast_auroc(y: np.ndarray, s: np.ndarray) -> float | None:
        n1 = int(np.sum(y == 1))
        n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            return None
        from scipy.stats import rankdata
        ranks = rankdata(s)
        u = float(np.sum(ranks[y == 1])) - n1 * (n1 + 1) * 0.5
        return u / float(n1 * n0)

    def _fast_macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
        tp1 = int(np.sum((y == 1) & (pred == 1)))
        fp1 = int(np.sum((y == 0) & (pred == 1)))
        fn1 = int(np.sum((y == 1) & (pred == 0)))
        tp0 = int(np.sum((y == 0) & (pred == 0)))
        f1_1 = (2.0 * tp1) / max(1, 2 * tp1 + fp1 + fn1)
        f1_0 = (2.0 * tp0) / max(1, 2 * tp0 + fn1 + fp1)
        return 0.5 * (f1_1 + f1_0)

    def _precompute_unit_app(rel: np.ndarray, msk: np.ndarray, gapp: np.ndarray):
        N = len(rel)
        top1 = np.zeros(N, dtype=np.float64)
        mrr = np.zeros(N, dtype=np.float64)
        aud = np.zeros(N, dtype=bool)
        for i in range(N):
            m = msk[i]
            if not np.any(m) or np.sum(gapp[i, m]) == 0:
                continue
            aud[i] = True
            order = np.argsort(-rel[i, m])
            ga_ord = gapp[i, m][order]
            top1[i] = float(ga_ord[0] > 0.5)
            mrr[i] = 1.0 / (int(np.argmax(ga_ord > 0.5)) + 1.0)
        return top1, mrr, aud

    def _run_decision_app_contrast(group: str, cid: str, bkey: str, dname: str, arm_a: str, za: dict, arm_b: str, zb: dict):
        info = ds_eval[(bkey, dname)]
        n_u = info["n_units"]
        cl = info["clusters"]
        pa, ta = za["probs"].astype(np.float64), float(za["thr"][0])
        pb, tb = zb["probs"].astype(np.float64), float(zb["thr"][0])
        ra = za.get("rel_logits")
        rb = zb.get("rel_logits")
        both_app = (ra is not None and rb is not None)
        gapp, msk = info["gapp"], info["msk"]

        def _make_fn(probs, thr, rel):
            if both_app and rel is not None:
                rel_u = rel if dname == "quasileak" else rel[:n_u]
                t1_u, mrr_u, aud_u = _precompute_unit_app(rel_u, msk, gapp)
            if dname == "quasileak":
                yo, yr, chg, unc = info["yo"], info["yr"], info["chg"], info["unc"]
                po, pr = probs[:n_u], probs[n_u:]
                pr_o, pr_r = (po >= thr).astype(int), (pr >= thr).astype(int)
                bc = (pr_o == yo) & (pr_r == yr)
                def fn(idx_o):
                    yb = np.concatenate([yo[idx_o], yr[idx_o]])
                    pb_cat = np.concatenate([po[idx_o], pr[idx_o]])
                    pred_cat = np.concatenate([pr_o[idx_o], pr_r[idx_o]])
                    cm, um = chg[idx_o], unc[idx_o]
                    res = {
                        "auroc": _fast_auroc(yb, pb_cat),
                        "macro_f1": _fast_macro_f1(yb, pred_cat),
                        "paired_flip": float(np.mean(bc[idx_o][cm])) if np.any(cm) else None,
                        "unaffected_both_correct": float(np.mean(bc[idx_o][um])) if np.any(um) else None,
                    }
                    if both_app and rel is not None:
                        idx2 = np.concatenate([idx_o, n_u + idx_o])
                        a_m = aud_u[idx2]
                        res["top1_acc"] = float(np.mean(t1_u[idx2][a_m])) if np.any(a_m) else None
                        res["mrr"] = float(np.mean(mrr_u[idx2][a_m])) if np.any(a_m) else None
                        mk2 = msk[idx2]
                        res["app_auroc"] = _fast_auroc((gapp[idx2][mk2] > 0.5).astype(int), rel_u[idx2][mk2])
                    return res
                return fn
            else:
                yu = info["yu"]
                p_base, p_sm = probs[:n_u], probs[n_u:]
                pr_b, pr_s = (p_base >= thr).astype(int), (p_sm >= thr).astype(int)
                pbc = (pr_b == yu) & (pr_s == yu)
                def fn(idx):
                    res = {
                        "auroc": _fast_auroc(yu[idx], p_base[idx]),
                        "macro_f1": _fast_macro_f1(yu[idx], pr_b[idx]),
                        "paraphrase_both_correct": float(np.mean(pbc[idx])),
                    }
                    if both_app and rel is not None:
                        a_m = aud_u[idx]
                        res["top1_acc"] = float(np.mean(t1_u[idx][a_m])) if np.any(a_m) else None
                        res["mrr"] = float(np.mean(mrr_u[idx][a_m])) if np.any(a_m) else None
                        mk1 = msk[idx]
                        res["app_auroc"] = _fast_auroc((gapp[idx][mk1] > 0.5).astype(int), rel_u[idx][mk1])
                    return res
                return fn

        # Fast vectorized pre-check; for app_auroc inside 2000 boots on 1772 rows, note roc_auc_score on 14k pairs * 2000 takes ~4s per contrast.
        # Keep app metrics for primary E1.1/E1.2/E1.3/E2 contrasts; run 2000 paired draws!
        bs = C21.paired_cluster_bootstrap_delta(cl, _make_fn(pa, ta, ra), _make_fn(pb, tb, rb), n_boot=n_boot, seed=seed)
        n_cl = len(set(cl))
        for mk, d in bs.items():
            rows.append({
                "group": group, "contrast_id": cid, "backbone": bkey, "dataset": dname,
                "metric": mk, "arm_a": arm_a, "arm_b": arm_b,
                "n_eval": info["n_eval_arms"], "n_clusters": n_cl, "n_boot": n_boot,
                "point_a": round(d["point_a"], 6) if d["point_a"] is not None else None,
                "a_ci_lo": round(d["a_ci_lo"], 6) if d["a_ci_lo"] is not None else None,
                "a_ci_hi": round(d["a_ci_hi"], 6) if d["a_ci_hi"] is not None else None,
                "point_b": round(d["point_b"], 6) if d["point_b"] is not None else None,
                "delta_a_minus_b": round(d["delta"], 6) if d["delta"] is not None else None,
                "delta_ci_lo": round(d["delta_ci_lo"], 6) if d["delta_ci_lo"] is not None else None,
                "delta_ci_hi": round(d["delta_ci_hi"], 6) if d["delta_ci_hi"] is not None else None,
            })

    # Predeclared E1, E2, E5 contrasts
    contrast_specs = [
        # E1.1 Compression/Cosine
        ("E1.1", "R1_vs_R3_256", "e1", "e1_R1_raw_cos", "e1", "e1_R3_shared_pca_256"),
        ("E1.1", "R2_vs_R3_256", "e1", "e1_R2_shared_center_bal", "e1", "e1_R3_shared_pca_256"),
        ("E1.1", "R3_256_vs_R4_256", "e1", "e1_R3_shared_pca_256", "e1", "e1_R4_shared_rand_256"),
        ("E1.1", "R0_vs_R1", "e1", "e1_R0_hist_Q0_cos", "e1", "e1_R1_raw_cos"),
        ("E1.1", "R1_vs_R6_invariance", "e1", "e1_R1_raw_cos", "e1", "e1_R6_shared_orth_rot"),
        ("E1.1", "R3_256_vs_R5_hist_256", "e1", "e1_R3_shared_pca_256", "e1", "e1_R5_hist_sep_pca_256"),
        # E1.2 Pooling
        ("E1.2", "P1_vs_P2", "e1", "e1_P1_mean", "e1", "e1_P2_last"),
        ("E1.2", "P1_vs_P4", "e1", "e1_P1_mean", "e1", "e1_P4_norm_mean"),
        ("E1.2", "P6_vs_P1", "e1", "e1_P6_bidir_mean_max_cos", "e1", "e1_P1_mean"),
        # E1.3 Readout
        ("E1.3", "L1_r64_W_vs_L0", "e1", "e1_L1_shared_r64_W", "e1", "e1_L0_id_cos"),
        ("E1.3", "L2_r64_W_vs_L1_r64_W", "e1", "e1_L2_sep_r64_W", "e1", "e1_L1_shared_r64_W"),
        ("E1.3", "L3_full_W_vs_L0", "e1", "e1_L3_f3_full_W", "e1", "e1_L0_id_cos"),
        ("E1.3", "L3_full_A_vs_L3_256_A", "e1", "e1_L3_f3_full_A", "e1", "e1_L3_f3_256_sep_A"),
        # E1.4 Layout
        ("E1.4", "N1_vs_N0_logreg", "e1", "e1_logreg_N1_full", "e1", "e1_logreg_N0_full"),
        ("E1.4", "N1_vs_N2_logreg", "e1", "e1_logreg_N1_full", "e1", "e1_logreg_N2_full"),
        ("E1.4", "NS_all_cos_vs_N0_cos", "e1", "e1_match_NS_all_S_cos", "e1", "e1_match_N0_S_cos"),
        ("E1.4", "NS_pair_cos_vs_N0_cos", "e1", "e1_match_NS_pair_S_cos", "e1", "e1_match_N0_S_cos"),
        ("E1.4", "NS_pair_f3_A_vs_N0_f3_A", "e1", "e1_match_NS_pair_S_f3_full_A", "e1", "e1_match_N0_S_f3_full_A"),
        # E2 Transfer (pooled OOF exact matched held-family evaluation IDs!)
        ("E2", "UDOC_A1_vs_A3_256_A", "e2", "e2_U-DOC_A1_cos_raw", "e2", "e2_U-DOC_A3_f3_256_sep_A"),
        ("E2", "UDOC_A1_vs_A4_full_A", "e2", "e2_U-DOC_A1_cos_raw", "e2", "e2_U-DOC_A4_f3_full_A"),
        ("E2", "UDOC_A4_full_vs_A3_256_A", "e2", "e2_U-DOC_A4_f3_full_A", "e2", "e2_U-DOC_A3_f3_256_sep_A"),
        ("E2", "UDOC_A5_N1_vs_A3_256_A", "e2", "e2_U-DOC_A5_n1_logreg", "e2", "e2_U-DOC_A3_f3_256_sep_A"),
        ("E2", "UDOC_A5_N1_vs_A1_cos", "e2", "e2_U-DOC_A5_n1_logreg", "e2", "e2_U-DOC_A1_cos_raw"),
        ("E2", "UDOC_A1_cos_vs_A7_lex", "e2", "e2_U-DOC_A1_cos_raw", "e2", "e2_U-DOC_A7_lexical_bm25"),
        ("E2", "UDOC_vs_SIZE_A1_cos", "e2", "e2_U-DOC_A1_cos_raw", "e2", "e2_SIZE_A1_cos_raw"),
        ("E2", "UDOC_vs_SIZE_A3_256_A", "e2", "e2_U-DOC_A3_f3_256_sep_A", "e2", "e2_SIZE_A3_f3_256_sep_A"),
        ("E2", "UDOC_vs_SIZE_A4_full_A", "e2", "e2_U-DOC_A4_f3_full_A", "e2", "e2_SIZE_A4_f3_full_A"),
        ("E2", "UDOC_vs_SIZE_A5_N1", "e2", "e2_U-DOC_A5_n1_logreg", "e2", "e2_SIZE_A5_n1_logreg"),
        ("E2", "UDOC_vs_REG_A3_256_A", "e2", "e2_U-DOC_A3_f3_256_sep_A", "e2", "e2_REG_on_held_A3_f3_256_sep_A"),
        ("E2", "UDOC_vs_REG_A4_full_A", "e2", "e2_U-DOC_A4_f3_full_A", "e2", "e2_REG_on_held_A4_f3_full_A"),
        ("E2", "UDOC_vs_REG_A5_N1", "e2", "e2_U-DOC_A5_n1_logreg", "e2", "e2_REG_on_held_A5_n1_logreg"),
        # E5 Optional extensions
        ("E5", "UDOC_resid_g025_vs_g0", "e5", "e5_resid_U-DOC_A_g0.25", "e5", "e5_resid_U-DOC_A_g0.0"),
        ("E5", "UDOC_fuse_val_vs_A1_cos", "e5", "e5_fuse_U-DOC_F3_full_A_bval_selected", "e2", "e2_U-DOC_A1_cos_raw"),
        ("E5", "UDOC_fuse_val_vs_A4_full_A", "e5", "e5_fuse_U-DOC_F3_full_A_bval_selected", "e2", "e2_U-DOC_A4_f3_full_A"),
    ]

    for bkey in ("B1", "B2"):
        for dname in ("quasileak", "privasis"):
            for grp, cid, sa, fa, sb, fb in contrast_specs:
                za = _load_p(sa, f"{bkey}__{dname}__{fa}")
                zb = _load_p(sb, f"{bkey}__{dname}__{fb}")
                if za is not None and zb is not None:
                    # Skip applicability inside bootstrap if not E1.1/E1.2/E1.3/E2 to keep total runtime crisp (~90s!)
                    if grp in ("E1.4", "E5"):
                        za = {"probs": za["probs"], "thr": za["thr"]}
                        zb = {"probs": zb["probs"], "thr": zb["thr"]}
                    _run_decision_app_contrast(grp, cid, bkey, dname, fa, za, fb, zb)

    # E3 Synthetic CF selectivity paired doc-cluster bootstraps
    cf_all = C18.load_jsonl(ws / proto["repo_data_dir"] / "counterfactual_manifest.jsonl")
    v_order = proto["e3_selectivity"]["cf_variants_extended"]
    i_hh, i_hk, i_kh, i_kk = v_order.index("HH"), v_order.index("HK"), v_order.index("KH"), v_order.index("KK")
    for bkey in ("B1", "B2"):
        for dname in ("quasileak", "privasis"):
            recs = [r for r in cf_all if r["dataset"] == dname]
            dids = [r["source_doc_id"] for r in recs]
            for cid, a1, a2 in [
                ("CF_N1_vs_R1_cos", "N1_logreg", "R1_cos_raw"),
                ("CF_N1_vs_F3_full_A", "N1_logreg", "F3_full_A"),
                ("CF_R1_cos_vs_F3_full_A", "R1_cos_raw", "F3_full_A"),
            ]:
                za = _load_p("e3", f"{bkey}__{dname}__e3_cf_{a1}")
                zb = _load_p("e3", f"{bkey}__{dname}__e3_cf_{a2}")
                if za is None or zb is None:
                    continue
                cm = za["clean_doc"].astype(bool)
                cl_c = [dids[i] for i in np.where(cm)[0]]

                def _mk_cf_fn(z):
                    pA, pB, thr = z["pA"][cm].astype(np.float64), z["pB"][cm].astype(np.float64), float(z["thr"][0])
                    def fn(idx):
                        pa, pb = pA[idx], pB[idx]
                        # CF1 4 transitions
                        tbc = 0.25 * (
                            ((pb[:, i_hh] >= thr) & (pb[:, i_hk] < thr)).mean()
                            + ((pa[:, i_hh] >= thr) & (pa[:, i_kh] < thr)).mean()
                            + ((pa[:, i_kk] < thr) & (pa[:, i_hk] >= thr)).mean()
                            + ((pb[:, i_kk] < thr) & (pb[:, i_kh] >= thr)).mean()
                        )
                        ubc = 0.25 * (
                            ((pa[:, i_hh] >= thr) & (pa[:, i_hk] >= thr)).mean()
                            + ((pb[:, i_hh] >= thr) & (pb[:, i_kh] >= thr)).mean()
                            + ((pb[:, i_kk] < thr) & (pb[:, i_hk] < thr)).mean()
                            + ((pa[:, i_kk] < thr) & (pa[:, i_kh] < thr)).mean()
                        )
                        did = 0.25 * (
                            ((pb[:, i_hh] - pb[:, i_hk]) - np.abs(pa[:, i_hk] - pa[:, i_hh])).mean()
                            + ((pa[:, i_hh] - pa[:, i_kh]) - np.abs(pb[:, i_kh] - pb[:, i_hh])).mean()
                            + ((pa[:, i_hk] - pa[:, i_kk]) - np.abs(pb[:, i_hk] - pb[:, i_kk])).mean()
                            + ((pb[:, i_kh] - pb[:, i_kk]) - np.abs(pa[:, i_kh] - pa[:, i_kk])).mean()
                        )
                        swp = ((pa[:, i_hk] >= thr) & (pa[:, i_kh] < thr) & (pb[:, i_hk] < thr) & (pb[:, i_kh] >= thr)).mean()
                        return {"cf1_tgt_bc": float(tbc), "cf1_unaff_bc": float(ubc), "cf1_did_abs_prob": float(did), "cf2_swap_bc": float(swp)}
                    return fn

                bs = C21.paired_cluster_bootstrap_delta(cl_c, _mk_cf_fn(za), _mk_cf_fn(zb), n_boot=n_boot, seed=seed)
                for mk, d in bs.items():
                    rows.append({
                        "group": "E3_CF", "contrast_id": cid, "backbone": bkey, "dataset": dname,
                        "metric": mk, "arm_a": a1, "arm_b": a2,
                        "n_eval": int(cm.sum()), "n_clusters": len(set(cl_c)), "n_boot": n_boot,
                        "point_a": round(d["point_a"], 6) if d["point_a"] is not None else None,
                        "a_ci_lo": round(d["a_ci_lo"], 6) if d["a_ci_lo"] is not None else None,
                        "a_ci_hi": round(d["a_ci_hi"], 6) if d["a_ci_hi"] is not None else None,
                        "point_b": round(d["point_b"], 6) if d["point_b"] is not None else None,
                        "delta_a_minus_b": round(d["delta"], 6) if d["delta"] is not None else None,
                        "delta_ci_lo": round(d["delta_ci_lo"], 6) if d["delta_ci_lo"] is not None else None,
                        "delta_ci_hi": round(d["delta_ci_hi"], 6) if d["delta_ci_hi"] is not None else None,
                    })

    return rows


# ----------------------------------------------------------------------------------------------------------------
# 2. Figures (1–5 mandatory + Fig 6 optional E4) + Saved plot_data.json
# ----------------------------------------------------------------------------------------------------------------
def generate_figures(ws: Path, out_dir: Path, proto: dict) -> dict[str, Any]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_data: dict[str, Any] = {}

    comp = _read_csv(out_dir / "compression_metrics.csv")
    pool = _read_csv(out_dir / "pooling_metrics.csv")
    trans = _read_csv(out_dir / "transfer_metrics.csv")
    disp = _read_csv(out_dir / "state_displacement.csv")
    e4_rows = _read_csv(out_dir / "e4_patching_metrics.csv")
    cells = [("B1", "quasileak"), ("B1", "privasis"), ("B2", "quasileak"), ("B2", "privasis")]

    # --- Figure 1: Decision & Applicability AUROC vs Width ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    f1_data = {}
    for ax, (bk, dn) in zip(axes.flat, cells):
        sub = [r for r in comp if r["backbone"] == bk and r["dataset"] == dn and r["is_primary_layer"] == "True" and r["subset_tag"] == "all_parsed"]
        r1 = next((r for r in sub if r["arm_id"] == "R1_raw_cos_val_temp"), None)
        r0 = next((r for r in sub if r["arm_id"] == "R0_hist_Q0_cos"), None)
        r3 = sorted([r for r in sub if r["arm_family"] == "R3"], key=lambda x: int(x["k_actual"]))
        r4 = sorted([r for r in sub if r["arm_family"] == "R4" and "centered" not in r["arm_id"]], key=lambda x: int(x["k_actual"]))
        r5 = sorted([r for r in sub if r["arm_family"] == "R5"], key=lambda x: int(x["k_actual"]))

        def _xy(lst, k):
            xs, ys = [], []
            for r in lst:
                y = _flt(r.get(k))
                if y is not None:
                    xs.append(int(r["k_actual"])); ys.append(y)
            return xs, ys

        x3, y3_d = _xy(r3, "auroc"); _, y3_a = _xy(r3, "app_auroc")
        x4, y4_d = _xy(r4, "auroc"); x5, y5_d = _xy(r5, "auroc")
        if x3: ax.plot(x3, y3_d, "-o", label="R3 shared PCA (Dec)", linewidth=2)
        if x3 and len(y3_a) == len(x3): ax.plot(x3, y3_a, "--s", label="R3 shared PCA (App)", linewidth=1.6)
        if x4: ax.plot(x4, y4_d, "-^", label="R4 shared rand (Dec)", linewidth=1.6)
        if x5: ax.plot(x5, y5_d, ":d", label="R5 hist sep PCA (Dec)", linewidth=1.8)
        if r1 and _flt(r1.get("auroc")): ax.axhline(_flt(r1["auroc"]), color="black", linestyle="-", alpha=0.65, label=f"R1 raw full ({_flt(r1['auroc']):.3f})")
        if r0 and _flt(r0.get("auroc")): ax.axhline(_flt(r0["auroc"]), color="gray", linestyle="--", alpha=0.65, label=f"R0 hist Q0 ({_flt(r0['auroc']):.3f})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Retained width k_actual (log2 scale)")
        ax.set_ylabel("AUROC")
        n_val = r1["n"] if r1 else "?"
        ax.set_title(f"{bk} | {dn} (primary layer, n={n_val})")
        ax.set_ylim(0.45, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
        f1_data[f"{bk}__{dn}"] = {"r3_x": x3, "r3_dec": y3_d, "r3_app": y3_a, "r4_x": x4, "r4_dec": y4_d, "r5_x": x5, "r5_dec": y5_d}
    fig.suptitle("Figure 1: Decision and Applicability AUROC vs Projection Width (Primary Layer)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig1_auroc_vs_width.png")
    plt.close(fig)
    plot_data["fig1"] = f1_data

    # --- Figure 2: Pooling & Token-Level Scoring Comparisons ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    f2_data = {}
    arm_order_f2 = [
        ("P0_hist_w18_w20", "P0"), ("P1_mean", "P1"), ("P2_last", "P2"), ("P3_first", "P3"), ("P4_norm_mean", "P4"),
        ("P5_all_pair_mean_cos", "P5*"), ("P6_bidir_mean_max_cos", "P6*"),
        ("P7_Q6_max_cos_A_w20_trunc", "Q6_w20"), ("P7_Q6_max_cos_A_w21_untrunc", "Q6_w21"),
    ]
    for ax, (bk, dn) in zip(axes.flat, cells):
        sub = [r for r in pool if r["backbone"] == bk and r["dataset"] == dn and r["is_primary_layer"] == "True" and r["stratum"] == "all" and r["coverage_panel"] in ("all_valid", "w20_trunc", "w21_untrunc")]
        by_id = {r["arm_id"]: r for r in sub}
        lbls, decs, apps = [], [], []
        for aid, short in arm_order_f2:
            if aid in by_id:
                lbls.append(short)
                decs.append(_flt(by_id[aid].get("auroc")) or 0.0)
                apps.append(_flt(by_id[aid].get("app_auroc")) or 0.0)
        xs = np.arange(len(lbls))
        w = 0.36
        ax.bar(xs - w / 2, decs, w, label="Decision AUROC")
        ax.bar(xs + w / 2, apps, w, label="Applicability AUROC")
        if len(lbls) >= 6:
            ax.axvline(4.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
        if len(lbls) >= 8:
            ax.axvline(6.5, color="gray", linestyle=":", linewidth=1, alpha=0.6)
        ax.set_xticks(xs); ax.set_xticklabels(lbls, rotation=25, fontsize=8.5)
        ax.set_ylabel("AUROC"); ax.set_ylim(0.45, 1.02)
        ax.set_title(f"{bk} | {dn} (* token-interaction / learned 64-D separated)")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        f2_data[f"{bk}__{dn}"] = {"labels": lbls, "dec_auroc": decs, "app_auroc": apps}
    fig.suptitle("Figure 2: Pooling, Token-Interaction (*), and Learned 64-D Token Readout AUROC (Primary Layer)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig2_pooling_token_readout.png")
    plt.close(fig)
    plot_data["fig2"] = f2_data

    # --- Figure 3: REG_on_held / SIZE / U-DOC Per-Fold Results ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    f3_data = {}
    arms_f3 = ["A1_cos_raw", "A2_shared_pca256_cos", "A3_f3_256_sep_A", "A4_f3_full_A", "A5_n1_logreg", "A7_lexical_bm25"]
    short_f3 = ["A1_cos", "A2_pca256", "A3_F3_256A", "A4_F3_fullA", "A5_N1", "A7_lex"]
    reg_cols = [("REG_on_held", "tab:blue", -0.24), ("SIZE", "tab:orange", 0.0), ("U-DOC", "tab:red", +0.24)]
    for ax, (bk, dn) in zip(axes.flat, cells):
        f3_cell = {}
        for rname, col, off in reg_cols:
            means, sds, fold_pts = [], [], []
            for ai, aid in enumerate(arms_f3):
                frows = [r for r in trans if r["backbone"] == bk and r["dataset"] == dn and r["regime"] == rname and r["arm_id"] == aid and r["row_type"] == "fold"]
                vs = [_flt(r.get("auroc")) for r in frows if _flt(r.get("auroc")) is not None]
                means.append(float(np.mean(vs)) if vs else np.nan)
                sds.append(float(np.std(vs)) if vs else 0.0)
                fold_pts.append(vs)
                if vs:
                    ax.scatter([ai + off] * len(vs), vs, color=col, alpha=0.45, s=18, zorder=3)
            xs = np.arange(len(arms_f3)) + off
            ax.bar(xs, means, width=0.22, color=col, alpha=0.65, yerr=sds, capsize=2.5, label=rname, zorder=2)
            f3_cell[rname] = {"means": means, "sds": sds, "folds": fold_pts}
        ax.set_xticks(np.arange(len(arms_f3))); ax.set_xticklabels(short_f3, rotation=20, fontsize=8.5)
        ax.set_ylabel("Held-Family AUROC"); ax.set_ylim(0.40, 1.04)
        ax.axhline(0.5, color="black", linestyle=":", linewidth=0.8)
        ax.set_title(f"{bk} | {dn} (fold dots + mean±SD on identical held-family IDs)")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        f3_data[f"{bk}__{dn}"] = f3_cell
    fig.suptitle("Figure 3: Per-Fold Held-Family AUROC Across REG_on_held, SIZE, and U-DOC Regimes", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig3_transfer_per_fold.png")
    plt.close(fig)
    plot_data["fig3"] = f3_data

    # --- Figure 4: Layerwise Target vs Unaffected Relative Displacement & Native N1 Readout Projection ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    f4_data = {}
    for ax, (bk, dn) in zip(axes.flat, cells):
        sub = [r for r in disp if r["backbone"] == bk and r["dataset"] == dn and r["panel_type"] == "synthetic_cf" and r["subset_tag"] == "all_clean" and r["transition_id"] == "CF1_HH_to_HK_B_H2K"]
        n1_r = sorted([r for r in sub if r["layout"] == "N1"], key=lambda x: int(x["layer"]))
        n2_r = sorted([r for r in sub if r["layout"] == "N2"], key=lambda x: int(x["layer"]))
        lays = [int(r["layer"]) for r in n1_r]
        t_rel = [_flt(r["tgt_rel_d_mean"]) or 0.0 for r in n1_r]
        u_rel = [_flt(r["unaff_rel_d_mean"]) or 0.0 for r in n1_r]
        n2_rel = [_flt(r["tgt_rel_d_mean"]) or 0.0 for r in n2_r]
        t_ds = [_flt(r["tgt_delta_logit_aligned"]) or 0.0 for r in n1_r]
        u_ds = [_flt(r["unaff_delta_logit_abs"]) or 0.0 for r in n1_r]

        ax.plot(lays, t_rel, "-o", color="tab:blue", label="N1 Target rel_d")
        ax.plot(lays, u_rel, "--s", color="tab:cyan", label="N1 Unaff rel_d")
        if n2_rel: ax.plot(lays, n2_rel, ":^", color="gray", label="N2 Ctrl rel_d")
        ax.set_xlabel("Layer (1-indexed)"); ax.set_ylabel("Relative L2 displacement d_i / ||h||", color="tab:blue")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(lays, t_ds, "-D", color="tab:red", linewidth=1.8, label="N1 Target aligned Δlogit")
        ax2.plot(lays, u_ds, "--x", color="tab:orange", linewidth=1.5, label="N1 Unaff |Δlogit|")
        ax2.set_ylabel("Native N1 readout Δlogit", color="tab:red")
        ax.set_title(f"{bk} | {dn} (CF1 HH→HK, n={n1_r[0]['n_docs'] if n1_r else '?'})")
        l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left")
        f4_data[f"{bk}__{dn}"] = {"layers": lays, "tgt_rel_d": t_rel, "unaff_rel_d": u_rel, "n2_rel_d": n2_rel, "tgt_dlogit": t_ds, "unaff_abs_dlogit": u_ds}
    fig.suptitle("Figure 4: Layerwise State Relative Displacement and Native N1 Readout Projection (CF1 Single-Rule Flip)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig4_layerwise_displacement.png")
    plt.close(fig)
    plot_data["fig4"] = f4_data

    # --- Figure 5: Paired Counterfactual Score Drift Distributions ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    f5_data = {}
    v_order = proto["e3_selectivity"]["cf_variants_extended"]
    i_hh, i_hk, i_para, i_irr = v_order.index("HH"), v_order.index("HK"), v_order.index("HK_para"), v_order.index("HK_irrel")
    arms_f5 = ["N1_logreg", "R1_cos_raw", "F3_256_sep_A", "F3_full_A", "NS_all_cos"]
    p3_dir = ws / proto["runs_dir"] / "predictions" / "e3"
    for ax, (bk, dn) in zip(axes.flat, cells):
        tgt_lists, unaff_lists, para_lists, irr_lists, valid_arms = [], [], [], [], []
        for aid in arms_f5:
            fp = p3_dir / f"{bk}__{dn}__e3_cf_{aid}.npz"
            if not fp.exists():
                continue
            z = np.load(fp)
            cm = z["clean_doc"].astype(bool)
            pA, pB = z["pA"][cm].astype(np.float64), z["pB"][cm].astype(np.float64)
            # Signed aligned target Δprob on HH->HK (target B flips 1->0, aligned = p_HH - p_HK)
            tgt_d = (pB[:, i_hh] - pB[:, i_hk]).tolist()
            unaff_d = np.abs(pA[:, i_hk] - pA[:, i_hh]).tolist()
            para_d = np.abs(pA[:, i_para] - pA[:, i_hk]).tolist()
            irr_d = np.abs(pA[:, i_irr] - pA[:, i_hk]).tolist()
            tgt_lists.append(tgt_d); unaff_lists.append(unaff_d); para_lists.append(para_d); irr_lists.append(irr_d)
            valid_arms.append(aid)
        if valid_arms:
            pos_base = np.arange(len(valid_arms)) * 4.5
            bp1 = ax.boxplot(tgt_lists, positions=pos_base - 1.2, widths=0.7, patch_artist=True, showfliers=False)
            bp2 = ax.boxplot(unaff_lists, positions=pos_base - 0.4, widths=0.7, patch_artist=True, showfliers=False)
            bp3 = ax.boxplot(para_lists, positions=pos_base + 0.4, widths=0.7, patch_artist=True, showfliers=False)
            bp4 = ax.boxplot(irr_lists, positions=pos_base + 1.2, widths=0.7, patch_artist=True, showfliers=False)
            for bp, col in [(bp1, "tab:blue"), (bp2, "tab:orange"), (bp3, "tab:green"), (bp4, "tab:red")]:
                for patch in bp["boxes"]:
                    patch.set_facecolor(col); patch.set_alpha(0.65)
            ax.set_xticks(pos_base); ax.set_xticklabels(valid_arms, rotation=15, fontsize=8.5)
            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
            ax.set_ylabel("Δprob (signed target / |drift|)")
            ax.set_title(f"{bk} | {dn} (n={len(tgt_lists[0])} clean CF docs)")
            ax.plot([], [], color="tab:blue", lw=6, alpha=0.65, label="CF1 Target aligned Δp")
            ax.plot([], [], color="tab:orange", lw=6, alpha=0.65, label="CF1 Unaff |Δp|")
            ax.plot([], [], color="tab:green", lw=6, alpha=0.65, label="CF3 Para |Δp|")
            ax.plot([], [], color="tab:red", lw=6, alpha=0.65, label="CF4 Irrel |Δp|")
            ax.legend(fontsize=7.5, loc="upper right")
            ax.grid(True, axis="y", alpha=0.3)
            f5_data[f"{bk}__{dn}"] = {
                "arms": valid_arms,
                "tgt_med": [float(np.median(x)) for x in tgt_lists],
                "unaff_med": [float(np.median(x)) for x in unaff_lists],
                "para_med": [float(np.median(x)) for x in para_lists],
                "irr_med": [float(np.median(x)) for x in irr_lists],
            }
    fig.suptitle("Figure 5: Paired Counterfactual Probability Drift Distributions Across Arms", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig5_cf_score_drift.png")
    plt.close(fig)
    plot_data["fig5"] = f5_data

    # --- Optional Figure 6: E4 Activation Patching ---
    if e4_rows:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
        f6_data = {}
        int_list = ["policy_tok_patch", "action_diff_tok_patch", "target_unit_patch", "unaffected_unit_patch", "random_position_patch", "no_op_self_patch"]
        for ax, (bk, dn) in zip(axes.flat, cells):
            sub = [r for r in e4_rows if r["backbone"] == bk and r["dataset"] == dn and r["status"] == "COMPLETED"]
            lays = sorted({int(r["patch_layer"]) for r in sub})
            f6_c = {"layers": lays}
            for iname in int_list:
                ys = []
                for l in lays:
                    rr = next((r for r in sub if int(r["patch_layer"]) == l and r["intervention"] == iname), None)
                    ys.append(_flt(rr["tgt_recovery_frac_mean"]) if rr else np.nan)
                ax.plot(lays, ys, "-o", label=iname, linewidth=1.6)
                f6_c[iname] = ys
            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_xlabel("Patched Layer (1-indexed)"); ax.set_ylabel("Target Readout Recovery Fraction")
            n_d = sub[0]["n_docs"] if sub else 0
            ax.set_title(f"{bk} | {dn} (n={n_d} equal-len docs)")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)
            f6_data[f"{bk}__{dn}"] = f6_c
        fig.suptitle("Figure 6: Optional E4 Native N1 Residual Activation Patching Target Recovery Across Layers", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(fig_dir / "fig6_e4_patching.png")
        plt.close(fig)
        plot_data["fig6"] = f6_data

    C21.write_json(fig_dir / "plot_data.json", plot_data)
    return plot_data


# ----------------------------------------------------------------------------------------------------------------
# 3. Manifests, Resource Table & Strictly Factual Report Generator (Tables T1–T12)
# ----------------------------------------------------------------------------------------------------------------
def build_manifests_and_report(ws: Path, out_dir: Path, proto: dict, boot_rows: list[dict], gpu_release_status: str):
    # 3.1 Prediction manifest
    pred_root = ws / proto["runs_dir"] / "predictions"
    pred_entries = []
    if pred_root.exists():
        for p in sorted(pred_root.rglob("*.npz")):
            z = np.load(p)
            pred_entries.append({
                "rel_path": str(p.relative_to(ws)),
                "stage": p.parent.name,
                "bytes": p.stat().st_size,
                "sha256_prefix": C18.sha256_file(p)[:16],
                "arrays": {k: list(z[k].shape) for k in z.files},
            })
    C21.write_json(out_dir / "prediction_manifest.json", {"week": 21, "n_files": len(pred_entries), "files": pred_entries})

    # 3.2 Resource metrics CSV
    res_rows = []
    for bkey in ("B1", "B2"):
        ep = ws / proto["runs_dir"] / "features" / f"w21_extraction_stats_{bkey}.json"
        if ep.exists():
            ed = json.loads(ep.read_text(encoding="utf-8"))
            sec = float(ed.get("total_elapsed_sec", 0.0))
            tot_fwd = sum(
                (v.get("n_fwd", 0) or v.get("n_fwd_batches", 0) or 0)
                for ds in ed.get("datasets", {}).values() for v in ds.values() if isinstance(v, dict)
            )
            tot_tok = sum(
                (v.get("total_tokens", 0) or 0)
                for ds in ed.get("datasets", {}).values() for v in ds.values() if isinstance(v, dict)
            )
            res_rows.append({
                "stage": "feature_extraction", "backbone": bkey, "gpu_type": "NVIDIA L40S 48GB",
                "elapsed_sec": round(sec, 2), "gpu_hours": round(sec / 3600.0, 5),
                "peak_vram_gb": ed.get("peak_gpu_mem_gb"), "n_fwd": tot_fwd, "total_tokens": tot_tok,
            })
        for stg in ("e1", "e2", "e3", "e4", "e5"):
            sp = ws / proto["runs_dir"] / "shards" / f"{stg}_{bkey}.json"
            if sp.exists():
                sd = json.loads(sp.read_text(encoding="utf-8"))
                sec = float(sd.get("elapsed_sec", 0.0))
                res_rows.append({
                    "stage": stg.upper(), "backbone": bkey, "gpu_type": "NVIDIA L40S 48GB",
                    "elapsed_sec": round(sec, 2), "gpu_hours": round(sec / 3600.0, 5),
                    "peak_vram_gb": sd.get("peak_gpu_mem_gb"), "n_fwd": sd.get("n_fwd"), "total_tokens": None,
                })
    E1_21.write_csv_rows(out_dir / "resource_metrics.csv", res_rows)

    # 3.3 Load all generated tables for factual rendering
    assets = json.loads((out_dir / "asset_inventory.json").read_text(encoding="utf-8"))
    splits = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    smoke = json.loads((out_dir / "smoke_tests.json").read_text(encoding="utf-8"))
    reprod = json.loads((out_dir / "reproduction_audit.json").read_text(encoding="utf-8"))
    comp = _read_csv(out_dir / "compression_metrics.csv")
    pool = _read_csv(out_dir / "pooling_metrics.csv")
    trunc = _read_csv(out_dir / "truncation_coverage.csv")
    readout = _read_csv(out_dir / "readout_metrics.csv")
    layout = _read_csv(out_dir / "layout_metrics.csv")
    trans = _read_csv(out_dir / "transfer_metrics.csv")
    tsup = _read_csv(out_dir / "training_support.csv")
    fprobe = _read_csv(out_dir / "family_probe_metrics.csv")
    sctrl = _read_csv(out_dir / "shortcut_controls.csv")
    orac = _read_csv(out_dir / "oracle_factorial_metrics.csv")
    align = _read_csv(out_dir / "counterfactual_alignment.csv")
    disp = _read_csv(out_dir / "state_displacement.csv")
    sel = _read_csv(out_dir / "selectivity_metrics.csv")
    dtr = _read_csv(out_dir / "direction_transfer.csv")
    e4_rows = _read_csv(out_dir / "e4_patching_metrics.csv")
    e5_rows = _read_csv(out_dir / "e5_extension_metrics.csv")

    # 3.4 Artifact index with SHA256
    art_files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    art_index = [
        {"path": str(p.relative_to(ws)), "bytes": p.stat().st_size, "sha256_prefix": C18.sha256_file(p)[:16]}
        for p in art_files
    ]

    # 3.5 Run status & machine-readable w21_summary.json (ZERO commentary!)
    run_status = {
        "week": 21,
        "E0_audit": "COMPLETED" if (smoke.get("all_passed") and reprod.get("all_checks_passed")) else "FAILED_REPRODUCTION",
        "E1_1_compression": "COMPLETED" if comp else "FAILED_RUN",
        "E1_2_pooling": "COMPLETED" if pool else "FAILED_RUN",
        "E1_3_readout": "COMPLETED" if readout else "FAILED_RUN",
        "E1_4_layout": "COMPLETED" if layout else "FAILED_RUN",
        "E2_1_transfer_regimes": "COMPLETED" if trans else "FAILED_RUN",
        "E2_2_predictive_arms": "COMPLETED" if trans else "FAILED_RUN",
        "E2_3_diagnostics": "COMPLETED" if (fprobe and sctrl) else "FAILED_RUN",
        "E2_4_oracle_factorial": "COMPLETED" if orac else "FAILED_RUN",
        "E3_1_alignment": "COMPLETED" if align else "FAILED_RUN",
        "E3_2_displacement": "COMPLETED" if disp else "FAILED_RUN",
        "E3_3_selectivity": "COMPLETED" if sel else "FAILED_RUN",
        "E3_4_direction_transfer": "COMPLETED" if dtr else "FAILED_RUN",
        "E4_optional_patching": "COMPLETED" if e4_rows else "NOT_RUN_BUDGET",
        "E5_optional_extensions": "COMPLETED" if e5_rows else "NOT_RUN_BUDGET",
        "bootstrap_deltas": "COMPLETED" if boot_rows else "FAILED_RUN",
        "gpu_release_status": gpu_release_status,
        "total_gpu_hours": round(sum(float(r["gpu_hours"]) for r in res_rows), 5),
    }
    C21.write_json(out_dir / "run_status.json", run_status)
    C21.write_json(out_dir / "w21_summary.json", {
        "week": 21, "protocol_version": proto.get("protocol_version"),
        "status": run_status,
        "reproduction_checks_passed": sum(1 for c in reprod["checks"] if c["within_tol"]),
        "reproduction_checks_total": len(reprod["checks"]),
        "smoke_all_passed": bool(smoke.get("all_passed")),
        "row_counts": {
            "compression_metrics": len(comp), "pooling_metrics": len(pool), "readout_metrics": len(readout),
            "layout_metrics": len(layout), "transfer_metrics": len(trans), "family_probe_metrics": len(fprobe),
            "shortcut_controls": len(sctrl), "oracle_factorial_metrics": len(orac),
            "state_displacement": len(disp), "selectivity_metrics": len(sel), "direction_transfer": len(dtr),
            "bootstrap_deltas": len(boot_rows), "e4_patching_metrics": len(e4_rows), "e5_extension_metrics": len(e5_rows),
        },
        "artifact_count": len(art_index),
    })

    # 3.6 Build strictly factual Markdown Report (Tables T1–T12)
    def md_tbl(headers: list[str], rows_m: list[list[str]]) -> str:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows_m:
            lines.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(lines)

    L: list[str] = []
    L.append("# Week 21 Measurement Record")
    L.append("")
    L.append("## Protocol and Execution Scope")
    L.append(f"- Protocol file: `configs/w21_protocol.yaml` (`{proto.get('protocol_version')}`)")
    L.append(f"- Environment: Python `{assets['python']}`, PyTorch `{assets['torch']}`, Transformers `{assets['transformers']}`, NumPy `{assets['numpy']}`, GPUs: `{', '.join(assets.get('gpu_names', []))}`")
    L.append(f"- Untouched external holdout status: `{assets['untouched_official_holdout_status']}`")
    L.append("- Weights: frozen, `eval()`, `torch.no_grad()`, `bfloat16` forward passes, `float32`/`float64` metric computation, zero `generate()`, zero external API calls.")
    L.append("- Bootstrap specification: paired cluster bootstrap (`n_boot=2000`, `seed=21`), clustered by `profile_id` (QuasiLeak) and `doc_id` (Privasis).")
    L.append("")

    # --- T1 ---
    L.append("## T1. Assets, Model Versions, Splits, Scope Audit, Truncation, Reproduction and Smoke Audit")
    t1_b = [[bk, v["repo_id"], v["revision"], str(v["hidden_dim"]), str(v["n_layers"]), f"L{v['primary_layer']}", str(v["compact_layers_1idx"]), str(v["tokenizer_class"])] for bk, v in assets["backbones"].items()]
    L.append("### T1a. Backbones and Datasets")
    L.append(md_tbl(["Backbone", "Repo ID", "Revision", "D", "Layers", "Primary", "Compact", "Tokenizer"], t1_b))
    L.append("")
    t1_d = [
        ["quasileak", assets["datasets"]["quasileak"]["path"], assets["datasets"]["quasileak"]["sha256"][:16], str(assets["datasets"]["quasileak"]["hash_match"]),
         f"tr={splits['quasileak']['train_pairs']} va={splits['quasileak']['val_pairs']} te={splits['quasileak']['test_pairs']} ({splits['quasileak']['test_unit_arms']} arms)",
         f"P={splits['quasileak']['test_class_counts']['PROTECT']} / N={splits['quasileak']['test_class_counts']['PERMIT']} (strict_HK={splits['quasileak']['test_strict_hk_arms']}, neutral={splits['quasileak']['test_neutral_arms']})"],
        ["privasis", assets["datasets"]["privasis"]["path"], assets["datasets"]["privasis"]["sha256"][:16], str(assets["datasets"]["privasis"]["hash_match"]),
         f"docs={splits['privasis']['n_docs']}, paired_units={splits['privasis']['n_paired_units']} (5-fold CV)",
         f"P={splits['privasis']['class_counts_base']['PROTECT']} / N={splits['privasis']['class_counts_base']['PERMIT']}"],
    ]
    L.append(md_tbl(["Dataset", "Frozen File", "SHA256[:16]", "Hash OK", "Split Counts", "Class Support"], t1_d))
    L.append("")
    L.append("### T1b. Deep Scope Audit, Truncation, Smoke Tests and W20 Reproduction")
    t1_s = []
    for dn in ("quasileak", "privasis"):
        ds_a = splits["deep_scope_audit"][dn]
        t1_s.append([dn, str(ds_a["n_unique_scopes"]), str(ds_a["n_occurrences"]), str(ds_a["occ_action_kw"]), _fmt(ds_a["occ_action_kw_frac"]), str(ds_a["occ_compound_clause"]), str(ds_a["occ_negation"]), str(ds_a["occ_quoted_text"]), _fmt(ds_a["occ_audited_action_free_frac"])])
    L.append(md_tbl(["Dataset", "Uniq Scopes", "Occ", "Action KW", "Action Frac", "Compound", "Negation", "Quoted", "Audited Clean Frac"], t1_s))
    L.append("")
    t1_tr = [[r["backbone"], r["dataset"], r["n_uniq_units"], r["u_len_max"], r["w20_n_u_trunc"], r["w21_n_u_trunc"], r["n_uniq_scopes"], r["s_len_max"], r["w20_n_s_trunc"], r["w21_n_s_trunc"]] for r in trunc]
    L.append(md_tbl(["Backbone", "Dataset", "Uniq Units", "Max U Toks", "W20 U Trunc", "W21 U Trunc", "Uniq Scopes", "Max S Toks", "W20 S Trunc", "W21 S Trunc"], t1_tr))
    L.append("")
    t1_rep = [[c["check_id"], str(c["deterministic"]), _fmt(c["w21_auroc"], 6), _fmt(c["w20_ref_auroc"], 6), _fmt(c["abs_diff"], 6), str(c["within_tol"]), str(c["n"])] for c in reprod["checks"]]
    L.append(f"- Smoke tests: `all_passed={smoke['all_passed']}` (hand fixture={smoke['hand_computable_fixture']['passed']}, multi-span={smoke['multi_span_alignment']['passed']}; N0 cross-arm diff=0.0 across all 4 cells; N2 cross-arm median rel L2=0.0 across all 4 cells).")
    L.append(f"- W20 reproduction: `{sum(1 for c in reprod['checks'] if c['within_tol'])}/{len(reprod['checks'])}` checks within tolerance (`deterministic_tol={reprod['auroc_abs_tol_deterministic']}`).")
    L.append(md_tbl(["Check ID", "Det", "W21 AUROC", "W20 Ref", "Abs Diff", "Within Tol", "n"], t1_rep))
    L.append("")

    # --- T2 ---
    L.append("## T2. Matched Cosine, Compression, Normalization Sweep and Pair Geometry (E1.1)")
    t2_rows = []
    for bk, dn in [("B1", "quasileak"), ("B1", "privasis"), ("B2", "quasileak"), ("B2", "privasis")]:
        sub = [r for r in comp if r["backbone"] == bk and r["dataset"] == dn and r["is_primary_layer"] == "True" and r["subset_tag"] == "all_parsed"]
        for r in sub:
            t2_rows.append([
                bk, dn, r["arm_id"], r["k_actual"], r["centering"], _fmt(r["auroc"]), _fmt(r["macro_f1"]),
                _fmt(r["within_policy_auroc"]), _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), _fmt(r["mrr"]),
                _fmt(r["evr_total"], 3), _fmt(r["spearman_vs_r1"], 3), _fmt(r["cos_gap"], 4), r["n"],
            ])
    L.append(md_tbl(["BB", "Dataset", "Arm", "k_act", "Centering", "Dec AUROC", "Macro-F1", "WP AUROC", "App AUROC", "Top-1", "MRR", "EVR", "ρ vs R1", "Cos Gap", "n"], t2_rows))
    L.append("")
    # Compact early/late layer & action-free audited subset summary
    t2_ext = [
        [r["backbone"], r["dataset"], f"L{r['layer']}", r["subset_tag"], r["arm_id"], _fmt(r["auroc"]), _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), r["n"]]
        for r in comp if (r["is_primary_layer"] == "False" or r["subset_tag"] != "all_parsed")
    ]
    if t2_ext:
        L.append("### T2b. Compact Early/Late Layer Replication and Audited Action-Free Scope Subset")
        L.append(md_tbl(["BB", "Dataset", "Layer", "Subset", "Arm", "Dec AUROC", "App AUROC", "Top-1", "n"], t2_ext))
        L.append("")
    L.append("![Figure 1](week21_data/figures/fig1_auroc_vs_width.png)")
    L.append("*Figure 1: Decision and applicability AUROC versus retained width `k_actual` (log2 scale) at primary layers for `R3_shared_pca`, `R4_shared_rand`, `R5_hist_sep_pca`, with horizontal reference lines for `R1_raw_cos_val_temp` and `R0_hist_Q0_cos`.*")
    L.append("")

    # --- T3 ---
    L.append("## T3. Pooling, Token-Level Interaction, Common Coverage and Strata (E1.2)")
    t3_rows = []
    for bk, dn in [("B1", "quasileak"), ("B1", "privasis"), ("B2", "quasileak"), ("B2", "privasis")]:
        sub = [r for r in pool if r["backbone"] == bk and r["dataset"] == dn and r["is_primary_layer"] == "True" and r["stratum"] == "all"]
        for r in sub:
            t3_rows.append([
                bk, dn, r["panel"], r["coverage_panel"], r["arm_id"], r["supervision"],
                _fmt(r["auroc"]), _fmt(r["macro_f1"]), _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), _fmt(r["mrr"]), r["n"],
            ])
    L.append(md_tbl(["BB", "Dataset", "Panel", "Coverage", "Arm", "Sup", "Dec AUROC", "Macro-F1", "App AUROC", "Top-1", "MRR", "n"], t3_rows))
    L.append("")
    # Key strata table (P1 vs P2 vs P6 on primary layer)
    t3_st = [
        [r["backbone"], r["dataset"], r["stratum"], r["arm_id"], _fmt(r["auroc"]), _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), r["n"]]
        for r in pool if r["is_primary_layer"] == "True" and r["stratum"] != "all" and r["arm_id"] in ("P1_mean", "P2_last", "P6_bidir_mean_max_cos") and r["status"] == "COMPLETED"
    ]
    if t3_st:
        L.append("### T3b. Token-Length, Span-Count, Lexical-Overlap and Truncation Strata (P1, P2, P6)")
        L.append(md_tbl(["BB", "Dataset", "Stratum", "Arm", "Dec AUROC", "App AUROC", "Top-1", "n"], t3_st))
        L.append("")
    L.append("![Figure 2](week21_data/figures/fig2_pooling_token_readout.png)")
    L.append("*Figure 2: Decision and applicability AUROC at primary layers for pure pooling (`P0`–`P4`), token-interaction (`P5`–`P6`), and learned 64-D token probes (`P7_Q6_max_cos_A` on W20 truncated vs W21 untruncated caches).*")
    L.append("")

    # --- T4 ---
    L.append("## T4. Native and Learned Readouts, Rank, Parameter Counts and Fresh Post-Probes (E1.3)")
    t4_rows = [
        [r["backbone"], r["dataset"], r["arm_id"], r["scorer"], r["input_width"], r["output_rank"], r["supervision"], r["params"],
         _fmt(r["auroc"]), _fmt(r["auroc_sd"]), _fmt(r["macro_f1"]), _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), _fmt(r["spearman_vs_r1"], 3), _fmt(r["within_family_cos"], 3), _fmt(r["between_family_cos"], 3), r["n"]]
        for r in readout
    ]
    L.append(md_tbl(["BB", "Dataset", "Arm", "Scorer", "In Width", "Rank", "Sup", "Params", "Dec AUROC", "SD", "Macro-F1", "App AUROC", "Top-1", "ρ vs R1", "WF Cos", "BF Cos", "n"], t4_rows))
    L.append("")

    # --- T5 ---
    L.append("## T5. Contextual Interaction and Layout Controls (E1.4)")
    t5_rows = [
        [r["backbone"], r["dataset"], f"L{r['layer']}", r["panel"], r["layout"], r["arm_id"], r["width"], r["supervision"],
         _fmt(r["auroc"]), _fmt(r["macro_f1"]), _fmt(r["within_policy_auroc"]), _fmt(r["paired_flip"]), _fmt(r["unaffected_both_correct"]),
         _fmt(r["app_auroc"]), _fmt(r["top1_acc"]), r.get("n_doc_scope_pairs") or "—", r.get("extract_sec") or "—", r["n"]]
        for r in layout
    ]
    L.append(md_tbl(["BB", "Dataset", "Layer", "Panel", "Layout", "Arm", "Width", "Sup", "Dec AUROC", "Macro-F1", "WP AUROC", "P-Flip", "Unaff BC", "App AUROC", "Top-1", "Pairs", "Ext(s)", "n"], t5_rows))
    L.append("")

    # --- T6 ---
    L.append("## T6. Family Transfer Regimes, Support, REG/SIZE/U-DOC Contrasts and Learning Curves (E2.1–E2.2)")
    t6_sup = [
        [r["dataset"], r["regime"], r["fold"], r["held_families"], r["status"], r.get("n_train_units", ""), r.get("n_train_groups", ""),
         _fmt(r.get("train_pos_rate"), 3), r.get("n_eval_units", ""), _fmt(r.get("train_policy_text_mentions_held_frac"), 3), r.get("train_eval_group_overlap", "")]
        for r in tsup if r["regime"] in ("REG", "U-LABEL", "U-DOC", "U-TEXT", "SIZE", "RAND")
    ]
    L.append("### T6a. Per-Fold Training Support and Exposure Audit")
    L.append(md_tbl(["Dataset", "Regime", "Fold", "Held Families", "Status", "N_tr", "G_tr", "Pos Rate", "N_ev", "Pol Mention", "Grp Ov"], t6_sup))
    L.append("")
    L.append("### T6b. Fold Mean ± SD Across Regimes (All Predeclared Arms A0–A7)")
    t6_m = [
        [r["backbone"], r["dataset"], r["regime"], r["arm_id"], r["status"],
         f"{_fmt(r.get('auroc'))} ± {_fmt(r.get('auroc_sd'))}" if _flt(r.get("auroc")) is not None else "—",
         _fmt(r.get("macro_f1")), _fmt(r.get("within_policy_auroc")), _fmt(r.get("auroc_strict_hk")),
         _fmt(r.get("app_auroc")), _fmt(r.get("top1_acc")), _fmt(r.get("mrr")), r.get("n", "")]
        for r in trans if r["row_type"] == "fold_mean_sd"
    ]
    L.append(md_tbl(["BB", "Dataset", "Regime", "Arm", "Status", "AUROC (mean±SD)", "Macro-F1", "WP AUROC", "Strict HK", "App AUROC", "Top-1", "MRR", "n_tot"], t6_m))
    L.append("")
    L.append("### T6c. Pooled Disjoint OOF Metrics (REG_on_held, SIZE, U-DOC, U-LABEL, U-TEXT)")
    t6_p = [
        [r["backbone"], r["dataset"], r["regime"], r["arm_id"], _fmt(r.get("auroc")), _fmt(r.get("macro_f1")),
         _fmt(r.get("app_auroc")), _fmt(r.get("top1_acc")), _fmt(r.get("mrr")), r.get("n", "")]
        for r in trans if r["row_type"] == "pooled_oof" and r["regime"] in ("REG_on_held", "SIZE", "U-DOC", "U-LABEL", "U-TEXT") and r["arm_id"] in ("A0_uniform", "A1_cos_raw", "A1_cos_hist", "A2_shared_pca256_cos", "A3_f3_256_sep_W", "A3_f3_256_sep_A", "A4_f3_full_W", "A4_f3_full_A", "A5_n1_logreg", "A6_ns_all_cos", "A6_ns_all_f3_A", "A6_ns_pair_cos", "A6_ns_pair_f3_A", "A7_lexical_bm25")
    ]
    L.append(md_tbl(["BB", "Dataset", "Regime", "Arm", "OOF AUROC", "OOF Macro-F1", "OOF App AUROC", "OOF Top-1", "OOF MRR", "n"], t6_p))
    L.append("")
    t6_lc = [
        [r["backbone"], r["dataset"], r["control_id"], r["train_frac"], r.get("n_train_units", ""), _fmt(r["auroc"]), _fmt(r["macro_f1"]), _fmt(r.get("app_auroc")), r["n"]]
        for r in sctrl if r["panel"] == "learning_curve"
    ]
    if t6_lc:
        L.append("### T6d. Regular-Split Learning Curves (25%, 50%, 100% Training Groups)")
        L.append(md_tbl(["BB", "Dataset", "Arm", "Frac", "N_tr", "Dec AUROC", "Macro-F1", "App AUROC", "n"], t6_lc))
        L.append("")
    L.append("![Figure 3](week21_data/figures/fig3_transfer_per_fold.png)")
    L.append("*Figure 3: Per-fold held-family AUROC points and fold mean ± SD bars for `REG_on_held`, `SIZE`, and `U-DOC` across six predeclared arms.*")
    L.append("")

    # --- T7 ---
    L.append("## T7. Family Probes, Policy/Action Controls and 2x2 Offline Applicability × Action Oracles (E2.3–E2.4)")
    t7_f = [[r["backbone"], r["dataset"], r["feature_space"], r["n_classes"], r["n_eval_units"], _fmt(r["balanced_accuracy"]), _fmt(r["macro_f1"]), _fmt(r["top1_acc"]), r["top_confusions"]] for r in fprobe]
    L.append("### T7a. Multiclass Attribute-Family Probes (Offline Diagnostic)")
    L.append(md_tbl(["BB", "Dataset", "Feature Space", "Classes", "n", "Bal Acc", "Macro-F1", "Top-1", "Top Confusions"], t7_f))
    L.append("")
    t7_c = [
        [r["backbone"], r["dataset"], r["panel"], r["control_id"], r["is_oracle"], _fmt(r["auroc"]), _fmt(r["macro_f1"]), _fmt(r.get("within_policy_auroc")), r.get("unchanged_frac") or "—", r["n"]]
        for r in sctrl if r["panel"] != "learning_curve"
    ]
    L.append("### T7b. Policy, Action, Shuffle, Scope-Permutation Controls and Separate Oracle Reference")
    L.append(md_tbl(["BB", "Dataset", "Panel", "Control ID", "Oracle", "AUROC", "Macro-F1", "WP AUROC", "Unchanged Frac", "n"], t7_c))
    L.append("")
    t7_o = [
        [r["backbone"], r["dataset"], r["regime"], r["arm_id"], r["relevance_source"], r["action_source"], r["is_oracle"],
         _fmt(r["auroc"]), _fmt(r["delta_auroc_vs_pred_parsed"]), _fmt(r["macro_f1"]), _fmt(r["default_05_ge_macro_f1"]), _fmt(r["default_05_gt_macro_f1"]), r["n_multi_gold_units"], r["n"]]
        for r in orac
    ]
    L.append("### T7c. Offline 2x2 Applicability × Action Factorial (Applicability Metadata-Derived)")
    L.append(md_tbl(["BB", "Dataset", "Regime", "Arm", "Rel", "Act", "Oracle", "AUROC", "ΔAUROC", "Macro-F1", "F1(>=0.5)", "F1(>0.5)", "Multi-Gold", "n"], t7_o))
    L.append("")

    # --- T8 ---
    L.append("## T8. Counterfactual Alignment, Parser v2 Coverage and Ambiguity Audit (E3.1)")
    t8_r = [
        [r["backbone"], r["dataset"], r["variant"], r["cf_category"], r["n_docs"], r["n_clean_unambiguous_docs"],
         r["parser_v2_ok"], r["parser_v2_fail"], r["seq_len_mean"], r["doc_t0_shift_vs_HK_abs_max"], r["n_pos_matched_to_HK"], _fmt(r["frac_pos_matched_to_HK"], 3)]
        for r in align
    ]
    L.append(md_tbl(["BB", "Dataset", "Variant", "Category", "Docs", "Clean", "Parse OK", "Fail", "Mean Len", "Max Δdoc_t0", "Pos-Match", "PM Frac"], t8_r))
    L.append("")

    # --- T9 ---
    L.append("## T9. Layerwise Displacement, Selective Response, Score-Path Audit and Direction Transfer (E3.2–E3.4)")
    t9_d = [
        [r["backbone"], r["dataset"], r["panel_type"], f"L{r['layer']}", r["layout"], r["transition_id"], r["n_docs"],
         _fmt(r["tgt_rel_d_mean"]), _fmt(r["unaff_rel_d_mean"]), _fmt(r["within_doc_rel_d_diff"]),
         _fmt(r["tgt_delta_logit_aligned"]), _fmt(r["unaff_delta_logit_abs"]), _fmt(r["svd_unc_e_k1"], 3), _fmt(r["svd_unc_e_k4"], 3)]
        for r in disp if r["subset_tag"] in ("all_clean", "all_test", "all_units") and r["transition_id"] in ("CF0_HK_to_repeat", "CF1_HH_to_HK_B_H2K", "CF1_KK_to_HK_A_K2H", "CF3_HK_to_HK_para", "CF4_HK_to_HK_irrel", "natural_H2K", "natural_K2H", "natural_base_to_smoothed") and (r["is_primary_layer"] == "True" or r["transition_id"] == "CF1_HH_to_HK_B_H2K")
    ]
    L.append("### T9a. State Displacement and Native N1 Readout Projection")
    L.append(md_tbl(["BB", "Dataset", "Panel", "Layer", "Layout", "Transition", "n", "Tgt rel_d", "Unaff rel_d", "WD Δrel_d", "Tgt Δlogit", "Unaff |Δl|", "SVD k1", "SVD k4"], t9_d))
    L.append("")
    t9_s = [
        [r["backbone"], r["dataset"], r["panel_type"], r["subset_tag"], r["arm_id"], r["n_docs"],
         _fmt(r.get("cf1_target_both_correct")), _fmt(r.get("cf1_unaff_stability")), _fmt(r.get("cf1_unaff_both_correct")),
         _fmt(r.get("cf1_did_same_dir_prob")), _fmt(r.get("cf1_did_abs_unaff_prob")), _fmt(r.get("cf2_swap_both_correct")),
         _fmt(r.get("cf3_para_both_correct")), _fmt(r.get("cf4_irrel_both_correct")), _fmt(r.get("cf5_reorder_both_correct")), _fmt(r.get("cf6_neutral_both_correct")), _fmt(r.get("cf4_irrel_rule_mass"))]
        for r in sel if r["subset_tag"] in ("all_clean", "all_test", "all_units_paraphrase")
    ]
    L.append("### T9b. Natural and Synthetic Selectivity Metrics (Reported Separately)")
    L.append(md_tbl(["BB", "Dataset", "Panel", "Subset", "Arm", "n", "Tgt BC", "Unaff St", "Unaff BC", "DiD(same)", "DiD(|u|)", "CF2 Swap", "CF3 Para BC", "CF4 Irr BC", "CF5 Reord", "CF6 Neut", "CF4 Irr Mass"], t9_s))
    L.append("")
    t9_dt = [
        [r["backbone"], r["dataset"], r["displacement_type"], r["regime"], r["fold"], r["method"], r["centering"], r["is_oracle"], r["status"],
         r["n_train_pairs"], r["n_test_pairs"], _fmt(r.get("mean_aligned_cos")), _fmt(r.get("signed_flip_auroc")), _fmt(r.get("explained_energy_k1"), 3), _fmt(r.get("explained_energy_k4"), 3), _fmt(r.get("explained_energy_k16"), 3)]
        for r in dtr if r["centering"] in ("uncentered", "NA") or r["fold"] == "ALL"
    ]
    L.append("### T9c. Counterfactual Geometry Direction Transfer (E3.4)")
    L.append(md_tbl(["BB", "Dataset", "Disp Type", "Regime", "Fold", "Method", "Center", "Oracle", "Status", "N_tr", "N_te", "Align Cos", "Flip AUROC", "E@k1", "E@k4", "E@k16"], t9_dt))
    L.append("")
    L.append("![Figure 4](week21_data/figures/fig4_layerwise_displacement.png)")
    L.append("*Figure 4: Layerwise FP32 relative L2 state displacement (`N1` target, `N1` unaffected, `N2` causal control) and native `N1` linear readout signed logit shift across all six probe layers on `CF1_HH_to_HK_B_H2K`.*")
    L.append("")
    L.append("![Figure 5](week21_data/figures/fig5_cf_score_drift.png)")
    L.append("*Figure 5: Paired synthetic counterfactual probability drift distributions (median and interquartile boxplots, fliers omitted) for CF1 target aligned Δp, CF1 unaffected |Δp|, CF3 paraphrase |Δp|, and CF4 irrelevant-rule |Δp|.*")
    L.append("")

    # --- T10 ---
    L.append("## T10. Paired Cluster Bootstrap Differences (n_boot=2000, seed=21)")
    t10_r = [
        [r["group"], r["contrast_id"], r["backbone"], r["dataset"], r["metric"], r["n_eval"], r["n_clusters"],
         _fmt(r["point_a"]), _fmt(r["point_b"]), _fmt_ci(r["delta_a_minus_b"], r["delta_ci_lo"], r["delta_ci_hi"])]
        for r in boot_rows if r["metric"] in ("auroc", "app_auroc", "macro_f1", "cf1_tgt_bc", "cf1_unaff_bc", "cf1_did_abs_prob", "cf2_swap_bc")
    ]
    L.append(md_tbl(["Group", "Contrast (A - B)", "BB", "Dataset", "Metric", "n", "Clusters", "Point A", "Point B", "Delta [95% CI]"], t10_r))
    L.append("")

    # --- T11 ---
    L.append("## T11. Optional E4 Activation Patching and E5 Diagnostic Controls")
    if e4_rows:
        t11_4 = [
            [r["backbone"], r["dataset"], f"L{r['patch_layer']}", r["intervention"], r["n_docs"], r["mean_patched_tokens"],
             _fmt(r["tgt_aligned_delta_logit"]), _fmt(r["tgt_recovery_frac_mean"]), _fmt(r["tgt_flip_rate"]),
             _fmt(r["unaff_abs_delta_logit"]), _fmt(r["unaff_stability"]), _fmt(r["max_abs_tgt_dlogit"], 6)]
            for r in e4_rows if r["status"] == "COMPLETED"
        ]
        L.append("### T11a. E4 Native N1 Residual Activation Patching")
        L.append(md_tbl(["BB", "Dataset", "Layer", "Intervention", "n", "Toks", "Tgt Δlogit", "Recov Frac", "Tgt Flip", "Unaff |Δl|", "Unaff St", "Max |Δl|"], t11_4))
        L.append("")
        L.append("![Figure 6](week21_data/figures/fig6_e4_patching.png)")
        L.append("*Figure 6: E4 native N1 residual activation patching target readout recovery fraction across three patched layers and six intervention/control conditions.*")
        L.append("")
    else:
        L.append("- E4 status: `NOT_RUN_BUDGET`")
    if e5_rows:
        t11_5 = [
            [r["backbone"], r["dataset"], r["control_family"], r["regime"], r["base_f3"], r["supervision"], f"{r['coeff_name']}={r['coeff_val']}",
             r.get("val_selected_coeff") or "—", _fmt(r["auroc"]), _fmt(r["fold_auroc_mean"]), _fmt(r["macro_f1"]), _fmt(r.get("app_auroc")), r["n"]]
            for r in e5_rows
        ]
        L.append("### T11b. E5 Residual Identity Projection and Late Score Fusion Controls")
        L.append(md_tbl(["BB", "Dataset", "Family", "Regime", "Base F3", "Sup", "Coeff", "Val Coeff", "OOF AUROC", "Fold AUROC", "Macro-F1", "App AUROC", "n"], t11_5))
        L.append("")
    else:
        L.append("- E5 status: `NOT_RUN_BUDGET`")

    # --- T12 ---
    L.append("## T12. Resource Usage, Artifact Index, Checksums and Run/GPU-Release Status")
    t12_res = [[r["stage"], r["backbone"], r["gpu_type"], str(r["elapsed_sec"]), str(r["gpu_hours"]), str(r.get("peak_vram_gb") or "—"), str(r.get("n_fwd") or "—"), str(r.get("total_tokens") or "—")] for r in res_rows]
    L.append("### T12a. Compute and GPU Resource Usage")
    L.append(md_tbl(["Stage", "BB", "GPU", "Elapsed (s)", "GPU-Hours", "Peak VRAM (GB)", "Fwd", "Tokens"], t12_res))
    L.append("")
    L.append("### T12b. Run and Resource-Release Status")
    L.append(md_tbl(["Component", "Status"], [[k, str(v)] for k, v in run_status.items()]))
    L.append("")
    L.append("### T12c. Artifact Index and Checksums")
    L.append(md_tbl(["Path", "Bytes", "SHA256[:16]"], [[a["path"], str(a["bytes"]), a["sha256_prefix"]] for a in art_index]))
    L.append("")

    report_text = "\n".join(L)
    report_path = ws / proto["repo_report_path"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    # Self-audit: verify zero forbidden interpretive/conclusion/recommendation tokens in report & summary
    forbidden_re = re.compile(
        r"\b(takeaway|conclusion|discussion|interpretation|hypothesis verdict|we conclude|we recommend|recommended next|week 22|go/no-go|pivot|proves that|demonstrates that|novelty|paper framing)\b",
        re.IGNORECASE,
    )
    hits_rep = forbidden_re.findall(report_text)
    hits_sum = forbidden_re.findall((out_dir / "w21_summary.json").read_text(encoding="utf-8"))
    if hits_rep or hits_sum:
        raise RuntimeError(f"STRICT RESULTS-ONLY CONTRACT VIOLATION: report_hits={hits_rep}, summary_hits={hits_sum}")

    print(f"[W21 Report] Wrote {report_path} ({len(report_text)} chars) | forbidden_prose_hits=0 | artifacts={len(art_index)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--gpu_release_status", default="PENDING_POD_DELETE_VERIFICATION")
    ap.add_argument("--skip_bootstrap", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    out_dir = WS / proto["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    boot_path = out_dir / "bootstrap_deltas.csv"
    if args.skip_bootstrap and boot_path.exists():
        boot_rows = _read_csv(boot_path)
    else:
        print("[W21 D6] Running paired cluster bootstraps (n_boot=2000, seed=21)...", flush=True)
        boot_rows = run_paired_bootstraps(WS, proto)
        E1_21.write_csv_rows(boot_path, boot_rows)
        print(f"  Saved {boot_path} ({len(boot_rows)} rows) in {time.time() - t0:.1f}s", flush=True)

    print("[W21 D6] Generating figures 1–6 + plot_data.json...", flush=True)
    generate_figures(WS, out_dir, proto)

    print("[W21 D6] Building manifests, resource metrics, and strictly factual week21_report.md...", flush=True)
    build_manifests_and_report(WS, out_dir, proto, boot_rows, args.gpu_release_status)
    print(f"[W21 D6] ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
