"""Week 19 Step E1 — Matched Layer, Layout & Dimensional Compression Sweeps (Stages A, B, C).

Stage A: Native linear probes (N0, N1, N2, N3_ctx) x layers x {PCA-64, 128, 256, 512, full} + rand_orth {64, 256}.
Stage B: Candidate models (CTRL-CAT, G3, G9, CTRL-MLP) on N0+Q vs N1+Q at middle layers + W18 selected layers
         across k={64, 256, 512} + full-dimensional factorized G3 & CTRL-CAT (full-D G9 marked NOT_RUN_BUDGET).
Stage C: Partial compression ablation (h-only vs q-only compressed) + N3_ctx + Q matched panel.

Produces:
  native_dimension_metrics.csv
  candidate_dimension_metrics.csv
"""
from __future__ import annotations

import argparse
import json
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
import w18_fit_candidates as F18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402


def eval_quasileak_probs(
    seed_probs: list[np.ndarray],
    seed_thrs: list[float],
    te_mo: list[dict],
    te_mr: list[dict],
    n_boot: int = 2000,
    boot_seed: int = 19,
    do_boot: bool = True,
) -> dict[str, Any]:
    n_o = len(te_mo)
    y_all = np.array([m["label"] for m in te_mo] + [m["label"] for m in te_mr], dtype=int)
    arm_keys = [f"{m['doc_id']}__orig" for m in te_mo] + [f"{m['doc_id']}__reas" for m in te_mr]
    prof_o = [C19.profile_id(m["doc_id"]) for m in te_mo]

    p1s, pms, wps = [], [], []
    for p, thr in zip(seed_probs, seed_thrs):
        p1s.append(C18.compute_p1_metrics(y_all, p, thr))
        pms.append(C18.compute_quasileak_paired_metrics(te_mo, p[:n_o], te_mr, p[n_o:], thr))
        wps.append(C19.compute_within_policy_auroc(arm_keys, y_all, p))

    def agg(lst, k):
        vs = [x[k] for x in lst if x.get(k) is not None]
        if not vs:
            return None, None
        return float(np.mean(vs)), (float(np.std(vs, ddof=0)) if len(vs) > 1 else 0.0)

    out: dict[str, Any] = {}
    for k in ("auroc", "auprc", "macro_f1", "protect_recall", "permit_recall"):
        out[k], out[f"{k}_sd"] = agg(p1s, k)
    out["within_policy_auroc"], out["within_policy_auroc_sd"] = agg(wps, "within_policy_auroc_macro")
    for k, ok in [("paired_flip_acc", "paired_flip"), ("joint_flip_selectivity", "joint_flip_sel"), ("unaffected_stability", "stability"), ("unaffected_both_correct", "unaffected_both_correct"), ("nh_delta_pp", "nh_delta_pp"), ("np_delta_pp", "np_delta_pp")]:
        out[ok], out[f"{ok}_sd"] = agg(pms, k)
    out["paraphrase_flip"] = None
    out["paraphrase_both_correct"] = None
    out["n"] = int(len(y_all))
    out["seed_count"] = len(seed_probs)

    # Separate ensemble point estimate + 95% profile-cluster bootstrap CI (Section 8 statistics correction!)
    p_ens = np.mean(np.stack(seed_probs, axis=0), axis=0)
    thr_ens = float(np.mean(seed_thrs))
    if do_boot:
        yo_a = np.array([m["label"] for m in te_mo], dtype=int)
        yr_a = np.array([m["label"] for m in te_mr], dtype=int)
        chg_a = yo_a != yr_a
        unc_a = ~chg_a
        po_e, pr_e = p_ens[:n_o], p_ens[n_o:]
        bc_e = ((po_e >= thr_ens).astype(int) == yo_a) & ((pr_e >= thr_ens).astype(int) == yr_a)
        def bfn(idx_o):
            yb = np.concatenate([yo_a[idx_o], yr_a[idx_o]])
            p1b = C18.compute_p1_metrics(yb, np.concatenate([po_e[idx_o], pr_e[idx_o]]), thr_ens, compute_auprc=False)
            cm, um = chg_a[idx_o], unc_a[idx_o]
            return {
                "auroc": p1b["auroc"],
                "macro_f1": p1b["macro_f1"],
                "paired_flip": float(np.mean(bc_e[idx_o][cm])) if np.any(cm) else None,
                "unaffected_both_correct": float(np.mean(bc_e[idx_o][um])) if np.any(um) else None,
            }
        bs = C19.paired_cluster_bootstrap_ci(prof_o, bfn, n_boot=n_boot, seed=boot_seed)
        for k in ("auroc", "macro_f1", "paired_flip", "unaffected_both_correct"):
            out[f"ens_{k}"] = bs[k]["point"]
            out[f"ens_{k}_ci_lo"] = bs[k]["ci_lo"]
            out[f"ens_{k}_ci_hi"] = bs[k]["ci_hi"]
    return out


def eval_privasis_probs(
    seed_probs: list[np.ndarray],
    seed_thrs: list[float],
    mb: list[dict],
    n_boot: int = 2000,
    boot_seed: int = 19,
    do_boot: bool = True,
) -> dict[str, Any]:
    n_u = len(mb)
    y_u = np.array([m["label"] for m in mb], dtype=int)
    arm_keys = [f"{m['doc_id']}__base" for m in mb]
    dids = [m["doc_id"] for m in mb]

    p1s, p3s, wps = [], [], []
    for p_all, thr in zip(seed_probs, seed_thrs):
        pb, ps = p_all[:n_u], p_all[n_u:]
        p1s.append(C18.compute_p1_metrics(y_u, pb, thr))
        p3s.append(C18.compute_privasis_paraphrase_metrics(y_u, pb, ps, thr))
        wps.append(C19.compute_within_policy_auroc(arm_keys, y_u, pb))

    def agg(lst, k):
        vs = [x[k] for x in lst if x.get(k) is not None]
        if not vs:
            return None, None
        return float(np.mean(vs)), (float(np.std(vs, ddof=0)) if len(vs) > 1 else 0.0)

    out: dict[str, Any] = {}
    for k in ("auroc", "auprc", "macro_f1", "protect_recall", "permit_recall"):
        out[k], out[f"{k}_sd"] = agg(p1s, k)
    out["within_policy_auroc"], out["within_policy_auroc_sd"] = agg(wps, "within_policy_auroc_macro")
    out["paired_flip"] = None
    out["joint_flip_sel"] = None
    out["stability"] = None
    out["unaffected_both_correct"] = None
    out["paraphrase_flip"], out["paraphrase_flip_sd"] = agg(p3s, "paraphrase_flip_rate")
    out["paraphrase_both_correct"], out["paraphrase_both_correct_sd"] = agg(p3s, "paraphrase_both_correct")
    out["n"] = int(n_u)
    out["seed_count"] = len(seed_probs)

    p_ens = np.mean(np.stack(seed_probs, axis=0), axis=0)
    thr_ens = float(np.mean(seed_thrs))
    if do_boot:
        def bfn(idx):
            pb, ps = p_ens[:n_u][idx], p_ens[n_u:][idx]
            p1b = C18.compute_p1_metrics(y_u[idx], pb, thr_ens, compute_auprc=False)
            p3b = C18.compute_privasis_paraphrase_metrics(y_u[idx], pb, ps, thr_ens)
            return {
                "auroc": p1b["auroc"],
                "macro_f1": p1b["macro_f1"],
                "paraphrase_flip": p3b["paraphrase_flip_rate"],
                "paraphrase_both_correct": p3b["paraphrase_both_correct"],
            }
        bs = C19.paired_cluster_bootstrap_ci(dids, bfn, n_boot=n_boot, seed=boot_seed)
        for k in ("auroc", "macro_f1", "paraphrase_flip", "paraphrase_both_correct"):
            out[f"ens_{k}"] = bs[k]["point"]
            out[f"ens_{k}_ci_lo"] = bs[k]["ci_lo"]
            out[f"ens_{k}_ci_hi"] = bs[k]["ci_hi"]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Stage A: Native Linear Probes Across Layers x Layouts x {PCA-64, 128, 256, 512, full, rand_orth-64/256}
# ----------------------------------------------------------------------------------------------------------------
def run_stage_a(bkey: str, manifest: dict, ws: Path, device: str) -> list[dict]:
    rows = []
    bcfg = manifest["backbones"][bkey]
    layers = bcfg["e1_layers_1idx"]
    mid_layers = set(bcfg["middle_layers_1idx"])
    c_grid = manifest["e1_compression"]["logreg_c_grid"]

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        ext_layers = pt["extracted_layers"]
        probe_layers = pt["probe_layers_1idx"]

        if dname == "quasileak":
            tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
        else:
            idx_b, idx_s, mb, ms = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            y_u = np.array([m["label"] for m in mb], dtype=int)
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            n_u = len(mb)

        for layout in ("N0", "N1", "N2", "N3_ctx"):
            for li in layers:
                if li not in ext_layers:
                    continue
                k_ext = ext_layers.index(li)
                if layout == "N3_ctx":
                    if li not in probe_layers:
                        continue
                    k_p = probe_layers.index(li)
                    X_all = np.concatenate([pt["N2"][:, k_ext, :].float().numpy(), pt["N3_pol_ctx"][:, k_p, :].float().numpy()], axis=1)
                else:
                    X_all = pt[layout][:, k_ext, :].float().numpy()

                dim_specs = [("pca", 64), ("pca", 128), ("pca", 256), ("pca", 512), ("full", None)]
                if li in mid_layers and layout in ("N0", "N1", "N3_ctx"):
                    dim_specs.extend([("rand_orth", 64), ("rand_orth", 256)])

                per_lay_res = {}
                for pmode, k_req in dim_specs:
                    if dname == "quasileak":
                        proj = C19.FlexibleProjector(mode=pmode, k=k_req, seed=19, post_standardize=True).fit(X_all[tr_i])
                        Xtr, Xva, Xte = proj.transform(X_all[tr_i]), proj.transform(X_all[va_i]), proj.transform(X_all[te_i])
                        _, p_te, thr, info = C19.fit_predict_logreg_gpu(Xtr, y_tr, Xva, y_va, Xte, c_grid, device=device)
                        res = eval_quasileak_probs([p_te], [thr], te_mo, te_mr, do_boot=False)
                        exp_var = proj.explained_var_ratio
                        k_act = proj.d_out
                        n_params = info["n_params"]
                    else:
                        oof_p = np.zeros(2 * n_u, dtype=np.float64)
                        fold_thrs, exp_vars = [], []
                        k_act = 0
                        n_params = 0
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
                            proj = C19.FlexibleProjector(mode=pmode, k=k_req, seed=19 + f, post_standardize=True).fit(X_all[tri])
                            _, p_te_f, thr_f, info_f = C19.fit_predict_logreg_gpu(proj.transform(X_all[tri]), ytr_f, proj.transform(X_all[vai]), yva_f, proj.transform(X_all[tei]), c_grid, device=device)
                            ntf = int(te_m.sum())
                            oof_p[:n_u][te_m] = p_te_f[:ntf]
                            oof_p[n_u:][te_m] = p_te_f[ntf:]
                            fold_thrs.append(thr_f)
                            exp_vars.append(proj.explained_var_ratio)
                            k_act = proj.d_out
                            n_params = info_f["n_params"]
                        res = eval_privasis_probs([oof_p], [float(np.median(fold_thrs))], mb, do_boot=False)
                        exp_var = float(np.mean(exp_vars))

                    row = {
                        "backbone": bkey, "dataset": dname, "layout": layout, "layer": li,
                        "raw_dim": int(X_all.shape[1]), "proj_type": pmode, "k_requested": str(k_req) if k_req else "full",
                        "k_actual": int(k_act), "explained_var": round(exp_var, 6) if exp_var is not None else None,
                        "params": n_params, **res,
                    }
                    per_lay_res[(pmode, k_req)] = row
                    rows.append(row)

                # Annotate deltas relative to full and relative to pca_64 on identical units
                full_auc = per_lay_res[("full", None)]["auroc"]
                p64_auc = per_lay_res[("pca", 64)]["auroc"]
                for r in per_lay_res.values():
                    r["delta_auroc_vs_full"] = (r["auroc"] - full_auc) if (r["auroc"] is not None and full_auc is not None) else None
                    r["delta_auroc_vs_pca64"] = (r["auroc"] - p64_auc) if (r["auroc"] is not None and p64_auc is not None) else None
        print(f"  [E1 Stage A/{bkey}/{dname}] done ({len(rows)} rows)", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Stage B & Stage C: Candidate Compression (N0+Q vs N1+Q, k=64/256/512/full) & Partial Compression Ablation
# ----------------------------------------------------------------------------------------------------------------
def fit_eval_cand_fixed(
    model_name: str,
    Htr, Qtr, y_tr, Hva, Qva, y_va, Hte, Qte,
    seeds: list[int], opt_cfg: dict, device: str, **mk,
) -> tuple[list[np.ndarray], list[float], int]:
    d_h, d_q = Htr.shape[1], Qtr.shape[1]
    if model_name == "CTRL-CAT":
        Xtr = np.concatenate([Htr, Qtr], axis=1)
        Xva = np.concatenate([Hva, Qva], axis=1)
        Xte = np.concatenate([Hte, Qte], axis=1)
        _, p_te, thr, info = C19.fit_predict_logreg_gpu(Xtr, y_tr, Xva, y_va, Xte, [1e-3, 1e-2, 1e-1, 1.0, 10.0], device=device)
        return [p_te], [thr], info["n_params"]

    # For models supporting distinct d_h != d_q (G3 in Stage C partial ablation!), use custom G3 if d_h != d_q
    s_probs, s_thrs = [], []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        dev = torch.device(device)
        if model_name == "G3" and d_h != d_q:
            r = min(int(mk.get("rank", 8)), d_h, d_q)
            class G3Asym(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.U_raw = torch.nn.Parameter(torch.randn(d_h, r) * (1.0 / np.sqrt(d_h)))
                    self.w_q = torch.nn.Linear(d_q, r)
                    self.b_q = torch.nn.Linear(d_q, 1)
                def forward(self, h, q):
                    U, _ = torch.linalg.qr(self.U_raw, mode="reduced")
                    return ((self.w_q(q) * (h @ U)).sum(dim=-1) + self.b_q(q).squeeze(-1))
            mod = G3Asym().to(dev)
        else:
            mod = C18.make_candidate_model(model_name, d_h, **mk).to(dev)
        n_params = C18.count_params(mod)

        n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
        opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))

        htr_t, qtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Qtr).to(dev)
        ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
        hva_t, qva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Qva).to(dev)
        hte_t, qte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Qte).to(dev)

        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        bs = int(opt_cfg["batch_size"])
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = rng.permutation(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(mod(htr_t[idx], qtr_t[idx]), ytr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            mod.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(mod(hva_t, qva_t)).cpu().numpy()
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st is not None:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            p_te = torch.sigmoid(mod(hte_t, qte_t)).cpu().numpy()
        s_probs.append(p_te)
        s_thrs.append(best_thr)
    return s_probs, s_thrs, n_params


def run_stage_b_and_c(bkey: str, manifest: dict, ws: Path, device: str) -> list[dict]:
    rows = []
    bcfg = manifest["backbones"][bkey]
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    n_boot = int(manifest["bootstrap_resamples"])
    boot_seed = int(manifest["bootstrap_seed"])
    prim_mid = int(bcfg["primary_middle_layer"])

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        ext_layers = pt["extracted_layers"]
        probe_layers = pt["probe_layers_1idx"]
        q_idx_all = pt["q_indices"].numpy()
        Q_table = pt["Q"].float().numpy()

        # Layers: fixed middle layers + exact W18 E2 selected layer for this (backbone, dataset)
        target_layers = sorted(set(bcfg["middle_layers_1idx"] + [bcfg["w18_selected_layers"][dname]]))

        if dname == "quasileak":
            tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            model_specs = [
                ("CTRL-CAT", {}),
                ("G3", {"rank": 8}),
                ("G9", {"rank": 8}),
                ("G9", {"rank": 16}),
                ("CTRL-MLP", {"hidden": 128}),
            ]
        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            q_2arm = q_idx_all[idx_2arm]
            n_u = len(mb)
            model_specs = [
                ("CTRL-CAT", {}),
                ("G3", {"rank": 1}),
                ("G3", {"rank": 8}),
                ("G9", {"rank": 8}),
                ("CTRL-MLP", {"hidden": 128}),
            ]

        for li in target_layers:
            k_ext = ext_layers.index(li)
            Q_lay = Q_table[:, k_ext, :]
            for h_key in ("N0", "N1"):
                H_lay = pt[h_key][:, k_ext, :].float().numpy()
                k_list = [64, 256, 512]
                if li == prim_mid:
                    k_list.append("full")

                for k_spec in k_list:
                    pmode = "full" if k_spec == "full" else "pca"
                    k_num = None if k_spec == "full" else int(k_spec)

                    # Pre-fit projectors once per (layer, h_key, k_spec) to avoid 5x redundant SVDs
                    if dname == "quasileak":
                        ph_base = C19.FlexibleProjector(pmode, k_num, seed=19).fit(H_lay[tr_i])
                        pq_base = C19.FlexibleProjector(pmode, k_num, seed=19).fit(Q_lay[q_idx_all[tr_i]], dedup=True)
                        Htr_b, Hva_b, Hte_b = ph_base.transform(H_lay[tr_i]), ph_base.transform(H_lay[va_i]), ph_base.transform(H_lay[te_i])
                        Qtr_b, Qva_b, Qte_b = pq_base.transform(Q_lay[q_idx_all[tr_i]]), pq_base.transform(Q_lay[q_idx_all[va_i]]), pq_base.transform(Q_lay[q_idx_all[te_i]])
                    else:
                        fold_cache = []
                        for f in range(5):
                            va_f = (f + 1) % 5
                            te_m = folds_2 == f
                            va_m = folds_2 == va_f
                            tr_m = (~te_m) & (~va_m)
                            ph_f = C19.FlexibleProjector(pmode, k_num, seed=19 + f).fit(H_lay[idx_2arm[tr_m]])
                            pq_f = C19.FlexibleProjector(pmode, k_num, seed=19 + f).fit(Q_lay[q_2arm[tr_m]], dedup=True)
                            fold_cache.append((
                                tr_m, va_m, te_m, ph_f, pq_f,
                                ph_f.transform(H_lay[idx_2arm[tr_m]]), ph_f.transform(H_lay[idx_2arm[va_m]]), ph_f.transform(H_lay[idx_2arm[te_m]]),
                                pq_f.transform(Q_lay[q_2arm[tr_m]]), pq_f.transform(Q_lay[q_2arm[va_m]]), pq_f.transform(Q_lay[q_2arm[te_m]]),
                            ))

                    for mname, mk in model_specs:
                        # Skip full-D dense models that exceed parameter budget (mark NOT_RUN_BUDGET per §3.1)
                        if k_spec == "full" and mname in ("G9", "CTRL-MLP"):
                            rows.append({
                                "backbone": bkey, "dataset": dname, "stage": "E1_StageB",
                                "layout": f"{h_key}_plus_Q", "layer": li, "k_h": "full", "k_q": "full",
                                "model": mname, "rank_or_width": mk.get("rank") or mk.get("hidden") or "full",
                                "status": "NOT_RUN_BUDGET", "note": "Dense d*d exceeds 100k budget; not substituted with PCA",
                            })
                            continue
                        # Skip G9 rank 16 on non-primary layers at k=512 to stay focused; keep r=8 everywhere
                        if mname == "G9" and mk.get("rank") == 16 and k_spec == 512:
                            continue

                        if dname == "quasileak":
                            Htr_m, Hva_m, Hte_m = Htr_b, Hva_b, Hte_b
                            Qtr_m, Qva_m, Qte_m = Qtr_b, Qva_b, Qte_b
                            kh_act, kq_act = ph_base.d_out, pq_base.d_out
                            if mname in ("G9", "CTRL-MLP") and kh_act != kq_act:
                                km = min(kh_act, kq_act)
                                Htr_m, Hva_m, Hte_m = Htr_b[:, :km], Hva_b[:, :km], Hte_b[:, :km]
                                Qtr_m, Qva_m, Qte_m = Qtr_b[:, :km], Qva_b[:, :km], Qte_b[:, :km]
                                kh_act = kq_act = km
                            sp, st, npar = fit_eval_cand_fixed(
                                mname, Htr_m, Qtr_m, y_tr, Hva_m, Qva_m, y_va, Hte_m, Qte_m,
                                seeds, opt_cfg, device, **mk,
                            )
                            metrics = eval_quasileak_probs(sp, st, te_mo, te_mr, n_boot=n_boot, boot_seed=boot_seed, do_boot=(li == prim_mid))
                            ev_h, ev_q = ph_base.explained_var_ratio, pq_base.explained_var_ratio
                        else:
                            n_s = 1 if mname == "CTRL-CAT" else len(seeds)
                            oof_seeds = [np.zeros(2 * n_u, dtype=np.float64) for _ in range(n_s)]
                            thrs_by_s = [[] for _ in range(n_s)]
                            npar = 0
                            kh_act, kq_act = 0, 0
                            ev_hs, ev_qs = [], []
                            for (tr_m, va_m, te_m, ph_f, pq_f, Htr_f, Hva_f, Hte_f, Qtr_f, Qva_f, Qte_f) in fold_cache:
                                Htr_m, Hva_m, Hte_m = Htr_f, Hva_f, Hte_f
                                Qtr_m, Qva_m, Qte_m = Qtr_f, Qva_f, Qte_f
                                kh_f, kq_f = ph_f.d_out, pq_f.d_out
                                if mname in ("G9", "CTRL-MLP") and kh_f != kq_f:
                                    km = min(kh_f, kq_f)
                                    Htr_m, Hva_m, Hte_m = Htr_f[:, :km], Hva_f[:, :km], Hte_f[:, :km]
                                    Qtr_m, Qva_m, Qte_m = Qtr_f[:, :km], Qva_f[:, :km], Qte_f[:, :km]
                                    kh_f = kq_f = km
                                sp, st, npar = fit_eval_cand_fixed(
                                    mname, Htr_m, Qtr_m, y_2arm[tr_m], Hva_m, Qva_m, y_2arm[va_m], Hte_m, Qte_m,
                                    seeds, opt_cfg, device, **mk,
                                )
                                for si in range(n_s):
                                    oof_seeds[si][te_m] = sp[si]
                                    thrs_by_s[si].append(st[si])
                                kh_act, kq_act = kh_f, kq_f
                                ev_hs.append(ph_f.explained_var_ratio)
                                ev_qs.append(pq_f.explained_var_ratio)
                            med_thrs = [float(np.median(tl)) for tl in thrs_by_s]
                            metrics = eval_privasis_probs(oof_seeds, med_thrs, mb, n_boot=n_boot, boot_seed=boot_seed, do_boot=(li == prim_mid))
                            ev_h, ev_q = float(np.mean(ev_hs)), float(np.mean(ev_qs))

                        rows.append({
                            "backbone": bkey, "dataset": dname, "stage": "E1_StageB",
                            "layout": f"{h_key}_plus_Q", "layer": li,
                            "k_h": kh_act, "k_q": kq_act, "k_spec": str(k_spec),
                            "exp_var_h": round(ev_h, 4) if ev_h is not None else None,
                            "exp_var_q": round(ev_q, 4) if ev_q is not None else None,
                            "model": mname, "rank_or_width": mk.get("rank") or mk.get("hidden") or "full",
                            "params": npar, "status": "COMPLETE", **metrics,
                        })

        # Stage C (optional): Partial projection ablation (h_only vs q_only compressed on G3 r=8) + N3_ctx + Q at prim_mid
        k_ext = ext_layers.index(prim_mid)
        k_p = probe_layers.index(prim_mid)
        H_n0 = pt["N0"][:, k_ext, :].float().numpy()
        H_n3 = np.concatenate([pt["N2"][:, k_ext, :].float().numpy(), pt["N3_pol_ctx"][:, k_p, :].float().numpy()], axis=1)
        Q_lay = Q_table[:, k_ext, :]

        stage_c_specs = [
            ("N0_plus_Q_partial", H_n0, 64, 256),
            ("N0_plus_Q_partial", H_n0, 256, 64),
            ("N3_ctx_plus_Q", H_n3, 64, 64),
            ("N3_ctx_plus_Q", H_n3, 256, 256),
        ]
        for sc_name, H_src, kh_req, kq_req in stage_c_specs:
            if dname == "quasileak":
                ph = C19.FlexibleProjector("pca", kh_req, seed=19).fit(H_src[tr_i])
                pq = C19.FlexibleProjector("pca", kq_req, seed=19).fit(Q_lay[q_idx_all[tr_i]], dedup=True)
                sp, st, npar = fit_eval_cand_fixed(
                    "G3",
                    ph.transform(H_src[tr_i]), pq.transform(Q_lay[q_idx_all[tr_i]]), y_tr,
                    ph.transform(H_src[va_i]), pq.transform(Q_lay[q_idx_all[va_i]]), y_va,
                    ph.transform(H_src[te_i]), pq.transform(Q_lay[q_idx_all[te_i]]),
                    seeds, opt_cfg, device, rank=8,
                )
                metrics = eval_quasileak_probs(sp, st, te_mo, te_mr, do_boot=False)
                kh_act, kq_act = ph.d_out, pq.d_out
            else:
                oof_seeds = [np.zeros(2 * n_u, dtype=np.float64) for _ in range(len(seeds))]
                thrs_by_s = [[] for _ in range(len(seeds))]
                npar = 0
                kh_act, kq_act = 0, 0
                for f in range(5):
                    va_f = (f + 1) % 5
                    te_m = folds_2 == f
                    va_m = folds_2 == va_f
                    tr_m = (~te_m) & (~va_m)
                    ph = C19.FlexibleProjector("pca", kh_req, seed=19 + f).fit(H_src[idx_2arm[tr_m]])
                    pq = C19.FlexibleProjector("pca", kq_req, seed=19 + f).fit(Q_lay[q_2arm[tr_m]], dedup=True)
                    sp, st, npar = fit_eval_cand_fixed(
                        "G3",
                        ph.transform(H_src[idx_2arm[tr_m]]), pq.transform(Q_lay[q_2arm[tr_m]]), y_2arm[tr_m],
                        ph.transform(H_src[idx_2arm[va_m]]), pq.transform(Q_lay[q_2arm[va_m]]), y_2arm[va_m],
                        ph.transform(H_src[idx_2arm[te_m]]), pq.transform(Q_lay[q_2arm[te_m]]),
                        seeds, opt_cfg, device, rank=8,
                    )
                    for si in range(len(seeds)):
                        oof_seeds[si][te_m] = sp[si]
                        thrs_by_s[si].append(st[si])
                    kh_act, kq_act = ph.d_out, pq.d_out
                metrics = eval_privasis_probs(oof_seeds, [float(np.median(tl)) for tl in thrs_by_s], mb, do_boot=False)

            rows.append({
                "backbone": bkey, "dataset": dname, "stage": "E1_StageC",
                "layout": sc_name, "layer": prim_mid, "k_h": kh_act, "k_q": kq_act, "k_spec": f"h{kh_req}_q{kq_req}",
                "model": "G3", "rank_or_width": 8, "params": npar, "status": "COMPLETE", **metrics,
            })
        print(f"  [E1 Stage B+C/{bkey}/{dname}] done ({len(rows)} rows)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w19_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (WS / manifest["repo_data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = args.device if torch.cuda.is_available() else "cpu"

    nat_rows, cand_rows = [], []
    for bk in [b.strip() for b in args.backbones.split(",") if b.strip()]:
        nat_rows.extend(run_stage_a(bk, manifest, WS, dev))
        cand_rows.extend(run_stage_b_and_c(bk, manifest, WS, dev))

    C19.write_csv(out_dir / "native_dimension_metrics.csv", nat_rows)
    C19.write_csv(out_dir / "candidate_dimension_metrics.csv", cand_rows)
    print(f"[W19 E1] COMPLETE in {time.time() - t0:.1f}s | native={len(nat_rows)} cand={len(cand_rows)}", flush=True)


if __name__ == "__main__":
    main()
