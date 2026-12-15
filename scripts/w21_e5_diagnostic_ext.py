"""Week 21 Optional E5 — Minimal Native-Feature-Preserving Diagnostic Controls (Residual Projection & Score Fusion).

Diagnostic controls only (no loss or architecture search; all coefficients selected strictly on train/val):
  1. Fixed residual identity-preserving projection (gamma in {0.0, 0.1, 0.25, 0.5, 1.0}, rank=8, W & A) on REG & U-DOC.
  2. Raw-cosine + F3 score fusion s = (1 - beta) * s_cos_raw + beta * s_f3 across fixed beta in {0.0, 0.25, 0.5, 0.75, 1.0}
     plus inner-val-selected beta_val (never fitted on test!) on REG, SIZE, and U-DOC.

Runs per-backbone in parallel (B1 on cuda:0, B2 on cuda:1), then --merge writes:
  - reports/week21_data/e5_extension_metrics.csv

Usage:
  python -u scripts/w21_e5_diagnostic_ext.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_e5_diagnostic_ext.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w21_e5_diagnostic_ext.py --protocol configs/w21_protocol.yaml --merge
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
import torch.nn as nn
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e3_e4_structured as E34_19  # noqa: E402
import w20_common as C20  # noqa: E402
import w21_common as C21  # noqa: E402
import w21_e1_bottleneck as E1_21  # noqa: E402
import w21_e2_generalization as E2_21  # noqa: E402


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
        rows = []
        for bkey in ("B1", "B2"):
            sp = shard_dir / f"e5_{bkey}.json"
            if sp.exists():
                rows.extend(json.loads(sp.read_text(encoding="utf-8")).get("rows", []))
        E1_21.write_csv_rows(out_dir / "e5_extension_metrics.csv", rows)
        print(f"[W21 E5 Merge] Wrote e5_extension_metrics.csv ({len(rows)} rows)", flush=True)
        return

    assert args.backbone in ("B1", "B2")
    t0 = time.time()
    bkey = args.backbone
    prim_l = int(proto["backbones"][bkey]["primary_layer"])
    seeds = proto["seeds"]
    opt_cfg = proto["optimization"]
    gammas = proto["e5_extensions"]["residual_gammas"]
    betas = proto["e5_extensions"]["fusion_betas"]
    pred_dir = WS / proto["runs_dir"] / "predictions" / "e5"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    all_rows: list[dict] = []

    for dname in ("quasileak", "privasis"):
        pack = E1_21.load_dataset_splits(WS, proto, bkey, dname, prim_l)
        regimes, _ = E2_21.build_transfer_folds(dname, pack, proto)
        H_n0, S_all, Act, Msk, Gapp, sc_ids = pack["H_n0"], pack["S_all"], pack["Act"], pack["Msk"], pack["Gapp"], pack["scope_ids"]
        meta, ev_i = pack["meta"], pack["eval_indices"]
        N_ev, M = pack["eval_len"], Msk.shape[1]
        n_half = N_ev // 2
        D = H_n0.shape[1]

        # ---------------- Part 1: Fixed Residual Identity-Preserving Projection (REG & U-DOC) ----------------
        for reg_name in ("REG", "U-DOC"):
            flist = regimes[reg_name]
            for sup in ("W", "A"):
                for gamma in gammas:
                    oof_p = np.zeros(N_ev, dtype=np.float64)
                    oof_rel = np.zeros((N_ev, M), dtype=np.float32)
                    thrs_f = []
                    fold_aucs = []
                    for fspec in flist:
                        tr_i, va_i, te_i = fspec["tr_i"], fspec["va_i"], fspec["te_i"]
                        y_tr = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
                        y_va = np.array([meta[int(i)]["label"] for i in va_i], dtype=int)
                        run_sds = [seeds[0]] if gamma == 0.0 else seeds
                        res = E1_21._train_custom_readout(
                            lambda _sd, g=gamma: C21.ResidualIdentityGatedReadout(D, rank=8, gamma=g),
                            H_n0[tr_i], S_all[tr_i], Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                            H_n0[va_i], S_all[va_i], Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                            H_n0[te_i], S_all[te_i], Act[te_i], Msk[te_i],
                            sup, run_sds, opt_cfg, args.device,
                            frozen_proj=(gamma == 0.0),
                        )
                        fmet = E2_21._eval_fold_output(dname, fspec, res["probs"], res["thrs"], res["rel_logits"], Gapp, Msk)
                        if fmet.get("auroc") is not None:
                            fold_aucs.append(float(fmet["auroc"]))
                        pos_h = fspec["oof_te_o_pos"] if dname == "quasileak" else fspec["oof_u_pos"]
                        idx2 = np.concatenate([pos_h, n_half + pos_h])
                        oof_p[idx2] = np.mean(np.stack(res["probs"], axis=0), axis=0)
                        oof_rel[idx2] = np.mean(np.stack(res["rel_logits"], axis=0), axis=0)
                        thrs_f.append(float(np.median(res["thrs"])))

                    thr_p = float(np.median(thrs_f))
                    pmet = E1_21.eval_panel_metrics(dname, [oof_p], [thr_p], pack["eval_meta_pack"], [oof_rel], Gapp[ev_i], Msk[ev_i])
                    if gamma in (0.0, 0.25, 1.0):
                        E1_21.save_pred_npz(pred_dir, f"{bkey}__{dname}__e5_resid_{reg_name}_{sup}_g{gamma}", oof_p, thr_p, oof_rel)
                    all_rows.append({
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "control_family": "residual_identity_proj", "regime": reg_name,
                        "base_f3": "NA", "supervision": sup, "coeff_name": "gamma", "coeff_val": float(gamma),
                        "val_selected_coeff": None,
                        "fold_auroc_mean": round(float(np.mean(fold_aucs)), 6) if fold_aucs else None,
                        "fold_auroc_sd": round(float(np.std(fold_aucs, ddof=0)), 6) if len(fold_aucs) > 1 else 0.0,
                        **pmet,
                    })

        # ---------------- Part 2: Raw-Cosine + Learned-F3 Late Score Fusion (REG & U-DOC) ----------------
        # Compute fold-level val & test probabilities for R1_cos_raw and F3_full_A / F3_256_sep_A strictly inside each fold!
        for reg_name in ("REG", "U-DOC"):
            flist = regimes[reg_name]
            for f3_tag in ("F3_256_sep_A", "F3_full_A"):
                fold_cache = []
                for fspec in flist:
                    tr_i, va_i, te_i = fspec["tr_i"], fspec["va_i"], fspec["te_i"]
                    y_tr = np.array([meta[int(i)]["label"] for i in tr_i], dtype=int)
                    y_va = np.array([meta[int(i)]["label"] for i in va_i], dtype=int)
                    # Raw cosine val & test
                    str_c, _ = C21.compute_cosine_matrix(H_n0[tr_i], S_all[tr_i], Msk[tr_i])
                    sva_c, _ = C21.compute_cosine_matrix(H_n0[va_i], S_all[va_i], Msk[va_i])
                    ste_c, _ = C21.compute_cosine_matrix(H_n0[te_i], S_all[te_i], Msk[te_i])
                    tb, _, _ = C21.fit_scalar_temp_on_train_val(str_c, Act[tr_i], Msk[tr_i], y_tr, sva_c, Act[va_i], Msk[va_i], y_va, device=args.device)
                    pva_cos, _, _, _ = C21.aggregate_similarity_to_probs(sva_c, Act[va_i], Msk[va_i], temp=tb)
                    pte_cos, _, _, rl_cos = C21.aggregate_similarity_to_probs(ste_c, Act[te_i], Msk[te_i], temp=tb)

                    # F3 val & test
                    pm, kr = ("pca", 256) if "256" in f3_tag else ("full", None)
                    ph = C19.FlexibleProjector(pm, kr, seed=21 + fspec["fold"]).fit(H_n0[tr_i])
                    ps = C19.FlexibleProjector(pm, kr, seed=21 + fspec["fold"]).fit(C20.dedup_rows_fast(S_all[tr_i][Msk[tr_i]], sc_ids[tr_i][Msk[tr_i]]), dedup=False)
                    Htr_p, Hva_p, Hte_p = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
                    Str_p, Sva_p, Ste_p = E34_19.project_3d(ps, S_all[tr_i], Msk[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk[te_i])
                    d_h, d_k = Htr_p.shape[1], Str_p.shape[2]
                    class _F3W(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.core = C19.FactorizedRelevanceF3(d_h, d_k, rank=8, mode="learned")
                        def forward_with_details(self, h, k_r, a, m):
                            pr, s, al, rl = self.core.forward_with_details(h, k_r, a, m)
                            return pr, s, al, rl, self.core.U_h(h), self.core.U_k(k_r)
                    # Evaluate on BOTH va and te by concatenating va+te cleanly!
                    H_vt = np.concatenate([Hva_p, Hte_p], axis=0)
                    S_vt = np.concatenate([Sva_p, Ste_p], axis=0)
                    A_vt = np.concatenate([Act[va_i], Act[te_i]], axis=0)
                    M_vt = np.concatenate([Msk[va_i], Msk[te_i]], axis=0)
                    res_f3 = E1_21._train_custom_readout(lambda _sd: _F3W(), Htr_p, Str_p, Act[tr_i], Msk[tr_i], Gapp[tr_i], y_tr,
                                                         Hva_p, Sva_p, Act[va_i], Msk[va_i], Gapp[va_i], y_va,
                                                         H_vt, S_vt, A_vt, M_vt, "A", seeds, opt_cfg, args.device)
                    p_vt = np.mean(np.stack(res_f3["probs"], axis=0), axis=0)
                    rl_vt = np.mean(np.stack(res_f3["rel_logits"], axis=0), axis=0)
                    n_va = len(va_i)
                    fold_cache.append({
                        "fspec": fspec, "y_va": y_va,
                        "pva_cos": pva_cos, "pte_cos": pte_cos, "rl_cos": rl_cos,
                        "pva_f3": p_vt[:n_va], "pte_f3": p_vt[n_va:], "rl_f3": rl_vt[n_va:],
                    })

                for beta_mode in list(betas) + ["val_selected"]:
                    oof_p = np.zeros(N_ev, dtype=np.float64)
                    thrs_f, fold_aucs, chosen_betas = [], [], []
                    for fc in fold_cache:
                        if beta_mode == "val_selected":
                            best_b, best_f1, best_thr = 0.5, -1.0, 0.5
                            for bc in betas:
                                pva_m = (1.0 - bc) * fc["pva_cos"] + bc * fc["pva_f3"]
                                t_c, vf1 = C18.select_threshold_macro_f1(fc["y_va"], pva_m)
                                if vf1 > best_f1 + 1e-6:
                                    best_f1, best_b, best_thr = vf1, float(bc), float(t_c)
                            b_use, thr_use = best_b, best_thr
                        else:
                            b_use = float(beta_mode)
                            pva_m = (1.0 - b_use) * fc["pva_cos"] + b_use * fc["pva_f3"]
                            thr_use, _ = C18.select_threshold_macro_f1(fc["y_va"], pva_m)
                        chosen_betas.append(b_use)
                        pte_m = (1.0 - b_use) * fc["pte_cos"] + b_use * fc["pte_f3"]
                        fmet = E2_21._eval_fold_output(dname, fc["fspec"], [pte_m], [thr_use], None, Gapp, Msk)
                        if fmet.get("auroc") is not None:
                            fold_aucs.append(float(fmet["auroc"]))
                        pos_h = fc["fspec"]["oof_te_o_pos"] if dname == "quasileak" else fc["fspec"]["oof_u_pos"]
                        idx2 = np.concatenate([pos_h, n_half + pos_h])
                        oof_p[idx2] = pte_m
                        thrs_f.append(float(thr_use))

                    thr_p = float(np.median(thrs_f))
                    pmet = E1_21.eval_panel_metrics(dname, [oof_p], [thr_p], pack["eval_meta_pack"])
                    if beta_mode in (0.5, "val_selected"):
                        E1_21.save_pred_npz(pred_dir, f"{bkey}__{dname}__e5_fuse_{reg_name}_{f3_tag}_b{beta_mode}", oof_p, thr_p)
                    all_rows.append({
                        "backbone": bkey, "dataset": dname, "layer": prim_l,
                        "control_family": "late_score_fusion", "regime": reg_name,
                        "base_f3": f3_tag, "supervision": "A", "coeff_name": "beta",
                        "coeff_val": str(beta_mode),
                        "val_selected_coeff": round(float(np.mean(chosen_betas)), 4),
                        "fold_auroc_mean": round(float(np.mean(fold_aucs)), 6) if fold_aucs else None,
                        "fold_auroc_sd": round(float(np.std(fold_aucs, ddof=0)), 6) if len(fold_aucs) > 1 else 0.0,
                        **pmet,
                    })

        print(f"  [E5/{bkey}/{dname}] Completed residual & fusion controls.", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C21.write_json(shard_dir / f"e5_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb, "rows": all_rows,
    })
    print(f"[W21 E5/{bkey}] DONE in {elapsed}s | peak_mem={peak_gb} GB | rows={len(all_rows)}", flush=True)


if __name__ == "__main__":
    main()
