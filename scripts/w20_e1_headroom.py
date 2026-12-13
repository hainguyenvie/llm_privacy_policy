"""Week 20 Step E1 — Headroom Probing Before New Geometric Learning (Q0–Q6).

Probes two targets separately across B1 & B2, QuasiLeak & Privasis, regular & unseen-family splits,
and 3 depths (25%, primary middle, 85%):
  - Rule applicability: App AUROC, App AUPRC, Top-1, Recall@1, Recall@3, MRR
  - Disclosure decision: P1-P4 (AUROC, AUPRC, Macro-F1, WP-AUROC, PairedFlip/ParaBC, UnaffBC/ParaFlip)

Probes:
  Q0: Fixed cosine / Euclidean on original pooled N0+S (train-only scalar temp)
  Q1: Regularized logistic linear probe on N0, N1, NS-all (decision) & concat [N0; S] (additive pair control)
  Q2: Low-rank bilinear relevance probe (F3-type, r=8, k=256) in W (weak) & A (annotated)
  Q3: Parameter-matched nonlinear pair MLP (PairMLPRelevance) on N0+S (k=256) in W & A
  Q4: Width comparison k={64, 256, full} factored rank-8 bilinear on N0+S in W & A
  Q5: NS-all + independent S bilinear relevance probe (r=8, k=256) in W & A
  Q6: Token-level unit/scope probes (mean_ctrl, max_cos, tok_attn) at primary middle layer in W & A
  Controls: Q2_rand_proj (frozen random projector), Q2_perm_ctrl (train-label permutation)

Produces:
  reports/week20_data/headroom_probe_metrics.csv (per-backbone shards merged cleanly)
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


def build_multilayer_scope_tensors(
    dname: str, meta: list[dict], q_idx: np.ndarray, uniq_pols: list[str],
    ml_obj: dict, layer_idx_in_ml: int, src_docs: dict[str, dict],
) -> dict[str, Any]:
    """Build [N, M, D] scope vectors at a specific headroom layer + act_parsed, mask, gold_app."""
    parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
    parsed_pols = [parser(p) for p in uniq_pols]
    sc_to_id = ml_obj["scope_to_id"]
    vecs_lay = ml_obj["vecs"][:, layer_idx_in_ml, :].float().numpy()  # [S, D]
    D = vecs_lay.shape[1]
    inc_def = (dname == "privasis")
    def_vec = vecs_lay[sc_to_id[E34_19.DEFAULT_SCOPE_TEXT]]

    max_r = max(len(p["rules"]) for p in parsed_pols)
    M = max_r + (1 if inc_def else 0)
    N = len(meta)
    S_vecs = np.zeros((N, M, D), dtype=np.float32)
    act_parsed = np.zeros((N, M), dtype=np.float32)
    mask = np.zeros((N, M), dtype=bool)
    gold_app = np.zeros((N, M), dtype=np.float32)
    scope_text_ids = np.full((N, M), -1, dtype=np.int64)

    pz_val_map = {}
    if dname == "privasis":
        for did, doc in src_docs.items():
            for role in ("drop_attrs", "keep_attrs", "abstract_attrs"):
                for item in doc.get(role, []):
                    if isinstance(item, dict) and item.get("attr"):
                        pz_val_map[(did, item["attr"])] = str(item.get("value", "")).lower()

    for i, m in enumerate(meta):
        pid = int(q_idx[i])
        rules = parsed_pols[pid]["rules"]
        nr = len(rules)
        did, attr = m["doc_id"], m["attr"]
        attr_sp = attr.replace("_", " ").lower()
        val_str = pz_val_map.get((did, attr), "")
        matched = False
        for j, rl in enumerate(rules):
            sid = sc_to_id[rl["scope_text"]]
            S_vecs[i, j] = vecs_lay[sid]
            scope_text_ids[i, j] = sid
            act_parsed[i, j] = float(rl["action"])
            mask[i, j] = True
            scl = rl["scope_text"].lower()
            rtl = rl["rule_text"].lower()
            if dname == "quasileak":
                if scl == attr.lower():
                    gold_app[i, j] = 1.0
                    matched = True
            else:
                if (attr_sp and (attr_sp in scl or attr_sp in rtl)) or (len(val_str) >= 3 and val_str in rtl):
                    gold_app[i, j] = 1.0
                    matched = True
        if inc_def:
            S_vecs[i, nr] = def_vec
            scope_text_ids[i, nr] = sc_to_id[E34_19.DEFAULT_SCOPE_TEXT]
            act_parsed[i, nr] = -1.0
            mask[i, nr] = True
            if not matched:
                gold_app[i, nr] = 1.0

    return {
        "S_vecs": S_vecs, "act_parsed": act_parsed, "mask": mask, "gold_app": gold_app,
        "scope_text_ids": scope_text_ids, "M": M,
    }


def fit_eval_pair_probe(
    probe_kind: str,  # 'Q0_cos', 'Q0_euc', 'Q1_concat', 'Q2_bilinear', 'Q3_mlp', 'Q2_rand_proj'
    Htr, Str, Atr, Mtr, Gtr, y_tr,
    Hva, Sva, Ava, Mva, Gva, y_va,
    Hte, Ste, Ate, Mte,
    regime: str,  # 'W' or 'A'
    seeds: list[int], opt_cfg: dict, device: str, rank: int = 8,
    perm_labels: bool = False,
) -> dict[str, Any]:
    dev = torch.device(device)
    d_h, d_k = Htr.shape[1], Str.shape[2]
    htr_t, str_t, atr_t, mtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Str).to(dev), torch.from_numpy(Atr).to(dev), torch.from_numpy(Mtr).to(dev)
    hva_t, sva_t, ava_t, mva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(Ava).to(dev), torch.from_numpy(Mva).to(dev)
    hte_t, ste_t, ate_t, mte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Ste).to(dev), torch.from_numpy(Ate).to(dev), torch.from_numpy(Mte).to(dev)
    gtr_t = torch.from_numpy(Gtr.astype(np.float32)).to(dev)

    ytr_use = y_tr.copy()
    gtr_use = gtr_t.clone()
    if perm_labels:
        rng_p = np.random.default_rng(2020)
        ytr_use = rng_p.permutation(ytr_use)
        perm_idx = torch.from_numpy(rng_p.permutation(len(Gtr))).to(dev)
        gtr_use = gtr_t[perm_idx]

    ytr_t = torch.from_numpy(ytr_use.astype(np.float32)).to(dev)
    n_pos, n_neg = max(1, int(np.sum(ytr_use == 1))), max(1, int(np.sum(ytr_use == 0)))
    sw_t = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))
    bs = int(opt_cfg["batch_size"])

    run_seeds = [seeds[0]] if probe_kind.startswith("Q0_") else seeds
    s_probs, s_thrs, s_rel, s_tr_f1, s_va_f1 = [], [], [], [], []
    n_params = 0

    for sd in run_seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        if probe_kind == "Q0_cos":
            mod = C19.FactorizedRelevanceF3(d_h, d_k, rank=rank, mode="cosine").to(dev)
            lr, wd = 5e-2, 0.0
        elif probe_kind == "Q0_euc":
            class FixedEuc(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.temp = nn.Parameter(torch.tensor(1.0))
                def forward_with_details(self, h, k, a, m):
                    dm = min(h.shape[-1], k.shape[-1])
                    d2 = ((k[:, :, :dm] - h[:, None, :dm]) ** 2).sum(dim=-1) / math.sqrt(dm)
                    rl = -0.5 * d2 * self.temp.clamp(0.05, 50.0)
                    al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
                    al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
                    s = (al * a).sum(dim=-1)
                    return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl
            mod = FixedEuc().to(dev)
            lr, wd = 5e-2, 0.0
        elif probe_kind == "Q1_concat":
            class LinearConcatPair(nn.Module):
                def __init__(self, dh, dk):
                    super().__init__()
                    self.wh = nn.Linear(dh, 1, bias=False)
                    self.wk = nn.Linear(dk, 1, bias=True)
                def forward_with_details(self, h, k, a, m):
                    rl = self.wh(h) + self.wk(k).squeeze(-1)
                    al = F.softmax(rl.masked_fill(~m, -1e9), dim=-1) * m.float()
                    al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
                    s = (al * a).sum(dim=-1)
                    return ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5), s, al, rl
            mod = LinearConcatPair(d_h, d_k).to(dev)
            lr, wd = float(opt_cfg["fixed_lr"]), float(opt_cfg["fixed_wd"])
        elif probe_kind == "Q3_mlp":
            # Parameter-match to Q2_bilinear: Q2 has (d_h + d_k)*r + 2 params; PairMLP has (d_h + d_k)*H + 2*H + 1 -> H = r
            mod = C20.PairMLPRelevance(d_h, d_k, hidden=rank).to(dev)
            lr, wd = float(opt_cfg["fixed_lr"]), float(opt_cfg["fixed_wd"])
        elif probe_kind == "Q2_rand_proj":
            mod = C19.FactorizedRelevanceF3(d_h, d_k, rank=rank, mode="learned").to(dev)
            # Freeze U_h, U_k randomly; only tune scalar temp & b_R
            mod.U_h.weight.requires_grad_(False)
            mod.U_k.weight.requires_grad_(False)
            lr, wd = 5e-2, 0.0
        else:
            mod = C19.FactorizedRelevanceF3(d_h, d_k, rank=rank, mode="learned").to(dev)
            lr, wd = float(opt_cfg["fixed_lr"]), float(opt_cfg["fixed_wd"])

        n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = rng.permutation(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                prob, _, _, rel_l = mod.forward_with_details(htr_t[idx], str_t[idx], atr_t[idx], mtr_t[idx])
                loss_dec = (F.binary_cross_entropy(prob, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
                if regime == "A":
                    tgt = gtr_use[idx]
                    has_t = tgt.sum(dim=-1) > 0
                    if has_t.any():
                        tn = tgt[has_t] / tgt[has_t].sum(dim=-1, keepdim=True).clamp_min(1.0)
                        la = F.log_softmax(rel_l[has_t].masked_fill(~mtr_t[idx][has_t], -1e9), dim=-1)
                        loss_app = -(tn * la).sum(dim=-1).mean()
                        loss = loss_dec + loss_app
                    else:
                        loss = loss_dec
                else:
                    loss = loss_dec
                loss.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            mod.eval()
            with torch.no_grad():
                p_va, _, _, _ = mod.forward_with_details(hva_t, sva_t, ava_t, mva_t)
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va.cpu().numpy())
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            p_tr_e, _, _, _ = mod.forward_with_details(htr_t, str_t, atr_t, mtr_t)
            p_te, _, _, rel_te = mod.forward_with_details(hte_t, ste_t, ate_t, mte_t)
            tr_f1 = C18.compute_p1_metrics(ytr_use, p_tr_e.cpu().numpy(), best_thr, compute_auprc=False)["macro_f1"]
            s_tr_f1.append(tr_f1)
            s_va_f1.append(best_f1)
            s_probs.append(p_te.cpu().numpy())
            s_thrs.append(best_thr)
            s_rel.append(rel_te.cpu().numpy())

    return {
        "probs": s_probs, "thrs": s_thrs, "rel_logits": s_rel, "params": n_params,
        "train_macro_f1": float(np.mean(s_tr_f1)), "val_macro_f1": float(np.mean(s_va_f1)),
    }


def fit_eval_token_probe(
    mode: str,
    u_tr, um_tr, s_tr, sm_tr, a_tr, rm_tr, g_tr, y_tr,
    u_va, um_va, s_va, sm_va, a_va, rm_va, y_va,
    u_te, um_te, s_te, sm_te, a_te, rm_te,
    regime: str, seeds: list[int], opt_cfg: dict, device: str, rank: int = 8,
) -> dict[str, Any]:
    dev = torch.device(device)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    w_pos, w_neg = (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg)
    bs = 64  # compact batch size for 4D token tensors

    def eval_batched(mod, U, UM, S, SM, A, RM):
        ps, rs, ms, resids = [], [], [], []
        mod.eval()
        with torch.no_grad():
            for i in range(0, len(U), bs):
                rmt = torch.from_numpy(RM[i : i + bs]).to(dev)
                o = mod.forward_full(
                    torch.from_numpy(U[i : i + bs]).to(dev), torch.from_numpy(UM[i : i + bs]).to(dev),
                    torch.from_numpy(S[i : i + bs]).to(dev), torch.from_numpy(SM[i : i + bs]).to(dev),
                    torch.from_numpy(A[i : i + bs]).to(dev), rmt,
                )
                ps.append(o["prob"].cpu().numpy())
                rs.append(o["rel_logits"].cpu().numpy())
                if o.get("ot_mass") is not None and rmt.any():
                    ms.append(float(o["ot_mass"][rmt].mean().item()))
                    resids.append(float(o["ot_resid"][rmt].mean().item()))
        return np.concatenate(ps, axis=0), np.concatenate(rs, axis=0), (float(np.mean(ms)) if ms else None), (float(np.mean(resids)) if resids else None)

    s_probs, s_thrs, s_rel, s_va_f1, s_om, s_or = [], [], [], [], [], []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = C20.TokenAlignmentScorer(u_tr.shape[-1], s_tr.shape[-1], rank=rank, mode=mode).to(dev)
        n_params = C18.count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        for _ in range(min(30, int(opt_cfg["max_epochs"]))):
            mod.train()
            perm = rng.permutation(len(u_tr))
            for i in range(0, len(u_tr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                yt = torch.from_numpy(y_tr[idx].astype(np.float32)).to(dev)
                swt = torch.where(yt > 0.5, w_pos, w_neg)
                rmt = torch.from_numpy(rm_tr[idx]).to(dev)
                o = mod.forward_full(
                    torch.from_numpy(u_tr[idx]).to(dev), torch.from_numpy(um_tr[idx]).to(dev),
                    torch.from_numpy(s_tr[idx]).to(dev), torch.from_numpy(sm_tr[idx]).to(dev),
                    torch.from_numpy(a_tr[idx]).to(dev), rmt,
                )
                loss = (F.binary_cross_entropy(o["prob"], yt, reduction="none") * swt).mean()
                if regime == "A":
                    gt = torch.from_numpy(g_tr[idx].astype(np.float32)).to(dev)
                    ht = gt.sum(dim=-1) > 0
                    if ht.any():
                        tn = gt[ht] / gt[ht].sum(dim=-1, keepdim=True).clamp_min(1.0)
                        la = F.log_softmax(o["rel_logits"][ht].masked_fill(~rmt[ht], -1e9), dim=-1)
                        loss = loss - (tn * la).sum(dim=-1).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            p_va, _, _, _ = eval_batched(mod, u_va, um_va, s_va, sm_va, a_va, rm_va)
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st:
            mod.load_state_dict(best_st)
        p_te, r_te, om, ores = eval_batched(mod, u_te, um_te, s_te, sm_te, a_te, rm_te)
        s_probs.append(p_te); s_thrs.append(best_thr); s_rel.append(r_te); s_va_f1.append(best_f1)
        if om is not None:
            s_om.append(om); s_or.append(ores)

    return {
        "probs": s_probs, "thrs": s_thrs, "rel_logits": s_rel, "params": n_params, "val_macro_f1": float(np.mean(s_va_f1)),
        "ot_mass_mean": float(np.mean(s_om)) if s_om else None, "ot_resid_mean": float(np.mean(s_or)) if s_or else None,
    }


def run_e1_backbone(bkey: str, manifest: dict, ws: Path, device: str) -> list[dict]:
    rows: list[dict] = []
    bcfg = manifest["backbones"][bkey]
    h_layers = bcfg["headroom_layers_1idx"]
    prim_mid = int(bcfg["primary_middle_layer"])
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    c_grid = manifest["headroom_probes"]["logreg_c_grid"]
    rank = int(manifest["headroom_probes"]["rank"])
    ql_unseen_folds = manifest["datasets"]["quasileak"]["unseen_attribute_folds"]

    for dname in ("quasileak", "privasis"):
        w18 = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        ns_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__ns_all.pt", map_location="cpu", weights_only=False)
        ml_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__ml_scopes.pt", map_location="cpu", weights_only=False)
        tok_obj = torch.load(ws / f"runs/w20/features/{bkey}__{dname}__tokens.pt", map_location="cpu", weights_only=False)

        meta = w18["meta"]
        q_idx = w18["q_indices"].numpy()
        uniq_pols = w18["unique_policies"]
        src_docs = E34_19.load_source_docs_map(ws, dname)

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            n_u = len(mb)
            fam_docs: dict[str, set[str]] = collections.defaultdict(set)
            for m in mb:
                fam_docs[m["attr_family"]].add(m["doc_id"])
            pz_fams = sorted([f for f, ds in fam_docs.items() if len(ds) >= 10])

        def eval_ql_res(res_dict, te_mo_, te_mr_, mask_te, gapp_te, do_app=True):
            m_dec = E1_19.eval_quasileak_probs(res_dict["probs"], res_dict["thrs"], te_mo_, te_mr_, do_boot=False)
            m_app = {}
            if do_app and res_dict.get("rel_logits"):
                r_mean = np.mean(np.stack(res_dict["rel_logits"], axis=0), axis=0)
                m_app = C19.compute_applicability_metrics(r_mean, mask_te, gapp_te)
            return {**m_dec, **m_app, "params": res_dict["params"], "train_macro_f1": res_dict.get("train_macro_f1"), "val_macro_f1": res_dict.get("val_macro_f1")}

        def eval_pz_oof(oof_probs, oof_thrs, oof_rel, mb_, mask_b, gapp_b, n_params, do_app=True):
            med_t = [float(np.median(tl)) for tl in oof_thrs]
            m_dec = E1_19.eval_privasis_probs(oof_probs, med_t, mb_, do_boot=False)
            m_app = C19.compute_applicability_metrics(oof_rel, mask_b, gapp_b) if (do_app and oof_rel is not None) else {}
            return {**m_dec, **m_app, "params": n_params}

        # ---- Loop over 3 headroom depths (25%, primary mid, 85%) ----
        for l_pos, li in enumerate(h_layers):
            k_ext = w18["extracted_layers"].index(li)
            H_n0 = w18["N0"][:, k_ext, :].float().numpy()
            H_n1 = w18["N1"][:, k_ext, :].float().numpy()
            H_ns = ns_obj["NS_all"][:, l_pos, :].float().numpy()
            rt = build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml_obj, l_pos, src_docs)
            S_all, Act_all, Msk_all, Gapp_all = rt["S_vecs"], rt["act_parsed"], rt["mask"], rt["gold_app"]
            is_mid = (li == prim_mid)

            if dname == "quasileak":
                # Q1 linear probes on N0, N1, NS_all (full width)
                for lname, X_raw in [("N0", H_n0), ("N1", H_n1), ("NS_all", H_ns)]:
                    _, p_te, thr, info = C19.fit_predict_logreg_gpu(X_raw[tr_i], y_tr, X_raw[va_i], y_va, X_raw[te_i], c_grid, device=device)
                    md = E1_19.eval_quasileak_probs([p_te], [thr], te_mo, te_mr, do_boot=False)
                    rows.append({
                        "backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": lname,
                        "width": "full", "probe": f"Q1_logreg_{lname}", "supervision": "W", "params": info["n_params"],
                        "val_macro_f1": info["val_macro_f1"], **md,
                    })

                # Pair probes across widths & layouts
                width_list = [(256, "256")] if not is_mid else [(64, "64"), (256, "256"), (None, "full")]
                for k_req, w_lbl in width_list:
                    pmode = "full" if k_req is None else "pca"
                    ph = C19.FlexibleProjector(pmode, k_req, seed=20).fit(H_n0[tr_i])
                    ps = C19.FlexibleProjector(pmode, k_req, seed=20).fit(C20.dedup_rows_fast(S_all[tr_i][Msk_all[tr_i]], rt["scope_text_ids"][tr_i][Msk_all[tr_i]]), dedup=False)
                    Htr, Hva, Hte = ph.transform(H_n0[tr_i]), ph.transform(H_n0[va_i]), ph.transform(H_n0[te_i])
                    Str, Sva, Ste = E34_19.project_3d(ps, S_all[tr_i], Msk_all[tr_i]), E34_19.project_3d(ps, S_all[va_i], Msk_all[va_i]), E34_19.project_3d(ps, S_all[te_i], Msk_all[te_i])

                    # Q0 fixed cosine & Euclidean (on raw full width at all 3 depths, or k=256 when non-mid)
                    if (is_mid and w_lbl == "full") or (not is_mid and w_lbl == "256"):
                        dm0 = min(Htr.shape[1], Str.shape[2])
                        for q0k in ("Q0_cos", "Q0_euc"):
                            r0 = fit_eval_pair_probe(q0k, Htr[:, :dm0], Str[:, :, :dm0], Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva[:, :dm0], Sva[:, :, :dm0], Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte[:, :dm0], Ste[:, :, :dm0], Act_all[te_i], Msk_all[te_i], "W", seeds, opt_cfg, device, rank=rank)
                            rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": "N0+S", "width": w_lbl, "probe": q0k, "supervision": "W", **eval_ql_res(r0, te_mo, te_mr, Msk_all[te_i], Gapp_all[te_i])})

                    # Q2 / Q4 bilinear on N0+S in W and A
                    pname_b = "Q2_bilinear" if w_lbl == "256" else f"Q4_bilinear_{w_lbl}"
                    for sup in ("W", "A"):
                        rb = fit_eval_pair_probe("Q2_bilinear", Htr, Str, Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva, Sva, Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte, Ste, Act_all[te_i], Msk_all[te_i], sup, seeds, opt_cfg, device, rank=rank)
                        rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": "N0+S", "width": w_lbl, "probe": pname_b, "supervision": sup, **eval_ql_res(rb, te_mo, te_mr, Msk_all[te_i], Gapp_all[te_i])})

                    # At primary middle layer & k=256: Q1_concat, Q3_mlp, Q2_rand_proj, Q2_perm_ctrl
                    if is_mid and w_lbl == "256":
                        for pk, perm_f in [("Q1_concat", False), ("Q3_mlp", False), ("Q2_rand_proj", False), ("Q2_perm_ctrl", True)]:
                            for sup in ("W", "A"):
                                rq = fit_eval_pair_probe("Q2_bilinear" if pk == "Q2_perm_ctrl" else pk, Htr, Str, Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva, Sva, Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte, Ste, Act_all[te_i], Msk_all[te_i], sup, seeds, opt_cfg, device, rank=rank, perm_labels=perm_f)
                                rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": "N0+S", "width": w_lbl, "probe": pk, "supervision": sup, **eval_ql_res(rq, te_mo, te_mr, Msk_all[te_i], Gapp_all[te_i])})

                    # Q5: NS-all + S at k=256 across all 3 depths
                    if w_lbl == "256":
                        pns = C19.FlexibleProjector("pca", 256, seed=20).fit(H_ns[tr_i])
                        Htr_ns, Hva_ns, Hte_ns = pns.transform(H_ns[tr_i]), pns.transform(H_ns[va_i]), pns.transform(H_ns[te_i])
                        for sup in ("W", "A"):
                            r5 = fit_eval_pair_probe("Q2_bilinear", Htr_ns, Str, Act_all[tr_i], Msk_all[tr_i], Gapp_all[tr_i], y_tr, Hva_ns, Sva, Act_all[va_i], Msk_all[va_i], Gapp_all[va_i], y_va, Hte_ns, Ste, Act_all[te_i], Msk_all[te_i], sup, seeds, opt_cfg, device, rank=rank)
                            rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": "NS_all+S", "width": "256", "probe": "Q5_ns_all_bilinear", "supervision": sup, **eval_ql_res(r5, te_mo, te_mr, Msk_all[te_i], Gapp_all[te_i])})

            else:
                # ---- Privasis 5-fold OOF ----
                for lname, X_raw in [("N0", H_n0), ("N1", H_n1), ("NS_all", H_ns)]:
                    oof_p = np.zeros(2 * n_u, dtype=np.float64)
                    thrs_f = []
                    npar = 0
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m, va_m = folds_u == f, folds_u == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = np.concatenate([idx_b[tr_m], idx_s[tr_m]]), np.concatenate([idx_b[va_m], idx_s[va_m]]), np.concatenate([idx_b[te_m], idx_s[te_m]])
                        ytr_f, yva_f = np.concatenate([y_u[tr_m], y_u[tr_m]]), np.concatenate([y_u[va_m], y_u[va_m]])
                        _, p_f, t_f, info = C19.fit_predict_logreg_gpu(X_raw[tri], ytr_f, X_raw[vai], yva_f, X_raw[tei], c_grid, device=device)
                        ntf = int(te_m.sum())
                        oof_p[:n_u][te_m] = p_f[:ntf]; oof_p[n_u:][te_m] = p_f[ntf:]
                        thrs_f.append(t_f); npar = info["n_params"]
                    md = E1_19.eval_privasis_probs([oof_p], [float(np.median(thrs_f))], mb, do_boot=False)
                    rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": lname, "width": "full", "probe": f"Q1_logreg_{lname}", "supervision": "W", "params": npar, **md})

                # Pair probes across 5 folds
                specs: list[tuple[str, str, int | None, str, str, bool]] = []
                if is_mid:
                    specs.extend([
                        ("Q0_cos", "N0+S", None, "full", "W", False),
                        ("Q0_euc", "N0+S", None, "full", "W", False),
                        ("Q4_bilinear_64", "N0+S", 64, "64", "W", False),
                        ("Q4_bilinear_64", "N0+S", 64, "64", "A", False),
                        ("Q2_bilinear", "N0+S", 256, "256", "W", False),
                        ("Q2_bilinear", "N0+S", 256, "256", "A", False),
                        ("Q4_bilinear_full", "N0+S", None, "full", "W", False),
                        ("Q4_bilinear_full", "N0+S", None, "full", "A", False),
                        ("Q1_concat", "N0+S", 256, "256", "W", False),
                        ("Q1_concat", "N0+S", 256, "256", "A", False),
                        ("Q3_mlp", "N0+S", 256, "256", "W", False),
                        ("Q3_mlp", "N0+S", 256, "256", "A", False),
                        ("Q2_rand_proj", "N0+S", 256, "256", "A", False),
                        ("Q2_perm_ctrl", "N0+S", 256, "256", "A", True),
                        ("Q5_ns_all_bilinear", "NS_all+S", 256, "256", "W", False),
                        ("Q5_ns_all_bilinear", "NS_all+S", 256, "256", "A", False),
                    ])
                else:
                    specs.extend([
                        ("Q0_cos", "N0+S", 256, "256", "W", False),
                        ("Q2_bilinear", "N0+S", 256, "256", "W", False),
                        ("Q2_bilinear", "N0+S", 256, "256", "A", False),
                        ("Q5_ns_all_bilinear", "NS_all+S", 256, "256", "W", False),
                        ("Q5_ns_all_bilinear", "NS_all+S", 256, "256", "A", False),
                    ])

                # Precompute fold projectors ONCE per (f, lay, k_req) instead of repeating 16x!
                fold_proj_cache: dict[tuple[int, str, int | None], tuple] = {}
                for pname, lay, k_req, w_lbl, sup, perm_f in specs:
                    n_s = 1 if pname.startswith("Q0_") else len(seeds)
                    oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in range(n_s)]
                    oof_t = [[] for _ in range(n_s)]
                    oof_rel = np.zeros((2 * n_u, rt["M"]), dtype=np.float32)
                    npar = 0
                    H_src = H_ns if lay == "NS_all+S" else H_n0
                    pmode = "full" if k_req is None else "pca"
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m, va_m = folds_2 == f, folds_2 == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                        ytr_f, yva_f = y_2arm[tr_m], y_2arm[va_m]
                        ckey = (f, lay, k_req)
                        if ckey not in fold_proj_cache:
                            ph = C19.FlexibleProjector(pmode, k_req, seed=20 + f).fit(H_src[tri])
                            ps = C19.FlexibleProjector(pmode, k_req, seed=20 + f).fit(C20.dedup_rows_fast(S_all[tri][Msk_all[tri]], rt["scope_text_ids"][tri][Msk_all[tri]]), dedup=False)
                            fold_proj_cache[ckey] = (
                                ph.transform(H_src[tri]), ph.transform(H_src[vai]), ph.transform(H_src[tei]),
                                E34_19.project_3d(ps, S_all[tri], Msk_all[tri]), E34_19.project_3d(ps, S_all[vai], Msk_all[vai]), E34_19.project_3d(ps, S_all[tei], Msk_all[tei]),
                            )
                        Htr, Hva, Hte, Str, Sva, Ste = fold_proj_cache[ckey]
                        pk_call = "Q2_bilinear" if pname.startswith(("Q2_bilinear", "Q4_", "Q5_", "Q2_perm")) else pname
                        if pk_call.startswith("Q0_"):
                            dm0 = min(Htr.shape[1], Str.shape[2])
                            Htr, Hva, Hte = Htr[:, :dm0], Hva[:, :dm0], Hte[:, :dm0]
                            Str, Sva, Ste = Str[:, :, :dm0], Sva[:, :, :dm0], Ste[:, :, :dm0]
                        res = fit_eval_pair_probe(pk_call, Htr, Str, Act_all[tri], Msk_all[tri], Gapp_all[tri], ytr_f, Hva, Sva, Act_all[vai], Msk_all[vai], Gapp_all[vai], yva_f, Hte, Ste, Act_all[tei], Msk_all[tei], sup, seeds, opt_cfg, device, rank=rank, perm_labels=perm_f)
                        npar = res["params"]
                        for si in range(n_s):
                            oof_p[si][te_m] = res["probs"][si]
                            oof_t[si].append(res["thrs"][si])
                        oof_rel[te_m] = np.mean(np.stack(res["rel_logits"], axis=0), axis=0)
                    ev = eval_pz_oof(oof_p, oof_t, oof_rel[:n_u], mb, Msk_all[idx_b], Gapp_all[idx_b], npar)
                    rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": li, "layout": lay, "width": w_lbl, "probe": pname, "supervision": sup, **ev})

            print(f"  [E1/{bkey}/{dname}/L{li}] done (rows={len(rows)})", flush=True)

        # ---- Q6 Token-level Probes at Primary Middle Layer (PCA-64 projected tokens for fast clean fit) ----
        l_mid_pos = h_layers.index(prim_mid)
        rt_mid = build_multilayer_scope_tensors(dname, meta, q_idx, uniq_pols, ml_obj, l_mid_pos, src_docs)
        du_to_row = tok_obj["du_to_row"]
        sc_to_row = tok_obj["scope_to_row"]
        u_toks_raw = tok_obj["unit_toks"].float().numpy()  # [Nu, Tu, D]
        u_lens = tok_obj["unit_lens"].numpy()
        s_toks_raw = tok_obj["scope_toks"].float().numpy()  # [Ns, Ts, D]
        s_lens = tok_obj["scope_lens"].numpy()
        parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else (lambda p: C19.parse_privasis_policy_rules(p, is_bulleted=("\n" in p)))
        parsed_pols = [parser(p) for p in uniq_pols]

        def gather_tok_tensors(indices: np.ndarray, proj_u: C19.FlexibleProjector, proj_s: C19.FlexibleProjector):
            N_s = len(indices)
            Tu, Ts = u_toks_raw.shape[1], s_toks_raw.shape[1]
            M = rt_mid["M"]
            U_out = np.zeros((N_s, Tu, proj_u.d_out), dtype=np.float32)
            UM_out = np.zeros((N_s, Tu), dtype=bool)
            S_out = np.zeros((N_s, M, Ts, proj_s.d_out), dtype=np.float32)
            SM_out = np.zeros((N_s, M, Ts), dtype=bool)
            # Pre-project all needed scope tokens once
            s_proj_tab = np.zeros((len(s_toks_raw), Ts, proj_s.d_out), dtype=np.float32)
            for si in range(len(s_toks_raw)):
                L = int(s_lens[si])
                if L > 0:
                    s_proj_tab[si, :L] = proj_s.transform(s_toks_raw[si, :L])
            for ii, mi in enumerate(indices):
                m = meta[mi]
                ur = du_to_row[(m["doc_id"], m["unit_id"])]
                Lu = int(u_lens[ur])
                if Lu > 0:
                    U_out[ii, :Lu] = proj_u.transform(u_toks_raw[ur, :Lu])
                    UM_out[ii, :Lu] = True
                rules = parsed_pols[int(q_idx[mi])]["rules"]
                for j, rl in enumerate(rules):
                    sr = sc_to_row[rl["scope_text"]]
                    Ls = int(s_lens[sr])
                    if Ls > 0:
                        S_out[ii, j, :Ls] = s_proj_tab[sr, :Ls]
                        SM_out[ii, j, :Ls] = True
                if dname == "privasis":
                    sr = sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]
                    Ls = int(s_lens[sr])
                    nr = len(rules)
                    if Ls > 0:
                        S_out[ii, nr, :Ls] = s_proj_tab[sr, :Ls]
                        SM_out[ii, nr, :Ls] = True
            return U_out, UM_out, S_out, SM_out

        if dname == "quasileak":
            # Fit train-only token PCA-64 on unit tokens and scope tokens
            tr_u_rows = sorted(set(du_to_row[(meta[i]["doc_id"], meta[i]["unit_id"])] for i in tr_i))
            ut_fit = np.concatenate([u_toks_raw[r, : u_lens[r]] for r in tr_u_rows if u_lens[r] > 0], axis=0)
            tr_s_rows = sorted(set(sc_to_row[rl["scope_text"]] for i in tr_i for rl in parsed_pols[int(q_idx[i])]["rules"]))
            st_fit = np.concatenate([s_toks_raw[r, : s_lens[r]] for r in tr_s_rows if s_lens[r] > 0], axis=0)
            pu_t = C19.FlexibleProjector("pca", 64, seed=20).fit(ut_fit)
            ps_t = C19.FlexibleProjector("pca", 64, seed=20).fit(C20.dedup_rows_fast(st_fit), dedup=False)
            Utr, UMtr, Str_t, SMtr = gather_tok_tensors(tr_i, pu_t, ps_t)
            Uva, UMva, Sva_t, SMva = gather_tok_tensors(va_i, pu_t, ps_t)
            Ute, UMte, Ste_t, SMte = gather_tok_tensors(te_i, pu_t, ps_t)
            for tm in ("mean_ctrl", "max_cos", "tok_attn"):
                for sup in ("W", "A"):
                    rtok = fit_eval_token_probe(tm, Utr, UMtr, Str_t, SMtr, rt_mid["act_parsed"][tr_i], rt_mid["mask"][tr_i], rt_mid["gold_app"][tr_i], y_tr, Uva, UMva, Sva_t, SMva, rt_mid["act_parsed"][va_i], rt_mid["mask"][va_i], y_va, Ute, UMte, Ste_t, SMte, rt_mid["act_parsed"][te_i], rt_mid["mask"][te_i], sup, seeds, opt_cfg, device, rank=rank)
                    rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": prim_mid, "layout": "N0_tok+S_tok", "width": "64", "probe": f"Q6_{tm}", "supervision": sup, **eval_ql_res(rtok, te_mo, te_mr, rt_mid["mask"][te_i], rt_mid["gold_app"][te_i])})
        else:
            for f in range(5):
                va_f = (f + 1) % 5
                te_m, va_m = folds_2 == f, folds_2 == va_f
                tr_m = (~te_m) & (~va_m)
                tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                tr_u_rows = sorted(set(du_to_row[(meta[i]["doc_id"], meta[i]["unit_id"])] for i in tri))
                ut_fit = np.concatenate([u_toks_raw[r, : u_lens[r]] for r in tr_u_rows if u_lens[r] > 0], axis=0)
                tr_s_rows = sorted(set(sc_to_row[rl["scope_text"]] for i in tri for rl in parsed_pols[int(q_idx[i])]["rules"]) | {sc_to_row[E34_19.DEFAULT_SCOPE_TEXT]})
                st_fit = np.concatenate([s_toks_raw[r, : s_lens[r]] for r in tr_s_rows if s_lens[r] > 0], axis=0)
                pu_t = C19.FlexibleProjector("pca", 64, seed=20 + f).fit(ut_fit)
                ps_t = C19.FlexibleProjector("pca", 64, seed=20 + f).fit(C20.dedup_rows_fast(st_fit), dedup=False)
                if f == 0:
                    fold_tok_cache = []
                fold_tok_cache.append((gather_tok_tensors(tri, pu_t, ps_t), gather_tok_tensors(vai, pu_t, ps_t), gather_tok_tensors(tei, pu_t, ps_t)))
            for tm in ("mean_ctrl", "max_cos", "tok_attn"):
                for sup in ("W", "A"):
                    oof_p = [np.zeros(2 * n_u, dtype=np.float64) for _ in seeds]
                    oof_t = [[] for _ in seeds]
                    oof_rel = np.zeros((2 * n_u, rt_mid["M"]), dtype=np.float32)
                    npar = 0
                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m, va_m = folds_2 == f, folds_2 == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                        ytr_f, yva_f = y_2arm[tr_m], y_2arm[va_m]
                        (Utr, UMtr, Str_t, SMtr), (Uva, UMva, Sva_t, SMva), (Ute, UMte, Ste_t, SMte) = fold_tok_cache[f]
                        rtok = fit_eval_token_probe(tm, Utr, UMtr, Str_t, SMtr, rt_mid["act_parsed"][tri], rt_mid["mask"][tri], rt_mid["gold_app"][tri], ytr_f, Uva, UMva, Sva_t, SMva, rt_mid["act_parsed"][vai], rt_mid["mask"][vai], yva_f, Ute, UMte, Ste_t, SMte, rt_mid["act_parsed"][tei], rt_mid["mask"][tei], sup, seeds, opt_cfg, device, rank=rank)
                        npar = rtok["params"]
                        for si in range(len(seeds)):
                            oof_p[si][te_m] = rtok["probs"][si]; oof_t[si].append(rtok["thrs"][si])
                        oof_rel[te_m] = np.mean(np.stack(rtok["rel_logits"], axis=0), axis=0)
                    ev = eval_pz_oof(oof_p, oof_t, oof_rel[:n_u], mb, rt_mid["mask"][idx_b], rt_mid["gold_app"][idx_b], npar)
                    rows.append({"backbone": bkey, "dataset": dname, "regime_split": "regular", "layer": prim_mid, "layout": "N0_tok+S_tok", "width": "64", "probe": f"Q6_{tm}", "supervision": sup, **ev})

        # ---- Unseen-Family Headroom at Primary Middle Layer (Q0, Q2_W, Q2_A, Q3_A, Q5_W, Q5_A) ----
        k_mid_w18 = w18["extracted_layers"].index(prim_mid)
        H_n0_m = w18["N0"][:, k_mid_w18, :].float().numpy()
        H_ns_m = ns_obj["NS_all"][:, l_mid_pos, :].float().numpy()
        S_m, Act_m, Msk_m, Gapp_m = rt_mid["S_vecs"], rt_mid["act_parsed"], rt_mid["mask"], rt_mid["gold_app"]

        if dname == "quasileak":
            for u_reg in ("unseen_unit_label", "unseen_strict_doc_unit_excl"):
                agg: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
                for fi, held in enumerate(ql_unseen_folds):
                    hset = set(held)
                    if u_reg == "unseen_unit_label":
                        m_tr = np.array([m["attr"] not in hset for m in tr_mo], dtype=bool)
                        m_va = np.array([m["attr"] not in hset for m in va_mo], dtype=bool)
                    else:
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

                    ph = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_n0_m[tri])
                    pns = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_ns_m[tri])
                    ps = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(C20.dedup_rows_fast(S_m[tri][Msk_m[tri]], rt_mid["scope_text_ids"][tri][Msk_m[tri]]), dedup=False)
                    Htr, Hva, Hte = ph.transform(H_n0_m[tri]), ph.transform(H_n0_m[vai]), ph.transform(H_n0_m[tei])
                    HNtr, HNva, HNte = pns.transform(H_ns_m[tri]), pns.transform(H_ns_m[vai]), pns.transform(H_ns_m[tei])
                    Str, Sva, Ste = E34_19.project_3d(ps, S_m[tri], Msk_m[tri]), E34_19.project_3d(ps, S_m[vai], Msk_m[vai]), E34_19.project_3d(ps, S_m[tei], Msk_m[tei])

                    for pname, lay, pk, sup, H3 in [
                        ("Q0_cos", "N0+S", "Q0_cos", "W", (Htr, Hva, Hte)),
                        ("Q2_bilinear", "N0+S", "Q2_bilinear", "W", (Htr, Hva, Hte)),
                        ("Q2_bilinear", "N0+S", "Q2_bilinear", "A", (Htr, Hva, Hte)),
                        ("Q3_mlp", "N0+S", "Q3_mlp", "A", (Htr, Hva, Hte)),
                        ("Q5_ns_all_bilinear", "NS_all+S", "Q2_bilinear", "W", (HNtr, HNva, HNte)),
                        ("Q5_ns_all_bilinear", "NS_all+S", "Q2_bilinear", "A", (HNtr, HNva, HNte)),
                    ]:
                        Htr_, Hva_, Hte_ = H3
                        Str_, Sva_, Ste_ = Str, Sva, Ste
                        if pk == "Q0_cos":
                            dm0 = min(Htr_.shape[1], Str_.shape[2])
                            Htr_, Hva_, Hte_ = Htr_[:, :dm0], Hva_[:, :dm0], Hte_[:, :dm0]
                            Str_, Sva_, Ste_ = Str_[:, :, :dm0], Sva_[:, :, :dm0], Ste_[:, :, :dm0]
                        res = fit_eval_pair_probe(pk, Htr_, Str_, Act_m[tri], Msk_m[tri], Gapp_m[tri], ytr_f, Hva_, Sva_, Act_m[vai], Msk_m[vai], Gapp_m[vai], yva_f, Hte_, Ste_, Act_m[tei], Msk_m[tei], sup, seeds, opt_cfg, device, rank=rank)
                        agg[(pname, lay, sup)].append(eval_ql_res(res, te_mo_f, te_mr_f, Msk_m[tei], Gapp_m[tei]))

                for (pname, lay, sup), flist in agg.items():
                    row = {"backbone": bkey, "dataset": dname, "regime_split": u_reg, "layer": prim_mid, "layout": lay, "width": "256", "probe": pname, "supervision": sup, "params": flist[0]["params"], "n": int(sum(x["n"] for x in flist))}
                    for mk in ("auroc", "auprc", "macro_f1", "within_policy_auroc", "paired_flip", "unaffected_both_correct", "app_auroc", "app_auprc", "top1_acc", "recall_at_3", "mrr"):
                        vs = [x[mk] for x in flist if x.get(mk) is not None]
                        row[mk] = float(np.mean(vs)) if vs else None
                        row[f"{mk}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                    rows.append(row)
        else:
            agg = collections.defaultdict(list)
            for fi, fam in enumerate(pz_fams):
                excl = fam_docs[fam]
                te_u = np.array([m["attr_family"] == fam for m in mb], dtype=bool)
                non_ex = np.array([m["doc_id"] not in excl for m in mb], dtype=bool)
                rem_d = sorted(set(mb[i]["doc_id"] for i in np.where(non_ex)[0]))
                va_d = set(rem_d[::5])
                tr_u = non_ex & np.array([m["doc_id"] not in va_d for m in mb], dtype=bool)
                va_u = non_ex & np.array([m["doc_id"] in va_d for m in mb], dtype=bool)
                tri, vai, tei = np.concatenate([idx_b[tr_u], idx_s[tr_u]]), np.concatenate([idx_b[va_u], idx_s[va_u]]), np.concatenate([idx_b[te_u], idx_s[te_u]])
                ytr_f, yva_f = np.concatenate([y_u[tr_u], y_u[tr_u]]), np.concatenate([y_u[va_u], y_u[va_u]])
                mb_f = [mb[i] for i in np.where(te_u)[0]]
                n_te_u = len(mb_f)

                ph = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_n0_m[tri])
                pns = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(H_ns_m[tri])
                ps = C19.FlexibleProjector("pca", 256, seed=20 + fi).fit(C20.dedup_rows_fast(S_m[tri][Msk_m[tri]], rt_mid["scope_text_ids"][tri][Msk_m[tri]]), dedup=False)
                Htr, Hva, Hte = ph.transform(H_n0_m[tri]), ph.transform(H_n0_m[vai]), ph.transform(H_n0_m[tei])
                HNtr, HNva, HNte = pns.transform(H_ns_m[tri]), pns.transform(H_ns_m[vai]), pns.transform(H_ns_m[tei])
                Str, Sva, Ste = E34_19.project_3d(ps, S_m[tri], Msk_m[tri]), E34_19.project_3d(ps, S_m[vai], Msk_m[vai]), E34_19.project_3d(ps, S_m[tei], Msk_m[tei])

                for pname, lay, pk, sup, H3 in [
                    ("Q0_cos", "N0+S", "Q0_cos", "W", (Htr, Hva, Hte)),
                    ("Q2_bilinear", "N0+S", "Q2_bilinear", "W", (Htr, Hva, Hte)),
                    ("Q2_bilinear", "N0+S", "Q2_bilinear", "A", (Htr, Hva, Hte)),
                    ("Q3_mlp", "N0+S", "Q3_mlp", "A", (Htr, Hva, Hte)),
                    ("Q5_ns_all_bilinear", "NS_all+S", "Q2_bilinear", "W", (HNtr, HNva, HNte)),
                    ("Q5_ns_all_bilinear", "NS_all+S", "Q2_bilinear", "A", (HNtr, HNva, HNte)),
                ]:
                    Htr_, Hva_, Hte_ = H3
                    Str_, Sva_, Ste_ = Str, Sva, Ste
                    if pk == "Q0_cos":
                        dm0 = min(Htr_.shape[1], Str_.shape[2])
                        Htr_, Hva_, Hte_ = Htr_[:, :dm0], Hva_[:, :dm0], Hte_[:, :dm0]
                        Str_, Sva_, Ste_ = Str_[:, :, :dm0], Sva_[:, :, :dm0], Ste_[:, :, :dm0]
                    res = fit_eval_pair_probe(pk, Htr_, Str_, Act_m[tri], Msk_m[tri], Gapp_m[tri], ytr_f, Hva_, Sva_, Act_m[vai], Msk_m[vai], Gapp_m[vai], yva_f, Hte_, Ste_, Act_m[tei], Msk_m[tei], sup, seeds, opt_cfg, device, rank=rank)
                    md = E1_19.eval_privasis_probs(res["probs"], res["thrs"], mb_f, do_boot=False)
                    r_mean = np.mean(np.stack(res["rel_logits"], axis=0), axis=0)[:n_te_u]
                    ma = C19.compute_applicability_metrics(r_mean, Msk_m[idx_b[te_u]], Gapp_m[idx_b[te_u]])
                    agg[(pname, lay, sup)].append({**md, **ma, "params": res["params"]})

            for (pname, lay, sup), flist in agg.items():
                row = {"backbone": bkey, "dataset": dname, "regime_split": "unseen_strict_doc_excl", "layer": prim_mid, "layout": lay, "width": "256", "probe": pname, "supervision": sup, "params": flist[0]["params"], "n": int(sum(x["n"] for x in flist))}
                for mk in ("auroc", "auprc", "macro_f1", "within_policy_auroc", "paraphrase_flip", "paraphrase_both_correct", "app_auroc", "app_auprc", "top1_acc", "recall_at_3", "mrr"):
                    vs = [x[mk] for x in flist if x.get(mk) is not None]
                    row[mk] = float(np.mean(vs)) if vs else None
                    row[f"{mk}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                rows.append(row)

        print(f"  [E1/{bkey}/{dname}] COMPLETE (total rows={len(rows)})", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w20_manifest.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-csv", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / manifest["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv) if args.out_csv else (out_dir / f"headroom_probe_metrics_{args.backbone}.csv")

    rows = run_e1_backbone(args.backbone, manifest, WS, args.device)
    C19.write_csv(out_csv, rows)
    print(f"[E1/{args.backbone}] Finished {len(rows)} rows in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
