"""Week 24 Step E1 — External JEPA (Frozen LLM + Global 2-Block Transformer Predictor + Parallel Editor).

Trains, validation-selects, and evaluates all matched External JEPA arms on actual rendered sanitized text:
  - A0:          L_edit only (matched architecture, width=256, 2 blocks, 4 heads)
  - A1:          L_edit + lambda_J * L_JEPA (sentinel-aligned dense target Z_star, d=256)
  - A1-shuffle:  L_edit + lambda_J * L_JEPA(Z_hat, permuted Z_star)  [P1 control]
  - A0-group:    L_edit + lambda_P * L_group                         [P1 control on QuasiLeak]
  - A2:          L_edit + lambda_J * L_JEPA + lambda_P * L_group     [P1 extension on QuasiLeak]

Features:
  - Zero frozen LLM re-computation (exact frozen L16/L23 states cached in runs/w24/targets/{bb}/)
  - Strict validation-only hyperparameter & single threshold calibration (Plan §7.1)
  - Multi-seed replication ({15, 42, 67})
  - Latent diagnostics (SmoothL1, cosine, target/pred variance, effective rank, mean/shuffle/identity baselines)
  - Saves sanitized texts to runs/w24/sanitized/{bb}/{arm}_s{seed}__{slice}.jsonl
  - Saves validation sweep logs & diagnostics to reports/week24_data/metrics/
"""
from __future__ import annotations

import argparse
import collections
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
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Batching, Training & Inference Helpers for Cached External Frozen States
# ----------------------------------------------------------------------------------------------------------------
def _flatten_chunks(items: list[dict[str, Any]], z_lookup: dict[tuple[str, int], torch.Tensor] | None = None) -> list[dict[str, Any]]:
    """Flatten per-doc items into chunk-level training/eval records while keeping (doc_idx, chunk_idx) mapping."""
    flat = []
    for di, it in enumerate(items):
        for ci, ch in enumerate(it["chunks"]):
            rec = {
                "doc_idx": di,
                "chunk_idx": ci,
                "case_id": it["case_id"],
                "doc_id": it["doc_id"],
                "policy_view": it["policy_view"],
                "h_doc": ch["h_doc"],          # [N, D] fp16
                "h_pol": ch["h_pol"],          # [M, D] fp16
                "doc_offsets": ch["doc_offsets"],
                "tok_label": ch.get("tok_label"),
                "tok_known": ch.get("tok_known"),
                "aligned_groups": ch.get("aligned_groups") or [],
            }
            if z_lookup is not None:
                rec["z_star"] = z_lookup.get((it["case_id"], ci))
            flat.append(rec)
    return flat


def _make_shuffled_z(flat_train: list[dict[str, Any]], seed: int) -> list[torch.Tensor | None]:
    """Deterministic train-only permutation of Z_star across OTHER documents with length matching."""
    n = len(flat_train)
    if n <= 1:
        return [r.get("z_star") for r in flat_train]
    rng = np.random.default_rng(seed + 9991)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    out: list[torch.Tensor | None] = []
    for i, r in enumerate(flat_train):
        zt = r.get("z_star")
        zs = flat_train[int(perm[i])].get("z_star")
        if zt is None or zs is None:
            out.append(None)
            continue
        L_need = zt.shape[0]
        L_src = zs.shape[0]
        if L_src >= L_need:
            out.append(zs[:L_need].clone())
        else:
            reps = (L_need + L_src - 1) // L_src
            out.append(zs.repeat(reps, 1)[:L_need].clone())
    return out


def _collate_ext_batch(batch: list[dict[str, Any]], device: str, use_z: bool = False, shuf_z_list: list[torch.Tensor | None] | None = None, batch_idxs: list[int] | None = None) -> dict[str, Any]:
    B = len(batch)
    D = batch[0]["h_doc"].shape[1]
    max_n = max(r["h_doc"].shape[0] for r in batch)
    max_m = max(max(1, r["h_pol"].shape[0]) for r in batch)

    h_doc = torch.zeros((B, max_n, D), dtype=torch.float32, device=device)
    h_pol = torch.zeros((B, max_m, D), dtype=torch.float32, device=device)
    doc_pad = torch.ones((B, max_n), dtype=torch.bool, device=device)
    pol_pad = torch.ones((B, max_m), dtype=torch.bool, device=device)

    has_lbl = batch[0].get("tok_label") is not None
    tok_lbl = torch.zeros((B, max_n), dtype=torch.float32, device=device) if has_lbl else None
    tok_kn = torch.zeros((B, max_n), dtype=torch.bool, device=device) if has_lbl else None

    z_star = None
    if use_z:
        d_z = 256
        for r in batch:
            if r.get("z_star") is not None:
                d_z = r["z_star"].shape[1]
                break
        z_star = torch.zeros((B, max_n, d_z), dtype=torch.float32, device=device)

    groups = []
    for bi, r in enumerate(batch):
        n = r["h_doc"].shape[0]
        m = r["h_pol"].shape[0]
        h_doc[bi, :n] = r["h_doc"].to(device=device, dtype=torch.float32)
        doc_pad[bi, :n] = False
        if m > 0:
            h_pol[bi, :m] = r["h_pol"].to(device=device, dtype=torch.float32)
            pol_pad[bi, :m] = False
        else:
            pol_pad[bi, 0] = False
        if has_lbl:
            tok_lbl[bi, :n] = r["tok_label"].to(device=device, dtype=torch.float32)
            tok_kn[bi, :n] = r["tok_known"].to(device=device, dtype=torch.bool)
        if use_z:
            zt = shuf_z_list[batch_idxs[bi]] if (shuf_z_list is not None and batch_idxs is not None) else r.get("z_star")
            if zt is not None:
                z_star[bi, :n] = zt.to(device=device, dtype=torch.float32)
        groups.append(r.get("aligned_groups") or [])

    return {
        "h_doc": h_doc, "h_pol": h_pol,
        "doc_pad": doc_pad, "pol_pad": pol_pad,
        "tok_lbl": tok_lbl, "tok_kn": tok_kn,
        "z_star": z_star, "groups": groups,
    }


def _compute_pos_weight(flat_train: list[dict[str, Any]], clip: tuple[float, float]) -> float:
    pos = neg = 0
    for r in flat_train:
        kn = r["tok_known"].numpy()
        lb = r["tok_label"].numpy()
        pos += int((lb[kn] == 1).sum())
        neg += int((lb[kn] == 0).sum())
    if pos == 0:
        return 1.0
    pw = float(neg) / float(pos)
    return float(max(clip[0], min(clip[1], pw)))


@torch.no_grad()
def predict_token_probs(model: C24.ExternalJEPASanitizer, items: list[dict[str, Any]], device: str, batch_size: int = 16, pos_weight: float = 1.0) -> tuple[list[np.ndarray], list[list[tuple[int, int]]]]:
    """Predict per-document concatenated Bayes-calibrated posterior probabilities sigmoid(logit - log(pos_weight))
    and char offsets across all chunks (zero suffix drop!)."""
    model.eval()
    logit_offset = math.log(max(1.0, float(pos_weight)))
    flat = _flatten_chunks(items, z_lookup=None)
    chunk_probs: list[np.ndarray] = [np.zeros(0, dtype=np.float32)] * len(flat)
    for st in range(0, len(flat), batch_size):
        sub = flat[st : st + batch_size]
        b = _collate_ext_batch(sub, device=device, use_z=False)
        out = model(b["h_doc"], b["h_pol"], doc_pad_mask=b["doc_pad"], pol_pad_mask=b["pol_pad"])
        probs = torch.sigmoid(out["mask_logits"] - logit_offset).cpu().numpy()
        for bi, r in enumerate(sub):
            n = r["h_doc"].shape[0]
            chunk_probs[st + bi] = probs[bi, :n]

    # Stitch chunks back per document
    doc_probs: list[list[np.ndarray]] = [[] for _ in range(len(items))]
    doc_offs: list[list[tuple[int, int]]] = [[] for _ in range(len(items))]
    for r, pr in zip(flat, chunk_probs):
        di = r["doc_idx"]
        doc_probs[di].append(pr)
        doc_offs[di].extend(r["doc_offsets"])
    return [np.concatenate(p, axis=0) if p else np.zeros(0, dtype=np.float32) for p in doc_probs], doc_offs


@torch.no_grad()
def compute_latent_diagnostics(
    model: C24.ExternalJEPASanitizer,
    flat_val: list[dict[str, Any]],
    pca_obj: C24.TrainPCAProjector | None,
    device: str,
    batch_size: int = 16,
    seed: int = 24,
) -> dict[str, Any]:
    """Compute E6 latent prediction loss, cosine, variance, effective rank, and mean/shuffle/identity controls."""
    model.eval()
    z_hats, z_stars, z_idents = [], [], []
    tot_l1 = tot_cos = tot_n = 0.0
    shuf_z = _make_shuffled_z(flat_val, seed=seed)
    tot_l1_shuf = tot_l1_zero = tot_l1_id = 0.0

    for st in range(0, len(flat_val), batch_size):
        sub = flat_val[st : st + batch_size]
        idxs = list(range(st, st + len(sub)))
        b = _collate_ext_batch(sub, device=device, use_z=True)
        b_sh = _collate_ext_batch(sub, device=device, use_z=True, shuf_z_list=shuf_z, batch_idxs=idxs)
        out = model(b["h_doc"], b["h_pol"], doc_pad_mask=b["doc_pad"], pol_pad_mask=b["pol_pad"])
        zh = out["z_hat"]
        zs = b["z_star"]
        kn = b["tok_kn"]
        if not kn.any():
            continue
        zh_v = zh[kn]
        zs_v = zs[kn]
        sh_v = b_sh["z_star"][kn]
        cnt = float(zh_v.shape[0])
        tot_n += cnt
        tot_l1 += float(F.smooth_l1_loss(zh_v, zs_v, beta=1.0, reduction="mean").item()) * cnt
        tot_l1_zero += float(F.smooth_l1_loss(torch.zeros_like(zs_v), zs_v, beta=1.0, reduction="mean").item()) * cnt
        tot_l1_shuf += float(F.smooth_l1_loss(sh_v, zs_v, beta=1.0, reduction="mean").item()) * cnt
        tot_cos += float(F.cosine_similarity(zh_v, zs_v, dim=-1).mean().item()) * cnt
        if pca_obj is not None:
            hd_v = b["h_doc"][kn]
            zid_v = pca_obj.transform(hd_v)
            tot_l1_id += float(F.smooth_l1_loss(zid_v, zs_v, beta=1.0, reduction="mean").item()) * cnt
        if sum(x.shape[0] for x in z_hats) < 4096:
            z_hats.append(zh_v[:512].cpu())
            z_stars.append(zs_v[:512].cpu())

    if tot_n == 0:
        return {}
    zh_cat = torch.cat(z_hats, dim=0)[:4096]
    zs_cat = torch.cat(z_stars, dim=0)[:4096]
    return {
        "val_jepa_smooth_l1": round(tot_l1 / tot_n, 5),
        "val_jepa_cosine": round(tot_cos / tot_n, 5),
        "val_mean_target_ctrl_l1": round(tot_l1_zero / tot_n, 5),
        "val_shuffle_target_ctrl_l1": round(tot_l1_shuf / tot_n, 5),
        "val_identity_src_ctrl_l1": round(tot_l1_id / tot_n, 5) if pca_obj is not None else None,
        "pred_var_mean": round(float(zh_cat.var(dim=0).mean().item()), 5),
        "target_var_mean": round(float(zs_cat.var(dim=0).mean().item()), 5),
        "pred_eff_rank": round(C24.compute_effective_rank(zh_cat), 2),
        "target_eff_rank": round(C24.compute_effective_rank(zs_cat), 2),
    }


# ----------------------------------------------------------------------------------------------------------------
# 2. Validation Output Scorer & Threshold Calibrator (Actual Rendered Text!)
# ----------------------------------------------------------------------------------------------------------------
def score_val_rendered_outputs(
    bench: str,
    val_items: list[dict[str, Any]],
    val_raw_rows: dict[str, dict[str, Any]],
    val_refs: dict[str, dict[str, Any]],
    doc_probs: list[np.ndarray],
    doc_offs: list[list[tuple[int, int]]],
    thresholds: list[float],
    placeholder: str = "[REDACTED]",
) -> list[dict[str, Any]]:
    """Sweep thresholds on actual rendered validation sanitized_text using unmodified native scorers."""
    # Pre-fetch source text per val item
    src_texts = [val_raw_rows[it["doc_id"]]["text"] for it in val_items]
    cands = []

    for thr in thresholds:
        rendered = {}
        empty_cnt = 0
        char_ratios = []
        for it, txt, pr, off in zip(val_items, src_texts, doc_probs, doc_offs):
            ren = C24.render_external_from_token_probs(txt, off, pr, threshold=thr, placeholder=placeholder)
            san = ren["sanitized_text"]
            rendered[(it["doc_id"], it["policy_view"])] = {"id": it["doc_id"], "sanitized_text": san}
            if not san.strip():
                empty_cnt += 1
            char_ratios.append(len(san) / max(1, len(txt)))

        empty_rate = empty_cnt / max(1, len(val_items))
        char_ret = float(np.mean(char_ratios)) if char_ratios else 0.0

        if bench == "quasileak":
            uniq_ids = sorted({it["doc_id"] for it in val_items})
            ql_rows = [val_raw_rows[did] for did in uniq_ids]
            p_orig = {did: rendered[(did, "orig")] for did in uniq_ids}
            p_reas = {did: rendered[(did, "reas")] for did in uniq_ids}
            sc = E15.score_quasileak(ql_rows, p_orig, p_reas, n_boot=20)
            supp = float(sc["suppress_newly_hidden_group_pct"]["mean"] or 0.0)
            surf = float(sc["surface_newly_permitted_group_pct"]["mean"] or 0.0)
            jsel = float(sc["joint_flip_selectivity_pct"]["mean"] or 0.0)
            cands.append({
                "threshold": round(thr, 4), "primary_score": jsel, "priv_score": supp, "ret_score": surf,
                "tie_1": supp, "tie_2": surf,
                "empty_rate": round(empty_rate, 4), "char_ret_ratio": round(char_ret, 4),
                "metrics": {"suppress": supp, "surface": surf, "joint_sel": jsel},
            })
        elif bench == "privasis":
            uniq_ids = sorted({it["doc_id"] for it in val_items})
            pz_rows = [val_raw_rows[did] for did in uniq_ids]
            p_b = {did: rendered[(did, "base")] for did in uniq_ids}
            p_s = {did: rendered[(did, "smoothed")] for did in uniq_ids}
            sc = E15.score_privasis_zero(pz_rows, p_b, p_s, n_boot=20)
            any_leak = float(sc["base"]["case_any_leak_pct"]["mean"] or 100.0)
            drop = float(sc["base"]["drop_macro_pct"]["mean"] or 0.0)
            keep = float(sc["base"]["keep_macro_pct"]["mean"] or 0.0)
            flip = float(sc["paraphrase_delta"]["attr_flip_rate_pct"]["mean"] or 100.0)
            priv = 100.0 - any_leak
            bal = 0.5 * (priv + keep)
            cands.append({
                "threshold": round(thr, 4), "primary_score": bal, "priv_score": priv, "ret_score": keep,
                "tie_1": -any_leak, "tie_2": -flip,
                "empty_rate": round(empty_rate, 4), "char_ret_ratio": round(char_ret, 4),
                "metrics": {"drop": drop, "any_leak": any_leak, "keep": keep, "attr_flip": flip},
            })
        elif bench == "redacbench":
            # Clause-aligned validation output proxy (check rendered text against fold-only val clause spans)
            tn = fp = tp = fn = 0
            for it in val_items:
                san = rendered[(it["doc_id"], "default")]["sanitized_text"]
                txt = val_raw_rows[it["doc_id"]]["text"]
                ref = val_refs[it["case_id"]]
                for a, b in ref["protected_spans"]:
                    seg = txt[a:b].strip()
                    if len(seg) < 4:
                        continue
                    if E15.span_in_text(seg, san):
                        fp += 1
                    else:
                        tn += 1
                for a, b in ref["permitted_spans"]:
                    seg = txt[a:b].strip()
                    if len(seg) < 4:
                        continue
                    if E15.span_in_text(seg, san):
                        tp += 1
                    else:
                        fn += 1
            sec = 100.0 * tn / max(1, tn + fp)
            util = 100.0 * tp / max(1, tp + fn)
            f1 = (2.0 * sec * util / (sec + util)) if (sec + util) > 0 else 0.0
            cands.append({
                "threshold": round(thr, 4), "primary_score": f1, "priv_score": sec, "ret_score": util,
                "tie_1": sec, "tie_2": util,
                "empty_rate": round(empty_rate, 4), "char_ret_ratio": round(char_ret, 4),
                "metrics": {"val_clause_sec": round(sec, 2), "val_clause_util": round(util, 2), "val_clause_f1": round(f1, 2)},
            })
        elif bench == "peep":
            uniq_ids = sorted({it["doc_id"] for it in val_items})
            peep_rows = []
            for did in uniq_ids:
                r = val_raw_rows[did]
                peep_rows.append({"id": did, "density_bin": "sparse", "case": r.get("case", r)})
            p_map = {did: rendered[(did, "default")] for did in uniq_ids}
            sc = E15.score_peep_slice(peep_rows, p_map, judges=None, n_boot=20)
            cleak = float(sc["case_leak_pct"]["mean"] or 100.0)
            sfm = float(sc["share_false_mask_pct"] or 100.0)
            priv = 100.0 - cleak
            ret = 100.0 - sfm
            bal = 0.5 * (priv + ret)
            cands.append({
                "threshold": round(thr, 4), "primary_score": bal, "priv_score": priv, "ret_score": ret,
                "tie_1": -cleak, "tie_2": -sfm,
                "empty_rate": round(empty_rate, 4), "char_ret_ratio": round(char_ret, 4),
                "metrics": {"case_leak": cleak, "share_false_mask": sfm},
            })
    return cands


# ----------------------------------------------------------------------------------------------------------------
# 3. Single Training Run (Matched Schedule & Early Stopping on Validation Edit Loss)
# ----------------------------------------------------------------------------------------------------------------
def train_one_external_model(
    flat_train: list[dict[str, Any]],
    flat_val: list[dict[str, Any]],
    d_in: int,
    cfg: dict[str, Any],
    arm: str,
    lr: float,
    lambda_j: float,
    lambda_p: float,
    seed: int,
    device: str,
) -> tuple[C24.ExternalJEPASanitizer, dict[str, Any]]:
    C24.seed_everything(seed)
    t0 = time.time()
    model = C24.ExternalJEPASanitizer(
        d_in=d_in,
        width=int(cfg["predictor_width"]),
        latent_dim=256,
        n_blocks=int(cfg["predictor_blocks"]),
        n_heads=int(cfg["predictor_heads"]),
        ffn_dim=int(cfg["predictor_ffn_dim"]),
        dropout=float(cfg["dropout"]),
    ).to(device)

    pos_weight = _compute_pos_weight(flat_train, tuple(cfg["pos_weight_clip"]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg["weight_decay"]))
    max_epochs = int(cfg["max_epochs"])
    patience = int(cfg["patience"])
    bs = int(cfg["batch_size_docs"])
    tau = float(cfg["group_softmin_tau"])

    use_jepa = arm in ("A1", "A1-shuffle", "A2") and lambda_j > 0.0
    is_shuffle = (arm == "A1-shuffle")
    use_group = arm in ("A0-group", "A2") and lambda_p > 0.0
    shuf_z = _make_shuffled_z(flat_train, seed=seed) if is_shuffle else None

    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_sd = None
    best_ep = 0
    bad_eps = 0
    grad_norms = []
    n_steps = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(flat_train)).tolist()
        for st in range(0, len(order), bs):
            b_idxs = order[st : st + bs]
            sub = [flat_train[i] for i in b_idxs]
            b = _collate_ext_batch(sub, device=device, use_z=use_jepa, shuf_z_list=shuf_z, batch_idxs=b_idxs)
            out = model(b["h_doc"], b["h_pol"], doc_pad_mask=b["doc_pad"], pol_pad_mask=b["pol_pad"])

            l_edit = C24.loss_external_edit(out["mask_logits"], b["tok_lbl"], b["tok_kn"], pos_weight=pos_weight)
            loss = l_edit
            if use_jepa:
                l_j = C24.loss_jepa_smooth_l1(out["z_hat"], b["z_star"], b["tok_kn"], beta=1.0)
                loss = loss + float(lambda_j) * l_j
            if use_group:
                l_g, _ = C24.loss_external_conjunctive_groups(
                    out["mask_logits"], b["groups"], tau=tau, logit_offset=math.log(max(1.0, pos_weight))
                )
                loss = loss + float(lambda_p) * l_g

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip_norm"])).item())
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite gradient norm in {arm} seed={seed} ep={ep}")
            grad_norms.append(gn)
            opt.step()
            n_steps += 1

        # Validation early-stopping monitor (weighted edit BCE on val split — never test!)
        model.eval()
        v_loss_sum = 0.0
        v_cnt = 0
        with torch.no_grad():
            for st in range(0, len(flat_val), bs * 2):
                sub = flat_val[st : st + bs * 2]
                b = _collate_ext_batch(sub, device=device, use_z=False)
                out = model(b["h_doc"], b["h_pol"], doc_pad_mask=b["doc_pad"], pol_pad_mask=b["pol_pad"])
                vl = float(C24.loss_external_edit(out["mask_logits"], b["tok_lbl"], b["tok_kn"], pos_weight=pos_weight).item())
                v_loss_sum += vl * len(sub)
                v_cnt += len(sub)
        val_loss = v_loss_sum / max(1, v_cnt)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            bad_eps = 0
        else:
            bad_eps += 1
            if bad_eps >= patience:
                break

    if best_sd is not None:
        model.load_state_dict(best_sd)

    info = {
        "arm": arm, "seed": seed, "lr": lr, "lambda_j": lambda_j, "lambda_p": lambda_p,
        "pos_weight": round(pos_weight, 4), "best_epoch": best_ep, "best_val_edit_loss": round(best_val_loss, 5),
        "n_steps": n_steps, "mean_grad_norm": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
        "train_elapsed_s": round(time.time() - t0, 2),
    }
    return model, info


# ----------------------------------------------------------------------------------------------------------------
# 4. Benchmark Orchestrator (Single-Split QL/PEEP + 5-Fold OOF Privasis/RedacBench)
# ----------------------------------------------------------------------------------------------------------------
def _load_raw_rows_map(bench: str, sm: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        out = {}
        for sp in ("train", "val", "test"):
            for r in ql[sp]:
                ho = set((r.get("policy_original") or {}).get("hide") or [])
                hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
                kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
                r.setdefault("newly_hidden", sorted(hr - ho))
                r.setdefault("newly_permitted", sorted(ho & kr))
                r.setdefault("density_bin_reas", "medium")
                out[r["id"]] = r
        return out
    if bench == "privasis":
        return {r["id"]: r for r in C23.load_privasis_records(ROOT, sm)}
    if bench == "redacbench":
        return {r["id"]: r for r in C23.load_redacbench_records(ROOT, sm)}
    if bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        return {r["id"]: r for sp in ("train", "val", "test") for r in peep[sp]}
    raise ValueError(bench)


def run_benchmark_external(
    bench: str,
    bb_name: str,
    arms: list[str],
    seeds: list[int],
    proto: dict[str, Any],
    sm: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    t_b = time.time()
    cfg = proto["external_jepa"]
    d_in = int(proto["backbones"][bb_name]["hidden_dim"])
    ph = proto["prompts"]["placeholder"]
    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb_name
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb_name
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb_name / "external" / bench
    san_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _load_raw_rows_map(bench, sm)
    refs_list = C24.load_jsonl(ROOT / proto["runs_dir"] / "references" / f"{bench}_refs.jsonl")
    ref_map = {r["case_id"]: r for r in refs_list}

    thresholds = [
        round(float(x), 4)
        for x in np.arange(float(cfg["threshold_grid_start"]), float(cfg["threshold_grid_end"]) + 1e-6, float(cfg["threshold_grid_step"]))
    ]
    lr_grid = [float(x) for x in cfg["lr_grid"]]
    lj_grid = [float(x) for x in cfg["lambda_jepa_grid"]]
    lp_grid = [float(x) for x in cfg["lambda_group_grid"]]
    tol_pp = float(proto["selection_rule"]["retention_tolerance_pp"])

    val_log_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    is_oof = bench in ("privasis", "redacbench")
    ext_tgt = torch.load(tgt_dir / f"ext_tgt_{bench}.pt", map_location="cpu", weights_only=False)

    if not is_oof:
        tr_items = torch.load(tgt_dir / f"ext_ctx_{bench}_train.pt", map_location="cpu", weights_only=False)
        va_items = torch.load(tgt_dir / f"ext_ctx_{bench}_val.pt", map_location="cpu", weights_only=False)
        te_items = torch.load(tgt_dir / f"ext_ctx_{bench}_test.pt", map_location="cpu", weights_only=False)
        z_map = ext_tgt["z_map"]
        pca_obj = C24.TrainPCAProjector.from_state_dict(ext_tgt["pca"])
        flat_tr = _flatten_chunks(tr_items, z_lookup=z_map)
        flat_va = _flatten_chunks(va_items, z_lookup=z_map)
        folds_spec = [(-1, tr_items, va_items, te_items, flat_tr, flat_va, pca_obj)]
    else:
        all_oof = torch.load(tgt_dir / f"ext_ctx_{bench}_oof.pt", map_location="cpu", weights_only=False)
        h_map = ext_tgt["h_map"]
        fold_pcas = ext_tgt["fold_pcas"]
        folds_spec = []
        for f in range(5):
            val_f = (f + 1) % 5
            te_it = [x for x in all_oof if x["fold"] == f]
            va_it = [x for x in all_oof if x["fold"] == val_f]
            tr_it = [x for x in all_oof if x["fold"] not in (f, val_f)]
            pca_f = C24.TrainPCAProjector.from_state_dict(fold_pcas[f])
            # Project ONLY inner-train & inner-val with fold-f inner-train PCA (zero test leakage!)
            z_map_f = {}
            for it in tr_it + va_it:
                for ci in range(len(it["chunks"])):
                    key = (it["case_id"], ci)
                    z_map_f[key] = pca_f.transform(h_map[key]).to(torch.float16).cpu()
            folds_spec.append((f, tr_it, va_it, te_it, _flatten_chunks(tr_it, z_map_f), _flatten_chunks(va_it, z_map_f), pca_f))

    # Filter arms applicable to this benchmark (A0-group and A2 require verified conjunctive cue groups -> QuasiLeak only)
    run_arms = [a for a in arms if (a not in ("A0-group", "A2") or bench == "quasileak")]
    if "A0" in run_arms:
        run_arms = ["A0"] + [a for a in run_arms if a != "A0"]

    # Step A: Validation-only hyperparameter sweep on pilot seed=42 (using fold 0 for 5-fold OOF to bound sweep cleanly, then per-fold threshold calibration)
    selected_hp: dict[str, dict[str, Any]] = {}
    a0_val_ret_by_fold: dict[int, float] = {}

    f0_id, f0_tr_it, f0_va_it, _f0_te_it, f0_tr, f0_va, f0_pca = folds_spec[0]

    for arm in run_arms:
        hp_grid = []
        if arm == "A0":
            hp_grid = [(lr, 0.0, 0.0) for lr in lr_grid]
        elif arm == "A1":
            hp_grid = [(lr, lj, 0.0) for lr in lr_grid for lj in lj_grid]
        elif arm == "A1-shuffle":
            # Match A1's selected (lr, lambda_j) strictly!
            a1_hp = selected_hp.get("A1", {"lr": lr_grid[0], "lambda_j": lj_grid[0]})
            hp_grid = [(a1_hp["lr"], a1_hp["lambda_j"], 0.0)]
        elif arm == "A0-group":
            hp_grid = [(lr, 0.0, lp) for lr in lr_grid for lp in lp_grid]
        elif arm == "A2":
            a1_hp = selected_hp.get("A1", {"lr": lr_grid[0], "lambda_j": lj_grid[0]})
            hp_grid = [(a1_hp["lr"], a1_hp["lambda_j"], lp) for lp in lp_grid]

        best_cand_all = []
        for lr, lj, lp in hp_grid:
            m, info = train_one_external_model(f0_tr, f0_va, d_in, cfg, arm, lr, lj, lp, seed=42, device=device)
            v_probs, v_offs = predict_token_probs(m, f0_va_it, device=device, pos_weight=info["pos_weight"])
            thr_cands = score_val_rendered_outputs(bench, f0_va_it, raw_rows, ref_map, v_probs, v_offs, thresholds, placeholder=ph)
            base_ret = None if arm == "A0" else a0_val_ret_by_fold.get(f0_id)
            chosen_t, sel_meta = C24.select_validation_candidate(thr_cands, bench, baseline_retention=base_ret, retention_tol_pp=tol_pp)
            cand_entry = {**chosen_t, "lr": lr, "lambda_j": lj, "lambda_p": lp, "train_info": info, "sel_meta": sel_meta}
            best_cand_all.append(cand_entry)
            val_log_rows.append({
                "backbone": bb_name, "branch": "external", "benchmark": bench, "fold": f0_id, "arm": arm, "seed": 42,
                "stage": "hp_sweep", "lr": lr, "lambda_j": lj, "lambda_p": lp, "threshold": chosen_t["threshold"],
                "primary_score": chosen_t["primary_score"], "priv_score": chosen_t["priv_score"], "ret_score": chosen_t["ret_score"],
                "empty_rate": chosen_t["empty_rate"], "char_ret_ratio": chosen_t["char_ret_ratio"],
                "used_fallback": sel_meta["used_fallback"], "best_epoch": info["best_epoch"], "val_edit_loss": info["best_val_edit_loss"],
            })
            del m

        base_ret = None if arm == "A0" else a0_val_ret_by_fold.get(f0_id)
        winner, w_meta = C24.select_validation_candidate(best_cand_all, bench, baseline_retention=base_ret, retention_tol_pp=tol_pp)
        selected_hp[arm] = {"lr": winner["lr"], "lambda_j": winner["lambda_j"], "lambda_p": winner["lambda_p"]}
        if arm == "A0":
            a0_val_ret_by_fold[f0_id] = float(winner["ret_score"])
        print(
            f"  [VAL-SELECT {bb_name}/{bench}/{arm}] lr={winner['lr']} lj={winner['lambda_j']} lp={winner['lambda_p']} "
            f"thr={winner['threshold']} | prim={winner['primary_score']:.2f} priv={winner['priv_score']:.2f} ret={winner['ret_score']:.2f} (fb={w_meta['used_fallback']})",
            flush=True,
        )

    # Step B: Final Training, Per-Fold Threshold Calibration, Latent Diagnostics & Test/OOF Rendering across all seeds
    for seed in seeds:
        # Track A0 retention per fold for this seed so matched arms share exact per-fold validation constraint
        a0_ret_seed: dict[int, float] = {}
        for arm in run_arms:
            hp = selected_hp[arm]
            oof_outputs_by_view: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

            for fid, tr_it, va_it, te_it, flat_tr, flat_va, pca_f in folds_spec:
                m, info = train_one_external_model(
                    flat_tr, flat_va, d_in, cfg, arm, hp["lr"], hp["lambda_j"], hp["lambda_p"], seed=seed, device=device
                )
                # Calibrate single operating threshold on THIS fold's validation split only
                v_probs, v_offs = predict_token_probs(m, va_it, device=device, pos_weight=info["pos_weight"])
                thr_cands = score_val_rendered_outputs(bench, va_it, raw_rows, ref_map, v_probs, v_offs, thresholds, placeholder=ph)
                base_ret = None if arm == "A0" else a0_ret_seed.get(fid)
                chosen_t, sel_meta = C24.select_validation_candidate(thr_cands, bench, baseline_retention=base_ret, retention_tol_pp=tol_pp)
                if arm == "A0":
                    a0_ret_seed[fid] = float(chosen_t["ret_score"])
                frozen_thr = float(chosen_t["threshold"])

                val_log_rows.append({
                    "backbone": bb_name, "branch": "external", "benchmark": bench, "fold": fid, "arm": arm, "seed": seed,
                    "stage": "selected_final", "lr": hp["lr"], "lambda_j": hp["lambda_j"], "lambda_p": hp["lambda_p"],
                    "threshold": frozen_thr, "primary_score": chosen_t["primary_score"],
                    "priv_score": chosen_t["priv_score"], "ret_score": chosen_t["ret_score"],
                    "empty_rate": chosen_t["empty_rate"], "char_ret_ratio": chosen_t["char_ret_ratio"],
                    "used_fallback": sel_meta["used_fallback"], "best_epoch": info["best_epoch"], "val_edit_loss": info["best_val_edit_loss"],
                })

                # Record latent diagnostics on validation split (seed 42 or fold 0)
                if seed == 42 or fid <= 0:
                    ld = compute_latent_diagnostics(m, flat_va, pca_f, device=device, seed=seed)
                    diag_rows.append({
                        "backbone": bb_name, "branch": "external", "benchmark": bench, "fold": fid, "arm": arm, "seed": seed,
                        **ld, "train_elapsed_s": info["train_elapsed_s"], "best_epoch": info["best_epoch"],
                    })

                # Save seed=42 fold<=0 checkpoint for E6 live latency benchmarking
                if seed == 42 and fid <= 0 and arm in ("A0", "A1", "A2"):
                    torch.save({"state_dict": m.state_dict(), "threshold": frozen_thr, "pos_weight": info["pos_weight"], "hp": hp, "d_in": d_in}, ckpt_dir / f"{arm}_s42_f{fid}.pt")

                # Render final test/OOF sanitized text ONCE with frozen threshold
                te_probs, te_offs = predict_token_probs(m, te_it, device=device, pos_weight=info["pos_weight"])
                for it, pr, off in zip(te_it, te_probs, te_offs):
                    txt = raw_rows[it["doc_id"]]["text"]
                    ren = C24.render_external_from_token_probs(txt, off, pr, threshold=frozen_thr, placeholder=ph)
                    oof_outputs_by_view[it["policy_view"]].append({
                        "id": it["doc_id"],
                        "system": f"{bb_name}_{arm}_s{seed}",
                        "arm": arm,
                        "seed": seed,
                        "fold": fid,
                        "threshold": frozen_thr,
                        "sanitized_text": ren["sanitized_text"],
                        "n_masked_tokens": ren["n_masked_tokens"],
                        "n_total_tokens": ren["n_total_tokens"],
                        "n_merged_spans": ren["n_merged_spans"],
                        "masked_frac": ren["masked_frac"],
                    })
                del m

            # Write final sanitized JSONLs matching exact w15_eval slice filenames!
            view_to_slice = {
                ("quasileak", "orig"): "quasileak_orig",
                ("quasileak", "reas"): "quasileak_reas",
                ("privasis", "base"): "privasis_base",
                ("privasis", "smoothed"): "privasis_smoothed",
                ("redacbench", "default"): "redacbench",
                ("peep", "default"): "peep_tdev",
            }
            for view, rows in oof_outputs_by_view.items():
                sl_name = view_to_slice[(bench, view)]
                C24.write_jsonl(san_dir / f"{arm}_s{seed}__{sl_name}.jsonl", rows)

            # Quick deterministic score preview on QL / Privasis / PEEP
            if bench == "quasileak":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["orig"]]
                sc = E15.score_quasileak(te_rows, {r["id"]: r for r in oof_outputs_by_view["orig"]}, {r["id"]: r for r in oof_outputs_by_view["reas"]}, n_boot=50)
                print(f"  [TEST {bb_name}/{bench}/{arm} s{seed}] Supp={sc['suppress_newly_hidden_group_pct']['mean']:.2f} Surf={sc['surface_newly_permitted_group_pct']['mean']:.2f} Joint={sc['joint_flip_selectivity_pct']['mean']:.2f}", flush=True)
            elif bench == "privasis":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["base"]]
                sc = E15.score_privasis_zero(te_rows, {r["id"]: r for r in oof_outputs_by_view["base"]}, {r["id"]: r for r in oof_outputs_by_view["smoothed"]}, n_boot=50)
                print(f"  [OOF  {bb_name}/{bench}/{arm} s{seed}] Drop={sc['base']['drop_macro_pct']['mean']:.2f} AnyLeak={sc['base']['case_any_leak_pct']['mean']:.2f} Keep={sc['base']['keep_macro_pct']['mean']:.2f} Flip={sc['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f}", flush=True)
            elif bench == "peep":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["default"]]
                sc = E15.score_peep_slice(te_rows, {r["id"]: r for r in oof_outputs_by_view["default"]}, judges=None, n_boot=50)
                print(f"  [TEST {bb_name}/{bench}/{arm} s{seed}] CaseLeak={sc['case_leak_pct']['mean']:.2f} ShareFM={sc['share_false_mask_pct']:.2f}", flush=True)
            elif bench == "redacbench":
                avg_mf = float(np.mean([r["masked_frac"] for r in oof_outputs_by_view["default"]]))
                print(f"  [OOF  {bb_name}/{bench}/{arm} s{seed}] Rendered {len(oof_outputs_by_view['default'])} docs (avg masked_frac={avg_mf:.3f}, awaiting gpt-oss-120b judge)", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    return {"benchmark": bench, "elapsed_s": round(time.time() - t_b, 2), "selected_hp": selected_hp, "val_rows": val_log_rows, "diag_rows": diag_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2", choices=["BB1", "BB2"])
    ap.add_argument("--benchmarks", default="quasileak,privasis,redacbench,peep")
    ap.add_argument("--arms", default="A0,A1,A1-shuffle,A0-group,A2")
    ap.add_argument("--seeds", default="15,42,67")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_all = time.time()
    proto = C24.load_protocol(args.protocol)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_val, all_diag = [], []
    summary: dict[str, Any] = {"backbone": args.backbone, "arms": arms, "seeds": seeds, "benchmarks": {}}
    for b in benches:
        print(f"\n================ EXTERNAL JEPA [{args.backbone} / {b}] ================", flush=True)
        res = run_benchmark_external(b, args.backbone, arms, seeds, proto, sm, device=args.device)
        all_val.extend(res["val_rows"])
        all_diag.extend(res["diag_rows"])
        summary["benchmarks"][b] = {"elapsed_s": res["elapsed_s"], "selected_hp": res["selected_hp"]}

    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    C24.write_csv(met_dir / f"validation_external_{args.backbone}.csv", all_val)
    C24.write_csv(met_dir / f"diagnostics_external_{args.backbone}.csv", all_diag)
    summary["total_elapsed_s"] = round(time.time() - t_all, 2)
    C24.write_json(log_dir / f"external_{args.backbone}_summary.json", summary)
    print(f"\nW24_EXTERNAL_DONE ({args.backbone}) in {summary['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
