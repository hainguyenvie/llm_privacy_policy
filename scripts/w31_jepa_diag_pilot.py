"""Week 31 — Mechanistic JEPA Diagnostic Pilot (A1-J_v2 vs A1 vs W31 A1-J on Llama-3.1-8B).

Diagnoses why CR-JEPA had strong gains on QuasiLeak (+1.4 to +7.6 pp) yet near-zero gains on
Privasis-Zero, RedacBench, and PEEP, and tests 3 strictly train-only, zero-leakage fixes:
  1. Train-only frozen-backbone JEPA predictor warm-start (10 epochs on cached L16 prefix states,
     strictly within `fold != f` train splits; prevents cold-start coin-flip sign_d on short runs).
  2. Train-only variance-normalized CR-JEPA (`L_m / var_m + beta * L_d / var_d`) combined with
     step-0 train-only gradient-norm calibration (`lambda_eff = clip(0.5 * ||∇SFT|| / ||∇L_J||, 0.1, 2.0)`)
     so `L_d` is no longer drowned out 4x-65x by SFT / L_m on RB & PZ.
  3. Uniformly interleaved Privasis-Zero `(base, flip)` + `(base, smoothed)` schedule across all 120 steps
     (exact same 480 paired units / 960 views; prevents Epoch 2 from shutting off `L_d` and erasing `S_d`).

Also evaluates BOTH:
  - Standard single-policy benchmark metrics (PZ Any-Leak/Keep/H-F1, RB Sec/Util/micro F1, PEEP Leak/Qual/ATC), AND
  - Held-out paired policy-switch selectivity on PZ & PEEP (comparing A1, W31 A1-J, and A1-J_v2 side-by-side).

All outputs are written strictly under `runs/w31_diag/` and `reports/week31_data/jepa_diag_summary.{md,json}`
without touching or overwriting any canonical Week 31 checkpoint or prediction file.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import get_peft_model
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w16_lib as L16  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402
import w31_judge_and_score as J31  # noqa: E402
import w31_train_and_decode as T31  # noqa: E402

DIAG_ROOT = ROOT / "runs/w31_diag"
CKPT_ROOT = DIAG_ROOT / "checkpoints/llama8b"
SAN_ROOT = DIAG_ROOT / "sanitized/llama8b"
JUDGE_ROOT = DIAG_ROOT / "judged/llama8b"


def _to_py_floats(d: dict[str, Any]) -> dict[str, float]:
    return {k: round(float(v), 5) for k, v in d.items()}


def _compute_train_target_vars(
    train_units: list[dict[str, Any]],
    r_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
) -> tuple[float, float]:
    """Compute strictly train-only E[||m*||^2] and E[||d*||^2] over valid counterfactual pairs."""
    ms, ds = [], []
    for u in train_units:
        if not bool(u.get("diff_valid", False)):
            continue
        vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        c0, c1 = vs[0]["case_id"], vs[1]["case_id"]
        if c0 not in r_map or c1 not in r_map:
            continue
        bv = bv_map[c0] & bv_map[c1]
        if not bool(bv.any().item()):
            continue
        r0, r1 = r_map[c0][bv].float(), r_map[c1][bv].float()
        ms.append(float((0.5 * (r0 + r1)).pow(2).mean().item()))
        ds.append(float((0.5 * (r0 - r1)).pow(2).mean().item()))
    var_m = float(np.mean(ms)) if ms else 1.0
    var_d = float(np.mean(ds)) if ds else 1.0
    return max(1e-4, var_m), max(1e-4, var_d)


def compute_varnorm_jepa_loss(
    r1_hat: torch.Tensor,
    r2_hat: torch.Tensor,
    t1_star: torch.Tensor,
    t2_star: torch.Tensor,
    common_valid: torch.Tensor,
    diff_valid: bool,
    var_m: float,
    var_d: float,
    beta: float = 2.0,
) -> dict[str, torch.Tensor]:
    out = C25.loss_counterfactual_residual(r1_hat, r2_hat, t1_star, t2_star, common_valid, beta=float(beta))
    lm_norm = out["loss_m"] / float(var_m)
    ld_norm = out["loss_d"] / float(var_d)
    if diff_valid:
        loss = (2.0 / (1.0 + float(beta))) * (lm_norm + float(beta) * ld_norm)
        return {"loss": loss, "loss_m": out["loss_m"], "loss_d": out["loss_d"], "lm_norm": lm_norm, "ld_norm": ld_norm}
    return {"loss": lm_norm, "loss_m": out["loss_m"], "loss_d": out["loss_d"].detach(), "lm_norm": lm_norm, "ld_norm": ld_norm.detach()}


# ----------------------------------------------------------------------------------------------------------------
# 1. D6 Frozen-Backbone Learnability Probe (Held-out val split, raw vs var-norm)
# ----------------------------------------------------------------------------------------------------------------
def run_d6_probe(proto: dict[str, Any], device: str = "cuda:0", force: bool = False) -> dict[str, Any]:
    out_fp = DIAG_ROOT / "d6_probe.json"
    if out_fp.exists() and not force:
        print(f"[SKIP D6] Already exists -> {out_fp}", flush=True)
        return json.loads(out_fp.read_text(encoding="utf-8"))

    sm = D31._load_split_manifest(proto)
    mcfg = proto["backbones"]["llama8b"]
    tok = D31.load_backbone_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    base = W28.load_backbone_model(mcfg, device=device)
    base.eval()

    results: dict[str, Any] = {}
    for bench in ("quasileak", "privasis", "redacbench", "peep"):
        t0 = time.time()
        units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
        td = torch.load(D31.target_cache_path(proto, "llama8b", bench), map_location="cpu", weights_only=False)
        bv_map = td["bin_valid"]
        if td.get("is_oof"):
            valid_u = [u for u in units if int(u["fold"]) != 0 and u["diff_valid"]]
            r_map = td["r_star_by_fold"][0]
        else:
            valid_u = [u for u in units if u["diff_valid"]]
            r_map = td["r_star"]
        valid_u = valid_u[:180]
        n_tr = int(0.8 * len(valid_u))
        tr_u, va_u = valid_u[:n_tr], valid_u[n_tr:]

        all_vs = []
        for u in tr_u + va_u:
            vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
            all_vs.extend(vs)
        hs_list = D31._extract_layer_batched(base, 16, pad_id, [v["prefix_ids"] for v in all_vs], torch.device(device), max_tokens_per_batch=6144)

        pref_cache = {}
        for v, hs in zip(all_vs, hs_list):
            plen = len(v["prefix_ids"])
            a_live = torch.zeros((16, 4096), dtype=torch.float32)
            sval = torch.zeros(16, dtype=torch.bool)
            for j, ((sj, ej), ok) in enumerate(zip(v["doc_bin_spans"], v["slot_valid"])):
                if ok and ej > sj and 0 <= sj and ej <= plen:
                    a_live[j] = hs[sj:ej].float().mean(dim=0)
                    sval[j] = True
            pref_cache[v["case_id"]] = (a_live.to(torch.float16), hs[:plen].to(torch.float16), sval)
        del hs_list

        tr_pairs = [(vs[0]["case_id"], vs[1]["case_id"]) for u in tr_u for vs in [u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]] if vs[0]["case_id"] in r_map and vs[1]["case_id"] in r_map]
        va_pairs = [(vs[0]["case_id"], vs[1]["case_id"]) for u in va_u for vs in [u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]] if vs[0]["case_id"] in r_map and vs[1]["case_id"] in r_map]
        var_m, var_d = _compute_train_target_vars(tr_u, r_map, bv_map)

        def _run_batch(pred, aqb, cids):
            B = len(cids)
            max_p = max(pref_cache[c][1].shape[0] for c in cids)
            a_live = torch.stack([pref_cache[c][0] for c in cids]).to(device, torch.float32)
            sval = torch.stack([pref_cache[c][2] for c in cids]).to(device, torch.bool)
            h_pref = torch.zeros((B, max_p, 4096), dtype=torch.bfloat16, device=device)
            ppad = torch.ones((B, max_p), dtype=torch.bool, device=device)
            for bi, c in enumerate(cids):
                hp = pref_cache[c][1]
                h_pref[bi, : hp.shape[0]] = hp.to(device, torch.bfloat16)
                ppad[bi, : hp.shape[0]] = False
            q_in = a_live + aqb.unsqueeze(0)
            q_pad = ~sval
            ap = q_pad.all(dim=-1)
            if ap.any():
                q_pad = q_pad.clone(); q_pad[ap, 0] = False
            r_hat = pred(q_in, h_pref, q_pad_mask=q_pad, pref_pad_mask=ppad)
            return r_hat * sval.unsqueeze(-1).float(), sval

        bench_res: dict[str, Any] = {"n_tr": len(tr_pairs), "n_va": len(va_pairs), "var_m": round(var_m, 4), "var_d": round(var_d, 4), "ratio_d_m": round(var_d / var_m, 4)}
        for mode in ("raw_beta2", "var_norm_beta2"):
            C25.seed_everything(42)
            pred = C25.AnchorPrefixPredictor(d_in=4096, width=256, latent_dim=256, n_blocks=2, n_heads=4, ffn_dim=1024, dropout=0.10).to(device)
            aqb = nn.Parameter(torch.randn(16, 4096, dtype=torch.float32, device=device) * 0.02)
            opt = torch.optim.AdamW(list(pred.parameters()) + [aqb], lr=1e-3, weight_decay=1e-4)
            for ep in range(15):
                pred.train()
                order = np.random.default_rng(42 + ep).permutation(len(tr_pairs)).tolist()
                for i in range(0, len(order), 8):
                    sub = [tr_pairs[j] for j in order[i : i + 8]]
                    c0s = [x[0] for x in sub]; c1s = [x[1] for x in sub]
                    r_all, sv_all = _run_batch(pred, aqb, c0s + c1s)
                    M = len(sub)
                    t0_t = torch.stack([r_map[c] for c in c0s]).to(device, torch.float32)
                    t1_t = torch.stack([r_map[c] for c in c1s]).to(device, torch.float32)
                    bv = torch.stack([bv_map[c0] & bv_map[c1] for c0, c1 in sub]).to(device, torch.bool) & sv_all[:M] & sv_all[M:]
                    if mode == "raw_beta2":
                        loss = C25.loss_counterfactual_residual(r_all[:M], r_all[M:], t0_t, t1_t, bv, beta=2.0)["loss"]
                    else:
                        loss = compute_varnorm_jepa_loss(r_all[:M], r_all[M:], t0_t, t1_t, bv, True, var_m, var_d, beta=2.0)["loss"]
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(pred.parameters()) + [aqb], 1.0); opt.step()
            pred.eval()
            pm = {}
            with torch.no_grad():
                for i in range(0, len(va_pairs), 8):
                    sub = va_pairs[i : i + 8]
                    r_all, _ = _run_batch(pred, aqb, [x[0] for x in sub] + [x[1] for x in sub])
                    M = len(sub)
                    for j, (c0, c1) in enumerate(sub):
                        pm[c0] = r_all[j].float().cpu(); pm[c1] = r_all[M + j].float().cpu()
            sk = _to_py_floats(W28._eval_residual_skill(pm, r_map, bv_map, va_pairs))
            bench_res[mode] = sk
            print(f"  [D6 {bench:10s} | {mode:14s}] vm={var_m:.3f} vd={var_d:.3f} -> VAL: {sk} ({time.time()-t0:.0f}s)", flush=True)
        results[bench] = bench_res
        del pref_cache
        gc.collect(); torch.cuda.empty_cache()

    del base
    gc.collect(); torch.cuda.empty_cache()
    C25.write_json(out_fp, results)
    print(f"[D6 DONE] -> {out_fp}", flush=True)
    return results


# ----------------------------------------------------------------------------------------------------------------
# 2. Train A1-J_v2 (Warm-Start Head + Variance-Matched L_m/L_d + Train-Only Grad Calibration + Interleaved PZ)
# ----------------------------------------------------------------------------------------------------------------
def _warmstart_jepa_head(
    base: nn.Module,
    wrapper: W29.W29AuxCRJEPAWrapper,
    train_units: list[dict[str, Any]],
    r_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    var_m: float,
    var_d: float,
    pad_id: int,
    device: str,
    n_epochs: int = 10,
) -> dict[str, Any]:
    """Pre-fit ONLY `anchor_query_bias + predictor` on frozen train-only L16 prefix states."""
    t0 = time.time()
    valid_u = [u for u in train_units if bool(u.get("diff_valid", False))]
    # Cap cached prefix sequences at 260 pairs (~520 views) to keep RAM < 8 GB and time < 30s
    valid_u = valid_u[:260]
    all_vs = []
    pairs = []
    for u in valid_u:
        vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        if vs[0]["case_id"] in r_map and vs[1]["case_id"] in r_map:
            all_vs.extend(vs)
            pairs.append((vs[0]["case_id"], vs[1]["case_id"]))

    base.eval()
    hs_list = D31._extract_layer_batched(base, 16, pad_id, [v["prefix_ids"] for v in all_vs], torch.device(device), max_tokens_per_batch=6144)
    pref_cache = {}
    for v, hs in zip(all_vs, hs_list):
        plen = len(v["prefix_ids"])
        a_live = torch.zeros((16, 4096), dtype=torch.float32)
        sval = torch.zeros(16, dtype=torch.bool)
        for j, ((sj, ej), ok) in enumerate(zip(v["doc_bin_spans"], v["slot_valid"])):
            if ok and ej > sj and 0 <= sj and ej <= plen:
                a_live[j] = hs[sj:ej].float().mean(dim=0)
                sval[j] = True
        pref_cache[v["case_id"]] = (a_live.to(torch.float16), hs[:plen].to(torch.float16), sval)
    del hs_list

    head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
    opt = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)

    def _run_batch(cids):
        B = len(cids)
        max_p = max(pref_cache[c][1].shape[0] for c in cids)
        a_live = torch.stack([pref_cache[c][0] for c in cids]).to(device, torch.float32)
        sval = torch.stack([pref_cache[c][2] for c in cids]).to(device, torch.bool)
        h_pref = torch.zeros((B, max_p, 4096), dtype=torch.bfloat16, device=device)
        ppad = torch.ones((B, max_p), dtype=torch.bool, device=device)
        for bi, c in enumerate(cids):
            hp = pref_cache[c][1]
            h_pref[bi, : hp.shape[0]] = hp.to(device, torch.bfloat16)
            ppad[bi, : hp.shape[0]] = False
        q_in = a_live + wrapper.anchor_query_bias.unsqueeze(0)
        q_pad = ~sval
        ap = q_pad.all(dim=-1)
        if ap.any():
            q_pad = q_pad.clone(); q_pad[ap, 0] = False
        r_hat = wrapper.predictor(q_in, h_pref, q_pad_mask=q_pad, pref_pad_mask=ppad)
        return r_hat * sval.unsqueeze(-1).float(), sval

    for ep in range(n_epochs):
        wrapper.predictor.train()
        order = np.random.default_rng(42 + ep).permutation(len(pairs)).tolist()
        for i in range(0, len(order), 8):
            sub = [pairs[j] for j in order[i : i + 8]]
            c0s = [x[0] for x in sub]; c1s = [x[1] for x in sub]
            r_all, sv_all = _run_batch(c0s + c1s)
            M = len(sub)
            t0_t = torch.stack([r_map[c] for c in c0s]).to(device, torch.float32)
            t1_t = torch.stack([r_map[c] for c in c1s]).to(device, torch.float32)
            bv = torch.stack([bv_map[c0] & bv_map[c1] for c0, c1 in sub]).to(device, torch.bool) & sv_all[:M] & sv_all[M:]
            loss = compute_varnorm_jepa_loss(r_all[:M], r_all[M:], t0_t, t1_t, bv, True, var_m, var_d, beta=2.0)["loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head_params, 1.0); opt.step()

    wrapper.predictor.eval()
    pm = {}
    with torch.no_grad():
        for i in range(0, min(60, len(pairs)), 8):
            sub = pairs[i : i + 8]
            r_all, _ = _run_batch([x[0] for x in sub] + [x[1] for x in sub])
            M = len(sub)
            for j, (c0, c1) in enumerate(sub):
                pm[c0] = r_all[j].float().cpu(); pm[c1] = r_all[M + j].float().cpu()
    ws_sk = _to_py_floats(W28._eval_residual_skill(pm, r_map, bv_map, pairs[: min(60, len(pairs))]))
    del pref_cache
    gc.collect(); torch.cuda.empty_cache()
    return {"n_pairs": len(pairs), "epochs": n_epochs, "elapsed_s": round(time.time() - t0, 1), "warmstart_skill": ws_sk}


def train_v2_bench(proto: dict[str, Any], bench: str, device: str = "cuda:0", force: bool = False) -> None:
    mcfg = proto["backbones"]["llama8b"]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    folds = [str(f) for f in bcfg["folds"]]

    tok = D31.load_backbone_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
    td = torch.load(D31.target_cache_path(proto, "llama8b", bench), map_location="cpu", weights_only=False)
    bv_map = td["bin_valid"]

    for fv in folds:
        fold_tag = "full" if not is_oof else f"f{fv}"
        out_dir = CKPT_ROOT / bench / f"A1-J_v2_s{seed}_{fold_tag}"
        lora_out = out_dir / "lora"
        meta_out = out_dir / "meta.json"
        if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
            print(f"[SKIP V2 TRAIN] {bench}/{fold_tag} already exists", flush=True)
            continue

        if is_oof:
            f_int = int(fv)
            train_units = [u for u in all_units if int(u["fold"]) != f_int]
            r_map = td["r_star_by_fold"][f_int]
        else:
            f_int = -1
            train_units = list(all_units)
            r_map = td["r_star"]

        var_m, var_d = _compute_train_target_vars(train_units, r_map, bv_map)

        # Build flat training stream (EXACT same view budget as W31 A1/A1-J!)
        # For Privasis-Zero: INTERLEAVE all 240 Epoch-1 (base, flip) + 240 Epoch-2 (base, smoothed) uniformly across all 120 steps!
        stream_items: list[tuple[list[dict[str, Any]], bool]] = []
        epochs = int(bcfg["epochs_paired"])
        if bench == "privasis":
            for u in train_units:
                stream_items.append((u["views_by_epoch"][0], bool(u["diff_valid_by_epoch"][0])))
                stream_items.append((u["views_by_epoch"][1], bool(u["diff_valid_by_epoch"][1])))
            rng_s = np.random.default_rng(seed)
            perm = rng_s.permutation(len(stream_items)).tolist()
            stream_items = [stream_items[i] for i in perm]
        else:
            for ep in range(epochs):
                rng_s = np.random.default_rng(seed + ep)
                order = rng_s.permutation(len(train_units)).tolist()
                for idx_i in order:
                    u = train_units[idx_i]
                    stream_items.append((u["views"], bool(u.get("diff_valid", False))))

        eff_views = int(hp["eff_batch_views"])
        total_opt_steps = max(1, (len(stream_items) * 2 + eff_views - 1) // eff_views)
        warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
        min_mult = float(hp["lr_min_mult"])
        beta_j = float(hp["jepa_beta"])

        t0 = time.time()
        print(f"\n==== [W31 DIAG TRAIN A1-J_v2 | {bench} | {fold_tag}] items={len(stream_items)} steps={total_opt_steps} var_m={var_m:.3f} var_d={var_d:.3f} ====", flush=True)
        C25.seed_everything(seed)
        base = W28.load_backbone_model(mcfg, device=device)

        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        llm = get_peft_model(base, T31._build_lora_cfg(mcfg, hp))
        wrapper = W29.W29AuxCRJEPAWrapper(
            llm=llm, primary_layer=16, hidden_dim=4096, k_slots=16, latent_dim=256,
            predictor_width=256, predictor_blocks=2, predictor_heads=4, predictor_ffn_dim=1024, predictor_dropout=0.10,
        ).to(device)

        # Fix 1: Frozen-backbone train-only JEPA predictor warm-start!
        ws_meta = _warmstart_jepa_head(base, wrapper, train_units, r_map, bv_map, var_m, var_d, pad_id, device, n_epochs=10)
        print(f"  [WARMSTART {bench}/{fold_tag}] {ws_meta}", flush=True)

        # Fix 2: Step-0 train-only gradient-norm calibration on early LoRA (L0-15) -> target ||∇(λ L_J_v2)|| ≈ 0.50 * ||∇SFT_L0-15||
        early_lora = [p for n, p in llm.named_parameters() if p.requires_grad and any(f".layers.{k}." in n for k in range(16))]
        wrapper.train()
        cal_sft, cal_j = [], []
        cal_pairs = [(vs, dv) for vs, dv in stream_items if dv][:6]
        for u_views, _ in cal_pairs:
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            ml = max(len(s) for s in seqs)
            ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((2, ml), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
            # Forward 1: SFT gradient norm on early LoRA (separate forward avoids checkpoint recompute mismatch!)
            logits_s = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            ls = [W26._compute_sft_view_loss(F.cross_entropy(logits_s[bi, len(v["prefix_ids"]) - 1 : len(v["prefix_ids"]) - 1 + len(v["answer_ids"]), :].float(), torch.tensor(v["answer_ids"], dtype=torch.long, device=device), reduction="none"), v, use_bal=True) for bi, v in enumerate(u_views)]
            l_sft = torch.stack(ls).mean()
            gs = torch.autograd.grad(l_sft, early_lora, retain_graph=False, allow_unused=True)
            ns = torch.cat([(g.reshape(-1).float() if g is not None else torch.zeros(1, device=device)) for g in gs]).norm().item()
            del logits_s, l_sft, gs

            # Forward 2: Variance-normalized CR-JEPA gradient norm on early LoRA (prefix-only!)
            p_seqs = [v["prefix_ids"] for v in u_views]
            pml = max(len(s) for s in p_seqs)
            pii = torch.full((2, pml), pad_id, dtype=torch.long, device=device)
            pam = torch.zeros((2, pml), dtype=torch.long, device=device)
            for bi, s in enumerate(p_seqs):
                pii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); pam[bi, : len(s)] = 1
            wrapper._capture_active = True
            wrapper._prefix_bounds = [(0, len(v["prefix_ids"])) for v in u_views]
            wrapper._doc_bins_batch = [v["doc_bin_spans"] for v in u_views]
            wrapper._slot_valid_batch = [v["slot_valid"] for v in u_views]
            wrapper._last_r_hat = None
            _ = wrapper.llm(input_ids=pii, attention_mask=pam, use_cache=False)
            wrapper._capture_active = False
            c0, c1 = u_views[0]["case_id"], u_views[1]["case_id"]
            t0_s = r_map[c0].unsqueeze(0).to(device, torch.float32)
            t1_s = r_map[c1].unsqueeze(0).to(device, torch.float32)
            bv_p = (bv_map[c0] & bv_map[c1]).unsqueeze(0).to(device, torch.bool)
            l_j = compute_varnorm_jepa_loss(wrapper._last_r_hat[0:1], wrapper._last_r_hat[1:2], t0_s, t1_s, bv_p, True, var_m, var_d, beta=beta_j)["loss"]
            gj = torch.autograd.grad(l_j, early_lora, retain_graph=False, allow_unused=True)
            nj = torch.cat([(g.reshape(-1).float() if g is not None else torch.zeros(1, device=device)) for g in gj]).norm().item()
            del l_j, gj
            if ns > 0 and nj > 0:
                cal_sft.append(ns); cal_j.append(nj)
        g_sft_0 = float(np.mean(cal_sft)) if cal_sft else 1.0
        g_j_0 = float(np.mean(cal_j)) if cal_j else 1.0
        # Target 0.50x SFT norm on L0-15 (matching QuasiLeak's healthy ~0.5-0.8x range!), bounded cleanly in [0.10, 2.00]
        lam_eff = float(np.clip(0.50 * g_sft_0 / max(1e-6, g_j_0), 0.10, 2.00))
        print(f"  [GRAD CALIB {bench}/{fold_tag}] ||∇SFT_0||={g_sft_0:.4f} ||∇J_v2_0||={g_j_0:.4f} -> lambda_eff={lam_eff:.4f}", flush=True)
        torch.cuda.empty_cache()

        lora_params = [p for p in llm.parameters() if p.requires_grad]
        head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
            {"params": head_params, "lr": 5.0e-4, "weight_decay": float(hp["head_weight_decay"])},
        ])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_opt_steps - warmup))))),
        )
        opt.zero_grad(set_to_none=True)
        opt_step = accum = 0
        sft_h, j_h, lm_h, ld_h = [], [], [], []
        n_da = n_dm = 0

        for idx_i, (u_views, u_diff_valid) in enumerate(stream_items):
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            ml = max(len(s) for s in seqs)
            ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((2, ml), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
            wrapper._capture_active = True
            wrapper._prefix_bounds = [(0, len(v["prefix_ids"])) for v in u_views]
            wrapper._doc_bins_batch = [v["doc_bin_spans"] for v in u_views]
            wrapper._slot_valid_batch = [v["slot_valid"] for v in u_views]
            wrapper._last_r_hat = None
            try:
                logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            finally:
                wrapper._capture_active = False

            ls = []
            for bi, v in enumerate(u_views):
                a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                st = len(v["prefix_ids"])
                ce = F.cross_entropy(logits[bi, st - 1 : st - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
                ls.append(W26._compute_sft_view_loss(ce, v, use_bal=True))
            l_sft = torch.stack(ls).mean()
            c0, c1 = u_views[0]["case_id"], u_views[1]["case_id"]
            t0_s = r_map[c0].unsqueeze(0).to(device, torch.float32)
            t1_s = r_map[c1].unsqueeze(0).to(device, torch.float32)
            bv_p = (bv_map[c0] & bv_map[c1]).unsqueeze(0).to(device, torch.bool)
            jout = compute_varnorm_jepa_loss(wrapper._last_r_hat[0:1], wrapper._last_r_hat[1:2], t0_s, t1_s, bv_p, diff_valid=u_diff_valid, var_m=var_m, var_d=var_d, beta=beta_j)
            tot = l_sft + lam_eff * jout["loss"]
            (tot * (2.0 / float(eff_views))).backward()

            sft_h.append(float(l_sft.item()))
            j_h.append(float(jout["loss"].item()))
            lm_h.append(float(jout["loss_m"].item()))
            if u_diff_valid:
                n_da += 1; ld_h.append(float(jout["loss_d"].item()))
            else:
                n_dm += 1
            accum += 2

            if accum >= eff_views or idx_i == len(stream_items) - 1:
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(hp["grad_clip_norm"]))
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    print(f"  [V2 {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] sft={np.mean(sft_h[-32:]):.4f} j_vn={np.mean(j_h[-32:]):.4f} L_m={np.mean(lm_h[-32:]):.4f} L_d={np.mean(ld_h[-32:]) if ld_h else 0:.4f}", flush=True)

        # Post-train latent skill check on 60 train pairs
        wrapper.eval()
        pm, ps_eval = {}, []
        with torch.no_grad():
            for u in [x for x in train_units if x.get("diff_valid")][:60]:
                vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
                c0, c1 = vs[0]["case_id"], vs[1]["case_id"]
                if c0 not in r_map or c1 not in r_map: continue
                pl = [vs[0]["prefix_ids"], vs[1]["prefix_ids"]]
                ml = max(len(x) for x in pl)
                ii = torch.full((2, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((2, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(pl):
                    ii[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); am[bi, : len(x)] = 1
                wrapper._capture_active = True
                wrapper._prefix_bounds = [(0, len(x)) for x in pl]
                wrapper._doc_bins_batch = [vs[0]["doc_bin_spans"], vs[1]["doc_bin_spans"]]
                wrapper._slot_valid_batch = [vs[0]["slot_valid"], vs[1]["slot_valid"]]
                wrapper._last_r_hat = None
                _ = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
                wrapper._capture_active = False
                rh = wrapper._last_r_hat.float().cpu()
                pm[c0] = rh[0]; pm[c1] = rh[1]; ps_eval.append((c0, c1))
        post_sk = _to_py_floats(W28._eval_residual_skill(pm, r_map, bv_map, ps_eval))

        out_dir.mkdir(parents=True, exist_ok=True)
        llm.save_pretrained(lora_out)
        wrapper.save_jepa_head(out_dir / "jepa_head.pt")
        wrapper.remove_hook()

        # Measure LoRA weight shift vs matched W31 A1
        a1_lora = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s{seed}_{fold_tag}/lora/adapter_model.safetensors"
        dw_early = dw_late = None
        if a1_lora.exists():
            w1 = load_file(str(a1_lora))
            w2 = load_file(str(lora_out / "adapter_model.safetensors"))
            ed, en, ld_s, ln_s = [], [], [], []
            for k in w1:
                if k not in w2: continue
                df = (w2[k].float() - w1[k].float()).pow(2).sum().item()
                nm = w1[k].float().pow(2).sum().item()
                parts = k.split(".")
                lidx = next((int(parts[i + 1]) for i, p in enumerate(parts) if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit()), None)
                if lidx is not None and lidx < 16:
                    ed.append(df); en.append(nm)
                elif lidx is not None:
                    ld_s.append(df); ln_s.append(nm)
            dw_early = round(100.0 * (sum(ed) ** 0.5) / max(1e-9, sum(en) ** 0.5), 2)
            dw_late = round(100.0 * (sum(ld_s) ** 0.5) / max(1e-9, sum(ln_s) ** 0.5), 2)

        meta = {
            "bench": bench, "fold": fold_tag, "opt_steps": opt_step,
            "var_m": round(var_m, 5), "var_d": round(var_d, 5),
            "g_sft_0": round(g_sft_0, 5), "g_j_0": round(g_j_0, 5), "lambda_eff": round(lam_eff, 5),
            "warmstart": ws_meta, "post_train_skill": post_sk,
            "n_diff_active": n_da, "n_diff_masked": n_dm,
            "final_sft_loss": round(float(np.mean(sft_h[-32:])), 5),
            "final_loss_m": round(float(np.mean(lm_h[-32:])), 5),
            "final_loss_d_active": round(float(np.mean(ld_h[-32:])), 5) if ld_h else None,
            "dw_vs_A1_L0_15_pct": dw_early, "dw_vs_A1_L16_31_pct": dw_late,
            "elapsed_s": round(time.time() - t0, 1),
        }
        C25.write_json(meta_out, meta)
        print(f"  [TRAINED V2 {bench}/{fold_tag}] post_skill={post_sk} ΔW(L0-15)={dw_early}% time={meta['elapsed_s']}s", flush=True)
        del wrapper, llm, base, opt, sched
        gc.collect(); torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 3. Decode A1-J_v2 (Standard Slices + Held-Out Paired Policy-Switch Probe on PEEP & PZ for A1, A1-J, A1-J_v2)
# ----------------------------------------------------------------------------------------------------------------
def decode_v2_and_policy_switch(proto: dict[str, Any], force: bool = False) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mcfg = proto["backbones"]["llama8b"]
    pr = proto["prompts"]
    sm = D31._load_split_manifest(proto)
    tok = D31.load_backbone_tokenizer(mcfg)
    max_len = int(mcfg["max_seq_len"])
    seed = int(proto["seed"])

    llm = LLM(
        model=mcfg["local_dir"],
        tokenizer=mcfg["local_dir"],
        tensor_parallel_size=1,
        max_model_len=max_len,
        gpu_memory_utilization=0.88,
        dtype="bfloat16",
        enforce_eager=True,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=4,
    )
    uid = 1

    # A. Standard eval slices for A1-J_v2 across peep, privasis, redacbench
    for bench in ("peep", "privasis", "redacbench"):
        bcfg = proto["datasets"][bench]
        is_oof = bool(bcfg["is_oof"])
        slice_tasks = T31._eval_tasks_for_bench(bench, proto, sm)
        sdir = SAN_ROOT / bench
        sdir.mkdir(parents=True, exist_ok=True)
        for sl, tasks in slice_tasks.items():
            out_fp = sdir / f"A1-J_v2__{sl}.jsonl"
            if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
                print(f"[SKIP V2 DECODE] {out_fp.name}", flush=True)
                continue
            t0 = time.time()
            rows_by_id = {}
            if not is_oof:
                lp = CKPT_ROOT / bench / f"A1-J_v2_s{seed}_full/lora"
                if not (lp / "adapter_config.json").exists():
                    print(f"[MISSING V2 LORA] {lp}", flush=True); continue
                req = LoRARequest(f"v2_{bench}_full_{uid}", uid, str(lp)); uid += 1
                prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg, max_len, tasks)
                outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
                for t, o in zip(tasks, outs):
                    clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                    rows_by_id[t["id"]] = {"id": t["id"], "fold": t["fold"], "policy_view": t["policy_view"], "sanitized_text": clean, "is_empty": bool(fl["is_empty"]), "truncated": (o.outputs[0].finish_reason == "length"), "n_gen_tokens": len(o.outputs[0].token_ids)}
            else:
                ok_all = True
                for f in range(5):
                    lp = CKPT_ROOT / bench / f"A1-J_v2_s{seed}_f{f}/lora"
                    if not (lp / "adapter_config.json").exists():
                        ok_all = False; break
                    f_tasks = [t for t in tasks if int(t["fold"]) == f]
                    req = LoRARequest(f"v2_{bench}_f{f}_{uid}", uid, str(lp)); uid += 1
                    prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg, max_len, f_tasks)
                    outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
                    for t, o in zip(f_tasks, outs):
                        clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                        rows_by_id[t["id"]] = {"id": t["id"], "fold": f, "policy_view": t["policy_view"], "sanitized_text": clean, "is_empty": bool(fl["is_empty"]), "truncated": (o.outputs[0].finish_reason == "length"), "n_gen_tokens": len(o.outputs[0].token_ids)}
                if not ok_all:
                    print(f"[INCOMPLETE V2 OOF] {bench}", flush=True); continue
            C25.write_jsonl(out_fp, [rows_by_id[t["id"]] for t in tasks])
            print(f"  [DECODED V2 {bench}/{sl}] n={len(tasks)} in {round(time.time()-t0,1)}s", flush=True)

    # B. Held-out Counterfactual Policy-Switch Probe on Privasis-Zero (n=300 OOF synthetic flip view!)
    # Tests whether A1 vs A1-J vs A1-J_v2 properly FLIP their sanitization when the held-out policy flips!
    pz_rows = C23.load_privasis_records(ROOT, sm)
    pz_flip_tasks = []
    pz_flip_meta = []
    for r in pz_rows:
        fl = W26._make_privasis_synthetic_flip(r, placeholder=pr["placeholder"])
        if fl is None:
            continue
        pz_flip_tasks.append({"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": fl["policy"], "policy_view": "flip"})
        # Track which spans became newly forbidden vs newly permitted!
        orig_forb = set()
        for x in (r.get("drop_attrs") or []) + (r.get("abstract_attrs") or []):
            for v in L16.extract_privasis_values(x.get("value")):
                if v: orig_forb.add(v)
        orig_keep = set()
        for x in (r.get("keep_attrs") or []):
            for v in L16.extract_privasis_values(x.get("value")):
                if v: orig_keep.add(v)
        # Re-extract flipped protected/permitted substrings from char spans
        txt = r["text"]
        flip_forb = {txt[a:b] for a, b, _ in fl["rend"]["merged_prot"] if b > a}
        flip_perm = {txt[a:b] for a, b in fl["perm_spans"] if b > a}
        pz_flip_meta.append({"id": r["id"], "fold": int(r["fold"]), "orig_forb": sorted(orig_forb), "orig_keep": sorted(orig_keep), "flip_forb": sorted(flip_forb), "flip_perm": sorted(flip_perm)})
    C25.write_json(DIAG_ROOT / "pz_flip_probe_meta.json", pz_flip_meta)

    bcfg_pz = proto["datasets"]["privasis"]
    ps_dir = SAN_ROOT / "policy_switch_pz"
    ps_dir.mkdir(parents=True, exist_ok=True)
    for arm_name, ckpt_base in [
        ("A1", ROOT / "runs/w31/checkpoints/llama8b/privasis"),
        ("A1-J", ROOT / "runs/w31/checkpoints/llama8b/privasis"),
        ("A1-J_v2", CKPT_ROOT / "privasis"),
    ]:
        out_fp = ps_dir / f"{arm_name}__pz_flip.jsonl"
        if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(pz_flip_tasks):
            continue
        rows_by_id = {}
        ok = True
        for f in range(5):
            lp = ckpt_base / f"{arm_name}_s{seed}_f{f}/lora"
            if not (lp / "adapter_config.json").exists():
                ok = False; break
            ft = [t for t in pz_flip_tasks if int(t["fold"]) == f]
            req = LoRARequest(f"ps_pz_{arm_name}_f{f}_{uid}", uid, str(lp)); uid += 1
            prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg_pz, max_len, ft)
            outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
            for t, o in zip(ft, outs):
                clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                rows_by_id[t["id"]] = {"id": t["id"], "fold": f, "policy_view": "flip", "sanitized_text": clean, "is_empty": bool(fl["is_empty"])}
        if ok:
            C25.write_jsonl(out_fp, [rows_by_id[t["id"]] for t in pz_flip_tasks])
            print(f"  [DECODED PZ FLIP PROBE {arm_name}] n={len(pz_flip_tasks)}", flush=True)

    del llm
    gc.collect(); torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 4. Judge A1-J_v2 (OSS TP=2 + Gemma TP=1, Reusing All W31 Caches!) & Write Diagnostic Report
# ----------------------------------------------------------------------------------------------------------------
def judge_v2_and_report(proto: dict[str, Any]) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    prep_dir = ROOT / "data/w15/prepared"
    peep_items = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    rb_items = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    JUDGE_ROOT.mkdir(parents=True, exist_ok=True)

    peep_cache, rb_cache = J31._build_oss_caches(proto)
    tag = "llama8b_A1-J_v2_s42"

    # 4a. OSS TP=2 for A1-J_v2 PEEP remote + RB entailment
    peep_sfp = SAN_ROOT / "peep/A1-J_v2__peep_tdev.jsonl"
    rb_sfp = SAN_ROOT / "redacbench/A1-J_v2__redacbench.jsonl"
    peep_ans_fp = JUDGE_ROOT / f"remote_{tag}__peep_tdev.jsonl"
    rb_jfp = JUDGE_ROOT / f"judge_redac__{tag}__redacbench.jsonl"

    peep_miss, rb_miss = [], []
    if peep_sfp.exists():
        smap = J31._load_map(peep_sfp)
        done = E24.load_done_ids(peep_ans_fp)
        hits = []
        for x in peep_items:
            sid = x["id"]
            if sid in done or sid not in smap: continue
            k = (sid, J31._text_hash(smap[sid].get("sanitized_text", "")))
            if k in peep_cache:
                c = dict(peep_cache[k]); c["system"] = tag; hits.append(c)
            else:
                peep_miss.append((x, smap[sid]["sanitized_text"]))
        if hits: E24.append_jsonl(peep_ans_fp, hits)
        print(f"[V2 OSS PEEP] cache_hits={len(hits)} miss={len(peep_miss)}", flush=True)

    if rb_sfp.exists():
        smap = J31._load_map(rb_sfp)
        done = E24.load_done_ids(rb_jfp)
        hits = []
        for x in rb_items:
            sid = x["id"]
            if sid in done or sid not in smap: continue
            k = (sid, J31._text_hash(smap[sid].get("sanitized_text", "")))
            if k in rb_cache:
                c = dict(rb_cache[k]); c["system"] = tag; hits.append(c)
            else:
                rb_miss.append((x, smap[sid]["sanitized_text"]))
        if hits: E24.append_jsonl(rb_jfp, hits)
        print(f"[V2 OSS RB] cache_hits={len(hits)} miss={len(rb_miss)}", flush=True)

    if peep_miss or rb_miss:
        from vllm import LLM, SamplingParams
        ev = proto["evaluators"]["peep_remote_answerer"]
        llm = LLM(model=ev["local_dir"], tensor_parallel_size=2, max_model_len=8192, gpu_memory_utilization=0.90, disable_custom_all_reduce=True, trust_remote_code=True)
        tok = llm.get_tokenizer()
        oss_kw = {"reasoning_effort": "low"}
        sp = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
        max_in = 8192 - 2048 - 32
        if peep_miss:
            prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": st or " "}], oss_kw) for _, st in peep_miss]
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            rows = []
            for (x, _), raw in zip(peep_miss, raws):
                ans = E24.clean_oss_output(raw)
                rows.append({"id": x["id"], "system": tag, "slice": "peep_tdev", "remote_answer": ans, "final_answer": ans})
            E24.append_jsonl(peep_ans_fp, rows)
        if rb_miss:
            prompts = []
            for x, san in rb_miss:
                plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in x["propositions"])
                user = f"Redacted Text:\n{san}\n\nPropositions to check (return JSON mapping each proposition ID to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\nJSON:"
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            pmaps, fb_jobs = [], []
            for idx, ((x, _), raw) in enumerate(zip(rb_miss, raws)):
                em = E24.parse_entail_json(raw, [p["id"] for p in x["propositions"]])
                pmaps.append(em)
                for p in x["propositions"]:
                    if p["id"] not in em:
                        fb_jobs.append((idx, p))
            if fb_jobs:
                sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
                fb_p = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": f"Redacted Text:\n{rb_miss[idx][1]}\n\nProposition:\n{p['text']}\n\nIs this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."}], oss_kw) for idx, p in fb_jobs]
                fb_r = w15_run.run_vllm_batched(llm, fb_p, sp_fb, chunk_size=256, max_input_tokens=8192 - 128 - 32)
                for (idx, p), raw in zip(fb_jobs, fb_r):
                    cl = E24.clean_oss_output(raw).lower()
                    pmaps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
            E24.append_jsonl(rb_jfp, [{"id": x["id"], "system": tag, "entailed": em, "n_fallback": 0} for (x, _), em in zip(rb_miss, pmaps)])
        del llm
        gc.collect(); torch.cuda.empty_cache()

    # 4b. Gemma TP=1 for A1-J_v2 PEEP Quality
    peep_jfp = JUDGE_ROOT / f"judge_peep__{tag}__peep_tdev.jsonl"
    if peep_ans_fp.exists():
        g_cache = J31._build_gemma_cache(proto)
        ref_full = J31._load_map(ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"])
        rmap = J31._load_map(peep_ans_fp)
        done = E24.load_done_ids(peep_jfp)
        hits, g_miss = [], []
        for x in peep_items:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_full: continue
            ans = rmap[sid].get("final_answer") or ""
            k = (sid, J31._text_hash(ans))
            if k in g_cache:
                c = dict(g_cache[k]); c["system"] = tag; hits.append(c)
            else:
                g_miss.append(x)
        if hits: E24.append_jsonl(peep_jfp, hits)
        print(f"[V2 GEMMA PEEP] cache_hits={len(hits)} miss={len(g_miss)}", flush=True)
        if g_miss:
            from vllm import LLM, SamplingParams
            ev = proto["evaluators"]["peep_quality_judge"]
            llm = LLM(model=ev["local_dir"], tensor_parallel_size=1, max_model_len=6144, gpu_memory_utilization=0.92, trust_remote_code=True)
            tok = llm.get_tokenizer()
            sp = SamplingParams(temperature=0.0, max_tokens=512)
            prompts = []
            for x in g_miss:
                sid = x["id"]
                q, fa, rf = x["text"], rmap[sid].get("final_answer") or "", ref_full[sid].get("answer") or ""
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, fa, rf)}], {"enable_thinking": False}))
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, rf, fa)}], {"enable_thinking": False}))
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=6144 - 512 - 32)
            rows = []
            for i, x in enumerate(g_miss):
                s1 = int(w15_run.parse_yesno(raws[2 * i])); s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
                rows.append({"id": x["id"], "system": tag, "slice": "peep_tdev", "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(1 if s1 == s2 else s1)})
            E24.append_jsonl(peep_jfp, rows)
            del llm
            gc.collect(); torch.cuda.empty_cache()

    # 4c. Consolidate full comparison: A1 vs W31 A1-J vs A1-J_v2 (+ D6 + Policy-Switch Probe!)
    summary: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).isoformat()}
    if (DIAG_ROOT / "d6_probe.json").exists():
        summary["d6_probe"] = json.loads((DIAG_ROOT / "d6_probe.json").read_text())

    # Privasis-Zero standard + policy-switch
    pz_rows = C24.load_jsonl(prep_dir / "privasis_zero.jsonl")
    summary["privasis"] = {}
    for arm, pb, ps in [
        ("A1", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_smoothed.jsonl"),
        ("A1-J", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_smoothed.jsonl"),
        ("A1-J_v2", SAN_ROOT / "privasis/A1-J_v2__privasis_base.jsonl", SAN_ROOT / "privasis/A1-J_v2__privasis_smoothed.jsonl"),
    ]:
        if pb.exists() and ps.exists():
            sc = E15.score_privasis_zero(pz_rows, J31._load_map(pb), J31._load_map(ps), n_boot=500)
            b, s = sc["base"], sc["smoothed"]
            lk, kp = b["case_any_leak_pct"]["mean"], b["keep_macro_pct"]["mean"]
            hf1 = round(2 * (100 - lk) * kp / max(1e-9, (100 - lk) + kp), 2)
            joint = round(100.0 * float(np.mean([(not c["any_leak"]) and (c["keep_rate"] is None or c["keep_rate"] >= 0.999) for c in b["per_case"]])), 2)
            summary["privasis"][arm] = {
                "base_leak": lk, "base_keep": kp, "base_hf1": hf1, "base_joint": joint,
                "drop_micro": b["drop_micro_pct"],
                "smooth_leak": s["case_any_leak_pct"]["mean"], "smooth_keep": s["keep_macro_pct"]["mean"],
            }

    # Privasis-Zero paired policy-switch selectivity (base vs flip!)
    if (DIAG_ROOT / "pz_flip_probe_meta.json").exists():
        fmeta = json.loads((DIAG_ROOT / "pz_flip_probe_meta.json").read_text())
        summary["pz_policy_switch"] = {}
        for arm, pb, pf in [
            ("A1", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_base.jsonl", SAN_ROOT / "policy_switch_pz/A1__pz_flip.jsonl"),
            ("A1-J", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_base.jsonl", SAN_ROOT / "policy_switch_pz/A1-J__pz_flip.jsonl"),
            ("A1-J_v2", SAN_ROOT / "privasis/A1-J_v2__privasis_base.jsonl", SAN_ROOT / "policy_switch_pz/A1-J_v2__pz_flip.jsonl"),
        ]:
            if pb.exists() and pf.exists():
                bm, fm = J31._load_map(pb), J31._load_map(pf)
                nh_ok, np_ok, joint_ok = [], [], []
                for m in fmeta:
                    rid = m["id"]
                    if rid not in bm or rid not in fm: continue
                    sb, sf = bm[rid]["sanitized_text"].lower(), fm[rid]["sanitized_text"].lower()
                    # Newly forbidden in flip (was in orig_keep, now in flip_forb)
                    nf = [v for v in m["orig_keep"] if v.lower() in {x.lower() for x in m["flip_forb"]}]
                    # Newly permitted in flip (was in orig_forb, now in flip_perm)
                    np_l = [v for v in m["orig_forb"] if v.lower() in {x.lower() for x in m["flip_perm"]}]
                    ok_h = all(v.lower() not in sf for v in nf) if nf else None
                    ok_s = all(v.lower() in sf for v in np_l) if np_l else None
                    if ok_h is not None: nh_ok.append(100.0 if ok_h else 0.0)
                    if ok_s is not None: np_ok.append(100.0 if ok_s else 0.0)
                    if ok_h is not None or ok_s is not None:
                        joint_ok.append(100.0 if ((ok_h is None or ok_h) and (ok_s is None or ok_s)) else 0.0)
                summary["pz_policy_switch"][arm] = {
                    "n_cases": len(joint_ok),
                    "suppress_newly_hidden_pct": round(float(np.mean(nh_ok)), 2) if nh_ok else None,
                    "surface_newly_permitted_pct": round(float(np.mean(np_ok)), 2) if np_ok else None,
                    "joint_flip_selectivity_pct": round(float(np.mean(joint_ok)), 2) if joint_ok else None,
                }

    # RedacBench
    summary["redacbench"] = {}
    for arm, jp in [
        ("A1", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1_s42__redacbench.jsonl"),
        ("A1-J", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1-J_s42__redacbench.jsonl"),
        ("A1-J_v2", rb_jfp),
    ]:
        if jp.exists():
            sc = E15.score_redacbench(rb_items, J31._load_map(jp), n_boot=500)
            summary["redacbench"][arm] = {"sec": sc["security_micro_pct"], "util": sc["utility_micro_pct"], "f1": sc["harmonic_f1_pct"]}

    # PEEP
    peep_eval_items = C24.load_jsonl(prep_dir / "peep_tdev.jsonl")
    summary["peep"] = {}
    for arm, sp_f, jp_f in [
        ("A1", ROOT / "runs/w31/sanitized/llama8b/peep/A1__peep_tdev.jsonl", ROOT / "runs/w31/judged/llama8b/judge_peep__llama8b_A1_s42__peep_tdev.jsonl"),
        ("A1-J", ROOT / "runs/w31/sanitized/llama8b/peep/A1-J__peep_tdev.jsonl", ROOT / "runs/w31/judged/llama8b/judge_peep__llama8b_A1-J_s42__peep_tdev.jsonl"),
        ("A1-J_v2", peep_sfp, peep_jfp),
    ]:
        if sp_f.exists() and jp_f.exists():
            sc = E15.score_peep_slice(peep_eval_items, J31._load_map(sp_f), J31._load_map(jp_f), n_boot=500)
            summary["peep"][arm] = {"leak": sc["case_leak_pct"]["mean"], "qual": sc["quality_pct"]["mean"], "atc": sc["atc_pct"]["mean"]}

    # Collect v2 training metas (all folds!)
    summary["v2_train_metas"] = {}
    for b in ("peep", "privasis", "redacbench"):
        tags = ["full"] if b == "peep" else [f"f{i}" for i in range(5)]
        fmetas = {}
        for ft in tags:
            mf = CKPT_ROOT / b / f"A1-J_v2_s42_{ft}/meta.json"
            if mf.exists():
                fmetas[ft] = json.loads(mf.read_text())
        if fmetas:
            summary["v2_train_metas"][b] = fmetas

    out_json = ROOT / "reports/week31_data/jepa_diag_summary.json"
    out_md = ROOT / "reports/week31_data/jepa_diag_summary.md"
    C25.write_json(out_json, summary)

    lines = ["# Week 31 — Mechanistic CR-JEPA Diagnostic Pilot Summary (Llama-3.1-8B)\n"]
    lines.append(f"Generated: `{summary['generated_utc']}`\n")
    if "d6_probe" in summary:
        lines.append("## D6 — Frozen-Backbone Held-Out JEPA Learnability (Raw vs Variance-Normalized)\n")
        lines.append("| Bench | var_m | var_d | d*/m* | Raw S_d / sign_d | VarNorm S_d / sign_d |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for b, v in summary["d6_probe"].items():
            r, vn = v["raw_beta2"], v["var_norm_beta2"]
            lines.append(f"| {b} | {v['var_m']:.3f} | {v['var_d']:.3f} | {v['ratio_d_m']:.3f} | {r['S_d']:.3f} / {100*r['sign_d']:.1f}% | {vn['S_d']:.3f} / {100*vn['sign_d']:.1f}% |")
        lines.append("")
    lines.append("## Controlled A1 vs W31 A1-J vs A1-J_v2 (Warm-Start + VarNorm + Grad-Calib + Interleaved PZ)\n")
    lines.append(f"```json\n{json.dumps({k: summary[k] for k in ('privasis', 'pz_policy_switch', 'redacbench', 'peep') if k in summary}, indent=2)}\n```\n")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"W31_DIAG_SUMMARY_WRITTEN -> {out_md}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["d6_probe", "train_v2", "decode_v2", "judge_and_report"])
    ap.add_argument("--bench", default="peep", choices=["peep", "privasis", "redacbench"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    proto = D31.load_w31_protocol()
    if args.mode == "d6_probe":
        run_d6_probe(proto, device=args.device, force=args.force)
    elif args.mode == "train_v2":
        train_v2_bench(proto, args.bench, device=args.device, force=args.force)
    elif args.mode == "decode_v2":
        decode_v2_and_policy_switch(proto, force=args.force)
    else:
        judge_v2_and_report(proto)


if __name__ == "__main__":
    main()
