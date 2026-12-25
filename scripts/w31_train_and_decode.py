"""Week 31 — Unified In-Domain Trainer & Deterministic vLLM Decoder (All 3 Backbones × 4 Benchmarks).

Supports every locked Week 31 method cleanly under ONE reproducible contract:
  - `B0`   : Zero-shot decoding (no training)
  - `B2`   : Native uniform SFT
  - `B3`   : B2 initialization + frozen B2 reference sequence-level DPO (`beta=0.1`, valid train-only pairs)
  - `P0`   : Paired uniform SFT (controls paired data exposure; aliased to `B2` on QuasiLeak)
  - `A1`   : Paired decision-balanced SFT (`alpha_edit=1.5, alpha_keep=1.5`, CFPO disabled)
  - `U-J`  : Paired uniform SFT + CR-JEPA residual (`lambda_jepa=0.25, beta=2.0`)
  - `A1-J` : Paired decision-balanced SFT + CR-JEPA residual (Main method)
  - `H1`   : Paired uniform SFT + Absolute-target JEPA (`z*` in identical linear basis; logs `L_m` & `L_d` separately!)

Key Week 31 guarantees:
  1. CFPO strictly disabled across the entire paired matrix (`use_cfpo=False`).
  2. When `diff_valid=False` (Privasis Epoch-2 `(base, smoothed)` paraphrase pairs or failed-flip fallbacks),
     the differential JEPA term `L_d` is strictly masked to zero (`L_J = L_m`, exact `dL_d/dtheta == 0`).
  3. Zero cross-fold initialization or target leakage: every OOF fold `f` trains strictly on `fold != f`
     from fresh base model weights (`B3` initializes strictly from same-fold `B2`).
  4. Native deterministic decoding (`temperature=0.0`, 0 inference overhead) pools strictly held-out fold
     predictions (`fold == f`) into complete OOF files (`300` PZ base/smoothed; `514` RB; `160` PEEP; `500` QL).
  5. Resumable by checkpoint & decoded output file: completed fits/decodes skip automatically unless `--force`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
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
from peft import LoraConfig, PeftModel, get_peft_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Pure Objective Functions (Unit-Testable: SFT + Masked-Diff CR-JEPA / H1 Absolute Target)
# ----------------------------------------------------------------------------------------------------------------
def compute_w31_jepa_loss(
    r1_hat: torch.Tensor,
    r2_hat: torch.Tensor,
    t1_star: torch.Tensor,
    t2_star: torch.Tensor,
    common_valid: torch.Tensor,
    diff_valid: bool,
    beta: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Compute paired JEPA loss with strict differential masking when `diff_valid=False`.
    - When `diff_valid=True` : `L_J = (2 / (1 + beta)) * (L_m + beta * L_d)`
    - When `diff_valid=False`: `L_J = L_m` (paraphrase-only or fallback pair -> exact zero `dL_d/dtheta`!)
    Always returns separate `loss`, `loss_m`, and `loss_d` (unmasked `loss_d` logged for H1/U-J diagnostics).
    """
    out = C25.loss_counterfactual_residual(r1_hat, r2_hat, t1_star, t2_star, common_valid, beta=float(beta))
    if diff_valid:
        return {"loss": out["loss"], "loss_m": out["loss_m"], "loss_d": out["loss_d"], "diff_applied": True}
    return {"loss": out["loss_m"], "loss_m": out["loss_m"], "loss_d": out["loss_d"].detach(), "diff_applied": False}


def _build_lora_cfg(mcfg: dict[str, Any], hp: dict[str, Any]) -> LoraConfig:
    kw: dict[str, Any] = dict(
        r=int(hp["lora_r"]),
        lora_alpha=int(hp["lora_alpha"]),
        lora_dropout=float(hp["lora_dropout"]),
        target_modules=list(mcfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    if mcfg.get("exclude_modules"):
        kw["exclude_modules"] = mcfg["exclude_modules"]
    return LoraConfig(**kw)


def _ckpt_dir(proto: dict[str, Any], model_key: str, bench: str, arm: str, fold_tag: str) -> Path:
    seed = int(proto["seed"])
    return ROOT / proto["paths"]["checkpoints_dir"] / model_key / bench / f"{arm}_s{seed}_{fold_tag}"


def _resolve_b2_lora_for_b3(proto: dict[str, Any], model_key: str, bench: str, fold_tag: str) -> Path:
    """Resolve canonical B2 LoRA (reusing historical W26/W28 B2 where applicable, else W31 B2)."""
    if model_key == "llama8b" and bench in ("privasis", "redacbench", "peep", "quasileak"):
        p_w26 = ROOT / f"runs/w26/checkpoints/BB2/{bench}/A0-Uni_s42_{fold_tag}/lora"
        if (p_w26 / "adapter_config.json").exists():
            return p_w26
    if bench == "quasileak" and model_key in ("qwen35_9b", "qwen4_35b"):
        p_w28 = ROOT / f"runs/w28/checkpoints/{model_key}/B2_s42/lora"
        if (p_w28 / "adapter_config.json").exists():
            return p_w28
    p_w31 = _ckpt_dir(proto, model_key, bench, "B2", fold_tag) / "lora"
    if (p_w31 / "adapter_config.json").exists():
        return p_w31
    raise FileNotFoundError(f"Missing B2 LoRA required to initialize B3 for ({model_key}, {bench}, {fold_tag})")


def _load_model_for_train(model_key: str, mcfg: dict[str, Any], device: str):
    if model_key == "qwen4_35b":
        import w28_stage3_qwen4 as Q4
        base = Q4.load_qwen4_2gpu()
        emb_dev = Q4._embed_device(base)
        layer_dev = Q4._layer_device(base, int(mcfg["primary_layer"]))
        return base, emb_dev, layer_dev
    base = W28.load_backbone_model(mcfg, device=device)
    dev = torch.device(device)
    return base, dev, dev


def _peak_vram_gb(model_key: str, device: str) -> Any:
    if model_key == "qwen4_35b":
        return {f"gpu{i}_gb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2) for i in range(torch.cuda.device_count())}
    return round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)


def _reset_vram(model_key: str, device: str) -> None:
    if model_key == "qwen4_35b":
        for i in range(torch.cuda.device_count()):
            _ = torch.empty(1, device=f"cuda:{i}")
            torch.cuda.reset_peak_memory_stats(i)
    else:
        torch.cuda.reset_peak_memory_stats(device)


# ----------------------------------------------------------------------------------------------------------------
# 2. Training: B2 / P0 / A1 / U-J / A1-J / H1
# ----------------------------------------------------------------------------------------------------------------
def train_one_fit(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    all_units: list[dict[str, Any]],
    pad_id: int,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    spec = proto["methods"]["specs"][arm]
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    out_dir = _ckpt_dir(proto, model_key, bench, arm, fold_tag)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP TRAIN] {model_key}/{bench}/{arm}/{fold_tag} already exists", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    # Strict fold filter: OOF trains ONLY on fold != fold_val
    if is_oof:
        f_int = int(fold_val)
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage detected!"
    else:
        f_int = -1
        train_units = list(all_units)

    if arm == "B3":
        return train_one_b3_dpo(proto, model_key, bench, fold_val, train_units, pad_id, device, force=force)

    t0 = time.time()
    use_paired = bool(spec["paired"])
    use_bal = bool(spec["bal"])
    use_jepa = bool(spec["jepa"])
    target_kind = str(spec["target"])  # "none" | "residual" | "absolute"
    epochs = int(bcfg["epochs_paired"] if use_paired else bcfg["epochs_native"])

    # Load fold-strict teacher targets when JEPA is active
    tgt_map: dict[str, torch.Tensor] = {}
    bv_map: dict[str, torch.Tensor] = {}
    tgt_manifest_hash = ""
    if use_jepa:
        tfp = D31.target_cache_path(proto, model_key, bench)
        assert tfp.exists(), f"Missing target cache {tfp}; run w31_data_and_targets.py --mode cache_targets first!"
        td = torch.load(tfp, map_location="cpu", weights_only=False)
        tgt_manifest_hash = str(td.get("manifest_hash", ""))
        bv_map = td["bin_valid"]
        key_name = "r_star" if target_kind == "residual" else "z_star"
        if is_oof:
            tgt_map = td[f"{key_name}_by_fold"][f_int]
            # Verify ZERO held-out fold cases exist in tgt_map
            held_ids = {u["doc_id"] for u in all_units if int(u["fold"]) == f_int}
            for cid in tgt_map.keys():
                did = cid.split("__")[1]
                assert did not in held_ids, f"Target leakage: held-out doc {did} found in fold {f_int} target map!"
        else:
            tgt_map = td[key_name]

    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)
    total_opt_steps = max(1, (len(train_units) * epochs + units_per_step - 1) // units_per_step)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])
    lam_j = float(hp["lambda_jepa"])
    beta_j = float(hp["jepa_beta"])

    print(
        f"\n==== [W31 TRAIN {model_key} | {bench} | {arm} | {fold_tag}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} paired={use_paired} bal={use_bal} jepa={use_jepa}({target_kind}) ====",
        flush=True,
    )
    C25.seed_everything(seed)
    base, emb_dev, layer_dev = _load_model_for_train(model_key, mcfg, device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, _build_lora_cfg(mcfg, hp))

    wrapper = None
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])}]
    head_params: list[nn.Parameter] = []
    if use_jepa:
        wrapper = W29.W29AuxCRJEPAWrapper(
            llm=llm,
            primary_layer=int(mcfg["primary_layer"]),
            hidden_dim=int(mcfg["hidden_dim"]),
            k_slots=int(hp["k_slots"]),
            latent_dim=int(hp["latent_dim"]),
            predictor_width=int(hp["predictor_width"]),
            predictor_blocks=int(hp["predictor_blocks"]),
            predictor_heads=int(hp["predictor_heads"]),
            predictor_ffn_dim=int(hp["predictor_ffn_dim"]),
            predictor_dropout=float(hp["predictor_dropout"]),
        )
        wrapper.anchor_query_bias = nn.Parameter(wrapper.anchor_query_bias.detach().to(layer_dev))
        wrapper.predictor = wrapper.predictor.to(layer_dev)
        head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
        param_groups.append({"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])})

    opt = torch.optim.AdamW(param_groups)

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)
    (wrapper if wrapper is not None else llm).train()
    opt.zero_grad(set_to_none=True)
    _reset_vram(model_key, device)

    opt_step = 0
    accum_views = 0
    total_views_seen = 0
    total_seq_tokens = 0
    total_sup_tokens = 0
    n_diff_active = 0
    n_diff_masked = 0
    sft_hist: list[float] = []
    jepa_hist: list[float] = []
    lm_hist: list[float] = []
    ld_hist: list[float] = []
    ld_active_hist: list[float] = []

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for idx_i, ui in enumerate(order):
            u = train_units[ui]
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                u_views = u["views_by_epoch"][ep_idx]
                u_diff_valid = bool(u["diff_valid_by_epoch"][ep_idx])
            else:
                u_views = u["views"]
                u_diff_valid = bool(u.get("diff_valid", False))

            B = len(u_views)
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            ml = max(len(s) for s in seqs)
            ii = torch.full((B, ml), int(pad_id), dtype=torch.long, device=emb_dev)
            am = torch.zeros((B, ml), dtype=torch.long, device=emb_dev)
            for bi, seq in enumerate(seqs):
                ii[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=emb_dev)
                am[bi, : len(seq)] = 1

            total_views_seen += B
            total_seq_tokens += sum(len(s) for s in seqs)
            total_sup_tokens += sum(len(v["answer_ids"]) for v in u_views)

            if use_jepa and wrapper is not None:
                wrapper._capture_active = True
                wrapper._prefix_bounds = [(0, len(v["prefix_ids"])) for v in u_views]
                wrapper._doc_bins_batch = [v["doc_bin_spans"] for v in u_views]
                wrapper._slot_valid_batch = [v["slot_valid"] for v in u_views]
                wrapper._last_r_hat = None
                try:
                    logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                finally:
                    wrapper._capture_active = False
            else:
                logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits

            ldev = logits.device
            sft_losses = []
            for bi, v in enumerate(u_views):
                a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=ldev)
                st = len(v["prefix_ids"])
                ce = F.cross_entropy(logits[bi, st - 1 : st - 1 + len(v["answer_ids"]), :].float(), a_t, reduction="none")
                sft_losses.append(W26._compute_sft_view_loss(ce, v, use_bal=use_bal))
            l_sft = torch.stack(sft_losses).mean()
            tot = l_sft

            if use_jepa and wrapper is not None:
                assert B == 2, f"JEPA expects paired views (B=2), got B={B}"
                rh = wrapper._last_r_hat
                assert rh is not None
                c0, c1 = u_views[0]["case_id"], u_views[1]["case_id"]
                t0_s = tgt_map[c0].unsqueeze(0).to(device=layer_dev, dtype=torch.float32)
                t1_s = tgt_map[c1].unsqueeze(0).to(device=layer_dev, dtype=torch.float32)
                bv_p = (bv_map[c0] & bv_map[c1]).unsqueeze(0).to(device=layer_dev, dtype=torch.bool)
                jout = compute_w31_jepa_loss(rh[0:1], rh[1:2], t0_s, t1_s, bv_p, diff_valid=u_diff_valid, beta=beta_j)
                tot = tot + lam_j * jout["loss"].to(ldev)
                jepa_hist.append(float(jout["loss"].item()))
                lm_hist.append(float(jout["loss_m"].item()))
                ld_hist.append(float(jout["loss_d"].item()))
                if u_diff_valid:
                    n_diff_active += 1
                    ld_active_hist.append(float(jout["loss_d"].item()))
                else:
                    n_diff_masked += 1

            (tot * (float(B) / float(eff_views))).backward()
            sft_hist.append(float(l_sft.item()))
            accum_views += B

            if accum_views >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(hp["grad_clip_norm"]))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_views = 0
                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    msg = f"  [{model_key}/{bench}/{arm}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] sft={np.mean(sft_hist[-32:]):.4f}"
                    if jepa_hist:
                        msg += f" jepa={np.mean(jepa_hist[-32:]):.4f} L_m={np.mean(lm_hist[-32:]):.4f} L_d={np.mean(ld_hist[-32:]):.4f}"
                    print(msg, flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    if wrapper is not None:
        wrapper.save_jepa_head(out_dir / "jepa_head.pt")
        wrapper.remove_hook()

    elapsed = round(time.time() - t0, 1)
    n_gpus = int(mcfg["gpus_per_train_job"])
    meta = {
        "model_key": model_key,
        "bench": bench,
        "arm": arm,
        "fold": fold_tag,
        "seed": seed,
        "paired": use_paired,
        "use_bal": use_bal,
        "use_jepa": use_jepa,
        "target_kind": target_kind,
        "target_manifest_hash": tgt_manifest_hash,
        "n_train_units": len(train_units),
        "epochs": epochs,
        "total_views_seen": total_views_seen,
        "opt_steps": opt_step,
        "total_seq_tokens": total_seq_tokens,
        "total_sup_tokens": total_sup_tokens,
        "n_diff_active": n_diff_active,
        "n_diff_masked": n_diff_masked,
        "final_sft_loss": round(float(np.mean(sft_hist[-32:])), 5),
        "final_jepa_loss": round(float(np.mean(jepa_hist[-32:])), 5) if jepa_hist else None,
        "final_loss_m": round(float(np.mean(lm_hist[-32:])), 5) if lm_hist else None,
        "final_loss_d_all": round(float(np.mean(ld_hist[-32:])), 5) if ld_hist else None,
        "final_loss_d_active": round(float(np.mean(ld_active_hist[-32:])), 5) if ld_active_hist else None,
        "peak_vram": _peak_vram_gb(model_key, device),
        "elapsed_s": elapsed,
        "gpu_hours": round((elapsed / 3600.0) * n_gpus, 4),
        "inference_extra_params": 0,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED {model_key}/{bench}/{arm}/{fold_tag}] steps={opt_step} sft={meta['final_sft_loss']} L_m={meta['final_loss_m']} L_d={meta['final_loss_d_active']} time={elapsed}s", flush=True)

    del wrapper, llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 3. Training B3: B2 Initialization + Frozen B2 Reference Sequence-Level DPO (beta=0.1)
# ----------------------------------------------------------------------------------------------------------------
def train_one_b3_dpo(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    train_units: list[dict[str, Any]],
    pad_id: int,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    """Sequence-level DPO (`beta=0.1`) initialized from matched `B2` with frozen `B2` reference.
    Chosen/rejected sequences come strictly from valid train-only counterfactual pairs `(v0, v1)`:
      - Prompt `v0`: chosen = `y_0`, rejected = `y_1`
      - Prompt `v1`: chosen = `y_1`, rejected = `y_0`
    """
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    fold_tag = "full" if not bool(bcfg["is_oof"]) else f"f{fold_val}"

    out_dir = _ckpt_dir(proto, model_key, bench, "B3", fold_tag)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP TRAIN B3] {model_key}/{bench}/{fold_tag} already exists", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    b2_lora = _resolve_b2_lora_for_b3(proto, model_key, bench, fold_tag)
    valid_pairs = []
    for u in train_units:
        if not bool(u.get("diff_valid", False)):
            continue
        vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        if len(vs) == 2 and vs[0]["answer_ids"] != vs[1]["answer_ids"]:
            valid_pairs.append((u["doc_id"], vs[0], vs[1]))
    assert len(valid_pairs) >= 1, f"No valid counterfactual preference pairs for B3 in ({model_key}, {bench}, {fold_tag})!"

    t0 = time.time()
    print(f"\n==== [W31 TRAIN B3 DPO {model_key} | {bench} | {fold_tag}] init={b2_lora} valid_pairs={len(valid_pairs)}/{len(train_units)} ====", flush=True)
    C25.seed_everything(seed)
    base, emb_dev, _ = _load_model_for_train(model_key, mcfg, device)
    llm = PeftModel.from_pretrained(base, str(b2_lora), is_trainable=True)
    llm.eval()

    # Precompute exact frozen B2 reference logps
    ref_logps: dict[str, tuple[float, float]] = {}
    with torch.no_grad():
        for _did, v0, v1 in valid_pairs:
            for vp, vn in ((v0, v1), (v1, v0)):
                sp = vp["prefix_ids"] + vp["answer_ids"]
                sn = vp["prefix_ids"] + vn["answer_ids"]
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), int(pad_id), dtype=torch.long, device=emb_dev)
                am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=emb_dev); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=emb_dev); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                ldev = str(lg.device)
                lp_p = float(W28._seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], ldev).item())
                lp_n = float(W28._seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], ldev).item())
                ref_logps[vp["case_id"]] = (lp_p, lp_n)
    torch.cuda.empty_cache()

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(hp["dpo_lr"]), weight_decay=0.01)
    epochs = int(hp["dpo_epochs"])
    eff_views = int(hp["dpo_eff_batch_views"])
    beta_dpo = float(hp["dpo_beta"])
    total_steps = max(1, (len(valid_pairs) * epochs + (eff_views // 2) - 1) // (eff_views // 2))
    warmup = max(2, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: (float(s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / max(1.0, total_steps - warmup))))),
    )

    rng = np.random.default_rng(seed)
    llm.train()
    opt.zero_grad(set_to_none=True)
    _reset_vram(model_key, device)
    opt_step = accum = 0
    total_seq_tokens = 0
    dpo_h, rew_h = [], []

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(valid_pairs)).tolist()
        for idx_i, pi in enumerate(order):
            _did, v0, v1 = valid_pairs[pi]
            for vp, vn in ((v0, v1), (v1, v0)):
                sp = vp["prefix_ids"] + vp["answer_ids"]
                sn = vp["prefix_ids"] + vn["answer_ids"]
                total_seq_tokens += len(sp) + len(sn)
                ml = max(len(sp), len(sn))
                ii = torch.full((2, ml), int(pad_id), dtype=torch.long, device=emb_dev)
                am = torch.zeros((2, ml), dtype=torch.long, device=emb_dev)
                ii[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=emb_dev); am[0, : len(sp)] = 1
                ii[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=emb_dev); am[1, : len(sn)] = 1
                lg = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                ldev = str(lg.device)
                lp_p = W28._seq_logp_sum(lg[0], len(vp["prefix_ids"]), vp["answer_ids"], ldev)
                lp_n = W28._seq_logp_sum(lg[1], len(vp["prefix_ids"]), vn["answer_ids"], ldev)
                r_p, r_n = ref_logps[vp["case_id"]]
                adv = (lp_p - r_p) - (lp_n - r_n)
                loss = -F.logsigmoid(beta_dpo * adv)
                (loss * (1.0 / float(eff_views))).backward()
                dpo_h.append(float(loss.item()))
                rew_h.append(float((beta_dpo * adv).item()))
                accum += 1
            if accum >= eff_views or (ep == epochs and idx_i == len(order) - 1):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0
                if opt_step % 25 == 0 or opt_step == total_steps:
                    print(f"  [{model_key}/{bench}/B3/{fold_tag} step {opt_step:3d}/{total_steps}] dpo={np.mean(dpo_h[-32:]):.4f} rew={np.mean(rew_h[-32:]):.3f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    elapsed = round(time.time() - t0, 1)
    n_gpus = int(mcfg["gpus_per_train_job"])
    meta = {
        "model_key": model_key, "bench": bench, "arm": "B3", "fold": fold_tag, "seed": seed,
        "init_b2_lora": str(b2_lora), "n_valid_dpo_pairs": len(valid_pairs), "n_train_units": len(train_units),
        "opt_steps": opt_step, "total_views_seen": 2 * len(valid_pairs) * epochs,
        "total_seq_tokens": total_seq_tokens,
        "final_dpo_loss": round(float(np.mean(dpo_h[-32:])), 5),
        "final_reward_margin": round(float(np.mean(rew_h[-32:])), 4),
        "peak_vram": _peak_vram_gb(model_key, device),
        "elapsed_s": elapsed, "gpu_hours": round((elapsed / 3600.0) * n_gpus, 4),
        "inference_extra_params": 0, "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    C25.write_json(meta_out, meta)
    print(f"  [TRAINED B3 {model_key}/{bench}/{fold_tag}] steps={opt_step} dpo={meta['final_dpo_loss']} time={elapsed}s", flush=True)
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 4. Deterministic vLLM Decoding (Native Greedy, 0 Overhead, Exact OOF Pooling)
# ----------------------------------------------------------------------------------------------------------------
def _eval_tasks_for_bench(bench: str, proto: dict[str, Any], sm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return slice_name -> list of eval tasks (with `id`, `fold`, `text`, `instruction`)."""
    prep_dir = ROOT / "data/w15/prepared"
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        out = {}
        for sp_lbl, rows in (("ql_val", ql["val"]), ("ql_test", ql["test"])):
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                out[f"{sp_lbl}_{pv}"] = [
                    {"id": r["id"], "fold": -1, "text": r["text"], "instruction": r[ik], "policy_view": pv}
                    for r in rows
                ]
        return out
    if bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        return {
            "privasis_base": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["base_instruction"], "policy_view": "base"} for r in pz],
            "privasis_smoothed": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["smoothed_instruction"], "policy_view": "smoothed"} for r in pz],
        }
    if bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        return {
            "redacbench": [{"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": r["instruction"], "policy_view": "orig"} for r in rb]
        }
    if bench == "peep":
        tdev = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
        return {
            "peep_tdev": [{"id": r["id"], "fold": -1, "text": r["text"], "instruction": r["instruction"], "policy_view": "orig"} for r in tdev]
        }
    raise ValueError(f"Unknown bench: {bench}")


def _decode_outputs_complete(san_dir: Path, arm: str, slice_tasks: dict[str, list[dict[str, Any]]]) -> bool:
    for sl, tasks in slice_tasks.items():
        fp = san_dir / f"{arm}__{sl}.jsonl"
        if not fp.exists() or len(C24.load_jsonl(fp)) != len(tasks):
            return False
    return True


def _build_vllm_prompts(tok, pr: dict[str, Any], bcfg: dict[str, Any], max_model_len: int, tasks: list[dict[str, Any]]):
    cap = int(bcfg["max_new_tokens_cap"])
    mult = float(bcfg["source_len_multiplier"])
    marg = int(bcfg["source_len_margin"])
    max_pre = max(1024, max_model_len - cap - 32)
    prompts, budgets = [], []
    for t in tasks:
        p_ids, _ = C24.build_internal_prefix_ids(tok, pr["internal_system_prompt"], pr["internal_user_template"], t["instruction"], t["text"], max_prefix_len=max_pre)
        src_toks = len(tok.encode(t["text"], add_special_tokens=False))
        bgt = max(64, min(cap, int(mult * src_toks + marg)))
        prompts.append({"prompt_token_ids": p_ids})
        budgets.append(bgt)
    return prompts, budgets


def _decode_with_native_lora_vllm(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arms: list[str],
    force: bool = False,
) -> None:
    """Native vLLM decoding with hot-swapped LoRA (`llama8b` TP=1, `qwen4_35b` TP=2)."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D31._load_split_manifest(proto)
    slice_tasks = _eval_tasks_for_bench(bench, proto, sm)
    san_dir = ROOT / proto["paths"]["sanitized_dir"] / model_key / bench
    san_dir.mkdir(parents=True, exist_ok=True)

    todo_arms = [a for a in arms if force or not _decode_outputs_complete(san_dir, a, slice_tasks)]
    if not todo_arms:
        print(f"[SKIP DECODE {model_key}/{bench}] Already complete: {arms}", flush=True)
        return

    tok = D31.load_backbone_tokenizer(mcfg)
    has_lora = any(a != "B0" for a in todo_arms)
    max_len = int(mcfg["max_seq_len"])
    tp = int(mcfg["vllm_tp"])
    is_oof = bool(bcfg["is_oof"])

    vkw: dict[str, Any] = dict(
        model=mcfg["local_dir"],
        tokenizer=mcfg.get("tokenizer_dir") or mcfg["local_dir"],
        tensor_parallel_size=tp,
        max_model_len=max_len,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        trust_remote_code=True,
    )
    if model_key == "qwen4_35b":
        os.environ["NCCL_P2P_DISABLE"] = "1"
        os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
        vkw.update(enforce_eager=True, disable_custom_all_reduce=True, limit_mm_per_prompt={"image": 0, "video": 0})
    else:
        vkw["dtype"] = "bfloat16"
    if has_lora:
        vkw.update(enable_lora=True, max_lora_rank=16, max_loras=2 if model_key == "qwen4_35b" else 4)

    t0 = time.time()
    print(f"\n==== [W31 DECODE vLLM {model_key}/{bench}] arms={todo_arms} tp={tp} enable_lora={has_lora} ====", flush=True)
    llm = LLM(**vkw)
    lora_uid = 1

    for arm in todo_arms:
        t_arm = time.time()
        for sl, tasks in slice_tasks.items():
            out_fp = san_dir / f"{arm}__{sl}.jsonl"
            if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
                continue
            rows_by_id: dict[str, dict[str, Any]] = {}
            if arm == "B0" or not is_oof:
                req = None
                if arm != "B0":
                    lp = _ckpt_dir(proto, model_key, bench, arm, "full") / "lora"
                    assert (lp / "adapter_config.json").exists(), f"Missing LoRA: {lp}"
                    req = LoRARequest(f"w31_{model_key}_{bench}_{arm}_full_{lora_uid}", lora_uid, str(lp))
                    lora_uid += 1
                prompts, budgets = _build_vllm_prompts(tok, pr, bcfg, max_len, tasks)
                sps = [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets]
                outs = llm.generate(prompts, sps, lora_request=req, use_tqdm=False) if req is not None else llm.generate(prompts, sps, use_tqdm=False)
                for t, o in zip(tasks, outs):
                    clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                    rows_by_id[t["id"]] = {
                        "id": t["id"], "fold": t["fold"], "policy_view": t["policy_view"],
                        "sanitized_text": clean, "is_empty": bool(fl["is_empty"]),
                        "truncated": (o.outputs[0].finish_reason == "length"),
                        "n_gen_tokens": len(o.outputs[0].token_ids),
                    }
            else:
                # Strict OOF: decode each fold's held-out items ONLY with that fold's adapter!
                for f in range(5):
                    f_tasks = [t for t in tasks if int(t["fold"]) == f]
                    if not f_tasks:
                        continue
                    lp = _ckpt_dir(proto, model_key, bench, arm, f"f{f}") / "lora"
                    assert (lp / "adapter_config.json").exists(), f"Missing fold {f} LoRA: {lp}"
                    req = LoRARequest(f"w31_{model_key}_{bench}_{arm}_f{f}_{lora_uid}", lora_uid, str(lp))
                    lora_uid += 1
                    prompts, budgets = _build_vllm_prompts(tok, pr, bcfg, max_len, f_tasks)
                    sps = [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets]
                    outs = llm.generate(prompts, sps, lora_request=req, use_tqdm=False)
                    for t, o in zip(f_tasks, outs):
                        clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                        assert t["id"] not in rows_by_id, f"Duplicate OOF id {t['id']}!"
                        rows_by_id[t["id"]] = {
                            "id": t["id"], "fold": f, "policy_view": t["policy_view"],
                            "sanitized_text": clean, "is_empty": bool(fl["is_empty"]),
                            "truncated": (o.outputs[0].finish_reason == "length"),
                            "n_gen_tokens": len(o.outputs[0].token_ids),
                        }
            # Preserve exact task order and verify 100% coverage
            ordered = [rows_by_id[t["id"]] for t in tasks]
            assert len(ordered) == len(tasks), f"OOF coverage mismatch: {len(ordered)} vs {len(tasks)}"
            C25.write_jsonl(out_fp, ordered)
        print(f"  [DECODED {model_key}/{bench}/{arm}] in {round(time.time() - t_arm, 1)}s", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[W31 DECODE DONE {model_key}/{bench}] total {round(time.time() - t0, 1)}s", flush=True)


def _decode_qwen35_merged_vllm(
    proto: dict[str, Any],
    bench: str,
    arms: list[str],
    force: bool = False,
) -> None:
    """Safe merge-and-decode via vLLM TP=1 for Qwen3.5-9B (matches Week 28/29 hybrid DeltaNet protocol)."""
    from vllm import LLM, SamplingParams

    model_key = "qwen35_9b"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D31._load_split_manifest(proto)
    slice_tasks = _eval_tasks_for_bench(bench, proto, sm)
    san_dir = ROOT / proto["paths"]["sanitized_dir"] / model_key / bench
    san_dir.mkdir(parents=True, exist_ok=True)
    tok = D31.load_backbone_tokenizer(mcfg)
    max_len = int(mcfg["max_seq_len"])
    is_oof = bool(bcfg["is_oof"])

    todo_arms = [a for a in arms if force or not _decode_outputs_complete(san_dir, a, slice_tasks)]
    if not todo_arms:
        print(f"[SKIP DECODE qwen35_9b/{bench}] Already complete: {arms}", flush=True)
        return

    def _run_vllm_dir(model_dir: str, tasks_by_sl: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
        llm = LLM(
            model=model_dir,
            tokenizer=mcfg["local_dir"],
            tensor_parallel_size=1,
            max_model_len=max_len,
            gpu_memory_utilization=0.88,
            dtype="bfloat16",
            enforce_eager=True,
            trust_remote_code=True,
        )
        res: dict[str, dict[str, dict[str, Any]]] = {}
        for sl, tasks in tasks_by_sl.items():
            if not tasks:
                res[sl] = {}
                continue
            prompts, budgets = _build_vllm_prompts(tok, pr, bcfg, max_len, tasks)
            sps = [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets]
            outs = llm.generate(prompts, sps, use_tqdm=False)
            sl_map = {}
            for t, o in zip(tasks, outs):
                clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                sl_map[t["id"]] = {
                    "id": t["id"], "fold": t["fold"], "policy_view": t["policy_view"],
                    "sanitized_text": clean, "is_empty": bool(fl["is_empty"]),
                    "truncated": (o.outputs[0].finish_reason == "length"),
                    "n_gen_tokens": len(o.outputs[0].token_ids),
                }
            res[sl] = sl_map
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return res

    def _merge_to_tmp(lora_path: Path, tmp_dir: Path) -> None:
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(mcfg["local_dir"], dtype=torch.bfloat16, device_map="cpu")
        pm = PeftModel.from_pretrained(base, str(lora_path))
        merged = pm.merge_and_unload()
        merged.save_pretrained(tmp_dir, safe_serialization=True)
        tok.save_pretrained(tmp_dir)
        # Copy tokenizer/config extras if needed
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json"):
            src = Path(mcfg["local_dir"]) / fn
            if src.exists() and not (tmp_dir / fn).exists():
                shutil.copy2(src, tmp_dir / fn)
        del merged, pm, base
        gc.collect()

    tmp_root = Path("/workspace/priv_aware_llm/tmp/w31_merge")
    tmp_root.mkdir(parents=True, exist_ok=True)

    for arm in todo_arms:
        t_arm = time.time()
        print(f"\n==== [W31 DECODE qwen35_9b/{bench}/{arm}] ====", flush=True)
        if arm == "B0":
            res = _run_vllm_dir(mcfg["local_dir"], slice_tasks)
            for sl, tasks in slice_tasks.items():
                C25.write_jsonl(san_dir / f"{arm}__{sl}.jsonl", [res[sl][t["id"]] for t in tasks])
        elif not is_oof:
            lp = _ckpt_dir(proto, model_key, bench, arm, "full") / "lora"
            assert (lp / "adapter_config.json").exists(), f"Missing LoRA: {lp}"
            mdir = Path(tempfile.mkdtemp(prefix=f"q35_{bench}_{arm}_full_", dir=str(tmp_root)))
            try:
                _merge_to_tmp(lp, mdir)
                res = _run_vllm_dir(str(mdir), slice_tasks)
                for sl, tasks in slice_tasks.items():
                    C25.write_jsonl(san_dir / f"{arm}__{sl}.jsonl", [res[sl][t["id"]] for t in tasks])
            finally:
                shutil.rmtree(mdir, ignore_errors=True)
        else:
            # Strict 5-fold OOF: merge each fold adapter once, decode its held-out slice(s), clean up immediately!
            pooled: dict[str, dict[str, dict[str, Any]]] = {sl: {} for sl in slice_tasks}
            for f in range(5):
                f_slice_tasks = {sl: [t for t in tasks if int(t["fold"]) == f] for sl, tasks in slice_tasks.items()}
                lp = _ckpt_dir(proto, model_key, bench, arm, f"f{f}") / "lora"
                assert (lp / "adapter_config.json").exists(), f"Missing fold {f} LoRA: {lp}"
                mdir = Path(tempfile.mkdtemp(prefix=f"q35_{bench}_{arm}_f{f}_", dir=str(tmp_root)))
                try:
                    _merge_to_tmp(lp, mdir)
                    res_f = _run_vllm_dir(str(mdir), f_slice_tasks)
                    for sl, mp in res_f.items():
                        for k, v in mp.items():
                            assert k not in pooled[sl], f"Duplicate OOF id {k}!"
                            pooled[sl][k] = v
                finally:
                    shutil.rmtree(mdir, ignore_errors=True)
            for sl, tasks in slice_tasks.items():
                assert len(pooled[sl]) == len(tasks), f"OOF coverage mismatch for {sl}: {len(pooled[sl])} vs {len(tasks)}"
                C25.write_jsonl(san_dir / f"{arm}__{sl}.jsonl", [pooled[sl][t["id"]] for t in tasks])
        print(f"  [DECODED qwen35_9b/{bench}/{arm}] in {round(time.time() - t_arm, 1)}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w31_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["train", "decode"])
    ap.add_argument("--model", required=True, choices=["llama8b", "qwen35_9b", "qwen4_35b"])
    ap.add_argument("--bench", required=True, choices=["quasileak", "privasis", "redacbench", "peep"])
    ap.add_argument("--arms", required=True, help="Comma-separated arms, e.g. A1,A1-J,P0,U-J")
    ap.add_argument("--folds", default="all", help="'all' or comma-separated fold IDs, e.g. '0,1,2'")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D31.load_w31_protocol(args.protocol)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.mode == "train":
        mcfg = proto["backbones"][args.model]
        bcfg = proto["datasets"][args.bench]
        tok = D31.load_backbone_tokenizer(mcfg)
        pad_id = int(tok.pad_token_id)
        sm = D31._load_split_manifest(proto)

        folds = [str(f) for f in bcfg["folds"]] if args.folds == "all" else [f.strip() for f in args.folds.split(",") if f.strip()]
        units_cache: dict[bool, list[dict[str, Any]]] = {}

        for arm in arms:
            spec = proto["methods"]["specs"][arm]
            if arm in ("B0", "R1"):
                print(f"[SKIP TRAIN] {arm} is not trainable", flush=True)
                continue
            if args.bench == "quasileak" and arm == "P0":
                print("[SKIP TRAIN] P0 aliases B2 on QuasiLeak!", flush=True)
                continue
            need_paired = bool(spec["paired"]) or (arm == "B3")
            if need_paired not in units_cache:
                units_cache[need_paired], _ = D31.build_w31_units(args.bench, paired=need_paired, tok=tok, proto=proto, sm=sm)
            for fv in folds:
                train_one_fit(proto, args.model, args.bench, arm, fv, units_cache[need_paired], pad_id, args.device, force=args.force)
    else:
        if args.model == "qwen35_9b":
            _decode_qwen35_merged_vllm(proto, args.bench, arms, force=args.force)
        else:
            _decode_with_native_lora_vllm(proto, args.model, args.bench, arms, force=args.force)


if __name__ == "__main__":
    main()
