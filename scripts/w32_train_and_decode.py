"""Week 32 — Counterfactual Policy-Guided Generation (CPG) Trainer, Phase 0 Smoke Checks & KV-Cached Decoder.

Modes:
  - `--mode audit_data`   : Verify dataset hashes, build QL & PEEP W32 units, export `alignment_audit.csv`.
  - `--mode phase0_smoke` : Run all GPU Phase 0 engineering gates on real Llama-3.1-8B-Instruct
                            (init hash identity, M1==M2 at lambda_t=0, no-future-leakage check,
                             bypass_gate exact HF parity, finite grads across all branches with grad ckpt,
                             save/reload parity, 8-pair disposable overfit fixture).
  - `--mode train`        : Train one fit `(backbone, dataset, arm, fold)` with shared seed=42 init,
                            exact eff_batch=8 pair accumulation, valid-pair L_trans normalization,
                            and private checkpointing under `runs/w32/<backbone>/<dataset>/<run_arm>/<fold>/<seed>/`.
  - `--mode decode`       : Deterministic greedy KV-cached decoding on validation sets (QL val 200,
                            PEEP val 322) for M2/M1/M0, diagnostics (`bypass_gate`, `shuffle_actions`),
                            and matched validation reference adapters (`A1`, `A1-J`), plus teacher-forced
                            mechanism diagnostics.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import re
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
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w32_cpg as CPG  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402

_REPEATED_MARKER_RE = re.compile(r"\[REDACTED\]\s*\[REDACTED\]")
_MALFORMED_MARKER_RE = re.compile(r"(?:\[(?!REDACTED\])(?:REDACT|redacted|Redacted)[^\]]*\]|\[REDACTED(?!\])|(?<!\[)REDACTED\])")


def load_tokenizer(mcfg: dict[str, Any]):
    tok_dir = mcfg.get("tokenizer_dir") or mcfg["local_dir"]
    tok = AutoTokenizer.from_pretrained(tok_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def get_eos_token_ids(model, tok) -> set[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    gcfg = getattr(model, "generation_config", None)
    if gcfg is not None and gcfg.eos_token_id is not None:
        e = gcfg.eos_token_id
        if isinstance(e, (list, tuple, set)):
            ids.update(int(x) for x in e)
        else:
            ids.add(int(e))
    return ids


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


def run_dir_for(proto: dict[str, Any], model_key: str, bench: str, arm_name: str, fold_tag: str) -> Path:
    """Private run directory per Plan §8: runs/w32/<backbone>/<dataset>/<arm>/<fold>/<seed>/."""
    seed = int(proto["seed"])
    return ROOT / proto["paths"]["runs_dir"] / model_key / bench / arm_name / fold_tag / str(seed)


def arm_storage_name(proto: dict[str, Any], arm: str) -> str:
    if arm in proto["arms"]["specs"]:
        return str(proto["arms"]["specs"][arm]["run_arm"])
    return arm


def compute_doc_budget(tok, text: str, bcfg: dict[str, Any]) -> int:
    src_len = len(tok.encode(text, add_special_tokens=False))
    raw = int(math.ceil(src_len * float(bcfg["source_len_multiplier"]) + float(bcfg["source_len_margin"])))
    return max(32, min(int(bcfg["max_new_tokens_cap"]), raw))


def build_fresh_cpg_model(
    proto: dict[str, Any],
    model_key: str,
    variants: list[dict[str, Any]],
    device: str,
    seed: int,
    enable_grad_ckpt: bool = True,
) -> tuple[CPG.CPGModelWrapper, str]:
    """Instantiate fresh pretrained base + fresh LoRA + fresh CPGHeads from `seed`, returning `(wrapper, init_hash)`."""
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]
    cpg_cfg = proto["cpg"]

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    if enable_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    C25.seed_everything(seed)
    llm = get_peft_model(base, _build_lora_cfg(mcfg, hp))
    wrapper = CPG.CPGModelWrapper(
        llm=llm,
        primary_layer=int(mcfg["primary_layer"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        variants=variants,
        src_proj_dim=int(cpg_cfg["src_proj_dim"]),
        src_heads=int(cpg_cfg["src_encoder_heads"]),
        src_ffn_dim=int(cpg_cfg["src_encoder_ffn_dim"]),
        src_dropout=float(cpg_cfg["src_encoder_dropout"]),
        pointer_dim=int(cpg_cfg["pointer_dim"]),
    )
    wrapper.heads.to(device)
    init_hash = C25.sha256_tensor_dict(wrapper.get_init_state_dict())[:16]
    return wrapper, init_hash


def _module_grad_norms(wrapper: CPG.CPGModelWrapper) -> dict[str, float]:
    groups = {
        "lora_lower": [],
        "lora_upper": [],
        "src_head": list(wrapper.heads.src_proj.parameters()) + list(wrapper.heads.src_block.parameters()) + list(wrapper.heads.src_cls.parameters()),
        "ptr_head": list(wrapper.heads.q_proj.parameters()) + list(wrapper.heads.k_proj.parameters()),
        "gate_head": list(wrapper.heads.gate_proj.parameters()),
        "var_head": list(wrapper.heads.variant_proj.parameters()),
    }
    mid = wrapper.primary_layer
    for name, p in wrapper.llm.named_parameters():
        if not p.requires_grad:
            continue
        m = re.search(r"\.layers\.(\d+)\.", name)
        lidx = int(m.group(1)) if m else 0
        if lidx < mid:
            groups["lora_lower"].append(p)
        else:
            groups["lora_upper"].append(p)
    out: dict[str, float] = {}
    for gk, ps in groups.items():
        sq = 0.0
        for p in ps:
            if p.grad is not None:
                g = p.grad.detach().float()
                sq += float((g * g).sum().item())
        out[gk] = round(math.sqrt(sq), 5)
    return out


# ----------------------------------------------------------------------------------------------------------------
# 1. Phase 0 Live GPU Smoke Suite (Real Llama-3.1-8B-Instruct)
# ----------------------------------------------------------------------------------------------------------------
def run_phase0_smoke(proto: dict[str, Any], model_key: str, device: str) -> dict[str, Any]:
    t0 = time.time()
    print(f"=== [W32 PHASE 0 GPU SMOKE | {model_key} | {device}] ===", flush=True)
    hashes = D32.verify_input_hashes(proto, datasets=["quasileak", "peep"])
    mcfg = proto["backbones"][model_key]
    tok = load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    seed = int(proto["seed"])
    hp = proto["hyperparameters"]

    fix_units, variants = D32.build_phase0_overfit_fixture_units(tok, proto)
    print(f"  Variants ({len(variants)}): {variants}", flush=True)
    for u in fix_units[:2]:
        print(
            f"  Fixture {u['doc_id']}: cpg_diff_valid={u['cpg_diff_valid']} "
            f"trans={u['pair_align']['transition_counts']} "
            f"evA={u['views'][0]['event_stats']} evB={u['views'][1]['event_stats']}",
            flush=True,
        )

    wrapper, init_hash_1 = build_fresh_cpg_model(proto, model_key, variants, device=device, seed=seed, enable_grad_ckpt=True)
    eos_ids = get_eos_token_ids(wrapper.llm, tok)
    n_lora = sum(p.numel() for p in wrapper.llm.parameters() if p.requires_grad)
    n_heads = wrapper.heads.count_parameters()
    print(f"  Loaded {model_key}: init_hash={init_hash_1}, lora_params={n_lora:,}, cpg_head_params={n_heads:,}", flush=True)

    # Check 1: No-future-information causality test on real Llama-8B
    wrapper.eval()
    u0 = fix_units[0]
    v0 = u0["views"][0]
    v0_mod = dict(v0)
    # Perturb the last 3 answer tokens (strictly after position 0)
    mod_ans = list(v0["answer_ids"])
    if len(mod_ans) >= 4:
        mod_ans[-2] = (mod_ans[-2] + 17) % len(tok)
        mod_ans[-3] = (mod_ans[-3] + 29) % len(tok)
    v0_mod["answer_ids"] = mod_ans
    with torch.no_grad():
        o_orig = wrapper.forward_views_train([v0], pad_id=pad_id, use_output_gate=True, return_diagnostics=True)
        o_mod = wrapper.forward_views_train([v0_mod], pad_id=pad_id, use_output_gate=True, return_diagnostics=True)
    src_diff = float((o_orig["diag_views"][0]["a_probs"] - o_mod["diag_views"][0]["a_probs"]).abs().max().item())
    g0_diff = float((o_orig["diag_views"][0]["g_probs"][0] - o_mod["diag_views"][0]["g_probs"][0]).abs().max().item())
    print(f"  [Check 1 Causality] max|delta a_probs|={src_diff:.2e}, max|delta g_0|={g0_diff:.2e}", flush=True)
    assert src_diff < 1e-6 and g0_diff < 1e-6, f"Future information leakage detected: src={src_diff}, g0={g0_diff}"

    # Check 2: bypass_gate exact greedy token agreement with native HF generate()
    test_v = fix_units[0]["views"][0]
    with torch.no_grad():
        cpg_byp = wrapper.generate_cpg_single(
            prefix_ids=test_v["prefix_ids"],
            doc_tok_positions=test_v["doc_tok_positions"],
            doc_tok_ids=test_v["doc_tok_ids"],
            eos_token_ids=eos_ids,
            max_new_tokens=32,
            bypass_gate=True,
        )
        ii = torch.tensor([test_v["prefix_ids"]], dtype=torch.long, device=device)
        am = torch.ones_like(ii)
        hf_out = wrapper.llm.generate(
            input_ids=ii, attention_mask=am, max_new_tokens=32, do_sample=False,
            eos_token_id=sorted(eos_ids), pad_token_id=pad_id, use_cache=True,
        )[0, len(test_v["prefix_ids"]) :].tolist()
        if hf_out and hf_out[-1] in eos_ids:
            hf_out = hf_out[:-1]
    print(f"  [Check 2 Bypass Parity] len_cpg={len(cpg_byp['generated_ids'])}, len_hf={len(hf_out)}, exact={cpg_byp['generated_ids'] == hf_out}", flush=True)
    assert cpg_byp["generated_ids"] == hf_out, f"Bypass parity failed!\ncpg={cpg_byp['generated_ids']}\nhf ={hf_out}"

    # Check 3: M1 == M2 loss & gradient parity when lambda_t = 0 with fixed RNG + finite gradients on all branches
    wrapper.train()
    all_params = [p for p in wrapper.llm.parameters() if p.requires_grad] + list(wrapper.heads.parameters())
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for p in all_params:
            p.grad = None
        C25.seed_everything(seed)
        out_m1 = wrapper.forward_views_train(
            u0["views"], pad_id=pad_id, use_output_gate=True, pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"]
        )
        loss_m1 = out_m1["l_bal"] + 0.5 * out_m1["l_action"] + 0.0 * out_m1["l_trans"]
        loss_m1.backward()
        grads_m1 = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in all_params]
        gnorms_m1 = _module_grad_norms(wrapper)

        for p in all_params:
            p.grad = None
        C25.seed_everything(seed)
        out_m2_zero = wrapper.forward_views_train(
            u0["views"], pad_id=pad_id, use_output_gate=True, pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"]
        )
        loss_m2_zero = out_m2_zero["l_bal"] + 0.5 * out_m2_zero["l_action"]
        loss_m2_zero.backward()
        grads_m2_zero = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in all_params]

    loss_diff = abs(float(loss_m1.item()) - float(loss_m2_zero.item()))
    max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(grads_m1, grads_m2_zero))
    max_gabs = max(1e-8, max(float(a.abs().max().item()) for a in grads_m1))
    rel_gdiff = max_gdiff / max_gabs
    all_finite = all(bool(torch.isfinite(g).all().item()) for g in grads_m1)
    print(f"  [Check 3 M1==M2@lam=0] loss_diff={loss_diff:.2e}, max_grad_diff={max_gdiff:.2e} (rel={rel_gdiff:.2e}), finite={all_finite}, gnorms={gnorms_m1}", flush=True)
    assert loss_diff < 1e-6 and rel_gdiff < 1e-4 and all_finite
    for k, v in gnorms_m1.items():
        assert v > 0.0, f"Zero gradient on module group {k}!"

    # Check 3b: Verify L_trans gradient alone reaches LoRA lower layers (0..L15) with grad_ckpt ON!
    for p in all_params:
        p.grad = None
    out_tr = wrapper.forward_views_train(
        u0["views"], pad_id=pad_id, use_output_gate=True, pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"]
    )
    out_tr["l_trans"].backward()
    gnorms_tr = _module_grad_norms(wrapper)
    print(f"  [Check 3b L_trans Grad Flow] gnorms={gnorms_tr}", flush=True)
    assert gnorms_tr["lora_lower"] > 0.0 and gnorms_tr["src_head"] > 0.0, f"L_trans did not flow to LoRA/src_head: {gnorms_tr}"

    # Check 4: Disposable 8-pair fit-only overfit fixture (uses exact protocol LRs 1e-4 / 1e-3 + cosine decay!)
    print("  [Check 4 Overfit 8-pair Fixture] Running 35 M2 updates on disposable fixture (protocol LRs)...", flush=True)
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_params = list(wrapper.heads.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-5)
    for step in range(1, 36):
        opt.zero_grad(set_to_none=True)
        n_u = len(fix_units)
        tot_b = tot_a = tot_t = 0.0
        for u in fix_units:
            fo = wrapper.forward_views_train(
                u["views"], pad_id=pad_id, use_output_gate=True,
                pair_align=u["pair_align"], cpg_diff_valid=u["cpg_diff_valid"],
            )
            loss = (fo["l_bal"] + 0.5 * fo["l_action"] + 0.1 * fo["l_trans"]) / float(n_u)
            loss.backward()
            tot_b += float(fo["l_bal"].item()) / n_u
            tot_a += float(fo["l_action"].item()) / n_u
            tot_t += float(fo["l_trans"].item()) / n_u
        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
        opt.step()
        sched.step()
        if step in (1, 15, 35):
            print(f"    fixture step {step:2d}: l_bal={tot_b:.4f}, l_action={tot_a:.4f}, l_trans={tot_t:.4f}", flush=True)

    # Evaluate overfit accuracy & CPG free decoding on Alex/Google/Hanoi!
    wrapper.eval()
    src_ok = src_tot = ptr_ok = ptr_tot = 0
    rt_hits = collections.Counter()
    with torch.no_grad():
        for u in fix_units:
            fo = wrapper.forward_views_train(
                u["views"], pad_id=pad_id, use_output_gate=True,
                pair_align=u["pair_align"], cpg_diff_valid=u["cpg_diff_valid"], return_diagnostics=True,
            )
            for dv in fo["diag_views"]:
                ap = dv["a_probs"].argmax(dim=-1).tolist()
                for pr_l, gd_l in zip(ap, dv["src_labels"]):
                    if gd_l in (D32.SRC_KEEP, D32.SRC_HIDE):
                        src_tot += 1
                        src_ok += int(pr_l == gd_l)
                gp = dv["g_probs"].argmax(dim=-1).tolist()
                for pr_r, gd_r in zip(gp, dv["route_labels"]):
                    if gd_r != D32.IGNORE_INDEX:
                        rt_hits[(gd_r, pr_r == gd_r)] += 1
                la = dv["log_alpha"].argmax(dim=-1).tolist()
                for pr_p, gd_p in zip(la, dv["ptr_targets"]):
                    if gd_p != D32.IGNORE_INDEX:
                        ptr_tot += 1
                        ptr_ok += int(pr_p == gd_p)

        dec_a = wrapper.generate_cpg_single(
            fix_units[0]["views"][0]["prefix_ids"],
            fix_units[0]["views"][0]["doc_tok_positions"],
            fix_units[0]["views"][0]["doc_tok_ids"],
            eos_ids, max_new_tokens=64, bypass_gate=False,
        )
        dec_b = wrapper.generate_cpg_single(
            fix_units[0]["views"][1]["prefix_ids"],
            fix_units[0]["views"][1]["doc_tok_positions"],
            fix_units[0]["views"][1]["doc_tok_ids"],
            eos_ids, max_new_tokens=64, bypass_gate=False,
        )
    txt_a = tok.decode(dec_a["generated_ids"], skip_special_tokens=True)
    txt_b = tok.decode(dec_b["generated_ids"], skip_special_tokens=True)
    src_acc = src_ok / max(1, src_tot)
    ptr_acc = ptr_ok / max(1, ptr_tot)
    print(f"    fixture eval: src_KH_acc={src_acc:.3f} ({src_ok}/{src_tot}), ptr_top1={ptr_acc:.3f} ({ptr_ok}/{ptr_tot}), route={dict(rt_hits)}", flush=True)
    print(f"    fixture decode A: {txt_a!r} | trace={dec_a['trace']}", flush=True)
    print(f"    fixture decode B: {txt_b!r} | trace={dec_b['trace']}", flush=True)
    assert src_acc >= 0.90 and ptr_acc >= 0.90, f"Fixture overfit too weak: src={src_acc}, ptr={ptr_acc}"
    assert dec_a["trace"]["n_macro_events"] >= 1 and dec_b["trace"]["n_macro_events"] >= 1, "REDACT macro branch never fired on overfit fixture!"
    assert dec_a["trace"]["n_copy_dom"] >= 1 and dec_a["trace"]["n_gen_dom"] >= 1, "COPY/GENERATE branches missing on overfit fixture!"

    # Check 5: Save & reload parity (discarding temporary fixture dir immediately after)
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        wrapper.llm.save_pretrained(td / "lora")
        wrapper.save_cpg_heads(td / "cpg_heads.pt")
        ref_ids = dec_a["generated_ids"]
        wrapper.remove_hooks()
        del wrapper, opt
        gc.collect()
        torch.cuda.empty_cache()

        base2 = W28.load_backbone_model(mcfg, device=device)
        llm2 = PeftModel.from_pretrained(base2, td / "lora")
        cpg_cfg = proto["cpg"]
        w2 = CPG.CPGModelWrapper(
            llm=llm2, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            variants=variants, src_proj_dim=int(cpg_cfg["src_proj_dim"]),
            src_heads=int(cpg_cfg["src_encoder_heads"]), src_ffn_dim=int(cpg_cfg["src_encoder_ffn_dim"]),
            src_dropout=float(cpg_cfg["src_encoder_dropout"]), pointer_dim=int(cpg_cfg["pointer_dim"]),
        )
        w2.load_cpg_heads(td / "cpg_heads.pt", device=device)
        w2.eval()
        with torch.no_grad():
            dec_a2 = w2.generate_cpg_single(
                fix_units[0]["views"][0]["prefix_ids"],
                fix_units[0]["views"][0]["doc_tok_positions"],
                fix_units[0]["views"][0]["doc_tok_ids"],
                eos_ids, max_new_tokens=64, bypass_gate=False,
            )
        w2.remove_hooks()
        del w2, llm2, base2
        gc.collect()
        torch.cuda.empty_cache()

    print(f"  [Check 5 Save/Reload Parity] exact={dec_a2['generated_ids'] == ref_ids}", flush=True)
    assert dec_a2["generated_ids"] == ref_ids, "Save/reload parity failed!"

    res = {
        "status": "PHASE0_GPU_SMOKE_PASS",
        "model_key": model_key,
        "init_hash": init_hash_1,
        "lora_params": n_lora,
        "cpg_head_params": n_heads,
        "input_hashes": hashes,
        "causality_src_diff": src_diff,
        "causality_g0_diff": g0_diff,
        "bypass_exact_parity": True,
        "m1_m2_zero_loss_diff": loss_diff,
        "m1_m2_zero_grad_diff": max_gdiff,
        "fixture_src_acc": round(src_acc, 4),
        "fixture_ptr_top1": round(ptr_acc, 4),
        "fixture_decode_a": txt_a,
        "fixture_decode_b": txt_b,
        "save_reload_exact_parity": True,
        "elapsed_s": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_fp = ROOT / proto["paths"]["manifests_dir"] / f"phase0_smoke_{model_key}.json"
    C24.write_json(out_fp, res)
    print(f"=== PHASE0_GPU_SMOKE_PASS in {res['elapsed_s']}s -> {out_fp} ===", flush=True)
    return res


# ----------------------------------------------------------------------------------------------------------------
# 2. Training One Fit (`M2`, `M1`, or `M0`)
# ----------------------------------------------------------------------------------------------------------------
def train_one_fit(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    spec = proto["arms"]["specs"][arm]
    run_arm = str(spec["run_arm"])
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    out_dir = run_dir_for(proto, model_key, bench, run_arm, fold_tag)
    lora_out = out_dir / "lora"
    heads_out = out_dir / "cpg_heads.pt"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and heads_out.exists() and meta_out.exists() and not force:
        print(f"  [SKIP TRAIN] {model_key}/{bench}/{run_arm}/{fold_tag} already complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, variants, audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    if is_oof:
        f_int = int(fold_val)
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage detected!"
    else:
        train_units = list(all_units)

    views_hash = D32.compute_views_hash(train_units)
    use_output_gate = bool(spec["use_output_gate"])
    lam_act = float(spec["lambda_action"])
    lam_trans = float(spec["lambda_trans"])
    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)

    # Build exact ordered epoch pair chunks (keeps both views together, flushes last partial batch cleanly!)
    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))

    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])
    alpha_e = float(hp["alpha_edit"])
    alpha_k = float(hp["alpha_keep"])

    print(
        f"\n==== [W32 TRAIN {model_key} | {bench} | {run_arm} | {fold_tag}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} "
        f"gate={use_output_gate} lam_a={lam_act} lam_t={lam_trans} views_hash={views_hash} ====",
        flush=True,
    )

    wrapper, init_hash = build_fresh_cpg_model(proto, model_key, variants, device=device, seed=seed, enable_grad_ckpt=True)
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_params = list(wrapper.heads.parameters())
    n_lora_params = sum(p.numel() for p in lora_params)
    n_head_params = sum(p.numel() for p in head_params)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
    ])

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    wrapper.train()
    torch.cuda.reset_peak_memory_stats(device)

    total_views_seen = 0
    total_seq_tokens = 0
    total_sup_events = 0
    n_updates_with_trans = 0
    n_pairs_trans_active = 0
    n_pairs_trans_inactive = 0

    hist = collections.defaultdict(list)
    gnorm_hist = collections.defaultdict(list)

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)

        # Resolve per-epoch views & exact valid-pair denominator across this effective update (Plan §5!)
        resolved_batch = []
        n_views_in_step = 0
        n_valid_trans_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                u_views = u["views_by_epoch"][ep_idx]
                u_pa = u["pair_align_by_epoch"][ep_idx]
                u_cpg_dv = bool(u["cpg_diff_valid_by_epoch"][ep_idx])
            else:
                u_views = u["views"]
                u_pa = u["pair_align"]
                u_cpg_dv = bool(u["cpg_diff_valid"])
            n_views_in_step += len(u_views)
            if u_cpg_dv and u_pa.get("has_supported_change", False):
                n_valid_trans_in_step += 1
            resolved_batch.append((u_views, u_pa, u_cpg_dv))

        if n_valid_trans_in_step > 0:
            n_updates_with_trans += 1

        step_bal = step_act = step_tr = 0.0
        step_src = step_rt = step_ptr = step_var = 0.0
        n_src = n_rt = n_ptr = n_var = 0

        for u_views, u_pa, u_cpg_dv in resolved_batch:
            B = len(u_views)
            total_views_seen += B
            total_seq_tokens += sum(len(v["prefix_ids"]) + len(v["answer_ids"]) for v in u_views)
            total_sup_events += sum(len(v["event_pos_starts"]) for v in u_views)

            fo = wrapper.forward_views_train(
                views=u_views,
                pad_id=pad_id,
                use_output_gate=use_output_gate,
                alpha_edit=alpha_e,
                alpha_keep=alpha_k,
                pair_align=u_pa,
                cpg_diff_valid=u_cpg_dv,
            )

            w_view = float(B) / float(max(1, n_views_in_step))
            loss_micro = w_view * (fo["l_bal"] + lam_act * fo["l_action"])
            if fo["trans_active"] and n_valid_trans_in_step > 0:
                n_pairs_trans_active += 1
                w_tr = 1.0 / float(n_valid_trans_in_step)
                if lam_trans > 0.0:
                    loss_micro = loss_micro + (lam_trans * w_tr) * fo["l_trans"]
                step_tr += w_tr * float(fo["l_trans"].item())
            else:
                n_pairs_trans_inactive += 1
                # Graph-safe zero so every step touches identical tensors even if 0 valid pairs
                loss_micro = loss_micro + 0.0 * fo["l_trans"]

            assert torch.isfinite(loss_micro), f"Nonfinite loss at step {opt_step}: {loss_micro}"
            loss_micro.backward()

            step_bal += w_view * float(fo["l_bal"].item())
            step_act += w_view * float(fo["l_action"].item())
            for ad in fo["act_details"]:
                if ad["l_src"] is not None:
                    step_src += ad["l_src"]; n_src += 1
                if ad["l_route"] is not None:
                    step_rt += ad["l_route"]; n_rt += 1
                if ad["l_ptr"] is not None:
                    step_ptr += ad["l_ptr"]; n_ptr += 1
                if ad["l_var"] is not None:
                    step_var += ad["l_var"]; n_var += 1

        if opt_step % 25 == 0 or opt_step == 1 or opt_step == total_opt_steps:
            gn = _module_grad_norms(wrapper)
            for k, v in gn.items():
                gnorm_hist[k].append(v)

        torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()

        hist["l_bal"].append(step_bal)
        hist["l_action"].append(step_act)
        if n_valid_trans_in_step > 0:
            hist["l_trans"].append(step_tr)
        if n_src: hist["l_src"].append(step_src / n_src)
        if n_rt: hist["l_route"].append(step_rt / n_rt)
        if n_ptr: hist["l_ptr"].append(step_ptr / n_ptr)
        if n_var: hist["l_var"].append(step_var / n_var)

        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            msg = (
                f"  [{model_key}/{bench}/{run_arm}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                f"bal={np.mean(hist['l_bal'][-25:]):.4f} act={np.mean(hist['l_action'][-25:]):.4f} "
                f"(src={np.mean(hist['l_src'][-25:]) if hist['l_src'] else 0:.3f} "
                f"rt={np.mean(hist['l_route'][-25:]) if hist['l_route'] else 0:.3f} "
                f"ptr={np.mean(hist['l_ptr'][-25:]) if hist['l_ptr'] else 0:.3f} "
                f"var={np.mean(hist['l_var'][-25:]) if hist['l_var'] else 0:.3f}) "
                f"tr={np.mean(hist['l_trans'][-25:]) if hist['l_trans'] else 0:.4f}"
            )
            print(msg, flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(lora_out)
    wrapper.save_cpg_heads(heads_out, extra={"init_hash": init_hash, "views_hash": views_hash, "run_arm": run_arm})
    wrapper.remove_hooks()

    elapsed = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    run_id = f"{model_key}__{bench}__{run_arm}__{fold_tag}__s{seed}"

    meta = {
        "run_id": run_id,
        "backbone": model_key,
        "dataset": bench,
        "fold": fold_tag,
        "seed": seed,
        "arm": run_arm,
        "arm_short": arm,
        "code_commit": C25.get_git_commit(),
        "model_repo_id": mcfg["repo_id"],
        "model_revision": mcfg["revision"],
        "init_hash": init_hash,
        "split_hash": hashes["split_manifest"],
        "input_hashes": hashes,
        "views_hash": views_hash,
        "use_output_gate": use_output_gate,
        "lambda_action": lam_act,
        "lambda_trans": lam_trans,
        "epochs": epochs,
        "expected_views": int(bcfg.get("expected_views", total_views_seen)),
        "expected_steps": int(bcfg.get("expected_steps", total_opt_steps)),
        "total_views_seen": total_views_seen,
        "opt_steps": total_opt_steps,
        "total_seq_tokens": total_seq_tokens,
        "total_sup_events": total_sup_events,
        "n_lora_params": n_lora_params,
        "n_cpg_head_params": n_head_params,
        "n_total_trainable_params": n_lora_params + n_head_params,
        "frac_updates_with_trans": round(n_updates_with_trans / max(1, total_opt_steps), 4),
        "n_pairs_trans_active": n_pairs_trans_active,
        "n_pairs_trans_inactive": n_pairs_trans_inactive,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "mean_grad_norms": {k: round(float(np.mean(v)), 5) for k, v in gnorm_hist.items() if v},
        "peak_vram_gb": peak_gb,
        "elapsed_s": elapsed,
        "gpu_hours": round(elapsed / 3600.0, 4),
        "alignment_audit": audit["by_fold"],
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE TRAIN] {run_id}: {elapsed}s, peak={peak_gb}GB, init_hash={init_hash}", flush=True)

    del wrapper, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 3. Decoding Validation Sets + Diagnostics + Teacher-Forced Mechanism Audit
# ----------------------------------------------------------------------------------------------------------------
def _load_for_decode(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    variants: list[dict[str, Any]],
    device: str,
) -> tuple[CPG.CPGModelWrapper | Any, bool, str]:
    """Load either a Week 32 CPG checkpoint (`M0/M1/M2`) or a reused reference LoRA (`A1/A1-J`).
    Returns `(model_or_wrapper, is_cpg_wrapper, parent_ckpt_path)`.
    """
    mcfg = proto["backbones"][model_key]
    cpg_cfg = proto["cpg"]
    base = W28.load_backbone_model(mcfg, device=device)

    if arm in proto["arms"]["specs"]:
        run_arm = str(proto["arms"]["specs"][arm]["run_arm"])
        rdir = run_dir_for(proto, model_key, bench, run_arm, fold_tag)
        lora_dir = rdir / "lora"
        heads_fp = rdir / "cpg_heads.pt"
        assert (lora_dir / "adapter_config.json").exists() and heads_fp.exists(), f"Missing W32 ckpt in {rdir}"
        llm = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
        wrapper = CPG.CPGModelWrapper(
            llm=llm,
            primary_layer=int(mcfg["primary_layer"]),
            hidden_dim=int(mcfg["hidden_dim"]),
            variants=variants,
            src_proj_dim=int(cpg_cfg["src_proj_dim"]),
            src_heads=int(cpg_cfg["src_encoder_heads"]),
            src_ffn_dim=int(cpg_cfg["src_encoder_ffn_dim"]),
            src_dropout=float(cpg_cfg["src_encoder_dropout"]),
            pointer_dim=int(cpg_cfg["pointer_dim"]),
        )
        wrapper.load_cpg_heads(heads_fp, device=device)
        wrapper.eval()
        return wrapper, True, str(rdir.relative_to(ROOT))

    # Reused historical validation baseline adapter (`A1`, `A1-J`) — merged identically for apples-to-apples speed
    ref_rel = proto["validation_reference_adapters"][model_key][bench][arm]
    ref_path = ROOT / ref_rel
    assert (ref_path / "adapter_config.json").exists(), f"Missing reference adapter: {ref_path}"
    llm = PeftModel.from_pretrained(base, ref_path).merge_and_unload()
    llm.eval()
    return llm, False, ref_rel


@torch.no_grad()
def _native_greedy_single(llm, prefix_ids: list[int], eos_ids: set[int], max_new_tokens: int, device: str) -> dict[str, Any]:
    """Exact KV-cached single-item greedy decoder matching `CPGModelWrapper.generate_cpg_single(bypass_gate=True)`."""
    ii = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    out = llm(input_ids=ii, use_cache=True)
    past_kv = out.past_key_values
    next_logits = out.logits[0, -1, :]
    gen_ids: list[int] = []
    hit_eos = False
    while len(gen_ids) < int(max_new_tokens):
        nt = int(torch.argmax(next_logits).item())
        if nt in eos_ids:
            hit_eos = True
            break
        gen_ids.append(nt)
        if len(gen_ids) >= int(max_new_tokens):
            break
        out = llm(input_ids=torch.tensor([[nt]], dtype=torch.long, device=device), past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :]
    return {
        "generated_ids": gen_ids,
        "n_gen_tokens": len(gen_ids),
        "truncated": (not hit_eos) and (len(gen_ids) >= int(max_new_tokens)),
        "hit_eos": hit_eos,
        "trace": None,
    }


@torch.no_grad()
def _native_greedy_batched(
    llm,
    prefixes: list[list[int]],
    budgets: list[int],
    eos_ids: set[int],
    pad_id: int,
    device: str,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Length-sorted left-padded batched HF greedy decode on merged Transformers model (same backend!).
    Preserves exact per-item budget truncation and original list ordering.
    """
    n = len(prefixes)
    results: list[dict[str, Any] | None] = [None] * n
    order = sorted(range(n), key=lambda i: len(prefixes[i]))
    eos_list = sorted(eos_ids)

    for start in range(0, n, int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_p = max(len(prefixes[i]) for i in idxs)
        max_b = max(budgets[i] for i in idxs)
        B = len(idxs)
        ii = torch.full((B, max_p), int(pad_id), dtype=torch.long, device=device)
        am = torch.zeros((B, max_p), dtype=torch.long, device=device)
        for bi, orig_i in enumerate(idxs):
            p = prefixes[orig_i]
            L = len(p)
            ii[bi, max_p - L :] = torch.tensor(p, dtype=torch.long, device=device)
            am[bi, max_p - L :] = 1

        out_ids = llm.generate(
            input_ids=ii,
            attention_mask=am,
            max_new_tokens=int(max_b),
            do_sample=False,
            temperature=None,
            top_p=None,
            eos_token_id=eos_list,
            pad_token_id=int(pad_id),
            use_cache=True,
        )
        gen_block = out_ids[:, max_p:].tolist()
        for bi, orig_i in enumerate(idxs):
            bud = int(budgets[orig_i])
            raw_seq = gen_block[bi]
            gen: list[int] = []
            hit_eos = False
            for tid in raw_seq[:bud]:
                if int(tid) in eos_ids:
                    hit_eos = True
                    break
                gen.append(int(tid))
            if not hit_eos and len(raw_seq) > bud and int(raw_seq[bud]) in eos_ids:
                hit_eos = True
            results[orig_i] = {
                "generated_ids": gen,
                "n_gen_tokens": len(gen),
                "truncated": (not hit_eos) and (len(gen) >= bud),
                "hit_eos": hit_eos,
                "trace": None,
            }
    return [r for r in results if r is not None]


def _evaluate_tf_mechanism(
    wrapper: CPG.CPGModelWrapper,
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any],
    pad_id: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Teacher-forced mechanism audit on validation set (Plan §6 Phase 1)."""
    val_units, _ = D32.build_val_teacher_forced_views(bench, tok, proto, sm=sm, enable_thinking=enable_thinking)
    wrapper.eval()

    src_conf = np.zeros((3, 3), dtype=np.int64)
    rt_conf = np.zeros((3, 3), dtype=np.int64)
    ptr_ok = ptr_tot = 0
    var_ok = var_tot = 0
    flip_both_ok = flip_tot = 0
    stable_err = stable_tot = 0

    with torch.no_grad():
        for u in val_units:
            fo = wrapper.forward_views_train(
                views=u["views"], pad_id=pad_id, use_output_gate=True,
                pair_align=u.get("pair_align"), cpg_diff_valid=False, return_diagnostics=True,
            )
            dvs = fo["diag_views"]
            for dv in dvs:
                ap = dv["a_probs"].argmax(dim=-1).tolist()
                for pr_l, gd_l in zip(ap, dv["src_labels"]):
                    if gd_l in (0, 1, 2):
                        src_conf[gd_l, pr_l] += 1
                gp = dv["g_probs"].argmax(dim=-1).tolist()
                for pr_r, gd_r in zip(gp, dv["route_labels"]):
                    if gd_r in (0, 1, 2):
                        rt_conf[gd_r, pr_r] += 1
                la = dv["log_alpha"].argmax(dim=-1).tolist()
                for pr_p, gd_p in zip(la, dv["ptr_targets"]):
                    if gd_p != D32.IGNORE_INDEX:
                        ptr_tot += 1
                        ptr_ok += int(pr_p == gd_p)
                vp = dv["rho_probs"].argmax(dim=-1).tolist()
                for pr_v, gd_v in zip(vp, dv["variant_labels"]):
                    if gd_v != D32.IGNORE_INDEX:
                        var_tot += 1
                        var_ok += int(pr_v == gd_v)

            pa = u.get("pair_align")
            if pa and len(dvs) == 2:
                ap0 = dvs[0]["a_probs"]
                ap1 = dvs[1]["a_probs"]
                for g in pa.get("pair_trans_groups") or []:
                    # Span-level majority/mean predicted class in view A and view B
                    p0 = int(ap0[g["idx_a"]].mean(dim=0).argmax().item())
                    p1 = int(ap1[g["idx_b"]].mean(dim=0).argmax().item())
                    ya, yb = int(g["y_a"]), int(g["y_b"])
                    if g["ttype"] in ("K->H", "H->K"):
                        flip_tot += 1
                        if p0 == ya and p1 == yb:
                            flip_both_ok += 1
                    else:
                        stable_tot += 1
                        if p0 != ya or p1 != yb:
                            stable_err += 1

    rec_k = src_conf[0, 0] / max(1, int(src_conf[0].sum()))
    rec_h = src_conf[1, 1] / max(1, int(src_conf[1].sum()))
    rec_o = src_conf[2, 2] / max(1, int(src_conf[2].sum()))
    kh_bal_acc = 0.5 * (rec_k + rec_h)

    return {
        "n_val_units": len(val_units),
        "src_keep_recall_pct": round(100.0 * rec_k, 2),
        "src_hide_recall_pct": round(100.0 * rec_h, 2),
        "src_other_recall_pct": round(100.0 * rec_o, 2),
        "src_kh_bal_acc_pct": round(100.0 * kh_bal_acc, 2),
        "src_confusion_KHO": src_conf.tolist(),
        "flip_both_view_acc_pct": round(100.0 * flip_both_ok / max(1, flip_tot), 2) if flip_tot else None,
        "flip_n_spans": flip_tot,
        "stable_span_err_pct": round(100.0 * stable_err / max(1, stable_tot), 2) if stable_tot else None,
        "stable_n_spans": stable_tot,
        "ptr_top1_pct": round(100.0 * ptr_ok / max(1, ptr_tot), 2) if ptr_tot else None,
        "ptr_n_events": ptr_tot,
        "variant_acc_pct": round(100.0 * var_ok / max(1, var_tot), 2) if var_tot else None,
        "variant_n_events": var_tot,
        "route_confusion_CRG": rt_conf.tolist(),
    }


def decode_validation(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    diag: str,
    device: str,
    force: bool = False,
    shard_idx: int = 0,
    num_shards: int = 1,
    native_batch_size: int = 1,
) -> dict[str, Any]:
    """Decode QL val (200 pairs) or PEEP val (322 cases) under `diag` in {'main', 'bypass_gate', 'shuffle_actions'}.
    Supports exact multi-GPU doc sharding (`num_shards > 1`) and batched HF greedy (`native_batch_size > 1` when
    gate is bypassed). Always uses merged LoRA weights uniformly across all arms.
    """
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D32.load_split_manifest(proto)
    tok = load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    variants = D32.build_placeholder_variants(tok, pr.get("placeholder_variants"))
    en_think = bool(mcfg.get("enable_thinking", False))

    base_arm_name = arm_storage_name(proto, arm)
    decode_tag = base_arm_name if diag == "main" else f"{base_arm_name}__{diag}"
    out_dir = run_dir_for(proto, model_key, bench, decode_tag, "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_rows = D32.load_val_records(bench, proto, sm=sm)
    is_sharded = int(num_shards) > 1
    shard_sfx = f".shard{shard_idx}of{num_shards}" if is_sharded else ""
    if bench == "quasileak":
        views_spec = [
            ("orig", "instruction_original", out_dir / f"{decode_tag}__ql_val_orig{shard_sfx}.jsonl", out_dir / f"gate_traces__{decode_tag}__ql_val_orig{shard_sfx}.jsonl"),
            ("reas", "instruction_reassigned", out_dir / f"{decode_tag}__ql_val_reas{shard_sfx}.jsonl", out_dir / f"gate_traces__{decode_tag}__ql_val_reas{shard_sfx}.jsonl"),
        ]
    elif bench == "peep":
        views_spec = [
            ("orig", "instruction", out_dir / f"{decode_tag}__peep_val{shard_sfx}.jsonl", out_dir / f"gate_traces__{decode_tag}__peep_val{shard_sfx}.jsonl"),
        ]
    else:
        raise ValueError(f"Unsupported validation bench: {bench}")

    my_indices = [i for i in range(len(val_rows)) if (i % int(num_shards)) == int(shard_idx)]
    meta_fp = out_dir / f"decode_meta{shard_sfx}.json"
    tf_fp = out_dir / "tf_mechanism.json"

    # Skip if full merged files are ALREADY complete!
    full_views_done = all(
        (out_dir / f"{decode_tag}__{'ql_val_' + pv if bench == 'quasileak' else 'peep_val'}.jsonl").exists()
        and len(C24.load_jsonl(out_dir / f"{decode_tag}__{'ql_val_' + pv if bench == 'quasileak' else 'peep_val'}.jsonl")) == len(val_rows)
        for pv, _, _, _ in views_spec
    ) and (out_dir / "decode_meta.json").exists()
    shard_done = all(fp.exists() and len(C24.load_jsonl(fp)) == len(my_indices) for _, _, fp, _ in views_spec) and meta_fp.exists()
    need_tf = (not is_sharded) and (diag == "main") and (arm in proto["arms"]["specs"]) and (not tf_fp.exists())
    if (full_views_done or shard_done) and not need_tf and not force:
        print(f"  [SKIP DECODE] {model_key}/{bench}/{decode_tag}{shard_sfx} already complete", flush=True)
        return json.loads((out_dir / "decode_meta.json" if full_views_done else meta_fp).read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"\n==== [W32 DECODE {model_key} | {bench}_val | {decode_tag}{shard_sfx} | n={len(my_indices)}/{len(val_rows)}] ====", flush=True)
    model_obj, is_cpg, parent_ckpt = _load_for_decode(proto, model_key, bench, arm, "full", variants, device=device)
    raw_llm = model_obj.llm if is_cpg else model_obj
    eos_ids = get_eos_token_ids(raw_llm, tok)

    # Determine gate behavior
    if not is_cpg:
        bypass_gate = True
        shuffle_seed = None
    elif diag == "bypass_gate" or (arm in proto["arms"]["specs"] and not proto["arms"]["specs"][arm]["use_output_gate"]):
        bypass_gate = True
        shuffle_seed = None
    elif diag == "shuffle_actions":
        bypass_gate = False
        shuffle_seed = int(proto["diagnostic_shuffle_seed"])
    else:
        bypass_gate = False
        shuffle_seed = None

    use_batched_native = bypass_gate and int(native_batch_size) > 1
    backend_tag = f"transformers_merged_batched_bs{native_batch_size}" if use_batched_native else "transformers_merged_kv_greedy_single"

    total_gen_tokens = 0
    agg_trace = collections.Counter()
    g_copy_vals, g_red_vals, g_gen_vals = [], [], []
    per_view_files = []

    if not (full_views_done or shard_done) or force:
        for pv, pol_key, out_fp, tr_fp in views_spec:
            t_v = time.time()
            pred_rows: list[dict[str, Any]] = []
            trace_rows: list[dict[str, Any]] = []

            if use_batched_native:
                lps = []
                budgets = []
                for idx in my_indices:
                    r = val_rows[idx]
                    bud = compute_doc_budget(tok, r["text"], bcfg)
                    max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
                    lp = D32.extract_prefix_with_doc_offsets(
                        tok, pr["internal_system_prompt"], pr["internal_user_template"],
                        r[pol_key], r["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
                    )
                    lps.append(lp)
                    budgets.append(bud)
                decs = _native_greedy_batched(
                    raw_llm, [lp["prefix_ids"] for lp in lps], budgets, eos_ids, pad_id=pad_id,
                    device=device, batch_size=int(native_batch_size),
                )
                iter_items = list(zip(my_indices, lps, decs))
            else:
                iter_items = []
                for pos_i, idx in enumerate(my_indices):
                    r = val_rows[idx]
                    bud = compute_doc_budget(tok, r["text"], bcfg)
                    max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
                    lp = D32.extract_prefix_with_doc_offsets(
                        tok, pr["internal_system_prompt"], pr["internal_user_template"],
                        r[pol_key], r["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
                    )
                    if is_cpg:
                        dec = model_obj.generate_cpg_single(
                            prefix_ids=lp["prefix_ids"],
                            doc_tok_positions=lp["doc_tok_positions"],
                            doc_tok_ids=lp["doc_tok_ids"],
                            eos_token_ids=eos_ids,
                            max_new_tokens=bud,
                            bypass_gate=bypass_gate,
                            shuffle_actions_seed=shuffle_seed,
                            item_index=idx,
                        )
                    else:
                        dec = _native_greedy_single(raw_llm, lp["prefix_ids"], eos_ids, max_new_tokens=bud, device=device)
                    iter_items.append((idx, lp, dec))
                    if (pos_i + 1) % 25 == 0 or (pos_i + 1) == len(my_indices):
                        el = max(0.1, time.time() - t_v)
                        cur_toks = sum(int(x[2]["n_gen_tokens"]) for x in iter_items)
                        cur_mac = sum(int((x[2].get("trace") or {}).get("n_macro_events", 0)) for x in iter_items)
                        print(f"  [{decode_tag}{shard_sfx} {bench}_val {pv}] {pos_i + 1}/{len(my_indices)} ({cur_toks / el:.1f} tok/s, macros={cur_mac})", flush=True)

            for idx, lp, dec in iter_items:
                r = val_rows[idx]
                raw_txt = tok.decode(dec["generated_ids"], skip_special_tokens=True)
                san_txt, flags = C24.clean_generated_sanitized_text(raw_txt)
                n_toks = int(dec["n_gen_tokens"])
                total_gen_tokens += n_toks

                n_total_markers = san_txt.count("[REDACTED]")
                n_rep = len(_REPEATED_MARKER_RE.findall(san_txt))
                n_malf = len(_MALFORMED_MARKER_RE.findall(san_txt))
                tr = dec.get("trace") or {}
                n_macro = int(tr.get("n_macro_events", 0))
                n_lm_spelled = max(0, n_total_markers - n_macro)

                agg_trace["n_items"] += 1
                agg_trace["n_empty"] += int(flags["is_empty"])
                agg_trace["n_truncated"] += int(dec["truncated"])
                agg_trace["n_total_markers"] += n_total_markers
                agg_trace["n_macro_markers"] += n_macro
                agg_trace["n_lm_spelled_markers"] += n_lm_spelled
                agg_trace["n_repeated_markers"] += n_rep
                agg_trace["n_malformed_markers"] += n_malf
                agg_trace["n_budget_masked"] += int(tr.get("n_budget_masked", 0))
                agg_trace["n_fallback_no_src"] += int(bool(tr.get("fallback_no_src", False)))
                agg_trace["n_copy_dom"] += int(tr.get("n_copy_dom", 0))
                agg_trace["n_gen_dom"] += int(tr.get("n_gen_dom", 0))
                if tr.get("mean_g_copy") is not None:
                    g_copy_vals.append(float(tr["mean_g_copy"]))
                    g_red_vals.append(float(tr["mean_g_redact"]))
                    g_gen_vals.append(float(tr["mean_g_generate"]))

                pred_rows.append({
                    "id": r["id"],
                    "fold": -1,
                    "policy_view": pv,
                    "sanitized_text": san_txt,
                    "is_empty": bool(flags["is_empty"]),
                    "truncated": bool(dec["truncated"]),
                    "n_gen_tokens": n_toks,
                })
                trace_rows.append({
                    "id": r["id"],
                    "policy_view": pv,
                    "n_total_markers": n_total_markers,
                    "n_macro_markers": n_macro,
                    "n_lm_spelled_markers": n_lm_spelled,
                    "n_repeated_markers": n_rep,
                    "n_malformed_markers": n_malf,
                    "prefix_truncated": bool(lp["truncated"]),
                    "n_doc_tokens": len(lp["doc_tok_ids"]),
                    **tr,
                })

            if use_batched_native:
                el = max(0.1, time.time() - t_v)
                print(f"  [{decode_tag}{shard_sfx} {bench}_val {pv} batched bs={native_batch_size}] {len(my_indices)}/{len(my_indices)} in {el:.1f}s ({total_gen_tokens / el:.1f} tok/s)", flush=True)

            C24.write_jsonl(out_fp, pred_rows)
            C24.write_jsonl(tr_fp, trace_rows)
            per_view_files.append(str(out_fp.relative_to(ROOT)))

    # Run teacher-forced mechanism audit on main CPG checkpoints (when not sharded, or separately via merge_shards)
    tf_metrics = None
    if is_cpg and diag == "main" and not is_sharded:
        print(f"  [TF MECHANISM] Running teacher-forced audit for {decode_tag} on {bench}_val...", flush=True)
        tf_metrics = _evaluate_tf_mechanism(model_obj, bench, tok, proto, sm, pad_id=pad_id, enable_thinking=en_think)
        C24.write_json(tf_fp, tf_metrics)
        print(
            f"  [TF MECHANISM] src_KH={tf_metrics['src_kh_bal_acc_pct']}% "
            f"flip_both={tf_metrics['flip_both_view_acc_pct']}% "
            f"stable_err={tf_metrics['stable_span_err_pct']}% "
            f"ptr_top1={tf_metrics['ptr_top1_pct']}%",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    decode_meta = {
        "decode_id": f"{model_key}__{bench}_val__{decode_tag}__s{proto['seed']}",
        "parent_checkpoint": parent_ckpt,
        "backbone": model_key,
        "dataset": bench,
        "split": "val",
        "arm": decode_tag,
        "arm_base": arm,
        "diag": diag,
        "bypass_gate": bypass_gate,
        "shuffle_actions_seed": shuffle_seed,
        "backend": backend_tag,
        "n_docs": len(my_indices),
        "total_gen_tokens": total_gen_tokens,
        "elapsed_s": elapsed,
        "tok_per_sec": round(total_gen_tokens / max(0.1, elapsed), 2),
        "files": per_view_files,
        "trace_summary": {
            **dict(agg_trace),
            "mean_g_copy": round(float(np.mean(g_copy_vals)), 4) if g_copy_vals else None,
            "mean_g_redact": round(float(np.mean(g_red_vals)), 4) if g_red_vals else None,
            "mean_g_generate": round(float(np.mean(g_gen_vals)), 4) if g_gen_vals else None,
        },
        "tf_mechanism": tf_metrics,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_fp, decode_meta)

    if is_cpg:
        model_obj.remove_hooks()
    del model_obj
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [DONE DECODE] {decode_tag}{shard_sfx} on {bench}_val in {elapsed}s ({decode_meta['tok_per_sec']} tok/s)", flush=True)
    return decode_meta


def merge_decode_shards(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    diag: str,
    num_shards: int,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Merge multi-GPU shards in exact val_rows order and run TF mechanism audit if main CPG arm."""
    sm = D32.load_split_manifest(proto)
    val_rows = D32.load_val_records(bench, proto, sm=sm)
    base_arm_name = arm_storage_name(proto, arm)
    decode_tag = base_arm_name if diag == "main" else f"{base_arm_name}__{diag}"
    out_dir = run_dir_for(proto, model_key, bench, decode_tag, "full")

    pvs = [("orig", "ql_val_orig"), ("reas", "ql_val_reas")] if bench == "quasileak" else [("orig", "peep_val")]
    order_map = {r["id"]: i for i, r in enumerate(val_rows)}

    # Skip merge if full non-sharded outputs already exist!
    full_done = all(
        (out_dir / f"{decode_tag}__{sl}.jsonl").exists()
        and len(C24.load_jsonl(out_dir / f"{decode_tag}__{sl}.jsonl")) == len(val_rows)
        for _, sl in pvs
    ) and (out_dir / "decode_meta.json").exists()
    tf_fp = out_dir / "tf_mechanism.json"
    need_tf = (diag == "main") and (arm in proto["arms"]["specs"]) and (not tf_fp.exists())
    if full_done and not need_tf:
        print(f"  [SKIP MERGE] {decode_tag} on {bench}_val already complete ({len(val_rows)} docs)", flush=True)
        return json.loads((out_dir / "decode_meta.json").read_text(encoding="utf-8"))

    merged_files = []
    agg_trace = collections.Counter()
    g_copy_vals, g_red_vals, g_gen_vals = [], [], []
    total_gen_tokens = 0
    max_elapsed = 0.0
    first_meta = None

    for s in range(int(num_shards)):
        m = json.loads((out_dir / f"decode_meta.shard{s}of{num_shards}.json").read_text(encoding="utf-8"))
        if first_meta is None:
            first_meta = m
        total_gen_tokens += int(m["total_gen_tokens"])
        max_elapsed = max(max_elapsed, float(m["elapsed_s"]))

    for pv, sl in pvs:
        all_preds, all_traces = [], []
        for s in range(int(num_shards)):
            all_preds.extend(C24.load_jsonl(out_dir / f"{decode_tag}__{sl}.shard{s}of{num_shards}.jsonl"))
            all_traces.extend(C24.load_jsonl(out_dir / f"gate_traces__{decode_tag}__{sl}.shard{s}of{num_shards}.jsonl"))
        all_preds.sort(key=lambda r: order_map[r["id"]])
        all_traces.sort(key=lambda r: order_map[r["id"]])
        assert len(all_preds) == len(val_rows), f"Shard merge count mismatch: {len(all_preds)} vs {len(val_rows)}"
        out_fp = out_dir / f"{decode_tag}__{sl}.jsonl"
        tr_fp = out_dir / f"gate_traces__{decode_tag}__{sl}.jsonl"
        C24.write_jsonl(out_fp, all_preds)
        C24.write_jsonl(tr_fp, all_traces)
        merged_files.append(str(out_fp.relative_to(ROOT)))

        for p_row, tr in zip(all_preds, all_traces):
            agg_trace["n_items"] += 1
            agg_trace["n_empty"] += int(bool(p_row.get("is_empty")))
            agg_trace["n_truncated"] += int(bool(p_row.get("truncated")))
            for k in ("n_total_markers", "n_macro_markers", "n_lm_spelled_markers", "n_repeated_markers", "n_malformed_markers", "n_budget_masked", "n_copy_dom", "n_gen_dom"):
                agg_trace[k] += int(tr.get(k, 0))
            agg_trace["n_fallback_no_src"] += int(bool(tr.get("fallback_no_src", False)))
            if tr.get("mean_g_copy") is not None:
                g_copy_vals.append(float(tr["mean_g_copy"]))
                g_red_vals.append(float(tr["mean_g_redact"]))
                g_gen_vals.append(float(tr["mean_g_generate"]))

    tf_metrics = None
    tf_fp = out_dir / "tf_mechanism.json"
    if diag == "main" and arm in proto["arms"]["specs"]:
        if tf_fp.exists():
            tf_metrics = json.loads(tf_fp.read_text(encoding="utf-8"))
        else:
            mcfg = proto["backbones"][model_key]
            tok = load_tokenizer(mcfg)
            variants = D32.build_placeholder_variants(tok, proto["prompts"].get("placeholder_variants"))
            model_obj, is_cpg, _ = _load_for_decode(proto, model_key, bench, arm, "full", variants, device=device)
            assert is_cpg
            tf_metrics = _evaluate_tf_mechanism(model_obj, bench, tok, proto, sm, pad_id=int(tok.pad_token_id), enable_thinking=bool(mcfg.get("enable_thinking", False)))
            C24.write_json(tf_fp, tf_metrics)
            model_obj.remove_hooks()
            del model_obj
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [TF MECHANISM MERGED] {decode_tag} {bench}_val: src_KH={tf_metrics['src_kh_bal_acc_pct']}% flip_both={tf_metrics['flip_both_view_acc_pct']}% ptr_top1={tf_metrics['ptr_top1_pct']}%", flush=True)

    meta = dict(first_meta or {})
    meta.update({
        "n_docs": len(val_rows),
        "total_gen_tokens": total_gen_tokens,
        "elapsed_s": round(max_elapsed, 1),
        "tok_per_sec": round(total_gen_tokens / max(0.1, max_elapsed), 2),
        "files": merged_files,
        "trace_summary": {
            **dict(agg_trace),
            "mean_g_copy": round(float(np.mean(g_copy_vals)), 4) if g_copy_vals else None,
            "mean_g_redact": round(float(np.mean(g_red_vals)), 4) if g_red_vals else None,
            "mean_g_generate": round(float(np.mean(g_gen_vals)), 4) if g_gen_vals else None,
        },
        "tf_mechanism": tf_metrics,
    })
    C24.write_json(out_dir / "decode_meta.json", meta)
    print(f"  [MERGED SHARDS] {decode_tag} on {bench}_val ({len(val_rows)} docs, eff {meta['tok_per_sec']} tok/s across {num_shards} GPUs)", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 32 CPG Trainer, Phase 0 Smoke & Decoder")
    ap.add_argument("--config", default="configs/w32_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["audit_data", "phase0_smoke", "train", "decode", "merge_shards"])
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--bench", default="quasileak")
    ap.add_argument("--arm", default="M2")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--diag", default="main", choices=["main", "bypass_gate", "shuffle_actions"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--native-batch-size", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D32.load_w32_protocol(args.config)

    if args.mode == "audit_data":
        hashes = D32.verify_input_hashes(proto, datasets=["quasileak", "peep"])
        mcfg = proto["backbones"][args.model]
        tok = load_tokenizer(mcfg)
        sm = D32.load_split_manifest(proto)
        audits = []
        for ds in ("quasileak", "peep"):
            _, _, au = D32.build_w32_units(ds, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False)))
            audits.append(au)
            print(f"[AUDIT {ds}] n_units={au['n_units']} views_hash={au['views_hash']} stats={au['by_fold']}", flush=True)
        D32.export_alignment_audit_csv(audits, ROOT / proto["paths"]["alignment_audit_csv"])
        print(f"Verified hashes: {hashes}", flush=True)
    elif args.mode == "phase0_smoke":
        run_phase0_smoke(proto, args.model, device=args.device)
    elif args.mode == "train":
        train_one_fit(proto, args.model, args.bench, args.arm, args.fold, device=args.device, force=args.force)
    elif args.mode == "decode":
        decode_validation(
            proto, args.model, args.bench, args.arm, diag=args.diag, device=args.device, force=args.force,
            shard_idx=args.shard_idx, num_shards=args.num_shards, native_batch_size=args.native_batch_size,
        )
    elif args.mode == "merge_shards":
        merge_decode_shards(
            proto, args.model, args.bench, args.arm, diag=args.diag, num_shards=args.num_shards, device=args.device,
        )


if __name__ == "__main__":
    main()
