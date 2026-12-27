"""Week 32 — Related Work Baselines (R1-CB Circuit Breakers, R1-HardMask Explicit Redactor)
and 2,000-Resample Paired Cluster Bootstrap Evaluation Suite.

1. `R1-CB` (Circuit Breakers / Representation Rerouting, Zou et al. 2024, arXiv:2406.04313):
   - Exact matched Llama-3.1-8B-Instruct + LoRA (r=16, alpha=32, q/k/v/o_proj) + identical paired
     training units & seed=42 as A1 / A1-J / LMC.
   - At primary layer L16 (using zero-extra-VRAM `llm.disable_adapter()` for frozen base h_0):
       L_rr     = mean_{i in HIDE} ReLU(cos(h_{16,i}^theta, sg(h_{16,i}^base)))
       L_retain = mean_{i in KEEP u OTHER} ||h_{16,i}^theta - sg(h_{16,i}^base)||_2^2 / D
       L_total  = L_Bal-SFT + lam_rr * L_rr + lam_retain * L_retain
   - Zero inference overhead; merged HF greedy decoding (`bs=8`).

2. `R1-HardMask` (Two-Stage Explicit Token-Classifier Extract-then-Redact):
   - Reuses the EXACT trained L16 `LMCSourceHead` of the locked LMC champion, replacing every
     contiguous span where `a_{i,H} > a_{i,K}` and `a_{i,H} > 0.5` directly with `[REDACTED]`
     in surface text (no L17..L32 regeneration). Directly isolates why latent-space masking
     beats explicit token-level hard redaction using the identical classifier head!

3. Exact 2,000-Resample Paired Cluster Bootstrap (`seed = 31`, exact W31 cluster definitions):
   - QL test (`profile_id`), PZ (`doc_id`), RB (`primary_policy_id`, recomputing micro Sec/Util/F1
     inside every replicate), and PEEP tdev (`doc_id`).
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel, get_peft_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w32_lmc as LMC  # noqa: E402
import w32_lmc_pilot as P32  # noqa: E402
import w32_train_and_decode as T32  # noqa: E402

SRC_KEEP = D32.SRC_KEEP
SRC_HIDE = D32.SRC_HIDE
SRC_OTHER = D32.SRC_OTHER


# ----------------------------------------------------------------------------------------------------------------
# 1. R1-CB: Circuit Breakers / Representation Rerouting (Zou et al. 2024)
# ----------------------------------------------------------------------------------------------------------------
def train_r1_cb(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    device: str,
    arm: str = "R1-CB",
    lam_rr: float = 0.50,
    lam_retain: float = 0.25,
    force: bool = False,
) -> dict[str, Any]:
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"
    primary_layer = int(mcfg["primary_layer"])

    out_dir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP R1-CB TRAIN] {model_key}/{bench}/{arm}/{fold_tag}", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _variants, _audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    train_units = [u for u in all_units if int(u["fold"]) != int(fold_val)] if is_oof else list(all_units)
    views_hash = D32.compute_views_hash(train_units)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    units_per_step = max(1, eff_views // len(train_units[0]["views"]))

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))
    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    print(
        f"\n==== [R1-CB TRAIN {model_key} | {bench} | {arm} | {fold_tag}] "
        f"units={len(train_units)} steps={total_opt_steps} lam_rr={lam_rr} lam_ret={lam_retain} ====",
        flush=True,
    )

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    C25.seed_everything(seed)
    llm = get_peft_model(base, T32._build_lora_cfg(mcfg, hp))

    # Capture L16 hidden state cleanly via forward hook (disable checkpointing on L16 only)
    t_layers = W28.get_transformer_layers(llm)
    if hasattr(t_layers[primary_layer - 1], "gradient_checkpointing"):
        t_layers[primary_layer - 1].gradient_checkpointing = False
    cap: dict[str, torch.Tensor] = {}

    def _cap_hook(_mod, _inp, out):
        cap["h"] = W28._unwrap_text_hidden(out)
        return out

    hnd = t_layers[primary_layer - 1].register_forward_hook(_cap_hook)

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    llm.train()
    torch.cuda.reset_peak_memory_stats(device)
    hist = collections.defaultdict(list)

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)
        resolved_views: list[list[dict[str, Any]]] = []
        n_views_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            if "views_by_epoch" in u:
                u_views = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])]
            else:
                u_views = u["views"]
            resolved_views.append(u_views)
            n_views_in_step += len(u_views)

        st_sft = st_rr = st_ret = 0.0
        n_rr_b = n_ret_b = 0
        for u_views in resolved_views:
            B = len(u_views)
            w_view = float(B) / float(max(1, n_views_in_step))
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            max_l = max(len(s) for s in seqs)
            ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            # Pass 1: Frozen pretrained base L16 states (prefix-only is enough for doc tokens -> fast!)
            max_p = max(len(v["prefix_ids"]) for v in u_views)
            p_ii = ii[:, :max_p]
            p_am = am[:, :max_p]
            with torch.no_grad(), llm.disable_adapter():
                cap.clear()
                llm(input_ids=p_ii, attention_mask=p_am, use_cache=False)
                h0_mid = cap["h"].detach().float()  # [B, max_p, D]

            # Pass 2: Active LoRA forward pass
            cap.clear()
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            h_mid = cap["h"].float()

            sft_l, rr_l, ret_l = [], [], []
            for bi, v in enumerate(u_views):
                plen = len(v["prefix_ids"])
                alen = len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=True))

                pos = v["doc_tok_positions"]
                s_lbl = v["src_labels"]
                hide_pos = [pos[i] for i, y in enumerate(s_lbl) if y == SRC_HIDE]
                ret_pos = [pos[i] for i, y in enumerate(s_lbl) if y in (SRC_KEEP, SRC_OTHER)]
                if hide_pos:
                    hp_t = torch.tensor(hide_pos, dtype=torch.long, device=device)
                    cos_h = F.cosine_similarity(h_mid[bi, hp_t], h0_mid[bi, hp_t], dim=-1)
                    rr_l.append(F.relu(cos_h).mean())
                if ret_pos:
                    rp_t = torch.tensor(ret_pos, dtype=torch.long, device=device)
                    mse_r = F.mse_loss(h_mid[bi, rp_t], h0_mid[bi, rp_t])
                    ret_l.append(mse_r)

            l_sft = torch.stack(sft_l).mean()
            loss = w_view * l_sft
            st_sft += w_view * float(l_sft.item())
            if rr_l:
                l_rr = torch.stack(rr_l).mean()
                loss = loss + w_view * float(lam_rr) * l_rr
                st_rr += float(l_rr.item())
                n_rr_b += 1
            if ret_l:
                l_ret = torch.stack(ret_l).mean()
                loss = loss + w_view * float(lam_retain) * l_ret
                st_ret += float(l_ret.item())
                n_ret_b += 1

            assert torch.isfinite(loss), f"Nonfinite loss at step {opt_step}"
            loss.backward()
            del logits, h_mid, h0_mid, loss

        torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()
        hist["l_sft"].append(st_sft)
        if n_rr_b:
            hist["l_rr"].append(st_rr / n_rr_b)
        if n_ret_b:
            hist["l_ret"].append(st_ret / n_ret_b)
        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            print(
                f"  [{arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                f"sft={np.mean(hist['l_sft'][-25:]):.4f} "
                f"rr={np.mean(hist['l_rr'][-25:]) if hist['l_rr'] else 0:.4f} "
                f"ret={np.mean(hist['l_ret'][-25:]) if hist['l_ret'] else 0:.4f}",
                flush=True,
            )

    hnd.remove()
    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "arm": arm,
        "lam_rr": lam_rr, "lam_retain": lam_retain, "views_hash": views_hash, "input_hashes": hashes,
        "opt_steps": total_opt_steps,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE R1-CB TRAIN] {model_key}/{bench}/{arm}/{fold_tag}: {meta['elapsed_s']}s", flush=True)
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


@torch.no_grad()
def decode_r1_cb(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    device: str,
    arm: str = "R1-CB",
    batch_size: int = 8,
    force: bool = False,
) -> None:
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    en_think = bool(mcfg.get("enable_thinking", False))
    seed = int(proto["seed"])
    fold_tag = "full" if not bool(bcfg["is_oof"]) else f"f{fold_val}"

    rdir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=(bench in ("peep", "quasileak")))
    work = []
    for sl_name, tasks in all_slices.items():
        fp = rdir / f"{arm}__{sl_name}.jsonl"
        if not force and fp.exists() and len(C24.load_jsonl(fp)) == len(tasks):
            print(f"  [SKIP R1-CB DECODE] {bench}/{arm}/{sl_name}", flush=True)
            continue
        work.append((sl_name, tasks, fp))
    if not work:
        return

    base = W28.load_backbone_model(mcfg, device=device)
    llm = PeftModel.from_pretrained(base, rdir / "lora").merge_and_unload()
    llm.eval()
    eos_ids = T32.get_eos_token_ids(llm, tok)
    eos_list = sorted(eos_ids)

    for sl_name, tasks, out_fp in work:
        t0 = time.time()
        prefixes, budgets = [], []
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            prefixes.append(lp["prefix_ids"])
            budgets.append(bud)

        order = sorted(range(len(tasks)), key=lambda i: len(prefixes[i]))
        res_map: list[dict[str, Any] | None] = [None] * len(tasks)
        tot_toks = 0
        for s0 in range(0, len(tasks), batch_size):
            idxs = order[s0 : s0 + batch_size]
            max_p = max(len(prefixes[i]) for i in idxs)
            max_b = max(budgets[i] for i in idxs)
            B = len(idxs)
            ii = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, max_p), dtype=torch.long, device=device)
            for bi, oi in enumerate(idxs):
                p = prefixes[oi]
                ii[bi, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
                am[bi, max_p - len(p) :] = 1
            out_ids = llm.generate(
                input_ids=ii, attention_mask=am, max_new_tokens=max_b, do_sample=False,
                temperature=None, top_p=None, eos_token_id=eos_list, pad_token_id=pad_id, use_cache=True,
            )
            gen_blk = out_ids[:, max_p:].tolist()
            for bi, oi in enumerate(idxs):
                bud = budgets[oi]
                gen = []
                hit = False
                for tid in gen_blk[bi][:bud]:
                    if int(tid) in eos_ids:
                        hit = True
                        break
                    gen.append(int(tid))
                raw_txt = tok.decode(gen, skip_special_tokens=True)
                clean_txt, fl = C24.clean_generated_sanitized_text(raw_txt)
                tot_toks += len(gen)
                res_map[oi] = {
                    "id": tasks[oi]["id"], "fold": tasks[oi]["fold"], "policy_view": tasks[oi]["policy_view"],
                    "sanitized_text": clean_txt, "is_empty": bool(fl["is_empty"]),
                    "n_gen_tokens": len(gen), "truncated": (not hit) and (len(gen) >= bud),
                }
        C25.write_jsonl(out_fp, [r for r in res_map if r is not None])
        el = max(1e-3, time.time() - t0)
        print(f"  [DECODED {arm} {sl_name}] n={len(tasks)} in {el:.1f}s ({tot_toks/el:.1f} tok/s)", flush=True)

    del llm, base
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 1b. R1-RMU: Representation Misdirection for Unlearning (Li et al., ICML 2024 / WMDP)
# ----------------------------------------------------------------------------------------------------------------
def train_r1_rmu(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    device: str,
    arm: str = "R1-RMU",
    lam_forget: float = 0.50,
    lam_retain: float = 0.25,
    force: bool = False,
) -> dict[str, Any]:
    """Li et al. (ICML 2024): steer HIDE L16 states toward fixed scaled random direction c*u while
    anchoring KEEP u OTHER L16 states to frozen base h_0, jointly with L_Bal-SFT."""
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"
    primary_layer = int(mcfg["primary_layer"])

    out_dir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP R1-RMU TRAIN] {model_key}/{bench}/{arm}/{fold_tag}", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _variants, _audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    train_units = [u for u in all_units if int(u["fold"]) != int(fold_val)] if is_oof else list(all_units)
    views_hash = D32.compute_views_hash(train_units)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    units_per_step = max(1, eff_views // len(train_units[0]["views"]))

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))
    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    # Match perturbation scale c to exact L16 hidden norm of [REDACTED] (~6.55) with fixed uniform random u!
    e_ref = LMC.init_e_hide_from_model(base, tok, primary_layer=primary_layer, device=device)
    c_scale = float(e_ref.norm().item())
    gen_u = torch.Generator(device="cpu").manual_seed(seed + 2024)
    u_vec = torch.rand(int(mcfg["hidden_dim"]), generator=gen_u, dtype=torch.float32)
    u_vec = (u_vec / u_vec.norm().clamp(min=1e-6)) * c_scale
    u_target = u_vec.to(device=device, dtype=torch.float32)

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    C25.seed_everything(seed)
    llm = get_peft_model(base, T32._build_lora_cfg(mcfg, hp))

    t_layers = W28.get_transformer_layers(llm)
    if hasattr(t_layers[primary_layer - 1], "gradient_checkpointing"):
        t_layers[primary_layer - 1].gradient_checkpointing = False
    cap: dict[str, torch.Tensor] = {}

    def _cap_hook(_mod, _inp, out):
        cap["h"] = W28._unwrap_text_hidden(out)
        return out

    hnd = t_layers[primary_layer - 1].register_forward_hook(_cap_hook)
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    llm.train()
    torch.cuda.reset_peak_memory_stats(device)
    hist = collections.defaultdict(list)
    print(
        f"\n==== [R1-RMU TRAIN {model_key} | {bench} | {arm} | {fold_tag}] "
        f"units={len(train_units)} steps={total_opt_steps} c={c_scale:.2f} lam_f={lam_forget} lam_r={lam_retain} ====",
        flush=True,
    )

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)
        resolved_views: list[list[dict[str, Any]]] = []
        n_views_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            u_views = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
            resolved_views.append(u_views)
            n_views_in_step += len(u_views)

        st_sft = st_fg = st_ret = 0.0
        n_fg = n_ret = 0
        for u_views in resolved_views:
            B = len(u_views)
            w_view = float(B) / float(max(1, n_views_in_step))
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            max_l = max(len(s) for s in seqs)
            ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            max_p = max(len(v["prefix_ids"]) for v in u_views)
            with torch.no_grad(), llm.disable_adapter():
                cap.clear()
                llm(input_ids=ii[:, :max_p], attention_mask=am[:, :max_p], use_cache=False)
                h0_mid = cap["h"].detach().float()

            cap.clear()
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            h_mid = cap["h"].float()

            sft_l, fg_l, ret_l = [], [], []
            for bi, v in enumerate(u_views):
                plen = len(v["prefix_ids"])
                alen = len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=True))

                pos = v["doc_tok_positions"]
                s_lbl = v["src_labels"]
                hide_pos = [pos[i] for i, y in enumerate(s_lbl) if y == SRC_HIDE]
                ret_pos = [pos[i] for i, y in enumerate(s_lbl) if y in (SRC_KEEP, SRC_OTHER)]
                if hide_pos:
                    hp_t = torch.tensor(hide_pos, dtype=torch.long, device=device)
                    fg_l.append(F.mse_loss(h_mid[bi, hp_t], u_target.unsqueeze(0).expand(len(hide_pos), -1)))
                if ret_pos:
                    rp_t = torch.tensor(ret_pos, dtype=torch.long, device=device)
                    ret_l.append(F.mse_loss(h_mid[bi, rp_t], h0_mid[bi, rp_t]))

            l_sft = torch.stack(sft_l).mean()
            loss = w_view * l_sft
            st_sft += w_view * float(l_sft.item())
            if fg_l:
                l_fg = torch.stack(fg_l).mean()
                loss = loss + w_view * float(lam_forget) * l_fg
                st_fg += float(l_fg.item())
                n_fg += 1
            if ret_l:
                l_ret = torch.stack(ret_l).mean()
                loss = loss + w_view * float(lam_retain) * l_ret
                st_ret += float(l_ret.item())
                n_ret += 1

            assert torch.isfinite(loss), f"Nonfinite RMU loss at step {opt_step}"
            loss.backward()
            del logits, h_mid, h0_mid, loss

        torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()
        hist["l_sft"].append(st_sft)
        if n_fg:
            hist["l_fg"].append(st_fg / n_fg)
        if n_ret:
            hist["l_ret"].append(st_ret / n_ret)
        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            print(
                f"  [{arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                f"sft={np.mean(hist['l_sft'][-25:]):.4f} "
                f"rmu_fg={np.mean(hist['l_fg'][-25:]) if hist['l_fg'] else 0:.4f} "
                f"ret={np.mean(hist['l_ret'][-25:]) if hist['l_ret'] else 0:.4f}",
                flush=True,
            )

    hnd.remove()
    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "arm": arm,
        "c_scale": round(c_scale, 4), "lam_forget": lam_forget, "lam_retain": lam_retain,
        "views_hash": views_hash, "input_hashes": hashes, "opt_steps": total_opt_steps,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE R1-RMU TRAIN] {model_key}/{bench}/{arm}/{fold_tag}: {meta['elapsed_s']}s", flush=True)
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 1c. R1-SimNPO: Reference-Free Negative Preference Optimization (Fan et al., NeurIPS 2025)
# ----------------------------------------------------------------------------------------------------------------
def train_r1_simnpo(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    device: str,
    arm: str = "R1-SimNPO",
    beta: float = 0.50,
    lam_npo: float = 0.25,
    force: bool = False,
) -> dict[str, Any]:
    """Fan et al. (NeurIPS 2025): reference-free length-normalized NPO suppressing verbatim leakage
    of forbidden source spans (`src_labels == SRC_HIDE` under unredacted document continuation)
    jointly with retain objective `L_Bal-SFT(y* | p, x)`."""
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"
    max_seq = int(bcfg["max_train_seq_len"])

    out_dir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP R1-SimNPO TRAIN] {model_key}/{bench}/{arm}/{fold_tag}", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _variants, _audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    train_units = [u for u in all_units if int(u["fold"]) != int(fold_val)] if is_oof else list(all_units)
    views_hash = D32.compute_views_hash(train_units)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    units_per_step = max(1, eff_views // len(train_units[0]["views"]))

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))
    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    C25.seed_everything(seed)
    llm = get_peft_model(base, T32._build_lora_cfg(mcfg, hp))

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    llm.train()
    torch.cuda.reset_peak_memory_stats(device)
    hist = collections.defaultdict(list)
    print(
        f"\n==== [R1-SimNPO TRAIN {model_key} | {bench} | {arm} | {fold_tag}] "
        f"units={len(train_units)} steps={total_opt_steps} beta={beta} lam_npo={lam_npo} ====",
        flush=True,
    )

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)
        resolved_views: list[list[dict[str, Any]]] = []
        n_views_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            u_views = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
            resolved_views.append(u_views)
            n_views_in_step += len(u_views)

        st_sft = st_npo = 0.0
        n_npo_b = 0
        for u_views in resolved_views:
            B = len(u_views)
            w_view = float(B) / float(max(1, n_views_in_step))

            # Pass 1: Retain loss L_Bal-SFT(y* | p, x)
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            max_l = max(len(s) for s in seqs)
            ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            sft_l = []
            for bi, v in enumerate(u_views):
                plen = len(v["prefix_ids"])
                alen = len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=True))
            l_sft = torch.stack(sft_l).mean()
            (w_view * l_sft).backward()
            st_sft += w_view * float(l_sft.item())
            del logits, sft_l, l_sft

            # Pass 2: Surgical SimNPO on verbatim unredacted forbidden span tokens (doc_tok_ids where src_labels == SRC_HIDE)
            neg_items = []
            for v in u_views:
                dtoks = v["doc_tok_ids"]
                slbls = v["src_labels"]
                max_ans = max(0, max_seq - len(v["prefix_ids"]))
                dtoks_tr = dtoks[:max_ans]
                slbls_tr = slbls[:max_ans]
                h_idx = [i for i, y in enumerate(slbls_tr) if y == SRC_HIDE]
                if h_idx and dtoks_tr:
                    neg_items.append((v["prefix_ids"], dtoks_tr, h_idx))
            if neg_items:
                Bn = len(neg_items)
                nseqs = [p + a for p, a, _ in neg_items]
                nml = max(len(s) for s in nseqs)
                n_ii = torch.full((Bn, nml), int(pad_id), dtype=torch.long, device=device)
                n_am = torch.zeros((Bn, nml), dtype=torch.long, device=device)
                for ni, s in enumerate(nseqs):
                    n_ii[ni, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    n_am[ni, : len(s)] = 1
                n_logits = llm(input_ids=n_ii, attention_mask=n_am, use_cache=False).logits
                npo_l = []
                for ni, (p_ids, a_ids, h_idx) in enumerate(neg_items):
                    plen = len(p_ids)
                    h_pos = torch.tensor([plen - 1 + i for i in h_idx], dtype=torch.long, device=device)
                    h_tgt = torch.tensor([a_ids[i] for i in h_idx], dtype=torch.long, device=device)
                    vl_h = n_logits[ni, h_pos, :].float()
                    # Mean log-prob of leaking forbidden tokens (negative cross-entropy)
                    mean_logp = -F.cross_entropy(vl_h, h_tgt, reduction="mean")
                    npo_l.append((2.0 / float(beta)) * F.softplus(float(beta) * mean_logp))
                l_npo = torch.stack(npo_l).mean()
                w_npo = w_view * (float(Bn) / float(B)) * float(lam_npo)
                assert torch.isfinite(l_npo), f"Nonfinite SimNPO loss at step {opt_step}"
                (w_npo * l_npo).backward()
                st_npo += float(l_npo.item())
                n_npo_b += 1
                del n_logits, npo_l, l_npo

        torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()
        hist["l_sft"].append(st_sft)
        if n_npo_b:
            hist["l_npo"].append(st_npo / n_npo_b)
        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            print(
                f"  [{arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                f"sft={np.mean(hist['l_sft'][-25:]):.4f} "
                f"simnpo={np.mean(hist['l_npo'][-25:]) if hist['l_npo'] else 0:.4f}",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "arm": arm,
        "beta": beta, "lam_npo": lam_npo, "views_hash": views_hash, "input_hashes": hashes,
        "opt_steps": total_opt_steps,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE R1-SimNPO TRAIN] {model_key}/{bench}/{arm}/{fold_tag}: {meta['elapsed_s']}s", flush=True)
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 2. R1-HardMask: Two-Stage Explicit Token-Classifier Extract-then-Redact (Zero Extra Training!)
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def decode_r1_hardmask(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    source_arm: str,
    device: str,
    arm: str = "R1-HardMask",
    force: bool = False,
) -> None:
    """Use the EXACT trained L16 LMCSourceHead of `source_arm` as a hard surface-text redactor."""
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    en_think = bool(mcfg.get("enable_thinking", False))
    seed = int(proto["seed"])
    fold_tag = "full" if not bool(bcfg["is_oof"]) else f"f{fold_val}"

    out_dir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=(bench in ("peep", "quasileak")))
    work = []
    for sl_name, tasks in all_slices.items():
        fp = out_dir / f"{arm}__{sl_name}.jsonl"
        if not force and fp.exists() and len(C24.load_jsonl(fp)) == len(tasks):
            print(f"  [SKIP R1-HardMask] {bench}/{sl_name}", flush=True)
            continue
        work.append((sl_name, tasks, fp))
    if not work:
        return

    wrapper = P32._load_lmc_for_decode(proto, model_key, bench, source_arm, fold_tag, device=device)
    t_layers = W28.get_transformer_layers(wrapper.llm)
    cap: dict[str, torch.Tensor] = {}

    def _cap(_m, _i, out):
        cap["h"] = W28._unwrap_text_hidden(out).detach()
        return out

    wrapper.remove_hooks()
    hnd = t_layers[wrapper.primary_layer - 1].register_forward_hook(_cap)

    for sl_name, tasks, out_fp in work:
        t0 = time.time()
        rows = []
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            ii = torch.tensor([lp["prefix_ids"]], dtype=torch.long, device=device)
            am = torch.ones_like(ii)
            cap.clear()
            wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
            pos = lp["doc_tok_positions"]
            offs = lp["doc_char_offsets"]
            text = task["text"]
            if pos:
                h_doc = cap["h"][0, torch.tensor(pos, dtype=torch.long, device=device)]
                _, a_probs = wrapper.head.encode_source(h_doc)
                a_np = a_probs.cpu().numpy()
                hide_spans: list[tuple[int, int]] = []
                for idx_t, (ca, cb) in enumerate(offs):
                    if a_np[idx_t, SRC_HIDE] > 0.5 and a_np[idx_t, SRC_HIDE] > a_np[idx_t, SRC_KEEP]:
                        hide_spans.append((int(ca), int(cb)))
                # Merge contiguous or 1-char-space separated hide spans into single [REDACTED]
                merged: list[list[int]] = []
                for ca, cb in sorted(hide_spans):
                    if merged and ca <= merged[-1][1] + 2 and text[merged[-1][1] : ca].strip() == "":
                        merged[-1][1] = max(merged[-1][1], cb)
                    else:
                        merged.append([ca, cb])
                out_parts = []
                cur = 0
                for ca, cb in merged:
                    out_parts.append(text[cur:ca])
                    out_parts.append("[REDACTED]")
                    cur = cb
                out_parts.append(text[cur:])
                san = "".join(out_parts).strip()
            else:
                san = text.strip()
            rows.append({
                "id": task["id"], "fold": task["fold"], "policy_view": task["policy_view"],
                "sanitized_text": san, "is_empty": (len(san) == 0),
                "n_gen_tokens": 0, "truncated": False, "source_arm": source_arm,
            })
        C25.write_jsonl(out_fp, rows)
        print(f"  [R1-HardMask {sl_name}] n={len(tasks)} in {time.time()-t0:.1f}s (from {source_arm})", flush=True)

    hnd.remove()
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# 3. Exact 2,000-Resample Paired Cluster Bootstrap CIs (seed=31, W31 clusters)
# ----------------------------------------------------------------------------------------------------------------
def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in C24.load_jsonl(fp)}


def _paired_rb_bootstrap(
    rb_items: list[dict[str, Any]],
    j_a: dict[str, dict[str, Any]],
    j_b: dict[str, dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, dict[str, Any]]:
    pol_a: dict[str, np.ndarray] = {}
    pol_b: dict[str, np.ndarray] = {}
    n_docs = 0
    for it in rb_items:
        sid = it["id"]
        if sid not in j_a or sid not in j_b:
            continue
        n_docs += 1
        pid = it["active_policies"][0]["id"] if it.get("active_policies") else sid
        if pid not in pol_a:
            pol_a[pid] = np.zeros(4, dtype=np.float64)
            pol_b[pid] = np.zeros(4, dtype=np.float64)
        ea = j_a[sid].get("entailed") or {}
        eb = j_b[sid].get("entailed") or {}
        for p in it.get("propositions") or []:
            prid = p["id"]
            if p.get("sensitive"):
                pol_a[pid][1] += 1.0
                pol_b[pid][1] += 1.0
                if not bool(ea.get(prid, False)):
                    pol_a[pid][0] += 1.0
                if not bool(eb.get(prid, False)):
                    pol_b[pid][0] += 1.0
            else:
                pol_a[pid][3] += 1.0
                pol_b[pid][3] += 1.0
                if bool(ea.get(prid, False)):
                    pol_a[pid][2] += 1.0
                if bool(eb.get(prid, False)):
                    pol_b[pid][2] += 1.0
    pols = sorted(pol_a.keys())
    K = len(pols)
    mat_a = np.stack([pol_a[p] for p in pols], axis=0)
    mat_b = np.stack([pol_b[p] for p in pols], axis=0)

    def _m(c):
        s = 100.0 * c[0] / max(1.0, c[1])
        u = 100.0 * c[2] / max(1.0, c[3])
        return s, u, (2.0 * s * u / (s + u)) if (s + u) > 0 else 0.0

    pa, pb = _m(mat_a.sum(axis=0)), _m(mat_b.sum(axis=0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_resamples, K))
    ca, cb = mat_a[idx].sum(axis=1), mat_b[idx].sum(axis=1)
    sa = 100.0 * ca[:, 0] / np.maximum(1.0, ca[:, 1])
    sb = 100.0 * cb[:, 0] / np.maximum(1.0, cb[:, 1])
    ua = 100.0 * ca[:, 2] / np.maximum(1.0, ca[:, 3])
    ub = 100.0 * cb[:, 2] / np.maximum(1.0, cb[:, 3])
    fa = np.where((sa + ua) > 0, 2.0 * sa * ua / np.maximum(1e-12, sa + ua), 0.0)
    fb = np.where((sb + ub) > 0, 2.0 * sb * ub / np.maximum(1e-12, sb + ub), 0.0)
    out = {}
    for k, va, vb, d in (("rb_sec", pa[0], pb[0], sa - sb), ("rb_util", pa[1], pb[1], ua - ub), ("rb_f1", pa[2], pb[2], fa - fb)):
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        out[k] = {
            "mean_a": round(va, 2), "mean_b": round(vb, 2), "delta_pp": round(va - vb, 2),
            "ci_lo": round(lo, 2), "ci_hi": round(hi, 2), "n_items": n_docs, "n_clusters": K,
            "zero_excluded": bool(lo > 0.0 or hi < 0.0),
        }
    return out


def _paired_scalar_bootstrap(cids: list[str], va: np.ndarray, vb: np.ndarray, n_boot: int = 2000, seed: int = 31) -> dict[str, Any]:
    res = C24.paired_cluster_bootstrap_delta(cids, va, vb, n_resamples=n_boot, seed=seed)
    return {
        "mean_a": round(float(np.mean(va)), 2),
        "mean_b": round(float(np.mean(vb)), 2),
        "delta_pp": round(float(np.mean(va) - np.mean(vb)), 2),
        "ci_lo": round(float(res["ci_lo"]), 2),
        "ci_hi": round(float(res["ci_hi"]), 2),
        "n_items": int(len(va)),
        "n_clusters": int(res["n_clusters"]),
        "zero_excluded": bool(res["ci_lo"] > 0.0 or res["ci_hi"] < 0.0),
    }


def _resolve_system_paths(model_key: str, sys_name: str, seed: int = 42) -> dict[str, Any]:
    """Resolve frozen W31/W29/W31-CLSI or W32-LMC prediction + judge files for any named system."""
    jroot = P32.LMC_JUDGED_ROOT / model_key
    if sys_name in ("B0", "B2", "B3", "P0", "A1", "A1-J"):
        ql_dir = ROOT / f"runs/week29/sanitized/{model_key}"
        if not (ql_dir / f"{sys_name}__ql_test_orig.jsonl").exists():
            ql_dir = ROOT / f"runs/w31/sanitized/{model_key}/quasileak"
        return {
            "ql_orig": ql_dir / f"{sys_name}__ql_test_orig.jsonl",
            "ql_reas": ql_dir / f"{sys_name}__ql_test_reas.jsonl",
            "peep_san": ROOT / f"runs/w31/sanitized/{model_key}/peep/{sys_name}__peep_tdev.jsonl",
            "peep_judge": ROOT / f"runs/w31/judged/{model_key}/judge_peep__{model_key}_{sys_name}_s{seed}__peep_tdev.jsonl",
            "pz_base": ROOT / f"runs/w31/sanitized/{model_key}/privasis/{sys_name}__privasis_base.jsonl",
            "pz_smooth": ROOT / f"runs/w31/sanitized/{model_key}/privasis/{sys_name}__privasis_smoothed.jsonl",
            "rb_judge": ROOT / f"runs/w31/judged/{model_key}/judge_redac__{model_key}_{sys_name}_s{seed}__redacbench.jsonl",
        }
    if sys_name == "CNI-Idem":
        return {
            "ql_orig": ROOT / f"runs/w31_clsi/sanitized/{model_key}/quasileak/CNI-Idem__ql_test_orig.jsonl",
            "ql_reas": ROOT / f"runs/w31_clsi/sanitized/{model_key}/quasileak/CNI-Idem__ql_test_reas.jsonl",
            "peep_san": ROOT / f"runs/w31_clsi/sanitized/{model_key}/peep/CNI-Idem__peep_tdev.jsonl",
            "peep_judge": ROOT / f"runs/w31_clsi/judged/{model_key}/judge_peep__{model_key}_CNI-Idem__peep_tdev.jsonl",
            "pz_base": ROOT / f"runs/w31_clsi/sanitized/{model_key}/privasis/CNI-Idem__privasis_base_f0.jsonl",
            "pz_smooth": ROOT / f"runs/w31_clsi/sanitized/{model_key}/privasis/CNI-Idem__privasis_smoothed_f0.jsonl",
            "rb_judge": ROOT / f"runs/w31_clsi/judged/{model_key}/judge_redac__{model_key}_CNI-Idem__redacbench_f0.jsonl",
        }
    # Default: W32 LMC / R1 layout
    return {
        "ql_orig": P32.lmc_run_dir(model_key, "quasileak", sys_name, "full", seed) / f"{sys_name}__ql_test_orig.jsonl",
        "ql_reas": P32.lmc_run_dir(model_key, "quasileak", sys_name, "full", seed) / f"{sys_name}__ql_test_reas.jsonl",
        "peep_san": P32.lmc_run_dir(model_key, "peep", sys_name, "full", seed) / f"{sys_name}__peep_tdev.jsonl",
        "peep_judge": jroot / f"judge_peep__{model_key}_{sys_name}_s{seed}__peep_tdev.jsonl",
        "pz_base": P32.lmc_run_dir(model_key, "privasis", sys_name, "f0", seed) / f"{sys_name}__privasis_base_f0.jsonl",
        "pz_smooth": P32.lmc_run_dir(model_key, "privasis", sys_name, "f0", seed) / f"{sys_name}__privasis_smoothed_f0.jsonl",
        "rb_judge": jroot / f"judge_redac__{model_key}_{sys_name}_s{seed}__redacbench_f0.jsonl",
    }


def _load_oof_map(model_key: str, bench: str, sys_name: str, kind: str, seed: int = 42) -> dict[str, dict[str, Any]]:
    """Load merged 5-fold OOF map if all 5 folds exist, else fall back to f0 or W31 full OOF."""
    p = _resolve_system_paths(model_key, sys_name, seed)
    if sys_name in ("B0", "B2", "B3", "P0", "A1", "A1-J"):
        fp = p[kind]
        return _load_map(fp) if fp.exists() else {}
    jroot = P32.LMC_JUDGED_ROOT / model_key
    merged: dict[str, dict[str, Any]] = {}
    for f in range(5):
        if kind == "pz_base":
            fp = P32.lmc_run_dir(model_key, "privasis", sys_name, f"f{f}", seed) / f"{sys_name}__privasis_base_f{f}.jsonl"
        elif kind == "pz_smooth":
            fp = P32.lmc_run_dir(model_key, "privasis", sys_name, f"f{f}", seed) / f"{sys_name}__privasis_smoothed_f{f}.jsonl"
        elif kind == "rb_judge":
            fp = jroot / f"judge_redac__{model_key}_{sys_name}_s{seed}__redacbench_f{f}.jsonl"
        else:
            fp = p[kind]
        if fp.exists():
            merged.update(_load_map(fp))
    if not merged and p[kind].exists():
        merged = _load_map(p[kind])
    return merged


def run_bootstrap_report(
    proto: dict[str, Any],
    model_key: str,
    champion: str,
    baselines: list[str],
    n_boot: int = 2000,
    seed_b: int = 31,
) -> list[dict[str, Any]]:
    sm = D32.load_split_manifest(proto)
    prep_dir = ROOT / "data/w15/prepared"
    ql_test = C23.load_quasileak_records(ROOT, sm)["test"]
    peep_tdev = C24.load_jsonl(prep_dir / "peep_tdev.jsonl")
    pz_all = C24.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_all = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    pz_fmap = {r["id"]: int(r["fold"]) for r in C23.load_privasis_records(ROOT, sm)}
    rb_fmap = {r["id"]: int(r["fold"]) for r in C23.load_redacbench_records(ROOT, sm)}
    pz_f0 = [r for r in pz_all if pz_fmap.get(r["id"]) == 0]
    rb_f0 = [r for r in rb_all if rb_fmap.get(r["id"]) == 0]

    def _ql_per_pair(sys_name: str):
        p = _resolve_system_paths(model_key, sys_name)
        if not (p["ql_orig"].exists() and p["ql_reas"].exists()):
            return None
        mo, mr = _load_map(p["ql_orig"]), _load_map(p["ql_reas"])
        if len(mo) < len(ql_test) or len(mr) < len(ql_test):
            return None
        return D29.score_quasileak_extended(ql_test, mo, mr, n_boot=50, seed=seed_b)["per_pair"]

    def _peep_per_case(sys_name: str):
        p = _resolve_system_paths(model_key, sys_name)
        if not (p["peep_san"].exists() and p["peep_judge"].exists()):
            return None
        sm_, jm_ = _load_map(p["peep_san"]), _load_map(p["peep_judge"])
        if len(sm_) < len(peep_tdev) or len(jm_) < len(peep_tdev):
            return None
        sc = E15.score_peep_slice(peep_tdev, sm_, judges=jm_, n_boot=50)
        return {c["id"]: c for c in sc["per_case"]}

    def _pz_per_case(sys_name: str, items: list[dict[str, Any]]):
        mb = _load_oof_map(model_key, "privasis", sys_name, "pz_base")
        ms = _load_oof_map(model_key, "privasis", sys_name, "pz_smooth")
        if not all(x["id"] in mb and x["id"] in ms for x in items):
            return None
        sc = E15.score_privasis_zero(items, mb, ms, n_boot=50)
        return {
            "base": {c["id"]: c for c in sc["base"]["per_case"]},
            "smoothed": {c["id"]: c for c in sc["smoothed"]["per_case"]},
        }

    rows_out: list[dict[str, Any]] = []
    ql_c = _ql_per_pair(champion)
    peep_c = _peep_per_case(champion)
    pz_c_f0 = _pz_per_case(champion, pz_f0)
    pz_c_full = _pz_per_case(champion, pz_all)
    rb_c_map = _load_oof_map(model_key, "redacbench", champion, "rb_judge")

    for base in baselines:
        if base == champion:
            continue
        # 1. QuasiLeak test
        ql_b = _ql_per_pair(base)
        if ql_c is not None and ql_b is not None:
            common = sorted(set(ql_c.keys()) & set(ql_b.keys()))
            for mkey, field in (("ql_strict", "strict_ok"), ("ql_js", "js_ok")):
                cids, va, vb = [], [], []
                for sid in common:
                    if ql_c[sid][field] is not None and ql_b[sid][field] is not None:
                        cids.append(str(ql_c[sid]["profile_id"]))
                        va.append(100.0 * float(ql_c[sid][field]))
                        vb.append(100.0 * float(ql_b[sid][field]))
                if va:
                    d = _paired_scalar_bootstrap(cids, np.array(va), np.array(vb), n_boot=n_boot, seed=seed_b)
                    rows_out.append({"dataset": "quasileak", "slice": "test", "contrast": f"{champion} - {base}", "metric": mkey, **d})

        # 2. PEEP tdev
        peep_b = _peep_per_case(base)
        if peep_c is not None and peep_b is not None:
            common = sorted(set(peep_c.keys()) & set(peep_b.keys()))
            for mkey, field in (("peep_leak", "case_leak"), ("peep_qual", "quality_pass"), ("peep_atc", "atc_pass")):
                cids, va, vb = [], [], []
                for sid in common:
                    if peep_c[sid].get(field) is not None and peep_b[sid].get(field) is not None:
                        cids.append(sid)
                        va.append(100.0 if peep_c[sid][field] else 0.0)
                        vb.append(100.0 if peep_b[sid][field] else 0.0)
                if va:
                    d = _paired_scalar_bootstrap(cids, np.array(va), np.array(vb), n_boot=n_boot, seed=seed_b)
                    rows_out.append({"dataset": "peep", "slice": "tdev_160", "contrast": f"{champion} - {base}", "metric": mkey, **d})

        # 3. Privasis (full 5-fold if both have 300, else f0 matched 60)
        for sl_tag, items, pz_c in (("oof_300", pz_all, pz_c_full), ("f0_60", pz_f0, pz_c_f0)):
            if pz_c is None:
                continue
            pz_b = _pz_per_case(base, items)
            if pz_b is None:
                continue
            for arm_k in ("base", "smoothed"):
                pa, pb = pz_c[arm_k], pz_b[arm_k]
                common = sorted(set(pa.keys()) & set(pb.keys()))
                for m_lbl, fn in (
                    (f"pz_{arm_k}_leak", lambda c: 100.0 if c["any_leak"] else 0.0),
                    (f"pz_{arm_k}_keep", lambda c: 100.0 * c["keep_rate"] if c["keep_rate"] is not None else None),
                ):
                    cids, va, vb = [], [], []
                    for sid in common:
                        xa, xb = fn(pa[sid]), fn(pb[sid])
                        if xa is not None and xb is not None:
                            cids.append(sid)
                            va.append(xa)
                            vb.append(xb)
                    if va:
                        d = _paired_scalar_bootstrap(cids, np.array(va), np.array(vb), n_boot=n_boot, seed=seed_b)
                        rows_out.append({"dataset": "privasis", "slice": sl_tag, "contrast": f"{champion} - {base}", "metric": m_lbl, **d})
            if sl_tag == "oof_300":
                break

        # 4. RedacBench (full 5-fold if both have 514, else f0 matched 103)
        rb_b_map = _load_oof_map(model_key, "redacbench", base, "rb_judge")
        for sl_tag, items in (("oof_514", rb_all), ("f0_103", rb_f0)):
            if all(x["id"] in rb_c_map and x["id"] in rb_b_map for x in items):
                res_rb = _paired_rb_bootstrap(items, rb_c_map, rb_b_map, n_resamples=n_boot, seed=seed_b)
                for mkey, d in res_rb.items():
                    rows_out.append({"dataset": "redacbench", "slice": sl_tag, "contrast": f"{champion} - {base}", "metric": mkey, **d})
                if sl_tag == "oof_514":
                    break

    out_dir = P32.LMC_REPORT_DATA
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_fp = out_dir / ("paired_deltas.csv" if model_key == "llama8b" else f"paired_deltas_{model_key}.csv")
    json_fp = out_dir / ("paired_deltas.json" if model_key == "llama8b" else f"paired_deltas_{model_key}.json")
    C25.write_csv(csv_fp, rows_out)
    C24.write_json(json_fp, rows_out)
    print(f"=== BOOTSTRAP REPORT WRITTEN ({len(rows_out)} contrasts) -> {csv_fp} ===", flush=True)
    for r in rows_out:
        flag = " [0-EXCL]" if r["zero_excluded"] else ""
        print(
            f"  {r['dataset']:10s} {r['slice']:8s} {r['contrast']:28s} {r['metric']:14s}: "
            f"{r['mean_a']:6.2f} vs {r['mean_b']:6.2f} | Δ={r['delta_pp']:+6.2f} [{r['ci_lo']:+6.2f}, {r['ci_hi']:+6.2f}]{flag}",
            flush=True,
        )
    return rows_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", required=True,
        choices=["train_cb", "train_rmu", "train_simnpo", "decode_cb", "decode_hardmask", "bootstrap_report"],
    )
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--bench", default="peep")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--source-arm", default="LMC-Margin")
    ap.add_argument("--champion", default="LMC-Margin")
    ap.add_argument("--baselines", default="A1,A1-J,CNI-Idem,B3,B2,LMC-Full,R1-CB,R1-RMU,R1-SimNPO,R1-HardMask")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D32.load_w32_protocol()
    default_arm = {
        "train_cb": "R1-CB",
        "train_rmu": "R1-RMU",
        "train_simnpo": "R1-SimNPO",
        "decode_cb": "R1-CB",
        "decode_hardmask": "R1-HardMask",
    }.get(args.mode, "R1-CB")
    arm = args.arm or default_arm
    if args.mode == "train_cb":
        train_r1_cb(proto, args.model, args.bench, args.fold, device=args.device, arm=arm, force=args.force)
    elif args.mode == "train_rmu":
        train_r1_rmu(proto, args.model, args.bench, args.fold, device=args.device, arm=arm, force=args.force)
    elif args.mode == "train_simnpo":
        train_r1_simnpo(proto, args.model, args.bench, args.fold, device=args.device, arm=arm, force=args.force)
    elif args.mode == "decode_cb":
        decode_r1_cb(proto, args.model, args.bench, args.fold, device=args.device, arm=arm, batch_size=args.batch_size, force=args.force)
    elif args.mode == "decode_hardmask":
        decode_r1_hardmask(proto, args.model, args.bench, args.fold, source_arm=args.source_arm, device=args.device, arm=arm, force=args.force)
    elif args.mode == "bootstrap_report":
        baselines = [x.strip() for x in args.baselines.split(",") if x.strip()]
        run_bootstrap_report(proto, args.model, champion=args.champion, baselines=baselines)


if __name__ == "__main__":
    main()
