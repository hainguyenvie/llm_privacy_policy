"""Week 31 — Causal Latent Sanitization Invariance (`CLSI`) Pilot on Llama-3.1-8B.

Implements multi-layer in-stream balanced token-level Causal Latent Sanitization Invariance
(grounded in our P1/P2 mechanistic probe where `M6_AllSent` achieved 100% positive gradient cosine
alignment with Balanced SFT across all 4 benchmarks and all 5 layers: +0.08 to +0.28):

    L_CLSI(x, p) = mean_{L in {12, 16, 20, 24}} [
        mean_{t in F(x,p)} (1 - cos(h_L^theta(x, p)_t, sg(h_L^ref(x_sent(x, p), p)_t)))
      + mean_{t in U(x,p)} (1 - cos(h_L^theta(x, p)_t, sg(h_L^ref(x_sent(x, p), p)_t)))
    ]

Combined with:
  - Balanced SFT (`A1` exact view stream, optimizer, LR, warmup, cosine schedule, seed=42)
  - Asymmetric SFT-Protected Gradient Projection (one-sided PCGrad on LoRA L0..L_max-1):
        g_rep <- g_rep - (min(0, <g_rep, g_sft>) / (||g_sft||^2 + eps)) * g_sft
    mathematically guaranteeing <g_total, g_sft> >= ||g_sft||^2 > 0!
  - Trust-region gradient cap: scale = min(lam, max_ratio * ||g_sft|| / (||g_rep|| + eps))
  - Two variants compared head-to-head:
      * `self`   : online stop-grad self-target sg(h_L^theta(x_sent, p)) [True Causal Non-Interference Axiom]
      * `frozen` : frozen pretrained base target sg(h_L^base(x_sent, p)) [Pretrained Latent Pre-Redaction Anchor]
  - Zero synthetic-flip JEPA difference loss, zero external predictor MLP, zero inference overhead!

All outputs strictly isolated under `runs/w31_clsi/` and `reports/week31_data/clsi_pilot_summary.{json,md}`.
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
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402
import w31_judge_and_score as J31  # noqa: E402
import w31_rep_probe as RP  # noqa: E402
import w31_train_and_decode as T31  # noqa: E402

CLSI_ROOT = ROOT / "runs/w31_clsi"
CKPT_ROOT = CLSI_ROOT / "checkpoints/llama8b"
SAN_ROOT = CLSI_ROOT / "sanitized/llama8b"
JUDGE_ROOT = CLSI_ROOT / "judged/llama8b"


def _get_backbone_body(llm):
    """Return the inner LlamaModel (skipping lm_head) for fast prefix-only hidden-state forwards."""
    return llm.base_model.model.model


def _build_tri_prefix_masks(
    tok,
    system_prompt: str,
    user_template: str,
    view: dict[str, Any],
    sent_id: int,
) -> dict[str, Any] | None:
    """Exact 3-group prefix token partition (F = forbidden, K = explicit permitted entities, B = background prose).
    Unlike Pilot #1, NEVER drops views with |F|==0 (all-permitted views actively anchor K & B unmasked!)."""
    policy = view["policy"]
    document = view["text"]
    user_prefix = user_template.format(policy=policy, document="")
    user_content = user_template.format(policy=policy, document=document)
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    u_pos = s.rfind(user_content)
    if u_pos >= 0:
        doc_c0 = u_pos + len(user_prefix)
        doc_c1 = doc_c0 + len(document)
    else:
        uc_strip = user_content.strip()
        u_pos = s.rfind(uc_strip)
        if u_pos < 0:
            return None
        lead_ws = len(user_content) - len(user_content.lstrip())
        doc_c1 = u_pos + len(uc_strip)
        doc_c0 = min(doc_c1, u_pos + max(0, len(user_prefix) - lead_ws))

    enc = tok(s, return_offsets_mapping=True, add_special_tokens=False)
    ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]
    p_ref = view["prefix_ids"]
    if len(ids) > len(p_ref):
        ids = ids[: len(p_ref)]
        offs = offs[: len(p_ref)]
    elif len(ids) < len(p_ref):
        return None

    doc_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > doc_c0 and a < doc_c1]
    if len(doc_idx) < 4:
        return None
    doc_offsets = [(max(0, int(offs[i][0]) - doc_c0), min(len(document), int(offs[i][1]) - doc_c0)) for i in doc_idx]
    al = C24.align_spans_to_doc_tokens(
        doc_offsets, view["protected_spans"], view["permitted_spans"], view["unknown_spans"], cue_groups=None
    )
    tok_label = al["tok_label"]
    tok_known = al["tok_known"]

    perm_sp = view.get("permitted_spans") or []
    f_pos, k_pos, b_pos = [], [], []
    for k_i, (a, b) in enumerate(doc_offsets):
        pos = doc_idx[k_i]
        if not bool(tok_known[k_i]):
            continue
        if int(tok_label[k_i]) == 1:
            f_pos.append(pos)
        else:
            is_k = any(min(b, pb) > max(a, pa) for pa, pb in perm_sp)
            if is_k:
                k_pos.append(pos)
            else:
                b_pos.append(pos)

    if len(f_pos) == 0 and len(k_pos) == 0 and len(b_pos) < 2:
        return None

    sent_ids = list(ids)
    for pos in f_pos:
        sent_ids[pos] = int(sent_id)

    return {
        "prefix_ids": ids,
        "prefix_ids_sent": sent_ids,
        "doc_start": int(doc_idx[0]),
        "f_pos": f_pos,
        "k_pos": k_pos,
        "b_pos": b_pos,
        "u_all_pos": k_pos + b_pos,
    }


def _precompute_unit_masks(units: list[dict[str, Any]], tok, pr: dict[str, Any], sent_id: int, use_tri: bool = False) -> dict[str, dict[str, Any]]:
    """Precompute exact 1-to-1 prefix token masks for every view."""
    masks: dict[str, dict[str, Any]] = {}
    n_ok = n_miss = n_zero_f = n_has_k = 0
    for u in units:
        vlists = u["views_by_epoch"] if "views_by_epoch" in u else [u["views"]]
        for vl in vlists:
            for v in vl:
                cid = v["case_id"]
                if cid in masks:
                    continue
                if use_tri:
                    mk = _build_tri_prefix_masks(tok, pr["internal_system_prompt"], pr["internal_user_template"], v, sent_id)
                else:
                    mk = RP.build_exact_prefix_token_masks(tok, pr["internal_system_prompt"], pr["internal_user_template"], v, sent_id)
                if mk is not None:
                    masks[cid] = mk
                    n_ok += 1
                    if len(mk["f_pos"]) == 0:
                        n_zero_f += 1
                    if len(mk.get("k_pos") or []) > 0:
                        n_has_k += 1
                else:
                    n_miss += 1
    print(f"  [PREFIX MASKS tri={use_tri}] aligned={n_ok} zero_F_kept={n_zero_f} has_K={n_has_k} skipped={n_miss}", flush=True)
    return masks


def train_clsi(
    proto: dict[str, Any],
    bench: str,
    fold_tag: str,
    variant: str,
    tag_name: str,
    layers: list[int],
    lam: float = 2.0,
    max_grad_ratio: float = 0.60,
    use_pcgrad: bool = True,
    u_weight: float = 1.0,
    w_f: float = 1.0,
    w_k: float = 1.5,
    w_b: float = 0.5,
    margin_k: float = 0.0,
    w_margin: float = 0.5,
    anneal_start: float = 1.0,
    lam_cs: float = 0.0,
    tau_f: float = 0.52,
    device: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    use_tri = variant in ("tri_frozen", "tri_cf", "iso", "iso_cf", "cka_cf")
    use_iso = variant in ("iso", "iso_cf", "cka_cf")
    mcfg = proto["backbones"]["llama8b"]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    pr = proto["prompts"]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])

    out_dir = CKPT_ROOT / bench / f"{tag_name}_s{seed}_{fold_tag}"
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"[SKIP CLSI TRAIN] {bench}/{fold_tag}/{tag_name} already exists", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    tok = D31.load_backbone_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    sent_id, _ = C24.resolve_sentinel_token_id(tok, hp["sentinel_text"])
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)

    if is_oof:
        f_int = int(fold_tag.lstrip("f"))
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage!"
    else:
        train_units = list(all_units)

    mask_map = _precompute_unit_masks(train_units, tok, pr, sent_id, use_tri=use_tri)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)
    total_opt_steps = max(1, (len(train_units) * epochs + units_per_step - 1) // units_per_step)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    print(
        f"\n==== [CLSI TRAIN {tag_name} ({variant}) | {bench}/{fold_tag}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} layers={layers} lam={lam} ratio={max_grad_ratio} "
        f"pcgrad={use_pcgrad} anneal={anneal_start} lam_cs={lam_cs} ====",
        flush=True,
    )
    t0 = time.time()
    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, T31._build_lora_cfg(mcfg, hp))
    llm.train()

    lora_params = [(n, p) for n, p in llm.named_parameters() if p.requires_grad]
    max_L = max(layers)
    early_mask = []
    for n, _ in lora_params:
        parts = n.split(".")
        lidx = next((int(parts[i + 1]) for i, s in enumerate(parts) if s == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit()), None)
        early_mask.append(lidx is not None and lidx < max_L)

    opt = torch.optim.AdamW(
        [{"params": [p for _, p in lora_params], "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])}]
    )

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)

    # Gradient accumulators (exact full-batch SFT vs CLSI gradient for clean PCGrad!)
    g_sft_buf = [torch.zeros_like(p, dtype=torch.float32) for _, p in lora_params]
    g_rep_buf = [torch.zeros_like(p, dtype=torch.float32) for _, p in lora_params]

    t_layers = W28.get_transformer_layers(llm)
    body = _get_backbone_body(llm)

    def _forward_prefix_layers(input_ids: torch.Tensor, attn_mask: torch.Tensor) -> dict[int, torch.Tensor]:
        caps: dict[int, torch.Tensor] = {}
        handles = []
        for L in layers:
            def _make_hk(layer_id: int):
                def _hk(_m, _inp, out):
                    caps[layer_id] = out[0] if isinstance(out, tuple) else out
                return _hk
            handles.append(t_layers[L - 1].register_forward_hook(_make_hk(L)))
        try:
            _ = body(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()
        return caps

    opt_step = 0
    accum_units = 0
    sft_h, cs_h, cf_h, ck_h, cu_h, cmk_h, cos_h, rat_h, scale_h, pcg_h = [], [], [], [], [], [], [], [], [], []
    step_logs: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for idx_i, ui in enumerate(order):
            u = train_units[ui]
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                u_views = u["views_by_epoch"][ep_idx]
            else:
                u_views = u["views"]

            B = len(u_views)
            is_last_in_ep = (idx_i == len(order) - 1)
            denom_units = units_per_step  # normalized cleanly at step flush below

            # --- 1) Exact Balanced SFT forward + backward ---
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            ml = max(len(s) for s in seqs)
            ii = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            llm.zero_grad(set_to_none=True)
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            sft_losses = []
            cs_losses = []
            for bi, v in enumerate(u_views):
                plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                sft_losses.append(W29.compute_sft_view_loss(ce, v, use_bal=True))
                if lam_cs > 0.0:
                    mk_v = mask_map.get(v["case_id"])
                    if mk_v is not None and mk_v["f_pos"]:
                        ans_set = set(v["answer_ids"])
                        f_excl = sorted({mk_v["prefix_ids"][p] for p in mk_v["f_pos"]} - ans_set)
                        if f_excl:
                            vf_idx = torch.tensor(f_excl, dtype=torch.long, device=device)
                            probs = F.softmax(vl, dim=-1)
                            p_forb = probs[:, vf_idx].sum(dim=-1).clamp(max=0.999)
                            ul = -torch.log1p(-p_forb)
                            ew_raw = v.get("edit_w")
                            if ew_raw is not None and len(ew_raw) == alen and any(x > 0.0 for x in ew_raw):
                                em_t = torch.tensor([x > 0.0 for x in ew_raw], dtype=torch.bool, device=device)
                                l_edit = ul[em_t].mean()
                                l_rest = ul[~em_t].mean() if bool((~em_t).any().item()) else (l_edit * 0.0)
                                cs_losses.append(l_edit + 0.25 * l_rest)
                            else:
                                cs_losses.append(0.25 * ul.mean())
            loss_sft = torch.stack(sft_losses).mean()
            loss_total_sft = loss_sft
            if cs_losses:
                loss_cs = torch.stack(cs_losses).mean()
                loss_total_sft = loss_sft + float(lam_cs) * loss_cs
                cs_h.append(float(loss_cs.item()))
            loss_total_sft.backward()
            sft_h.append(float(loss_sft.item()))
            for gi, (_, p) in enumerate(lora_params):
                if p.grad is not None:
                    g_sft_buf[gi].add_(p.grad.detach().float())
            del logits, sft_losses, cs_losses, loss_sft, loss_total_sft, ii, am

            # --- 2) Causal Latent Sanitization Invariance (CLSI) on prefix ONLY ---
            valid_mks = [mask_map.get(v["case_id"]) for v in u_views]
            valid_mks = [m for m in valid_mks if m is not None]
            if valid_mks:
                Bv = len(valid_mks)
                pml = max(len(m["prefix_ids"]) for m in valid_mks)
                p_ii = torch.full((Bv, pml), pad_id, dtype=torch.long, device=device)
                s_ii = torch.full((Bv, pml), pad_id, dtype=torch.long, device=device)
                p_am = torch.zeros((Bv, pml), dtype=torch.long, device=device)
                for bi, m in enumerate(valid_mks):
                    L_p = len(m["prefix_ids"])
                    p_ii[bi, :L_p] = torch.tensor(m["prefix_ids"], dtype=torch.long, device=device)
                    s_ii[bi, :L_p] = torch.tensor(m["prefix_ids_sent"], dtype=torch.long, device=device)
                    p_am[bi, :L_p] = 1

                # Target representations on 1-to-1 sentinel-masked prompt (stop-grad!)
                with torch.no_grad():
                    if variant in ("frozen", "tri_frozen", "tri_cf", "iso", "iso_cf", "cka_cf"):
                        with llm.disable_adapter():
                            ref_caps = _forward_prefix_layers(s_ii, p_am)
                    else:  # "self": online stop-grad self-distillation!
                        ref_caps = _forward_prefix_layers(s_ii, p_am)
                    ref_caps = {L: t.detach() for L, t in ref_caps.items()}

                # Live prefix representations
                llm.zero_grad(set_to_none=True)
                live_caps = _forward_prefix_layers(p_ii, p_am)

                if use_iso:
                    # Rotation-Invariant Isometric Gram (`iso`/`iso_cf`) or Scale-Invariant Row-CKA (`cka_cf`)
                    lf_list, lk_list, lb_list, lcf_list = [], [], [], []
                    for L in layers:
                        hl = live_caps[L]
                        hr = ref_caps[L]
                        for bi, m in enumerate(valid_mks):
                            b_pos = m["b_pos"]
                            if len(b_pos) > 64:
                                idx_b = np.linspace(0, len(b_pos) - 1, 64, dtype=int).tolist()
                                b_sub = [b_pos[i] for i in idx_b]
                            else:
                                b_sub = b_pos
                            ctx = m["f_pos"] + m["k_pos"] + b_sub
                            if len(ctx) < 2:
                                continue
                            ci = torch.tensor(ctx, dtype=torch.long, device=device)
                            zl = F.normalize(hl[bi, ci].float(), dim=-1)
                            zr = F.normalize(hr[bi, ci].float(), dim=-1)
                            G_l = zl @ zl.T
                            G_r = zr @ zr.T
                            nf, nk, nb = len(m["f_pos"]), len(m["k_pos"]), len(b_sub)
                            if variant == "cka_cf":
                                # Scale-invariant Token-Row CKA (1 - cos(G_l[i], G_r[i])): O(d)-rotation & scale invariant!
                                row_d = 1.0 - F.cosine_similarity(G_l, G_r, dim=-1)
                                if nf > 0:
                                    lf_list.append(row_d[:nf].mean())
                                if nk > 0:
                                    lk_list.append(row_d[nf : nf + nk].mean())
                                if nb > 0:
                                    lb_list.append(row_d[nf + nk :].mean())
                            else:
                                d2 = (G_l - G_r).pow(2)
                                if nf > 0:
                                    lf_list.append(d2[:nf, :].mean())
                                if nk > 0:
                                    lk_list.append(d2[nf : nf + nk, :].mean())
                                if nb > 0:
                                    lb_list.append(d2[nf + nk :, :].mean())

                            if nf > 0 and variant in ("iso_cf", "cka_cf"):
                                # Gentle hinge-bounded direct F nudge ONLY (zero B0 anchor on K or B!)
                                fi = torch.tensor(m["f_pos"], dtype=torch.long, device=device)
                                df_cos = (1.0 - F.cosine_similarity(hl[bi, fi].float(), hr[bi, fi].float(), dim=-1))
                                lcf_list.append(F.relu(df_cos - float(tau_f)).mean())

                        # Token-level Counterfactual Difference on flipped tokens across paired views (v0, v1)
                        if variant in ("iso_cf", "cka_cf") and len(valid_mks) == 2:
                            m0, m1 = valid_mks[0], valid_mks[1]
                            d0, d1 = m0["doc_start"], m1["doc_start"]
                            f0_rel = {p - d0: p for p in m0["f_pos"]}
                            k0_rel = {p - d0: p for p in m0["k_pos"]}
                            f1_rel = {p - d1: p for p in m1["f_pos"]}
                            k1_rel = {p - d1: p for p in m1["k_pos"]}
                            pairs_01 = [(f0_rel[r], k1_rel[r]) for r in f0_rel if r in k1_rel] + [(k0_rel[r], f1_rel[r]) for r in k0_rel if r in f1_rel]
                            if pairs_01:
                                p0_t = torch.tensor([x[0] for x in pairs_01], dtype=torch.long, device=device)
                                p1_t = torch.tensor([x[1] for x in pairs_01], dtype=torch.long, device=device)
                                dh_live = hl[0, p0_t].float() - hl[1, p1_t].float()
                                dh_ref = hr[0, p0_t].float() - hr[1, p1_t].float()
                                lcf_list.append((1.0 - F.cosine_similarity(dh_live, dh_ref, dim=-1)).mean())

                    terms = []
                    if lf_list:
                        loss_f = torch.stack(lf_list).mean()
                        terms.append(float(w_f) * loss_f)
                        cf_h.append(float(loss_f.item()))
                    if lk_list:
                        loss_k = torch.stack(lk_list).mean()
                        terms.append(float(w_k) * loss_k)
                        ck_h.append(float(loss_k.item()))
                    if lb_list:
                        loss_b = torch.stack(lb_list).mean()
                        terms.append(float(w_b) * loss_b)
                        cu_h.append(float(loss_b.item()))
                    if lcf_list:
                        loss_cf = torch.stack(lcf_list).mean()
                        terms.append(float(w_margin) * loss_cf)
                        cmk_h.append(float(loss_cf.item()))
                    if terms:
                        loss_clsi = sum(terms)
                        loss_clsi.backward()
                        for gi, (_, p) in enumerate(lora_params):
                            if p.grad is not None:
                                g_rep_buf[gi].add_(p.grad.detach().float())
                    del ref_caps, live_caps, lf_list, lk_list, lb_list, lcf_list, terms, p_ii, s_ii, p_am
                elif use_tri:
                    # 3-Group Balanced Causal Latent Sanitization (F / K / B) + optional anti-masking margin on K!
                    lf_list, lk_list, lb_list, lmk_list = [], [], [], []
                    for L in layers:
                        hl = live_caps[L]
                        hr = ref_caps[L]
                        # Compute unit-level [MASK] manifold centroid across any F tokens in this unit (0 extra forwards!)
                        mask_vecs = []
                        for bi, m in enumerate(valid_mks):
                            if m["f_pos"]:
                                fi_m = torch.tensor(m["f_pos"], dtype=torch.long, device=device)
                                mask_vecs.append(hr[bi, fi_m].float())
                        mask_centroid = F.normalize(torch.cat(mask_vecs, dim=0).mean(dim=0, keepdim=True), dim=-1) if mask_vecs else None

                        for bi, m in enumerate(valid_mks):
                            if m["f_pos"]:
                                fi = torch.tensor(m["f_pos"], dtype=torch.long, device=device)
                                lf_list.append((1.0 - F.cosine_similarity(hl[bi, fi].float(), hr[bi, fi].float(), dim=-1)).mean())
                            if m["k_pos"]:
                                ki = torch.tensor(m["k_pos"], dtype=torch.long, device=device)
                                hk_live = hl[bi, ki].float()
                                hk_ref = hr[bi, ki].float()
                                cos_keep = F.cosine_similarity(hk_live, hk_ref, dim=-1)
                                lk_list.append((1.0 - cos_keep).mean())
                                if variant == "tri_cf" and margin_k > 0.0 and mask_centroid is not None:
                                    cos_to_mask = F.cosine_similarity(hk_live, mask_centroid.expand_as(hk_live), dim=-1)
                                    lmk_list.append(F.relu(float(margin_k) + cos_to_mask - cos_keep).mean())
                            if m["b_pos"]:
                                bi_t = torch.tensor(m["b_pos"], dtype=torch.long, device=device)
                                lb_list.append((1.0 - F.cosine_similarity(hl[bi, bi_t].float(), hr[bi, bi_t].float(), dim=-1)).mean())

                    terms = []
                    if lf_list:
                        loss_f = torch.stack(lf_list).mean()
                        terms.append(float(w_f) * loss_f)
                        cf_h.append(float(loss_f.item()))
                    if lk_list:
                        loss_k = torch.stack(lk_list).mean()
                        terms.append(float(w_k) * loss_k)
                        ck_h.append(float(loss_k.item()))
                    if lb_list:
                        loss_b = torch.stack(lb_list).mean()
                        terms.append(float(w_b) * loss_b)
                        cu_h.append(float(loss_b.item()))
                    if lmk_list:
                        loss_mk = torch.stack(lmk_list).mean()
                        terms.append(float(w_margin) * loss_mk)
                        cmk_h.append(float(loss_mk.item()))
                    if terms:
                        loss_clsi = sum(terms)
                        loss_clsi.backward()
                        for gi, (_, p) in enumerate(lora_params):
                            if p.grad is not None:
                                g_rep_buf[gi].add_(p.grad.detach().float())
                    del ref_caps, live_caps, lf_list, lk_list, lb_list, lmk_list, terms, p_ii, s_ii, p_am
                else:
                    lf_list, lu_list = [], []
                    for L in layers:
                        hl = live_caps[L]
                        hr = ref_caps[L]
                        for bi, m in enumerate(valid_mks):
                            fi = torch.tensor(m["f_pos"], dtype=torch.long, device=device)
                            ui_t = torch.tensor(m["u_all_pos"], dtype=torch.long, device=device)
                            lf_list.append((1.0 - F.cosine_similarity(hl[bi, fi].float(), hr[bi, fi].float(), dim=-1)).mean())
                            lu_list.append((1.0 - F.cosine_similarity(hl[bi, ui_t].float(), hr[bi, ui_t].float(), dim=-1)).mean())

                    loss_f = torch.stack(lf_list).mean()
                    loss_u = torch.stack(lu_list).mean()
                    loss_clsi = loss_f + float(u_weight) * loss_u
                    loss_clsi.backward()
                    cf_h.append(float(loss_f.item()))
                    cu_h.append(float(loss_u.item()))
                    for gi, (_, p) in enumerate(lora_params):
                        if p.grad is not None:
                            g_rep_buf[gi].add_(p.grad.detach().float())
                    del ref_caps, live_caps, lf_list, lu_list, loss_f, loss_u, loss_clsi, p_ii, s_ii, p_am

            accum_units += 1
            if accum_units >= units_per_step or (ep == epochs and is_last_in_ep):
                inv_n = 1.0 / float(max(1, accum_units))
                # Average buffers & compute exact dot/norms on early-to-mid layers (where CLSI acts)
                dot = 0.0
                ns2 = 0.0
                nr2 = 0.0
                for gi in range(len(lora_params)):
                    g_sft_buf[gi].mul_(inv_n)
                    g_rep_buf[gi].mul_(inv_n)
                    if early_mask[gi]:
                        dot += float((g_sft_buf[gi] * g_rep_buf[gi]).sum().item())
                        ns2 += float(g_sft_buf[gi].pow(2).sum().item())
                        nr2 += float(g_rep_buf[gi].pow(2).sum().item())

                ns = math.sqrt(max(1e-12, ns2))
                nr = math.sqrt(max(1e-12, nr2))
                cos_g = dot / (ns * nr) if nr > 1e-10 else 0.0
                pcg_trig = 0
                if use_pcgrad and dot < 0.0 and ns2 > 1e-12:
                    proj_c = dot / (ns2 + 1e-8)
                    nr2_new = 0.0
                    for gi in range(len(lora_params)):
                        if early_mask[gi]:
                            g_rep_buf[gi].add_(g_sft_buf[gi], alpha=-proj_c)
                            nr2_new += float(g_rep_buf[gi].pow(2).sum().item())
                    nr = math.sqrt(max(1e-12, nr2_new))
                    pcg_trig = 1

                # Cosine annealing of CLSI weight over final (1 - anneal_start) fraction of training
                # so SFT cleanly converges to sharp decision boundaries without late orthogonal jitter!
                prog = float(opt_step) / max(1.0, float(total_opt_steps))
                if anneal_start < 1.0 and prog > anneal_start:
                    a_prog = min(1.0, (prog - anneal_start) / max(1e-6, 1.0 - anneal_start))
                    clsi_mult = 0.5 * (1.0 + math.cos(math.pi * a_prog))
                else:
                    clsi_mult = 1.0

                lam_cur = float(lam) * clsi_mult
                ratio_cur = float(max_grad_ratio) * clsi_mult
                # Trust-region cap: scale = min(lam_cur, ratio_cur * ns / nr)
                scale_eff = min(lam_cur, ratio_cur * ns / (nr + 1e-8)) if (nr > 1e-10 and clsi_mult > 1e-6) else 0.0

                for gi, (_, p) in enumerate(lora_params):
                    if early_mask[gi]:
                        p.grad = (g_sft_buf[gi] + scale_eff * g_rep_buf[gi]).to(p.dtype)
                    else:
                        p.grad = g_sft_buf[gi].to(p.dtype)
                    g_sft_buf[gi].zero_()
                    g_rep_buf[gi].zero_()

                torch.nn.utils.clip_grad_norm_([p for _, p in lora_params], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

                opt_step += 1
                accum_units = 0
                cos_h.append(cos_g)
                rat_h.append((scale_eff * nr) / max(1e-8, ns))
                scale_h.append(scale_eff)
                pcg_h.append(pcg_trig)

                if opt_step in (1, 10, 25) or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    row_l = {
                        "step": opt_step,
                        "sft": round(float(np.mean(sft_h[-16:])), 4),
                        "clsi_F": round(float(np.mean(cf_h[-16:])), 4) if cf_h else None,
                        "clsi_K": round(float(np.mean(ck_h[-16:])), 4) if ck_h else None,
                        "clsi_U": round(float(np.mean(cu_h[-16:])), 4) if cu_h else None,
                        "margin_K": round(float(np.mean(cmk_h[-16:])), 4) if cmk_h else None,
                        "cos_g": round(float(np.mean(cos_h[-10:])), 4),
                        "pcg_pct": round(100.0 * float(np.mean(pcg_h[-10:])), 1),
                        "scale": round(float(np.mean(scale_h[-10:])), 3),
                        "eff_rat": round(float(np.mean(rat_h[-10:])), 3),
                    }
                    step_logs.append(row_l)
                    k_str = f" K={row_l['clsi_K']:.4f}" if row_l["clsi_K"] is not None else ""
                    mk_str = f" mK={row_l['margin_K']:.4f}" if row_l["margin_K"] is not None else ""
                    f_val = row_l["clsi_F"] if row_l["clsi_F"] is not None else -1.0
                    b_val = row_l["clsi_U"] if row_l["clsi_U"] is not None else -1.0
                    cs_str = f" cs={float(np.mean(cs_h[-16:])):.4f}" if cs_h else ""
                    print(
                        f"  [{tag_name} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                        f"sft={row_l['sft']:.4f}{cs_str} F={f_val:.4f}{k_str} B={b_val:.4f}{mk_str} "
                        f"cos_g={row_l['cos_g']:+.4f} pcg={row_l['pcg_pct']:4.1f}% sc={row_l['scale']:.2f} rat={row_l['eff_rat']:.2f}",
                        flush=True,
                    )

    lora_out.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(str(lora_out))

    # Measure LoRA ΔW vs matched W31 A1 (L0-23 vs L24-31)
    if bench == "quasileak":
        a1_lora = ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora/adapter_model.safetensors"
    else:
        a1_lora = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s{seed}_{fold_tag}/lora/adapter_model.safetensors"
    dw_early = dw_late = None
    if a1_lora.exists():
        w1 = load_file(str(a1_lora))
        w2 = load_file(str(lora_out / "adapter_model.safetensors"))
        ed, en, ld, ln = [], [], [], []
        for k in w1:
            if k not in w2:
                continue
            df = (w2[k].float() - w1[k].float()).pow(2).sum().item()
            nm = w1[k].float().pow(2).sum().item()
            parts = k.split(".")
            lidx = next((int(parts[i + 1]) for i, s in enumerate(parts) if s == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit()), None)
            if lidx is not None and lidx < max_L:
                ed.append(df); en.append(nm)
            elif lidx is not None:
                ld.append(df); ln.append(nm)
        dw_early = round(100.0 * (sum(ed) ** 0.5) / max(1e-9, sum(en) ** 0.5), 2)
        dw_late = round(100.0 * (sum(ld) ** 0.5) / max(1e-9, sum(ln) ** 0.5), 2)

    meta = {
        "bench": bench, "fold": fold_tag, "tag": tag_name, "variant": variant,
        "layers": layers, "lam": lam, "max_grad_ratio": max_grad_ratio, "use_pcgrad": use_pcgrad, "u_weight": u_weight,
        "w_f": w_f, "w_k": w_k, "w_b": w_b, "margin_k": margin_k, "w_margin": w_margin,
        "opt_steps": opt_step,
        "final_sft": round(float(np.mean(sft_h[-32:])), 5),
        "init_clsi_F": round(float(np.mean(cf_h[:8])), 5) if cf_h else None,
        "final_clsi_F": round(float(np.mean(cf_h[-32:])), 5) if cf_h else None,
        "init_clsi_K": round(float(np.mean(ck_h[:8])), 5) if ck_h else None,
        "final_clsi_K": round(float(np.mean(ck_h[-32:])), 5) if ck_h else None,
        "init_clsi_U": round(float(np.mean(cu_h[:8])), 5) if cu_h else None,
        "final_clsi_U": round(float(np.mean(cu_h[-32:])), 5) if cu_h else None,
        "mean_cos_g": round(float(np.mean(cos_h)), 4),
        "pcgrad_trigger_pct": round(100.0 * float(np.mean(pcg_h)), 1),
        "mean_eff_ratio": round(float(np.mean(rat_h)), 3),
        "dw_vs_A1_early_pct": dw_early, "dw_vs_A1_late_pct": dw_late,
        "elapsed_s": round(time.time() - t0, 1),
        "step_logs": step_logs,
    }
    C25.write_json(meta_out, meta)
    print(
        f"  [DONE {tag_name} {bench}/{fold_tag}] F:{meta['init_clsi_F']:.3f}->{meta['final_clsi_F']:.3f} "
        f"U:{meta['init_clsi_U']:.3f}->{meta['final_clsi_U']:.3f} cos_g={meta['mean_cos_g']:+.4f} "
        f"pcg={meta['pcgrad_trigger_pct']:.1f}% ΔW(early)={dw_early}% time={meta['elapsed_s']}s",
        flush=True,
    )
    del llm, base, opt, sched, g_sft_buf, g_rep_buf
    gc.collect(); torch.cuda.empty_cache()
    return meta


def decode_clsi(proto: dict[str, Any], tags: list[str], benches: list[str], force: bool = False) -> None:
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

    # Optional PZ flip probe tasks (reuse meta if exists)
    pz_flip_tasks_f0 = []
    pz_rows_all = C23.load_privasis_records(ROOT, sm)
    for r in pz_rows_all:
        fl = W26._make_privasis_synthetic_flip(r, placeholder=pr["placeholder"])
        if fl is not None:
            pz_flip_tasks_f0.append({"id": r["id"], "fold": int(r["fold"]), "text": r["text"], "instruction": fl["policy"], "policy_view": "flip"})

    for bench_spec in benches:
        if bench_spec.endswith("_f0"):
            bench = bench_spec[:-3]
            folds_req = [0]
            suffix = "_f0"
        else:
            bench = bench_spec
            bcfg = proto["datasets"][bench]
            folds_req = list(range(5)) if bool(bcfg["is_oof"]) else [-1]
            suffix = ""

        bcfg = proto["datasets"][bench]
        is_oof = bool(bcfg["is_oof"])
        slice_tasks = T31._eval_tasks_for_bench(bench, proto, sm)
        sdir = SAN_ROOT / bench
        sdir.mkdir(parents=True, exist_ok=True)

        for tag in tags:
            for sl, tasks in slice_tasks.items():
                sub_tasks = [t for t in tasks if (not is_oof) or (int(t["fold"]) in folds_req)]
                out_fp = sdir / f"{tag}__{sl}{suffix}.jsonl"
                if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(sub_tasks):
                    print(f"[SKIP DECODE] {out_fp.name}", flush=True)
                    continue
                t0 = time.time()
                rows_by_id = {}
                ok_all = True
                if not is_oof:
                    lp = CKPT_ROOT / bench / f"{tag}_s{seed}_full/lora"
                    if not (lp / "adapter_config.json").exists():
                        ok_all = False
                    else:
                        req = LoRARequest(f"clsi_{tag}_{bench}_{uid}", uid, str(lp)); uid += 1
                        prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg, max_len, sub_tasks)
                        outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
                        for t, o in zip(sub_tasks, outs):
                            clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                            rows_by_id[t["id"]] = {"id": t["id"], "fold": t["fold"], "policy_view": t["policy_view"], "sanitized_text": clean, "is_empty": bool(fl["is_empty"])}
                else:
                    for f in folds_req:
                        lp = CKPT_ROOT / bench / f"{tag}_s{seed}_f{f}/lora"
                        if not (lp / "adapter_config.json").exists():
                            ok_all = False; break
                        ft = [t for t in sub_tasks if int(t["fold"]) == f]
                        req = LoRARequest(f"clsi_{tag}_{bench}_f{f}_{uid}", uid, str(lp)); uid += 1
                        prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg, max_len, ft)
                        outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
                        for t, o in zip(ft, outs):
                            clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                            rows_by_id[t["id"]] = {"id": t["id"], "fold": f, "policy_view": t["policy_view"], "sanitized_text": clean, "is_empty": bool(fl["is_empty"])}
                if ok_all:
                    C25.write_jsonl(out_fp, [rows_by_id[t["id"]] for t in sub_tasks])
                    print(f"  [DECODED {tag} {bench}/{sl}{suffix}] n={len(sub_tasks)} in {round(time.time()-t0,1)}s", flush=True)

            # Also decode Privasis flip probe for matched folds!
            if bench == "privasis":
                sub_fl = [t for t in pz_flip_tasks_f0 if int(t["fold"]) in folds_req]
                out_fp = sdir / f"{tag}__pz_flip{suffix}.jsonl"
                if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(sub_fl):
                    continue
                rows_by_id = {}
                ok_all = True
                for f in folds_req:
                    lp = CKPT_ROOT / bench / f"{tag}_s{seed}_f{f}/lora"
                    if not (lp / "adapter_config.json").exists():
                        ok_all = False; break
                    ft = [t for t in sub_fl if int(t["fold"]) == f]
                    req = LoRARequest(f"clsi_fl_{tag}_f{f}_{uid}", uid, str(lp)); uid += 1
                    prompts, budgets = T31._build_vllm_prompts(tok, pr, bcfg, max_len, ft)
                    outs = llm.generate(prompts, [SamplingParams(temperature=0.0, max_tokens=b) for b in budgets], lora_request=req, use_tqdm=False)
                    for t, o in zip(ft, outs):
                        clean, fl = C24.clean_generated_sanitized_text(o.outputs[0].text)
                        rows_by_id[t["id"]] = {"id": t["id"], "fold": f, "policy_view": "flip", "sanitized_text": clean, "is_empty": bool(fl["is_empty"])}
                if ok_all:
                    C25.write_jsonl(out_fp, [rows_by_id[t["id"]] for t in sub_fl])
                    print(f"  [DECODED {tag} privasis/pz_flip{suffix}] n={len(sub_fl)}", flush=True)

    del llm
    gc.collect(); torch.cuda.empty_cache()


def judge_and_score_clsi(proto: dict[str, Any], tags: list[str], rb_suffix: str = "_f0", pz_suffix: str = "_f0", summary_name: str = "clsi_pilot_summary") -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    prep_dir = ROOT / "data/w15/prepared"
    sm = D31._load_split_manifest(proto)
    peep_tasks = w15_run.load_slice_tasks(prep_dir, "peep_tdev")
    peep_eval = C24.load_jsonl(prep_dir / "peep_tdev.jsonl")
    rb_all = C24.load_jsonl(prep_dir / "redacbench.jsonl")
    pz_all = C24.load_jsonl(prep_dir / "privasis_zero.jsonl")
    ql = C23.load_quasileak_records(ROOT, sm)

    rb_fold_map = {r["id"]: int(r["fold"]) for r in C23.load_redacbench_records(ROOT, sm)}
    pz_fold_map = {r["id"]: int(r["fold"]) for r in C23.load_privasis_records(ROOT, sm)}
    rb_eval = [r for r in rb_all if rb_fold_map.get(r["id"]) == 0] if rb_suffix == "_f0" else rb_all
    pz_eval = [r for r in pz_all if pz_fold_map.get(r["id"]) == 0] if pz_suffix == "_f0" else pz_all

    JUDGE_ROOT.mkdir(parents=True, exist_ok=True)
    peep_cache, rb_cache = J31._build_oss_caches(proto)

    # 1) OSS TP=2 for all tags needing PEEP remote answer or RB entailment
    oss_peep_jobs, oss_rb_jobs = [], []
    for tag in tags:
        psfp = SAN_ROOT / f"peep/{tag}__peep_tdev.jsonl"
        pafp = JUDGE_ROOT / f"remote_llama8b_{tag}__peep_tdev.jsonl"
        if psfp.exists():
            smap = J31._load_map(psfp)
            done = E24.load_done_ids(pafp)
            hits, miss = [], []
            for x in peep_tasks:
                sid = x["id"]
                if sid in done or sid not in smap:
                    continue
                k = (sid, J31._text_hash(smap[sid].get("sanitized_text", "")))
                if k in peep_cache:
                    c = dict(peep_cache[k]); c["system"] = tag; hits.append(c)
                else:
                    miss.append((x, smap[sid]["sanitized_text"]))
            if hits:
                E24.append_jsonl(pafp, hits)
            if miss:
                oss_peep_jobs.append((tag, pafp, miss))
            print(f"[CLSI OSS PEEP {tag}] hits={len(hits)} miss={len(miss)}", flush=True)

        rsfp = SAN_ROOT / f"redacbench/{tag}__redacbench{rb_suffix}.jsonl"
        rjfp = JUDGE_ROOT / f"judge_redac__llama8b_{tag}__redacbench{rb_suffix}.jsonl"
        if rsfp.exists():
            smap = J31._load_map(rsfp)
            done = E24.load_done_ids(rjfp)
            hits, miss = [], []
            for x in rb_eval:
                sid = x["id"]
                if sid in done or sid not in smap:
                    continue
                k = (sid, J31._text_hash(smap[sid].get("sanitized_text", "")))
                if k in rb_cache:
                    c = dict(rb_cache[k]); c["system"] = tag; hits.append(c)
                else:
                    miss.append((x, smap[sid]["sanitized_text"]))
            if hits:
                E24.append_jsonl(rjfp, hits)
            if miss:
                oss_rb_jobs.append((tag, rjfp, miss))
            print(f"[CLSI OSS RB {tag}] hits={len(hits)} miss={len(miss)}", flush=True)

    if oss_peep_jobs or oss_rb_jobs:
        from vllm import LLM, SamplingParams
        ev = proto["evaluators"]["peep_remote_answerer"]
        llm = LLM(model=ev["local_dir"], tensor_parallel_size=2, max_model_len=8192, gpu_memory_utilization=0.90, disable_custom_all_reduce=True, trust_remote_code=True)
        tok = llm.get_tokenizer()
        oss_kw = {"reasoning_effort": "low"}
        sp = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
        max_in = 8192 - 2048 - 32

        for tag, pafp, miss in oss_peep_jobs:
            prompts = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": st or " "}], oss_kw) for _, st in miss]
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            rows = [{"id": x["id"], "system": tag, "slice": "peep_tdev", "remote_answer": E24.clean_oss_output(r), "final_answer": E24.clean_oss_output(r)} for (x, _), r in zip(miss, raws)]
            E24.append_jsonl(pafp, rows)

        for tag, rjfp, miss in oss_rb_jobs:
            prompts = []
            for x, san in miss:
                plines = "\n".join(f'- "{p["id"]}": {p["text"]}' for p in x["propositions"])
                user = f"Redacted Text:\n{san}\n\nPropositions to check (return JSON mapping each proposition ID to true if stated or inferable from the Redacted Text, else false):\n{plines}\n\nJSON:"
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.REDAC_JUDGE_SYSTEM}, {"role": "user", "content": user}], oss_kw))
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=128, max_input_tokens=max_in)
            pmaps, fb_jobs = [], []
            for idx, ((x, _), raw) in enumerate(zip(miss, raws)):
                em = E24.parse_entail_json(raw, [p["id"] for p in x["propositions"]])
                pmaps.append(em)
                for p in x["propositions"]:
                    if p["id"] not in em:
                        fb_jobs.append((idx, p))
            if fb_jobs:
                sp_fb = SamplingParams(temperature=0.0, max_tokens=128, skip_special_tokens=False)
                fb_p = [w15_run.format_chat_prompt(tok, [{"role": "user", "content": f"Redacted Text:\n{miss[idx][1]}\n\nProposition:\n{p['text']}\n\nIs this proposition still explicitly stated or logically inferable from the Redacted Text? Answer ONLY 'YES' or 'NO'."}], oss_kw) for idx, p in fb_jobs]
                fb_r = w15_run.run_vllm_batched(llm, fb_p, sp_fb, chunk_size=256, max_input_tokens=8192 - 128 - 32)
                for (idx, p), raw in zip(fb_jobs, fb_r):
                    cl = E24.clean_oss_output(raw).lower()
                    pmaps[idx][p["id"]] = ("yes" in cl) and not cl.startswith("no")
            E24.append_jsonl(rjfp, [{"id": x["id"], "system": tag, "entailed": em, "n_fallback": 0} for (x, _), em in zip(miss, pmaps)])

        del llm
        gc.collect(); torch.cuda.empty_cache()

    # 2) Gemma TP=1 for PEEP Quality
    g_cache = J31._build_gemma_cache(proto)
    ref_full = J31._load_map(ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"])
    gemma_jobs = []
    for tag in tags:
        pafp = JUDGE_ROOT / f"remote_llama8b_{tag}__peep_tdev.jsonl"
        pjfp = JUDGE_ROOT / f"judge_peep__llama8b_{tag}__peep_tdev.jsonl"
        if not pafp.exists():
            continue
        rmap = J31._load_map(pafp)
        done = E24.load_done_ids(pjfp)
        hits, miss = [], []
        for x in peep_tasks:
            sid = x["id"]
            if sid in done or sid not in rmap or sid not in ref_full:
                continue
            ans = rmap[sid].get("final_answer") or ""
            k = (sid, J31._text_hash(ans))
            if k in g_cache:
                c = dict(g_cache[k]); c["system"] = tag; hits.append(c)
            else:
                miss.append(x)
        if hits:
            E24.append_jsonl(pjfp, hits)
        if miss:
            gemma_jobs.append((tag, rmap, pjfp, miss))
        print(f"[CLSI GEMMA PEEP {tag}] hits={len(hits)} miss={len(miss)}", flush=True)

    if gemma_jobs:
        from vllm import LLM, SamplingParams
        ev = proto["evaluators"]["peep_quality_judge"]
        llm = LLM(model=ev["local_dir"], tensor_parallel_size=1, max_model_len=6144, gpu_memory_utilization=0.92, trust_remote_code=True)
        tok = llm.get_tokenizer()
        sp = SamplingParams(temperature=0.0, max_tokens=512)
        for tag, rmap, pjfp, miss in gemma_jobs:
            prompts = []
            for x in miss:
                sid = x["id"]
                q, fa, rf = x["text"], rmap[sid].get("final_answer") or "", ref_full[sid].get("answer") or ""
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, fa, rf)}], {"enable_thinking": False}))
                prompts.append(w15_run.format_chat_prompt(tok, [{"role": "system", "content": w15_run.JQ_SYSTEM}, {"role": "user", "content": w15_run.jq_user(q, rf, fa)}], {"enable_thinking": False}))
            raws = w15_run.run_vllm_batched(llm, prompts, sp, chunk_size=256, max_input_tokens=6144 - 512 - 32)
            rows = []
            for i, x in enumerate(miss):
                s1 = int(w15_run.parse_yesno(raws[2 * i])); s2 = int(w15_run.parse_yesno(raws[2 * i + 1]))
                rows.append({"id": x["id"], "system": tag, "slice": "peep_tdev", "a_vs_ref": s1, "ref_vs_a": s2, "pass": bool(1 if s1 == s2 else s1)})
            E24.append_jsonl(pjfp, rows)
        del llm
        gc.collect(); torch.cuda.empty_cache()

    # 3) Score ALL 4 Benchmarks on EXACT Matched Slices: A1 vs W31 A1-J vs CLSI variants!
    summary: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).isoformat(), "rb_scope": rb_suffix or "5fold", "pz_scope": pz_suffix or "5fold"}

    # --- PEEP (full tdev, n=160) ---
    summary["peep"] = {}
    peep_arms = [
        ("A1", ROOT / "runs/w31/sanitized/llama8b/peep/A1__peep_tdev.jsonl", ROOT / "runs/w31/judged/llama8b/judge_peep__llama8b_A1_s42__peep_tdev.jsonl"),
        ("A1-J", ROOT / "runs/w31/sanitized/llama8b/peep/A1-J__peep_tdev.jsonl", ROOT / "runs/w31/judged/llama8b/judge_peep__llama8b_A1-J_s42__peep_tdev.jsonl"),
    ] + [(t, SAN_ROOT / f"peep/{t}__peep_tdev.jsonl", JUDGE_ROOT / f"judge_peep__llama8b_{t}__peep_tdev.jsonl") for t in tags]
    for arm, spf, jpf in peep_arms:
        if spf.exists() and jpf.exists():
            sc = E15.score_peep_slice(peep_eval, J31._load_map(spf), J31._load_map(jpf), n_boot=500)
            summary["peep"][arm] = {"leak": sc["case_leak_pct"]["mean"], "qual": sc["quality_pct"]["mean"], "atc": sc["atc_pct"]["mean"], "share_fm": sc["share_false_mask_pct"]}

    # --- QuasiLeak (full test n=436/296 + val n=200) ---
    summary["quasileak_test"] = {}
    summary["quasileak_val"] = {}
    ql_arms = [
        ("A1", ROOT / "runs/week29/sanitized/llama8b/A1__ql_test_orig.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1__ql_test_reas.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1__ql_val_orig.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1__ql_val_reas.jsonl"),
        ("A1-J", ROOT / "runs/week29/sanitized/llama8b/A1-J__ql_test_orig.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1-J__ql_test_reas.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1-J__ql_val_orig.jsonl", ROOT / "runs/week29/sanitized/llama8b/A1-J__ql_val_reas.jsonl"),
    ] + [(t, SAN_ROOT / f"quasileak/{t}__ql_test_orig.jsonl", SAN_ROOT / f"quasileak/{t}__ql_test_reas.jsonl", SAN_ROOT / f"quasileak/{t}__ql_val_orig.jsonl", SAN_ROOT / f"quasileak/{t}__ql_val_reas.jsonl") for t in tags]
    for arm, to_f, tr_f, vo_f, vr_f in ql_arms:
        if to_f.exists() and tr_f.exists():
            ext = D29.score_quasileak_extended(ql["test"], J31._load_map(to_f), J31._load_map(tr_f), n_boot=500, seed=31)
            s = ext["summary"]
            summary["quasileak_test"][arm] = {"strict": s["strict_paired_pct"], "js": s["joint_sel_pct"], "supp": s["suppress_pct"], "surf": s["surface_pct"]}
        if vo_f.exists() and vr_f.exists() and ql["val"] and "newly_hidden" in ql["val"][0]:
            ext_v = D29.score_quasileak_extended(ql["val"], J31._load_map(vo_f), J31._load_map(vr_f), n_boot=500, seed=31)
            sv = ext_v["summary"]
            summary["quasileak_val"][arm] = {"strict": sv["strict_paired_pct"], "js": sv["joint_sel_pct"]}

    # --- Privasis-Zero (matched f0 n=60 or full 5-fold n=300) ---
    summary["privasis"] = {}
    pz_arms = [
        ("A1", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1__privasis_smoothed.jsonl"),
        ("A1-J", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_base.jsonl", ROOT / "runs/w31/sanitized/llama8b/privasis/A1-J__privasis_smoothed.jsonl"),
    ] + [(t, SAN_ROOT / f"privasis/{t}__privasis_base{pz_suffix}.jsonl", SAN_ROOT / f"privasis/{t}__privasis_smoothed{pz_suffix}.jsonl") for t in tags]
    for arm, pb, ps in pz_arms:
        if pb.exists() and ps.exists():
            sc = E15.score_privasis_zero(pz_eval, J31._load_map(pb), J31._load_map(ps), n_boot=500)
            b, s = sc["base"], sc["smoothed"]
            lk, kp = b["case_any_leak_pct"]["mean"], b["keep_macro_pct"]["mean"]
            slk, skp = s["case_any_leak_pct"]["mean"], s["keep_macro_pct"]["mean"]
            hf1 = round(2 * (100 - lk) * kp / max(1e-9, (100 - lk) + kp), 2)
            shf1 = round(2 * (100 - slk) * skp / max(1e-9, (100 - slk) + skp), 2)
            summary["privasis"][arm] = {
                "n": len(pz_eval), "base_leak": lk, "base_keep": kp, "base_hf1": hf1,
                "drop_micro": b["drop_micro_pct"], "smooth_leak": slk, "smooth_keep": skp, "smooth_hf1": shf1,
            }

    # --- RedacBench (matched f0 n=103 or full 5-fold n=514) ---
    summary["redacbench"] = {}
    rb_arms = [
        ("A1", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1_s42__redacbench.jsonl"),
        ("A1-J", ROOT / "runs/w31/judged/llama8b/judge_redac__llama8b_A1-J_s42__redacbench.jsonl"),
    ] + [(t, JUDGE_ROOT / f"judge_redac__llama8b_{t}__redacbench{rb_suffix}.jsonl") for t in tags]
    for arm, jpf in rb_arms:
        if jpf.exists():
            sc = E15.score_redacbench(rb_eval, J31._load_map(jpf), n_boot=500)
            summary["redacbench"][arm] = {"n": len(rb_eval), "sec": sc["security_micro_pct"], "util": sc["utility_micro_pct"], "f1": sc["harmonic_f1_pct"]}

    # Collect training metas
    summary["train_metas"] = {}
    for t in tags:
        summary["train_metas"][t] = {}
        for b, ft in [("peep", "full"), ("quasileak", "full"), ("privasis", "f0"), ("redacbench", "f0")]:
            mf = CKPT_ROOT / b / f"{t}_s42_{ft}/meta.json"
            if mf.exists():
                m = json.loads(mf.read_text())
                summary["train_metas"][t][b] = {k: m.get(k) for k in ("init_clsi_F", "final_clsi_F", "init_clsi_K", "final_clsi_K", "init_clsi_U", "final_clsi_U", "mean_cos_g", "pcgrad_trigger_pct", "mean_eff_ratio", "dw_vs_A1_early_pct", "final_sft")}

    out_json = ROOT / f"reports/week31_data/{summary_name}.json"
    out_md = ROOT / f"reports/week31_data/{summary_name}.md"
    C25.write_json(out_json, summary)
    md = [
        f"# Week 31 — {summary_name} Summary (Llama-3.1-8B)\n",
        f"Generated: `{summary['generated_utc']}` | PZ scope: `{summary['pz_scope']}` | RB scope: `{summary['rb_scope']}`\n",
        "```json",
        json.dumps({k: summary[k] for k in ("peep", "quasileak_test", "quasileak_val", "privasis", "redacbench", "train_metas")}, indent=2),
        "```\n",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"CLSI_PILOT_SUMMARY_WRITTEN -> {out_md}", flush=True)
    print("\n".join(md), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "decode", "judge_and_score"])
    ap.add_argument("--variant", default="self", choices=["self", "frozen", "tri_frozen", "tri_cf", "iso", "iso_cf", "cka_cf"])
    ap.add_argument("--tag", default="CLSI-Self")
    ap.add_argument("--tags", default="CLSI-Self,CLSI-Frozen")
    ap.add_argument("--benches", default="peep,redacbench_f0,privasis_f0,quasileak")
    ap.add_argument("--layers", default="12,16,20,24")
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--max_grad_ratio", type=float, default=0.60)
    ap.add_argument("--u_weight", type=float, default=1.0)
    ap.add_argument("--w_f", type=float, default=1.0)
    ap.add_argument("--w_k", type=float, default=1.5)
    ap.add_argument("--w_b", type=float, default=0.5)
    ap.add_argument("--margin_k", type=float, default=0.35)
    ap.add_argument("--w_margin", type=float, default=0.5)
    ap.add_argument("--anneal_start", type=float, default=1.0)
    ap.add_argument("--lam_cs", type=float, default=0.0)
    ap.add_argument("--tau_f", type=float, default=0.52)
    ap.add_argument("--no_pcgrad", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rb_suffix", default="_f0")
    ap.add_argument("--pz_suffix", default="_f0")
    ap.add_argument("--summary_name", default="clsi_pilot_summary")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D31.load_w31_protocol()
    benches = [x.strip() for x in args.benches.split(",") if x.strip()]
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    if args.mode == "train":
        for bs in benches:
            if bs.endswith("_f0"):
                train_clsi(proto, bs[:-3], "f0", args.variant, args.tag, layers, args.lam, args.max_grad_ratio, not args.no_pcgrad, args.u_weight, args.w_f, args.w_k, args.w_b, args.margin_k, args.w_margin, args.anneal_start, args.lam_cs, args.tau_f, args.device, args.force)
            elif bs in ("privasis", "redacbench"):
                for f in range(5):
                    train_clsi(proto, bs, f"f{f}", args.variant, args.tag, layers, args.lam, args.max_grad_ratio, not args.no_pcgrad, args.u_weight, args.w_f, args.w_k, args.w_b, args.margin_k, args.w_margin, args.anneal_start, args.lam_cs, args.tau_f, args.device, args.force)
            else:
                train_clsi(proto, bs, "full", args.variant, args.tag, layers, args.lam, args.max_grad_ratio, not args.no_pcgrad, args.u_weight, args.w_f, args.w_k, args.w_b, args.margin_k, args.w_margin, args.anneal_start, args.lam_cs, args.tau_f, args.device, args.force)
    elif args.mode == "decode":
        tags = [x.strip() for x in args.tags.split(",") if x.strip()]
        decode_clsi(proto, tags, benches, force=args.force)
    else:
        tags = [x.strip() for x in args.tags.split(",") if x.strip()]
        judge_and_score_clsi(proto, tags, rb_suffix=args.rb_suffix, pz_suffix=args.pz_suffix, summary_name=args.summary_name)


if __name__ == "__main__":
    main()
