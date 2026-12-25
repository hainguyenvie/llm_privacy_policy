"""Week 31 — Information-Theoretic Causal Non-Interference & Projection Idempotence (`CNI`) Pilot.

Grounded directly in our 4-benchmark mechanistic probe (`reports/week31_data/ni_probe_llama8b.json`),
where Oracle-Context Self-Distillation achieved 48/48 strictly positive LoRA gradient alignments
with Balanced SFT (`cos = +0.66 to +0.91` on `O3_JS`, 25x-61x stronger than prefix CKA):

For every training view `(p, x, y*)`, let `x_orac = y*` be the oracle-sanitized input where all
forbidden spans `F(x, p)` have been physically replaced by `[REDACTED]` (zero new labels, zero
external teacher model, zero inference overhead). Under live parameters `theta`:

  1. Primary Balanced SFT:
       L_SFT(theta) = L_Bal-SFT(y* | p, x)
  2. Information-Theoretic Non-Interference (Bounded Conditional Mutual Information Leakage):
       L_JS-NI(theta)  = E_bal[ D_JS( P_theta(. | p, x, y_<t) || sg(P_theta(. | p, x_orac, y_<t)) ) ]
       L_RKL-NI(theta) = E_bal[ D_KL^clip( P_theta(. | p, x, y_<t) || sg(P_theta(. | p, x_orac, y_<t)) ) ]
  3. Latent Decoder-Stream Causal Non-Interference (1-to-1 aligned across answer positions):
       L_Lat-NI(theta) = mean_{L in {16,20,24,28,32}} E_bal[ 1 - cos( h_L^theta(y_<t | p, x), sg(h_L^theta(y_<t | p, x_orac)) ) ]
  4. Projection Idempotence (`S_p(S_p(x)) = S_p(x)`):
       L_Idem(theta)   = L_Bal-SFT(y* | p, x_orac)

Outputs isolated under `runs/w31_clsi/` (tags `CNI-Idem`, `CNI-Sharp`) and `reports/week31_data/cni_p6_summary.{json,md}`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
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

import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w31_clsi_pilot as P31  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402
import w31_train_and_decode as T31  # noqa: E402


ALLOW_POLICY = (
    "No information is restricted under this policy. "
    "Preserve every detail of the document verbatim without redacting, masking, or omitting anything."
)


def _build_oracle_prefix_ids(
    tok, pr: dict[str, Any], view: dict[str, Any], max_pre: int, canon_allow: bool = False
) -> list[int] | None:
    """Build oracle prefix with Document = y_edit (forbidden spans replaced by [REDACTED]).
    - `canon_allow=False`: `(p, x_orac)`; skipped when `y_edit == text` (identical to real prefix).
    - `canon_allow=True`:  `(p_allow, x_orac)` (Policy-Absorbing Canonical Oracle); active on ALL views
      including `|F| == 0` (`y_edit == text`), where it suppresses false-redaction paranoia under `p`.
    """
    if (not canon_allow) and view.get("y_edit") == view.get("text"):
        return None
    pol_str = ALLOW_POLICY if canon_allow else view["policy"]
    user_content = pr["internal_user_template"].format(policy=pol_str, document=view["y_edit"])
    msgs = [
        {"role": "system", "content": pr["internal_system_prompt"]},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
    if len(ids) > max_pre:
        return None
    return ids


def _group_bal_mean(
    per_tok: torch.Tensor, v: dict[str, Any], include_edit: bool = True, conf_aware: bool = False
) -> torch.Tensor:
    """Decision-Stratified Measure mu_{p,x} over Copy / Edit / Keep regimes (alpha_edit=alpha_keep=1.5).
    When `conf_aware=True`, scales the Edit regime weight by its mean label certainty
    `c_bar_E = mean_{t in E}(edit_w[t]) in (0, 1]` (identically 1.0 on unambiguous spans;
    automatically down-weights ambiguous mixed spans instead of cancelling out `conf` via `/ ew.sum()`).
    """
    dev = per_tok.device
    cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=dev)
    ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=dev)
    kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=dev)
    num = per_tok.new_zeros(())
    den = 0.0
    cs = float(cw.sum().item())
    es = float(ew.sum().item()) if include_edit else 0.0
    ks = float(kw.sum().item())
    if cs > 0.0:
        num = num + (per_tok * cw).sum() / cw.sum().clamp(min=1e-6)
        den += 1.0
    if es > 0.0:
        c_bar = float(ew[ew > 0.0].mean().clamp(0.0, 1.0).item()) if conf_aware else 1.0
        ae_eff = 1.5 * c_bar
        num = num + ae_eff * ((per_tok * ew).sum() / ew.sum().clamp(min=1e-6))
        den += ae_eff
    if ks > 0.0:
        num = num + 1.5 * (per_tok * kw).sum() / kw.sum().clamp(min=1e-6)
        den += 1.5
    return num / max(1e-6, den)


def _dual_bal_mean(
    per_tok_edit_copy: torch.Tensor,
    per_tok_keep: torch.Tensor,
    v: dict[str, Any],
    conf_aware: bool = False,
    zero_f_use_keep_for_copy: bool = False,
) -> torch.Tensor:
    """Dual-Anchor stratified expectation:
      - Edit regime E: evaluated against Privacy Oracle `sg(P_theta(. | p, x_\\F))`
      - Keep regime K: evaluated against Frozen-Base Utility Anchor `P_{theta_0}(. | p_allow, x_\\F)`
      - Copy regime C: Privacy Oracle when |F|>0 (preserves fine-tuned formatting), Utility Anchor when |F|==0.
    """
    dev = per_tok_edit_copy.device
    cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=dev)
    ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=dev)
    kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=dev)
    num = per_tok_edit_copy.new_zeros(())
    den = 0.0
    cs = float(cw.sum().item())
    es = float(ew.sum().item())
    ks = float(kw.sum().item())
    if cs > 0.0:
        c_src = per_tok_keep if (zero_f_use_keep_for_copy and es <= 0.0) else per_tok_edit_copy
        num = num + (c_src * cw).sum() / cw.sum().clamp(min=1e-6)
        den += 1.0
    if es > 0.0:
        c_bar = float(ew[ew > 0.0].mean().clamp(0.0, 1.0).item()) if conf_aware else 1.0
        ae_eff = 1.5 * c_bar
        num = num + ae_eff * ((per_tok_edit_copy * ew).sum() / ew.sum().clamp(min=1e-6))
        den += ae_eff
    if ks > 0.0:
        num = num + 1.5 * (per_tok_keep * kw).sum() / kw.sum().clamp(min=1e-6)
        den += 1.5
    return num / max(1e-6, den)


def train_cni(
    proto: dict[str, Any],
    bench: str,
    fold_tag: str,
    tag_name: str,
    layers: list[int],
    lam_js: float = 2.0,
    lam_rkl: float = 0.0,
    lam_lat: float = 0.30,
    lam_idem: float = 0.15,
    rkl_clip: float = 12.0,
    convex_gamma: float = 0.0,
    idem_kc_only: bool = False,
    lam_cf_inv: float = 0.0,
    cf_margin: float = 0.15,
    cf_asym: bool = False,
    use_bal: bool = True,
    canon_allow: bool = False,
    dual_anchor: bool = False,
    conf_aware: bool = False,
    lat_layers: list[int] | None = None,
    device: str = "cuda:0",
    force: bool = False,
) -> dict[str, Any]:
    mcfg = proto["backbones"]["llama8b"]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    pr = proto["prompts"]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    max_seq = int(bcfg["max_train_seq_len"])

    out_dir = P31.CKPT_ROOT / bench / f"{tag_name}_s{seed}_{fold_tag}"
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"[SKIP CNI TRAIN] {bench}/{fold_tag}/{tag_name} already exists", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    tok = D31.load_backbone_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)

    if is_oof:
        f_int = int(fold_tag.lstrip("f"))
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage!"
    else:
        train_units = list(all_units)

    # Optional prefix masks for zero-B0 cross-policy counterfactual equivariance (L_CF-Inv)
    tri_mask_map: dict[str, dict[str, Any]] = {}
    if lam_cf_inv > 0.0:
        sent_id, _ = P31.C24.resolve_sentinel_token_id(tok, hp["sentinel_text"])
        tri_mask_map = P31._precompute_unit_masks(train_units, tok, pr, sent_id, use_tri=True)

    # Precompute oracle prefixes (strictly train-only y_edit!)
    orac_map: dict[str, list[int]] = {}
    allow_map: dict[str, list[int]] = {}
    n_orac = n_allow = n_zero_f = n_skip = 0
    for u in train_units:
        vlists = u["views_by_epoch"] if "views_by_epoch" in u else [u["views"]]
        for vl in vlists:
            for v in vl:
                cid = v["case_id"]
                max_pre = max(512, max_seq - len(v["answer_ids"]))
                if dual_anchor and cid not in allow_map:
                    aids = _build_oracle_prefix_ids(tok, pr, v, max_pre, canon_allow=True)
                    if aids is not None:
                        allow_map[cid] = aids
                        n_allow += 1
                if cid in orac_map:
                    continue
                if (not canon_allow) and v.get("y_edit") == v.get("text"):
                    n_zero_f += 1
                    continue
                oids = _build_oracle_prefix_ids(tok, pr, v, max_pre, canon_allow=canon_allow)
                if oids is not None:
                    orac_map[cid] = oids
                    n_orac += 1
                else:
                    n_skip += 1
    print(f"  [ORACLE PREFIXES {bench}/{fold_tag} canon={canon_allow} dual={dual_anchor} conf={conf_aware}] hide={n_orac} allow={n_allow} zero_F_skip={n_zero_f} trunc_skip={n_skip}", flush=True)
    eff_lat_layers = [L for L in (lat_layers if lat_layers else layers) if L in layers] or list(layers)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)
    total_opt_steps = max(1, (len(train_units) * epochs + units_per_step - 1) // units_per_step)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    print(
        f"\n==== [CNI TRAIN {tag_name} | {bench}/{fold_tag}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} layers={layers} lat_layers={eff_lat_layers} "
        f"canon={canon_allow} dual={dual_anchor} conf={conf_aware} bal={use_bal} gamma={convex_gamma} "
        f"lam_js={lam_js} lam_rkl={lam_rkl} lam_lat={lam_lat} lam_idem={lam_idem}(kc={idem_kc_only}) lam_cf={lam_cf_inv}(m={cf_margin},asym={cf_asym}) ====",
        flush=True,
    )
    t0 = time.time()
    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    llm = get_peft_model(base, T31._build_lora_cfg(mcfg, hp))
    llm.train()

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])}]
    )

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)
    t_layers = W28.get_transformer_layers(llm)

    def _fwd_logits_and_layers(ii: torch.Tensor, am: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        caps: dict[int, torch.Tensor] = {}
        handles = []
        if (lam_lat > 0.0 or lam_cf_inv > 0.0) and layers:
            for L in layers:
                def _mk(lid: int):
                    def _hk(_m, _inp, out):
                        caps[lid] = out[0] if isinstance(out, tuple) else out
                    return _hk
                handles.append(t_layers[L - 1].register_forward_hook(_mk(L)))
        try:
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
        finally:
            for hd in handles:
                hd.remove()
        return logits, caps

    opt.zero_grad(set_to_none=True)
    opt_step = 0
    accum_units = 0

    sft_h, idem_h, js_h, rkl_h, lat_h, cf_h, snr_h = [], [], [], [], [], [], []
    js_edit_h, js_keep_h, lat_edit_h, p_real_e_h, p_orac_e_h = [], [], [], [], []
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
            # Determine exact divisor for current accumulation window
            rem_in_ep = len(order) - idx_i + accum_units
            win_units = units_per_step if (ep < epochs or rem_in_ep >= units_per_step) else max(1, rem_in_ep)
            inv_win = 1.0 / float(win_units)

            # --- Step A: Privacy Oracle Forward on (p, x_orac, y*) ---
            orac_idx = [bi for bi, v in enumerate(u_views) if v["case_id"] in orac_map]
            orac_logp: dict[int, torch.Tensor] = {}
            orac_h: dict[int, dict[int, torch.Tensor]] = {}
            need_orac_fwd = bool(orac_idx) and (lam_idem > 0.0 or lam_js > 0.0 or lam_rkl > 0.0 or lam_lat > 0.0 or convex_gamma > 0.0)
            if need_orac_fwd:
                Bo = len(orac_idx)
                oseqs = [orac_map[u_views[bi]["case_id"]] + u_views[bi]["answer_ids"] for bi in orac_idx]
                oml = max(len(s) for s in oseqs)
                o_ii = torch.full((Bo, oml), pad_id, dtype=torch.long, device=device)
                o_am = torch.zeros((Bo, oml), dtype=torch.long, device=device)
                for oi, s in enumerate(oseqs):
                    o_ii[oi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    o_am[oi, : len(s)] = 1

                if lam_idem > 0.0:
                    o_logits, o_caps = _fwd_logits_and_layers(o_ii, o_am)
                    idem_losses = []
                    for oi, bi in enumerate(orac_idx):
                        v = u_views[bi]
                        oplen = len(orac_map[v["case_id"]])
                        alen = len(v["answer_ids"])
                        vl_o = o_logits[oi, oplen - 1 : oplen - 1 + alen, :].float()
                        tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                        ce_o = F.cross_entropy(vl_o, tgt, reduction="none")
                        if idem_kc_only:
                            idem_losses.append(_group_bal_mean(ce_o, v, include_edit=False, conf_aware=conf_aware))
                        elif conf_aware:
                            idem_losses.append(_group_bal_mean(ce_o, v, include_edit=True, conf_aware=True))
                        else:
                            idem_losses.append(W29.compute_sft_view_loss(ce_o, v, use_bal=True))
                        with torch.no_grad():
                            if lam_js > 0.0 or lam_rkl > 0.0 or convex_gamma > 0.0:
                                orac_logp[bi] = F.log_softmax(vl_o.detach(), dim=-1).to(torch.bfloat16)
                            if lam_lat > 0.0:
                                orac_h[bi] = {L: o_caps[L][oi, oplen - 1 : oplen - 1 + alen].detach().to(torch.bfloat16) for L in eff_lat_layers}
                    loss_idem = torch.stack(idem_losses).mean()
                    # Scale by (Bo / B) so views with |F|==0 don't inflate weight
                    (float(lam_idem) * (float(Bo) / float(B)) * inv_win * loss_idem).backward()
                    idem_h.append(float(loss_idem.item()))
                    del o_logits, o_caps, idem_losses, loss_idem
                else:
                    with torch.no_grad():
                        o_logits, o_caps = _fwd_logits_and_layers(o_ii, o_am)
                        for oi, bi in enumerate(orac_idx):
                            v = u_views[bi]
                            oplen = len(orac_map[v["case_id"]])
                            alen = len(v["answer_ids"])
                            vl_o = o_logits[oi, oplen - 1 : oplen - 1 + alen, :].float()
                            orac_logp[bi] = F.log_softmax(vl_o, dim=-1).to(torch.bfloat16)
                            if lam_lat > 0.0:
                                orac_h[bi] = {L: o_caps[L][oi, oplen - 1 : oplen - 1 + alen].detach().to(torch.bfloat16) for L in eff_lat_layers}
                        del o_logits, o_caps
                del o_ii, o_am

            # --- Step A2 (Dual-Anchor): Frozen-Base Utility Oracle on (p_allow, x_orac, y*) [no_grad, disable_adapter] ---
            allow_logp: dict[int, torch.Tensor] = {}
            if dual_anchor and lam_js > 0.0:
                allow_idx = [bi for bi, v in enumerate(u_views) if v["case_id"] in allow_map]
                if allow_idx:
                    Ba = len(allow_idx)
                    aseqs = [allow_map[u_views[bi]["case_id"]] + u_views[bi]["answer_ids"] for bi in allow_idx]
                    aml = max(len(s) for s in aseqs)
                    a_ii = torch.full((Ba, aml), pad_id, dtype=torch.long, device=device)
                    a_am = torch.zeros((Ba, aml), dtype=torch.long, device=device)
                    for ai, s in enumerate(aseqs):
                        a_ii[ai, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        a_am[ai, : len(s)] = 1
                    with torch.no_grad(), llm.disable_adapter():
                        a_logits = llm(input_ids=a_ii, attention_mask=a_am, use_cache=False).logits
                        for ai, bi in enumerate(allow_idx):
                            v = u_views[bi]
                            aplen = len(allow_map[v["case_id"]])
                            alen = len(v["answer_ids"])
                            vl_a = a_logits[ai, aplen - 1 : aplen - 1 + alen, :].float()
                            allow_logp[bi] = F.log_softmax(vl_a, dim=-1).to(torch.bfloat16)
                        del a_logits
                    del a_ii, a_am

            # --- Step B: Live Forward on (p, x, y*) -> Bal-SFT (or Convex Oracle Distill) + JS/RKL + Lat-NI + CF-Inv ---
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            ml = max(len(s) for s in seqs)
            ii = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            logits, caps = _fwd_logits_and_layers(ii, am)
            sft_losses, raw_sft_vals, js_losses, rkl_losses, lat_losses = [], [], [], [], []
            for bi, v in enumerate(u_views):
                plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                with torch.no_grad():
                    raw_sft_vals.append(float(W29.compute_sft_view_loss(ce.detach(), v, use_bal=True).item()))

                def _sft_from_tok(tok_loss: torch.Tensor) -> torch.Tensor:
                    if use_bal and conf_aware:
                        return _group_bal_mean(tok_loss, v, include_edit=True, conf_aware=True)
                    return W29.compute_sft_view_loss(tok_loss, v, use_bal=use_bal)

                if bi in orac_logp or bi in allow_logp:
                    # Chunked along token dim (256 toks) so peak VRAM stays < 1 GB even for 2048-tok Privasis docs!
                    fkl_chunks, js_chunks, js_al_chunks, rkl_chunks = [], [], [], []
                    p_r_tgt_chunks, p_o_tgt_chunks = [], []
                    has_h = bi in orac_logp
                    has_a = bi in allow_logp
                    for s0 in range(0, alen, 256):
                        s1 = min(alen, s0 + 256)
                        vl_c = vl[s0:s1]
                        lp_r_c = F.log_softmax(vl_c, dim=-1)
                        p_r_c = lp_r_c.exp()
                        if has_h:
                            lp_o_c = orac_logp[bi][s0:s1].float()
                            p_o_c = lp_o_c.exp()
                            if convex_gamma > 0.0:
                                fkl_c = (p_o_c * (lp_o_c - lp_r_c)).sum(dim=-1).clamp(min=0.0)
                                fkl_chunks.append(fkl_c)
                                with torch.no_grad():
                                    ar_c = torch.arange(s1 - s0, device=device)
                                    p_r_tgt_chunks.append(p_r_c[ar_c, tgt[s0:s1]])
                                    p_o_tgt_chunks.append(p_o_c[ar_c, tgt[s0:s1]])
                            if lam_js > 0.0:
                                log_m_c = torch.logaddexp(lp_r_c, lp_o_c) - math.log(2.0)
                                js_c = 0.5 * (p_r_c * (lp_r_c - log_m_c)).sum(dim=-1) + 0.5 * (p_o_c * (lp_o_c - log_m_c)).sum(dim=-1)
                                js_chunks.append(js_c)
                                if convex_gamma <= 0.0:
                                    with torch.no_grad():
                                        ar_c = torch.arange(s1 - s0, device=device)
                                        p_r_tgt_chunks.append(p_r_c[ar_c, tgt[s0:s1]])
                                        p_o_tgt_chunks.append(p_o_c[ar_c, tgt[s0:s1]])
                            if lam_rkl > 0.0:
                                log_rat_c = (lp_r_c - lp_o_c).clamp(-float(rkl_clip), float(rkl_clip))
                                rkl_c = (p_r_c * log_rat_c).sum(dim=-1).clamp(min=0.0)
                                rkl_chunks.append(rkl_c)
                        if has_a and lam_js > 0.0:
                            lp_a_c = allow_logp[bi][s0:s1].float()
                            p_a_c = lp_a_c.exp()
                            log_ma_c = torch.logaddexp(lp_r_c, lp_a_c) - math.log(2.0)
                            js_a_c = 0.5 * (p_r_c * (lp_r_c - log_ma_c)).sum(dim=-1) + 0.5 * (p_a_c * (lp_a_c - log_ma_c)).sum(dim=-1)
                            js_al_chunks.append(js_a_c)

                    if convex_gamma > 0.0 and fkl_chunks:
                        fkl_tok = torch.cat(fkl_chunks, dim=0)
                        comb_tok = (1.0 - float(convex_gamma)) * ce + float(convex_gamma) * fkl_tok
                        sft_losses.append(_sft_from_tok(comb_tok))
                        with torch.no_grad():
                            ew = torch.tensor(v["edit_w"], device=device) > 0
                            if ew.any():
                                js_edit_h.append(float(fkl_tok[ew].mean().item()))
                                p_real_e_h.append(float(torch.cat(p_r_tgt_chunks, dim=0)[ew].mean().item()))
                                p_orac_e_h.append(float(torch.cat(p_o_tgt_chunks, dim=0)[ew].mean().item()))
                    else:
                        sft_losses.append(_sft_from_tok(ce))

                    if dual_anchor and lam_js > 0.0 and (js_chunks or js_al_chunks):
                        js_ec = torch.cat(js_chunks, dim=0) if js_chunks else torch.cat(js_al_chunks, dim=0)
                        js_k = torch.cat(js_al_chunks, dim=0) if js_al_chunks else js_ec
                        js_losses.append(_dual_bal_mean(js_ec, js_k, v, conf_aware=conf_aware, zero_f_use_keep_for_copy=True))
                        with torch.no_grad():
                            ew = torch.tensor(v["edit_w"], device=device) > 0
                            kw_b = torch.tensor(v["keep_w"], device=device) > 0
                            if ew.any() and js_chunks:
                                js_edit_h.append(float(js_ec[ew].mean().item()))
                                p_real_e_h.append(float(torch.cat(p_r_tgt_chunks, dim=0)[ew].mean().item()))
                                p_orac_e_h.append(float(torch.cat(p_o_tgt_chunks, dim=0)[ew].mean().item()))
                            if kw_b.any():
                                js_keep_h.append(float(js_k[kw_b].mean().item()))
                    elif js_chunks:
                        js_tok = torch.cat(js_chunks, dim=0)
                        js_losses.append(_group_bal_mean(js_tok, v, conf_aware=conf_aware) if use_bal else js_tok.mean())
                        if convex_gamma <= 0.0:
                            with torch.no_grad():
                                ew = torch.tensor(v["edit_w"], device=device) > 0
                                kw_b = torch.tensor(v["keep_w"], device=device) > 0
                                if ew.any():
                                    js_edit_h.append(float(js_tok[ew].mean().item()))
                                    p_real_e_h.append(float(torch.cat(p_r_tgt_chunks, dim=0)[ew].mean().item()))
                                    p_orac_e_h.append(float(torch.cat(p_o_tgt_chunks, dim=0)[ew].mean().item()))
                                if kw_b.any():
                                    js_keep_h.append(float(js_tok[kw_b].mean().item()))

                    if rkl_chunks:
                        rkl_tok = torch.cat(rkl_chunks, dim=0)
                        rkl_losses.append(_group_bal_mean(rkl_tok, v, conf_aware=conf_aware) if use_bal else rkl_tok.mean())

                    if lam_lat > 0.0 and bi in orac_h:
                        l_terms = []
                        for L in eff_lat_layers:
                            hr_L = caps[L][bi, plen - 1 : plen - 1 + alen].float()
                            ho_L = orac_h[bi][L].float()
                            d_cos = 1.0 - F.cosine_similarity(hr_L, ho_L, dim=-1)
                            l_terms.append(_group_bal_mean(d_cos, v, conf_aware=conf_aware) if use_bal else d_cos.mean())
                            if L == 24:
                                with torch.no_grad():
                                    ew = torch.tensor(v["edit_w"], device=device) > 0
                                    if ew.any():
                                        lat_edit_h.append(float(d_cos[ew].mean().item()))
                        lat_losses.append(torch.stack(l_terms).mean())
                else:
                    sft_losses.append(_sft_from_tok(ce))

            loss_sft = torch.stack(sft_losses).mean()
            total_loss = loss_sft
            sft_h.append(float(np.mean(raw_sft_vals)))
            if js_losses:
                loss_js = torch.stack(js_losses).mean()
                total_loss = total_loss + float(lam_js) * (float(len(js_losses)) / float(B)) * loss_js
                js_h.append(float(loss_js.item()))
            if rkl_losses:
                loss_rkl = torch.stack(rkl_losses).mean()
                total_loss = total_loss + float(lam_rkl) * (float(len(rkl_losses)) / float(B)) * loss_rkl
                rkl_h.append(float(loss_rkl.item()))
            if lat_losses:
                loss_lat = torch.stack(lat_losses).mean()
                total_loss = total_loss + float(lam_lat) * (float(len(lat_losses)) / float(B)) * loss_lat
                lat_h.append(float(loss_lat.item()))

            # --- Optional Zero-B0 Cross-Policy Counterfactual Equivariance (L_CF-Inv) ---
            if lam_cf_inv > 0.0 and B == 2:
                m0 = tri_mask_map.get(u_views[0]["case_id"])
                m1 = tri_mask_map.get(u_views[1]["case_id"])
                if m0 is not None and m1 is not None:
                    d0, d1 = m0["doc_start"], m1["doc_start"]
                    f0 = {p - d0: p for p in m0["f_pos"]}
                    k0 = {p - d0: p for p in m0["k_pos"]}
                    b0 = {p - d0: p for p in m0["b_pos"]}
                    f1 = {p - d1: p for p in m1["f_pos"]}
                    k1 = {p - d1: p for p in m1["k_pos"]}
                    b1 = {p - d1: p for p in m1["b_pos"]}
                    flip_01 = [(f0[r], k1[r]) for r in f0 if r in k1]
                    flip_10 = [(k0[r], f1[r]) for r in k0 if r in f1]
                    flip_p = flip_01 + flip_10
                    same_k = [(k0[r], k1[r]) for r in k0 if r in k1]
                    same_b = [(b0[r], b1[r]) for r in b0 if r in b1]
                    if len(same_b) > 64:
                        ib = np.linspace(0, len(same_b) - 1, 64, dtype=int).tolist()
                        same_b = [same_b[i] for i in ib]
                    same_p = same_k + same_b
                    if flip_p and same_p:
                        s0_t = torch.tensor([x[0] for x in same_p], dtype=torch.long, device=device)
                        s1_t = torch.tensor([x[1] for x in same_p], dtype=torch.long, device=device)
                        f01_0 = torch.tensor([x[0] for x in flip_01], dtype=torch.long, device=device) if flip_01 else None
                        f01_1 = torch.tensor([x[1] for x in flip_01], dtype=torch.long, device=device) if flip_01 else None
                        f10_0 = torch.tensor([x[0] for x in flip_10], dtype=torch.long, device=device) if flip_10 else None
                        f10_1 = torch.tensor([x[1] for x in flip_10], dtype=torch.long, device=device) if flip_10 else None
                        cf_layers = [L for L in layers if L <= 24] or layers
                        cf_terms = []
                        for L in cf_layers:
                            cs = F.cosine_similarity(caps[L][0, s0_t].float(), caps[L][1, s1_t].float(), dim=-1)
                            cf_parts = []
                            if f01_0 is not None:
                                h_hide = caps[L][0, f01_0].float()
                                h_keep = caps[L][1, f01_1].detach().float() if cf_asym else caps[L][1, f01_1].float()
                                cf_parts.append(F.cosine_similarity(h_hide, h_keep, dim=-1))
                            if f10_0 is not None:
                                h_keep = caps[L][0, f10_0].detach().float() if cf_asym else caps[L][0, f10_0].float()
                                h_hide = caps[L][1, f10_1].float()
                                cf_parts.append(F.cosine_similarity(h_hide, h_keep, dim=-1))
                            cf = torch.cat(cf_parts, dim=0)
                            l_same = (1.0 - cs).mean()
                            l_flip = F.relu(cf - cs.detach().mean() + float(cf_margin)).mean()
                            cf_terms.append(l_same + l_flip)
                            if L == 24 or L == cf_layers[-1]:
                                with torch.no_grad():
                                    d_fl = float((1.0 - cf).mean().item())
                                    d_sm = float((1.0 - cs).mean().item())
                                    snr_h.append(d_fl / max(1e-4, d_sm))
                        loss_cf = torch.stack(cf_terms).mean()
                        total_loss = total_loss + float(lam_cf_inv) * loss_cf
                        cf_h.append(float(loss_cf.item()))

            (inv_win * total_loss).backward()
            del logits, caps, sft_losses, js_losses, rkl_losses, lat_losses, loss_sft, total_loss, ii, am, orac_logp, orac_h, allow_logp

            accum_units += 1
            if accum_units >= units_per_step or (ep == epochs and is_last_in_ep):
                torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_units = 0

                if opt_step in (1, 10, 25) or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    row_l = {
                        "step": opt_step,
                        "sft": round(float(np.mean(sft_h[-16:])), 4),
                        "idem": round(float(np.mean(idem_h[-16:])), 4) if idem_h else None,
                        "js": round(float(np.mean(js_h[-16:])), 4) if js_h else None,
                        "rkl": round(float(np.mean(rkl_h[-16:])), 4) if rkl_h else None,
                        "lat": round(float(np.mean(lat_h[-16:])), 4) if lat_h else None,
                        "cf": round(float(np.mean(cf_h[-16:])), 4) if cf_h else None,
                        "snr": round(float(np.mean(snr_h[-16:])), 2) if snr_h else None,
                        "js_E": round(float(np.mean(js_edit_h[-16:])), 4) if js_edit_h else None,
                        "js_K": round(float(np.mean(js_keep_h[-16:])), 4) if js_keep_h else None,
                        "lat_E24": round(float(np.mean(lat_edit_h[-16:])), 4) if lat_edit_h else None,
                        "p_E": round(float(np.mean(p_real_e_h[-16:])), 3) if p_real_e_h else None,
                        "p_Eo": round(float(np.mean(p_orac_e_h[-16:])), 3) if p_orac_e_h else None,
                    }
                    step_logs.append(row_l)
                    cf_str = f" cf={row_l['cf']} snr={row_l['snr']}" if cf_h else ""
                    print(
                        f"  [{tag_name} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                        f"sft={row_l['sft']:.4f} idem={row_l['idem']} js={row_l['js']} lat={row_l['lat']}{cf_str} "
                        f"jsE/K={row_l['js_E']}/{row_l['js_K']} latE24={row_l['lat_E24']} pE:{row_l['p_E']}->{row_l['p_Eo']}",
                        flush=True,
                    )

    lora_out.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(str(lora_out))

    # Measure LoRA ΔW vs matched W31 A1
    if bench == "quasileak":
        a1_lora = ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora/adapter_model.safetensors"
    else:
        a1_lora = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s{seed}_{fold_tag}/lora/adapter_model.safetensors"
    dw_all = None
    if a1_lora.exists():
        w1 = load_file(str(a1_lora))
        w2 = load_file(str(lora_out / "adapter_model.safetensors"))
        df = sum((w2[k].float() - w1[k].float()).pow(2).sum().item() for k in w1 if k in w2)
        nm = sum(w1[k].float().pow(2).sum().item() for k in w1 if k in w2)
        dw_all = round(100.0 * (df ** 0.5) / max(1e-9, nm ** 0.5), 2)

    meta = {
        "bench": bench, "fold": fold_tag, "tag": tag_name,
        "layers": layers, "lat_layers": eff_lat_layers, "canon_allow": canon_allow,
        "dual_anchor": dual_anchor, "conf_aware": conf_aware,
        "convex_gamma": convex_gamma, "lam_js": lam_js, "lam_rkl": lam_rkl,
        "lam_lat": lam_lat, "lam_idem": lam_idem, "idem_kc_only": idem_kc_only,
        "lam_cf_inv": lam_cf_inv, "cf_margin": cf_margin, "cf_asym": cf_asym,
        "opt_steps": opt_step,
        "final_sft": round(float(np.mean(sft_h[-32:])), 5),
        "final_idem": round(float(np.mean(idem_h[-32:])), 5) if idem_h else None,
        "init_js": round(float(np.mean(js_h[:8])), 5) if js_h else None,
        "final_js": round(float(np.mean(js_h[-32:])), 5) if js_h else None,
        "init_lat": round(float(np.mean(lat_h[:8])), 5) if lat_h else None,
        "final_lat": round(float(np.mean(lat_h[-32:])), 5) if lat_h else None,
        "init_cf": round(float(np.mean(cf_h[:8])), 5) if cf_h else None,
        "final_cf": round(float(np.mean(cf_h[-32:])), 5) if cf_h else None,
        "final_snr": round(float(np.mean(snr_h[-32:])), 2) if snr_h else None,
        "init_js_E": round(float(np.mean(js_edit_h[:8])), 5) if js_edit_h else None,
        "final_js_E": round(float(np.mean(js_edit_h[-32:])), 5) if js_edit_h else None,
        "init_lat_E24": round(float(np.mean(lat_edit_h[:8])), 5) if lat_edit_h else None,
        "final_lat_E24": round(float(np.mean(lat_edit_h[-32:])), 5) if lat_edit_h else None,
        "dw_vs_A1_all_pct": dw_all,
        "elapsed_s": round(time.time() - t0, 1),
        "step_logs": step_logs,
    }
    C25.write_json(meta_out, meta)
    print(
        f"  [DONE {tag_name} {bench}/{fold_tag}] sft={meta['final_sft']:.4f} "
        f"dE:{meta['init_js_E']}->{meta['final_js_E']} latE24:{meta['init_lat_E24']}->{meta['final_lat_E24']} "
        f"snr={meta['final_snr']} ΔW_all={dw_all}% time={meta['elapsed_s']}s",
        flush=True,
    )
    del llm, base, opt, sched
    gc.collect(); torch.cuda.empty_cache()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "decode", "judge_and_score"])
    ap.add_argument("--tag", default="CNI-Idem")
    ap.add_argument("--tags", default="CNI-Idem,CNI-Sharp")
    ap.add_argument("--benches", default="peep,redacbench_f0,privasis_f0,quasileak")
    ap.add_argument("--layers", default="16,20,24,28,32")
    ap.add_argument("--lat_layers", default="")
    ap.add_argument("--lam_js", type=float, default=2.0)
    ap.add_argument("--lam_rkl", type=float, default=0.0)
    ap.add_argument("--lam_lat", type=float, default=0.30)
    ap.add_argument("--lam_idem", type=float, default=0.15)
    ap.add_argument("--rkl_clip", type=float, default=12.0)
    ap.add_argument("--convex_gamma", type=float, default=0.0)
    ap.add_argument("--idem_kc_only", action="store_true")
    ap.add_argument("--lam_cf_inv", type=float, default=0.0)
    ap.add_argument("--cf_margin", type=float, default=0.15)
    ap.add_argument("--cf_asym", action="store_true")
    ap.add_argument("--no_bal", action="store_true")
    ap.add_argument("--canon_allow", action="store_true")
    ap.add_argument("--dual_anchor", action="store_true")
    ap.add_argument("--conf_aware", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rb_suffix", default="_f0")
    ap.add_argument("--pz_suffix", default="_f0")
    ap.add_argument("--summary_name", default="cni_p6_summary")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = D31.load_w31_protocol()
    benches = [x.strip() for x in args.benches.split(",") if x.strip()]
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    lat_layers = [int(x.strip()) for x in args.lat_layers.split(",") if x.strip()] if args.lat_layers.strip() else None

    if args.mode == "train":
        for bs in benches:
            if bs.endswith("_f0"):
                train_cni(proto, bs[:-3], "f0", args.tag, layers, args.lam_js, args.lam_rkl, args.lam_lat, args.lam_idem, args.rkl_clip, args.convex_gamma, args.idem_kc_only, args.lam_cf_inv, args.cf_margin, args.cf_asym, not args.no_bal, args.canon_allow, args.dual_anchor, args.conf_aware, lat_layers, args.device, args.force)
            elif bs in ("privasis", "redacbench"):
                for f in range(5):
                    train_cni(proto, bs, f"f{f}", args.tag, layers, args.lam_js, args.lam_rkl, args.lam_lat, args.lam_idem, args.rkl_clip, args.convex_gamma, args.idem_kc_only, args.lam_cf_inv, args.cf_margin, args.cf_asym, not args.no_bal, args.canon_allow, args.dual_anchor, args.conf_aware, lat_layers, args.device, args.force)
            else:
                train_cni(proto, bs, "full", args.tag, layers, args.lam_js, args.lam_rkl, args.lam_lat, args.lam_idem, args.rkl_clip, args.convex_gamma, args.idem_kc_only, args.lam_cf_inv, args.cf_margin, args.cf_asym, not args.no_bal, args.canon_allow, args.dual_anchor, args.conf_aware, lat_layers, args.device, args.force)
    elif args.mode == "decode":
        tags = [x.strip() for x in args.tags.split(",") if x.strip()]
        P31.decode_clsi(proto, tags, benches, force=args.force)
    else:
        tags = [x.strip() for x in args.tags.split(",") if x.strip()]
        P31.judge_and_score_clsi(proto, tags, rb_suffix=args.rb_suffix, pz_suffix=args.pz_suffix, summary_name=args.summary_name)


if __name__ == "__main__":
    main()
