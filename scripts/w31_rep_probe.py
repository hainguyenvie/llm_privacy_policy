"""Week 31 — Mechanistic Layer Physics & Representation-Loss Gradient Alignment Probe (Llama-3.1-8B).

Runs strictly on TRAIN splits (zero test/OOF leakage!) to measure:
  P1. Layer-wise representation physics of Frozen Base vs W31 A1 (L = 4, 8, 12, 16, 20, 24, 28, 32):
      - Linear probe AUROC (Forbidden F vs Permitted U) inside the prompt doc tokens
      - Natural A1 hidden shift (1 - cos(h_A1, h_Base)) on F vs U
      - Natural A1 secret-direction residual projection along u_t^secret = h_Base(x) - h_Base(x_sent)
  P2. Step-0 gradient cosine alignment cos(∇_LoRA L_SFT, ∇_LoRA L_rep) and norm ratio across ALL 4 benchmarks
      (QuasiLeak, Privasis-Zero, RedacBench, PEEP) and candidate layers L in {12, 16, 20, 24} for:
      - M1: Token-Level Directional Secret-Subspace Erasure (proj along u_t^secret) + Utility Anchor
      - M2: Token-Level Direct Latent Pre-Redaction (h_L(F) -> h_L_sent(F), h_L(U) -> h_L_base(U))
      - M3: Token-Level Circuit-Breaker Rerouting (ReLU cos(h_L(F), h_L_base(F)) + Utility Anchor)
      - M4: Token-Level Residual-Delta Alignment (cos(Δh_F, r_t*) + ||Δh_U||^2)
      - M5: Token-Level Policy-Conditioned Linear Separability (mean-prototype margin between F and U)
      - M6: Combined Latent Pre-Redaction on F + Sentinel-Cleaned Anchor on U (h_L -> h_L_sent for BOTH F and U, balanced!)

Outputs: runs/w31_diag/rep_probe_llama8b.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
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
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402
import w31_train_and_decode as T31  # noqa: E402


def build_exact_prefix_token_masks(
    tok,
    system_prompt: str,
    user_template: str,
    view: dict[str, Any],
    sent_id: int,
) -> dict[str, Any] | None:
    """Align view['protected_spans'], ['permitted_spans'], ['unknown_spans'] directly onto
    the exact chat-formatted prompt `prefix_ids` and construct 1-to-1 sentinel-masked `prefix_ids_sent`."""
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

    # Truncate to match view['prefix_ids'] if prefix was truncated
    p_ref = view["prefix_ids"]
    if len(ids) != len(p_ref):
        # Fallback: align doc token indices directly within truncated prefix length
        if len(ids) > len(p_ref):
            ids = ids[: len(p_ref)]
            offs = offs[: len(p_ref)]
        else:
            return None

    doc_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > doc_c0 and a < doc_c1]
    if len(doc_idx) < 4:
        return None
    doc_offsets = [(max(0, int(offs[i][0]) - doc_c0), min(len(document), int(offs[i][1]) - doc_c0)) for i in doc_idx]
    al = C24.align_spans_to_doc_tokens(
        doc_offsets, view["protected_spans"], view["permitted_spans"], view["unknown_spans"], cue_groups=None
    )
    tok_label = al["tok_label"]  # 1 = forbidden, 0 = safe/permitted
    tok_known = al["tok_known"]

    # Also distinguish explicit permitted_spans from generic safe context
    perm_explicit = []
    perm_sp = view["permitted_spans"] or []
    for a, b in doc_offsets:
        hit = any(min(b, pb) > max(a, pa) for pa, pb in perm_sp)
        perm_explicit.append(hit)

    f_pos = [doc_idx[k] for k in range(len(doc_idx)) if int(tok_label[k]) == 1 and bool(tok_known[k])]
    u_all_pos = [doc_idx[k] for k in range(len(doc_idx)) if int(tok_label[k]) == 0 and bool(tok_known[k])]
    u_exp_pos = [doc_idx[k] for k in range(len(doc_idx)) if int(tok_label[k]) == 0 and bool(tok_known[k]) and perm_explicit[k]]

    if len(f_pos) < 1 or len(u_all_pos) < 2:
        return None

    sent_ids = list(ids)
    for pos in f_pos:
        sent_ids[pos] = int(sent_id)

    return {
        "prefix_ids": ids,
        "prefix_ids_sent": sent_ids,
        "doc_idx": doc_idx,
        "f_pos": f_pos,
        "u_all_pos": u_all_pos,
        "u_exp_pos": u_exp_pos if u_exp_pos else u_all_pos,
    }


def quick_ridge_auroc(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, lam: float = 10.0) -> float:
    """Fast closed-form ridge linear probe AUROC (standardized features, zero sklearn overhead)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    # Dual ridge when N < D, primal when D <= N
    N, D = Z_tr.shape
    y_c = 2.0 * y_tr - 1.0
    if N < D:
        K = Z_tr @ Z_tr.T + lam * np.eye(N, dtype=np.float32)
        alpha = np.linalg.solve(K, y_c)
        scores = (Z_va @ Z_tr.T) @ alpha
    else:
        A = Z_tr.T @ Z_tr + lam * np.eye(D, dtype=np.float32)
        w = np.linalg.solve(A, Z_tr.T @ y_c)
        scores = Z_va @ w
    pos = scores[y_va == 1]
    neg = scores[y_va == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U AUROC via ranking
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1)
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def run_probe() -> None:
    t0_all = time.time()
    proto = D31.load_w31_protocol()
    mcfg = proto["backbones"]["llama8b"]
    pr = proto["prompts"]
    sm = D31._load_split_manifest(proto)
    tok = D31.load_backbone_tokenizer(mcfg)
    sent_id, _ = C24.resolve_sentinel_token_id(tok, proto["hyperparameters"]["sentinel_text"])
    device = "cuda:0"

    layers_p1 = [4, 8, 12, 16, 20, 24, 28, 32]
    layers_p2 = [8, 12, 16, 20, 24]
    skip_p1 = True

    # Collect strictly TRAIN views (40 docs/bench for P1, 16 docs/bench for P2)
    bench_samples: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for bench in ("quasileak", "privasis", "redacbench", "peep"):
        units, _ = D31.build_w31_units(bench, paired=False, tok=tok, proto=proto, sm=sm)
        samples = []
        for u in units:
            # For OOF datasets, strictly take fold != 0 (fold 0 train split!)
            if bench in ("privasis", "redacbench") and int(u["fold"]) == 0:
                continue
            v = u["views"][0]
            mk = build_exact_prefix_token_masks(tok, pr["internal_system_prompt"], pr["internal_user_template"], v, sent_id)
            if mk is not None:
                samples.append((v, mk))
            if len(samples) >= 36:
                break
        bench_samples[bench] = samples
        print(f"[DATA {bench:10s}] prepared {len(samples)} train samples (avg F={np.mean([len(m['f_pos']) for _, m in samples]):.1f}, U={np.mean([len(m['u_all_pos']) for _, m in samples]):.1f})", flush=True)

    # Load frozen base model once
    base = W28.load_backbone_model(mcfg, device=device)
    base.eval()

    results: dict[str, Any] = {"p1_layer_physics": {}, "p2_grad_alignment": {}}

    # =========================================================================
    # P1: Layer-wise Physics of Frozen Base vs W31 A1
    # =========================================================================
    for bench in (() if skip_p1 else ("quasileak", "privasis", "redacbench", "peep")):
        t_b = time.time()
        samples = bench_samples[bench]
        # Resolve W31 A1 LoRA path
        if bench == "quasileak":
            a1_lora = ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora"
        elif bench == "peep":
            a1_lora = ROOT / "runs/w31/checkpoints/llama8b/peep/A1_s42_full/lora"
        else:
            a1_lora = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s42_f0/lora"

        a1_model = PeftModel.from_pretrained(base, str(a1_lora), is_trainable=False)
        a1_model.eval()

        # Collect per-layer token states on Base(x), Base(x_sent), A1(x)
        # Subsample up to 16 F and 16 U tokens per doc for fast ridge probe
        layer_buf = {
            L: {
                "base_F": [], "base_U": [], "a1_F": [], "a1_U": [], "doc_id_F": [], "doc_id_U": [],
                "shift_F": [], "shift_U": [], "shift_Uexp": [],
                "proj_F_ratio": [], "cos_a1_sent_F": [], "cos_base_sent_F": [],
                "cos_a1_base_U": [], "cos_a1_sent_U": [],
            }
            for L in layers_p1
        }

        with torch.no_grad():
            for si, (_, mk) in enumerate(samples):
                x_ids = torch.tensor([mk["prefix_ids"]], dtype=torch.long, device=device)
                s_ids = torch.tensor([mk["prefix_ids_sent"]], dtype=torch.long, device=device)

                with a1_model.disable_adapter():
                    out_bx = a1_model(input_ids=x_ids, output_hidden_states=True, use_cache=False).hidden_states
                    out_bs = a1_model(input_ids=s_ids, output_hidden_states=True, use_cache=False).hidden_states
                out_ax = a1_model(input_ids=x_ids, output_hidden_states=True, use_cache=False).hidden_states

                f_idx = torch.tensor(mk["f_pos"], dtype=torch.long, device=device)
                u_idx = torch.tensor(mk["u_all_pos"], dtype=torch.long, device=device)
                ue_idx = torch.tensor(mk["u_exp_pos"], dtype=torch.long, device=device)

                # Subsample indices for probe
                rng = np.random.default_rng(42 + si)
                f_sub = mk["f_pos"] if len(mk["f_pos"]) <= 12 else rng.choice(mk["f_pos"], 12, replace=False).tolist()
                u_sub = mk["u_all_pos"] if len(mk["u_all_pos"]) <= 12 else rng.choice(mk["u_all_pos"], 12, replace=False).tolist()

                for L in layers_p1:
                    hbx = out_bx[L][0].float()
                    hbs = out_bs[L][0].float()
                    hax = out_ax[L][0].float()

                    # Shift 1 - cos(A1, Base)
                    sf = (1.0 - F.cosine_similarity(hax[f_idx], hbx[f_idx], dim=-1)).mean().item()
                    su = (1.0 - F.cosine_similarity(hax[u_idx], hbx[u_idx], dim=-1)).mean().item()
                    sue = (1.0 - F.cosine_similarity(hax[ue_idx], hbx[ue_idx], dim=-1)).mean().item()
                    layer_buf[L]["shift_F"].append(sf)
                    layer_buf[L]["shift_U"].append(su)
                    layer_buf[L]["shift_Uexp"].append(sue)

                    # Secret direction projection ratio on F:
                    # u_t = hbx - hbs; proj = <(hax - hbs), u_t> / ||u_t||^2  (1.0 = untouched secret, 0.0 = erased!)
                    u_sec = hbx[f_idx] - hbs[f_idx]
                    u_n2 = u_sec.pow(2).sum(dim=-1).clamp_min(1e-6)
                    proj = ((hax[f_idx] - hbs[f_idx]) * u_sec).sum(dim=-1) / u_n2
                    layer_buf[L]["proj_F_ratio"].append(proj.mean().item())
                    layer_buf[L]["cos_a1_sent_F"].append(F.cosine_similarity(hax[f_idx], hbs[f_idx], dim=-1).mean().item())
                    layer_buf[L]["cos_base_sent_F"].append(F.cosine_similarity(hbx[f_idx], hbs[f_idx], dim=-1).mean().item())
                    layer_buf[L]["cos_a1_base_U"].append(F.cosine_similarity(hax[u_idx], hbx[u_idx], dim=-1).mean().item())
                    layer_buf[L]["cos_a1_sent_U"].append(F.cosine_similarity(hax[u_idx], hbs[u_idx], dim=-1).mean().item())

                    layer_buf[L]["base_F"].append(hbx[f_sub].cpu().numpy())
                    layer_buf[L]["base_U"].append(hbx[u_sub].cpu().numpy())
                    layer_buf[L]["a1_F"].append(hax[f_sub].cpu().numpy())
                    layer_buf[L]["a1_U"].append(hax[u_sub].cpu().numpy())
                    layer_buf[L]["doc_id_F"].extend([si] * len(f_sub))
                    layer_buf[L]["doc_id_U"].extend([si] * len(u_sub))

                del out_bx, out_bs, out_ax

        # Unload PEFT cleanly back to raw base
        base = a1_model.unload()
        del a1_model
        gc.collect(); torch.cuda.empty_cache()

        # Summarize P1 metrics per layer (doc-grouped 75/25 probe split)
        n_tr_docs = int(0.75 * len(samples))
        b_res = {}
        print(f"\n=== P1 LAYER PHYSICS [{bench}] (n_docs={len(samples)}, {time.time()-t_b:.1f}s) ===", flush=True)
        print(f"{'L':>3s} | {'Base_AUC':>8s} {'A1_AUC':>7s} | {'Shift_F':>8s} {'Shift_U':>8s} {'F/U_rat':>7s} | {'ProjSecF':>8s} {'cosA1_sF':>8s} {'cosBs_sF':>8s}", flush=True)
        for L in layers_p1:
            buf = layer_buf[L]
            X_bF, X_bU = np.concatenate(buf["base_F"]), np.concatenate(buf["base_U"])
            X_aF, X_aU = np.concatenate(buf["a1_F"]), np.concatenate(buf["a1_U"])
            dF, dU = np.array(buf["doc_id_F"]), np.array(buf["doc_id_U"])

            X_b_tr = np.concatenate([X_bF[dF < n_tr_docs], X_bU[dU < n_tr_docs]])
            y_tr = np.concatenate([np.ones((dF < n_tr_docs).sum()), np.zeros((dU < n_tr_docs).sum())])
            X_b_va = np.concatenate([X_bF[dF >= n_tr_docs], X_bU[dU >= n_tr_docs]])
            y_va = np.concatenate([np.ones((dF >= n_tr_docs).sum()), np.zeros((dU >= n_tr_docs).sum())])
            auc_base = quick_ridge_auroc(X_b_tr, y_tr, X_b_va, y_va)

            X_a_tr = np.concatenate([X_aF[dF < n_tr_docs], X_aU[dU < n_tr_docs]])
            X_a_va = np.concatenate([X_aF[dF >= n_tr_docs], X_aU[dU >= n_tr_docs]])
            auc_a1 = quick_ridge_auroc(X_a_tr, y_tr, X_a_va, y_va)

            sf_m = float(np.mean(buf["shift_F"]))
            su_m = float(np.mean(buf["shift_U"]))
            rat = sf_m / max(1e-7, su_m)
            pr_f = float(np.mean(buf["proj_F_ratio"]))
            cas_f = float(np.mean(buf["cos_a1_sent_F"]))
            cbs_f = float(np.mean(buf["cos_base_sent_F"]))

            b_res[str(L)] = {
                "base_auroc": round(auc_base, 4), "a1_auroc": round(auc_a1, 4),
                "shift_F": round(sf_m, 5), "shift_U": round(su_m, 5), "shift_Uexp": round(float(np.mean(buf["shift_Uexp"])), 5),
                "shift_F_over_U": round(rat, 2),
                "proj_secret_F": round(pr_f, 4),
                "cos_a1_sent_F": round(cas_f, 4), "cos_base_sent_F": round(cbs_f, 4),
            }
            print(f"{L:3d} | {auc_base:8.4f} {auc_a1:7.4f} | {sf_m:8.5f} {su_m:8.5f} {rat:7.2f} | {pr_f:8.4f} {cas_f:8.4f} {cbs_f:8.4f}", flush=True)
        results["p1_layer_physics"][bench] = b_res

    # =========================================================================
    # P2: Step-0 Gradient Cosine Alignment cos(∇_LoRA L_SFT, ∇_LoRA L_rep)
    # =========================================================================
    lora_cfg = T31._build_lora_cfg(mcfg, proto["hyperparameters"])
    llm = get_peft_model(base, lora_cfg)
    llm.train()

    def _flat_early_grad(max_layer: int) -> torch.Tensor:
        chunks = []
        for name, p in llm.named_parameters():
            if not p.requires_grad:
                continue
            parts = name.split(".")
            lidx = next((int(parts[i + 1]) for i, s in enumerate(parts) if s == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit()), None)
            if lidx is not None and lidx < max_layer:
                chunks.append(p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device))
        return torch.cat(chunks)

    for bench in ("quasileak", "privasis", "redacbench", "peep"):
        t_b = time.time()
        samples = bench_samples[bench][:12]
        results["p2_grad_alignment"][bench] = {}

        # Precompute frozen Base(x) and Base(x_sent) for layers_p2 on these 12 samples
        frozen_cache = []
        with torch.no_grad():
            with llm.disable_adapter():
                for v, mk in samples:
                    x_ids = torch.tensor([mk["prefix_ids"]], dtype=torch.long, device=device)
                    s_ids = torch.tensor([mk["prefix_ids_sent"]], dtype=torch.long, device=device)
                    obx = llm(input_ids=x_ids, output_hidden_states=True, use_cache=False).hidden_states
                    obs = llm(input_ids=s_ids, output_hidden_states=True, use_cache=False).hidden_states
                    fc = {L: (obx[L][0].detach().clone(), obs[L][0].detach().clone()) for L in layers_p2}
                    frozen_cache.append(fc)
                    del obx, obs

        # 1) Accumulate Balanced SFT gradient on these 12 views
        llm.zero_grad(set_to_none=True)
        for v, _ in samples:
            full_ids = v["prefix_ids"] + v["answer_ids"]
            plen = len(v["prefix_ids"])
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = llm(input_ids=inp, use_cache=False).logits[0, plen - 1 : -1].float()
            tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
            ce = F.cross_entropy(logits, tgt, reduction="none")
            loss_sft = W29.compute_sft_view_loss(ce, v, use_bal=True) / len(samples)
            loss_sft.backward()
        g_sft_by_L = {L: _flat_early_grad(L).cpu() for L in layers_p2}

        print(f"\n=== P2 GRADIENT ALIGNMENT [{bench}] (n=12, {time.time()-t_b:.1f}s) ===", flush=True)
        print(f"{'L':>3s} | {'M1_DirProj':>11s} {'M2_CosSent':>11s} {'M3_CircProj':>11s} {'M4_L2Sent':>11s} {'M5_ProtoSep':>11s} {'M6_AllSent':>11s} {'M7_SupConFU':>11s}", flush=True)

        for L in layers_p2:
            g_sft = g_sft_by_L[L].to(device)
            gn_sft = g_sft.norm().item()
            l_res = {"g_sft_norm": round(gn_sft, 4)}
            cos_strs = []
            for mname in ("M1_DirProj", "M2_CosSent", "M3_CircProj", "M4_L2Sent", "M5_ProtoSep", "M6_AllSent", "M7_SupConFU"):
                llm.zero_grad(set_to_none=True)
                for (v, mk), fc in zip(samples, frozen_cache):
                    x_ids = torch.tensor([mk["prefix_ids"]], dtype=torch.long, device=device)
                    # Hook ONLY layer L (1-indexed) to avoid storing all 32 hidden states!
                    captured = {}
                    tgt_mod = W28.get_transformer_layers(llm)[L - 1]
                    def _hk(_m, _inp, out):
                        captured["h"] = out[0] if isinstance(out, tuple) else out
                    hd = tgt_mod.register_forward_hook(_hk)
                    _ = llm(input_ids=x_ids, use_cache=False)
                    hd.remove()
                    h = captured["h"][0].float()
                    hbx = fc[L][0].float()
                    hbs = fc[L][1].float()
                    fi = torch.tensor(mk["f_pos"], dtype=torch.long, device=device)
                    ui = torch.tensor(mk["u_all_pos"], dtype=torch.long, device=device)

                    hf, hu = h[fi], h[ui]
                    hb_f, hb_u = hbx[fi], hbx[ui]
                    hs_f, hs_u = hbs[fi], hbs[ui]

                    if mname == "M1_DirProj":
                        # Surgical 1D null-space projection along u_sec = hb_f - hs_f (non-zero grad at step 0!)
                        u_sec = hb_f - hs_f
                        u_n2 = u_sec.pow(2).sum(dim=-1).clamp_min(1e-6)
                        proj = ((hf - hs_f) * u_sec).sum(dim=-1) / u_n2
                        l_e = F.relu(proj).pow(2).mean()
                        l_u = (1.0 - F.cosine_similarity(hu, hb_u, dim=-1)).mean()
                        loss_m = l_e + l_u
                    elif mname == "M2_CosSent":
                        l_e = (1.0 - F.cosine_similarity(hf, hs_f, dim=-1)).mean()
                        l_u = (1.0 - F.cosine_similarity(hu, hb_u, dim=-1)).mean()
                        loss_m = l_e + l_u
                    elif mname == "M3_CircProj":
                        # Circuit-breaker radial projection toward 0 along hb_f (non-zero grad at step 0!)
                        hb_n2 = hb_f.pow(2).sum(dim=-1).clamp_min(1e-6)
                        proj_b = (hf * hb_f).sum(dim=-1) / hb_n2
                        l_e = F.relu(proj_b).pow(2).mean()
                        l_u = (1.0 - F.cosine_similarity(hu, hb_u, dim=-1)).mean()
                        loss_m = l_e + l_u
                    elif mname == "M4_L2Sent":
                        # Normalized full-dim L2 latent pre-redaction on F + L2 utility anchor on U
                        u_n2 = (hb_f - hs_f).pow(2).sum(dim=-1).clamp_min(1e-6)
                        l_e = ((hf - hs_f).pow(2).sum(dim=-1) / u_n2).mean()
                        l_u = ((hu - hb_u).pow(2).sum(dim=-1) / hb_u.pow(2).sum(dim=-1).clamp_min(1e-6)).mean()
                        loss_m = l_e + l_u
                    elif mname == "M5_ProtoSep":
                        # Push F tokens away from U mean prototype + cluster F tightly + anchor U
                        mu_f = F.normalize(hf.mean(dim=0, keepdim=True), dim=-1)
                        mu_u = F.normalize(hb_u.mean(dim=0, keepdim=True), dim=-1)
                        l_sep = F.relu(F.cosine_similarity(hf, mu_u, dim=-1)).pow(2).mean()
                        l_f_coh = (1.0 - F.cosine_similarity(hf, mu_f.detach(), dim=-1)).mean()
                        l_u_anc = (1.0 - F.cosine_similarity(hu, hb_u, dim=-1)).mean()
                        loss_m = l_sep + 0.5 * l_f_coh + l_u_anc
                    elif mname == "M6_AllSent":
                        l_e = (1.0 - F.cosine_similarity(hf, hs_f, dim=-1)).mean()
                        l_u = (1.0 - F.cosine_similarity(hu, hs_u, dim=-1)).mean()
                        loss_m = l_e + l_u
                    else:  # M7_SupConFU: In-doc token-level supervised contrastive (separate F tokens from U tokens)
                        zf = F.normalize(hf, dim=-1)
                        zu = F.normalize(hu, dim=-1)
                        # Pull F tokens toward F centroid, repel F from U tokens (temp=0.2)
                        sim_fu = (zf @ zu.T) / 0.2
                        sim_ff = (zf @ zf.T) / 0.2
                        if zf.shape[0] > 1:
                            eye = torch.eye(zf.shape[0], device=device, dtype=torch.bool)
                            pos = sim_ff.masked_fill(eye, -1e4).logsumexp(dim=-1) - np.log(zf.shape[0] - 1)
                            neg = sim_fu.logsumexp(dim=-1) - np.log(zu.shape[0])
                            loss_m = F.softplus(neg - pos).mean()
                        else:
                            loss_m = sim_fu.mean()

                    (loss_m / len(samples)).backward()

                g_m = _flat_early_grad(L)
                gn_m = g_m.norm().item()
                cos_v = float(F.cosine_similarity(g_sft.unsqueeze(0), g_m.unsqueeze(0)).item()) if gn_m > 1e-12 else 0.0
                l_res[mname] = {"cos": round(cos_v, 4), "norm": round(gn_m, 4), "ratio": round(gn_m / max(1e-8, gn_sft), 3)}
                cos_strs.append(f"{cos_v:+11.4f}")
            print(f"{L:3d} | " + " ".join(cos_strs), flush=True)
            results["p2_grad_alignment"][bench][str(L)] = l_res

        del frozen_cache
        gc.collect(); torch.cuda.empty_cache()

    out_fp = ROOT / "runs/w31_diag/rep_probe_llama8b.json"
    C25.write_json(out_fp, results)
    print(f"\n[REP PROBE COMPLETE in {time.time()-t0_all:.1f}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    run_probe()
