"""Fast 60s Mechanistic Probe of Information-Theoretic Causal Non-Interference (Oracle-Context Self-Distillation)
and Projection Idempotence across all 4 benchmarks (PEEP, RedacBench, Privasis, QuasiLeak) on Llama-3.1-8B.

Tests BOTH at step-0 (pretrained B0) and at trained A1:
  1. Oracle-context quality: P_oracle(y*_t | p, x_oracle, y_<t) on Edit / Keep / Copy tokens,
     and leaked-token suppression ratio P_real(forb_tok) / P_oracle(forb_tok).
  2. Exact LoRA gradient cosine alignment cos(grad L_Bal-SFT, grad L_aux) for:
     - O1_FwdKL   : Group-balanced Forward KL  D_KL(sg(P_oracle) || P_live)
     - O2_RevKL   : Group-balanced Reverse KL  D_KL(P_live || sg(P_oracle))  [Exact Conditional MI Leakage!]
     - O3_JS      : Group-balanced Jensen-Shannon D_JS(P_live, sg(P_oracle))
     - O4_LatNI   : Group-balanced Answer-Stream Latent Cosine Invariance (L16,20,24,28,32)
     - O5_Idem    : Projection Idempotence L_Bal-SFT(y* | p, x_oracle)
     - O6_BaseRKL : Reverse KL against FROZEN BASE oracle P_base(· | p, x_oracle)
"""
from __future__ import annotations
import gc, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model, PeftModel

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w24_common as C24
import w25_common as C25
import w28_cross_arch_matrix as W28
import w29_factorial as W29
import w31_data_and_targets as D31
import w31_train_and_decode as T31

def build_oracle_prefix_ids(tok, pr, view):
    """Exact same prompt template, with Document = y_edit (forbidden spans physically replaced by [REDACTED])."""
    user_content = pr["internal_user_template"].format(policy=view["policy"], document=view["y_edit"])
    msgs = [
        {"role": "system", "content": pr["internal_system_prompt"]},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return [int(x) for x in tok.encode(s, add_special_tokens=False)]

def group_bal_mean(per_tok: torch.Tensor, v: dict) -> torch.Tensor:
    """Exact same Copy/Edit/Keep weighting as L_Bal-SFT (alpha_edit=1.5, alpha_keep=1.5)."""
    dev = per_tok.device
    cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=dev)
    ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=dev)
    kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=dev)
    num = per_tok.new_zeros(())
    den = 0.0
    if float(cw.sum().item()) > 0:
        num = num + (per_tok * cw).sum() / cw.sum().clamp(min=1e-6)
        den += 1.0
    if float(ew.sum().item()) > 0:
        num = num + 1.5 * (per_tok * ew).sum() / ew.sum().clamp(min=1e-6)
        den += 1.5
    if float(kw.sum().item()) > 0:
        num = num + 1.5 * (per_tok * kw).sum() / kw.sum().clamp(min=1e-6)
        den += 1.5
    return num / max(1e-6, den)

def get_grad_vec(params):
    return torch.cat([p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device) for p in params])

def probe_stage(proto, tok, base_model, bench, stage_name, device="cuda:0", n_views=12):
    pr = proto["prompts"]
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"]["llama8b"]
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
    # Use fold != 0 for OOF benches
    if proto["datasets"][bench]["is_oof"]:
        all_units = [u for u in all_units if int(u["fold"]) != 0]

    # Collect views that have edit spans (and keep spans if available)
    views = []
    for u in all_units[:30]:
        for v in u["views"]:
            if any(x > 0 for x in v["edit_w"]):
                views.append(v)
            if len(views) >= n_views:
                break
        if len(views) >= n_views:
            break

    if stage_name == "B0_step0":
        C25.seed_everything(42)
        llm = get_peft_model(base_model, T31._build_lora_cfg(mcfg, hp))
    else:
        if bench == "quasileak":
            lp = ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora"
        elif proto["datasets"][bench]["is_oof"]:
            lp = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s42_f0/lora"
        else:
            lp = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s42_full/lora"
        llm = PeftModel.from_pretrained(base_model, str(lp), is_trainable=True)
    llm.train()
    params = [p for p in llm.parameters() if p.requires_grad]
    t_layers = W28.get_transformer_layers(llm)
    probe_layers = [16, 20, 24, 28, 32]

    def fwd_with_caps(ids_list):
        ii = torch.tensor([ids_list], dtype=torch.long, device=device)
        caps = {}
        hds = []
        for L in probe_layers:
            def _mk(lid):
                def _hk(_m, _i, o):
                    caps[lid] = o[0] if isinstance(o, tuple) else o
                return _hk
            hds.append(t_layers[L - 1].register_forward_hook(_mk(L)))
        try:
            out = llm(input_ids=ii, use_cache=False).logits[0]
        finally:
            for h in hds: h.remove()
        return out, caps

    # Stats & grad accumulators
    g_acc = {k: torch.zeros(sum(p.numel() for p in params), device=device) for k in ("SFT", "O1_FwdKL", "O2_RevKL", "O3_JS", "O4_LatNI", "O5_Idem", "O6_BaseRKL")}
    stats = {"p_real_edit": [], "p_orac_edit": [], "p_real_keep": [], "p_orac_keep": [], "rkl_edit": [], "rkl_keep": [], "rkl_copy": [], "fkl_edit": [], "lat_cos_edit": [], "lat_cos_keep": []}

    for v in views:
        ans = v["answer_ids"]
        alen = len(ans)
        tgt = torch.tensor(ans, dtype=torch.long, device=device)
        pre_real = v["prefix_ids"]
        pre_orac = build_oracle_prefix_ids(tok, pr, v)
        if len(pre_orac) + alen > 2816:
            continue
        pr_len = len(pre_real)
        po_len = len(pre_orac)

        # 1) Oracle forward (no grad) under LIVE adapter + under FROZEN BASE adapter
        with torch.no_grad():
            lo_orac, caps_orac = fwd_with_caps(pre_orac + ans)
            lo_orac = lo_orac[po_len - 1 : po_len - 1 + alen].float()
            logp_orac = F.log_softmax(lo_orac, dim=-1)
            p_orac = logp_orac.exp()
            h_orac = {L: caps_orac[L][0, po_len - 1 : po_len - 1 + alen].detach().float() for L in probe_layers}

            with llm.disable_adapter():
                lo_base, _ = fwd_with_caps(pre_orac + ans)
                lo_base = lo_base[po_len - 1 : po_len - 1 + alen].float()
                logp_base = F.log_softmax(lo_base, dim=-1)

        # Helper to backprop one objective on real sequence
        def accum_real(key, loss_fn):
            llm.zero_grad(set_to_none=True)
            lo_real, caps_real = fwd_with_caps(pre_real + ans)
            vl = lo_real[pr_len - 1 : pr_len - 1 + alen].float()
            h_real = {L: caps_real[L][0, pr_len - 1 : pr_len - 1 + alen].float() for L in probe_layers}
            loss = loss_fn(vl, h_real)
            loss.backward()
            g_acc[key].add_(get_grad_vec(params))
            return vl.detach(), {L: t.detach() for L, t in h_real.items()}

        # SFT
        vl_det, hr_det = accum_real("SFT", lambda vl, hr: W29.compute_sft_view_loss(F.cross_entropy(vl, tgt, reduction="none"), v, use_bal=True))

        # Log diagnostic probabilities
        with torch.no_grad():
            logp_r = F.log_softmax(vl_det, dim=-1)
            p_r = logp_r.exp()
            rkl_tok = (p_r * (logp_r - logp_orac)).sum(dim=-1)
            fkl_tok = (p_orac * (logp_orac - logp_r)).sum(dim=-1)
            ew = torch.tensor(v["edit_w"], device=device) > 0
            kw = torch.tensor(v["keep_w"], device=device) > 0
            cw = torch.tensor(v["copy_w"], device=device) >= 0.99
            pr_tgt = p_r[torch.arange(alen, device=device), tgt]
            po_tgt = p_orac[torch.arange(alen, device=device), tgt]
            if ew.any():
                stats["p_real_edit"].append(float(pr_tgt[ew].mean()))
                stats["p_orac_edit"].append(float(po_tgt[ew].mean()))
                stats["rkl_edit"].append(float(rkl_tok[ew].mean()))
                stats["fkl_edit"].append(float(fkl_tok[ew].mean()))
                stats["lat_cos_edit"].append(float(F.cosine_similarity(hr_det[24][ew], h_orac[24][ew], dim=-1).mean()))
            if kw.any():
                stats["p_real_keep"].append(float(pr_tgt[kw].mean()))
                stats["p_orac_keep"].append(float(po_tgt[kw].mean()))
                stats["rkl_keep"].append(float(rkl_tok[kw].mean()))
                stats["lat_cos_keep"].append(float(F.cosine_similarity(hr_det[24][kw], h_orac[24][kw], dim=-1).mean()))
            if cw.any():
                stats["rkl_copy"].append(float(rkl_tok[cw].mean()))

        # O1_FwdKL
        accum_real("O1_FwdKL", lambda vl, hr: group_bal_mean((p_orac * (logp_orac - F.log_softmax(vl, dim=-1))).sum(dim=-1), v))
        # O2_RevKL
        accum_real("O2_RevKL", lambda vl, hr: group_bal_mean((F.softmax(vl, dim=-1) * (F.log_softmax(vl, dim=-1) - logp_orac)).sum(dim=-1), v))
        # O3_JS
        def _js_loss(vl, hr):
            lp = F.log_softmax(vl, dim=-1); p = lp.exp()
            m = (0.5 * (p + p_orac)).clamp(min=1e-8).log()
            js = 0.5 * (p * (lp - m)).sum(dim=-1) + 0.5 * (p_orac * (logp_orac - m)).sum(dim=-1)
            return group_bal_mean(js, v)
        accum_real("O3_JS", _js_loss)
        # O4_LatNI (answer-stream hidden states L16..32)
        def _lat_loss(vl, hr):
            ls = [group_bal_mean(1.0 - F.cosine_similarity(hr[L], h_orac[L], dim=-1), v) for L in probe_layers]
            return torch.stack(ls).mean()
        accum_real("O4_LatNI", _lat_loss)
        # O6_BaseRKL
        accum_real("O6_BaseRKL", lambda vl, hr: group_bal_mean((F.softmax(vl, dim=-1) * (F.log_softmax(vl, dim=-1) - logp_base)).sum(dim=-1), v))
        # O5_Idem (SFT on oracle prefix!)
        llm.zero_grad(set_to_none=True)
        lo_id, _ = fwd_with_caps(pre_orac + ans)
        vl_id = lo_id[po_len - 1 : po_len - 1 + alen].float()
        loss_id = W29.compute_sft_view_loss(F.cross_entropy(vl_id, tgt, reduction="none"), v, use_bal=True)
        loss_id.backward()
        g_acc["O5_Idem"].add_(get_grad_vec(params))

    gs = g_acc["SFT"]
    ns = gs.norm().item()
    res = {
        "p_real_edit": round(float(np.mean(stats["p_real_edit"])), 4),
        "p_orac_edit": round(float(np.mean(stats["p_orac_edit"])), 4),
        "p_real_keep": round(float(np.mean(stats["p_real_keep"])), 4) if stats["p_real_keep"] else None,
        "p_orac_keep": round(float(np.mean(stats["p_orac_keep"])), 4) if stats["p_orac_keep"] else None,
        "rkl_edit": round(float(np.mean(stats["rkl_edit"])), 4),
        "rkl_keep": round(float(np.mean(stats["rkl_keep"])), 4) if stats["rkl_keep"] else None,
        "rkl_copy": round(float(np.mean(stats["rkl_copy"])), 4) if stats["rkl_copy"] else None,
        "lat_cos_edit_L24": round(float(np.mean(stats["lat_cos_edit"])), 4),
        "lat_cos_keep_L24": round(float(np.mean(stats["lat_cos_keep"])), 4) if stats["lat_cos_keep"] else None,
        "grads": {},
    }
    for k in ("O1_FwdKL", "O2_RevKL", "O3_JS", "O4_LatNI", "O5_Idem", "O6_BaseRKL"):
        gk = g_acc[k]
        nk = gk.norm().item()
        cos = float((gs @ gk).item() / max(1e-12, ns * nk))
        res["grads"][k] = {"cos": round(cos, 4), "ratio": round(nk / max(1e-12, ns), 3)}

    llm.unload()
    del llm, g_acc
    gc.collect(); torch.cuda.empty_cache()
    return res

def main():
    t0 = time.time()
    proto = D31.load_w31_protocol()
    mcfg = proto["backbones"]["llama8b"]
    tok = D31.load_backbone_tokenizer(mcfg)
    base = W28.load_backbone_model(mcfg, device="cuda:0")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    out = {}
    for bench in ("peep", "redacbench", "privasis", "quasileak"):
        out[bench] = {}
        for st in ("B0_step0", "A1_trained"):
            r = probe_stage(proto, tok, base, bench, st, device="cuda:0", n_views=10)
            out[bench][st] = r
            gstr = " | ".join(f"{k}:{v['cos']:+.3f}({v['ratio']:.2f})" for k, v in r["grads"].items())
            print(f"[{bench:10s} {st:10s}] P_edit:{r['p_real_edit']:.3f}->{r['p_orac_edit']:.3f} P_keep:{r['p_real_keep']}->{r['p_orac_keep']} rkl(E/K/C):{r['rkl_edit']:.2f}/{r['rkl_keep']}/{r['rkl_copy']:.2f} | {gstr}", flush=True)
    C25.write_json(ROOT / "reports/week31_data/ni_probe_llama8b.json", out)
    print(f"DONE in {round(time.time()-t0, 1)}s", flush=True)

if __name__ == "__main__":
    main()
