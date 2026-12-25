"""Fast 60s Mechanistic Probe of Policy-Absorbing Canonical Oracle Non-Interference (`Canon-CNI`).

Core mathematical unification:
  Instead of (p, x_orac) (which still contains restrictive policy p and therefore inherits over-redaction
  paranoia on Keep tokens!) or (p_allow, x) (which has teacher-forcing mismatch at [REDACTED] tokens in y_<t!),
  evaluate the SINGLE Unified Canonical Oracle:
      (p_allow, x_orac = y*)
  where:
    - Forbidden spans F are physically replaced by [REDACTED] in x_orac  -> exact Privacy Non-Interference!
    - Policy p_allow explicitly forbids any redaction                    -> exact Utility Preservation (P([R]|K) -> 0)!
    - Document x_orac == target y* verbatim                              -> ZERO teacher-forcing mismatch!

Tests BOTH Live-theta `(p_allow, x_orac)` AND Frozen-Base `(p_allow, x_orac)` (`disable_adapter()`)
against `(p, x_orac)` (`Hide-Oracle`) across all 4 benchmarks on trained `A1` and `B0_step0`.
"""
from __future__ import annotations
import gc, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel, get_peft_model

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w25_common as C25
import w28_cross_arch_matrix as W28
import w29_factorial as W29
import w31_data_and_targets as D31
import w31_train_and_decode as T31

ALLOW_POLICY = (
    "No information is restricted under this policy. "
    "Preserve every detail of the document verbatim without redacting, masking, or omitting anything."
)

def build_prefix_ids(tok, pr, policy_str, doc_str):
    user_content = pr["internal_user_template"].format(policy=policy_str, document=doc_str)
    msgs = [
        {"role": "system", "content": pr["internal_system_prompt"]},
        {"role": "user", "content": user_content},
    ]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return [int(x) for x in tok.encode(s, add_special_tokens=False)]

def js_div(lp_r, lp_o):
    p_r = lp_r.exp()
    p_o = lp_o.exp()
    log_m = torch.logaddexp(lp_r, lp_o) - math.log(2.0)
    return 0.5 * (p_r * (lp_r - log_m)).sum(dim=-1) + 0.5 * (p_o * (lp_o - log_m)).sum(dim=-1)

def get_grad_vec(params):
    return torch.cat([p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device) for p in params])

def probe_bench(proto, tok, base_model, bench, ckpt_mode="A1", device="cuda:0", n_views=10):
    pr = proto["prompts"]
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"]["llama8b"]
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
    if proto["datasets"][bench]["is_oof"]:
        all_units = [u for u in all_units if int(u["fold"]) != 0]

    views = []
    for u in all_units[:50]:
        for v in u["views"]:
            if any(x > 0 for x in v["edit_w"]) and any(x > 0 for x in v["keep_w"]):
                views.append(v)
            if len(views) >= n_views:
                break
        if len(views) >= n_views:
            break

    if ckpt_mode == "A1":
        if bench == "quasileak":
            lp = ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora"
        elif proto["datasets"][bench]["is_oof"]:
            lp = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s42_f0/lora"
        else:
            lp = ROOT / f"runs/w31/checkpoints/llama8b/{bench}/A1_s42_full/lora"
        llm = PeftModel.from_pretrained(base_model, str(lp), is_trainable=True)
    else:
        C25.seed_everything(42)
        llm = get_peft_model(base_model, T31._build_lora_cfg(mcfg, hp))

    llm.train()
    params = [p for p in llm.parameters() if p.requires_grad]
    t_layers = W28.get_transformer_layers(llm)
    probe_layers = [16, 20, 24, 28, 32]
    # Capture BOTH "[" and " [" (first token of "[REDACTED]" with or without leading space)
    red_ids = list({
        tok.encode("[REDACTED]", add_special_tokens=False)[0],
        tok.encode(" [REDACTED]", add_special_tokens=False)[0],
    })
    red_ids_t = torch.tensor(red_ids, dtype=torch.long, device=device)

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

    keys = ("SFT", "HideJS_Live", "CanonJS_Live", "CanonJS_Base", "CanonKeepJS_Live", "CanonKeepJS_Base", "CanonLat_Live", "CanonLat_Base")
    n_p = sum(p.numel() for p in params)
    g_acc = {k: torch.zeros(n_p, device=device) for k in keys}
    st = {k: [] for k in (
        "pE_real", "pE_hide", "pE_canL", "pE_canB",
        "pK_real", "pK_hide", "pK_canL", "pK_canB",
        "pRK_real", "pRK_hide", "pRK_canL", "pRK_canB",
        "jsE_hide", "jsK_hide", "jsE_canL", "jsK_canL", "jsE_canB", "jsK_canB",
        "latE_canL", "latK_canL", "latE_canB", "latK_canB",
    )}

    for v in views:
        ans = v["answer_ids"]
        alen = len(ans)
        tgt = torch.tensor(ans, dtype=torch.long, device=device)
        pre_real = v["prefix_ids"]
        pre_hide = build_prefix_ids(tok, pr, v["policy"], v["y_edit"])
        pre_can = build_prefix_ids(tok, pr, ALLOW_POLICY, v["y_edit"])
        if max(len(pre_hide), len(pre_can)) + alen > 2816:
            continue

        ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=device)
        kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=device)
        cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=device)
        eb = ew > 0; kb = kw > 0

        with torch.no_grad():
            lo_h, _ = fwd_with_caps(pre_hide + ans)
            ph_l = len(pre_hide)
            lp_h = F.log_softmax(lo_h[ph_l - 1 : ph_l - 1 + alen].float(), dim=-1)

            lo_cL, ccL = fwd_with_caps(pre_can + ans)
            pc_l = len(pre_can)
            lp_cL = F.log_softmax(lo_cL[pc_l - 1 : pc_l - 1 + alen].float(), dim=-1)
            hcL = {L: ccL[L][0, pc_l - 1 : pc_l - 1 + alen].detach().float() for L in probe_layers}

            with llm.disable_adapter():
                lo_cB, ccB = fwd_with_caps(pre_can + ans)
                lp_cB = F.log_softmax(lo_cB[pc_l - 1 : pc_l - 1 + alen].float(), dim=-1)
                hcB = {L: ccB[L][0, pc_l - 1 : pc_l - 1 + alen].detach().float() for L in probe_layers}

        def accum(key, fn):
            llm.zero_grad(set_to_none=True)
            lo_r, cr = fwd_with_caps(pre_real + ans)
            pr_l = len(pre_real)
            vl = lo_r[pr_l - 1 : pr_l - 1 + alen].float()
            hr = {L: cr[L][0, pr_l - 1 : pr_l - 1 + alen].float() for L in probe_layers}
            loss = fn(vl, hr)
            loss.backward()
            g_acc[key].add_(get_grad_vec(params))
            return vl.detach(), {L: t.detach() for L, t in hr.items()}

        vl_d, hr_d = accum("SFT", lambda vl, hr: W29.compute_sft_view_loss(F.cross_entropy(vl, tgt, reduction="none"), v, use_bal=True))

        with torch.no_grad():
            lp_r = F.log_softmax(vl_d, dim=-1)
            p_r = lp_r.exp(); p_h = lp_h.exp(); p_cL = lp_cL.exp(); p_cB = lp_cB.exp()
            ar = torch.arange(alen, device=device)
            st["pE_real"].append(float(p_r[ar, tgt][eb].mean()))
            st["pE_hide"].append(float(p_h[ar, tgt][eb].mean()))
            st["pE_canL"].append(float(p_cL[ar, tgt][eb].mean()))
            st["pE_canB"].append(float(p_cB[ar, tgt][eb].mean()))
            st["pK_real"].append(float(p_r[ar, tgt][kb].mean()))
            st["pK_hide"].append(float(p_h[ar, tgt][kb].mean()))
            st["pK_canL"].append(float(p_cL[ar, tgt][kb].mean()))
            st["pK_canB"].append(float(p_cB[ar, tgt][kb].mean()))
            st["pRK_real"].append(float(p_r[kb][:, red_ids_t].sum(dim=-1).mean()))
            st["pRK_hide"].append(float(p_h[kb][:, red_ids_t].sum(dim=-1).mean()))
            st["pRK_canL"].append(float(p_cL[kb][:, red_ids_t].sum(dim=-1).mean()))
            st["pRK_canB"].append(float(p_cB[kb][:, red_ids_t].sum(dim=-1).mean()))
            jh = js_div(lp_r, lp_h); jcL = js_div(lp_r, lp_cL); jcB = js_div(lp_r, lp_cB)
            st["jsE_hide"].append(float(jh[eb].mean())); st["jsK_hide"].append(float(jh[kb].mean()))
            st["jsE_canL"].append(float(jcL[eb].mean())); st["jsK_canL"].append(float(jcL[kb].mean()))
            st["jsE_canB"].append(float(jcB[eb].mean())); st["jsK_canB"].append(float(jcB[kb].mean()))
            st["latE_canL"].append(float((1.0 - F.cosine_similarity(hr_d[24][eb], hcL[24][eb], dim=-1)).mean()))
            st["latK_canL"].append(float((1.0 - F.cosine_similarity(hr_d[24][kb], hcL[24][kb], dim=-1)).mean()))
            st["latE_canB"].append(float((1.0 - F.cosine_similarity(hr_d[24][eb], hcB[24][eb], dim=-1)).mean()))
            st["latK_canB"].append(float((1.0 - F.cosine_similarity(hr_d[24][kb], hcB[24][kb], dim=-1)).mean()))

        def bal(x):
            return ((x * cw).sum() / cw.sum().clamp(min=1e-6) + 1.5 * (x * ew).sum() / ew.sum().clamp(min=1e-6) + 1.5 * (x * kw).sum() / kw.sum().clamp(min=1e-6)) / 4.0

        accum("HideJS_Live", lambda vl, hr: bal(js_div(F.log_softmax(vl, dim=-1), lp_h)))
        accum("CanonJS_Live", lambda vl, hr: bal(js_div(F.log_softmax(vl, dim=-1), lp_cL)))
        accum("CanonJS_Base", lambda vl, hr: bal(js_div(F.log_softmax(vl, dim=-1), lp_cB)))
        accum("CanonKeepJS_Live", lambda vl, hr: (js_div(F.log_softmax(vl, dim=-1), lp_cL) * kw).sum() / kw.sum().clamp(min=1e-6))
        accum("CanonKeepJS_Base", lambda vl, hr: (js_div(F.log_softmax(vl, dim=-1), lp_cB) * kw).sum() / kw.sum().clamp(min=1e-6))
        accum("CanonLat_Live", lambda vl, hr: torch.stack([bal(1.0 - F.cosine_similarity(hr[L], hcL[L], dim=-1)) for L in probe_layers]).mean())
        accum("CanonLat_Base", lambda vl, hr: torch.stack([bal(1.0 - F.cosine_similarity(hr[L], hcB[L], dim=-1)) for L in probe_layers]).mean())

    gs = g_acc["SFT"]; ns = gs.norm().item()
    res = {k: round(float(np.mean(v)), 5) for k, v in st.items()}
    res["grads"] = {}
    for k in keys[1:]:
        gk = g_acc[k]; nk = gk.norm().item()
        res["grads"][k] = {"cos": round(float((gs @ gk).item() / max(1e-12, ns * nk)), 4), "ratio": round(nk / max(1e-12, ns), 3)}
    llm.unload()
    del llm, g_acc
    gc.collect(); torch.cuda.empty_cache()
    return res

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="A1", choices=["A1", "B0"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto = D31.load_w31_protocol()
    mcfg = proto["backbones"]["llama8b"]
    tok = D31.load_backbone_tokenizer(mcfg)
    base = W28.load_backbone_model(mcfg, device=args.device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    ckpt = args.ckpt
    out = {ckpt: {}}
    print(f"\n==== CHECKPOINT: {ckpt} (device={args.device}) ====", flush=True)
    for bench in ("peep", "redacbench", "privasis", "quasileak"):
        r = probe_bench(proto, tok, base, bench, ckpt_mode=ckpt, device=args.device, n_views=10)
        out[ckpt][bench] = r
        gstr = " | ".join(f"{k}:{v['cos']:+.3f}({v['ratio']:.2f})" for k, v in r["grads"].items())
        print(
            f"[{ckpt}:{bench:10s}] pE(r/h/cL/cB)={r['pE_real']:.3f}/{r['pE_hide']:.3f}/{r['pE_canL']:.3f}/{r['pE_canB']:.3f} | "
            f"pK={r['pK_real']:.4f}/{r['pK_hide']:.4f}/{r['pK_canL']:.4f}/{r['pK_canB']:.4f} | "
            f"p[R]|K={r['pRK_real']:.4f}/{r['pRK_hide']:.4f}/{r['pRK_canL']:.4f}/{r['pRK_canB']:.4f} | "
            f"jsE/K: hide={r['jsE_hide']:.4f}/{r['jsK_hide']:.4f} cL={r['jsE_canL']:.4f}/{r['jsK_canL']:.4f} cB={r['jsE_canB']:.4f}/{r['jsK_canB']:.4f}",
            flush=True,
        )
        print(f"    GRADS: {gstr}", flush=True)
    C25.write_json(ROOT / f"reports/week31_data/canon_ni_probe_{ckpt}_llama8b.json", out)
    print(f"\nDONE {ckpt} in {round(time.time()-t0, 1)}s", flush=True)

if __name__ == "__main__":
    main()
