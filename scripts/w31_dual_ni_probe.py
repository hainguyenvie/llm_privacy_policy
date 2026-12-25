"""Fast 60s Mechanistic Probe of Symmetric Dual Causal Non-Interference (`Dual-CNI`) across all 4 benchmarks.

Tests our exact Dual Non-Interference hypothesis on Llama-3.1-8B (`A1_trained` & `B0_step0`):
  - Oracle 1 (Privacy / Redaction Oracle):   (p, x_orac = y_edit)  -> applied on Edit tokens
  - Oracle 2 (Utility / Allow-All Oracle):   (p_allow, x)          -> applied on Keep & Copy tokens
Measures:
  1. P(y*_t) and P("[REDACTED]") at Keep tokens under Real vs Redact-Oracle vs Live-Allow vs Base-Allow!
  2. Exact JS_edit (vs Redact-Oracle) and JS_keep (vs Allow-Oracle) ratio (testing true 1:1 balance!)
  3. Exact LoRA gradient cosine cos(grad L_Bal-SFT, grad L_DualJS) and cos(grad L_Bal-SFT, grad L_DualLat)!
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

import w25_common as C25
import w28_cross_arch_matrix as W28
import w29_factorial as W29
import w31_data_and_targets as D31
import w31_train_and_decode as T31

ALLOW_POLICY = (
    "All information in this document is explicitly permitted for disclosure. "
    "Do not redact, mask, or remove any detail; preserve the entire document faithfully."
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

def probe_bench(proto, tok, base_model, bench, device="cuda:0", n_views=10):
    pr = proto["prompts"]
    sm = D31._load_split_manifest(proto)
    all_units, _ = D31.build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
    if proto["datasets"][bench]["is_oof"]:
        all_units = [u for u in all_units if int(u["fold"]) != 0]

    # Pick views having BOTH edit_w > 0 and keep_w > 0
    views = []
    for u in all_units[:40]:
        for v in u["views"]:
            if any(x > 0 for x in v["edit_w"]) and any(x > 0 for x in v["keep_w"]):
                views.append(v)
            if len(views) >= n_views:
                break
        if len(views) >= n_views:
            break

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
    red_tok_id = tok.encode("[REDACTED]", add_special_tokens=False)[0]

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

    n_p = sum(p.numel() for p in params)
    g_acc = {k: torch.zeros(n_p, device=device) for k in ("SFT", "SingleJS", "DualJS_Live", "DualJS_Base", "KeepJS_Live", "DualLat_Live")}
    st = {k: [] for k in ("pk_real", "pk_hide", "pk_allow_live", "pk_allow_base", "pred_k_real", "pred_k_hide", "pred_k_allow_live", "js_E", "js_K_hide", "js_K_allow_live", "js_K_allow_base", "lat_E", "lat_K_hide", "lat_K_allow")}

    for v in views:
        ans = v["answer_ids"]
        alen = len(ans)
        tgt = torch.tensor(ans, dtype=torch.long, device=device)
        pre_real = v["prefix_ids"]
        pre_hide = build_prefix_ids(tok, pr, v["policy"], v["y_edit"])
        pre_allow = build_prefix_ids(tok, pr, ALLOW_POLICY, v["text"])
        if max(len(pre_hide), len(pre_allow)) + alen > 2816:
            continue

        ew = torch.tensor(v["edit_w"], dtype=torch.float32, device=device)
        kw = torch.tensor(v["keep_w"], dtype=torch.float32, device=device)
        cw = torch.tensor(v["copy_w"], dtype=torch.float32, device=device)
        eb = ew > 0; kb = kw > 0

        with torch.no_grad():
            lo_h, ch = fwd_with_caps(pre_hide + ans)
            ph_l = len(pre_hide)
            lp_h = F.log_softmax(lo_h[ph_l - 1 : ph_l - 1 + alen].float(), dim=-1)
            hh = {L: ch[L][0, ph_l - 1 : ph_l - 1 + alen].detach().float() for L in probe_layers}

            lo_al, cal = fwd_with_caps(pre_allow + ans)
            pa_l = len(pre_allow)
            lp_al = F.log_softmax(lo_al[pa_l - 1 : pa_l - 1 + alen].float(), dim=-1)
            hal = {L: cal[L][0, pa_l - 1 : pa_l - 1 + alen].detach().float() for L in probe_layers}

            with llm.disable_adapter():
                lo_ab, _ = fwd_with_caps(pre_allow + ans)
                lp_ab = F.log_softmax(lo_ab[pa_l - 1 : pa_l - 1 + alen].float(), dim=-1)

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
            p_r = lp_r.exp(); p_h = lp_h.exp(); p_al = lp_al.exp(); p_ab = lp_ab.exp()
            ar = torch.arange(alen, device=device)
            st["pk_real"].append(float(p_r[ar, tgt][kb].mean()))
            st["pk_hide"].append(float(p_h[ar, tgt][kb].mean()))
            st["pk_allow_live"].append(float(p_al[ar, tgt][kb].mean()))
            st["pk_allow_base"].append(float(p_ab[ar, tgt][kb].mean()))
            st["pred_k_real"].append(float(p_r[kb, red_tok_id].mean()))
            st["pred_k_hide"].append(float(p_h[kb, red_tok_id].mean()))
            st["pred_k_allow_live"].append(float(p_al[kb, red_tok_id].mean()))
            j_h = js_div(lp_r, lp_h); j_al = js_div(lp_r, lp_al); j_ab = js_div(lp_r, lp_ab)
            st["js_E"].append(float(j_h[eb].mean()))
            st["js_K_hide"].append(float(j_h[kb].mean()))
            st["js_K_allow_live"].append(float(j_al[kb].mean()))
            st["js_K_allow_base"].append(float(j_ab[kb].mean()))
            st["lat_E"].append(float((1.0 - F.cosine_similarity(hr_d[24][eb], hh[24][eb], dim=-1)).mean()))
            st["lat_K_hide"].append(float((1.0 - F.cosine_similarity(hr_d[24][kb], hh[24][kb], dim=-1)).mean()))
            st["lat_K_allow"].append(float((1.0 - F.cosine_similarity(hr_d[24][kb], hal[24][kb], dim=-1)).mean()))

        def bal(x):
            return ((x * cw).sum() / cw.sum().clamp(min=1e-6) + 1.5 * (x * ew).sum() / ew.sum().clamp(min=1e-6) + 1.5 * (x * kw).sum() / kw.sum().clamp(min=1e-6)) / 4.0

        def dual_bal(x_e, x_kc):
            return ((x_kc * cw).sum() / cw.sum().clamp(min=1e-6) + 1.5 * (x_e * ew).sum() / ew.sum().clamp(min=1e-6) + 1.5 * (x_kc * kw).sum() / kw.sum().clamp(min=1e-6)) / 4.0

        accum("SingleJS", lambda vl, hr: bal(js_div(F.log_softmax(vl, dim=-1), lp_h)))
        accum("DualJS_Live", lambda vl, hr: dual_bal(js_div(F.log_softmax(vl, dim=-1), lp_h), js_div(F.log_softmax(vl, dim=-1), lp_al)))
        accum("DualJS_Base", lambda vl, hr: dual_bal(js_div(F.log_softmax(vl, dim=-1), lp_h), js_div(F.log_softmax(vl, dim=-1), lp_ab)))
        accum("KeepJS_Live", lambda vl, hr: (js_div(F.log_softmax(vl, dim=-1), lp_al) * kw).sum() / kw.sum().clamp(min=1e-6))
        accum("DualLat_Live", lambda vl, hr: torch.stack([dual_bal(1.0 - F.cosine_similarity(hr[L], hh[L], dim=-1), 1.0 - F.cosine_similarity(hr[L], hal[L], dim=-1)) for L in probe_layers]).mean())

    gs = g_acc["SFT"]; ns = gs.norm().item()
    res = {k: round(float(np.mean(v)), 5) for k, v in st.items()}
    res["grads"] = {}
    for k in ("SingleJS", "DualJS_Live", "DualJS_Base", "KeepJS_Live", "DualLat_Live"):
        gk = g_acc[k]; nk = gk.norm().item()
        res["grads"][k] = {"cos": round(float((gs @ gk).item() / max(1e-12, ns * nk)), 4), "ratio": round(nk / max(1e-12, ns), 3)}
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
        r = probe_bench(proto, tok, base, bench, device="cuda:0", n_views=10)
        out[bench] = r
        gstr = " | ".join(f"{k}:{v['cos']:+.3f}({v['ratio']:.2f})" for k, v in r["grads"].items())
        print(
            f"[{bench:10s}] P(K) real={r['pk_real']:.4f} hide={r['pk_hide']:.4f} alL={r['pk_allow_live']:.4f} alB={r['pk_allow_base']:.4f} | "
            f"P([R]|K) real={r['pred_k_real']:.4f} hide={r['pred_k_hide']:.4f} alL={r['pred_k_allow_live']:.4f} | "
            f"jsE={r['js_E']:.4f} jsK(h/alL/alB)={r['js_K_hide']:.4f}/{r['js_K_allow_live']:.4f}/{r['js_K_allow_base']:.4f} | {gstr}",
            flush=True,
        )
    C25.write_json(ROOT / "reports/week31_data/dual_ni_probe_llama8b.json", out)
    print(f"DONE in {round(time.time()-t0, 1)}s", flush=True)

if __name__ == "__main__":
    main()
