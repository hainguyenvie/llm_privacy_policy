"""Week 16 Optional Control (H1 on B3): Sparse-layer policy_end probing of Gemma-4-31B-it-FP8
strictly on PEEP global-override probes (testing whether B3's 6.0% autoregressive global-override
failure is a decoding artifact while its internal residual stream linearly separates overrides).

Trains strictly on peep_fit + peep_fit_probes (ZERO peep_tdev overlap); evaluates on peep_tdev + peep_probes.

Usage:
  python -u scripts/w16_b3_h1_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

from w16_extract_reps import build_prompt_arm1, load_slice_items, relative_probe_layers  # noqa: E402
from w16_probe_diag import compute_auroc, fit_probe_torch  # noqa: E402


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    model_dir = str(WS / "models" / "gemma-4-31b-it-FP8-dynamic")
    prep_dir = WS / "data" / "w15" / "prepared"
    raw_dir = WS / "data" / "w15"
    out_fp = ROOT / "reports" / "week16_data" / "w16_b3_h1_control.json"

    t0 = time.time()
    print(f"Loading B3 ({model_dir}) for H1 policy_end sparse-layer probe...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, trust_remote_code=True)
    # Try native FP8/auto load; Gemma-4-31B-FP8 is a multimodal/text model (Gemma4ForConditionalGeneration or CausalLM)
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype="auto", trust_remote_code=True
        ).to("cuda")
    except Exception as e1:
        print(f"AutoModelForImageTextToText fallback ({e1}), trying AutoModelForCausalLM...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype="auto", trust_remote_code=True
        ).to("cuda")
    model.eval()

    # Locate language model config & layers
    lm_cfg = getattr(model.config, "text_config", model.config)
    n_layers = int(lm_cfg.num_hidden_layers)
    probe_layers = relative_probe_layers(n_layers)
    print(f"Loaded B3: n_layers={n_layers}, probe_layers_1idx={probe_layers} in {time.time()-t0:.1f}s", flush=True)

    # Load slices (strictly disjoint train vs test!)
    fit_items = load_slice_items("peep_fit", prep_dir, raw_dir, ROOT, limit=150)
    fp_items = load_slice_items("peep_fit_probes", prep_dir, raw_dir, ROOT, limit=200)
    tdev_items = load_slice_items("peep_tdev", prep_dir, raw_dir, ROOT, limit=160)
    pr_items = load_slice_items("peep_probes", prep_dir, raw_dir, ROOT, limit=100)

    def extract_policy_end(items: list[dict], tag: str) -> torch.Tensor:
        vecs = []
        t1 = time.time()
        for i, it in enumerate(items):
            # Only need the policy prefix for policy_end residual (super fast & tiny VRAM!)
            pol_str = f"Disclosure Policy:\n{it['instruction']}\n\nDocument:"
            enc = tok(pol_str, return_tensors="pt", truncation=True, max_length=1024)
            input_ids = enc["input_ids"].to("cuda")
            with torch.no_grad():
                out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                sel = torch.stack([hs[l][0, -1, :].float().cpu() for l in probe_layers], dim=0)  # [6, D]
                vecs.append(sel)
                del out, hs
            if (i + 1) % 50 == 0 or (i + 1) == len(items):
                print(f"  [B3 H1 {tag}] {i+1}/{len(items)} ({time.time()-t1:.1f}s)", flush=True)
        return torch.stack(vecs, dim=0)  # [N, 6, D]

    X_fit = extract_policy_end(fit_items, "peep_fit")
    X_fp = extract_policy_end(fp_items, "peep_fit_probes")
    X_tdev = extract_policy_end(tdev_items, "peep_tdev")
    X_pr = extract_policy_end(pr_items, "peep_probes")

    y_tr = np.array([it["meta"]["is_global_override"] for it in fit_items] +
                    [it["meta"]["is_global_override"] for it in fp_items], dtype=np.int32)
    y_te = np.array([it["meta"]["is_global_override"] for it in tdev_items] +
                    [it["meta"]["is_global_override"] for it in pr_items], dtype=np.int32)
    is_glob = np.array([0] * len(tdev_items) + [1 if it["meta"]["probe_type"] == "global_override" else 0 for it in pr_items])
    is_scop = np.array([0] * len(tdev_items) + [1 if it["meta"]["probe_type"] == "scoped_exception" else 0 for it in pr_items])

    Xtr_all = torch.cat([X_fit, X_fp], dim=0).numpy()
    Xte_all = torch.cat([X_tdev, X_pr], dim=0).numpy()

    layers_res = []
    for li, l1 in enumerate(probe_layers):
        pr, info = fit_probe_torch(Xtr_all[:, li, :], y_tr, c_grid=(0.01, 0.1, 1.0))
        p_te = pr.predict_proba(Xte_all[:, li, :])
        layers_res.append({
            "layer_1idx": l1,
            "auroc": round(compute_auroc(y_te, p_te), 4),
            "global_override_recall_pct": round(100 * float((p_te[is_glob == 1] >= 0.5).mean()), 2),
            "scoped_false_override_pct": round(100 * float((p_te[is_scop == 1] >= 0.5).mean()), 2),
            "standard_false_override_pct": round(100 * float((p_te[:len(tdev_items)] >= 0.5).mean()), 2),
        })

    out = {
        "backbone": "B3_gemma-4-31b-it-FP8-dynamic",
        "n_layers": n_layers,
        "probe_layers_1idx": probe_layers,
        "w15_autoregressive_global_override_pct": 6.0,
        "layers": layers_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    print("W16_B3_H1_OK", flush=True)


if __name__ == "__main__":
    main()
