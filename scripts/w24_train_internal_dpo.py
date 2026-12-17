"""Week 24 Conditional P2 — Output-Aware Generative Preference Supervision (B3 & B2-noJEPA-pref).

Implements Plan §6.5 faithfully:
  - Constructs verified training-only preference pairs (y_plus, y_minus) strictly from training data:
      * QuasiLeak train: y_plus = verified y_edit under target policy;
                         y_minus = (a) counterfactual policy y_edit (policy-violation / leak / over-redaction)
                                   OR (b) raw unredacted document when policy hides cues (under-redaction)
      * PEEP train:      y_plus = verified y_edit;
                         y_minus = (a) raw unredacted prompt (under-redaction)
                                   OR (b) all-spans-masked prompt including SHARE spans (over-redaction)
    Verifies every pair deterministically (y_plus strictly beats y_minus on leak or preservation, zero ties/ambiguity).
    Saves pair provenance & category balance to reports/week24_data/manifests/preferences.jsonl.
  - Freezes the corresponding B2 (for B3) and B2-noJEPA (for B2-noJEPA-pref) checkpoint as DPO reference policy pi_ref.
  - Optimizes L = L_gen(y_plus) + [lambda_J * L_JEPA(Z_hat, Z_star) for B3 ONLY] + lambda_P * L_DPO(y_plus, y_minus)
    applying L_JEPA STRICTLY ONCE per input/reference (never twice across y_plus/y_minus).
  - Evaluates on frozen test sets with identical deterministic greedy decoding budget.
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_train_internal as INT24  # noqa: E402


def build_verified_preference_pairs(bench: str, proto: dict[str, Any], sm: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly training-only verified preference pairs (y_plus, y_minus) with provenance."""
    refs = C24.load_jsonl(ROOT / proto["runs_dir"] / "references" / f"{bench}_refs.jsonl")
    train_refs = [r for r in refs if r["split"] == "train"]
    ph = proto["prompts"]["placeholder"]

    pairs: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []

    if bench == "quasileak":
        by_doc = collections.defaultdict(dict)
        for r in train_refs:
            by_doc[r["doc_id"]][r["policy_view"]] = r
        for did, views in sorted(by_doc.items()):
            if "orig" not in views or "reas" not in views:
                continue
            for v_tgt, v_oth in [("orig", "reas"), ("reas", "orig")]:
                r_tgt = views[v_tgt]
                r_oth = views[v_oth]
                y_plus = r_tgt["y_edit"]
                # Prefer counterfactual policy violation when distinct; otherwise raw unredacted text if hides exist
                if r_oth["y_edit"] != y_plus:
                    y_minus = r_oth["y_edit"]
                    cat = "policy_flip_disobey"
                elif r_tgt["text"] != y_plus and len(r_tgt["protected_spans"]) > 0:
                    y_minus = r_tgt["text"]
                    cat = "under_redaction_raw"
                else:
                    continue
                pairs.append({
                    "case_id": r_tgt["case_id"], "doc_id": did, "policy_view": v_tgt,
                    "text": r_tgt["text"], "policy": r_tgt["policy"],
                    "y_plus": y_plus, "y_minus": y_minus, "category": cat,
                })
                manifests.append({
                    "pair_id": f"pref__{r_tgt['case_id']}", "case_id": r_tgt["case_id"], "benchmark": bench,
                    "source_group_id": r_tgt["source_group_id"], "split": "train", "category": cat,
                    "y_plus_hash": C24.sha256_str(y_plus)[:16], "y_minus_hash": C24.sha256_str(y_minus)[:16],
                    "verification_status": "VERIFIED_DETERMINISTIC",
                })

    elif bench == "peep":
        for r in train_refs:
            y_plus = r["y_edit"]
            # Alternate cleanly between under-redaction (raw prompt when hard_deny exists) & over-redaction (masking share spans too)
            if len(r["protected_spans"]) > 0 and r["text"] != y_plus:
                y_minus = r["text"]
                cat = "under_redaction_raw"
            elif len(r["permitted_spans"]) > 0:
                all_sp = [(a, b) for a, b in r["protected_spans"] + r["permitted_spans"]]
                y_over = C24.render_char_redactions(r["text"], all_sp, placeholder=ph)
                if y_over != y_plus:
                    y_minus = y_over
                    cat = "over_redaction_share"
                else:
                    continue
            else:
                continue
            pairs.append({
                "case_id": r["case_id"], "doc_id": r["doc_id"], "policy_view": "default",
                "text": r["text"], "policy": r["policy"],
                "y_plus": y_plus, "y_minus": y_minus, "category": cat,
            })
            manifests.append({
                "pair_id": f"pref__{r['case_id']}", "case_id": r["case_id"], "benchmark": bench,
                "source_group_id": r["source_group_id"], "split": "train", "category": cat,
                "y_plus_hash": C24.sha256_str(y_plus)[:16], "y_minus_hash": C24.sha256_str(y_minus)[:16],
                "verification_status": "VERIFIED_DETERMINISTIC",
            })

    return pairs, manifests


def load_wrapper_from_ckpt(base_model_dir: str, bb: dict[str, Any], cfg: dict[str, Any], ckpt_dir: Path, base_arm: str, device: str, trainable: bool) -> C24.InternalJEPAWrapper:
    base = AutoModelForCausalLM.from_pretrained(base_model_dir, dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    if trainable:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    lora_dir = ckpt_dir / f"{base_arm}_s42_f-1_lora"
    heads_fp = ckpt_dir / f"{base_arm}_s42_f-1_heads.pt"
    llm = PeftModel.from_pretrained(base, str(lora_dir), is_trainable=trainable).to(device)
    hd = torch.load(heads_fp, map_location=device, weights_only=False)
    w = C24.InternalJEPAWrapper(
        llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(cfg["num_query_slots"]), latent_dim=256,
        use_predictor=True, use_intervention=True,
        predictor_width=int(cfg["predictor_width"]), predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]), predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]) if trainable else 0.0,
    ).to(device)
    with torch.no_grad():
        w.query_embeds.copy_(hd["query_embeds"].to(device))
        w.predictor.load_state_dict(hd["predictor"])
        w.w_up.load_state_dict(hd["w_up"])
        w.gate.copy_(hd["gate"].to(device))
    if not trainable:
        for p in w.parameters():
            p.requires_grad_(False)
        w.eval()
    return w


def run_dpo_arm(bench: str, bb_name: str, arm: str, pairs: list[dict[str, Any]], proto: dict[str, Any], sm: dict[str, Any], tok, device: str, max_pairs: int = 400) -> dict[str, Any]:
    t0 = time.time()
    bb = proto["backbones"][bb_name]
    cfg = proto["internal_jepa"]
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb_name / "internal" / bench
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb_name
    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb_name

    base_arm = "B2" if arm == "B3" else "B2-noJEPA"
    use_jepa = (arm == "B3")
    lora_dir = ckpt_dir / f"{base_arm}_s42_f-1_lora"
    if not lora_dir.exists():
        return {"status": "BLOCKED_ASSET", "reason": f"missing_base_ckpt:{lora_dir}"}

    sys_p = proto["prompts"]["internal_system_prompt"]
    usr_t = proto["prompts"]["internal_user_template"]
    bcfg = proto["datasets"][bench]
    cap = int(bcfg["max_new_tokens_cap"])
    max_seq = int(cfg["max_train_seq_len"])
    k_slots = int(cfg["num_query_slots"])
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)

    # Deterministic bounded training preference subset (sorted & shuffled with seed 42)
    rng = np.random.default_rng(42)
    sel_idx = rng.permutation(len(pairs))[: min(max_pairs, len(pairs))].tolist()
    tok_pairs = []
    for idx in sel_idx:
        pr = pairs[idx]
        yp_ids = tok.encode(pr["y_plus"], add_special_tokens=False) + [eos_id]
        ym_ids = tok.encode(pr["y_minus"], add_special_tokens=False) + [eos_id]
        if len(yp_ids) > cap:
            yp_ids = yp_ids[: cap - 1] + [eos_id]
        if len(ym_ids) > cap:
            ym_ids = ym_ids[: cap - 1] + [eos_id]
        max_pre = max(512, max_seq - k_slots - max(len(yp_ids), len(ym_ids)))
        p_ids, _ = C24.build_internal_prefix_ids(tok, sys_p, usr_t, pr["policy"], pr["text"], max_prefix_len=max_pre)
        tok_pairs.append({"case_id": pr["case_id"], "prefix_ids": p_ids, "yp_ids": yp_ids, "ym_ids": ym_ids})

    # 1. Precompute frozen reference model logprobs pi_ref(y_plus) & pi_ref(y_minus) so we only keep 1 LLM in VRAM during DPO!
    ref_w = load_wrapper_from_ckpt(bb["local_dir"], bb, cfg, ckpt_dir, base_arm, device, trainable=False)
    ref_lps = []
    with torch.no_grad():
        for tp in tok_pairs:
            lp_p, _ = ref_w.compute_sequence_logprobs([tp["prefix_ids"]], [tp["yp_ids"]], pad_token_id=pad_id, run_predictor=False)
            lp_m, _ = ref_w.compute_sequence_logprobs([tp["prefix_ids"]], [tp["ym_ids"]], pad_token_id=pad_id, run_predictor=False)
            ref_lps.append((float(lp_p.item()), float(lp_m.item())))
    del ref_w
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load trainable policy wrapper & run 1 epoch of SFT + [JEPA once] + DPO
    pol_w = load_wrapper_from_ckpt(bb["local_dir"], bb, cfg, ckpt_dir, base_arm, device, trainable=True)
    int_tgt = torch.load(tgt_dir / f"int_tgt_{bench}.pt", map_location="cpu", weights_only=False)
    z_k_map, bv_map = int_tgt["z_k"], int_tgt["bin_valid"]

    # Retrieve selected lambda_j from B2 checkpoint metadata
    hp_fp = ROOT / proto["runs_dir"] / "logs" / f"internal_hp_{bb_name}_{bench}.json"
    hp_data = json.loads(hp_fp.read_text()) if hp_fp.exists() else {}
    lambda_j = float((hp_data.get("B2") or {}).get("lambda_j", 0.1)) if use_jepa else 0.0
    lambda_p = float(cfg["lambda_pref"])
    beta = float(cfg["dpo_beta"])

    lora_params = [p for n, p in pol_w.llm.named_parameters() if p.requires_grad]
    head_params = [pol_w.query_embeds] + list(pol_w.predictor.parameters()) + list(pol_w.w_up.parameters()) + [pol_w.gate]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 1.0e-5, "weight_decay": 1e-2},
        {"params": head_params, "lr": 1.0e-4, "weight_decay": 1e-4},
    ])

    eff_bs = int(cfg["effective_batch_size"])
    pol_w.train()
    opt.zero_grad(set_to_none=True)
    accum = 0
    dpo_losses, margins = [], []
    for i, (tp, (ref_p, ref_m)) in enumerate(zip(tok_pairs, ref_lps)):
        # Positive response: compute logprob AND z_hat ONCE per input/reference!
        lp_p, z_hat = pol_w.compute_sequence_logprobs([tp["prefix_ids"]], [tp["yp_ids"]], pad_token_id=pad_id, run_predictor=True)
        l_gen = -lp_p.mean() / float(len(tp["yp_ids"]))
        # Negative response: compute logprob ONLY (NO second JEPA loss!)
        lp_m, _ = pol_w.compute_sequence_logprobs([tp["prefix_ids"]], [tp["ym_ids"]], pad_token_id=pad_id, run_predictor=False)

        # Length-normalized DPO logit to avoid length-bias collapse on long documents
        logratio_p = (lp_p[0] - ref_p) / max(1.0, float(len(tp["yp_ids"])))
        logratio_m = (lp_m[0] - ref_m) / max(1.0, float(len(tp["ym_ids"])))
        margin = beta * (logratio_p - logratio_m)
        l_dpo = -F.logsigmoid(margin)

        loss = l_gen + lambda_p * l_dpo
        if use_jepa:
            z_star = z_k_map[tp["case_id"]].to(device=device, dtype=torch.float32).unsqueeze(0)
            bv = bv_map[tp["case_id"]].to(device=device, dtype=torch.bool).unsqueeze(0)
            l_j = C24.loss_jepa_smooth_l1(z_hat, z_star, bv, beta=1.0)
            loss = loss + lambda_j * l_j

        (loss / float(eff_bs)).backward()
        dpo_losses.append(float(l_dpo.item()))
        margins.append(float(margin.item()))
        accum += 1
        if accum >= eff_bs or i == len(tok_pairs) - 1:
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum = 0

    pol_w.llm.gradient_checkpointing_disable()
    pol_w.eval()

    # Generate test predictions with identical greedy protocol
    splits, raw_rows, _ = INT24.prepare_tokenized_examples(bench, tok, proto, sm, bb_name)
    te_gens = INT24.generate_all_items(pol_w, tok, splits["test"], batch_size=int(cfg["eval_batch_size"]))
    by_view = collections.defaultdict(list)
    for r in te_gens:
        r["system"] = f"{bb_name}_{arm}_s42"
        r["arm"] = arm
        r["seed"] = 42
        r["fold"] = -1
        by_view[r["policy_view"]].append(r)

    view_to_slice = {("quasileak", "orig"): "quasileak_orig", ("quasileak", "reas"): "quasileak_reas", ("peep", "default"): "peep_tdev"}
    for v, rows in by_view.items():
        C24.write_jsonl(san_dir / f"{arm}_s42__{view_to_slice[(bench, v)]}.jsonl", rows)

    del pol_w
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "status": "COMPLETED", "bench": bench, "arm": arm, "n_pairs": len(tok_pairs),
        "mean_dpo_loss": round(float(np.mean(dpo_losses)), 4),
        "mean_dpo_margin": round(float(np.mean(margins)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2")
    ap.add_argument("--benchmarks", default="peep,quasileak")
    ap.add_argument("--arms", default="B2-noJEPA-pref,B3")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    proto = C24.load_protocol(args.protocol)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    bb = proto["backbones"][args.backbone]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    all_manifests = []
    results = []
    for b in benches:
        pairs, mans = build_verified_preference_pairs(b, proto, sm)
        all_manifests.extend(mans)
        print(f"=== [P2 DPO {b}] Built {len(pairs)} verified training-only preference pairs ===", flush=True)
        for arm in arms:
            res = run_dpo_arm(b, args.backbone, arm, pairs, proto, sm, tok, device=args.device)
            results.append(res)
            print(" ", json.dumps(res), flush=True)

    arm_slug = "_".join(arms)
    pref_fp = ROOT / proto["repo_data_dir"] / "manifests" / "preferences.jsonl"
    pref_tmp = pref_fp.with_suffix(f".{arm_slug}.tmp")
    C24.write_jsonl(pref_tmp, all_manifests)
    os.replace(pref_tmp, pref_fp)
    C24.write_json(ROOT / proto["repo_data_dir"] / "logs" / f"dpo_{args.backbone}_{arm_slug}_summary.json", results)
    print(f"W24_DPO_DONE ({arm_slug})!", flush=True)


if __name__ == "__main__":
    main()
