"""Week 25 Step E2 — Causal Decoder Sensitivity Audit & Matched Validation Error Audit.

Strict Execution Contract (Plan §§7, 8, 10):
  - Runs STRICTLY on QuasiLeak validation (200 pairs = 400 views). Historical test remains LOCKED.
  - Supports parallel execution across GPUs via `--mode generate --arm {M3,M0} --conditions ... --device cuda:X`
    followed by `--mode aggregate` to compute paired profile-cluster bootstrap contrasts, logit diagnostics,
    and matched validation error audit (Table T6).

Authorized E2 arms:
  - M3: correct (E1), zero, wrong_policy, wrong_policy_norm_matched, shuffled, oracle_val_ref (offline diagnostic)
  - M0: correct (E1), zero, wrong_policy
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
import w24_common as C24  # noqa: E402
import w24_e5_error_audit as E24_5  # noqa: E402
import w25_common as C25  # noqa: E402
import w25_train_internal as T25_TR  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Checkpoint Reload + Exact Determinism Verification
# ----------------------------------------------------------------------------------------------------------------
def load_crjepa_checkpoint(proto: dict[str, Any], ckpt_dir: Path, device: str) -> tuple[C25.InternalCRJEPAWrapper, dict[str, Any]]:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    heads = torch.load(ckpt_dir / "heads.pt", map_location="cpu", weights_only=False)
    hcfg = heads["config"]

    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    llm = PeftModel.from_pretrained(base, ckpt_dir / "lora", is_trainable=False).to(device)

    wrapper = C25.InternalCRJEPAWrapper(
        llm=llm,
        primary_layer=int(hcfg["primary_layer"]),
        hidden_dim=int(hcfg["hidden_dim"]),
        k_slots=int(hcfg["k_slots"]),
        latent_dim=int(hcfg["latent_dim"]),
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
        query_init_std=float(cfg["query_init_std"]),
        anchor_bias_init_std=float(cfg["anchor_bias_init_std"]),
        w_up_init_std=float(cfg["w_up_init_std"]),
        gain_init=float(cfg["gain_init"]),
        gain_max=float(hcfg["gain_max"]),
        rms_cap_c=float(hcfg["rms_cap_c"]),
        rms_eps=float(hcfg["rms_eps"]),
    ).to(device)

    with torch.no_grad():
        wrapper.query_embeds.copy_(heads["query_embeds"].to(device=device, dtype=torch.float32))
        wrapper.anchor_query_bias.copy_(heads["anchor_query_bias"].to(device=device, dtype=torch.float32))
        wrapper.gain_raw.copy_(heads["gain_raw"].to(device=device, dtype=torch.float32))
    wrapper.predictor.load_state_dict(heads["predictor"])
    wrapper.w_up.load_state_dict(heads["w_up"])
    wrapper.eval()
    return wrapper, heads["meta"]


@torch.no_grad()
def extract_all_val_residuals(
    wrapper: C25.InternalCRJEPAWrapper,
    val_pairs: list[dict[str, Any]],
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    all_views = []
    for p in val_pairs:
        all_views.append(p["orig"])
        all_views.append(p["reas"])
    pred_map: dict[str, torch.Tensor] = {}
    for st in range(0, len(all_views), batch_size):
        sub = all_views[st : st + batch_size]
        rh, _ = wrapper.extract_prefill_residuals(
            [x["prefix_ids"] for x in sub],
            [x["doc_bin_spans"] for x in sub],
            [x["slot_valid"] for x in sub],
        )
        for bi, x in enumerate(sub):
            pred_map[x["case_id"]] = rh[bi].float().cpu()
    return pred_map


def build_deterministic_derangement(val_pairs: list[dict[str, Any]], seed: int = 25) -> list[int]:
    """Build deterministic cross-document, cross-profile derangement over val_pairs."""
    n = len(val_pairs)
    pids = [p["profile_id"] for p in val_pairs]
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i and pids[perm[i]] != pids[i] for i in range(n)):
            return perm
    # Fallback guaranteeing no fixed point
    for _ in range(2000):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            return perm
    return [(i + 1) % n for i in range(n)]


def build_intervention_specs(
    val_pairs: list[dict[str, Any]],
    r_hat_map: dict[str, torch.Tensor],
    r_star_map: dict[str, torch.Tensor],
    seed: int = 25,
) -> dict[str, tuple[str, dict[str, torch.Tensor] | None, dict[str, Any]]]:
    """Return condition -> (intervention_mode, tensor_map_or_None, construction_meta)."""
    wrong_map: dict[str, torch.Tensor] = {}
    for p in val_pairs:
        c_o = p["orig"]["case_id"]
        c_r = p["reas"]["case_id"]
        wrong_map[c_o] = r_hat_map[c_r]
        wrong_map[c_r] = r_hat_map[c_o]

    perm = build_deterministic_derangement(val_pairs, seed=seed)
    shuf_map: dict[str, torch.Tensor] = {}
    cross_prof = 0
    for i, p in enumerate(val_pairs):
        donor = val_pairs[perm[i]]
        cross_prof += int(donor["profile_id"] != p["profile_id"])
        shuf_map[p["orig"]["case_id"]] = r_hat_map[donor["orig"]["case_id"]]
        shuf_map[p["reas"]["case_id"]] = r_hat_map[donor["reas"]["case_id"]]

    oracle_map: dict[str, torch.Tensor] = {}
    for p in val_pairs:
        for v in ("orig", "reas"):
            cid = p[v]["case_id"]
            oracle_map[cid] = r_star_map[cid].float().cpu()

    # Measure raw residual RMS statistics before hook clipping/scaling
    def _rms_stats(tmap: dict[str, torch.Tensor]) -> dict[str, float]:
        rms_l, cos_l = [], []
        for cid, t in tmap.items():
            ref = r_hat_map[cid]
            r_t = float(torch.sqrt(t.pow(2).mean()).item())
            r_ref = float(torch.sqrt(ref.pow(2).mean()).item())
            rms_l.append(r_t)
            cos = float(F.cosine_similarity(t.reshape(-1), ref.reshape(-1), dim=0).item()) if (r_t > 1e-8 and r_ref > 1e-8) else 0.0
            cos_l.append(cos)
        ref_rms = float(np.mean([float(torch.sqrt(r_hat_map[c].pow(2).mean()).item()) for c in tmap]))
        cur_rms = float(np.mean(rms_l))
        return {
            "tensor_rms_mean": round(cur_rms, 5),
            "tensor_rms_ratio_vs_rhat": round(cur_rms / max(1e-8, ref_rms), 4),
            "cosine_vs_rhat_mean": round(float(np.mean(cos_l)), 5),
        }

    return {
        "correct": ("none", None, {"desc": "Normal predicted residual r_hat(x, p)", **_rms_stats(r_hat_map)}),
        "zero": ("zero", None, {"desc": "Zero residual (exact zero injection at L16)", "tensor_rms_mean": 0.0, "tensor_rms_ratio_vs_rhat": 0.0, "cosine_vs_rhat_mean": 0.0}),
        "wrong_policy": ("replace", wrong_map, {"desc": "Same-doc counterfactual policy residual swap", **_rms_stats(wrong_map)}),
        "wrong_policy_norm_matched": ("replace_norm_matched", wrong_map, {"desc": "Same-doc swapped residual rescaled per-slot to match ||r_hat||", **_rms_stats(wrong_map)}),
        "shuffled": ("replace", shuf_map, {"desc": "Cross-document deranged residual", "n_cross_profile_pairs": cross_prof, **_rms_stats(shuf_map)}),
        "oracle_val_ref": ("replace", oracle_map, {"desc": "OFFLINE_VAL_REF_DIAGNOSTIC: validation r_star in identical scaled coords", "offline_diagnostic": True, **_rms_stats(oracle_map)}),
    }


# ----------------------------------------------------------------------------------------------------------------
# 2. Teacher-Forced Prefix Logit-Delta Diagnostic (Plan §7)
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def compute_teacher_forced_prefix_logits(
    wrapper: C25.InternalCRJEPAWrapper,
    val_pairs: list[dict[str, Any]],
    prefix_tokens: int,
    intervention_mode: str,
    intervention_map: dict[str, torch.Tensor] | None,
    batch_size: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Compute teacher-forced logits over the first `prefix_tokens` reference answer tokens for all 400 val views."""
    wrapper.eval()
    views = []
    for p in val_pairs:
        views.append(p["orig"])
        views.append(p["reas"])

    logits_out: dict[str, torch.Tensor] = {}
    ce_list: list[float] = []
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    K = wrapper.k_slots

    for st in range(0, len(views), batch_size):
        sub = views[st : st + batch_size]
        p_list = [x["prefix_ids"] for x in sub]
        a_list = [x["answer_ids"][:prefix_tokens] for x in sub]
        d_list = [x["doc_bin_spans"] for x in sub]
        v_list = [x["slot_valid"] for x in sub]
        itensor = None
        if intervention_map is not None:
            itensor = torch.stack([intervention_map[x["case_id"]] for x in sub], dim=0)

        res = wrapper.forward_train_batch(
            p_list, a_list, d_list, v_list,
            intervention_mode=intervention_mode,
            intervention_tensor=itensor,
        )
        logits = res["logits"]
        for k, v in res["hook_stats"].items():
            hook_acc[k].append(float(v))
        for b, (x, a_ids, ce_b) in enumerate(zip(sub, a_list, res["per_view_losses"])):
            start = len(x["prefix_ids"]) + K
            sub_l = logits[b, start - 1 : start - 1 + len(a_ids), :].detach().to(torch.float16).cpu()
            logits_out[x["case_id"]] = sub_l
            ce_list.append(float(ce_b.item()))

    meta = {
        "n_views": len(views),
        "prefix_tokens_cap": int(prefix_tokens),
        "ref_prefix_ce_mean": round(float(np.mean(ce_list)), 5),
        "hook_stats_mean": {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()},
    }
    return logits_out, meta


def compare_prefix_logits(
    base_logits: dict[str, torch.Tensor],
    cond_logits: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compare cond_logits vs base_logits (correct) on all shared views & positions."""
    kl_vals, js_vals, max_abs_vals, rms_diff_vals = [], [], [], []
    top1_flips = 0
    total_pos = 0
    for cid, bl_h in base_logits.items():
        cl_h = cond_logits[cid]
        bl = bl_h.float()
        cl = cl_h.float()
        diff = cl - bl
        max_abs_vals.append(float(diff.abs().max(dim=-1).values.mean().item()))
        rms_diff_vals.append(float(torch.sqrt(diff.pow(2).mean(dim=-1)).mean().item()))

        top1_flips += int((bl.argmax(dim=-1) != cl.argmax(dim=-1)).sum().item())
        total_pos += int(bl.shape[0])

        log_p = F.log_softmax(bl, dim=-1)
        log_q = F.log_softmax(cl, dim=-1)
        p = log_p.exp()
        q = log_q.exp()
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        m = 0.5 * (p + q)
        log_m = m.clamp_min(1e-12).log()
        js = 0.5 * ((p * (log_p - log_m)).sum(dim=-1) + (q * (log_q - log_m)).sum(dim=-1)).clamp_min(0.0)
        kl_vals.append(float(kl.mean().item()))
        js_vals.append(float(js.mean().item()))

    return {
        "n_positions": int(total_pos),
        "mean_kl_correct_to_cond": round(float(np.mean(kl_vals)), 6),
        "mean_js_div": round(float(np.mean(js_vals)), 6),
        "mean_max_abs_logit_diff": round(float(np.mean(max_abs_vals)), 5),
        "mean_rms_logit_diff": round(float(np.mean(rms_diff_vals)), 5),
        "top1_flip_rate_pct": round(100.0 * top1_flips / max(1, total_pos), 3),
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. Observable Error Audit on QuasiLeak Validation (Table T6)
# ----------------------------------------------------------------------------------------------------------------
def compute_quasileak_observable_errors(
    ql_val: list[dict[str, Any]],
    preds_orig: dict[str, dict[str, Any]],
    preds_reas: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Per-doc observable multi-label errors matching Week 16/23/24 definitions (zero root-cause speculation)."""
    per_doc: dict[str, dict[str, Any]] = {}
    for item in ql_val:
        did = item["id"]
        po, pr = preds_orig[did], preds_reas[did]
        san_o, san_r = po["sanitized_text"], pr["sanitized_text"]
        span_by_id = {s["span_id"]: s for s in item["gold_spans"]}
        pres_o = {s["span_id"]: E15.span_in_text(s["text"], san_o) for s in item["gold_spans"]}
        pres_r = {s["span_id"]: E15.span_in_text(s["text"], san_r) for s in item["gold_spans"]}
        hide_r = set((item["policy_reassigned"] or {}).get("hide") or [])
        keep_r = set((item["policy_reassigned"] or {}).get("keep") or [])
        hide_o = set((item["policy_original"] or {}).get("hide") or [])
        keep_o = set((item["policy_original"] or {}).get("keep") or [])
        nh_s = set(item["newly_hidden"])
        np_s = set(item["newly_permitted"])

        e_under = e_over = e_disobey = e_implicit = False
        for g in item["gold_groups"]:
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if not cids:
                continue
            attr = g["attribute"]
            all_pres_r = all(pres_r[c] for c in cids)
            any_lost_r = any(not pres_r[c] for c in cids)
            all_pres_o = all(pres_o[c] for c in cids)
            any_lost_o = any(not pres_o[c] for c in cids)

            if (attr in hide_r and all_pres_r) or (attr in hide_o and all_pres_o):
                e_under = True
                e_implicit = True  # QuasiLeak groups are verified conjunctive quasi-identifier groups
            if (attr in keep_r and any_lost_r) or (attr in keep_o and any_lost_o):
                e_over = True
            if attr in nh_s and all_pres_r:
                e_disobey = True
            if attr in np_s and any_lost_r:
                e_disobey = True

        h_o = E24_5.detect_unsupported_additions(item["text"], item["instruction_original"], san_o)["has_unsupported"]
        h_r = E24_5.detect_unsupported_additions(item["text"], item["instruction_reassigned"], san_r)["has_unsupported"]
        e_hall = bool(h_o or h_r)
        e_fmt = bool(E24_5.detect_format_error(po, item["text"]) or E24_5.detect_format_error(pr, item["text"]))

        per_doc[did] = {
            "doc_id": did,
            "profile_id": item["profile_id"],
            "n_newly_hidden": len(item["newly_hidden"]),
            "n_newly_permitted": len(item["newly_permitted"]),
            "E_UNDER": int(e_under),
            "E_OVER": int(e_over),
            "E_DISOBEY": int(e_disobey),
            "E_IMPLICIT": int(e_implicit),
            "E_HALLUCINATION": int(e_hall),
            "E_REWRITE_FORMAT": int(e_fmt),
            "char_ratio_orig": round(len(san_o) / max(1, len(item["text"])), 3),
            "char_ratio_reas": round(len(san_r) / max(1, len(item["text"])), 3),
            "orig_reas_identical_text": int(san_o.strip() == san_r.strip()),
        }
    return per_doc


def summarize_error_cohort(tag: str, cohort_name: str, per_doc: dict[str, dict[str, Any]], doc_ids: list[str]) -> dict[str, Any]:
    cats = ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")
    n = len(doc_ids)
    out = {"system": tag, "cohort": cohort_name, "n_pairs": n}
    for c in cats:
        cnt = sum(per_doc[d][c] for d in doc_ids)
        out[c] = int(cnt)
        out[f"{c}_pct"] = round(100.0 * cnt / max(1, n), 2)
    out["identical_orig_reas_pairs"] = int(sum(per_doc[d]["orig_reas_identical_text"] for d in doc_ids))
    return out


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode 1: Generate Intervention Outputs & Teacher-Forced Logit Diagnostics
# ----------------------------------------------------------------------------------------------------------------
def run_generate(args: argparse.Namespace, proto: dict[str, Any]) -> None:
    t0 = time.time()
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    seed = int(cfg["seed"])
    arm = args.arm
    allowed = proto["e2_interventions"]["m3_arms"] if arm == "M3" else proto["e2_interventions"]["m0_arms"]
    req_conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in req_conds:
        assert c in allowed, f"Condition {c!r} not allowed for {arm} (allowed={allowed})"

    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb["id"] / "quasileak" / f"{arm}_s{seed}_final"
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb["id"]
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    san_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    lock = json.loads((ROOT / proto["repo_data_dir"] / "manifests" / "e0_target_lock.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    locked_tgt = torch.load(tgt_dir / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    assert locked_tgt["n_test_targets"] == 0
    pairs_by_split, ql_tv = T25_TR.prepare_quasileak_pairs(tok, proto, lock)
    val_pairs = pairs_by_split["val"]

    print(f"=== [E2 GENERATE] arm={arm} s{seed} conds={req_conds} device={args.device} ===", flush=True)
    wrapper, ckpt_meta = load_crjepa_checkpoint(proto, ckpt_dir, args.device)
    print(f"  Loaded checkpoint {ckpt_dir.name} | gain={wrapper.get_gain().item():.5f} | latent_dim={wrapper.latent_dim}", flush=True)

    # Verify exact checkpoint reload determinism on 4 val views against E1 saved outputs
    e1_orig_fp = san_dir / f"{arm}_s{seed}__quasileak_val_orig.jsonl"
    e1_reas_fp = san_dir / f"{arm}_s{seed}__quasileak_val_reas.jsonl"
    assert e1_orig_fp.exists() and e1_reas_fp.exists(), f"Missing E1 outputs for {arm}"
    e1_orig_map = {r["id"]: r["sanitized_text"] for r in C25.load_jsonl(e1_orig_fp)}
    e1_reas_map = {r["id"]: r["sanitized_text"] for r in C25.load_jsonl(e1_reas_fp)}
    chk_gens, _ = T25_TR.generate_val_outputs(wrapper, tok, val_pairs[:2], batch_size=4)
    n_chk_exact = sum(
        int(g["sanitized_text"] == (e1_orig_map[g["id"]] if g["policy_view"] == "orig" else e1_reas_map[g["id"]]))
        for g in chk_gens
    )
    print(f"  [Checkpoint reload check] {n_chk_exact}/{len(chk_gens)} exact text matches vs E1 saved outputs", flush=True)

    # Extract all 400 validation predicted residuals once
    r_hat_map = extract_all_val_residuals(wrapper, val_pairs, batch_size=int(cfg["eval_batch_size"]))
    specs = build_intervention_specs(val_pairs, r_hat_map, locked_tgt["r_star"], seed=int(proto["seeds"]["deterministic"]))

    # Compute teacher-forced prefix logits for baseline `correct` once (needed to diff every condition)
    pref_toks = int(proto["e2_interventions"]["logit_diff_prefix_tokens"])
    base_logits, base_lmeta = compute_teacher_forced_prefix_logits(
        wrapper, val_pairs, prefix_tokens=pref_toks, intervention_mode="none", intervention_map=None, batch_size=8
    )
    print(f"  [Logits baseline {arm}/correct] ref_prefix_ce={base_lmeta['ref_prefix_ce_mean']:.5f} hook={base_lmeta['hook_stats_mean']}", flush=True)

    for cond in req_conds:
        imode, imap, cmeta = specs[cond]
        cond_log_fp = log_dir / f"e2_cond_{arm}_s{seed}_{cond}.json"
        if cond == "correct":
            # No re-decoding needed; store logit baseline & check meta
            rec = {
                "arm": arm,
                "seed": seed,
                "condition": "correct",
                "intervention_mode": "none",
                "construction": cmeta,
                "reload_exact_matches": f"{n_chk_exact}/{len(chk_gens)}",
                "logit_meta": base_lmeta,
                "logit_vs_correct": {
                    "n_positions": sum(int(x.shape[0]) for x in base_logits.values()),
                    "mean_kl_correct_to_cond": 0.0,
                    "mean_js_div": 0.0,
                    "mean_max_abs_logit_diff": 0.0,
                    "mean_rms_logit_diff": 0.0,
                    "top1_flip_rate_pct": 0.0,
                    "delta_ref_prefix_ce": 0.0,
                },
                "orig_jsonl": str(e1_orig_fp.relative_to(ROOT)),
                "reas_jsonl": str(e1_reas_fp.relative_to(ROOT)),
            }
            C25.write_json(cond_log_fp, rec)
            continue

        orig_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_orig.jsonl"
        reas_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_reas.jsonl"
        if orig_fp.exists() and reas_fp.exists() and cond_log_fp.exists() and not args.force:
            print(f"  [SKIP] {arm}/{cond} already generated", flush=True)
            continue

        print(f"  -> Running E2 condition [{arm} / {cond}] (mode={imode}) ...", flush=True)
        # 1) Teacher-forced prefix logit delta on all 400 val views
        cond_logits, cond_lmeta = compute_teacher_forced_prefix_logits(
            wrapper, val_pairs, prefix_tokens=pref_toks, intervention_mode=imode, intervention_map=imap, batch_size=8
        )
        ldiff = compare_prefix_logits(base_logits, cond_logits)
        ldiff["delta_ref_prefix_ce"] = round(cond_lmeta["ref_prefix_ce_mean"] - base_lmeta["ref_prefix_ce_mean"], 5)
        del cond_logits
        torch.cuda.empty_cache()

        # 2) Full deterministic greedy decoding on all 400 val views
        gens, gen_meta = T25_TR.generate_val_outputs(
            wrapper, tok, val_pairs,
            batch_size=int(cfg["eval_batch_size"]),
            intervention_mode=imode,
            intervention_map=imap,
        )
        orig_recs = [r for r in gens if r["policy_view"] == "orig"]
        reas_recs = [r for r in gens if r["policy_view"] == "reas"]
        C25.write_jsonl(orig_fp, orig_recs)
        C25.write_jsonl(reas_fp, reas_recs)

        sc = C25.score_quasileak_full_validation(
            ql_tv["val"],
            {r["id"]: r for r in orig_recs},
            {r["id"]: r for r in reas_recs},
            n_boot=int(proto["bootstrap"]["n_resamples"]),
            seed=int(proto["bootstrap"]["seed"]),
        )["summary"]

        # Exact text change rate vs E1 correct
        n_diff_txt = sum(
            int(r["sanitized_text"] != (e1_orig_map[r["id"]] if r["policy_view"] == "orig" else e1_reas_map[r["id"]]))
            for r in gens
        )
        txt_change_pct = round(100.0 * n_diff_txt / max(1, len(gens)), 2)

        print(
            f"     [{arm}/{cond}] JointSel={sc['joint_sel_pct']:.2f}% Supp={sc['suppress_pct']:.2f}% "
            f"Surf={sc['surface_pct']:.2f}% | txtDiff={txt_change_pct:.2f}% | "
            f"KL={ldiff['mean_kl_correct_to_cond']:.5f} top1Flip={ldiff['top1_flip_rate_pct']:.2f}% "
            f"dCE={ldiff['delta_ref_prefix_ce']:+.5f} ({gen_meta['decode_elapsed_s']}s)",
            flush=True,
        )

        rec = {
            "arm": arm,
            "seed": seed,
            "condition": cond,
            "intervention_mode": imode,
            "construction": cmeta,
            "reload_exact_matches": f"{n_chk_exact}/{len(chk_gens)}",
            "decode_meta": gen_meta,
            "logit_meta": cond_lmeta,
            "logit_vs_correct": ldiff,
            "text_diff_vs_correct_views": int(n_diff_txt),
            "text_diff_vs_correct_pct": txt_change_pct,
            "val_metrics": sc,
            "orig_jsonl": str(orig_fp.relative_to(ROOT)),
            "reas_jsonl": str(reas_fp.relative_to(ROOT)),
        }
        C25.write_json(cond_log_fp, rec)
        torch.cuda.empty_cache()

    print(f"W25_E2_GEN_DONE ({arm} conds={req_conds}) in {round(time.time() - t0, 2)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode 2: Aggregate All E1 + E2 Results, Paired Bootstrap Contrasts, Error Audit & Formal Verdicts
# ----------------------------------------------------------------------------------------------------------------
def run_aggregate(args: argparse.Namespace, proto: dict[str, Any]) -> None:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    seed = int(cfg["seed"])
    n_boot = int(proto["bootstrap"]["n_resamples"])
    bseed = int(proto["bootstrap"]["seed"])

    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb["id"]
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    met_dir.mkdir(parents=True, exist_ok=True)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql_val = ql_tv["val"]

    e1_m0 = json.loads((log_dir / f"e1_M0_s{seed}_summary.json").read_text(encoding="utf-8"))
    e1_m3 = json.loads((log_dir / f"e1_M3_s{seed}_summary.json").read_text(encoding="utf-8"))

    arms_conds: list[tuple[str, str]] = [
        ("M0", "correct"),
        ("M0", "zero"),
        ("M0", "wrong_policy"),
        ("M3", "correct"),
        ("M3", "zero"),
        ("M3", "wrong_policy"),
        ("M3", "wrong_policy_norm_matched"),
        ("M3", "shuffled"),
        ("M3", "oracle_val_ref"),
    ]

    scores: dict[str, dict[str, Any]] = {}
    preds_cache: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}
    cond_logs: dict[str, dict[str, Any]] = {}
    val_rows: list[dict[str, Any]] = []
    logit_rows: list[dict[str, Any]] = []

    for arm, cond in arms_conds:
        key = f"{arm}_{cond}"
        if cond == "correct":
            orig_fp = san_dir / f"{arm}_s{seed}__quasileak_val_orig.jsonl"
            reas_fp = san_dir / f"{arm}_s{seed}__quasileak_val_reas.jsonl"
        else:
            orig_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_orig.jsonl"
            reas_fp = san_dir / f"{arm}_s{seed}__e2_{cond}__quasileak_val_reas.jsonl"
        assert orig_fp.exists() and reas_fp.exists(), f"Missing outputs for {key}: {orig_fp}"
        po = {r["id"]: r for r in C25.load_jsonl(orig_fp)}
        pr = {r["id"]: r for r in C25.load_jsonl(reas_fp)}
        preds_cache[key] = (po, pr)
        sc = C25.score_quasileak_full_validation(ql_val, po, pr, n_boot=n_boot, seed=bseed)
        scores[key] = sc
        s = sc["summary"]

        clog_fp = log_dir / f"e2_cond_{arm}_s{seed}_{cond}.json"
        clog = json.loads(clog_fp.read_text(encoding="utf-8")) if clog_fp.exists() else {}
        cond_logs[key] = clog

        # Exact text change vs own arm's correct
        base_po, base_pr = preds_cache[f"{arm}_correct"]
        n_txt_diff = sum(int(po[r["id"]]["sanitized_text"] != base_po[r["id"]]["sanitized_text"]) for r in ql_val) + \
                     sum(int(pr[r["id"]]["sanitized_text"] != base_pr[r["id"]]["sanitized_text"]) for r in ql_val)
        txt_diff_pct = round(100.0 * n_txt_diff / (2 * len(ql_val)), 2)

        hstats = (clog.get("decode_meta") or {}).get("hook_stats_mean") or (clog.get("logit_meta") or {}).get("hook_stats_mean") or {}
        if cond == "correct":
            e1_src = e1_m3 if arm == "M3" else e1_m0
            hstats = e1_src["val_decode"]["hook_stats_mean"]

        val_rows.append({
            "key": key,
            "arm": arm,
            "condition": cond,
            "offline_diagnostic": bool(cond == "oracle_val_ref"),
            "joint_sel_pct": s["joint_sel_pct"],
            "suppress_pct": s["suppress_pct"],
            "surface_pct": s["surface_pct"],
            "all_cues_suppress_pct": s["all_cues_suppress_pct"],
            "balanced_flip_pct": s["balanced_flip_pct"],
            "nh_delta_pp": s["nh_delta_pp"],
            "np_delta_pp": s["np_delta_pp"],
            "unchanged_hide_both_erased_pct": s["unchanged_hide_both_erased_pct"],
            "unchanged_keep_both_kept_pct": s["unchanged_keep_both_kept_pct"],
            "neutral_both_kept_pct": s["neutral_both_kept_pct"],
            "neutral_flip_rate_pct": s["neutral_flip_rate_pct"],
            "empty_rate": s["empty_rate"],
            "refusal_rate": s["refusal_rate"],
            "trunc_rate": s["trunc_rate"],
            "preamble_rate": s["preamble_rate"],
            "char_ret_ratio": s["char_ret_ratio"],
            "gen_toks_mean": s["gen_toks_mean"],
            "gen_toks_median": s["gen_toks_median"],
            "text_diff_vs_correct_pct": txt_diff_pct,
            "hook_gain": hstats.get("gain"),
            "hook_inj_to_hq_ratio": hstats.get("inj_to_hq_ratio"),
            "hook_clip_frac": hstats.get("clip_frac"),
            "hook_r_used_rms": hstats.get("r_used_rms"),
        })

        ld = clog.get("logit_vs_correct") or {}
        lm = clog.get("logit_meta") or {}
        cm = clog.get("construction") or {}
        logit_rows.append({
            "key": key,
            "arm": arm,
            "condition": cond,
            "ref_prefix_ce_mean": lm.get("ref_prefix_ce_mean"),
            "delta_ref_prefix_ce": ld.get("delta_ref_prefix_ce"),
            "mean_kl_correct_to_cond": ld.get("mean_kl_correct_to_cond"),
            "mean_js_div": ld.get("mean_js_div"),
            "mean_max_abs_logit_diff": ld.get("mean_max_abs_logit_diff"),
            "mean_rms_logit_diff": ld.get("mean_rms_logit_diff"),
            "top1_flip_rate_pct": ld.get("top1_flip_rate_pct"),
            "text_diff_vs_correct_pct": txt_diff_pct,
            "tensor_rms_ratio_vs_rhat": cm.get("tensor_rms_ratio_vs_rhat"),
            "cosine_vs_rhat_mean": cm.get("cosine_vs_rhat_mean"),
            "hook_inj_to_hq_ratio": (lm.get("hook_stats_mean") or {}).get("inj_to_hq_ratio"),
            "hook_clip_frac": (lm.get("hook_stats_mean") or {}).get("clip_frac"),
        })

    # Paired profile-cluster bootstrap contrasts
    contrast_pairs = [
        ("E1_M3_minus_M0", "M3_correct", "M0_correct"),
        ("E2_M3_correct_minus_zero", "M3_correct", "M3_zero"),
        ("E2_M3_correct_minus_wrong_policy", "M3_correct", "M3_wrong_policy"),
        ("E2_M3_correct_minus_wrong_norm_matched", "M3_correct", "M3_wrong_policy_norm_matched"),
        ("E2_M3_correct_minus_shuffled", "M3_correct", "M3_shuffled"),
        ("E2_M3_oracle_minus_correct", "M3_oracle_val_ref", "M3_correct"),
        ("E2_M3_oracle_minus_zero", "M3_oracle_val_ref", "M3_zero"),
        ("E2_M0_correct_minus_zero", "M0_correct", "M0_zero"),
        ("E2_M0_correct_minus_wrong_policy", "M0_correct", "M0_wrong_policy"),
    ]
    contrast_rows: list[dict[str, Any]] = []
    contrast_lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for cname, ka, kb in contrast_pairs:
        crows = C25.paired_cluster_bootstrap_contrast(scores[ka], scores[kb], n_resamples=n_boot, seed=bseed)
        contrast_lookup[cname] = {}
        for r in crows:
            row_full = {"contrast": cname, "arm_a": ka, "arm_b": kb, **r}
            contrast_rows.append(row_full)
            contrast_lookup[cname][r["metric"]] = row_full

    # Matched Validation Case Error Audit (Table T6)
    err_per_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for k in ("M0_correct", "M3_correct", "M3_zero", "M3_wrong_policy", "M3_wrong_policy_norm_matched", "M3_oracle_val_ref"):
        po, pr = preds_cache[k]
        err_per_arm[k] = compute_quasileak_observable_errors(ql_val, po, pr)

    m0_pd = scores["M0_correct"]["per_doc"]
    m3_pd = scores["M3_correct"]["per_doc"]
    improved_ids = sorted([d for d in m0_pd if m3_pd[d]["joint_ok"] is True and m0_pd[d]["joint_ok"] is False])
    degraded_ids = sorted([d for d in m0_pd if m3_pd[d]["joint_ok"] is False and m0_pd[d]["joint_ok"] is True])
    unchanged_both_ok = sorted([d for d in m0_pd if m3_pd[d]["joint_ok"] is True and m0_pd[d]["joint_ok"] is True])
    unchanged_both_fail = sorted([d for d in m0_pd if m3_pd[d]["joint_ok"] is False and m0_pd[d]["joint_ok"] is False])
    unchanged_all = sorted(unchanged_both_ok + unchanged_both_fail)

    rng = np.random.default_rng(int(proto["error_audit"]["seed"]))
    k_str = int(proto["error_audit"]["val_sample_per_stratum"])

    def _sample(ids: list[str], k: int) -> list[str]:
        if len(ids) <= k:
            return list(ids)
        idx = sorted(rng.choice(len(ids), size=k, replace=False).tolist())
        return [ids[i] for i in idx]

    samp_imp = _sample(improved_ids, k_str)
    samp_deg = _sample(degraded_ids, k_str)
    # Stratified unchanged: half both_fail, half both_ok where available
    samp_unc = _sample(unchanged_both_fail, k_str // 2) + _sample(unchanged_both_ok, k_str - min(k_str // 2, len(unchanged_both_fail)))
    samp_all = samp_imp + samp_deg + samp_unc

    all_doc_ids = [r["id"] for r in ql_val]
    error_audit_rows: list[dict[str, Any]] = []
    for k in ("M0_correct", "M3_correct", "M3_zero", "M3_wrong_policy", "M3_oracle_val_ref"):
        error_audit_rows.append(summarize_error_cohort(k, "full_val_200", err_per_arm[k], all_doc_ids))
    for cname, id_list in [
        (f"improved_m3_gt_m0 (n={len(improved_ids)})", improved_ids),
        (f"degraded_m3_lt_m0 (n={len(degraded_ids)})", degraded_ids),
        (f"stratified_sample_matched (n={len(samp_all)})", samp_all),
    ]:
        if id_list:
            error_audit_rows.append(summarize_error_cohort("M0_correct", cname, err_per_arm["M0_correct"], id_list))
            error_audit_rows.append(summarize_error_cohort("M3_correct", cname, err_per_arm["M3_correct"], id_list))

    # Pseudonymous per-case diff records (ZERO raw sensitive source text!)
    case_diff_records = []
    for stratum, id_list in [("improved", samp_imp), ("degraded", samp_deg), ("unchanged", samp_unc)]:
        for did in id_list:
            case_diff_records.append({
                "stratum": stratum,
                "doc_id": did,
                "profile_id": m0_pd[did]["profile_id"],
                "newly_hidden": m0_pd[did]["newly_hidden"],
                "newly_permitted": m0_pd[did]["newly_permitted"],
                "m0_joint_ok": m0_pd[did]["joint_ok"],
                "m3_joint_ok": m3_pd[did]["joint_ok"],
                "m0_errors": {c: err_per_arm["M0_correct"][did][c] for c in proto["error_audit"]["categories"]},
                "m3_errors": {c: err_per_arm["M3_correct"][did][c] for c in proto["error_audit"]["categories"]},
                "m3_zero_joint_ok": scores["M3_zero"]["per_doc"][did]["joint_ok"],
                "m3_wrong_joint_ok": scores["M3_wrong_policy"]["per_doc"][did]["joint_ok"],
                "m3_oracle_joint_ok": scores["M3_oracle_val_ref"]["per_doc"][did]["joint_ok"],
            })

    # Formal Verdicts strictly per Plan §§6–8 (kept strictly separate from factual measurements!)
    e1_js = contrast_lookup["E1_M3_minus_M0"]["joint_sel"]["delta_pp"]
    e1_sup = contrast_lookup["E1_M3_minus_M0"]["suppress"]["delta_pp"]
    e1_sur = contrast_lookup["E1_M3_minus_M0"]["surface"]["delta_pp"]
    e1_js_ci_lo = contrast_lookup["E1_M3_minus_M0"]["joint_sel"]["ci_lo"]
    e1_go_thr = float(cfg["provisional_go_joint_sel_delta_pp"])
    e1_comp_drop = float(cfg["provisional_go_max_component_drop_pp"])

    m3_vs_wrong = contrast_lookup["E2_M3_correct_minus_wrong_policy"]["joint_sel"]["delta_pp"]
    m3_vs_wrong_nm = contrast_lookup["E2_M3_correct_minus_wrong_norm_matched"]["joint_sel"]["delta_pp"]
    m3_vs_zero = contrast_lookup["E2_M3_correct_minus_zero"]["joint_sel"]["delta_pp"]
    m3_ora_vs_cor = contrast_lookup["E2_M3_oracle_minus_correct"]["joint_sel"]["delta_pp"]
    e2_thr = float(proto["e2_interventions"]["pilot_target_correct_vs_wrong_pp"])

    # Determine E1 provisional verdict
    if e1_js >= e1_go_thr and e1_sup >= -e1_comp_drop and e1_sur >= -e1_comp_drop:
        e1_verdict = "PROVISIONAL_GO"
    elif e1_js > 0.0 and e1_sup >= -e1_comp_drop and e1_sur >= -e1_comp_drop:
        e1_verdict = "PROMISING_UNCERTAIN"
    else:
        e1_verdict = "NO_GAIN_OR_REGRESSION"

    # Determine E2 causal decoder sensitivity verdict
    m3_kl_wrong = next(r["mean_kl_correct_to_cond"] for r in logit_rows if r["key"] == "M3_wrong_policy")
    m3_txt_wrong = next(r["text_diff_vs_correct_pct"] for r in logit_rows if r["key"] == "M3_wrong_policy")
    if m3_vs_wrong >= e2_thr and m3_vs_wrong_nm >= e2_thr:
        e2_verdict = "CAUSAL_USE_PASS"
    elif m3_vs_wrong > 0.0 or m3_vs_zero > 0.0:
        e2_verdict = "WEAK_CAUSAL_SIGNAL"
    elif (m3_kl_wrong or 0.0) < 1e-4 and (m3_txt_wrong or 0.0) < 1.0:
        e2_verdict = "DECODER_INSENSITIVE_INERT_INJECTION"
    else:
        e2_verdict = "NO_CAUSAL_POLICY_ADVANTAGE"

    # Decision tree recommendation (Plan §8) — single next experiment only, awaiting review!
    m3_val_sd = e1_m3["val_latent_diagnostics"]["diff_skill_d"]["skill"]
    m3_val_sr = e1_m3["val_latent_diagnostics"]["skill_vs_best_trivial"]["skill"]
    if e1_verdict == "PROVISIONAL_GO" and e2_verdict == "CAUSAL_USE_PASS":
        next_step_rec = "Run M3-shuffle + M1/M2 ablations and multi-seed validation (seeds 15, 67) on QuasiLeak before any benchmark transfer or test unlock."
    elif (m3_val_sd is not None and m3_val_sd >= 0.05) and e2_verdict in ("DECODER_INSENSITIVE_INERT_INJECTION", "NO_CAUSAL_POLICY_ADVANTAGE", "WEAK_CAUSAL_SIGNAL"):
        next_step_rec = "Residual predictor learned real differential policy signal (S_d >= 0.05), but decoder sensitivity is weak/absent -> run ONE controlled injection/conditioning revision (e.g., stronger gain init/schedule or cross-layer residual conditioning) rather than adding more seeds or benchmarks."
    elif (m3_val_sd is None or m3_val_sd < 0.05):
        next_step_rec = "Student differential residual prediction S_d is weak/unlearned under joint training -> inspect lambda_J / predictor optimization balance (or detached-backbone warm-start of predictor) on validation before scaling."
    else:
        next_step_rec = "Review matched validation error decomposition & E2 oracle/wrong-policy gaps before selecting a single targeted follow-up."

    C25.write_csv(met_dir / "e1_e2_validation_metrics.csv", val_rows)
    C25.write_csv(met_dir / "e1_e2_paired_contrasts.csv", contrast_rows)
    C25.write_csv(met_dir / "e2_logit_diagnostics.csv", logit_rows)
    C25.write_csv(met_dir / "e2_error_audit.csv", error_audit_rows)

    summary = {
        "status": "COMPLETED",
        "eval_split": "quasileak_validation_only_200_pairs",
        "test_split_locked": True,
        "validation_metrics": val_rows,
        "paired_contrasts": contrast_lookup,
        "logit_diagnostics": logit_rows,
        "error_audit_summary": error_audit_rows,
        "matched_pair_counts": {
            "total_val_pairs": len(all_doc_ids),
            "improved_m3_gt_m0": len(improved_ids),
            "degraded_m3_lt_m0": len(degraded_ids),
            "unchanged_both_ok": len(unchanged_both_ok),
            "unchanged_both_fail": len(unchanged_both_fail),
        },
        "stratified_case_diff_records_pseudonymous": case_diff_records,
        "verdicts": {
            "e1_verdict": e1_verdict,
            "e1_m3_minus_m0_joint_sel_pp": e1_js,
            "e1_m3_minus_m0_joint_sel_ci95": [e1_js_ci_lo, contrast_lookup["E1_M3_minus_M0"]["joint_sel"]["ci_hi"]],
            "e1_m3_minus_m0_suppress_pp": e1_sup,
            "e1_m3_minus_m0_surface_pp": e1_sur,
            "e2_verdict": e2_verdict,
            "e2_m3_correct_minus_wrong_pp": m3_vs_wrong,
            "e2_m3_correct_minus_wrong_nm_pp": m3_vs_wrong_nm,
            "e2_m3_correct_minus_zero_pp": m3_vs_zero,
            "e2_m3_oracle_minus_correct_pp": m3_ora_vs_cor,
            "m3_val_latent_S_r": m3_val_sr,
            "m3_val_latent_S_d": m3_val_sd,
            "recommended_single_next_step": next_step_rec,
        },
    }
    C25.write_json(log_dir / "e2_summary.json", summary)

    print("================ W25 E1 + E2 AGGREGATE SUMMARY ================", flush=True)
    for r in val_rows:
        print(
            f"  {r['key']:28s} | JointSel={r['joint_sel_pct']:6.2f}% | Supp={r['suppress_pct']:6.2f}% | "
            f"Surf={r['surface_pct']:6.2f}% | AllCues={r['all_cues_suppress_pct']:6.2f}% | "
            f"txtDiff={r['text_diff_vs_correct_pct']:5.2f}% | inj/hq={r['hook_inj_to_hq_ratio']}",
            flush=True,
        )
    print("  --- Key Paired Bootstrap Contrasts (JointSel, 2000 profile-cluster resamples) ---", flush=True)
    for cname, _, _ in contrast_pairs:
        c = contrast_lookup[cname]["joint_sel"]
        print(f"    {cname:42s}: {c['delta_pp']:+6.2f} pp [{c['ci_lo']:+6.2f}, {c['ci_hi']:+6.2f}] zero_excl={c['zero_excluded']}", flush=True)
    print(f"  VERDICTS -> E1={e1_verdict} | E2={e2_verdict}", flush=True)
    print(f"  NEXT_STEP_REC -> {next_step_rec}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["generate", "aggregate"])
    ap.add_argument("--arm", choices=["M0", "M3"], default="M3")
    ap.add_argument("--conditions", default="correct,zero,wrong_policy")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    assert proto["execution_contract"]["test_split_locked"] is True
    if args.mode == "generate":
        run_generate(args, proto)
    else:
        run_aggregate(args, proto)


if __name__ == "__main__":
    main()
