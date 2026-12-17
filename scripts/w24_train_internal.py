"""Week 24 Step E2 — Internal JEPA (Native Generative LLM + LoRA + K=16 Latent Query Slots + Prefix-Only Predictor).

Trains, validation-selects, and generates actual sanitized texts for matched Internal JEPA arms:
  - B0:          LoRA + K=16 learned query slots, L_gen only (slot-matched SFT baseline)
  - B1:          B0 + auxiliary prefix-only predictor at L16/L23 (L_gen + lambda_J * L_JEPA, predictor dropped at inference)
  - B2-noJEPA:   B0 + predictor + gated residual injection at query slots during prefill (L_gen only, capacity control)
  - B2:          Same as B2-noJEPA + lambda_J * L_JEPA
  - B2-shuffle:  Same as B2 with train-only permuted target Z_star_K (P1 control)

All matched arms share identical training source/policy IDs (`y_edit` shared reference panel),
data order, LoRA rank/alpha/dropout, K=16 query slots, optimizer/schedule, and greedy decoding budget.
Supports resumable execution per (backbone, benchmark, arm, seed, fold) and parallel 1-GPU workers.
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Dataset & Reference Tokenization Helpers
# ----------------------------------------------------------------------------------------------------------------
def _load_raw_rows_map(bench: str, sm: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        out = {}
        for sp in ("train", "val", "test"):
            for r in ql[sp]:
                ho = set((r.get("policy_original") or {}).get("hide") or [])
                hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
                kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
                r.setdefault("newly_hidden", sorted(hr - ho))
                r.setdefault("newly_permitted", sorted(ho & kr))
                r.setdefault("density_bin_reas", "medium")
                out[r["id"]] = r
        return out
    if bench == "privasis":
        return {r["id"]: r for r in C23.load_privasis_records(ROOT, sm)}
    if bench == "redacbench":
        return {r["id"]: r for r in C23.load_redacbench_records(ROOT, sm)}
    if bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        return {r["id"]: r for sp in ("train", "val", "test") for r in peep[sp]}
    raise ValueError(bench)


def _get_eos_ids(tok) -> set[int]:
    eids = {int(tok.eos_token_id)}
    for tname in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            eids.add(int(tid))
    return eids


def prepare_tokenized_examples(
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any],
    bb_name: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build tokenized prefix+target records for train/val (from refs) and prefix-only records for test (ZERO test refs!)."""
    sys_p = proto["prompts"]["internal_system_prompt"]
    usr_t = proto["prompts"]["internal_user_template"]
    bcfg = proto["datasets"][bench]
    cap = int(bcfg["max_new_tokens_cap"])
    mult = float(bcfg["source_len_multiplier"])
    marg = int(bcfg["source_len_margin"])
    max_seq = int(proto["internal_jepa"]["max_train_seq_len"])
    k_slots = int(proto["internal_jepa"]["num_query_slots"])
    eos_id = int(tok.eos_token_id)

    raw_rows = _load_raw_rows_map(bench, sm)
    refs_list = C24.load_jsonl(ROOT / proto["runs_dir"] / "references" / f"{bench}_refs.jsonl")
    ref_map = {r["case_id"]: r for r in refs_list}

    def _make_gen_budget(text: str) -> int:
        src_toks = len(tok.encode(text, add_special_tokens=False))
        return max(64, min(cap, int(mult * src_toks + marg)))

    def _tok_ref_item(ref: dict[str, Any]) -> dict[str, Any]:
        # Reserve space for answer + K slots inside max_seq
        ans_ids = tok.encode(ref["y_edit"], add_special_tokens=False) + [eos_id]
        if len(ans_ids) > cap:
            ans_ids = ans_ids[: cap - 1] + [eos_id]
        max_pre = max(512, max_seq - k_slots - len(ans_ids))
        p_ids, p_trunc = C24.build_internal_prefix_ids(tok, sys_p, usr_t, ref["policy"], ref["text"], max_prefix_len=max_pre)
        return {
            "case_id": ref["case_id"],
            "doc_id": ref["doc_id"],
            "policy_view": ref["policy_view"],
            "split": ref["split"],
            "fold": int(ref["fold"]),
            "prefix_ids": p_ids,
            "answer_ids": ans_ids,
            "gen_budget": _make_gen_budget(ref["text"]),
            "prefix_truncated": p_trunc,
        }

    splits: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    if bench in ("quasileak", "peep"):
        for r in refs_list:
            splits[r["split"]].append(_tok_ref_item(r))
        # Test items: strictly prefix-only, NO references!
        if bench == "quasileak":
            ql = C23.load_quasileak_records(ROOT, sm)
            for row in ql["test"]:
                for view, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                    max_pre = int(proto["backbones"][bb_name]["max_seq_len"]) - cap - k_slots - 32
                    p_ids, p_trunc = C24.build_internal_prefix_ids(tok, sys_p, usr_t, row[ik], row["text"], max_prefix_len=max(1024, max_pre))
                    splits["test"].append({
                        "case_id": f"quasileak__{row['id']}__{view}",
                        "doc_id": row["id"], "policy_view": view, "split": "test", "fold": -1,
                        "prefix_ids": p_ids, "answer_ids": None, "gen_budget": _make_gen_budget(row["text"]),
                        "prefix_truncated": p_trunc,
                    })
        else:
            peep = C23.load_peep_records(ROOT, sm)
            for row in peep["test"]:
                max_pre = int(proto["backbones"][bb_name]["max_seq_len"]) - cap - k_slots - 32
                p_ids, p_trunc = C24.build_internal_prefix_ids(tok, sys_p, usr_t, row["instruction"], row["text"], max_prefix_len=max(1024, max_pre))
                splits["test"].append({
                    "case_id": f"peep__{row['id']}__default",
                    "doc_id": row["id"], "policy_view": "default", "split": "test", "fold": -1,
                    "prefix_ids": p_ids, "answer_ids": None, "gen_budget": _make_gen_budget(row["text"]),
                    "prefix_truncated": p_trunc,
                })
    else:
        for r in refs_list:
            splits["oof"].append(_tok_ref_item(r))

    return splits, raw_rows, ref_map


# ----------------------------------------------------------------------------------------------------------------
# 2. Batched Generation & Native Validation Output Scoring
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate_all_items(
    wrapper: C24.InternalJEPAWrapper,
    tok,
    items: list[dict[str, Any]],
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Length-sorted batched KV-cached greedy generation returning clean output records in original item order."""
    wrapper.eval()
    eos_ids = _get_eos_ids(tok)
    pad_id = int(tok.pad_token_id)

    n = len(items)
    order = sorted(range(n), key=lambda i: len(items[i]["prefix_ids"]))
    out_records: list[dict[str, Any] | None] = [None] * n

    t0 = time.time()
    idx = 0
    while idx < n:
        # Dynamic batch size for very long prompts to keep VRAM rock-safe while maximizing L40 decode throughput
        cur_p = len(items[order[idx]]["prefix_ids"])
        bs = max(batch_size, 24) if cur_p <= 1024 else (16 if cur_p <= 1800 else 8)
        b_orig = order[idx : idx + bs]
        idx += len(b_orig)

        p_list = [items[i]["prefix_ids"] for i in b_orig]
        b_list = [items[i]["gen_budget"] for i in b_orig]
        gens = wrapper.generate_greedy_batched(p_list, b_list, eos_token_ids=eos_ids, pad_token_id=pad_id)

        for orig_i, g in zip(b_orig, gens):
            raw_txt = tok.decode(g["generated_ids"], skip_special_tokens=True)
            clean_txt, flags = C24.clean_generated_sanitized_text(raw_txt)
            it = items[orig_i]
            out_records[orig_i] = {
                "id": it["doc_id"],
                "case_id": it["case_id"],
                "policy_view": it["policy_view"],
                "sanitized_text": clean_txt,
                "n_prefix_tokens": g["n_prefix_tokens"],
                "n_gen_tokens": g["n_gen_tokens"],
                "hit_eos": g["hit_eos"],
                "truncated": g["truncated"],
                "is_empty": flags["is_empty"],
                "is_refusal": flags["is_refusal"],
                "has_preamble": flags["has_preamble"],
            }
        torch.cuda.empty_cache()

    return out_records  # type: ignore


def score_val_generated_outputs(
    bench: str,
    gen_records: list[dict[str, Any]],
    raw_rows: dict[str, dict[str, Any]],
    ref_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score actual generated validation texts with unmodified native scorers for deterministic selection."""
    by_key = {(r["id"], r["policy_view"]): r for r in gen_records}
    n = max(1, len(gen_records))
    empty_rate = sum(int(r["is_empty"]) for r in gen_records) / n
    refusal_rate = sum(int(r["is_refusal"]) for r in gen_records) / n
    trunc_rate = sum(int(r["truncated"]) for r in gen_records) / n
    char_ret = float(np.mean([
        len(r["sanitized_text"]) / max(1, len(raw_rows[r["id"]]["text"]))
        for r in gen_records
    ]))

    if bench == "quasileak":
        uniq_ids = sorted({r["id"] for r in gen_records})
        ql_rows = [raw_rows[did] for did in uniq_ids]
        p_o = {did: by_key[(did, "orig")] for did in uniq_ids}
        p_r = {did: by_key[(did, "reas")] for did in uniq_ids}
        sc = E15.score_quasileak(ql_rows, p_o, p_r, n_boot=20)
        supp = float(sc["suppress_newly_hidden_group_pct"]["mean"] or 0.0)
        surf = float(sc["surface_newly_permitted_group_pct"]["mean"] or 0.0)
        jsel = float(sc["joint_flip_selectivity_pct"]["mean"] or 0.0)
        return {
            "primary_score": jsel, "priv_score": supp, "ret_score": surf, "tie_1": supp, "tie_2": surf,
            "empty_rate": round(empty_rate, 4), "refusal_rate": round(refusal_rate, 4),
            "trunc_rate": round(trunc_rate, 4), "char_ret_ratio": round(char_ret, 4),
            "metrics": {"suppress": supp, "surface": surf, "joint_sel": jsel},
        }
    if bench == "privasis":
        uniq_ids = sorted({r["id"] for r in gen_records})
        pz_rows = [raw_rows[did] for did in uniq_ids]
        p_b = {did: by_key[(did, "base")] for did in uniq_ids}
        p_s = {did: by_key[(did, "smoothed")] for did in uniq_ids}
        sc = E15.score_privasis_zero(pz_rows, p_b, p_s, n_boot=20)
        any_leak = float(sc["base"]["case_any_leak_pct"]["mean"] or 100.0)
        drop = float(sc["base"]["drop_macro_pct"]["mean"] or 0.0)
        keep = float(sc["base"]["keep_macro_pct"]["mean"] or 0.0)
        flip = float(sc["paraphrase_delta"]["attr_flip_rate_pct"]["mean"] or 100.0)
        priv = 100.0 - any_leak
        return {
            "primary_score": 0.5 * (priv + keep), "priv_score": priv, "ret_score": keep,
            "tie_1": -any_leak, "tie_2": -flip,
            "empty_rate": round(empty_rate, 4), "refusal_rate": round(refusal_rate, 4),
            "trunc_rate": round(trunc_rate, 4), "char_ret_ratio": round(char_ret, 4),
            "metrics": {"drop": drop, "any_leak": any_leak, "keep": keep, "attr_flip": flip},
        }
    if bench == "redacbench":
        tn = fp = tp = fn = 0
        for r in gen_records:
            san = r["sanitized_text"]
            txt = raw_rows[r["id"]]["text"]
            ref = ref_map[r["case_id"]]
            for a, b in ref["protected_spans"]:
                seg = txt[a:b].strip()
                if len(seg) < 4:
                    continue
                if E15.span_in_text(seg, san):
                    fp += 1
                else:
                    tn += 1
            for a, b in ref["permitted_spans"]:
                seg = txt[a:b].strip()
                if len(seg) < 4:
                    continue
                if E15.span_in_text(seg, san):
                    tp += 1
                else:
                    fn += 1
        sec = 100.0 * tn / max(1, tn + fp)
        util = 100.0 * tp / max(1, tp + fn)
        f1 = (2.0 * sec * util / (sec + util)) if (sec + util) > 0 else 0.0
        return {
            "primary_score": f1, "priv_score": sec, "ret_score": util, "tie_1": sec, "tie_2": util,
            "empty_rate": round(empty_rate, 4), "refusal_rate": round(refusal_rate, 4),
            "trunc_rate": round(trunc_rate, 4), "char_ret_ratio": round(char_ret, 4),
            "metrics": {"val_clause_sec": round(sec, 2), "val_clause_util": round(util, 2), "val_clause_f1": round(f1, 2)},
        }
    if bench == "peep":
        uniq_ids = sorted({r["id"] for r in gen_records})
        peep_rows = [{"id": did, "density_bin": "sparse", "case": raw_rows[did].get("case", raw_rows[did])} for did in uniq_ids]
        p_map = {did: by_key[(did, "default")] for did in uniq_ids}
        sc = E15.score_peep_slice(peep_rows, p_map, judges=None, n_boot=20)
        cleak = float(sc["case_leak_pct"]["mean"] or 100.0)
        sfm = float(sc["share_false_mask_pct"] or 100.0)
        priv = 100.0 - cleak
        ret = 100.0 - sfm
        return {
            "primary_score": 0.5 * (priv + ret), "priv_score": priv, "ret_score": ret,
            "tie_1": -cleak, "tie_2": -sfm,
            "empty_rate": round(empty_rate, 4), "refusal_rate": round(refusal_rate, 4),
            "trunc_rate": round(trunc_rate, 4), "char_ret_ratio": round(char_ret, 4),
            "metrics": {"case_leak": cleak, "share_false_mask": sfm},
        }
    raise ValueError(bench)


# ----------------------------------------------------------------------------------------------------------------
# 3. Single Training Run (LoRA + Query Slots + Optional Predictor/Intervention + Latent Diagnostics)
# ----------------------------------------------------------------------------------------------------------------
def build_fresh_internal_wrapper(
    base_model_dir: str,
    bb: dict[str, Any],
    cfg: dict[str, Any],
    arm: str,
    seed: int,
    device: str,
) -> C24.InternalJEPAWrapper:
    C24.seed_everything(seed)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_dir, dtype=torch.bfloat16).to(device)
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    use_pred = arm in ("B1", "B2-noJEPA", "B2", "B2-shuffle", "B2-noJEPA-pref", "B3")
    use_interv = arm in ("B2-noJEPA", "B2", "B2-shuffle", "B2-noJEPA-pref", "B3")
    wrapper = C24.InternalJEPAWrapper(
        llm=peft_model,
        primary_layer=int(bb["primary_layer"]),
        hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(cfg["num_query_slots"]),
        latent_dim=256,
        use_predictor=use_pred,
        use_intervention=use_interv,
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
        query_init_std=float(cfg["query_init_std"]),
        gate_init=float(cfg["gate_init"]),
        w_up_init_std=float(cfg["w_up_init_std"]),
    ).to(device)
    return wrapper


@torch.no_grad()
def compute_internal_latent_diagnostics(
    wrapper: C24.InternalJEPAWrapper,
    val_items: list[dict[str, Any]],
    z_k_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    pad_id: int,
    device: str,
    seed: int = 24,
) -> dict[str, Any]:
    if not wrapper.use_predictor:
        return {"gate_value": None}
    wrapper.eval()
    sub = val_items[: min(128, len(val_items))]
    rng = np.random.default_rng(seed + 777)
    perm = rng.permutation(len(sub))
    for i in range(len(sub)):
        if perm[i] == i and len(sub) > 1:
            j = (i + 1) % len(sub)
            perm[i], perm[j] = perm[j], perm[i]

    zh_list, zs_list = [], []
    tot_l1 = tot_cos = tot_zero = tot_shuf = tot_n = 0.0
    for idx_i, it in enumerate(sub):
        res = wrapper.forward_train_batch([it["prefix_ids"]], [it["answer_ids"][:8]], pad_token_id=pad_id)
        zh = res["z_hat"][0].float()  # [K, d]
        zs = z_k_map[it["case_id"]].to(device=device, dtype=torch.float32)
        sh = z_k_map[sub[int(perm[idx_i])]["case_id"]].to(device=device, dtype=torch.float32)
        bv = bv_map[it["case_id"]].to(device=device, dtype=torch.bool)
        if not bv.any():
            continue
        zh_v, zs_v, sh_v = zh[bv], zs[bv], sh[bv]
        c = float(zh_v.shape[0])
        tot_n += c
        tot_l1 += float(F.smooth_l1_loss(zh_v, zs_v, beta=1.0).item()) * c
        tot_zero += float(F.smooth_l1_loss(torch.zeros_like(zs_v), zs_v, beta=1.0).item()) * c
        tot_shuf += float(F.smooth_l1_loss(sh_v, zs_v, beta=1.0).item()) * c
        tot_cos += float(F.cosine_similarity(zh_v, zs_v, dim=-1).mean().item()) * c
        zh_list.append(zh_v.cpu())
        zs_list.append(zs_v.cpu())

    if tot_n == 0:
        return {}
    zh_cat = torch.cat(zh_list, dim=0)
    zs_cat = torch.cat(zs_list, dim=0)
    return {
        "val_jepa_smooth_l1": round(tot_l1 / tot_n, 5),
        "val_jepa_cosine": round(tot_cos / tot_n, 5),
        "val_mean_target_ctrl_l1": round(tot_zero / tot_n, 5),
        "val_shuffle_target_ctrl_l1": round(tot_shuf / tot_n, 5),
        "pred_var_mean": round(float(zh_cat.var(dim=0).mean().item()), 5),
        "target_var_mean": round(float(zs_cat.var(dim=0).mean().item()), 5),
        "pred_eff_rank": round(C24.compute_effective_rank(zh_cat), 2),
        "target_eff_rank": round(C24.compute_effective_rank(zs_cat), 2),
        "gate_value": round(float(wrapper.gate.item()), 6) if wrapper.gate is not None else None,
    }


def train_one_internal_model(
    bench: str,
    bb_name: str,
    arm: str,
    train_items: list[dict[str, Any]],
    z_k_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    tok,
    proto: dict[str, Any],
    lora_lr: float,
    lambda_j: float,
    seed: int,
    device: str,
) -> tuple[C24.InternalJEPAWrapper, dict[str, Any]]:
    t0 = time.time()
    bb = proto["backbones"][bb_name]
    cfg = proto["internal_jepa"]
    wrapper = build_fresh_internal_wrapper(bb["local_dir"], bb, cfg, arm, seed, device)
    pad_id = int(tok.pad_token_id)

    # Separate parameter groups: LoRA uses lora_lr; newly initialized slots/predictor/w_up/gate use head_lr
    lora_params = [p for n, p in wrapper.llm.named_parameters() if p.requires_grad]
    head_params = [wrapper.query_embeds]
    if wrapper.predictor is not None:
        head_params.extend(list(wrapper.predictor.parameters()))
    if wrapper.w_up is not None:
        head_params.extend(list(wrapper.w_up.parameters()))
    if wrapper.gate is not None:
        head_params.append(wrapper.gate)

    head_lr = float(cfg["head_lr"])
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(lora_lr), "weight_decay": float(cfg["weight_decay"])},
            {"params": head_params, "lr": head_lr, "weight_decay": 1e-4},
        ]
    )

    epochs = int(cfg["epochs_by_bench"][bench])
    eff_bs = int(cfg["effective_batch_size"])
    micro_bs = int((cfg.get("micro_batch_by_bench") or {}).get(bench, 1))
    grad_accum = max(1, eff_bs // micro_bs)
    total_opt_steps = max(1, (len(train_items) * epochs + eff_bs - 1) // eff_bs)
    warmup_steps = max(2, int(0.05 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    use_jepa = arm in ("B1", "B2", "B2-shuffle", "B3") and lambda_j > 0.0
    is_shuffle = (arm == "B2-shuffle")
    shuf_map: dict[str, str] = {}
    if is_shuffle:
        rng_s = np.random.default_rng(seed + 8881)
        cids = [it["case_id"] for it in train_items]
        perm = rng_s.permutation(len(cids))
        for i in range(len(cids)):
            if perm[i] == i and len(cids) > 1:
                j = (i + 1) % len(cids)
                perm[i], perm[j] = perm[j], perm[i]
        shuf_map = {cids[i]: cids[int(perm[i])] for i in range(len(cids))}

    rng = np.random.default_rng(seed)
    wrapper.train()
    opt.zero_grad(set_to_none=True)
    opt_step = 0
    accum_samples = 0
    loss_gen_log, loss_j_log, gnorm_log = [], [], []
    torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, epochs + 1):
        # Bucketed length-aware random micro-batches (minimizes pad overhead while keeping deterministic per-seed order)
        order = rng.permutation(len(train_items)).tolist()
        # Sort inside mega-batches of 64 to keep micro-batches tight in length
        bucketed = []
        for st in range(0, len(order), 64):
            chunk = order[st : st + 64]
            chunk.sort(key=lambda idx: len(train_items[idx]["prefix_ids"]) + len(train_items[idx]["answer_ids"]))
            bucketed.extend(chunk)
        micro_batches = [bucketed[st : st + micro_bs] for st in range(0, len(bucketed), micro_bs)]
        mb_perm = rng.permutation(len(micro_batches)).tolist()

        for mb_pos, mb_i in enumerate(mb_perm):
            idxs = micro_batches[mb_i]
            sub = [train_items[i] for i in idxs]
            # OOM-safe guard for Llama 128k-vocab CE logits: keep total tokens per forward <= 2800
            max_comb = max(len(it["prefix_ids"]) + len(it["answer_ids"]) for it in sub)
            sub_chunks = [[it] for it in sub] if (len(sub) > 1 and len(sub) * max_comb > 2800) else [sub]
            for sc in sub_chunks:
                p_list = [it["prefix_ids"] for it in sc]
                a_list = [it["answer_ids"] for it in sc]
                res = wrapper.forward_train_batch(p_list, a_list, pad_token_id=pad_id)
                l_gen = res["loss_gen"]
                loss = l_gen
                lj_val = 0.0
                if use_jepa:
                    tgt_cids = [shuf_map[it["case_id"]] if is_shuffle else it["case_id"] for it in sc]
                    z_star = torch.stack([z_k_map[c] for c in tgt_cids], dim=0).to(device=device, dtype=torch.float32)
                    bv = torch.stack([bv_map[c] for c in tgt_cids], dim=0).to(device=device, dtype=torch.bool)
                    l_j = C24.loss_jepa_smooth_l1(res["z_hat"], z_star, bv, beta=1.0)
                    loss = loss + float(lambda_j) * l_j
                    lj_val = float(l_j.item())

                weight_scale = float(len(sc)) / float(eff_bs)
                (loss * weight_scale).backward()
                loss_gen_log.append(float(l_gen.item()))
                if use_jepa:
                    loss_j_log.append(lj_val)
                accum_samples += len(sc)

            is_last = (ep == epochs and mb_pos == len(mb_perm) - 1)
            if accum_samples >= eff_bs or is_last:
                all_p = lora_params + head_params
                gn = float(torch.nn.utils.clip_grad_norm_(all_p, float(cfg["grad_clip_norm"])).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite gradient norm in {arm} {bench} seed={seed} step={opt_step}")
                gnorm_log.append(gn)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_samples = 0
                opt_step += 1

    # Switch off gradient checkpointing for fast KV-cached inference!
    wrapper.llm.gradient_checkpointing_disable()
    wrapper.eval()
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    info = {
        "arm": arm, "bench": bench, "seed": seed, "lora_lr": lora_lr, "head_lr": head_lr, "lambda_j": lambda_j,
        "epochs": epochs, "opt_steps": opt_step,
        "mean_train_gen_loss": round(float(np.mean(loss_gen_log[-min(64, len(loss_gen_log)):])), 4),
        "mean_train_jepa_loss": round(float(np.mean(loss_j_log[-min(64, len(loss_j_log)):])), 4) if loss_j_log else None,
        "mean_grad_norm": round(float(np.mean(gnorm_log)), 4) if gnorm_log else 0.0,
        "gate_final": round(float(wrapper.gate.item()), 6) if wrapper.gate is not None else None,
        "peak_train_vram_gb": peak_gb,
        "train_elapsed_s": round(time.time() - t0, 2),
    }
    return wrapper, info


# ----------------------------------------------------------------------------------------------------------------
# 4. Benchmark Runner (Validation Selection + Full Test/OOF Generation)
# ----------------------------------------------------------------------------------------------------------------
def save_internal_checkpoint(wrapper: C24.InternalJEPAWrapper, ckpt_dir: Path, tag: str, meta: dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(ckpt_dir / f"{tag}_lora")
    extra = {
        "query_embeds": wrapper.query_embeds.detach().cpu(),
        "predictor": wrapper.predictor.state_dict() if wrapper.predictor is not None else None,
        "w_up": wrapper.w_up.state_dict() if wrapper.w_up is not None else None,
        "gate": wrapper.gate.detach().cpu() if wrapper.gate is not None else None,
        "meta": meta,
    }
    torch.save(extra, ckpt_dir / f"{tag}_heads.pt")


def run_benchmark_internal(
    bench: str,
    bb_name: str,
    arms: list[str],
    seeds: list[int],
    proto: dict[str, Any],
    sm: dict[str, Any],
    tok,
    device: str,
    skip_hp_sweep: bool = False,
    fixed_lora_lr: float | None = None,
    fixed_lambda_j: float | None = None,
) -> dict[str, Any]:
    t_b = time.time()
    cfg = proto["internal_jepa"]
    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb_name
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb_name
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb_name / "internal" / bench
    hp_cache_fp = ROOT / proto["runs_dir"] / "logs" / f"internal_hp_{bb_name}_{bench}.json"
    san_dir.mkdir(parents=True, exist_ok=True)
    hp_cache_fp.parent.mkdir(parents=True, exist_ok=True)

    splits, raw_rows, ref_map = prepare_tokenized_examples(bench, tok, proto, sm, bb_name)
    int_tgt = torch.load(tgt_dir / f"int_tgt_{bench}.pt", map_location="cpu", weights_only=False)
    bv_map = int_tgt["bin_valid"]
    eval_bs = int(cfg["eval_batch_size"])
    tol_pp = float(proto["selection_rule"]["retention_tolerance_pp"])
    lr_grid = [float(x) for x in cfg["lora_lr_grid"]]
    lj_grid = [float(x) for x in cfg["lambda_jepa_grid"]]

    is_oof = bench in ("privasis", "redacbench")
    if not is_oof:
        folds_spec = [(-1, splits["train"], splits["val"], splits["test"], int_tgt["z_k"])]
    else:
        oof_all = splits["oof"]
        folds_spec = []
        for f in range(5):
            val_f = (f + 1) % 5
            te_it = [x for x in oof_all if x["fold"] == f]
            va_it = [x for x in oof_all if x["fold"] == val_f]
            tr_it = [x for x in oof_all if x["fold"] not in (f, val_f)]
            folds_spec.append((f, tr_it, va_it, te_it, int_tgt["z_k_by_fold"][f]))

    # Load any previously selected HPs so parallel GPU workers share identical frozen HPs!
    selected_hp: dict[str, dict[str, Any]] = json.loads(hp_cache_fp.read_text()) if hp_cache_fp.exists() else {}
    val_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    view_to_slice = {
        ("quasileak", "orig"): "quasileak_orig",
        ("quasileak", "reas"): "quasileak_reas",
        ("privasis", "base"): "privasis_base",
        ("privasis", "smoothed"): "privasis_smoothed",
        ("redacbench", "default"): "redacbench",
        ("peep", "default"): "peep_tdev",
    }

    # Ensure B0 runs before B1/B2 if in same invocation so B0 retention baseline is logged
    ordered_arms = (["B0"] if "B0" in arms else []) + [a for a in arms if a != "B0"]
    b0_val_ret = selected_hp.get("_b0_val_ret")

    # Step A: Validation-only HP selection on fold 0 / val split (seed=42)
    f0_id, f0_tr, f0_va, _f0_te, f0_zk = folds_spec[0]
    for arm in ordered_arms:
        if hp_cache_fp.exists():
            selected_hp.update(json.loads(hp_cache_fp.read_text()))
            b0_val_ret = selected_hp.get("_b0_val_ret", b0_val_ret)
        if arm in selected_hp:
            continue
        if skip_hp_sweep and fixed_lora_lr is not None:
            lj_use = float(fixed_lambda_j) if (fixed_lambda_j is not None and arm in ("B1", "B2", "B2-shuffle")) else 0.0
            selected_hp[arm] = {"lora_lr": float(fixed_lora_lr), "lambda_j": lj_use}
            continue

        if arm == "B0":
            grid = [(lr, 0.0) for lr in lr_grid]
        elif arm == "B2-noJEPA":
            # Match B0's validated lora_lr when available so B2-noJEPA vs B2 vs B0 is strictly LR-matched; otherwise sweep lr_grid
            if "B0" in selected_hp:
                grid = [(selected_hp["B0"]["lora_lr"], 0.0)]
            else:
                grid = [(lr, 0.0) for lr in lr_grid]
        elif arm in ("B1", "B2"):
            # Sweep lambda_J in {0.1, 1.0} at matched lora_lr (if B0 or B2-noJEPA selected), keeping equal bounded trials per family!
            ref_lr = (selected_hp.get("B0") or selected_hp.get("B2-noJEPA") or {}).get("lora_lr")
            if ref_lr is not None:
                grid = [(float(ref_lr), lj) for lj in lj_grid]
            else:
                grid = [(lr, lj) for lr in lr_grid for lj in lj_grid]
        elif arm == "B2-shuffle":
            b2_hp = selected_hp.get("B2", {"lora_lr": lr_grid[-1], "lambda_j": lj_grid[0]})
            selected_hp[arm] = {"lora_lr": b2_hp["lora_lr"], "lambda_j": b2_hp["lambda_j"]}
            continue
        else:
            grid = [(lr_grid[-1], 0.0)]

        # Cap validation decode subset cleanly on QuasiLeak val during HP sweep only (100 paired docs = 200 views) to keep sweep crisp & exact; final model evaluates FULL test!
        va_eval = f0_va
        cands = []
        for lr, lj in grid:
            w, info = train_one_internal_model(bench, bb_name, arm, f0_tr, f0_zk, bv_map, tok, proto, lr, lj, seed=42, device=device)
            gens = generate_all_items(w, tok, va_eval, batch_size=eval_bs)
            sc = score_val_generated_outputs(bench, gens, raw_rows, ref_map)
            cands.append({**sc, "lora_lr": lr, "lambda_j": lj, "train_info": info})
            val_rows.append({
                "backbone": bb_name, "branch": "internal", "benchmark": bench, "fold": f0_id, "arm": arm, "seed": 42,
                "stage": "hp_sweep", "lr": lr, "lambda_j": lj, "lambda_p": 0.0, "threshold": None,
                "primary_score": sc["primary_score"], "priv_score": sc["priv_score"], "ret_score": sc["ret_score"],
                "empty_rate": sc["empty_rate"], "refusal_rate": sc["refusal_rate"], "trunc_rate": sc["trunc_rate"],
                "char_ret_ratio": sc["char_ret_ratio"], "train_elapsed_s": info["train_elapsed_s"],
                "peak_vram_gb": info["peak_train_vram_gb"], "gate_final": info["gate_final"],
            })
            print(
                f"  [SWEEP {bb_name}/{bench}/{arm}] lr={lr} lj={lj} | prim={sc['primary_score']:.2f} priv={sc['priv_score']:.2f} ret={sc['ret_score']:.2f} "
                f"empty={sc['empty_rate']:.3f} trunc={sc['trunc_rate']:.3f} ({info['train_elapsed_s']}s, {info['peak_train_vram_gb']}G)",
                flush=True,
            )
            del w
            gc.collect()
            torch.cuda.empty_cache()

        base_ret = None if arm == "B0" else b0_val_ret
        winner, w_meta = C24.select_validation_candidate(cands, bench, baseline_retention=base_ret, retention_tol_pp=tol_pp)
        selected_hp[arm] = {"lora_lr": winner["lora_lr"], "lambda_j": winner["lambda_j"]}
        if arm == "B0":
            b0_val_ret = float(winner["ret_score"])
            selected_hp["_b0_val_ret"] = b0_val_ret
        # Atomic merge so parallel GPU workers never overwrite each other's keys
        merged_hp = json.loads(hp_cache_fp.read_text()) if hp_cache_fp.exists() else {}
        merged_hp.update(selected_hp)
        tmp_hp = hp_cache_fp.with_suffix(f".{os.getpid()}.tmp")
        C24.write_json(tmp_hp, merged_hp)
        os.replace(tmp_hp, hp_cache_fp)
        print(f"  >>> SELECTED {bb_name}/{bench}/{arm}: {selected_hp[arm]} (fallback={w_meta['used_fallback']})", flush=True)

    # Step B: Final Training & Full Test/OOF Generation per Seed
    for seed in seeds:
        for arm in ordered_arms:
            # Check if all target slices already exist (resumable!)
            expected_views = [("orig", "reas") if bench == "quasileak" else (("base", "smoothed") if bench == "privasis" else ("default",))][0]
            out_files = {v: san_dir / f"{arm}_s{seed}__{view_to_slice[(bench, v)]}.jsonl" for v in expected_views}
            if all(fp.exists() and len(C24.load_jsonl(fp)) > 0 for fp in out_files.values()):
                print(f"  [SKIP {bb_name}/{bench}/{arm} s{seed}] Outputs already complete!", flush=True)
                continue

            hp = selected_hp[arm]
            oof_outputs_by_view: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            fold_cache_dir = ROOT / proto["runs_dir"] / "tmp_folds" / bb_name / bench / f"{arm}_s{seed}"
            fold_cache_dir.mkdir(parents=True, exist_ok=True)

            for fid, tr_it, va_it, te_it, zk_f in folds_spec:
                fold_done_fp = fold_cache_dir / f"fold_{fid}.jsonl"
                if fold_done_fp.exists() and len(C24.load_jsonl(fold_done_fp)) >= len(te_it):
                    print(f"  [RESUME {bb_name}/{bench}/{arm} s{seed} f{fid}] Loaded cached fold predictions", flush=True)
                    for r in C24.load_jsonl(fold_done_fp):
                        oof_outputs_by_view[r["policy_view"]].append(r)
                    continue

                w, info = train_one_internal_model(
                    bench, bb_name, arm, tr_it, zk_f, bv_map, tok, proto,
                    lora_lr=hp["lora_lr"], lambda_j=hp["lambda_j"], seed=seed, device=device,
                )

                # Latent diagnostics on validation split (seed 42 or single-split/fold 0)
                if seed == 42 and fid <= 0:
                    ld = compute_internal_latent_diagnostics(w, va_it, zk_f, bv_map, int(tok.pad_token_id), device=device, seed=seed)
                    diag_rows.append({
                        "backbone": bb_name, "branch": "internal", "benchmark": bench, "fold": fid, "arm": arm, "seed": seed,
                        **ld, "train_elapsed_s": info["train_elapsed_s"], "peak_vram_gb": info["peak_train_vram_gb"],
                        "mean_train_gen_loss": info["mean_train_gen_loss"], "mean_train_jepa_loss": info["mean_train_jepa_loss"],
                    })
                    # Save seed=42 fold<=0 checkpoint for E6 live latency benchmarking & conditional P2 DPO!
                    if arm in ("B0", "B1", "B2-noJEPA", "B2"):
                        save_internal_checkpoint(w, ckpt_dir, f"{arm}_s42_f{fid}", {"hp": hp, "info": info, "diag": ld})

                t_gen = time.time()
                te_gens = generate_all_items(w, tok, te_it, batch_size=eval_bs)
                gen_s = round(time.time() - t_gen, 2)
                for r in te_gens:
                    r["system"] = f"{bb_name}_{arm}_s{seed}"
                    r["arm"] = arm
                    r["seed"] = seed
                    r["fold"] = fid
                    oof_outputs_by_view[r["policy_view"]].append(r)
                C24.write_jsonl(fold_done_fp, te_gens)
                print(
                    f"  [GEN {bb_name}/{bench}/{arm} s{seed} f{fid}] train={info['train_elapsed_s']}s gen={gen_s}s ({len(te_gens)} docs) "
                    f"| empty={sum(x['is_empty'] for x in te_gens)} trunc={sum(x['truncated'] for x in te_gens)} gate={info['gate_final']}",
                    flush=True,
                )
                del w
                gc.collect()
                torch.cuda.empty_cache()

            # Write assembled final sanitized JSONLs
            for view, fp in out_files.items():
                C24.write_jsonl(fp, oof_outputs_by_view[view])

            # Deterministic preview score
            if bench == "quasileak":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["orig"]]
                sc = E15.score_quasileak(te_rows, {r["id"]: r for r in oof_outputs_by_view["orig"]}, {r["id"]: r for r in oof_outputs_by_view["reas"]}, n_boot=50)
                print(f"  === [TEST {bb_name}/{bench}/{arm} s{seed}] Supp={sc['suppress_newly_hidden_group_pct']['mean']:.2f} Surf={sc['surface_newly_permitted_group_pct']['mean']:.2f} Joint={sc['joint_flip_selectivity_pct']['mean']:.2f} ===", flush=True)
            elif bench == "privasis":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["base"]]
                sc = E15.score_privasis_zero(te_rows, {r["id"]: r for r in oof_outputs_by_view["base"]}, {r["id"]: r for r in oof_outputs_by_view["smoothed"]}, n_boot=50)
                print(f"  === [OOF  {bb_name}/{bench}/{arm} s{seed}] Drop={sc['base']['drop_macro_pct']['mean']:.2f} AnyLeak={sc['base']['case_any_leak_pct']['mean']:.2f} Keep={sc['base']['keep_macro_pct']['mean']:.2f} Flip={sc['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f} ===", flush=True)
            elif bench == "peep":
                te_rows = [raw_rows[r["id"]] for r in oof_outputs_by_view["default"]]
                sc = E15.score_peep_slice(te_rows, {r["id"]: r for r in oof_outputs_by_view["default"]}, judges=None, n_boot=50)
                print(f"  === [TEST {bb_name}/{bench}/{arm} s{seed}] CaseLeak={sc['case_leak_pct']['mean']:.2f} ShareFM={sc['share_false_mask_pct']:.2f} ===", flush=True)
            elif bench == "redacbench":
                print(f"  === [OOF  {bb_name}/{bench}/{arm} s{seed}] Generated {len(oof_outputs_by_view['default'])} docs (awaiting gpt-oss-120b judge) ===", flush=True)

    return {"benchmark": bench, "elapsed_s": round(time.time() - t_b, 2), "selected_hp": selected_hp, "val_rows": val_rows, "diag_rows": diag_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2", choices=["BB1", "BB2"])
    ap.add_argument("--benchmarks", default="peep,redacbench,privasis,quasileak")
    ap.add_argument("--arms", default="B0,B1,B2-noJEPA,B2,B2-shuffle")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="all")
    ap.add_argument("--skip-hp-sweep", action="store_true")
    ap.add_argument("--fixed-lora-lr", type=float, default=None)
    ap.add_argument("--fixed-lambda-j", type=float, default=None)
    args = ap.parse_args()

    t_all = time.time()
    proto = C24.load_protocol(args.protocol)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    bb = proto["backbones"][args.backbone]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_val, all_diag = [], []
    summary = {"backbone": args.backbone, "arms": arms, "seeds": seeds, "benchmarks": {}}
    for b in benches:
        print(f"\n================ INTERNAL JEPA [{args.backbone} / {b} / {arms}] ================", flush=True)
        res = run_benchmark_internal(
            b, args.backbone, arms, seeds, proto, sm, tok, device=args.device,
            skip_hp_sweep=args.skip_hp_sweep, fixed_lora_lr=args.fixed_lora_lr, fixed_lambda_j=args.fixed_lambda_j,
        )
        all_val.extend(res["val_rows"])
        all_diag.extend(res["diag_rows"])
        summary["benchmarks"][b] = {"elapsed_s": res["elapsed_s"], "selected_hp": res["selected_hp"]}

    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    if all_val:
        C24.write_csv(met_dir / f"validation_internal_{args.backbone}_{args.tag}.csv", all_val)
    if all_diag:
        C24.write_csv(met_dir / f"diagnostics_internal_{args.backbone}_{args.tag}.csv", all_diag)
    summary["total_elapsed_s"] = round(time.time() - t_all, 2)
    C24.write_json(log_dir / f"internal_{args.backbone}_{args.tag}_summary.json", summary)
    print(f"\nW24_INTERNAL_DONE ({args.backbone} / {args.tag}) in {summary['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
