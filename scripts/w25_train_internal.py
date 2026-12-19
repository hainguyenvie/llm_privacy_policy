"""Week 25 Step E1 — Parameter-Matched Internal Training for M0 (SFT) and M3 (CR-JEPA).

Strict Execution Contract (Plan §6):
  - Runs ONLY after E0 passes (`e0_verdict == "PASS"` in `reports/week25_data/manifests/e0_target_lock.json`).
  - Trains ONLY authorized arms M0 (`L_SFT`) and M3 (`L_SFT + lambda_J * L_PC`, beta=2.0) on QuasiLeak train (800 pairs), seed 42.
  - M0 and M3 share 100% identical architecture, parameter count, initialization seed, source/reference IDs,
    complete-pair batching (4 pairs = 8 views per step, 1 pair = 2 views per microbatch), training order,
    optimizer, LR schedule, total updates, token budget, and native greedy decoding.
  - Evaluates STRICTLY on QuasiLeak validation (200 pairs = 400 views). The 500 historical test pairs remain LOCKED.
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w25_e0_target_audit as E0A  # noqa: E402


def _get_eos_ids(tok) -> set[int]:
    eids = {int(tok.eos_token_id)}
    for tname in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            eids.add(int(tid))
    return eids


def prepare_quasileak_pairs(tok, proto: dict[str, Any], lock: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build tokenized complete pairs (orig, reas) for QuasiLeak train (800) and val (200) ONLY."""
    pr = proto["prompts"]
    ds = proto["dataset"]
    cfg = proto["e1_training"]
    k_slots = int(cfg["num_query_slots"])
    max_seq = int(cfg["max_train_seq_len"])
    cap = int(ds["max_new_tokens_cap"])
    mult = float(ds["source_len_multiplier"])
    marg = int(ds["source_len_margin"])
    eos_id = int(tok.eos_token_id)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    refs_list = C25.load_jsonl(ROOT / proto["runs_dir"] / "references" / "quasileak_train_val_refs.jsonl")
    ref_map = {r["case_id"]: r for r in refs_list}

    def _gen_budget(text: str) -> int:
        src_toks = len(tok.encode(text, add_special_tokens=False))
        return max(64, min(cap, int(mult * src_toks + marg)))

    pairs_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        for row in ql_tv[sp]:
            did = row["id"]
            views = {}
            for v in ("orig", "reas"):
                cid = f"quasileak__{did}__{v}"
                ref = ref_map[cid]
                ans_ids = tok.encode(ref["y_edit"], add_special_tokens=False) + [eos_id]
                if len(ans_ids) > cap:
                    ans_ids = ans_ids[: cap - 1] + [eos_id]
                max_pre = max(512, max_seq - k_slots - len(ans_ids))
                lp = C25.build_internal_prefix_with_doc_bins(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"],
                    ref["policy"], ref["text"], k_slots=k_slots, max_prefix_len=max_pre,
                )
                views[v] = {
                    "case_id": cid,
                    "doc_id": did,
                    "profile_id": row["profile_id"],
                    "policy_view": v,
                    "prefix_ids": lp["prefix_ids"],
                    "doc_bin_spans": lp["doc_bin_spans"],
                    "slot_valid": lp["slot_valid"],
                    "answer_ids": ans_ids,
                    "gen_budget": _gen_budget(ref["text"]),
                    "prefix_truncated": lp["truncated"],
                }
            pairs_by_split[sp].append({
                "doc_id": did,
                "profile_id": row["profile_id"],
                "orig": views["orig"],
                "reas": views["reas"],
            })
    return pairs_by_split, ql_tv


def build_fresh_crjepa_wrapper(proto: dict[str, Any], latent_dim: int, seed: int, device: str) -> C25.InternalCRJEPAWrapper:
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    C25.seed_everything(seed)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    wrapper = C25.InternalCRJEPAWrapper(
        llm=llm,
        primary_layer=int(bb["primary_layer"]),
        hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(cfg["num_query_slots"]),
        latent_dim=int(latent_dim),
        predictor_width=int(cfg["predictor_width"]),
        predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]),
        predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
        query_init_std=float(cfg["query_init_std"]),
        anchor_bias_init_std=float(cfg["anchor_bias_init_std"]),
        w_up_init_std=float(cfg["w_up_init_std"]),
        gain_init=float(cfg["gain_init"]),
        gain_max=float(cfg["gain_max"]),
        rms_cap_c=float(cfg["rms_cap_c"]),
        rms_eps=float(cfg["rms_eps"]),
    ).to(device)
    return wrapper


def _group_grad_norm(params: list[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float(g.pow(2).sum().item())
    return math.sqrt(sq)


@torch.no_grad()
def evaluate_val_latent_diagnostics(
    wrapper: C25.InternalCRJEPAWrapper,
    val_pairs: list[dict[str, Any]],
    locked_tgt: dict[str, Any],
    raw_cache_fp: Path,
    proto: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Compute held-out validation residual prediction diagnostics (S_r, S_m, S_d, cosine, rank, var, hook norms)."""
    wrapper.eval()
    r_star_map = locked_tgt["r_star"]
    z0_map = locked_tgt["z0_doc"]
    bv_map = locked_tgt["bin_valid"]
    raw_cache = torch.load(raw_cache_fp, map_location="cpu", weights_only=False)

    # Compute train statistics for trivial controls & low-energy threshold
    tr_r_list, tr_z_list, tr_d_list = [], [], []
    for cid, rt in r_star_map.items():
        cm = raw_cache["case_meta"][cid]
        if cm["split"] == "train":
            bv = bv_map[cid]
            tr_r_list.append(rt[bv].float())
            tr_z_list.append((z0_map[cm["doc_id"]][bv].float() + rt[bv].float()))
            if cm["policy_view"] == "orig":
                c2 = f"quasileak__{cm['doc_id']}__reas"
                cv = bv & bv_map[c2]
                tr_d_list.append((0.5 * (rt - r_star_map[c2]))[cv].float())
    tr_mean_r = torch.cat(tr_r_list, dim=0).mean(dim=0)
    tr_mean_z = torch.cat(tr_z_list, dim=0).mean(dim=0)
    tr_d_cat = torch.cat(tr_d_list, dim=0)
    tr_mean_d = tr_d_cat.mean(dim=0)
    d_tr_e = tr_d_cat.pow(2).sum(dim=-1)
    nz_tr = d_tr_e[d_tr_e > 1e-6]
    d_thr = float(torch.quantile(nz_tr, float(proto["anchors_and_projection"]["low_energy_train_quantile"])).item()) if nz_tr.numel() else 1e-6

    # Extract predicted residuals on all 200 val pairs in batches
    all_views = []
    for p in val_pairs:
        all_views.append(p["orig"])
        all_views.append(p["reas"])
    bs = int(proto["e1_training"]["eval_batch_size"])
    pred_map: dict[str, torch.Tensor] = {}
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    for st in range(0, len(all_views), bs):
        sub = all_views[st : st + bs]
        rh, hst = wrapper.extract_prefill_residuals(
            [x["prefix_ids"] for x in sub],
            [x["doc_bin_spans"] for x in sub],
            [x["slot_valid"] for x in sub],
        )
        for bi, x in enumerate(sub):
            pred_map[x["case_id"]] = rh[bi].float()
        for k, v in hst.items():
            hook_acc[k].append(float(v))

    p1_l, p2_l, t1_l, t2_l, z0_l, cv_l, ed_l, af_l, ch_l, pids = [], [], [], [], [], [], [], [], [], []
    for p in val_pairs:
        did = p["doc_id"]
        c1, c2 = p["orig"]["case_id"], p["reas"]["case_id"]
        p1_l.append(pred_map[c1])
        p2_l.append(pred_map[c2])
        t1_l.append(r_star_map[c1].float())
        t2_l.append(r_star_map[c2].float())
        z0_l.append(z0_map[did].float())
        cv_l.append(bv_map[c1] & bv_map[c2])
        ed_l.append(raw_cache["anchor_has_edit"][c1] | raw_cache["anchor_has_edit"][c2])
        af_l.append(raw_cache["anchor_downstream"][c1] | raw_cache["anchor_downstream"][c2])
        ch_l.append(raw_cache["case_meta"][c1]["y_edit_hash"] != raw_cache["case_meta"][c2]["y_edit_hash"])
        pids.append(p["profile_id"])

    diag = E0A.evaluate_pair_predictions(
        name="val_student",
        r_hat_1=torch.stack(p1_l), r_hat_2=torch.stack(p2_l),
        r_star_1=torch.stack(t1_l), r_star_2=torch.stack(t2_l),
        z0_val=torch.stack(z0_l),
        common_valid=torch.stack(cv_l),
        edited_pair_mask=torch.stack(ed_l),
        affected_pair_mask=torch.stack(af_l),
        changed_doc_mask=torch.tensor(ch_l, dtype=torch.bool),
        profile_ids=pids,
        tr_mean_r=tr_mean_r, tr_mean_z=tr_mean_z, tr_mean_d=tr_mean_d,
        d_energy_thr=d_thr,
        n_boot=int(proto["bootstrap"]["n_resamples"]),
        seed=int(proto["bootstrap"]["seed"]),
    )
    diag["hook_val_stats_mean"] = {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()}
    return diag


@torch.no_grad()
def generate_val_outputs(
    wrapper: C25.InternalCRJEPAWrapper,
    tok,
    val_pairs: list[dict[str, Any]],
    batch_size: int = 16,
    intervention_mode: str = "none",
    intervention_map: dict[str, torch.Tensor] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic KV-cached batched greedy generation on QuasiLeak validation ONLY."""
    wrapper.eval()
    eos_ids = _get_eos_ids(tok)
    pad_id = int(tok.pad_token_id)

    items = []
    for p in val_pairs:
        items.append(p["orig"])
        items.append(p["reas"])

    n = len(items)
    order = sorted(range(n), key=lambda i: len(items[i]["prefix_ids"]))
    out_records: list[dict[str, Any] | None] = [None] * n
    hook_acc: dict[str, list[float]] = collections.defaultdict(list)
    t0 = time.time()
    idx = 0
    while idx < n:
        cur_p = len(items[order[idx]]["prefix_ids"])
        bs = max(batch_size, 24) if cur_p <= 1024 else (16 if cur_p <= 1800 else 8)
        b_orig = order[idx : idx + bs]
        idx += len(b_orig)

        p_list = [items[i]["prefix_ids"] for i in b_orig]
        d_list = [items[i]["doc_bin_spans"] for i in b_orig]
        v_list = [items[i]["slot_valid"] for i in b_orig]
        b_list = [items[i]["gen_budget"] for i in b_orig]
        itensor = None
        if intervention_map is not None:
            itensor = torch.stack([intervention_map[items[i]["case_id"]] for i in b_orig], dim=0)

        gens, hst = wrapper.generate_greedy_batched(
            p_list, d_list, v_list, b_list,
            eos_token_ids=eos_ids, pad_token_id=pad_id,
            intervention_mode=intervention_mode, intervention_tensor=itensor,
        )
        for k, v in hst.items():
            hook_acc[k].append(float(v))

        for orig_i, g in zip(b_orig, gens):
            raw_txt = tok.decode(g["generated_ids"], skip_special_tokens=True)
            clean_txt, flags = C24.clean_generated_sanitized_text(raw_txt)
            it = items[orig_i]
            out_records[orig_i] = {
                "id": it["doc_id"],
                "case_id": it["case_id"],
                "profile_id": it["profile_id"],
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

    gen_meta = {
        "n_views": n,
        "decode_elapsed_s": round(time.time() - t0, 2),
        "prefill_forwards": n,
        "total_decode_steps": sum(r["n_gen_tokens"] for r in out_records if r is not None),
        "hook_stats_mean": {k: round(float(np.mean(v)), 5) for k, v in hook_acc.items()},
    }
    return out_records, gen_meta  # type: ignore


def save_crjepa_checkpoint(wrapper: C25.InternalCRJEPAWrapper, ckpt_dir: Path, meta: dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(ckpt_dir / "lora")
    torch.save({
        "query_embeds": wrapper.query_embeds.detach().cpu(),
        "anchor_query_bias": wrapper.anchor_query_bias.detach().cpu(),
        "predictor": wrapper.predictor.state_dict(),
        "w_up": wrapper.w_up.state_dict(),
        "gain_raw": wrapper.gain_raw.detach().cpu(),
        "config": {
            "primary_layer": wrapper.primary_layer,
            "hidden_dim": wrapper.hidden_dim,
            "k_slots": wrapper.k_slots,
            "latent_dim": wrapper.latent_dim,
            "gain_max": wrapper.gain_max,
            "rms_cap_c": wrapper.rms_cap_c,
            "rms_eps": wrapper.rms_eps,
        },
        "meta": meta,
    }, ckpt_dir / "heads.pt")
    C25.write_json(ckpt_dir / "meta.json", meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--arm", required=True, choices=["M0", "M3"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    proto = C25.load_protocol(args.protocol)
    assert args.arm in proto["execution_contract"]["authorized_e1_arms"], f"Unauthorized arm: {args.arm}"
    assert proto["execution_contract"]["test_split_locked"] is True

    # Verify E0 passed before ANY training!
    lock_fp = ROOT / proto["repo_data_dir"] / "manifests" / "e0_target_lock.json"
    assert lock_fp.exists(), f"Missing E0 target lock: {lock_fp}"
    lock = json.loads(lock_fp.read_text(encoding="utf-8"))
    assert lock["e0_verdict"] == "PASS", f"Refusing to train E1 because E0 verdict is {lock['e0_verdict']}!"

    bb = proto["backbone"]
    cfg = proto["e1_training"]
    seed = int(cfg["seed"])
    lambda_j = float(cfg["m0_lambda_j"] if args.arm == "M0" else cfg["m3_lambda_j"])
    beta = float(cfg["m3_beta"])

    tgt_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    ckpt_dir = ROOT / proto["runs_dir"] / "checkpoints" / bb["id"] / "quasileak" / f"{args.arm}_s{seed}_final"
    san_dir = ROOT / proto["runs_dir"] / "sanitized" / bb["id"]
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    for d in (san_dir, log_dir, met_dir):
        d.mkdir(parents=True, exist_ok=True)

    summary_fp = log_dir / f"e1_{args.arm}_s{seed}_summary.json"
    val_orig_fp = san_dir / f"{args.arm}_s{seed}__quasileak_val_orig.jsonl"
    val_reas_fp = san_dir / f"{args.arm}_s{seed}__quasileak_val_reas.jsonl"
    if summary_fp.exists() and val_orig_fp.exists() and val_reas_fp.exists() and (ckpt_dir / "heads.pt").exists() and not args.force:
        print(f"[SKIP] {args.arm} s{seed} already completed -> {summary_fp}", flush=True)
        return

    print(f"================ W25 E1 TRAINING [{args.arm} | seed={seed} | lambda_J={lambda_j} | beta={beta} | {args.device}] ================", flush=True)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    locked_tgt = torch.load(tgt_dir / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
    r_star_map = locked_tgt["r_star"]
    bv_map = locked_tgt["bin_valid"]
    latent_dim = int(locked_tgt["latent_dim"])
    assert locked_tgt["n_test_targets"] == 0

    pairs_by_split, ql_tv = prepare_quasileak_pairs(tok, proto, lock)
    train_pairs = pairs_by_split["train"]
    val_pairs = pairs_by_split["val"]
    print(f"  Loaded {len(train_pairs)} complete train pairs ({len(train_pairs)*2} views) & {len(val_pairs)} val pairs (test split LOCKED)", flush=True)

    wrapper = build_fresh_crjepa_wrapper(proto, latent_dim=latent_dim, seed=seed, device=args.device)
    param_counts = wrapper.count_trainable_parameters()
    init_head_hash = C25.sha256_tensor_dict({
        "q": wrapper.query_embeds.detach().cpu(),
        "ab": wrapper.anchor_query_bias.detach().cpu(),
        "wup": wrapper.w_up.weight.detach().cpu(),
        "g": wrapper.gain_raw.detach().cpu(),
    })[:16]
    print(f"  Trainable params ({args.arm}): {param_counts} | init_head_hash={init_head_hash}", flush=True)

    # Identical parameter groups & AdamW optimizer for M0 and M3
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    pred_params = list(wrapper.predictor.parameters())
    wup_params = list(wrapper.w_up.parameters())
    gain_params = [wrapper.gain_raw]
    q_params = [wrapper.query_embeds]
    ab_params = [wrapper.anchor_query_bias]
    head_params = q_params + ab_params + pred_params + wup_params + gain_params

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(cfg["lora_lr"]), "weight_decay": float(cfg["lora_weight_decay"])},
        {"params": head_params, "lr": float(cfg["head_lr"]), "weight_decay": float(cfg["head_weight_decay"])},
    ])

    epochs = int(cfg["epochs"])
    eff_pairs = int(cfg["effective_batch_pairs"])
    assert int(cfg["micro_batch_pairs"]) == 1, "Microbatch is 1 complete pair (2 views) per forward"
    total_opt_steps = (len(train_pairs) * epochs + eff_pairs - 1) // eff_pairs
    warmup_steps = max(2, int(float(cfg["warmup_frac"]) * total_opt_steps))
    min_mult = float(cfg["lr_min_mult"])

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    rng = np.random.default_rng(seed)
    wrapper.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(args.device)
    t_train0 = time.time()

    step_logs: list[dict[str, Any]] = []
    opt_step = 0
    total_train_prefix_toks = 0
    total_train_answer_toks = 0
    pair_accum = 0
    acc_sft, acc_pc, acc_lm, acc_ld = [], [], [], []
    acc_hook: dict[str, list[float]] = collections.defaultdict(list)

    for ep in range(1, epochs + 1):
        # Deterministic identical pair ordering for M0 and M3
        order = rng.permutation(len(train_pairs)).tolist()
        for pos, pi in enumerate(order):
            pair = train_pairs[pi]
            v1, v2 = pair["orig"], pair["reas"]
            total_train_prefix_toks += len(v1["prefix_ids"]) + len(v2["prefix_ids"]) + 2 * wrapper.k_slots
            total_train_answer_toks += len(v1["answer_ids"]) + len(v2["answer_ids"])

            # Single 2-view forward per complete pair (exact identical compute path for M0 and M3!)
            res = wrapper.forward_train_batch(
                [v1["prefix_ids"], v2["prefix_ids"]],
                [v1["answer_ids"], v2["answer_ids"]],
                [v1["doc_bin_spans"], v2["doc_bin_spans"]],
                [v1["slot_valid"], v2["slot_valid"]],
            )
            l_sft = res["loss_sft"]

            # Always compute L_PC diagnostics (on detached r_hat for M0, live r_hat for M3!)
            t1 = r_star_map[v1["case_id"]].unsqueeze(0).to(device=args.device, dtype=torch.float32)
            t2 = r_star_map[v2["case_id"]].unsqueeze(0).to(device=args.device, dtype=torch.float32)
            cv = (bv_map[v1["case_id"]] & bv_map[v2["case_id"]]).unsqueeze(0).to(device=args.device, dtype=torch.bool)
            if args.arm == "M3" and lambda_j > 0.0:
                pc_out = C25.loss_counterfactual_residual(res["r_hat"][0:1], res["r_hat"][1:2], t1, t2, cv, beta=beta)
                loss = l_sft + lambda_j * pc_out["loss"]
            else:
                with torch.no_grad():
                    pc_out = C25.loss_counterfactual_residual(res["r_hat"][0:1].detach(), res["r_hat"][1:2].detach(), t1, t2, cv, beta=beta)
                loss = l_sft

            (loss / float(eff_pairs)).backward()
            acc_sft.append(float(l_sft.item()))
            acc_pc.append(float(pc_out["loss"].item()))
            acc_lm.append(float(pc_out["loss_m"].item()))
            acc_ld.append(float(pc_out["loss_d"].item()))
            for hk, hv in res["hook_stats"].items():
                acc_hook[hk].append(float(hv))
            pair_accum += 1

            is_last = (ep == epochs and pos == len(order) - 1)
            if pair_accum >= eff_pairs or is_last:
                # Separate pre-clip gradient norms (Plan §3.6)
                gn_lora = _group_grad_norm(lora_params)
                gn_pred = _group_grad_norm(pred_params)
                gn_wup = _group_grad_norm(wup_params)
                gn_gain = _group_grad_norm(gain_params)
                gn_q = _group_grad_norm(q_params)
                gn_ab = _group_grad_norm(ab_params)

                all_p = lora_params + head_params
                gn_tot = float(torch.nn.utils.clip_grad_norm_(all_p, float(cfg["grad_clip_norm"])).item())
                if not math.isfinite(gn_tot):
                    raise RuntimeError(f"Non-finite gradient norm in {args.arm} at step={opt_step}")

                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                rec = {
                    "step": opt_step,
                    "epoch": ep,
                    "lora_lr": opt.param_groups[0]["lr"],
                    "head_lr": opt.param_groups[1]["lr"],
                    "loss_sft": round(float(np.mean(acc_sft)), 5),
                    "loss_pc": round(float(np.mean(acc_pc)), 5),
                    "loss_m": round(float(np.mean(acc_lm)), 5),
                    "loss_d": round(float(np.mean(acc_ld)), 5),
                    "grad_norm_total": round(gn_tot, 5),
                    "grad_norm_lora": round(gn_lora, 5),
                    "grad_norm_predictor": round(gn_pred, 5),
                    "grad_norm_w_up": round(gn_wup, 5),
                    "grad_norm_gain": round(gn_gain, 6),
                    "grad_norm_query_embeds": round(gn_q, 5),
                    "grad_norm_anchor_bias": round(gn_ab, 5),
                    **{f"hook_{hk}": round(float(np.mean(hv)), 5) for hk, hv in acc_hook.items()},
                }
                step_logs.append(rec)
                if opt_step <= int(cfg["norm_inspect_first_n_steps"]) or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [{args.arm} step {opt_step:3d}/{total_opt_steps}] sft={rec['loss_sft']:.4f} pc={rec['loss_pc']:.4f} "
                        f"(m={rec['loss_m']:.4f} d={rec['loss_d']:.4f}) | g={rec['hook_gain']:.4f} inj/hq={rec['hook_inj_to_hq_ratio']:.4f} "
                        f"clip={rec['hook_clip_frac']:.3f} | gn(tot/lora/pred/wup/g)={rec['grad_norm_total']:.2f}/{rec['grad_norm_lora']:.2f}/"
                        f"{rec['grad_norm_predictor']:.2f}/{rec['grad_norm_w_up']:.2f}/{rec['grad_norm_gain']:.4f}",
                        flush=True,
                    )

                pair_accum = 0
                acc_sft.clear(); acc_pc.clear(); acc_lm.clear(); acc_ld.clear(); acc_hook.clear()

    train_elapsed_s = round(time.time() - t_train0, 2)
    peak_train_vram_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 2)
    wrapper.llm.gradient_checkpointing_disable()
    wrapper.eval()

    # Save training step logs CSV
    C25.write_csv(met_dir / f"e1_train_steps_{args.arm}_s{seed}.csv", step_logs)

    # Compute validation latent diagnostics
    print(f"=== [{args.arm}] Computing validation latent diagnostics ===", flush=True)
    val_latent_diag = evaluate_val_latent_diagnostics(
        wrapper, val_pairs, locked_tgt, tgt_dir / "quasileak_raw_states.pt", proto, args.device
    )
    print(
        f"  [{args.arm} VAL LATENT] MSE={val_latent_diag['mse_pred']:.4f} | "
        f"S_r(best)={val_latent_diag['skill_vs_best_trivial']['skill']} | "
        f"S_d={val_latent_diag['diff_skill_d']['skill']} | cos_d={val_latent_diag['diff_dir_cosine']['mean']} | "
        f"sign_d={val_latent_diag['diff_sign_agreement']['mean']} | varR={val_latent_diag['var_ratio']:.4f} | "
        f"eRank={val_latent_diag['pred_eff_rank']}/{val_latent_diag['target_eff_rank']} | hook={val_latent_diag['hook_val_stats_mean']}",
        flush=True,
    )

    # Save checkpoint BEFORE validation decoding so checkpoint is safely persisted
    train_summary = {
        "arm": args.arm,
        "seed": seed,
        "backbone": bb["id"],
        "revision": bb["revision"],
        "primary_layer": int(bb["primary_layer"]),
        "latent_dim": latent_dim,
        "projector_hash": lock["projector_hash"],
        "lambda_j": lambda_j,
        "beta": beta if args.arm == "M3" else None,
        "param_counts": param_counts,
        "init_head_hash": init_head_hash,
        "epochs": epochs,
        "actual_opt_steps": opt_step,
        "n_train_pairs": len(train_pairs),
        "n_train_views": len(train_pairs) * 2,
        "total_train_prefix_toks": total_train_prefix_toks,
        "total_train_answer_toks": total_train_answer_toks,
        "train_elapsed_s": train_elapsed_s,
        "peak_train_vram_gb": peak_train_vram_gb,
        "first20_mean_inj_to_hq_ratio": round(float(np.mean([r["hook_inj_to_hq_ratio"] for r in step_logs[:20]])), 5),
        "first20_mean_clip_frac": round(float(np.mean([r["hook_clip_frac"] for r in step_logs[:20]])), 5),
        "final_gain": round(float(wrapper.get_gain().item()), 6),
        "final_20_mean_sft_loss": round(float(np.mean([r["loss_sft"] for r in step_logs[-20:]])), 5),
        "final_20_mean_pc_loss": round(float(np.mean([r["loss_pc"] for r in step_logs[-20:]])), 5),
        "mean_grad_norm_lora": round(float(np.mean([r["grad_norm_lora"] for r in step_logs])), 5),
        "mean_grad_norm_predictor": round(float(np.mean([r["grad_norm_predictor"] for r in step_logs])), 5),
        "mean_grad_norm_w_up": round(float(np.mean([r["grad_norm_w_up"] for r in step_logs])), 5),
        "mean_grad_norm_gain": round(float(np.mean([r["grad_norm_gain"] for r in step_logs])), 6),
    }
    save_crjepa_checkpoint(wrapper, ckpt_dir, train_summary)

    # Generate sanitized validation outputs (STRICTLY validation ONLY — 200 pairs = 400 views!)
    print(f"=== [{args.arm}] Generating QuasiLeak VALIDATION outputs (200 pairs = 400 views, test LOCKED) ===", flush=True)
    torch.cuda.reset_peak_memory_stats(args.device)
    val_gens, gen_meta = generate_val_outputs(wrapper, tok, val_pairs, batch_size=int(cfg["eval_batch_size"]))
    gen_meta["peak_decode_vram_gb"] = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 2)

    orig_recs = [r for r in val_gens if r["policy_view"] == "orig"]
    reas_recs = [r for r in val_gens if r["policy_view"] == "reas"]
    C25.write_jsonl(val_orig_fp, orig_recs)
    C25.write_jsonl(val_reas_fp, reas_recs)

    val_score = C25.score_quasileak_full_validation(
        ql_tv["val"],
        {r["id"]: r for r in orig_recs},
        {r["id"]: r for r in reas_recs},
        n_boot=int(proto["bootstrap"]["n_resamples"]),
        seed=int(proto["bootstrap"]["seed"]),
    )
    vs = val_score["summary"]
    print(
        f"  === [VAL {args.arm} s{seed}] JointSel={vs['joint_sel_pct']:.2f}% | Supp={vs['suppress_pct']:.2f}% | "
        f"Surf={vs['surface_pct']:.2f}% | AllCues={vs['all_cues_suppress_pct']:.2f}% | Bal={vs['balanced_flip_pct']:.2f}% | "
        f"NH_d={vs['nh_delta_pp']:.2f} | NP_d={vs['np_delta_pp']:.2f} | empty={vs['empty_rate']} trunc={vs['trunc_rate']} "
        f"charRet={vs['char_ret_ratio']} ({gen_meta['decode_elapsed_s']}s) ===",
        flush=True,
    )

    out_summary = {
        "status": "COMPLETED",
        "total_elapsed_s": round(time.time() - t_all, 2),
        "train": train_summary,
        "val_decode": gen_meta,
        "val_metrics": vs,
        "val_latent_diagnostics": val_latent_diag,
        "artifacts": {
            "checkpoint_dir": str(ckpt_dir.relative_to(ROOT)),
            "val_orig_jsonl": str(val_orig_fp.relative_to(ROOT)),
            "val_reas_jsonl": str(val_reas_fp.relative_to(ROOT)),
        },
    }
    C25.write_json(summary_fp, out_summary)
    print(f"W25_E1_DONE ({args.arm} s{seed}) in {out_summary['total_elapsed_s']}s -> {summary_fp}", flush=True)


if __name__ == "__main__":
    main()
