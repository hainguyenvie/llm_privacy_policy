"""Matched A1 (Bal-SFT control, zero L16 mask / zero aux loss) for Qwen3.5-9B cross-backbone head-to-head."""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w32_lmc_pilot as P32  # noqa: E402
import w32_lmc_r1 as R1  # noqa: E402
import w32_train_and_decode as T32  # noqa: E402


def train_a1_ctrl(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_val: str,
    device: str,
    arm: str = "A1-Ctrl",
    force: bool = False,
) -> dict[str, Any]:
    hp = proto["hyperparameters"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    seed = int(proto["seed"])
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    out_dir = P32.lmc_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    if (lora_out / "adapter_config.json").exists() and meta_out.exists() and not force:
        print(f"  [SKIP A1-Ctrl TRAIN] {model_key}/{bench}/{arm}/{fold_tag}", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _v, _a = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    train_units = [u for u in all_units if int(u["fold"]) != int(fold_val)] if is_oof else list(all_units)
    views_hash = D32.compute_views_hash(train_units)

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    units_per_step = max(1, eff_views // len(train_units[0]["views"]))

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))
    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    C25.seed_everything(seed)
    base = W28.load_backbone_model(mcfg, device=device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    C25.seed_everything(seed)
    llm = get_peft_model(base, T32._build_lora_cfg(mcfg, hp))

    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    llm.train()
    torch.cuda.reset_peak_memory_stats(device)
    hist = collections.defaultdict(list)
    print(f"\n==== [A1-Ctrl TRAIN {model_key} | {bench} | {fold_tag}] units={len(train_units)} steps={total_opt_steps} ====", flush=True)

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)
        resolved = []
        n_views_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            uv = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
            resolved.append(uv)
            n_views_in_step += len(uv)

        st_sft = 0.0
        for u_views in resolved:
            B = len(u_views)
            w_view = float(B) / float(max(1, n_views_in_step))
            seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
            max_l = max(len(s) for s in seqs)
            ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            am = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
            sft_l = []
            for bi, v in enumerate(u_views):
                plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
                ce = F.cross_entropy(vl, tgt, reduction="none")
                sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=True))
            l_sft = torch.stack(sft_l).mean()
            (w_view * l_sft).backward()
            st_sft += w_view * float(l_sft.item())
            del logits, sft_l, l_sft

        torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()
        hist["l_sft"].append(st_sft)
        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            print(f"  [{arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] sft={np.mean(hist['l_sft'][-25:]):.4f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "arm": arm,
        "views_hash": views_hash, "input_hashes": hashes, "opt_steps": total_opt_steps,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_s": round(time.time() - t0, 1), "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE A1-Ctrl TRAIN] {model_key}/{bench}/{fold_tag}: {meta['elapsed_s']}s", flush=True)
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen35_9b")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--fold", default="full")
    ap.add_argument("--arm", default="A1-Ctrl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    proto = D32.load_w32_protocol()
    train_a1_ctrl(proto, args.model, args.bench, args.fold, device=args.device, arm=args.arm)
    R1.decode_r1_cb(proto, args.model, args.bench, args.fold, device=args.device, arm=args.arm, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
