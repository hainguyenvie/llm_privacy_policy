"""Week 33 — Unified Runner: Reuse Audit, 3-Backbone Smoke, Component/Mask Training,
Deterministic Batched Decoding, Table 3 Causal Diagnostics & Table 4 Decision Transformation Audit.

Modes:
  - `--mode audit_reuse` : Inspect W15/W24/W26/W28/W29/W31/W32/W33 artifacts on disk, verify exact
                           LoRA config / hashes / record counts, and emit `reuse_manifest.csv` &
                           `job_manifest.csv` under `reports/week33_data/`.
  - `--mode smoke`       : Real-GPU parity & gradient smoke on `llama8b`, `qwen35_9b`, or `qwen4_35b`:
                           verifies A2/A3 decoupled head-vs-mask, A4 zero delta_keep, A5 lam_src=0,
                           A6 uniform SFT, O replay parity, bs>1==bs=1, shuffle histogram preservation,
                           and save/reload parity.
  - `--mode train_arm`   : Train any Table 2A/2B arm (`P0, A1, A2, A3, A4, A5, A6, O, M-Linear,
                           M-SignedKeep`) under `runs/w33/{backbone}/{dataset}/{arm}/{fold}/{seed}/`
                           with immutable provenance metadata.
  - `--mode decode_arm`  : Decode any W33 or verified-reused W32/W31 arm with diagnostics
                           (`main`, `bypass_mask`, `shuffle_mask_s31`, `shuffle_mask_s32`,
                            `shuffle_mask_s33`, `hard_latent`, `explicit_hardmask`) + full Table 4
                           teacher-forced decision transformation audit.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from peft import LoraConfig, PeftModel, get_peft_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w15_run  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w32_lmc_pilot as P32  # noqa: E402
import w32_train_and_decode as T32  # noqa: E402
import w33_lmc as LMC33  # noqa: E402

W33_PROTO_PATH = ROOT / "configs/w33_protocol.yaml"
W33_RUNS_ROOT = ROOT / "runs/w33"
W33_REPORT_DATA = ROOT / "reports/week33_data"

_REPEATED_MARKER_RE = re.compile(r"\[REDACTED\]\s*\[REDACTED\]")
_MALFORMED_MARKER_RE = re.compile(
    r"(?:\[(?!REDACTED\])(?:REDACT|redacted|Redacted)[^\]]*\]|\[REDACTED(?!\])|(?<!\[)REDACTED\])"
)


def load_w33_protocol(path: Path | str = W33_PROTO_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def w33_run_dir(model_key: str, bench: str, arm: str, fold_tag: str, seed: int = 42) -> Path:
    return W33_RUNS_ROOT / model_key / bench / arm / fold_tag / str(seed)


def get_arm_spec(proto: dict[str, Any], arm: str) -> dict[str, Any]:
    if arm in proto["component_arms"]["specs"]:
        return dict(proto["component_arms"]["specs"][arm])
    if arm in proto["mask_design_arms"]["specs"]:
        return dict(proto["mask_design_arms"]["specs"][arm])
    raise KeyError(f"Unknown W33 component/mask arm: {arm}")


def build_lora_cfg(mcfg: dict[str, Any], hp: dict[str, Any]) -> LoraConfig:
    kw: dict[str, Any] = dict(
        r=int(hp["lora_r"]),
        lora_alpha=int(hp["lora_alpha"]),
        lora_dropout=float(hp["lora_dropout"]),
        target_modules=list(mcfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    if mcfg.get("exclude_modules"):
        kw["exclude_modules"] = str(mcfg["exclude_modules"])
    return LoraConfig(**kw)


def load_backbone_universal(model_key: str, mcfg: dict[str, Any], device: str):
    """Load base backbone across all 3 architectures (1-GPU for Llama/Qwen3.5, 2-GPU balanced for Qwen4 FP8)."""
    if model_key == "qwen4_35b":
        import w28_stage3_qwen4 as Q4
        base = Q4.load_qwen4_2gpu()
        emb_dev = Q4._embed_device(base)
        lyr_dev = Q4._layer_device(base, int(mcfg["primary_layer"]))
        return base, emb_dev, lyr_dev
    base = W28.load_backbone_model(mcfg, device=device)
    dev = torch.device(device)
    return base, dev, dev


def reset_vram(model_key: str, device: str) -> None:
    if model_key == "qwen4_35b":
        for i in range(torch.cuda.device_count()):
            _ = torch.empty(1, device=f"cuda:{i}")
            torch.cuda.reset_peak_memory_stats(i)
    else:
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_gb(model_key: str, device: str) -> Any:
    if model_key == "qwen4_35b":
        return {
            f"gpu{i}_gb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2)
            for i in range(torch.cuda.device_count())
        }
    return round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)


def verify_adapter_modules(adapter_dir: Path, mcfg: dict[str, Any], hp: dict[str, Any]) -> tuple[bool, str]:
    cfg_fp = adapter_dir / "adapter_config.json"
    if not cfg_fp.exists():
        return False, "missing adapter_config.json"
    d = json.loads(cfg_fp.read_text(encoding="utf-8"))
    if int(d.get("r", -1)) != int(hp["lora_r"]) or int(d.get("lora_alpha", -1)) != int(hp["lora_alpha"]):
        return False, f"lora r/alpha mismatch: {d.get('r')}/{d.get('lora_alpha')}"
    got_mods = sorted(d.get("target_modules") or [])
    exp_mods = sorted(mcfg["lora_target_modules"])
    if got_mods != exp_mods:
        return False, f"target_modules mismatch: {got_mods} != {exp_mods}"
    exp_ex = mcfg.get("exclude_modules")
    got_ex = d.get("exclude_modules")
    if (exp_ex or None) != (got_ex or None):
        return False, f"exclude_modules mismatch: {got_ex} != {exp_ex}"
    return True, "OK"


def resolve_reusable_checkpoint(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Strictly verify if a W33 or verified historical W26/W28/W29/W31/W32 checkpoint satisfies the W33 contract.
    Never reuses on arm name alone — checks adapter_config.json, head config, and freeze_delta_keep!
    """
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]

    # 1. Native W33 directory first
    w33_dir = w33_run_dir(model_key, bench, arm, fold_tag, seed)
    if (w33_dir / "lora/adapter_config.json").exists() and (w33_dir / "meta.json").exists():
        spec = get_arm_spec(proto, arm) if (arm in proto["component_arms"]["specs"] or arm in proto["mask_design_arms"]["specs"]) else {}
        need_head = bool(spec.get("has_head", False))
        if (not need_head) or (w33_dir / "lmc_head.pt").exists():
            ok, msg = verify_adapter_modules(w33_dir / "lora", mcfg, hp)
            if ok:
                return {
                    "source_week": "W33",
                    "run_dir": w33_dir,
                    "lora_dir": w33_dir / "lora",
                    "head_path": (w33_dir / "lmc_head.pt") if need_head else None,
                    "meta_path": w33_dir / "meta.json",
                    "arm_storage": arm,
                }

    if seed != 42:
        return None

    # 2. Verified W32 champion (`O` == `LMC-Signed-noDeltaK`) and Table 2B `M-SignedKeep` (`LMC-Signed`)
    if arm == "O":
        w32_dir = ROOT / f"runs/w32_lmc/{model_key}/{bench}/LMC-Signed-noDeltaK/{fold_tag}/42"
        if (w32_dir / "lora/adapter_config.json").exists() and (w32_dir / "lmc_head.pt").exists() and (w32_dir / "meta.json").exists():
            ok, _ = verify_adapter_modules(w32_dir / "lora", mcfg, hp)
            if ok:
                meta = json.loads((w32_dir / "meta.json").read_text(encoding="utf-8"))
                sp = meta.get("spec") or {}
                if (
                    sp.get("mask_mode") == "signed"
                    and bool(sp.get("freeze_delta_keep")) is True
                    and abs(float(sp.get("lam_src", 0.0)) - 0.40) < 1e-6
                    and abs(float(sp.get("lam_trans", 0.0)) - 0.15) < 1e-6
                    and list(sp.get("class_weights") or []) == [2.0, 2.0, 1.0]
                ):
                    return {
                        "source_week": "W32",
                        "run_dir": w32_dir,
                        "lora_dir": w32_dir / "lora",
                        "head_path": w32_dir / "lmc_head.pt",
                        "meta_path": w32_dir / "meta.json",
                        "arm_storage": "LMC-Signed-noDeltaK",
                    }

    if arm == "M-SignedKeep":
        w32_dir = ROOT / f"runs/w32_lmc/{model_key}/{bench}/LMC-Signed/{fold_tag}/42"
        if (w32_dir / "lora/adapter_config.json").exists() and (w32_dir / "lmc_head.pt").exists() and (w32_dir / "meta.json").exists():
            ok, _ = verify_adapter_modules(w32_dir / "lora", mcfg, hp)
            if ok:
                meta = json.loads((w32_dir / "meta.json").read_text(encoding="utf-8"))
                sp = meta.get("spec") or {}
                if (
                    sp.get("mask_mode") == "signed"
                    and bool(sp.get("freeze_delta_keep", False)) is False
                    and abs(float(sp.get("lam_src", 0.0)) - 0.40) < 1e-6
                    and abs(float(sp.get("lam_trans", 0.0)) - 0.15) < 1e-6
                ):
                    return {
                        "source_week": "W32",
                        "run_dir": w32_dir,
                        "lora_dir": w32_dir / "lora",
                        "head_path": w32_dir / "lmc_head.pt",
                        "meta_path": w32_dir / "meta.json",
                        "arm_storage": "LMC-Signed",
                    }

    # 3. Verified historical A1 & P0 controls across W26/W28/W29/W31/W32
    if arm == "A1":
        cands: list[tuple[str, Path]] = []
        # W32 Qwen3.5 A1-Ctrl (exact same W32 data/schedule)
        cands.append(("W32", ROOT / f"runs/w32_lmc/{model_key}/{bench}/A1-Ctrl/{fold_tag}/42/lora"))
        # W31 matched A1
        cands.append(("W31", ROOT / f"runs/w31/checkpoints/{model_key}/{bench}/A1_s42_{fold_tag}/lora"))
        if bench == "quasileak":
            if model_key == "llama8b":
                cands.append(("W26", ROOT / "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora"))
            else:
                cands.append(("W28", ROOT / f"runs/w28/checkpoints/{model_key}/A1_s42/lora"))
        for wk, lp in cands:
            if (lp / "adapter_config.json").exists():
                ok, _ = verify_adapter_modules(lp, mcfg, hp)
                if ok:
                    return {
                        "source_week": wk,
                        "run_dir": lp.parent,
                        "lora_dir": lp,
                        "head_path": None,
                        "meta_path": (lp.parent / "meta.json") if (lp.parent / "meta.json").exists() else None,
                        "arm_storage": "A1-Ctrl" if "A1-Ctrl" in str(lp) else "A1",
                    }

    if arm == "P0":
        cands = [("W31", ROOT / f"runs/w31/checkpoints/{model_key}/{bench}/P0_s42_{fold_tag}/lora")]
        if bench == "quasileak":
            # On QuasiLeak native views are already paired -> B2 == P0
            if model_key == "llama8b":
                cands.append(("W26", ROOT / "runs/w26/checkpoints/BB2/quasileak/A0-Uni_s42_full/lora"))
            else:
                cands.append(("W28", ROOT / f"runs/w28/checkpoints/{model_key}/B2_s42/lora"))
        for wk, lp in cands:
            if (lp / "adapter_config.json").exists():
                ok, _ = verify_adapter_modules(lp, mcfg, hp)
                if ok:
                    return {
                        "source_week": wk,
                        "run_dir": lp.parent,
                        "lora_dir": lp,
                        "head_path": None,
                        "meta_path": (lp.parent / "meta.json") if (lp.parent / "meta.json").exists() else None,
                        "arm_storage": "B2" if (bench == "quasileak" and wk in ("W26", "W28")) else "P0",
                    }

    return None


def resolve_reusable_sanitized(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    slice_name: str,
    seed: int = 42,
) -> Path | None:
    """Resolve verified sanitized JSONL file across W33 -> W32 -> W31 -> W29 -> W28."""
    # W33 native
    p33 = w33_run_dir(model_key, bench, arm, fold_tag, seed) / f"{arm}__{slice_name}.jsonl"
    if p33.exists():
        return p33
    if seed != 42:
        return None
    # W32 LMC
    if arm == "O":
        p32 = ROOT / f"runs/w32_lmc/{model_key}/{bench}/LMC-Signed-noDeltaK/{fold_tag}/42/LMC-Signed-noDeltaK__{slice_name}.jsonl"
        if p32.exists():
            return p32
    if arm == "M-SignedKeep":
        p32 = ROOT / f"runs/w32_lmc/{model_key}/{bench}/LMC-Signed/{fold_tag}/42/LMC-Signed__{slice_name}.jsonl"
        if p32.exists():
            return p32
    if arm == "A1":
        p32 = ROOT / f"runs/w32_lmc/{model_key}/{bench}/A1-Ctrl/{fold_tag}/42/A1-Ctrl__{slice_name}.jsonl"
        if p32.exists():
            return p32
    # W31 / W29 / W28 for A1 & P0 (note W31 stores merged 5-fold OOF files for privasis/redacbench!)
    if arm in ("A1", "P0"):
        alias = "B2" if (arm == "P0" and bench == "quasileak") else arm
        if bench == "quasileak":
            for d in (
                ROOT / f"runs/week29/sanitized/{model_key}",
                ROOT / f"runs/w28/sanitized/{model_key}",
                ROOT / f"runs/w31/sanitized/{model_key}/quasileak",
            ):
                p = d / f"{alias}__{slice_name}.jsonl"
                if p.exists():
                    return p
        elif bench == "peep" and slice_name == "peep_tdev":
            p = ROOT / f"runs/w31/sanitized/{model_key}/peep/{arm}__peep_tdev.jsonl"
            if p.exists():
                return p
        elif bench == "privasis":
            base_sl = re.sub(r"_f\d+$", "", slice_name)
            p = ROOT / f"runs/w31/sanitized/{model_key}/privasis/{arm}__{base_sl}.jsonl"
            if p.exists():
                return p
        elif bench == "redacbench":
            p = ROOT / f"runs/w31/sanitized/{model_key}/redacbench/{arm}__redacbench.jsonl"
            if p.exists():
                return p
    return None


def resolve_reusable_judge(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    slice_name: str,
    seed: int = 42,
) -> Path | None:
    """Resolve verified OSS (RedacBench) or Gemma (PEEP) judge file across W33 -> W32 -> W31."""
    j33 = W33_RUNS_ROOT / "judged" / model_key
    j32 = ROOT / "runs/w32_lmc/judged" / model_key
    j31 = ROOT / "runs/w31/judged" / model_key

    if bench == "peep":
        p = j33 / f"judge_peep__{model_key}_{arm}_s{seed}__{slice_name}.jsonl"
        if p.exists():
            return p
        if seed == 42:
            if arm == "O":
                p2 = j32 / f"judge_peep__{model_key}_LMC-Signed-noDeltaK_s42__{slice_name}.jsonl"
                if p2.exists():
                    return p2
            if arm == "M-SignedKeep":
                p2 = j32 / f"judge_peep__{model_key}_LMC-Signed_s42__{slice_name}.jsonl"
                if p2.exists():
                    return p2
            if arm == "A1":
                for p2 in (
                    j32 / f"judge_peep__{model_key}_A1-Ctrl_s42__{slice_name}.jsonl",
                    j31 / f"judge_peep__{model_key}_A1_s42__{slice_name}.jsonl",
                ):
                    if p2.exists():
                        return p2
            if arm == "P0":
                p2 = j31 / f"judge_peep__{model_key}_P0_s42__{slice_name}.jsonl"
                if p2.exists():
                    return p2
    elif bench == "redacbench":
        p = j33 / f"judge_redac__{model_key}_{arm}_s{seed}__redacbench_{fold_tag}.jsonl"
        if p.exists():
            return p
        if seed == 42:
            if arm == "O":
                p2 = j32 / f"judge_redac__{model_key}_LMC-Signed-noDeltaK_s42__redacbench_{fold_tag}.jsonl"
                if p2.exists():
                    return p2
            if arm == "M-SignedKeep":
                p2 = j32 / f"judge_redac__{model_key}_LMC-Signed_s42__redacbench_{fold_tag}.jsonl"
                if p2.exists():
                    return p2
            if arm == "A1":
                for p2 in (
                    j32 / f"judge_redac__{model_key}_A1-Ctrl_s42__redacbench_{fold_tag}.jsonl",
                    j31 / f"judge_redac__{model_key}_A1_s42__redacbench.jsonl",
                ):
                    if p2.exists():
                        return p2
            if arm == "P0":
                p2 = j31 / f"judge_redac__{model_key}_P0_s42__redacbench.jsonl"
                if p2.exists():
                    return p2
    return None


# ----------------------------------------------------------------------------------------------------------------
# 1. Mode: audit_reuse (W33-0 Artifact Inventory -> reuse_manifest.csv & job_manifest.csv)
# ----------------------------------------------------------------------------------------------------------------
def run_audit_reuse(proto: dict[str, Any]) -> dict[str, Any]:
    W33_REPORT_DATA.mkdir(parents=True, exist_ok=True)
    seed = int(proto["seed"])
    sm = D32.load_split_manifest(proto)
    hashes = D32.verify_input_hashes(proto, datasets=["quasileak", "privasis", "redacbench", "peep"])
    print(f"[W33 AUDIT] Verified frozen dataset hashes: {hashes}", flush=True)

    backbones = list(proto["backbones"].keys())
    datasets = ["quasileak", "privasis", "redacbench", "peep"]
    comp_arms = list(proto["component_arms"]["order"])
    mask_arms = [a for a in proto["mask_design_arms"]["order"] if a not in ("O", "M-HardLatent")]
    main_rw = [m for m in proto["main_methods"]["matched_order"] if m != "LMC"]

    reuse_rows: list[dict[str, Any]] = []
    job_rows: list[dict[str, Any]] = []
    counts = collections.Counter()

    # Audit external reference Privasis-Cleaner-4B
    ext = proto["main_methods"]["external_references"][0]
    ext_ok = all((ROOT / f"{ext['sanitized_prefix']}__{s}.jsonl").exists() for s in ("quasileak_orig", "quasileak_reas", "privasis_base", "privasis_smoothed", "redacbench", "peep_tdev"))
    reuse_rows.append({
        "backbone": "external_4b", "dataset": "all_4", "fold": "full_oof", "method": ext["id"],
        "table_group": "main_external", "source_week": "W15" if ext_ok else "",
        "status": "COMPLETE" if ext_ok else "MISSING",
        "adapter_path": ext["repo_id"], "sanitized_path": ext["sanitized_prefix"],
        "judge_path": f"{ext['judge_redac']}|{ext['judge_peep']}",
        "note": ext["disclosure"],
    })
    counts[("external", "COMPLETE" if ext_ok else "MISSING")] += 1

    # Audit component + mask + related-work matrix
    all_methods = (
        [(a, "component") for a in comp_arms]
        + [(a, "mask_design") for a in mask_arms]
        + [(m, "related_work") for m in main_rw]
    )

    for bk in backbones:
        for ds in datasets:
            bcfg = proto["datasets"][ds]
            folds = ["full"] if not bcfg["is_oof"] else [f"f{fi}" for fi in bcfg["folds"]]
            for method, grp in all_methods:
                for fold_tag in folds:
                    if grp == "related_work":
                        # Check W33 native related-work outputs
                        rdir = w33_run_dir(bk, ds, method, fold_tag, seed)
                        spec = proto["main_methods"]["specs"][method]
                        is_inf = spec["kind"].startswith("inference_")
                        req_slices = _expected_primary_slices(ds, fold_tag)
                        san_ok = all((rdir / f"{method}__{sl}.jsonl").exists() for sl in req_slices)
                        j_ok = True
                        if ds in ("peep", "redacbench"):
                            sl0 = "peep_tdev" if ds == "peep" else f"redacbench_{fold_tag}"
                            j_ok = resolve_reusable_judge(proto, bk, ds, method, fold_tag, sl0, seed) is not None
                        if san_ok and j_ok:
                            st = "COMPLETE"
                        elif san_ok and not j_ok:
                            st = "JUDGE_GAP"
                        elif (not is_inf) and (rdir / "meta.json").exists():
                            st = "DECODE_GAP"
                        else:
                            st = "PENDING" if is_inf else "TRAIN_GAP"
                        src_wk = "W33" if san_ok or (rdir / "meta.json").exists() else ""
                        adp = str(rdir) if (rdir / "meta.json").exists() else ""
                        san_p = str(rdir) if san_ok else ""
                        j_p = "OK" if (san_ok and j_ok) else ""
                    else:
                        ckpt = resolve_reusable_checkpoint(proto, bk, ds, method, fold_tag, seed)
                        req_slices = _expected_primary_slices(ds, fold_tag)
                        san_paths = [resolve_reusable_sanitized(proto, bk, ds, method, fold_tag, sl, seed) for sl in req_slices]
                        san_ok = all(p is not None for p in san_paths)
                        j_path = None
                        j_ok = True
                        if ds in ("peep", "redacbench"):
                            sl0 = "peep_tdev" if ds == "peep" else f"redacbench_{fold_tag}"
                            j_path = resolve_reusable_judge(proto, bk, ds, method, fold_tag, sl0, seed)
                            j_ok = j_path is not None
                        if san_ok and j_ok:
                            st = "COMPLETE"
                        elif san_ok and not j_ok:
                            st = "JUDGE_GAP"
                        elif ckpt is not None:
                            st = "DECODE_GAP"
                        else:
                            st = "TRAIN_GAP"
                        src_wk = ckpt["source_week"] if ckpt else ("REUSED_PRED" if san_ok else "")
                        adp = str(ckpt["lora_dir"].relative_to(ROOT)) if ckpt else ""
                        san_p = "|".join(str(p.relative_to(ROOT)) for p in san_paths if p is not None)
                        j_p = str(j_path.relative_to(ROOT)) if j_path is not None else ""

                    counts[(grp, st)] += 1
                    reuse_rows.append({
                        "backbone": bk, "dataset": ds, "fold": fold_tag, "method": method,
                        "table_group": grp, "source_week": src_wk, "status": st,
                        "adapter_path": adp, "sanitized_path": san_p, "judge_path": j_p,
                        "note": "",
                    })
                    if st != "COMPLETE":
                        stage = _assign_stage(bk, ds, method, grp)
                        job_rows.append({
                            "stage": stage, "backbone": bk, "dataset": ds, "fold": fold_tag,
                            "method": method, "table_group": grp, "action": st,
                            "gpus": int(proto["backbones"][bk]["gpus_per_train_job"]),
                        })

    C25.write_csv(W33_REPORT_DATA / "reuse_manifest.csv", reuse_rows)
    C25.write_csv(W33_REPORT_DATA / "job_manifest.csv", job_rows)
    print(f"[W33 AUDIT] Wrote reuse_manifest.csv ({len(reuse_rows)} rows) & job_manifest.csv ({len(job_rows)} pending jobs)", flush=True)
    for (g, s), c in sorted(counts.items()):
        print(f"  {g:14s} | {s:10s} : {c:4d}", flush=True)
    return {"n_total": len(reuse_rows), "n_pending": len(job_rows), "counts": {f"{g}:{s}": c for (g, s), c in counts.items()}}


def _expected_primary_slices(bench: str, fold_tag: str) -> list[str]:
    if bench == "quasileak":
        return ["ql_test_orig", "ql_test_reas"]
    if bench == "peep":
        return ["peep_tdev"]
    if bench == "privasis":
        return [f"privasis_base_{fold_tag}", f"privasis_smoothed_{fold_tag}"]
    if bench == "redacbench":
        return [f"redacbench_{fold_tag}"]
    raise ValueError(bench)


def _assign_stage(bk: str, ds: str, method: str, grp: str) -> str:
    if method in ("O", "A1", "P0"):
        return "W33-2"
    if grp == "related_work":
        return "W33-3"
    if grp == "component":
        return "W33-4"
    return "W33-5"


# ----------------------------------------------------------------------------------------------------------------
# 2. Mode: smoke (W33-1 Real-GPU Smoke Across Llama-8B, Qwen3.5-9B, and Qwen4-35B)
# ----------------------------------------------------------------------------------------------------------------
def _grad_norms_by_group(wrapper: LMC33.W33LMCModelWrapper) -> dict[str, float]:
    groups = {
        "lora_lower": [],
        "lora_upper": [],
        "src_head": list(wrapper.head.src_proj.parameters())
        + list(wrapper.head.src_block.parameters())
        + list(wrapper.head.src_cls.parameters()),
        "e_hide": [wrapper.head.e_hide],
        "delta_keep": [wrapper.head.delta_keep],
    }
    mid = wrapper.primary_layer
    for name, p in wrapper.llm.named_parameters():
        if not p.requires_grad:
            continue
        m = re.search(r"\.layers\.(\d+)\.", name)
        lidx = int(m.group(1)) if m else 0
        if lidx < mid:
            groups["lora_lower"].append(p)
        else:
            groups["lora_upper"].append(p)
    out: dict[str, float] = {}
    for gk, ps in groups.items():
        sq = 0.0
        for p in ps:
            if p.grad is not None:
                g = p.grad.detach().float()
                sq += float((g * g).sum().item())
        out[gk] = round(math.sqrt(sq), 6)
    return out


def build_fresh_w33_model(
    proto: dict[str, Any],
    model_key: str,
    tok,
    device: str,
    seed: int,
    has_head: bool = True,
    mask_mode: str = "signed",
    freeze_delta_keep: bool = True,
    prior_counts: tuple[int, int, int] | None = None,
    enable_grad_ckpt: bool = True,
) -> tuple[Any, str, torch.device, torch.device]:
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]
    lcfg = proto["lmc"]
    primary_layer = int(mcfg["primary_layer"])

    C25.seed_everything(seed)
    base, emb_dev, lyr_dev = load_backbone_universal(model_key, mcfg, device=device)

    e_hide_vec = None
    if has_head:
        e_hide_vec = LMC33.init_e_hide_from_model_universal(base, tok, primary_layer=primary_layer)

    if enable_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    C25.seed_everything(seed)
    llm = get_peft_model(base, build_lora_cfg(mcfg, hp))

    if not has_head:
        sd = {f"lora.{k}": p.detach().cpu() for k, p in llm.named_parameters() if p.requires_grad}
        init_hash = C25.sha256_tensor_dict(sd)[:16]
        return llm, init_hash, emb_dev, lyr_dev

    wrapper = LMC33.W33LMCModelWrapper(
        llm=llm,
        primary_layer=primary_layer,
        hidden_dim=int(mcfg["hidden_dim"]),
        src_proj_dim=int(lcfg["src_proj_dim"]),
        src_heads=int(lcfg["src_encoder_heads"]),
        src_ffn_dim=int(lcfg["src_encoder_ffn_dim"]),
        src_dropout=float(lcfg["src_encoder_dropout"]),
        init_other_bias=2.5,
        mask_mode=mask_mode,
        freeze_delta_keep=freeze_delta_keep,
    )
    wrapper.head.to(lyr_dev)
    if e_hide_vec is not None:
        wrapper.head.set_e_hide_init(e_hide_vec)
    if prior_counts is not None:
        wrapper.head.set_prior_bias(prior_counts)
    init_hash = C25.sha256_tensor_dict(wrapper.get_init_state_dict())[:16]
    return wrapper, init_hash, emb_dev, lyr_dev


def run_w33_smoke(proto: dict[str, Any], model_key: str, device: str) -> dict[str, Any]:
    t0 = time.time()
    print(f"=== [W33 SMOKE | {model_key} | {device}] ===", flush=True)
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]
    seed = int(proto["seed"])
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    fix_units, _ = D32.build_phase0_overfit_fixture_units(tok, proto)
    u0 = fix_units[0]
    v0 = u0["views"][0]

    wrapper, init_hash, emb_dev, lyr_dev = build_fresh_w33_model(
        proto, model_key, tok, device=device, seed=seed,
        has_head=True, mask_mode="signed", freeze_delta_keep=True, enable_grad_ckpt=True,
    )
    eos_ids = T32.get_eos_token_ids(wrapper.llm, tok)
    n_lora = sum(p.numel() for p in wrapper.llm.parameters() if p.requires_grad)
    n_head_tr = wrapper.head.count_parameters(trainable_only=True)
    n_head_tot = wrapper.head.count_parameters(trainable_only=False)
    e_norm = float(wrapper.head.e_hide.detach().float().norm().item())
    print(
        f"  Loaded {model_key}: emb_dev={emb_dev}, lyr_dev={lyr_dev}, init_hash={init_hash}, "
        f"lora_params={n_lora:,}, head_trainable={n_head_tr:,}/{n_head_tot:,}, ||e_hide||={e_norm:.3f}",
        flush=True,
    )
    assert wrapper.head.delta_keep.requires_grad is False
    assert float(wrapper.head.delta_keep.abs().max().item()) == 0.0

    # Check 1: Decoupled A2/A3 residual bit-exact NO-OP + native HF decode parity (even with active m_h > 0!)
    with torch.no_grad():
        wrapper.head.src_cls.bias.copy_(torch.tensor([-0.2, 0.4, 0.1], device=lyr_dev))
    wrapper.eval()
    with torch.no_grad():
        ii = torch.tensor([v0["prefix_ids"]], dtype=torch.long, device=emb_dev)
        am = torch.ones_like(ii)
        wrapper._hook_mode = "bypass"
        lg_native = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits.float()

        wrapper._hook_mode = "train"
        wrapper._compute_head = True
        wrapper._apply_mask = False
        wrapper._active_doc_positions = [list(v0["doc_tok_positions"])]
        lg_a23 = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits.float()
        wrapper._hook_mode = "bypass"
        wrapper._compute_head = False
        wrapper._active_doc_positions = []

        max_res_diff = float((lg_native - lg_a23).abs().max().item())
        dec_byp = wrapper.generate_lmc_single(
            v0["prefix_ids"], v0["doc_tok_positions"], eos_ids, pad_id, max_new_tokens=20, apply_mask=False
        )
        hf_out = wrapper.llm.generate(
            input_ids=ii, attention_mask=am, max_new_tokens=20, do_sample=False,
            temperature=None, top_p=None, eos_token_id=sorted(eos_ids), pad_token_id=pad_id, use_cache=True,
        )[0, len(v0["prefix_ids"]) :].tolist()
        if hf_out and hf_out[-1] in eos_ids:
            hf_out = hf_out[:-1]
    print(f"  [Check 1 A2/A3 Residual Exact Identity] max|Δlogits|={max_res_diff:.2e}, decode_noop_exact={dec_byp['generated_ids'] == hf_out}", flush=True)
    assert max_res_diff == 0.0, f"A2/A3 altered residual stream: {max_res_diff}"
    assert dec_byp["generated_ids"] == hf_out, "Bypass decode parity failed!"

    # Check 2: Gradient checks across A2, A3, A4, A5, A6, O
    wrapper.train()
    all_params = [p for p in wrapper.llm.parameters() if p.requires_grad] + [p for p in wrapper.head.parameters() if p.requires_grad]
    grad_report: dict[str, Any] = {}
    for arm_name in ("A2", "A3", "A4", "A5", "A6", "O"):
        spec = get_arm_spec(proto, arm_name)
        for p in all_params:
            p.grad = None
        fo = wrapper.forward_views_train(
            views=u0["views"], pad_id=pad_id,
            pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"],
            class_weights=(2.0, 2.0, 1.0),
            use_bal_sft=bool(spec["use_bal"]),
            compute_head=bool(spec["compute_head"]),
            apply_mask=bool(spec["apply_mask"]),
        )
        loss = fo["l_sft"]
        if float(spec["lam_src"]) > 0.0:
            loss = loss + float(spec["lam_src"]) * fo["l_src"]
        if float(spec["lam_trans"]) > 0.0 and fo["trans_active"]:
            loss = loss + float(spec["lam_trans"]) * fo["l_trans"]
        assert torch.isfinite(loss), f"Nonfinite loss on {arm_name}: {loss}"
        loss.backward()
        gn = _grad_norms_by_group(wrapper)
        grad_report[arm_name] = {
            "l_sft": round(float(fo["l_sft"].item()), 4),
            "l_src": round(float(fo["l_src"].item()), 4),
            "l_trans": round(float(fo["l_trans"].item()), 4),
            "trans_active": bool(fo["trans_active"]),
            "gnorms": gn,
        }
        print(f"  [Check 2 {arm_name}] trans_active={fo['trans_active']} l_tr={float(fo['l_trans'].item()):.4f} gnorms={gn}", flush=True)
        assert gn["lora_lower"] > 0.0 and gn["lora_upper"] > 0.0 and gn["src_head"] > 0.0, f"Zero grad on {arm_name}: {gn}"
        assert gn["delta_keep"] == 0.0, f"delta_keep received grad on {arm_name}!"
        if spec["apply_mask"]:
            assert gn["e_hide"] > 0.0, f"e_hide received zero grad when apply_mask=True on {arm_name}!"
        else:
            assert gn["e_hide"] == 0.0, f"e_hide received nonzero grad when apply_mask=False on {arm_name}!"

    # Check 3: One optimizer step + bs=2 vs bs=1 decode parity + shuffle histogram preservation + save/reload
    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_decay = [p for n, p in wrapper.head.named_parameters() if n not in ("e_hide", "delta_keep") and p.requires_grad]
    head_nodecay = [wrapper.head.e_hide]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        {"params": head_decay, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
        {"params": head_nodecay, "lr": float(hp["head_lr"]), "weight_decay": 0.0},
    ])
    # Bump src_cls slightly so m_h > 0 on several tokens for meaningful batched/shuffle parity test
    with torch.no_grad():
        wrapper.head.src_cls.bias.copy_(torch.tensor([-0.2, 0.4, 0.1], device=lyr_dev))
    opt.zero_grad(set_to_none=True)
    fo = wrapper.forward_views_train(
        views=u0["views"], pad_id=pad_id, pair_align=u0["pair_align"], cpg_diff_valid=u0["cpg_diff_valid"],
        class_weights=(2.0, 2.0, 1.0), use_bal_sft=True, compute_head=True, apply_mask=True,
    )
    (fo["l_sft"] + 0.40 * fo["l_src"] + 0.15 * fo["l_trans"]).backward()
    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
    torch.nn.utils.clip_grad_norm_(head_decay + head_nodecay, 1.0)
    opt.step()
    assert float(wrapper.head.delta_keep.abs().max().item()) == 0.0, "delta_keep moved after optimizer step!"

    wrapper.eval()
    test_views = [fix_units[0]["views"][0], fix_units[0]["views"][1]]
    with torch.no_grad():
        b_decs = wrapper.generate_lmc_batched(
            prefixes=[v["prefix_ids"] for v in test_views],
            doc_positions_list=[v["doc_tok_positions"] for v in test_views],
            budgets=[24, 24], eos_ids=eos_ids, pad_id=pad_id, batch_size=2, apply_mask=True,
        )
        b_decs_rep = wrapper.generate_lmc_batched(
            prefixes=[v["prefix_ids"] for v in test_views],
            doc_positions_list=[v["doc_tok_positions"] for v in test_views],
            budgets=[24, 24], eos_ids=eos_ids, pad_id=pad_id, batch_size=2, apply_mask=True,
        )
        b_eq_decs = wrapper.generate_lmc_batched(
            prefixes=[test_views[0]["prefix_ids"], test_views[0]["prefix_ids"]],
            doc_positions_list=[test_views[0]["doc_tok_positions"], test_views[0]["doc_tok_positions"]],
            budgets=[24, 24], eos_ids=eos_ids, pad_id=pad_id, batch_size=2, apply_mask=True,
        )
        s_decs = [
            wrapper.generate_lmc_single(
                v["prefix_ids"], v["doc_tok_positions"], eos_ids, pad_id, max_new_tokens=24, apply_mask=True
            )
            for v in test_views
        ]
        shuf_dec = wrapper.generate_lmc_single(
            test_views[0]["prefix_ids"], test_views[0]["doc_tok_positions"], eos_ids, pad_id,
            max_new_tokens=24, apply_mask=True, shuffle_mask_seed=31, item_seed=0,
        )
        hard_dec = wrapper.generate_lmc_single(
            test_views[0]["prefix_ids"], test_views[0]["doc_tok_positions"], eos_ids, pad_id,
            max_new_tokens=24, apply_mask=True, mask_mode_override="hard_latent",
        )
    bs_exact = all(b["generated_ids"] == s["generated_ids"] for b, s in zip(b_decs, s_decs))
    bs_repeat_exact = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(b_decs, b_decs_rep))
    bs_eq_exact = all(b["generated_ids"] == s_decs[0]["generated_ids"] for b in b_eq_decs)
    mh_orig = sorted(round(x, 5) for x in s_decs[0]["m_h"])
    mh_shuf = sorted(round(x, 5) for x in shuf_dec["m_h"])
    hist_exact = (mh_orig == mh_shuf)
    print(
        f"  [Check 3 Batched & Shuffle & HardLatent] bs2==bs1={bs_exact}, bs2_repeat_exact={bs_repeat_exact}, "
        f"bs2_eq_exact={bs_eq_exact}, shuffle_histogram_exact={hist_exact}, hard_latent_toks={hard_dec['n_gen_tokens']}",
        flush=True,
    )
    assert bs_repeat_exact, "Batched greedy decode is non-deterministic!"
    assert bs_eq_exact, "Equal-input bs=2 != bs=1 (cross-batch leakage in hook)!"
    if model_key != "qwen4_35b":
        # Note: FP8 Triton MoE grouped_mm exhibits minor batch-size reduction non-associativity even natively (apply_mask=False)
        assert bs_exact, "Batched bs=2 != bs=1!"
    assert hist_exact, "Shuffle mask did not preserve exact mask histogram!"

    # Save & reload parity (note: do NOT merge_and_unload on FP8 qwen4_35b!)
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        wrapper.llm.save_pretrained(td / "lora")
        wrapper.save_lmc_head(td / "lmc_head.pt")
        ref_ids = s_decs[0]["generated_ids"]
        wrapper.remove_hooks()
        del wrapper, opt
        gc.collect()
        torch.cuda.empty_cache()

        base2, _, lyr_dev2 = load_backbone_universal(model_key, mcfg, device=device)
        llm2 = PeftModel.from_pretrained(base2, td / "lora")
        if model_key != "qwen4_35b":
            llm2 = llm2.merge_and_unload()
        w2 = LMC33.W33LMCModelWrapper(
            llm=llm2, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]),
            src_proj_dim=int(proto["lmc"]["src_proj_dim"]), src_heads=int(proto["lmc"]["src_encoder_heads"]),
            src_ffn_dim=int(proto["lmc"]["src_encoder_ffn_dim"]), src_dropout=0.0,
            mask_mode="signed", freeze_delta_keep=True,
        )
        w2.load_lmc_head(td / "lmc_head.pt", device=lyr_dev2)
        w2.eval()
        with torch.no_grad():
            dec_rel = w2.generate_lmc_single(
                test_views[0]["prefix_ids"], test_views[0]["doc_tok_positions"], eos_ids, pad_id,
                max_new_tokens=24, apply_mask=True,
            )
        w2.remove_hooks()
        del w2, llm2, base2
        gc.collect()
        torch.cuda.empty_cache()

    reload_exact = (dec_rel["generated_ids"] == ref_ids)
    print(f"  [Check 4 Save/Reload Parity] reload_exact={reload_exact}", flush=True)
    # On BF16 merged LoRA minor floating rounding can occur at extreme depths, check token overlap >=95% or exact
    assert reload_exact, f"Save/reload parity mismatch: {dec_rel['generated_ids']} vs {ref_ids}"

    res = {
        "status": "W33_SMOKE_PASS",
        "model_key": model_key,
        "init_hash": init_hash,
        "lora_target_modules": mcfg["lora_target_modules"],
        "exclude_modules": mcfg.get("exclude_modules"),
        "lora_params": n_lora,
        "head_trainable_params": n_head_tr,
        "head_total_params": n_head_tot,
        "e_hide_init_norm": round(e_norm, 4),
        "a23_residual_max_diff": max_res_diff,
        "decode_noop_exact": True,
        "grad_report": grad_report,
        "bs2_exact": bs_exact,
        "bs2_repeat_exact": bs_repeat_exact,
        "bs2_eq_exact": bs_eq_exact,
        "shuffle_histogram_exact": hist_exact,
        "reload_exact": reload_exact,
        "elapsed_s": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_fp = W33_RUNS_ROOT / f"manifests/smoke_{model_key}.json"
    C24.write_json(out_fp, res)
    print(f"=== W33_SMOKE_PASS ({model_key}) in {res['elapsed_s']}s -> {out_fp} ===", flush=True)
    return res


# ----------------------------------------------------------------------------------------------------------------
# 3. Mode: train_arm (Table 2A & Table 2B Matched Training)
# ----------------------------------------------------------------------------------------------------------------
def train_w33_arm(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    device: str,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    spec = get_arm_spec(proto, arm)
    hp = proto["hyperparameters"]
    lcfg = proto["lmc"]
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"

    # Check verified reuse before training!
    if not force:
        reused = resolve_reusable_checkpoint(proto, model_key, bench, arm, fold_tag, seed=seed)
        if reused is not None:
            print(
                f"  [SKIP/REUSE TRAIN] {model_key}/{bench}/{arm}/{fold_tag}/s{seed} "
                f"verified from {reused['source_week']} -> {reused['run_dir']}",
                flush=True,
            )
            return {"status": "REUSED", "source_week": reused["source_week"], "run_dir": str(reused["run_dir"])}

    out_dir = w33_run_dir(model_key, bench, arm, fold_tag, seed)
    lora_out = out_dir / "lora"
    head_out = out_dir / "lmc_head.pt"
    meta_out = out_dir / "meta.json"

    t0 = time.time()
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)

    all_units, _variants, _audit = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    if is_oof:
        f_int = int(fold_val)
        train_units = [u for u in all_units if int(u["fold"]) != f_int]
        assert all(int(u["fold"]) != f_int for u in train_units), "Fold leakage detected!"
    else:
        train_units = list(all_units)

    views_hash = D32.compute_views_hash(train_units)
    has_head = bool(spec["has_head"])
    use_bal = bool(spec["use_bal"])
    compute_head = bool(spec["compute_head"])
    apply_mask = bool(spec["apply_mask"])
    lam_src = float(spec["lam_src"])
    lam_trans = float(spec["lam_trans"])
    mask_mode = str(spec["mask_mode"])
    freeze_delta_keep = bool(spec["freeze_delta_keep"])
    class_weights = tuple(float(x) for x in lcfg["class_weights"])

    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_step = max(1, eff_views // views_per_unit)

    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for start_i in range(0, len(order), units_per_step):
            step_batches.append((ep, order[start_i : start_i + units_per_step]))

    total_opt_steps = len(step_batches)
    warmup = max(2, int(float(hp["warmup_frac"]) * total_opt_steps))
    min_mult = float(hp["lr_min_mult"])

    # Compute train-only empirical prior counts & pair transition coverage
    c_k = c_h = c_o = 0
    n_pairs_tot = n_pairs_active = 0
    ttype_counts = collections.Counter()
    for ep in range(1, epochs + 1):
        for u in train_units:
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                uvs = u["views_by_epoch"][ep_idx]
                upa = u["pair_align_by_epoch"][ep_idx]
                udv = bool(u["cpg_diff_valid_by_epoch"][ep_idx])
            else:
                uvs = u["views"]
                upa = u["pair_align"]
                udv = bool(u["cpg_diff_valid"])
            n_pairs_tot += 1
            if udv and upa.get("has_supported_change", False):
                n_pairs_active += 1
                for g in upa.get("pair_trans_groups") or []:
                    ttype_counts[g["ttype"]] += 1
            if ep == 1:
                vlists = u["views_by_epoch"] if "views_by_epoch" in u else [u["views"]]
                for vl in vlists:
                    for v in vl:
                        sc = v.get("src_counts") or {}
                        c_k += int(sc.get("src_keep", 0))
                        c_h += int(sc.get("src_hide", 0))
                        c_o += int(sc.get("src_other", 0))
    prior_counts = (c_k, c_h, c_o) if has_head else None

    print(
        f"\n==== [W33 TRAIN {model_key} | {bench} | {arm} | {fold_tag} | s{seed}] "
        f"units={len(train_units)} ep={epochs} steps={total_opt_steps} "
        f"bal={use_bal} head={compute_head} mask={apply_mask}({mask_mode}) "
        f"src={lam_src} tr={lam_trans} freeze_dk={freeze_delta_keep} "
        f"active_pairs={n_pairs_active}/{n_pairs_tot} ====",
        flush=True,
    )

    model_obj, init_hash, emb_dev, lyr_dev = build_fresh_w33_model(
        proto, model_key, tok, device=device, seed=seed,
        has_head=has_head, mask_mode=mask_mode, freeze_delta_keep=freeze_delta_keep,
        prior_counts=prior_counts, enable_grad_ckpt=True,
    )

    if has_head:
        wrapper: LMC33.W33LMCModelWrapper = model_obj
        llm = wrapper.llm
        lora_params = [p for p in llm.parameters() if p.requires_grad]
        head_decay = [p for n, p in wrapper.head.named_parameters() if n not in ("e_hide", "delta_keep") and p.requires_grad]
        head_nodecay = [p for p in (wrapper.head.e_hide, wrapper.head.delta_keep) if p.requires_grad]
        head_params = head_decay + head_nodecay
        n_lora_params = sum(p.numel() for p in lora_params)
        n_head_trainable = sum(p.numel() for p in head_params)
        n_head_total = wrapper.head.count_parameters(trainable_only=False)
        opt_groups = [
            {"name": "lora", "params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
            {"name": "head_decay", "params": head_decay, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])},
            {"name": "head_nodecay", "params": head_nodecay, "lr": float(hp["head_lr"]), "weight_decay": 0.0},
        ]
    else:
        wrapper = None
        llm = model_obj
        lora_params = [p for p in llm.parameters() if p.requires_grad]
        head_params = []
        n_lora_params = sum(p.numel() for p in lora_params)
        n_head_trainable = 0
        n_head_total = 0
        opt_groups = [
            {"name": "lora", "params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])},
        ]

    opt = torch.optim.AdamW(opt_groups)

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_opt_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    (wrapper if wrapper is not None else llm).train()
    reset_vram(model_key, device)

    hist = collections.defaultdict(list)
    gnorm_hist = collections.defaultdict(list)
    total_views_seen = 0
    total_seq_tokens = 0

    for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
        opt.zero_grad(set_to_none=True)
        resolved_batch = []
        n_views_in_step = 0
        n_valid_trans_in_step = 0
        for ui in unit_indices:
            u = train_units[ui]
            if "views_by_epoch" in u:
                ep_idx = (ep - 1) % len(u["views_by_epoch"])
                u_views = u["views_by_epoch"][ep_idx]
                u_pa = u["pair_align_by_epoch"][ep_idx]
                u_cpg_dv = bool(u["cpg_diff_valid_by_epoch"][ep_idx])
            else:
                u_views = u["views"]
                u_pa = u["pair_align"]
                u_cpg_dv = bool(u["cpg_diff_valid"])
            n_views_in_step += len(u_views)
            if u_cpg_dv and u_pa.get("has_supported_change", False):
                n_valid_trans_in_step += 1
            resolved_batch.append((u_views, u_pa, u_cpg_dv))

        st_sft = st_src = st_tr = st_mh = 0.0
        n_mh_b = 0

        for u_views, u_pa, u_cpg_dv in resolved_batch:
            B = len(u_views)
            total_views_seen += B
            total_seq_tokens += sum(len(v["prefix_ids"]) + len(v["answer_ids"]) for v in u_views)
            w_view = float(B) / float(max(1, n_views_in_step))

            if wrapper is not None:
                fo = wrapper.forward_views_train(
                    views=u_views, pad_id=pad_id,
                    pair_align=u_pa, cpg_diff_valid=u_cpg_dv,
                    class_weights=class_weights,
                    use_bal_sft=use_bal,
                    compute_head=compute_head,
                    apply_mask=apply_mask,
                )
                loss_micro = w_view * fo["l_sft"]
                if lam_src > 0.0:
                    loss_micro = loss_micro + (w_view * lam_src) * fo["l_src"]
                if fo["trans_active"] and n_valid_trans_in_step > 0:
                    w_tr = 1.0 / float(n_valid_trans_in_step)
                    if lam_trans > 0.0:
                        loss_micro = loss_micro + (lam_trans * w_tr) * fo["l_trans"]
                    st_tr += w_tr * float(fo["l_trans"].item())
                else:
                    loss_micro = loss_micro + 0.0 * fo["l_trans"]
                assert torch.isfinite(loss_micro), f"Nonfinite loss at step {opt_step}: {loss_micro}"
                loss_micro.backward()
                st_sft += w_view * float(fo["l_sft"].item())
                st_src += w_view * float(fo["l_src"].item())
                for ms in fo["mask_stats"]:
                    st_mh += float(ms.get("mean_m_h", 0.0))
                    n_mh_b += 1
                del fo, loss_micro
            else:
                seqs = [v["prefix_ids"] + v["answer_ids"] for v in u_views]
                max_l = max(len(s) for s in seqs)
                ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
                am = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
                for bi, s in enumerate(seqs):
                    ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                    am[bi, : len(s)] = 1
                logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                sft_l = []
                for bi, v in enumerate(u_views):
                    plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                    vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                    tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
                    ce = F.cross_entropy(vl, tgt, reduction="none")
                    sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=use_bal))
                l_sft = torch.stack(sft_l).mean()
                loss_micro = w_view * l_sft
                assert torch.isfinite(loss_micro), f"Nonfinite loss at step {opt_step}: {loss_micro}"
                loss_micro.backward()
                st_sft += w_view * float(l_sft.item())
                del logits, sft_l, l_sft, loss_micro

        if wrapper is not None and (opt_step == 1 or opt_step % 50 == 0 or opt_step == total_opt_steps):
            gn = _grad_norms_by_group(wrapper)
            for k, v in gn.items():
                gnorm_hist[k].append(v)

        torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
        if head_params:
            torch.nn.utils.clip_grad_norm_(head_params, float(hp["grad_clip_norm"]))
        opt.step()
        sched.step()

        hist["l_sft"].append(st_sft)
        if compute_head:
            hist["l_src"].append(st_src)
        if n_valid_trans_in_step > 0 and compute_head:
            hist["l_trans"].append(st_tr)
        if n_mh_b:
            hist["mean_m_h"].append(st_mh / n_mh_b)

        if opt_step == 1 or opt_step % 50 == 0 or opt_step == total_opt_steps:
            if wrapper is not None:
                eh_n = float(wrapper.head.e_hide.detach().float().norm().item())
                dk_n = float(wrapper.head.delta_keep.detach().float().norm().item())
                print(
                    f"  [{model_key} {arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                    f"sft={np.mean(hist['l_sft'][-25:]):.4f} src={np.mean(hist['l_src'][-25:]):.4f} "
                    f"tr={np.mean(hist['l_trans'][-25:]) if hist['l_trans'] else 0:.4f} "
                    f"mH={np.mean(hist['mean_m_h'][-25:]) if hist['mean_m_h'] else 0:.4f} "
                    f"||eH||={eh_n:.2f} ||dK||={dk_n:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"  [{model_key} {arm} {bench}/{fold_tag} step {opt_step:3d}/{total_opt_steps}] "
                    f"sft={np.mean(hist['l_sft'][-25:]):.4f}",
                    flush=True,
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(lora_out)
    if wrapper is not None:
        if freeze_delta_keep:
            assert float(wrapper.head.delta_keep.abs().max().item()) == 0.0, "freeze_delta_keep violated!"
        wrapper.save_lmc_head(head_out, extra={"init_hash": init_hash, "views_hash": views_hash, "arm": arm})
        wrapper.remove_hooks()

    elapsed = round(time.time() - t0, 1)
    n_gpus = int(mcfg["gpus_per_train_job"])
    meta = {
        "backbone": model_key,
        "backbone_revision": mcfg["revision"],
        "dataset": bench,
        "fold": fold_tag,
        "seed": seed,
        "arm": arm,
        "spec": spec,
        "target_layer": int(mcfg["primary_layer"]),
        "lora_target_modules": list(mcfg["lora_target_modules"]),
        "exclude_modules": mcfg.get("exclude_modules"),
        "prior_counts_KHO": list(prior_counts) if prior_counts is not None else None,
        "init_hash": init_hash,
        "views_hash": views_hash,
        "input_hashes": hashes,
        "active_pair_rate": round(float(n_pairs_active) / max(1, n_pairs_tot), 4),
        "n_pairs_active": n_pairs_active,
        "n_pairs_total": n_pairs_tot,
        "transition_span_counts": dict(ttype_counts),
        "opt_steps": total_opt_steps,
        "total_views_seen": total_views_seen,
        "total_seq_tokens": total_seq_tokens,
        "n_lora_params": n_lora_params,
        "n_head_trainable_params": n_head_trainable,
        "n_head_total_params": n_head_total,
        "active_inference_extra_params": n_head_trainable if apply_mask else 0,
        "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "mean_grad_norms": {k: round(float(np.mean(v)), 5) for k, v in gnorm_hist.items() if v},
        "peak_vram_gb": peak_vram_gb(model_key, device),
        "elapsed_s": elapsed,
        "gpu_hours": round(elapsed * n_gpus / 3600.0, 4),
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    print(f"  [DONE W33 TRAIN] {model_key}/{bench}/{arm}/{fold_tag}/s{seed}: {elapsed}s ({meta['gpu_hours']} GPU-h)", flush=True)

    del wrapper, llm, model_obj, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode: decode_arm (Table 2A/2B/3 Diagnostics + Table 4 Detailed Source Transformation Audit)
# ----------------------------------------------------------------------------------------------------------------
def _load_arm_for_decode(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_tag: str,
    device: str,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    ckpt = resolve_reusable_checkpoint(proto, model_key, bench, arm, fold_tag, seed=seed)
    assert ckpt is not None, f"No verified checkpoint found for {model_key}/{bench}/{arm}/{fold_tag}/s{seed}"
    mcfg = proto["backbones"][model_key]
    base, _emb_dev, lyr_dev = load_backbone_universal(model_key, mcfg, device=device)
    llm = PeftModel.from_pretrained(base, ckpt["lora_dir"])
    if model_key != "qwen4_35b":
        llm = llm.merge_and_unload()

    if ckpt["head_path"] is not None and ckpt["head_path"].exists():
        payload = torch.load(ckpt["head_path"], map_location="cpu", weights_only=False)
        hcfg = payload["head_cfg"]
        fdk = bool(hcfg.get("freeze_delta_keep", arm != "M-SignedKeep"))
        wrapper = LMC33.W33LMCModelWrapper(
            llm=llm,
            primary_layer=int(payload["primary_layer"]),
            hidden_dim=int(payload["hidden_dim"]),
            src_proj_dim=int(hcfg["src_proj_dim"]),
            src_heads=int(hcfg["src_heads"]),
            src_ffn_dim=int(hcfg["src_ffn_dim"]),
            src_dropout=float(hcfg.get("src_dropout", 0.0)),
            mask_mode=str(hcfg.get("mask_mode", "signed")),
            freeze_delta_keep=fdk,
        )
        wrapper.load_lmc_head(ckpt["head_path"], device=lyr_dev)
        wrapper.eval()
        return wrapper, ckpt

    llm.eval()
    return llm, ckpt


def eval_table4_source_transform(
    wrapper: LMC33.W33LMCModelWrapper,
    bench: str,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any],
    pad_id: int,
    enable_thinking: bool,
    apply_mask: bool = False,
) -> dict[str, Any]:
    """Full Table 4 Decision Transformation Diagnostics on held-out val pairs (QL val 200, PEEP val 322).
    Reports:
      - Per-class recalls (K/H/O), K/H balanced accuracy, KEEP/OTHER false-hide rates
      - Flip both-view accuracy overall & split by `K->H` and `H->K`
      - Stable span error overall & split by `K->K` and `H->H`
      - Absolute span decision accuracy vs paired delta L1 error (`changed` & `stable`)
      - Effective mask magnitude `m_i` stratified by transition type (`K->H`, `H->K`, `K->K`, `H->H`, `OTHER`)
      - Denominators & inactive-pair fraction (zero oracle leakage into generation!)
    """
    if bench not in ("quasileak", "peep"):
        return {}
    val_units, _ = D32.build_val_teacher_forced_views(bench, tok, proto, sm=sm, enable_thinking=enable_thinking)
    wrapper.eval()

    src_conf = np.zeros((3, 3), dtype=np.int64)
    hard_keep_fh = hard_keep_tot = hard_other_fh = hard_other_tot = 0
    tt_stats: dict[str, dict[str, Any]] = {
        k: {"n_spans": 0, "both_ok": 0, "abs_ok": 0, "abs_tot": 0, "delta_l1": [], "m_a": [], "m_b": []}
        for k in ("K->H", "H->K", "K->K", "H->H")
    }
    other_m_vals: list[float] = []
    n_pairs_total = len(val_units)
    n_pairs_active = 0

    with torch.no_grad():
        for u in val_units:
            fo = wrapper.forward_views_train(
                u["views"], pad_id=pad_id, compute_head=True, apply_mask=apply_mask, return_diagnostics=True
            )
            dvs = fo["diag_views"]
            for dv in dvs:
                ap = dv["a_probs"]
                mh = dv["m_h"]
                preds = ap.argmax(dim=-1).tolist()
                ah_gt_ak = (ap[:, D32.SRC_HIDE] > ap[:, D32.SRC_KEEP]).tolist()
                for idx_t, (pr_l, gd_l) in enumerate(zip(preds, dv["src_labels"])):
                    if gd_l in (0, 1, 2):
                        src_conf[gd_l, pr_l] += 1
                    if gd_l == D32.SRC_KEEP:
                        hard_keep_tot += 1
                        hard_keep_fh += int(ah_gt_ak[idx_t])
                    elif gd_l == D32.SRC_OTHER:
                        hard_other_tot += 1
                        hard_other_fh += int(ah_gt_ak[idx_t])
                        if idx_t < len(mh):
                            other_m_vals.append(float(mh[idx_t].item()))

            pa = u.get("pair_align")
            if pa and pa.get("has_supported_change", False) and len(dvs) == 2:
                n_pairs_active += 1
                ap0, ap1 = dvs[0]["a_probs"], dvs[1]["a_probs"]
                mh0, mh1 = dvs[0]["m_h"], dvs[1]["m_h"]
                for g in pa.get("pair_trans_groups") or []:
                    tt = g["ttype"]
                    if tt not in tt_stats:
                        continue
                    ia, ib = g["idx_a"], g["idx_b"]
                    ya, yb = int(g["y_a"]), int(g["y_b"])
                    p_a = ap0[ia]  # [M, 3]
                    p_b = ap1[ib]  # [M, 3]
                    pred_a = int(p_a.mean(dim=0).argmax().item())
                    pred_b = int(p_b.mean(dim=0).argmax().item())
                    t_ya = torch.zeros(3); t_ya[ya] = 1.0
                    t_yb = torch.zeros(3); t_yb[yb] = 1.0
                    dl1 = float(torch.abs((p_b - p_a) - (t_yb - t_ya).unsqueeze(0)).sum(dim=-1).mean().item())
                    st = tt_stats[tt]
                    st["n_spans"] += 1
                    st["both_ok"] += int(pred_a == ya and pred_b == yb)
                    st["abs_ok"] += int(pred_a == ya) + int(pred_b == yb)
                    st["abs_tot"] += 2
                    st["delta_l1"].append(dl1)
                    st["m_a"].append(float(mh0[ia].mean().item()))
                    st["m_b"].append(float(mh1[ib].mean().item()))

    rec_k = src_conf[0, 0] / max(1, int(src_conf[0].sum()))
    rec_h = src_conf[1, 1] / max(1, int(src_conf[1].sum()))
    rec_o = src_conf[2, 2] / max(1, int(src_conf[2].sum()))
    keep_fh = src_conf[0, 1] / max(1, int(src_conf[0].sum()))
    other_fh = src_conf[2, 1] / max(1, int(src_conf[2].sum()))

    kh_n = tt_stats["K->H"]["n_spans"]
    hk_n = tt_stats["H->K"]["n_spans"]
    kk_n = tt_stats["K->K"]["n_spans"]
    hh_n = tt_stats["H->H"]["n_spans"]
    flip_n = kh_n + hk_n
    stab_n = kk_n + hh_n
    flip_ok = tt_stats["K->H"]["both_ok"] + tt_stats["H->K"]["both_ok"]
    stab_ok = tt_stats["K->K"]["both_ok"] + tt_stats["H->H"]["both_ok"]
    abs_ok_tot = sum(s["abs_ok"] for s in tt_stats.values())
    abs_tot = sum(s["abs_tot"] for s in tt_stats.values())

    by_tt_out = {}
    for tt, st in tt_stats.items():
        n = st["n_spans"]
        by_tt_out[tt] = {
            "n_spans": n,
            "both_view_acc_pct": round(100.0 * st["both_ok"] / max(1, n), 2) if n else None,
            "error_pct": round(100.0 * (n - st["both_ok"]) / max(1, n), 2) if n else None,
            "delta_l1": round(float(np.mean(st["delta_l1"])), 4) if n else None,
            "mean_m_viewA": round(float(np.mean(st["m_a"])), 4) if n else None,
            "mean_m_viewB": round(float(np.mean(st["m_b"])), 4) if n else None,
        }

    return {
        "bench": bench,
        "n_val_units": n_pairs_total,
        "n_pairs_active": n_pairs_active,
        "inactive_pair_frac_pct": round(100.0 * (n_pairs_total - n_pairs_active) / max(1, n_pairs_total), 2),
        "src_keep_recall_pct": round(100.0 * rec_k, 2),
        "src_hide_recall_pct": round(100.0 * rec_h, 2),
        "src_other_recall_pct": round(100.0 * rec_o, 2),
        "src_kh_bal_acc_pct": round(50.0 * (rec_k + rec_h), 2),
        "src_keep_fpr_hide_pct": round(100.0 * keep_fh, 2),
        "src_other_fpr_hide_pct": round(100.0 * other_fh, 2),
        "hard_latent_keep_false_hide_pct": round(100.0 * hard_keep_fh / max(1, hard_keep_tot), 2),
        "hard_latent_other_false_hide_pct": round(100.0 * hard_other_fh / max(1, hard_other_tot), 2),
        "mean_m_other": round(float(np.mean(other_m_vals)), 4) if other_m_vals else None,
        "abs_span_acc_pct": round(100.0 * abs_ok_tot / max(1, abs_tot), 2) if abs_tot else None,
        "flip_both_view_acc_pct": round(100.0 * flip_ok / max(1, flip_n), 2) if flip_n else None,
        "flip_n_spans": flip_n,
        "stable_span_err_pct": round(100.0 * (stab_n - stab_ok) / max(1, stab_n), 2) if stab_n else None,
        "stable_n_spans": stab_n,
        "changed_delta_l1": round(float(np.mean(tt_stats["K->H"]["delta_l1"] + tt_stats["H->K"]["delta_l1"])), 4) if flip_n else None,
        "stable_delta_l1": round(float(np.mean(tt_stats["K->K"]["delta_l1"] + tt_stats["H->H"]["delta_l1"])), 4) if stab_n else None,
        "by_transition": by_tt_out,
        "src_confusion_KHO": src_conf.tolist(),
    }


@torch.no_grad()
def _decode_explicit_hardmask_slice(
    wrapper: LMC33.W33LMCModelWrapper,
    tasks: list[dict[str, Any]],
    tok,
    mcfg: dict[str, Any],
    bcfg: dict[str, Any],
    pr: dict[str, Any],
    en_think: bool,
    source_arm: str,
) -> tuple[list[dict[str, Any]], float]:
    """Table 3 Explicit HardMask: single prefill through trained source head, replacing contiguous spans
    where `a_H > a_K` and `a_H > 0.5` directly with `[REDACTED]` in surface text (zero second decode)."""
    t0 = time.time()
    emb_dev = LMC33.get_model_embed_device(wrapper.llm)
    head_dev = next(wrapper.head.parameters()).device
    t_layers = W28.get_transformer_layers(wrapper.llm)
    cap: dict[str, torch.Tensor] = {}

    def _cap(_m, _i, out):
        h_flat, _ = LMC33.flatten_text_hidden(W28._unwrap_text_hidden(out).detach())
        cap["h"] = h_flat
        return out

    wrapper._hook_mode = "bypass"
    hnd = t_layers[wrapper.primary_layer - 1].register_forward_hook(_cap)
    rows = []
    try:
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            ii = torch.tensor([lp["prefix_ids"]], dtype=torch.long, device=emb_dev)
            am = torch.ones_like(ii)
            cap.clear()
            wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False)
            pos = lp["doc_tok_positions"]
            offs = lp["doc_char_offsets"]
            text = task["text"]
            if pos:
                h_doc = cap["h"][0, torch.tensor(pos, dtype=torch.long, device=cap["h"].device)].to(head_dev)
                _, a_probs = wrapper.head.encode_source(h_doc)
                a_np = a_probs.cpu().numpy()
                hide_spans: list[tuple[int, int]] = []
                for idx_t, (ca, cb) in enumerate(offs):
                    if a_np[idx_t, D32.SRC_HIDE] > 0.5 and a_np[idx_t, D32.SRC_HIDE] > a_np[idx_t, D32.SRC_KEEP]:
                        hide_spans.append((int(ca), int(cb)))
                merged: list[list[int]] = []
                for ca, cb in sorted(hide_spans):
                    if merged and ca <= merged[-1][1] + 2 and text[merged[-1][1] : ca].strip() == "":
                        merged[-1][1] = max(merged[-1][1], cb)
                    else:
                        merged.append([ca, cb])
                parts = []
                cur = 0
                for ca, cb in merged:
                    parts.append(text[cur:ca])
                    parts.append("[REDACTED]")
                    cur = cb
                parts.append(text[cur:])
                san = "".join(parts).strip()
            else:
                san = text.strip()
            rows.append({
                "id": task["id"], "fold": task["fold"], "policy_view": task["policy_view"],
                "sanitized_text": san, "is_empty": (len(san) == 0),
                "n_gen_tokens": 0, "truncated": False, "source_arm": source_arm,
            })
    finally:
        hnd.remove()
    return rows, round(time.time() - t0, 2)


def decode_qwen4_vllm_slices(
    mcfg: dict[str, Any],
    bcfg: dict[str, Any],
    pr: dict[str, Any],
    tok,
    lora_dir: Path | None,
    work_items: list[tuple[str, str, list[dict[str, Any]], Path]],
    arm_label: str,
) -> list[dict[str, Any]]:
    """Fast native vLLM TP=2 decoding for non-hooked Qwen4-35B-A3B-FP8 LoRA arms (matches W28 Stage 3)."""
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    en_think = bool(mcfg.get("enable_thinking", False))
    vkw: dict[str, Any] = dict(
        model=mcfg["local_dir"],
        tokenizer=mcfg["tokenizer_dir"],
        tensor_parallel_size=2,
        max_model_len=int(mcfg["max_seq_len"]),
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        disable_custom_all_reduce=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    req = None
    if lora_dir is not None:
        vkw.update(enable_lora=True, max_lora_rank=16, max_loras=2)
        req = LoRARequest(f"w33_q4_{arm_label}", 1, str(lora_dir))

    print(f"  [vLLM TP=2 qwen4_35b] Decoding {arm_label} ({len(work_items)} slices, lora={lora_dir is not None})...", flush=True)
    llm = LLM(**vkw)
    summary_rows = []
    try:
        for diag, sl_name, tasks, out_fp in work_items:
            t_sl = time.time()
            prompts, params = [], []
            for task in tasks:
                bud = T32.compute_doc_budget(tok, task["text"], bcfg)
                max_pre = max(512, int(mcfg["max_seq_len"]) - bud - 16)
                lp = D32.extract_prefix_with_doc_offsets(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"],
                    task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
                )
                prompts.append({"prompt_token_ids": lp["prefix_ids"]})
                params.append(SamplingParams(temperature=0.0, max_tokens=int(bud)))
            outs = llm.generate(prompts, params, lora_request=req, use_tqdm=False) if req is not None else llm.generate(prompts, params, use_tqdm=False)
            pred_rows = []
            tot_toks = n_rep = n_mal = n_trunc = 0
            for task, o in zip(tasks, outs):
                raw_txt = o.outputs[0].text
                n_tok = len(o.outputs[0].token_ids)
                trunc = (o.outputs[0].finish_reason == "length")
                clean_txt, fl = C24.clean_generated_sanitized_text(raw_txt)
                tot_toks += n_tok
                n_rep += len(_REPEATED_MARKER_RE.findall(clean_txt))
                n_mal += len(_MALFORMED_MARKER_RE.findall(clean_txt))
                n_trunc += int(trunc)
                pred_rows.append({
                    "id": task["id"], "fold": task["fold"], "policy_view": task["policy_view"],
                    "sanitized_text": clean_txt, "is_empty": bool(fl["is_empty"]),
                    "n_gen_tokens": int(n_tok), "truncated": bool(trunc), "mask_stats": None,
                })
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            C25.write_jsonl(out_fp, pred_rows)
            el_sl = max(1e-3, time.time() - t_sl)
            print(
                f"  [DECODED vLLM qwen4_35b {arm_label}/{diag} {sl_name}] n={len(tasks)} in {el_sl:.1f}s "
                f"({tot_toks/el_sl:.1f} tok/s) rep={n_rep} mal={n_mal} trunc={n_trunc}",
                flush=True,
            )
            summary_rows.append({"diag": diag, "slice": sl_name, "n": len(tasks), "toks": tot_toks, "elapsed_s": round(el_sl, 2), "tok_s": round(tot_toks / el_sl, 1)})
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    return summary_rows


def decode_w33_arm(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    arm: str,
    fold_val: str,
    diags: list[str],
    device: str,
    seed: int = 42,
    batch_size: int | None = None,
    include_val: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    spec = get_arm_spec(proto, arm)
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    pr = proto["prompts"]
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    en_think = bool(mcfg.get("enable_thinking", False))
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"
    bs = int(batch_size or mcfg.get("decode_batch_size", 8))
    if bench == "privasis":
        bs = min(bs, 16)

    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=(include_val and bench in ("peep", "quasileak")))

    work_items: list[tuple[str, str, list[dict[str, Any]], Path]] = []
    for diag in diags:
        d_tag = arm if diag == "main" else f"{arm}__{diag}"
        out_dir = w33_run_dir(model_key, bench, d_tag, fold_tag, seed)
        for sl_name, tasks in all_slices.items():
            # Check W33 native output first, then verified reuse for `main`
            out_fp = out_dir / f"{d_tag}__{sl_name}.jsonl"
            if not force:
                if out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
                    print(f"  [SKIP W33 DECODE] {model_key}/{bench}/{d_tag}/{sl_name}", flush=True)
                    continue
                if diag == "main":
                    reused_fp = resolve_reusable_sanitized(proto, model_key, bench, arm, fold_tag, sl_name, seed)
                    if reused_fp is not None:
                        rows_r = C24.load_jsonl(reused_fp)
                        t_ids = {t["id"] for t in tasks}
                        sub = [r for r in rows_r if r["id"] in t_ids]
                        if len(sub) == len(tasks):
                            print(f"  [REUSE SANITIZED] {model_key}/{bench}/{arm}/{sl_name} <- {reused_fp.relative_to(ROOT)}", flush=True)
                            continue
            work_items.append((diag, sl_name, tasks, out_fp))

    tf_fp = w33_run_dir(model_key, bench, arm, fold_tag, seed) / "table4_source_transform.json"
    need_tf = bool(spec.get("has_head", False)) and (bench in ("peep", "quasileak")) and ("main" in diags) and (force or not tf_fp.exists())

    if not work_items and not need_tf:
        print(f"  [SKIP ALL W33 DECODE] {model_key}/{bench}/{arm}/{fold_tag}", flush=True)
        return {"skipped": True}

    t0 = time.time()
    # Fast path: non-hooked Qwen4-35B-A3B arms (`P0`, `A1`, `A2`, `A3` when diag=='main') decode via proven vLLM TP=2!
    use_q4_vllm = (
        model_key == "qwen4_35b"
        and (not bool(spec.get("apply_mask", False)))
        and all(d == "main" for d, _, _, _ in work_items)
        and len(work_items) > 0
    )

    tf_res = {}
    if need_tf or (not use_q4_vllm):
        model_obj, ckpt = _load_arm_for_decode(proto, model_key, bench, arm, fold_tag, device=device, seed=seed)
        has_wrapper = isinstance(model_obj, LMC33.W33LMCModelWrapper)
        if need_tf and has_wrapper:
            tf_res = eval_table4_source_transform(
                model_obj, bench, tok, proto, sm, pad_id=pad_id, enable_thinking=en_think,
                apply_mask=bool(spec.get("apply_mask", False)),
            )
            C24.write_json(tf_fp, tf_res)
            print(
                f"  [TABLE 4 {model_key}/{bench}/{arm}] KH_bal={tf_res.get('src_kh_bal_acc_pct')}% "
                f"flip={tf_res.get('flip_both_view_acc_pct')}% stab_err={tf_res.get('stable_span_err_pct')}% "
                f"dL1_chg={tf_res.get('changed_delta_l1')} O_FPR={tf_res.get('src_other_fpr_hide_pct')}%",
                flush=True,
            )
        if use_q4_vllm:
            if has_wrapper:
                model_obj.remove_hooks()
            del model_obj
            gc.collect()
            torch.cuda.empty_cache()

    if use_q4_vllm:
        ckpt = resolve_reusable_checkpoint(proto, model_key, bench, arm, fold_tag, seed=seed)
        assert ckpt is not None, f"Missing checkpoint for vLLM decode: {model_key}/{bench}/{arm}/{fold_tag}"
        summary_rows = decode_qwen4_vllm_slices(mcfg, bcfg, pr, tok, ckpt["lora_dir"], work_items, arm_label=arm)
        return {"elapsed_s": round(time.time() - t0, 1), "slices": summary_rows, "tf_audit": tf_res}

    llm_for_eos = model_obj.llm if has_wrapper else model_obj
    eos_ids = T32.get_eos_token_ids(llm_for_eos, tok)

    summary_rows = []
    for diag, sl_name, tasks, out_fp in work_items:
        t_sl = time.time()
        if diag == "explicit_hardmask":
            assert has_wrapper, "explicit_hardmask requires a trained LMC source head!"
            pred_rows, el_sl = _decode_explicit_hardmask_slice(
                model_obj, tasks, tok, mcfg, bcfg, pr, en_think, source_arm=arm
            )
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            C25.write_jsonl(out_fp, pred_rows)
            print(f"  [DECODED {model_key} {arm}/{diag} {sl_name}] n={len(tasks)} in {el_sl:.1f}s (0 gen toks)", flush=True)
            summary_rows.append({"diag": diag, "slice": sl_name, "n": len(tasks), "elapsed_s": el_sl})
            continue

        prefixes, doc_pos_list, budgets = [], [], []
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            prefixes.append(lp["prefix_ids"])
            doc_pos_list.append(lp["doc_tok_positions"])
            budgets.append(bud)

        if has_wrapper:
            if diag == "main":
                do_mask = bool(spec.get("apply_mask", False))
                mm_ovr, shuf_s = None, None
            elif diag == "bypass_mask":
                do_mask, mm_ovr, shuf_s = False, None, None
            elif diag.startswith("shuffle_mask"):
                do_mask, mm_ovr = True, None
                m_s = re.search(r"s(\d+)$", diag)
                shuf_s = int(m_s.group(1)) if m_s else 31
            elif diag == "hard_latent":
                do_mask, mm_ovr, shuf_s = True, "hard_latent", None
            else:
                raise ValueError(f"Unknown diag: {diag}")

            decs = model_obj.generate_lmc_batched(
                prefixes=prefixes, doc_positions_list=doc_pos_list, budgets=budgets,
                eos_ids=eos_ids, pad_id=pad_id, batch_size=bs,
                apply_mask=do_mask, mask_mode_override=mm_ovr, shuffle_mask_seed=shuf_s,
            )
        else:
            # Native LoRA-only decode (P0, A1)
            emb_dev = LMC33.get_model_embed_device(model_obj)
            decs = _generate_plain_batched(model_obj, prefixes, budgets, eos_ids, pad_id, emb_dev, batch_size=bs)

        pred_rows = []
        tot_toks = n_rep = n_mal = n_trunc = 0
        for task, dec in zip(tasks, decs):
            raw_txt = tok.decode(dec["generated_ids"], skip_special_tokens=True)
            clean_txt, fl = C24.clean_generated_sanitized_text(raw_txt)
            tot_toks += int(dec["n_gen_tokens"])
            n_rep += len(_REPEATED_MARKER_RE.findall(clean_txt))
            n_mal += len(_MALFORMED_MARKER_RE.findall(clean_txt))
            n_trunc += int(dec["truncated"])
            pred_rows.append({
                "id": task["id"], "fold": task["fold"], "policy_view": task["policy_view"],
                "sanitized_text": clean_txt, "is_empty": bool(fl["is_empty"]),
                "n_gen_tokens": int(dec["n_gen_tokens"]), "truncated": bool(dec["truncated"]),
                "mask_stats": dec.get("mask_stats"),
            })
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        C25.write_jsonl(out_fp, pred_rows)
        el_sl = max(1e-3, time.time() - t_sl)
        print(
            f"  [DECODED {model_key} {arm}/{diag} {sl_name}] n={len(tasks)} in {el_sl:.1f}s "
            f"({tot_toks/el_sl:.1f} tok/s) rep={n_rep} mal={n_mal} trunc={n_trunc}",
            flush=True,
        )
        summary_rows.append({
            "diag": diag, "slice": sl_name, "n": len(tasks), "toks": tot_toks,
            "elapsed_s": round(el_sl, 2), "tok_s": round(tot_toks / el_sl, 1),
        })

    if has_wrapper:
        model_obj.remove_hooks()
    del model_obj
    gc.collect()
    torch.cuda.empty_cache()
    return {"elapsed_s": round(time.time() - t0, 1), "slices": summary_rows, "tf_audit": tf_res}


@torch.no_grad()
def _generate_plain_batched(
    llm: nn.Module,
    prefixes: list[list[int]],
    budgets: list[int],
    eos_ids: set[int],
    pad_id: int,
    emb_dev: torch.device,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    n = len(prefixes)
    results: list[dict[str, Any] | None] = [None] * n
    order = sorted(range(n), key=lambda i: len(prefixes[i]))
    eos_list = sorted(eos_ids)
    def _run_c(idxs: list[int]) -> None:
        max_p = max(len(prefixes[i]) for i in idxs)
        max_b = max(budgets[i] for i in idxs)
        B = len(idxs)
        ii = torch.full((B, max_p), int(pad_id), dtype=torch.long, device=emb_dev)
        am = torch.zeros((B, max_p), dtype=torch.long, device=emb_dev)
        for bi, orig_i in enumerate(idxs):
            p = prefixes[orig_i]
            ii[bi, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev)
            am[bi, max_p - len(p) :] = 1
        try:
            out_ids = llm.generate(
                input_ids=ii, attention_mask=am, max_new_tokens=int(max_b), do_sample=False,
                temperature=None, top_p=None, eos_token_id=eos_list, pad_token_id=int(pad_id), use_cache=True,
            )
        except torch.cuda.OutOfMemoryError:
            del ii, am
            torch.cuda.empty_cache()
            if B <= 1:
                raise
            mid = B // 2
            _run_c(idxs[:mid])
            _run_c(idxs[mid:])
            return
        gen_block = out_ids[:, max_p:].tolist()
        for bi, orig_i in enumerate(idxs):
            bud = int(budgets[orig_i])
            gen, hit = [], False
            for tid in gen_block[bi][:bud]:
                if int(tid) in eos_ids:
                    hit = True
                    break
                gen.append(int(tid))
            results[orig_i] = {
                "generated_ids": gen, "n_gen_tokens": len(gen),
                "truncated": (not hit) and (len(gen) >= bud), "hit_eos": hit, "mask_stats": None,
            }

    for start in range(0, n, int(batch_size)):
        _run_c(order[start : start + int(batch_size)])
    return [r for r in results if r is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(W33_PROTO_PATH))
    ap.add_argument("--mode", required=True, choices=["audit_reuse", "smoke", "train_arm", "decode_arm", "train_and_decode"])
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--bench", default="quasileak")
    ap.add_argument("--arm", default="O")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--diags", default="main")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--include-val", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = load_w33_protocol(args.protocol)
    diags = [x.strip() for x in args.diags.split(",") if x.strip()]
    bs = args.batch_size if args.batch_size > 0 else None
    inc_val = bool(args.include_val and not args.no_val)

    if args.mode == "audit_reuse":
        run_audit_reuse(proto)
    elif args.mode == "smoke":
        run_w33_smoke(proto, args.model, device=args.device)
    elif args.mode == "train_arm":
        train_w33_arm(proto, args.model, args.bench, args.arm, args.fold, device=args.device, seed=args.seed, force=args.force)
    elif args.mode == "decode_arm":
        decode_w33_arm(
            proto, args.model, args.bench, args.arm, args.fold, diags=diags,
            device=args.device, seed=args.seed, batch_size=bs, include_val=inc_val, force=args.force,
        )
    elif args.mode == "train_and_decode":
        train_w33_arm(proto, args.model, args.bench, args.arm, args.fold, device=args.device, seed=args.seed, force=args.force)
        decode_w33_arm(
            proto, args.model, args.bench, args.arm, args.fold, diags=diags,
            device=args.device, seed=args.seed, batch_size=bs, include_val=inc_val, force=args.force,
        )


if __name__ == "__main__":
    main()
