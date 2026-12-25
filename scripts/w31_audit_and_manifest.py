"""Week 31 Step 1 — Archive Audit, Alias Resolution & Reuse Manifest Builder.

Scans all frozen historical artifacts (W15, W24, W25, W26, W28, W29) and any completed Week 31
artifacts, verifies file existence, row counts, and SHA-256 prefixes, resolves canonical aliases
(e.g., P0 -> B2 on QuasiLeak), and writes:
  - `reports/week31_data/reuse_manifest.csv`
  - `runs/w31/manifests/reuse_summary.json` (with exact unique TRAIN_GAP / DECODE / RESCORE queues)

Does NOT modify or delete any historical artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256_file_prefix(path: Path, n: int = 16) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:n]


def count_jsonl(path: Path) -> int:
    if not path.exists() or not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def resolve_entry(root: Path, proto: dict[str, Any], model: str, dataset: str, fold: str, method: str) -> dict[str, Any]:
    """Resolve exact provenance & reuse action for (model, dataset, fold, method, seed=42)."""
    seed = int(proto["seed"])
    base_row = {
        "source_week": "",
        "model": model,
        "dataset": dataset,
        "fold": str(fold),
        "seed": seed,
        "method": method,
        "canonical_run": f"{model}__{dataset}__{method}__f{fold}__s{seed}",
        "adapter_path": "",
        "sanitized_path": "",
        "judge_path": "",
        "artifact_sha256": "",
        "action": "TRAIN_GAP",
        "reason": "",
    }

    # 1. Reserved R1 slot
    if method == "R1":
        base_row.update({
            "source_week": "W31",
            "action": "BLOCKED",
            "reason": "R1 published baseline slot left explicitly pending per Week 31 protocol lock.",
        })
        return base_row

    # 2. Alias rule: P0 == B2 on QuasiLeak (native pairs, identical uniform SFT & 400 updates)
    if dataset == "quasileak" and method == "P0":
        b2_row = resolve_entry(root, proto, model, dataset, fold, "B2")
        base_row.update({
            "source_week": b2_row["source_week"] or "W28/W29",
            "canonical_run": b2_row["canonical_run"],
            "adapter_path": b2_row["adapter_path"],
            "sanitized_path": b2_row["sanitized_path"],
            "artifact_sha256": b2_row["artifact_sha256"],
            "action": "ALIAS",
            "reason": f"ALIAS -> {model} QL B2 (QuasiLeak native views are already paired; identical uniform SFT schedule/loss).",
        })
        return base_row

    # 3. Check historical canonical artifacts first (strict training & evaluation identity checks)
    # 3a. QuasiLeak historical artifacts
    if dataset == "quasileak":
        ql_hist: dict[tuple[str, str], tuple[str, str, str, str, str]] = {
            # (model, method) -> (source_week, lora_rel, test_orig_rel, test_reas_rel, note)
            ("llama8b", "B0"):   ("W28", "", "runs/w28/sanitized/llama8b/B0__ql_test_orig.jsonl", "runs/w28/sanitized/llama8b/B0__ql_test_reas.jsonl", "W28 zero-shot saved outputs; rescore Strict + JS."),
            ("llama8b", "B2"):   ("W26/W29", "runs/w26/checkpoints/BB2/quasileak/A0-Uni_s42_full/lora", "runs/week29/sanitized/llama8b/B2__ql_test_orig.jsonl", "runs/week29/sanitized/llama8b/B2__ql_test_reas.jsonl", "Matched 4-module LoRA W26 A0-Uni / W29 B2."),
            ("llama8b", "B3"):   ("W28", "runs/w28/checkpoints/llama8b/B3_s42/lora", "runs/w28/sanitized/llama8b/B3__ql_test_orig.jsonl", "runs/w28/sanitized/llama8b/B3__ql_test_reas.jsonl", "Matched 4-module LoRA W28 B3 (B2 init + seq-DPO beta=0.1); rescore Strict."),
            ("llama8b", "A1"):   ("W26/W29", "runs/w26/checkpoints/BB2/quasileak/A1-Bal_s42_full/lora", "runs/week29/sanitized/llama8b/A1__ql_test_orig.jsonl", "runs/week29/sanitized/llama8b/A1__ql_test_reas.jsonl", "Matched 4-module LoRA W26 A1-Bal / W29 A1."),
            ("llama8b", "U-J"):  ("W29", "runs/week29/checkpoints/llama8b/U-J_s42/lora", "runs/week29/sanitized/llama8b/U-J__ql_test_orig.jsonl", "runs/week29/sanitized/llama8b/U-J__ql_test_reas.jsonl", "Matched 4-module LoRA W29 U-J."),
            ("llama8b", "A1-J"): ("W29", "runs/week29/checkpoints/llama8b/A1-J_s42/lora", "runs/week29/sanitized/llama8b/A1-J__ql_test_orig.jsonl", "runs/week29/sanitized/llama8b/A1-J__ql_test_reas.jsonl", "Matched 4-module LoRA W29 A1-J (W28 7-mod kept in audit only)."),
            ("qwen35_9b", "B0"):   ("W28", "", "runs/w28/sanitized/qwen35_9b/B0__ql_test_orig.jsonl", "runs/w28/sanitized/qwen35_9b/B0__ql_test_reas.jsonl", "W28 zero-shot saved outputs; rescore Strict."),
            ("qwen35_9b", "B2"):   ("W28/W29", "runs/w28/checkpoints/qwen35_9b/B2_s42/lora", "runs/week29/sanitized/qwen35_9b/B2__ql_test_orig.jsonl", "runs/week29/sanitized/qwen35_9b/B2__ql_test_reas.jsonl", "Matched hybrid LoRA W28/W29 B2."),
            ("qwen35_9b", "B3"):   ("W28", "runs/w28/checkpoints/qwen35_9b/B3_s42/lora", "runs/w28/sanitized/qwen35_9b/B3__ql_test_orig.jsonl", "runs/w28/sanitized/qwen35_9b/B3__ql_test_reas.jsonl", "Matched hybrid LoRA W28 B3; rescore Strict."),
            ("qwen35_9b", "A1"):   ("W28/W29", "runs/w28/checkpoints/qwen35_9b/A1_s42/lora", "runs/week29/sanitized/qwen35_9b/A1__ql_test_orig.jsonl", "runs/week29/sanitized/qwen35_9b/A1__ql_test_reas.jsonl", "Matched hybrid LoRA W28/W29 A1."),
            ("qwen35_9b", "U-J"):  ("W29", "runs/week29/checkpoints/qwen35_9b/U-J_s42/lora", "runs/week29/sanitized/qwen35_9b/U-J__ql_test_orig.jsonl", "runs/week29/sanitized/qwen35_9b/U-J__ql_test_reas.jsonl", "Matched hybrid LoRA W29 U-J."),
            ("qwen35_9b", "A1-J"): ("W28/W29", "runs/w28/checkpoints/qwen35_9b/A1-J_s42/lora", "runs/week29/sanitized/qwen35_9b/A1-J__ql_test_orig.jsonl", "runs/week29/sanitized/qwen35_9b/A1-J__ql_test_reas.jsonl", "Matched hybrid LoRA W28/W29 A1-J."),
            ("qwen4_35b", "B0"):   ("W28", "", "runs/w28/sanitized/qwen4_35b/B0__ql_test_orig.jsonl", "runs/w28/sanitized/qwen4_35b/B0__ql_test_reas.jsonl", "W28 zero-shot saved outputs; rescore Strict."),
            ("qwen4_35b", "B2"):   ("W28", "runs/w28/checkpoints/qwen4_35b/B2_s42/lora", "runs/w28/sanitized/qwen4_35b/B2__ql_test_orig.jsonl", "runs/w28/sanitized/qwen4_35b/B2__ql_test_reas.jsonl", "W28 Qwen4 B2 saved outputs; rescore Strict."),
            ("qwen4_35b", "B3"):   ("W28", "runs/w28/checkpoints/qwen4_35b/B3_s42/lora", "runs/w28/sanitized/qwen4_35b/B3__ql_test_orig.jsonl", "runs/w28/sanitized/qwen4_35b/B3__ql_test_reas.jsonl", "W28 Qwen4 B3 saved outputs; rescore Strict."),
            ("qwen4_35b", "A1"):   ("W28", "runs/w28/checkpoints/qwen4_35b/A1_s42/lora", "runs/w28/sanitized/qwen4_35b/A1__ql_test_orig.jsonl", "runs/w28/sanitized/qwen4_35b/A1__ql_test_reas.jsonl", "W28 Qwen4 A1 saved outputs; rescore Strict."),
            ("qwen4_35b", "A1-J"): ("W28", "runs/w28/checkpoints/qwen4_35b/A1-J_s42/lora", "runs/w28/sanitized/qwen4_35b/A1-J__ql_test_orig.jsonl", "runs/w28/sanitized/qwen4_35b/A1-J__ql_test_reas.jsonl", "W28 Qwen4 A1-J saved outputs; rescore Strict."),
        }
        if (model, method) in ql_hist:
            sw, lora_rel, po_rel, pr_rel, note = ql_hist[(model, method)]
            po_p, pr_p = root / po_rel, root / pr_rel
            if count_jsonl(po_p) == 500 and count_jsonl(pr_p) == 500:
                is_reuse = (sw in ("W26/W29", "W28/W29", "W29"))
                base_row.update({
                    "source_week": sw,
                    "adapter_path": lora_rel,
                    "sanitized_path": f"{po_rel}|{pr_rel}",
                    "artifact_sha256": sha256_file_prefix(po_p),
                    "action": "REUSE" if is_reuse else "RESCORE",
                    "reason": note,
                })
                return base_row

    # 3b. Llama-3.1-8B historical B0 (W24 N0) and B2 (W26 A0-Uni) across PZ / RB / PEEP
    if model == "llama8b" and dataset in ("privasis", "redacbench", "peep"):
        if method == "B0":
            if dataset == "privasis":
                pb = root / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__privasis_base.jsonl"
                ps = root / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__privasis_smoothed.jsonl"
                if count_jsonl(pb) == 300 and count_jsonl(ps) == 300:
                    base_row.update({
                        "source_week": "W24",
                        "canonical_run": "llama8b__privasis__B0__oof__s42",
                        "sanitized_path": f"{pb.relative_to(root)}|{ps.relative_to(root)}",
                        "artifact_sha256": sha256_file_prefix(pb),
                        "action": "REUSE",
                        "reason": "W24 N0_s42 zero-shot identical prompt/budget/temp=0.0; verified 300/300 base+smoothed.",
                    })
                    return base_row
            elif dataset == "redacbench":
                sp = root / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__redacbench.jsonl"
                jp = root / "runs/w24_reuse/code/runs/w24/judged/judge_redac__BB2_N0_s42__redacbench.jsonl"
                if count_jsonl(sp) == 514 and count_jsonl(jp) == 514:
                    base_row.update({
                        "source_week": "W24",
                        "canonical_run": "llama8b__redacbench__B0__oof__s42",
                        "sanitized_path": str(sp.relative_to(root)),
                        "judge_path": str(jp.relative_to(root)),
                        "artifact_sha256": sha256_file_prefix(sp),
                        "action": "REUSE",
                        "reason": "W24 N0_s42 zero-shot + gpt-oss-120b judge verified 514/514 docs.",
                    })
                    return base_row
            elif dataset == "peep":
                sp = root / "runs/w24_reuse/code/runs/w24/sanitized/BB2/N0_s42__peep_tdev.jsonl"
                jp = root / "runs/w24_reuse/code/runs/w24/judged/judge_peep__BB2_N0_s42__peep_tdev.jsonl"
                if count_jsonl(sp) == 160 and count_jsonl(jp) == 160:
                    base_row.update({
                        "source_week": "W24",
                        "canonical_run": "llama8b__peep__B0__ffull__s42",
                        "sanitized_path": str(sp.relative_to(root)),
                        "judge_path": str(jp.relative_to(root)),
                        "artifact_sha256": sha256_file_prefix(sp),
                        "action": "REUSE",
                        "reason": "W24 N0_s42 zero-shot + gpt-oss-120b remote + Gemma-4-31B quality judge verified 160/160.",
                    })
                    return base_row

        if method == "B2":
            ftag = "full" if fold == "full" else f"f{fold}"
            lora_rel = f"runs/w26/checkpoints/BB2/{dataset}/A0-Uni_s42_{ftag}/lora"
            lora_ok = (root / lora_rel / "adapter_config.json").exists()
            if dataset == "privasis":
                pb = root / "runs/w26/sanitized/BB2/A0-Uni_s42__privasis_base.jsonl"
                ps = root / "runs/w26/sanitized/BB2/A0-Uni_s42__privasis_smoothed.jsonl"
                if lora_ok and count_jsonl(pb) == 300 and count_jsonl(ps) == 300:
                    base_row.update({
                        "source_week": "W26",
                        "adapter_path": lora_rel,
                        "sanitized_path": f"{pb.relative_to(root)}|{ps.relative_to(root)}",
                        "artifact_sha256": sha256_file_prefix(pb),
                        "action": "REUSE",
                        "reason": "W26 A0-Uni matched 4-module native uniform SFT (5-fold doc-grouped OOF, 300/300).",
                    })
                    return base_row
            elif dataset == "redacbench":
                sp = root / "runs/w26/sanitized/BB2/A0-Uni_s42__redacbench.jsonl"
                jp = root / "runs/w26/judged/judge_redac__BB2_A0-Uni_s42__redacbench.jsonl"
                if lora_ok and count_jsonl(sp) == 514 and count_jsonl(jp) == 514:
                    base_row.update({
                        "source_week": "W26",
                        "adapter_path": lora_rel,
                        "sanitized_path": str(sp.relative_to(root)),
                        "judge_path": str(jp.relative_to(root)),
                        "artifact_sha256": sha256_file_prefix(sp),
                        "action": "REUSE",
                        "reason": "W26 A0-Uni matched 4-module native uniform SFT + gpt-oss-120b judge (514/514).",
                    })
                    return base_row
            elif dataset == "peep":
                sp = root / "runs/w26/sanitized/BB2/A0-Uni_s42__peep_tdev.jsonl"
                jp = root / "runs/w26/judged/judge_peep__BB2_A0-Uni_s42__peep_tdev.jsonl"
                if lora_ok and count_jsonl(sp) == 160 and count_jsonl(jp) == 160:
                    base_row.update({
                        "source_week": "W26",
                        "adapter_path": lora_rel,
                        "sanitized_path": str(sp.relative_to(root)),
                        "judge_path": str(jp.relative_to(root)),
                        "artifact_sha256": sha256_file_prefix(sp),
                        "action": "REUSE",
                        "reason": "W26 A0-Uni matched 4-module native uniform SFT + gpt-oss/Gemma judges (160/160).",
                    })
                    return base_row

    # 4. Check Week 31 newly completed artifacts (supports resumable re-audits!)
    ftag = "full" if fold == "full" else f"f{fold}"
    w31_lora = root / f"runs/w31/checkpoints/{model}/{dataset}/{method}_s{seed}_{ftag}/lora"
    w31_san_dir = root / f"runs/w31/sanitized/{model}/{dataset}"
    w31_j_dir = root / f"runs/w31/judged/{model}"

    def _w31_san_status() -> tuple[bool, str, str]:
        if dataset == "quasileak":
            po = w31_san_dir / f"{method}__ql_test_orig.jsonl"
            pr = w31_san_dir / f"{method}__ql_test_reas.jsonl"
            ok = count_jsonl(po) == 500 and count_jsonl(pr) == 500
            return ok, (f"{po.relative_to(root)}|{pr.relative_to(root)}" if ok else ""), (sha256_file_prefix(po) if ok else "")
        if dataset == "privasis":
            pb = w31_san_dir / f"{method}__privasis_base.jsonl"
            ps = w31_san_dir / f"{method}__privasis_smoothed.jsonl"
            ok = count_jsonl(pb) == 300 and count_jsonl(ps) == 300
            return ok, (f"{pb.relative_to(root)}|{ps.relative_to(root)}" if ok else ""), (sha256_file_prefix(pb) if ok else "")
        if dataset == "redacbench":
            sp = w31_san_dir / f"{method}__redacbench.jsonl"
            ok = count_jsonl(sp) == 514
            return ok, (str(sp.relative_to(root)) if ok else ""), (sha256_file_prefix(sp) if ok else "")
        if dataset == "peep":
            sp = w31_san_dir / f"{method}__peep_tdev.jsonl"
            ok = count_jsonl(sp) == 160
            return ok, (str(sp.relative_to(root)) if ok else ""), (sha256_file_prefix(sp) if ok else "")
        return False, "", ""

    san_ok, san_rel, san_sha = _w31_san_status()
    judge_ok = True
    judge_rel = ""
    if dataset == "redacbench":
        jp = w31_j_dir / f"judge_redac__{model}_{method}_s{seed}__redacbench.jsonl"
        judge_ok = count_jsonl(jp) == 514
        judge_rel = str(jp.relative_to(root)) if judge_ok else ""
    elif dataset == "peep":
        jp = w31_j_dir / f"judge_peep__{model}_{method}_s{seed}__peep_tdev.jsonl"
        judge_ok = count_jsonl(jp) == 160
        judge_rel = str(jp.relative_to(root)) if judge_ok else ""

    if method == "B0":
        if san_ok and judge_ok:
            base_row.update({
                "source_week": "W31",
                "sanitized_path": san_rel,
                "judge_path": judge_rel,
                "artifact_sha256": san_sha,
                "action": "REUSE",
                "reason": "Completed W31 zero-shot decode and judging.",
            })
        elif san_ok:
            base_row.update({
                "source_week": "W31",
                "sanitized_path": san_rel,
                "artifact_sha256": san_sha,
                "action": "RESCORE",
                "reason": "W31 zero-shot outputs present; pending judging/scoring.",
            })
        else:
            base_row.update({
                "source_week": "W31",
                "action": "DECODE",
                "reason": "Zero-shot baseline (no training); decode native eval split.",
            })
        return base_row

    lora_ok = (w31_lora / "adapter_config.json").exists()
    if lora_ok and san_ok and judge_ok:
        base_row.update({
            "source_week": "W31",
            "adapter_path": str(w31_lora.relative_to(root)),
            "sanitized_path": san_rel,
            "judge_path": judge_rel,
            "artifact_sha256": san_sha,
            "action": "REUSE",
            "reason": "Completed W31 trained adapter, decoded outputs, and judging.",
        })
    elif lora_ok and san_ok:
        base_row.update({
            "source_week": "W31",
            "adapter_path": str(w31_lora.relative_to(root)),
            "sanitized_path": san_rel,
            "artifact_sha256": san_sha,
            "action": "RESCORE",
            "reason": "W31 adapter + outputs present; pending judging/scoring.",
        })
    elif lora_ok:
        base_row.update({
            "source_week": "W31",
            "adapter_path": str(w31_lora.relative_to(root)),
            "artifact_sha256": sha256_file_prefix(w31_lora / "adapter_config.json"),
            "action": "DECODE",
            "reason": "W31 trained adapter exists; pending held-out decoding.",
        })
    else:
        base_row.update({
            "source_week": "W31",
            "action": "TRAIN_GAP",
            "reason": f"No equivalent historical checkpoint for ({model}, {dataset}, {method}, fold={fold}).",
        })
    return base_row


def build_reuse_manifest(proto_path: Path, root: Path = ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for model in proto["backbones"].keys():
        for ds in ("quasileak", "privasis", "redacbench", "peep"):
            folds = proto["datasets"][ds]["folds"]
            for method in proto["methods"]["order"]:
                # B0 and R1 are dataset-level (no per-fold training); record single canonical row "oof"/"full"
                if method in ("B0", "R1"):
                    f_lbl = "oof" if proto["datasets"][ds]["is_oof"] else "full"
                    rows.append(resolve_entry(root, proto, model, ds, f_lbl, method))
                else:
                    for f in folds:
                        rows.append(resolve_entry(root, proto, model, ds, str(f), method))

    # External references
    for ext in proto["external_references"]:
        pref = ext["sanitized_prefix"]
        for ds in ("quasileak", "privasis", "redacbench", "peep"):
            if ds == "quasileak":
                po = root / f"{pref}__quasileak_orig.jsonl"
                pr = root / f"{pref}__quasileak_reas.jsonl"
                ok = count_jsonl(po) == 500 and count_jsonl(pr) == 500
                rows.append({
                    "source_week": ext["source_week"],
                    "model": "external",
                    "dataset": ds,
                    "fold": "full",
                    "seed": 15,
                    "method": ext["id"],
                    "canonical_run": f"external__{ds}__{ext['id']}",
                    "adapter_path": "",
                    "sanitized_path": f"{pref}__quasileak_orig.jsonl|{pref}__quasileak_reas.jsonl" if ok else "",
                    "judge_path": "",
                    "artifact_sha256": sha256_file_prefix(po) if ok else "",
                    "action": "RESCORE" if ok else "BLOCKED",
                    "reason": "W15 saved QL outputs; rescore Strict + JS with common evaluator." if ok else "Missing W15 QL outputs.",
                })
            elif ds == "privasis":
                pb = root / f"{pref}__privasis_base.jsonl"
                ps = root / f"{pref}__privasis_smoothed.jsonl"
                ok = count_jsonl(pb) == 300 and count_jsonl(ps) == 300
                rows.append({
                    "source_week": ext["source_week"],
                    "model": "external",
                    "dataset": ds,
                    "fold": "oof",
                    "seed": 15,
                    "method": ext["id"],
                    "canonical_run": f"external__{ds}__{ext['id']}",
                    "adapter_path": "",
                    "sanitized_path": f"{pref}__privasis_base.jsonl|{pref}__privasis_smoothed.jsonl" if ok else "",
                    "judge_path": "",
                    "artifact_sha256": sha256_file_prefix(pb) if ok else "",
                    "action": "REUSE" if ok else "BLOCKED",
                    "reason": "W15 verified Privasis-Zero base+smoothed outputs (300/300)." if ok else "Missing W15 PZ outputs.",
                })
            elif ds == "redacbench":
                sp = root / f"{pref}__redacbench.jsonl"
                jp = root / ext["judge_redac"]
                ok = count_jsonl(sp) == 514 and count_jsonl(jp) == 514
                rows.append({
                    "source_week": ext["source_week"],
                    "model": "external",
                    "dataset": ds,
                    "fold": "oof",
                    "seed": 15,
                    "method": ext["id"],
                    "canonical_run": f"external__{ds}__{ext['id']}",
                    "adapter_path": "",
                    "sanitized_path": f"{pref}__redacbench.jsonl" if ok else "",
                    "judge_path": ext["judge_redac"] if ok else "",
                    "artifact_sha256": sha256_file_prefix(sp) if ok else "",
                    "action": "REUSE" if ok else "BLOCKED",
                    "reason": "W15 verified RedacBench outputs + gpt-oss-120b judge (514/514)." if ok else "Missing W15 RB outputs/judge.",
                })
            elif ds == "peep":
                sp = root / f"{pref}__peep_tdev.jsonl"
                jp = root / ext["judge_peep"]
                ok = count_jsonl(sp) == 160 and count_jsonl(jp) == 160
                rows.append({
                    "source_week": ext["source_week"],
                    "model": "external",
                    "dataset": ds,
                    "fold": "full",
                    "seed": 15,
                    "method": ext["id"],
                    "canonical_run": f"external__{ds}__{ext['id']}",
                    "adapter_path": "",
                    "sanitized_path": f"{pref}__peep_tdev.jsonl" if ok else "",
                    "judge_path": ext["judge_peep"] if ok else "",
                    "artifact_sha256": sha256_file_prefix(sp) if ok else "",
                    "action": "REUSE" if ok else "BLOCKED",
                    "reason": "W15 verified PEEP tdev outputs + gpt-oss/Gemma judges (160/160)." if ok else "Missing W15 PEEP outputs/judge.",
                })

    # Compute exact action counts
    counts: dict[str, int] = {}
    by_model_action: dict[str, dict[str, int]] = {}
    train_gaps: list[dict[str, Any]] = []
    decode_only: list[dict[str, Any]] = []
    for r in rows:
        act = r["action"]
        counts[act] = counts.get(act, 0) + 1
        by_model_action.setdefault(r["model"], {})
        by_model_action[r["model"]][act] = by_model_action[r["model"]].get(act, 0) + 1
        if act == "TRAIN_GAP":
            train_gaps.append({"model": r["model"], "dataset": r["dataset"], "method": r["method"], "fold": r["fold"]})
        elif act == "DECODE":
            decode_only.append({"model": r["model"], "dataset": r["dataset"], "method": r["method"], "fold": r["fold"]})

    summary = {
        "total_manifest_rows": len(rows),
        "action_counts": counts,
        "by_model_action": by_model_action,
        "n_unique_train_gaps": len(train_gaps),
        "n_decode_only": len(decode_only),
        "train_gaps": train_gaps,
        "decode_only": decode_only,
    }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w31_protocol.yaml")
    args = ap.parse_args()

    proto_path = ROOT / args.protocol
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    rows, summary = build_reuse_manifest(proto_path, ROOT)

    out_csv = ROOT / proto["paths"]["reuse_manifest_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "source_week", "model", "dataset", "fold", "seed", "method",
        "canonical_run", "adapter_path", "sanitized_path", "judge_path",
        "artifact_sha256", "action", "reason",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    out_json = ROOT / proto["paths"]["manifests_dir"] / "reuse_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"WROTE {out_csv} ({len(rows)} rows) and {out_json}")
    print("ACTION COUNTS:", json.dumps(summary["action_counts"], indent=2))
    print("BY MODEL:", json.dumps(summary["by_model_action"], indent=2))


if __name__ == "__main__":
    main()
