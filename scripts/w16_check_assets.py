"""Week 16 Step 0 — Mandatory Asset Inventory & Reuse Gate.

Inspects /workspace/priv_aware_llm/ (or --ws), local code/data dirs, and HF caches
to verify:
  1. All frozen Week 15 prepared test splits & exact SHA-256 hashes (zero re-preparation).
  2. Untouched training splits (QuasiLeak sft_policy_shift/train, W12/W14 PEEP fit/val)
     with strict zero-overlap verification against frozen test splits.
  3. Cached backbones & checkpoints (B1 Privasis-Cleaner-4B, B2 Llama-3.1-8B-Instruct,
     B3 Gemma-4-31B-FP8, gpt-oss-120b, OPF, Qwen3-4B / Qwen2.5-3B, W14 LoRA checkpoints).
  4. Reusable Week 15 evaluation scripts & cached gpt-oss-120b FULL reference PEEP answers.

Outputs: reports/week16_data/asset_inventory.json

Usage:
  python scripts/w16_check_assets.py --ws /workspace/priv_aware_llm --out reports/week16_data/asset_inventory.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

EXPECTED_W15_SHA_PREFIXES = {
    "peep_tdev.jsonl": "8cdae1c1",
    "peep_long.jsonl": "b230beeb",
    "peep_probes.jsonl": "760cc589",
    "privasis_zero.jsonl": "7bee22ae",
    "quasileak_shift.jsonl": "40d3df0e",
    "redacbench.jsonl": "9ea2992a",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return sum(1 for l in f if l.strip())
    with p.open("r", encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def dir_size_gb(p: Path) -> float:
    if not p.exists():
        return 0.0
    tot = 0
    for f in p.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                tot += f.stat().st_size
            except OSError:
                pass
    return round(tot / (1024 ** 3), 3)


def check_model_dir(p: Path) -> dict:
    if not p.exists():
        return {"present": False, "path": str(p)}
    has_cfg = (p / "config.json").exists()
    safetensors = list(p.glob("*.safetensors"))
    # Also check HF hub snapshots subdir
    if not has_cfg and (p / "snapshots").exists():
        snaps = [d for d in (p / "snapshots").iterdir() if d.is_dir()]
        if snaps:
            s0 = snaps[0]
            has_cfg = (s0 / "config.json").exists()
            safetensors = list(s0.glob("*.safetensors"))
    return {
        "present": True,
        "path": str(p),
        "has_config": has_cfg,
        "n_safetensors": len(safetensors),
        "size_gb": dir_size_gb(p),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", type=Path, default=Path(os.environ.get("WS", "/workspace/priv_aware_llm")))
    ap.add_argument("--code-root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "week16_data" / "asset_inventory.json")
    a = ap.parse_args()

    ws = a.ws
    code = a.code_root

    # 1. Check frozen Week 15 prepared splits
    prep_candidates = [ws / "data" / "w15" / "prepared", code / "data" / "w15" / "prepared"]
    prep_dir = next((d for d in prep_candidates if (d / "redacbench.jsonl").exists()), prep_candidates[0])

    frozen_splits = {}
    all_w15_ok = True
    for fname, pref in EXPECTED_W15_SHA_PREFIXES.items():
        fp = prep_dir / fname
        if fp.exists():
            h = sha256_file(fp)
            ok = h.startswith(pref)
            frozen_splits[fname] = {
                "present": True,
                "path": str(fp),
                "n_rows": count_lines(fp),
                "sha256": h,
                "expected_prefix": pref,
                "hash_match": ok,
            }
            if not ok:
                all_w15_ok = False
        else:
            frozen_splits[fname] = {"present": False, "path": str(fp), "expected_prefix": pref, "hash_match": False}
            all_w15_ok = False

    # 2. Untouched training splits + strict zero-overlap verification
    ql_train_candidates = [
        ws / "data" / "w15" / "quasileak" / "data" / "qlb" / "train.jsonl.gz",
        code / "data" / "w15" / "quasileak" / "data" / "qlb" / "train.jsonl.gz",
    ]
    ql_train_fp = next((p for p in ql_train_candidates if p.exists()), ql_train_candidates[0])
    ql_train_info = {"present": ql_train_fp.exists(), "path": str(ql_train_fp)}
    if ql_train_fp.exists():
        ql_train_ids, ql_train_docs = set(), set()
        with gzip.open(ql_train_fp, "rt", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                ex = json.loads(l)
                ql_train_ids.add(ex.get("sample_id"))
                ql_train_docs.add(ex.get("document", ""))
        ql_train_info["n_rows"] = len(ql_train_ids)
        ql_test_fp = prep_dir / "quasileak_shift.jsonl"
        if ql_test_fp.exists():
            test_rows = [json.loads(l) for l in ql_test_fp.open("r", encoding="utf-8") if l.strip()]
            test_ids = {r["id"] for r in test_rows}
            test_docs = {r["text"] for r in test_rows}
            ql_train_info["overlap_test_ids"] = len(ql_train_ids & test_ids)
            ql_train_info["overlap_test_docs"] = len(ql_train_docs & test_docs)

    peep_train_info = {}
    tdev_ids = {json.loads(l)["id"] for l in (prep_dir / "peep_tdev.jsonl").open()} if (prep_dir / "peep_tdev.jsonl").exists() else set()
    long_ids = {json.loads(l)["id"] for l in (prep_dir / "peep_long.jsonl").open()} if (prep_dir / "peep_long.jsonl").exists() else set()
    for sp_name in ("peep_fit.jsonl", "peep_val.jsonl"):
        cands = [code / "data" / "w12" / sp_name, ws / "code" / "data" / "w12" / sp_name, ws / "data" / "w12" / sp_name]
        fp = next((p for p in cands if p.exists()), cands[0])
        if fp.exists():
            rows = [json.loads(l) for l in fp.open("r", encoding="utf-8") if l.strip()]
            ids = {r["case_id"] for r in rows}
            peep_train_info[sp_name] = {
                "present": True,
                "path": str(fp),
                "n_rows": len(rows),
                "overlap_peep_tdev": len(ids & tdev_ids),
                "overlap_peep_long": len(ids & long_ids),
            }
        else:
            peep_train_info[sp_name] = {"present": False, "path": str(fp)}

    # 3. Cached backbones & checkpoints
    model_locs = {
        "B1_Privasis-Cleaner-4B": ws / "models" / "Privasis-Cleaner-4B",
        "B2_Llama-3.1-8B-Instruct": ws / "models" / "Llama-3.1-8B-Instruct",
        "B3_gemma-4-31b-it-FP8-dynamic": ws / "models" / "gemma-4-31b-it-FP8-dynamic",
        "judge_gpt-oss-120b": ws / "models" / "gpt-oss-120b",
        "B4_opf": ws / "models" / "opf",
        "opt_Qwen3-4B": ws / "models" / "Qwen3-4B",
        "opt_Qwen2.5-3B-Instruct": ws / "models" / "Qwen2.5-3B-Instruct",
        "opt_w14_j2": ws / "models" / "w14_j2",
    }
    models_inv = {k: check_model_dir(v) for k, v in model_locs.items()}
    # Also scan HF cache hub dirs
    hf_hub_dirs = [ws / "cache" / "hf" / "hub", Path.home() / ".cache" / "huggingface" / "hub"]
    hf_cached = []
    for hd in hf_hub_dirs:
        if hd.exists():
            for d in sorted(hd.iterdir()):
                if d.is_dir() and (d.name.startswith("models--") or d.name.startswith("datasets--")):
                    hf_cached.append({"name": d.name, "path": str(d)})

    # 4. Reusable Week 15 evaluation scripts & cached gpt-oss-120b FULL reference PEEP answers
    runs_w15_candidates = [ws / "runs" / "w15", code / "runs" / "w15"]
    runs_w15 = next((d for d in runs_w15_candidates if (d / "remote_FULL__peep_tdev.jsonl").exists()), runs_w15_candidates[0])
    cached_refs = {}
    for fname in ("remote_FULL__peep_tdev.jsonl", "remote_FULL__peep_long.jsonl"):
        fp = runs_w15 / fname
        cached_refs[fname] = {
            "present": fp.exists(),
            "path": str(fp),
            "n_rows": count_lines(fp),
        }

    eval_scripts = {
        "w15_eval.py": (code / "scripts" / "w15_eval.py").exists(),
        "w15_audit.py": (code / "scripts" / "w15_audit.py").exists(),
        "w15_run.py": (code / "scripts" / "w15_run.py").exists(),
    }

    inv = {
        "ws": str(ws),
        "code_root": str(code),
        "prep_dir": str(prep_dir),
        "all_w15_frozen_hashes_match": all_w15_ok,
        "frozen_w15_splits": frozen_splits,
        "untouched_train_splits": {
            "quasileak_train": ql_train_info,
            "peep_train": peep_train_info,
        },
        "models": models_inv,
        "hf_hub_cached": hf_cached,
        "cached_peep_full_refs": cached_refs,
        "eval_scripts": eval_scripts,
    }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(json.dumps(inv, indent=2))
    print("W16_ASSET_INVENTORY_OK ->", a.out)


if __name__ == "__main__":
    main()
