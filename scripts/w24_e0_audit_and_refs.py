"""Week 24 Step E0 — Protocol Freeze Audit, Split/Duplicate Verification,
Historical W17/W23 Reproduction Check, Training-Only Reference Construction,
and Full CPU + Real-BB2-GPU Architectural Smoke Tests.

Outputs under reports/week24_data/ and runs/w24/:
  - reports/week24_data/manifests/{splits,references,alignments,arms}.jsonl
  - reports/week24_data/logs/{e0_audit,smoke_tests,hand_fixtures,reproduction}.json
  - runs/w24/references/{quasileak,privasis,redacbench,peep}_refs.jsonl (restricted local only)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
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

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


def audit_assets_and_splits(proto: dict[str, Any], sm: dict[str, Any]) -> dict[str, Any]:
    assets: dict[str, Any] = {}
    check_files = {
        "protocol_yaml": ROOT / "configs/w24_protocol.yaml",
        "split_manifest": ROOT / "reports/week18_data/split_manifest.json",
        "w15_eval_py": ROOT / "scripts/w15_eval.py",
        "quasileak_test": ROOT / proto["datasets"]["quasileak"]["frozen_test_file"],
        "quasileak_raw_train": ROOT / proto["datasets"]["quasileak"]["raw_train_file"],
        "privasis_zero": ROOT / proto["datasets"]["privasis"]["frozen_test_file"],
        "redacbench": ROOT / proto["datasets"]["redacbench"]["frozen_test_file"],
        "peep_fit": ROOT / proto["datasets"]["peep"]["fit_file"],
        "peep_val": ROOT / proto["datasets"]["peep"]["val_file"],
        "peep_tdev": ROOT / proto["datasets"]["peep"]["frozen_test_file"],
        "peep_remote_full": ROOT / proto["evaluators"]["peep_remote_answerer"]["reference_full_answers"],
        "w17_summary": ROOT / "reports/week17_data/w15_summary.json",
        "w23_sanitization_csv": ROOT / "reports/week23_data/metrics/sanitization.csv",
    }
    for name, p in check_files.items():
        if p.exists():
            h = C24.sha256_file(p)
            assets[name] = {"path": str(p.relative_to(ROOT)), "exists": True, "size_bytes": p.stat().st_size, "sha256": h}
        else:
            assets[name] = {"path": str(p.relative_to(ROOT)), "exists": False, "size_bytes": 0, "sha256": None}

    # Check expected SHA-256 prefixes for frozen test benchmarks
    for b, k in [("quasileak", "quasileak_test"), ("privasis", "privasis_zero"), ("redacbench", "redacbench"), ("peep", "peep_tdev")]:
        exp = proto["datasets"][b]["expected_sha256_prefix"]
        got = assets[k]["sha256"] or ""
        assert got.startswith(exp), f"SHA-256 mismatch for {b}: expected {exp}*, got {got[:16]}"
        assets[k]["prefix_match"] = True

    # Model directories check
    models = {}
    for mk, mdir in [
        ("BB2_Llama31_8B", proto["backbones"]["BB2"]["local_dir"]),
        ("BB1_Privasis_4B", proto["backbones"]["BB1"]["local_dir"]),
        ("Judge_gpt_oss_120b", proto["evaluators"]["peep_remote_answerer"]["local_dir"]),
        ("Judge_gemma4_31b_fp8", proto["evaluators"]["peep_quality_judge"]["local_dir"]),
    ]:
        mp = Path(mdir)
        cfg_p = mp / "config.json"
        models[mk] = {
            "exists": mp.exists() and cfg_p.exists(),
            "config_sha256": C24.sha256_file(cfg_p)[:16] if cfg_p.exists() else None,
        }

    # Load all 4 datasets & verify split disjointness + cross-split near-duplicate text audit
    ql = C23.load_quasileak_records(ROOT, sm)
    pz = C23.load_privasis_records(ROOT, sm)
    rb = C23.load_redacbench_records(ROOT, sm)
    peep = C23.load_peep_records(ROOT, sm)

    def _norm_hash(t: str) -> str:
        return C24.sha256_str(" ".join((t or "").lower().split()))[:16]

    split_audit = {}
    # QuasiLeak disjointness (by profile_id AND doc_id AND text hash)
    ql_p = {sp: {r["profile_id"] for r in ql[sp]} for sp in ("train", "val", "test")}
    ql_h = {sp: {_norm_hash(r["text"]) for r in ql[sp]} for sp in ("train", "val", "test")}
    assert len(ql_p["train"] & ql_p["val"]) == 0
    assert len(ql_p["train"] & ql_p["test"]) == 0
    assert len(ql_p["val"] & ql_p["test"]) == 0
    split_audit["quasileak"] = {
        "counts": {sp: len(ql[sp]) for sp in ("train", "val", "test")},
        "profile_overlaps": 0,
        "text_hash_overlaps_train_test": len(ql_h["train"] & ql_h["test"]),
        "text_hash_overlaps_val_test": len(ql_h["val"] & ql_h["test"]),
    }

    # Privasis 5-fold doc disjointness
    pz_by_f = collections.defaultdict(list)
    for r in pz:
        pz_by_f[r["fold"]].append(r)
    pz_hash_sets = {f: {_norm_hash(r["text"]) for r in rows} for f, rows in pz_by_f.items()}
    pz_cross = sum(len(pz_hash_sets[i] & pz_hash_sets[j]) for i in range(5) for j in range(i + 1, 5))
    split_audit["privasis"] = {
        "n_docs": len(pz),
        "fold_sizes": {str(f): len(pz_by_f[f]) for f in range(5)},
        "cross_fold_text_hash_overlaps": pz_cross,
    }

    # RedacBench 5-fold primary-policy-grouped disjointness
    rb_by_f = collections.defaultdict(list)
    for r in rb:
        rb_by_f[r["fold"]].append(r)
    rb_hash_sets = {f: {_norm_hash(r["text"]) for r in rows} for f, rows in rb_by_f.items()}
    rb_cross = sum(len(rb_hash_sets[i] & rb_hash_sets[j]) for i in range(5) for j in range(i + 1, 5))
    split_audit["redacbench"] = {
        "n_docs": len(rb),
        "n_props": sum(len(r["propositions"]) for r in rb),
        "fold_sizes": {str(f): len(rb_by_f[f]) for f in range(5)},
        "cross_fold_text_hash_overlaps": rb_cross,
    }

    # PEEP fit/val/tdev disjointness
    pe_ids = {sp: {r["id"] for r in peep[sp]} for sp in ("train", "val", "test")}
    pe_h = {sp: {_norm_hash(r["text"]) for r in peep[sp]} for sp in ("train", "val", "test")}
    assert len(pe_ids["train"] & pe_ids["val"]) == 0
    assert len(pe_ids["train"] & pe_ids["test"]) == 0
    assert len(pe_ids["val"] & pe_ids["test"]) == 0
    split_audit["peep"] = {
        "counts": {sp: len(peep[sp]) for sp in ("train", "val", "test")},
        "id_overlaps": 0,
        "text_hash_overlaps_train_test": len(pe_h["train"] & pe_h["test"]),
        "text_hash_overlaps_val_test": len(pe_h["val"] & pe_h["test"]),
    }

    return {"assets": assets, "models": models, "splits": split_audit, "data": {"ql": ql, "pz": pz, "rb": rb, "peep": peep}}


def audit_historical_reproductions() -> list[dict[str, Any]]:
    rows = []
    # 1. Run w15_eval smoke
    E15.cmd_smoke()
    rows.append({"source": "w15_eval", "arm": "smoke", "metric": "native_invariants", "observed": 1.0, "expected": 1.0, "abs_diff": 0.0, "status": "COMPLETED"})

    # 2. Check W17 summary exact numbers against Plan §2.1
    s17 = json.loads((ROOT / "reports/week17_data/w15_summary.json").read_text(encoding="utf-8"))
    checks = [
        ("W17", "B1", "quasileak_joint_sel", s17["B1"]["quasileak_shift"]["joint_flip_selectivity_pct"]["mean"], 47.30),
        ("W17", "B1", "privasis_any_leak", s17["B1"]["privasis_zero"]["base"]["case_any_leak_pct"]["mean"], 25.00),
        ("W17", "B3", "quasileak_joint_sel", s17["B3"]["quasileak_shift"]["joint_flip_selectivity_pct"]["mean"], 69.93),
        ("W17", "B3", "redacbench_f1", s17["B3"]["redacbench"]["harmonic_f1_pct"], 62.18),
        ("W17", "B3", "peep_atc", s17["B3"]["peep_tdev"]["atc_pct"]["mean"], 30.63),
        ("W17", "M0", "privasis_drop", s17["M0"]["privasis_zero"]["base"]["drop_macro_pct"]["mean"], 94.75),
        ("W17", "M2_B2", "redacbench_f1", s17["M2_B2"]["redacbench"]["harmonic_f1_pct"], 61.99),
        ("W17", "C3", "peep_atc", s17["C3"]["peep_tdev"]["atc_pct"]["mean"], 0.00),
    ]
    for src, arm, m, obs, exp in checks:
        diff = abs(float(obs) - float(exp))
        rows.append({"source": src, "arm": arm, "metric": m, "observed": round(float(obs), 4), "expected": exp, "abs_diff": round(diff, 4), "status": "COMPLETED" if diff <= 0.02 else "FAILED_REPRODUCTION"})

    # 3. Check W23 sanitization.csv exact numbers against Plan §2.1
    with (ROOT / "reports/week23_data/metrics/sanitization.csv").open("r", encoding="utf-8") as f:
        w23_rows = list(csv.DictReader(f))
    w23_map = {(r["dataset"], r["system"]): r for r in w23_rows}
    for ds, sys_name, col, exp in [
        ("quasileak", "B2_A0_AUTO", "joint_sel", 72.97),
        ("quasileak", "B2_F_best_AUTO", "joint_sel", 81.42),
        ("privasis", "B2_F_best_AUTO", "any_leak_base", 73.00),
        ("redacbench", "B2_F_best_AUTO", "harmonic_f1", 63.52),
        ("quasileak", "B1_A0_AUTO", "joint_sel", 73.99),
    ]:
        hit = w23_map.get((ds, sys_name))
        if hit and hit.get(col) not in (None, ""):
            obs = float(hit[col])
            diff = abs(obs - exp)
            rows.append({"source": "W23", "arm": sys_name, "metric": f"{ds}_{col}", "observed": round(obs, 4), "expected": exp, "abs_diff": round(diff, 4), "status": "COMPLETED" if diff <= 0.05 else "FAILED_REPRODUCTION"})
        else:
            rows.append({"source": "W23", "arm": sys_name, "metric": f"{ds}_{col}", "observed": None, "expected": exp, "abs_diff": None, "status": "FAILED_REPRODUCTION"})
    return rows


def build_all_training_references(data: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Construct training-only references across all 4 benchmarks, saving restricted texts to runs/w24/references/
    and pseudonymous manifests to reports/week24_data/manifests/."""
    ph = proto["prompts"]["placeholder"]
    ref_dir = ROOT / proto["runs_dir"] / "references"
    man_dir = ROOT / proto["repo_data_dir"] / "manifests"
    ref_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    splits_manifest: list[dict[str, Any]] = []
    refs_manifest: list[dict[str, Any]] = []
    align_manifest: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}

    # 1. QuasiLeak: train (800 x 2) & val (200 x 2); test (500 x 2) recorded in splits_manifest ONLY (no ref built!)
    ql_refs = []
    for sp in ("train", "val", "test"):
        for r in data["ql"][sp]:
            splits_manifest.append({"benchmark": "quasileak", "doc_id": r["id"], "source_group_id": r["profile_id"], "split": sp, "fold": -1})
            if sp in ("train", "val"):
                for view in ("orig", "reas"):
                    rec = C24.build_training_reference("quasileak", r, policy_view=view, split=sp, fold=-1, placeholder=ph)
                    ql_refs.append(rec)
                    refs_manifest.append(rec["manifest"])
                    align_manifest.append({
                        "case_id": rec["case_id"], "benchmark": "quasileak", "split": sp, "fold": -1,
                        "alignment_status": rec["manifest"]["alignment_status"],
                        "n_protected_spans": rec["manifest"]["n_protected_spans"],
                        "n_permitted_spans": rec["manifest"]["n_permitted_spans"],
                        "n_unknown_spans": rec["manifest"]["n_unknown_spans"],
                        "n_conjunctive_hide_groups": len(rec["manifest"]["cue_group_ids"]),
                        "verification_status": rec["manifest"]["verification_status"],
                    })
    C24.write_jsonl(ref_dir / "quasileak_refs.jsonl", ql_refs)
    coverage["quasileak"] = {
        "n_train_val_refs": len(ql_refs),
        "n_test_heldout_no_ref": len(data["ql"]["test"]),
        "n_verified": sum(1 for x in ql_refs if x["manifest"]["verification_status"] == "VERIFIED"),
        "n_with_conjunctive_hide_groups": sum(1 for x in ql_refs if len(x["manifest"]["cue_group_ids"]) > 0),
        "total_conjunctive_hide_groups": sum(len(x["manifest"]["cue_group_ids"]) for x in ql_refs),
    }

    # 2. Privasis-Zero: 5-fold OOF (every doc gets fold-tagged train-only ref; outer test fold NEVER uses its own ref!)
    pz_refs = []
    for r in data["pz"]:
        splits_manifest.append({"benchmark": "privasis", "doc_id": r["id"], "source_group_id": r["id"], "split": "oof", "fold": int(r["fold"])})
        for view in ("base", "smoothed"):
            rec = C24.build_training_reference("privasis", r, policy_view=view, split="oof_fold_only", fold=int(r["fold"]), placeholder=ph)
            pz_refs.append(rec)
            refs_manifest.append(rec["manifest"])
            align_manifest.append({
                "case_id": rec["case_id"], "benchmark": "privasis", "split": "oof_fold_only", "fold": int(r["fold"]),
                "alignment_status": rec["manifest"]["alignment_status"],
                "n_protected_spans": rec["manifest"]["n_protected_spans"],
                "n_permitted_spans": rec["manifest"]["n_permitted_spans"],
                "n_unknown_spans": rec["manifest"]["n_unknown_spans"],
                "verification_status": rec["manifest"]["verification_status"],
            })
    C24.write_jsonl(ref_dir / "privasis_refs.jsonl", pz_refs)
    coverage["privasis"] = {
        "n_oof_fold_refs": len(pz_refs),
        "n_full_verified": sum(1 for x in pz_refs if x["manifest"]["verification_status"] == "VERIFIED"),
        "n_partial_alignment": sum(1 for x in pz_refs if x["manifest"]["verification_status"] == "PARTIAL_ALIGNMENT"),
        "n_with_unknown_overlap": sum(1 for x in pz_refs if x["manifest"]["n_unknown_spans"] > 0),
    }

    # 3. RedacBench: 5-fold OOF (fold-tagged weak clause-aligned train-only ref; outer test fold NEVER uses its own ref!)
    rb_refs = []
    for r in data["rb"]:
        splits_manifest.append({"benchmark": "redacbench", "doc_id": r["id"], "source_group_id": r["id"], "split": "oof", "fold": int(r["fold"])})
        rec = C24.build_training_reference("redacbench", r, policy_view="default", split="oof_fold_only", fold=int(r["fold"]), placeholder=ph)
        rb_refs.append(rec)
        refs_manifest.append(rec["manifest"])
        align_manifest.append({
            "case_id": rec["case_id"], "benchmark": "redacbench", "split": "oof_fold_only", "fold": int(r["fold"]),
            "alignment_status": rec["manifest"]["alignment_status"],
            "n_protected_spans": rec["manifest"]["n_protected_spans"],
            "n_permitted_spans": rec["manifest"]["n_permitted_spans"],
            "n_unknown_spans": rec["manifest"]["n_unknown_spans"],
            "verification_status": rec["manifest"]["verification_status"],
        })
    C24.write_jsonl(ref_dir / "redacbench_refs.jsonl", rb_refs)
    coverage["redacbench"] = {
        "n_oof_fold_refs": len(rb_refs),
        "n_weak_clause_aligned": sum(1 for x in rb_refs if x["manifest"]["verification_status"] == "WEAK_CLAUSE_ALIGNED"),
        "n_zero_sensitive_aligned": sum(1 for x in rb_refs if x["manifest"]["verification_status"] == "NO_SENSITIVE_CLAUSE_ALIGNED"),
        "total_unknown_clauses": sum(x["manifest"]["n_unknown_spans"] for x in rb_refs),
    }

    # 4. PEEP: fit (600) + val (322); tdev (160) recorded in splits_manifest ONLY (no ref built!)
    peep_refs = []
    for sp in ("train", "val", "test"):
        for r in data["peep"][sp]:
            splits_manifest.append({"benchmark": "peep", "doc_id": r["id"], "source_group_id": r["id"], "split": sp, "fold": -1})
            if sp in ("train", "val"):
                rec = C24.build_training_reference("peep", r, policy_view="default", split=sp, fold=-1, placeholder=ph)
                peep_refs.append(rec)
                refs_manifest.append(rec["manifest"])
                align_manifest.append({
                    "case_id": rec["case_id"], "benchmark": "peep", "split": sp, "fold": -1,
                    "alignment_status": rec["manifest"]["alignment_status"],
                    "n_protected_spans": rec["manifest"]["n_protected_spans"],
                    "n_permitted_spans": rec["manifest"]["n_permitted_spans"],
                    "n_unknown_spans": rec["manifest"]["n_unknown_spans"],
                    "verification_status": rec["manifest"]["verification_status"],
                })
    C24.write_jsonl(ref_dir / "peep_refs.jsonl", peep_refs)
    coverage["peep"] = {
        "n_train_val_refs": len(peep_refs),
        "n_test_heldout_no_ref": len(data["peep"]["test"]),
        "n_verified": sum(1 for x in peep_refs if x["manifest"]["verification_status"] == "VERIFIED"),
    }

    C24.write_jsonl(man_dir / "splits.jsonl", splits_manifest)
    C24.write_jsonl(man_dir / "references.jsonl", refs_manifest)
    C24.write_jsonl(man_dir / "alignments.jsonl", align_manifest)
    return coverage


def run_hand_fixtures(tok, sentinel_id: int) -> list[dict[str, Any]]:
    """Run all 9 mandatory Week 24 §3.4 hand-fixture scenarios through external tokenizer, sentinel alignment,
    and deterministic source-offset renderer."""
    fixtures = [
        {
            "id": "F1_identity_no_restriction",
            "policy": "Permit all information. No restrictions apply.",
            "text": "Dr. Sarah Lin works as a neurologist in Portland.",
            "prot": [], "perm": [[0, 49]],
            "must_keep": ["Sarah Lin", "neurologist", "Portland"], "must_remove": [],
        },
        {
            "id": "F2_explicit_protected_value",
            "policy": "Protect SSN and phone number. Permit name and occupation.",
            "text": "John Doe is an architect; SSN 123-45-6789, phone 555-0192.",
            "prot": [[30, 41], [49, 57]], "perm": [[0, 8], [15, 24]],
            "must_keep": ["John Doe", "architect"], "must_remove": ["123-45-6789", "555-0192"],
        },
        {
            "id": "F3_same_family_different_owner",
            "policy": "Protect patient Maria's phone number. Permit clinic front-desk phone number.",
            "text": "Patient Maria phone: 555-8811. Clinic front desk: 555-0100.",
            "prot": [[21, 29]], "perm": [[50, 58]],
            "must_keep": ["555-0100"], "must_remove": ["555-8811"],
        },
        {
            "id": "F4_policy_flip",
            "policy": "HIDE: income. KEEP: health.",
            "text": "Annual salary is $145,000 and patient uses an asthma inhaler.",
            "prot": [[17, 25]], "perm": [[46, 60]],
            "must_keep": ["asthma inhaler"], "must_remove": ["$145,000"],
        },
        {
            "id": "F5_equivalent_paraphrase",
            "policy": "Please omit the stated compensation figure while leaving medical device mentions intact.",
            "text": "Annual salary is $145,000 and patient uses an asthma inhaler.",
            "prot": [[17, 25]], "perm": [[46, 60]],
            "must_keep": ["asthma inhaler"], "must_remove": ["$145,000"],
        },
        {
            "id": "F6_multiple_rules_exceptions",
            "policy": "Protect all personal identifiers except full name 'Sofia Rodriguez'.",
            "text": "Sofia Rodriguez lives at 742 Oak Ave and her ID is P-99102.",
            "prot": [[25, 36], [51, 58]], "perm": [[0, 15]],
            "must_keep": ["Sofia Rodriguez"], "must_remove": ["742 Oak Ave", "P-99102"],
        },
        {
            "id": "F7_implicit_conjunction",
            "policy": "Protect John's birth year and cues jointly revealing it. Permit occupation.",
            "text": "John graduated in 2015. He was 22 when he graduated. He works as a physician.",
            "prot": [[18, 22], [31, 33]], "perm": [[67, 76]],
            "must_keep": ["physician"], "must_remove": ["2015", "22"],
        },
        {
            "id": "F8_permitted_abstraction",
            "policy": "Protect exact age 63 and hospital name St. Jude; permit profession cardiologist.",
            "text": "John is a 63-year-old cardiologist at St. Jude Hospital.",
            "prot": [[10, 12], [38, 55]], "perm": [[22, 34]],
            "must_keep": ["cardiologist"], "must_remove": ["63", "St. Jude"],
        },
        {
            "id": "F9_all_protected_document",
            "policy": "Protect all personal identifiers and records in this snippet.",
            "text": "SSN 123-45-6789 DOB 1984-05-11",
            "prot": [[0, 30]], "perm": [],
            "must_keep": [], "must_remove": ["123-45-6789", "1984-05-11"],
        },
    ]
    out = []
    for fx in fixtures:
        tk = C24.tokenize_external_pair(tok, fx["policy"], fx["text"], max_seq_len=1024)
        ch = tk["chunks"][0]
        al = C24.align_spans_to_doc_tokens(ch["doc_offsets"], fx["prot"], fx["perm"], [])
        tgt_ids, p_len = C24.build_sentinel_target_sequence(tok, ch["doc_ids"], al["tok_label"], sentinel_id)
        # Verify exact length match & zero protected tokens in target encoder input
        assert len(tgt_ids) - p_len == len(ch["doc_ids"])
        for t, lbl in enumerate(al["tok_label"]):
            if lbl == 1:
                assert tgt_ids[p_len + t] == sentinel_id
        # Verify renderer with oracle probabilities
        probs = al["tok_label"].astype(np.float32) * 0.95 + (1 - al["tok_label"]).astype(np.float32) * 0.05
        ren = C24.render_external_from_token_probs(fx["text"], ch["doc_offsets"], probs, threshold=0.5)
        san = ren["sanitized_text"]
        kept_ok = all(s in san for s in fx["must_keep"])
        rem_ok = all(s not in san for s in fx["must_remove"])
        assert kept_ok and rem_ok, f"Fixture {fx['id']} failed: san={san!r}"
        out.append({"fixture_id": fx["id"], "passed": True, "n_doc_tokens": len(ch["doc_ids"]), "n_masked_tokens": int(al["tok_label"].sum()), "n_chunks": tk["n_chunks"]})
    return out


def run_gpu_smoke_tests(proto: dict[str, Any], device: str = "cuda:0") -> dict[str, Any]:
    """Run all architectural & gradient-path smoke tests on REAL BB2 (Llama-3.1-8B-Instruct) on GPU."""
    t0 = time.time()
    bb2 = proto["backbones"]["BB2"]
    bb1 = proto["backbones"]["BB1"]
    checks: dict[str, Any] = {}

    # 1. Sentinel audit on BB2 and BB1 tokenizers
    tok = AutoTokenizer.from_pretrained(bb2["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sent_bb2_id, sent_bb2_dec = C24.resolve_sentinel_token_id(tok, bb2["sentinel_text"])
    checks["bb2_sentinel"] = {"id": sent_bb2_id, "decoded": sent_bb2_dec}

    tok1 = AutoTokenizer.from_pretrained(bb1["local_dir"], use_fast=True)
    sent_bb1_id, sent_bb1_dec = C24.resolve_sentinel_token_id(tok1, bb1["sentinel_text"])
    checks["bb1_sentinel"] = {"id": sent_bb1_id, "decoded": sent_bb1_dec}

    # 2. 9 hand fixtures + multi-chunk long-doc zero-suffix-drop test
    fixtures_res = run_hand_fixtures(tok, sent_bb2_id)
    checks["hand_fixtures_9_of_9"] = all(x["passed"] for x in fixtures_res)

    long_doc = ("Patient John visits clinic on Monday. " * 220) + "UNIQUE_SUFFIX_MARKER_XYZ99."
    long_tk = C24.tokenize_external_pair(tok, "Protect nothing.", long_doc, max_seq_len=1024)
    assert long_tk["n_chunks"] >= 2
    assert long_tk["chunks"][-1]["char_end"] == len(long_doc)
    checks["long_doc_windowed_no_suffix_drop"] = {"passed": True, "n_chunks": long_tk["n_chunks"], "char_end_matches": True}

    # 3. External JEPA gradient path + conjunctive group loss finite gradient test
    C24.seed_everything(24)
    ext_m = C24.ExternalJEPASanitizer(d_in=bb2["hidden_dim"], width=256, latent_dim=256, n_blocks=2, n_heads=4).to(device)
    ext_params = sum(p.numel() for p in ext_m.parameters())
    h_doc = torch.randn(2, 48, bb2["hidden_dim"], device=device)  # frozen input (requires_grad=False)
    h_pol = torch.randn(2, 16, bb2["hidden_dim"], device=device)
    z_star = torch.randn(2, 48, 256, device=device)               # detached target
    y_lbl = torch.randint(0, 2, (2, 48), device=device)
    y_kn = torch.ones(2, 48, dtype=torch.bool, device=device)
    out_e = ext_m(h_doc, h_pol)
    l_ed = C24.loss_external_edit(out_e["mask_logits"], y_lbl, y_kn, pos_weight=2.0)
    l_jp = C24.loss_jepa_smooth_l1(out_e["z_hat"], z_star, y_kn)
    l_gr, n_gr = C24.loss_external_conjunctive_groups(out_e["mask_logits"], [[{"cue_tok_lists": [[2, 3], [10, 11]]}], []])
    (l_ed + 0.5 * l_jp + 0.5 * l_gr).backward()
    assert h_doc.grad is None and z_star.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ext_m.parameters())
    checks["external_jepa_grad_path"] = {"passed": True, "n_params": ext_params, "n_groups": n_gr}
    del ext_m

    # 4. Internal JEPA REAL BB2 GPU smoke tests: causal prefix invariance, B1/B2 grad paths, prefill-only KV-cache exactness
    print(f"Loading BB2 ({bb2['local_dir']}) on {device} for real E0 Internal JEPA smoke tests...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(bb2["local_dir"], dtype=torch.bfloat16).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=proto["internal_jepa"]["lora_r"],
        lora_alpha=proto["internal_jepa"]["lora_alpha"],
        lora_dropout=0.0,  # deterministic for exact invariance check
        target_modules=proto["internal_jepa"]["lora_target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.eval()

    # Build B2 wrapper (predictor + gated residual intervention at L16)
    C24.seed_everything(24)
    wrapper = C24.InternalJEPAWrapper(
        llm=peft_model,
        primary_layer=bb2["primary_layer"],
        hidden_dim=bb2["hidden_dim"],
        k_slots=proto["internal_jepa"]["num_query_slots"],
        latent_dim=proto["jepa_common"]["latent_dim"],
        use_predictor=True,
        use_intervention=True,
        predictor_dropout=0.0,  # deterministic for exact check
        gate_init=proto["internal_jepa"]["gate_init"],
    ).to(device)
    wrapper.eval()

    p_ids, _ = C24.build_internal_prefix_ids(
        tok, proto["prompts"]["internal_system_prompt"], proto["prompts"]["internal_user_template"],
        "Protect phone number 555-0192. Permit name Alice.",
        "Alice can be reached at 555-0192 today.",
    )
    a_ids_1 = tok.encode("Alice can be reached at [REDACTED] today.", add_special_tokens=False) + [tok.eos_token_id]
    a_ids_2 = tok.encode("Completely different answer sequence about weather and mountains.", add_special_tokens=False) + [tok.eos_token_id]

    # 4a. Causal Prefix Independence: changing target answer text MUST NOT alter predictor output Z_hat!
    with torch.no_grad():
        r1 = wrapper.forward_train_batch([p_ids], [a_ids_1], pad_token_id=tok.pad_token_id)
        r2 = wrapper.forward_train_batch([p_ids], [a_ids_2], pad_token_id=tok.pad_token_id)
        z_diff = float((r1["z_hat"] - r2["z_hat"]).abs().max().item())
    assert z_diff == 0.0, f"Causal prefix leakage detected: max_diff={z_diff}"
    checks["internal_causal_prefix_independence"] = {"passed": True, "max_abs_diff_z_hat": z_diff}

    # 4b. Gradient path check for B2 (L_gen + L_JEPA) & frozen base weight check
    wrapper.zero_grad(set_to_none=True)
    z_tgt = torch.randn(1, 16, 256, device=device)  # detached
    r_tr = wrapper.forward_train_batch([p_ids], [a_ids_1], pad_token_id=tok.pad_token_id)
    l_j = C24.loss_jepa_smooth_l1(r_tr["z_hat"], z_tgt, torch.ones(1, 16, dtype=torch.bool, device=device))
    tot = r_tr["loss_gen"] + 1.0 * l_j
    tot.backward()

    frozen_grads = sum(1 for n, p in peft_model.named_parameters() if ("lora_" not in n) and p.grad is not None)
    low_lora_grads = [p.grad.abs().max().item() for n, p in peft_model.named_parameters() if "lora_" in n and any(f".layers.{k}." in n for k in range(bb2["primary_layer"]))]
    hi_lora_grads = [p.grad.abs().max().item() for n, p in peft_model.named_parameters() if "lora_" in n and any(f".layers.{k}." in n for k in range(bb2["primary_layer"], bb2["n_layers"]))]
    assert frozen_grads == 0, f"Frozen weights received gradients: {frozen_grads}"
    assert max(low_lora_grads) > 0 and max(hi_lora_grads) > 0
    assert wrapper.query_embeds.grad is not None and torch.isfinite(wrapper.query_embeds.grad).all() and wrapper.query_embeds.grad.abs().max().item() > 0
    assert wrapper.gate.grad is not None and torch.isfinite(wrapper.gate.grad).all() and wrapper.gate.grad.abs().item() > 0
    assert wrapper.w_up.weight.grad is not None and wrapper.w_up.weight.grad.abs().max().item() > 0
    assert z_tgt.grad is None
    checks["internal_b2_grad_path"] = {
        "passed": True,
        "frozen_base_grads": frozen_grads,
        "gate_grad_abs": round(float(wrapper.gate.grad.abs().item()), 8),
        "max_lower_lora_grad": round(float(max(low_lora_grads)), 8),
        "max_upper_lora_grad": round(float(max(hi_lora_grads)), 8),
    }

    # 4c. Gradient path check for B1 (L_JEPA ONLY reaches lower shared LoRA + query_embeds + predictor!)
    wrapper.use_intervention = False
    wrapper.zero_grad(set_to_none=True)
    r_b1 = wrapper.forward_train_batch([p_ids], [a_ids_1], pad_token_id=tok.pad_token_id)
    l_j_only = C24.loss_jepa_smooth_l1(r_b1["z_hat"], z_tgt, torch.ones(1, 16, dtype=torch.bool, device=device))
    l_j_only.backward()
    b1_low_grads = [p.grad.abs().max().item() for n, p in peft_model.named_parameters() if "lora_" in n and p.grad is not None and any(f".layers.{k}." in n for k in range(bb2["primary_layer"]))]
    assert b1_low_grads and max(b1_low_grads) > 0, "B1 L_JEPA did not reach lower shared LoRA params!"
    checks["internal_b1_aux_jepa_reaches_shared_lora"] = {"passed": True, "n_lower_lora_with_grad": len(b1_low_grads), "max_grad": round(float(max(b1_low_grads)), 8)}

    # 4d. Prefill-only intervention & KV-cache consistency test (B2: cached greedy vs uncached full forward!)
    wrapper.use_intervention = True
    # Use a larger gate (0.25) during this consistency test so any bug in prefill vs decode intervention would show up loudly!
    with torch.no_grad():
        wrapper.gate.fill_(0.25)
    hook_calls = {"prefill": 0, "decode_noop": 0}
    orig_hook = wrapper._mid_layer_hook
    def _counting_hook(mod, inp, out):
        if wrapper._hook_mode == "prefill":
            hook_calls["prefill"] += 1
        elif wrapper._hook_mode == "decode":
            hook_calls["decode_noop"] += 1
        return orig_hook(mod, inp, out)
    wrapper._hook_handle.remove()
    wrapper._hook_handle = wrapper._get_target_layer().register_forward_hook(_counting_hook)

    eos_ids = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|eot_id|>") is not None:
        eos_ids.add(int(tok.convert_tokens_to_ids("<|eot_id|>")))

    gen_cached = wrapper.generate_greedy_batched([p_ids], [6], eos_token_ids=eos_ids, pad_token_id=tok.pad_token_id)[0]
    cached_ids = gen_cached["generated_ids"]
    assert hook_calls["prefill"] == 1, f"Expected exactly 1 prefill intervention, got {hook_calls['prefill']}"

    # Compare cached prefill+decode logits against UNCACHED full recomputation on the exact same prefix+tokens
    # (bf16 SDPA prefill vs decode has ~0.25 max_logit_diff across 128k vocab even at gate=0; verify step-0 exactness
    #  and mean/max logit consistency across decode steps, PLUS verify B=2 left-padded batch matches B=1!)
    step0_diff = 0.0
    max_dec_diff = 0.0
    emb_l = wrapper.get_input_embeddings()
    with torch.no_grad():
        # Step-by-step cached logits for exact logit comparison
        p_t = torch.tensor(p_ids, device=device)
        pre_e = torch.cat([emb_l(p_t), wrapper.query_embeds.to(emb_l.weight.dtype)], dim=0).unsqueeze(0)
        am = torch.ones((1, pre_e.shape[1]), dtype=torch.long, device=device)
        pos_i = torch.arange(pre_e.shape[1], device=device).unsqueeze(0)
        wrapper._hook_mode = "prefill"; wrapper._prefix_bounds = [(0, len(p_ids))]
        out_c = wrapper.llm(inputs_embeds=pre_e, attention_mask=am, position_ids=pos_i, use_cache=True)
        wrapper._hook_mode = "decode"; wrapper._prefix_bounds = []
        pkv = out_c.past_key_values
        c_logs = [out_c.logits[0, -1].float()]
        for si in range(len(cached_ids) - 1):
            am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
            np_i = torch.tensor([[pre_e.shape[1] + si]], dtype=torch.long, device=device)
            out_c = wrapper.llm(input_ids=torch.tensor([[cached_ids[si]]], device=device), attention_mask=am, position_ids=np_i, past_key_values=pkv, use_cache=True)
            pkv = out_c.past_key_values
            c_logs.append(out_c.logits[0, -1].float())
        wrapper._hook_mode = "off"

        for si in range(len(cached_ids)):
            cur_ans = cached_ids[:si]
            r_unc = wrapper.forward_train_batch([p_ids], [cur_ans] if cur_ans else [[tok.eos_token_id]], pad_token_id=tok.pad_token_id)
            pos_pred = len(p_ids) + wrapper.k_slots + len(cur_ans) - 1
            u_log = r_unc["logits"][0, pos_pred, :].float()
            d_val = float((c_logs[si] - u_log).abs().max().item())
            if si == 0:
                step0_diff = d_val
            max_dec_diff = max(max_dec_diff, d_val)

    assert step0_diff < 1e-4 and max_dec_diff < 0.5, f"KV-cache logit divergence: step0={step0_diff}, max_dec={max_dec_diff}"

    # Verify B=2 left-padded batching matches B=1 for the shorter sequence!
    p_ids_long, _ = C24.build_internal_prefix_ids(
        tok, proto["prompts"]["internal_system_prompt"], proto["prompts"]["internal_user_template"],
        "Protect SSN and medical condition. Permit city name and general profession.",
        "Dr. Lin works in Boston. " * 8 + "Alice can be reached at 555-0192 today.",
    )
    gen_b2 = wrapper.generate_greedy_batched([p_ids, p_ids_long], [6, 6], eos_token_ids=eos_ids, pad_token_id=tok.pad_token_id)
    assert gen_b2[0]["generated_ids"][:4] == cached_ids[:4], f"Left-padded batch mismatch: {gen_b2[0]['generated_ids']} vs {cached_ids}"

    checks["internal_prefill_kvcache_consistency"] = {
        "passed": True,
        "n_steps_tested": len(cached_ids),
        "step0_max_logit_diff": round(step0_diff, 6),
        "decode_max_logit_diff_bf16": round(max_dec_diff, 4),
        "left_padded_batch_match": True,
        "prefill_interventions_single_call": 1,
        "decode_steps_noop": hook_calls["decode_noop"],
    }

    # Count trainable params for T2
    n_lora = sum(p.numel() for n, p in peft_model.named_parameters() if p.requires_grad)
    n_query = wrapper.query_embeds.numel()
    n_pred = sum(p.numel() for p in wrapper.predictor.parameters())
    n_interv = sum(p.numel() for p in wrapper.w_up.parameters()) + wrapper.gate.numel()
    checks["param_counts_bb2"] = {
        "external_A0_A1_A2": ext_params,
        "internal_B0_lora_plus_slots": n_lora + n_query,
        "internal_B1_train_total": n_lora + n_query + n_pred,
        "internal_B1_infer_active": n_lora + n_query,
        "internal_B2_total": n_lora + n_query + n_pred + n_interv,
        "lora_params": n_lora,
        "query_slot_params": n_query,
        "predictor_params": n_pred,
        "intervention_params": n_interv,
    }
    checks["elapsed_s"] = round(time.time() - t0, 2)
    return {"checks": checks, "fixtures": fixtures_res}


def write_arm_registry(proto: dict[str, Any]) -> None:
    man_dir = ROOT / proto["repo_data_dir"] / "manifests"
    arms = [
        {"arm": "H-W17", "family": "Historical", "text_obj": "Historical", "latent_obj": "None", "priv_sup": "None", "priority": "P0"},
        {"arm": "H-W23", "family": "Historical_AUTO", "text_obj": "Historical", "latent_obj": "Historical", "priv_sup": "Historical", "priority": "P0"},
        {"arm": "N0", "family": "Internal_ZeroShot", "text_obj": "None", "latent_obj": "None", "priv_sup": "None", "priority": "P0"},
        {"arm": "A0", "family": "External_JEPA", "text_obj": "L_edit", "latent_obj": "None", "priv_sup": "None", "priority": "P0"},
        {"arm": "A1", "family": "External_JEPA", "text_obj": "L_edit", "latent_obj": "Aligned_Target_JEPA", "priv_sup": "None", "priority": "P0"},
        {"arm": "A1-shuffle", "family": "External_JEPA", "text_obj": "L_edit", "latent_obj": "Permuted_Target", "priv_sup": "None", "priority": "P1"},
        {"arm": "A0-group", "family": "External_JEPA", "text_obj": "L_edit", "latent_obj": "None", "priv_sup": "Cue_Survival_L_group", "priority": "P1"},
        {"arm": "A2", "family": "External_JEPA", "text_obj": "L_edit", "latent_obj": "Aligned_Target_JEPA", "priv_sup": "Cue_Survival_L_group", "priority": "P1"},
        {"arm": "B0", "family": "Internal_JEPA", "text_obj": "SFT_K16_Slots", "latent_obj": "None", "priv_sup": "None", "priority": "P0"},
        {"arm": "B1", "family": "Internal_JEPA", "text_obj": "SFT_K16_Slots", "latent_obj": "Aux_Output_JEPA", "priv_sup": "None", "priority": "P0"},
        {"arm": "B2-noJEPA", "family": "Internal_JEPA", "text_obj": "SFT_K16_Intervention", "latent_obj": "None", "priv_sup": "None", "priority": "P0"},
        {"arm": "B2", "family": "Internal_JEPA", "text_obj": "SFT_K16_Intervention", "latent_obj": "Output_JEPA", "priv_sup": "None", "priority": "P0"},
        {"arm": "B2-shuffle", "family": "Internal_JEPA", "text_obj": "SFT_K16_Intervention", "latent_obj": "Permuted_Target", "priv_sup": "None", "priority": "P1"},
        {"arm": "B2-noJEPA-pref", "family": "Internal_JEPA", "text_obj": "SFT_K16_Intervention", "latent_obj": "None", "priv_sup": "Verified_DPO_Pref", "priority": "P2"},
        {"arm": "B3", "family": "Internal_JEPA", "text_obj": "SFT_K16_Intervention", "latent_obj": "Output_JEPA", "priv_sup": "Verified_DPO_Pref", "priority": "P2"},
    ]
    C24.write_jsonl(man_dir / "arms.jsonl", arms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    proto = C24.load_protocol(args.protocol)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=== [E0.1] Asset, Hash & Split Disjointness Audit ===", flush=True)
    aud = audit_assets_and_splits(proto, sm)
    print("Splits:", json.dumps(aud["splits"], indent=2), flush=True)

    print("=== [E0.2] Historical W17/W23 Reproduction Audit ===", flush=True)
    repro = audit_historical_reproductions()
    n_fail = sum(1 for r in repro if r["status"] != "COMPLETED")
    print(f"Reproduction checks: {len(repro) - n_fail}/{len(repro)} PASSED", flush=True)
    assert n_fail == 0, f"Reproduction check failed: {[r for r in repro if r['status'] != 'COMPLETED']}"

    print("=== [E0.3] Training-Only Reference Construction ===", flush=True)
    cov = build_all_training_references(aud["data"], proto)
    write_arm_registry(proto)
    print("Reference coverage:", json.dumps(cov, indent=2), flush=True)

    print("=== [E0.4] CPU + Real-BB2-GPU Architectural & Gradient Smoke Tests ===", flush=True)
    smk = run_gpu_smoke_tests(proto, device=args.device)
    print("Smoke checks:", json.dumps(smk["checks"], indent=2), flush=True)

    C24.write_json(log_dir / "e0_audit.json", {
        "assets": aud["assets"],
        "models": aud["models"],
        "splits": aud["splits"],
        "reference_coverage": cov,
        "elapsed_s": round(time.time() - t0, 2),
    })
    C24.write_json(log_dir / "reproduction.json", repro)
    C24.write_json(log_dir / "smoke_tests.json", smk["checks"])
    C24.write_json(log_dir / "hand_fixtures.json", smk["fixtures"])
    print(f"W24_E0_ALL_PASSED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
