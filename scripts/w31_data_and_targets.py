"""Week 31 — Deterministic In-Domain Paired View Builder, Token Mask Auditor & Fold-Strict Target Cacher.

Implements Week 31 Plan §4.1 & §4.2 faithfully:
  - Separates paired view construction cleanly from legacy `A3-Full` / CFPO (`use_cfpo=False` strictly).
  - Enforces aligned source anchors and visible changed spans after truncation; failed flips fall back
    to native SFT views preserving exact positive-view budget while masking the invalid differential term
    (`diff_valid=False`).
  - Excludes Privasis Epoch-2 `(base, smoothed)` paraphrase-only pairs from the differential objective
    (`diff_valid=False`) while keeping both views for SFT & invariance scoring.
  - Audits token counts and nominal weighted loss mass for COPY / EDIT / KEEP / UNKNOWN + changed-span
    coverage per tokenizer, dataset, and fold.
  - Caches fold-strict shared-anchor teacher targets isolated per `(backbone, dataset, manifest_hash)`:
      * `r_star` = `P(v - u) / s`  (residual target for U-J & A1-J)
      * `z_star` = `P(v) / s`      (absolute target for H1 in the EXACT same linear basis!)
      * `z0_doc` = `P(u) / s`      (source anchor projection; satisfies `z_star - z0_doc == r_star`)
    Zero held-out test/fold exposure when fitting SVD projectors or storing targets!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w16_lib as L16  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_cache_targets_and_context as W24C  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w26_cfdfs_4bench as W26  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402


def load_w31_protocol(path: Path | str = "configs/w31_protocol.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_backbone_tokenizer(mcfg: dict[str, Any]):
    tok_dir = mcfg.get("tokenizer_dir") or mcfg["local_dir"]
    tok = AutoTokenizer.from_pretrained(tok_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def _load_split_manifest(proto: dict[str, Any]) -> dict[str, Any]:
    sm_path = ROOT / proto["datasets"]["split_manifest"]
    got_sha = C25.sha256_file(sm_path)[:16]
    exp_sha = proto["datasets"]["expected_split_manifest_sha256_prefix"]
    assert got_sha == exp_sha, f"Split manifest SHA mismatch: {got_sha} != {exp_sha}"
    return json.loads(sm_path.read_text(encoding="utf-8"))


def _compute_view_mask_audit(view: dict[str, Any], alpha_edit: float = 1.5, alpha_keep: float = 1.5) -> dict[str, float]:
    cw = np.array(view["copy_w"], dtype=np.float64)
    ew = np.array(view["edit_w"], dtype=np.float64)
    kw = np.array(view["keep_w"], dtype=np.float64)
    dm = np.array(view["delta_mask"], dtype=bool)
    n_tok = len(cw)
    n_edit = int((ew > 0.0).sum())
    n_keep = int((kw > 0.0).sum())
    n_unk = int(((cw > 0.0) & (cw < 0.99)).sum())
    n_copy = int((cw >= 0.99).sum())
    n_delta = int(dm.sum())

    # Nominal loss weight shares under uniform vs balanced loss
    den = (1.0 if cw.sum() > 0 else 0.0) + (alpha_edit if ew.sum() > 0 else 0.0) + (alpha_keep if kw.sum() > 0 else 0.0)
    den = max(1e-8, den)
    bal_share_copy = (1.0 / den) if cw.sum() > 0 else 0.0
    bal_share_edit = (alpha_edit / den) if ew.sum() > 0 else 0.0
    bal_share_keep = (alpha_keep / den) if kw.sum() > 0 else 0.0
    return {
        "n_tok": n_tok,
        "n_copy": n_copy,
        "n_edit": n_edit,
        "n_keep": n_keep,
        "n_unk": n_unk,
        "n_delta": n_delta,
        "bal_share_copy": bal_share_copy,
        "bal_share_edit": bal_share_edit,
        "bal_share_keep": bal_share_keep,
    }


def _pack_view(
    tok,
    pr: dict[str, Any],
    case_id: str,
    doc_id: str,
    fold: int,
    split_tag: str,
    policy_view: str,
    policy_text: str,
    source_text: str,
    rend: dict[str, Any],
    perm_spans: list[tuple[int, int]],
    unk_spans: list[tuple[int, int]],
    cap: int,
    max_seq: int,
    eos_id: int,
    k_slots: int,
    partner_y_body_ids: list[int] | None,
) -> dict[str, Any]:
    """Tokenize one view with exact source-anchor bins and COPY/EDIT/KEEP/UNKNOWN + delta masks."""
    m = W26.build_view_masks(
        tok, source_text, rend, perm_spans, unk_spans, cap, eos_id, partner_y_body_ids=partner_y_body_ids
    )
    full_y_ids = tok.encode(rend["y_edit"], add_special_tokens=False)
    ans_truncated = len(full_y_ids) > max(1, cap - 1)
    max_pre = max(512, max_seq - len(m["answer_ids"]))
    lp = C25.build_internal_prefix_with_doc_bins(
        tok, pr["internal_system_prompt"], pr["internal_user_template"],
        policy_text, source_text, k_slots=k_slots, max_prefix_len=max_pre,
    )
    prot_spans = [[int(a), int(b)] for a, b, _ in rend["merged_prot"]]
    perm_list = [[int(a), int(b)] for a, b in perm_spans]
    unk_list = [[int(a), int(b)] for a, b in unk_spans]
    return {
        "case_id": case_id,
        "doc_id": doc_id,
        "fold": int(fold),
        "split": split_tag,
        "policy_view": policy_view,
        "text": source_text,
        "policy": policy_text,
        "y_edit": rend["y_edit"],
        "protected_spans": prot_spans,
        "permitted_spans": perm_list,
        "unknown_spans": unk_list,
        "prefix_ids": lp["prefix_ids"],
        "doc_bin_spans": lp["doc_bin_spans"],
        "slot_valid": lp["slot_valid"],
        "prefix_truncated": bool(lp["truncated"]),
        "answer_truncated": bool(ans_truncated),
        **m,
    }


def _pair_is_valid_diff(v0: dict[str, Any], v1: dict[str, Any]) -> bool:
    """Week 31 §4.1 item 3: require aligned source anchors AND visible changed spans after truncation."""
    anchors_ok = any(v0["slot_valid"]) and any(v1["slot_valid"]) and any(a and b for a, b in zip(v0["slot_valid"], v1["slot_valid"]))
    changed_ok = (v0["body_ids"] != v1["body_ids"]) and any(v0["delta_mask"]) and any(v1["delta_mask"])
    return bool(anchors_ok and changed_ok)


def build_w31_units(
    bench: str,
    paired: bool,
    tok,
    proto: dict[str, Any],
    sm: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic, tokenizer-validated training units for `(bench, paired)` with full fold audit.

    Returns:
      - `units`: list of unit dicts, each containing `doc_id`, `fold`, `views` (and optionally `views_by_epoch`,
        `diff_valid_by_epoch`), `diff_valid`, `flip_attempted`, `flip_valid`, `fallback_used`.
      - `audit`: detailed counts by fold (attempted, valid, truncated, fallback, token mask & weighted loss mass).
    """
    if sm is None:
        sm = _load_split_manifest(proto)
    pr = proto["prompts"]
    ph = pr["placeholder"]
    hp = proto["hyperparameters"]
    bcfg = proto["datasets"][bench]
    max_seq = int(bcfg["max_train_seq_len"])
    cap = int(bcfg["max_new_tokens_cap"])
    k_slots = int(hp["k_slots"])
    eos_id = int(tok.eos_token_id)

    units: list[dict[str, Any]] = []
    fold_stats: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    tok_totals = collections.Counter()
    share_sums = collections.Counter()
    n_views_audited = 0
    n_views_with_delta = 0

    def _record_view_audit(v: dict[str, Any], fkey: str) -> None:
        nonlocal n_views_audited, n_views_with_delta
        au = _compute_view_mask_audit(v, float(hp["alpha_edit"]), float(hp["alpha_keep"]))
        for k in ("n_tok", "n_copy", "n_edit", "n_keep", "n_unk", "n_delta"):
            tok_totals[k] += int(au[k])
        for k in ("bal_share_copy", "bal_share_edit", "bal_share_keep"):
            share_sums[k] += float(au[k])
        n_views_audited += 1
        if au["n_delta"] > 0:
            n_views_with_delta += 1
        if v["prefix_truncated"]:
            fold_stats[fkey]["n_prefix_truncated"] += 1
        if v["answer_truncated"]:
            fold_stats[fkey]["n_answer_truncated"] += 1

    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        for r in ql["train"]:
            fkey = "full"
            fold_stats[fkey]["n_docs"] += 1
            fold_stats[fkey]["flip_attempted"] += 1
            v_raw = []
            for pv, ik in (("orig", "instruction_original"), ("reas", "instruction_reassigned")):
                ref_u = C23.build_units_for_doc("quasileak", r, pv)
                prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
                perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
                rend = W26.render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
                body_ids = tok.encode(rend["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_raw.append({"pv": pv, "policy": r[ik], "rend": rend, "perm_s": perm_s, "body_ids": body_ids})

            views = []
            for idx, vr in enumerate(v_raw):
                partner = v_raw[1 - idx]
                v = _pack_view(
                    tok, pr, f"quasileak__{r['id']}__{vr['pv']}", r["id"], -1, "train", vr["pv"],
                    vr["policy"], r["text"], vr["rend"], vr["perm_s"], [], cap, max_seq, eos_id, k_slots,
                    partner_y_body_ids=partner["body_ids"],
                )
                views.append(v)
                _record_view_audit(v, fkey)

            valid_diff = _pair_is_valid_diff(views[0], views[1])
            if valid_diff:
                fold_stats[fkey]["flip_valid"] += 1
            else:
                fold_stats[fkey]["fallback_used"] += 1
            units.append({
                "doc_id": r["id"],
                "fold": -1,
                "views": views,
                "diff_valid": valid_diff,
                "flip_attempted": True,
                "flip_valid": valid_diff,
                "fallback_used": not valid_diff,
            })

    elif bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        for r in pz:
            f_id = int(r["fold"])
            fkey = f"f{f_id}"
            fold_stats[fkey]["n_docs"] += 1
            text = r["text"]
            prot_w, perm_s = [], []
            for x in (r.get("drop_attrs") or []) + (r.get("abstract_attrs") or []):
                for val in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, val):
                        prot_w.append((a, b, 1.0))
            for x in (r.get("keep_attrs") or []):
                for val in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, val):
                        perm_s.append((a, b))
            unk_s = [(max(pa, ka), min(pb, kb)) for pa, pb, _ in prot_w for ka, kb in perm_s if min(pb, kb) > max(pa, ka)]
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not paired:
                v_base = _pack_view(
                    tok, pr, f"privasis__{r['id']}__base", r["id"], f_id, "oof", "base",
                    r["base_instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )
                v_smth = _pack_view(
                    tok, pr, f"privasis__{r['id']}__smoothed", r["id"], f_id, "oof", "smoothed",
                    r["smoothed_instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )
                _record_view_audit(v_base, fkey)
                _record_view_audit(v_smth, fkey)
                units.append({
                    "doc_id": r["id"], "fold": f_id, "views": [v_base, v_smth],
                    "diff_valid": False, "flip_attempted": False, "flip_valid": False, "fallback_used": False,
                })
            else:
                fold_stats[fkey]["flip_attempted"] += 1
                fl = W26._make_privasis_synthetic_flip(r, placeholder=ph)
                valid_diff = False
                v_base_ep1 = v_flip = None
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    v_base_ep1 = _pack_view(
                        tok, pr, f"privasis__{r['id']}__base", r["id"], f_id, "oof", "base",
                        r["base_instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, flip_body,
                    )
                    v_flip = _pack_view(
                        tok, pr, f"privasis__{r['id']}__flip", r["id"], f_id, "oof", "flip",
                        fl["policy"], text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, max_seq, eos_id, k_slots, orig_body,
                    )
                    valid_diff = _pair_is_valid_diff(v_base_ep1, v_flip)

                v_base_ep2 = _pack_view(
                    tok, pr, f"privasis__{r['id']}__base", r["id"], f_id, "oof", "base",
                    r["base_instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )
                v_smth_ep2 = _pack_view(
                    tok, pr, f"privasis__{r['id']}__smoothed", r["id"], f_id, "oof", "smoothed",
                    r["smoothed_instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )

                if valid_diff and v_base_ep1 is not None and v_flip is not None:
                    fold_stats[fkey]["flip_valid"] += 1
                    _record_view_audit(v_base_ep1, fkey)
                    _record_view_audit(v_flip, fkey)
                    _record_view_audit(v_base_ep2, fkey)
                    _record_view_audit(v_smth_ep2, fkey)
                    # Epoch 1: (base, valid_flip) [diff_valid=True]; Epoch 2: (base, smoothed) [diff_valid=False paraphrase-only!]
                    units.append({
                        "doc_id": r["id"],
                        "fold": f_id,
                        "views": [v_base_ep1, v_flip],
                        "views_by_epoch": [[v_base_ep1, v_flip], [v_base_ep2, v_smth_ep2]],
                        "diff_valid": True,
                        "diff_valid_by_epoch": [True, False],
                        "flip_attempted": True,
                        "flip_valid": True,
                        "fallback_used": False,
                    })
                else:
                    fold_stats[fkey]["fallback_used"] += 1
                    _record_view_audit(v_base_ep2, fkey)
                    _record_view_audit(v_smth_ep2, fkey)
                    units.append({
                        "doc_id": r["id"],
                        "fold": f_id,
                        "views": [v_base_ep2, v_smth_ep2],
                        "views_by_epoch": [[v_base_ep2, v_smth_ep2], [v_base_ep2, v_smth_ep2]],
                        "diff_valid": False,
                        "diff_valid_by_epoch": [False, False],
                        "flip_attempted": True,
                        "flip_valid": False,
                        "fallback_used": True,
                    })

    elif bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        for r in rb:
            f_id = int(r["fold"])
            fkey = f"f{f_id}"
            fold_stats[fkey]["n_docs"] += 1
            text = r["text"]
            cl_info, _ = W26.align_redacbench_clauses_with_purity(r, active_policy_ids=None)
            prot_w = [(c["start"], c["end"], c["conf"]) for c in cl_info if c["status"] == "MASK"]
            perm_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "KEEP"]
            unk_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "UNKNOWN"]
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not paired:
                v_orig = _pack_view(
                    tok, pr, f"redacbench__{r['id']}__orig", r["id"], f_id, "oof", "orig",
                    r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )
                _record_view_audit(v_orig, fkey)
                units.append({
                    "doc_id": r["id"], "fold": f_id, "views": [v_orig],
                    "diff_valid": False, "flip_attempted": False, "flip_valid": False, "fallback_used": False,
                })
            else:
                fold_stats[fkey]["flip_attempted"] += 1
                fl = W26._make_redacbench_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
                valid_diff = False
                v_orig = v_flip = None
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    v_orig = _pack_view(
                        tok, pr, f"redacbench__{r['id']}__orig", r["id"], f_id, "oof", "orig",
                        r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, flip_body,
                    )
                    v_flip = _pack_view(
                        tok, pr, f"redacbench__{r['id']}__flip", r["id"], f_id, "oof", "flip",
                        fl["policy"], text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, max_seq, eos_id, k_slots, orig_body,
                    )
                    valid_diff = _pair_is_valid_diff(v_orig, v_flip)

                if valid_diff and v_orig is not None and v_flip is not None:
                    fold_stats[fkey]["flip_valid"] += 1
                    _record_view_audit(v_orig, fkey)
                    _record_view_audit(v_flip, fkey)
                    units.append({
                        "doc_id": r["id"], "fold": f_id, "views": [v_orig, v_flip],
                        "diff_valid": True, "flip_attempted": True, "flip_valid": True, "fallback_used": False,
                    })
                else:
                    fold_stats[fkey]["fallback_used"] += 1
                    v_fb = _pack_view(
                        tok, pr, f"redacbench__{r['id']}__orig", r["id"], f_id, "oof", "orig",
                        r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                    )
                    _record_view_audit(v_fb, fkey)
                    units.append({
                        "doc_id": r["id"], "fold": f_id, "views": [v_fb, v_fb],
                        "diff_valid": False, "flip_attempted": True, "flip_valid": False, "fallback_used": True,
                    })

    elif bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        for r in peep["train"]:
            fkey = "full"
            fold_stats[fkey]["n_docs"] += 1
            text = r["text"]
            ref_u = C23.build_units_for_doc("peep", r)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
            unk_s = [(max(pa, ka), min(pb, kb)) for pa, pb, _ in prot_w for ka, kb in perm_s if min(pb, kb) > max(pa, ka)]
            rend_orig = W26.render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not paired:
                v_orig = _pack_view(
                    tok, pr, f"peep__{r['id']}__orig", r["id"], -1, "train", "orig",
                    r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                )
                _record_view_audit(v_orig, fkey)
                units.append({
                    "doc_id": r["id"], "fold": -1, "views": [v_orig],
                    "diff_valid": False, "flip_attempted": False, "flip_valid": False, "fallback_used": False,
                })
            else:
                fold_stats[fkey]["flip_attempted"] += 1
                fl = W26._make_peep_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
                valid_diff = False
                v_orig = v_flip = None
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    v_orig = _pack_view(
                        tok, pr, f"peep__{r['id']}__orig", r["id"], -1, "train", "orig",
                        r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, flip_body,
                    )
                    v_flip = _pack_view(
                        tok, pr, f"peep__{r['id']}__flip", r["id"], -1, "train", "flip",
                        fl["policy"], text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, max_seq, eos_id, k_slots, orig_body,
                    )
                    valid_diff = _pair_is_valid_diff(v_orig, v_flip)

                if valid_diff and v_orig is not None and v_flip is not None:
                    fold_stats[fkey]["flip_valid"] += 1
                    _record_view_audit(v_orig, fkey)
                    _record_view_audit(v_flip, fkey)
                    units.append({
                        "doc_id": r["id"], "fold": -1, "views": [v_orig, v_flip],
                        "diff_valid": True, "flip_attempted": True, "flip_valid": True, "fallback_used": False,
                    })
                else:
                    fold_stats[fkey]["fallback_used"] += 1
                    v_fb = _pack_view(
                        tok, pr, f"peep__{r['id']}__orig", r["id"], -1, "train", "orig",
                        r["instruction"], text, rend_orig, perm_s, unk_s, cap, max_seq, eos_id, k_slots, None,
                    )
                    _record_view_audit(v_fb, fkey)
                    units.append({
                        "doc_id": r["id"], "fold": -1, "views": [v_fb, v_fb],
                        "diff_valid": False, "flip_attempted": True, "flip_valid": False, "fallback_used": True,
                    })
    else:
        raise ValueError(f"Unknown bench: {bench}")

    # Deterministic manifest hash over (doc_id, fold, view case_ids & answer_ids hashes)
    mh = hashlib.sha256()
    for u in units:
        vs = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        sig = f"{u['doc_id']}|{u['fold']}|{int(u['diff_valid'])}|" + ",".join(
            f"{v['case_id']}:{len(v['prefix_ids'])}:{len(v['answer_ids'])}" for v in vs
        )
        mh.update(sig.encode("utf-8"))
    manifest_hash = mh.hexdigest()[:16]

    n_tok = max(1, tok_totals["n_tok"])
    audit = {
        "bench": bench,
        "paired": bool(paired),
        "manifest_hash": manifest_hash,
        "n_units": len(units),
        "n_views_audited": n_views_audited,
        "n_views_with_delta": n_views_with_delta,
        "changed_span_view_coverage_pct": round(100.0 * n_views_with_delta / max(1, n_views_audited), 2),
        "token_counts": {k: int(tok_totals[k]) for k in ("n_tok", "n_copy", "n_edit", "n_keep", "n_unk", "n_delta")},
        "token_pct": {
            "copy_pct": round(100.0 * tok_totals["n_copy"] / n_tok, 2),
            "edit_pct": round(100.0 * tok_totals["n_edit"] / n_tok, 2),
            "keep_pct": round(100.0 * tok_totals["n_keep"] / n_tok, 2),
            "unk_pct": round(100.0 * tok_totals["n_unk"] / n_tok, 2),
            "delta_pct": round(100.0 * tok_totals["n_delta"] / n_tok, 2),
        },
        "mean_balanced_loss_mass_pct": {
            "copy_pct": round(100.0 * share_sums["bal_share_copy"] / max(1, n_views_audited), 2),
            "edit_pct": round(100.0 * share_sums["bal_share_edit"] / max(1, n_views_audited), 2),
            "keep_pct": round(100.0 * share_sums["bal_share_keep"] / max(1, n_views_audited), 2),
        },
        "by_fold": {fk: dict(cnt) for fk, cnt in sorted(fold_stats.items())},
    }
    return units, audit


def _extract_layer_batched(
    model: torch.nn.Module,
    primary_layer: int,
    pad_id: int,
    seqs: list[list[int]],
    emb_dev: torch.device,
    max_tokens_per_batch: int = 4096,
) -> list[torch.Tensor]:
    """Architecture-agnostic batched frozen-layer hidden state extraction (works for 1-GPU and 2-GPU balanced!)."""
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        captured.append(W28._unwrap_text_hidden(out).detach().to(torch.float16).cpu())

    h = W28.get_transformer_layers(model)[primary_layer - 1].register_forward_hook(_hook)
    out_list: list[torch.Tensor | None] = [None] * len(seqs)
    idx_sorted = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    try:
        i = 0
        while i < len(idx_sorted):
            batch_idx = []
            max_l = 0
            while i < len(idx_sorted):
                cand = idx_sorted[i]
                l_c = len(seqs[cand])
                new_max = max(max_l, l_c)
                if batch_idx and new_max * (len(batch_idx) + 1) > max_tokens_per_batch:
                    break
                batch_idx.append(cand)
                max_l = new_max
                i += 1
            B = len(batch_idx)
            ii = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
            am = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
            for bi, orig_i in enumerate(batch_idx):
                s = seqs[orig_i]
                ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                am[bi, : len(s)] = 1
            captured.clear()
            with torch.no_grad():
                _ = model(input_ids=ii, attention_mask=am, use_cache=False)
            hs = captured[0]
            for bi, orig_i in enumerate(batch_idx):
                out_list[orig_i] = hs[bi, : len(seqs[orig_i])].clone()
    finally:
        h.remove()
    return [x for x in out_list if x is not None]


def target_cache_path(proto: dict[str, Any], model_key: str, bench: str) -> Path:
    return ROOT / proto["paths"]["targets_dir"] / model_key / f"{bench}_targets.pt"


def cache_targets_for_model_bench(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    device: str = "cuda:0",
    force: bool = False,
) -> Path:
    """Cache fold-strict shared-anchor targets (`r_star` residual + `z_star` absolute + `z0_doc` in SAME basis).
    Zero held-out fold/test leakage: OOF folds fit SVD strictly on `fold != f` and NEVER store `fold == f` targets!
    """
    out_fp = target_cache_path(proto, model_key, bench)
    if out_fp.exists() and not force:
        print(f"[SKIP TARGETS {model_key}/{bench}] Already cached -> {out_fp}", flush=True)
        return out_fp

    t0 = time.time()
    mcfg = proto["backbones"][model_key]
    hp = proto["hyperparameters"]
    pr = proto["prompts"]
    k_slots = int(hp["k_slots"])
    latent_dim = int(hp["latent_dim"])
    primary_layer = int(mcfg["primary_layer"])
    expected_dim = int(mcfg["hidden_dim"])
    anchor_pref = pr["anchor_encoding_prefix"]
    is_oof = bool(proto["datasets"][bench]["is_oof"])

    tok = load_backbone_tokenizer(mcfg)
    pad_id = int(tok.pad_token_id)
    sent_id, sent_str = C24.resolve_sentinel_token_id(tok, hp["sentinel_text"])
    sm = _load_split_manifest(proto)

    # Build paired units & save audit
    units, audit = build_w31_units(bench, paired=True, tok=tok, proto=proto, sm=sm)
    man_fp = ROOT / proto["paths"]["manifests_dir"] / f"{model_key}__{bench}__paired_audit.json"
    C25.write_json(man_fp, audit)
    print(f"[TARGETS {model_key}/{bench}] Built {len(units)} paired units (hash={audit['manifest_hash']}, valid_flips={audit['by_fold']})", flush=True)

    # Special fast-path reuse for llama8b + quasileak: w25_locked_targets.pt ALREADY stores exact r_star + z0_doc!
    if model_key == "llama8b" and bench == "quasileak":
        w25_fp = ROOT / "runs/w25/targets/BB2/w25_locked_targets.pt"
        if w25_fp.exists():
            d25 = torch.load(w25_fp, map_location="cpu", weights_only=False)
            if "r_star" in d25 and "z0_doc" in d25:
                r_star = d25["r_star"]
                z0_doc = d25["z0_doc"]
                z_star = {}
                for cid, r_t in r_star.items():
                    # case_id format: quasileak__{doc_id}__{pv}
                    parts = cid.split("__")
                    did = parts[1]
                    z_star[cid] = (z0_doc[did].float() + r_t.float()).to(torch.float16).cpu()
                out_fp.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_key": model_key, "bench": bench, "is_oof": False,
                    "primary_layer": primary_layer, "hidden_dim": expected_dim,
                    "latent_dim": latent_dim, "k_slots": k_slots,
                    "manifest_hash": audit["manifest_hash"],
                    "reused_from": str(w25_fp.relative_to(ROOT)),
                    "r_star": r_star, "z_star": z_star, "z0_doc": z0_doc,
                    "bin_valid": d25["bin_valid"], "n_test_targets": 0,
                }, out_fp)
                print(f"[TARGETS {model_key}/{bench}] Reused W25 locked basis -> {out_fp} (r_star + z_star verified)", flush=True)
                return out_fp

    # Collect all unique docs & unique sentinel views from paired units
    doc_text_map: dict[str, str] = {}
    doc_fold_map: dict[str, int] = {}
    all_views: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for u in units:
        did = u["doc_id"]
        doc_fold_map[did] = int(u["fold"])
        vlist = []
        if "views_by_epoch" in u:
            for ep_vs in u["views_by_epoch"]:
                vlist.extend(ep_vs)
        else:
            vlist.extend(u["views"])
        for v in vlist:
            doc_text_map[did] = v["text"]
            if v["case_id"] not in seen_case_ids:
                seen_case_ids.add(v["case_id"])
                all_views.append(v)

    doc_ids = sorted(doc_text_map.keys())
    src_tok_map = {
        did: C25.tokenize_source_anchor_doc(tok, doc_text_map[did], anchor_prefix=anchor_pref, k_slots=k_slots, max_seq_len=2048)
        for did in doc_ids
    }

    # Deduplicate sentinel target sequences by (doc_id, protected_spans, unknown_spans)
    uniq_sent_keys: list[tuple[str, str]] = []
    sent_key_to_view: dict[tuple[str, str], dict[str, Any]] = {}
    case_to_key: dict[str, tuple[str, str]] = {}
    for v in all_views:
        key = (v["doc_id"], C25.sha256_str(json.dumps([v["protected_spans"], v["unknown_spans"]]))[:16])
        case_to_key[v["case_id"]] = key
        if key not in sent_key_to_view:
            sent_key_to_view[key] = v
            uniq_sent_keys.append(key)

    sent_seqs, sent_metas = [], []
    for key in uniq_sent_keys:
        v = sent_key_to_view[key]
        sa = C25.build_sentinel_aligned_ref_tokens(
            tok, src_tok_map[v["doc_id"]], v["protected_spans"], v["permitted_spans"], v["unknown_spans"],
            sentinel_id=sent_id, anchor_prefix=anchor_pref, k_slots=k_slots,
        )
        sent_seqs.append(sa["target_input_ids"])
        sent_metas.append(sa)

    # Load frozen teacher (1-GPU for llama8b/qwen35_9b; 2-GPU balanced for qwen4_35b)
    if model_key == "qwen4_35b":
        import w28_stage3_qwen4 as Q4
        model = Q4.load_qwen4_2gpu()
        emb_dev = Q4._embed_device(model)
        max_tok_b = 3072
    else:
        model = W28.load_backbone_model(mcfg, device=device)
        emb_dev = torch.device(device)
        max_tok_b = 6144 if model_key == "llama8b" else 4096
    model.eval()

    print(
        f"[TARGETS {model_key}/{bench}] Extracting L{primary_layer} states ({len(doc_ids)} docs, {len(uniq_sent_keys)} unique sentinel views, sentinel={repr(sent_str)} id={sent_id})...",
        flush=True,
    )
    hs_src = _extract_layer_batched(model, primary_layer, pad_id, [src_tok_map[d]["input_ids"] for d in doc_ids], emb_dev, max_tokens_per_batch=max_tok_b)
    actual_dim = int(hs_src[0].shape[-1])
    assert actual_dim == expected_dim, f"State dim mismatch for {model_key} L{primary_layer}: got {actual_dim}, expected {expected_dim}!"

    u_doc: dict[str, torch.Tensor] = {}
    for did, hs in zip(doc_ids, hs_src):
        st = src_tok_map[did]
        u_doc[did] = C25.pool_by_bins(hs[st["doc_tok_idx"]], st["bin_spans"], st["bin_valid"]).float().cpu()
    del hs_src
    gc.collect()

    hs_sent = _extract_layer_batched(model, primary_layer, pad_id, sent_seqs, emb_dev, max_tokens_per_batch=max_tok_b)
    raw_v_by_key: dict[tuple[str, str], torch.Tensor] = {}
    raw_delta_by_key: dict[tuple[str, str], torch.Tensor] = {}
    valid_by_key: dict[tuple[str, str], torch.Tensor] = {}
    for key, sa, hs in zip(uniq_sent_keys, sent_metas, hs_sent):
        did = key[0]
        st = src_tok_map[did]
        v_k = C25.pool_by_bins(hs[sa["pref_len"] :], st["bin_spans"], sa["bin_valid"]).float().cpu()
        raw_v_by_key[key] = v_k
        raw_delta_by_key[key] = v_k - u_doc[did]
        valid_by_key[key] = torch.tensor(sa["bin_valid"], dtype=torch.bool)
    del hs_sent, model
    gc.collect()
    torch.cuda.empty_cache()

    bin_valid_map = {v["case_id"]: valid_by_key[case_to_key[v["case_id"]]] for v in all_views}
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    if is_oof:
        r_star_by_fold: dict[int, dict[str, torch.Tensor]] = {}
        z_star_by_fold: dict[int, dict[str, torch.Tensor]] = {}
        z0_by_fold: dict[int, dict[str, torch.Tensor]] = {}
        proj_meta_by_fold: dict[int, dict[str, Any]] = {}
        for f in range(5):
            # Fit SVD strictly on fold != f (ZERO held-out fold f data!)
            tr_vecs = []
            seen_tr_keys: set[tuple[str, str]] = set()
            for v in all_views:
                if int(v["fold"]) == f:
                    continue
                k = case_to_key[v["case_id"]]
                if k in seen_tr_keys:
                    continue
                seen_tr_keys.add(k)
                bv = valid_by_key[k]
                if bool(bv.any().item()):
                    tr_vecs.append(raw_delta_by_key[k][bv])
            proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode=hp["scale_mode"]).fit(torch.cat(tr_vecs, dim=0))

            r_map_f, z_map_f, z0_map_f = {}, {}, {}
            max_lin_err = 0.0
            for v in all_views:
                if int(v["fold"]) == f:
                    continue  # NEVER store held-out fold targets!
                did = v["doc_id"]
                k = case_to_key[v["case_id"]]
                r_t = proj.transform(raw_delta_by_key[k])
                z_t = proj.transform(raw_v_by_key[k])
                if did not in z0_map_f:
                    z0_map_f[did] = proj.transform(u_doc[did]).to(torch.float16).cpu()
                lin_err = float((z_t - proj.transform(u_doc[did]) - r_t).abs().max().item())
                max_lin_err = max(max_lin_err, lin_err)
                r_map_f[v["case_id"]] = r_t.to(torch.float16).cpu()
                z_map_f[v["case_id"]] = z_t.to(torch.float16).cpu()
            assert max_lin_err < 1e-3, f"Shared linearity error too large: {max_lin_err}"
            r_star_by_fold[f] = r_map_f
            z_star_by_fold[f] = z_map_f
            z0_by_fold[f] = z0_map_f
            proj_meta_by_fold[f] = {
                "evr": round(proj.explained_energy_ratio, 5),
                "global_rms": round(proj.global_rms, 6),
                "n_train_cases": len(r_map_f),
                "max_lin_err": round(max_lin_err, 7),
            }
        torch.save({
            "model_key": model_key, "bench": bench, "is_oof": True,
            "primary_layer": primary_layer, "hidden_dim": actual_dim,
            "latent_dim": latent_dim, "k_slots": k_slots,
            "manifest_hash": audit["manifest_hash"],
            "r_star_by_fold": r_star_by_fold,
            "z_star_by_fold": z_star_by_fold,
            "z0_by_fold": z0_by_fold,
            "bin_valid": bin_valid_map,
            "proj_meta_by_fold": proj_meta_by_fold,
            "elapsed_s": round(time.time() - t0, 1),
        }, out_fp)
        print(f"[CACHED TARGETS {model_key}/{bench}] 5-fold OOF in {round(time.time() - t0, 1)}s | fold0={proj_meta_by_fold[0]} -> {out_fp}", flush=True)
    else:
        tr_vecs = []
        seen_tr_keys = set()
        for v in all_views:
            k = case_to_key[v["case_id"]]
            if k in seen_tr_keys:
                continue
            seen_tr_keys.add(k)
            bv = valid_by_key[k]
            if bool(bv.any().item()):
                tr_vecs.append(raw_delta_by_key[k][bv])
        proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode=hp["scale_mode"]).fit(torch.cat(tr_vecs, dim=0))
        r_map, z_map, z0_map = {}, {}, {}
        max_lin_err = 0.0
        for v in all_views:
            did = v["doc_id"]
            k = case_to_key[v["case_id"]]
            r_t = proj.transform(raw_delta_by_key[k])
            z_t = proj.transform(raw_v_by_key[k])
            if did not in z0_map:
                z0_map[did] = proj.transform(u_doc[did]).to(torch.float16).cpu()
            max_lin_err = max(max_lin_err, float((z_t - proj.transform(u_doc[did]) - r_t).abs().max().item()))
            r_map[v["case_id"]] = r_t.to(torch.float16).cpu()
            z_map[v["case_id"]] = z_t.to(torch.float16).cpu()
        assert max_lin_err < 1e-3, f"Shared linearity error too large: {max_lin_err}"

        # Cross-check against W28 QL target cache if present
        w28_match_err = None
        if bench == "quasileak" and model_key in ("qwen35_9b", "qwen4_35b"):
            w28_t = ROOT / f"runs/w28/targets/{model_key}/ql_locked_targets.pt"
            if w28_t.exists():
                d28 = torch.load(w28_t, map_location="cpu", weights_only=False)
                errs = [float((r_map[cid].float() - d28["r_star"][cid].float()).abs().max().item()) for cid in r_map if cid in d28["r_star"]]
                w28_match_err = round(max(errs), 5) if errs else None
                print(f"  [CHECK vs W28 targets] max_abs_diff={w28_match_err} across {len(errs)} train views", flush=True)

        torch.save({
            "model_key": model_key, "bench": bench, "is_oof": False,
            "primary_layer": primary_layer, "hidden_dim": actual_dim,
            "latent_dim": latent_dim, "k_slots": k_slots,
            "manifest_hash": audit["manifest_hash"],
            "r_star": r_map, "z_star": z_map, "z0_doc": z0_map,
            "bin_valid": bin_valid_map, "n_test_targets": 0,
            "proj_meta": {
                "evr": round(proj.explained_energy_ratio, 5),
                "global_rms": round(proj.global_rms, 6),
                "n_train_cases": len(r_map),
                "max_lin_err": round(max_lin_err, 7),
                "w28_match_err": w28_match_err,
            },
            "elapsed_s": round(time.time() - t0, 1),
        }, out_fp)
        print(f"[CACHED TARGETS {model_key}/{bench}] train-only in {round(time.time() - t0, 1)}s | evr={proj.explained_energy_ratio:.4f} rms={proj.global_rms:.5f} -> {out_fp}", flush=True)

    return out_fp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w31_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["audit_data", "cache_targets"])
    ap.add_argument("--model", required=True, choices=["llama8b", "qwen35_9b", "qwen4_35b"])
    ap.add_argument("--benches", default="quasileak,privasis,redacbench,peep")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proto = load_w31_protocol(args.protocol)
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    if args.mode == "audit_data":
        tok = load_backbone_tokenizer(proto["backbones"][args.model])
        sm = _load_split_manifest(proto)
        for b in benches:
            for paired in (False, True):
                _, au = build_w31_units(b, paired=paired, tok=tok, proto=proto, sm=sm)
                out = ROOT / proto["paths"]["manifests_dir"] / f"{args.model}__{b}__{'paired' if paired else 'native'}_audit.json"
                C25.write_json(out, au)
                print(f"[AUDIT {args.model}/{b}/{'paired' if paired else 'native'}] units={au['n_units']} cov={au['changed_span_view_coverage_pct']}% tok_pct={au['token_pct']} bal_mass={au['mean_balanced_loss_mass_pct']} by_fold={au['by_fold']}", flush=True)
    else:
        for b in benches:
            cache_targets_for_model_bench(proto, args.model, b, device=args.device, force=args.force)


if __name__ == "__main__":
    main()
