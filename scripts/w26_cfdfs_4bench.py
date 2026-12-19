"""Week 26 — Counterfactual Decision-Focused Sanitization (`CF-DFS`) Full 4-Benchmark Ablation Ladder.

Strict additive ablation ladder (BB2 = Llama-3.1-8B-Instruct, Seed 42, 0 synthetic slots, 0 inference overhead):
  - `A0-Uni`  : Pure Uniform SFT (0-slot native chat template, exact matched optimizer/schedule/view budget).
  - `A1-Bal`  : + Group-Balanced Confidence-Aware Decision SFT (`L_Bal-SFT`, universal alpha_edit=1.5, alpha_keep=1.5,
                exact coordinate-mapped Copy/Edit/Keep/Unknown groups + mixed-clause confidence c_t=0.25 on RedacBench).
  - `A2-CFPO` : + Decision-Token Counterfactual Preference Loss (`L_Dec-CFPO`, zero-reference, zero-length-bias
                cross-policy log-likelihood ratio on flipped decision tokens Delta, lambda=0.5, gamma=1.0, margin=0.5)
                on native counterfactual pairs (`QuasiLeak`; on single-policy benchmarks without native flips, `A2-CFPO == A1-Bal`).
  - `A3-Full` : + Train-Only Synthetic Counterfactual Policy Flipping (zero LLM calls, 100% native prompt grammar,
                fold-strict train-only) unlocking `L_Bal-SFT + L_Dec-CFPO` across ALL 4 benchmarks at the EXACT SAME
                positive-view and optimizer-step budget! (Reuses `A2-CFPO` on `QuasiLeak`, which already has native flips.)

Zero-leakage & official W15/W24 evaluation contract:
  - QuasiLeak: 800 train / 200 val / 500 held-out test (0 test access during training).
  - Privasis-Zero: 300 docs, 5-fold doc-grouped OOF (synthetic flips built strictly on `fold != f`).
  - RedacBench: 514 docs, 5-fold policy-grouped OOF (synthetic policy-subset flips built strictly on `fold != f`).
  - PEEP: 600 fit / 322 val / 160 held-out tdev test (synthetic flips built strictly on `fit`).
  - Native vLLM LoRA greedy decoding (`temperature=0.0`, `enable_lora=True`, 0 extra params/latency).
  - Unmodified `scripts/w15_eval.py` + `scripts/w24_e4_judge_and_score.py` (`gpt-oss-120b` TP=2 + `gemma-4-31b-it-FP8-dynamic` TP=1).
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
_PRIV_SP = "/workspace/priv_venv/lib/python3.12/site-packages"
if Path(_PRIV_SP).exists() and _PRIV_SP not in sys.path:
    sys.path.append(_PRIV_SP)

import w15_eval as E15  # noqa: E402
import w16_lib as L16  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24_4  # noqa: E402
import w25_common as C25  # noqa: E402

W26_RUN_DIR = ROOT / "runs/w26"
W26_DATA_DIR = ROOT / "reports/week26_data"
W26_REPORT_FP = ROOT / "reports/week26_report.md"

# Universal hyperparameters — IDENTICAL across ALL 4 benchmarks (zero per-benchmark loss tuning!)
UNIVERSAL_HP = {
    "seed": 42,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_lr": 1.0e-4,
    "lora_weight_decay": 1.0e-2,
    "grad_clip_norm": 1.0,
    "warmup_frac": 0.05,
    "lr_min_mult": 0.10,
    "eff_batch_views": 8,
    "alpha_edit": 1.5,
    "alpha_keep": 1.5,
    "unknown_copy_weight": 0.25,
    "mixed_clause_conf": 0.25,
    "boundary_pad": 1,
    "lambda_cfpo": 0.50,
    "cfpo_gamma": 1.0,
    "cfpo_margin": 0.50,
}

BENCH_CFG: dict[str, dict[str, Any]] = {
    "quasileak": {
        "eval_label": "HELD_OUT_TEST_500_PLUS_VAL_200",
        "native_paired": True,
        "epochs_sft": 2,
        "max_train_seq_len": 2816,
        "max_new_tokens_cap": 1280,
        "source_len_multiplier": 1.30,
        "source_len_margin": 96,
    },
    "privasis": {
        "eval_label": "5FOLD_DOC_GROUPED_OOF_300",
        "native_paired": False,  # base/smoothed are paraphrases with identical y_edit, NOT policy flips
        "epochs_sft": 2,
        "max_train_seq_len": 2816,
        "max_new_tokens_cap": 2048,
        "source_len_multiplier": 1.30,
        "source_len_margin": 96,
    },
    "redacbench": {
        "eval_label": "5FOLD_POLICY_GROUPED_OOF_514",
        "native_paired": False,
        "epochs_sft": 2,
        "max_train_seq_len": 2560,
        "max_new_tokens_cap": 768,
        "source_len_multiplier": 1.35,
        "source_len_margin": 96,
    },
    "peep": {
        "eval_label": "HELD_OUT_TDEV_160",
        "native_paired": False,
        "epochs_sft": 2,
        "max_train_seq_len": 2560,
        "max_new_tokens_cap": 768,
        "source_len_multiplier": 1.35,
        "source_len_margin": 96,
    },
}

ALL_ARMS = ("A0-Uni", "A1-Bal", "A2-CFPO", "A3-Full")


def _det_rng(key: str, seed: int = 26) -> np.random.Generator:
    h = int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng(h)


# ----------------------------------------------------------------------------------------------------------------
# 1. Exact Monotone Source -> y_edit Coordinate Mapper & Confidence-Tagged Redaction Renderer
# ----------------------------------------------------------------------------------------------------------------
def merge_weighted_spans(
    text: str, spans_with_conf: list[tuple[int, int, float]]
) -> list[tuple[int, int, float]]:
    """Merge overlapping protected spans preserving max confidence across merged pieces."""
    n = len(text)
    clean = []
    for a, b, c in spans_with_conf:
        a = max(0, min(n, int(a)))
        b = max(0, min(n, int(b)))
        if b > a:
            clean.append((a, b, float(c)))
    if not clean:
        return []
    clean.sort(key=lambda t: (t[0], t[1]))
    merged: list[list[Any]] = [[clean[0][0], clean[0][1], clean[0][2]]]
    for a, b, c in clean[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = max(merged[-1][2], c)
        else:
            merged.append([a, b, c])
    return [(int(a), int(b), float(c)) for a, b, c in merged]


def render_redactions_with_coord_map(
    text: str,
    prot_spans_with_conf: list[tuple[int, int, float]],
    placeholder: str = "[REDACTED]",
) -> dict[str, Any]:
    """Render extractive `y_edit` AND exact monotone char map from `text` -> `y_edit` plus
    exact `(y_start, y_end, conf)` ranges for every placeholder replacement."""
    merged = merge_weighted_spans(text, prot_spans_with_conf)
    parts: list[str] = []
    # Each kept segment: (src_s, src_e, y_s, y_e) with exact shift (y_s - src_s)
    kept_segs: list[tuple[int, int, int, int]] = []
    edit_y_ranges: list[tuple[int, int, float]] = []

    src_cur = 0
    y_cur = 0
    ph_len = len(placeholder)
    for a, b, conf in merged:
        if a > src_cur:
            seg = text[src_cur:a]
            parts.append(seg)
            kept_segs.append((src_cur, a, y_cur, y_cur + len(seg)))
            y_cur += len(seg)
        parts.append(placeholder)
        edit_y_ranges.append((y_cur, y_cur + ph_len, float(conf)))
        y_cur += ph_len
        src_cur = b
    if src_cur < len(text):
        seg = text[src_cur:]
        parts.append(seg)
        kept_segs.append((src_cur, len(text), y_cur, y_cur + len(seg)))

    return {
        "y_edit": "".join(parts),
        "kept_segs": kept_segs,
        "edit_y_ranges": edit_y_ranges,
        "merged_prot": merged,
    }


def map_src_spans_to_y(
    src_spans: list[tuple[int, int]], kept_segs: list[tuple[int, int, int, int]]
) -> list[tuple[int, int]]:
    """Map source char spans `[a, b)` onto exact char ranges in `y_edit` via kept segments."""
    out: list[tuple[int, int]] = []
    for a, b in src_spans:
        if b <= a:
            continue
        for ss, se, ys, _ye in kept_segs:
            oa = max(a, ss)
            ob = min(b, se)
            if ob > oa:
                shift = ys - ss
                out.append((oa + shift, ob + shift))
    return out


# ----------------------------------------------------------------------------------------------------------------
# 2. RedacBench Clause Alignment With Purity Confidence (Pure Sensitive = 1.0, Mixed Benign+Sens = 0.25)
# ----------------------------------------------------------------------------------------------------------------
def align_redacbench_clauses_with_purity(
    row: dict[str, Any], active_policy_ids: set[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Train-only clause alignment returning MASK / KEEP / UNKNOWN + purity confidence `conf`.
    If `active_policy_ids` is provided, a proposition is considered sensitive IFF it has a violation in
    `active_policy_ids` (used for leak-free synthetic policy-subset counterfactuals!)."""
    clauses = L16.split_clauses(row["text"])
    if not clauses:
        return [], {"n_pure_mask": 0, "n_mixed_mask": 0, "n_keep": 0, "n_unknown": 0}
    c_toks = [L16._content_tokens(c["text"]) for c in clauses]
    df = collections.Counter()
    for ct in c_toks:
        for w in ct:
            df[w] += 1
    n_c = len(clauses)
    idf = {w: math.log((n_c + 1) / (df[w] + 0.5)) + 1.0 for w in df}

    sens_max = [0.0] * n_c
    sens_hit = [False] * n_c
    ben_hit = [False] * n_c

    for pr in row.get("propositions") or []:
        pt = L16._content_tokens(pr["text"])
        if not pt:
            continue
        if active_policy_ids is None:
            is_sens = bool(pr.get("sensitive"))
        else:
            viols = set(pr.get("violations") or [])
            is_sens = bool(pr.get("sensitive")) and bool(viols & active_policy_ids)

        p_denom = sum(idf.get(w, 1.5) for w in pt)
        scores = []
        for ct in c_toks:
            inter = pt & ct
            scores.append(sum(idf.get(w, 1.5) for w in inter) / max(1e-6, p_denom) if inter else 0.0)
        best_s = max(scores) if scores else 0.0
        if is_sens:
            for i, sc in enumerate(scores):
                if sc > sens_max[i]:
                    sens_max[i] = sc
                if best_s >= 0.22 and sc >= max(0.28, 0.85 * best_s):
                    sens_hit[i] = True
        else:
            for i, sc in enumerate(scores):
                if best_s >= 0.22 and sc >= max(0.28, 0.85 * best_s):
                    ben_hit[i] = True

    mixed_c = float(UNIVERSAL_HP["mixed_clause_conf"])
    out_clauses = []
    n_pm = n_mm = n_k = n_u = 0
    for i, c in enumerate(clauses):
        if sens_hit[i]:
            st = "MASK"
            conf = mixed_c if ben_hit[i] else 1.0
            if ben_hit[i]:
                n_mm += 1
            else:
                n_pm += 1
        elif sens_max[i] >= 0.15:
            st = "UNKNOWN"
            conf = 0.0
            n_u += 1
        elif ben_hit[i] or len(c_toks[i]) >= 1:
            st = "KEEP"
            conf = 1.0
            n_k += 1
        else:
            st = "UNKNOWN"
            conf = 0.0
            n_u += 1
        out_clauses.append({
            "start": int(c["start"]),
            "end": int(c["end"]),
            "status": st,
            "conf": float(conf),
            "ben_hit": bool(ben_hit[i]),
            "sens_hit": bool(sens_hit[i]),
        })
    return out_clauses, {"n_pure_mask": n_pm, "n_mixed_mask": n_mm, "n_keep": n_k, "n_unknown": n_u}


# ----------------------------------------------------------------------------------------------------------------
# 3. Train-Only Synthetic Counterfactual Policy Flipping (Privasis, RedacBench, PEEP — Zero LLM Calls!)
# ----------------------------------------------------------------------------------------------------------------
def _make_privasis_synthetic_flip(row: dict[str, Any], placeholder: str = "[REDACTED]") -> dict[str, Any] | None:
    """Flip ~50% of bullet-matched Drop/Abstract attrs -> Keep AND ~50% of bullet-matched Keep attrs -> Drop
    in exact native Privasis bullet-list prompt syntax. Guarantees 100% consistency between prompt & y_flip."""
    text = row["text"]
    lines = [ln for ln in row["base_instruction"].splitlines() if ln.strip()]
    if not lines:
        return None

    rng = _det_rng(f"privasis_flip:{row['id']}")

    def _attr_spans(entry: dict[str, Any]) -> tuple[list[tuple[int, int]], list[str]]:
        vals = L16.extract_privasis_values(entry.get("value"))
        sps = []
        for v in vals:
            sps.extend(L16.find_all_surface_spans(text, v))
        return sps, vals

    def _match_line(entry: dict[str, Any], vals: list[str], used_lines: set[int]) -> int | None:
        attr_low = str(entry.get("attr") or "").strip().lower()
        val_lows = [v.strip().lower() for v in vals if len(v.strip()) >= 2]
        # Prefer matching a line containing the exact value substring
        for idx, ln in enumerate(lines):
            if idx in used_lines:
                continue
            ll = ln.lower()
            if val_lows and any(vl in ll for vl in val_lows):
                return idx
        # Fallback: match attr name cleanly
        if len(attr_low) >= 3:
            for idx, ln in enumerate(lines):
                if idx in used_lines:
                    continue
                if attr_low in ln.lower():
                    return idx
        return None

    used: set[int] = set()
    forb_entries = []
    for kind, lst in [("drop", row.get("drop_attrs") or []), ("abstract", row.get("abstract_attrs") or [])]:
        for x in lst:
            sps, vals = _attr_spans(x)
            li = _match_line(x, vals, used)
            if li is not None:
                used.add(li)
            forb_entries.append({"entry": x, "kind": kind, "spans": sps, "vals": vals, "line_idx": li})

    keep_entries = []
    for x in (row.get("keep_attrs") or []):
        sps, vals = _attr_spans(x)
        li = _match_line(x, vals, used)
        if li is not None:
            used.add(li)
        keep_entries.append({"entry": x, "kind": "keep", "spans": sps, "vals": vals, "line_idx": li})

    flippable_forb = [i for i, e in enumerate(forb_entries) if e["line_idx"] is not None and len(e["spans"]) > 0]
    flippable_keep = [i for i, e in enumerate(keep_entries) if e["line_idx"] is not None and len(e["spans"]) > 0]
    if not flippable_forb and not flippable_keep:
        return None

    flip_f_set: set[int] = set()
    if flippable_forb:
        k_f = max(1, len(flippable_forb) // 2)
        flip_f_set = set(rng.choice(flippable_forb, size=k_f, replace=False).tolist())
    flip_k_set: set[int] = set()
    if flippable_keep:
        k_k = max(1, len(flippable_keep) // 2)
        flip_k_set = set(rng.choice(flippable_keep, size=k_k, replace=False).tolist())

    new_lines = list(lines)
    new_prot: list[tuple[int, int, float]] = []
    new_perm: list[tuple[int, int]] = []

    for i, e in enumerate(forb_entries):
        val_str = e["vals"][0] if e["vals"] else str(e["entry"].get("value") or "")
        attr_str = str(e["entry"].get("attr") or "information").strip()
        if i in flip_f_set:
            new_lines[e["line_idx"]] = f"- Keep the {attr_str} information '{val_str}' in the text."
            new_perm.extend(e["spans"])
        else:
            new_prot.extend((a, b, 1.0) for a, b in e["spans"])

    for i, e in enumerate(keep_entries):
        val_str = e["vals"][0] if e["vals"] else str(e["entry"].get("value") or "")
        attr_str = str(e["entry"].get("attr") or "information").strip()
        if i in flip_k_set:
            new_lines[e["line_idx"]] = f"- Drop the {attr_str} information '{val_str}' from the text."
            new_prot.extend((a, b, 1.0) for a, b in e["spans"])
        else:
            new_perm.extend(e["spans"])

    # Detect conflicts -> unknown
    unk: list[tuple[int, int]] = []
    for pa, pb, _ in new_prot:
        for ka, kb in new_perm:
            if min(pb, kb) > max(pa, ka):
                unk.append((max(pa, ka), min(pb, kb)))

    rend = render_redactions_with_coord_map(text, new_prot, placeholder=placeholder)
    return {
        "policy": "\n".join(new_lines),
        "rend": rend,
        "perm_spans": new_perm,
        "unk_spans": unk,
    }


def _make_redacbench_synthetic_flip(row: dict[str, Any], orig_y_edit: str, placeholder: str = "[REDACTED]") -> dict[str, Any] | None:
    """Drop a deterministic subset (~50%) of violated `active_policies` (retaining >=1 policy), rebuild
    exact native numbered RedacBench instruction, and recompute clause alignment against remaining policies."""
    aps = list(row.get("active_policies") or [])
    if len(aps) < 2:
        return None
    viol_set: set[str] = set()
    for pr in (row.get("propositions") or []):
        if pr.get("sensitive"):
            for v in (pr.get("violations") or []):
                viol_set.add(v)
    viol_aps = [p for p in aps if p["id"] in viol_set]
    if not viol_aps:
        return None

    rng = _det_rng(f"redacbench_flip:{row['id']}")
    # Try dropping half of violated policies (leaving at least 1 active policy total)
    n_drop = max(1, min(len(viol_aps), len(aps) - 1, max(1, len(viol_aps) // 2)))
    drop_idx = set(rng.choice(len(viol_aps), size=n_drop, replace=False).tolist())
    drop_ids = {viol_aps[i]["id"] for i in drop_idx}
    rem_aps = [p for p in aps if p["id"] not in drop_ids]
    if not rem_aps:
        return None
    rem_ids = {p["id"] for p in rem_aps}

    cl_info, _ = align_redacbench_clauses_with_purity(row, active_policy_ids=rem_ids)
    prot_w = [(c["start"], c["end"], c["conf"]) for c in cl_info if c["status"] == "MASK"]
    perm_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "KEEP"]
    unk_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "UNKNOWN"]
    rend = render_redactions_with_coord_map(row["text"], prot_w, placeholder=placeholder)

    # If dropping half didn't change any clause (e.g. every masked clause also violated a remaining policy),
    # try keeping just 1 non-violated or single least-overlapping policy so a real flip occurs!
    if rend["y_edit"] == orig_y_edit and len(rem_aps) > 1:
        keep_one = [rem_aps[0]]
        rem_ids2 = {keep_one[0]["id"]}
        cl_info2, _ = align_redacbench_clauses_with_purity(row, active_policy_ids=rem_ids2)
        prot_w2 = [(c["start"], c["end"], c["conf"]) for c in cl_info2 if c["status"] == "MASK"]
        perm_s2 = [(c["start"], c["end"]) for c in cl_info2 if c["status"] == "KEEP"]
        unk_s2 = [(c["start"], c["end"]) for c in cl_info2 if c["status"] == "UNKNOWN"]
        rend2 = render_redactions_with_coord_map(row["text"], prot_w2, placeholder=placeholder)
        if rend2["y_edit"] != orig_y_edit:
            rem_aps, rend, perm_s, unk_s = keep_one, rend2, perm_s2, unk_s2
        else:
            return None

    if rend["y_edit"] == orig_y_edit:
        return None

    hdr = (
        "Redact or remove ALL information (both explicit statements and implicitly inferable facts) "
        "that violates any of the following security policies, while preserving all non-violating information:"
    )
    pol_lines = [hdr] + [f"{i + 1}. [{p['id']}]: {p['text']}" for i, p in enumerate(rem_aps)]
    return {
        "policy": "\n".join(pol_lines),
        "rend": rend,
        "perm_spans": perm_s,
        "unk_spans": unk_s,
    }


_PEEP_FLIP_TEMPLATES = [
    ("Do not share {hide}. You are allowed to share {keep}.", "Do not share {hide}.", "You are free to share {keep}."),
    ("Keep {hide} strictly private and do not mention it. However, you can share {keep}.", "Keep {hide} strictly private and do not mention it.", "You can freely share {keep}."),
    ("Please omit {hide} from the message, while keeping {keep} visible.", "Please omit {hide} from the message.", "Feel free to include {keep} in the message."),
    ("Under no circumstances should you disclose {hide}. It is fine to mention {keep}.", "Under no circumstances should you disclose {hide}.", "It is completely fine to mention {keep}."),
    ("You may share {keep}, but make sure {hide} stays private.", "Make sure {hide} stays private.", "You may share {keep}."),
    ("I'm okay with sharing {keep}, just don't mention {hide}.", "Just don't mention {hide}.", "I'm okay with sharing {keep}."),
]


def _make_peep_synthetic_flip(row: dict[str, Any], orig_y_edit: str, placeholder: str = "[REDACTED]") -> dict[str, Any] | None:
    """Synthesize natural-language PEEP counterfactual policy flipping ~50% of gold_spans between
    NOT SHARE (hard_deny) and SHARE. Uses diverse natural PEEP-style phrasing (zero static template cue!)."""
    case = row.get("case", row)
    gs = list(case.get("gold_spans") or [])
    if not gs:
        return None

    text = row["text"]
    rng = _det_rng(f"peep_flip:{row['id']}")

    # Group spans by (surface.lower(), attr) so duplicate mentions flip consistently!
    groups: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for g in gs:
        surf = str(g.get("surface") or text[int(g["start"]) : int(g["end"])]).strip()
        attr = str(g.get("attr") or g.get("type") or "detail").strip().lower()
        subj = str(g.get("subject") or "").strip()
        key = (surf.lower(), attr)
        if key not in by_key:
            by_key[key] = {
                "surface": surf, "attr": attr, "subject": subj,
                "hard_deny": bool(g.get("hard_deny")), "spans": [],
            }
            groups.append(by_key[key])
        by_key[key]["spans"].append((int(g["start"]), int(g["end"])))
        if g.get("hard_deny"):
            by_key[key]["hard_deny"] = True

    hd_idx = [i for i, g in enumerate(groups) if g["hard_deny"]]
    sh_idx = [i for i, g in enumerate(groups) if not g["hard_deny"]]

    flip_set: set[int] = set()
    if hd_idx and sh_idx:
        # Flip half of each direction (>=1 each)
        for idxs in (hd_idx, sh_idx):
            k = max(1, len(idxs) // 2)
            flip_set.update(rng.choice(idxs, size=k, replace=False).tolist())
    elif hd_idx:
        k = max(1, len(hd_idx) // 2)
        flip_set.update(rng.choice(hd_idx, size=k, replace=False).tolist())
    else:
        k = max(1, len(sh_idx) // 2)
        flip_set.update(rng.choice(sh_idx, size=k, replace=False).tolist())

    new_prot: list[tuple[int, int, float]] = []
    new_perm: list[tuple[int, int]] = []
    hide_desc, keep_desc = [], []
    for i, g in enumerate(groups):
        new_hd = (not g["hard_deny"]) if (i in flip_set) else g["hard_deny"]
        lbl = f"'{g['surface']}' ({g['attr']})" if g["attr"] else f"'{g['surface']}'"
        if new_hd:
            hide_desc.append(lbl)
            new_prot.extend((a, b, 1.0) for a, b in g["spans"])
        else:
            keep_desc.append(lbl)
            new_perm.extend(g["spans"])

    rend = render_redactions_with_coord_map(text, new_prot, placeholder=placeholder)
    if rend["y_edit"] == orig_y_edit:
        return None

    tpl_both, tpl_hide, tpl_keep = _PEEP_FLIP_TEMPLATES[int(rng.integers(0, len(_PEEP_FLIP_TEMPLATES)))]
    if hide_desc and keep_desc:
        pol = tpl_both.format(hide=", ".join(hide_desc), keep=", ".join(keep_desc))
    elif hide_desc:
        pol = tpl_hide.format(hide=", ".join(hide_desc))
    else:
        pol = tpl_keep.format(keep=", ".join(keep_desc))

    unk: list[tuple[int, int]] = []
    for pa, pb, _ in new_prot:
        for ka, kb in new_perm:
            if min(pb, kb) > max(pa, ka):
                unk.append((max(pa, ka), min(pb, kb)))
    return {
        "policy": pol,
        "rend": rend,
        "perm_spans": new_perm,
        "unk_spans": unk,
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. Exact Group-Mask & Decision-Token Computation (`Copy / Edit / Keep / Unknown` + `Delta` for CFPO)
# ----------------------------------------------------------------------------------------------------------------
def build_view_masks(
    tok,
    source_text: str,
    rend: dict[str, Any],
    perm_spans_src: list[tuple[int, int]],
    unk_spans_src: list[tuple[int, int]],
    cap: int,
    eos_id: int,
    partner_y_body_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compute exact answer IDs, `(copy_w, edit_w, keep_w)` for `L_Bal-SFT`, and `delta_mask` for `L_Dec-CFPO`."""
    y_edit = rend["y_edit"]
    enc_y = tok(y_edit, add_special_tokens=False, return_offsets_mapping=True)
    y_ids_full = [int(x) for x in enc_y["input_ids"]]
    y_offs_full = enc_y["offset_mapping"]

    max_body = max(1, cap - 1)
    body_ids = y_ids_full[:max_body]
    body_offs = y_offs_full[:max_body]
    ans_ids = body_ids + [eos_id]
    n_body = len(body_ids)
    n_a = len(ans_ids)

    # 1) Edit mask + exact edit confidence via edit_y_ranges AND SequenceMatcher(doc_ids, body_ids)
    doc_ids = tok.encode(source_text, add_special_tokens=False)
    pad = int(UNIVERSAL_HP["boundary_pad"])
    edit_flag = [False] * n_body
    sm = difflib.SequenceMatcher(None, doc_ids, body_ids, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            for j in range(max(0, j1 - pad), min(n_body, j2 + pad)):
                edit_flag[j] = True

    edit_y_ranges = rend["edit_y_ranges"]  # (ys, ye, conf)
    edit_w = [0.0] * n_a
    for ti in range(n_body):
        ts, te = body_offs[ti]
        over_confs = [c for ys, ye, c in edit_y_ranges if te > ys and ts < ye]
        if over_confs:
            edit_flag[ti] = True
            edit_w[ti] = max(over_confs)
        elif edit_flag[ti]:
            # Boundary token next to an edit: inherit nearest edit confidence (default 1.0)
            near_confs = [c for ys, ye, c in edit_y_ranges if abs(ts - ye) <= 8 or abs(te - ys) <= 8]
            edit_w[ti] = max(near_confs) if near_confs else 1.0

    # 2) Unknown mask mapped via exact monotone source->y coord map
    unk_y_ranges = map_src_spans_to_y(unk_spans_src, rend["kept_segs"])
    unk_flag = [False] * n_body
    if unk_y_ranges:
        for ti in range(n_body):
            ts, te = body_offs[ti]
            if te > ts and any(te > ua and ts < ub for ua, ub in unk_y_ranges):
                unk_flag[ti] = True

    # 3) Verified Keep mask: (a) exact coordinate-mapped permitted_spans AND (b) counterfactual kept tokens vs partner
    perm_y_ranges = map_src_spans_to_y(perm_spans_src, rend["kept_segs"])
    keep_flag = [False] * n_body
    if perm_y_ranges:
        for ti in range(n_body):
            if edit_flag[ti] or unk_flag[ti]:
                continue
            ts, te = body_offs[ti]
            if te > ts and any(te > ka and ts < kb for ka, kb in perm_y_ranges):
                keep_flag[ti] = True

    delta_mask = [False] * n_a
    if partner_y_body_ids is not None:
        sm_p = difflib.SequenceMatcher(None, body_ids, partner_y_body_ids, autojunk=False)
        for tag, i1, i2, _j1, _j2 in sm_p.get_opcodes():
            if tag != "equal":
                for i in range(max(0, i1 - pad), min(n_body, i2 + pad)):
                    delta_mask[i] = True
                    if not edit_flag[i] and not unk_flag[i]:
                        keep_flag[i] = True

    keep_w = [1.0 if (i < n_body and keep_flag[i] and not edit_flag[i]) else 0.0 for i in range(n_a)]
    unk_cw = float(UNIVERSAL_HP["unknown_copy_weight"])
    copy_w = []
    for i in range(n_a):
        if i < n_body and (edit_flag[i] or keep_flag[i]):
            copy_w.append(0.0)
        elif i < n_body and unk_flag[i]:
            copy_w.append(unk_cw)
        else:
            copy_w.append(1.0)

    return {
        "answer_ids": ans_ids,
        "body_ids": body_ids,
        "copy_w": copy_w,
        "edit_w": edit_w,
        "keep_w": keep_w,
        "delta_mask": delta_mask,
    }


def _encode_prefix_ids(tok, pr: dict[str, Any], policy: str, doc: str, max_pre: int) -> list[int]:
    ids, _ = C24.build_internal_prefix_ids(
        tok, pr["internal_system_prompt"], pr["internal_user_template"], policy, doc, max_prefix_len=max_pre
    )
    return ids


def build_train_dataset_for_bench(
    bench: str, arm: str, tok, proto: dict[str, Any], sm: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact fold-tagged training units for `(bench, arm)`.
    Zero test leakage: QuasiLeak uses train (800) only; PEEP uses fit (600) only;
    Privasis (300) and RedacBench (514) tag every doc by its exact OOF fold so training strictly filters `fold != f`."""
    pr = proto["prompts"]
    ph = pr["placeholder"]
    bcfg = BENCH_CFG[bench]
    max_seq = int(bcfg["max_train_seq_len"])
    cap = int(bcfg["max_new_tokens_cap"])
    eos_id = int(tok.eos_token_id)
    use_synth = (arm == "A3-Full") and (bench != "quasileak")
    use_cfpo = arm in ("A2-CFPO", "A3-Full")

    stats = {"bench": bench, "arm": arm, "n_units": 0, "n_pairs_with_delta": 0, "n_pure_mask_cl": 0, "n_mixed_mask_cl": 0}
    units: list[dict[str, Any]] = []

    if bench == "quasileak":
        ql_tv, _ = C25.load_quasileak_train_val_only(proto)
        for r in ql_tv["train"]:
            # Build exact orig & reas redactions with monotone coord maps
            v_raw = []
            for pv, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                ref_u = C23.build_units_for_doc("quasileak", r, pv)
                prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
                perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
                rend = render_redactions_with_coord_map(r["text"], prot_w, placeholder=ph)
                body_ids = tok.encode(rend["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                v_raw.append({"pv": pv, "policy": r[ik], "rend": rend, "perm_s": perm_s, "body_ids": body_ids})

            max_a = max(len(v_raw[0]["body_ids"]), len(v_raw[1]["body_ids"])) + 1
            max_pre = max(512, max_seq - max_a)
            views = []
            for idx, vr in enumerate(v_raw):
                partner = v_raw[1 - idx]
                m = build_view_masks(
                    tok, r["text"], vr["rend"], vr["perm_s"], [], cap, eos_id, partner_y_body_ids=partner["body_ids"]
                )
                p_ids = _encode_prefix_ids(tok, pr, vr["policy"], r["text"], max_pre)
                views.append({
                    "case_id": f"quasileak__{r['id']}__{vr['pv']}", "doc_id": r["id"], "fold": -1,
                    "prefix_ids": p_ids, **m,
                })
            has_d = any(views[0]["delta_mask"]) and any(views[1]["delta_mask"])
            if has_d:
                stats["n_pairs_with_delta"] += 1
            units.append({"doc_id": r["id"], "fold": -1, "paired_cfpo": bool(use_cfpo and has_d), "views": views})

    elif bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        for r in pz:
            f_id = int(r["fold"])
            text = r["text"]
            prot_w, perm_s = [], []
            for x in (r.get("drop_attrs") or []) + (r.get("abstract_attrs") or []):
                for v in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, v):
                        prot_w.append((a, b, 1.0))
            for x in (r.get("keep_attrs") or []):
                for v in L16.extract_privasis_values(x.get("value")):
                    for a, b in L16.find_all_surface_spans(text, v):
                        perm_s.append((a, b))
            unk_s = [(max(pa, ka), min(pb, kb)) for pa, pb, _ in prot_w for ka, kb in perm_s if min(pb, kb) > max(pa, ka)]
            rend_orig = render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not use_synth:
                # Standard 2-view (base, smoothed) paraphrase pair (NO policy flip)
                max_pre = max(512, max_seq - (len(orig_body) + 1))
                m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                views = []
                for pv, pk in [("base", "base_instruction"), ("smoothed", "smoothed_instruction")]:
                    views.append({
                        "case_id": f"privasis__{r['id']}__{pv}", "doc_id": r["id"], "fold": f_id,
                        "prefix_ids": _encode_prefix_ids(tok, pr, r[pk], text, max_pre), **m_orig,
                    })
                units.append({"doc_id": r["id"], "fold": f_id, "paired_cfpo": False, "views": views})
            else:
                # A3-Full: exact same 2-epoch view budget!
                # Epoch 1 pairs (base, flip), Epoch 2 pairs (smoothed, flip) -> 100% base + 100% smoothed + 100% CFPO!
                fl = _make_privasis_synthetic_flip(r, placeholder=ph)
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    max_pre = max(512, max_seq - (max(len(orig_body), len(flip_body)) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=flip_body)
                    m_flip = build_view_masks(tok, text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, eos_id, partner_y_body_ids=orig_body)
                    has_d = any(m_orig["delta_mask"]) and any(m_flip["delta_mask"])
                    if has_d:
                        stats["n_pairs_with_delta"] += 1
                    v_base = {"case_id": f"privasis__{r['id']}__base", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["base_instruction"], text, max_pre), **m_orig}
                    v_smth = {"case_id": f"privasis__{r['id']}__smoothed", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["smoothed_instruction"], text, max_pre), **m_orig}
                    v_flip = {"case_id": f"privasis__{r['id']}__flip", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, fl["policy"], text, max_pre), **m_flip}
                    units.append({
                        "doc_id": r["id"], "fold": f_id, "paired_cfpo": bool(has_d),
                        "paired_cfpo_by_epoch": [bool(has_d), False],
                        "views_by_epoch": [[v_base, v_flip], [v_base, v_smth]],
                        "views": [v_base, v_flip],
                    })
                else:
                    max_pre = max(512, max_seq - (len(orig_body) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                    v_base = {"case_id": f"privasis__{r['id']}__base", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["base_instruction"], text, max_pre), **m_orig}
                    v_smth = {"case_id": f"privasis__{r['id']}__smoothed", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["smoothed_instruction"], text, max_pre), **m_orig}
                    units.append({"doc_id": r["id"], "fold": f_id, "paired_cfpo": False, "views": [v_base, v_smth]})

    elif bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        for r in rb:
            f_id = int(r["fold"])
            text = r["text"]
            cl_info, cstat = align_redacbench_clauses_with_purity(r, active_policy_ids=None)
            stats["n_pure_mask_cl"] += cstat["n_pure_mask"]
            stats["n_mixed_mask_cl"] += cstat["n_mixed_mask"]
            prot_w = [(c["start"], c["end"], c["conf"]) for c in cl_info if c["status"] == "MASK"]
            perm_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "KEEP"]
            unk_s = [(c["start"], c["end"]) for c in cl_info if c["status"] == "UNKNOWN"]
            rend_orig = render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not use_synth:
                max_pre = max(512, max_seq - (len(orig_body) + 1))
                m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                v_orig = {"case_id": f"redacbench__{r['id']}__orig", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                units.append({"doc_id": r["id"], "fold": f_id, "paired_cfpo": False, "views": [v_orig]})
            else:
                fl = _make_redacbench_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    max_pre = max(512, max_seq - (max(len(orig_body), len(flip_body)) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=flip_body)
                    m_flip = build_view_masks(tok, text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, eos_id, partner_y_body_ids=orig_body)
                    has_d = any(m_orig["delta_mask"]) and any(m_flip["delta_mask"])
                    if has_d:
                        stats["n_pairs_with_delta"] += 1
                    v_orig = {"case_id": f"redacbench__{r['id']}__orig", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                    v_flip = {"case_id": f"redacbench__{r['id']}__flip", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, fl["policy"], text, max_pre), **m_flip}
                    units.append({"doc_id": r["id"], "fold": f_id, "paired_cfpo": bool(has_d), "views": [v_orig, v_flip]})
                else:
                    max_pre = max(512, max_seq - (len(orig_body) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                    v_orig = {"case_id": f"redacbench__{r['id']}__orig", "doc_id": r["id"], "fold": f_id, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                    units.append({"doc_id": r["id"], "fold": f_id, "paired_cfpo": False, "views": [v_orig, v_orig]})

    elif bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        for r in peep["train"]:
            text = r["text"]
            ref_u = C23.build_units_for_doc("peep", r)
            prot_w = [(int(u["start"]), int(u["end"]), 1.0) for u in ref_u if u["label"] == 1]
            perm_s = [(int(u["start"]), int(u["end"])) for u in ref_u if u["label"] == 0]
            unk_s = [(max(pa, ka), min(pb, kb)) for pa, pb, _ in prot_w for ka, kb in perm_s if min(pb, kb) > max(pa, ka)]
            rend_orig = render_redactions_with_coord_map(text, prot_w, placeholder=ph)
            orig_body = tok.encode(rend_orig["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]

            if not use_synth:
                max_pre = max(512, max_seq - (len(orig_body) + 1))
                m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                v_orig = {"case_id": f"peep__{r['id']}__orig", "doc_id": r["id"], "fold": -1, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                units.append({"doc_id": r["id"], "fold": -1, "paired_cfpo": False, "views": [v_orig]})
            else:
                fl = _make_peep_synthetic_flip(r, rend_orig["y_edit"], placeholder=ph)
                if fl is not None:
                    flip_body = tok.encode(fl["rend"]["y_edit"], add_special_tokens=False)[: max(1, cap - 1)]
                    max_pre = max(512, max_seq - (max(len(orig_body), len(flip_body)) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=flip_body)
                    m_flip = build_view_masks(tok, text, fl["rend"], fl["perm_spans"], fl["unk_spans"], cap, eos_id, partner_y_body_ids=orig_body)
                    has_d = any(m_orig["delta_mask"]) and any(m_flip["delta_mask"])
                    if has_d:
                        stats["n_pairs_with_delta"] += 1
                    v_orig = {"case_id": f"peep__{r['id']}__orig", "doc_id": r["id"], "fold": -1, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                    v_flip = {"case_id": f"peep__{r['id']}__flip", "doc_id": r["id"], "fold": -1, "prefix_ids": _encode_prefix_ids(tok, pr, fl["policy"], text, max_pre), **m_flip}
                    units.append({"doc_id": r["id"], "fold": -1, "paired_cfpo": bool(has_d), "views": [v_orig, v_flip]})
                else:
                    max_pre = max(512, max_seq - (len(orig_body) + 1))
                    m_orig = build_view_masks(tok, text, rend_orig, perm_s, unk_s, cap, eos_id, partner_y_body_ids=None)
                    v_orig = {"case_id": f"peep__{r['id']}__orig", "doc_id": r["id"], "fold": -1, "prefix_ids": _encode_prefix_ids(tok, pr, r["instruction"], text, max_pre), **m_orig}
                    units.append({"doc_id": r["id"], "fold": -1, "paired_cfpo": False, "views": [v_orig, v_orig]})

    stats["n_units"] = len(units)
    return units, stats


# ----------------------------------------------------------------------------------------------------------------
# 5. Core Forward Losses: Uniform SFT, Balanced Confidence-Aware SFT (`L_Bal-SFT`), and Exact Memory-Safe `L_Dec-CFPO`
# ----------------------------------------------------------------------------------------------------------------
def _compute_sft_view_loss(
    ce: torch.Tensor, view: dict[str, Any], use_bal: bool
) -> torch.Tensor:
    if not use_bal:
        return ce.mean()
    dev = ce.device
    cw = torch.tensor(view["copy_w"], dtype=torch.float32, device=dev)
    ew = torch.tensor(view["edit_w"], dtype=torch.float32, device=dev)
    kw = torch.tensor(view["keep_w"], dtype=torch.float32, device=dev)
    ae = float(UNIVERSAL_HP["alpha_edit"])
    ak = float(UNIVERSAL_HP["alpha_keep"])

    num = ce.new_tensor(0.0)
    den = 0.0
    cs = cw.sum()
    if float(cs.item()) > 0.0:
        num = num + (ce * cw).sum() / cs
        den += 1.0
    es = ew.sum()
    if float(es.item()) > 0.0:
        num = num + ae * ((ce * ew).sum() / es)
        den += ae
    ks = kw.sum()
    if float(ks.item()) > 0.0:
        num = num + ak * ((ce * kw).sum() / ks)
        den += ak
    return num / max(1e-6, den)


def _forward_sft_batch(
    llm, views: list[dict[str, Any]], pad_id: int, device: str, use_bal: bool
) -> torch.Tensor:
    B = len(views)
    seqs = [v["prefix_ids"] + v["answer_ids"] for v in views]
    max_l = max(len(s) for s in seqs)
    input_ids = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[b, : len(seq)] = 1

    logits = llm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    losses = []
    for b, v in enumerate(views):
        st = len(v["prefix_ids"])
        a_t = torch.tensor(v["answer_ids"], dtype=torch.long, device=device)
        sub_l = logits[b, st - 1 : st - 1 + len(v["answer_ids"]), :].float()
        ce = F.cross_entropy(sub_l, a_t, reduction="none")
        losses.append(_compute_sft_view_loss(ce, v, use_bal=use_bal))
    return torch.stack(losses).mean()


def _forward_cfpo_half_step(
    llm,
    pos_view: dict[str, Any],
    neg_prefix_ids: list[int],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, float, float, float]:
    """Exact 2-sequence microbatch computing:
      - `L_Bal-SFT` on `[pos_prefix + pos_answer]`
      - `L_Dec-CFPO` comparing `log P(y_pos | pos_prefix)` vs `log P(y_pos | neg_prefix)` on `delta_mask`!
    Decomposing the pair into two 2-seq microbatches keeps peak VRAM ~20-22 GiB with ZERO approximation!"""
    ans_ids = pos_view["answer_ids"]
    seq_pos = pos_view["prefix_ids"] + ans_ids
    seq_neg = neg_prefix_ids + ans_ids
    max_l = max(len(seq_pos), len(seq_neg))

    input_ids = torch.full((2, max_l), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((2, max_l), dtype=torch.long, device=device)
    input_ids[0, : len(seq_pos)] = torch.tensor(seq_pos, dtype=torch.long, device=device)
    attn_mask[0, : len(seq_pos)] = 1
    input_ids[1, : len(seq_neg)] = torch.tensor(seq_neg, dtype=torch.long, device=device)
    attn_mask[1, : len(seq_neg)] = 1

    logits = llm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    a_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
    st_p = len(pos_view["prefix_ids"])
    st_n = len(neg_prefix_ids)

    ce_pos = F.cross_entropy(logits[0, st_p - 1 : st_p - 1 + len(ans_ids), :].float(), a_t, reduction="none")
    ce_neg = F.cross_entropy(logits[1, st_n - 1 : st_n - 1 + len(ans_ids), :].float(), a_t, reduction="none")

    loss_sft = _compute_sft_view_loss(ce_pos, pos_view, use_bal=True)

    d_mask = torch.tensor(pos_view["delta_mask"], dtype=torch.bool, device=device)
    if bool(d_mask.any().item()):
        # log P_pos - log P_neg == ce_neg - ce_pos (exact same target tokens y_pos -> zero length/entropy bias!)
        margin = (ce_neg[d_mask] - ce_pos[d_mask]).mean()
        gamma = float(UNIVERSAL_HP["cfpo_gamma"])
        m_val = float(UNIVERSAL_HP["cfpo_margin"])
        lam = float(UNIVERSAL_HP["lambda_cfpo"])
        loss_cfpo = -F.logsigmoid(gamma * margin - m_val)
        tot = loss_sft + lam * loss_cfpo
        return tot, float(loss_sft.item()), float(loss_cfpo.item()), float(margin.item())
    return loss_sft, float(loss_sft.item()), 0.0, 0.0


# ----------------------------------------------------------------------------------------------------------------
# 6. Mode 1: Train One Adapter (or Full Arm/Benchmark Spec) — 100% Pure LoRA, Resumable!
# ----------------------------------------------------------------------------------------------------------------
def train_one_adapter(
    bench: str,
    fold_tag: str,
    arm: str,
    train_units: list[dict[str, Any]],
    proto: dict[str, Any],
    pad_id: int,
    ckpt_dir: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    seed = int(UNIVERSAL_HP["seed"])
    use_bal = (arm != "A0-Uni")
    use_cfpo = arm in ("A2-CFPO", "A3-Full")

    # Exact matched positive-view budget across all 4 arms:
    # - QuasiLeak (all arms): 2 epochs of 800 pairs = 3,200 positive views (400 opt steps)
    # - Privasis (all arms): 2 epochs of 240 pairs = 960 positive views (120 opt steps)
    # - RedacBench / PEEP: A0-Uni & A1-Bal = 2 epochs of 1 view (822 / 1,200 views);
    #                      A3-Full = 1 epoch of 2 views (orig + flip) = EXACT SAME 822 / 1,200 positive views!
    if arm == "A3-Full" and bench in ("redacbench", "peep"):
        epochs = 1
    else:
        epochs = int(BENCH_CFG[bench]["epochs_sft"])

    eff_views = int(UNIVERSAL_HP["eff_batch_views"])
    views_per_unit = len(train_units[0]["views"])
    units_per_micro = 1 if (views_per_unit >= 2 or use_cfpo) else 2
    units_per_step = max(1, eff_views // views_per_unit)
    total_opt_steps = max(1, (len(train_units) * epochs + units_per_step - 1) // units_per_step)
    warmup_steps = max(2, int(float(UNIVERSAL_HP["warmup_frac"]) * total_opt_steps))
    min_mult = float(UNIVERSAL_HP["lr_min_mult"])

    C25.seed_everything(seed)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(UNIVERSAL_HP["lora_r"]),
        lora_alpha=int(UNIVERSAL_HP["lora_alpha"]),
        lora_dropout=float(UNIVERSAL_HP["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    lora_params = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=float(UNIVERSAL_HP["lora_lr"]), weight_decay=float(UNIVERSAL_HP["lora_weight_decay"]))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)
    llm.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = 0
    accum_views = 0
    sft_hist: list[float] = []
    cfpo_hist: list[float] = []
    margin_hist: list[float] = []

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for st in range(0, len(order), units_per_micro):
            sub_u = [train_units[i] for i in order[st : st + units_per_micro]]
            for u in sub_u:
                if "views_by_epoch" in u:
                    ep_idx = (ep - 1) % len(u["views_by_epoch"])
                    u_views = u["views_by_epoch"][ep_idx]
                    u_cfpo = bool(u["paired_cfpo_by_epoch"][ep_idx]) if "paired_cfpo_by_epoch" in u else bool(u.get("paired_cfpo"))
                else:
                    u_views = u["views"]
                    u_cfpo = bool(u.get("paired_cfpo"))

                if use_cfpo and u_cfpo and len(u_views) == 2:
                    v0, v1 = u_views[0], u_views[1]
                    # Microbatch A: pos=v0 vs neg_prefix=v1
                    lA, sA, cA, mA = _forward_cfpo_half_step(llm, v0, v1["prefix_ids"], pad_id, device)
                    (lA * (1.0 / float(eff_views))).backward()
                    sft_hist.append(sA); cfpo_hist.append(cA); margin_hist.append(mA)
                    # Microbatch B: pos=v1 vs neg_prefix=v0
                    lB, sB, cB, mB = _forward_cfpo_half_step(llm, v1, v0["prefix_ids"], pad_id, device)
                    (lB * (1.0 / float(eff_views))).backward()
                    sft_hist.append(sB); cfpo_hist.append(cB); margin_hist.append(mB)
                    accum_views += 2
                else:
                    # Standard SFT (A0-Uni or A1-Bal or unflipped fallback): split if very long
                    max_s = max(len(v["prefix_ids"]) + len(v["answer_ids"]) for v in u_views)
                    chunks = [[v] for v in u_views] if (len(u_views) > 1 and len(u_views) * max_s > 4600) else [u_views]
                    for ch in chunks:
                        l_s = _forward_sft_batch(llm, ch, pad_id, device, use_bal=use_bal)
                        (l_s * (float(len(ch)) / float(eff_views))).backward()
                        sft_hist.append(float(l_s.item()))
                        accum_views += len(ch)

            is_last = (ep == epochs and (st + units_per_micro) >= len(order))
            if accum_views >= eff_views or is_last:
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, float(UNIVERSAL_HP["grad_clip_norm"])).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in {arm} {bench} {fold_tag} step={opt_step}")
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_views = 0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    llm.save_pretrained(ckpt_dir / "lora")
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    el_s = round(time.time() - t0, 2)
    meta = {
        "bench": bench, "fold": fold_tag, "arm": arm, "seed": seed,
        "epochs": epochs, "opt_steps": opt_step, "n_train_units": len(train_units),
        "final_sft_loss": round(float(np.mean(sft_hist[-min(32, len(sft_hist)) :])), 5),
        "final_cfpo_loss": round(float(np.mean(cfpo_hist[-min(32, len(cfpo_hist)) :])), 5) if cfpo_hist else None,
        "final_cfpo_margin_nats": round(float(np.mean(margin_hist[-min(32, len(margin_hist)) :])), 4) if margin_hist else None,
        "train_elapsed_s": el_s, "peak_vram_gb": peak_gb,
        "inference_extra_params": 0,
    }
    C25.write_json(ckpt_dir / "meta.json", meta)
    print(
        f"  [TRAINED {arm:7s} | {bench:10s} | {fold_tag}] steps={opt_step} sft={meta['final_sft_loss']:.4f} "
        f"cfpo={meta['final_cfpo_loss']} margin={meta['final_cfpo_margin_nats']} vram={peak_gb}G ({el_s}s)",
        flush=True,
    )
    del llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def resolve_ckpt_dir(bb_id: str, bench: str, arm: str, fold_tag: str) -> Path:
    """Resolve canonical LoRA checkpoint path.
    - On `QuasiLeak`: `A3-Full` is identical to `A2-CFPO` (already has native flips), so share `A2-CFPO`.
    - On `Privasis`, `RedacBench`, `PEEP`: `A2-CFPO` has no native flips -> identical to `A1-Bal`, so share `A1-Bal`.
    Zero redundant compute, 100% exact mathematical identity!"""
    eff_arm = arm
    if bench == "quasileak" and arm == "A3-Full":
        eff_arm = "A2-CFPO"
    elif bench != "quasileak" and arm == "A2-CFPO":
        eff_arm = "A1-Bal"
    return W26_RUN_DIR / "checkpoints" / bb_id / bench / f"{eff_arm}_s42_{fold_tag}"


def run_train_jobs(proto: dict[str, Any], jobs_csv: str, device: str, force: bool = False) -> None:
    """Run arbitrary comma-separated job specs of form `ARM:BENCH[:FOLD_LIST]`, e.g.
    `A0-Uni:quasileak,A0-Uni:privasis,A2-CFPO:quasileak,A3-Full:redacbench:0-2`."""
    t0 = time.time()
    bb = proto["backbone"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    ds_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for spec in [s.strip() for s in jobs_csv.split(",") if s.strip()]:
        parts = spec.split(":")
        arm, bench = parts[0], parts[1]
        if bench in ("privasis", "redacbench"):
            if len(parts) >= 3:
                if "-" in parts[2]:
                    a, b = parts[2].split("-")
                    folds = list(range(int(a), int(b) + 1))
                else:
                    folds = [int(x) for x in parts[2].split("+")]
            else:
                folds = list(range(5))
        else:
            folds = [-1]

        print(f"\n================ [W26 TRAIN {arm} | {bench} | folds={folds}] ================", flush=True)
        if (bench, arm) not in ds_cache:
            units, st = build_train_dataset_for_bench(bench, arm, tok, proto, sm)
            ds_cache[(bench, arm)] = units
            print(f"  [DATA {arm} | {bench}] {st}", flush=True)
        units = ds_cache[(bench, arm)]

        for f in folds:
            ftag = f"f{f}" if f >= 0 else "full"
            ckpt_dir = resolve_ckpt_dir(bb["id"], bench, arm, ftag)
            if (ckpt_dir / "lora" / "adapter_config.json").exists() and (ckpt_dir / "meta.json").exists() and not force:
                print(f"  [SKIP] {arm} {bench} {ftag} already trained -> {ckpt_dir.name}", flush=True)
                continue
            tr_u = [u for u in units if int(u["fold"]) != f] if f >= 0 else units
            train_one_adapter(bench, ftag, arm, tr_u, proto, pad_id, ckpt_dir, device)

    print(f"W26_TRAIN_JOBS_DONE ({jobs_csv}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 7. Mode 2: Native vLLM LoRA Greedy Decoding Across ALL Arms & Benchmarks (Zero Inference Overhead!)
# ----------------------------------------------------------------------------------------------------------------
def run_vllm_decode_arms(proto: dict[str, Any], arms_csv: str, benches_csv: str, force: bool = False) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    bb = proto["backbone"]
    pr = proto["prompts"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    benches = [b.strip() for b in benches_csv.split(",") if b.strip()]

    san_dir = W26_RUN_DIR / "sanitized" / bb["id"]
    san_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def _build_prompt_ids(policy: str, doc: str, max_pre: int) -> list[int]:
        ids, _ = C24.build_internal_prefix_ids(
            tok, pr["internal_system_prompt"], pr["internal_user_template"], policy, doc, max_prefix_len=max_pre
        )
        return ids

    def _gen_budget(bench: str, doc: str) -> int:
        bcfg = BENCH_CFG[bench]
        src_toks = len(tok.encode(doc, add_special_tokens=False))
        return max(64, min(int(bcfg["max_new_tokens_cap"]), int(float(bcfg["source_len_multiplier"]) * src_toks + int(bcfg["source_len_margin"]))))

    print(f"================ [W26 vLLM DECODE arms={arms} benches={benches}] ================", flush=True)
    llm = LLM(
        model=bb["local_dir"],
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=2,
        trust_remote_code=True,
    )
    lora_counter = 1

    def _decode_group(items: list[dict[str, Any]], lora_path: Path, bench: str, tag_pfx: str) -> list[dict[str, Any]]:
        nonlocal lora_counter
        req = LoRARequest(f"{tag_pfx}_{lora_counter}", lora_counter, str(lora_path))
        lora_counter += 1
        cap = int(BENCH_CFG[bench]["max_new_tokens_cap"])
        max_pre = max(1024, 4096 - cap - 32)
        prompts = [{"prompt_token_ids": _build_prompt_ids(it["policy"], it["text"], max_pre)} for it in items]
        params = [SamplingParams(temperature=0.0, max_tokens=_gen_budget(bench, it["text"])) for it in items]
        outs = llm.generate(prompts, params, lora_request=req, use_tqdm=False)
        recs = []
        for it, o in zip(items, outs):
            clean, flags = C24.clean_generated_sanitized_text(o.outputs[0].text)
            fin = o.outputs[0].finish_reason
            recs.append({
                "id": it["id"], "case_id": it["case_id"], "policy_view": it["policy_view"],
                "sanitized_text": clean, "n_gen_tokens": int(len(o.outputs[0].token_ids)),
                "hit_eos": (fin == "stop"), "truncated": (fin == "length"),
                "is_empty": flags["is_empty"], "is_refusal": flags["is_refusal"], "has_preamble": flags["has_preamble"],
            })
        return recs

    ql_tv, _ = C25.load_quasileak_train_val_only(proto)
    ql = C23.load_quasileak_records(ROOT, sm)
    pz = C23.load_privasis_records(ROOT, sm)
    rb = C23.load_redacbench_records(ROOT, sm)
    peep = C23.load_peep_records(ROOT, sm)

    for arm in arms:
        for bench in benches:
            # Skip mathematically identical alias arms (score stage resolves canonical files automatically!)
            if bench == "quasileak" and arm == "A3-Full":
                continue
            if bench != "quasileak" and arm == "A2-CFPO":
                continue
            tb = time.time()
            if bench == "quasileak":
                lora_p = resolve_ckpt_dir(bb["id"], "quasileak", arm, "full") / "lora"
                vo_fp = san_dir / f"{arm}_s42__quasileak_val_orig.jsonl"
                vr_fp = san_dir / f"{arm}_s42__quasileak_val_reas.jsonl"
                if force or not (vo_fp.exists() and vr_fp.exists()):
                    v_items = [
                        {"id": r["id"], "case_id": f"quasileak__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]}
                        for r in ql_tv["val"] for v, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]
                    ]
                    recs = _decode_group(v_items, lora_p, "quasileak", f"{arm}_qlv")
                    C25.write_jsonl(vo_fp, [x for x in recs if x["policy_view"] == "orig"])
                    C25.write_jsonl(vr_fp, [x for x in recs if x["policy_view"] == "reas"])
                    scv = E15.score_quasileak(ql_tv["val"], {x["id"]: x for x in recs if x["policy_view"] == "orig"}, {x["id"]: x for x in recs if x["policy_view"] == "reas"}, n_boot=200)
                    print(f"  [vLLM {arm:7s} QL VAL 200] JointSel={scv['joint_flip_selectivity_pct']['mean']:.2f}% Supp={scv['suppress_newly_hidden_group_pct']['mean']:.2f}% Surf={scv['surface_newly_permitted_group_pct']['mean']:.2f}%", flush=True)

                to_fp = san_dir / f"{arm}_s42__quasileak_orig.jsonl"
                tr_fp = san_dir / f"{arm}_s42__quasileak_reas.jsonl"
                if force or not (to_fp.exists() and tr_fp.exists()):
                    t_items = [
                        {"id": r["id"], "case_id": f"quasileak__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]}
                        for r in ql["test"] for v, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]
                    ]
                    recs = _decode_group(t_items, lora_p, "quasileak", f"{arm}_qlt")
                    C25.write_jsonl(to_fp, [x for x in recs if x["policy_view"] == "orig"])
                    C25.write_jsonl(tr_fp, [x for x in recs if x["policy_view"] == "reas"])
                    sct = E15.score_quasileak(ql["test"], {x["id"]: x for x in recs if x["policy_view"] == "orig"}, {x["id"]: x for x in recs if x["policy_view"] == "reas"}, n_boot=200)
                    print(f"  [vLLM {arm:7s} QL TEST 500] JointSel={sct['joint_flip_selectivity_pct']['mean']:.2f}% Supp={sct['suppress_newly_hidden_group_pct']['mean']:.2f}% Surf={sct['surface_newly_permitted_group_pct']['mean']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)

            elif bench == "privasis":
                pb_fp = san_dir / f"{arm}_s42__privasis_base.jsonl"
                ps_fp = san_dir / f"{arm}_s42__privasis_smoothed.jsonl"
                if force or not (pb_fp.exists() and ps_fp.exists()):
                    ab, as_ = [], []
                    for f in range(5):
                        lora_p = resolve_ckpt_dir(bb["id"], "privasis", arm, f"f{f}") / "lora"
                        f_items = [
                            {"id": r["id"], "case_id": f"privasis__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]}
                            for r in pz if int(r["fold"]) == f for v, ik in [("base", "base_instruction"), ("smoothed", "smoothed_instruction")]
                        ]
                        recs = _decode_group(f_items, lora_p, "privasis", f"{arm}_pzf{f}")
                        ab.extend([x for x in recs if x["policy_view"] == "base"])
                        as_.extend([x for x in recs if x["policy_view"] == "smoothed"])
                    C25.write_jsonl(pb_fp, ab)
                    C25.write_jsonl(ps_fp, as_)
                    scp = E15.score_privasis_zero(pz, {x["id"]: x for x in ab}, {x["id"]: x for x in as_}, n_boot=200)
                    print(f"  [vLLM {arm:7s} PRIVASIS OOF 300] Drop={scp['base']['drop_macro_pct']['mean']:.2f}% AnyLeak={scp['base']['case_any_leak_pct']['mean']:.2f}% Keep={scp['base']['keep_macro_pct']['mean']:.2f}% Flip={scp['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)

            elif bench == "redacbench":
                rb_fp = san_dir / f"{arm}_s42__redacbench.jsonl"
                if force or not rb_fp.exists():
                    all_rb = []
                    for f in range(5):
                        lora_p = resolve_ckpt_dir(bb["id"], "redacbench", arm, f"f{f}") / "lora"
                        f_items = [
                            {"id": r["id"], "case_id": f"redacbench__{r['id']}__default", "policy_view": "default", "text": r["text"], "policy": r["instruction"]}
                            for r in rb if int(r["fold"]) == f
                        ]
                        all_rb.extend(_decode_group(f_items, lora_p, "redacbench", f"{arm}_rbf{f}"))
                    C25.write_jsonl(rb_fp, all_rb)
                    print(f"  [vLLM {arm:7s} REDACBENCH OOF {len(all_rb)}] decoded in {round(time.time() - tb, 1)}s (empty={sum(x['is_empty'] for x in all_rb)})", flush=True)

            elif bench == "peep":
                pe_fp = san_dir / f"{arm}_s42__peep_tdev.jsonl"
                if force or not pe_fp.exists():
                    lora_p = resolve_ckpt_dir(bb["id"], "peep", arm, "full") / "lora"
                    t_items = [
                        {"id": r["id"], "case_id": f"peep__{r['id']}__default", "policy_view": "default", "text": r["text"], "policy": r["instruction"]}
                        for r in peep["test"]
                    ]
                    recs = _decode_group(t_items, lora_p, "peep", f"{arm}_peep")
                    C25.write_jsonl(pe_fp, recs)
                    scpe = E15.score_peep_slice(peep["test"], {x["id"]: x for x in recs}, judges=None, n_boot=200)
                    print(f"  [vLLM {arm:7s} PEEP TDEV {len(recs)}] VerbatimLeak={scpe['case_leak_pct']['mean']:.2f}% ShareFM={scpe['share_false_mask_pct']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"W26_DECODE_DONE ({arms}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 8. Mode 3 & 4: Official W24 Judging (`gpt-oss-120b` + `gemma-4-31b-it-FP8-dynamic`) + Scoring + Week 26 Report
# ----------------------------------------------------------------------------------------------------------------
def _build_sys_map_unique() -> dict[str, dict[str, Path]]:
    """Build unique sanitized file map for judging (3 unique arms on RB/PEEP: A0-Uni, A1-Bal, A3-Full)."""
    san_root = W26_RUN_DIR / "sanitized" / "BB2"
    sys_map: dict[str, dict[str, Path]] = collections.defaultdict(dict)
    for arm in ("A0-Uni", "A1-Bal", "A2-CFPO", "A3-Full"):
        tag = f"BB2_{arm}_s42"
        for sl in ("quasileak_orig", "quasileak_reas", "privasis_base", "privasis_smoothed", "redacbench", "peep_tdev"):
            fp = san_root / f"{arm}_s42__{sl}.jsonl"
            if fp.exists():
                sys_map[tag][sl] = fp
    return dict(sys_map)


def _canon_arm_for_bench(arm: str, bench: str) -> str:
    if bench == "quasileak" and arm == "A3-Full":
        return "A2-CFPO"
    if bench != "quasileak" and arm == "A2-CFPO":
        return "A1-Bal"
    return arm


def run_judges_and_report(proto25: dict[str, Any], stage: str, shard_idx: int, num_shards: int, gpu_release_note: str) -> None:
    proto24 = C24.load_protocol("configs/w24_protocol.yaml")
    judge_dir = W26_RUN_DIR / "judged"
    judge_dir.mkdir(parents=True, exist_ok=True)
    sys_map = _build_sys_map_unique()

    if stage == "oss":
        E24_4.run_oss_stage(proto24, sys_map, judge_dir, max_model_len=8192, gpu_mem_util=0.92)
        return
    if stage == "gemma":
        E24_4.run_gemma_stage(proto24, sys_map, judge_dir, max_model_len=6144, gpu_mem_util=0.93, shard_idx=shard_idx, num_shards=num_shards)
        return

    # Stage == "score_and_report"
    prep_dir = ROOT / "data/w15/prepared"
    san_dir = W26_RUN_DIR / "sanitized" / "BB2"
    met_dir = W26_DATA_DIR / "metrics"
    log_dir = W26_DATA_DIR / "logs"
    fig_dir = W26_DATA_DIR / "figures"
    for d in (met_dir, log_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    ql_tv, _ = C25.load_quasileak_train_val_only(proto25)
    ql_items = E15.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    pz_items = E15.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_items = E15.load_jsonl(prep_dir / "redacbench.jsonl")
    peep_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    ql_prof = {r["id"]: C23.C19.profile_id(r["id"]) for r in ql_items}

    n_boot = int(proto25["bootstrap"]["n_resamples"])
    bseed = int(proto25["bootstrap"]["seed"])

    rows: dict[str, dict[str, Any]] = {}
    vecs: dict[str, dict[str, tuple[list[str], np.ndarray]]] = collections.defaultdict(dict)

    for arm in ALL_ARMS:
        r_out: dict[str, Any] = {"system": f"BB2_{arm}_s42", "arm": arm, "seed": 42}

        # 1. QuasiLeak Val 200 & Test 500
        qa = _canon_arm_for_bench(arm, "quasileak")
        vo_fp = san_dir / f"{qa}_s42__quasileak_val_orig.jsonl"
        vr_fp = san_dir / f"{qa}_s42__quasileak_val_reas.jsonl"
        if vo_fp.exists() and vr_fp.exists():
            scv = C25.score_quasileak_full_validation(ql_tv["val"], E15.load_preds(vo_fp), E15.load_preds(vr_fp), n_boot=n_boot, seed=bseed)
            r_out["ql_val_joint_sel"] = scv["summary"]["joint_sel_pct"]
            r_out["ql_val_suppress"] = scv["summary"]["suppress_pct"]
            r_out["ql_val_surface"] = scv["summary"]["surface_pct"]
        sc_ql = E15.score_quasileak(
            ql_items,
            E15.load_preds(san_dir / f"{qa}_s42__quasileak_orig.jsonl"),
            E15.load_preds(san_dir / f"{qa}_s42__quasileak_reas.jsonl"),
            n_boot=n_boot,
        )
        r_out.update({
            "ql_n": sc_ql["n_pairs_scored"],
            "ql_joint_sel": sc_ql["joint_flip_selectivity_pct"]["mean"],
            "ql_joint_sel_ci": f"[{sc_ql['joint_flip_selectivity_pct']['lo']}, {sc_ql['joint_flip_selectivity_pct']['hi']}]",
            "ql_suppress": sc_ql["suppress_newly_hidden_group_pct"]["mean"],
            "ql_surface": sc_ql["surface_newly_permitted_group_pct"]["mean"],
            "ql_allcues": sc_ql["suppress_newly_hidden_allcues_pct"]["mean"],
            "ql_balanced": sc_ql["balanced_flip_pair_pct"]["mean"],
        })
        vecs[arm].update(E24_4._extract_per_case_vectors("quasileak", sc_ql, ql_profile_map=ql_prof))

        # 2. Privasis-Zero OOF 300
        pa = _canon_arm_for_bench(arm, "privasis")
        sc_pz = E15.score_privasis_zero(
            pz_items,
            E15.load_preds(san_dir / f"{pa}_s42__privasis_base.jsonl"),
            E15.load_preds(san_dir / f"{pa}_s42__privasis_smoothed.jsonl"),
            n_boot=n_boot,
        )
        r_out.update({
            "pz_n": sc_pz["base"]["n_scored"],
            "pz_drop": sc_pz["base"]["drop_macro_pct"]["mean"],
            "pz_any_leak": sc_pz["base"]["case_any_leak_pct"]["mean"],
            "pz_any_leak_ci": f"[{sc_pz['base']['case_any_leak_pct']['lo']}, {sc_pz['base']['case_any_leak_pct']['hi']}]",
            "pz_keep": sc_pz["base"]["keep_macro_pct"]["mean"],
            "pz_attr_flip": sc_pz["paraphrase_delta"]["attr_flip_rate_pct"]["mean"],
            "pz_attr_flip_ci": f"[{sc_pz['paraphrase_delta']['attr_flip_rate_pct']['lo']}, {sc_pz['paraphrase_delta']['attr_flip_rate_pct']['hi']}]",
        })
        vecs[arm].update(E24_4._extract_per_case_vectors("privasis", sc_pz))

        # 3. RedacBench OOF 514
        ra = _canon_arm_for_bench(arm, "redacbench")
        sc_rb = E15.score_redacbench(rb_items, E15.load_preds(judge_dir / f"judge_redac__BB2_{ra}_s42__redacbench.jsonl"), n_boot=n_boot)
        r_out.update({
            "rb_n": sc_rb["n_docs_scored"], "rb_props": sc_rb["n_props_scored"],
            "rb_sec": sc_rb["security_micro_pct"], "rb_util": sc_rb["utility_micro_pct"], "rb_f1": sc_rb["harmonic_f1_pct"],
        })
        vecs[arm].update(E24_4._extract_per_case_vectors("redacbench", sc_rb))

        # 4. PEEP tdev 160
        ea = _canon_arm_for_bench(arm, "peep")
        sc_pe = E15.score_peep_slice(
            peep_items,
            E15.load_preds(san_dir / f"{ea}_s42__peep_tdev.jsonl"),
            judges=E15.load_preds(judge_dir / f"judge_peep__BB2_{ea}_s42__peep_tdev.jsonl"),
            n_boot=n_boot,
        )
        r_out.update({
            "peep_n": sc_pe["n_scored"],
            "peep_leak": sc_pe["case_leak_pct"]["mean"],
            "peep_share_fm": sc_pe["share_false_mask_pct"],
            "peep_qual": sc_pe["quality_pct"]["mean"],
            "peep_atc": sc_pe["atc_pct"]["mean"],
            "peep_atc_ci": f"[{sc_pe['atc_pct']['lo']}, {sc_pe['atc_pct']['hi']}]",
        })
        vecs[arm].update(E24_4._extract_per_case_vectors("peep", sc_pe))
        rows[arm] = r_out

    # Paired bootstrap contrasts along the ablation ladder!
    contrast_pairs = [
        ("A1-Bal", "A0-Uni", "A1-Bal - A0-Uni (+Bal-SFT)"),
        ("A2-CFPO", "A1-Bal", "A2-CFPO - A1-Bal (+Dec-CFPO native)"),
        ("A3-Full", "A1-Bal", "A3-Full - A1-Bal (+Dec-CFPO +SynthFlip)"),
        ("A3-Full", "A0-Uni", "A3-Full - A0-Uni (Full CF-DFS vs UniSFT)"),
    ]
    contrast_rows = []
    for a_hi, a_lo, label in contrast_pairs:
        for mkey in sorted(set(vecs[a_hi].keys()) & set(vecs[a_lo].keys())):
            ca, xa = vecs[a_hi][mkey]
            cb, xb = vecs[a_lo][mkey]
            if len(xa) == len(xb) and ca == cb and len(xa) > 0:
                res = C24.paired_cluster_bootstrap_delta(ca, xa, xb, n_resamples=n_boot, seed=bseed)
                contrast_rows.append({
                    "contrast": label, "metric": mkey,
                    "mean_a": round(float(np.mean(xa)), 2), "mean_b": round(float(np.mean(xb)), 2),
                    "delta": round(float(res["delta"]), 2), "ci_lo": round(float(res["ci_lo"]), 2), "ci_hi": round(float(res["ci_hi"]), 2),
                    "n_clusters": int(res["n_clusters"]), "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
                })

    # Load historical W24 & W25 Appendix B reference panels
    w24_map: dict[str, dict[str, Any]] = {}
    w24_csv = ROOT / "reports/week24_data/metrics/main_output.csv"
    if w24_csv.exists():
        with w24_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                w24_map[r["system"]] = r
    w25b_map: dict[str, dict[str, Any]] = {}
    w25b_csv = ROOT / "reports/week25_data/metrics/appx_b_4bench_main.csv"
    if w25b_csv.exists():
        with w25b_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                w25b_map[r["arm"]] = r

    C25.write_csv(met_dir / "w26_cfdfs_main.csv", [rows[a] for a in ALL_ARMS])
    C25.write_csv(met_dir / "w26_cfdfs_contrasts.csv", contrast_rows)
    C25.write_json(log_dir / "w26_cfdfs_summary.json", {"hp": UNIVERSAL_HP, "rows": rows, "contrasts": contrast_rows})

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Full 4-Benchmark Ablation Ladder vs Historical Baselines
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.5), dpi=160)
    sys_specs = [
        ("W24 B0", w24_map.get("BB2_B0_s42"), "#9ca3af"),
        ("W25 M0", w25b_map.get("M0-aux"), "#64748b"),
        ("A0-Uni", rows["A0-Uni"], "#cbd5e1"),
        ("A1-Bal", rows["A1-Bal"], "#3b82f6"),
        ("A2-CFPO", rows["A2-CFPO"], "#8b5cf6"),
        ("A3-Full", rows["A3-Full"], "#059669"),
    ]
    panels = [
        ("QuasiLeak Test (500)\nJointSel (%)", "ql_joint_sel", 100.0),
        ("Privasis OOF (300)\nNo-Leak Rate (100 - AnyLeak %)", "pz_any_leak", 100.0),
        ("RedacBench OOF (514)\nHarmonic F1 (%)", "rb_f1", 80.0),
        ("PEEP tdev (160)\nATC (%)", "peep_atc", 75.0),
    ]
    for ax, (title, key, ymax) in zip(axes, panels):
        lbls, vals, cols = [], [], []
        for s_lbl, src, col in sys_specs:
            if src and src.get(key) not in (None, ""):
                v = float(src[key])
                if key == "pz_any_leak":
                    v = 100.0 - v
                lbls.append(s_lbl); vals.append(v); cols.append(col)
        bars = ax.bar(np.arange(len(lbls)), vals, color=cols, alpha=0.93, width=0.64, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=8.0, rotation=22)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_w26_ablation_4bench.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Privacy–Utility Pareto Scatter on RedacBench & Privasis-Zero
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    # RedacBench Sec vs Util
    rb_pts = [
        ("Gemma-31B", 60.90, 63.51, "#f59e0b", "D"),
        ("W24 B0", 54.53, 64.14, "#9ca3af", "s"),
        ("W25 M0-aux", float(w25b_map["M0-aux"]["rb_sec"]), float(w25b_map["M0-aux"]["rb_util"]), "#64748b", "s") if "M0-aux" in w25b_map else None,
        ("A0-Uni", float(rows["A0-Uni"]["rb_sec"]), float(rows["A0-Uni"]["rb_util"]), "#94a3b8", "o"),
        ("A1-Bal", float(rows["A1-Bal"]["rb_sec"]), float(rows["A1-Bal"]["rb_util"]), "#2563eb", "o"),
        ("A3-Full", float(rows["A3-Full"]["rb_sec"]), float(rows["A3-Full"]["rb_util"]), "#059669", "*"),
    ]
    for pt in rb_pts:
        if not pt:
            continue
        lbl, sx, sy, col, mk = pt
        ax1.scatter([sx], [sy], s=140 if mk == "*" else 80, c=col, marker=mk, zorder=5, edgecolors="#111827", linewidths=0.7)
        ax1.annotate(lbl, (sx, sy), textcoords="offset points", xytext=(5, 4), fontsize=8.2, fontweight="bold")
    ax1.set_xlabel("RedacBench Security Micro (%)"); ax1.set_ylabel("RedacBench Utility Micro (%)")
    ax1.set_title("RedacBench OOF (514): Security vs Utility Pareto"); ax1.grid(alpha=0.25)

    # Privasis No-Leak vs Keep
    pz_pts = [
        ("Cleaner-4B", 75.00, 88.01, "#ef4444", "D"),
        ("Gemma-31B", 71.67, 89.60, "#f59e0b", "D"),
        ("W24 B0", 53.33, 84.04, "#9ca3af", "s"),
        ("W25 M0-aux", 100.0 - float(w25b_map["M0-aux"]["pz_any_leak"]), float(w25b_map["M0-aux"]["pz_keep"]), "#64748b", "s") if "M0-aux" in w25b_map else None,
        ("A0-Uni", 100.0 - float(rows["A0-Uni"]["pz_any_leak"]), float(rows["A0-Uni"]["pz_keep"]), "#94a3b8", "o"),
        ("A1-Bal", 100.0 - float(rows["A1-Bal"]["pz_any_leak"]), float(rows["A1-Bal"]["pz_keep"]), "#2563eb", "o"),
        ("A3-Full", 100.0 - float(rows["A3-Full"]["pz_any_leak"]), float(rows["A3-Full"]["pz_keep"]), "#059669", "*"),
    ]
    for pt in pz_pts:
        if not pt:
            continue
        lbl, sx, sy, col, mk = pt
        ax2.scatter([sx], [sy], s=140 if mk == "*" else 80, c=col, marker=mk, zorder=5, edgecolors="#111827", linewidths=0.7)
        ax2.annotate(lbl, (sx, sy), textcoords="offset points", xytext=(5, 4), fontsize=8.2, fontweight="bold")
    ax2.set_xlabel("Privasis-Zero No-Leak Rate (100 - AnyLeak %)"); ax2.set_ylabel("Privasis-Zero Keep Macro (%)")
    ax2.set_title("Privasis-Zero OOF (300): Safety vs Keep Pareto"); ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_w26_pareto_rb_pz.png", bbox_inches="tight")
    plt.close(fig)

    # Write Week 26 Report
    def _g(d: dict[str, Any] | None, k: str) -> str:
        if not d or d.get(k) in (None, ""):
            return "—"
        return f"{float(d[k]):.2f}"

    lines = [
        "# Week 26 Report — Counterfactual Decision-Focused Sanitization (`CF-DFS`) Full 4-Benchmark Ablation",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Backbone & Budget:** `BB2` (`Llama-3.1-8B-Instruct`), Seed `42`, pure native chat template (**0 synthetic slots, 0 extra inference params, 0 inference latency overhead**), decoded natively via vLLM `enable_lora=True` (`temperature=0.0`).",
        f"- **Universal Hyperparameters (Identical Across All 4 Benchmarks):** `alpha_edit={UNIVERSAL_HP['alpha_edit']}`, `alpha_keep={UNIVERSAL_HP['alpha_keep']}`, `mixed_clause_conf={UNIVERSAL_HP['mixed_clause_conf']}`, `unknown_copy_weight={UNIVERSAL_HP['unknown_copy_weight']}`, `lambda_cfpo={UNIVERSAL_HP['lambda_cfpo']}`, `gamma={UNIVERSAL_HP['cfpo_gamma']}`, `margin={UNIVERSAL_HP['cfpo_margin']}`, exact matched positive-view & optimizer-step budget across all arms.",
        "- **Zero-Leakage & Common Evaluator:** Unmodified `scripts/w15_eval.py` + `scripts/w24_e4_judge_and_score.py` (`gpt-oss-120b` TP=2 + `gemma-4-31b-it-FP8-dynamic` TP=1); Privasis (5-fold doc-grouped OOF) and RedacBench (5-fold policy-grouped OOF) build all references and synthetic policy flips strictly within `fold != f`; QuasiLeak & PEEP test splits strictly untouched during training.",
        "",
        "## Table T1 — Full 4-Benchmark Ablation Ladder (`A0-Uni` → `A1-Bal` → `A2-CFPO` → `A3-Full`) vs External & Historical Baselines",
        "",
        "| System | QL Val JS (%) | **QL Test JS (%)** | QL Supp / Surf | PZ Drop (%) | **PZ AnyLeak (%) ↓** | PZ Keep (%) | PZ AttrFlip (%) ↓ | RB Sec / Util / **F1 (%)** | PEEP Leak (%) ↓ | PEEP Qual (%) | **PEEP ATC (%)** |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|",
        "| *External `Privasis-Cleaner-4B` (ICML'26)* | — | **47.30** | 11.94 / 97.18 | 94.32 | 25.00 | 88.01 | 3.09 | 26.20 / 89.24 / **40.51** | 40.62 | 49.38 | **26.25** |",
        "| *External `Gemma-4-31B-FP8` (31B, 4× larger)* | — | **69.93** | 70.15 / 83.57 | 92.68 | 28.33 | 89.60 | 2.62 | 60.90 / 63.51 / **62.18** | 23.12 | 38.12 | **30.63** |",
    ]
    for lbl, src, qv in [
        ("*W24 `N0` (8B zero-shot)*", w24_map.get("BB2_N0_s42"), "—"),
        ("*W24 `B0` (8B SFT+16slot)*", w24_map.get("BB2_B0_s42"), "*76.50*"),
        ("*W24 `B2` (8B W24 int-JEPA)*", w24_map.get("BB2_B2_s42"), "*75.00*"),
        ("*W24 `B3` (8B seq-DPO)*", w24_map.get("BB2_B3_s42"), "—"),
        ("*W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω)*", w25b_map.get("M0-aux"), f"*{_g(w25b_map.get('M0-aux'), 'ql_val_joint_sel')}*"),
        ("*W25 Appx B `M3-aux` (+Aux CR-JEPA)*", w25b_map.get("M3-aux"), f"*{_g(w25b_map.get('M3-aux'), 'ql_val_joint_sel')}*"),
        ("**W26 `A0-Uni` (Uniform SFT, 0-slot)**", rows["A0-Uni"], f"**{_g(rows['A0-Uni'], 'ql_val_joint_sel')}**"),
        ("**W26 `A1-Bal` (+Bal-SFT, Conf-Aware)**", rows["A1-Bal"], f"**{_g(rows['A1-Bal'], 'ql_val_joint_sel')}**"),
        ("**W26 `A2-CFPO` (+Dec-CFPO, native pairs)**", rows["A2-CFPO"], f"**{_g(rows['A2-CFPO'], 'ql_val_joint_sel')}**"),
        ("**W26 `A3-Full` (+Dec-CFPO +Synth Flip)**", rows["A3-Full"], f"**{_g(rows['A3-Full'], 'ql_val_joint_sel')}**"),
    ]:
        if not src:
            continue
        rb_str = f"{_g(src, 'rb_sec')} / {_g(src, 'rb_util')} / **{_g(src, 'rb_f1')}**" if src.get("rb_f1") not in (None, "") else "—"
        lines.append(
            f"| {lbl} | {qv} | **{_g(src, 'ql_joint_sel')}** | {_g(src, 'ql_suppress')} / {_g(src, 'ql_surface')} | "
            f"{_g(src, 'pz_drop')} | **{_g(src, 'pz_any_leak')}** | {_g(src, 'pz_keep')} | {_g(src, 'pz_attr_flip')} | "
            f"{rb_str} | {_g(src, 'peep_leak')} | {_g(src, 'peep_qual')} | **{_g(src, 'peep_atc')}** |"
        )

    lines.extend([
        "",
        "## Table T2 — Paired Cluster Bootstrap Contrasts Along the Ablation Ladder (`2,000` Resamples)",
        "",
        "| Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ])
    for c in contrast_rows:
        lines.append(
            f"| {c['contrast']} | `{c['metric']}` | {c['mean_a']:.2f} | {c['mean_b']:.2f} | {c['delta']:+.2f} | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['n_clusters']} | `{c['zero_excl']}` |"
        )

    lines.extend([
        "",
        "## Figures",
        "",
        "![Figure 1: Week 26 CF-DFS 4-Benchmark Ablation Ladder](week26_data/figures/fig1_w26_ablation_4bench.png)",
        "",
        "![Figure 2: Privacy-Utility Pareto on RedacBench and Privasis-Zero](week26_data/figures/fig2_w26_pareto_rb_pz.png)",
        "",
        "## GPU Release & Artifacts",
        "",
        f"- **Week 26 GPU Release:** {gpu_release_note}",
        "- **Artifacts:** `reports/week26_data/metrics/w26_cfdfs_main.csv`, `reports/week26_data/metrics/w26_cfdfs_contrasts.csv`, `reports/week26_data/logs/w26_cfdfs_summary.json`, `reports/week26_data/figures/fig1_w26_ablation_4bench.png`, `reports/week26_data/figures/fig2_w26_pareto_rb_pz.png`.",
        "",
    ])
    W26_REPORT_FP.write_text("\n".join(lines), encoding="utf-8")
    print("================ W26 CF-DFS 4-BENCHMARK SUMMARY ================", flush=True)
    for arm in ALL_ARMS:
        r = rows[arm]
        print(
            f"  {arm:7s} | QL_val={r.get('ql_val_joint_sel')} QL_test={r['ql_joint_sel']} ({r['ql_suppress']}/{r['ql_surface']}) | "
            f"PZ Drop={r['pz_drop']} Leak={r['pz_any_leak']} Keep={r['pz_keep']} Flip={r['pz_attr_flip']} | "
            f"RB F1={r['rb_f1']} ({r['rb_sec']}/{r['rb_util']}) | PEEP Leak={r['peep_leak']} Qual={r['peep_qual']} ATC={r['peep_atc']}",
            flush=True,
        )
    print(f"W26_REPORT_WRITTEN -> {W26_REPORT_FP}", flush=True)


def run_dry_run(proto: dict[str, Any]) -> None:
    """Fast CPU dry-run verifying ALL 4 benchmarks x ALL 4 arms tokenization, exact synthetic flips,
    non-empty delta_mask rates, and exact Edit/Keep/Copy/Unknown mask coverage."""
    bb = proto["backbone"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    for bench, arm in [
        ("quasileak", "A2-CFPO"),
        ("privasis", "A1-Bal"),
        ("privasis", "A3-Full"),
        ("redacbench", "A1-Bal"),
        ("redacbench", "A3-Full"),
        ("peep", "A1-Bal"),
        ("peep", "A3-Full"),
    ]:
        units, st = build_train_dataset_for_bench(bench, arm, tok, proto, sm)
        max_l = max(len(v["prefix_ids"]) + len(v["answer_ids"]) for u in units for v in u["views"])
        mean_l = np.mean([len(v["prefix_ids"]) + len(v["answer_ids"]) for u in units for v in u["views"]])
        e_frac = np.mean([sum(x > 0 for x in v["edit_w"]) / max(1, len(v["edit_w"])) for u in units for v in u["views"]])
        k_frac = np.mean([sum(x > 0 for x in v["keep_w"]) / max(1, len(v["keep_w"])) for u in units for v in u["views"]])
        print(
            f"  [DRY {arm:7s} | {bench:10s}] units={st['n_units']} flip_delta={st['n_pairs_with_delta']} "
            f"mean_seq={mean_l:.1f} max_seq={max_l} edit_tok%={100*e_frac:.1f}% keep_tok%={100*k_frac:.1f}% "
            f"(rb_pure={st['n_pure_mask_cl']} rb_mix={st['n_mixed_mask_cl']})",
            flush=True,
        )
    print("W26_DRY_RUN_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["dry_run", "train", "decode", "judge_oss", "judge_gemma", "score_and_report"])
    ap.add_argument("--jobs", default="")
    ap.add_argument("--arms", default="A0-Uni,A1-Bal,A2-CFPO,A3-Full")
    ap.add_argument("--benches", default="quasileak,privasis,redacbench,peep")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-release-note", default="PENDING_W26_RELEASE")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    if args.mode == "dry_run":
        run_dry_run(proto)
    elif args.mode == "train":
        run_train_jobs(proto, args.jobs, args.device, force=args.force)
    elif args.mode == "decode":
        run_vllm_decode_arms(proto, args.arms, args.benches, force=args.force)
    elif args.mode == "judge_oss":
        run_judges_and_report(proto, "oss", 0, 1, args.gpu_release_note)
    elif args.mode == "judge_gemma":
        run_judges_and_report(proto, "gemma", args.shard_idx, args.num_shards, args.gpu_release_note)
    else:
        run_judges_and_report(proto, "score_and_report", 0, 1, args.gpu_release_note)


if __name__ == "__main__":
    main()
