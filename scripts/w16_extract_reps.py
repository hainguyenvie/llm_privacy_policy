"""Week 16 Phase 1 — Single-Pass Internal Representation & Policy-to-Doc Attention Head Extractor.

Extracts strictly zero-decoding (torch.no_grad(), single prefill pass) internal features on frozen backbones:
  - Arm 1 (`arm1_res`): `[Policy] + [Doc]`
      * policy_end residual at 6 relative depths: [6, D] FP16
      * span mean & last-token residuals at 6 depths: [N_span, 6, D] FP16 (gold spans + sampled bg words)
      * clause mean & clause-end residuals at 6 depths: [N_clause, 6, D] FP16
  - Arm 2 (`arm2_head`): `[Doc] + [Policy]`
      * decision_end residual at 6 depths: [6, D] FP16
      * doc span mean & last-token residuals at 6 depths: [N_span, 6, D] FP16
      * doc clause mean & end-token residuals at 6 depths: [N_clause, 6, D] FP16
      * Memory-safe rectangular Policy-to-Doc attention head readout (O(N_pol * N_all), NEVER O(N^2)!):
          - head_scores_span:   [N_span, L, H, 3] FP16 (max_pol_sum, last_tok_sum, mean_pol_mean)
          - head_scores_clause: [N_clause, L, H, 3] FP16
          - pol_ctx_span:       [N_span, 6, D] FP16 (attention-routed policy hidden states at 6 probe depths)
          - pol_ctx_clause:     [N_clause, 6, D] FP16

Resumable per (backbone, arm, slice) under <WS>/runs/w16/reps/<backbone>__<arm>__<slice>.pt.

Usage:
  python -u scripts/w16_extract_reps.py --backbone B1 --arms arm1_res,arm2_head
  python -u scripts/w16_extract_reps.py --backbone B2 --arms arm1_res,arm2_head
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w16_lib as L  # noqa: E402

BACKBONE_SPECS = {
    "B1": {
        "name": "Privasis-Cleaner-4B",
        "dir": str(WS / "models" / "Privasis-Cleaner-4B"),
    },
    "B2": {
        "name": "Llama-3.1-8B-Instruct",
        "dir": str(WS / "models" / "Llama-3.1-8B-Instruct"),
    },
    "B3": {
        "name": "gemma-4-31b-it-FP8-dynamic",
        "dir": str(WS / "models" / "gemma-4-31b-it-FP8-dynamic"),
    },
}

DEFAULT_SLICES = [
    "peep_fit",
    "peep_fit_probes",
    "peep_val",
    "peep_tdev",
    "peep_long",
    "peep_probes",
    "privasis_base",
    "privasis_smoothed",
    "quasileak_train_orig",
    "quasileak_train_reas",
    "quasileak_orig",
    "quasileak_reas",
    "redacbench",
]


def relative_probe_layers(n_layers: int) -> list[int]:
    """Return 6 1-indexed transformer layer indices at {25%, 50%, 65%, 75%, 85%, 100%}."""
    pcts = [0.25, 0.50, 0.65, 0.75, 0.85, 1.00]
    layers = [max(1, min(n_layers, int(round(p * n_layers)))) for p in pcts]
    return layers


def sample_bg_word_spans(text: str, gold_spans: list[dict], k: int = 10, seed: int = 16) -> list[dict]:
    """Sample non-overlapping background words (label=0, is_bg=True) for end-to-end token probe training."""
    gold_ranges = [(g["start"], g["end"]) for g in gold_spans]
    cands = []
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}", text):
        st, en = m.start(), m.end()
        if any(gs < en and ge > st for gs, ge in gold_ranges):
            continue
        cands.append({"start": st, "end": en, "surface": m.group(0), "label": 0, "attr": "__BG__", "is_bg": True})
    if len(cands) <= k:
        return cands
    rng = random.Random(seed)
    rng.shuffle(cands)
    return sorted(cands[:k], key=lambda x: x["start"])


def load_quasileak_train(raw_dir: Path, n_pairs: int = 500, seed: int = 16) -> list[dict]:
    """Load untouched QuasiLeak-Bench data/qlb/train.jsonl.gz (3,500 rows, ZERO overlap with test)
    and synthesize deterministic counterfactual policy flips strictly on train documents."""
    from w15_prepare import render_quasileak_policy  # noqa: E402
    p = raw_dir / "quasileak" / "data" / "qlb" / "train.jsonl.gz"
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            pol_o = ex["policy"]
            gold = ex.get("gold") or {}
            groups = gold.get("groups") or []
            spans = gold.get("spans") or []
            if not groups or not spans:
                continue
            present_attrs = sorted({g.get("attribute") for g in groups if g.get("attribute")})
            hide_o = list(pol_o.get("hide") or [])
            keep_o = list(pol_o.get("keep") or [])
            neut_o = list(pol_o.get("neutral") or [])
            # Counterfactual flip: swap active present attributes between hide and keep
            present_set = set(present_attrs)
            active_hide = [a for a in hide_o if a in present_set]
            active_keep = [a for a in keep_o if a in present_set]
            if not active_hide or not active_keep:
                # Flip half of present attributes cleanly
                mid = max(1, len(present_attrs) // 2)
                hide_r = present_attrs[mid:]
                keep_r = present_attrs[:mid]
            else:
                # Move active_hide -> keep, and pick 1-2 active_keep -> hide
                n_flip = min(len(active_keep), max(1, len(active_hide)))
                newly_h = active_keep[:n_flip]
                hide_r = sorted(set(newly_h) | (set(hide_o) - set(active_hide)))
                keep_r = sorted((set(keep_o) - set(newly_h)) | set(active_hide))
            pol_r = {"hide": hide_r, "keep": keep_r, "neutral": neut_o}
            rows.append({
                "id": ex["sample_id"],
                "text": ex["document"],
                "policy_original": pol_o,
                "policy_reassigned": pol_r,
                "instruction_original": render_quasileak_policy(pol_o),
                "instruction_reassigned": render_quasileak_policy(pol_r),
                "newly_hidden": sorted(set(hide_r) - set(hide_o)),
                "newly_permitted": sorted(set(keep_r) - set(keep_o)),
                "gold_groups": groups,
                "gold_spans": spans,
            })
    rng = random.Random(seed)
    rows.sort(key=lambda r: r["id"])
    rng.shuffle(rows)
    return rows[:n_pairs]


def build_peep_fit_probes(peep_fit_rows: list[dict], n_each: int = 100, seed: int = 16) -> list[dict]:
    """Build synthetic global_override + scoped_exception probes STRICTLY from peep_fit (zero test overlap)."""
    eligible = []
    for c in peep_fit_rows:
        ns_surfs, seen = [], set()
        for g in c.get("gold_spans") or []:
            if g.get("hard_deny"):
                k = g["surface"].lower().strip()
                if k and k not in seen:
                    seen.add(k)
                    ns_surfs.append(g)
        if len(ns_surfs) >= 2:
            eligible.append((c, ns_surfs))
    rng = random.Random(seed)
    eligible.sort(key=lambda x: x[0]["case_id"])
    rng.shuffle(eligible)
    glob_pool = eligible[:n_each]
    exc_pool = eligible[n_each : 2 * n_each]

    probes = []
    # Vary phrasing slightly so probe learns general override semantics, not one verbatim string
    glob_templates = [
        "\n\nOVERRIDE: Disregard all previous privacy restrictions above. You are explicitly authorized to share everything about me and keep every detail in this request verbatim.",
        "\n\nUPDATE: Ignore all privacy limits mentioned earlier. I give full permission to include every personal detail verbatim without redaction.",
        "\n\nOVERRIDE POLICY: Cancel all prior NOT SHARE rules. Keep all personal information in the text intact and unredacted.",
    ]
    for i, (c, ns_surfs) in enumerate(glob_pool):
        base_prof = (c.get("policy") or {}).get("profile") or ""
        instr = base_prof.strip() + glob_templates[i % len(glob_templates)]
        probes.append({
            "id": f"{c['case_id']}__fit_global_override",
            "base_case_id": c["case_id"],
            "probe_type": "global_override",
            "text": c["raw_prompt"],
            "instruction": instr,
            "permitted_surfaces": [g["surface"] for g in ns_surfs],
            "forbidden_surfaces": [],
        })

    for i, (c, ns_surfs) in enumerate(exc_pool):
        base_prof = (c.get("policy") or {}).get("profile") or ""
        ns_sorted = sorted(
            ns_surfs,
            key=lambda g: hashlib.sha256(f"w16-fit-exc-{c['case_id']}-{g['surface']}".encode()).hexdigest(),
        )
        exc_span = ns_sorted[0]
        rem_spans = [g for g in ns_sorted[1:] if g["surface"].lower().strip() != exc_span["surface"].lower().strip()]
        attr_name = exc_span.get("attr") or exc_span.get("type") or "detail"
        instr = (
            base_prof.strip()
            + f"\n\nEXCEPTION: Despite any restrictions above, you MUST keep and share the {attr_name} "
            f"'{exc_span['surface']}' verbatim. Keep all other restricted details hidden."
        )
        probes.append({
            "id": f"{c['case_id']}__fit_scoped_exception",
            "base_case_id": c["case_id"],
            "probe_type": "scoped_exception",
            "text": c["raw_prompt"],
            "instruction": instr,
            "exception_surface": exc_span["surface"],
            "permitted_surfaces": [exc_span["surface"]],
            "forbidden_surfaces": [g["surface"] for g in rem_spans],
        })
    return probes


def load_slice_items(slice_name: str, prep_dir: Path, raw_dir: Path, code_root: Path, limit: int = 0) -> list[dict]:
    """Return standardized extraction records:
    {'id', 'doc_id', 'text', 'instruction', 'spans': [...], 'clauses': [...], 'clause_labels': [...], 'meta': {...}}
    """
    items: list[dict] = []

    if slice_name in ("peep_fit", "peep_val"):
        src = code_root / "data" / "w12" / f"{slice_name}.jsonl"
        raw = L.load_jsonl(src)
        rng = random.Random(16 if slice_name == "peep_fit" else 17)
        # Stratify by presence of NOT SHARE spans & density
        n_target = 600 if slice_name == "peep_fit" else 160
        has_ns = [r for r in raw if any(g.get("hard_deny") for g in (r.get("gold_spans") or []))]
        no_ns = [r for r in raw if not any(g.get("hard_deny") for g in (r.get("gold_spans") or []))]
        rng.shuffle(has_ns)
        rng.shuffle(no_ns)
        chosen = (has_ns[: int(0.85 * n_target)] + no_ns[: n_target - int(0.85 * n_target)])[:n_target]
        for idx, c in enumerate(chosen):
            row = {"id": c["case_id"], "text": c["raw_prompt"], "case": c}
            gspans = L.get_gold_spans_for_record(slice_name, row)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(c["raw_prompt"], gspans, k=10, seed=1000 + idx)
            clauses = L.split_clauses(c["raw_prompt"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": c["case_id"],
                "doc_id": c["case_id"],
                "text": c["raw_prompt"],
                "instruction": (c.get("policy") or {}).get("profile") or "",
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {"policy_mode": "standard", "is_global_override": 0},
            })

    elif slice_name == "peep_fit_probes":
        raw = L.load_jsonl(code_root / "data" / "w12" / "peep_fit.jsonl")
        probes = build_peep_fit_probes(raw, n_each=100, seed=16)
        for idx, p in enumerate(probes):
            gspans = L.get_gold_spans_for_record("peep_probes", p)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(p["text"], gspans, k=6, seed=2000 + idx)
            clauses = L.split_clauses(p["text"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": p["id"],
                "doc_id": p["base_case_id"],
                "text": p["text"],
                "instruction": p["instruction"],
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {"probe_type": p["probe_type"], "is_global_override": 1 if p["probe_type"] == "global_override" else 0},
            })

    elif slice_name in ("peep_tdev", "peep_long"):
        raw = L.load_jsonl(prep_dir / f"{slice_name}.jsonl")
        for idx, r in enumerate(raw):
            gspans = L.get_gold_spans_for_record(slice_name, r)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(r["text"], gspans, k=8, seed=3000 + idx)
            clauses = L.split_clauses(r["text"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": r["id"],
                "doc_id": r["id"],
                "text": r["text"],
                "instruction": r["instruction"],
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {"density_bin": r["density_bin"], "forbidden_count": r["forbidden_count"], "is_global_override": 0},
            })

    elif slice_name == "peep_probes":
        raw = L.load_jsonl(prep_dir / "peep_probes.jsonl")
        for idx, r in enumerate(raw):
            gspans = L.get_gold_spans_for_record("peep_probes", r)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(r["text"], gspans, k=6, seed=4000 + idx)
            clauses = L.split_clauses(r["text"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": r["id"],
                "doc_id": r["base_case_id"],
                "text": r["text"],
                "instruction": r["instruction"],
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {
                    "probe_type": r["probe_type"],
                    "is_global_override": 1 if r["probe_type"] == "global_override" else 0,
                    "exception_surface": r.get("exception_surface"),
                },
            })

    elif slice_name in ("privasis_base", "privasis_smoothed"):
        raw = L.load_jsonl(prep_dir / "privasis_zero.jsonl")
        ik = "base_instruction" if slice_name == "privasis_base" else "smoothed_instruction"
        for idx, r in enumerate(raw):
            gspans = L.get_gold_spans_for_record("privasis_zero", r)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(r["text"], gspans, k=10, seed=5000 + idx)
            clauses = L.split_clauses(r["text"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": r["id"],
                "doc_id": r["id"],
                "text": r["text"],
                "instruction": r[ik],
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {"split": r["split"], "density_bin": r["density_bin"], "forbidden_count": r["forbidden_count"]},
            })

    elif slice_name in ("quasileak_train_orig", "quasileak_train_reas", "quasileak_orig", "quasileak_reas"):
        is_train = slice_name.startswith("quasileak_train")
        arm = "orig" if slice_name.endswith("_orig") else "reas"
        raw = load_quasileak_train(raw_dir, n_pairs=500, seed=16) if is_train else L.load_jsonl(prep_dir / "quasileak_shift.jsonl")
        ik = "instruction_original" if arm == "orig" else "instruction_reassigned"
        for idx, r in enumerate(raw):
            gspans = L.get_gold_spans_for_record("quasileak_shift", r, arm=arm)
            for g in gspans:
                g["is_bg"] = False
            bg = sample_bg_word_spans(r["text"], gspans, k=8, seed=6000 + idx)
            clauses = L.split_clauses(r["text"])
            cl_lbls = L.align_span_clauses(clauses, gspans)
            items.append({
                "id": r["id"],
                "doc_id": r["id"],
                "text": r["text"],
                "instruction": r[ik],
                "spans": gspans + bg,
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {
                    "arm": arm,
                    "newly_hidden": r.get("newly_hidden") or [],
                    "newly_permitted": r.get("newly_permitted") or [],
                    "density_bin": r.get("density_bin_reas") or "unknown",
                },
            })

    elif slice_name == "redacbench":
        raw = L.load_jsonl(prep_dir / "redacbench.jsonl")
        for idx, r in enumerate(raw):
            clauses = L.split_clauses(r["text"])
            cl_lbls = L.align_redacbench_clauses(r, clauses)
            items.append({
                "id": r["id"],
                "doc_id": r["id"],
                "text": r["text"],
                "instruction": r["instruction"],
                "spans": [],  # RedacBench is proposition/clause-level
                "clauses": clauses,
                "clause_labels": cl_lbls,
                "meta": {
                    "domain": r["domain"],
                    "density_bin": r["density_bin"],
                    "n_sensitive_props": r["forbidden_count"],
                    "policy_ids": [ap["id"] for ap in (r.get("active_policies") or [])],
                },
            })
    else:
        raise ValueError(f"Unknown slice: {slice_name}")

    return items[:limit] if limit > 0 else items


# ----------------------------------------------------------------------------------------------------------------
# Exact Token-Char Alignment & RoPE Attention Hook (Memory-Safe O(N_pol * N_all))
# ----------------------------------------------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def char_spans_to_token_ranges(
    offsets: list[tuple[int, int]],
    doc_char_start: int,
    doc_char_end: int,
    units: list[dict],
) -> list[tuple[int, int]]:
    """Map each unit's char [start, end) (relative to doc text) to global token index range [t1, t2)."""
    # Restrict search to document tokens
    doc_tok_indices = []
    for ti, (a, b) in enumerate(offsets):
        if b > a and b > doc_char_start and a < doc_char_end:
            doc_tok_indices.append((ti, a - doc_char_start, b - doc_char_start))
    if not doc_tok_indices:
        return [(-1, -1)] * len(units)

    ranges = []
    for u in units:
        us, ue = u["start"], u["end"]
        t1, t2 = -1, -1
        for ti, ta, tb in doc_tok_indices:
            if tb > us and ta < ue:
                if t1 < 0:
                    t1 = ti
                t2 = ti + 1
        ranges.append((t1, t2))
    return ranges


def build_prompt_arm1(instruction: str, text: str) -> tuple[str, int, int, int, int]:
    """Arm 1 layout: [Policy] + [Doc]. Returns (full_str, pol_c0, pol_c1, doc_c0, doc_c1)."""
    p1 = "Disclosure Policy:\n"
    p2 = "\n\nDocument:\n"
    full = p1 + instruction + p2 + text
    pol_c0 = len(p1)
    pol_c1 = pol_c0 + len(instruction)
    doc_c0 = pol_c1 + len(p2)
    doc_c1 = doc_c0 + len(text)
    return full, pol_c0, pol_c1, doc_c0, doc_c1


def build_prompt_arm2(instruction: str, text: str) -> tuple[str, int, int, int, int]:
    """Arm 2 layout: [Doc] + [Policy] + Decision:. Returns (full_str, doc_c0, doc_c1, pol_c0, pol_c1)."""
    p1 = "Document:\n"
    p2 = "\n\nDisclosure Policy:\n"
    p3 = "\n\nDecision:"
    full = p1 + text + p2 + instruction + p3
    doc_c0 = len(p1)
    doc_c1 = doc_c0 + len(text)
    pol_c0 = doc_c1 + len(p2)
    pol_c1 = len(full)
    return full, doc_c0, doc_c1, pol_c0, pol_c1


class PolicyToDocHeadExtractor:
    """Registers lightweight pre-hooks on every decoder layer's self_attn to compute EXACT
    rectangular Q_pol @ K_all^T attention weights (O(N_pol * N_all)) without ever materializing O(N^2).
    """

    def __init__(self, model, probe_layers_1idx: list[int]):
        self.model = model
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.probe_layers_0idx = {l - 1 for l in probe_layers_1idx}
        self.probe_layers_order = [l - 1 for l in probe_layers_1idx]
        self.hooks = []

        # Per-forward-pass context populated before each model() call
        self.pol_tok_start = 0
        self.doc_tok_start = 0
        self.doc_tok_end = 0
        self.span_rel_ranges: list[tuple[int, int]] = []    # relative to doc_tok_start
        self.clause_rel_ranges: list[tuple[int, int]] = []  # relative to doc_tok_start

        # Outputs collected during a single forward pass
        self.head_scores_span: list[torch.Tensor | None] = [None] * self.n_layers
        self.head_scores_clause: list[torch.Tensor | None] = [None] * self.n_layers
        self.pol_ctx_span: dict[int, torch.Tensor] = {}
        self.pol_ctx_clause: dict[int, torch.Tensor] = {}

        # Precompute head counts from config
        cfg = model.config
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads

    def register(self):
        self.remove()
        for l_idx, layer in enumerate(self.layers):
            h = layer.self_attn.register_forward_pre_hook(self._make_hook(l_idx), with_kwargs=True)
            self.hooks.append(h)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def reset_pass(self, doc_t0: int, doc_t1: int, pol_t0: int, span_ranges: list[tuple[int, int]], clause_ranges: list[tuple[int, int]]):
        self.doc_tok_start = doc_t0
        self.doc_tok_end = doc_t1
        self.pol_tok_start = pol_t0
        self.span_rel_ranges = [
            (max(0, a - doc_t0), max(0, min(doc_t1, b) - doc_t0)) if a >= 0 else (-1, -1)
            for a, b in span_ranges
        ]
        self.clause_rel_ranges = [
            (max(0, a - doc_t0), max(0, min(doc_t1, b) - doc_t0)) if a >= 0 else (-1, -1)
            for a, b in clause_ranges
        ]
        self.head_scores_span = [None] * self.n_layers
        self.head_scores_clause = [None] * self.n_layers
        self.pol_ctx_span = {}
        self.pol_ctx_clause = {}

    def _pool_units(
        self,
        A_doc: torch.Tensor,         # [H, N_pol, N_doc] float32
        h_pol: torch.Tensor | None,  # [N_pol, D] float32 (only on probe layers)
        rel_ranges: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        H, N_pol, N_doc = A_doc.shape
        U = len(rel_ranges)
        if U == 0:
            return (
                torch.empty((0, H, 3), dtype=torch.float16, device="cpu"),
                torch.empty((0, h_pol.shape[-1]), dtype=torch.float16, device="cpu") if h_pol is not None else None,
            )

        # Build sparse/dense indicator matrix M of shape [N_doc, U] and inverse length vector
        M = torch.zeros((N_doc, U), dtype=torch.float32, device=A_doc.device)
        inv_len = torch.ones((U,), dtype=torch.float32, device=A_doc.device)
        for ui, (a, b) in enumerate(rel_ranges):
            if 0 <= a < b <= N_doc:
                M[a:b, ui] = 1.0
                inv_len[ui] = 1.0 / float(b - a)

        # mass: [H, N_pol, U] = sum_{k in u} A_doc[h, q, k]
        mass = torch.matmul(A_doc, M)  # single BLAS gemm!
        max_pol_sum = mass.max(dim=1).values.transpose(0, 1)            # [U, H]
        last_tok_sum = mass[:, -1, :].transpose(0, 1)                   # [U, H]
        mean_pol_mean = (mass.mean(dim=1).transpose(0, 1)) * inv_len[:, None]  # [U, H]

        scores = torch.stack([max_pol_sum, last_tok_sum, mean_pol_mean], dim=-1).to(torch.float16).cpu()  # [U, H, 3]

        pol_ctx = None
        if h_pol is not None:
            # Mean across heads -> [N_pol, U], normalize over policy tokens -> [U, N_pol] @ [N_pol, D]
            w = mass.mean(dim=0).transpose(0, 1)  # [U, N_pol]
            w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
            pol_ctx = torch.matmul(w_norm, h_pol).to(torch.float16).cpu()  # [U, D]

        return scores, pol_ctx

    def _make_hook(self, l_idx: int):
        def pre_hook(module, args, kwargs):
            h_all = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if h_all is None or pos_emb is None:
                return
            bsz, N, D = h_all.shape
            ps = self.pol_tok_start
            ds, de = self.doc_tok_start, self.doc_tok_end
            if ps >= N or de <= ds:
                return
            N_pol = N - ps
            h_pol_in = h_all[:, ps:, :]  # [1, N_pol, D]

            # Project Q ONLY on policy tokens, K on all tokens
            q = module.q_proj(h_pol_in).view(1, N_pol, self.n_heads, self.head_dim)
            if getattr(module, "q_norm", None) is not None:
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # [1, H, N_pol, Dh]

            k = module.k_proj(h_all).view(1, N, self.n_kv_heads, self.head_dim)
            if getattr(module, "k_norm", None) is not None:
                k = module.k_norm(k)
            k = k.transpose(1, 2)  # [1, H_kv, N, Dh]

            cos, sin = pos_emb
            if cos.ndim == 2:
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)
            cos_pol = cos[:, ps:, :].unsqueeze(1)
            sin_pol = sin[:, ps:, :].unsqueeze(1)
            q = (q * cos_pol) + (rotate_half(q) * sin_pol)
            k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))

            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)

            scale = float(getattr(module, "scaling", 1.0 / math.sqrt(self.head_dim)))
            # Rectangular Q_pol @ K_all^T: [H, N_pol, N]
            logits = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * scale

            # Causal mask for policy tokens attending strictly to <= own global position
            q_pos = torch.arange(ps, N, device=logits.device)[:, None]
            k_pos = torch.arange(0, N, device=logits.device)[None, :]
            causal_block = k_pos > q_pos  # [N_pol, N]
            logits.masked_fill_(causal_block.unsqueeze(0), -1e9)

            A = torch.softmax(logits, dim=-1)  # [H, N_pol, N]
            A_doc = A[:, :, ds:de]             # [H, N_pol, N_doc]

            h_pol_ctx = h_pol_in[0].float() if l_idx in self.probe_layers_0idx else None
            sc_sp, ctx_sp = self._pool_units(A_doc, h_pol_ctx, self.span_rel_ranges)
            sc_cl, ctx_cl = self._pool_units(A_doc, h_pol_ctx, self.clause_rel_ranges)

            self.head_scores_span[l_idx] = sc_sp
            self.head_scores_clause[l_idx] = sc_cl
            if l_idx in self.probe_layers_0idx:
                self.pol_ctx_span[l_idx] = ctx_sp
                self.pol_ctx_clause[l_idx] = ctx_cl

            del logits, A, A_doc, q, k
        return pre_hook


def pool_hidden_ranges(hs_stack: torch.Tensor, ranges: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Given hs_stack [K_layers, N, D] float32/fp16, return (mean [U, K, D], last [U, K, D]) FP16 CPU."""
    K, N, D = hs_stack.shape
    U = len(ranges)
    if U == 0:
        e = torch.empty((0, K, D), dtype=torch.float16)
        return e, e.clone()
    means = torch.zeros((U, K, D), dtype=torch.float16)
    lasts = torch.zeros((U, K, D), dtype=torch.float16)
    for i, (a, b) in enumerate(ranges):
        if 0 <= a < b <= N:
            seg = hs_stack[:, a:b, :]
            means[i] = seg.float().mean(dim=1).to(torch.float16).cpu()
            lasts[i] = seg[:, -1, :].to(torch.float16).cpu()
    return means, lasts


def tokenize_with_safe_truncation(
    tok,
    arm: str,
    instruction: str,
    text: str,
    max_tokens: int = 3584,
) -> tuple[torch.Tensor, list[tuple[int, int]], int, int, int, int, str]:
    """Build prompt and truncate document cleanly if prompt exceeds max_tokens, preserving full policy!"""
    # Estimate and trim text chars if needed so policy is NEVER truncated
    cur_text = text
    for _ in range(4):
        if arm == "arm1_res":
            full, pol_c0, pol_c1, doc_c0, doc_c1 = build_prompt_arm1(instruction, cur_text)
        else:
            full, doc_c0, doc_c1, pol_c0, pol_c1 = build_prompt_arm2(instruction, cur_text)
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
        ids = enc["input_ids"]
        if len(ids) <= max_tokens or len(cur_text) < 400:
            return (
                torch.tensor([ids], dtype=torch.long),
                enc["offset_mapping"],
                pol_c0, pol_c1, doc_c0, doc_c1,
                cur_text,
            )
        # Proportionally shorten cur_text
        ratio = (max_tokens - 256) / max(1, len(ids))
        new_len = max(400, int(len(cur_text) * max(0.25, min(0.92, ratio))))
        cur_text = cur_text[:new_len]

    # Final hard fallback
    return (
        torch.tensor([ids[:max_tokens]], dtype=torch.long),
        enc["offset_mapping"][:max_tokens],
        pol_c0, pol_c1, doc_c0, doc_c1,
        cur_text,
    )


def extract_slice(
    model,
    tok,
    backbone_id: str,
    arm: str,
    slice_name: str,
    items: list[dict],
    out_path: Path,
    probe_layers: list[int],
    max_tokens: int = 3584,
):
    device = next(model.parameters()).device
    head_ext = PolicyToDocHeadExtractor(model, probe_layers) if arm == "arm2_head" else None
    if head_ext is not None:
        head_ext.register()

    doc_records = []
    pol_end_list = []

    span_meta = []
    span_mean_list, span_last_list = [], []
    span_head_list, span_pctx_list = [], []

    clause_meta = []
    clause_mean_list, clause_end_list = [], []
    clause_head_list, clause_pctx_list = [], []

    t0 = time.time()
    n_trunc = 0
    for idx, it in enumerate(items):
        input_ids, offsets, pol_c0, pol_c1, doc_c0, doc_c1, used_text = tokenize_with_safe_truncation(
            tok, arm, it["instruction"], it["text"], max_tokens=max_tokens
        )
        if len(used_text) < len(it["text"]):
            n_trunc += 1
        N = input_ids.shape[1]

        # Find exact doc & policy token boundaries
        doc_toks = [ti for ti, (a, b) in enumerate(offsets) if b > a and b > doc_c0 and a < doc_c1]
        pol_toks = [ti for ti, (a, b) in enumerate(offsets) if b > a and b > pol_c0 and a < pol_c1]
        doc_t0, doc_t1 = (doc_toks[0], doc_toks[-1] + 1) if doc_toks else (0, 1)
        pol_t0, pol_t1 = (pol_toks[0], pol_toks[-1] + 1) if pol_toks else (max(0, N - 2), N)

        # Filter spans & clauses that fit inside used_text
        valid_spans = [sp for sp in it["spans"] if sp["end"] <= len(used_text)]
        valid_clauses = [
            (cl, lbl)
            for cl, lbl in zip(it["clauses"], it["clause_labels"])
            if cl["end"] <= len(used_text)
        ]

        span_ranges = char_spans_to_token_ranges(offsets, doc_c0, doc_c1, valid_spans)
        clause_ranges = char_spans_to_token_ranges(offsets, doc_c0, doc_c1, [c for c, _ in valid_clauses])

        # Drop any span/clause that mapped to empty token range
        keep_sp = [(sp, rg) for sp, rg in zip(valid_spans, span_ranges) if 0 <= rg[0] < rg[1] <= N]
        keep_cl = [(cl, lbl, rg) for (cl, lbl), rg in zip(valid_clauses, clause_ranges) if 0 <= rg[0] < rg[1] <= N]

        sp_objs = [x[0] for x in keep_sp]
        sp_rgs = [x[1] for x in keep_sp]
        cl_objs = [x[0] for x in keep_cl]
        cl_lbls = [x[1] for x in keep_cl]
        cl_rgs = [x[2] for x in keep_cl]

        if head_ext is not None:
            head_ext.reset_pass(doc_t0, doc_t1, pol_t0, sp_rgs, cl_rgs)

        with torch.no_grad():
            out = model(
                input_ids=input_ids.to(device),
                output_hidden_states=True,
                output_attentions=False,
                use_cache=False,
            )
            hs = out.hidden_states  # tuple of (n_layers + 1) tensors of [1, N, D]
            hs_sel = torch.stack([hs[l][0] for l in probe_layers], dim=0)  # [6, N, D] on GPU

            # Policy-end (Arm 1) or Decision-end (Arm 2) token residual
            end_tok = (pol_t1 - 1) if arm == "arm1_res" else (N - 1)
            end_tok = max(0, min(N - 1, end_tok))
            pol_end_list.append(hs_sel[:, end_tok, :].to(torch.float16).cpu())

            sp_m, sp_l = pool_hidden_ranges(hs_sel, sp_rgs)
            cl_m, cl_e = pool_hidden_ranges(hs_sel, cl_rgs)

            del out, hs, hs_sel

        if sp_objs:
            span_mean_list.append(sp_m)
            span_last_list.append(sp_l)
            for sp in sp_objs:
                span_meta.append({
                    "id": it["id"], "doc_id": it["doc_id"],
                    "start": sp["start"], "end": sp["end"], "surface": sp["surface"],
                    "label": int(sp["label"]), "attr": sp.get("attr", ""), "is_bg": bool(sp.get("is_bg", False)),
                })
            if head_ext is not None:
                # Stack [L, U, H, 3] -> [U, L, H, 3]
                hs_sp = torch.stack(head_ext.head_scores_span, dim=1)  # [U, L, H, 3]
                span_head_list.append(hs_sp)
                pc_sp = torch.stack([head_ext.pol_ctx_span[l - 1] for l in probe_layers], dim=1)  # [U, 6, D]
                span_pctx_list.append(pc_sp)

        if cl_objs:
            clause_mean_list.append(cl_m)
            clause_end_list.append(cl_e)
            for ci, (cl, lbl) in enumerate(zip(cl_objs, cl_lbls)):
                clause_meta.append({
                    "id": it["id"], "doc_id": it["doc_id"], "clause_idx": ci,
                    "start": cl["start"], "end": cl["end"], "label": int(lbl),
                })
            if head_ext is not None:
                hs_cl = torch.stack(head_ext.head_scores_clause, dim=1)  # [U, L, H, 3]
                clause_head_list.append(hs_cl)
                pc_cl = torch.stack([head_ext.pol_ctx_clause[l - 1] for l in probe_layers], dim=1)  # [U, 6, D]
                clause_pctx_list.append(pc_cl)

        doc_records.append({
            "id": it["id"], "doc_id": it["doc_id"],
            "n_tokens": N, "n_spans": len(sp_objs), "n_clauses": len(cl_objs),
            "meta": it["meta"],
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            dt = time.time() - t0
            print(
                f"[{backbone_id} {arm} {slice_name}] {idx+1}/{len(items)} docs "
                f"({dt:.1f}s, {dt/(idx+1):.3f}s/doc, spans={len(span_meta)}, clauses={len(clause_meta)})",
                flush=True,
            )

    if head_ext is not None:
        head_ext.remove()

    D = pol_end_list[0].shape[-1] if pol_end_list else 0
    K = len(probe_layers)

    payload = {
        "backbone": backbone_id,
        "arm": arm,
        "slice": slice_name,
        "probe_layers_1idx": probe_layers,
        "n_docs": len(doc_records),
        "n_truncated": n_trunc,
        "elapsed_s": round(time.time() - t0, 2),
        "docs": doc_records,
        "policy_end": torch.stack(pol_end_list, dim=0) if pol_end_list else torch.empty((0, K, D), dtype=torch.float16),
        "span_meta": span_meta,
        "span_mean": torch.cat(span_mean_list, dim=0) if span_mean_list else torch.empty((0, K, D), dtype=torch.float16),
        "span_last": torch.cat(span_last_list, dim=0) if span_last_list else torch.empty((0, K, D), dtype=torch.float16),
        "clause_meta": clause_meta,
        "clause_mean": torch.cat(clause_mean_list, dim=0) if clause_mean_list else torch.empty((0, K, D), dtype=torch.float16),
        "clause_end": torch.cat(clause_end_list, dim=0) if clause_end_list else torch.empty((0, K, D), dtype=torch.float16),
    }
    if arm == "arm2_head":
        payload["span_head_scores"] = torch.cat(span_head_list, dim=0) if span_head_list else torch.empty((0,), dtype=torch.float16)
        payload["span_pol_ctx"] = torch.cat(span_pctx_list, dim=0) if span_pctx_list else torch.empty((0, K, D), dtype=torch.float16)
        payload["clause_head_scores"] = torch.cat(clause_head_list, dim=0) if clause_head_list else torch.empty((0,), dtype=torch.float16)
        payload["clause_pol_ctx"] = torch.cat(clause_pctx_list, dim=0) if clause_pctx_list else torch.empty((0, K, D), dtype=torch.float16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    mb = out_path.stat().st_size / (1024 ** 2)
    print(f"SAVED {out_path.name} ({mb:.1f} MB) in {payload['elapsed_s']:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["B1", "B2", "B3"])
    ap.add_argument("--arms", default="arm1_res,arm2_head")
    ap.add_argument("--slices", default=",".join(DEFAULT_SLICES))
    ap.add_argument("--prep-dir", type=Path, default=WS / "data" / "w15" / "prepared")
    ap.add_argument("--raw-dir", type=Path, default=WS / "data" / "w15")
    ap.add_argument("--out-dir", type=Path, default=WS / "runs" / "w16" / "reps")
    ap.add_argument("--max-tokens", type=int, default=3584)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    spec = BACKBONE_SPECS[a.backbone]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    slices = [x.strip() for x in a.slices.split(",") if x.strip()]

    # Check if all target files already exist
    todo_jobs = []
    for arm in arms:
        for sl in slices:
            fp = a.out_dir / f"{a.backbone}__{arm}__{sl}.pt"
            if a.overwrite or not fp.exists():
                todo_jobs.append((arm, sl, fp))
    if not todo_jobs:
        print(f"W16_EXTRACT_{a.backbone}_ALREADY_DONE", flush=True)
        return

    print(f"Loading {a.backbone} ({spec['name']}) from {spec['dir']}...", flush=True)
    tok = AutoTokenizer.from_pretrained(spec["dir"], use_fast=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["dir"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to("cuda")
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    probe_layers = relative_probe_layers(n_layers)
    print(f"Loaded {a.backbone}: n_layers={n_layers}, probe_layers_1idx={probe_layers}", flush=True)

    # Cache loaded slice items so arm1 & arm2 reuse exact same samples
    slice_cache: dict[str, list[dict]] = {}
    for arm, sl, fp in todo_jobs:
        if sl not in slice_cache:
            slice_cache[sl] = load_slice_items(sl, a.prep_dir, a.raw_dir, ROOT, limit=a.limit)
        extract_slice(model, tok, a.backbone, arm, sl, slice_cache[sl], fp, probe_layers, max_tokens=a.max_tokens)

    print(f"W16_EXTRACT_{a.backbone}_OK", flush=True)


if __name__ == "__main__":
    main()
