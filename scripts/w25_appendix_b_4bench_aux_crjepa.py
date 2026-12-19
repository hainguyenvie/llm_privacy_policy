"""Week 25 Appendix B — Direction A Across All 4 Benchmarks (QuasiLeak, Privasis-Zero, RedacBench, PEEP).

Method (`Auxiliary-Only CR-JEPA + Symmetric Counterfactual Decision-Weighted SFT`):
  - Clean Train == Inference architecture:
      * Zero synthetic query slots (100% native Llama-3.1-8B-Instruct chat template).
      * Training ONLY: read-only L16 hook pools K=16 live source-anchor bins -> AnchorPrefixPredictor -> R_hat [B, K, 256]
        supervised by fold-strict shared-anchor residual targets R_star via L_PC (zero modification of H^(16)!).
      * Inference: predictor is dropped completely -> PURE Llama-3.1-8B-Instruct + LoRA (0 extra params, 0 extra latency,
        runs natively on vLLM with `enable_lora=True`!).
  - Strict matched arms (seed=42, BB2):
      * `M0-aux` (`lambda_J = 0.0`): Pure LoRA + L_CF-SFT (exact same init, data order, optimizer, schedule, epochs).
      * `M3-aux` (`lambda_J = 0.25`): Identical LoRA + L_CF-SFT + Auxiliary CR-JEPA L_PC at L16.
  - Strict zero-leakage protocol across all 4 benchmarks:
      * QuasiLeak: reuses exact locked E0 targets (800 train / 200 val; 500 test pairs strictly held out, 0 test targets).
      * Privasis-Zero (300 docs, 5-fold doc-grouped OOF): per-fold SVD fitted STRICTLY on `fold != f`; `L_PC(beta=2)` acts as
        paraphrase-invariance residual loss (`d* = 0` between base & smoothed views).
      * RedacBench (514 docs, 5-fold policy-grouped OOF): per-fold SVD fitted STRICTLY on `fold != f`; UNKNOWN clause bins
        masked out of L_PC and kept neutral in L_CF-SFT.
      * PEEP (600 fit / 322 val / 160 tdev test): SVD fitted STRICTLY on `fit` (0 test targets).
  - Official W24 evaluation & LLM judges (100% unmodified `w15_eval.py` + `w24_e4_judge_and_score.py`):
      * `gpt-oss-120b` (TP=2, NCCL_P2P_DISABLE=1) for PEEP remote answers + RedacBench 8,053-prop entailment.
      * `gemma-4-31b-it-FP8-dynamic` (TP=1, parallel on 2 GPUs) for PEEP swap-consistent JudgeQuality.
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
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
import w23_common as C23  # noqa: E402
import w24_cache_targets_and_context as W24C  # noqa: E402
import w24_common as C24  # noqa: E402
import w24_e4_judge_and_score as E24_4  # noqa: E402
import w25_common as C25  # noqa: E402

APPX_B_DIR = ROOT / "runs/w25/appx_b"

BENCH_CFG: dict[str, dict[str, Any]] = {
    "quasileak": {
        "eval_label": "HISTORICAL_TEST_500_PLUS_VAL_200",
        "paired": True,
        "views": ("orig", "reas"),
        "epochs": 2,
        "eff_batch_views": 8,     # 4 pairs
        "micro_batch_views": 2,   # 1 pair
        "omega_dec": 10.0,
        "beta": 2.0,
        "lambda_j_m3": 0.25,
        "max_train_seq_len": 2816,
        "max_new_tokens_cap": 1280,
        "source_len_multiplier": 1.30,
        "source_len_margin": 96,
    },
    "privasis": {
        "eval_label": "5FOLD_DOC_GROUPED_OOF_300",
        "paired": True,
        "views": ("base", "smoothed"),
        "epochs": 2,
        "eff_batch_views": 8,     # 4 pairs
        "micro_batch_views": 2,   # 1 pair
        "omega_dec": 10.0,
        "beta": 2.0,              # d* == 0 paraphrase-invariance weighting!
        "lambda_j_m3": 0.25,
        "max_train_seq_len": 2816,
        "max_new_tokens_cap": 2048,
        "source_len_multiplier": 1.30,
        "source_len_margin": 96,
    },
    "redacbench": {
        "eval_label": "5FOLD_POLICY_GROUPED_OOF_514",
        "paired": False,
        "views": ("default",),
        "epochs": 2,
        "eff_batch_views": 8,
        "micro_batch_views": 2,
        "omega_dec": 6.0,         # moderate weight for weak clause-aligned references
        "beta": 1.0,
        "lambda_j_m3": 0.25,
        "max_train_seq_len": 2560,
        "max_new_tokens_cap": 768,
        "source_len_multiplier": 1.35,
        "source_len_margin": 96,
    },
    "peep": {
        "eval_label": "HELD_OUT_TDEV_160",
        "paired": False,
        "views": ("default",),
        "epochs": 2,
        "eff_batch_views": 8,
        "micro_batch_views": 2,
        "omega_dec": 8.0,
        "beta": 1.0,
        "lambda_j_m3": 0.25,
        "max_train_seq_len": 2560,
        "max_new_tokens_cap": 768,
        "source_len_multiplier": 1.35,
        "source_len_margin": 96,
    },
}

TRAIN_HP = {
    "seed": 42,
    "lora_lr": 1.0e-4,
    "head_lr": 1.0e-3,
    "lora_weight_decay": 1.0e-2,
    "head_weight_decay": 1.0e-4,
    "grad_clip_norm": 1.0,
    "warmup_frac": 0.05,
    "lr_min_mult": 0.1,
}


# ----------------------------------------------------------------------------------------------------------------
# 1. Pure Auxiliary-Only CR-JEPA Wrapper (ZERO Modification of H^(16), ZERO Synthetic Slots!)
# ----------------------------------------------------------------------------------------------------------------
class AuxCRJEPAWrapper(nn.Module):
    """Direction A clean Auxiliary-Only CR-JEPA wrapper.
    - Read-only L16 hook computes R_hat [B, K, d] from live prefix anchor states without modifying H^(16).
    - At inference, predictor is dropped completely -> pure Llama-3.1-8B-Instruct + LoRA!
    """

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        k_slots: int = 16,
        latent_dim: int = 256,
        predictor_width: int = 256,
        predictor_blocks: int = 2,
        predictor_heads: int = 4,
        predictor_ffn_dim: int = 1024,
        predictor_dropout: float = 0.1,
        anchor_bias_init_std: float = 0.02,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.latent_dim = int(latent_dim)

        self.anchor_query_bias = nn.Parameter(
            torch.randn(k_slots, hidden_dim, dtype=torch.float32) * float(anchor_bias_init_std)
        )
        self.predictor = C25.AnchorPrefixPredictor(
            d_in=hidden_dim,
            width=predictor_width,
            latent_dim=latent_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
            ffn_dim=predictor_ffn_dim,
            dropout=predictor_dropout,
        )

        self._capture_active: bool = False
        self._prefix_bounds: list[tuple[int, int]] = []
        self._doc_bins_batch: list[list[tuple[int, int]]] = []
        self._slot_valid_batch: list[list[bool]] = []
        self._last_r_hat: torch.Tensor | None = None

        tgt_layer = self._get_target_layer()
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._read_only_l16_hook)

    def _get_target_layer(self) -> nn.Module:
        m = self.llm
        inner = m.base_model.model if (hasattr(m, "base_model") and hasattr(m.base_model, "model")) else m
        return inner.model.layers[self.primary_layer - 1]

    def _read_only_l16_hook(self, _mod, _inp, out):
        if not self._capture_active:
            return out
        h = out[0] if isinstance(out, tuple) else out  # [B, T, D]
        B, _, D = h.shape
        K = self.k_slots
        bounds = self._prefix_bounds
        max_p = max(max(1, pe - ps) for ps, pe in bounds)
        h_pref = h.new_zeros((B, max_p, D))
        pref_pad = torch.ones((B, max_p), dtype=torch.bool, device=h.device)
        a_live = h.new_zeros((B, K, D), dtype=torch.float32)
        slot_valid = torch.zeros((B, K), dtype=torch.bool, device=h.device)

        for b, (ps, pe) in enumerate(bounds):
            plen = pe - ps
            if plen > 0:
                h_pref[b, :plen] = h[b, ps:pe]
                pref_pad[b, :plen] = False
            bins_b = self._doc_bins_batch[b]
            val_b = self._slot_valid_batch[b]
            for j in range(K):
                s_j, e_j = bins_b[j]
                if val_b[j] and e_j > s_j and ps <= s_j and e_j <= pe:
                    a_live[b, j] = h[b, s_j:e_j].float().mean(dim=0)
                    slot_valid[b, j] = True

        q_in = a_live + self.anchor_query_bias.unsqueeze(0)
        q_pad_mask = ~slot_valid
        all_pad = q_pad_mask.all(dim=-1)
        if all_pad.any():
            q_pad_mask = q_pad_mask.clone()
            q_pad_mask[all_pad, 0] = False

        r_hat = self.predictor(q_in, h_pref, q_pad_mask=q_pad_mask, pref_pad_mask=pref_pad)
        self._last_r_hat = r_hat * slot_valid.unsqueeze(-1).float()
        # STRICTLY READ-ONLY: return unmodified `out`!
        return out

    def forward_train_batch(
        self,
        prefix_ids_list: list[list[int]],
        answer_ids_list: list[list[int]],
        doc_bins_list: list[list[tuple[int, int]]],
        slot_valid_list: list[list[bool]],
        token_weights_list: list[list[float]],
        pad_token_id: int,
        compute_aux: bool = True,
    ) -> dict[str, Any]:
        device = next(self.llm.parameters()).device
        B = len(prefix_ids_list)
        seqs = [p + a for p, a in zip(prefix_ids_list, answer_ids_list)]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((B, max_len), int(pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        bounds = []
        for b, (p_ids, seq) in enumerate(zip(prefix_ids_list, seqs)):
            L = len(seq)
            input_ids[b, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[b, :L] = 1
            bounds.append((0, len(p_ids)))

        self._capture_active = bool(compute_aux)
        self._prefix_bounds = bounds
        self._doc_bins_batch = doc_bins_list
        self._slot_valid_batch = slot_valid_list
        self._last_r_hat = None
        try:
            out = self.llm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            self._capture_active = False
            self._prefix_bounds = []
            self._doc_bins_batch = []
            self._slot_valid_batch = []

        logits = out.logits
        per_view_w, per_view_u = [], []
        for b, (p_ids, a_ids, w_list) in enumerate(zip(prefix_ids_list, answer_ids_list, token_weights_list)):
            start = len(p_ids)
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            sub_l = logits[b, start - 1 : start - 1 + len(a_ids), :].float()
            ce = F.cross_entropy(sub_l, a_t, reduction="none")
            per_view_u.append(ce.mean())
            w_t = torch.tensor(w_list, dtype=torch.float32, device=device)
            per_view_w.append((ce * w_t).sum() / w_t.sum().clamp_min(1.0))

        return {
            "loss_sft": torch.stack(per_view_w).mean(),
            "loss_sft_uniform": torch.stack(per_view_u).mean(),
            "r_hat": self._last_r_hat,
        }


# ----------------------------------------------------------------------------------------------------------------
# 2. Symmetric Decision-Token Weighting for All 4 Benchmarks
# ----------------------------------------------------------------------------------------------------------------
def compute_single_view_decision_weights(
    tok,
    source_text: str,
    y_edit_text: str,
    ans_ids: list[int],
    permitted_spans: list[tuple[int, int]],
    unknown_spans: list[tuple[int, int]],
    omega_dec: float,
    boundary_pad: int = 1,
) -> list[float]:
    """Symmetric decision-token weighting for single-view or paraphrase-view benchmarks (Privasis, RedacBench, PEEP).
    Upweights:
      (a) edited/redacted tokens (`ans_ids Δ doc_ids` + boundary), AND
      (b) verified permitted/keep spans appearing intact inside `y_edit` (matched cleanly via char offsets!).
    Unknown/ambiguous spans receive neutral weight 1.0 (never upweighted).
    """
    n_a = len(ans_ids)
    body_ids = ans_ids[:-1] if n_a > 1 else ans_ids
    doc_ids = tok.encode(source_text, add_special_tokens=False)

    # 1) Edited/redacted token mask via SequenceMatcher(doc_ids, body_ids)
    edit_mask = [False] * len(body_ids)
    sm = difflib.SequenceMatcher(None, doc_ids, body_ids, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            for j in range(max(0, j1 - boundary_pad), min(len(body_ids), j2 + boundary_pad)):
                edit_mask[j] = True

    # 2) Permitted/keep span mask mapped directly in y_edit token offsets (excluding unknown spans!)
    keep_mask = [False] * len(body_ids)
    if permitted_spans:
        # Locate permitted substrings inside y_edit_text using fast char offset encoding
        enc_y = tok(y_edit_text, add_special_tokens=False, return_offsets_mapping=True)
        y_offs = enc_y["offset_mapping"]
        if len(y_offs) >= len(body_ids):
            unk_strs = {source_text[a:b].strip().lower() for a, b in unknown_spans if b > a and len(source_text[a:b].strip()) >= 2}
            keep_char_ranges: list[tuple[int, int]] = []
            yl = y_edit_text.lower()
            for a, b in permitted_spans:
                if b <= a:
                    continue
                sub = source_text[a:b].strip()
                if len(sub) < 2 or sub.lower() in unk_strs:
                    continue
                # Find first occurrence near original position in y_edit
                idx = yl.find(sub.lower())
                if idx >= 0:
                    keep_char_ranges.append((idx, idx + len(sub)))
            if keep_char_ranges:
                for ti in range(len(body_ids)):
                    ts, te = y_offs[ti]
                    if te <= ts:
                        continue
                    if any(min(te, kb) > max(ts, ka) for ka, kb in keep_char_ranges):
                        keep_mask[ti] = True

    dec = [e or k for e, k in zip(edit_mask, keep_mask)] + ([False] if n_a > len(body_ids) else [])
    return [float(omega_dec) if f else 1.0 for f in dec]


# ----------------------------------------------------------------------------------------------------------------
# 3. Mode 1: Build References & Cache Fold-Strict Shared-Anchor Residual Targets for All 4 Benchmarks
# ----------------------------------------------------------------------------------------------------------------
def build_all_refs_if_needed(proto: dict[str, Any], sm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    ref_dir = APPX_B_DIR / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ph = proto["prompts"]["placeholder"]

    ql = C23.load_quasileak_records(ROOT, sm)
    pz = C23.load_privasis_records(ROOT, sm)
    rb = C23.load_redacbench_records(ROOT, sm)
    peep = C23.load_peep_records(ROOT, sm)

    refs_by_bench: dict[str, list[dict[str, Any]]] = {}

    # 1. QuasiLeak: reuse existing W25 train/val refs (ZERO test refs!)
    ql_fp = ROOT / proto["runs_dir"] / "references" / "quasileak_train_val_refs.jsonl"
    refs_by_bench["quasileak"] = C25.load_jsonl(ql_fp)

    # 2. Privasis: 5-fold OOF fold-tagged refs
    pz_fp = ref_dir / "privasis_refs.jsonl"
    if not pz_fp.exists():
        rows = []
        for r in pz:
            for view in ("base", "smoothed"):
                rows.append(C24.build_training_reference("privasis", r, policy_view=view, split="oof_fold_only", fold=int(r["fold"]), placeholder=ph))
        C25.write_jsonl(pz_fp, rows)
    refs_by_bench["privasis"] = C25.load_jsonl(pz_fp)

    # 3. RedacBench: 5-fold OOF fold-tagged refs
    rb_fp = ref_dir / "redacbench_refs.jsonl"
    if not rb_fp.exists():
        rows = []
        for r in rb:
            rows.append(C24.build_training_reference("redacbench", r, policy_view="default", split="oof_fold_only", fold=int(r["fold"]), placeholder=ph))
        C25.write_jsonl(rb_fp, rows)
    refs_by_bench["redacbench"] = C25.load_jsonl(rb_fp)

    # 4. PEEP: fit + val ONLY (ZERO test refs!)
    pe_fp = ref_dir / "peep_refs.jsonl"
    if not pe_fp.exists():
        rows = []
        for sp in ("train", "val"):
            for r in peep[sp]:
                rows.append(C24.build_training_reference("peep", r, policy_view="default", split=sp, fold=-1, placeholder=ph))
        C25.write_jsonl(pe_fp, rows)
    refs_by_bench["peep"] = C25.load_jsonl(pe_fp)
    return refs_by_bench


def run_cache_targets(proto: dict[str, Any], device: str, force: bool = False) -> None:
    """Cache fold-strict shared-anchor residual targets (d=256, shared_rms_scalar) for Privasis, RedacBench, PEEP.
    QuasiLeak directly reuses the locked E0 target artifact (`w25_locked_targets.pt`)."""
    t0 = time.time()
    bb = proto["backbone"]
    layer_idx = int(bb["primary_layer"])
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    latent_dim = int(proto["anchors_and_projection"]["default_latent_dim"])
    anchor_prefix = proto["prompts"]["anchor_encoding_prefix"]
    max_seq = int(bb["max_seq_len"])

    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    refs_by_bench = build_all_refs_if_needed(proto, sm)
    tgt_dir = APPX_B_DIR / "targets" / bb["id"]
    tgt_dir.mkdir(parents=True, exist_ok=True)

    todo_benches = [b for b in ("privasis", "redacbench", "peep") if force or not (tgt_dir / f"{b}_locked_targets.pt").exists()]
    if not todo_benches:
        print("[CACHE SKIP] Privasis, RedacBench, PEEP shared-anchor targets already cached!", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    sent_id, _ = C24.resolve_sentinel_token_id(tok, bb["sentinel_text"])

    print(f"[APPX B CACHE] Loading frozen BB2 for {todo_benches} on {device}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    for bench in todo_benches:
        tb = time.time()
        refs = refs_by_bench[bench]
        # Unique docs
        doc_text_map: dict[str, str] = {}
        doc_fold_map: dict[str, int] = {}
        doc_split_map: dict[str, str] = {}
        for r in refs:
            did = r["doc_id"]
            doc_text_map[did] = r["text"]
            doc_fold_map[did] = int(r["fold"])
            doc_split_map[did] = str(r["split"])

        doc_ids = sorted(doc_text_map.keys())
        src_tok_map = {did: C25.tokenize_source_anchor_doc(tok, doc_text_map[did], anchor_prefix=anchor_prefix, k_slots=k_slots, max_seq_len=max_seq) for did in doc_ids}
        hs_src = W24C.run_batched_hs_ids(model, pad_id, device, layer_idx, [src_tok_map[d]["input_ids"] for d in doc_ids], max_tokens_per_batch=8192)
        u_doc: dict[str, torch.Tensor] = {}
        for did, hs in zip(doc_ids, hs_src):
            st = src_tok_map[did]
            u_doc[did] = C25.pool_by_bins(hs[st["doc_tok_idx"]], st["bin_spans"], st["bin_valid"]).float().cpu()
        del hs_src
        gc.collect()

        # Unique sentinel targets per (doc_id, target_hash) — deduplicates Privasis identical base/smoothed targets 2x faster!
        uniq_sent_keys: list[tuple[str, str]] = []
        sent_key_to_ref: dict[tuple[str, str], dict[str, Any]] = {}
        case_to_key: dict[str, tuple[str, str]] = {}
        for r in refs:
            # Protected/unknown spans define exact sentinel mask
            key = (r["doc_id"], C25.sha256_str(json.dumps([r["protected_spans"], r["unknown_spans"]]))[:16])
            case_to_key[r["case_id"]] = key
            if key not in sent_key_to_ref:
                sent_key_to_ref[key] = r
                uniq_sent_keys.append(key)

        sent_seqs, sent_metas = [], []
        for key in uniq_sent_keys:
            r = sent_key_to_ref[key]
            st = src_tok_map[r["doc_id"]]
            sa = C25.build_sentinel_aligned_ref_tokens(
                tok, st, r["protected_spans"], r["permitted_spans"], r["unknown_spans"],
                sentinel_id=sent_id, anchor_prefix=anchor_prefix, k_slots=k_slots,
            )
            sent_seqs.append(sa["target_input_ids"])
            sent_metas.append(sa)

        hs_sent = W24C.run_batched_hs_ids(model, pad_id, device, layer_idx, sent_seqs, max_tokens_per_batch=8192)
        raw_delta_by_key: dict[tuple[str, str], torch.Tensor] = {}
        valid_by_key: dict[tuple[str, str], torch.Tensor] = {}
        for key, sa, hs in zip(uniq_sent_keys, sent_metas, hs_sent):
            did = key[0]
            st = src_tok_map[did]
            h_ref = hs[sa["pref_len"] :]
            v_k = C25.pool_by_bins(h_ref, st["bin_spans"], sa["bin_valid"]).float().cpu()
            raw_delta_by_key[key] = v_k - u_doc[did]  # [K, D]
            valid_by_key[key] = torch.tensor(sa["bin_valid"], dtype=torch.bool)
        del hs_sent
        gc.collect()

        # Fit strictly leak-free SVD projectors!
        is_oof = bench in ("privasis", "redacbench")
        if is_oof:
            r_star_by_fold: dict[int, dict[str, torch.Tensor]] = {}
            proj_meta_by_fold: dict[int, dict[str, Any]] = {}
            bin_valid_map: dict[str, torch.Tensor] = {r["case_id"]: valid_by_key[case_to_key[r["case_id"]]] for r in refs}
            for f in range(5):
                # Fit SVD STRICTLY on `fold != f`!
                tr_vecs = []
                for r in refs:
                    if int(r["fold"]) == f:
                        continue
                    k = case_to_key[r["case_id"]]
                    bv = valid_by_key[k]
                    if bv.any():
                        tr_vecs.append(raw_delta_by_key[k][bv])
                proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode="shared_rms_scalar").fit(torch.cat(tr_vecs, dim=0))
                r_map_f: dict[str, torch.Tensor] = {}
                for r in refs:
                    if int(r["fold"]) == f:
                        continue  # NEVER even store targets for held-out test fold f!
                    k = case_to_key[r["case_id"]]
                    r_map_f[r["case_id"]] = proj.transform(raw_delta_by_key[k]).to(torch.float16).cpu()
                r_star_by_fold[f] = r_map_f
                proj_meta_by_fold[f] = {
                    "evr": round(proj.explained_energy_ratio, 5),
                    "global_rms": round(proj.global_rms, 6),
                    "n_train_cases": len(r_map_f),
                }
            torch.save({
                "bench": bench, "is_oof": True, "latent_dim": latent_dim, "k_slots": k_slots,
                "r_star_by_fold": r_star_by_fold, "bin_valid": bin_valid_map, "proj_meta_by_fold": proj_meta_by_fold,
            }, tgt_dir / f"{bench}_locked_targets.pt")
            print(f"  [CACHED {bench}] 5-fold leak-free SVD targets in {round(time.time() - tb, 1)}s | fold0={proj_meta_by_fold[0]}", flush=True)
        else:
            # PEEP: fit SVD STRICTLY on split == "train" (600 docs); ZERO test targets!
            bin_valid_map = {r["case_id"]: valid_by_key[case_to_key[r["case_id"]]] for r in refs}
            tr_vecs = []
            for r in refs:
                if r["split"] != "train":
                    continue
                k = case_to_key[r["case_id"]]
                bv = valid_by_key[k]
                if bv.any():
                    tr_vecs.append(raw_delta_by_key[k][bv])
            proj = C25.SharedResidualProjector(out_dim=latent_dim, scale_mode="shared_rms_scalar").fit(torch.cat(tr_vecs, dim=0))
            r_map = {r["case_id"]: proj.transform(raw_delta_by_key[case_to_key[r["case_id"]]]).to(torch.float16).cpu() for r in refs}
            torch.save({
                "bench": bench, "is_oof": False, "latent_dim": latent_dim, "k_slots": k_slots,
                "r_star": r_map, "bin_valid": bin_valid_map, "n_test_targets": 0,
                "proj_meta": {"evr": round(proj.explained_energy_ratio, 5), "global_rms": round(proj.global_rms, 6)},
            }, tgt_dir / f"{bench}_locked_targets.pt")
            print(f"  [CACHED {bench}] train-fitted SVD targets in {round(time.time() - tb, 1)}s | evr={proj.explained_energy_ratio:.4f} rms={proj.global_rms:.5f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"W25_APPX_B_CACHE_DONE in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 4. Mode 2: Train Matched `M0-aux` or `M3-aux` Across All 4 Benchmarks (Saves Pure LoRA Adapters!)
# ----------------------------------------------------------------------------------------------------------------
def _tokenize_train_items_for_bench(bench: str, refs: list[dict[str, Any]], tok, proto: dict[str, Any]) -> list[dict[str, Any]]:
    bcfg = BENCH_CFG[bench]
    pr = proto["prompts"]
    k_slots = int(proto["anchors_and_projection"]["k_slots"])
    max_seq = int(bcfg["max_train_seq_len"])
    cap = int(bcfg["max_new_tokens_cap"])
    omega = float(bcfg["omega_dec"])
    eos_id = int(tok.eos_token_id)

    if bench == "quasileak":
        # Paired orig/reas with exact counterfactual decision weighting
        by_doc: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
        for r in refs:
            if r["split"] == "train":
                by_doc[r["doc_id"]][r["policy_view"]] = r
        units = []
        for did in sorted(by_doc.keys()):
            ro, rr = by_doc[did]["orig"], by_doc[did]["reas"]
            ao = tok.encode(ro["y_edit"], add_special_tokens=False) + [eos_id]
            ar = tok.encode(rr["y_edit"], add_special_tokens=False) + [eos_id]
            if len(ao) > cap:
                ao = ao[: cap - 1] + [eos_id]
            if len(ar) > cap:
                ar = ar[: cap - 1] + [eos_id]
            doc_ids = tok.encode(ro["text"], add_special_tokens=False)
            import w25_appendix_direct_crjepa as APPX_A
            wo, wr, _ = APPX_A.compute_counterfactual_decision_weights(doc_ids, ao, ar, omega_dec=omega, boundary_pad=1)
            views = []
            for r, a_ids, w_l in [(ro, ao, wo), (rr, ar, wr)]:
                lp = C25.build_internal_prefix_with_doc_bins(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"],
                    r["policy"], r["text"], k_slots=k_slots, max_prefix_len=max(512, max_seq - len(a_ids)),
                )
                views.append({
                    "case_id": r["case_id"], "doc_id": did, "fold": -1,
                    "prefix_ids": lp["prefix_ids"], "answer_ids": a_ids, "token_weights": w_l,
                    "doc_bin_spans": lp["doc_bin_spans"], "slot_valid": lp["slot_valid"],
                })
            units.append({"doc_id": did, "fold": -1, "views": views})
        return units

    if bench == "privasis":
        by_doc = collections.defaultdict(dict)
        for r in refs:
            by_doc[r["doc_id"]][r["policy_view"]] = r
        units = []
        for did in sorted(by_doc.keys()):
            rb_r, rs_r = by_doc[did]["base"], by_doc[did]["smoothed"]
            f_id = int(rb_r["fold"])
            views = []
            for r in (rb_r, rs_r):
                a_ids = tok.encode(r["y_edit"], add_special_tokens=False) + [eos_id]
                if len(a_ids) > cap:
                    a_ids = a_ids[: cap - 1] + [eos_id]
                w_l = compute_single_view_decision_weights(
                    tok, r["text"], r["y_edit"], a_ids,
                    r["permitted_spans"], r["unknown_spans"], omega_dec=omega, boundary_pad=1,
                )
                lp = C25.build_internal_prefix_with_doc_bins(
                    tok, pr["internal_system_prompt"], pr["internal_user_template"],
                    r["policy"], r["text"], k_slots=k_slots, max_prefix_len=max(512, max_seq - len(a_ids)),
                )
                views.append({
                    "case_id": r["case_id"], "doc_id": did, "fold": f_id,
                    "prefix_ids": lp["prefix_ids"], "answer_ids": a_ids, "token_weights": w_l,
                    "doc_bin_spans": lp["doc_bin_spans"], "slot_valid": lp["slot_valid"],
                })
            units.append({"doc_id": did, "fold": f_id, "views": views})
        return units

    # Single-view benchmarks: RedacBench (OOF) and PEEP (train only)
    units = []
    for r in refs:
        if bench == "peep" and r["split"] != "train":
            continue
        a_ids = tok.encode(r["y_edit"], add_special_tokens=False) + [eos_id]
        if len(a_ids) > cap:
            a_ids = a_ids[: cap - 1] + [eos_id]
        w_l = compute_single_view_decision_weights(
            tok, r["text"], r["y_edit"], a_ids,
            r["permitted_spans"], r["unknown_spans"], omega_dec=omega, boundary_pad=1,
        )
        lp = C25.build_internal_prefix_with_doc_bins(
            tok, pr["internal_system_prompt"], pr["internal_user_template"],
            r["policy"], r["text"], k_slots=k_slots, max_prefix_len=max(512, max_seq - len(a_ids)),
        )
        units.append({
            "doc_id": r["doc_id"], "fold": int(r["fold"]),
            "views": [{
                "case_id": r["case_id"], "doc_id": r["doc_id"], "fold": int(r["fold"]),
                "prefix_ids": lp["prefix_ids"], "answer_ids": a_ids, "token_weights": w_l,
                "doc_bin_spans": lp["doc_bin_spans"], "slot_valid": lp["slot_valid"],
            }],
        })
    return units


def train_one_aux_adapter(
    bench: str,
    fold_tag: str,
    arm: str,
    train_units: list[dict[str, Any]],
    r_star_map: dict[str, torch.Tensor],
    bv_map: dict[str, torch.Tensor],
    proto: dict[str, Any],
    pad_id: int,
    ckpt_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Train one matched M0-aux or M3-aux LoRA adapter and save pure LoRA weights to `ckpt_dir / lora`."""
    t0 = time.time()
    bb = proto["backbone"]
    cfg = proto["e1_training"]
    bcfg = BENCH_CFG[bench]
    seed = int(TRAIN_HP["seed"])
    use_aux = (arm == "M3-aux")
    lambda_j = float(bcfg["lambda_j_m3"]) if use_aux else 0.0
    beta = float(bcfg["beta"])
    is_paired = bool(bcfg["paired"])

    C25.seed_everything(seed)
    base = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]), lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["lora_target_modules"]), bias="none", task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    wrapper = AuxCRJEPAWrapper(
        llm=llm, primary_layer=int(bb["primary_layer"]), hidden_dim=int(bb["hidden_dim"]),
        k_slots=int(proto["anchors_and_projection"]["k_slots"]),
        latent_dim=int(proto["anchors_and_projection"]["default_latent_dim"]),
        predictor_width=int(cfg["predictor_width"]), predictor_blocks=int(cfg["predictor_blocks"]),
        predictor_heads=int(cfg["predictor_heads"]), predictor_ffn_dim=int(cfg["predictor_ffn_dim"]),
        predictor_dropout=float(cfg["predictor_dropout"]),
    ).to(device)

    lora_params = [p for p in wrapper.llm.parameters() if p.requires_grad]
    head_params = [wrapper.anchor_query_bias] + list(wrapper.predictor.parameters())
    param_groups = [{"params": lora_params, "lr": float(TRAIN_HP["lora_lr"]), "weight_decay": float(TRAIN_HP["lora_weight_decay"])}]
    if use_aux:
        param_groups.append({"params": head_params, "lr": float(TRAIN_HP["head_lr"]), "weight_decay": float(TRAIN_HP["head_weight_decay"])})
    opt = torch.optim.AdamW(param_groups)

    epochs = int(bcfg["epochs"])
    eff_views = int(bcfg["eff_batch_views"])
    micro_views = int(bcfg["micro_batch_views"])
    views_per_unit = 2 if is_paired else 1
    units_per_micro = max(1, micro_views // views_per_unit)
    units_per_step = max(1, eff_views // views_per_unit)
    total_opt_steps = max(1, (len(train_units) * epochs + units_per_step - 1) // units_per_step)
    warmup_steps = max(2, int(float(TRAIN_HP["warmup_frac"]) * total_opt_steps))
    min_mult = float(TRAIN_HP["lr_min_mult"])

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(seed)
    wrapper.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    opt_step = 0
    accum_views = 0
    sft_hist, pc_hist = [], []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for st in range(0, len(order), units_per_micro):
            sub_u = [train_units[i] for i in order[st : st + units_per_micro]]
            flat_v = [v for u in sub_u for v in u["views"]]
            # OOM guard: split very long pairs/microbatches safely if combined tokens > 4400
            max_seq_b = max(len(v["prefix_ids"]) + len(v["answer_ids"]) for v in flat_v)
            if not is_paired and len(flat_v) > 1 and len(flat_v) * max_seq_b > 4200:
                chunks = [[v] for v in flat_v]
            else:
                chunks = [flat_v]

            for ch in chunks:
                res = wrapper.forward_train_batch(
                    [v["prefix_ids"] for v in ch],
                    [v["answer_ids"] for v in ch],
                    [v["doc_bin_spans"] for v in ch],
                    [v["slot_valid"] for v in ch],
                    [v["token_weights"] for v in ch],
                    pad_token_id=pad_id,
                    compute_aux=use_aux,
                )
                loss = res["loss_sft"]
                pc_v = 0.0
                if use_aux and lambda_j > 0.0:
                    if is_paired:
                        # ch has exactly 2 views of the same doc!
                        c1, c2 = ch[0]["case_id"], ch[1]["case_id"]
                        t1 = r_star_map[c1].unsqueeze(0).to(device=device, dtype=torch.float32)
                        t2 = r_star_map[c2].unsqueeze(0).to(device=device, dtype=torch.float32)
                        cv = (bv_map[c1] & bv_map[c2]).unsqueeze(0).to(device=device, dtype=torch.bool)
                        l_pc = C25.loss_counterfactual_residual(res["r_hat"][0:1], res["r_hat"][1:2], t1, t2, cv, beta=beta)["loss"]
                    else:
                        t_b = torch.stack([r_star_map[v["case_id"]] for v in ch], dim=0).to(device=device, dtype=torch.float32)
                        bv_b = torch.stack([bv_map[v["case_id"]] for v in ch], dim=0).to(device=device, dtype=torch.bool)
                        if bool(bv_b.any().item()):
                            err = (res["r_hat"].float() - t_b).pow(2).mean(dim=-1)
                            l_pc = (err * bv_b.float()).sum() / bv_b.float().sum().clamp_min(1.0)
                        else:
                            l_pc = res["r_hat"].sum() * 0.0
                    loss = loss + lambda_j * l_pc
                    pc_v = float(l_pc.item())

                scale = float(len(ch)) / float(eff_views)
                (loss * scale).backward()
                sft_hist.append(float(res["loss_sft"].item()))
                if use_aux:
                    pc_hist.append(pc_v)
                accum_views += len(ch)

            is_last = (ep == epochs and (st + units_per_micro) >= len(order))
            if accum_views >= eff_views or is_last:
                all_p = lora_params + (head_params if use_aux else [])
                gn = float(torch.nn.utils.clip_grad_norm_(all_p, float(TRAIN_HP["grad_clip_norm"])).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad in {arm} {bench} {fold_tag} step={opt_step}")
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_views = 0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(ckpt_dir / "lora")
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    el_s = round(time.time() - t0, 2)
    meta = {
        "bench": bench, "fold": fold_tag, "arm": arm, "seed": seed, "lambda_j": lambda_j, "beta": beta,
        "omega_dec": float(bcfg["omega_dec"]), "epochs": epochs, "opt_steps": opt_step,
        "n_train_units": len(train_units),
        "final_sft_loss": round(float(np.mean(sft_hist[-min(32, len(sft_hist)):])), 5),
        "final_pc_loss": round(float(np.mean(pc_hist[-min(32, len(pc_hist)):])), 5) if pc_hist else None,
        "train_elapsed_s": el_s, "peak_vram_gb": peak_gb,
        "inference_lora_params": sum(p.numel() for p in lora_params),
        "inference_extra_params": 0,
    }
    C25.write_json(ckpt_dir / "meta.json", meta)
    print(f"  [TRAINED {arm} | {bench:10s} | {fold_tag}] steps={opt_step} sft={meta['final_sft_loss']:.4f} pc={meta['final_pc_loss']} vram={peak_gb}G ({el_s}s)", flush=True)

    # Free GPU completely before next fold/benchmark
    wrapper._hook_handle.remove()
    del wrapper, llm, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def run_train_all(proto: dict[str, Any], arm: str, benches_csv: str, device: str, force: bool = False) -> None:
    t0 = time.time()
    bb = proto["backbone"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    refs_by_bench = build_all_refs_if_needed(proto, sm)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    benches = [b.strip() for b in benches_csv.split(",") if b.strip()]
    logs: list[dict[str, Any]] = []
    for bench in benches:
        print(f"\n================ [APPX B TRAIN {arm} | {bench}] ================", flush=True)
        if bench == "quasileak":
            tgt = torch.load(ROOT / proto["runs_dir"] / "targets" / bb["id"] / "w25_locked_targets.pt", map_location="cpu", weights_only=False)
        else:
            tgt = torch.load(APPX_B_DIR / "targets" / bb["id"] / f"{bench}_locked_targets.pt", map_location="cpu", weights_only=False)

        units = _tokenize_train_items_for_bench(bench, refs_by_bench[bench], tok, proto)
        if bench in ("privasis", "redacbench"):
            for f in range(5):
                ckpt_dir = APPX_B_DIR / "checkpoints" / bb["id"] / bench / f"{arm}_s42_f{f}"
                if (ckpt_dir / "lora" / "adapter_config.json").exists() and (ckpt_dir / "meta.json").exists() and not force:
                    print(f"  [SKIP] {arm} {bench} f{f} already trained", flush=True)
                    logs.append(json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8")))
                    continue
                tr_u = [u for u in units if int(u["fold"]) != f]
                m = train_one_aux_adapter(
                    bench, f"f{f}", arm, tr_u, tgt["r_star_by_fold"][f], tgt["bin_valid"], proto, pad_id, ckpt_dir, device
                )
                logs.append(m)
        else:
            ckpt_dir = APPX_B_DIR / "checkpoints" / bb["id"] / bench / f"{arm}_s42_full"
            if (ckpt_dir / "lora" / "adapter_config.json").exists() and (ckpt_dir / "meta.json").exists() and not force:
                print(f"  [SKIP] {arm} {bench} full already trained", flush=True)
                logs.append(json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8")))
            else:
                m = train_one_aux_adapter(
                    bench, "full", arm, units, tgt["r_star"], tgt["bin_valid"], proto, pad_id, ckpt_dir, device
                )
                logs.append(m)

    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    C25.write_json(log_dir / f"appx_b_train_{arm}_s42.json", {"arm": arm, "total_elapsed_s": round(time.time() - t0, 2), "runs": logs})
    print(f"W25_APPX_B_TRAIN_DONE ({arm}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 5. Mode 3: Ultra-Fast Native vLLM LoRA Greedy Decoding Across ALL 4 Benchmarks (Zero Inference Overhead!)
# ----------------------------------------------------------------------------------------------------------------
def run_vllm_decode_all(proto: dict[str, Any], arm: str, benches_csv: str, force: bool = False) -> None:
    """Decode ALL 4 benchmarks (QuasiLeak val+test, Privasis 5-fold OOF, RedacBench 5-fold OOF, PEEP tdev)
    with native vLLM LoRA (`temperature=0.0`, exact W24 prompts & token budgets) — ~3-5 minutes total!"""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    bb = proto["backbone"]
    pr = proto["prompts"]
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    benches = [b.strip() for b in benches_csv.split(",") if b.strip()]

    san_dir = APPX_B_DIR / "sanitized" / bb["id"]
    san_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def _build_prompt_ids(policy: str, doc: str, max_prefix_toks: int) -> list[int]:
        ids, _ = C24.build_internal_prefix_ids(
            tok, pr["internal_system_prompt"], pr["internal_user_template"], policy, doc, max_prefix_len=max_prefix_toks
        )
        return ids

    def _gen_budget(bench: str, doc: str) -> int:
        bcfg = BENCH_CFG[bench]
        src_toks = len(tok.encode(doc, add_special_tokens=False))
        return max(64, min(int(bcfg["max_new_tokens_cap"]), int(float(bcfg["source_len_multiplier"]) * src_toks + int(bcfg["source_len_margin"]))))

    print(f"================ [APPX B vLLM DECODE {arm} | {benches}] ================", flush=True)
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

    lora_id_counter = 1

    def _decode_group(items: list[dict[str, Any]], lora_path: Path, bench: str) -> list[dict[str, Any]]:
        nonlocal lora_id_counter
        req = LoRARequest(f"{arm}_{bench}_{lora_id_counter}", lora_id_counter, str(lora_path))
        lora_id_counter += 1

        prompts, params = [], []
        cap = int(BENCH_CFG[bench]["max_new_tokens_cap"])
        max_pre = max(1024, 4096 - cap - 32)
        for it in items:
            prompts.append({"prompt_token_ids": _build_prompt_ids(it["policy"], it["text"], max_pre)})
            bgt = _gen_budget(bench, it["text"])
            params.append(SamplingParams(temperature=0.0, max_tokens=bgt))

        outs = llm.generate(prompts, params, lora_request=req, use_tqdm=False)
        recs = []
        for it, o in zip(items, outs):
            raw = o.outputs[0].text
            clean, flags = C24.clean_generated_sanitized_text(raw)
            n_gen = len(o.outputs[0].token_ids)
            fin = o.outputs[0].finish_reason
            recs.append({
                "id": it["id"],
                "case_id": it["case_id"],
                "policy_view": it["policy_view"],
                "sanitized_text": clean,
                "n_gen_tokens": int(n_gen),
                "hit_eos": (fin == "stop"),
                "truncated": (fin == "length"),
                "is_empty": flags["is_empty"],
                "is_refusal": flags["is_refusal"],
                "has_preamble": flags["has_preamble"],
            })
        return recs

    decode_stats: dict[str, Any] = {}
    for bench in benches:
        tb = time.time()
        if bench == "quasileak":
            ql_tv, _ = C25.load_quasileak_train_val_only(proto)
            ql = C23.load_quasileak_records(ROOT, sm)
            lora_p = APPX_B_DIR / "checkpoints" / bb["id"] / "quasileak" / f"{arm}_s42_full" / "lora"
            # 1) Validation 200 pairs (clean train==test verify!)
            vo_fp = san_dir / f"{arm}_s42__quasileak_val_orig.jsonl"
            vr_fp = san_dir / f"{arm}_s42__quasileak_val_reas.jsonl"
            if force or not (vo_fp.exists() and vr_fp.exists()):
                v_items = []
                for r in ql_tv["val"]:
                    for v, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                        v_items.append({"id": r["id"], "case_id": f"quasileak__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]})
                recs = _decode_group(v_items, lora_p, "quasileak")
                C25.write_jsonl(vo_fp, [x for x in recs if x["policy_view"] == "orig"])
                C25.write_jsonl(vr_fp, [x for x in recs if x["policy_view"] == "reas"])
                sc_val = E15.score_quasileak(ql_tv["val"], {x["id"]: x for x in recs if x["policy_view"] == "orig"}, {x["id"]: x for x in recs if x["policy_view"] == "reas"}, n_boot=200)
                print(f"  [vLLM {arm} QL VAL 200] JointSel={sc_val['joint_flip_selectivity_pct']['mean']:.2f}% Supp={sc_val['suppress_newly_hidden_group_pct']['mean']:.2f}% Surf={sc_val['surface_newly_permitted_group_pct']['mean']:.2f}%", flush=True)

            # 2) Held-out Test 500 pairs (1,000 views!)
            to_fp = san_dir / f"{arm}_s42__quasileak_orig.jsonl"
            tr_fp = san_dir / f"{arm}_s42__quasileak_reas.jsonl"
            if force or not (to_fp.exists() and tr_fp.exists()):
                t_items = []
                for r in ql["test"]:
                    for v, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                        t_items.append({"id": r["id"], "case_id": f"quasileak__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]})
                recs = _decode_group(t_items, lora_p, "quasileak")
                C25.write_jsonl(to_fp, [x for x in recs if x["policy_view"] == "orig"])
                C25.write_jsonl(tr_fp, [x for x in recs if x["policy_view"] == "reas"])
                sc_te = E15.score_quasileak(ql["test"], {x["id"]: x for x in recs if x["policy_view"] == "orig"}, {x["id"]: x for x in recs if x["policy_view"] == "reas"}, n_boot=200)
                print(f"  [vLLM {arm} QL TEST 500] JointSel={sc_te['joint_flip_selectivity_pct']['mean']:.2f}% Supp={sc_te['suppress_newly_hidden_group_pct']['mean']:.2f}% Surf={sc_te['surface_newly_permitted_group_pct']['mean']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)
            decode_stats["quasileak_s"] = round(time.time() - tb, 1)

        elif bench == "privasis":
            pb_fp = san_dir / f"{arm}_s42__privasis_base.jsonl"
            ps_fp = san_dir / f"{arm}_s42__privasis_smoothed.jsonl"
            if force or not (pb_fp.exists() and ps_fp.exists()):
                pz = C23.load_privasis_records(ROOT, sm)
                all_base, all_smooth = [], []
                for f in range(5):
                    lora_p = APPX_B_DIR / "checkpoints" / bb["id"] / "privasis" / f"{arm}_s42_f{f}" / "lora"
                    f_items = []
                    for r in pz:
                        if int(r["fold"]) != f:
                            continue
                        for v, ik in [("base", "base_instruction"), ("smoothed", "smoothed_instruction")]:
                            f_items.append({"id": r["id"], "case_id": f"privasis__{r['id']}__{v}", "policy_view": v, "text": r["text"], "policy": r[ik]})
                    recs = _decode_group(f_items, lora_p, "privasis")
                    all_base.extend([x for x in recs if x["policy_view"] == "base"])
                    all_smooth.extend([x for x in recs if x["policy_view"] == "smoothed"])
                C25.write_jsonl(pb_fp, all_base)
                C25.write_jsonl(ps_fp, all_smooth)
                sc_pz = E15.score_privasis_zero(pz, {x["id"]: x for x in all_base}, {x["id"]: x for x in all_smooth}, n_boot=200)
                print(f"  [vLLM {arm} PRIVASIS OOF 300] Drop={sc_pz['base']['drop_macro_pct']['mean']:.2f}% AnyLeak={sc_pz['base']['case_any_leak_pct']['mean']:.2f}% Keep={sc_pz['base']['keep_macro_pct']['mean']:.2f}% Flip={sc_pz['paraphrase_delta']['attr_flip_rate_pct']['mean']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)
            decode_stats["privasis_s"] = round(time.time() - tb, 1)

        elif bench == "redacbench":
            rb_fp = san_dir / f"{arm}_s42__redacbench.jsonl"
            if force or not rb_fp.exists():
                rb = C23.load_redacbench_records(ROOT, sm)
                all_rb = []
                for f in range(5):
                    lora_p = APPX_B_DIR / "checkpoints" / bb["id"] / "redacbench" / f"{arm}_s42_f{f}" / "lora"
                    f_items = [{"id": r["id"], "case_id": f"redacbench__{r['id']}__default", "policy_view": "default", "text": r["text"], "policy": r["instruction"]} for r in rb if int(r["fold"]) == f]
                    all_rb.extend(_decode_group(f_items, lora_p, "redacbench"))
                C25.write_jsonl(rb_fp, all_rb)
                print(f"  [vLLM {arm} REDACBENCH OOF {len(all_rb)}] decoded in {round(time.time() - tb, 1)}s (empty={sum(x['is_empty'] for x in all_rb)})", flush=True)
            decode_stats["redacbench_s"] = round(time.time() - tb, 1)

        elif bench == "peep":
            pe_fp = san_dir / f"{arm}_s42__peep_tdev.jsonl"
            if force or not pe_fp.exists():
                peep = C23.load_peep_records(ROOT, sm)
                lora_p = APPX_B_DIR / "checkpoints" / bb["id"] / "peep" / f"{arm}_s42_full" / "lora"
                t_items = [{"id": r["id"], "case_id": f"peep__{r['id']}__default", "policy_view": "default", "text": r["text"], "policy": r["instruction"]} for r in peep["test"]]
                recs = _decode_group(t_items, lora_p, "peep")
                C25.write_jsonl(pe_fp, recs)
                sc_pe = E15.score_peep_slice(peep["test"], {x["id"]: x for x in recs}, judges=None, n_boot=200)
                print(f"  [vLLM {arm} PEEP TDEV {len(recs)}] VerbatimLeak={sc_pe['case_leak_pct']['mean']:.2f}% ShareFM={sc_pe['share_false_mask_pct']:.2f}% ({round(time.time() - tb, 1)}s)", flush=True)
            decode_stats["peep_s"] = round(time.time() - tb, 1)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    C25.write_json(ROOT / proto["repo_data_dir"] / "logs" / f"appx_b_decode_{arm}_s42.json", {"arm": arm, "elapsed_s": round(time.time() - t0, 1), "per_bench": decode_stats})
    print(f"W25_APPX_B_DECODE_DONE ({arm}) in {round(time.time() - t0, 1)}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 6. Mode 4: Official W24 Judging (`gpt-oss-120b` + `gemma-4-31b-it-FP8-dynamic`) + Scoring + Appendix B Append
# ----------------------------------------------------------------------------------------------------------------
def run_judges_and_append(proto25: dict[str, Any], stage: str, shard_idx: int, num_shards: int, gpu_release_note: str) -> None:
    proto24 = C24.load_protocol("configs/w24_protocol.yaml")
    san_root = APPX_B_DIR / "sanitized"
    judge_dir = APPX_B_DIR / "judged"
    judge_dir.mkdir(parents=True, exist_ok=True)
    # Discover M0-aux_s42 and M3-aux_s42 (ignore val helper files so w24_e4 scores exact official test/OOF panel!)
    sys_map: dict[str, dict[str, Path]] = collections.defaultdict(dict)
    for arm in ("M0-aux", "M3-aux"):
        tag = f"BB2_{arm}_s42"
        for sl in ("quasileak_orig", "quasileak_reas", "privasis_base", "privasis_smoothed", "redacbench", "peep_tdev"):
            fp = san_root / "BB2" / f"{arm}_s42__{sl}.jsonl"
            if fp.exists():
                sys_map[tag][sl] = fp

    if stage == "oss":
        E24_4.run_oss_stage(proto24, dict(sys_map), judge_dir, max_model_len=8192, gpu_mem_util=0.92)
        return
    if stage == "gemma":
        E24_4.run_gemma_stage(proto24, dict(sys_map), judge_dir, max_model_len=6144, gpu_mem_util=0.93, shard_idx=shard_idx, num_shards=num_shards)
        return

    # Stage == "score_and_append": Full unmodified W15/W24 native scoring + paired bootstrap + Appendix B report append!
    prep_dir = ROOT / "data/w15/prepared"
    met_dir = ROOT / proto25["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto25["repo_data_dir"] / "logs"
    fig_dir = ROOT / proto25["repo_data_dir"] / "figures"
    for d in (met_dir, log_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(proto25)
    ql_items = E15.load_jsonl(prep_dir / "quasileak_shift.jsonl")
    pz_items = E15.load_jsonl(prep_dir / "privasis_zero.jsonl")
    rb_items = E15.load_jsonl(prep_dir / "redacbench.jsonl")
    peep_items = E15.load_jsonl(prep_dir / "peep_tdev.jsonl")
    ql_prof = {r["id"]: C23.C19.profile_id(r["id"]) for r in ql_items}

    n_boot = int(proto25["bootstrap"]["n_resamples"])
    bseed = int(proto25["bootstrap"]["seed"])

    # Score M0-aux & M3-aux on ALL 4 official benchmarks + QuasiLeak validation
    rows: dict[str, dict[str, Any]] = {}
    vecs: dict[str, dict[str, tuple[list[str], np.ndarray]]] = collections.defaultdict(dict)
    ql_val_scores: dict[str, dict[str, Any]] = {}

    for arm in ("M0-aux", "M3-aux"):
        tag = f"BB2_{arm}_s42"
        smap = sys_map[tag]
        r_out: dict[str, Any] = {"system": tag, "arm": arm, "seed": 42}

        # QuasiLeak Val 200 (clean train==test verification)
        vo_fp = san_root / "BB2" / f"{arm}_s42__quasileak_val_orig.jsonl"
        vr_fp = san_root / "BB2" / f"{arm}_s42__quasileak_val_reas.jsonl"
        if vo_fp.exists() and vr_fp.exists():
            sc_v = C25.score_quasileak_full_validation(ql_tv["val"], E15.load_preds(vo_fp), E15.load_preds(vr_fp), n_boot=n_boot, seed=bseed)
            ql_val_scores[arm] = sc_v
            r_out["ql_val_joint_sel"] = sc_v["summary"]["joint_sel_pct"]
            r_out["ql_val_suppress"] = sc_v["summary"]["suppress_pct"]
            r_out["ql_val_surface"] = sc_v["summary"]["surface_pct"]

        # 1. QuasiLeak Test 500
        sc_ql = E15.score_quasileak(ql_items, E15.load_preds(smap["quasileak_orig"]), E15.load_preds(smap["quasileak_reas"]), n_boot=n_boot)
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
        sc_pz = E15.score_privasis_zero(pz_items, E15.load_preds(smap["privasis_base"]), E15.load_preds(smap["privasis_smoothed"]), n_boot=n_boot)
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

        # 3. RedacBench OOF 514 (8,053 props via gpt-oss-120b)
        sc_rb = E15.score_redacbench(rb_items, E15.load_preds(judge_dir / f"judge_redac__{tag}__redacbench.jsonl"), n_boot=n_boot)
        r_out.update({
            "rb_n": sc_rb["n_docs_scored"],
            "rb_props": sc_rb["n_props_scored"],
            "rb_sec": sc_rb["security_micro_pct"],
            "rb_util": sc_rb["utility_micro_pct"],
            "rb_f1": sc_rb["harmonic_f1_pct"],
        })
        vecs[arm].update(E24_4._extract_per_case_vectors("redacbench", sc_rb))

        # 4. PEEP tdev 160 (via gpt-oss-120b + gemma-4-31b-it-FP8-dynamic)
        sc_pe = E15.score_peep_slice(peep_items, E15.load_preds(smap["peep_tdev"]), judges=E15.load_preds(judge_dir / f"judge_peep__{tag}__peep_tdev.jsonl"), n_boot=n_boot)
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

    # Paired bootstrap contrasts M3-aux - M0-aux across all 4 benchmarks!
    contrast_rows = []
    for mkey in sorted(set(vecs["M3-aux"].keys()) & set(vecs["M0-aux"].keys())):
        ca, xa = vecs["M3-aux"][mkey]
        cb, xb = vecs["M0-aux"][mkey]
        if len(xa) == len(xb) and ca == cb and len(xa) > 0:
            res = C24.paired_cluster_bootstrap_delta(ca, xa, xb, n_resamples=n_boot, seed=bseed)
            contrast_rows.append({
                "contrast": "M3-aux - M0-aux", "metric": mkey,
                "mean_m3": round(float(np.mean(xa)), 2), "mean_m0": round(float(np.mean(xb)), 2),
                "delta": round(float(res["delta"]), 2), "ci_lo": round(float(res["ci_lo"]), 2), "ci_hi": round(float(res["ci_hi"]), 2),
                "n_clusters": int(res["n_clusters"]), "zero_excl": bool((res["ci_lo"] > 0.0) or (res["ci_hi"] < 0.0)),
            })

    # Load W24 main_output.csv references (BB2 s42) for direct side-by-side table & Figure 5
    w24_map: dict[str, dict[str, Any]] = {}
    w24_csv = ROOT / "reports/week24_data/metrics/main_output.csv"
    if w24_csv.exists():
        with w24_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                w24_map[r["system"]] = r

    C25.write_csv(met_dir / "appx_b_4bench_main.csv", [rows["M0-aux"], rows["M3-aux"]])
    C25.write_csv(met_dir / "appx_b_4bench_contrasts.csv", contrast_rows)
    C25.write_json(log_dir / "appendix_b_4bench_summary.json", {"rows": rows, "contrasts": contrast_rows})

    # Figure 5: 4-Benchmark Comparison (W24 N0 / B0 / B2 vs W25 Appendix B M0-aux / M3-aux)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.3), dpi=160)
    sys_specs = [
        ("W24 N0", w24_map.get("BB2_N0_s42"), "#9ca3af"),
        ("W24 B0", w24_map.get("BB2_B0_s42"), "#6b7280"),
        ("W24 B2", w24_map.get("BB2_B2_s42"), "#d97706"),
        ("M0-aux", rows["M0-aux"], "#2563eb"),
        ("M3-aux", rows["M3-aux"], "#059669"),
    ]
    panels = [
        ("QuasiLeak Test (500)\nJointSel (%)", "ql_joint_sel", 100.0),
        ("Privasis OOF (300)\n100 - AnyLeak & Keep", "pz_any_leak", 100.0),
        ("RedacBench OOF (514)\nHarmonic F1 (%)", "rb_f1", 85.0),
        ("PEEP tdev (160)\nATC (%)", "peep_atc", 80.0),
    ]
    for ax, (title, key, ymax) in zip(axes, panels):
        lbls, vals, cols = [], [], []
        for s_lbl, src, col in sys_specs:
            if src and src.get(key) not in (None, ""):
                v = float(src[key])
                if key == "pz_any_leak":
                    v = 100.0 - v  # plot privacy safety (higher = better)
                lbls.append(s_lbl); vals.append(v); cols.append(col)
        bars = ax.bar(np.arange(len(lbls)), vals, color=cols, alpha=0.92, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=8.0, rotation=15)
        ax.set_ylim(0, ymax)
        ax.set_title(title if key != "pz_any_leak" else "Privasis OOF (300)\nNo-Leak Rate (100 - AnyLeak %)", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_appendix_b_4bench.png", bbox_inches="tight")
    plt.close(fig)

    # Append Appendix B to reports/week25_report.md (idempotent)
    rep_fp = ROOT / proto25["repo_report_path"]
    base_md = rep_fp.read_text(encoding="utf-8")
    marker = "\n---\n\n## Appendix B — Direction A Full 4-Benchmark Evaluation"
    if marker in base_md:
        base_md = base_md.split(marker)[0]

    def _g(d: dict[str, Any] | None, k: str) -> str:
        if not d or d.get(k) in (None, ""):
            return "—"
        return f"{float(d[k]):.2f}"

    m0, m3 = rows["M0-aux"], rows["M3-aux"]
    lines = [
        marker + " (`Auxiliary-Only CR-JEPA + L_CF-SFT`, Zero Inference Overhead, `BB2` Seed `42`)",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Authorization & Protocol:** Explicitly authorized by user after reviewing Week 25 main + Appendix A. Evaluates clean **Direction A (`Auxiliary-Only CR-JEPA + L_CF-SFT`)**: read-only L16 hook during training only (`train == inference` 100% matched; predictor dropped at inference -> pure `Llama-3.1-8B-Instruct + LoRA` decoded natively via vLLM `temperature=0.0` with **0 extra parameters and 0 extra latency**).",
        "- **Zero-Leakage Guarantee:** QuasiLeak reuses locked E0 train/val targets (0 test targets); Privasis (5-fold doc-grouped OOF) and RedacBench (5-fold policy-grouped OOF) fit shared-anchor residual SVD projectors strictly within `fold != f`; PEEP fits SVD strictly on `fit` (0 test targets). Evaluated with 100% unmodified `scripts/w15_eval.py` and W24 local judges (`gpt-oss-120b` TP=2 + `gemma-4-31b-it-FP8-dynamic` TP=1).",
        "",
        "### Table B1 — Full 4-Benchmark Main Table (`BB2` Seed `42` vs Historical W24 References)",
        "",
        "| System | QL Val JS (%) | QL Test JS (%) | QL Supp / Surf | PZ Drop (%) | PZ AnyLeak (%) ↓ | PZ Keep (%) | PZ AttrFlip (%) ↓ | RB Sec / Util / **F1 (%)** | PEEP Leak (%) ↓ | PEEP Qual (%) | **PEEP ATC (%)** |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for lbl, src, qv in [
        ("*W24 `N0` (zero-shot)*", w24_map.get("BB2_N0_s42"), "—"),
        ("*W24 `B0` (SFT+16slot)*", w24_map.get("BB2_B0_s42"), "*76.50*"),
        ("*W24 `B1` (aux W24)*", w24_map.get("BB2_B1_s42"), "—"),
        ("*W24 `B2` (int W24)*", w24_map.get("BB2_B2_s42"), "*75.00*"),
        ("*W24 `B3` (DPO)*", w24_map.get("BB2_B3_s42"), "—"),
        ("**W25 `M0-aux` (`L_CF-SFT`, `λ_J=0`)**", m0, f"**{_g(m0, 'ql_val_joint_sel')}**"),
        ("**W25 `M3-aux` (`L_CF-SFT + Aux CR-JEPA`)**", m3, f"**{_g(m3, 'ql_val_joint_sel')}**"),
    ]:
        if not src:
            continue
        rb_str = f"{_g(src, 'rb_sec')} / {_g(src, 'rb_util')} / **{_g(src, 'rb_f1')}**" if src.get("rb_f1") not in (None, "") else "—"
        lines.append(
            f"| {lbl} | {qv} | **{_g(src, 'ql_joint_sel')}** | {_g(src, 'ql_suppress')} / {_g(src, 'ql_surface')} | "
            f"{_g(src, 'pz_drop')} | {_g(src, 'pz_any_leak')} | {_g(src, 'pz_keep')} | {_g(src, 'pz_attr_flip')} | "
            f"{rb_str} | {_g(src, 'peep_leak')} | {_g(src, 'peep_qual')} | **{_g(src, 'peep_atc')}** |"
        )
    lines.extend([
        "",
        "### Table B2 — Paired Cluster Bootstrap Contrasts (`M3-aux − M0-aux`, `2,000` Resamples Across All 4 Benchmarks)",
        "",
        "| Benchmark Metric | `M3-aux` | `M0-aux` | Δ (`M3-aux − M0-aux`) | 95% CI | `n_clusters` | 0-Excluded |",
        "|---|---:|---:|---:|---|---:|---|",
    ])
    for c in contrast_rows:
        lines.append(
            f"| `{c['metric']}` | {c['mean_m3']:.2f} | {c['mean_m0']:.2f} | {c['delta']:+.2f} | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['n_clusters']} | `{c['zero_excl']}` |"
        )
    lines.extend([
        "",
        "![Figure 5: Appendix B Direction A Full 4-Benchmark Comparison](week25_data/figures/fig5_appendix_b_4bench.png)",
        "",
        f"- **Appendix B GPU Release:** {gpu_release_note}",
        "- **Artifacts:** `reports/week25_data/metrics/appx_b_4bench_main.csv`, `reports/week25_data/metrics/appx_b_4bench_contrasts.csv`, `reports/week25_data/logs/appendix_b_4bench_summary.json`, `reports/week25_data/figures/fig5_appendix_b_4bench.png`.",
        "",
    ])
    rep_fp.write_text(base_md.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")
    print("================ W25 APPENDIX B 4-BENCHMARK SUMMARY ================", flush=True)
    for arm in ("M0-aux", "M3-aux"):
        r = rows[arm]
        print(
            f"  {arm:8s} | QL_val={r.get('ql_val_joint_sel')} QL_test={r['ql_joint_sel']} ({r['ql_suppress']}/{r['ql_surface']}) | "
            f"PZ Drop={r['pz_drop']} Leak={r['pz_any_leak']} Keep={r['pz_keep']} Flip={r['pz_attr_flip']} | "
            f"RB F1={r['rb_f1']} ({r['rb_sec']}/{r['rb_util']}) | PEEP Leak={r['peep_leak']} Qual={r['peep_qual']} ATC={r['peep_atc']}",
            flush=True,
        )
    print(f"APPENDIX_B_APPENDED -> {rep_fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--mode", required=True, choices=["cache_targets", "train", "decode", "judge_oss", "judge_gemma", "score_and_append"])
    ap.add_argument("--arm", choices=["M0-aux", "M3-aux"], default="M3-aux")
    ap.add_argument("--benches", default="quasileak,privasis,redacbench,peep")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-release-note", default="PENDING_APPENDIX_B_RELEASE")
    args = ap.parse_args()

    proto = C25.load_protocol(args.protocol)
    if args.mode == "cache_targets":
        run_cache_targets(proto, args.device, force=args.force)
    elif args.mode == "train":
        run_train_all(proto, args.arm, args.benches, args.device, force=args.force)
    elif args.mode == "decode":
        run_vllm_decode_all(proto, args.arm, args.benches, force=args.force)
    elif args.mode == "judge_oss":
        run_judges_and_append(proto, "oss", 0, 1, args.gpu_release_note)
    elif args.mode == "judge_gemma":
        run_judges_and_append(proto, "gemma", args.shard_idx, args.num_shards, args.gpu_release_note)
    else:
        run_judges_and_append(proto, "score_and_append", 0, 1, args.gpu_release_note)


if __name__ == "__main__":
    main()
