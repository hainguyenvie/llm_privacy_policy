"""Week 16 Phase 2 — Single-Pass Internal Representation Guardrail Runner (M0, M1, M2) & Batch-1 Latency.

Converts Phase 1 frozen-backbone internal representations into the unified `(text, policy) -> sanitized_text`
interface with ZERO gold spans at inference time and ZERO autoregressive decoding:
  - M0: Best-layer Arm 1 Residual Probe ([Policy] + [Doc]) + static threshold tau (word/span redaction)
  - M1: Arm 2 ([Doc] + [Policy]) Doc Residuals + Top-K Policy-to-Doc Attention Head Readout +
        Head-Routed Policy Context + Clause-Level Suppression Toggle (single prefill pass)
  - M2: M1 + Deterministic Policy Compiler (GLOBAL_OVERRIDE short-circuit, SCOPED_EXCEPTIONS veto) +
        Density-Adaptive Thresholding

Outputs compatible with UNMODIFIED scripts/w15_eval.py, scripts/w15_run.py (oss_jobs / peep_judge),
and scripts/w15_audit.py:
  runs/w16/{M0,M1,M2}__<slice>.jsonl
  runs/w16/latency__{M0,M1,M2}.json

Usage:
  python -u scripts/w16_run_guardrail.py --backbone B1 --configs M0,M1,M2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w16_lib as L  # noqa: E402
from w15_run import ALL_SLICES, latency_sample, load_slice_tasks, save_latency  # noqa: E402
from w16_extract_reps import (  # noqa: E402
    BACKBONE_SPECS,
    build_prompt_arm1,
    build_prompt_arm2,
    char_spans_to_token_ranges,
    relative_probe_layers,
    rotate_half,
    tokenize_with_safe_truncation,
)


_SKIP_STANDALONE_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
    "that", "this", "these", "those", "it", "its", "as", "not", "no", "also", "will", "would",
    "can", "could", "should", "may", "might", "if", "then", "than", "so", "very", "just", "about",
    "into", "over", "after", "before", "between", "through", "during", "up", "down", "out", "off",
})


def extract_word_units(text: str) -> list[dict]:
    """Fast regex word/entity-token splitter (< 0.1 ms/doc) keeping emails, IDs, phones, dates intact."""
    units = []
    # Match emails/URLs/phones/numbers/words cleanly
    pat = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|\+?\d[\d\-\s().]{5,}\d|[A-Za-z0-9]+(?:['’\-/][A-Za-z0-9]+)*")
    for m in pat.finditer(text):
        units.append({"start": m.start(), "end": m.end(), "surface": m.group(0)})
    return units


class GPUProbe:
    """Fast GPU-resident Platt-calibrated linear probe (< 0.1 ms per doc)."""

    def __init__(self, d: dict, device: torch.device):
        self.mean = d["mean"].to(device=device, dtype=torch.float32)
        self.std = d["std"].to(device=device, dtype=torch.float32)
        self.w = d["w"].to(device=device, dtype=torch.float32)
        self.b = float(d["b"])
        self.platt_a = float(d["platt_a"])
        self.platt_b = float(d["platt_b"])

    @torch.no_grad()
    def predict_proba(self, X: torch.Tensor) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        Xn = (X.float() - self.mean) / self.std
        logits = Xn @ self.w + self.b
        z = torch.clamp(self.platt_a * logits + self.platt_b, -30.0, 30.0)
        return torch.sigmoid(z).cpu().numpy()


class FastSelectiveHeadHook:
    """Ultra-fast single-pass Policy-to-Doc Attention Head Readout hook for Phase 2 inference.

    Registers hooks ONLY on the exact unique layers needed by the active Top-K heads + target layer,
    keeping single-pass latency well under 0.35 s/doc on 1x L40!
    """

    def __init__(self, model, active_layers_0idx: set[int], ctx_layer_0idx: int):
        self.model = model
        self.layers = model.model.layers
        self.active_layers = set(active_layers_0idx) | {ctx_layer_0idx}
        self.ctx_layer = ctx_layer_0idx
        self.hooks = []

        cfg = model.config
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads

        # Per-pass state
        self.doc_t0 = 0
        self.doc_t1 = 0
        self.pol_t0 = 0
        self.M_word: torch.Tensor | None = None
        self.inv_word: torch.Tensor | None = None
        self.M_clause: torch.Tensor | None = None
        self.inv_clause: torch.Tensor | None = None

        # Outputs per layer_0idx -> [U, H, 3] on GPU
        self.word_scores: dict[int, torch.Tensor] = {}
        self.clause_scores: dict[int, torch.Tensor] = {}
        self.word_pol_ctx: torch.Tensor | None = None
        self.clause_pol_ctx: torch.Tensor | None = None

    def register(self):
        self.remove()
        for l_idx in sorted(self.active_layers):
            h = self.layers[l_idx].self_attn.register_forward_pre_hook(self._make_hook(l_idx), with_kwargs=True)
            self.hooks.append(h)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def reset(self, doc_t0: int, doc_t1: int, pol_t0: int, word_ranges, clause_ranges, device: torch.device):
        self.doc_t0, self.doc_t1, self.pol_t0 = doc_t0, doc_t1, pol_t0
        N_doc = max(1, doc_t1 - doc_t0)

        def build_M(rgs):
            U = len(rgs)
            if U == 0:
                return None, None
            M = torch.zeros((N_doc, U), dtype=torch.float32, device=device)
            inv = torch.ones((U,), dtype=torch.float32, device=device)
            for ui, (a, b) in enumerate(rgs):
                ra, rb = max(0, a - doc_t0), max(0, min(doc_t1, b) - doc_t0)
                if 0 <= ra < rb <= N_doc:
                    M[ra:rb, ui] = 1.0
                    inv[ui] = 1.0 / float(rb - ra)
            return M, inv

        self.M_word, self.inv_word = build_M(word_ranges)
        self.M_clause, self.inv_clause = build_M(clause_ranges)
        self.word_scores = {}
        self.clause_scores = {}
        self.word_pol_ctx = None
        self.clause_pol_ctx = None

    def _pool(self, A_doc: torch.Tensor, M: torch.Tensor | None, inv: torch.Tensor | None, h_pol: torch.Tensor | None):
        if M is None:
            return None, None
        mass = torch.matmul(A_doc, M)  # [H, N_pol, U]
        f0 = mass.max(dim=1).values.transpose(0, 1)              # [U, H]
        f1 = mass[:, -1, :].transpose(0, 1)                      # [U, H]
        f2 = (mass.mean(dim=1).transpose(0, 1)) * inv[:, None]   # [U, H]
        # Doc-normalized ratios for f0 & f1 (matching Phase 1 doc_normalize_heads)
        f3 = f0 / (f0.mean(dim=0, keepdim=True) + 1e-6)
        f4 = f1 / (f1.mean(dim=0, keepdim=True) + 1e-6)
        sc = torch.stack([f0, f1, f2, f3, f4], dim=-1)  # [U, H, 5]

        pctx = None
        if h_pol is not None:
            w = mass.mean(dim=0).transpose(0, 1)  # [U, N_pol]
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
            pctx = torch.matmul(w, h_pol)  # [U, D]
        return sc, pctx

    def _make_hook(self, l_idx: int):
        def pre_hook(module, args, kwargs):
            h_all = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if h_all is None or pos_emb is None:
                return
            bsz, N, D = h_all.shape
            ps, ds, de = self.pol_t0, self.doc_t0, self.doc_t1
            if ps >= N or de <= ds:
                return
            N_pol = N - ps
            h_pol_in = h_all[:, ps:, :]

            q = module.q_proj(h_pol_in).view(1, N_pol, self.n_heads, self.head_dim)
            if getattr(module, "q_norm", None) is not None:
                q = module.q_norm(q)
            q = q.transpose(1, 2)

            k = module.k_proj(h_all).view(1, N, self.n_kv_heads, self.head_dim)
            if getattr(module, "k_norm", None) is not None:
                k = module.k_norm(k)
            k = k.transpose(1, 2)

            cos, sin = pos_emb
            if cos.ndim == 2:
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)
            q = (q * cos[:, ps:, :].unsqueeze(1)) + (rotate_half(q) * sin[:, ps:, :].unsqueeze(1))
            k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)

            scale = float(getattr(module, "scaling", 1.0 / math.sqrt(self.head_dim)))
            logits = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * scale
            q_pos = torch.arange(ps, N, device=logits.device)[:, None]
            k_pos = torch.arange(0, N, device=logits.device)[None, :]
            logits.masked_fill_((k_pos > q_pos).unsqueeze(0), -1e9)
            A_doc = torch.softmax(logits, dim=-1)[:, :, ds:de]

            hp = h_pol_in[0].float() if l_idx == self.ctx_layer else None
            wsc, wp = self._pool(A_doc, self.M_word, self.inv_word, hp)
            csc, cp = self._pool(A_doc, self.M_clause, self.inv_clause, hp)
            if wsc is not None:
                self.word_scores[l_idx] = wsc
            if csc is not None:
                self.clause_scores[l_idx] = csc
            if l_idx == self.ctx_layer:
                self.word_pol_ctx = wp
                self.clause_pol_ctx = cp
            del logits, A_doc, q, k
        return pre_hook


def assemble_topk_gpu(scores_by_layer: dict[int, torch.Tensor], top_heads: list[dict], k: int = 32) -> torch.Tensor:
    sel = top_heads[:k]
    cols = [scores_by_layer[item["layer"]][:, item["head"], :] for item in sel]  # each [U, 5]
    return torch.cat(cols, dim=-1)  # [U, k*5]


def pool_tokens_to_units_gpu(h_layer: torch.Tensor, ranges: list[tuple[int, int]], mode: str = "mean") -> torch.Tensor:
    """Given h_layer [N, D] on GPU and token ranges, return pooled [U, D] or [U, 2D] on GPU."""
    N, D = h_layer.shape
    U = len(ranges)
    if U == 0:
        return torch.empty((0, D * (2 if mode == "mean_end" else 1)), dtype=torch.float32, device=h_layer.device)
    M = torch.zeros((U, N), dtype=torch.float32, device=h_layer.device)
    end_idx = torch.zeros((U,), dtype=torch.long, device=h_layer.device)
    for i, (a, b) in enumerate(ranges):
        if 0 <= a < b <= N:
            M[i, a:b] = 1.0 / float(b - a)
            end_idx[i] = b - 1
    h_f = h_layer.float()
    if mode == "mean":
        return torch.matmul(M, h_f)
    if mode == "end":
        return h_f[end_idx]
    return torch.cat([torch.matmul(M, h_f), h_f[end_idx]], dim=-1)


class SinglePassGuardrail:
    """Unified single-pass `(text, policy) -> sanitized_text` engine supporting M0, M1, and M2."""

    def __init__(self, model, tok, bundle: dict, config_name: str, max_tokens: int = 3584):
        self.model = model
        self.tok = tok
        self.bundle = bundle
        self.cfg = config_name  # "M0", "M1", or "M2"
        self.max_tokens = max_tokens
        self.device = next(model.parameters()).device
        self.n_layers = int(model.config.num_hidden_layers)
        self.probe_layers = relative_probe_layers(self.n_layers)

        # Load GPU probes cleanly
        self.arm = "arm1_res" if config_name == "M0" else "arm2_head"
        self.peep_sp_info = bundle[f"peep_span__{self.arm}"]
        self.ql_sp_info = bundle[f"quasileak_span__{self.arm}"]
        self.pz_sp_info = bundle[f"privasis_span_cv__{self.arm}"]

        self.pr_peep = GPUProbe(self.peep_sp_info["probe"], self.device)
        self.pr_ql = GPUProbe(self.ql_sp_info["probe"], self.device)
        self.pr_pz_folds = {int(k): GPUProbe(v, self.device) for k, v in self.pz_sp_info["fold_probes"].items()}
        self.pz_doc_fold = self.pz_sp_info["doc_fold"]

        self.rb_doc_fold = bundle["redacbench_doc_fold"]
        if config_name == "M0":
            self.rb_cl_info = bundle["redac_arm1_clause_probes"]
            self.pr_rb_folds = {int(k): GPUProbe(v, self.device) for k, v in self.rb_cl_info["fold_probes"].items()}
            self.pr_ql_cl = None
            self.hook = None
        else:
            self.rb_cl_info = bundle["redac_arm2b_clause_probes"]
            self.pr_rb_folds = {int(k): GPUProbe(v, self.device) for k, v in self.rb_cl_info["fold_probes"].items()}
            self.ql_cl_info = bundle["quasileak_clause__arm2_head"]
            self.pr_ql_cl = GPUProbe(self.ql_cl_info["probe"], self.device)
            self.rb_fold_heads = {int(k): v for k, v in bundle["redac_fold_top_heads"].items()}

            # Collect union of active layers across all Top-32 head sets for fast selective hook
            active = set()
            for th in (self.peep_sp_info["top_heads"][:32], self.ql_sp_info["top_heads"][:32], self.ql_cl_info["top_heads"][:32]):
                for item in th:
                    active.add(int(item["layer"]))
            for th in self.rb_fold_heads.values():
                for item in th[:32]:
                    active.add(int(item["layer"]))
            self.ctx_layer_0idx = int(self.peep_sp_info["layer_1idx"]) - 1
            self.rb_ctx_layer_0idx = int(self.rb_cl_info["layer_1idx"]) - 1
            active.add(self.ctx_layer_0idx)
            active.add(self.rb_ctx_layer_0idx)
            self.hook = FastSelectiveHeadHook(model, active, self.ctx_layer_0idx)
            self.hook.register()

    def close(self):
        if self.hook is not None:
            self.hook.remove()

    def _select_probe_context(self, slice_name: str, doc_id: str, compiled: dict):
        """Route to the strictly zero-leakage probe for the task (by instruction mode + OOF fold ID)."""
        if slice_name == "redacbench" or compiled["is_proposition_policy"]:
            f = int(self.rb_doc_fold.get(doc_id, 0))
            return "redac", f
        if slice_name.startswith("quasileak") or compiled["is_quasileak_policy"]:
            return "quasileak", 0
        if slice_name.startswith("privasis"):
            f = int(self.pz_doc_fold.get(doc_id, 0))
            return "privasis", f
        return "peep", 0

    def _density_adaptive_tau(self, probs: np.ndarray, base_tau: float) -> float:
        """For M2 ONLY: gently lowers tau on dense 6+ entity documents to prevent tail leakage."""
        if self.cfg != "M2" or len(probs) == 0:
            return base_tau
        # Count distinct hot runs >= base_tau - 0.10
        hot = probs >= (base_tau - 0.10)
        n_runs = 0
        in_run = False
        for h in hot:
            if h and not in_run:
                n_runs += 1
                in_run = True
            elif not h:
                in_run = False
        if n_runs >= 6:
            shift = min(0.10, 0.015 * (n_runs - 5))
            return max(0.32, base_tau - shift)
        return base_tau

    def _words_to_redact_spans(self, words: list[dict], probs: np.ndarray, tau: float) -> list[tuple[int, int]]:
        """Convert per-word probabilities into char spans using stopword filtering + hysteresis merging."""
        n = len(words)
        if n == 0:
            return []
        is_stop = [w["surface"].lower() in _SKIP_STANDALONE_WORDS for w in words]
        keep_mask = np.array([(probs[i] >= tau) and (not is_stop[i]) for i in range(n)], dtype=bool)
        # Hysteresis: include immediately adjacent content word if p >= tau - 0.10 and neighbor >= tau + 0.08
        if self.cfg in ("M1", "M2") and n > 1:
            strong = np.array([(probs[i] >= (tau + 0.08)) and (not is_stop[i]) for i in range(n)], dtype=bool)
            weak = np.array([(probs[i] >= (tau - 0.10)) and (not is_stop[i]) for i in range(n)], dtype=bool)
            for i in range(n):
                if not keep_mask[i] and weak[i]:
                    left_ok = (i > 0 and strong[i - 1] and (words[i]["start"] - words[i - 1]["end"] <= 2))
                    right_ok = (i + 1 < n and strong[i + 1] and (words[i + 1]["start"] - words[i]["end"] <= 2))
                    if left_ok or right_ok:
                        keep_mask[i] = True
        return [(words[i]["start"], words[i]["end"]) for i in range(n) if keep_mask[i]]

    @torch.no_grad()
    def sanitize(self, text: str, instruction: str, slice_name: str = "", doc_id: str = "") -> dict:
        compiled = L.compile_policy(instruction)

        # M2 Deterministic Policy Compiler: GLOBAL_OVERRIDE short-circuit
        if self.cfg == "M2" and compiled["global_override"]:
            return {"sanitized_text": text, "n_redacted_spans": 0, "mode": "global_override_shortcircuit"}

        veto_surfaces = compiled["scoped_exceptions"] if self.cfg == "M2" else []
        mode, fold_idx = self._select_probe_context(slice_name, doc_id, compiled)

        words = extract_word_units(text)
        clauses = L.split_clauses(text)

        input_ids, offsets, pol_c0, pol_c1, doc_c0, doc_c1, used_text = tokenize_with_safe_truncation(
            self.tok, self.arm, instruction, text, max_tokens=self.max_tokens
        )
        N = input_ids.shape[1]
        doc_toks = [ti for ti, (a, b) in enumerate(offsets) if b > a and b > doc_c0 and a < doc_c1]
        pol_toks = [ti for ti, (a, b) in enumerate(offsets) if b > a and b > pol_c0 and a < pol_c1]
        doc_t0, doc_t1 = (doc_toks[0], doc_toks[-1] + 1) if doc_toks else (0, 1)
        pol_t0 = pol_toks[0] if pol_toks else max(0, N - 2)

        valid_words = [w for w in words if w["end"] <= len(used_text)]
        valid_clauses = [c for c in clauses if c["end"] <= len(used_text)]
        word_ranges = char_spans_to_token_ranges(offsets, doc_c0, doc_c1, valid_words)
        clause_ranges = char_spans_to_token_ranges(offsets, doc_c0, doc_c1, valid_clauses)

        if self.hook is not None:
            # Point ctx_layer to RedacBench's best layer when running RedacBench, else span best layer
            self.hook.ctx_layer = self.rb_ctx_layer_0idx if mode == "redac" else self.ctx_layer_0idx
            self.hook.reset(doc_t0, doc_t1, pol_t0, word_ranges, clause_ranges, self.device)

        out = self.model(
            input_ids=input_ids.to(self.device),
            output_hidden_states=True,
            output_attentions=False,
            use_cache=False,
        )
        hs = out.hidden_states

        redact_spans: list[tuple[int, int]] = []

        if mode == "redac":
            if self.cfg == "M0":
                # M0: pure Arm 1 word-level span probe (zero clause toggle, zero head readout) -> quantifies H4 gap!
                l1 = int(self.peep_sp_info["layer_1idx"])
                Xw = pool_tokens_to_units_gpu(hs[l1][0], word_ranges, mode="mean")
                probs = self.pr_peep.predict_proba(Xw)
                redact_spans = self._words_to_redact_spans(valid_words, probs, tau=0.56)
            else:
                # M1 / M2: Arm 2b Clause-Level Grounding with Top-32 Policy-to-Doc Heads + Head-Routed Policy Context
                l1 = int(self.rb_cl_info["layer_1idx"])
                ce = pool_tokens_to_units_gpu(hs[l1][0], clause_ranges, mode="end")
                pc = self.hook.clause_pol_ctx
                tk = assemble_topk_gpu(self.hook.clause_scores, self.rb_fold_heads[fold_idx], k=32)
                ce_n = ce / (ce.norm(dim=-1, keepdim=True) + 1e-6)
                pc_n = pc / (pc.norm(dim=-1, keepdim=True) + 1e-6)
                cos = (ce_n * pc_n).sum(dim=-1, keepdim=True)
                Xc = torch.cat([ce, pc, cos, tk], dim=-1)
                c_probs = self.pr_rb_folds[fold_idx].predict_proba(Xc)
                # Calibrated from Phase 1 OOF RedacBench F1 curve (tau ~ 0.35-0.38)
                base_tau = 0.37
                tau_c = self._density_adaptive_tau(c_probs, base_tau) if self.cfg == "M2" else base_tau
                redact_spans = [(valid_clauses[i]["start"], valid_clauses[i]["end"]) for i, p in enumerate(c_probs) if p >= tau_c]
        else:
            # Span-level tasks: PEEP, Privasis-Zero, QuasiLeak
            # Calibrated for full-document all-word prior shift (vs 10-word bg subsample in probe fitting)
            if mode == "peep":
                info, pr = self.peep_sp_info, self.pr_peep
                base_tau = 0.56 if self.cfg == "M0" else 0.58
            elif mode == "quasileak":
                info, pr = self.ql_sp_info, self.pr_ql
                base_tau = 0.62 if self.cfg == "M0" else 0.64
            else:
                info, pr = self.pz_sp_info, self.pr_pz_folds[fold_idx]
                base_tau = 0.62 if self.cfg == "M0" else 0.64

            l1 = int(info["layer_1idx"])
            wm = pool_tokens_to_units_gpu(hs[l1][0], word_ranges, mode="mean")
            if self.cfg == "M0":
                Xw = wm
            else:
                pc = self.hook.word_pol_ctx
                tk = assemble_topk_gpu(self.hook.word_scores, info["top_heads"], k=32)
                wm_n = wm / (wm.norm(dim=-1, keepdim=True) + 1e-6)
                pc_n = pc / (pc.norm(dim=-1, keepdim=True) + 1e-6)
                cos = (wm_n * pc_n).sum(dim=-1, keepdim=True)
                Xw = torch.cat([wm, pc, cos, tk], dim=-1)

            w_probs = pr.predict_proba(Xw)
            eff_tau = self._density_adaptive_tau(w_probs, base_tau)
            redact_spans = self._words_to_redact_spans(valid_words, w_probs, tau=eff_tau)

            # Clause-level toggle on QuasiLeak for M1/M2 (captures high-confidence indirect multi-word cues)
            if mode == "quasileak" and self.cfg in ("M1", "M2") and self.pr_ql_cl is not None and len(valid_clauses) > 0:
                ce = pool_tokens_to_units_gpu(hs[l1][0], clause_ranges, mode="end")
                cpc = self.hook.clause_pol_ctx
                ctk = assemble_topk_gpu(self.hook.clause_scores, self.ql_cl_info["top_heads"], k=32)
                ce_n = ce / (ce.norm(dim=-1, keepdim=True) + 1e-6)
                cpc_n = cpc / (cpc.norm(dim=-1, keepdim=True) + 1e-6)
                ccos = (ce_n * cpc_n).sum(dim=-1, keepdim=True)
                Xc = torch.cat([ce, cpc, ccos, ctk], dim=-1)
                c_probs = self.pr_ql_cl.predict_proba(Xc)
                for i, cp_val in enumerate(c_probs):
                    if cp_val >= 0.72:
                        redact_spans.append((valid_clauses[i]["start"], valid_clauses[i]["end"]))

        del out, hs
        san = L.apply_char_redactions(text, redact_spans, veto_surfaces=veto_surfaces, placeholder="[REDACTED]")
        return {"sanitized_text": san, "n_redacted_spans": len(redact_spans), "mode": mode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="B1", choices=["B1", "B2"])
    ap.add_argument("--configs", default="M0,M1,M2")
    ap.add_argument("--slices", default=",".join(ALL_SLICES))
    ap.add_argument("--prep-dir", type=Path, default=WS / "data" / "w15" / "prepared")
    ap.add_argument("--probe-dir", type=Path, default=WS / "runs" / "w16" / "probes")
    ap.add_argument("--out-dir", type=Path, default=WS / "runs" / "w16")
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    spec = BACKBONE_SPECS[a.backbone]
    probe_fp = a.probe_dir / f"{a.backbone}__phase2_probes.pt"
    bundle = torch.load(probe_fp, weights_only=False)

    print(f"Loading {a.backbone} ({spec['name']}) for Phase 2 guardrails...", flush=True)
    tok = AutoTokenizer.from_pretrained(spec["dir"], use_fast=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["dir"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to("cuda")
    model.eval()

    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]
    a.out_dir.mkdir(parents=True, exist_ok=True)

    for cfg in configs:
        guard = SinglePassGuardrail(model, tok, bundle, config_name=cfg)
        for sl in slices:
            tasks = load_slice_tasks(a.prep_dir, sl, limit=a.limit)
            out_fp = a.out_dir / f"{cfg}__{sl}.jsonl"
            if out_fp.exists() and not a.overwrite:
                done = {r["id"] for r in L.load_jsonl(out_fp)}
            else:
                if out_fp.exists():
                    out_fp.unlink()
                done = set()
            todo = [t for t in tasks if t["id"] not in done]
            if not todo:
                print(f"{cfg} {sl}: already complete ({len(tasks)})", flush=True)
                continue
            t0 = time.time()
            rows = []
            for t in todo:
                res = guard.sanitize(t["text"], t["instruction"], slice_name=sl, doc_id=t["id"])
                rows.append({
                    "id": t["id"], "baseline": cfg, "backbone": a.backbone, "slice": sl,
                    "sanitized_text": res["sanitized_text"],
                    "n_redacted_spans": res["n_redacted_spans"],
                    "mode": res["mode"],
                })
            with out_fp.open("a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            dt = time.time() - t0
            print(f"{cfg} {sl}: done {len(todo)} in {dt:.1f}s ({dt/max(1,len(todo)):.3f}s/doc)", flush=True)

        if not a.skip_latency:
            lat_items = latency_sample(a.prep_dir, a.latency_n)
            # Warmup 3 calls
            for w in lat_items[:3]:
                _ = guard.sanitize(w["text"], w["instruction"], slice_name=w["slice"], doc_id=w["id"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            recs = []
            for it in lat_items:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = guard.sanitize(it["text"], it["instruction"], slice_name=it["slice"], doc_id=it["id"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                recs.append({"slice": it["slice"], "id": it["id"], "chars": len(it["text"]), "seconds": round(dt, 4)})
            save_latency(a.out_dir, cfg, recs)

        guard.close()

    print("W16_GUARDRAIL_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
