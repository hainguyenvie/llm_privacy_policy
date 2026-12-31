"""Week 33 — Verified Published Related-Work Baselines Across All 3 Backbones (Plan §3).

Implements all 7 matched related-work paradigms cleanly under identical data/split isolation,
with zero test/OOF tuning (all calibration strictly on train / val splits) and strict isolation
under `runs/w33/{backbone}/{dataset}/{method}/{fold}/{seed}/`:
  1. `GRUN`        (Ren et al., Findings ACL 2025)   : Soft gate g(h) with binary BCE (HIDE vs non-HIDE)
                                                       + low-rank ReFT suppression h'=h+g(h)*f_theta(h) at L_mid,
                                                       matched LoRA + Bal-SFT, NO L_trans.
  2. `LoReFT`      (Wu et al., NeurIPS 2024)         : Exact low-rank subspace intervention Phi(h)=h+R^T(Wh+b-Rh)
                                                       with orthonormal R (r=16) at 4 layers on document prefill,
                                                       frozen base weights (optional `--with-lora` diagnostic).
  3. `LUNAR`       (Shen et al., NeurIPS 2025)       : Train-only neural activation redirection vector
                                                       r_UV = mean(h_redacted) - mean(h_hide) at L_mid;
                                                       MSE(h_hide, h0+r_UV) + retain anchoring + Bal-SFT.
  4. `PROFIT`      (Ramirez et al., Findings ACL'26) : Train-only rejection-sampled filtered SFT (K=4, T=0.7)
                                                       retaining candidate rewrites passing leak=0 & high keep.
  5. `CI-Steering` (Wang et al., COLM 2026)          : Train-only contextual prohibition/permission probe directions
                                                       across layers; top-5 layer normalized residual steering;
                                                       val-only alpha selection in {0.25, 0.5, 1.0, 2.0}.
  6. `REPAIR`      (Kim et al., Findings EMNLP 2026) : Per-head self_attn.o_proj[:, -1] 3-class LogReg ranked by
                                                       macro-AUROC (full_attention layers ONLY — never DeltaNet!);
                                                       val-only (alpha, top_k) majority-vote CAA steering.
  7. `PrivGate`    (Hu et al., ICML 2026)            : Training-free base LLM + middle-layer linear risk probe;
                                                       val-calibrated tau quantile triggers explicit System-2
                                                       privacy reasoning & extraction; logs trigger rate & tokens.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import re
import sys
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
from peft import PeftModel, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if "qwen4_venv" not in sys.executable:
    for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
        if Path(_sp).exists() and _sp not in sys.path:
            sys.path.append(_sp)

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w29_factorial as W29  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402
import w32_lmc_pilot as P32  # noqa: E402
import w32_train_and_decode as T32  # noqa: E402
import w33_lmc as LMC33  # noqa: E402
import w33_runner as R33  # noqa: E402

SRC_KEEP = D32.SRC_KEEP
SRC_HIDE = D32.SRC_HIDE
SRC_OTHER = D32.SRC_OTHER
IGNORE_INDEX = D32.IGNORE_INDEX


# ================================================================================================================
# 1. Exact LoReFT Intervention Layer (Wu et al., NeurIPS 2024: Phi(h) = h + R^T (W h + b - R h), R R^T = I)
# ================================================================================================================
class LowRankOrthogonalProjector(nn.Module):
    """Exact orthonormal row matrix R in R^{r x d} via differentiable QR retraction (matches pyreft)."""

    def __init__(self, hidden_dim: int, rank: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        # Initialize orthogonal rows in FP32
        w = torch.empty(self.hidden_dim, self.rank, dtype=torch.float32)
        nn.init.orthogonal_(w)
        self.raw = nn.Parameter(w)  # [D, r]

    def orthonormal_R(self) -> torch.Tensor:
        """Return R of shape [r, D] with strictly orthonormal rows (R @ R.T == I_r)."""
        q, _ = torch.linalg.qr(self.raw.float(), mode="reduced")  # [D, r], Q^T Q = I_r
        return q.T  # [r, D]


class LoReFTBlock(nn.Module):
    """Single-layer LoReFT module: Phi(h) = h + R^T (W h + b - R h), initialized near identity."""

    def __init__(self, hidden_dim: int, rank: int = 16):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.R_proj = LowRankOrthogonalProjector(self.hidden_dim, self.rank)
        self.W = nn.Linear(self.hidden_dim, self.rank, bias=True)
        # Initialize W = R_init and b = 0 so initial Phi(h) == h (exact identity at step 0!)
        with torch.no_grad():
            self.W.weight.copy_(self.R_proj.orthonormal_R())
            self.W.bias.zero_()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [N, D] -> Phi(h): [N, D]"""
        if h.shape[0] == 0:
            return h
        hf = h.float()
        R = self.R_proj.orthonormal_R().to(device=hf.device)  # [r, D]
        delta_sub = self.W(hf) - F.linear(hf, R)               # [N, r]
        out = hf + delta_sub @ R                               # [N, D]
        return out.to(dtype=h.dtype)

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        """Return residual suppression delta f_theta(h) = R^T (W h + b - R h) in FP32."""
        if h.shape[0] == 0:
            return h.float()
        hf = h.float()
        R = self.R_proj.orthonormal_R().to(device=hf.device)
        delta_sub = self.W(hf) - F.linear(hf, R)
        return delta_sub @ R


class LoReFTWrapper(nn.Module):
    """Multi-layer prefill-only LoReFT intervention wrapper (Wu et al., NeurIPS 2024).
    Applies Phi_l(h_i) strictly to document tokens during prefill (seq_len > 1); NO-OP on decode (seq_len == 1).
    """

    def __init__(self, llm: nn.Module, target_layers: list[int], hidden_dim: int, rank: int = 16):
        super().__init__()
        self.llm = llm
        self.target_layers = sorted(int(L) for L in target_layers)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.blocks = nn.ModuleDict({str(L): LoReFTBlock(self.hidden_dim, self.rank) for L in self.target_layers})

        self._mode = "bypass"  # {"train", "infer", "bypass"}
        self._active_doc_positions: list[list[int]] = []
        self._prefill_pending: dict[int, bool] = {}
        self._hooks = []

        t_layers = W28.get_transformer_layers(self.llm)
        for L in self.target_layers:
            lyr = t_layers[L - 1]
            if hasattr(lyr, "gradient_checkpointing"):
                lyr.gradient_checkpointing = False
            dev = LMC33.get_layer_device(self.llm, L)
            self.blocks[str(L)].to(dev)
            self._hooks.append(lyr.register_forward_hook(self._make_hook(L)))

    def _make_hook(self, layer_1idx: int):
        blk = self.blocks[str(layer_1idx)]

        def _hk(_mod, _inp, out):
            if self._mode == "bypass":
                return out
            h_raw = W28._unwrap_text_hidden(out)
            h_flat, orig_4d = LMC33.flatten_text_hidden(h_raw)
            if self._mode == "infer":
                if (not self._prefill_pending.get(layer_1idx, False)) or h_flat.shape[1] <= 1:
                    return out
                self._prefill_pending[layer_1idx] = False
            B = h_flat.shape[0]
            if len(self._active_doc_positions) != B:
                return out
            h_out = h_flat.clone()
            bdev = next(blk.parameters()).device
            for b in range(B):
                pos = self._active_doc_positions[b]
                if not pos:
                    continue
                pos_t = torch.tensor(pos, dtype=torch.long, device=h_flat.device)
                h_doc = h_flat[b, pos_t].to(bdev)
                h_new = blk(h_doc)
                h_out[b, pos_t] = h_new.to(device=h_flat.device, dtype=h_flat.dtype)
            h_rest = LMC33.unflatten_text_hidden(h_out, orig_4d)
            return (h_rest,) + out[1:] if isinstance(out, tuple) else h_rest

        return _hk

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def count_reft_params(self) -> int:
        return sum(p.numel() for p in self.blocks.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate_batched(
        self, prefixes: list[list[int]], doc_positions_list: list[list[int]], budgets: list[int],
        eos_ids: set[int], pad_id: int, batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        emb_dev = LMC33.get_model_embed_device(self.llm)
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
            shifted = []
            for bi, oi in enumerate(idxs):
                p = prefixes[oi]
                sh = max_p - len(p)
                ii[bi, sh:] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                am[bi, sh:] = 1
                shifted.append([int(x) + sh for x in doc_positions_list[oi]])
            self._mode = "infer"
            self._active_doc_positions = shifted
            self._prefill_pending = {L: True for L in self.target_layers}
            try:
                out_ids = self.llm.generate(
                    input_ids=ii, attention_mask=am, max_new_tokens=int(max_b), do_sample=False,
                    temperature=None, top_p=None, eos_token_id=eos_list, pad_token_id=int(pad_id), use_cache=True,
                )
            except torch.cuda.OutOfMemoryError:
                del ii, am
                torch.cuda.empty_cache()
                if B <= 1:
                    raise
                mid = B // 2
                _run_c(idxs[:mid]); _run_c(idxs[mid:])
                return
            finally:
                self._mode = "bypass"
                self._active_doc_positions = []
                self._prefill_pending = {}
            gen_blk = out_ids[:, max_p:].tolist()
            for bi, oi in enumerate(idxs):
                bud = int(budgets[oi])
                gen, hit = [], False
                for tid in gen_blk[bi][:bud]:
                    if int(tid) in eos_ids:
                        hit = True
                        break
                    gen.append(int(tid))
                results[oi] = {
                    "generated_ids": gen, "n_gen_tokens": len(gen),
                    "truncated": (not hit) and (len(gen) >= bud), "hit_eos": hit,
                }
        for start in range(0, n, int(batch_size)):
            _run_c(order[start : start + int(batch_size)])
        return [r for r in results if r is not None]


# ================================================================================================================
# 2. GRUN: Gated Representation UNlearning (Ren et al., Findings ACL 2025)
#    h' = h + g(h) * f_theta(h), with soft binary gate g(h) in [0,1] (BCE on HIDE vs non-HIDE) & ReFT f_theta
# ================================================================================================================
class GRUNHead(nn.Module):
    """Soft gate + low-rank ReFT suppression module matching Ren et al. (Findings ACL 2025)."""

    def __init__(self, hidden_dim: int, gate_dim: int = 256, rank: int = 16):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.gate_dim = int(gate_dim)
        self.rank = int(rank)
        # Soft gate g(h) in [0, 1]
        self.gate_net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.gate_dim),
            nn.GELU(),
            nn.Linear(self.gate_dim, 1),
        )
        # Initialize gate closed (g(h) ~ 0.05) so initial intervention preserves utility
        with torch.no_grad():
            self.gate_net[-1].weight.mul_(0.1)
            self.gate_net[-1].bias.fill_(-2.5)
        # Low-rank ReFT suppression module f_theta(h) = R^T (W h + b - R h)
        self.reft = LoReFTBlock(self.hidden_dim, rank=self.rank)

    def forward(self, h_doc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_doc.shape[0] == 0:
            z = h_doc.new_zeros((0,), dtype=torch.float32)
            return h_doc, z, z
        hf = h_doc.float()
        gate_logits = self.gate_net(hf).squeeze(-1)  # [N_doc]
        g = torch.sigmoid(gate_logits)               # [N_doc] in (0, 1)
        f_delta = self.reft.delta(hf)                # [N_doc, D]
        h_new = hf + g.unsqueeze(-1) * f_delta
        return h_new.to(dtype=h_doc.dtype), gate_logits, g


class GRUNWrapper(nn.Module):
    """Prefill-only GRUN wrapper at middle layer L_mid (NO L_trans, binary HIDE vs non-HIDE gate BCE)."""

    def __init__(self, llm: nn.Module, primary_layer: int, hidden_dim: int, rank: int = 16):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.head = GRUNHead(self.hidden_dim, gate_dim=256, rank=rank)
        lyr_dev = LMC33.get_layer_device(self.llm, self.primary_layer)
        self.head.to(lyr_dev)

        self._mode = "bypass"
        self._active_doc_positions: list[list[int]] = []
        self._prefill_pending = False
        self._last_gate_logits: list[torch.Tensor] = []
        self._last_gate_probs: list[torch.Tensor] = []

        t_layers = W28.get_transformer_layers(self.llm)
        if hasattr(t_layers[self.primary_layer - 1], "gradient_checkpointing"):
            t_layers[self.primary_layer - 1].gradient_checkpointing = False
        self._hook = t_layers[self.primary_layer - 1].register_forward_hook(self._on_mid)

    def _on_mid(self, _mod, _inp, out):
        if self._mode == "bypass":
            return out
        h_raw = W28._unwrap_text_hidden(out)
        h_flat, orig_4d = LMC33.flatten_text_hidden(h_raw)
        if self._mode == "infer":
            if (not self._prefill_pending) or h_flat.shape[1] <= 1:
                return out
            self._prefill_pending = False
        B = h_flat.shape[0]
        if len(self._active_doc_positions) != B:
            return out
        h_out = h_flat.clone()
        hdev = next(self.head.parameters()).device
        gl_list, gp_list = [], []
        for b in range(B):
            pos = self._active_doc_positions[b]
            if not pos:
                z = h_flat.new_zeros((0,), dtype=torch.float32, device=hdev)
                gl_list.append(z); gp_list.append(z)
                continue
            pos_t = torch.tensor(pos, dtype=torch.long, device=h_flat.device)
            h_doc = h_flat[b, pos_t].to(hdev)
            h_new, gl, gp = self.head(h_doc)
            h_out[b, pos_t] = h_new.to(device=h_flat.device, dtype=h_flat.dtype)
            gl_list.append(gl); gp_list.append(gp.detach())
        self._last_gate_logits = gl_list
        self._last_gate_probs = gp_list
        h_rest = LMC33.unflatten_text_hidden(h_out, orig_4d)
        return (h_rest,) + out[1:] if isinstance(out, tuple) else h_rest

    def remove_hooks(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    @torch.no_grad()
    def generate_batched(
        self, prefixes: list[list[int]], doc_positions_list: list[list[int]], budgets: list[int],
        eos_ids: set[int], pad_id: int, batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        emb_dev = LMC33.get_model_embed_device(self.llm)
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
            shifted = []
            for bi, oi in enumerate(idxs):
                p = prefixes[oi]
                sh = max_p - len(p)
                ii[bi, sh:] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                am[bi, sh:] = 1
                shifted.append([int(x) + sh for x in doc_positions_list[oi]])
            self._mode = "infer"
            self._active_doc_positions = shifted
            self._prefill_pending = True
            try:
                out_ids = self.llm.generate(
                    input_ids=ii, attention_mask=am, max_new_tokens=int(max_b), do_sample=False,
                    temperature=None, top_p=None, eos_token_id=eos_list, pad_token_id=int(pad_id), use_cache=True,
                )
            except torch.cuda.OutOfMemoryError:
                del ii, am
                torch.cuda.empty_cache()
                if B <= 1:
                    raise
                mid = B // 2
                _run_c(idxs[:mid]); _run_c(idxs[mid:])
                return
            finally:
                self._mode = "bypass"
                self._active_doc_positions = []
                self._prefill_pending = False
            gen_blk = out_ids[:, max_p:].tolist()
            for bi, oi in enumerate(idxs):
                bud = int(budgets[oi])
                gen, hit = [], False
                for tid in gen_blk[bi][:bud]:
                    if int(tid) in eos_ids:
                        hit = True
                        break
                    gen.append(int(tid))
                results[oi] = {
                    "generated_ids": gen, "n_gen_tokens": len(gen),
                    "truncated": (not hit) and (len(gen) >= bud), "hit_eos": hit,
                }
        for start in range(0, n, int(batch_size)):
            _run_c(order[start : start + int(batch_size)])
        return [r for r in results if r is not None]


def compute_grun_gate_bce(gate_logits: torch.Tensor, src_labels: torch.Tensor) -> torch.Tensor:
    """Native GRUN binary gate loss L_G: HIDE (1) vs non-HIDE (KEEP u OTHER -> 0), ignoring -100."""
    valid = (src_labels != IGNORE_INDEX)
    if not bool(valid.any().item()):
        return gate_logits.sum() * 0.0
    gl = gate_logits[valid].float()
    yb = (src_labels[valid] == SRC_HIDE).float()
    return F.binary_cross_entropy_with_logits(gl, yb, reduction="mean")


# ================================================================================================================
# Shared Helpers for Training & Decoding Trainable Related Work
# ================================================================================================================
def _prep_train_schedule(proto: dict[str, Any], model_key: str, bench: str, fold_val: str, seed: int):
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    hashes = D32.verify_input_hashes(proto, datasets=[bench])
    sm = D32.load_split_manifest(proto)
    tok = T32.load_tokenizer(mcfg)
    all_units, _, _ = D32.build_w32_units(
        bench, tok, proto, sm=sm, enable_thinking=bool(mcfg.get("enable_thinking", False))
    )
    is_oof = bool(bcfg["is_oof"])
    fold_tag = "full" if not is_oof else f"f{fold_val}"
    train_units = [u for u in all_units if int(u["fold"]) != int(fold_val)] if is_oof else list(all_units)
    epochs = int(bcfg["epochs_paired"])
    eff_views = int(hp["eff_batch_views"])
    units_per_step = max(1, eff_views // len(train_units[0]["views"]))
    rng = np.random.default_rng(seed)
    step_batches: list[tuple[int, list[int]]] = []
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_units)).tolist()
        for s0 in range(0, len(order), units_per_step):
            step_batches.append((ep, order[s0 : s0 + units_per_step]))
    return sm, tok, train_units, fold_tag, step_batches, hashes


def _build_cosine_sched(opt, total_steps: int, warmup_frac: float = 0.05, min_mult: float = 0.10):
    warmup = max(2, int(warmup_frac * total_steps))
    def _m(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_steps - warmup))
        return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_m)


def _effective_decode_bs(mcfg: dict[str, Any], bench: str) -> int:
    bs = int(mcfg.get("decode_batch_size", 8))
    if bench == "privasis":
        bs = min(bs, 16)
    return bs


def _save_decoded_slices(
    tasks_by_slice: dict[str, list[dict[str, Any]]],
    gen_fn,
    tok,
    mcfg: dict[str, Any],
    bcfg: dict[str, Any],
    pr: dict[str, Any],
    out_dir: Path,
    method_tag: str,
    force: bool = False,
) -> dict[str, Any]:
    en_think = bool(mcfg.get("enable_thinking", False))
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for sl_name, tasks in tasks_by_slice.items():
        out_fp = out_dir / f"{method_tag}__{sl_name}.jsonl"
        if not force and out_fp.exists() and len(C24.load_jsonl(out_fp)) == len(tasks):
            print(f"  [SKIP DECODE] {method_tag}/{sl_name}", flush=True)
            continue
        t0 = time.time()
        prefixes, doc_pos, budgets = [], [], []
        for task in tasks:
            bud = T32.compute_doc_budget(tok, task["text"], bcfg)
            max_pre = max(512, int(mcfg["max_seq_len"]) - bud)
            lp = D32.extract_prefix_with_doc_offsets(
                tok, pr["internal_system_prompt"], pr["internal_user_template"],
                task["instruction"], task["text"], max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
            )
            prefixes.append(lp["prefix_ids"])
            doc_pos.append(lp["doc_tok_positions"])
            budgets.append(bud)
        decs = gen_fn(tasks, prefixes, doc_pos, budgets)
        rows = []
        tot_toks = 0
        for task, dec in zip(tasks, decs):
            if "sanitized_text" in dec:
                clean_txt, fl = C24.clean_generated_sanitized_text(dec["sanitized_text"])
            else:
                raw_txt = tok.decode(dec["generated_ids"], skip_special_tokens=True)
                clean_txt, fl = C24.clean_generated_sanitized_text(raw_txt)
            tot_toks += int(dec.get("n_gen_tokens", 0))
            row = {
                "id": task["id"], "fold": task["fold"], "policy_view": task["policy_view"],
                "sanitized_text": clean_txt, "is_empty": bool(fl["is_empty"]),
                "n_gen_tokens": int(dec.get("n_gen_tokens", 0)), "truncated": bool(dec.get("truncated", False)),
            }
            if "extra" in dec:
                row["extra"] = dec["extra"]
            rows.append(row)
        C25.write_jsonl(out_fp, rows)
        el = max(1e-3, time.time() - t0)
        stats[sl_name] = {"n": len(tasks), "toks": tot_toks, "elapsed_s": round(el, 2), "tok_s": round(tot_toks / el, 1)}
        print(f"  [DECODED {method_tag} {sl_name}] n={len(tasks)} in {el:.1f}s ({tot_toks/el:.1f} tok/s)", flush=True)
    return stats


# ================================================================================================================
# 3. Train + Decode: GRUN (Ren et al., Findings ACL 2025 — Frozen Backbone + Soft Gate + Low-Rank ReFT)
# ================================================================================================================
def run_grun(
    proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str,
    seed: int = 42, with_lora: bool = False, base_ckpt: str = "none", force: bool = False,
) -> dict[str, Any]:
    if with_lora:
        method = "GRUN+A1"
    elif base_ckpt != "none":
        method = f"GRUN+{base_ckpt}"
    else:
        method = "GRUN"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    mspec = proto["main_methods"]["specs"]["GRUN"]
    use_bal = True if with_lora else bool(mspec.get("use_bal", False))
    sm, tok, train_units, fold_tag, step_batches, hashes = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    lora_out = out_dir / "lora"
    head_out = out_dir / "grun_head.pt"
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP {method}] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    rank = int(mspec.get("rank", 16))
    lam_gate = float(mspec.get("lam_gate", 0.40))
    need_train = force or not (head_out.exists() and ((not with_lora) or (lora_out / "adapter_config.json").exists()))

    C25.seed_everything(seed)
    base, emb_dev, lyr_dev = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)

    if need_train:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        if with_lora:
            C25.seed_everything(seed)
            llm = get_peft_model(base, R33.build_lora_cfg(mcfg, hp))
        else:
            llm = base
        wrapper = GRUNWrapper(llm, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]), rank=rank)

        lora_params = [p for p in llm.parameters() if p.requires_grad] if with_lora else []
        head_params = [p for p in wrapper.head.parameters() if p.requires_grad]
        n_lora = sum(p.numel() for p in lora_params)
        n_head = sum(p.numel() for p in head_params)
        opt_groups = [{"params": head_params, "lr": float(hp["head_lr"]), "weight_decay": float(hp["head_weight_decay"])}]
        if lora_params:
            opt_groups.append({"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])})
        opt = torch.optim.AdamW(opt_groups)
        sched = _build_cosine_sched(opt, len(step_batches), float(hp["warmup_frac"]), float(hp["lr_min_mult"]))
        wrapper.train()
        R33.reset_vram(model_key, device)
        hist = collections.defaultdict(list)
        print(
            f"\n==== [{method} TRAIN {model_key} | {bench} | {fold_tag}] steps={len(step_batches)} "
            f"r={rank} lam_gate={lam_gate} with_lora={with_lora} use_bal={use_bal} head_params={n_head:,} ====",
            flush=True,
        )

        for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
            opt.zero_grad(set_to_none=True)
            batch_views = []
            n_views = 0
            for ui in unit_indices:
                u = train_units[ui]
                uv = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
                batch_views.append(uv)
                n_views += len(uv)
            st_sft = st_g = 0.0
            for uv in batch_views:
                B = len(uv)
                wv = float(B) / float(max(1, n_views))
                seqs = [v["prefix_ids"] + v["answer_ids"] for v in uv]
                ml = max(len(s) for s in seqs)
                ii = torch.full((B, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((B, ml), dtype=torch.long, device=emb_dev)
                for bi, s in enumerate(seqs):
                    ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                    am[bi, : len(s)] = 1
                wrapper._mode = "train"
                wrapper._active_doc_positions = [list(v["doc_tok_positions"]) for v in uv]
                wrapper._last_gate_logits = []
                try:
                    logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                    gl_list = list(wrapper._last_gate_logits)
                finally:
                    wrapper._mode = "bypass"
                    wrapper._active_doc_positions = []
                sft_l, g_l = [], []
                for bi, v in enumerate(uv):
                    plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                    vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                    tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
                    ce = F.cross_entropy(vl, tgt, reduction="none")
                    sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=use_bal))
                    if bi < len(gl_list):
                        sy = torch.tensor(v["src_labels"], dtype=torch.long, device=gl_list[bi].device)
                        g_l.append(compute_grun_gate_bce(gl_list[bi], sy).to(vl.device))
                l_sft = torch.stack(sft_l).mean()
                l_g = torch.stack(g_l).mean() if g_l else (l_sft * 0.0)
                loss = wv * (l_sft + lam_gate * l_g)
                assert torch.isfinite(loss), f"Nonfinite GRUN loss at step {opt_step}"
                loss.backward()
                st_sft += wv * float(l_sft.item())
                st_g += wv * float(l_g.item())
                del logits, loss
            if lora_params:
                torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
            torch.nn.utils.clip_grad_norm_(head_params, float(hp["grad_clip_norm"]))
            opt.step(); sched.step()
            hist["l_sft"].append(st_sft); hist["l_gate"].append(st_g)
            if opt_step == 1 or opt_step % 50 == 0 or opt_step == len(step_batches):
                print(f"  [{method} {model_key} {bench}/{fold_tag} step {opt_step:3d}/{len(step_batches)}] sft={np.mean(hist['l_sft'][-25:]):.4f} gate={np.mean(hist['l_gate'][-25:]):.4f}", flush=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        if with_lora:
            llm.save_pretrained(lora_out)
        torch.save({"primary_layer": wrapper.primary_layer, "hidden_dim": wrapper.hidden_dim, "rank": rank, "state_dict": {k: v.detach().cpu() for k, v in wrapper.head.state_dict().items()}}, head_out)
        el_tr = round(time.time() - t0, 1)
        meta = {
            "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
            "rank": rank, "lam_gate": lam_gate, "with_lora": with_lora, "base_ckpt": base_ckpt, "use_bal": use_bal,
            "n_lora_params": n_lora, "n_head_params": n_head, "active_inference_extra_params": n_head,
            "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
            "peak_vram_gb": R33.peak_vram_gb(model_key, device), "elapsed_s": el_tr,
            "gpu_hours": round(el_tr * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
            "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        C24.write_json(meta_out, meta)
        wrapper.remove_hooks()
        del wrapper, llm, base, opt, sched
        gc.collect(); torch.cuda.empty_cache()
        base, emb_dev, lyr_dev = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)

    # Decode
    llm_d = PeftModel.from_pretrained(base, lora_out) if with_lora else base
    if with_lora and model_key != "qwen4_35b":
        llm_d = llm_d.merge_and_unload()
    w_d = GRUNWrapper(llm_d, primary_layer=int(mcfg["primary_layer"]), hidden_dim=int(mcfg["hidden_dim"]), rank=rank)
    w_d.head.load_state_dict(torch.load(head_out, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    w_d.head.to(lyr_dev); w_d.eval()
    eos_ids = T32.get_eos_token_ids(w_d.llm, tok)
    bs = _effective_decode_bs(mcfg, bench)
    _save_decoded_slices(
        all_slices,
        lambda _t, p, dp, b: w_d.generate_batched(p, dp, b, eos_ids, pad_id, batch_size=bs),
        tok, mcfg, bcfg, proto["prompts"], out_dir, method, force=force,
    )
    w_d.remove_hooks()
    del w_d, llm_d, base
    gc.collect(); torch.cuda.empty_cache()
    return json.loads(meta_out.read_text(encoding="utf-8"))


# ================================================================================================================
# 4. Train + Decode: LoReFT (Wu et al., NeurIPS 2024 — Frozen Base + Multi-Layer Orthonormal Subspace ReFT)
# ================================================================================================================
def run_loreft(
    proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str,
    seed: int = 42, with_lora: bool = False, base_ckpt: str = "none", force: bool = False,
) -> dict[str, Any]:
    if with_lora:
        method = "LoReFT+LoRA"
    elif base_ckpt != "none":
        method = f"LoReFT+{base_ckpt}"
    else:
        method = "LoReFT"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    mspec = proto["main_methods"]["specs"]["LoReFT"]
    sm, tok, train_units, fold_tag, step_batches, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    reft_out = out_dir / "loreft.pt"
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP {method}] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    rank = int(mspec.get("rank", 16))
    reft_layers = list(mcfg["loreft_layers"])
    reft_lr = float(mspec.get("lr", 1e-3))
    need_train = force or not (reft_out.exists() and ((not with_lora) or (lora_out / "adapter_config.json").exists()))

    C25.seed_everything(seed)
    base, emb_dev, _ = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)

    if need_train:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        if with_lora:
            C25.seed_everything(seed)
            llm = get_peft_model(base, R33.build_lora_cfg(mcfg, hp))
        else:
            llm = base
        wrapper = LoReFTWrapper(llm, target_layers=reft_layers, hidden_dim=int(mcfg["hidden_dim"]), rank=rank)
        reft_params = [p for p in wrapper.blocks.parameters() if p.requires_grad]
        lora_params = [p for p in llm.parameters() if p.requires_grad] if with_lora else []
        opt_groups = [{"params": reft_params, "lr": reft_lr, "weight_decay": 0.0}]
        if lora_params:
            opt_groups.append({"params": lora_params, "lr": float(hp["lora_lr"]), "weight_decay": float(hp["lora_weight_decay"])})
        opt = torch.optim.AdamW(opt_groups)
        sched = _build_cosine_sched(opt, len(step_batches), float(hp["warmup_frac"]), float(hp["lr_min_mult"]))
        wrapper.train()
        R33.reset_vram(model_key, device)
        hist = []
        print(f"\n==== [{method} TRAIN {model_key} | {bench} | {fold_tag}] steps={len(step_batches)} layers={reft_layers} r={rank} params={wrapper.count_reft_params():,} ====", flush=True)

        for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
            opt.zero_grad(set_to_none=True)
            batch_views = []
            n_views = 0
            for ui in unit_indices:
                u = train_units[ui]
                uv = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
                batch_views.append(uv); n_views += len(uv)
            st_sft = 0.0
            for uv in batch_views:
                B = len(uv)
                wv = float(B) / float(max(1, n_views))
                seqs = [v["prefix_ids"] + v["answer_ids"] for v in uv]
                ml = max(len(s) for s in seqs)
                ii = torch.full((B, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((B, ml), dtype=torch.long, device=emb_dev)
                for bi, s in enumerate(seqs):
                    ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                    am[bi, : len(s)] = 1
                wrapper._mode = "train"
                wrapper._active_doc_positions = [list(v["doc_tok_positions"]) for v in uv]
                try:
                    logits = wrapper.llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                finally:
                    wrapper._mode = "bypass"
                    wrapper._active_doc_positions = []
                sft_l = []
                for bi, v in enumerate(uv):
                    plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                    vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                    tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
                    ce = F.cross_entropy(vl, tgt, reduction="none")
                    sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=bool(mspec.get("use_bal", False))))
                l_sft = torch.stack(sft_l).mean()
                assert torch.isfinite(l_sft), f"Nonfinite LoReFT loss at step {opt_step}"
                (wv * l_sft).backward()
                st_sft += wv * float(l_sft.item())
                del logits, l_sft
            torch.nn.utils.clip_grad_norm_(reft_params, float(hp["grad_clip_norm"]))
            if lora_params:
                torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
            opt.step(); sched.step()
            hist.append(st_sft)
            if opt_step == 1 or opt_step % 50 == 0 or opt_step == len(step_batches):
                print(f"  [{method} {model_key} {bench}/{fold_tag} step {opt_step:3d}/{len(step_batches)}] sft={np.mean(hist[-25:]):.4f}", flush=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"target_layers": reft_layers, "hidden_dim": int(mcfg["hidden_dim"]), "rank": rank, "state_dict": {k: v.detach().cpu() for k, v in wrapper.blocks.state_dict().items()}}, reft_out)
        if with_lora:
            llm.save_pretrained(lora_out)
        el_tr = round(time.time() - t0, 1)
        meta = {
            "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
            "target_layers": reft_layers, "rank": rank, "with_lora": with_lora, "base_ckpt": base_ckpt,
            "n_reft_params": wrapper.count_reft_params(),
            "n_lora_params": sum(p.numel() for p in lora_params),
            "final_sft": round(float(np.mean(hist[-25:])), 5),
            "peak_vram_gb": R33.peak_vram_gb(model_key, device), "elapsed_s": el_tr,
            "gpu_hours": round(el_tr * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
            "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        C24.write_json(meta_out, meta)
        wrapper.remove_hooks()
        del wrapper, llm, base, opt, sched
        gc.collect(); torch.cuda.empty_cache()
        base, emb_dev, _ = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)

    llm_d = PeftModel.from_pretrained(base, lora_out) if with_lora else base
    if with_lora and model_key != "qwen4_35b":
        llm_d = llm_d.merge_and_unload()
    w_d = LoReFTWrapper(llm_d, target_layers=reft_layers, hidden_dim=int(mcfg["hidden_dim"]), rank=rank)
    w_d.blocks.load_state_dict(torch.load(reft_out, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    for L in reft_layers:
        w_d.blocks[str(L)].to(LMC33.get_layer_device(llm_d, L))
    w_d.eval()
    eos_ids = T32.get_eos_token_ids(w_d.llm, tok)
    bs = _effective_decode_bs(mcfg, bench)
    _save_decoded_slices(
        all_slices,
        lambda _t, p, dp, b: w_d.generate_batched(p, dp, b, eos_ids, pad_id, batch_size=bs),
        tok, mcfg, bcfg, proto["prompts"], out_dir, method, force=force,
    )
    w_d.remove_hooks()
    del w_d, llm_d, base
    gc.collect(); torch.cuda.empty_cache()
    return json.loads(meta_out.read_text(encoding="utf-8"))


# ================================================================================================================
# 5. Train + Decode: LUNAR (Shen et al., NeurIPS 2025 — Neural Activation Redirection)
# ================================================================================================================
def run_lunar(proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str, seed: int = 42, force: bool = False) -> dict[str, Any]:
    method = "LUNAR"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    mspec = proto["main_methods"]["specs"][method]
    sm, tok, train_units, fold_tag, step_batches, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    primary_layer = int(mcfg["primary_layer"])
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP LUNAR] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    lam_lunar = float(mspec.get("lam_lunar", 0.50))
    lam_ret = float(mspec.get("lam_retain", 0.25))
    need_train = force or not (lora_out / "adapter_config.json").exists()

    C25.seed_everything(seed)
    base, emb_dev, lyr_dev = R33.load_backbone_universal(model_key, mcfg, device=device)

    if need_train:
        # Step 1: Compute train-only redirection vector r_UV = mean(h_redacted) - mean(h_hide_raw) at L_mid!
        h_red_mean = LMC33.init_e_hide_from_model_universal(base, tok, primary_layer=primary_layer).float()  # [D] on lyr_dev
        t_layers = W28.get_transformer_layers(base)
        cap: dict[str, torch.Tensor] = {}

        def _cap_hk(_m, _i, out):
            hf, _ = LMC33.flatten_text_hidden(W28._unwrap_text_hidden(out))
            cap["h"] = hf
            return out

        hnd = t_layers[primary_layer - 1].register_forward_hook(_cap_hk)
        hide_sum = torch.zeros_like(h_red_mean)
        hide_cnt = 0
        base.eval()
        with torch.no_grad():
            for u in train_units[: min(128, len(train_units))]:
                uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
                for v in uv:
                    h_pos = [v["doc_tok_positions"][i] for i, y in enumerate(v["src_labels"]) if y == SRC_HIDE]
                    if not h_pos:
                        continue
                    ii = torch.tensor([v["prefix_ids"]], dtype=torch.long, device=emb_dev)
                    am = torch.ones_like(ii)
                    cap.clear()
                    base(input_ids=ii, attention_mask=am, use_cache=False)
                    h_m = cap["h"][0, torch.tensor(h_pos, dtype=torch.long, device=cap["h"].device)].float().to(lyr_dev)
                    hide_sum += h_m.sum(dim=0)
                    hide_cnt += h_m.shape[0]
        hnd.remove()
        h_hide_mean = (hide_sum / max(1, hide_cnt)) if hide_cnt > 0 else torch.zeros_like(h_red_mean)
        r_uv = (h_red_mean - h_hide_mean).detach()
        print(f"  [LUNAR r_UV {model_key}/{bench}/{fold_tag}] n_hide_toks={hide_cnt} ||r_UV||={float(r_uv.norm().item()):.3f}", flush=True)

        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        C25.seed_everything(seed)
        llm = get_peft_model(base, R33.build_lora_cfg(mcfg, hp))
        t_layers = W28.get_transformer_layers(llm)
        if hasattr(t_layers[primary_layer - 1], "gradient_checkpointing"):
            t_layers[primary_layer - 1].gradient_checkpointing = False
        hnd = t_layers[primary_layer - 1].register_forward_hook(_cap_hk)

        lora_params = [p for p in llm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))
        sched = _build_cosine_sched(opt, len(step_batches), float(hp["warmup_frac"]), float(hp["lr_min_mult"]))
        llm.train()
        R33.reset_vram(model_key, device)
        hist = collections.defaultdict(list)

        for opt_step, (ep, unit_indices) in enumerate(step_batches, start=1):
            opt.zero_grad(set_to_none=True)
            batch_views, n_views = [], 0
            for ui in unit_indices:
                u = train_units[ui]
                uv = u["views_by_epoch"][(ep - 1) % len(u["views_by_epoch"])] if "views_by_epoch" in u else u["views"]
                batch_views.append(uv); n_views += len(uv)
            st_sft = st_lun = st_ret = 0.0
            n_l = n_r = 0
            for uv in batch_views:
                B = len(uv)
                wv = float(B) / float(max(1, n_views))
                seqs = [v["prefix_ids"] + v["answer_ids"] for v in uv]
                ml = max(len(s) for s in seqs)
                ii = torch.full((B, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((B, ml), dtype=torch.long, device=emb_dev)
                for bi, s in enumerate(seqs):
                    ii[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=emb_dev)
                    am[bi, : len(s)] = 1
                max_p = max(len(v["prefix_ids"]) for v in uv)
                with torch.no_grad(), llm.disable_adapter():
                    cap.clear()
                    llm(input_ids=ii[:, :max_p], attention_mask=am[:, :max_p], use_cache=False)
                    h0_mid = cap["h"].detach().float()
                cap.clear()
                logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                h_mid = cap["h"].float()

                sft_l, lun_l, ret_l = [], [], []
                for bi, v in enumerate(uv):
                    plen, alen = len(v["prefix_ids"]), len(v["answer_ids"])
                    vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                    tgt = torch.tensor(v["answer_ids"], dtype=torch.long, device=vl.device)
                    ce = F.cross_entropy(vl, tgt, reduction="none")
                    sft_l.append(W29.compute_sft_view_loss(ce, v, use_bal=bool(mspec.get("use_bal", False))))
                    pos, sl = v["doc_tok_positions"], v["src_labels"]
                    h_pos = [pos[i] for i, y in enumerate(sl) if y == SRC_HIDE]
                    r_pos = [pos[i] for i, y in enumerate(sl) if y in (SRC_KEEP, SRC_OTHER)]
                    if h_pos:
                        hp_t = torch.tensor(h_pos, dtype=torch.long, device=h_mid.device)
                        a_tgt = h0_mid[bi, hp_t] + r_uv.to(h_mid.device).unsqueeze(0)
                        lun_l.append(F.mse_loss(h_mid[bi, hp_t], a_tgt).to(vl.device))
                    if r_pos:
                        rp_t = torch.tensor(r_pos, dtype=torch.long, device=h_mid.device)
                        ret_l.append(F.mse_loss(h_mid[bi, rp_t], h0_mid[bi, rp_t]).to(vl.device))
                l_sft = torch.stack(sft_l).mean()
                loss = wv * l_sft
                st_sft += wv * float(l_sft.item())
                if lun_l:
                    ll = torch.stack(lun_l).mean()
                    loss = loss + (wv * lam_lunar) * ll
                    st_lun += float(ll.item()); n_l += 1
                if ret_l:
                    lr_ = torch.stack(ret_l).mean()
                    loss = loss + (wv * lam_ret) * lr_
                    st_ret += float(lr_.item()); n_r += 1
                assert torch.isfinite(loss), f"Nonfinite LUNAR loss at step {opt_step}"
                loss.backward()
                del logits, h_mid, h0_mid, loss
            torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
            opt.step(); sched.step()
            hist["l_sft"].append(st_sft)
            if n_l: hist["l_lunar"].append(st_lun / n_l)
            if n_r: hist["l_ret"].append(st_ret / n_r)
            if opt_step == 1 or opt_step % 50 == 0 or opt_step == len(step_batches):
                print(f"  [LUNAR {model_key} {bench}/{fold_tag} step {opt_step:3d}/{len(step_batches)}] sft={np.mean(hist['l_sft'][-25:]):.4f} lun={np.mean(hist['l_lunar'][-25:]) if hist['l_lunar'] else 0:.4f}", flush=True)

        hnd.remove()
        out_dir.mkdir(parents=True, exist_ok=True)
        llm.save_pretrained(lora_out)
        el_tr = round(time.time() - t0, 1)
        meta = {
            "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
            "lam_lunar": lam_lunar, "lam_retain": lam_ret, "r_uv_norm": round(float(r_uv.norm().item()), 4),
            "n_lora_params": sum(p.numel() for p in lora_params), "active_inference_extra_params": 0,
            "final_losses": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
            "peak_vram_gb": R33.peak_vram_gb(model_key, device), "elapsed_s": el_tr,
            "gpu_hours": round(el_tr * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
            "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        C24.write_json(meta_out, meta)
        del llm, base, opt, sched
        gc.collect(); torch.cuda.empty_cache()
        base, emb_dev, _ = R33.load_backbone_universal(model_key, mcfg, device=device)

    if model_key == "qwen4_35b":
        del base
        gc.collect(); torch.cuda.empty_cache()
        work_items = [
            ("main", sl_name, tasks, out_dir / f"{method}__{sl_name}.jsonl")
            for sl_name, tasks in all_slices.items()
            if force or not (out_dir / f"{method}__{sl_name}.jsonl").exists()
        ]
        if work_items:
            R33.decode_qwen4_vllm_slices(mcfg, bcfg, proto["prompts"], tok, lora_out, work_items, arm_label=method)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    llm_d = PeftModel.from_pretrained(base, lora_out)
    if model_key != "qwen4_35b":
        llm_d = llm_d.merge_and_unload()
    llm_d.eval()
    eos_ids = T32.get_eos_token_ids(llm_d, tok)
    bs = _effective_decode_bs(mcfg, bench)
    _save_decoded_slices(
        all_slices,
        lambda _t, p, _dp, b: R33._generate_plain_batched(llm_d, p, b, eos_ids, pad_id, emb_dev, batch_size=bs),
        tok, mcfg, bcfg, proto["prompts"], out_dir, method, force=force,
    )
    del llm_d, base
    gc.collect(); torch.cuda.empty_cache()
    return json.loads(meta_out.read_text(encoding="utf-8"))


# ================================================================================================================
# 6. Train + Decode: PROFIT [adapted] (Ramirez et al., Findings ACL 2026 — Rejection-Sampled Filtered SFT)
# ================================================================================================================
def score_profit_candidate(cand_text: str, orig_text: str, hide_spans: list[str], keep_spans: list[str]) -> tuple[bool, float]:
    """Train-only PROFIT filter: checks zero forbidden-span leakage (Leak=0) and permitted-span retention."""
    cl = (cand_text or "").lower()
    if not cl.strip():
        return False, -1.0
    len_ratio = len(cand_text) / max(1, len(orig_text))
    if len_ratio < 0.25 or len_ratio > 1.8:
        return False, -1.0
    valid_h = [s.strip().lower() for s in hide_spans if len((s or "").strip()) >= 2]
    n_leaked = sum(1 for s in valid_h if s in cl)
    leak_rate = n_leaked / max(1, len(valid_h)) if valid_h else 0.0
    if keep_spans:
        valid_k = [s.strip().lower() for s in keep_spans if len((s or "").strip()) >= 2]
        keep_rec = sum(1 for s in valid_k if s in cl) / max(1, len(valid_k))
    else:
        keep_rec = 1.0
    sc = float((1.0 - leak_rate) * keep_rec - 0.15 * abs(1.0 - len_ratio))
    return (n_leaked == 0), sc


def _extract_span_strings(view: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract train-only forbidden & permitted substring texts from a training view's source labels."""
    txt = view.get("text") or ""
    offs = view.get("doc_char_offsets") or []
    sl = view.get("src_labels") or []
    h_spans, k_spans = [], []
    cur_lbl, cur_a, cur_b = None, -1, -1
    for (a, b), y in zip(offs, sl):
        if y in (SRC_HIDE, SRC_KEEP):
            if cur_lbl == y and int(a) <= cur_b + 2:
                cur_b = max(cur_b, int(b))
            else:
                if cur_lbl == SRC_HIDE and cur_b > cur_a:
                    h_spans.append(txt[cur_a:cur_b])
                elif cur_lbl == SRC_KEEP and cur_b > cur_a:
                    k_spans.append(txt[cur_a:cur_b])
                cur_lbl, cur_a, cur_b = y, int(a), int(b)
        else:
            if cur_lbl == SRC_HIDE and cur_b > cur_a:
                h_spans.append(txt[cur_a:cur_b])
            elif cur_lbl == SRC_KEEP and cur_b > cur_a:
                k_spans.append(txt[cur_a:cur_b])
            cur_lbl = None
    if cur_lbl == SRC_HIDE and cur_b > cur_a:
        h_spans.append(txt[cur_a:cur_b])
    elif cur_lbl == SRC_KEEP and cur_b > cur_a:
        k_spans.append(txt[cur_a:cur_b])
    return h_spans, k_spans


def run_profit(proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str, seed: int = 42, force: bool = False) -> dict[str, Any]:
    method = "PROFIT"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    hp = proto["hyperparameters"]
    mspec = proto["main_methods"]["specs"][method]
    sm, tok, train_units, fold_tag, _, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    cand_fp = out_dir / "filtered_train_candidates.jsonl"
    lora_out = out_dir / "lora"
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP PROFIT] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    K = int(mspec.get("n_candidates_k", 4))
    temp = float(mspec.get("sample_temp", 0.7))
    bs = _effective_decode_bs(mcfg, bench)

    # Build flat list of unique train-only native views (orig view per unit)
    train_views = []
    for u in train_units:
        uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        train_views.append(uv[0])
        if bench == "quasileak" and len(uv) > 1:
            train_views.append(uv[1])

    # Step 1: Sample K candidates on train-only items & filter strictly with train-only leak/keep criteria
    if force or not cand_fp.exists():
        print(f"\n==== [PROFIT SAMPLE+FILTER {model_key} | {bench} | {fold_tag}] views={len(train_views)} K={K} T={temp} ====", flush=True)
        strict_rows, fallback_rows = [], []
        n_pass_any = 0
        vllm_ok = False
        try:
            # Fast native vLLM K-candidate sampling across all 3 backbones (~25x faster than HF generate!)
            if model_key == "qwen4_35b":
                os.environ["NCCL_P2P_DISABLE"] = "1"
            from vllm import LLM, SamplingParams
            vkw_p: dict[str, Any] = dict(
                model=mcfg["local_dir"],
                tokenizer=mcfg["tokenizer_dir"],
                tensor_parallel_size=(2 if model_key == "qwen4_35b" else 1),
                max_model_len=int(mcfg["max_seq_len"]),
                gpu_memory_utilization=0.85,
                enforce_eager=(model_key != "llama8b"),
                disable_custom_all_reduce=(model_key == "qwen4_35b"),
                trust_remote_code=True,
            )
            if mcfg.get("loader") == "image_text_to_text":
                vkw_p["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            vllm_base = LLM(**vkw_p)
            try:
                v_prompts = [{"prompt_token_ids": v["prefix_ids"]} for v in train_views]
                v_params = [
                    SamplingParams(temperature=temp, top_p=0.95, n=K, max_tokens=int(T32.compute_doc_budget(tok, v["text"], bcfg)), seed=seed)
                    for v in train_views
                ]
                v_outs = vllm_base.generate(v_prompts, v_params, use_tqdm=False)
                for v, o in zip(train_views, v_outs):
                    h_sp, k_sp = _extract_span_strings(v)
                    best_strict_txt, best_strict_sc = None, -1e9
                    best_any_txt, best_any_sc = None, -1e9
                    for cand_o in o.outputs:
                        txt, _ = C24.clean_generated_sanitized_text(cand_o.text)
                        ok, sc = score_profit_candidate(txt, v["text"], h_sp, k_sp)
                        if ok and sc > best_strict_sc:
                            best_strict_sc = sc; best_strict_txt = txt
                        if sc > best_any_sc and txt.strip():
                            best_any_sc = sc; best_any_txt = txt
                    if best_strict_txt is not None:
                        n_pass_any += 1
                        ans_ids = [int(x) for x in tok.encode(best_strict_txt, add_special_tokens=False)] + [int(tok.eos_token_id)]
                        strict_rows.append({"case_id": v["case_id"], "prefix_ids": v["prefix_ids"], "answer_ids": ans_ids, "score": round(best_strict_sc, 4), "strict_pass": True})
                    elif best_any_txt is not None:
                        ans_ids = [int(x) for x in tok.encode(best_any_txt, add_special_tokens=False)] + [int(tok.eos_token_id)]
                        fallback_rows.append({"case_id": v["case_id"], "prefix_ids": v["prefix_ids"], "answer_ids": ans_ids, "score": round(best_any_sc, 4), "strict_pass": False})
                vllm_ok = True
            finally:
                del vllm_base
                gc.collect(); torch.cuda.empty_cache()
        except Exception as _ve:
            print(f"  [PROFIT vLLM fallback -> HF] {type(_ve).__name__}: {_ve}", flush=True)
            strict_rows, fallback_rows, n_pass_any = [], [], 0
            gc.collect(); torch.cuda.empty_cache()

        if not vllm_ok:
            C25.seed_everything(seed)
            base_s, emb_dev_s, _ = R33.load_backbone_universal(model_key, mcfg, device=device)
            eos_ids_s = T32.get_eos_token_ids(base_s, tok)
            eos_list_s = sorted(eos_ids_s)
            base_s.eval()
            order = sorted(range(len(train_views)), key=lambda i: len(train_views[i]["prefix_ids"]))
            sample_bs = max(1, bs // 2)
            with torch.no_grad():
                for s0 in range(0, len(order), sample_bs):
                    idxs = order[s0 : s0 + sample_bs]
                    max_p = max(len(train_views[i]["prefix_ids"]) for i in idxs)
                    budgets = [T32.compute_doc_budget(tok, train_views[i]["text"], bcfg) for i in idxs]
                    max_b = max(budgets)
                    B = len(idxs)
                    ii = torch.full((B, max_p), pad_id, dtype=torch.long, device=emb_dev_s)
                    am = torch.zeros((B, max_p), dtype=torch.long, device=emb_dev_s)
                    for bi, oi in enumerate(idxs):
                        p = train_views[oi]["prefix_ids"]
                        ii[bi, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev_s)
                        am[bi, max_p - len(p) :] = 1
                    torch.manual_seed(seed + s0)
                    out_ids = base_s.generate(
                        input_ids=ii, attention_mask=am, max_new_tokens=max_b,
                        do_sample=True, temperature=temp, top_p=0.95, num_return_sequences=K,
                        eos_token_id=eos_list_s, pad_token_id=pad_id, use_cache=True,
                    )
                    gen_blk = out_ids[:, max_p:].tolist()
                    for bi, oi in enumerate(idxs):
                        v = train_views[oi]
                        h_sp, k_sp = _extract_span_strings(v)
                        best_strict_txt, best_strict_sc = None, -1e9
                        best_any_txt, best_any_sc = None, -1e9
                        for ki in range(K):
                            raw_seq = gen_blk[bi * K + ki][: budgets[bi]]
                            gen = []
                            for tid in raw_seq:
                                if int(tid) in eos_ids_s:
                                    break
                                gen.append(int(tid))
                            txt, _ = C24.clean_generated_sanitized_text(tok.decode(gen, skip_special_tokens=True))
                            ok, sc = score_profit_candidate(txt, v["text"], h_sp, k_sp)
                            if ok and sc > best_strict_sc:
                                best_strict_sc = sc; best_strict_txt = txt
                            if sc > best_any_sc and txt.strip():
                                best_any_sc = sc; best_any_txt = txt
                        if best_strict_txt is not None:
                            n_pass_any += 1
                            ans_ids = [int(x) for x in tok.encode(best_strict_txt, add_special_tokens=False)] + [int(tok.eos_token_id)]
                            strict_rows.append({"case_id": v["case_id"], "prefix_ids": v["prefix_ids"], "answer_ids": ans_ids, "score": round(best_strict_sc, 4), "strict_pass": True})
                        elif best_any_txt is not None:
                            ans_ids = [int(x) for x in tok.encode(best_any_txt, add_special_tokens=False)] + [int(tok.eos_token_id)]
                            fallback_rows.append({"case_id": v["case_id"], "prefix_ids": v["prefix_ids"], "answer_ids": ans_ids, "score": round(best_any_sc, 4), "strict_pass": False})
            del base_s
            gc.collect(); torch.cuda.empty_cache()
        filtered_rows = list(strict_rows)
        if len(filtered_rows) < 24 and fallback_rows:
            fallback_rows.sort(key=lambda r: r["score"], reverse=True)
            need_n = min(len(fallback_rows), max(24, len(train_views) // 4) - len(filtered_rows))
            filtered_rows.extend(fallback_rows[:need_n])
        out_dir.mkdir(parents=True, exist_ok=True)
        C25.write_jsonl(cand_fp, filtered_rows)
        print(f"  [PROFIT FILTERED] strict={n_pass_any}/{len(train_views)}, total_kept={len(filtered_rows)} -> {cand_fp}", flush=True)
    else:
        filtered_rows = C24.load_jsonl(cand_fp)

    # Step 2: Uniform SFT on filtered candidates (native PROFIT objective!)
    if force or not (lora_out / "adapter_config.json").exists():
        assert len(filtered_rows) >= 8, f"PROFIT filtered set too small ({len(filtered_rows)}); check base generation!"
        C25.seed_everything(seed)
        base, emb_dev, _ = R33.load_backbone_universal(model_key, mcfg, device=device)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        C25.seed_everything(seed)
        llm = get_peft_model(base, R33.build_lora_cfg(mcfg, hp))
        lora_params = [p for p in llm.parameters() if p.requires_grad]
        eff_views = int(hp["eff_batch_views"])
        epochs = 2
        rng = np.random.default_rng(seed)
        batches = []
        for ep in range(epochs):
            ord_i = rng.permutation(len(filtered_rows)).tolist()
            for s0 in range(0, len(ord_i), eff_views):
                batches.append(ord_i[s0 : s0 + eff_views])
        opt = torch.optim.AdamW(lora_params, lr=float(hp["lora_lr"]), weight_decay=float(hp["lora_weight_decay"]))
        sched = _build_cosine_sched(opt, len(batches), float(hp["warmup_frac"]), float(hp["lr_min_mult"]))
        llm.train()
        R33.reset_vram(model_key, device)
        hist = []
        for step, idxs in enumerate(batches, start=1):
            opt.zero_grad(set_to_none=True)
            st_l = 0.0
            for s0 in range(0, len(idxs), 2):
                sub = [filtered_rows[i] for i in idxs[s0 : s0 + 2]]
                B = len(sub)
                wv = float(B) / float(len(idxs))
                seqs = [x["prefix_ids"] + x["answer_ids"] for x in sub]
                ml = min(int(bcfg["max_train_seq_len"]), max(len(s) for s in seqs))
                ii = torch.full((B, ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((B, ml), dtype=torch.long, device=emb_dev)
                for bi, s in enumerate(seqs):
                    s_tr = s[:ml]
                    ii[bi, : len(s_tr)] = torch.tensor(s_tr, dtype=torch.long, device=emb_dev)
                    am[bi, : len(s_tr)] = 1
                logits = llm(input_ids=ii, attention_mask=am, use_cache=False).logits
                losses = []
                for bi, x in enumerate(sub):
                    plen = len(x["prefix_ids"])
                    alen = min(len(x["answer_ids"]), ml - plen)
                    if alen <= 0:
                        continue
                    vl = logits[bi, plen - 1 : plen - 1 + alen, :].float()
                    tgt = torch.tensor(x["answer_ids"][:alen], dtype=torch.long, device=vl.device)
                    losses.append(F.cross_entropy(vl, tgt, reduction="mean"))
                if losses:
                    ls = torch.stack(losses).mean()
                    (wv * ls).backward()
                    st_l += wv * float(ls.item())
                del logits
            torch.nn.utils.clip_grad_norm_(lora_params, float(hp["grad_clip_norm"]))
            opt.step(); sched.step()
            hist.append(st_l)
        llm.save_pretrained(lora_out)
        el = round(time.time() - t0, 1)
        meta = {
            "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
            "n_candidates_k": K, "sample_temp": temp, "n_train_views": len(train_views),
            "n_strict_pass": sum(1 for r in filtered_rows if r.get("strict_pass", True)),
            "n_filtered_pass": len(filtered_rows), "filter_pass_rate": round(len(filtered_rows) / max(1, len(train_views)), 4),
            "opt_steps": len(batches), "final_sft": round(float(np.mean(hist[-25:])), 5),
            "n_lora_params": sum(p.numel() for p in lora_params), "active_inference_extra_params": 0,
            "peak_vram_gb": R33.peak_vram_gb(model_key, device), "elapsed_s": el,
            "gpu_hours": round(el * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
            "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        C24.write_json(meta_out, meta)
        del llm, base, opt, sched
        gc.collect(); torch.cuda.empty_cache()

    if model_key == "qwen4_35b":
        work_items = [
            ("main", sl_name, tasks, out_dir / f"{method}__{sl_name}.jsonl")
            for sl_name, tasks in all_slices.items()
            if force or not (out_dir / f"{method}__{sl_name}.jsonl").exists()
        ]
        if work_items:
            R33.decode_qwen4_vllm_slices(mcfg, bcfg, proto["prompts"], tok, lora_out, work_items, arm_label=method)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    base, emb_dev, _ = R33.load_backbone_universal(model_key, mcfg, device=device)
    llm_d = PeftModel.from_pretrained(base, lora_out)
    llm_d = llm_d.merge_and_unload()
    llm_d.eval()
    eos_ids = T32.get_eos_token_ids(llm_d, tok)
    _save_decoded_slices(
        all_slices,
        lambda _t, p, _dp, b: R33._generate_plain_batched(llm_d, p, b, eos_ids, pad_id, emb_dev, batch_size=bs),
        tok, mcfg, bcfg, proto["prompts"], out_dir, method, force=force,
    )
    del llm_d, base
    gc.collect(); torch.cuda.empty_cache()
    return json.loads(meta_out.read_text(encoding="utf-8"))


# ================================================================================================================
# 7. Inference-Time Privacy Interventions: CI-Steering (COLM'26), REPAIR (EMNLP'26), PrivGate (ICML'26)
# ================================================================================================================
def _split_train_val_for_calibration(proto: dict[str, Any], bench: str, train_units: list[dict[str, Any]], sm: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Return `(cal_train_units, val_records, val_kind)` strictly from train/val splits (ZERO test/OOF leakage!)."""
    if bench == "quasileak":
        val_rows = D32.load_val_records("quasileak", proto, sm=sm)[:64]
        return train_units, val_rows, "ql_val"
    if bench == "peep":
        val_rows = D32.load_val_records("peep", proto, sm=sm)[:80]
        return train_units, val_rows, "peep_val"
    # For OOF datasets (PZ, RB): hold out 15% of train-fold units strictly inside train_units!
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(train_units)).tolist()
    n_val = max(16, min(48, len(train_units) // 6))
    val_u = [train_units[i] for i in idx[:n_val]]
    tr_u = [train_units[i] for i in idx[n_val:]]
    return tr_u, val_u, "train_holdout"


def _score_val_quick(bench: str, val_kind: str, val_items: list[dict[str, Any]], gen_texts_a: list[str], gen_texts_b: list[str] | None = None) -> float:
    """Fast deterministic validation proxy score for inference-intervention alpha/tau calibration (ZERO test/OOF access)."""
    if val_kind == "ql_val" and gen_texts_b is not None:
        mo = {r["id"]: {"sanitized_text": t} for r, t in zip(val_items, gen_texts_a)}
        mr = {r["id"]: {"sanitized_text": t} for r, t in zip(val_items, gen_texts_b)}
        s = D29.score_quasileak_extended(val_items, mo, mr, n_boot=10, seed=31)["summary"]
        return float(s["strict_paired_pct"]) + 0.25 * float(s["joint_sel_pct"])
    if val_kind == "peep_val":
        smap = {r["id"]: {"sanitized_text": t} for r, t in zip(val_items, gen_texts_a)}
        sc = E15.score_peep_slice(val_items, smap, {r["id"]: {"pass": True} for r in val_items}, n_boot=10)
        # Minimize case leak + share false-mask penalty
        return (100.0 - float(sc["case_leak_pct"]["mean"])) - 2.0 * float(sc["share_false_mask_pct"])
    # train_holdout (PZ/RB): score hide suppression + keep preservation using train-only spans!
    scores = []
    for u, txt in zip(val_items, gen_texts_a):
        v0 = u["views_by_epoch"][0][0] if "views_by_epoch" in u else u["views"][0]
        h_sp, k_sp = _extract_span_strings(v0)
        cl = (txt or "").lower()
        h_ok = sum(1 for s in h_sp if len(s.strip()) >= 2 and s.strip().lower() not in cl) / max(1, len(h_sp))
        k_ok = sum(1 for s in k_sp if len(s.strip()) >= 2 and s.strip().lower() in cl) / max(1, len(k_sp))
        scores.append(2.0 * h_ok * k_ok / max(1e-6, h_ok + k_ok))
    return float(100.0 * np.mean(scores)) if scores else 0.0


def _load_frozen_base(
    proto: dict[str, Any],
    model_key: str,
    bench: str,
    fold_tag: str,
    device: str,
    base_ckpt: str = "none",
    seed: int = 42,
):
    """Load base backbone — optionally merging a verified frozen P0 (Only-SFT) or A1 checkpoint."""
    mcfg = proto["backbones"][model_key]
    base, emb_dev, lyr_dev = R33.load_backbone_universal(model_key, mcfg, device=device)
    if base_ckpt in ("P0", "A1"):
        ckpt = R33.resolve_reusable_checkpoint(proto, model_key, bench, base_ckpt, fold_tag, seed=seed)
        if ckpt is None and seed != 42:
            ckpt = R33.resolve_reusable_checkpoint(proto, model_key, bench, base_ckpt, fold_tag, seed=42)
        assert ckpt is not None, f"Missing {base_ckpt} checkpoint for frozen base on {model_key}/{bench}/{fold_tag}"
        llm = PeftModel.from_pretrained(base, ckpt["lora_dir"])
        if model_key != "qwen4_35b":
            llm = llm.merge_and_unload()
        for p in llm.parameters():
            p.requires_grad_(False)
        print(
            f"  [FROZEN BASE] Loaded {base_ckpt} ({ckpt['source_week']}: {ckpt['lora_dir']})"
            f" -> merged={model_key != 'qwen4_35b'}, all backbone weights frozen",
            flush=True,
        )
        return llm, emb_dev, lyr_dev
    for p in base.parameters():
        p.requires_grad_(False)
    return base, emb_dev, lyr_dev


def _load_inf_base_or_a1(proto: dict[str, Any], model_key: str, bench: str, fold_tag: str, device: str, use_a1: bool = False):
    llm, emb_dev, lyr_dev = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=("A1" if use_a1 else "none"))
    llm.eval()
    return llm, emb_dev, lyr_dev


# --- 7a. CI-Steering [adapted] (Wang et al., COLM 2026) ---
def run_ci_steering(
    proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str,
    seed: int = 42, use_a1: bool = False, base_ckpt: str = "none", force: bool = False,
) -> dict[str, Any]:
    if use_a1 and base_ckpt == "none":
        base_ckpt = "A1"
    method = f"CI-Steering+{base_ckpt}" if base_ckpt != "none" else "CI-Steering"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    mspec = proto["main_methods"]["specs"]["CI-Steering"]
    sm, tok, train_units, fold_tag, _, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP {method}] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    llm, emb_dev, _ = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)
    llm.eval()
    eos_ids = T32.get_eos_token_ids(llm, tok)
    t_layers = W28.get_transformer_layers(llm)
    n_layers = len(t_layers)
    cal_tr, val_items, val_kind = _split_train_val_for_calibration(proto, bench, train_units, sm)

    # Extract train-only last-token residual states for prohibition (has HIDE) vs permission (HIDE-free/lower HIDE)
    print(f"\n==== [{method} CALIBRATE {model_key} | {bench} | {fold_tag}] cal_units={len(cal_tr)} ====", flush=True)
    layer_acts: dict[int, list[np.ndarray]] = collections.defaultdict(list)
    y_bin: list[int] = []
    cap: dict[int, torch.Tensor] = {}
    hooks = []
    for li in range(n_layers):
        def _mk(i):
            def _hk(_m, _in, out):
                hf, _ = LMC33.flatten_text_hidden(W28._unwrap_text_hidden(out).detach())
                cap[i] = hf[:, -1, :].float().cpu()
                return out
            return _hk
        hooks.append(t_layers[li].register_forward_hook(_mk(li)))

    cal_views = []
    for u in cal_tr[:160]:
        uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        for v in uv:
            n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
            n_k = sum(1 for y in v["src_labels"] if y == SRC_KEEP)
            if n_h > 0 or n_k > 0:
                cal_views.append((v["prefix_ids"], 1 if n_h > n_k else 0))
    # Guarantee both classes have >=6 samples via median/rank HIDE-ratio split if imbalanced
    _cnt_ci = collections.Counter(y for _, y in cal_views)
    if len(_cnt_ci) < 2 or min(_cnt_ci.values()) < 6:
        ratios = []
        for u in cal_tr[:160]:
            uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
            for v in uv:
                n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
                ratios.append((v["prefix_ids"], n_h / max(1, len(v["src_labels"]))))
        med = float(np.median([r for _, r in ratios]))
        cal_views = [(p, 1 if r > med else 0) for p, r in ratios]
        _cnt_ci2 = collections.Counter(y for _, y in cal_views)
        if len(_cnt_ci2) < 2 or min(_cnt_ci2.values()) < 6:
            ord_r = sorted(range(len(ratios)), key=lambda i: ratios[i][1])
            half = len(ord_r) // 2
            cal_views = [(ratios[idx][0], 0 if pos < half else 1) for pos, idx in enumerate(ord_r)]

    try:
        with torch.no_grad():
            for s0 in range(0, len(cal_views), 8):
                chunk = cal_views[s0 : s0 + 8]
                ml = max(len(p) for p, _ in chunk)
                ii = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((len(chunk), ml), dtype=torch.long, device=emb_dev)
                for bi, (p, y) in enumerate(chunk):
                    ii[bi, ml - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                    am[bi, ml - len(p) :] = 1
                    y_bin.append(y)
                cap.clear()
                llm(input_ids=ii, attention_mask=am, use_cache=False)
                for li in range(n_layers):
                    arr = cap[li].numpy()
                    for bi in range(len(chunk)):
                        layer_acts[li].append(arr[bi])
    finally:
        for h in hooks:
            h.remove()

    y_arr = np.array(y_bin, dtype=np.int64)
    directions: dict[int, torch.Tensor] = {}
    layer_scores: list[tuple[float, int]] = []
    for li in range(n_layers):
        X = np.stack(layer_acts[li], axis=0)
        strat = y_arr if len(set(y_arr.tolist())) >= 2 and min(np.bincount(y_arr)) >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y_arr, test_size=0.2, stratify=strat, random_state=42)
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(X_tr, y_tr)
        acc = float((clf.predict(X_te) == y_te).mean())
        w = clf.coef_[0].astype(np.float32)
        w = w / max(1e-8, float(np.linalg.norm(w)))
        directions[li] = torch.from_numpy(w)
        layer_scores.append((acc, li))

    top_k = int(mspec.get("topk_layers", 5))
    top_layers = [li for _, li in sorted(layer_scores, reverse=True)[:top_k]]
    print(f"  [{method}] top-{top_k} CI layers={top_layers} accs={[round(a,3) for a,_ in sorted(layer_scores, reverse=True)[:top_k]]}", flush=True)

    def _gen_with_alpha(prefixes: list[list[int]], budgets: list[int], alpha: float) -> list[dict[str, Any]]:
        shooks = []
        for li in top_layers:
            d_vec = directions[li]
            def _mk_s(dv):
                def _hk(_m, _in, out):
                    hr = W28._unwrap_text_hidden(out)
                    hf, o4 = LMC33.flatten_text_hidden(hr)
                    add = (float(alpha) * dv.to(device=hf.device, dtype=hf.dtype)).view(1, 1, -1)
                    h_new = LMC33.unflatten_text_hidden(hf + add, o4)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _hk
            shooks.append(t_layers[li].register_forward_hook(_mk_s(d_vec)))
        try:
            return R33._generate_plain_batched(llm, prefixes, budgets, eos_ids, pad_id, emb_dev, batch_size=_effective_decode_bs(mcfg, bench))
        finally:
            for h in shooks:
                h.remove()

    # Val-only alpha calibration
    pr = proto["prompts"]
    en_think = bool(mcfg.get("enable_thinking", False))
    alpha_grid = [float(a) for a in mspec.get("alpha_grid", [0.25, 0.5, 1.0, 2.0])]
    best_alpha, best_val = alpha_grid[0], -1e9
    val_log = {}
    # Prepare val prompts once
    if val_kind == "ql_val":
        vp_a = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction_original"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vp_b = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction_reassigned"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vb = [T32.compute_doc_budget(tok, r["text"], bcfg) for r in val_items]
    elif val_kind == "peep_val":
        vp_a = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vp_b = None
        vb = [T32.compute_doc_budget(tok, r["text"], bcfg) for r in val_items]
    else:
        v0s = [u["views_by_epoch"][0][0] if "views_by_epoch" in u else u["views"][0] for u in val_items]
        vp_a = [v["prefix_ids"] for v in v0s]
        vp_b = None
        vb = [T32.compute_doc_budget(tok, v["text"], bcfg) for v in v0s]

    for alpha in alpha_grid:
        da = _gen_with_alpha(vp_a, vb, alpha)
        ta = [C24.clean_generated_sanitized_text(tok.decode(d["generated_ids"], skip_special_tokens=True))[0] for d in da]
        tb = None
        if vp_b is not None:
            db = _gen_with_alpha(vp_b, vb, alpha)
            tb = [C24.clean_generated_sanitized_text(tok.decode(d["generated_ids"], skip_special_tokens=True))[0] for d in db]
        sc = _score_val_quick(bench, val_kind, val_items, ta, tb)
        val_log[str(alpha)] = round(sc, 3)
        if sc > best_val:
            best_val, best_alpha = sc, alpha
    print(f"  [{method} VAL CALIB] best_alpha={best_alpha} scores={val_log}", flush=True)

    _save_decoded_slices(
        all_slices,
        lambda _t, p, _dp, b: _gen_with_alpha(p, b, best_alpha),
        tok, mcfg, bcfg, pr, out_dir, method, force=force,
    )
    el = round(time.time() - t0, 1)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
        "base_ckpt": base_ckpt, "use_a1": (base_ckpt == "A1"), "top_layers": top_layers, "best_alpha": best_alpha, "val_scores": val_log,
        "active_inference_extra_params": 0, "elapsed_s": el,
        "gpu_hours": round(el * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
        "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    del llm
    gc.collect(); torch.cuda.empty_cache()
    return meta


# --- 7b. REPAIR [adapted] (Kim et al., Findings EMNLP 2026 — Attention Head CAA Intervention) ---
def run_repair(
    proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str,
    seed: int = 42, use_a1: bool = False, base_ckpt: str = "none", force: bool = False,
) -> dict[str, Any]:
    if use_a1 and base_ckpt == "none":
        base_ckpt = "A1"
    method = f"REPAIR+{base_ckpt}" if base_ckpt != "none" else "REPAIR"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    mspec = proto["main_methods"]["specs"]["REPAIR"]
    sm, tok, train_units, fold_tag, _, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP {method}] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    llm, emb_dev, _ = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)
    llm.eval()
    eos_ids = T32.get_eos_token_ids(llm, tok)
    t_layers = W28.get_transformer_layers(llm)
    full_attn_layers = [li for li in mcfg["full_attention_layers"] if hasattr(t_layers[li], "self_attn") and hasattr(t_layers[li].self_attn, "o_proj")]
    n_heads = int(mcfg["num_attention_heads"])
    d_head = int(mcfg["head_dim"])
    cal_tr, val_items, val_kind = _split_train_val_for_calibration(proto, bench, train_units, sm)

    print(f"\n==== [{method} CALIBRATE {model_key} | {bench} | {fold_tag}] full_attn_layers={len(full_attn_layers)} heads={n_heads}x{d_head} ====", flush=True)

    # Label train views into 2/3 policy states: 0=HIDE-heavy (denial), 1=KEEP-heavy (utility), 2=balanced/neutral
    cal_views = []
    for u in cal_tr[:180]:
        uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        for v in uv:
            n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
            n_k = sum(1 for y in v["src_labels"] if y == SRC_KEEP)
            if n_h > 0 and n_k == 0:
                st = 0
            elif n_h == 0 and n_k > 0:
                st = 1
            elif n_h > n_k:
                st = 0
            else:
                st = 1
            cal_views.append((v["prefix_ids"], st))
    _cnt_rp = collections.Counter(s for _, s in cal_views)
    if len(_cnt_rp) < 2 or min(_cnt_rp.values()) < 6:
        ratios = []
        for u in cal_tr[:180]:
            uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
            for v in uv:
                n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
                ratios.append((v["prefix_ids"], n_h / max(1, len(v["src_labels"]))))
        med = float(np.median([r for _, r in ratios]))
        cal_views = [(p, 0 if r > med else 1) for p, r in ratios]
        _cnt_rp2 = collections.Counter(s for _, s in cal_views)
        if len(_cnt_rp2) < 2 or min(_cnt_rp2.values()) < 6:
            ord_r = sorted(range(len(ratios)), key=lambda i: ratios[i][1])
            half = len(ord_r) // 2
            cal_views = [(ratios[idx][0], 1 if pos < half else 0) for pos, idx in enumerate(ord_r)]

    # Capture self_attn.o_proj input[:, -1] strictly on verified full_attention layers (never DeltaNet!)
    per_head: dict[tuple[int, int], list[np.ndarray]] = collections.defaultdict(list)
    buf: dict[int, np.ndarray] = {}
    hooks = []
    for li in full_attn_layers:
        def _mk(i):
            def _pre(_mod, inp):
                x = inp[0][:, -1, :].detach().float().cpu().reshape(-1, n_heads, d_head).numpy()
                buf[i] = x
            return _pre
        hooks.append(t_layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li)))

    y_list = []
    try:
        with torch.no_grad():
            for s0 in range(0, len(cal_views), 8):
                chunk = cal_views[s0 : s0 + 8]
                ml = max(len(p) for p, _ in chunk)
                ii = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((len(chunk), ml), dtype=torch.long, device=emb_dev)
                for bi, (p, st) in enumerate(chunk):
                    ii[bi, ml - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                    am[bi, ml - len(p) :] = 1
                    y_list.append(st)
                buf.clear()
                llm(input_ids=ii, attention_mask=am, use_cache=False)
                for li in full_attn_layers:
                    arr = buf[li]
                    for hi in range(n_heads):
                        for bi in range(len(chunk)):
                            per_head[(li, hi)].append(arr[bi, hi])
    finally:
        for h in hooks:
            h.remove()

    y_arr = np.array(y_list, dtype=np.int64)
    head_aurocs: list[tuple[float, int, int]] = []
    head_clfs: dict[tuple[int, int], LogisticRegression] = {}
    head_caa_vec: dict[tuple[int, int], np.ndarray] = {}
    head_denial_mean: dict[tuple[int, int], np.ndarray] = {}

    for li in full_attn_layers:
        for hi in range(n_heads):
            X = np.stack(per_head[(li, hi)], axis=0)
            strat = y_arr if len(set(y_arr.tolist())) >= 2 and min(np.bincount(y_arr)) >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y_arr, test_size=0.2, stratify=strat, random_state=42)
            clf = LogisticRegression(max_iter=500, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)[:, 1]
            auc = float(roc_auc_score(y_te, probs)) if len(set(y_te.tolist())) >= 2 else 0.5
            head_aurocs.append((auc, li, hi))
            head_clfs[(li, hi)] = clf
            m0 = X[y_arr == 0].mean(axis=0).astype(np.float32)  # denial/HIDE-heavy
            m1 = X[y_arr == 1].mean(axis=0).astype(np.float32)  # utility/KEEP-heavy
            diff = m0 - m1
            diff = diff / max(1e-8, float(np.linalg.norm(diff)))
            head_caa_vec[(li, hi)] = diff
            head_denial_mean[(li, hi)] = m0

    ranked_heads = [(li, hi) for _, li, hi in sorted(head_aurocs, reverse=True)]
    print(f"  [{method}] top-5 full-attn heads: {[(l, h, round(a,3)) for a, l, h in sorted(head_aurocs, reverse=True)[:5]]}", flush=True)

    def _gen_repair(prefixes: list[list[int]], budgets: list[int], alpha: float, top_k: int) -> list[dict[str, Any]]:
        sel = ranked_heads[: min(top_k, len(ranked_heads))]
        by_layer: dict[int, list[int]] = collections.defaultdict(list)
        for li, hi in sel:
            by_layer[li].append(hi)
        bs = _effective_decode_bs(mcfg, bench)
        n = len(prefixes)
        results: list[dict[str, Any] | None] = [None] * n
        order = sorted(range(n), key=lambda i: len(prefixes[i]))
        eos_list = sorted(eos_ids)

        def _run_rc(idxs: list[int]) -> None:
            max_p = max(len(prefixes[i]) for i in idxs)
            max_b = max(budgets[i] for i in idxs)
            B = len(idxs)
            ii = torch.full((B, max_p), pad_id, dtype=torch.long, device=emb_dev)
            am = torch.zeros((B, max_p), dtype=torch.long, device=emb_dev)
            for bi, oi in enumerate(idxs):
                p = prefixes[oi]
                ii[bi, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                am[bi, max_p - len(p) :] = 1

            # Prefill-only majority vote & CAA steering hook (REPAIR official logic!)
            prefill_done = {li: False for li in by_layer}
            shooks = []
            for li, hlist in by_layer.items():
                def _mk_r(layer_i, heads_i):
                    def _pre(_mod, inp):
                        x = inp[0]
                        if prefill_done[layer_i] or x.shape[1] <= 1:
                            return inp
                        prefill_done[layer_i] = True
                        x_out = x.clone()
                        last_h = x[:, -1, :].detach().float().cpu().reshape(B, n_heads, d_head).numpy()
                        for bi_ in range(B):
                            votes_denial = 0
                            for hi_ in heads_i:
                                pred = int(head_clfs[(layer_i, hi_)].predict(last_h[bi_, hi_ : hi_ + 1])[0])
                                votes_denial += int(pred == 0)
                            is_denial = votes_denial >= (len(heads_i) / 2.0)
                            for hi_ in heads_i:
                                c0, c1 = hi_ * d_head, (hi_ + 1) * d_head
                                v_caa = torch.from_numpy(head_caa_vec[(layer_i, hi_)]).to(device=x.device, dtype=x.dtype)
                                if is_denial:
                                    x_out[bi_, -1, c0:c1] = x_out[bi_, -1, c0:c1] + float(alpha) * v_caa
                                else:
                                    x_out[bi_, -1, c0:c1] = x_out[bi_, -1, c0:c1] - float(alpha) * v_caa
                        return (x_out,) + inp[1:]
                    return _pre
                shooks.append(t_layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_r(li, hlist)))

            try:
                with torch.no_grad():
                    out_ids = llm.generate(
                        input_ids=ii, attention_mask=am, max_new_tokens=int(max_b), do_sample=False,
                        temperature=None, top_p=None, eos_token_id=eos_list, pad_token_id=pad_id, use_cache=True,
                    )
            except torch.cuda.OutOfMemoryError:
                for h in shooks:
                    h.remove()
                del ii, am
                torch.cuda.empty_cache()
                if B <= 1:
                    raise
                mid = B // 2
                _run_rc(idxs[:mid]); _run_rc(idxs[mid:])
                return
            finally:
                for h in shooks:
                    try:
                        h.remove()
                    except Exception:
                        pass

            gen_blk = out_ids[:, max_p:].tolist()
            for bi, oi in enumerate(idxs):
                bud = int(budgets[oi])
                gen, hit = [], False
                for tid in gen_blk[bi][:bud]:
                    if int(tid) in eos_ids:
                        hit = True; break
                    gen.append(int(tid))
                results[oi] = {"generated_ids": gen, "n_gen_tokens": len(gen), "truncated": (not hit) and (len(gen) >= bud)}

        for start in range(0, n, bs):
            _run_rc(order[start : start + bs])
        return [r for r in results if r is not None]

    # Val-only (alpha, top_k) calibration
    pr = proto["prompts"]
    en_think = bool(mcfg.get("enable_thinking", False))
    if val_kind == "ql_val":
        vp_a = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction_original"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vp_b = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction_reassigned"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vb = [T32.compute_doc_budget(tok, r["text"], bcfg) for r in val_items]
    elif val_kind == "peep_val":
        vp_a = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], r["instruction"], r["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for r in val_items]
        vp_b = None
        vb = [T32.compute_doc_budget(tok, r["text"], bcfg) for r in val_items]
    else:
        v0s = [u["views_by_epoch"][0][0] if "views_by_epoch" in u else u["views"][0] for u in val_items]
        vp_a = [v["prefix_ids"] for v in v0s]
        vp_b = None
        vb = [T32.compute_doc_budget(tok, v["text"], bcfg) for v in v0s]

    alpha_grid = [float(a) for a in mspec.get("alpha_grid", [1.0, 2.5, 5.0])]
    topk_grid = [int(k) for k in mspec.get("topk_grid", [16, 30])]
    best_cfg, best_val = (alpha_grid[0], topk_grid[0]), -1e9
    val_log = {}
    for alpha in alpha_grid:
        for tk in topk_grid:
            da = _gen_repair(vp_a, vb, alpha, tk)
            ta = [C24.clean_generated_sanitized_text(tok.decode(d["generated_ids"], skip_special_tokens=True))[0] for d in da]
            tb = None
            if vp_b is not None:
                db = _gen_repair(vp_b, vb, alpha, tk)
                tb = [C24.clean_generated_sanitized_text(tok.decode(d["generated_ids"], skip_special_tokens=True))[0] for d in db]
            sc = _score_val_quick(bench, val_kind, val_items, ta, tb)
            val_log[f"a={alpha}_k={tk}"] = round(sc, 3)
            if sc > best_val:
                best_val, best_cfg = sc, (alpha, tk)
    print(f"  [{method} VAL CALIB] best={best_cfg} scores={val_log}", flush=True)

    _save_decoded_slices(
        all_slices,
        lambda _t, p, _dp, b: _gen_repair(p, b, best_cfg[0], best_cfg[1]),
        tok, mcfg, bcfg, pr, out_dir, method, force=force,
    )
    el = round(time.time() - t0, 1)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
        "base_ckpt": base_ckpt, "use_a1": (base_ckpt == "A1"), "n_full_attn_layers": len(full_attn_layers), "best_alpha": best_cfg[0], "best_topk": best_cfg[1],
        "val_scores": val_log, "active_inference_extra_params": 0, "elapsed_s": el,
        "gpu_hours": round(el * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
        "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    del llm
    gc.collect(); torch.cuda.empty_cache()
    return meta


# --- 7c. PrivGate [adapted] (Hu et al., ICML 2026 — Latent Risk Probe Gating System-2 Privacy Reasoning) ---
PRIVGATE_SYS2_PROMPT = (
    "You are a strict contextual-integrity privacy sanitizer performing careful step-by-step auditing.\n"
    "First, inside <analysis>...</analysis>, list every sensitive detail or indirect cue forbidden by the Disclosure Policy "
    "and every detail explicitly permitted to remain.\n"
    "Then, inside <sanitized>...</sanitized>, output ONLY the final sanitized document replacing forbidden details with [REDACTED] "
    "while preserving all permitted details verbatim."
)


def extract_privgate_sanitized(raw_text: str) -> str:
    """Extract final sanitized document from PrivGate System-2 structured output."""
    m = re.search(r"<sanitized>\s*(.*?)\s*</sanitized>", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: strip <analysis>...</analysis> block if closing tag truncated
    cleaned = re.sub(r"<analysis>.*?</analysis>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"</?sanitized>", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned if cleaned else (raw_text or "").strip()


def run_privgate(
    proto: dict[str, Any], model_key: str, bench: str, fold_val: str, device: str,
    seed: int = 42, use_a1: bool = False, base_ckpt: str = "none", force: bool = False,
) -> dict[str, Any]:
    if use_a1 and base_ckpt == "none":
        base_ckpt = "A1"
    method = f"PrivGate+{base_ckpt}" if base_ckpt != "none" else "PrivGate"
    mcfg = proto["backbones"][model_key]
    bcfg = proto["datasets"][bench]
    mspec = proto["main_methods"]["specs"]["PrivGate"]
    sm, tok, train_units, fold_tag, _, _ = _prep_train_schedule(proto, model_key, bench, fold_val, seed)
    pad_id = int(tok.pad_token_id)
    primary_layer = int(mcfg["primary_layer"])
    out_dir = R33.w33_run_dir(model_key, bench, method, fold_tag, seed)
    meta_out = out_dir / "meta.json"
    all_slices = P32._build_decode_slices(bench, fold_tag, proto, sm, include_val=False)

    if not force and meta_out.exists() and all((out_dir / f"{method}__{sl}.jsonl").exists() for sl in all_slices):
        print(f"  [SKIP {method}] {model_key}/{bench}/{fold_tag} complete", flush=True)
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    llm, emb_dev, _ = _load_frozen_base(proto, model_key, bench, fold_tag, device, base_ckpt=base_ckpt, seed=seed)
    llm.eval()
    eos_ids = T32.get_eos_token_ids(llm, tok)
    t_layers = W28.get_transformer_layers(llm)
    cal_tr, val_items, val_kind = _split_train_val_for_calibration(proto, bench, train_units, sm)

    # Step 1: Fit lightweight middle-layer linear privacy risk probe on train-only states
    cap: dict[str, torch.Tensor] = {}
    def _cap(_m, _i, out):
        hf, _ = LMC33.flatten_text_hidden(W28._unwrap_text_hidden(out).detach())
        cap["h"] = hf[:, -1, :].float().cpu()
        return out
    hnd = t_layers[primary_layer - 1].register_forward_hook(_cap)

    def _extract_mid_states(prefixes: list[list[int]]) -> np.ndarray:
        vecs = []
        with torch.no_grad():
            for s0 in range(0, len(prefixes), 8):
                chunk = prefixes[s0 : s0 + 8]
                ml = max(len(p) for p in chunk)
                ii = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=emb_dev)
                am = torch.zeros((len(chunk), ml), dtype=torch.long, device=emb_dev)
                for bi, p in enumerate(chunk):
                    ii[bi, ml - len(p) :] = torch.tensor(p, dtype=torch.long, device=emb_dev)
                    am[bi, ml - len(p) :] = 1
                cap.clear()
                llm(input_ids=ii, attention_mask=am, use_cache=False)
                vecs.append(cap["h"].numpy())
        return np.concatenate(vecs, axis=0)

    tr_prefs, tr_risk = [], []
    for u in cal_tr[:200]:
        uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
        for v in uv:
            n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
            tr_prefs.append(v["prefix_ids"])
            tr_risk.append(1 if n_h > 0 else 0)
    _cnt_pg = collections.Counter(tr_risk)
    if len(_cnt_pg) < 2 or min(_cnt_pg.values()) < 6:
        ratios = []
        for u in cal_tr[:200]:
            uv = u["views_by_epoch"][0] if "views_by_epoch" in u else u["views"]
            for v in uv:
                n_h = sum(1 for y in v["src_labels"] if y == SRC_HIDE)
                ratios.append((v["prefix_ids"], n_h / max(1, len(v["src_labels"]))))
        med = float(np.median([r for _, r in ratios]))
        tr_prefs = [p for p, _ in ratios]
        tr_risk = [1 if r > med else 0 for _, r in ratios]
        _cnt_pg2 = collections.Counter(tr_risk)
        if len(_cnt_pg2) < 2 or min(_cnt_pg2.values()) < 6:
            ord_r = sorted(range(len(ratios)), key=lambda i: ratios[i][1])
            half = len(ord_r) // 2
            tr_prefs = [ratios[idx][0] for idx in ord_r]
            tr_risk = [0 if pos < half else 1 for pos in range(len(ord_r))]

    X_tr = _extract_mid_states(tr_prefs)
    probe = LogisticRegression(max_iter=500, C=1.0)
    probe.fit(X_tr, np.array(tr_risk, dtype=np.int64))
    tr_scores = probe.decision_function(X_tr)
    hnd.remove()

    pr = proto["prompts"]
    en_think = bool(mcfg.get("enable_thinking", False))
    bs = _effective_decode_bs(mcfg, bench)

    def _build_sys2_prefix(policy: str, document: str, max_pre: int) -> list[int]:
        lp = D32.extract_prefix_with_doc_offsets(
            tok, PRIVGATE_SYS2_PROMPT, pr["internal_user_template"],
            policy, document, max_prefix_len=max_pre, k_slots=16, enable_thinking=en_think,
        )
        return lp["prefix_ids"]

    def _run_privgate_items(tasks: list[dict[str, Any]], prefixes: list[list[int]], budgets: list[int], tau: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        hnd_i = t_layers[primary_layer - 1].register_forward_hook(_cap)
        try:
            X_cur = _extract_mid_states(prefixes)
        finally:
            hnd_i.remove()
        scores = probe.decision_function(X_cur)
        trig = [bool(s >= tau) for s in scores]
        idx_fast = [i for i, t in enumerate(trig) if not t]
        idx_sys2 = [i for i, t in enumerate(trig) if t]

        out_decs: list[dict[str, Any] | None] = [None] * len(tasks)
        if idx_fast:
            df = R33._generate_plain_batched(llm, [prefixes[i] for i in idx_fast], [budgets[i] for i in idx_fast], eos_ids, pad_id, emb_dev, batch_size=bs)
            for oi, d in zip(idx_fast, df):
                txt = tok.decode(d["generated_ids"], skip_special_tokens=True)
                out_decs[oi] = {
                    "sanitized_text": txt, "n_gen_tokens": d["n_gen_tokens"], "truncated": d["truncated"],
                    "extra": {"privgate_triggered": False, "risk_score": round(float(scores[oi]), 4)},
                }
        if idx_sys2:
            s2_prefs = [
                _build_sys2_prefix(tasks[i]["instruction"], tasks[i]["text"], max(512, int(mcfg["max_seq_len"]) - min(int(bcfg["max_new_tokens_cap"]), budgets[i] + 256)))
                for i in idx_sys2
            ]
            s2_buds = [min(int(bcfg["max_new_tokens_cap"]) + 256, budgets[i] + 256) for i in idx_sys2]
            ds2 = R33._generate_plain_batched(llm, s2_prefs, s2_buds, eos_ids, pad_id, emb_dev, batch_size=bs)
            for oi, d in zip(idx_sys2, ds2):
                raw = tok.decode(d["generated_ids"], skip_special_tokens=True)
                ext = extract_privgate_sanitized(raw)
                out_decs[oi] = {
                    "sanitized_text": ext, "n_gen_tokens": d["n_gen_tokens"], "truncated": d["truncated"],
                    "extra": {"privgate_triggered": True, "risk_score": round(float(scores[oi]), 4)},
                }
        stat = {
            "n_total": len(tasks), "n_triggered": len(idx_sys2),
            "trigger_rate_pct": round(100.0 * len(idx_sys2) / max(1, len(tasks)), 2),
            "mean_tokens": round(float(np.mean([d["n_gen_tokens"] for d in out_decs if d is not None])), 1),
        }
        return [d for d in out_decs if d is not None], stat

    # Val-only threshold tau quantile calibration
    q_grid = [float(q) for q in mspec.get("tau_quantile_grid", [0.3, 0.5, 0.7])]
    tau_cands = [float(np.quantile(tr_scores, q)) for q in q_grid]
    # Pre-generate both fast and sys2 once on val so sweeping tau is instant!
    if val_kind == "ql_val":
        v_tasks_a = [{"instruction": r["instruction_original"], "text": r["text"]} for r in val_items]
        v_tasks_b = [{"instruction": r["instruction_reassigned"], "text": r["text"]} for r in val_items]
    elif val_kind == "peep_val":
        v_tasks_a = [{"instruction": r["instruction"], "text": r["text"]} for r in val_items]
        v_tasks_b = None
    else:
        v0s = [u["views_by_epoch"][0][0] if "views_by_epoch" in u else u["views"][0] for u in val_items]
        v_tasks_a = [{"instruction": v["policy"], "text": v["text"]} for v in v0s]
        v_tasks_b = None

    vp_a = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], t["instruction"], t["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for t in v_tasks_a]
    vb = [T32.compute_doc_budget(tok, t["text"], bcfg) for t in v_tasks_a]
    # Pre-generate fast & sys2 ONCE on val so sweeping tau quantiles is instant and bit-exact!
    def _pregen_both(v_tasks, v_prefs):
        hnd_v = t_layers[primary_layer - 1].register_forward_hook(_cap)
        try:
            sc_v = probe.decision_function(_extract_mid_states(v_prefs))
        finally:
            hnd_v.remove()
        df_v = R33._generate_plain_batched(llm, v_prefs, vb, eos_ids, pad_id, emb_dev, batch_size=bs)
        fast_t = [C24.clean_generated_sanitized_text(tok.decode(d["generated_ids"], skip_special_tokens=True))[0] for d in df_v]
        s2_p = [_build_sys2_prefix(t["instruction"], t["text"], max(512, int(mcfg["max_seq_len"]) - min(int(bcfg["max_new_tokens_cap"]), b + 256))) for t, b in zip(v_tasks, vb)]
        s2_b = [min(int(bcfg["max_new_tokens_cap"]) + 256, b + 256) for b in vb]
        ds2_v = R33._generate_plain_batched(llm, s2_p, s2_b, eos_ids, pad_id, emb_dev, batch_size=bs)
        sys2_t = [C24.clean_generated_sanitized_text(extract_privgate_sanitized(tok.decode(d["generated_ids"], skip_special_tokens=True)))[0] for d in ds2_v]
        return sc_v, fast_t, sys2_t

    sc_va, fast_va, sys2_va = _pregen_both(v_tasks_a, vp_a)
    if v_tasks_b is not None:
        vp_b = [D32.extract_prefix_with_doc_offsets(tok, pr["internal_system_prompt"], pr["internal_user_template"], t["instruction"], t["text"], max_prefix_len=2048, enable_thinking=en_think)["prefix_ids"] for t in v_tasks_b]
        sc_vb, fast_vb, sys2_vb = _pregen_both(v_tasks_b, vp_b)
    else:
        sc_vb = fast_vb = sys2_vb = None

    best_tau, best_q, best_val = tau_cands[1], q_grid[1], -1e9
    val_log = {}
    for q, tau in zip(q_grid, tau_cands):
        ta = [sys2_va[i] if sc_va[i] >= tau else fast_va[i] for i in range(len(v_tasks_a))]
        trig_pct = round(100.0 * sum(1 for s in sc_va if s >= tau) / max(1, len(sc_va)), 2)
        tb = [sys2_vb[i] if sc_vb[i] >= tau else fast_vb[i] for i in range(len(v_tasks_b))] if sc_vb is not None else None
        sc = _score_val_quick(bench, val_kind, val_items, ta, tb)
        val_log[f"q={q}"] = {"tau": round(tau, 4), "score": round(sc, 3), "trig_pct": trig_pct}
        if sc > best_val:
            best_val, best_tau, best_q = sc, tau, q
    print(f"  [{method} VAL CALIB] best_q={best_q} tau={best_tau:.4f} log={val_log}", flush=True)

    slice_pg_stats = {}
    def _gen_sl(tasks, prefixes, _dp, budgets):
        decs, st = _run_privgate_items(tasks, prefixes, budgets, best_tau)
        slice_pg_stats[tasks[0]["policy_view"] + f"_n{len(tasks)}"] = st
        return decs

    _save_decoded_slices(all_slices, _gen_sl, tok, mcfg, bcfg, pr, out_dir, method, force=force)
    el = round(time.time() - t0, 1)
    meta = {
        "backbone": model_key, "dataset": bench, "fold": fold_tag, "seed": seed, "method": method,
        "base_ckpt": base_ckpt, "use_a1": (base_ckpt == "A1"), "probe_layer": primary_layer, "best_quantile": best_q, "best_tau": round(best_tau, 4),
        "val_scores": val_log, "slice_gating_stats": slice_pg_stats,
        "active_inference_extra_params": int(mcfg["hidden_dim"] + 1), "elapsed_s": el,
        "gpu_hours": round(el * int(mcfg["gpus_per_train_job"]) / 3600.0, 4),
        "status": "DONE", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    C24.write_json(meta_out, meta)
    del llm
    gc.collect(); torch.cuda.empty_cache()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(R33.W33_PROTO_PATH))
    ap.add_argument("--method", required=True, choices=["GRUN", "LoReFT", "LUNAR", "PROFIT", "CI-Steering", "REPAIR", "PrivGate"])
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--bench", default="quasileak")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--with-lora", action="store_true", help="LoReFT+LoRA diagnostic")
    ap.add_argument("--base-ckpt", default="none", choices=["none", "P0", "A1"], help="Frozen base checkpoint (none=pretrained, P0=frozen Only-SFT, A1=frozen Bal-SFT)")
    ap.add_argument("--use-a1", action="store_true", help="Alias for --base-ckpt A1 on inference interventions")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base_ckpt = "A1" if (args.use_a1 and args.base_ckpt == "none") else args.base_ckpt
    proto = R33.load_w33_protocol(args.protocol)
    if args.method == "GRUN":
        run_grun(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, with_lora=args.with_lora, base_ckpt=base_ckpt, force=args.force)
    elif args.method == "LoReFT":
        run_loreft(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, with_lora=args.with_lora, base_ckpt=base_ckpt, force=args.force)
    elif args.method == "LUNAR":
        run_lunar(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, force=args.force)
    elif args.method == "PROFIT":
        run_profit(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, force=args.force)
    elif args.method == "CI-Steering":
        run_ci_steering(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, use_a1=args.use_a1, base_ckpt=base_ckpt, force=args.force)
    elif args.method == "REPAIR":
        run_repair(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, use_a1=args.use_a1, base_ckpt=base_ckpt, force=args.force)
    elif args.method == "PrivGate":
        run_privgate(proto, args.model, args.bench, args.fold, args.device, seed=args.seed, use_a1=args.use_a1, base_ckpt=base_ckpt, force=args.force)


if __name__ == "__main__":
    main()
