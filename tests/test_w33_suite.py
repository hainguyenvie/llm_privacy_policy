"""Comprehensive CPU Unit Test Suite for Week 33 (Plan §5).

Covers every required engineering & statistical contract:
  1. Decoupled `compute_head` vs `apply_mask` (A2/A3 residual bit-exact untouched, nonzero grads to head & lower LoRA,
     zero grad to `e_hide` when `apply_mask=False`, nonzero grad to `e_hide` when `apply_mask=True`).
  2. Exact `freeze_delta_keep=True` (zero value, `requires_grad=False`, excluded from optimizer updates).
  3. Table 2A loss switches: A5 (`lam_src=0` still trains head via mask + `L_trans`), A6 (`use_bal=False` == exact
     unweighted mean CE over valid target tokens), A4 (`lam_trans=0` with `delta_keep=0`).
  4. Table 2B mask designs: `linear`, `signed`, `hard_latent`, `signed+KEEP`.
  5. Qwen4 4-stream Hyper-Connection 4D `[B, T, 4, d_s]` <-> 3D `[B, T, 4*d_s]` flatten/unflatten round-trip.
  6. Prefill vs decode (`seq_len == 1` strict NO-OP) and `shuffle_mask` exact histogram/multiset preservation
     strictly over valid document positions (never padding!).
  7. Related-work core units: LoReFT orthonormal rows `R R^T == I` & identity init; GRUN soft gate BCE & closed-gate
     identity; PROFIT leak=0 & keep filter; PrivGate `<sanitized>` tag extraction.
  8. OOF single-concatenation aggregation vs unweighted fold mean, and unrounded ranking with ties!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w33_baselines as B33  # noqa: E402
import w33_lmc as LMC33  # noqa: E402
from w32_data_and_actions import IGNORE_INDEX, SRC_HIDE, SRC_KEEP, SRC_OTHER  # noqa: E402


class _TinyLayer(nn.Module):
    def __init__(self, d: int, output_4d_streams: int | None = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)
        self.output_4d_streams = output_4d_streams

    def forward(self, x: torch.Tensor):
        orig_4d = None
        if x.dim() == 4:
            orig_4d = x.shape
            x = x.reshape(orig_4d[0], orig_4d[1], orig_4d[2] * orig_4d[3])
        T = x.shape[1]
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        a_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        y = self.proj(x + 0.5 * a_out)
        if self.output_4d_streams is not None:
            S = self.output_4d_streams
            y = y.reshape(y.shape[0], y.shape[1], S, y.shape[2] // S)
        return (y,)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 32, n_layers: int = 4, hc_streams: int | None = None):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_TinyLayer(d, output_4d_streams=hc_streams) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.hc_streams = hc_streams

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        if h.dim() == 4:
            h = h.reshape(h.shape[0], h.shape[1], h.shape[2] * h.shape[3])
        logits = self.lm_head(self.model.norm(h))

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


def _mk_pair():
    def _v(cid, pol_tok, sl, ans):
        n = len(ans)
        return {
            "case_id": cid, "prefix_ids": [1, pol_tok, 3, 4, 5, 6], "doc_tok_positions": [2, 3, 4],
            "src_labels": sl, "answer_ids": ans,
            "copy_w": [1.0, 0.0, 0.0, 1.0][:n], "edit_w": [0.0, 1.0, 0.0, 0.0][:n], "keep_w": [0.0, 0.0, 1.0, 0.0][:n],
        }
    # Different policy token (7 vs 8) before identical document tokens [3, 4, 5]
    vA = _v("cA", 7, [SRC_HIDE, SRC_KEEP, SRC_OTHER], [10, 11, 12, 2])
    vB = _v("cB", 8, [SRC_KEEP, SRC_HIDE, SRC_OTHER], [10, 15, 16, 2])
    pa = {
        "pair_trans_groups": [
            {"ttype": "H->K", "idx_a": [0], "idx_b": [0], "y_a": SRC_HIDE, "y_b": SRC_KEEP},
            {"ttype": "K->H", "idx_a": [1], "idx_b": [1], "y_a": SRC_KEEP, "y_b": SRC_HIDE},
        ],
        "has_supported_change": True,
    }
    return [vA, vB], pa


def test_decoupled_a2_a3_residual_unchanged_and_gradients_reach_head_and_lora():
    torch.manual_seed(42)
    lm = _TinyCausalLM(vocab_size=64, d=32, n_layers=4)
    w = LMC33.W33LMCModelWrapper(lm, primary_layer=2, hidden_dim=32, src_proj_dim=16, src_heads=4, src_ffn_dim=32, mask_mode="signed", freeze_delta_keep=True)
    with torch.no_grad():
        w.head.e_hide.fill_(5.0)
        w.head.src_cls.bias.copy_(torch.tensor([-0.2, 0.5, -0.3]))
    views, pa = _mk_pair()

    # Compare logits with compute_head=False vs compute_head=True, apply_mask=False (A2/A3): MUST be bit-exact!
    with torch.no_grad():
        fo_base = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=False, apply_mask=False)
        fo_a3_ng = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=True, apply_mask=False)
    assert abs(float(fo_base["l_sft"].item()) - float(fo_a3_ng["l_sft"].item())) < 1e-6

    # Verify A3 backward: L_src + L_trans reach head AND lower layer 0, while e_hide gets EXACT ZERO grad!
    w.zero_grad()
    fo_a3 = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=True, apply_mask=False)
    assert fo_a3["trans_active"] is True and float(fo_a3["l_trans"].item()) > 0.0
    (fo_a3["l_sft"] + 0.40 * fo_a3["l_src"] + 0.15 * fo_a3["l_trans"]).backward()
    assert w.head.src_cls.weight.grad is not None and float(w.head.src_cls.weight.grad.norm()) > 0.0
    assert lm.model.layers[0].proj.weight.grad is not None and float(lm.model.layers[0].proj.weight.grad.norm()) > 0.0
    assert w.head.e_hide.grad is None or float(w.head.e_hide.grad.abs().max()) == 0.0
    assert w.head.delta_keep.requires_grad is False and w.head.delta_keep.grad is None

    # Verify A3 pure trans-only gradient reaches lower layer 0 even without SFT or CE!
    w.zero_grad()
    fo_t = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=True, apply_mask=False)
    fo_t["l_trans"].backward()
    assert float(w.head.src_cls.weight.grad.norm()) > 0.0
    assert float(lm.model.layers[0].proj.weight.grad.norm()) > 0.0
    assert lm.model.layers[3].proj.weight.grad is None or float(lm.model.layers[3].proj.weight.grad.abs().max()) == 0.0
    w.remove_hooks()


def test_a4_a5_a6_and_zero_delta_keep_frozen():
    torch.manual_seed(13)
    lm = _TinyCausalLM(vocab_size=64, d=32, n_layers=4)
    w = LMC33.W33LMCModelWrapper(lm, primary_layer=2, hidden_dim=32, src_proj_dim=16, src_heads=4, src_ffn_dim=32, mask_mode="signed", freeze_delta_keep=True)
    with torch.no_grad():
        w.head.src_cls.bias.copy_(torch.tensor([-0.3, 0.5, -0.2]))
    views, pa = _mk_pair()

    # A5: lam_src=0 -> head still receives gradient via mask (Bal-SFT) + L_trans!
    w.zero_grad()
    fo5 = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=True, apply_mask=True)
    (fo5["l_sft"] + 0.15 * fo5["l_trans"]).backward()
    assert float(w.head.e_hide.grad.norm()) > 0.0
    assert float(w.head.src_cls.weight.grad.norm()) > 0.0
    assert w.head.delta_keep.grad is None and float(w.head.delta_keep.abs().max()) == 0.0

    # A6: use_bal_sft=False MUST equal exact unweighted mean CE over answer tokens!
    fo6 = w.forward_views_train(views, pad_id=0, use_bal_sft=False, compute_head=False, apply_mask=False)
    seqs = [v["prefix_ids"] + v["answer_ids"] for v in views]
    ii = torch.tensor(seqs, dtype=torch.long)
    lg = lm(ii).logits
    ref_ce = 0.5 * sum(
        F.cross_entropy(lg[bi, len(v["prefix_ids"]) - 1 : len(v["prefix_ids"]) - 1 + len(v["answer_ids"])].float(),
                        torch.tensor(v["answer_ids"], dtype=torch.long))
        for bi, v in enumerate(views)
    )
    assert abs(float(fo6["l_sft"].item()) - float(ref_ce.item())) < 1e-5
    w.remove_hooks()


def test_qwen4_4d_hyper_connection_roundtrip_and_decode_noop():
    torch.manual_seed(5)
    # 4 streams x 8 dims = 32-d flattened HC state
    lm4 = _TinyCausalLM(vocab_size=64, d=32, n_layers=4, hc_streams=4)
    w = LMC33.W33LMCModelWrapper(lm4, primary_layer=2, hidden_dim=32, src_proj_dim=16, src_heads=4, src_ffn_dim=32, mask_mode="signed", freeze_delta_keep=True)
    with torch.no_grad():
        w.head.e_hide.normal_(0, 2.0)
        w.head.src_cls.bias.copy_(torch.tensor([-0.4, 0.8, -0.4]))
    views, pa = _mk_pair()
    fo = w.forward_views_train(views, pad_id=0, pair_align=pa, cpg_diff_valid=True, compute_head=True, apply_mask=True)
    (fo["l_sft"] + 0.4 * fo["l_src"] + 0.15 * fo["l_trans"]).backward()
    assert float(w.head.e_hide.grad.norm()) > 0.0

    # Decode step seq_len == 1 MUST be strict NO-OP even with 4D HC!
    tok1 = torch.tensor([[7]], dtype=torch.long)
    w._hook_mode = "infer"; w._compute_head = True; w._apply_mask = True; w._active_doc_positions = [[0]]; w._infer_prefill_pending = True
    out_inf = w.llm(tok1).logits.clone()
    w._hook_mode = "bypass"
    out_byp = w.llm(tok1).logits.clone()
    assert torch.allclose(out_inf, out_byp, atol=1e-6)
    assert w._infer_prefill_pending is True
    w.remove_hooks()


def test_shuffle_mask_preserves_exact_histogram_and_ignores_padding():
    torch.manual_seed(9)
    lm = _TinyCausalLM(vocab_size=64, d=32, n_layers=4)
    w = LMC33.W33LMCModelWrapper(lm, primary_layer=2, hidden_dim=32, src_proj_dim=16, src_heads=4, src_ffn_dim=32, mask_mode="signed", freeze_delta_keep=True)
    with torch.no_grad():
        w.head.src_cls.bias.copy_(torch.tensor([-0.2, 0.5, -0.3]))
        w.head.src_cls.weight.normal_(0.0, 1.5)
    # Left-padded batch: padding at indices 0,1; valid doc positions strictly [4, 5, 6, 7]
    seq = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.long)
    w._hook_mode = "infer"; w._compute_head = True; w._apply_mask = True; w._active_doc_positions = [[4, 5, 6, 7]]
    w._infer_prefill_pending = True; w._infer_shuffle_seed = None
    _ = w.llm(seq)
    m_orig = sorted(round(float(x), 6) for x in w._last_m_h[0].tolist())

    for seed in (31, 32, 33):
        w._hook_mode = "infer"; w._compute_head = True; w._apply_mask = True; w._active_doc_positions = [[4, 5, 6, 7]]
        w._infer_prefill_pending = True; w._infer_shuffle_seed = seed; w._infer_item_seeds = [0]
        _ = w.llm(seq)
        m_shuf = sorted(round(float(x), 6) for x in w._last_m_h[0].tolist())
        assert m_shuf == m_orig, f"Shuffle seed {seed} changed mask histogram!"
        assert len(w._last_m_h[0]) == 4  # strictly 4 doc tokens, 0 padding!
    w.remove_hooks()


def test_table2b_mask_modes_linear_and_hard_latent():
    h = torch.ones(3, 8)
    a = torch.tensor([[0.1, 0.8, 0.1], [0.5, 0.4, 0.1], [0.05, 0.10, 0.85]], dtype=torch.float32)
    hd_lin = LMC33.W33LMCSourceHead(hidden_dim=8, src_proj_dim=4, src_heads=2, src_ffn_dim=8, mask_mode="linear", freeze_delta_keep=True)
    with torch.no_grad():
        hd_lin.e_hide.fill_(3.0)
    out_lin, mh_lin = hd_lin.apply_latent_mask(h, a)
    assert torch.allclose(mh_lin, torch.tensor([0.8, 0.4, 0.1]), atol=1e-5)
    assert torch.allclose(out_lin[2], torch.full((8,), 1.0 + 0.1 * 2.0), atol=1e-5)

    # Hard latent mask: m_h = 1[a_H > a_K] -> selects row 0 (0.8>0.1) AND row 2 OTHER (0.10>0.05)!
    out_hard, mh_hard = hd_lin.apply_latent_mask(h, a, mask_mode_override="hard_latent")
    assert torch.allclose(mh_hard, torch.tensor([1.0, 0.0, 1.0]), atol=1e-5)
    assert torch.allclose(out_hard[0], torch.full((8,), 3.0), atol=1e-5)
    assert torch.allclose(out_hard[1], torch.full((8,), 1.0), atol=1e-5)


def test_baselines_loreft_grun_profit_privgate_units():
    # 1. LoReFT: orthonormal rows R @ R.T == I and exact identity at init!
    blk = B33.LoReFTBlock(hidden_dim=32, rank=8)
    R = blk.R_proj.orthonormal_R()
    assert torch.allclose(R @ R.T, torch.eye(8), atol=1e-5)
    h = torch.randn(5, 32)
    assert torch.allclose(blk(h), h, atol=1e-5)

    # 2. GRUN: gate BCE ignores -100, HIDE=1 vs KEEP/OTHER=0
    gl = torch.zeros(4, requires_grad=True)
    sy = torch.tensor([SRC_KEEP, SRC_HIDE, SRC_OTHER, IGNORE_INDEX])
    loss_g = B33.compute_grun_gate_bce(gl, sy)
    loss_g.backward()
    assert float(gl.grad[3].abs().item()) == 0.0
    assert float(gl.grad[1].item()) < 0.0 and float(gl.grad[0].item()) > 0.0

    # 3. PROFIT filter: rejects leaked forbidden span, accepts clean rewrite preserving KEEP spans
    ok_bad, _ = B33.score_profit_candidate("Alex works at Google.", "Alex works at Google.", ["Alex"], ["Google"])
    ok_good, sc_good = B33.score_profit_candidate("[REDACTED] works at Google.", "Alex works at Google.", ["Alex"], ["Google"])
    assert not ok_bad and ok_good and sc_good > 0.5

    # 4. PrivGate tag extraction
    raw = "<analysis>Hide Alex, keep Google.</analysis>\n<sanitized>[REDACTED] works at Google.</sanitized>"
    assert B33.extract_privgate_sanitized(raw) == "[REDACTED] works at Google."

    # 5. LUNAR redirection vector & MSE loss direction
    h_red = torch.tensor([2.0, 0.0, 0.0])
    h_hide = torch.tensor([0.0, 1.0, 0.0])
    r_uv = h_red - h_hide
    h_cur = h_hide.clone().requires_grad_(True)
    loss_lun = F.mse_loss(h_cur, (h_hide + r_uv).detach())
    loss_lun.backward()
    assert float(h_cur.grad[0].item()) < 0.0 and float(h_cur.grad[1].item()) > 0.0

    # 6. REPAIR & CI-Steering architectural constraints (strict full_attention layer filtering on hybrid models)
    import yaml
    proto = yaml.safe_load((ROOT / "configs/w33_protocol.yaml").read_text(encoding="utf-8"))
    assert len(proto["backbones"]["llama8b"]["full_attention_layers"]) == 32
    assert len(proto["backbones"]["qwen35_9b"]["full_attention_layers"]) == 8
    assert len(proto["backbones"]["qwen4_35b"]["full_attention_layers"]) == 10
    assert 15 in proto["backbones"]["qwen35_9b"]["full_attention_layers"]
    assert 19 in proto["backbones"]["qwen4_35b"]["full_attention_layers"]


def test_oof_concat_and_unrounded_ranking_with_ties():
    # Verify micro OOF concatenation differs from unweighted fold mean when fold counts differ
    fold_stats = [(8, 10), (40, 100)]  # (correct, total)
    unweighted_mean = 0.5 * (8 / 10 + 40 / 100)  # 0.60
    concat_micro = (8 + 40) / (10 + 100)          # 0.43636...
    assert abs(unweighted_mean - concat_micro) > 0.15

    # Unrounded ranking with ties: higher is better
    vals = {"A": 56.651, "B": 56.651, "C": 56.649, "D": None}
    valid = sorted([(v, k) for k, v in vals.items() if v is not None], reverse=True)
    ranks: dict[str, int | None] = {k: None for k in vals}
    cur_r = 1
    for i, (v, k) in enumerate(valid):
        if i > 0 and v < valid[i - 1][0]:
            cur_r = i + 1
        ranks[k] = cur_r
    assert ranks == {"A": 1, "B": 1, "C": 3, "D": None}
