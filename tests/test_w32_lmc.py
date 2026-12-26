"""Unit tests for Week 32 Latent-Mask Causal Non-Interference (LMC) architecture & losses."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w32_cpg as CPG  # noqa: E402
import w32_lmc as LMC  # noqa: E402
from w32_data_and_actions import IGNORE_INDEX, SRC_HIDE, SRC_KEEP, SRC_OTHER  # noqa: E402


class _TinyLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor):
        T = x.shape[1]
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        a_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return (self.proj(x + 0.5 * a_out),)


class _TinyCausalLM(nn.Module):
    """Minimal causal LM with 4 transformer layers matching LlamaModel hierarchy for fast CPU tests."""

    def __init__(self, vocab_size: int = 64, d: int = 32, n_layers: int = 4):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_TinyLayer(d) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        logits = self.lm_head(self.model.norm(h))

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


def test_lmc_source_head_near_identity_init_and_exact_mask_formula():
    torch.manual_seed(42)
    head = LMC.LMCSourceHead(hidden_dim=32, src_proj_dim=16, src_heads=4, src_ffn_dim=32, src_dropout=0.0)
    h_doc = torch.randn(10, 32)
    a_logits, a_probs = head.encode_source(h_doc)
    assert a_logits.shape == (10, 3)
    assert torch.allclose(a_probs.sum(dim=-1), torch.ones(10), atol=1e-5)
    # Near-identity at init: a_O > 0.95, delta_keep == 0
    assert float(a_probs[:, SRC_OTHER].mean().item()) > 0.95
    assert float(head.delta_keep.abs().max().item()) == 0.0

    # Exact formula check on one-hot K, H, O
    oh = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with torch.no_grad():
        head.e_hide.fill_(7.0)
        head.delta_keep.fill_(3.0)
    h_in = torch.ones(3, 32) * 2.0
    h_out = head.apply_latent_mask(h_in, oh)
    assert torch.allclose(h_out[0], torch.full((32,), 5.0))  # KEEP: h + delta_keep = 2 + 3 = 5 (uncorrupted!)
    assert torch.allclose(h_out[1], torch.full((32,), 7.0))  # HIDE: e_hide = 7 (erased!)
    assert torch.allclose(h_out[2], torch.full((32,), 2.0))  # OTHER: exact identity = 2!


def test_calibrated_src_loss_no_other_prior_inflation_and_ignores_minus100():
    # Document with 100 OTHER, 3 HIDE, 3 KEEP, 2 masked (-100)
    labels = torch.tensor([SRC_OTHER] * 100 + [SRC_HIDE] * 3 + [SRC_KEEP] * 3 + [IGNORE_INDEX, IGNORE_INDEX])
    # Slightly prefer OTHER everywhere except true HIDE/KEEP
    logits = torch.zeros(len(labels), 3, requires_grad=True)
    res_cal = LMC.compute_calibrated_src_loss(logits, labels, class_weights=(2.0, 2.5, 1.0))
    assert res_cal["active"] and res_cal["n_valid"] == 106
    res_cal["loss"].backward()
    # Masked (-100) rows MUST have exact zero gradient!
    assert float(logits.grad[-2:].abs().max().item()) == 0.0
    # Ratio of single HIDE token grad norm to single OTHER token grad norm must equal exactly 2.5 (NOT 33x!)
    g_other = float(logits.grad[0].norm().item())
    g_hide = float(logits.grad[100].norm().item())
    assert abs((g_hide / g_other) - 2.5) < 1e-4


def test_lmc_wrapper_functional_hook_decode_noop_and_shuffle_causality():
    torch.manual_seed(7)
    lm = _TinyCausalLM(vocab_size=64, d=32, n_layers=4)
    wrapper = LMC.LMCModelWrapper(
        llm=lm, primary_layer=2, hidden_dim=32, lat_layers=[3, 4],
        src_proj_dim=16, src_heads=4, src_ffn_dim=32, src_dropout=0.0,
    )
    with torch.no_grad():
        wrapper.head.e_hide.normal_(0.0, 3.0)
        wrapper.head.delta_keep.normal_(0.0, 2.0)
        wrapper.head.src_cls.bias.zero_()
        wrapper.head.src_cls.weight.normal_(0.0, 2.0)

    # 1. Decode step (seq_len == 1) MUST be strict NO-OP even in infer_mask mode!
    wrapper._mask_mode = "infer_mask"
    wrapper._active_doc_positions = [[0]]
    wrapper._infer_prefill_pending = True
    tok_1 = torch.tensor([[5]], dtype=torch.long)
    out_inf = wrapper.llm(tok_1).logits.clone()
    wrapper._mask_mode = "bypass"
    out_byp = wrapper.llm(tok_1).logits.clone()
    assert torch.allclose(out_inf, out_byp, atol=1e-6)
    assert wrapper._infer_prefill_pending is True  # was not consumed by seq_len==1

    # 2. Prefill step (seq_len > 1) MUST preserve strictly earlier positions (0, 1) via causality
    #    and strongly alter doc & downstream positions (2, 3, 4, 5), flipping _infer_prefill_pending to False!
    seq = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    wrapper._mask_mode = "infer_mask"
    wrapper._active_doc_positions = [[2, 3, 4]]
    wrapper._infer_prefill_pending = True
    wrapper._infer_shuffle_seed = None
    out_masked = wrapper.llm(seq).logits.clone()
    assert wrapper._infer_prefill_pending is False

    wrapper._mask_mode = "bypass"
    out_unmasked = wrapper.llm(seq).logits.clone()
    # Strictly earlier prefix positions (0, 1) cannot attend to doc positions (2, 3, 4) -> exact match!
    assert torch.allclose(out_masked[0, [0, 1]], out_unmasked[0, [0, 1]], atol=1e-5)
    # Doc & downstream positions (2, 3, 4, 5) MUST differ cleanly!
    assert float((out_masked[0, [2, 3, 4, 5]] - out_unmasked[0, [2, 3, 4, 5]]).abs().max().item()) > 1e-2

    # 3. Shuffle mask MUST alter doc positions deterministically!
    wrapper._mask_mode = "infer_mask"
    wrapper._active_doc_positions = [[2, 3, 4]]
    wrapper._infer_prefill_pending = True
    wrapper._infer_shuffle_seed = 31
    wrapper._infer_item_seeds = [0]
    out_shuf_1 = wrapper.llm(seq).logits.clone()

    wrapper._mask_mode = "infer_mask"
    wrapper._active_doc_positions = [[2, 3, 4]]
    wrapper._infer_prefill_pending = True
    wrapper._infer_shuffle_seed = 31
    wrapper._infer_item_seeds = [0]
    out_shuf_2 = wrapper.llm(seq).logits.clone()
    assert torch.allclose(out_shuf_1, out_shuf_2, atol=1e-6)
    assert float((out_shuf_1[0, [2, 3, 4]] - out_masked[0, [2, 3, 4]]).abs().max().item()) > 1e-3
    wrapper.remove_hooks()


def test_lmc_full_train_forward_and_oracle_gradients():
    torch.manual_seed(11)
    lm = _TinyCausalLM(vocab_size=64, d=32, n_layers=4)
    wrapper = LMC.LMCModelWrapper(
        llm=lm, primary_layer=2, hidden_dim=32, lat_layers=[3, 4],
        src_proj_dim=16, src_heads=4, src_ffn_dim=32, src_dropout=0.0,
    )

    def _mk_view(cid: str, src_labels: list[int], ans: list[int]):
        n = len(ans)
        return {
            "case_id": cid,
            "prefix_ids": [1, 2, 3, 4, 5, 6],
            "doc_tok_positions": [2, 3, 4],
            "src_labels": src_labels,
            "answer_ids": ans,
            "copy_w": [1.0] * n,
            "edit_w": [0.0, 1.0, 0.0, 0.0][:n],
            "keep_w": [0.0, 0.0, 1.0, 0.0][:n],
        }

    vA = _mk_view("cA", [SRC_HIDE, SRC_KEEP, SRC_OTHER], [10, 11, 12, 2])
    vB = _mk_view("cB", [SRC_KEEP, SRC_HIDE, SRC_OTHER], [10, 15, 16, 2])
    pair_align = {
        "pair_trans_groups": [
            {"ttype": "H->K", "idx_a": [0], "idx_b": [0], "y_a": SRC_HIDE, "y_b": SRC_KEEP},
            {"ttype": "K->H", "idx_a": [1], "idx_b": [1], "y_a": SRC_KEEP, "y_b": SRC_HIDE},
        ],
        "has_supported_change": True,
    }

    orac_res = wrapper.forward_oracle_pass(
        [vA, vB], {0: [1, 9, 8, 7, 6], 1: [1, 9, 8, 7, 6]}, pad_id=0, compute_idem=True, need_logp=True, need_lat=True
    )
    assert orac_res["loss_idem"] is not None
    assert 0 in orac_res["orac_logp"] and 3 in orac_res["orac_h"][0] and 4 in orac_res["orac_h"][0]
    (0.15 * orac_res["loss_idem"]).backward()

    fo = wrapper.forward_views_train(
        [vA, vB], pad_id=0, pair_align=pair_align, cpg_diff_valid=True,
        orac_logp=orac_res["orac_logp"], orac_h=orac_res["orac_h"], lam_js=1.5, lam_lat=0.25,
    )
    total = fo["l_sft"] + 0.4 * fo["l_src"] + 0.15 * fo["l_trans"] + 1.5 * fo["l_js"] + 0.25 * fo["l_lat"]
    total.backward()

    assert fo["trans_active"] is True
    assert wrapper.head.e_hide.grad is not None and float(wrapper.head.e_hide.grad.norm().item()) > 0.0
    assert wrapper.head.delta_keep.grad is not None and float(wrapper.head.delta_keep.grad.norm().item()) > 0.0
    assert lm.model.layers[0].proj.weight.grad is not None and float(lm.model.layers[0].proj.weight.grad.norm().item()) > 0.0
    assert lm.model.layers[3].proj.weight.grad is not None and float(lm.model.layers[3].proj.weight.grad.norm().item()) > 0.0
    wrapper.remove_hooks()


def test_lmc_margin_mode_and_empirical_prior_init():
    torch.manual_seed(7)
    head = LMC.LMCSourceHead(hidden_dim=16, src_proj_dim=8, src_heads=2, src_ffn_dim=16, mask_mode="margin")
    # Empirical RB-like prior (68% KEEP, 23% HIDE, 9% OTHER) -> exact softmax prior & exact zero erasure at init!
    priors = head.set_prior_bias((680, 230, 90))
    assert abs(priors[0] - 0.68) < 0.01 and abs(priors[1] - 0.23) < 0.01
    with torch.no_grad():
        head.e_hide.fill_(2.0)
        head.delta_keep.fill_(0.5)
    h = torch.ones(4, 16)
    # Row 0: confident HIDE (a_H=0.90, a_K=0.05) -> m_h = 0.90*0.85 = 0.765, m_k = 0
    # Row 1: mixed clause (a_H=0.45, a_K=0.48)   -> m_h = 0.0 (EXACT zero erasure!), m_k = 0.48*0.03 = 0.0144
    # Row 2: confident KEEP (a_K=0.90, a_H=0.05) -> m_h = 0.0, m_k = 0.90*0.85 = 0.765
    # Row 3: OTHER (a_O=0.92, a_H=0.05, a_K=0.03)-> m_h = 0.05*0.02 = 0.001, m_k = 0
    a_probs = torch.tensor([
        [0.05, 0.90, 0.05],
        [0.48, 0.45, 0.07],
        [0.90, 0.05, 0.05],
        [0.03, 0.05, 0.92],
    ], dtype=torch.float32, requires_grad=True)
    out = head.apply_latent_mask(h, a_probs)
    assert torch.allclose(out[0], torch.full((16,), 1.0 - 0.765 + 0.765 * 2.0), atol=1e-5)
    assert torch.allclose(out[1], torch.full((16,), 1.0 + 0.48 * 0.03 * 0.5), atol=1e-5)
    assert torch.allclose(out[2], torch.full((16,), 1.0 + 0.765 * 0.5), atol=1e-5)
    assert torch.allclose(out[3], torch.full((16,), 1.0 + 0.001 * (2.0 - 1.0)), atol=1e-5)
    out.sum().backward()
    assert float(head.e_hide.grad.abs().sum().item()) > 0.0
    assert float(head.delta_keep.grad.abs().sum().item()) > 0.0
    assert float(a_probs.grad[0, 1].abs().item()) > 0.0

    # Verify `signed` mode: m_h = ReLU(a_H - a_K), m_k = ReLU(a_K - a_H) (no quadratic damping!)
    head_s = LMC.LMCSourceHead(hidden_dim=16, src_proj_dim=8, src_heads=2, src_ffn_dim=16, mask_mode="signed")
    with torch.no_grad():
        head_s.e_hide.fill_(2.0)
        head_s.delta_keep.fill_(0.5)
    a2 = a_probs.detach().clone().requires_grad_(True)
    out_s = head_s.apply_latent_mask(h, a2)
    assert torch.allclose(out_s[0], torch.full((16,), 1.0 + 0.85 * (2.0 - 1.0)), atol=1e-5)  # 0.90 - 0.05 = 0.85
    assert torch.allclose(out_s[1], torch.full((16,), 1.0 + 0.03 * 0.5), atol=1e-5)          # 0.48 - 0.45 = 0.03
    assert torch.allclose(out_s[2], torch.full((16,), 1.0 + 0.85 * 0.5), atol=1e-5)
    assert torch.allclose(out_s[3], torch.full((16,), 1.0 + 0.02 * (2.0 - 1.0)), atol=1e-5)
    out_s.sum().backward()
    assert float(head_s.e_hide.grad.abs().sum().item()) > 0.0
    assert float(head_s.delta_keep.grad.abs().sum().item()) > 0.0


