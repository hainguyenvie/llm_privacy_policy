"""Week 29 Phase 0 Unit Tests (`tests/test_w29_objectives.py`).

Verifies every Phase 0 §3.7 objective, mask, independence, prefix-only capture,
zero-inference-overhead, and layer gradient-support invariant on fast deterministic
CPU synthetic tensors and a 6-layer tiny causal Transformer.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w26_cfdfs_4bench as W26  # noqa: E402
import w29_factorial as W29  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Tiny 6-Layer Causal Transformer Fixture (Exact `model.model.layers` Contract for W28/W29)
# ----------------------------------------------------------------------------------------------------------------
class _TinyCausalBlock(nn.Module):
    def __init__(self, d_model: int = 32):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        att = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        w = F.softmax(att, dim=-1)
        return x + self.o_proj(torch.matmul(w, v))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 6):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyCausalBlock(d_model) for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 6):
        super().__init__()
        self.model = _TinyBackbone(vocab=vocab, d_model=d_model, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()


def _make_dummy_pair(seed: int = 0, empty_delta: bool = False) -> tuple[dict, dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    p0 = torch.randint(1, 50, (18,), generator=g).tolist()
    p1 = torch.randint(1, 50, (20,), generator=g).tolist()
    a0 = torch.randint(1, 50, (10,), generator=g).tolist()
    a1 = torch.randint(1, 50, (10,), generator=g).tolist()

    def _mk_view(cid: str, p: list[int], a: list[int]) -> dict:
        n = len(a)
        copy_w = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        edit_w = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        keep_w = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        delta = [False] * n if empty_delta else [False, False, True, True, False, False, True, False, False, False]
        # 4 valid source doc bins inside prefix [4, len(p))
        doc_s = 4
        bins = [(doc_s + 2 * i, doc_s + 2 * i + 2) for i in range(4)]
        sval = [True, True, True, True]
        return {
            "case_id": cid, "prefix_ids": p, "answer_ids": a,
            "copy_w": copy_w, "edit_w": edit_w, "keep_w": keep_w,
            "delta_mask": delta, "doc_bin_spans": bins, "slot_valid": sval,
        }

    v0 = _mk_view("d0__orig", p0, a0)
    v1 = _mk_view("d0__reas", p1, a1)
    t0 = torch.randn(4, 16, generator=g)
    t1 = torch.randn(4, 16, generator=g)
    bv = torch.tensor([True, True, True, False], dtype=torch.bool)
    return v0, v1, t0, t1, bv


_TEST_HP = {
    "lambda_cfpo": 0.50,
    "cfpo_gamma": 1.0,
    "cfpo_margin": 0.50,
    "lambda_jepa": 0.25,
    "jepa_beta": 2.0,
}


# ----------------------------------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------------------------------
def test_uniform_sft_equals_unweighted_ce_both_views_including_cfpo_path():
    """Regression test for W28 bug where CFPO hard-coded `use_bal=True`!"""
    torch.manual_seed(7)
    llm = _TinyCausalLM()
    v0, v1, t0, t1, bv = _make_dummy_pair(seed=1)

    # Direct view check on BOTH views
    for v in (v0, v1):
        ce = torch.rand(len(v["answer_ids"])) * 3.0 + 0.1
        u_loss = W29.compute_sft_view_loss(ce, v, use_bal=False)
        assert torch.allclose(u_loss, ce.mean(), atol=1e-6), "Uniform SFT must equal exact unweighted CE mean!"

    # Inside CFPO path (`use_bal=False, use_cfpo=True`) vs (`use_bal=True, use_cfpo=True`):
    # Manually verify exact SFT values returned by `forward_factorial_pair`!
    res_uc = W29.forward_factorial_pair(
        llm=llm, wrapper=None, v0=v0, v1=v1, pad_id=0, device="cpu",
        use_bal=False, use_cfpo=True, use_jepa=False, hp=_TEST_HP, do_backward=False,
    )
    res_ac = W29.forward_factorial_pair(
        llm=llm, wrapper=None, v0=v0, v1=v1, pad_id=0, device="cpu",
        use_bal=True, use_cfpo=True, use_jepa=False, hp=_TEST_HP, do_backward=False,
    )

    # Recompute exact unweighted CE for v0 and v1 directly
    with torch.no_grad():
        for idx, v in enumerate((v0, v1)):
            seq = torch.tensor([v["prefix_ids"] + v["answer_ids"]], dtype=torch.long)
            lg = llm(seq).logits[0]
            st = len(v["prefix_ids"])
            a_t = torch.tensor(v["answer_ids"], dtype=torch.long)
            ce = F.cross_entropy(lg[st - 1 : st - 1 + len(v["answer_ids"])].float(), a_t, reduction="none")
            assert abs(res_uc["sft_vals"][idx] - float(ce.mean().item())) < 1e-5
            ref_bal = float(W26._compute_sft_view_loss(ce, v, use_bal=True).item())
            assert abs(res_ac["sft_vals"][idx] - ref_bal) < 1e-5
    assert res_uc["sft_vals"] != res_ac["sft_vals"], "use_bal=False and use_bal=True must NOT collide inside CFPO!"
    assert res_uc["cfpo_vals"] == pytest.approx(res_ac["cfpo_vals"], abs=1e-5), "CFPO term must stay identical across SFT weighting!"


def test_balanced_sft_reproduces_w26_reference():
    v0, _, _, _, _ = _make_dummy_pair(seed=2)
    ce = torch.tensor([1.0, 2.0, 5.0, 7.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
    got = W29.compute_sft_view_loss(ce, v0, use_bal=True)
    ref = W26._compute_sft_view_loss(ce, v0, use_bal=True)
    assert torch.allclose(got, ref, atol=1e-7)
    # Manual formula check: copy mean = 1.5 (w=1.0), edit mean = 6.0 (w=1.5), keep mean = 3.5 (w=1.5)
    expected = (1.0 * 1.5 + 1.5 * 6.0 + 1.5 * 3.5) / (1.0 + 1.5 + 1.5)
    assert abs(float(got.item()) - expected) < 1e-6


def test_cfpo_zero_change_empty_delta_mask_safe():
    torch.manual_seed(3)
    llm = _TinyCausalLM()
    v0, v1, _, _, _ = _make_dummy_pair(seed=3, empty_delta=True)
    res = W29.forward_factorial_pair(
        llm=llm, wrapper=None, v0=v0, v1=v1, pad_id=0, device="cpu",
        use_bal=False, use_cfpo=True, use_jepa=False, hp=_TEST_HP, do_backward=True,
    )
    assert res["cfpo_active"] == 0
    assert res["cfpo_skipped"] == 2
    assert res["cfpo_vals"] == []
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in llm.parameters())


def test_all_eight_factorial_combinations_independent():
    torch.manual_seed(11)
    v0, v1, t0, t1, bv = _make_dummy_pair(seed=4)
    seen = {}
    for use_bal, use_cfpo, use_jepa in itertools.product((False, True), repeat=3):
        torch.manual_seed(11)
        llm = _TinyCausalLM()
        wrapper = W29.W29AuxCRJEPAWrapper(
            llm=llm, primary_layer=3, hidden_dim=32, k_slots=4, latent_dim=16,
            predictor_width=32, predictor_blocks=1, predictor_heads=4, predictor_ffn_dim=64, predictor_dropout=0.0,
        ) if use_jepa else None
        res = W29.forward_factorial_pair(
            llm=llm, wrapper=wrapper, v0=v0, v1=v1, pad_id=0, device="cpu",
            use_bal=use_bal, use_cfpo=use_cfpo, use_jepa=use_jepa, hp=_TEST_HP,
            t0_star=t0, t1_star=t1, bv_pair=bv, do_backward=False,
        )
        assert bool(res["cfpo_vals"]) == use_cfpo
        assert bool(res["jepa_vals"]) == use_jepa
        tot_val = sum(float(x.item()) for x in res["loss_tensors"])
        seen[(use_bal, use_cfpo, use_jepa)] = round(tot_val, 6)
        if wrapper is not None:
            wrapper.remove_hook()
    assert len(set(seen.values())) == 8, f"All 8 factorial cells must be distinct! Got {seen}"


def test_jepa_prefix_only_zero_answer_leakage_and_zero_inference_overhead():
    torch.manual_seed(5)
    llm = _TinyCausalLM()
    wrapper = W29.W29AuxCRJEPAWrapper(
        llm=llm, primary_layer=3, hidden_dim=32, k_slots=4, latent_dim=16,
        predictor_width=32, predictor_blocks=1, predictor_heads=4, predictor_ffn_dim=64, predictor_dropout=0.0,
    )
    wrapper.eval()
    v0, v1, _, _, _ = _make_dummy_pair(seed=5)

    # 1) Compare _last_r_hat with original answers vs completely mutated answers -> MUST BE BIT-IDENTICAL!
    seq_a = torch.tensor([v0["prefix_ids"] + v0["answer_ids"]], dtype=torch.long)
    seq_b = torch.tensor([v0["prefix_ids"] + [((x + 17) % 60) + 1 for x in v0["answer_ids"]]], dtype=torch.long)

    def _run_cap(seq):
        wrapper._capture_active = True
        wrapper._prefix_bounds = [(0, len(v0["prefix_ids"]))]
        wrapper._doc_bins_batch = [v0["doc_bin_spans"]]
        wrapper._slot_valid_batch = [v0["slot_valid"]]
        wrapper._last_r_hat = None
        with torch.no_grad():
            lg = wrapper.llm(seq).logits
        wrapper._capture_active = False
        return lg, wrapper._last_r_hat.clone()

    lg_a, rh_a = _run_cap(seq_a)
    _, rh_b = _run_cap(seq_b)
    assert torch.equal(rh_a, rh_b), "Answer tokens leaked into JEPA prefix representation!"

    # 2) Zero inference overhead: _capture_active=False produces bit-identical logits & _last_r_hat is None
    wrapper._capture_active = False
    wrapper._last_r_hat = None
    with torch.no_grad():
        lg_plain = wrapper.llm(seq_a).logits
    assert wrapper._last_r_hat is None
    assert torch.equal(lg_a, lg_plain), "Read-only JEPA hook modified the LLM residual stream!"
    wrapper.remove_hook()


def test_jepa_gradient_support_strictly_at_or_below_tap_layer():
    """Layers `<= tap` MUST receive nonzero JEPA gradient; layers `> tap` MUST receive exact zero (`None`)."""
    torch.manual_seed(9)
    llm = _TinyCausalLM(n_layers=6)
    tap = 3
    wrapper = W29.W29AuxCRJEPAWrapper(
        llm=llm, primary_layer=tap, hidden_dim=32, k_slots=4, latent_dim=16,
        predictor_width=32, predictor_blocks=1, predictor_heads=4, predictor_ffn_dim=64, predictor_dropout=0.0,
    )
    v0, v1, t0, t1, bv = _make_dummy_pair(seed=9)
    seqs = [v0["prefix_ids"] + v0["answer_ids"], v1["prefix_ids"] + v1["answer_ids"]]
    ml = max(len(s) for s in seqs)
    ii = torch.zeros((2, ml), dtype=torch.long)
    for b, s in enumerate(seqs):
        ii[b, : len(s)] = torch.tensor(s, dtype=torch.long)

    wrapper._capture_active = True
    wrapper._prefix_bounds = [(0, len(v0["prefix_ids"])), (0, len(v1["prefix_ids"]))]
    wrapper._doc_bins_batch = [v0["doc_bin_spans"], v1["doc_bin_spans"]]
    wrapper._slot_valid_batch = [v0["slot_valid"], v1["slot_valid"]]
    wrapper._last_r_hat = None
    _ = wrapper.llm(ii)
    wrapper._capture_active = False

    loss_j = W29.compute_jepa_loss(
        wrapper._last_r_hat[0:1], wrapper._last_r_hat[1:2],
        t0.unsqueeze(0), t1.unsqueeze(0), bv.unsqueeze(0), beta=2.0,
    )["loss"]
    loss_j.backward()

    for li, layer in enumerate(llm.model.layers, start=1):
        max_g = max((float(p.grad.abs().max().item()) if p.grad is not None else 0.0) for p in layer.parameters())
        if li <= tap:
            assert max_g > 0.0, f"Layer {li} <= tap {tap} should receive nonzero JEPA gradient!"
        else:
            assert max_g == 0.0, f"Layer {li} > tap {tap} MUST NOT receive JEPA gradient (got {max_g})!"
    wrapper.remove_hook()


def test_cfpo_scores_same_target_under_both_policies():
    """Verify CFPO compares `y_pos` under `p_pos` vs `p_neg` (never substitutes `y_neg`)."""
    torch.manual_seed(13)
    llm = _TinyCausalLM()
    v0, v1, _, _, _ = _make_dummy_pair(seed=13)
    # Force identical prefixes p0 == p1 but DIFFERENT answers a0 != a1 -> margin MUST be exact 0.0!
    v1_same_pref = dict(v1)
    v1_same_pref["prefix_ids"] = list(v0["prefix_ids"])
    res = W29.forward_factorial_pair(
        llm=llm, wrapper=None, v0=v0, v1=v1_same_pref, pad_id=0, device="cpu",
        use_bal=False, use_cfpo=True, use_jepa=False, hp=_TEST_HP, do_backward=False,
    )
    assert all(abs(m) < 1e-6 for m in res["marg_vals"]), f"Same prefix MUST give 0.0 CFPO margin, got {res['marg_vals']}"
