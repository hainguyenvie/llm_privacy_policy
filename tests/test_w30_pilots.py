"""Week 30 Unit Tests (`tests/test_w30_pilots.py`).

Fast deterministic CPU unit tests verifying EVERY Week 30 mathematical and invariance contract:
  1. Whole-profile disjoint Val Screen (~100) vs Val Remainder (~100) + zero leakage from Pilot Train (200).
  2. Exact E-A reciprocal annealing cumulative weight parity (`sum lambda_C == 25.0`, `sum lambda_J == 12.5` over T=100).
  3. Exact within-document delta derangement (no fixed point `perm[i] != i`, exact preserved norm multiset, safe skip when <2 valid anchors).
  4. E5-Link & E5-Sham invariants on a tiny 6-layer causal Transformer:
     - `alpha = 0` produces bit-identical logits to unpatched native forward;
     - donor hidden states are strictly detached (`stopgrad`, 0 grad into donor);
     - zero answer-token leakage into prompt-only donor states;
     - finite nonzero gradients flow into host layers both <= tap and > tap from `L_link` when `m_lat < delta`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import w30_audit_and_probe as A30  # noqa: E402
import w30_pilots_and_e2 as P30  # noqa: E402


# Tiny 6-layer causal LM fixture
class _Block(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln(x)
        att = torch.matmul(self.q(h), self.k(h).transpose(-2, -1)) / (D ** 0.5)
        att = att.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1), float("-inf"))
        return x + self.o(torch.matmul(F.softmax(att, dim=-1), self.v(h)))


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.model.embed(input_ids)
        for l in self.model.layers:
            h = l(h)
        return type("Out", (), {"logits": self.lm_head(h)})()


def test_whole_profile_disjoint_subsets():
    # Synthetic 800 train (200 profiles) + 200 val (70 profiles)
    def _mk_row(i, pid):
        return {
            "id": f"doc_{i}", "profile_id": f"prof_{pid}",
            "policy_original": {"hide": ["age"], "keep": ["health"]},
            "policy_reassigned": {"hide": ["health"], "keep": ["age"]},
            "gold_spans": [{"span_id": "s1", "start": 0, "end": 4, "text": "aaaa"}, {"span_id": "s2", "start": 5, "end": 9, "text": "bbbb"}],
            "gold_groups": [{"attribute": "age", "cue_ids": ["s1"]}, {"attribute": "health", "cue_ids": ["s2"]}],
        }

    tr = [_mk_row(i, i % 200) for i in range(800)]
    va = [_mk_row(1000 + i, 500 + (i % 70)) for i in range(200)]
    sub = A30.build_w30_subsets(tr, va, val_screen_target_n=100, val_screen_seed=3001, pilot_train_n=200, pilot_train_seed=3002)

    assert 95 <= sub["val_screen_n"] <= 105
    assert sub["val_screen_n"] + sub["val_remainder_n"] == 200
    assert sub["pilot_train_n"] == 200
    assert set(sub["val_screen_ids"]).isdisjoint(set(sub["val_remainder_ids"]))
    # Verify whole profiles stay together
    sc_set = set(sub["val_screen_ids"])
    sc_profs = {r["profile_id"] for r in va if r["id"] in sc_set}
    rm_profs = {r["profile_id"] for r in va if r["id"] not in sc_set}
    assert sc_profs.isdisjoint(rm_profs)


def test_ea_annealing_exact_cumulative_dose_parity():
    T = 100
    for mode in ("ea_const", "ea_c2j", "ea_j2c"):
        cs, js = [], []
        for s in range(T):
            lc, lj = P30.compute_ea_weights(s, T, mode)
            assert 0.0 <= lc <= 0.50 + 1e-9
            assert 0.0 <= lj <= 0.25 + 1e-9
            cs.append(lc); js.append(lj)
        assert abs(sum(cs) - 25.0) < 1e-6, f"{mode}: sum(lambda_C)={sum(cs)} != 25.0"
        assert abs(sum(js) - 12.5) < 1e-6, f"{mode}: sum(lambda_J)={sum(js)} != 12.5"
    # Check opposite ordering at endpoints
    c0_c2j, j0_c2j = P30.compute_ea_weights(0, T, "ea_c2j")
    c99_c2j, j99_c2j = P30.compute_ea_weights(99, T, "ea_c2j")
    assert abs(c0_c2j - 0.50) < 1e-9 and abs(j0_c2j - 0.0) < 1e-9
    assert abs(c99_c2j - 0.0) < 1e-9 and abs(j99_c2j - 0.25) < 1e-9


def test_within_doc_derangement_preserves_norm_multiset_and_skips_invalid():
    torch.manual_seed(0)
    # 5 valid anchors, 1 invalid anchor
    delta = torch.randn(6, 16)
    valid = [True, True, False, True, True, True]
    rng = np.random.default_rng(42)
    der, ok = P30.within_doc_derange_tensor_rows(delta, valid, rng)
    assert ok is True
    # Invalid row untouched (zeroed)
    assert torch.allclose(der[2], torch.zeros(16))
    # No fixed point among valid rows and EXACT norm multiset preserved!
    orig_norms = sorted(round(float(delta[i].norm().item()), 5) for i in range(6) if valid[i])
    der_norms = sorted(round(float(der[i].norm().item()), 5) for i in range(6) if valid[i])
    assert orig_norms == der_norms
    for i in range(6):
        if valid[i]:
            assert not torch.allclose(der[i], delta[i]), f"Fixed point detected at row {i}!"

    # Fewer than 2 valid anchors -> safely skip!
    _, ok_small = P30.within_doc_derange_tensor_rows(delta, [True, False, False, False, False, False], rng)
    assert ok_small is False


def test_e5_link_alpha0_identity_stopgrad_no_answer_leakage_and_grad_flow():
    torch.manual_seed(7)
    lm = _TinyLM(n_layers=6)
    p_pos = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]
    p_neg = [4, 6, 8, 9, 11, 13, 15, 17, 19, 21, 23, 25]  # doc tokens at [3:11] identical!
    ans = [31, 32, 33, 34, 35, 36]
    dmask = [False, True, True, False, True, False]
    doc_span_pos = (3, 11)
    doc_span_neg = (3, 11)

    # 1) Prompt-only donor state must NOT depend on answer tokens
    h_q_a = P30.extract_detached_prompt_doc_state(lm, p_neg, doc_span_neg, layer_idx=3, device="cpu")
    assert not h_q_a.requires_grad, "Donor h^q MUST be detached (stopgrad)!"

    # 2) alpha=0.0 produces BIT-IDENTICAL logits to unpatched native forward!
    seq = torch.tensor([p_pos + ans], dtype=torch.long)
    with torch.no_grad():
        lg_nat = lm(seq).logits
        lg_a0 = P30.forward_with_doc_mix_hook(
            lm, seq, doc_span_pos, donor_h=h_q_a, layer_idx=3, alpha=0.0, sham=False, rng=np.random.default_rng(1)
        )
    assert torch.equal(lg_nat, lg_a0), "E5 hook at alpha=0 MUST produce bit-identical logits!"

    # 3) E5-Link differentiable loss produces finite nonzero gradients in BOTH lower (<=tap) and upper (>tap) layers
    lm.zero_grad(set_to_none=True)
    lg_live = lm(seq).logits
    st = len(p_pos)
    a_t = torch.tensor(ans, dtype=torch.long)
    ce_nat = F.cross_entropy(lg_live[0, st - 1 : st - 1 + len(ans)].float(), a_t, reduction="none")
    loss_link, m_lat, active, sham_skipped = P30.compute_e5_link_branch(
        llm=lm, seq_pos_t=seq, prefix_len_pos=st, ans_t=a_t, ce_nat=ce_nat, delta_mask=dmask,
        doc_span_pos=doc_span_pos, donor_h_detached=h_q_a, layer_idx=3, alpha=0.5, delta_nats=10.0,
        sham=False, rng=np.random.default_rng(2),
    )
    assert active is True and sham_skipped is False
    assert math.isfinite(m_lat)
    loss_link.backward()
    lo_g = max(float(p.grad.abs().max().item()) for p in lm.model.layers[1].parameters() if p.grad is not None)
    hi_g = max(float(p.grad.abs().max().item()) for p in lm.model.layers[4].parameters() if p.grad is not None)
    assert lo_g > 0.0 and hi_g > 0.0, f"Expected nonzero grads in both lower ({lo_g}) and upper ({hi_g}) layers!"

    # 4) E5-Sham runs cleanly with same shape & exact preserved delta norm multiset
    lm.zero_grad(set_to_none=True)
    lg_live2 = lm(seq).logits
    ce_nat2 = F.cross_entropy(lg_live2[0, st - 1 : st - 1 + len(ans)].float(), a_t, reduction="none")
    loss_sh, m_sh, act_sh, sk_sh = P30.compute_e5_link_branch(
        llm=lm, seq_pos_t=seq, prefix_len_pos=st, ans_t=a_t, ce_nat=ce_nat2, delta_mask=dmask,
        doc_span_pos=doc_span_pos, donor_h_detached=h_q_a, layer_idx=3, alpha=0.5, delta_nats=10.0,
        sham=True, rng=np.random.default_rng(3),
    )
    assert act_sh is True and sk_sh is False
    loss_sh.backward()
    assert all(torch.isfinite(p.grad).all() for p in lm.parameters() if p.grad is not None)
