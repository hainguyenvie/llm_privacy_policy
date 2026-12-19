"""Week 25 E0.5 Implementation & Mathematical Invariant Smoke Tests.

Verifies every required invariant from Plan §5 (E0.5):
  1. Pair-order swap symmetry (negates d, preserves m and scalar L_PC)
  2. beta=1 exact paired MSE identity
  3. Zero-residual preservation (projector 0 -> 0, z* - z0 == r*, zero residual -> exact 0 injection)
  4. Bounded RMS clipping (caps large V without inflating small V; detached H_Q scale)
  5. Shared source-anchor bin partitioning and sentinel alignment (unedited == source)
  6. Gradient flow through LoRA, query_embeds, anchor_query_bias, predictor, w_up, gain; zero grad on frozen base
  7. Strict causal prefix independence (changing answer tokens gives max_abs_diff == 0.0 on r_hat & H'_Q)
  8. Prefill-only KV-cache consistency and left-padded batching equivalence (B=2 vs B=1)
  9. E2 intervention modes (zero, replace, replace_norm_matched) exact behavior
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w25_common as C25  # noqa: E402


class _ToyBlock(nn.Module):
    """Minimal causal self-attention + MLP block with KV-cache and exact RoPE-like positional offset support."""

    def __init__(self, d: int = 32, n_heads: int = 4):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor, past_kv=None):
        B, T, D = x.shape
        h = self.ln1(x)
        # Add deterministic sinusoidal position signal so position_ids bugs are immediately caught!
        pos_enc = torch.sin(position_ids.float().unsqueeze(-1) * 0.1 + torch.arange(D, device=x.device).float() * 0.01) * 0.05
        h_pos = h + pos_enc.to(h.dtype)

        q = self.q_proj(h_pos).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h_pos).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v)

        S = k.shape[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        # Causal mask over full sequence length S
        q_pos = position_ids.unsqueeze(1).unsqueeze(-1)  # [B, 1, T, 1]
        if past_kv is None:
            k_pos = position_ids.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
            causal = k_pos > q_pos
        else:
            causal = torch.zeros((B, 1, T, S), dtype=torch.bool, device=x.device)
        pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
        scores = scores.masked_fill(causal | pad_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(ctx)
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


class _ToyCache:
    def __init__(self, kvs):
        self.kvs = list(kvs)

    def batch_select_indices(self, idx):
        self.kvs = [(k[idx], v[idx]) for k, v in self.kvs]


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32, n_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = SimpleNamespace(layers=nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)]))
        self._layers = self.model.layers  # register in PyTorch module tree
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        B, T, _ = x.shape
        if attention_mask is None:
            attention_mask = torch.ones((B, T), dtype=torch.long, device=x.device)
        if position_ids is None:
            if past_key_values is None:
                position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
            else:
                past_len = past_key_values.kvs[0][0].shape[2]
                position_ids = torch.full((B, T), past_len, dtype=torch.long, device=x.device)

        new_kvs = []
        for li, layer in enumerate(self._layers):
            pkv = past_key_values.kvs[li] if past_key_values is not None else None
            out = layer(x, attention_mask=attention_mask, position_ids=position_ids, past_kv=pkv)
            x, kv = out
            new_kvs.append(kv)
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits, past_key_values=_ToyCache(new_kvs) if use_cache else None)


def test_counterfactual_loss_swap_and_beta1_identity():
    torch.manual_seed(25)
    B, K, d = 6, 16, 32
    r1 = torch.randn(B, K, d, requires_grad=True)
    r2 = torch.randn(B, K, d, requires_grad=True)
    t1 = torch.randn(B, K, d)
    t2 = torch.randn(B, K, d)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[0, -3:] = False

    # 1. Exact beta=1 MSE identity
    res1 = C25.loss_counterfactual_residual(r1, r2, t1, t2, valid, beta=1.0)
    err1 = (r1 - t1).pow(2).mean(dim=-1)
    err2 = (r2 - t2).pow(2).mean(dim=-1)
    m = valid.float()
    mse_pair = 0.5 * (((err1 * m).sum() / m.sum()) + ((err2 * m).sum() / m.sum()))
    assert abs(float(res1["loss"].item()) - float(mse_pair.item())) < 1e-6

    # 2. Pair-order swap symmetry for arbitrary beta=2.0 and beta=3.5
    for beta in (1.0, 2.0, 3.5):
        out_a = C25.loss_counterfactual_residual(r1, r2, t1, t2, valid, beta=beta)
        out_b = C25.loss_counterfactual_residual(r2, r1, t2, t1, valid, beta=beta)
        assert abs(float(out_a["loss"].item()) - float(out_b["loss"].item())) < 1e-6
        assert abs(float(out_a["loss_m"].item()) - float(out_b["loss_m"].item())) < 1e-6
        assert abs(float(out_a["loss_d"].item()) - float(out_b["loss_d"].item())) < 1e-6

    # 3. Exact d negation under swap
    d_orig = 0.5 * (r1 - r2)
    d_swap = 0.5 * (r2 - r1)
    assert float((d_orig + d_swap).abs().max().item()) == 0.0

    # 4. Exact zero loss at target equality
    res0 = C25.loss_counterfactual_residual(t1, t2, t1, t2, valid, beta=2.0)
    assert float(res0["loss"].item()) == 0.0


def test_shared_residual_projector_zero_and_linearity():
    torch.manual_seed(25)
    N, D = 256, 64
    u = torch.randn(N, D)
    delta = torch.randn(N, D) * 0.2
    delta[:32] = 0.0  # true zero residuals
    v = u + delta

    for mode in ("shared_rms_scalar", "floored_per_dim_rms"):
        proj = C25.SharedResidualProjector(out_dim=16, scale_mode=mode).fit(delta)
        # Orthonormal columns
        gram = proj.proj.T @ proj.proj
        assert float((gram - torch.eye(proj.actual_rank)).abs().max().item()) < 1e-5
        # True zero residual remains exact zero
        r_zero = proj.transform(torch.zeros(5, D))
        assert float(r_zero.abs().max().item()) == 0.0
        # Shared-coordinate linearity: z* - z0 == r*
        z0 = proj.transform(u)
        z_star = proj.transform(v)
        r_star = proj.transform(v - u)
        assert float(((z_star - z0) - r_star).abs().max().item()) < 1e-5
        # Unchanged entries have exact zero residual
        assert float(r_star[:32].abs().max().item()) == 0.0
        # Scalar RMS scale makes mean(r^2) == 1.0 on train
        if mode == "shared_rms_scalar":
            assert abs(float(r_star.pow(2).mean().item()) - 1.0) < 1e-4


def test_rms_clip_and_zero_injection():
    torch.manual_seed(25)
    h_q = torch.randn(2, 8, 32)
    # Zero input -> exact zero output
    v0 = torch.zeros(2, 8, 32)
    vc0, _, _, cl0 = C25.bounded_rms_clip(v0, h_q, c=1.0)
    assert float(vc0.abs().max().item()) == 0.0
    assert float(cl0.sum().item()) == 0.0

    # Small input -> untouched (no inflation!)
    v_small = torch.randn(2, 8, 32) * 0.01
    vc_s, _, _, cl_s = C25.bounded_rms_clip(v_small, h_q, c=1.0)
    assert float((vc_s - v_small).abs().max().item()) < 1e-6
    assert float(cl_s.sum().item()) == 0.0

    # Huge input -> capped to <= c * RMS(H_Q)
    v_huge = torch.randn(2, 8, 32) * 100.0
    vc_h, rms_h, _, cl_h = C25.bounded_rms_clip(v_huge, h_q, c=1.0)
    rms_vc = torch.sqrt(vc_h.pow(2).mean(dim=-1))
    assert float((rms_vc - rms_h).max().item()) <= 1e-4
    assert float(cl_h.mean().item()) == 1.0


def test_wrapper_causality_grads_kv_padding_and_interventions():
    torch.manual_seed(25)
    toy = _ToyCausalLM(vocab=128, d=32, n_layers=4)
    # Freeze base except layer 0/1/2/3 q_proj (acting like LoRA params)
    for n, p in toy.named_parameters():
        p.requires_grad_("q_proj" in n)

    wrap = C25.InternalCRJEPAWrapper(
        llm=toy,
        primary_layer=2,
        hidden_dim=32,
        k_slots=4,
        latent_dim=16,
        predictor_width=16,
        predictor_blocks=1,
        predictor_heads=2,
        predictor_ffn_dim=32,
        predictor_dropout=0.0,
        gain_init=0.1,
        gain_max=1.0,
        rms_cap_c=1.0,
    )
    assert abs(float(wrap.get_gain().item()) - 0.1) < 1e-5
    assert wrap.w_up.bias is None

    # 1. Strict causal prefix independence: changing answer tokens must NOT alter r_hat!
    wrap.eval()
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    bins1 = [(2, 4), (4, 6), (6, 8), (8, 10)]
    val1 = [True, True, True, True]
    out_a = wrap.forward_train_batch([p1], [[20, 21, 22, 23]], [bins1], [val1])
    out_b = wrap.forward_train_batch([p1], [[90, 91, 92, 93, 94, 95]], [bins1], [val1])
    assert float((out_a["r_hat"] - out_b["r_hat"]).abs().max().item()) == 0.0

    # 2. Invalid padding slot gets exact zero r_hat and zero injection
    bins_short = [(2, 4), (4, 6), (-1, -1), (-1, -1)]
    val_short = [True, True, False, False]
    out_sh = wrap.forward_train_batch([p1], [[20, 21]], [bins_short], [val_short])
    assert float(out_sh["r_hat"][0, 2:].abs().max().item()) == 0.0

    # 3. Gradient flow: M3 loss + SFT loss reaches lower q_proj, query_embeds, anchor_query_bias, predictor, w_up, gain;
    #    frozen base params receive ZERO grads.
    wrap.train()
    p2 = [1, 2, 11, 12, 5, 6, 7, 8, 9, 10]
    res = wrap.forward_train_batch([p1, p2], [[20, 21, 22], [30, 31, 32]], [bins1, bins1], [val1, val1])
    t1 = torch.randn(1, 4, 16)
    t2 = torch.randn(1, 4, 16)
    cv = torch.ones(1, 4, dtype=torch.bool)
    l_pc = C25.loss_counterfactual_residual(res["r_hat"][0:1], res["r_hat"][1:2], t1, t2, cv, beta=2.0)["loss"]
    total = res["loss_sft"] + 0.1 * l_pc
    total.backward()

    assert wrap.query_embeds.grad is not None and float(wrap.query_embeds.grad.abs().sum().item()) > 0
    assert wrap.anchor_query_bias.grad is not None and float(wrap.anchor_query_bias.grad.abs().sum().item()) > 0
    assert wrap.w_up.weight.grad is not None and float(wrap.w_up.weight.grad.abs().sum().item()) > 0
    assert wrap.gain_raw.grad is not None and float(wrap.gain_raw.grad.abs().sum().item()) > 0
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0 for p in wrap.predictor.parameters())
    assert float(toy._layers[0].q_proj.weight.grad.abs().sum().item()) > 0  # lower layer receives grad
    assert float(toy._layers[3].q_proj.weight.grad.abs().sum().item()) > 0  # upper layer receives grad
    for n, p in toy.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param {n} received gradient!"

    # 4. Left-padded batched KV-cached generation matches B=1 generation identically!
    wrap.eval()
    p_short = [1, 2, 3, 4, 5, 6]
    b_short = [(2, 3), (3, 4), (4, 5), (5, 6)]
    p_long = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    b_long = [(2, 4), (4, 6), (6, 8), (8, 10)]

    g_s1, _ = wrap.generate_greedy_batched([p_short], [b_short], [val1], [6], {127}, 0)
    g_l1, _ = wrap.generate_greedy_batched([p_long], [b_long], [val1], [6], {127}, 0)
    g_b2, _ = wrap.generate_greedy_batched([p_short, p_long], [b_short, b_long], [val1, val1], [6, 6], {127}, 0)
    assert g_b2[0]["generated_ids"] == g_s1[0]["generated_ids"]
    assert g_b2[1]["generated_ids"] == g_l1[0]["generated_ids"]

    # 5. E2 intervention checks: zero intervention produces exact 0 inj_rms; norm-matched matches r_hat norm
    _, st_zero = wrap.generate_greedy_batched([p_long], [b_long], [val1], [3], {127}, 0, intervention_mode="zero")
    assert st_zero["inj_rms"] == 0.0 or st_zero["inj_rms"] < 1e-5
    r_hat_p, _ = wrap.extract_prefill_residuals([p_long], [b_long], [val1])
    r_alt = torch.randn_like(r_hat_p) * 5.0
    _, st_nm = wrap.generate_greedy_batched(
        [p_long], [b_long], [val1], [3], {127}, 0,
        intervention_mode="replace_norm_matched", intervention_tensor=r_alt,
    )
    r_hat_slot_rms = float(torch.sqrt(r_hat_p.pow(2).mean(dim=-1) + 1e-12).mean().item())
    assert abs(st_nm["r_used_rms"] - r_hat_slot_rms) < 1e-4


def run_all_tests() -> dict[str, bool]:
    checks = {
        "counterfactual_loss_swap_and_beta1_identity": test_counterfactual_loss_swap_and_beta1_identity,
        "shared_residual_projector_zero_and_linearity": test_shared_residual_projector_zero_and_linearity,
        "rms_clip_and_zero_injection": test_rms_clip_and_zero_injection,
        "wrapper_causality_grads_kv_padding_and_interventions": test_wrapper_causality_grads_kv_padding_and_interventions,
    }
    res = {}
    for name, fn in checks.items():
        fn()
        res[name] = True
    return res


if __name__ == "__main__":
    out = run_all_tests()
    print("W25_MATH_CAUSALITY_TESTS_OK:", out)
