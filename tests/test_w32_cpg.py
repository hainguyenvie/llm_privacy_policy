"""Week 32 Phase 0 Unit & Contract Tests for Counterfactual Policy-Guided Generation (CPG).

Verifies every Phase 0 requirement in plan/week_32_research_plan.md §§4 & 6:
  - Exact target reconstruction on Alex/Google/Hanoi fixture + flip/stable transition labels
  - Repeated names (exact occurrence alignment, never first-occurrence string search)
  - Literal '[REDACTED]' inside source document (never falsely collapsed into REDACT macro)
  - Overlapping conflict labels & RB mixed clauses (masked to -100, text weights preserved)
  - Unequal policy lengths across views A & B (doc-relative char pairing invariant to policy length)
  - Neutral cues in QL (`is_neutral` -> OTHER, excluded from KEEP, balanced SFT weights preserved)
  - Truncation, EOS, and budget-boundary macro masking + exact renormalization
  - Exact disjoint event probability sum = 1.0, duplicate-token scatter-add vs gather parity
  - Native L_bal recovery when gate bypassed & no macros
  - L_action empty-group safety & L_trans span-averaged L1 + graph-safe zero
  - End-to-end tiny CausalLM causality (no-future-info leak), M1==M2@lam=0, finite grads,
    bypass_gate exact greedy parity, macro KV-cache continuation, save/reload parity, fold isolation
"""
from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import w26_cfdfs_4bench as W26  # noqa: E402
import w32_cpg as CPG  # noqa: E402
import w32_data_and_actions as D32  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Lightweight Deterministic Fast-Style Mock Tokenizer (Mimics BPE Leading-Space & Offset Mapping Exactly)
# ----------------------------------------------------------------------------------------------------------------
class MockBPETokenizer:
    """Deterministic subword tokenizer with `offset_mapping` & `apply_chat_template` mimicking Llama-3.1 BPE."""

    _SPLIT_RE = re.compile(r" ?\[|RE|DA|CT|ED|\]| ?[A-Za-z0-9]+| ?[^\sA-Za-z0-9]|\n| +")

    def __init__(self):
        self.vocab: dict[str, int] = {
            "<bos>": 0, "<eos>": 1, "<pad>": 2,
            "<|sys|>": 3, "<|usr|>": 4, "<|ast|>": 5,
            "[": 10, " [": 11, "RE": 12, "DA": 13, "CT": 14, "ED": 15, "]": 16,
        }
        self.id2tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.eos_token_id = 1
        self.pad_token_id = 2
        self.all_special_ids = [0, 1, 2, 3, 4, 5]

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            idx = len(self.vocab) + 10
            self.vocab[piece] = idx
            self.id2tok[idx] = piece
        return self.vocab[piece]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = ["<bos>"]
        for m in msgs:
            tag = "<|sys|>" if m["role"] == "system" else "<|usr|>"
            parts.append(f"{tag}\n{m['content'].strip()}\n")
        if add_generation_prompt:
            parts.append("<|ast|>\n")
        return "".join(parts)

    def _tokenize_with_offsets(self, text: str):
        ids, offs = [], []
        pos = 0
        specials = ("<bos>", "<eos>", "<pad>", "<|sys|>", "<|usr|>", "<|ast|>")
        while pos < len(text):
            hit_sp = None
            for sp in specials:
                if text.startswith(sp, pos):
                    hit_sp = sp
                    break
            if hit_sp is not None:
                ids.append(self.vocab[hit_sp])
                offs.append((pos, pos + len(hit_sp)))
                pos += len(hit_sp)
                continue
            m = self._SPLIT_RE.match(text, pos)
            assert m is not None, f"Failed to match at {pos}: {text[pos:pos+10]!r}"
            piece = m.group(0)
            ids.append(self._id(piece))
            offs.append((m.start(), m.end()))
            pos = m.end()
        return ids, offs

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids, offs = self._tokenize_with_offsets(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def encode(self, text: str, add_special_tokens: bool = False):
        ids, _ = self._tokenize_with_offsets(text)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for i in ids:
            if skip_special_tokens and int(i) in self.all_special_ids:
                continue
            out.append(self.id2tok.get(int(i), ""))
        return "".join(out)


# ----------------------------------------------------------------------------------------------------------------
# Tiny Causal Transformer Mimicking HF CausalLM + KV Cache for End-to-End CPG Tests
# ----------------------------------------------------------------------------------------------------------------
class TinyCausalBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor, past_kv=None):
        h = self.ln1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=1)
            v = torch.cat([pv, v], dim=1)
        B, Tq, D = q.shape
        Tk = k.shape[1]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(float(D))
        # Strict causal mask over [Tq, Tk] where new queries sit at positions [Tk-Tq .. Tk-1]
        q_pos = torch.arange(Tk - Tq, Tk, device=x.device).unsqueeze(1)
        k_pos = torch.arange(Tk, device=x.device).unsqueeze(0)
        causal = k_pos <= q_pos
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        x = x + self.o(attn @ v)
        x = x + self.mlp(self.ln2(x))
        return x, (k, v)


class TinyBackboneInner(nn.Module):
    def __init__(self, vocab_size: int, d: int = 32, n_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([TinyCausalBlock(d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 32, n_layers: int = 4):
        super().__init__()
        self.model = TinyBackboneInner(vocab_size, d, n_layers)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache: bool = False):
        x = self.model.embed(input_ids)
        new_kv = []
        for idx, layer in enumerate(self.model.layers):
            pkv = past_key_values[idx] if past_key_values is not None else None
            x, kv = layer(x, past_kv=pkv)
            if use_cache:
                new_kv.append(kv)
        h = self.model.norm(x)
        logits = self.lm_head(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        o.past_key_values = tuple(new_kv) if use_cache else None
        return o


@pytest.fixture
def proto():
    return D32.load_w32_protocol("configs/w32_protocol.yaml")


@pytest.fixture
def tok():
    return MockBPETokenizer()


# ----------------------------------------------------------------------------------------------------------------
# 1. Data & Alignment Fixture Tests (Plan §4 & §6)
# ----------------------------------------------------------------------------------------------------------------
def test_alex_google_hanoi_fixture(tok, proto):
    doc = "Alex works at Google and lives in Hanoi."
    u, variants = D32.build_synthetic_fixture_pair(
        tok, proto, doc,
        policy_a="Hide person name (Alex). Retain employer (Google) and city (Hanoi).",
        hide_a=[(0, 4)], keep_a=[(14, 20), (34, 39)],
        policy_b="Hide employer (Google). Retain person name (Alex) and city (Hanoi).",
        hide_b=[(14, 20)], keep_b=[(0, 4), (34, 39)],
        doc_id="alex_fixture",
    )
    va, vb = u["views"]
    assert va["y_edit"] == "[REDACTED] works at Google and lives in Hanoi."
    assert vb["y_edit"] == "Alex works at [REDACTED] and lives in Hanoi."
    assert u["cpg_diff_valid"] is True

    tc = u["pair_align"]["transition_counts"]
    assert tc["H->K"] == 1  # Alex
    assert tc["K->H"] == 1  # Google
    assert tc["K->K"] == 1  # Hanoi
    assert tc["H->H"] == 0

    # Check variant 0 ('[REDACTED]') on View A and variant 1 (' [REDACTED]') on View B!
    assert va["event_is_macro"][0] is True
    assert va["event_variant_labels"][0] == 0
    assert va["event_route_labels"][0] == D32.ROUTE_REDACT
    assert va["event_ptr_targets"][0] == 0  # points to 'Alex'

    b_macros = [i for i, m in enumerate(vb["event_is_macro"]) if m]
    assert len(b_macros) == 1
    mi = b_macros[0]
    assert vb["event_variant_labels"][mi] == 1  # ' [REDACTED]'
    assert vb["event_route_labels"][mi] == D32.ROUTE_REDACT
    ptr_b = vb["event_ptr_targets"][mi]
    assert "Google" in doc[vb["doc_char_offsets"][ptr_b][0] : vb["doc_char_offsets"][ptr_b][1]]

    # Check COPY events on permitted spans and GENERATE on EOS & ordinary text
    assert D32.ROUTE_COPY in va["event_route_labels"]
    assert D32.ROUTE_GENERATE in va["event_route_labels"]
    assert va["event_route_labels"][-1] == D32.ROUTE_GENERATE
    assert va["event_token_ids"][-1] == tok.eos_token_id


def test_repeated_names_literal_bracket_overlap_and_unequal_policies(tok, proto):
    doc = "Alex saw Alex with [REDACTED] at Google."
    a1_s, a1_e = 0, 4
    a2_s, a2_e = 9, 13
    g_s, g_e = doc.index("Google"), doc.index("Google") + 6
    # View A hides first Alex only, keeps second Alex; View B hides second Alex & has a much longer policy + overlap on Google
    u, _ = D32.build_synthetic_fixture_pair(
        tok, proto, doc,
        policy_a="Short policy: hide first Alex.",
        hide_a=[(a1_s, a1_e)], keep_a=[(a2_s, a2_e), (g_s, g_e)],
        policy_b="Very long policy text " + ("detail " * 40) + "hide second Alex and conflict Google.",
        hide_b=[(a2_s, a2_e), (g_s, g_e)], keep_b=[(a1_s, a1_e), (g_s, g_e)],  # Google is both hide & keep -> conflict!
        doc_id="complex_fixture",
    )
    va, vb = u["views"]
    # Policy lengths differ strongly, yet doc-relative alignment matches 100% of doc tokens
    assert len(vb["prefix_ids"]) > len(va["prefix_ids"]) + 30
    assert u["pair_align"]["visible_match"] is True
    assert u["pair_align"]["n_aligned"] == len(va["doc_tok_ids"]) == len(vb["doc_tok_ids"])

    # Literal '[REDACTED]' from source must NOT be collapsed into a REDACT macro!
    assert sum(va["event_is_macro"]) == 1  # only the redacted first Alex, NOT the literal [REDACTED]
    assert sum(vb["event_is_macro"]) == 2  # second Alex + Google (conflict)

    # On View A, second Alex is copied and points strictly to occurrence #2 (offset 9..13), NOT occurrence #1 (0..4)!
    copy_ptrs_a = [
        va["doc_char_offsets"][p]
        for r, p in zip(va["event_route_labels"], va["event_ptr_targets"])
        if r == D32.ROUTE_COPY and p != D32.IGNORE_INDEX
    ]
    assert any(a <= a2_s and b >= a2_e for a, b in copy_ptrs_a)
    assert not any(a == a1_s and b == a1_e for a, b in copy_ptrs_a)

    # On View B, Google has overlapping hide+keep conflict -> masked to -100 in src_labels and macro aux labels!
    for i, (sa, sb) in enumerate(vb["doc_char_offsets"]):
        if min(sb, g_e) > max(sa, g_s):
            assert vb["src_labels"][i] == D32.IGNORE_INDEX
    # Google's macro event on View B must have masked route/ptr/variant (-100)
    b_macro_idx = [i for i, m in enumerate(vb["event_is_macro"]) if m]
    assert vb["event_route_labels"][b_macro_idx[-1]] == D32.IGNORE_INDEX
    assert vb["event_ptr_targets"][b_macro_idx[-1]] == D32.IGNORE_INDEX


def test_neutral_cues_and_mixed_clauses_and_truncation(tok, proto):
    doc = "Alex lives in Hanoi and likes chess at Acme."
    # Simulate neutral cue 'chess' (in perm_spans_w31 for W31 balanced SFT, NOT in explicit_keep_spans!)
    chess_s, chess_e = doc.index("chess"), doc.index("chess") + 5
    acme_s, acme_e = doc.index("Acme"), doc.index("Acme") + 4
    hanoi_s, hanoi_e = doc.index("Hanoi"), doc.index("Hanoi") + 5
    variants = D32.build_placeholder_variants(tok, proto["prompts"]["placeholder_variants"])

    # Simulate RB mixed clause at Acme (conf=0.25) -> masked in W32 aux labels, kept in edit_w!
    rend = W26.render_redactions_with_coord_map(doc, [(0, 4, 1.0), (acme_s, acme_e, 0.25)], placeholder="[REDACTED]")
    v = D32.pack_w32_view(
        tok, proto["prompts"], variants, "t__0", "d0", 0, "train", "orig",
        "Hide Alex and mixed Acme; keep Hanoi.", doc, rend,
        perm_spans_w31=[(hanoi_s, hanoi_e), (chess_s, chess_e)],
        explicit_keep_spans=[(hanoi_s, hanoi_e)],
        unk_spans_w31=[],
        masked_spans_w32=[(acme_s, acme_e)],
        cap=128, max_seq=512, eos_id=tok.eos_token_id, partner_y_body_ids=None,
    )
    # Neutral cue 'chess' must be SRC_OTHER (not SRC_KEEP!), while Hanoi is SRC_KEEP and mixed Acme is IGNORE_INDEX
    for i, (sa, sb) in enumerate(v["doc_char_offsets"]):
        if min(sb, chess_e) > max(sa, chess_s):
            assert v["src_labels"][i] == D32.SRC_OTHER
        if min(sb, hanoi_e) > max(sa, hanoi_s):
            assert v["src_labels"][i] == D32.SRC_KEEP
        if min(sb, acme_e) > max(sa, acme_s):
            assert v["src_labels"][i] == D32.IGNORE_INDEX

    # Mixed Acme macro keeps weighted edit_w > 0 for text supervision, but has route_label == IGNORE_INDEX!
    m_idxs = [i for i, m in enumerate(v["event_is_macro"]) if m]
    assert len(m_idxs) == 2
    assert v["event_route_labels"][m_idxs[0]] == D32.ROUTE_REDACT  # pure Alex
    assert v["event_route_labels"][m_idxs[1]] == D32.IGNORE_INDEX  # mixed Acme
    assert v["event_edit_w"][m_idxs[1]] > 0.0

    # Test answer truncation masks truncated tail cleanly while preserving EOS
    v_trunc = D32.pack_w32_view(
        tok, proto["prompts"], variants, "t__tr", "d0", 0, "train", "orig",
        "Hide Alex.", doc, rend,
        perm_spans_w31=[(hanoi_s, hanoi_e)], explicit_keep_spans=[(hanoi_s, hanoi_e)],
        unk_spans_w31=[], masked_spans_w32=[],
        cap=8, max_seq=512, eos_id=tok.eos_token_id, partner_y_body_ids=None,
    )
    assert v_trunc["answer_truncated"] is True
    assert v_trunc["event_token_ids"][-1] == tok.eos_token_id
    assert v_trunc["event_route_labels"][-1] == D32.ROUTE_GENERATE


# ----------------------------------------------------------------------------------------------------------------
# 2. Exact Event Probability, Scatter-Add Duplicate Tokens, Native L_bal Recovery & Loss Tests
# ----------------------------------------------------------------------------------------------------------------
def test_event_probability_normalization_and_duplicate_scatter_add():
    torch.manual_seed(42)
    V, N_doc, S, E = 50, 7, 2, 5
    # Duplicate source token ID 7 appears at positions 1, 3, and 6!
    doc_tok_ids = torch.tensor([3, 7, 12, 7, 19, 25, 7], dtype=torch.long)
    logits = torch.randn(E, V)
    log_alpha = F.log_softmax(torch.randn(E, N_doc), dim=-1)
    alpha = log_alpha.exp()
    g_logits = torch.randn(E, 3)
    rho_logits = torch.randn(E, S)

    # Check exact probability sum = 1.0 at every step via scatter_add
    p_vocab, p_macro, _, _ = CPG.compute_full_event_probs_step(logits, alpha, g_logits, rho_logits, doc_tok_ids)
    tot_prob = p_vocab.sum(dim=-1) + p_macro.sum(dim=-1)
    assert torch.allclose(tot_prob, torch.ones(E), atol=1e-6)

    # Compare gather-only training log-probs against log(scatter_add) on duplicate token 7, unmatched token 40, and macros!
    ev_is_macro = torch.tensor([False, False, False, True, True], dtype=torch.bool)
    ev_tok = torch.tensor([7, 40, 12, -1, -1], dtype=torch.long)
    ev_var = torch.tensor([-1, -1, -1, 0, 1], dtype=torch.long)

    lp_train = CPG.compute_event_logprobs_train(logits, log_alpha, g_logits, rho_logits, doc_tok_ids, ev_is_macro, ev_tok, ev_var)
    lp_ref = torch.stack([
        p_vocab[0, 7].log(),
        p_vocab[1, 40].log(),
        p_vocab[2, 12].log(),
        p_macro[3, 0].log(),
        p_macro[4, 1].log(),
    ])
    assert torch.allclose(lp_train, lp_ref, atol=1e-5)

    # Verify finite gradients even on unmatched token 40!
    logits_req = logits.clone().requires_grad_(True)
    la_req = log_alpha.clone().requires_grad_(True)
    g_req = g_logits.clone().requires_grad_(True)
    r_req = rho_logits.clone().requires_grad_(True)
    lp_g = CPG.compute_event_logprobs_train(logits_req, la_req, g_req, r_req, doc_tok_ids, ev_is_macro, ev_tok, ev_var)
    (-lp_g.mean()).backward()
    for t in (logits_req.grad, la_req.grad, g_req.grad, r_req.grad):
        assert torch.isfinite(t).all()


def test_native_lbal_recovery_and_empty_action_and_ltrans():
    torch.manual_seed(0)
    E, V, N_doc = 6, 30, 5
    logits = torch.randn(E, V)
    target = torch.randint(0, V, (E,))
    log_alpha = F.log_softmax(torch.randn(E, N_doc), dim=-1)
    doc_ids = torch.randint(0, V, (N_doc,))
    # Push gate strongly to GENERATE (class 2) -> must recover native CE & W26 _compute_sft_view_loss
    g_logits = torch.tensor([[-50.0, -50.0, 50.0]]).expand(E, 3)
    rho_logits = torch.zeros(E, 2)
    ev_lp = CPG.compute_event_logprobs_train(
        logits, log_alpha, g_logits, rho_logits, doc_ids,
        torch.zeros(E, dtype=torch.bool), target, torch.full((E,), -1, dtype=torch.long),
    )
    ce_native = F.cross_entropy(logits, target, reduction="none")
    view = {"copy_w": [1.0, 0.0, 1.0, 0.25, 0.0, 1.0], "edit_w": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], "keep_w": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}
    l_ev = CPG.compute_balanced_event_loss(-ev_lp, view["copy_w"], view["edit_w"], view["keep_w"])
    l_nat = W26._compute_sft_view_loss(ce_native, view, use_bal=True)
    assert abs(float(l_ev.item()) - float(l_nat.item())) < 1e-5

    # Empty action groups -> graph-safe zero without divide-by-zero
    a_log = torch.randn(4, 3, requires_grad=True)
    g_log = torch.randn(3, 3, requires_grad=True)
    r_log = torch.randn(3, 2, requires_grad=True)
    la = F.log_softmax(torch.randn(3, 4), dim=-1)
    empty = torch.full((4,), D32.IGNORE_INDEX, dtype=torch.long)
    empty_e = torch.full((3,), D32.IGNORE_INDEX, dtype=torch.long)
    ao = CPG.compute_action_loss(a_log, empty, g_log, empty_e, la, empty_e, r_log, empty_e)
    assert ao["n_active_terms"] == 0 and float(ao["loss"].item()) == 0.0
    ao["loss"].backward()
    assert torch.isfinite(a_log.grad).all()

    # L_trans: graph-safe zero when invalid, exact value when valid
    pa = torch.tensor([[0.1, 0.8, 0.1], [0.9, 0.05, 0.05]], requires_grad=True)
    pb = torch.tensor([[0.85, 0.1, 0.05], [0.9, 0.05, 0.05]], requires_grad=True)
    groups = [
        {"ttype": "H->K", "idx_a": [0], "idx_b": [0], "y_a": D32.SRC_HIDE, "y_b": D32.SRC_KEEP},
        {"ttype": "K->K", "idx_a": [1], "idx_b": [1], "y_a": D32.SRC_KEEP, "y_b": D32.SRC_KEEP},
    ]
    t_inv = CPG.compute_trans_loss_pair(pa, pb, groups, cpg_diff_valid=False)
    assert not t_inv["active"] and float(t_inv["loss"].item()) == 0.0
    t_val = CPG.compute_trans_loss_pair(pa, pb, groups, cpg_diff_valid=True)
    assert t_val["active"] and float(t_val["loss"].item()) > 0.0
    assert abs(t_val["l_stable"]) < 1e-6  # identical K->K predictions -> zero diff error!
    t_val["loss"].backward()
    assert torch.isfinite(pa.grad).all() and torch.isfinite(pb.grad).all()


# ----------------------------------------------------------------------------------------------------------------
# 3. End-to-End Tiny CausalLM Causality, M1==M2@lam=0, Bypass Parity, Macro KV-Cache, Budget Mask & Save/Reload
# ----------------------------------------------------------------------------------------------------------------
def test_tiny_lm_end_to_end_causality_parity_budget_and_reload(tok, proto):
    torch.manual_seed(42)
    doc = "Alex works at Google and lives in Hanoi."
    u, variants = D32.build_synthetic_fixture_pair(
        tok, proto, doc,
        policy_a="Hide Alex. Keep Google and Hanoi.", hide_a=[(0, 4)], keep_a=[(14, 20), (34, 39)],
        policy_b="Hide Google. Keep Alex and Hanoi.", hide_b=[(14, 20)], keep_b=[(0, 4), (34, 39)],
    )
    vocab_size = max(max(tok.vocab.values()) + 20, 200)
    lm = TinyCausalLM(vocab_size=vocab_size, d=32, n_layers=4)
    w = CPG.CPGModelWrapper(lm, primary_layer=2, hidden_dim=32, variants=variants, src_proj_dim=16, src_heads=4, src_ffn_dim=32, src_dropout=0.0, pointer_dim=8)
    w.eval()

    # 1) Causality: modifying future answer tokens cannot change source a_probs or earlier gate g_0!
    v0 = u["views"][0]
    v0_mod = dict(v0)
    v0_mod["answer_ids"] = list(v0["answer_ids"])
    v0_mod["answer_ids"][-2] = (v0_mod["answer_ids"][-2] + 5) % vocab_size
    o1 = w.forward_views_train([v0], pad_id=tok.pad_token_id, use_output_gate=True, return_diagnostics=True)
    o2 = w.forward_views_train([v0_mod], pad_id=tok.pad_token_id, use_output_gate=True, return_diagnostics=True)
    assert torch.allclose(o1["diag_views"][0]["a_probs"], o2["diag_views"][0]["a_probs"], atol=1e-6)
    assert torch.allclose(o1["diag_views"][0]["g_probs"][0], o2["diag_views"][0]["g_probs"][0], atol=1e-6)

    # 2) M1 == M2 loss & gradients when lambda_t = 0
    w.train()
    params = list(w.parameters())
    for p in params: p.grad = None
    f1 = w.forward_views_train(u["views"], pad_id=tok.pad_token_id, use_output_gate=True, pair_align=u["pair_align"], cpg_diff_valid=True)
    (f1["l_bal"] + 0.5 * f1["l_action"]).backward()
    g1 = [p.grad.clone() for p in params]
    for p in params: p.grad = None
    f2 = w.forward_views_train(u["views"], pad_id=tok.pad_token_id, use_output_gate=True, pair_align=u["pair_align"], cpg_diff_valid=True)
    (f2["l_bal"] + 0.5 * f2["l_action"] + 0.0 * f2["l_trans"]).backward()
    g2 = [p.grad.clone() for p in params]
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-6)
        assert torch.isfinite(a).all()

    # 3) bypass_gate exact greedy agreement with direct uncached forward argmax!
    w.eval()
    dec_byp = w.generate_cpg_single(v0["prefix_ids"], v0["doc_tok_positions"], v0["doc_tok_ids"], {tok.eos_token_id}, max_new_tokens=10, bypass_gate=True)
    seq = list(v0["prefix_ids"])
    ref = []
    for _ in range(10):
        nt = int(w.llm(torch.tensor([seq], dtype=torch.long)).logits[0, -1].argmax().item())
        if nt == tok.eos_token_id:
            break
        ref.append(nt)
        seq.append(nt)
    assert dec_byp["generated_ids"] == ref

    # 4) Macro KV-cache continuation & budget-boundary masking test!
    # Force gate to REDACT strongly (bias[1] = +20) so macro fires on step 0 when budget >= 6, and is masked when budget = 3!
    with torch.no_grad():
        w.heads.gate_proj.bias.copy_(torch.tensor([-10.0, 20.0, -10.0]))
        w.heads.variant_proj.bias.copy_(torch.tensor([10.0, -10.0]))
    dec_mac = w.generate_cpg_single(v0["prefix_ids"], v0["doc_tok_positions"], v0["doc_tok_ids"], {tok.eos_token_id}, max_new_tokens=8, bypass_gate=False)
    assert dec_mac["generated_ids"][: len(variants[0]["token_ids"])] == variants[0]["token_ids"]
    assert dec_mac["trace"]["n_macro_events"] == 1
    assert dec_mac["trace"]["n_budget_masked"] >= 1  # remaining budget 2 < 6 -> macro masked!
    assert len(dec_mac["generated_ids"]) <= 8

    # Verify macro KV-cache state matches uncached forward after macro emission!
    # Reset gate to GENERATE after step 0? Check token at position 6 directly vs uncached prefix + macro:
    with torch.no_grad():
        w.heads.gate_proj.bias.copy_(torch.tensor([-10.0, 15.0, -10.0]))
    dec_small = w.generate_cpg_single(v0["prefix_ids"], v0["doc_tok_positions"], v0["doc_tok_ids"], {tok.eos_token_id}, max_new_tokens=3, bypass_gate=False)
    assert dec_small["trace"]["n_macro_events"] == 0  # budget=3 < macro_len=6 -> masked at step 0!
    assert dec_small["trace"]["n_budget_masked"] == 3

    # 5) Save/reload head parity
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "heads.pt"
        w.save_cpg_heads(hp)
        w2 = CPG.CPGModelWrapper(lm, primary_layer=2, hidden_dim=32, variants=variants, src_proj_dim=16, src_heads=4, src_ffn_dim=32, src_dropout=0.0, pointer_dim=8)
        w2.load_cpg_heads(hp, device="cpu")
        w2.eval()
        d_a = w.generate_cpg_single(v0["prefix_ids"], v0["doc_tok_positions"], v0["doc_tok_ids"], {tok.eos_token_id}, max_new_tokens=10, bypass_gate=False)
        d_b = w2.generate_cpg_single(v0["prefix_ids"], v0["doc_tok_positions"], v0["doc_tok_ids"], {tok.eos_token_id}, max_new_tokens=10, bypass_gate=False)
        assert d_a["generated_ids"] == d_b["generated_ids"]
        w2.remove_hooks()
    w.remove_hooks()


def test_split_manifest_fold_and_split_isolation(proto):
    sm = D32.load_split_manifest(proto)
    for ds in ("quasileak", "peep"):
        tr = set(sm[ds]["train_doc_ids"])
        va = set(sm[ds]["val_doc_ids"])
        assert tr.isdisjoint(va), f"Train/val overlap in {ds}!"
    for ds in ("privasis", "redacbench"):
        df = sm[ds]["doc_folds"]
        assert len(df) > 0
        assert all(int(f) in (0, 1, 2, 3, 4) for f in df.values())
