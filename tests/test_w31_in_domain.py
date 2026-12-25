"""Unit tests for Week 31 in-domain protocol, paired data/mask invariants, JEPA diff-masking,
H1 shared-coordinate linearity, alias resolution, and RedacBench policy-cluster micro-F1 bootstrap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w25_common as C25  # noqa: E402
import w31_audit_and_manifest as A31  # noqa: E402
import w31_data_and_targets as D31  # noqa: E402
import w31_train_and_decode as T31  # noqa: E402


def test_w31_protocol_locks_and_aliases():
    proto = D31.load_w31_protocol("configs/w31_protocol.yaml")
    assert proto["week"] == 31
    assert proto["seed"] == 42
    assert proto["methods"]["order"] == ["B0", "B2", "B3", "R1", "H1", "P0", "A1", "U-J", "A1-J"]
    # CFPO must NOT be enabled in any W31 method
    for m, sp in proto["methods"]["specs"].items():
        assert not sp.get("cfpo", False), f"CFPO unexpectedly enabled in {m}"
    # RedacBench clusters by primary policy
    assert proto["bootstrap"]["clusters"]["redacbench"] == "primary_policy_id"
    assert proto["datasets"]["quasileak"]["p0_aliases_b2"] is True
    for ds in ("privasis", "redacbench", "peep"):
        assert proto["datasets"][ds]["p0_aliases_b2"] is False


def test_jepa_diff_masking_zeroes_differential_gradient():
    """Week 31 §4.1 item 2 & 3: when diff_valid=False (paraphrase-only or fallback),
    L_d MUST contribute exact zero gradient while L_m remains active with unit scale."""
    torch.manual_seed(31)
    r1 = torch.randn(1, 16, 32, requires_grad=True)
    r2 = torch.randn(1, 16, 32, requires_grad=True)
    t1 = torch.randn(1, 16, 32)
    t2 = torch.randn(1, 16, 32)
    cv = torch.ones(1, 16, dtype=torch.bool)

    # Case 1: diff_valid=False -> loss equals loss_m exactly, and d/dr1 == d/dr2 (pure midpoint gradient!)
    out_false = T31.compute_w31_jepa_loss(r1, r2, t1, t2, cv, diff_valid=False, beta=2.0)
    assert out_false["diff_applied"] is False
    assert torch.allclose(out_false["loss"], out_false["loss_m"])
    g1, g2 = torch.autograd.grad(out_false["loss"], (r1, r2))
    assert torch.allclose(g1, g2, atol=1e-7), "With diff_valid=False, gradients on view1 and view2 must be identical (zero dL_d)!"

    # Case 2: diff_valid=True -> full (2/(1+beta))*(L_m + beta*L_d), so g1 != g2
    out_true = T31.compute_w31_jepa_loss(r1, r2, t1, t2, cv, diff_valid=True, beta=2.0)
    assert out_true["diff_applied"] is True
    exp = (2.0 / 3.0) * (out_true["loss_m"] + 2.0 * out_true["loss_d"])
    assert torch.allclose(out_true["loss"], exp, atol=1e-6)
    g1t, g2t = torch.autograd.grad(out_true["loss"], (r1, r2))
    assert not torch.allclose(g1t, g2t, atol=1e-4)


def test_h1_absolute_vs_residual_shared_coordinate_identity():
    """Week 31 §4.2 item 4: in the SAME linear basis P/s, source state u cancels in pair difference d*
    while remaining in common midpoint m*."""
    torch.manual_seed(31)
    u = torch.randn(16, 64) * 5.0
    d1 = torch.randn(16, 64) * 0.5
    d2 = torch.randn(16, 64) * 0.5
    v1, v2 = u + d1, u + d2

    train_res = torch.cat([d1, d2, torch.randn(200, 64) * 0.5], dim=0)
    proj = C25.SharedResidualProjector(out_dim=16, scale_mode="shared_rms_scalar").fit(train_res)

    r1, r2 = proj.transform(d1), proj.transform(d2)
    z0 = proj.transform(u)
    z1, z2 = proj.transform(v1), proj.transform(v2)

    # Exact linearity: z_star - z0 == r_star
    assert torch.allclose(z1 - z0, r1, atol=1e-5)
    assert torch.allclose(z2 - z0, r2, atol=1e-5)
    # Pair differential cancels source u identically
    d_res = 0.5 * (r1 - r2)
    d_abs = 0.5 * (z1 - z2)
    assert torch.allclose(d_res, d_abs, atol=1e-5)
    # Common midpoint retains source u in H1
    m_res = 0.5 * (r1 + r2)
    m_abs = 0.5 * (z1 + z2)
    assert torch.allclose(m_abs - m_res, z0, atol=1e-5)
    assert float(m_abs.pow(2).mean()) > 5.0 * float(m_res.pow(2).mean())


def test_split_manifest_disjointness_all_four_benchmarks():
    """Verify strict zero leakage across splits/folds in frozen split_manifest.json."""
    proto = D31.load_w31_protocol("configs/w31_protocol.yaml")
    sm = D31._load_split_manifest(proto)
    # Privasis: 300 docs partitioned into 5 disjoint folds
    pz_folds = sm["privasis"]["doc_folds"]
    assert len(pz_folds) == 300
    assert set(pz_folds.values()) == {0, 1, 2, 3, 4}
    # RedacBench: 514 docs partitioned into 5 policy-grouped folds with ZERO cross-fold primary policy overlap
    rb_rows = [json.loads(l) for l in (ROOT / "data/w15/prepared/redacbench.jsonl").read_text().splitlines() if l.strip()]
    rb_folds = sm["redacbench"]["doc_folds"]
    assert len(rb_rows) == 514 and len(rb_folds) == 514
    pol_to_folds: dict[str, set[int]] = {}
    for r in rb_rows:
        pid = r["active_policies"][0]["id"] if r.get("active_policies") else r["id"]
        pol_to_folds.setdefault(pid, set()).add(int(rb_folds[r["id"]]))
    assert len(pol_to_folds) == 69
    assert all(len(fs) == 1 for fs in pol_to_folds.values()), "Primary policy leaked across RedacBench folds!"


def test_mask_audit_accounting():
    fake_view = {
        "copy_w": [1.0, 1.0, 0.25, 0.0, 0.0, 1.0],
        "edit_w": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "keep_w": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "delta_mask": [False, False, False, True, True, False],
    }
    au = D31._compute_view_mask_audit(fake_view, alpha_edit=1.5, alpha_keep=1.5)
    assert au["n_tok"] == 6
    assert au["n_copy"] == 3 and au["n_unk"] == 1 and au["n_edit"] == 1 and au["n_keep"] == 1 and au["n_delta"] == 2
    assert abs(au["bal_share_copy"] - 0.25) < 1e-9
    assert abs(au["bal_share_edit"] - 0.375) < 1e-9
    assert abs(au["bal_share_keep"] - 0.375) < 1e-9


def test_rb_policy_cluster_micro_f1_bootstrap():
    """Verify RedacBench policy-cluster bootstrap recomputes micro F1 inside every replicate."""
    import w31_judge_and_score as J31

    items = [
        {"id": "d1", "active_policies": [{"id": "P1"}], "propositions": [{"id": "p1", "sensitive": True}, {"id": "p2", "sensitive": False}]},
        {"id": "d2", "active_policies": [{"id": "P2"}], "propositions": [{"id": "p1", "sensitive": True}, {"id": "p2", "sensitive": False}]},
        {"id": "d3", "active_policies": [{"id": "P3"}], "propositions": [{"id": "p1", "sensitive": True}, {"id": "p2", "sensitive": False}]},
    ]
    # System A: 100% security (not entailed), 100% utility (entailed) -> F1 = 100
    j_a = {d["id"]: {"entailed": {"p1": False, "p2": True}} for d in items}
    # System B: 0% security (entailed), 100% utility (entailed) -> F1 = 0
    j_b = {d["id"]: {"entailed": {"p1": True, "p2": True}} for d in items}
    res = J31.paired_rb_policy_micro_bootstrap(items, j_a, j_b, n_resamples=200, seed=31)
    assert res["rb_sec"]["delta_pp"] == 100.0
    assert res["rb_util"]["delta_pp"] == 0.0
    assert res["rb_f1"]["delta_pp"] == 100.0
    assert res["rb_f1"]["n_clusters"] == 3
    assert res["rb_f1"]["zero_excluded"] is True

