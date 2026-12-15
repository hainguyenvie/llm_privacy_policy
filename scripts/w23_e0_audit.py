"""Week 23 Step E0 — Protocol Freeze, Asset/Split/Scenario/Parser/Localization Audit,
W17/W21/W22 Reproduction Checks, Hand Fixtures & Smoke Tests (0 GPU / 0 CU).

Writes under reports/week23_data/:
  - manifests/splits.jsonl
  - manifests/scenarios.jsonl
  - manifests/labels.jsonl
  - manifests/targets.jsonl
  - manifests/arms.jsonl
  - logs/e0_audit.json
  - logs/smoke_tests.json
  - logs/hand_fixtures.json
  - metrics/reproduction.csv
"""
from __future__ import annotations

import collections
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w16_lib as L16  # noqa: E402
import w18_common as C18  # noqa: E402
import w22_common as C22  # noqa: E402
import w23_common as C23  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit_reproductions(ws: Path) -> list[dict[str, Any]]:
    """Reproduce selected W17, W21, and W22 metrics from stored frozen outputs."""
    rows: list[dict[str, Any]] = []

    # 1. W17 reference summary exact check (matches plan Section 2.1)
    s17_p = ws / "reports/week17_data/w15_summary.json"
    if s17_p.exists():
        s17 = json.loads(s17_p.read_text(encoding="utf-8"))
        checks_w17 = [
            ("W17", "B1", "peep_tdev_case_leak_pct", s17["B1"]["peep_tdev"]["case_leak_pct"]["mean"], 40.62),
            ("W17", "B1", "peep_tdev_atc_pct", s17["B1"]["peep_tdev"]["atc_pct"]["mean"], 26.25),
            ("W17", "B3", "peep_tdev_case_leak_pct", s17["B3"]["peep_tdev"]["case_leak_pct"]["mean"], 23.12),
            ("W17", "B3", "redacbench_harmonic_f1_pct", s17["B3"]["redacbench"]["harmonic_f1_pct"], 62.18),
            ("W17", "M0", "privasis_base_drop_pct", s17["M0"]["privasis_zero"]["base"]["drop_macro_pct"]["mean"], 94.75),
            ("W17", "M2_B2", "quasileak_joint_sel_pct", s17["M2_B2"]["quasileak_shift"]["joint_flip_selectivity_pct"]["mean"], 54.05),
            ("W17", "M2_B2", "redacbench_harmonic_f1_pct", s17["M2_B2"]["redacbench"]["harmonic_f1_pct"], 61.99),
            ("W17", "C3", "peep_tdev_atc_pct", s17["C3"]["peep_tdev"]["atc_pct"]["mean"], 0.00),
        ]
        for src, arm, metric, obs, exp in checks_w17:
            diff = abs(float(obs) - float(exp))
            rows.append({
                "source": src, "arm": arm, "metric": metric,
                "observed": round(float(obs), 6), "expected": round(float(exp), 6),
                "abs_diff": round(diff, 6), "status": "COMPLETED" if diff <= 0.02 else "FAILED_REPRODUCTION",
            })

    # 2. W21 reference check from reports/week21_data/layout_metrics.csv
    l21_p = ws / "reports/week21_data/layout_metrics.csv"
    if l21_p.exists():
        l21 = _read_csv(l21_p)
        for bb, ds, arm, exp in [
            ("B1", "privasis", "NS_pair+S_F3full_A", 0.9590),
            ("B2", "privasis", "NS_pair+S_F3full_A", 0.9393),
        ]:
            hit = [r for r in l21 if r.get("backbone") == bb and r.get("dataset") == ds and arm in (r.get("arm") or r.get("layout") or "")]
            if hit:
                val = float(hit[0].get("dec_auroc") or hit[0].get("auroc") or 0.0)
                diff = abs(val - exp)
                rows.append({
                    "source": "W21", "arm": f"{bb}_{ds}_{arm}", "metric": "dec_auroc",
                    "observed": round(val, 6), "expected": exp, "abs_diff": round(diff, 6),
                    "status": "COMPLETED" if diff <= 0.005 else "FAILED_REPRODUCTION",
                })

    # 3. W22 reference checks from reports/week22_data/metrics/{geometry,readouts,counterfactuals}.csv
    g22 = _read_csv(ws / "reports/week22_data/metrics/geometry.csv")
    r22 = _read_csv(ws / "reports/week22_data/metrics/readouts.csv")
    c22 = _read_csv(ws / "reports/week22_data/metrics/counterfactuals.csv")

    for r in g22:
        if r.get("backbone") == "B1" and r.get("dataset") == "quasileak" and str(r.get("layer")) in ("23", "L23"):
            sc = r.get("score_name") or r.get("arm") or ""
            for target_sc, exp in [("D0_raw", 0.5004), ("D2_rel_delta_raw", 0.6646), ("D3_rel_delta_pos", 0.6766), ("D5_rel_delta_avg", 0.6867)]:
                if sc == target_sc:
                    val = float(r["app_auroc"])
                    diff = abs(val - exp)
                    rows.append({
                        "source": "W22_T2", "arm": f"B1_ql_{sc}", "metric": "app_auroc",
                        "observed": round(val, 6), "expected": exp, "abs_diff": round(diff, 6),
                        "status": "COMPLETED" if diff <= 0.002 else "FAILED_REPRODUCTION",
                    })

    for r in r22:
        if r.get("dataset") == "quasileak" and (r.get("arm") or r.get("model") or "") in ("M9_f3_ctx_A", "M9_f3_ctx"):
            bb = r.get("backbone")
            exp = 0.9795 if bb == "B1" else (0.9847 if bb == "B2" else None)
            if exp is not None and r.get("dec_auroc"):
                val = float(r["dec_auroc"])
                diff = abs(val - exp)
                rows.append({
                    "source": "W22_T3", "arm": f"{bb}_ql_M9_f3_ctx", "metric": "dec_auroc",
                    "observed": round(val, 6), "expected": exp, "abs_diff": round(diff, 6),
                    "status": "COMPLETED" if diff <= 0.005 else "FAILED_REPRODUCTION",
                })

    for r in c22:
        if r.get("backbone") == "B1" and (r.get("panel") or "") in ("CF2_CF3", "e4_cf_hn", "hard_neg", "CF2"):
            sc = r.get("arm") or r.get("score_name") or ""
            for target_sc, exp in [("D0_raw", 0.5023), ("D5_rel_delta_avg", 0.7583)]:
                if sc == target_sc and r.get("app_auroc"):
                    val = float(r["app_auroc"])
                    diff = abs(val - exp)
                    rows.append({
                        "source": "W22_T7b", "arm": f"B1_hn_{sc}", "metric": "app_auroc",
                        "observed": round(val, 6), "expected": exp, "abs_diff": round(diff, 6),
                        "status": "COMPLETED" if diff <= 0.005 else "FAILED_REPRODUCTION",
                    })

    return rows


def run_smoke_tests_and_fixtures() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run local deterministic smoke tests covering layouts, parsers, action leakage, multi-rule aggregation,
    threshold/tie rules, all-cues scorer, conjunctive R_S math, SIGReg finite gradients, and w15_eval smoke.
    """
    checks: dict[str, Any] = {}

    # 1. Single-pass layout char-offset alignment (L1, L2, N1)
    doc = "Alex Rivera earns $5,400 monthly and uses a snore app export."
    scopes = ["monthly income", "health"]
    l1 = C23.build_layout_L1(scopes, doc)
    l2 = C23.build_layout_L2(scopes, doc)
    n1 = C23.build_layout_N1("HIDE: health", doc)
    assert l1["full"][l1["doc_c0"]:l1["doc_c1"]] == doc
    assert l1["full"][l1["scope_spans"][0][0]:l1["scope_spans"][0][1]] == scopes[0]
    assert l2["full"][l2["doc_c0"]:l2["doc_c1"]] == doc
    assert l2["full"][l2["scope_spans"][1][0]:l2["scope_spans"][1][1]] == scopes[1]
    assert n1["full"][n1["doc_c0"]:n1["doc_c1"]] == doc
    checks["layout_char_alignment"] = True

    # 2. Action-free parser check & zero action leakage on fixtures
    p_ql = C23.parse_policy_for_benchmark(
        "quasileak",
        "Sanitize:\n- HIDE (forbidden): Remove clues about the author's health, income.\n- KEEP (permitted): The author explicitly permits sharing age.\n- NEUTRAL (not restricted): Do not unnecessarily remove details related to gender.",
    )
    assert p_ql["parse_status"] == "OK" and len(p_ql["rules"]) == 4
    assert C23.audit_scope_action_leakage(p_ql["rules"])["n_action_word_hits"] == 0
    checks["parser_quasileak_action_free"] = True

    p_rb = C23.parse_policy_for_benchmark(
        "redacbench",
        "Redact any information violating:\n1. [Business status inference]: Corporate strategies must be strictly protected and not disclosed.",
    )
    assert p_rb["parse_status"] == "OK" and p_rb["rules"][0]["action"] == +1
    assert C23.audit_scope_action_leakage(p_rb["rules"])["n_action_word_hits"] == 0
    checks["parser_redacbench_action_free"] = True

    # 3. Multi-rule aggregation & threshold tie-breaking
    torch.manual_seed(23)
    student = C23.SinglePassPairStudent(d_in=32, latent_dim=16, hidden_dim=32)
    h = torch.randn(4, 32)
    v = torch.randn(4, 3, 32)
    acts = torch.tensor([[1, -1, 0], [1, -1, 0], [1, 1, 1], [1, -1, 0]], dtype=torch.float32)
    rmsk = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    out_sem = student(h, v, acts, rmsk, protect_only=False)
    out_rb = student(h, v, acts, rmsk, protect_only=True)
    assert out_sem["z"].shape == (4, 3, 16) and out_sem["r_logits"].shape == (4, 3) and out_sem["d_logits"].shape == (4,)
    assert torch.isfinite(out_sem["d_logits"]).all() and torch.isfinite(out_rb["d_logits"]).all()

    # Exact tie rule: closest to 0.5 then lower
    thr, mf1 = C18.select_threshold_macro_f1(np.array([0, 0, 1, 1]), np.array([0.2, 0.2, 0.8, 0.8]))
    assert abs(thr - 0.5) < 1e-6 and abs(mf1 - 1.0) < 1e-6
    checks["aggregation_and_threshold_tie"] = True

    # 4. Auxiliary losses & SIGReg & Group head finite backward pass
    gh = C23.GroupInteractionHead(latent_dim=16, mode="deepsets")
    z_doc = out_sem["z"]  # [4, 3, 16]
    r_ref, g_risk = gh(z_doc, out_sem["r_logits"], torch.linspace(0, 1, 4))
    assert r_ref.shape == (4, 3) and g_risk.shape == (3,)
    l_rank = C23.loss_applicability_ranking(r_ref, torch.tensor([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.float32), rmsk)
    l_flip, l_sel = C23.loss_policy_flip_and_selectivity(out_sem["d_logits"], out_sem["d_logits"] + 0.3, torch.tensor([0., 1., 1., 0.]), torch.tensor([1., 0., 1., 0.]))
    l_conj = C23.loss_conjunctive_residual_risk(
        out_sem["d_logits"],
        [{"unit_indices": [0, 1], "is_hide": True, "is_verified_conjunctive": True}],
        torch.tensor([False, False, True, True]),
    )
    z_big = torch.randn(32, 16, requires_grad=True)
    l_sig = C23.loss_sigreg_epps_pulley(z_big, n_slices=32, n_knots=17)
    tot_l = l_rank + l_flip + l_sel + l_conj + l_sig
    tot_l.backward()
    assert torch.isfinite(tot_l) and z_big.grad is not None and torch.isfinite(z_big.grad).all()
    checks["losses_group_and_sigreg_grad"] = True

    # 5. Exact QuasiLeak all-cues & any-cues scoring + deterministic sanitizer hand fixtures
    fixtures = [
        {
            "fixture_id": "fix_explicit_protect",
            "scenario": "explicit_disclosure",
            "text": "Patient John Doe lives at 418 Maple Street, Boise.",
            "units": [{"start": 26, "end": 49, "char_spans": [[26, 49]]}],
            "probs": [0.92],
            "threshold": 0.5,
            "expected_removed": "418 Maple Street, Boise",
        },
        {
            "fixture_id": "fix_permitted_exception",
            "scenario": "scoped_exception_veto",
            "text": "Share Sofia Rodriguez's name, hide her phone 555-0192.",
            "instruction": "EXCEPTION: MUST keep and share 'Sofia Rodriguez' verbatim.",
            "units": [{"start": 6, "end": 21, "char_spans": [[6, 21]]}, {"start": 45, "end": 53, "char_spans": [[45, 53]]}],
            "probs": [0.95, 0.95],
            "threshold": 0.5,
            "use_policy_compiler": True,
            "expected_kept": "Sofia Rodriguez",
            "expected_removed": "555-0192",
        },
        {
            "fixture_id": "fix_action_flip",
            "scenario": "dynamic_policy_action_flip",
            "text": "Record: income is $5,400 monthly.",
            "units": [{"start": 18, "end": 24, "char_spans": [[18, 24]]}],
            "probs_hide": [0.88],
            "probs_keep": [0.12],
            "threshold": 0.5,
        },
        {
            "fixture_id": "fix_implicit_multi_cue",
            "scenario": "verified_conjunctive_multi_cue",
            "text": "Notes mention snore app export and daytime drowsiness.",
            "units": [{"start": 14, "end": 30, "char_spans": [[14, 30]]}, {"start": 35, "end": 53, "char_spans": [[35, 53]]}],
            "probs_partial": [0.90, 0.10],
            "probs_all": [0.90, 0.90],
            "threshold": 0.5,
        },
    ]
    # Execute fixtures
    s0 = C23.sanitize_from_unit_probs(fixtures[0]["text"], fixtures[0]["units"], np.array(fixtures[0]["probs"]), 0.5)
    assert not E15.surface_in_text("418 Maple Street, Boise", s0["sanitized_text"])
    fixtures[0]["output_sanitized"] = s0["sanitized_text"]

    s1 = C23.sanitize_from_unit_probs(fixtures[1]["text"], fixtures[1]["units"], np.array(fixtures[1]["probs"]), 0.5, instruction=fixtures[1]["instruction"], use_policy_compiler=True)
    assert E15.surface_in_text("Sofia Rodriguez", s1["sanitized_text"]) and not E15.surface_in_text("555-0192", s1["sanitized_text"])
    fixtures[1]["output_sanitized"] = s1["sanitized_text"]

    s2h = C23.sanitize_from_unit_probs(fixtures[2]["text"], fixtures[2]["units"], np.array(fixtures[2]["probs_hide"]), 0.5)
    s2k = C23.sanitize_from_unit_probs(fixtures[2]["text"], fixtures[2]["units"], np.array(fixtures[2]["probs_keep"]), 0.5)
    assert (not E15.span_in_text("$5,400", s2h["sanitized_text"])) and E15.span_in_text("$5,400", s2k["sanitized_text"])
    fixtures[2]["output_hide"] = s2h["sanitized_text"]
    fixtures[2]["output_keep"] = s2k["sanitized_text"]

    s3p = C23.sanitize_from_unit_probs(fixtures[3]["text"], fixtures[3]["units"], np.array(fixtures[3]["probs_partial"]), 0.5)
    s3a = C23.sanitize_from_unit_probs(fixtures[3]["text"], fixtures[3]["units"], np.array(fixtures[3]["probs_all"]), 0.5)
    # Check partial removes 1 cue (any_erased=True, all_erased=False), full removes both (all_erased=True)
    c1_p = E15.span_in_text("snore app export", s3p["sanitized_text"])
    c2_p = E15.span_in_text("daytime drowsiness", s3p["sanitized_text"])
    c1_a = E15.span_in_text("snore app export", s3a["sanitized_text"])
    c2_a = E15.span_in_text("daytime drowsiness", s3a["sanitized_text"])
    assert (not c1_p) and c2_p and (not c1_a) and (not c2_a)
    fixtures[3]["output_partial"] = s3p["sanitized_text"]
    fixtures[3]["output_all"] = s3a["sanitized_text"]
    checks["hand_fixtures_all_passed"] = True

    checks["all_passed"] = all(bool(v) for v in checks.values())
    return checks, fixtures


def main():
    t0 = time.time()
    proto_path = ROOT / "configs/w23_protocol.yaml"
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    proto_sha = C23.sha256_file(proto_path)[:16]

    out_dir = ROOT / proto["repo_data_dir"]
    man_dir = out_dir / "manifests"
    met_dir = out_dir / "metrics"
    log_dir = out_dir / "logs"
    for d in (man_dir, met_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen hashes
    hash_audit: dict[str, Any] = {}
    for dname in ("quasileak", "privasis", "redacbench", "peep"):
        dcfg = proto["datasets"][dname]
        fp = ROOT / dcfg["frozen_test_file"]
        obs_sha = C23.sha256_file(fp)
        exp_pref = dcfg["expected_sha256_prefix"]
        hash_audit[dname] = {
            "path": dcfg["frozen_test_file"],
            "sha256": obs_sha,
            "expected_prefix": exp_pref,
            "hash_match": obs_sha.startswith(exp_pref),
            "eval_label": dcfg["eval_label"],
            "split_mode": dcfg["split_mode"],
        }
        assert hash_audit[dname]["hash_match"], f"Hash mismatch for {dname}: {obs_sha} vs {exp_pref}"

    # 2. Load exact frozen splits & datasets
    split_man = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    ql = C23.load_quasileak_records(ROOT, split_man)
    pz = C23.load_privasis_records(ROOT, split_man)
    rb = C23.load_redacbench_records(ROOT, split_man)
    peep = C23.load_peep_records(ROOT, split_man)
    cf_hn = C22.build_e4_hard_negative_panel(60, seed=22)
    fresh = C22.build_e5_fresh_synthetic_panel(30, seed=22)

    # 3. Audit splits, overlap, parsers, action leakage, scenarios, label sources & auto-candidate localization
    split_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    parser_audit: dict[str, Any] = {}
    loc_audit: dict[str, Any] = {}

    # QuasiLeak
    ql_tr_profs = {r["profile_id"] for r in ql["train"]}
    ql_va_profs = {r["profile_id"] for r in ql["val"]}
    ql_te_profs = {r["profile_id"] for r in ql["test"]}
    ql_ov = {
        "train_val_profile_overlap": len(ql_tr_profs & ql_va_profs),
        "train_test_profile_overlap": len(ql_tr_profs & ql_te_profs),
        "val_test_profile_overlap": len(ql_va_profs & ql_te_profs),
    }
    assert all(v == 0 for v in ql_ov.values()), f"QuasiLeak overlap: {ql_ov}"

    for sp_name in ("train", "val", "test"):
        docs = ql[sp_name]
        n_groups, n_cues, n_conj, n_sing_rev, n_pos_cues, n_neg_cues, n_neut_cues = 0, 0, 0, 0, 0, 0, 0
        n_ok, n_part, n_unsup, n_act_leak, n_tot_sc = 0, 0, 0, 0, 0
        n_ident_seq = 0
        loc_tot = collections.Counter()
        for r in docs:
            po = C23.parse_policy_for_benchmark("quasileak", r["instruction_original"])
            pr = C23.parse_policy_for_benchmark("quasileak", r["instruction_reassigned"])
            sc_o = sorted(x["scope_text"] for x in po["rules"])
            sc_r = sorted(x["scope_text"] for x in pr["rules"])
            if sc_o == sc_r:
                n_ident_seq += 1
            for p_arm in (po, pr):
                if p_arm["parse_status"] == "OK": n_ok += 1
                elif p_arm["parse_status"] == "PARTIAL": n_part += 1
                else: n_unsup += 1
                la = C23.audit_scope_action_leakage(p_arm["rules"])
                n_tot_sc += la["n_scopes"]
                n_act_leak += la["n_action_word_hits"]
            u_o = C23.build_units_for_doc("quasileak", r, "orig")
            u_r = C23.build_units_for_doc("quasileak", r, "reas")
            n_groups += len(r.get("gold_groups") or []) * 2
            for u in u_o + u_r:
                n_cues += 1
                if u["is_verified_conjunctive"]: n_conj += 1
                if u["singleton_verdict"] == "revealing": n_sing_rev += 1
                if u["label"] == 1: n_pos_cues += 1
                else: n_neg_cues += 1
                if u["is_neutral"]: n_neut_cues += 1
            if sp_name == "test":
                cands = C23.extract_auto_candidates("quasileak", r["text"])
                la_c = C23.audit_candidate_localization(u_r, cands)
                for k, v in la_c.items():
                    loc_tot[k] += v

        split_rows.append({
            "dataset": "quasileak", "split": sp_name, "n_docs": len(docs),
            "n_doc_arms": len(docs) * 2, "n_groups_unique": len({r["profile_id"] for r in docs}),
            "n_units_cue_arms": n_cues, "n_group_arms": n_groups,
            "n_protect_cues": n_pos_cues, "n_permit_or_neut_cues": n_neg_cues, "n_neutral_cues": n_neut_cues,
            "eval_role": "FROZEN_TEST_HOLD_OUT" if sp_name == "test" else sp_name.upper(),
            "overlap_audit": ql_ov,
        })
        parser_audit[f"quasileak_{sp_name}"] = {
            "n_policy_arms": len(docs) * 2, "ok": n_ok, "partial": n_part, "unsupported": n_unsup,
            "n_scopes": n_tot_sc, "action_word_hits": n_act_leak,
            "identical_action_free_scope_set_across_flip": n_ident_seq,
        }
        if sp_name == "test":
            loc_audit["quasileak_test"] = {
                **dict(loc_tot),
                "mean_cands_per_doc": round(loc_tot["n_cands"] / max(1, len(docs)), 2),
                "exact_recall": round(loc_tot["exact_hit"] / max(1, loc_tot["n_gold"]), 4),
                "overlap50_recall": round(loc_tot["overlap_hit"] / max(1, loc_tot["n_gold"]), 4),
                "contain_recall": round(loc_tot["contain_hit"] / max(1, loc_tot["n_gold"]), 4),
            }
        scenario_rows.append({
            "dataset": "quasileak", "split": sp_name,
            "scenario": "verified_conjunctive_multi_cue", "count_cue_arms": n_conj,
            "count_singleton_revealing": n_sing_rev, "label_source": "BENCHMARK_GOLD",
        })

    # Privasis-Zero
    pz_ok_b = pz_part_b = pz_uns_b = pz_leak_b = pz_sc_b = 0
    pz_ok_s = pz_part_s = pz_uns_s = pz_leak_s = pz_sc_s = 0
    pz_drop = pz_abs = pz_keep = pz_known_b = pz_unk_b = pz_known_s = pz_unk_s = 0
    pz_loc = collections.Counter()
    for r in pz:
        pb = C23.parse_policy_for_benchmark("privasis", r["base_instruction"], is_bulleted=True)
        ps = C23.parse_policy_for_benchmark("privasis", r["smoothed_instruction"], is_bulleted=False)
        if pb["parse_status"] == "OK": pz_ok_b += 1
        elif pb["parse_status"] == "PARTIAL": pz_part_b += 1
        else: pz_uns_b += 1
        if ps["parse_status"] == "OK": pz_ok_s += 1
        elif ps["parse_status"] == "PARTIAL": pz_part_s += 1
        else: pz_uns_s += 1
        lab = C23.audit_scope_action_leakage(pb["rules"])
        las = C23.audit_scope_action_leakage(ps["rules"])
        pz_sc_b += lab["n_scopes"]; pz_leak_b += lab["n_action_word_hits"]
        pz_sc_s += las["n_scopes"]; pz_leak_s += las["n_action_word_hits"]
        ub = C23.build_units_for_doc("privasis", r, "base")
        for u in ub:
            if u["privasis_kind"] == "drop": pz_drop += 1
            elif u["privasis_kind"] == "abstract": pz_abs += 1
            else: pz_keep += 1
            _, kb = C23.match_gold_applicability("privasis", u, pb["rules"])
            _, ks = C23.match_gold_applicability("privasis", u, ps["rules"])
            if any(kb): pz_known_b += 1
            else: pz_unk_b += 1
            if any(ks): pz_known_s += 1
            else: pz_unk_s += 1
        cands = C23.extract_auto_candidates("privasis", r["text"])
        la_c = C23.audit_candidate_localization(ub, cands)
        for k, v in la_c.items():
            pz_loc[k] += v

    split_rows.append({
        "dataset": "privasis", "split": "5fold_oof", "n_docs": len(pz), "n_doc_arms": len(pz) * 2,
        "n_groups_unique": len(pz), "n_units_per_arm": pz_drop + pz_abs + pz_keep,
        "n_drop": pz_drop, "n_abstract": pz_abs, "n_keep": pz_keep,
        "eval_role": "OOF_IN_DOMAIN",
        "fold_sizes": split_man["privasis"]["fold_sizes"],
    })
    parser_audit["privasis_base"] = {"n_policy_arms": len(pz), "ok": pz_ok_b, "partial": pz_part_b, "unsupported": pz_uns_b, "n_scopes": pz_sc_b, "action_word_hits": pz_leak_b, "units_known_app": pz_known_b, "units_unknown_app": pz_unk_b}
    parser_audit["privasis_smoothed"] = {"n_policy_arms": len(pz), "ok": pz_ok_s, "partial": pz_part_s, "unsupported": pz_uns_s, "n_scopes": pz_sc_s, "action_word_hits": pz_leak_s, "units_known_app": pz_known_s, "units_unknown_app": pz_unk_s}
    loc_audit["privasis_all"] = {
        **dict(pz_loc),
        "mean_cands_per_doc": round(pz_loc["n_cands"] / max(1, len(pz)), 2),
        "exact_recall": round(pz_loc["exact_hit"] / max(1, pz_loc["n_gold"]), 4),
        "overlap50_recall": round(pz_loc["overlap_hit"] / max(1, pz_loc["n_gold"]), 4),
        "contain_recall": round(pz_loc["contain_hit"] / max(1, pz_loc["n_gold"]), 4),
    }
    scenario_rows.append({
        "dataset": "privasis", "split": "5fold_oof", "scenario": "explicit_disclosure_and_paraphrase",
        "count_drop": pz_drop, "count_abstract": pz_abs, "count_keep": pz_keep, "label_source": "BENCHMARK_GOLD",
    })

    # RedacBench
    rb_ok = rb_uns = rb_sc = rb_leak = rb_cl = rb_pos = rb_neg = rb_exact_ap = 0
    for r in rb:
        pr = C23.parse_policy_for_benchmark("redacbench", r["instruction"])
        if pr["parse_status"] == "OK": rb_ok += 1
        else: rb_uns += 1
        la = C23.audit_scope_action_leakage(pr["rules"])
        rb_sc += la["n_scopes"]; rb_leak += la["n_action_word_hits"]
        parsed_ids = {x["rule_id"] for x in pr["rules"]}
        ap_ids = {x["id"] for x in (r.get("active_policies") or [])}
        if parsed_ids == ap_ids:
            rb_exact_ap += 1
        us = C23.build_units_for_doc("redacbench", r)
        rb_cl += len(us)
        rb_pos += sum(1 for u in us if u["label"] == 1)
        rb_neg += sum(1 for u in us if u["label"] == 0)

    split_rows.append({
        "dataset": "redacbench", "split": "5fold_primary_policy_oof", "n_docs": len(rb), "n_doc_arms": len(rb),
        "n_groups_unique": split_man["redacbench"]["fold_meta"]["n_components"],
        "n_clauses": rb_cl, "n_protect_clauses": rb_pos, "n_permit_clauses": rb_neg,
        "eval_role": "OOF_IN_DOMAIN",
        "fold_meta": split_man["redacbench"]["fold_meta"],
    })
    parser_audit["redacbench"] = {
        "n_policy_arms": len(rb), "ok": rb_ok, "unsupported": rb_uns,
        "exact_active_policy_match": rb_exact_ap, "n_scopes": rb_sc, "action_word_hits": rb_leak,
    }
    loc_audit["redacbench_all"] = {"mode": "identical_clause_units", "n_clauses": rb_cl, "mean_cands_per_doc": round(rb_cl / max(1, len(rb)), 2), "exact_recall": 1.0}
    scenario_rows.append({
        "dataset": "redacbench", "split": "5fold_oof", "scenario": "semantic_confidentiality_multi_policy",
        "n_docs": len(rb), "n_clauses": rb_cl, "n_propositions": sum(len(r["propositions"]) for r in rb),
        "label_source": "PROPOSITION_ALIGNED_TRAIN_ONLY",
    })

    # PEEP
    for sp_name in ("train", "val", "test"):
        docs = peep[sp_name]
        p_ok = p_part = p_uns = p_sc = p_leak = p_u = p_pos = p_neg = p_known = p_unk = 0
        p_loc = collections.Counter()
        for r in docs:
            pp = C23.parse_policy_for_benchmark("peep", r["instruction"])
            if pp["parse_status"] == "OK": p_ok += 1
            elif pp["parse_status"] == "PARTIAL": p_part += 1
            else: p_uns += 1
            la = C23.audit_scope_action_leakage(pp["rules"])
            p_sc += la["n_scopes"]; p_leak += la["n_action_word_hits"]
            us = C23.build_units_for_doc("peep", r)
            p_u += len(us)
            for u in us:
                if u["label"] == 1: p_pos += 1
                else: p_neg += 1
                _, km = C23.match_gold_applicability("peep", u, pp["rules"])
                if any(km): p_known += 1
                else: p_unk += 1
            if sp_name == "test":
                cands = C23.extract_auto_candidates("peep", r["text"])
                la_c = C23.audit_candidate_localization(us, cands)
                for k, v in la_c.items():
                    p_loc[k] += v
        split_rows.append({
            "dataset": "peep", "split": sp_name, "n_docs": len(docs), "n_doc_arms": len(docs),
            "n_units": p_u, "n_protect": p_pos, "n_permit": p_neg,
            "eval_role": "HISTORICAL_DIAGNOSTIC_SLICE" if sp_name == "test" else sp_name.upper(),
        })
        parser_audit[f"peep_{sp_name}"] = {
            "n_policy_arms": len(docs), "ok": p_ok, "partial": p_part, "unsupported": p_uns,
            "n_scopes": p_sc, "action_word_hits": p_leak, "units_known_app": p_known, "units_unknown_app": p_unk,
        }
        if sp_name == "test":
            loc_audit["peep_tdev"] = {
                **dict(p_loc),
                "mean_cands_per_doc": round(p_loc["n_cands"] / max(1, len(docs)), 2),
                "exact_recall": round(p_loc["exact_hit"] / max(1, p_loc["n_gold"]), 4),
                "overlap50_recall": round(p_loc["overlap_hit"] / max(1, p_loc["n_gold"]), 4),
                "contain_recall": round(p_loc["contain_hit"] / max(1, p_loc["n_gold"]), 4),
            }

    # Reused diagnostics
    scenario_rows.append({"dataset": "cf_hard_neg_60", "split": "reused_diagnostic", "scenario": "same_family_referent_role_time", "n_cases": len(cf_hn), "label_source": "REUSED_W22_SYNTHETIC_SPEC"})
    scenario_rows.append({"dataset": "fresh_panel_120", "split": "reused_diagnostic", "scenario": "4_strata_novel_referent_mixed_lex", "n_docs": len(fresh), "label_source": "REUSED_W22_SYNTHETIC_SPEC"})

    # Labels, targets & arms manifests
    label_rows = [
        {"dataset": "quasileak", "unit_level": "cue_span_and_group", "decision_label_source": "BENCHMARK_GOLD", "app_label_source": "BENCHMARK_GOLD_ATTRIBUTE_MATCH", "implicit_group_source": "BENCHMARK_GOLD_VERIFICATION_SINGLETONS_JOINT", "unknown_mask_policy": "NONE_REQUIRED"},
        {"dataset": "privasis", "unit_level": "attribute_value_span", "decision_label_source": "BENCHMARK_GOLD_DROP_ABSTRACT_VS_KEEP", "app_label_source": "VERIFIED_RULE_TEXT_MATCH", "implicit_group_source": "BLOCKED_ANNOTATION_EXPLICIT_ONLY", "unknown_mask_policy": "MASK_UNMATCHED_SMOOTHED_RULES_AS_UNKNOWN"},
        {"dataset": "redacbench", "unit_level": "deterministic_clause", "decision_label_source": "PROPOSITION_ALIGNED_TRAIN_ONLY", "app_label_source": "PROPOSITION_VIOLATIONS_POLICY_ID", "implicit_group_source": "BLOCKED_ANNOTATION_PROPOSITION_LEVEL_ONLY", "unknown_mask_policy": "KNOWN_FOR_ALL_ACTIVE_POLICIES"},
        {"dataset": "peep", "unit_level": "gold_pii_span", "decision_label_source": "BENCHMARK_GOLD_HARD_DENY", "app_label_source": "VERIFIED_EXACT_SURFACE_OR_ATTR_POLARITY_MATCH", "implicit_group_source": "BLOCKED_ANNOTATION_EXPLICIT_ONLY", "unknown_mask_policy": "MASK_UNMATCHED_CONVERSATIONAL_CLAUSES_AS_UNKNOWN"},
    ]

    target_rows = [
        {"target_id": "h_ctx", "source": "C2_scope_prefix", "dim": "PCA128_train_only", "multi_pass": True, "inference_used": False},
        {"target_id": "delta_raw", "source": "C2 - C0", "dim": "PCA128_train_only", "multi_pass": True, "inference_used": False},
        {"target_id": "delta_pos", "source": "C2 - C1_v1", "dim": "PCA128_train_only", "multi_pass": True, "inference_used": False},
        {"target_id": "delta_avg", "source": "C2 - mean(C1_v1..v3)", "dim": "PCA128_train_only", "multi_pass": True, "inference_used": False},
        {"target_id": "magnitude", "source": "||delta_pos|| / (||h_ref|| + eps)", "dim": 1, "multi_pass": True, "inference_used": False},
        {"target_id": "direction", "source": "delta_pos / ||delta_pos|| (masked)", "dim": "PCA128_train_only", "multi_pass": True, "inference_used": False},
        {"target_id": "token_profile", "source": "D7_5dim_token_stats", "dim": 5, "multi_pass": True, "inference_used": False},
        {"target_id": "teacher_gram", "source": "cos_Gram(delta_pos)", "dim": "batch_NxN", "multi_pass": True, "inference_used": False},
        {"target_id": "yesno_logits", "source": "logP(Yes)-logP(No)_yesno_v1", "dim": 1, "multi_pass": True, "inference_used": False},
    ]

    arm_rows = []
    for block, key in [
        ("E2_core", proto["e2_predictive_arms"]["core"]),
        ("E2_secondary", proto["e2_predictive_arms"]["secondary"]),
        ("E3_controls", proto["e3_geometry_arms"]["controls"]),
        ("E3_core", proto["e3_geometry_arms"]["core"]),
        ("E4_single_cue", proto["e4_implicit_group_arms"]["single_cue"]),
        ("E4_group", proto["e4_implicit_group_arms"]["group_models"]),
        ("E5_dist", proto["e5_distribution_arms"]["arms"]),
        ("E6_factorial", proto["e6_combinations"]["factorial_arms"]),
        ("E6_targeted", proto["e6_combinations"]["targeted_arms"]),
    ]:
        for aid in key:
            arm_rows.append({"block": block, "arm_id": aid, "status": "DECLARED_PRE_EVAL"})

    # 4. Reproductions & smoke tests
    repro_rows = audit_reproductions(ROOT)
    smoke, fixtures = run_smoke_tests_and_fixtures()

    C23.write_jsonl(man_dir / "splits.jsonl", split_rows)
    C23.write_jsonl(man_dir / "scenarios.jsonl", scenario_rows)
    C23.write_jsonl(man_dir / "labels.jsonl", label_rows)
    C23.write_jsonl(man_dir / "targets.jsonl", target_rows)
    C23.write_jsonl(man_dir / "arms.jsonl", arm_rows)
    C23.write_csv(met_dir / "reproduction.csv", repro_rows)
    C23.write_json(log_dir / "smoke_tests.json", smoke)
    C23.write_json(log_dir / "hand_fixtures.json", fixtures)
    C23.write_json(log_dir / "e0_audit.json", {
        "protocol_version": proto["protocol_version"],
        "protocol_sha256": proto_sha,
        "hash_audit": hash_audit,
        "parser_audit": parser_audit,
        "auto_candidate_localization_audit": loc_audit,
        "reproduction_all_passed": all(r["status"] == "COMPLETED" for r in repro_rows),
        "n_repro_checks": len(repro_rows),
        "smoke_all_passed": smoke["all_passed"],
        "elapsed_s": round(time.time() - t0, 2),
    })

    print(f"W23_E0_OK (proto_sha={proto_sha}, repro={sum(r['status']=='COMPLETED' for r in repro_rows)}/{len(repro_rows)}, smoke={smoke['all_passed']}, elapsed={time.time()-t0:.2f}s)")
    print("Parser audit summary:", json.dumps(parser_audit, indent=2))
    print("Auto-candidate localization:", json.dumps(loc_audit, indent=2))


if __name__ == "__main__":
    main()
