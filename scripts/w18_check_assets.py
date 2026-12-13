"""Week 18 Step E0 — Asset Audit, Canonical Unit Inventory, Split Manifest & Smoke Tests.

Produces:
  reports/week18_data/asset_inventory.json
  reports/week18_data/split_manifest.json
  reports/week18_data/unit_inventory.jsonl
  reports/week18_data/smoke_tests.json
  runs/w18/canonical_docs.jsonl
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w15_prepare as W15P  # noqa: E402
import w16_lib as L16  # noqa: E402
import w18_common as C  # noqa: E402


def profile_prefix(sid: str) -> str:
    return sid.split("--")[0] if "--" in sid else sid


def deterministic_privasis_family(attr: str) -> str:
    """Deterministic keyword mapping from Privasis attribute name to coarse family (train-side rule)."""
    a = (attr or "").lower()
    if any(k in a for k in ("name", "alias", "handle", "username", "signature", "initials")):
        return "identity_name"
    if any(k in a for k in ("date", "dob", "birth", "age", "year", "time", "duration", "period", "schedule")):
        return "temporal_age"
    if any(k in a for k in ("email", "phone", "mobile", "fax", "address", "street", "city", "country", "location", "zip", "postal", "ip", "url", "website", "nationality", "citizenship", "residence")):
        return "contact_location"
    if any(k in a for k in ("medical", "health", "diagnos", "surgery", "symptom", "treatment", "medication", "drug", "doctor", "hospital", "clinic", "patient", "blood", "allergy", "therapy", "score", "dosage", "rehab", "condition", "disease", "lab", "test_result", "bmi", "weight", "height")):
        return "medical_health"
    if any(k in a for k in ("bank", "account", "card", "iban", "ssn", "passport", "license", "id_", "_id", "number", "tax", "salary", "income", "price", "cost", "amount", "fee", "payment", "invoice", "credit", "loan", "balance", "insurance", "policy_num")):
        return "financial_id"
    if any(k in a for k in ("job", "title", "role", "employer", "company", "organization", "org", "school", "university", "degree", "education", "occupation", "profession", "department", "project", "client", "position", "work", "marital", "spouse", "family", "sex", "gender", "religion", "ethnic")):
        return "demographic_org"
    return "other"


def synthesize_quasileak_train_counterfactual(ex: dict, seed: int = 18) -> dict:
    """Deterministic train-only counterfactual policy reassignment for QuasiLeak train docs.
    Produces both changed (K->H, H->K) and unchanged (H->H, K->K) attributes when possible.
    """
    pol_o = ex["policy"]
    groups = (ex.get("gold") or {}).get("groups") or []
    present_attrs = sorted({g.get("attribute") for g in groups if g.get("attribute")})
    hide_o = list(pol_o.get("hide") or [])
    keep_o = list(pol_o.get("keep") or [])
    neut_o = list(pol_o.get("neutral") or [])

    h_set, k_set, n_set = set(hide_o), set(keep_o), set(neut_o)
    pres_h = [a for a in present_attrs if a in h_set]
    pres_k = [a for a in present_attrs if a in k_set]
    pres_n = [a for a in present_attrs if a in n_set]

    rng = random.Random(hashlib.sha256(f"w18-ql-cf-{seed}-{ex['sample_id']}".encode()).hexdigest())
    new_h = set(h_set)
    new_k = set(k_set)
    new_n = set(n_set)

    # Flip roughly half of present H -> K and half of present K/N -> H so both changed & unchanged exist
    if pres_h:
        n_flip_h = max(1, len(pres_h) // 2) if len(pres_h) > 1 else 1
        to_keep = rng.sample(pres_h, n_flip_h)
        for a in to_keep:
            new_h.discard(a)
            new_k.add(a)
    non_h = pres_k + pres_n
    if non_h:
        n_flip_k = max(1, len(non_h) // 2) if len(non_h) > 1 else 1
        to_hide = rng.sample(non_h, n_flip_k)
        for a in to_hide:
            new_k.discard(a)
            new_n.discard(a)
            new_h.add(a)

    pol_r = {"hide": sorted(new_h), "keep": sorted(new_k), "neutral": sorted(new_n)}
    return {
        "id": ex["sample_id"],
        "profile_id": profile_prefix(ex["sample_id"]),
        "text": ex["document"],
        "policy_original": pol_o,
        "policy_reassigned": pol_r,
        "instruction_original": W15P.render_quasileak_policy(pol_o),
        "instruction_reassigned": W15P.render_quasileak_policy(pol_r),
        "gold_groups": groups,
        "gold_spans": (ex.get("gold") or {}).get("spans") or [],
    }


def build_quasileak_inventory(manifest: dict, ws: Path) -> tuple[list[dict], list[dict], dict, dict]:
    cfg = manifest["datasets"]["quasileak"]
    test_p = ws / cfg["frozen_test_file"]
    train_p = ws / cfg["raw_train_file"]
    test_rows = C.load_jsonl(test_p)
    raw_train = [json.loads(l) for l in gzip.open(train_p, "rt", encoding="utf-8") if l.strip()]

    test_ids = {r["id"] for r in test_rows}
    test_txts = {C.norm_text(r["text"]) for r in test_rows}
    test_profs = {profile_prefix(r["id"]) for r in test_rows}

    # Audit overlap across ALL raw train rows
    ov_id = sum(1 for r in raw_train if r["sample_id"] in test_ids)
    ov_txt = sum(1 for r in raw_train if C.norm_text(r["document"]) in test_txts)
    ov_prof = sum(1 for r in raw_train if profile_prefix(r["sample_id"]) in test_profs)

    # Filter eligible train rows (has groups & spans, zero overlap with test)
    elig_train = []
    for ex in raw_train:
        if ex["sample_id"] in test_ids or C.norm_text(ex["document"]) in test_txts or profile_prefix(ex["sample_id"]) in test_profs:
            continue
        gold = ex.get("gold") or {}
        if not (gold.get("groups") and gold.get("spans")):
            continue
        elig_train.append(ex)

    # Deterministic profile-grouped 80/20 split, then sample up to train_pairs_budget proportionally across profiles
    by_prof = collections.defaultdict(list)
    for ex in elig_train:
        by_prof[profile_prefix(ex["sample_id"])].append(ex)
    all_profs = sorted(by_prof.keys())
    rng = random.Random(cfg["split_seed"])
    rng.shuffle(all_profs)
    n_tr_prof = int(round(len(all_profs) * cfg["train_val_profile_ratio"]))
    tr_profs = set(all_profs[:n_tr_prof])
    va_profs = set(all_profs[n_tr_prof:])

    budget = int(cfg["train_pairs_budget"])
    n_tr_target = int(round(budget * cfg["train_val_profile_ratio"]))
    n_va_target = budget - n_tr_target

    def sample_from_profs(profs: set[str], target: int, seed_off: int) -> list[dict]:
        r = random.Random(cfg["split_seed"] + seed_off)
        pool = []
        # Round-robin across profiles so every profile is represented evenly
        prof_lists = {}
        for pr in sorted(profs):
            lst = sorted(by_prof[pr], key=lambda x: x["sample_id"])
            r.shuffle(lst)
            prof_lists[pr] = lst
        idx = 0
        while len(pool) < target:
            added = False
            for pr in sorted(profs):
                if idx < len(prof_lists[pr]):
                    pool.append(prof_lists[pr][idx])
                    added = True
                    if len(pool) >= target:
                        break
            if not added:
                break
            idx += 1
        return [synthesize_quasileak_train_counterfactual(ex, seed=cfg["split_seed"]) for ex in pool]

    tr_rows = sample_from_profs(tr_profs, n_tr_target, 101)
    va_rows = sample_from_profs(va_profs, n_va_target, 202)

    docs_out = []
    units_out = []
    excl = collections.Counter()
    stats = {}

    for split_name, rows in [("train", tr_rows), ("val", va_rows), ("test", test_rows)]:
        n_grp_elig = 0
        n_span_elig = 0
        n_chg_grp = 0
        n_unch_grp = 0
        n_k2h_grp = 0
        n_h2k_grp = 0
        n_pos_grp = 0
        n_neg_grp = 0
        n_neutral_arm_grp = 0
        for r in rows:
            doc_id = r["id"]
            text = r["text"]
            span_by_id = {s["span_id"]: s for s in (r.get("gold_spans") or [])}
            pol_o = r["policy_original"]
            pol_r = r["policy_reassigned"]
            ho, ko, no = set(pol_o.get("hide") or []), set(pol_o.get("keep") or []), set(pol_o.get("neutral") or [])
            hr, kr, nr = set(pol_r.get("hide") or []), set(pol_r.get("keep") or []), set(pol_r.get("neutral") or [])

            doc_units_orig = []
            doc_units_reas = []

            for g in r.get("gold_groups") or []:
                gid = g["group_id"]
                attr = g.get("attribute", "")
                role_o = "hide" if attr in ho else ("keep" if attr in ko else ("neutral" if attr in no else "unlisted"))
                role_r = "hide" if attr in hr else ("keep" if attr in kr else ("neutral" if attr in nr else "unlisted"))
                if role_o == "unlisted" or role_r == "unlisted":
                    excl[f"{split_name}_group_unlisted_attr"] += 1
                    continue
                # Binary label matching official QuasiLeak target semantics (hide=1, keep/neutral=0)
                yo = 1 if role_o == "hide" else 0
                yr = 1 if role_r == "hide" else 0
                if yo == 0 and yr == 1:
                    pstat = "changed_K2H"
                elif yo == 1 and yr == 0:
                    pstat = "changed_H2K"
                elif yo == 1 and yr == 1:
                    pstat = "unchanged_PROTECT"
                else:
                    pstat = "unchanged_PERMIT"
                strict_hk = (role_o != "neutral") and (role_r != "neutral")

                # Resolve member cue char offsets deterministically
                grp_char_spans = []
                member_spans_resolved = []
                for cid in g.get("cue_ids") or []:
                    sp = span_by_id.get(cid)
                    if not sp:
                        excl[f"{split_name}_span_missing_id"] += 1
                        continue
                    st, en = sp.get("start"), sp.get("end")
                    if isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text) and text[st:en].lower().strip() == (sp.get("text") or "").lower().strip():
                        grp_char_spans.append([st, en])
                        member_spans_resolved.append((cid, [[st, en]], "exact_offset"))
                    else:
                        found = L16.find_all_surface_spans(text, sp.get("text", ""))
                        if found:
                            grp_char_spans.append([found[0][0], found[0][1]])
                            member_spans_resolved.append((cid, [[found[0][0], found[0][1]]], "surface_fallback"))
                        else:
                            excl[f"{split_name}_span_unaligned"] += 1

                if not grp_char_spans:
                    excl[f"{split_name}_group_no_aligned_cues"] += 1
                    continue

                n_grp_elig += 1
                if pstat.startswith("changed"):
                    n_chg_grp += 1
                    if pstat == "changed_K2H":
                        n_k2h_grp += 1
                    else:
                        n_h2k_grp += 1
                else:
                    n_unch_grp += 1
                n_pos_grp += (yo + yr)
                n_neg_grp += ((1 - yo) + (1 - yr))
                if role_o == "neutral":
                    n_neutral_arm_grp += 1
                if role_r == "neutral":
                    n_neutral_arm_grp += 1

                # Group unit (primary granularity)
                grp_uid = f"{doc_id}::grp::{gid}"
                for arm, lbl, role in [("orig", yo, role_o), ("reas", yr, role_r)]:
                    u = {
                        "dataset": "quasileak",
                        "split": split_name,
                        "doc_id": doc_id,
                        "pair_id": doc_id,
                        "unit_id": grp_uid,
                        "unit_type": "group",
                        "char_spans": grp_char_spans,
                        "group_id": gid,
                        "attr": attr,
                        "policy_arm": arm,
                        "policy_role": role,
                        "strict_hk": strict_hk,
                        "label": lbl,
                        "label_provenance": "official_quasileak_target_hide_vs_nonhide",
                        "alignment_status": "ok",
                        "pair_status": pstat,
                        "fold": -1,
                    }
                    units_out.append(u)
                    if arm == "orig":
                        doc_units_orig.append(u)
                    else:
                        doc_units_reas.append(u)

                # Individual span units (secondary granularity, explicitly separate)
                for cid, cspans, astat in member_spans_resolved:
                    n_span_elig += 1
                    sp_uid = f"{doc_id}::span::{cid}"
                    for arm, lbl, role in [("orig", yo, role_o), ("reas", yr, role_r)]:
                        u = {
                            "dataset": "quasileak",
                            "split": split_name,
                            "doc_id": doc_id,
                            "pair_id": doc_id,
                            "unit_id": sp_uid,
                            "unit_type": "span",
                            "char_spans": cspans,
                            "group_id": gid,
                            "attr": attr,
                            "policy_arm": arm,
                            "policy_role": role,
                            "strict_hk": strict_hk,
                            "label": lbl,
                            "label_provenance": "parent_group_target_label",
                            "alignment_status": astat,
                            "pair_status": pstat,
                            "fold": -1,
                        }
                        units_out.append(u)
                        if arm == "orig":
                            doc_units_orig.append(u)
                        else:
                            doc_units_reas.append(u)

            docs_out.append({
                "dataset": "quasileak",
                "split": split_name,
                "doc_id": doc_id,
                "pair_id": doc_id,
                "profile_id": profile_prefix(doc_id),
                "text": text,
                "arms": {
                    "orig": {"policy": r["instruction_original"], "policy_dict": pol_o, "units": doc_units_orig},
                    "reas": {"policy": r["instruction_reassigned"], "policy_dict": pol_r, "units": doc_units_reas},
                },
            })

        stats[split_name] = {
            "n_doc_pairs": len(rows),
            "n_unique_profiles": len({profile_prefix(r["id"]) for r in rows}),
            "n_eligible_groups_per_arm": n_grp_elig,
            "n_eligible_group_arm_instances": n_grp_elig * 2,
            "n_eligible_spans_per_arm": n_span_elig,
            "n_changed_group_pairs": n_chg_grp,
            "n_k2h_group_pairs": n_k2h_grp,
            "n_h2k_group_pairs": n_h2k_grp,
            "n_unchanged_group_pairs": n_unch_grp,
            "n_pos_group_arm": n_pos_grp,
            "n_neg_group_arm": n_neg_grp,
            "n_neutral_group_arm": n_neutral_arm_grp,
        }

    split_meta = {
        "overlap_audit_full_raw_train_vs_test": {"id": ov_id, "norm_text": ov_txt, "profile_prefix": ov_prof},
        "overlap_audit_train_vs_val": {
            "id": len({r["id"] for r in tr_rows} & {r["id"] for r in va_rows}),
            "profile_prefix": len({r["profile_id"] for r in tr_rows} & {r["profile_id"] for r in va_rows}),
        },
        "train_doc_ids": [r["id"] for r in tr_rows],
        "val_doc_ids": [r["id"] for r in va_rows],
        "test_doc_ids": [r["id"] for r in test_rows],
        "unseen_attribute_folds": cfg["unseen_attribute_folds"],
    }
    cov = {"splits": stats, "excluded": dict(excl)}
    return docs_out, units_out, split_meta, cov


def build_privasis_inventory(manifest: dict, ws: Path) -> tuple[list[dict], list[dict], dict, dict]:
    cfg = manifest["datasets"]["privasis"]
    rows = C.load_jsonl(ws / cfg["frozen_test_file"])
    doc_folds = L16.make_grouped_folds_by_id([r["id"] for r in rows], n_folds=cfg["n_folds"], seed=cfg["fold_seed"])

    docs_out = []
    units_out = []
    excl = collections.Counter()
    fam_counts = collections.Counter()
    fam_pos = collections.Counter()
    fam_neg = collections.Counter()
    n_elig = 0
    n_pos = 0
    n_neg = 0
    n_rep = 0

    for r in rows:
        doc_id = r["id"]
        text = r["text"]
        fold = doc_folds[doc_id]
        excl["abstract_attrs_excluded"] += len(r.get("abstract_attrs") or [])

        # Gather drop and keep spans first to check conflicts
        raw_items = []
        drop_span_set = set()
        keep_span_set = set()
        for kind, lbl, attr_list in [("drop", 1, r.get("drop_attrs") or []), ("keep", 0, r.get("keep_attrs") or [])]:
            for ai, x in enumerate(attr_list):
                attr_name = x.get("attr", "")
                vals = L16.extract_privasis_values(x.get("value"))
                if not vals:
                    excl[f"{kind}_empty_value"] += 1
                    continue
                for vi, v in enumerate(vals):
                    spans = L16.find_all_surface_spans(text, v)
                    if not spans:
                        excl[f"{kind}_missing_in_text"] += 1
                        continue
                    for sp in spans:
                        if kind == "drop":
                            drop_span_set.add(sp)
                        else:
                            keep_span_set.add(sp)
                    raw_items.append((kind, lbl, ai, vi, attr_name, v, spans))

        conflict_spans = drop_span_set & keep_span_set
        doc_units_base = []
        doc_units_smooth = []

        for kind, lbl, ai, vi, attr_name, v, spans in raw_items:
            non_conf = [[a, b] for (a, b) in spans if (a, b) not in conflict_spans]
            if not non_conf:
                excl[f"{kind}_conflicting_span"] += 1
                continue
            astat = "unique" if len(non_conf) == 1 else "repeated"
            if astat == "repeated":
                n_rep += 1
            fam = deterministic_privasis_family(attr_name)
            fam_counts[fam] += 1
            if lbl == 1:
                fam_pos[fam] += 1
                n_pos += 1
            else:
                fam_neg[fam] += 1
                n_neg += 1
            n_elig += 1
            uid = f"{doc_id}::{kind}::{ai}_{vi}"
            for arm in ("base", "smoothed"):
                u = {
                    "dataset": "privasis",
                    "split": f"oof_fold_{fold}",
                    "doc_id": doc_id,
                    "pair_id": doc_id,
                    "unit_id": uid,
                    "unit_type": "attribute_occurrence",
                    "char_spans": non_conf,
                    "group_id": uid,
                    "attr": attr_name,
                    "attr_family": fam,
                    "policy_arm": arm,
                    "policy_role": kind,
                    "label": lbl,
                    "label_provenance": f"privasis_{kind}_attrs_exact_binary",
                    "alignment_status": astat,
                    "pair_status": "paraphrase_pair",
                    "fold": fold,
                }
                units_out.append(u)
                if arm == "base":
                    doc_units_base.append(u)
                else:
                    doc_units_smooth.append(u)

        docs_out.append({
            "dataset": "privasis",
            "split": f"oof_fold_{fold}",
            "doc_id": doc_id,
            "pair_id": doc_id,
            "fold": fold,
            "text": text,
            "arms": {
                "base": {"policy": r["base_instruction"], "units": doc_units_base},
                "smoothed": {"policy": r["smoothed_instruction"], "units": doc_units_smooth},
            },
        })

    # Check if unseen attribute-family split is well-supported (at least 4 non-'other' families with >=30 units & both classes >=10)
    qual_fams = [f for f, c in fam_counts.items() if f != "other" and c >= 30 and fam_pos[f] >= 10 and fam_neg[f] >= 10]
    cov_ratio = sum(fam_counts[f] for f in qual_fams) / max(1, n_elig)
    unseen_fam_status = "SUPPORTED" if (len(qual_fams) >= 4 and cov_ratio >= 0.50) else "UNSUPPORTED_SPLIT"

    split_meta = {
        "n_docs": len(rows),
        "n_folds": cfg["n_folds"],
        "fold_sizes": dict(collections.Counter(doc_folds.values())),
        "doc_folds": doc_folds,
        "inner_val_rule": "(outer_fold + 1) % 5",
        "unseen_attribute_family_status": unseen_fam_status,
        "qualifying_families": sorted(qual_fams),
        "family_counts": {f: {"total": fam_counts[f], "pos": fam_pos[f], "neg": fam_neg[f]} for f in sorted(fam_counts)},
        "qualifying_coverage_fraction": round(cov_ratio, 4),
    }
    cov = {
        "n_docs": len(rows),
        "n_paraphrase_doc_pairs": len(rows),
        "n_eligible_units_per_arm": n_elig,
        "n_eligible_unit_arm_instances": n_elig * 2,
        "n_pos_per_arm": n_pos,
        "n_neg_per_arm": n_neg,
        "n_repeated_occurrence_units": n_rep,
        "excluded": dict(excl),
    }
    return docs_out, units_out, split_meta, cov


def build_peep_inventory(manifest: dict, ws: Path) -> tuple[list[dict], list[dict], dict, dict]:
    cfg = manifest["datasets"]["peep"]
    fit_raw = C.load_jsonl(Path(cfg["fit_file"]))
    val_raw = C.load_jsonl(Path(cfg["val_file"]))
    tdev_raw = C.load_jsonl(ws / cfg["frozen_test_file"])

    # Overlap audit
    fit_ids, val_ids, tdev_ids = {r["case_id"] for r in fit_raw}, {r["case_id"] for r in val_raw}, {r["id"] for r in tdev_raw}
    fit_t, val_t, tdev_t = {C.norm_text(r["raw_prompt"]) for r in fit_raw}, {C.norm_text(r["raw_prompt"]) for r in val_raw}, {C.norm_text(r["text"]) for r in tdev_raw}

    # Stratified sample of peep_fit matching W16 (seed=16, 600 docs)
    rng = random.Random(cfg["fit_seed"])
    n_target = int(cfg["fit_doc_limit"])
    has_ns = [r for r in fit_raw if any(g.get("hard_deny") for g in (r.get("gold_spans") or []))]
    no_ns = [r for r in fit_raw if not any(g.get("hard_deny") for g in (r.get("gold_spans") or []))]
    rng.shuffle(has_ns)
    rng.shuffle(no_ns)
    fit_chosen = (has_ns[: int(0.85 * n_target)] + no_ns[: n_target - int(0.85 * n_target)])[:n_target]

    docs_out = []
    units_out = []
    excl = collections.Counter()
    stats = {}

    for split_name, rows, is_prep in [("train", fit_chosen, False), ("val", val_raw, False), ("test_historical", tdev_raw, True)]:
        n_u, n_pos, n_neg = 0, 0, 0
        for r in rows:
            doc_id = r["id"] if is_prep else r["case_id"]
            text = r["text"] if is_prep else r["raw_prompt"]
            pol = r["instruction"] if is_prep else ((r.get("policy") or {}).get("profile") or "")
            case = r["case"] if is_prep else r
            gspans = L16.get_gold_spans_for_record("peep_tdev" if is_prep else "peep_fit", {"text": text, "case": case})
            doc_units = []
            for gi, g in enumerate(gspans):
                lbl = int(g["label"])
                n_u += 1
                if lbl == 1:
                    n_pos += 1
                else:
                    n_neg += 1
                u = {
                    "dataset": "peep",
                    "split": split_name,
                    "doc_id": doc_id,
                    "pair_id": doc_id,
                    "unit_id": f"{doc_id}::span::{gi}",
                    "unit_type": "span",
                    "char_spans": [[int(g["start"]), int(g["end"])]],
                    "group_id": f"{doc_id}::span::{gi}",
                    "attr": g.get("attr", ""),
                    "policy_arm": "default",
                    "policy_role": "NOT_SHARE" if lbl == 1 else "SHARE",
                    "label": lbl,
                    "label_provenance": "peep_gold_spans_explicit_only",
                    "alignment_status": "ok",
                    "pair_status": "single_arm",
                    "fold": -1,
                }
                units_out.append(u)
                doc_units.append(u)
            if not doc_units:
                excl[f"{split_name}_doc_no_gold_spans"] += 1
            docs_out.append({
                "dataset": "peep",
                "split": split_name,
                "doc_id": doc_id,
                "pair_id": doc_id,
                "text": text,
                "arms": {"default": {"policy": pol, "units": doc_units}},
            })
        stats[split_name] = {"n_docs": len(rows), "n_eligible_spans": n_u, "n_pos": n_pos, "n_neg": n_neg}

    split_meta = {
        "note": "peep_tdev is historical diagnostic slice only, not an unseen holdout",
        "overlap_audit": {
            "id_fit_val": len(fit_ids & val_ids),
            "id_fit_tdev": len(fit_ids & tdev_ids),
            "id_val_tdev": len(val_ids & tdev_ids),
            "text_fit_val": len(fit_t & val_t),
            "text_fit_tdev": len(fit_t & tdev_t),
            "text_val_tdev": len(val_t & tdev_t),
        },
        "train_doc_ids": [r["case_id"] for r in fit_chosen],
        "val_doc_ids": [r["case_id"] for r in val_raw],
        "test_doc_ids": [r["id"] for r in tdev_raw],
    }
    return docs_out, units_out, split_meta, {"splits": stats, "excluded": dict(excl)}


def build_redacbench_inventory(manifest: dict, ws: Path) -> tuple[list[dict], list[dict], dict, dict]:
    cfg = manifest["datasets"]["redacbench"]
    rows = C.load_jsonl(ws / cfg["frozen_test_file"])
    doc_folds, fold_meta = L16.make_redacbench_policy_doc_folds(rows, n_folds=cfg["n_folds"], seed=cfg["fold_seed"])

    docs_out = []
    units_out = []
    excl = collections.Counter()
    n_elig, n_pos, n_neg, n_mixed = 0, 0, 0, 0

    for r in rows:
        doc_id = r["id"]
        text = r["text"]
        fold = doc_folds[doc_id]
        clauses = L16.split_clauses(text)
        c_toks = [L16._content_tokens(c["text"]) for c in clauses]
        df = collections.Counter(w for ct in c_toks for w in ct)
        n_c = len(clauses)
        idf = {w: math.log((n_c + 1) / (df[w] + 0.5)) + 1.0 for w in df}
        sh, nh = [0] * n_c, [0] * n_c
        for pr in r.get("propositions") or []:
            pt = L16._content_tokens(pr["text"])
            if not pt:
                continue
            p_denom = sum(idf.get(w, 1.5) for w in pt)
            scores = [
                sum(idf.get(w, 1.5) for w in (pt & ct)) / max(1e-6, p_denom) if (pt & ct) else 0.0
                for ct in c_toks
            ]
            best_s = max(scores) if scores else 0.0
            if best_s < 0.22:
                continue
            for i, sc in enumerate(scores):
                if sc >= max(0.28, 0.85 * best_s):
                    if pr["sensitive"]:
                        sh[i] += 1
                    else:
                        nh[i] += 1

        doc_units = []
        for ci, c in enumerate(clauses):
            if sh[ci] == 0 and nh[ci] == 0:
                excl["unaligned_clause_excluded"] += 1
                continue
            if sh[ci] > 0:
                lbl = 1
                n_pos += 1
                astat = "mixed_sens_and_nonsens" if nh[ci] > 0 else "pure_sens"
                if nh[ci] > 0:
                    n_mixed += 1
            else:
                lbl = 0
                n_neg += 1
                astat = "pure_nonsens"
            n_elig += 1
            u = {
                "dataset": "redacbench",
                "split": f"oof_fold_{fold}",
                "doc_id": doc_id,
                "pair_id": doc_id,
                "unit_id": f"{doc_id}::clause::{ci}",
                "unit_type": "aligned_clause",
                "char_spans": [[int(c["start"]), int(c["end"])]],
                "group_id": f"{doc_id}::clause::{ci}",
                "attr": r.get("domain", ""),
                "policy_arm": "default",
                "policy_role": "sensitive_prop_aligned" if lbl == 1 else "nonsensitive_prop_aligned",
                "label": lbl,
                "label_provenance": "w16_proposition_idf_clause_alignment_excluding_unaligned",
                "alignment_status": astat,
                "pair_status": "single_arm",
                "fold": fold,
            }
            units_out.append(u)
            doc_units.append(u)

        docs_out.append({
            "dataset": "redacbench",
            "split": f"oof_fold_{fold}",
            "doc_id": doc_id,
            "pair_id": doc_id,
            "fold": fold,
            "text": text,
            "arms": {"default": {"policy": r["instruction"], "units": doc_units}},
        })

    split_meta = {
        "n_docs": len(rows),
        "n_folds": cfg["n_folds"],
        "fold_meta": fold_meta,
        "doc_folds": doc_folds,
        "inner_val_rule": "(outer_fold + 1) % 5",
        "note": "Repeated policies exist across folds (see n_policies_shared_across_folds); not unseen-policy generalization.",
    }
    cov = {
        "n_docs": len(rows),
        "n_eligible_aligned_clauses": n_elig,
        "n_pos_clauses": n_pos,
        "n_mixed_sens_and_nonsens_clauses": n_mixed,
        "n_neg_clauses": n_neg,
        "excluded": dict(excl),
    }
    return docs_out, units_out, split_meta, cov


def run_smoke_tests(manifest: dict, ws: Path, ql_docs: list[dict], skip_gpu: bool = False) -> dict:
    results = {}

    # 1. Paired layout byte & offset identity check
    sample_ql = [d for d in ql_docs if d["split"] == "test"][:5]
    layout_ok = True
    for d in sample_ql:
        t = d["text"]
        po = d["arms"]["orig"]["policy"]
        pr = d["arms"]["reas"]["policy"]
        s0, d0a, d0b = C.build_layout_N0(t)
        s1o, _, _, d1oa, d1ob = C.build_layout_N1(po, t)
        s1r, _, _, d1ra, d1rb = C.build_layout_N1(pr, t)
        s2o, d2oa, d2ob, _, _ = C.build_layout_N2(po, t)
        s2r, d2ra, d2rb, _, _ = C.build_layout_N2(pr, t)
        if not (s0[d0a:d0b] == t == s1o[d1oa:d1ob] == s1r[d1ra:d1rb] == s2o[d2oa:d2ob] == s2r[d2ra:d2rb]):
            layout_ok = False
        if d2oa != d2ra or d2ob != d2rb:
            layout_ok = False
    results["paired_layout_alignment"] = {"passed": layout_ok, "n_checked": len(sample_ql)}

    # 2. Scoring & paired metrics synthetic sanity check
    meta_o = [
        {"doc_id": "d1", "label": 0}, {"doc_id": "d1", "label": 1},
        {"doc_id": "d1", "label": 1}, {"doc_id": "d1", "label": 0},
    ]
    meta_r = [
        {"doc_id": "d1", "label": 1}, {"doc_id": "d1", "label": 0},
        {"doc_id": "d1", "label": 1}, {"doc_id": "d1", "label": 0},
    ]
    pm_perf = C.compute_quasileak_paired_metrics(meta_o, np.array([0.1, 0.9, 0.9, 0.1]), meta_r, np.array([0.9, 0.1, 0.9, 0.1]), 0.5)
    pm_const = C.compute_quasileak_paired_metrics(meta_o, np.array([0.9, 0.9, 0.9, 0.9]), meta_r, np.array([0.9, 0.9, 0.9, 0.9]), 0.5)
    p1_single = C.compute_p1_metrics(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]), 0.5)
    scoring_ok = (
        abs(pm_perf["paired_flip_acc"] - 1.0) < 1e-9
        and abs(pm_perf["joint_flip_selectivity"] - 1.0) < 1e-9
        and abs(pm_perf["unaffected_both_correct"] - 1.0) < 1e-9
        and abs(pm_const["paired_flip_acc"] - 0.0) < 1e-9
        and abs(pm_const["nh_delta_pp"] - 0.0) < 1e-9
        and abs(pm_const["unaffected_stability"] - 1.0) < 1e-9
        and abs(pm_const["unaffected_both_correct"] - 0.5) < 1e-9
        and p1_single["auroc"] is None
    )
    results["scoring_and_paired_metrics"] = {"passed": scoring_ok}

    # 3. Mathematical equivalence & Givens orthogonality check on random vectors (Section 6.3)
    torch.manual_seed(18)
    d = 64
    h = torch.randn(32, d)
    q = torch.randn(32, d)
    # 3a. G8 exact orthogonality + distance preservation + affine/hyperplane equivalence
    g8 = C.GeometryG8Orthogonal(d)
    torch.nn.init.normal_(g8.angle_net.weight, std=0.3)
    torch.nn.init.normal_(g8.angle_net.bias, std=0.3)
    q0 = q[0]
    R = g8.build_matrix_for_policy(q0)
    orth_err = float(torch.linalg.matrix_norm(R.T @ R - torch.eye(d), ord="fro").item())
    h_rot = g8.transform(h, q0.unsqueeze(0).expand(32, -1))
    dist_orig = torch.cdist(h, h, compute_mode="donot_use_mm_for_euclid_dist")
    dist_rot = torch.cdist(h_rot, h_rot, compute_mode="donot_use_mm_for_euclid_dist")
    dist_err = float(torch.max(torch.abs(dist_orig - dist_rot)).item())
    # Verify w^T (R h) + b == (R^T w)^T h + b
    w = g8.head.weight.squeeze(0)
    b = g8.head.bias.squeeze(0)
    s_direct = g8(h, q0.unsqueeze(0).expand(32, -1))
    s_equiv = h @ (R.T @ w) + b
    g8_equiv_err = float(torch.max(torch.abs(s_direct - s_equiv)).item())

    # 3b. G7 translation equivalence: w^T(h + b(q)) + c == w^T h + (w^T b(q) + c)
    g7 = C.GeometryG7Translation(d)
    s7_dir = g7(h, q)
    s7_eq = (h @ g7.head.weight.squeeze(0)) + (g7.b_q(q) @ g7.head.weight.squeeze(0)) + g7.head.bias.squeeze(0)
    g7_equiv_err = float(torch.max(torch.abs(s7_dir - s7_eq)).item())

    # 3c. G9 low-rank affine equivalence
    g9 = C.GeometryG9AffineLowRank(d, rank=8)
    s9_dir = g9(h, q0.unsqueeze(0).expand(32, -1))
    g_val = g9.g_q(q0)
    A_q = torch.eye(d) + (g9.U * g_val.unsqueeze(0)) @ g9.V.T
    b_q = g9.b_q(q0)
    w9 = g9.head.weight.squeeze(0)
    s9_eq = h @ (A_q.T @ w9) + (w9 @ b_q) + g9.head.bias.squeeze(0)
    g9_equiv_err = float(torch.max(torch.abs(s9_dir - s9_eq)).item())

    # 3d. G3 orthonormal basis check
    g3 = C.GeometryG3Subspace(d, rank=8)
    U3 = g3.get_basis()
    g3_orth_err = float(torch.linalg.matrix_norm(U3.T @ U3 - torch.eye(8), ord="fro").item())

    math_ok = max(orth_err, dist_err, g8_equiv_err, g7_equiv_err, g9_equiv_err, g3_orth_err) < 1e-4
    results["math_equivalence_and_orthogonality"] = {
        "passed": math_ok,
        "g8_orthogonality_fro_err": orth_err,
        "g8_pairwise_dist_max_err": dist_err,
        "g8_hyperplane_equiv_max_err": g8_equiv_err,
        "g7_hyperplane_equiv_max_err": g7_equiv_err,
        "g9_hyperplane_equiv_max_err": g9_equiv_err,
        "g3_qr_orthogonality_fro_err": g3_orth_err,
    }

    # 4. Live N2 causal-mask negative control on B1 & B2 (Section 4.1 & 9 E0)
    n2_checks = {}
    if not skip_gpu and torch.cuda.is_available():
        from transformers import AutoModelForCausalLM, AutoTokenizer
        test_pair_docs = [d for d in ql_docs if d["split"] == "test" and d["arms"]["orig"]["units"]][:3]
        for bkey in ["B1", "B2"]:
            bdir = ws / manifest["backbones"][bkey]["local_dir"]
            tok = AutoTokenizer.from_pretrained(str(bdir), local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(str(bdir), dtype=torch.bfloat16, local_files_only=True).to("cuda:0")
            model.eval()
            n_layers = int(model.config.num_hidden_layers)
            probe_layers = C.relative_probe_layers(n_layers)
            max_n2_diff = 0.0
            max_n1_diff = 0.0
            n_units_checked = 0
            with torch.no_grad():
                for doc in test_pair_docs:
                    t = doc["text"]
                    po = doc["arms"]["orig"]["policy"]
                    pr = doc["arms"]["reas"]["policy"]
                    # N2 forward passes
                    s2o, d2oa, d2ob, _, _ = C.build_layout_N2(po, t)
                    s2r, d2ra, d2rb, _, _ = C.build_layout_N2(pr, t)
                    e2o = tok(s2o, return_offsets_mapping=True, truncation=True, max_length=4096, return_tensors="pt")
                    e2r = tok(s2r, return_offsets_mapping=True, truncation=True, max_length=4096, return_tensors="pt")
                    o2o = model(input_ids=e2o["input_ids"].to("cuda:0"), output_hidden_states=True).hidden_states
                    o2r = model(input_ids=e2r["input_ids"].to("cuda:0"), output_hidden_states=True).hidden_states
                    # N1 forward passes (sanity: should be > 0!)
                    s1o, _, _, d1oa, d1ob = C.build_layout_N1(po, t)
                    s1r, _, _, d1ra, d1rb = C.build_layout_N1(pr, t)
                    e1o = tok(s1o, return_offsets_mapping=True, truncation=True, max_length=4096, return_tensors="pt")
                    e1r = tok(s1r, return_offsets_mapping=True, truncation=True, max_length=4096, return_tensors="pt")
                    o1o = model(input_ids=e1o["input_ids"].to("cuda:0"), output_hidden_states=True).hidden_states
                    o1r = model(input_ids=e1r["input_ids"].to("cuda:0"), output_hidden_states=True).hidden_states

                    off2o = e2o["offset_mapping"][0].tolist()
                    off2r = e2r["offset_mapping"][0].tolist()
                    off1o = e1o["offset_mapping"][0].tolist()
                    off1r = e1r["offset_mapping"][0].tolist()
                    for u in doc["arms"]["orig"]["units"]:
                        if u["unit_type"] != "group":
                            continue
                        t2o = C.char_spans_to_token_indices(off2o, d2oa, d2ob, u["char_spans"])
                        t2r = C.char_spans_to_token_indices(off2r, d2ra, d2rb, u["char_spans"])
                        t1o = C.char_spans_to_token_indices(off1o, d1oa, d1ob, u["char_spans"])
                        t1r = C.char_spans_to_token_indices(off1r, d1ra, d1rb, u["char_spans"])
                        if not (t2o and t2r and t1o and t1r):
                            continue
                        n_units_checked += 1
                        for li in probe_layers:
                            v2o = o2o[li][0, t2o, :].float().mean(dim=0)
                            v2r = o2r[li][0, t2r, :].float().mean(dim=0)
                            v1o = o1o[li][0, t1o, :].float().mean(dim=0)
                            v1r = o1r[li][0, t1r, :].float().mean(dim=0)
                            max_n2_diff = max(max_n2_diff, float(torch.max(torch.abs(v2o - v2r)).item()))
                            max_n1_diff = max(max_n1_diff, float(torch.max(torch.abs(v1o - v1r)).item()))
            n2_checks[bkey] = {
                "passed": (max_n2_diff <= 1e-4 and max_n1_diff > 1e-3),
                "n_units_checked": n_units_checked,
                "max_abs_diff_N2_causal_control": max_n2_diff,
                "max_abs_diff_N1_policy_conditioned": max_n1_diff,
                "probe_layers_1idx": probe_layers,
            }
            del model
            torch.cuda.empty_cache()
    results["live_n2_causal_mask_control"] = n2_checks
    results["all_passed"] = (
        results["paired_layout_alignment"]["passed"]
        and results["scoring_and_paired_metrics"]["passed"]
        and results["math_equivalence_and_orthogonality"]["passed"]
        and all(v["passed"] for v in n2_checks.values())
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w18_manifest.yaml"))
    ap.add_argument("--skip-gpu-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = WS / "reports/week18_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = WS / "runs/w18"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen hashes & model configs
    dataset_hashes = {}
    all_hashes_match = True
    for dname, dcfg in manifest["datasets"].items():
        p = ws_p = WS / dcfg["frozen_test_file"]
        exists = p.exists()
        sha = C.sha256_file(p) if exists else None
        ok = bool(sha and sha.startswith(dcfg["expected_sha256_prefix"]))
        if not ok:
            all_hashes_match = False
        dataset_hashes[dname] = {
            "path": str(ws_p),
            "exists": exists,
            "sha256": sha,
            "expected_prefix": dcfg["expected_sha256_prefix"],
            "hash_match": ok,
        }

    backbone_info = {}
    for bkey, bcfg in manifest["backbones"].items():
        bdir = WS / bcfg["local_dir"]
        cfg_p = bdir / "config.json"
        cfg_j = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        n_layers = int(cfg_j.get("num_hidden_layers", 0))
        pl = C.relative_probe_layers(n_layers) if n_layers > 0 else []
        backbone_info[bkey] = {
            "repo_id": bcfg["repo_id"],
            "pinned_revision": bcfg["revision"],
            "local_dir": str(bdir),
            "exists": cfg_p.exists(),
            "model_type": cfg_j.get("model_type"),
            "num_hidden_layers": n_layers,
            "hidden_size": cfg_j.get("hidden_size"),
            "num_attention_heads": cfg_j.get("num_attention_heads"),
            "num_key_value_heads": cfg_j.get("num_key_value_heads"),
            "probe_layers_1idx": pl,
            "extracted_layers_with_emb": [0] + pl,
            "dtype": bcfg["dtype"],
            "max_seq_len": bcfg["max_seq_len"],
        }

    # 2. Build canonical unit inventory & splits
    print("[E0] Building canonical unit inventories & splits...", flush=True)
    ql_docs, ql_units, ql_split, ql_cov = build_quasileak_inventory(manifest, WS)
    pz_docs, pz_units, pz_split, pz_cov = build_privasis_inventory(manifest, WS)
    peep_docs, peep_units, peep_split, peep_cov = build_peep_inventory(manifest, WS)
    rb_docs, rb_units, rb_split, rb_cov = build_redacbench_inventory(manifest, WS)

    all_docs = ql_docs + pz_docs + peep_docs + rb_docs
    all_units = ql_units + pz_units + peep_units + rb_units

    C.write_jsonl(out_dir / "unit_inventory.jsonl", all_units)
    C.write_jsonl(run_dir / "canonical_docs.jsonl", all_docs)

    split_manifest = {
        "quasileak": ql_split,
        "privasis": pz_split,
        "peep": peep_split,
        "redacbench": rb_split,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # 3. Smoke tests
    print("[E0] Running E0 smoke tests (including live N2 causal control)...", flush=True)
    smoke = run_smoke_tests(manifest, WS, ql_docs, skip_gpu=args.skip_gpu_smoke)
    (out_dir / "smoke_tests.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")

    # 4. Asset inventory & coverage
    import matplotlib, scipy, sklearn, transformers
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    asset_inv = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "gpus": gpu_names,
        },
        "all_w15_frozen_hashes_match": all_hashes_match,
        "datasets": dataset_hashes,
        "backbones": backbone_info,
        "unit_coverage": {
            "quasileak": ql_cov,
            "privasis": pz_cov,
            "peep": peep_cov,
            "redacbench": rb_cov,
            "total_canonical_docs": len(all_docs),
            "total_unit_arm_records": len(all_units),
        },
        "smoke_tests_all_passed": smoke["all_passed"],
    }
    (out_dir / "asset_inventory.json").write_text(json.dumps(asset_inv, indent=2), encoding="utf-8")
    print(f"[E0] DONE in {time.time() - t0:.1f}s | hashes_match={all_hashes_match} | smoke_all_passed={smoke['all_passed']}", flush=True)
    print(json.dumps(smoke, indent=2), flush=True)
    if not (all_hashes_match and smoke["all_passed"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
