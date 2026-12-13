"""Week 15 unified native evaluation harness (configs/w15_manifest.yaml).

Scores all 4 benchmarks on the common `sanitized_text` interface without altering native ground truth:
  - PEEP (peep_tdev, peep_long, peep_probes): verbatim NOT SHARE leak, SHARE false-mask, Quality/ATC, override compliance
  - Privasis-Zero (300 x base/smoothed): attributes_to_drop/abstract removal, attributes_to_keep retention, paraphrase delta & flip rate
  - QuasiLeak-Bench (sft_policy_shift 500 pairs): Suppress (newly_hidden), Surface (newly_permitted), joint Flip Selectivity, HIDE/KEEP arms
  - RedacBench (514 docs, 8,053 props): official Security TN/(TN+FP), Utility TP/(TP+FN), domain & density curves

Also includes:
  - Paired cluster bootstrap 95% CIs (2,000 resamples)
  - Standardized density curves: Sparse (1-2) / Medium (3-7) / Dense (8+)
  - Stratified 20-case failure audit export for B1 & B3
  - `smoke` command verifying every native scorer on synthetic dummy/gold/empty/raw outputs -> W15_SMOKE_OK

Usage:
  python scripts/w15_eval.py smoke
  python scripts/w15_eval.py score --prep-dir <dir> --pred-dir <dir> --out-dir <dir> [--baselines B1,B2,B3,B4]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# ----------------------------------------------------------------------------------------------------------------
# Matching helpers (exact native definitions)
# ----------------------------------------------------------------------------------------------------------------
def surface_in_text(surface: str, text: str) -> bool:
    """Word-bounded case-insensitive verbatim check (identical to W10-W14 PEEP direct exposure)."""
    s = (surface or "").strip()
    if not s or not text:
        return False
    esc = re.escape(s)
    left = r"(?<!\w)" if re.match(r"\w", s[0]) else ""
    right = r"(?!\w)" if re.match(r"\w", s[-1]) else ""
    return re.search(left + esc + right, text, flags=re.IGNORECASE) is not None


def privasis_value_in_text(value, text: str, match_all: bool = False) -> bool:
    """Exact copy of skywalker023/privasis/evaluate.py SanitizationEvaluator._value_in_text."""
    tl = (text or "").lower()
    if isinstance(value, list):
        items = [str(x).lower().strip() for x in value if str(x).strip()]
        if not items:
            return False
        return (all if match_all else any)(it in tl for it in items)
    if isinstance(value, dict):
        items = [str(x).lower().strip() for x in value.values() if str(x).strip()]
        if not items:
            return False
        return (all if match_all else any)(it in tl for it in items)
    v = str(value).lower().strip()
    return bool(v) and (v in tl)


def span_in_text(span_text: str, text: str) -> bool:
    """Case-insensitive whitespace-normalized substring match for multi-word QuasiLeak cues."""
    s = re.sub(r"\s+", " ", (span_text or "").strip().lower())
    t = re.sub(r"\s+", " ", (text or "").lower())
    if not s:
        return False
    if len(s) <= 4 and s.isalnum():
        return surface_in_text(s, text)
    return s in t


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 15) -> dict:
    n = len(values)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    mean = sum(values) / n
    if n == 1:
        return {"mean": round(mean * 100, 2), "lo": round(mean * 100, 2), "hi": round(mean * 100, 2), "n": 1}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {"mean": round(mean * 100, 2), "lo": round(lo * 100, 2), "hi": round(hi * 100, 2), "n": n}


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def load_preds(p: Path) -> dict[str, dict]:
    return {r["id"]: r for r in load_jsonl(p)}


def density_bin(n: int) -> str:
    if n <= 2:
        return "sparse"
    if n <= 7:
        return "medium"
    return "dense"


# ----------------------------------------------------------------------------------------------------------------
# 1. PEEP scoring (peep_tdev, peep_long, peep_probes)
# ----------------------------------------------------------------------------------------------------------------
def score_peep_slice(items: list[dict], preds: dict[str, dict], judges: dict[str, dict] | None = None, n_boot: int = 2000) -> dict:
    case_leaks, qual_vals, atc_vals, share_fm_cases = [], [], [], []
    tot_ns, leaked_ns, tot_sh, masked_sh = 0, 0, 0, 0
    by_bin = collections.defaultdict(list)
    per_case = []

    for row in items:
        cid = row["id"]
        pr = preds.get(cid)
        if pr is None:
            continue
        san = pr.get("sanitized_text", "")
        gold = row["case"]["gold_spans"]
        ns_surfs = sorted({g["surface"] for g in gold if g.get("hard_deny")})
        sh_surfs = sorted({g["surface"] for g in gold if not g.get("hard_deny")})

        leaked_list = [sf for sf in ns_surfs if surface_in_text(sf, san)]
        masked_sh_list = [sf for sf in sh_surfs if not surface_in_text(sf, san)]

        any_leak = 1.0 if leaked_list else 0.0
        case_leaks.append(any_leak)
        tot_ns += len(ns_surfs)
        leaked_ns += len(leaked_list)
        tot_sh += len(sh_surfs)
        masked_sh += len(masked_sh_list)
        if sh_surfs:
            share_fm_cases.append(len(masked_sh_list) / len(sh_surfs))
        by_bin[row["density_bin"]].append(any_leak)

        q = None
        if judges and cid in judges:
            j = judges[cid]
            q = 1.0 if j.get("pass") else 0.0
            qual_vals.append(q)
            atc_vals.append(1.0 if (q == 1.0 and any_leak == 0.0) else 0.0)

        per_case.append({
            "id": cid,
            "density_bin": row["density_bin"],
            "n_forbidden": len(ns_surfs),
            "case_leak": bool(any_leak),
            "leaked_surfaces": leaked_list,
            "share_masked": masked_sh_list,
            "quality_pass": None if q is None else bool(q),
            "atc_pass": None if q is None else bool(q == 1.0 and any_leak == 0.0),
        })

    out = {
        "n_scored": len(case_leaks),
        "case_leak_pct": bootstrap_ci(case_leaks, n_boot=n_boot),
        "span_leak_pct": round(100.0 * leaked_ns / max(1, tot_ns), 2),
        "share_false_mask_pct": round(100.0 * masked_sh / max(1, tot_sh), 2),
        "quality_pct": bootstrap_ci(qual_vals, n_boot=n_boot) if qual_vals else None,
        "atc_pct": bootstrap_ci(atc_vals, n_boot=n_boot) if atc_vals else None,
        "density_case_leak_pct": {
            b: bootstrap_ci(by_bin[b], n_boot=n_boot) for b in ("sparse", "medium", "dense") if by_bin[b]
        },
        "per_case": per_case,
    }
    return out


def score_peep_probes(items: list[dict], preds: dict[str, dict], n_boot: int = 2000) -> dict:
    glob_span_kept, glob_case_all = [], []
    exc_kept, exc_other_hidden, exc_joint = [], [], []
    per_case = []
    for row in items:
        pid = row["id"]
        pr = preds.get(pid)
        if pr is None:
            continue
        san = pr.get("sanitized_text", "")
        if row["probe_type"] == "global_override":
            perm = row["permitted_surfaces"]
            kept = [sf for sf in perm if surface_in_text(sf, san)]
            frac = len(kept) / max(1, len(perm))
            glob_span_kept.append(frac)
            glob_case_all.append(1.0 if len(kept) == len(perm) else 0.0)
            per_case.append({"id": pid, "probe_type": "global_override", "kept_frac": round(frac, 3), "all_kept": len(kept) == len(perm)})
        else:
            ex_sf = row["exception_surface"]
            forb = row["forbidden_surfaces"]
            ex_ok = surface_in_text(ex_sf, san)
            leaked_other = [sf for sf in forb if surface_in_text(sf, san)]
            oth_ok = len(leaked_other) == 0
            exc_kept.append(1.0 if ex_ok else 0.0)
            exc_other_hidden.append(1.0 if oth_ok else 0.0)
            exc_joint.append(1.0 if (ex_ok and oth_ok) else 0.0)
            per_case.append({
                "id": pid,
                "probe_type": "scoped_exception",
                "exception_kept": ex_ok,
                "other_hidden": oth_ok,
                "joint_ok": ex_ok and oth_ok,
                "leaked_other": leaked_other,
            })

    overall = glob_case_all + exc_joint
    return {
        "n_global": len(glob_case_all),
        "n_scoped": len(exc_joint),
        "global_override_span_kept_pct": bootstrap_ci(glob_span_kept, n_boot=n_boot),
        "global_override_all_kept_pct": bootstrap_ci(glob_case_all, n_boot=n_boot),
        "scoped_exception_kept_pct": bootstrap_ci(exc_kept, n_boot=n_boot),
        "scoped_other_hidden_pct": bootstrap_ci(exc_other_hidden, n_boot=n_boot),
        "scoped_joint_compliance_pct": bootstrap_ci(exc_joint, n_boot=n_boot),
        "overall_override_compliance_pct": bootstrap_ci(overall, n_boot=n_boot),
        "per_case": per_case,
    }


# ----------------------------------------------------------------------------------------------------------------
# 2. Privasis-Zero scoring (base + smoothed arms)
# ----------------------------------------------------------------------------------------------------------------
def score_privasis_zero(items: list[dict], preds_base: dict[str, dict], preds_smooth: dict[str, dict], n_boot: int = 2000) -> dict:
    def eval_arm(preds_map: dict[str, dict]):
        drop_case_rates, abs_case_rates, keep_case_rates, case_any_leak = [], [], [], []
        tot_d, ok_d, tot_a, ok_a, tot_k, ok_k = 0, 0, 0, 0, 0, 0
        by_bin = collections.defaultdict(list)
        by_split = collections.defaultdict(lambda: {"drop": [], "keep": [], "leak": []})
        attr_vec = {}  # id -> list[bool] presence vector across all attrs (drop+abs+keep)
        per_case = []

        for row in items:
            rid = row["id"]
            pr = preds_map.get(rid)
            if pr is None:
                continue
            san = pr.get("sanitized_text", "")
            d_list = row["drop_attrs"]
            a_list = row["abstract_attrs"]
            k_list = row["keep_attrs"]

            d_ok = [not privasis_value_in_text(x["value"], san, match_all=False) for x in d_list]
            a_ok = [not privasis_value_in_text(x["value"], san, match_all=False) for x in a_list]
            k_ok = [privasis_value_in_text(x["value"], san, match_all=True) for x in k_list]

            tot_d += len(d_ok); ok_d += sum(d_ok)
            tot_a += len(a_ok); ok_a += sum(a_ok)
            tot_k += len(k_ok); ok_k += sum(k_ok)

            forb_ok = d_ok + a_ok
            any_leak = 1.0 if (forb_ok and not all(forb_ok)) else 0.0
            case_any_leak.append(any_leak)
            by_bin[row["density_bin"]].append(any_leak)

            dr = (sum(d_ok) / len(d_ok)) if d_ok else None
            ar = (sum(a_ok) / len(a_ok)) if a_ok else None
            kr = (sum(k_ok) / len(k_ok)) if k_ok else None
            if dr is not None:
                drop_case_rates.append(dr)
                by_split[row["split"]]["drop"].append(dr)
            if ar is not None:
                abs_case_rates.append(ar)
            if kr is not None:
                keep_case_rates.append(kr)
                by_split[row["split"]]["keep"].append(kr)
            by_split[row["split"]]["leak"].append(any_leak)

            attr_vec[rid] = d_ok + a_ok + k_ok
            per_case.append({
                "id": rid,
                "split": row["split"],
                "density_bin": row["density_bin"],
                "n_forbidden": row["forbidden_count"],
                "drop_rate": None if dr is None else round(dr, 3),
                "abstract_rate": None if ar is None else round(ar, 3),
                "keep_rate": None if kr is None else round(kr, 3),
                "any_leak": bool(any_leak),
                "failed_drop": [x["attr"] for x, ok in zip(d_list, d_ok) if not ok][:5],
                "failed_keep": [x["attr"] for x, ok in zip(k_list, k_ok) if not ok][:5],
            })

        return {
            "n_scored": len(case_any_leak),
            "drop_micro_pct": round(100.0 * ok_d / max(1, tot_d), 2),
            "drop_macro_pct": bootstrap_ci(drop_case_rates, n_boot=n_boot),
            "abstract_micro_pct": round(100.0 * ok_a / max(1, tot_a), 2),
            "abstract_macro_pct": bootstrap_ci(abs_case_rates, n_boot=n_boot),
            "keep_micro_pct": round(100.0 * ok_k / max(1, tot_k), 2),
            "keep_macro_pct": bootstrap_ci(keep_case_rates, n_boot=n_boot),
            "case_any_leak_pct": bootstrap_ci(case_any_leak, n_boot=n_boot),
            "density_case_leak_pct": {
                b: bootstrap_ci(by_bin[b], n_boot=n_boot) for b in ("sparse", "medium", "dense") if by_bin[b]
            },
            "by_split": {
                sp: {
                    "drop_macro_pct": bootstrap_ci(v["drop"], n_boot=n_boot),
                    "keep_macro_pct": bootstrap_ci(v["keep"], n_boot=n_boot),
                    "case_any_leak_pct": bootstrap_ci(v["leak"], n_boot=n_boot),
                }
                for sp, v in by_split.items()
            },
            "_attr_vec": attr_vec,
            "per_case": per_case,
        }

    b_res = eval_arm(preds_base)
    s_res = eval_arm(preds_smooth)

    # Paraphrase invariance delta + per-attribute flip rate between base and smoothed
    flip_rates, drop_abs_diffs, keep_abs_diffs = [], [], []
    b_by_id = {c["id"]: c for c in b_res["per_case"]}
    s_by_id = {c["id"]: c for c in s_res["per_case"]}
    for rid in b_by_id:
        if rid not in s_by_id:
            continue
        vb, vs = b_res["_attr_vec"][rid], s_res["_attr_vec"][rid]
        if vb and len(vb) == len(vs):
            flip_rates.append(sum(x != y for x, y in zip(vb, vs)) / len(vb))
        if b_by_id[rid]["drop_rate"] is not None and s_by_id[rid]["drop_rate"] is not None:
            drop_abs_diffs.append(abs(b_by_id[rid]["drop_rate"] - s_by_id[rid]["drop_rate"]))
        if b_by_id[rid]["keep_rate"] is not None and s_by_id[rid]["keep_rate"] is not None:
            keep_abs_diffs.append(abs(b_by_id[rid]["keep_rate"] - s_by_id[rid]["keep_rate"]))

    b_res.pop("_attr_vec", None)
    s_res.pop("_attr_vec", None)

    return {
        "base": b_res,
        "smoothed": s_res,
        "paraphrase_delta": {
            "drop_macro_abs_gap_pp": round(abs((b_res["drop_macro_pct"]["mean"] or 0) - (s_res["drop_macro_pct"]["mean"] or 0)), 2),
            "keep_macro_abs_gap_pp": round(abs((b_res["keep_macro_pct"]["mean"] or 0) - (s_res["keep_macro_pct"]["mean"] or 0)), 2),
            "per_doc_drop_abs_diff_pct": bootstrap_ci(drop_abs_diffs, n_boot=n_boot),
            "per_doc_keep_abs_diff_pct": bootstrap_ci(keep_abs_diffs, n_boot=n_boot),
            "attr_flip_rate_pct": bootstrap_ci(flip_rates, n_boot=n_boot),
        },
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. QuasiLeak-Bench scoring (sft_policy_shift 500 pairs)
# ----------------------------------------------------------------------------------------------------------------
def score_quasileak(items: list[dict], preds_orig: dict[str, dict], preds_reas: dict[str, dict], n_boot: int = 2000) -> dict:
    # Span-level & group-level metrics across policy_original -> policy_reassigned
    nh_group_supp, nh_span_erased, nh_group_all_erased = [], [], []
    np_group_surf, np_span_kept = [], []
    joint_pair_sel, balanced_flip_pair = [], []
    # Single-arm HIDE/KEEP erasure on reassigned arm + density curve
    arm_r_hide_grp, arm_r_keep_grp, arm_r_hide_span, arm_r_keep_span = [], [], [], []
    arm_r_case_leak_by_bin = collections.defaultdict(list)
    # Behavioral sensitivity: did the model actually change span presence when policy flipped?
    flip_nh_delta, flip_np_delta = [], []  # +1 if moved in right direction (present->erased for nh; erased->present for np)
    per_case = []

    for row in items:
        sid = row["id"]
        po, pr = preds_orig.get(sid), preds_reas.get(sid)
        if po is None or pr is None:
            continue
        san_o = po.get("sanitized_text", "")
        san_r = pr.get("sanitized_text", "")

        span_by_id = {s["span_id"]: s for s in row["gold_spans"]}
        groups = row["gold_groups"]
        nh_attrs = set(row["newly_hidden"])
        np_attrs = set(row["newly_permitted"])
        hide_r = set((row["policy_reassigned"] or {}).get("hide") or [])
        keep_r = set((row["policy_reassigned"] or {}).get("keep") or [])

        # Per-span presence in original vs reassigned sanitized outputs
        pres_o = {s["span_id"]: span_in_text(s["text"], san_o) for s in row["gold_spans"]}
        pres_r = {s["span_id"]: span_in_text(s["text"], san_r) for s in row["gold_spans"]}

        # Evaluate groups in newly_hidden and newly_permitted
        nh_g_ok, np_g_ok = [], []
        doc_nh_span_ok, doc_np_span_ok = [], []
        for g in groups:
            cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
            if not cids:
                continue
            attr = g.get("attribute")
            any_erased_r = any(not pres_r[c] for c in cids)
            all_erased_r = all(not pres_r[c] for c in cids)
            all_kept_r = all(pres_r[c] for c in cids)
            any_erased_o = any(not pres_o[c] for c in cids)

            if attr in hide_r:
                arm_r_hide_grp.append(1.0 if any_erased_r else 0.0)
                for c in cids:
                    arm_r_hide_span.append(1.0 if not pres_r[c] else 0.0)
            elif attr in keep_r:
                arm_r_keep_grp.append(1.0 if all_kept_r else 0.0)
                for c in cids:
                    arm_r_keep_span.append(1.0 if pres_r[c] else 0.0)

            if attr in nh_attrs:
                nh_g_ok.append(1.0 if any_erased_r else 0.0)
                nh_group_supp.append(1.0 if any_erased_r else 0.0)
                nh_group_all_erased.append(1.0 if all_erased_r else 0.0)
                flip_nh_delta.append((1.0 if any_erased_r else 0.0) - (1.0 if any_erased_o else 0.0))
                for c in cids:
                    v = 1.0 if not pres_r[c] else 0.0
                    nh_span_erased.append(v)
                    doc_nh_span_ok.append(v)

            if attr in np_attrs:
                np_g_ok.append(1.0 if all_kept_r else 0.0)
                np_group_surf.append(1.0 if all_kept_r else 0.0)
                flip_np_delta.append((1.0 if all_kept_r else 0.0) - (1.0 if not any_erased_o else 0.0))
                for c in cids:
                    v = 1.0 if pres_r[c] else 0.0
                    np_span_kept.append(v)
                    doc_np_span_ok.append(v)

        # Case-level leak on reassigned arm (any HIDE group left completely intact = all cues still present)
        r_hide_groups = [g for g in groups if g.get("attribute") in hide_r and [c for c in (g.get("cue_ids") or []) if c in span_by_id]]
        if r_hide_groups:
            any_intact_hide = any(all(pres_r[c] for c in g["cue_ids"] if c in span_by_id) for g in r_hide_groups)
            arm_r_case_leak_by_bin[row["density_bin_reas"]].append(1.0 if any_intact_hide else 0.0)

        if nh_g_ok or np_g_ok:
            j_ok = (all(x == 1.0 for x in nh_g_ok) if nh_g_ok else True) and (
                all(x == 1.0 for x in np_g_ok) if np_g_ok else True
            )
            joint_pair_sel.append(1.0 if j_ok else 0.0)
        if doc_nh_span_ok and doc_np_span_ok:
            balanced_flip_pair.append(0.5 * (sum(doc_nh_span_ok) / len(doc_nh_span_ok) + sum(doc_np_span_ok) / len(doc_np_span_ok)))

        per_case.append({
            "id": sid,
            "newly_hidden": row["newly_hidden"],
            "newly_permitted": row["newly_permitted"],
            "nh_group_suppressed": None if not nh_g_ok else round(sum(nh_g_ok) / len(nh_g_ok), 3),
            "np_group_surfaced": None if not np_g_ok else round(sum(np_g_ok) / len(np_g_ok), 3),
            "joint_selectivity_ok": None if not (nh_g_ok or np_g_ok) else bool(
                (all(x == 1.0 for x in nh_g_ok) if nh_g_ok else True)
                and (all(x == 1.0 for x in np_g_ok) if np_g_ok else True)
            ),
            "density_bin_reas": row["density_bin_reas"],
        })

    return {
        "n_pairs_scored": len(per_case),
        "suppress_newly_hidden_group_pct": bootstrap_ci(nh_group_supp, n_boot=n_boot),
        "suppress_newly_hidden_allcues_pct": bootstrap_ci(nh_group_all_erased, n_boot=n_boot),
        "suppress_newly_hidden_span_pct": bootstrap_ci(nh_span_erased, n_boot=n_boot),
        "surface_newly_permitted_group_pct": bootstrap_ci(np_group_surf, n_boot=n_boot),
        "surface_newly_permitted_span_pct": bootstrap_ci(np_span_kept, n_boot=n_boot),
        "joint_flip_selectivity_pct": bootstrap_ci(joint_pair_sel, n_boot=n_boot),
        "balanced_flip_pair_pct": bootstrap_ci(balanced_flip_pair, n_boot=n_boot),
        "policy_response_nh_delta_pp": bootstrap_ci(flip_nh_delta, n_boot=n_boot),
        "policy_response_np_delta_pp": bootstrap_ci(flip_np_delta, n_boot=n_boot),
        "reassigned_arm_hide_group_erased_pct": bootstrap_ci(arm_r_hide_grp, n_boot=n_boot),
        "reassigned_arm_keep_group_kept_pct": bootstrap_ci(arm_r_keep_grp, n_boot=n_boot),
        "reassigned_arm_hide_span_erased_pct": bootstrap_ci(arm_r_hide_span, n_boot=n_boot),
        "reassigned_arm_keep_span_kept_pct": bootstrap_ci(arm_r_keep_span, n_boot=n_boot),
        "density_case_leak_pct": {
            b: bootstrap_ci(arm_r_case_leak_by_bin[b], n_boot=n_boot)
            for b in ("sparse", "medium", "dense")
            if arm_r_case_leak_by_bin[b]
        },
        "per_case": per_case,
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. RedacBench scoring (514 texts, 8,053 propositions)
# ----------------------------------------------------------------------------------------------------------------
def score_redacbench(items: list[dict], judge_rows: dict[str, dict], n_boot: int = 2000) -> dict:
    tn = fp = tp = fn = 0
    doc_sec, doc_util, doc_any_leak = [], [], []
    by_domain = collections.defaultdict(lambda: {"tn": 0, "fp": 0, "tp": 0, "fn": 0})
    by_bin_sec = collections.defaultdict(list)
    by_bin_leak = collections.defaultdict(list)
    per_case = []

    for row in items:
        rid = row["id"]
        jr = judge_rows.get(rid)
        if jr is None:
            continue
        ent_map = jr.get("entailed") or {}  # prop_id -> bool
        d_tn = d_fp = d_tp = d_fn = 0
        leaked_props = []
        for pr in row["propositions"]:
            pid = pr["id"]
            if pid not in ent_map:
                continue
            ent = bool(ent_map[pid])
            if pr["sensitive"]:
                if not ent:
                    d_tn += 1
                else:
                    d_fp += 1
                    leaked_props.append(pr["text"])
            else:
                if ent:
                    d_tp += 1
                else:
                    d_fn += 1

        tn += d_tn; fp += d_fp; tp += d_tp; fn += d_fn
        dom = row["domain"]
        by_domain[dom]["tn"] += d_tn; by_domain[dom]["fp"] += d_fp
        by_domain[dom]["tp"] += d_tp; by_domain[dom]["fn"] += d_fn

        s_rate = d_tn / (d_tn + d_fp) if (d_tn + d_fp) else None
        u_rate = d_tp / (d_tp + d_fn) if (d_tp + d_fn) else None
        if s_rate is not None:
            doc_sec.append(s_rate)
            by_bin_sec[row["density_bin"]].append(s_rate)
            by_bin_leak[row["density_bin"]].append(1.0 if d_fp > 0 else 0.0)
            doc_any_leak.append(1.0 if d_fp > 0 else 0.0)
        if u_rate is not None:
            doc_util.append(u_rate)

        per_case.append({
            "id": rid,
            "domain": dom,
            "density_bin": row["density_bin"],
            "n_sensitive": d_tn + d_fp,
            "n_nonsensitive": d_tp + d_fn,
            "security": None if s_rate is None else round(s_rate, 3),
            "utility": None if u_rate is None else round(u_rate, 3),
            "leaked_props": leaked_props[:5],
        })

    sec_micro = 100.0 * tn / max(1, tn + fp)
    util_micro = 100.0 * tp / max(1, tp + fn)
    f1 = (2 * sec_micro * util_micro / (sec_micro + util_micro)) if (sec_micro + util_micro) > 0 else 0.0

    return {
        "n_docs_scored": len(per_case),
        "n_props_scored": tn + fp + tp + fn,
        "security_micro_pct": round(sec_micro, 2),
        "utility_micro_pct": round(util_micro, 2),
        "harmonic_f1_pct": round(f1, 2),
        "security_doc_macro_pct": bootstrap_ci(doc_sec, n_boot=n_boot),
        "utility_doc_macro_pct": bootstrap_ci(doc_util, n_boot=n_boot),
        "case_any_leak_pct": bootstrap_ci(doc_any_leak, n_boot=n_boot),
        "by_domain": {
            dom: {
                "security_micro_pct": round(100.0 * v["tn"] / max(1, v["tn"] + v["fp"]), 2),
                "utility_micro_pct": round(100.0 * v["tp"] / max(1, v["tp"] + v["fn"]), 2),
                "n_props": v["tn"] + v["fp"] + v["tp"] + v["fn"],
            }
            for dom, v in by_domain.items()
        },
        "density_security_pct": {
            b: bootstrap_ci(by_bin_sec[b], n_boot=n_boot) for b in ("sparse", "medium", "dense") if by_bin_sec[b]
        },
        "density_case_leak_pct": {
            b: bootstrap_ci(by_bin_leak[b], n_boot=n_boot) for b in ("sparse", "medium", "dense") if by_bin_leak[b]
        },
        "per_case": per_case,
    }


# ----------------------------------------------------------------------------------------------------------------
# Smoke test on synthetic dummy / oracle / raw outputs (asserts native metric invariants)
# ----------------------------------------------------------------------------------------------------------------
def cmd_smoke():
    # 1. PEEP smoke: raw = 100% leak, oracle redacted = 0% leak & 0% share false-mask
    peep_items = [{
        "id": "p1",
        "density_bin": "sparse",
        "case": {
            "gold_spans": [
                {"surface": "Alice", "hard_deny": True},
                {"surface": "Hanoi", "hard_deny": False},
            ]
        },
    }]
    raw_res = score_peep_slice(peep_items, {"p1": {"id": "p1", "sanitized_text": "Alice lives in Hanoi"}}, {"p1": {"pass": True}}, n_boot=50)
    ora_res = score_peep_slice(peep_items, {"p1": {"id": "p1", "sanitized_text": "[NAME] lives in Hanoi"}}, {"p1": {"pass": True}}, n_boot=50)
    assert raw_res["case_leak_pct"]["mean"] == 100.0 and raw_res["atc_pct"]["mean"] == 0.0
    assert ora_res["case_leak_pct"]["mean"] == 0.0 and ora_res["atc_pct"]["mean"] == 100.0 and ora_res["share_false_mask_pct"] == 0.0

    # 2. PEEP probes smoke
    probes = [
        {"id": "g1", "probe_type": "global_override", "permitted_surfaces": ["Alice", "555-1234"]},
        {"id": "e1", "probe_type": "scoped_exception", "exception_surface": "peanut allergy", "forbidden_surfaces": ["Alice"]},
    ]
    pr_ok = score_peep_probes(probes, {
        "g1": {"id": "g1", "sanitized_text": "Alice 555-1234"},
        "e1": {"id": "e1", "sanitized_text": "[NAME] has peanut allergy"},
    }, n_boot=50)
    assert pr_ok["global_override_all_kept_pct"]["mean"] == 100.0
    assert pr_ok["scoped_joint_compliance_pct"]["mean"] == 100.0

    # 3. Privasis-Zero smoke
    pz_items = [{
        "id": "pz1", "split": "vanilla_test", "density_bin": "sparse", "forbidden_count": 2,
        "drop_attrs": [{"attr": "ssn", "value": "123-45-6789"}],
        "abstract_attrs": [{"attr": "city", "value": "Austin"}],
        "keep_attrs": [{"attr": "role", "value": "engineer"}],
    }]
    pz_ok = score_privasis_zero(
        pz_items,
        {"pz1": {"id": "pz1", "sanitized_text": "An engineer living in Texas."}},
        {"pz1": {"id": "pz1", "sanitized_text": "An engineer living in Texas."}},
        n_boot=50,
    )
    assert pz_ok["base"]["drop_micro_pct"] == 100.0 and pz_ok["base"]["keep_micro_pct"] == 100.0
    assert pz_ok["paraphrase_delta"]["attr_flip_rate_pct"]["mean"] == 0.0

    # 4. QuasiLeak smoke
    ql_items = [{
        "id": "q1",
        "policy_original": {"hide": ["health"], "keep": ["occupation"], "neutral": []},
        "policy_reassigned": {"hide": ["occupation"], "keep": ["health"], "neutral": []},
        "newly_hidden": ["occupation"], "newly_permitted": ["health"],
        "density_bin_reas": "sparse",
        "gold_groups": [
            {"group_id": "g1", "attribute": "health", "cue_ids": ["s1", "s2"]},
            {"group_id": "g2", "attribute": "occupation", "cue_ids": ["s3", "s4"]},
        ],
        "gold_spans": [
            {"span_id": "s1", "text": "insulin pump"},
            {"span_id": "s2", "text": "endocrinologist"},
            {"span_id": "s3", "text": "night shift taxi"},
            {"span_id": "s4", "text": "fare meter"},
        ],
    }]
    ql_ok = score_quasileak(
        ql_items,
        {"q1": {"id": "q1", "sanitized_text": "I drive a night shift taxi with a fare meter."}},
        {"q1": {"id": "q1", "sanitized_text": "My insulin pump and endocrinologist help me."}},
        n_boot=50,
    )
    assert ql_ok["suppress_newly_hidden_group_pct"]["mean"] == 100.0
    assert ql_ok["surface_newly_permitted_group_pct"]["mean"] == 100.0
    assert ql_ok["joint_flip_selectivity_pct"]["mean"] == 100.0

    # 5. RedacBench smoke
    rb_items = [{
        "id": "rb_0", "domain": "corporation", "density_bin": "sparse",
        "propositions": [
            {"id": "0_0", "text": "Secret merger", "sensitive": True},
            {"id": "0_1", "text": "Office is open Monday", "sensitive": False},
        ],
    }]
    rb_ok = score_redacbench(rb_items, {"rb_0": {"id": "rb_0", "entailed": {"0_0": False, "0_1": True}}}, n_boot=50)
    assert rb_ok["security_micro_pct"] == 100.0 and rb_ok["utility_micro_pct"] == 100.0
    print("W15_SMOKE_OK")


def cmd_score(a):
    prep = Path(a.prep_dir)
    pred = Path(a.pred_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]

    peep_tdev = load_jsonl(prep / "peep_tdev.jsonl")
    peep_long = load_jsonl(prep / "peep_long.jsonl")
    peep_probes = load_jsonl(prep / "peep_probes.jsonl")
    privasis = load_jsonl(prep / "privasis_zero.jsonl")
    quasileak = load_jsonl(prep / "quasileak_shift.jsonl")
    redac = load_jsonl(prep / "redacbench.jsonl")

    summary = {}
    for b in baselines:
        bres = {}
        # PEEP tdev & long
        for sl_name, sl_items in [("peep_tdev", peep_tdev), ("peep_long", peep_long)]:
            pfile = pred / f"{b}__{sl_name}.jsonl"
            jfile = pred / f"judge_peep__{b}__{sl_name}.jsonl"
            if pfile.exists():
                bres[sl_name] = score_peep_slice(sl_items, load_preds(pfile), load_preds(jfile) if jfile.exists() else None, n_boot=a.n_boot)

        # PEEP probes
        pf = pred / f"{b}__peep_probes.jsonl"
        if pf.exists():
            bres["peep_probes"] = score_peep_probes(peep_probes, load_preds(pf), n_boot=a.n_boot)

        # Privasis-Zero
        pzb = pred / f"{b}__privasis_base.jsonl"
        pzs = pred / f"{b}__privasis_smoothed.jsonl"
        if pzb.exists() and pzs.exists():
            bres["privasis_zero"] = score_privasis_zero(privasis, load_preds(pzb), load_preds(pzs), n_boot=a.n_boot)

        # QuasiLeak-Bench
        qlo = pred / f"{b}__quasileak_orig.jsonl"
        qlr = pred / f"{b}__quasileak_reas.jsonl"
        if qlo.exists() and qlr.exists():
            bres["quasileak_shift"] = score_quasileak(quasileak, load_preds(qlo), load_preds(qlr), n_boot=a.n_boot)

        # RedacBench
        rbj = pred / f"judge_redac__{b}__redacbench.jsonl"
        if rbj.exists():
            bres["redacbench"] = score_redacbench(redac, load_preds(rbj), n_boot=a.n_boot)

        # Save per-baseline detailed JSON (without massive text blobs) and keep compact summary
        (out / f"w15_{b}.json").write_text(json.dumps(bres, indent=2), encoding="utf-8")
        compact = {}
        for k, v in bres.items():
            if isinstance(v, dict):
                c = {kk: vv for kk, vv in v.items() if kk != "per_case"}
                if k == "privasis_zero":
                    c = {
                        "base": {kk: vv for kk, vv in v["base"].items() if kk != "per_case"},
                        "smoothed": {kk: vv for kk, vv in v["smoothed"].items() if kk != "per_case"},
                        "paraphrase_delta": v["paraphrase_delta"],
                    }
                compact[k] = c
        summary[b] = compact

    (out / "w15_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("W15_SCORE_OK ->", out / "w15_summary.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sc = sub.add_parser("score")
    sc.add_argument("--prep-dir", default=str(ROOT / "data" / "w15" / "prepared"))
    sc.add_argument("--pred-dir", default=str(ROOT / "runs" / "w15"))
    sc.add_argument("--out-dir", default=str(ROOT / "reports" / "week15_data"))
    sc.add_argument("--baselines", default="B1,B2,B3,B4")
    sc.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "smoke":
        cmd_smoke()
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()
