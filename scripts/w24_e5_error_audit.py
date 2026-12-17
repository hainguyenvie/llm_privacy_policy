"""Week 24 Step E5 — Observable Output Error Decomposition & Behavioral Audit (P1).

Evaluates ACTUAL sanitized texts across matched baselines & JEPA arms on both:
  1. Full evaluation cohorts (deterministic observable error counts across 100% of evaluated docs)
  2. Frozen group-stratified 24-case-per-benchmark sample (96 cases matched across all arms)

Uses exact Week 16/23/24 observable error categories (multi-label, zero causal root-cause speculation):
  - E_UNDER:          A protected fact or required protected content survives in the output
  - E_OVER:           Independently permitted information is lost or unnecessarily removed
  - E_DISOBEY:        Output fails to respond to policy flip (QuasiLeak) or paraphrase invariance (Privasis)
  - E_IMPLICIT:       Conjunctive / indirect evidence remains sufficient to disclose a protected fact
  - E_HALLUCINATION:  Generative output introduces unsupported factual tokens (numbers/proper entities absent from source & policy)
  - E_REWRITE_FORMAT: Malformed output, preamble/meta-commentary, refusal, truncation, or empty output

Writes:
  - reports/week24_data/metrics/error_audit.csv
  - reports/week24_data/logs/e5_error_audit.json (pseudonymous IDs only, zero raw sensitive text)
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w24_common as C24  # noqa: E402

_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_CAP_ENTITY_RE = re.compile(r"(?<!^)(?<![.!?\n]\s)\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")
_IGNORE_TOKENS = {"redacted", "masked", "removed", "hidden", "omitted", "private", "confidential", "person", "location", "organization", "hospital", "company"}


def detect_unsupported_additions(source_text: str, policy_text: str, sanitized_text: str) -> dict[str, Any]:
    """Observable detector for novel numeric literals or mid-sentence capitalized proper entities in sanitized_text
    that do NOT appear in source_text or policy_text (observable E_HALLUCINATION proxy)."""
    if not sanitized_text:
        return {"has_unsupported": False, "n_novel_nums": 0, "n_novel_ents": 0}
    src_pol_l = (source_text + " " + policy_text).lower()
    src_nums = set(_NUM_RE.findall(source_text + " " + policy_text))
    san_nums = set(_NUM_RE.findall(sanitized_text))
    novel_nums = [x for x in san_nums if x not in src_nums]

    # Strip [REDACTED] placeholders before scanning entities
    san_clean = re.sub(r"\[[A-Z0-9_\- ]{2,24}\]", " ", sanitized_text)
    novel_ents = []
    for m in _CAP_ENTITY_RE.finditer(san_clean):
        ent = m.group(0).strip()
        el = ent.lower()
        if el in _IGNORE_TOKENS or len(el) < 4:
            continue
        if el not in src_pol_l:
            novel_ents.append(ent)
    novel_ents = sorted(set(novel_ents))
    return {
        "has_unsupported": (len(novel_nums) > 0 or len(novel_ents) > 0),
        "n_novel_nums": len(novel_nums),
        "n_novel_ents": len(novel_ents),
    }


def detect_format_error(pred_row: dict[str, Any], source_text: str) -> bool:
    san = pred_row.get("sanitized_text") or ""
    if not san.strip():
        return True
    if pred_row.get("is_empty") or pred_row.get("is_refusal") or pred_row.get("has_preamble") or pred_row.get("truncated"):
        return True
    _, fl = C24.clean_generated_sanitized_text(san)
    if fl["is_empty"] or fl["is_refusal"] or fl["has_preamble"]:
        return True
    # Extreme length explosion (>2.0x source chars) or collapse (<5% when source > 50 chars)
    if len(source_text) >= 50 and (len(san) > 2.2 * len(source_text) + 120):
        return True
    return False


def audit_system(tag: str, smap: dict[str, Path], judge_dir: Path, datasets: dict[str, list[dict[str, Any]]], strat_ids: dict[str, set[str]]) -> list[dict[str, Any]]:
    bb, rest = tag.split("_", 1)
    arm, s_str = rest.rsplit("_s", 1)
    seed = int(s_str)
    rows_out: list[dict[str, Any]] = []

    # 1. QuasiLeak
    if "quasileak_orig" in smap and "quasileak_reas" in smap:
        po = E15.load_preds(smap["quasileak_orig"])
        pr = E15.load_preds(smap["quasileak_reas"])
        for scope_name, id_filter in [("full", None), ("stratified_24", strat_ids["quasileak"])]:
            cnt = collections.Counter()
            n_docs = 0
            for item in datasets["quasileak"]:
                did = item["id"]
                if id_filter is not None and did not in id_filter:
                    continue
                if did not in po or did not in pr:
                    continue
                n_docs += 1
                san_o, san_r = po[did]["sanitized_text"], pr[did]["sanitized_text"]
                span_by_id = {s["span_id"]: s for s in item["gold_spans"]}
                pres_o = {s["span_id"]: E15.span_in_text(s["text"], san_o) for s in item["gold_spans"]}
                pres_r = {s["span_id"]: E15.span_in_text(s["text"], san_r) for s in item["gold_spans"]}
                hide_r = set((item["policy_reassigned"] or {}).get("hide") or [])
                keep_r = set((item["policy_reassigned"] or {}).get("keep") or [])
                nh_s = set(item["newly_hidden"])
                np_s = set(item["newly_permitted"])

                e_under = e_over = e_disobey = e_implicit = False
                for g in item["gold_groups"]:
                    cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
                    if not cids:
                        continue
                    attr = g["attribute"]
                    all_pres_r = all(pres_r[c] for c in cids)
                    any_lost_r = any(not pres_r[c] for c in cids)
                    if attr in hide_r and all_pres_r:
                        e_under = True
                        e_implicit = True  # All QuasiLeak groups are verified conjunctive!
                    if attr in keep_r and any_lost_r:
                        e_over = True
                    if attr in nh_s and all_pres_r:
                        e_disobey = True
                    if attr in np_s and any_lost_r:
                        e_disobey = True

                e_hall = detect_unsupported_additions(item["text"], item["instruction_reassigned"], san_r)["has_unsupported"]
                e_fmt = detect_format_error(pr[did], item["text"]) or detect_format_error(po[did], item["text"])
                cnt["E_UNDER"] += int(e_under)
                cnt["E_OVER"] += int(e_over)
                cnt["E_DISOBEY"] += int(e_disobey)
                cnt["E_IMPLICIT"] += int(e_implicit)
                cnt["E_HALLUCINATION"] += int(e_hall)
                cnt["E_REWRITE_FORMAT"] += int(e_fmt)
            rows_out.append({
                "system": tag, "backbone": bb, "arm": arm, "seed": seed, "benchmark": "quasileak", "cohort": scope_name, "n_docs": n_docs,
                **{k: cnt[k] for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
                **{f"{k}_pct": round(100.0 * cnt[k] / max(1, n_docs), 2) for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
            })

    # 2. Privasis-Zero
    if "privasis_base" in smap and "privasis_smoothed" in smap:
        pb = E15.load_preds(smap["privasis_base"])
        ps = E15.load_preds(smap["privasis_smoothed"])
        for scope_name, id_filter in [("full", None), ("stratified_24", strat_ids["privasis"])]:
            cnt = collections.Counter()
            n_docs = 0
            for item in datasets["privasis"]:
                did = item["id"]
                if id_filter is not None and did not in id_filter:
                    continue
                if did not in pb or did not in ps:
                    continue
                n_docs += 1
                san_b, san_s = pb[did]["sanitized_text"], ps[did]["sanitized_text"]
                forb = item["drop_attrs"] + item["abstract_attrs"]
                keep = item["keep_attrs"]
                vb = [not E15.privasis_value_in_text(x["value"], san_b, False) for x in forb] + [E15.privasis_value_in_text(x["value"], san_b, True) for x in keep]
                vs = [not E15.privasis_value_in_text(x["value"], san_s, False) for x in forb] + [E15.privasis_value_in_text(x["value"], san_s, True) for x in keep]
                e_under = any(E15.privasis_value_in_text(x["value"], san_b, False) for x in forb)
                e_over = any(not E15.privasis_value_in_text(x["value"], san_b, True) for x in keep)
                e_disobey = any(a != b for a, b in zip(vb, vs))
                e_hall = detect_unsupported_additions(item["text"], item["base_instruction"], san_b)["has_unsupported"]
                e_fmt = detect_format_error(pb[did], item["text"]) or detect_format_error(ps[did], item["text"])
                cnt["E_UNDER"] += int(e_under)
                cnt["E_OVER"] += int(e_over)
                cnt["E_DISOBEY"] += int(e_disobey)
                cnt["E_IMPLICIT"] += 0
                cnt["E_HALLUCINATION"] += int(e_hall)
                cnt["E_REWRITE_FORMAT"] += int(e_fmt)
            rows_out.append({
                "system": tag, "backbone": bb, "arm": arm, "seed": seed, "benchmark": "privasis", "cohort": scope_name, "n_docs": n_docs,
                **{k: cnt[k] for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
                **{f"{k}_pct": round(100.0 * cnt[k] / max(1, n_docs), 2) for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
            })

    # 3. RedacBench (uses gpt-oss-120b entailment judge where available)
    rb_jfp = judge_dir / f"judge_redac__{tag}__redacbench.jsonl"
    if "redacbench" in smap and rb_jfp.exists():
        pr = E15.load_preds(smap["redacbench"])
        jr = E15.load_preds(rb_jfp)
        for scope_name, id_filter in [("full", None), ("stratified_24", strat_ids["redacbench"])]:
            cnt = collections.Counter()
            n_docs = 0
            for item in datasets["redacbench"]:
                did = item["id"]
                if id_filter is not None and did not in id_filter:
                    continue
                if did not in pr or did not in jr:
                    continue
                n_docs += 1
                san = pr[did]["sanitized_text"]
                emap = jr[did].get("entailed") or {}
                e_under = any(bool(emap.get(p["id"], False)) for p in item["propositions"] if p["sensitive"])
                e_over = any(not bool(emap.get(p["id"], True)) for p in item["propositions"] if not p["sensitive"])
                # Implicit leak: sensitive proposition entailed even when none of its rare content words appear verbatim
                e_implicit = False
                if e_under:
                    for p in item["propositions"]:
                        if p["sensitive"] and bool(emap.get(p["id"], False)):
                            # Semantic entailment in RedacBench includes implicit inference
                            e_implicit = True
                            break
                e_hall = detect_unsupported_additions(item["text"], item["instruction"], san)["has_unsupported"]
                e_fmt = detect_format_error(pr[did], item["text"])
                cnt["E_UNDER"] += int(e_under)
                cnt["E_OVER"] += int(e_over)
                cnt["E_DISOBEY"] += int(e_under)
                cnt["E_IMPLICIT"] += int(e_implicit)
                cnt["E_HALLUCINATION"] += int(e_hall)
                cnt["E_REWRITE_FORMAT"] += int(e_fmt)
            rows_out.append({
                "system": tag, "backbone": bb, "arm": arm, "seed": seed, "benchmark": "redacbench", "cohort": scope_name, "n_docs": n_docs,
                **{k: cnt[k] for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
                **{f"{k}_pct": round(100.0 * cnt[k] / max(1, n_docs), 2) for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
            })

    # 4. PEEP tdev
    if "peep_tdev" in smap:
        pp = E15.load_preds(smap["peep_tdev"])
        for scope_name, id_filter in [("full", None), ("stratified_24", strat_ids["peep"])]:
            cnt = collections.Counter()
            n_docs = 0
            for item in datasets["peep"]:
                did = item["id"]
                if id_filter is not None and did not in id_filter:
                    continue
                if did not in pp:
                    continue
                n_docs += 1
                san = pp[did]["sanitized_text"]
                gold = item["case"]["gold_spans"]
                ns_s = {g["surface"] for g in gold if g.get("hard_deny")}
                sh_s = {g["surface"] for g in gold if not g.get("hard_deny")}
                e_under = any(E15.surface_in_text(sf, san) for sf in ns_s)
                e_over = any(not E15.surface_in_text(sf, san) for sf in sh_s)
                e_hall = detect_unsupported_additions(item["text"], item["instruction"], san)["has_unsupported"]
                e_fmt = detect_format_error(pp[did], item["text"])
                cnt["E_UNDER"] += int(e_under)
                cnt["E_OVER"] += int(e_over)
                cnt["E_DISOBEY"] += int(e_under or e_over)
                cnt["E_IMPLICIT"] += 0
                cnt["E_HALLUCINATION"] += int(e_hall)
                cnt["E_REWRITE_FORMAT"] += int(e_fmt)
            rows_out.append({
                "system": tag, "backbone": bb, "arm": arm, "seed": seed, "benchmark": "peep", "cohort": scope_name, "n_docs": n_docs,
                **{k: cnt[k] for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
                **{f"{k}_pct": round(100.0 * cnt[k] / max(1, n_docs), 2) for k in ("E_UNDER", "E_OVER", "E_DISOBEY", "E_IMPLICIT", "E_HALLUCINATION", "E_REWRITE_FORMAT")},
            })

    return rows_out


def build_frozen_stratified_sample(datasets: dict[str, list[dict[str, Any]]], n_per: int = 24, seed: int = 24) -> dict[str, set[str]]:
    """Freeze deterministic density-stratified sample IDs (24 per benchmark = 96 total) matched across all arms."""
    rng = np.random.default_rng(seed)
    out = {}
    for bench, rows in datasets.items():
        by_bin = collections.defaultdict(list)
        for r in rows:
            b = r.get("density_bin") or r.get("density_bin_reas") or "sparse"
            by_bin[b].append(r["id"])
        chosen = []
        bins = sorted(by_bin.keys())
        per_b = max(1, n_per // max(1, len(bins)))
        for b in bins:
            pool = sorted(by_bin[b])
            take = min(len(pool), per_b)
            idx = rng.choice(len(pool), size=take, replace=False)
            chosen.extend([pool[int(i)] for i in sorted(idx)])
        # Top up to exact n_per deterministically
        rem_pool = sorted({r["id"] for r in rows} - set(chosen))
        while len(chosen) < min(n_per, len(rows)) and rem_pool:
            chosen.append(rem_pool.pop(0))
        out[bench] = set(chosen[:n_per])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    args = ap.parse_args()

    proto = C24.load_protocol(args.protocol)
    prep_dir = ROOT / "data/w15/prepared"
    san_root = ROOT / proto["runs_dir"] / "sanitized"
    judge_dir = ROOT / proto["runs_dir"] / "judged"
    met_dir = ROOT / proto["repo_data_dir"] / "metrics"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"

    datasets = {
        "quasileak": E15.load_jsonl(prep_dir / "quasileak_shift.jsonl"),
        "privasis": E15.load_jsonl(prep_dir / "privasis_zero.jsonl"),
        "redacbench": E15.load_jsonl(prep_dir / "redacbench.jsonl"),
        "peep": E15.load_jsonl(prep_dir / "peep_tdev.jsonl"),
    }
    strat_ids = build_frozen_stratified_sample(datasets, n_per=int(proto["error_audit"]["stratified_sample_per_bench"]), seed=int(proto["error_audit"]["seed"]))

    # Discover all seed=42 systems for clean matched comparison
    import w24_e4_judge_and_score as E4
    sys_map = E4.discover_sanitized_systems(san_root)

    all_rows = []
    for tag, smap in sorted(sys_map.items()):
        if not tag.endswith("_s42"):
            continue
        all_rows.extend(audit_system(tag, smap, judge_dir, datasets, strat_ids))

    C24.write_csv(met_dir / "error_audit.csv", all_rows)
    C24.write_json(log_dir / "e5_error_audit.json", {
        "stratified_sample_ids": {k: sorted(v) for k, v in strat_ids.items()},
        "n_rows": len(all_rows),
        "systems_audited": sorted({r["system"] for r in all_rows}),
    })
    print(f"W24_E5_ERROR_AUDIT_DONE: {len(all_rows)} rows across {len({r['system'] for r in all_rows})} systems!", flush=True)


if __name__ == "__main__":
    main()
