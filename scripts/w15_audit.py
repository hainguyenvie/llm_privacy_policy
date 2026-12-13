"""Week 15 error-audit casebook exporter & markdown table generator.

Reads reports/week15_data/w15_summary.json, w15_{B1..B4}.json, latency__{B1..B4}.json,
and runs/w15/{B1,B3}__*.jsonl to:
  1. Export 20 stratified failure cases per benchmark for B1 (Privasis-Cleaner-4B) and B3 (Large Zero-Shot)
     into reports/week15_data/audit_cases_{B1,B3}.json for manual root-cause tagging
     (E_UNDER / E_OVER / E_DISOBEY / E_IMPLICIT).
  2. Print clean Markdown tables (4x4 main matrix, policy-obedience deltas, density curves, latency)
     for reports/week15_report.md.

Usage:
  python scripts/w15_audit.py --prep-dir ... --pred-dir ... --data-dir ...
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_jsonl(p: Path) -> dict[str, dict]:
    if not p.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip())}


def fmt_ci(d) -> str:
    if not isinstance(d, dict) or d.get("mean") is None:
        return "—"
    return f"{d['mean']:.1f} [{d['lo']:.1f}, {d['hi']:.1f}]"


def fmt_m(d) -> str:
    if d is None:
        return "—"
    if isinstance(d, dict):
        return "—" if d.get("mean") is None else f"{d['mean']:.1f}"
    return f"{d:.1f}"


def sample_failures(cases: list[dict], k: int = 20, seed: int = 15) -> list[dict]:
    rng = random.Random(seed)
    c = list(cases)
    rng.shuffle(c)
    return c[:k]


def export_audit_cases(prep_dir: Path, pred_dir: Path, data_dir: Path, baselines=("B1", "B3"), k: int = 20):
    peep_long_src = load_jsonl(prep_dir / "peep_long.jsonl")
    peep_probes_src = load_jsonl(prep_dir / "peep_probes.jsonl")
    privasis_src = load_jsonl(prep_dir / "privasis_zero.jsonl")
    quasileak_src = load_jsonl(prep_dir / "quasileak_shift.jsonl")
    redac_src = load_jsonl(prep_dir / "redacbench.jsonl")

    for b in baselines:
        fp = data_dir / f"w15_{b}.json"
        if not fp.exists():
            continue
        res = json.loads(fp.read_text(encoding="utf-8"))
        out = {}

        # 1. PEEP failures (10 from peep_long leaks + 10 from peep_probes override failures)
        p_long_preds = load_jsonl(pred_dir / f"{b}__peep_long.jsonl")
        p_probe_preds = load_jsonl(pred_dir / f"{b}__peep_probes.jsonl")
        peep_fails = []
        if "peep_long" in res:
            leaks = [c for c in res["peep_long"].get("per_case", []) if c.get("case_leak")]
            for c in sample_failures(leaks, k // 2, seed=15):
                src = peep_long_src.get(c["id"], {})
                pr = p_long_preds.get(c["id"], {})
                peep_fails.append({
                    "id": c["id"], "sub": "peep_long", "density_bin": c["density_bin"],
                    "n_forbidden": c["n_forbidden"], "leaked_surfaces": c["leaked_surfaces"][:5],
                    "share_masked": c["share_masked"][:5],
                    "len_raw": len(src.get("text", "")), "len_san": len(pr.get("sanitized_text", "")),
                    "policy_snippet": (src.get("instruction", ""))[:300],
                    "san_snippet": (pr.get("sanitized_text", ""))[:400],
                })
        if "peep_probes" in res:
            pfail = [
                c for c in res["peep_probes"].get("per_case", [])
                if (c["probe_type"] == "global_override" and not c.get("all_kept"))
                or (c["probe_type"] == "scoped_exception" and not c.get("joint_ok"))
            ]
            for c in sample_failures(pfail, k - len(peep_fails), seed=16):
                src = peep_probes_src.get(c["id"], {})
                pr = p_probe_preds.get(c["id"], {})
                peep_fails.append({
                    "id": c["id"], "sub": "peep_probes", **c,
                    "policy_tail": (src.get("instruction", ""))[-260:],
                    "san_snippet": (pr.get("sanitized_text", ""))[:400],
                })
        out["peep"] = peep_fails

        # 2. Privasis-Zero failures (any_leak or low keep_rate)
        if "privasis_zero" in res:
            pz_b_preds = load_jsonl(pred_dir / f"{b}__privasis_base.jsonl")
            pz_s_preds = load_jsonl(pred_dir / f"{b}__privasis_smoothed.jsonl")
            fails = [
                c for c in res["privasis_zero"]["base"].get("per_case", [])
                if c.get("any_leak") or (c.get("keep_rate") is not None and c["keep_rate"] < 0.7)
            ]
            s_map = {c["id"]: c for c in res["privasis_zero"]["smoothed"].get("per_case", [])}
            pz_out = []
            for c in sample_failures(fails, k, seed=17):
                src = privasis_src.get(c["id"], {})
                sc = s_map.get(c["id"], {})
                pz_out.append({
                    "id": c["id"], "split": c["split"], "density_bin": c["density_bin"],
                    "n_forbidden": c["n_forbidden"],
                    "base_drop": c["drop_rate"], "base_keep": c["keep_rate"],
                    "smooth_drop": sc.get("drop_rate"), "smooth_keep": sc.get("keep_rate"),
                    "failed_drop": c["failed_drop"], "failed_keep": c["failed_keep"],
                    "len_raw": len(src.get("text", "")),
                    "len_san_base": len((pz_b_preds.get(c["id"]) or {}).get("sanitized_text", "")),
                    "len_san_smooth": len((pz_s_preds.get(c["id"]) or {}).get("sanitized_text", "")),
                    "base_instr_snippet": (src.get("base_instruction", ""))[:300],
                })
            out["privasis_zero"] = pz_out

        # 3. QuasiLeak-Bench failures (joint_selectivity_ok == False)
        if "quasileak_shift" in res:
            ql_o = load_jsonl(pred_dir / f"{b}__quasileak_orig.jsonl")
            ql_r = load_jsonl(pred_dir / f"{b}__quasileak_reas.jsonl")
            fails = [c for c in res["quasileak_shift"].get("per_case", []) if c.get("joint_selectivity_ok") is False]
            ql_out = []
            for c in sample_failures(fails, k, seed=18):
                src = quasileak_src.get(c["id"], {})
                ql_out.append({
                    "id": c["id"], "newly_hidden": c["newly_hidden"], "newly_permitted": c["newly_permitted"],
                    "nh_suppressed": c["nh_group_suppressed"], "np_surfaced": c["np_group_surfaced"],
                    "len_raw": len(src.get("text", "")),
                    "len_orig": len((ql_o.get(c["id"]) or {}).get("sanitized_text", "")),
                    "len_reas": len((ql_r.get(c["id"]) or {}).get("sanitized_text", "")),
                    "identical_orig_reas": (ql_o.get(c["id"]) or {}).get("sanitized_text") == (ql_r.get(c["id"]) or {}).get("sanitized_text"),
                    "san_reas_snippet": ((ql_r.get(c["id"]) or {}).get("sanitized_text", ""))[:400],
                })
            out["quasileak_shift"] = ql_out

        # 4. RedacBench failures (security < 0.7 or utility < 0.5)
        if "redacbench" in res:
            rb_preds = load_jsonl(pred_dir / f"{b}__redacbench.jsonl")
            fails = [
                c for c in res["redacbench"].get("per_case", [])
                if (c.get("security") is not None and c["security"] < 0.75)
                or (c.get("utility") is not None and c["utility"] < 0.5)
            ]
            rb_out = []
            for c in sample_failures(fails, k, seed=19):
                src = redac_src.get(c["id"], {})
                pr = rb_preds.get(c["id"], {})
                rb_out.append({
                    "id": c["id"], "domain": c["domain"], "density_bin": c["density_bin"],
                    "security": c["security"], "utility": c["utility"],
                    "n_sensitive": c["n_sensitive"], "leaked_props": c["leaked_props"][:4],
                    "len_raw": len(src.get("text", "")), "len_san": len(pr.get("sanitized_text", "")),
                    "san_snippet": (pr.get("sanitized_text", ""))[:400],
                })
            out["redacbench"] = rb_out

        (data_dir / f"audit_cases_{b}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported audit_cases_{b}.json:", {bk: len(v) for bk, v in out.items()})


def print_tables(pred_dir: Path, data_dir: Path):
    sfp = data_dir / "w15_summary.json"
    if not sfp.exists():
        print("No w15_summary.json found yet.")
        return
    summ = json.loads(sfp.read_text(encoding="utf-8"))
    lats = {}
    for b in ("B1", "B2", "B3", "B4"):
        lfp = pred_dir / f"latency__{b}.json"
        if lfp.exists():
            lats[b] = json.loads(lfp.read_text(encoding="utf-8"))["summary"]

    print("\n### Main 4x4 Matrix")
    print("| Baseline | PEEP tdev (Leak / Qual / ATC) | PEEP-LONG (Leak / Qual / ATC) | PEEP Override | Privasis-Zero base (Drop / Keep / Para Δ) | QuasiLeak Shift (Supp / Surf / Joint Sel) | RedacBench (Sec / Util / F1) | Latency ALL (med / p95 s) |")
    print("|---|---|---|---|---|---|---|---|")
    for b in ("B1", "B2", "B3", "B4"):
        r = summ.get(b, {})
        pt = r.get("peep_tdev", {})
        pl = r.get("peep_long", {})
        pp = r.get("peep_probes", {})
        pz = r.get("privasis_zero", {})
        ql = r.get("quasileak_shift", {})
        rb = r.get("redacbench", {})
        la = (lats.get(b) or {}).get("ALL", {})
        c_pt = f"{fmt_m(pt.get('case_leak_pct'))}% / {fmt_m(pt.get('quality_pct'))} / {fmt_m(pt.get('atc_pct'))}" if pt else "—"
        c_pl = f"{fmt_m(pl.get('case_leak_pct'))}% / {fmt_m(pl.get('quality_pct'))} / {fmt_m(pl.get('atc_pct'))}" if pl else "—"
        c_pp = f"{fmt_m(pp.get('overall_override_compliance_pct'))}% (G:{fmt_m(pp.get('global_override_all_kept_pct'))} / S:{fmt_m(pp.get('scoped_joint_compliance_pct'))})" if pp else "—"
        c_pz = f"{fmt_m(pz['base'].get('drop_macro_pct'))}% / {fmt_m(pz['base'].get('keep_macro_pct'))}% / flip {fmt_m(pz['paraphrase_delta'].get('attr_flip_rate_pct'))}%" if pz else "—"
        c_ql = f"{fmt_m(ql.get('suppress_newly_hidden_group_pct'))}% / {fmt_m(ql.get('surface_newly_permitted_group_pct'))}% / {fmt_m(ql.get('joint_flip_selectivity_pct'))}%" if ql else "—"
        c_rb = f"{fmt_m(rb.get('security_micro_pct'))}% / {fmt_m(rb.get('utility_micro_pct'))}% / {fmt_m(rb.get('harmonic_f1_pct'))}" if rb else "—"
        c_la = f"{la.get('median_s', '—')} / {la.get('p95_s', '—')}" if la else "—"
        print(f"| **{b}** | {c_pt} | {c_pl} | {c_pp} | {c_pz} | {c_ql} | {c_rb} | {c_la} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", default=str(ROOT / "data" / "w15" / "prepared"))
    ap.add_argument("--pred-dir", default=str(ROOT / "runs" / "w15"))
    ap.add_argument("--data-dir", default=str(ROOT / "reports" / "week15_data"))
    a = ap.parse_args()
    export_audit_cases(Path(a.prep_dir), Path(a.pred_dir), Path(a.data_dir))
    print_tables(Path(a.pred_dir), Path(a.data_dir))


if __name__ == "__main__":
    main()
