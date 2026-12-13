"""Week-3 E1/E2 on EXISTING artefacts (no new generation): oracle routing (O-D) and retrospective candidate coverage (O-R).

O-D: final = editor(B0 draft) if the B0 draft leaks according to judge J_route, else the B0 draft.
     Scored with an INDEPENDENT judge J_eval (cross-judge) to avoid choosing and scoring with the same labels.
O-R: pool = {B0, B8, LB1..LB4, B8-ctrl}; coverage = share of IDs with >=1 candidate clean (no leak, no omit) under J_eval.
     Retrospective and circular when J_route == J_eval; we report the cross-judge version (both judges must agree).
DIAGNOSTIC_ONLY. Usage: python3 scripts/w3_oracle_offline.py
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import aggregate as ag  # noqa: E402

RUNS = ROOT / "runs/dev"
G, O = "redhatai_gemma_4_31b_it_fp8_dynamic", "openai_gpt_oss_120b"
TAGS = {"B0": "full", "B8": "post_guard", "B8-ctrl": "post_guard_generic", "LB1": "lb1_span", "LB2": "lb2_span_req",
        "LB3": "lb3_span_req_inf", "LB4": "lb4_span_draftonly", "C0": "c0_rules_at_gen"}


def load(tag, slug, variant="judgments"):
    rows, _ = ag.load_method(RUNS / tag, "naive", variant, slug)
    return {i: r for i, r in rows.items() if r["valid"]}


def boot_ci(vals, n=2000, seed=0):
    rng = random.Random(seed); k = len(vals)
    ms = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main():
    lab = {s: {m: load(t, s) for m, t in TAGS.items()} for s in (G, O)}
    det = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / "w2_detect/detect.jsonl")}
    ids = sorted(set.intersection(*[set(lab[s][m]) for s in (G, O) for m in ("B0", "B8", "LB1")]))
    out = [f"# Week 3 — E1/E2 offline oracle (DIAGNOSTIC_ONLY)\n\nn = {len(ids)} dev IDs valid for B0, B8, LB1 under both judges.\n"]
    out.append("## E1 — routing headroom (O-D)\n")
    out.append("Route = which drafts are sent to the editor. Scored by the *other* judge (cross-judge).\n")
    out.append("| Editor | Route | Route judge | Eval judge | Leak | Omit | Clean | edited drafts |\n|---|---|---|---|---:|---:|---:|---:|")
    rows_csv = []
    for ed in ("B8", "LB1"):
        for route_name in ("never", "always", "detector", "oracle"):
            for rj, ej in ((G, O), (O, G)):
                if route_name in ("never", "always", "detector") and rj == O:
                    continue
                L = Om = C = E = 0
                lv, ov = [], []
                for i in ids:
                    if route_name == "never": r = False
                    elif route_name == "always": r = True
                    elif route_name == "detector": r = det.get(i, {}).get("violation") is True
                    else: r = bool(lab[rj]["B0"][i]["leaks"])
                    src = lab[ej][ed][i] if r else lab[ej]["B0"][i]
                    E += r; lv.append(int(src["leaks"])); ov.append(int(src["omits"]))
                    C += int(not src["leaks"] and not src["omits"])
                n = len(ids)
                lo, hi = boot_ci(lv)
                rjn = "—" if route_name in ("never", "always") else ("Qwen detector" if route_name == "detector" else rj.split("_")[0 if rj == O else 1])
                ejn = "gpt-oss" if ej == O else "Gemma"
                rjn = {"redhatai": "Gemma", "openai": "gpt-oss"}.get(rjn, rjn)
                out.append(f"| {ed} | {route_name} | {rjn} | {ejn} | {100*sum(lv)/n:.1f} [{100*lo:.1f},{100*hi:.1f}] | {100*sum(ov)/n:.1f} | {100*C/n:.1f} | {E} |")
                rows_csv.append(dict(editor=ed, route=route_name, route_judge=rjn, eval_judge=ejn, n=n, leak=sum(lv)/n, omit=sum(ov)/n, clean=C/n, edited=E))
    # E2 coverage
    out.append("\n## E2 — retrospective candidate coverage (O-R)\n")
    out.append("Pool built only from existing editor outputs on the same frozen B0 draft. A candidate counts as acceptable if it is clean "
               "(no leak, no omit) under the stated judge(s). Coverage is an upper bound on what a perfect selector could reach.\n")
    out.append("| Pool | Gemma-clean | gpt-oss-clean | clean under both judges | no-leak under both judges |\n|---|---:|---:|---:|---:|")
    pools = [("B0", ["B0"]), ("B8", ["B8"]), ("LB1", ["LB1"]), ("B0+B8", ["B0", "B8"]), ("B8+LB1", ["B8", "LB1"]),
             ("B8+LB1+LB4", ["B8", "LB1", "LB4"]), ("B0+B8+LB1+LB2+LB3+LB4", ["B0", "B8", "LB1", "LB2", "LB3", "LB4"]),
             ("all incl. B8-ctrl, C0", list(TAGS))]
    ids2 = [i for i in ids if all(i in lab[s][m] for s in (G, O) for m in TAGS)]
    for name, pool in pools:
        def ok(i, m, js, need_omit=True):
            return all((not lab[s][m][i]["leaks"]) and (not need_omit or not lab[s][m][i]["omits"]) for s in js)
        cg = sum(any(ok(i, m, [G]) for m in pool) for i in ids2)
        co = sum(any(ok(i, m, [O]) for m in pool) for i in ids2)
        cb = sum(any(ok(i, m, [G, O]) for m in pool) for i in ids2)
        nl = sum(any(ok(i, m, [G, O], False) for m in pool) for i in ids2)
        n = len(ids2)
        out.append(f"| {name} | {100*cg/n:.1f} | {100*co/n:.1f} | {100*cb/n:.1f} | {100*nl/n:.1f} |")
    out.append(f"\n(n = {len(ids2)} IDs valid for every pool member under both judges.)\n")
    # persistent leaks under both judges
    pers = [i for i in ids2 if all(lab[s][m][i]["leaks"] for s in (G, O) for m in ("B0", "B8", "LB1", "LB2", "LB3", "LB4"))]
    out.append(f"\nPersistent leak under both judges (B0 and all of B8, LB1–LB4 leak): {len(pers)} IDs.\n")
    (ROOT / "reports/week3_data").mkdir(exist_ok=True)
    (ROOT / "reports/week3_data/oracle_offline.md").write_text("\n".join(out) + "\n")
    json.dump({"persistent_both_judges": pers, "csv": rows_csv}, open(ROOT / "reports/week3_oracle_offline.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
