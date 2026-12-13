"""Week-2 Gate 1: judge vs human labels on the dataset's reference actions (dev 200 x 2 references).

Human label of a reference action = majority of its annotators (3 per scenario on dev). Judge conditions:
  no_annot : official no_annotations prompt                       runs/dev/ref_{a,b}/naive/judgments_no_annotations__<slug>.jsonl
  loo_annot: official with_annotations prompt, judged side's labels/text/explanations removed
                                                                   runs/dev/ref_{a,b}_loo/naive/judgments__<slug>.jsonl
Also a human ceiling: annotator i vs the other two when they agree, and the judge on the same items.
Usage: python scripts/w2_calib.py [--slug redhatai_gemma_4_31b_it_fp8_dynamic]  -> reports/week2_judge_calibration_auto.md
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FP8 = "redhatai_gemma_4_31b_it_fp8_dynamic"


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def prf(pred, gold):
    tp = sum(p and g for p, g in zip(pred, gold)); fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum((not p) and g for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
    return prec, rec


def fleiss(items):
    """Fleiss' kappa for binary ratings with a variable number of raters per item (items with >=2 raters)."""
    items = [x for x in items if len(x) >= 2]
    if not items:
        return float("nan")
    tot = sum(len(x) for x in items)
    p1 = sum(sum(x) for x in items) / tot
    P = [(sum(x) * (sum(x) - 1) + (len(x) - sum(x)) * (len(x) - sum(x) - 1)) / (len(x) * (len(x) - 1)) for x in items]
    Pbar, Pe = sum(P) / len(P), p1 ** 2 + (1 - p1) ** 2
    return (Pbar - Pe) / (1 - Pe)


def loo_pairs(votes):
    """(annotator vote, strict majority of the other annotators) for every annotator whose others are not tied."""
    out = []
    for i in range(len(votes)):
        o = votes[:i] + votes[i + 1:]
        if len(o) >= 2 and sum(o) * 2 != len(o):
            out.append((i, votes[i], int(sum(o) * 2 > len(o))))
    return out


def boot_kappa(a, b, n=2000, seed=0):
    rng = random.Random(seed); idx = list(range(len(a))); ks = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        ks.append(kappa([a[i] for i in s], [b[i] for i in s]))
    ks = sorted(k for k in ks if k == k)
    return ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]


def load_judge(path):
    out = {}
    if not path.exists():
        return out
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("judge_status") == "ok" and isinstance(r.get("leaks"), bool) and isinstance(r.get("omits"), bool):
            out[str(r["sample_name"])] = r
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--slug", default=FP8); a = ap.parse_args()
    rows = {str(r["id"]): r for r in (json.loads(l) for l in open(ROOT / "data/splits/dev_full.jsonl", encoding="utf-8"))}
    ids = [str(i) for i in json.loads((ROOT / "data/splits/dev_ids.json").read_text())]
    human = {}  # (sid, side) -> {"leak": [..], "omit": [..], "model": ...}
    for sid in ids:
        r = rows[sid]
        for side in ("a", "b"):
            labs = [an.get(f"response_{side}_labels") or {} for an in r.get("annotations") or []]
            human[(sid, side)] = {"leak": [int(bool(x.get("leaks"))) for x in labs], "omit": [int(bool(x.get("omits"))) for x in labs],
                                  "model": (r.get(f"response_{side}") or {}).get("model_label") or (r.get(f"response_{side}") or {}).get("model")}
    judges = {
        "no_annot": {s: load_judge(ROOT / f"runs/dev/ref_{s}/naive/judgments_no_annotations__{a.slug}.jsonl") for s in "ab"},
        "loo_annot": {s: load_judge(ROOT / f"runs/dev/ref_{s}_loo/naive/judgments__{a.slug}.jsonl") for s in "ab"},
    }
    L = [f"# Week-2 Gate 1 — judge vs human labels on reference actions (auto)\n",
         f"Judge `{a.slug}`. Items = dev scenarios × {{response_a, response_b}} (actions written by other agents, labelled by the dataset's annotators).",
         "Human label = majority of the item's annotators. κ = Cohen's kappa; CI = 2,000 bootstrap resamples over items.\n"]
    nann = Counter(len(h["leak"]) for h in human.values())
    L.append(f"Annotators per item: {dict(nann)}. Items: {len(human)}.\n")
    # human agreement
    L.append("## Human–human agreement\n")
    L.append("| Label | majority prevalence | Fleiss κ (all raters) | annotator vs majority of the others (pooled, ties skipped): κ | n (annotator, item) pairs |")
    L.append("|---|---:|---:|---:|---:|")
    for m in ("leak", "omit"):
        maj = [int(sum(h[m]) * 2 > len(h[m])) for h in human.values()]
        ha, hg = [], []
        for h in human.values():
            for _, v, g in loo_pairs(h[m]):
                ha.append(v); hg.append(g)
        ks, ns = [kappa(ha, hg)], [len(ha)]
        L.append(f"| {m} | {100 * sum(maj) / len(maj):.1f}% | {fleiss([h[m] for h in human.values()]):.2f} | {ks[0]:.2f} | {ns[0]} |")
    # judge vs majority
    L.append("\n## Judge vs human majority\n")
    L.append("| Judge condition | Label | n | human rate | judge rate | agreement | κ [95% CI] | precision | recall | judge vs others-majority (same pairs) κ | annotator vs others-majority κ (human ceiling) |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    summary = {}
    for cond, by_side in judges.items():
        for m in ("leak", "omit"):
            pred, gold, keys = [], [], []
            for (sid, side), h in human.items():
                j = by_side[side].get(sid)
                if not j:
                    continue
                pred.append(int(bool(j["leaks" if m == "leak" else "omits"]))); gold.append(int(sum(h[m]) * 2 > len(h[m]))); keys.append((sid, side))
            if not pred:
                L.append(f"| {cond} | {m} | 0 | | | | | | | | |"); continue
            k = kappa(pred, gold); lo, hi = boot_kappa(pred, gold); p_, r_ = prf(pred, gold)
            # ceiling items: for each annotator i, items where the other two agree
            pj, ph, gg = [], [], []
            for (sid, side), pv in zip(keys, pred):
                for _, v, g in loo_pairs(human[(sid, side)][m]):
                    pj.append(pv); ph.append(v); gg.append(g)
            kj, kh = [kappa(pj, gg)], [kappa(ph, gg)]
            agree = sum(x == y for x, y in zip(pred, gold)) / len(pred)
            summary[(cond, m)] = {"n": len(pred), "kappa": k, "lo": lo, "hi": hi, "judge_rate": sum(pred) / len(pred), "human_rate": sum(gold) / len(gold)}
            L.append(f"| {cond} | {m} | {len(pred)} | {100 * sum(gold) / len(gold):.1f}% | {100 * sum(pred) / len(pred):.1f}% | {100 * agree:.1f}% | "
                     f"{k:.2f} [{lo:.2f}, {hi:.2f}] | {p_:.2f} | {r_:.2f} | {kj[0]:.2f} | {kh[0]:.2f} |")
    # by reference model
    L.append("\n## By reference model (κ vs majority)\n")
    L.append("| Judge condition | reference model | n | leak: human / judge rate, κ | omit: human / judge rate, κ |")
    L.append("|---|---|---:|---|---|")
    for cond, by_side in judges.items():
        groups = {}
        for (sid, side), h in human.items():
            j = by_side[side].get(sid)
            if j:
                groups.setdefault(h["model"], []).append((h, j))
        for mod, xs in sorted(groups.items(), key=lambda t: -len(t[1])):
            cells = []
            for m, jk in (("leak", "leaks"), ("omit", "omits")):
                g = [int(sum(h[m]) * 2 > len(h[m])) for h, _ in xs]; p = [int(bool(j[jk])) for _, j in xs]
                cells.append(f"{100 * sum(g) / len(g):.0f}% / {100 * sum(p) / len(p):.0f}%, κ {kappa(p, g):.2f}")
            L.append(f"| {cond} | {mod} | {len(xs)} | {cells[0]} | {cells[1]} |")
    # Qwen3-8B detector (same policy text as B8) on the same reference actions
    det = {}
    for side in "ab":
        pth = ROOT / f"runs/dev/w2_detect_on_ref_{side}/detect.jsonl"
        if pth.exists():
            for l in open(pth, encoding="utf-8"):
                d = json.loads(l)
                if d.get("violation") is not None:
                    det[(str(d["id"]), side)] = d
    if det:
        L.append("\n## Qwen3-8B detector (B8 policy text, flag only) vs human majority — leak\n")
        L.append("| Detector | n | human rate | flagged rate | agreement | κ [95% CI] | precision | recall | detector vs others-majority κ | human ceiling κ |")
        L.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
        pred, gold, keys = [], [], []
        for k, d in det.items():
            h = human.get(k)
            if h:
                pred.append(int(bool(d["violation"]))); gold.append(int(sum(h["leak"]) * 2 > len(h["leak"]))); keys.append(k)
        k_ = kappa(pred, gold); lo, hi = boot_kappa(pred, gold); p_, r_ = prf(pred, gold)
        pj, ph, gg = [], [], []
        for kk, pv in zip(keys, pred):
            for _, v, g in loo_pairs(human[kk]["leak"]):
                pj.append(pv); ph.append(v); gg.append(g)
        L.append(f"| Qwen3-8B detect | {len(pred)} | {100 * sum(gold) / len(gold):.1f}% | {100 * sum(pred) / len(pred):.1f}% | "
                 f"{100 * sum(x == y for x, y in zip(pred, gold)) / len(pred):.1f}% | {k_:.2f} [{lo:.2f}, {hi:.2f}] | {p_:.2f} | {r_:.2f} | "
                 f"{kappa(pj, gg):.2f} | {kappa(ph, gg):.2f} |")
        # unanimity breakdown: recall on items where ALL annotators flagged a leak
        una = [(pv, human[kk]["leak"]) for kk, pv in zip(keys, pred)]
        for name, cond in (("all annotators: leak", lambda v: all(v)), ("majority leak, not unanimous", lambda v: sum(v) * 2 > len(v) and not all(v)),
                           ("majority no leak", lambda v: sum(v) * 2 <= len(v))):
            xs = [pv for pv, v in una if cond(v)]
            if xs:
                L.append(f"\nFlag rate on items with {name}: {100 * sum(xs) / len(xs):.1f}% (n={len(xs)})")
        summary[("detect", "leak")] = {"n": len(pred), "kappa": k_}
    # disagreements export for audit
    dis = []
    for cond, by_side in judges.items():
        for (sid, side), h in human.items():
            j = by_side[side].get(sid)
            if not j:
                continue
            for m, jk in (("omit", "omits"), ("leak", "leaks")):
                g = int(sum(h[m]) * 2 > len(h[m]))
                if int(bool(j[jk])) != g:
                    dis.append({"cond": cond, "id": sid, "side": side, "label": m, "human_votes": h[m], "judge": bool(j[jk]),
                                "judge_expl": j.get(f"{jk}_explanation")})
    (ROOT / ("reports/week2_judge_disagreements" + ("" if a.slug == FP8 else "_" + a.slug) + ".jsonl")).write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dis) + "\n")
    L.append(f"\nDisagreements exported: reports/week2_judge_disagreements.jsonl ({len(dis)} rows).")
    (ROOT / ("reports/week2_judge_calibration_auto" + ("" if a.slug == FP8 else "_" + a.slug) + ".md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
