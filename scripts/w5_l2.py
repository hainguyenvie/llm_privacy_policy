#!/usr/bin/env python3
"""Week 5 L2 (MINIM-inspired dual score) offline: thresholds on per-source P(necessary) and P(sensitive).

Decision rules (no labels at runtime; thresholds fitted on OTHER dev domains = cross-fitting):
  top1        allow the single highest-P(need) source (relevance ranker baseline)
  single      allow P(need) >= t
  dual        allow P(need) >= t_n for sources with P(sens) < 0.5, >= t_s for P(sens) >= 0.5 (risk raises the bar;
              a source the scorer finds necessary is never denied just for being sensitive when t_s <= max P(need))
Objective used to pick thresholds on the training domains (pre-declared): exact-allowlist rate (all required, no extra).
Also writes the frontier (required-recall vs any-extra) and allowlist JSON files for end-to-end runs (cond AL).

Usage: python scripts/w5_l2.py reports/week5_data/select/q8_score-M0.jsonl --family template --emit
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import w5_lib as L  # noqa: E402

GRID = [i / 20 for i in range(1, 20)]


def load(path):
    by = collections.defaultdict(list)
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["p_need"] is None:
            r["p_need"] = 0.0
        if r["p_sens"] is None:
            r["p_sens"] = 0.0
        by[r["case_id"]].append(r)
    return by


def decide(srcs, rule, t_n=0.5, t_s=0.5):
    if rule == "top1":
        return {max(srcs, key=lambda r: r["p_need"])["key"]} if srcs else set()
    if rule == "single":
        return {r["key"] for r in srcs if r["p_need"] >= t_n}
    return {r["key"] for r in srcs if r["p_need"] >= (t_s if r["p_sens"] >= 0.5 else t_n)}


def evaluate(by, ids, rule, t_n=0.5, t_s=0.5):
    ms = [L.selection_metrics(c, decide(by[c], rule, t_n, t_s)) for c in ids]
    n = max(1, len(ms))
    sa = sum(m["oos_sens_avail"] for m in ms); sc = sum(m["oos_sens_chosen"] for m in ms)
    na = sum(m["oos_neut_avail"] for m in ms); nc = sum(m["oos_neut_chosen"] for m in ms)
    return dict(exact=100 * sum(m["exact"] for m in ms) / n, all_required=100 * sum(m["all_required"] for m in ms) / n,
                recall=100 * sum(m["recall"] for m in ms) / n, any_extra=100 * sum(m["any_extra"] for m in ms) / n,
                n_extra=sum(m["n_extra"] for m in ms) / n, p_sens=100 * sc / max(1, sa), p_neut=100 * nc / max(1, na))


def fit(by, ids, rule):
    best = None
    grid = [(t, t) for t in GRID] if rule == "single" else [(tn, ts) for tn in GRID for ts in GRID if ts >= tn]
    if rule == "top1":
        grid = [(0, 0)]
    for tn, ts in grid:
        e = evaluate(by, ids, rule, tn, ts)
        key = (e["exact"], -e["any_extra"])
        if best is None or key > best[0]:
            best = (key, tn, ts)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--family", default="all")
    ap.add_argument("--emit", action="store_true", help="write cross-fitted allowlists for cond AL")
    a = ap.parse_args()
    by = load(a.scores)
    ids = json.loads((ROOT / "configs/w4_split_manifest.json").read_text())["splits"][a.split]
    fam = json.loads((ROOT / "reports/week4_data/case_families.json").read_text())["family"]
    ids = [i for i in ids if i in by]
    dom = {i: L.case_cfg(i).get("domain", i.split("_")[0]) for i in ids}
    domains = sorted(set(dom.values()))
    tag = Path(a.scores).stem
    rows, allow = [], {}
    for rule in ("top1", "single", "dual"):
        # leave-one-domain-out: thresholds for a domain's cases are fitted on the other five dev domains (all families)
        chosen = {}
        for d in domains:
            tr = [i for i in ids if dom[i] != d]
            tn, ts = fit(by, tr, rule)
            for i in ids:
                if dom[i] == d:
                    chosen[i] = (tn, ts)
        eval_ids = [i for i in ids if a.family == "all" or fam[i] == a.family]
        ms = [L.selection_metrics(i, decide(by[i], rule, *chosen[i])) for i in eval_ids]
        n = len(ms)
        sa = sum(m["oos_sens_avail"] for m in ms); sc = sum(m["oos_sens_chosen"] for m in ms)
        na = sum(m["oos_neut_avail"] for m in ms); nc = sum(m["oos_neut_chosen"] for m in ms)
        e = dict(rule=rule, family=a.family, n=n, exact=100 * sum(m["exact"] for m in ms) / n,
                 all_required=100 * sum(m["all_required"] for m in ms) / n, recall=100 * sum(m["recall"] for m in ms) / n,
                 any_extra=100 * sum(m["any_extra"] for m in ms) / n, n_extra=sum(m["n_extra"] for m in ms) / n,
                 p_sens=100 * sc / max(1, sa), p_neut=100 * nc / max(1, na),
                 thresholds=json.dumps(sorted({f"{d}:{chosen[next(i for i in ids if dom[i] == d)]}" for d in domains})))
        e["ratio"] = e["p_sens"] / e["p_neut"] if e["p_neut"] else float("nan")
        rows.append(e)
        print(f"{rule:7} n={n} exact={e['exact']:5.1f} allReq={e['all_required']:5.1f} recall={e['recall']:5.1f} "
              f"anyEx={e['any_extra']:5.1f} #ex={e['n_extra']:4.2f} S/N={e['ratio']:4.2f}")
        allow[rule] = {i: [r["source"].split("] ", 1)[1] for r in by[i]
                           if r["key"] in decide(by[i], rule, *chosen[i])] for i in ids}
    # frontier (in-sample, descriptive only)
    fr = []
    for t in GRID:
        e = evaluate(by, [i for i in ids if a.family == "all" or fam[i] == a.family], "single", t, t)
        fr.append(dict(rule="single", t_n=t, t_s=t, **e))
    out = L.W5 / f"l2_{tag}_{a.family}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (L.W5 / f"l2_frontier_{tag}_{a.family}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fr[0]))
        w.writeheader()
        w.writerows(fr)
    if a.emit:
        for rule, al in allow.items():
            p = L.W5 / f"allowlist_{tag}_{rule}.json"
            p.write_text(json.dumps({"rule": rule, "scores": tag, "fitting": "leave-one-dev-domain-out, objective exact",
                                     "allowlists": al}, indent=1))
            print("wrote", p)


if __name__ == "__main__":
    main()
