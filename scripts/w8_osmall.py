"""Week 8 H2/H3 on O-small (items with n <= 4, every action map scored): comparator-free audit of the search.
Per item, from the OS table (Util of all 3^n maps) and the conditions' chosen maps:
  frontier      PASS maps not lattice-dominated by another PASS map (RETAIN < ABSTRACT < REDACT per entity)
  regret(c)     condition c returned a map that is PASS-dominated (a strictly more private PASS map exists), or
                returned FAIL / retain-all while some non-trivial PASS map exists
  freeze_wrong  an entity frozen in Stage 1 is non-RETAIN in some PASS map (single-entity probe misled the freeze)
  joint_fail    every entity whose redact probe passed alone, redacted together, FAILS (non-additive utility)
  joint_pass    an entity whose redact AND abstract probes both failed alone is masked in some PASS map
Usage: python -I scripts/w8_osmall.py --run runs/w8/<tag> --conds B5,B5t,B5c,B4 [--split pilot+discovery]
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w8_odm import RANK, dominates  # noqa: E402


def vec(ents, T):
    return [T.get(e, "retain") for e in ents]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--conds", default="B5,B5t,B5c,B4")
    ap.add_argument("--split", default="")
    ap.add_argument("--cond-run", default="", help="directory of the condition files (default: --run)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    crun = a.cond_run or a.run
    keep = None
    if a.split:
        man = json.load(open(os.path.join(HERE, "..", "configs", "w8_dataset_manifest.json")))
        keep = {i for sp in man["splits"].values() for s in a.split.split("+") for i in sp.get(s, [])}
    os_rows = {r["id"]: r for r in map(json.loads, open(os.path.join(a.run, "OS.jsonl")))}
    conds = {c: {r["id"]: r for r in map(json.loads, open(os.path.join(crun, f"{c}.jsonl")))}
             for c in a.conds.split(",") if os.path.exists(os.path.join(crun, f"{c}.jsonl"))}
    agg = collections.defaultdict(collections.Counter)
    per = {}
    for i, o in os_rows.items():
        if keep is not None and i not in keep:
            continue
        ds = o["ds"]
        ents = o["ents"]
        passes = [t["acts"] for t in o["table"] if t["pass"]]
        nontriv = [p for p in passes if any(x != "retain" for x in p)]
        frontier = [p for p in passes if not any(dominates(q, p) for q in passes)]
        best = max((sum(RANK[x] for x in p) for p in passes), default=0)
        g = agg[ds]
        g["items"] += 1
        g["maps"] += len(o["table"])
        g["pass_maps"] += len(passes)
        g["frontier_size_sum"] += len(frontier)
        g["all_redact_pass"] += any(all(x == "redact" for x in p) for p in passes)
        rec = {"ds": ds, "n": len(ents), "n_pass": len(passes), "frontier": frontier}
        for c, rows in conds.items():
            r = rows.get(i)
            if r is None:
                continue
            v = vec(ents, r["T"]) if r["pass"] else ["retain"] * len(ents)
            ok_in_table = v in passes
            dom = [p for p in passes if dominates(p, v)]
            regret = bool(dom) or (not r["pass"] and bool(nontriv))
            g[f"{c}_n"] += 1
            g[f"{c}_regret"] += regret
            g[f"{c}_on_frontier"] += (v in frontier)
            g[f"{c}_score_gap"] += best - sum(RANK[x] for x in v)
            g[f"{c}_table_disagrees"] += (r["pass"] and not ok_in_table)  # same map, different verdict (should be 0)
            rec[c] = {"v": v, "regret": regret, "dominated_by": dom[:3]}
            if c.startswith("B5") and "probes" in r:
                frozen = r["frozen"]
                fw = [e for e in frozen if any(p[ents.index(e)] != "retain" for p in passes)]
                g[f"{c}_frozen_ents"] += len(frozen)
                g[f"{c}_freeze_wrong_items"] += bool(fw)
                singles = [e for e in ents if r["probes"].get(f"{e}|redact")]
                if len(singles) >= 2:
                    joint = [("redact" if e in singles else "retain") for e in ents]
                    g[f"{c}_joint_tested"] += 1
                    g[f"{c}_joint_fail"] += joint not in passes
        per[i] = rec
    out = {"by_ds": {k: dict(v) for k, v in agg.items()}, "per_item": per}
    for ds, g in out["by_ds"].items():
        print(f"\n## {ds}: items={g['items']} pass maps/item={g['pass_maps'] / g['items']:.1f} "
              f"frontier/item={g['frontier_size_sum'] / g['items']:.2f} all-redact PASS={g['all_redact_pass']}")
        for c in conds:
            n = g.get(f"{c}_n", 0)
            if not n:
                continue
            line = (f"  {c}: n={n} regret={g[f'{c}_regret']} ({100 * g[f'{c}_regret'] / n:.0f}%) on_frontier="
                    f"{g[f'{c}_on_frontier']} mean score gap={g[f'{c}_score_gap'] / n:.2f} verdict_mismatch="
                    f"{g[f'{c}_table_disagrees']}")
            if f"{c}_frozen_ents" in g:
                line += (f" | frozen ents={g[f'{c}_frozen_ents']} freeze-wrong items={g[f'{c}_freeze_wrong_items']}"
                         f" | joint redact of singles FAIL {g.get(f'{c}_joint_fail', 0)}/{g.get(f'{c}_joint_tested', 0)}")
            print(line)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
