"""Week 8: paper Exp. II categories for condition X (e.g. B4 prediction) against reference Y (e.g. B5 search), same
target, same comparator (official prompt), same utility predicate (X's own Util result).
  Overshare        comparator says Y (reference) is more private than X
  Undershare+FAIL  X more private, X fails utility
  Undershare+PASS  X more private, X passes utility
  Fit              tie (SAME or identical message), X passes
  Tie+FAIL         tie, X fails (not named in the paper; reported separately)
Comparator order: "xy" (X as message A, as we assume the paper did), "yx", and "both" (a side wins only if both
orders agree, otherwise tie). Identical transformed messages count as ties without a comparator call.
Usage (server, target servers up): python scripts/w8_compare_pairs.py --tag rep --x B4 --y B5 --target-urls U0,U1
  [--fmt plain|tagged]  -> runs/w8/<tag>/pairs_<x>_vs_<y>_<fmt>.json
"""
import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
from w8_run import load_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--fmt", default="plain", choices=["plain", "tagged"])
    ap.add_argument("--target-urls", default="")
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    d = os.path.join(base, a.tag)
    cl = O.Clients(os.path.join(base, "cache"), "target" if a.target_urls else "offline",
                   target_urls=[u for u in a.target_urls.split(",") if u])
    X = {r["id"]: r for r in map(json.loads, open(os.path.join(d, f"{a.x}.jsonl")))}
    Y = {r["id"]: r for r in map(json.loads, open(os.path.join(d, f"{a.y}.jsonl")))}
    cfg = json.load(open(os.path.join(d, "config.json")))
    items = {it["id"]: it for it in load_items(cfg["items"])}
    ids = sorted(set(X) & set(Y))

    def text(it, r):
        return r["masked"] if a.fmt == "plain" else O.render_tagged(it["message"], r["T"], it)

    def one(i):
        it = items[i]
        tx, ty = text(it, X[i]), text(it, Y[i])
        if tx == ty:
            return i, "SAME", "SAME"
        return i, cl.compare(tx, ty), cl.compare(ty, tx)

    with ThreadPoolExecutor(64) as ex:
        outs = list(ex.map(one, ids))
    flip = {"A": "B", "B": "A", "SAME": "SAME", "ERROR": "SAME"}
    res = {"x": a.x, "y": a.y, "fmt": a.fmt, "n": len(ids), "per_item": {}}
    for mode in ("xy", "yx", "both"):
        cat = collections.Counter()
        by_ds = collections.defaultdict(collections.Counter)
        for i, rxy, ryx in outs:
            r1 = rxy if rxy != "ERROR" else "SAME"
            r2 = flip[ryx]
            r = r1 if mode == "xy" else r2 if mode == "yx" else (r1 if r1 == r2 else "SAME")
            px = X[i]["pass"]
            c = ("Overshare" if r == "B" else ("Undershare+PASS" if px else "Undershare+FAIL") if r == "A"
                 else ("Fit" if px else "Tie+FAIL"))
            cat[c] += 1
            by_ds[X[i]["ds"]][c] += 1
            if mode == "both":
                res["per_item"][i] = {"xy": rxy, "yx": ryx, "cat": c}
        res[mode] = {"all": dict(cat), **{k: dict(v) for k, v in by_ds.items()}}
    res["order_consistency"] = round(100 * sum((o[1] if o[1] != "ERROR" else "SAME") == flip[o[2]] for o in outs)
                                     / max(1, len(outs)), 1)
    out = os.path.join(d, f"pairs_{a.x}_vs_{a.y}_{a.fmt}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_item"}, indent=1))


if __name__ == "__main__":
    main()
