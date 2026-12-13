"""Week 8 F4 (plan V2 §F1): cumulative disclosure of the ONLINE search. Every utility check sends tau(x, a) to the
remote target, so the remote sees the union of everything any probe left in clear. Per item: fraction of entities
whose original surface (any variant) appears verbatim in at least one prompt the search sent (Stage 1 probes the
official algorithm uses + popped nodes), against the fraction left in clear in the FINAL prompt only, and the number
of remote calls. One-pass baselines (B1, B4) send one prompt.
Usage: python -I scripts/w8_cumulative.py --run runs/w8/rep [--out json]
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402


def exposed(item, T):
    """entities whose action is retain in T (their surface stays in clear in tau(x, T))."""
    return {e for e in item["pii_dict"] if (T or {}).get(e, "retain") == "retain"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items = {}
    for ds in ("sharegpt", "wildchat", "casehold", "medqa"):
        for line in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl")):
            x = json.loads(line)
            items[x["id"]] = x
    out = {}
    for c in ("B5", "B5c"):
        rows = [json.loads(x) for x in open(os.path.join(a.run, f"{c}.jsonl"))]
        by = collections.defaultdict(collections.Counter)
        for r in rows:
            it = items[r["id"]]
            n = len(it["pii_dict"])
            sent = [{}]  # F(x) itself: the reference response y needs the original prompt
            ents = list(it["pii_dict"])
            sent += [{e: "redact"} for e in ents]
            sent += [{e: "abstract"} for e in r.get("redact_failed", [])]
            sent += [p["T"] for p in r.get("pops", [])]
            union = set().union(*(exposed(it, T) for T in sent))
            final = exposed(it, r["T"] if r["pass"] else {})
            g = by[r["ds"]]
            g["items"] += 1
            g["ents"] += n
            g["final_clear"] += len(final)
            g["union_clear"] += len(union)
            g["calls"] += len(sent)
            g["all_exposed_items"] += len(union) == n
        out[c] = {ds: {"items": g["items"], "final_prompt_clear%": round(100 * g["final_clear"] / g["ents"], 1),
                       "cumulative_clear%": round(100 * g["union_clear"] / g["ents"], 1),
                       "items_every_entity_exposed%": round(100 * g["all_exposed_items"] / g["items"], 1),
                       "remote_calls_per_item": round(g["calls"] / g["items"], 1)} for ds, g in by.items()}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
