"""Week 8 echo-vs-reasoning test (intuition from H7): utility after replace-back comes from RESTORABILITY. Spans whose
value the original response F(x) only repeats verbatim ("echo") should be free to redact (the client restores them);
spans that F(x) never repeats are either unused or reasoned over. Per entity (open-ended), from cached outputs:
  echo = some variant of the entity appears verbatim (case-insensitive, official fuzzy regex) in F(x)
  label = official Stage 1 redact-alone probe PASS (runs/w8/rep/B5.jsonl), also abstract-alone PASS
Reports pass rates by echo class, per dataset and split, with bootstrap CI of the difference; and the cheap
one-pass policy it suggests: REDACT echo spans, else keep (RETAIN), against redact-all (B1) by construction.
Usage (server): python scripts/w8_echo.py --rep runs/w8/rep [--out json]
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402


def ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    m = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [round(100 * m[int(0.025 * n)], 1), round(100 * m[int(0.975 * n)], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    cl = O.Clients(os.path.join(base, "cache"), "offline")
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    split_of = {i: s for ds, sp in man["splits"].items() for s, ids in sp.items() for i in ids}
    b5 = {r["id"]: r for r in map(json.loads, open(os.path.join(a.rep, "B5.jsonl")))}
    out = {}
    for ds in ("sharegpt", "wildchat"):
        for line in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl")):
            pass
        items = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl"))]
        for grp in ("pilot+discovery", "confirm"):
            keep = [it for it in items if (split_of.get(it["id"]) in ("pilot", "discovery")) == (grp == "pilot+discovery")
                    and split_of.get(it["id"]) != "smoke" and it["id"] in b5]
            g = collections.Counter()
            rows = []
            for it in keep:
                y = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, it["message"]))
                if y is None or not L0ok(b5[it["id"]]):
                    continue
                for e in it["pii_dict"]:
                    keys = [v for v in (it["variants_map"].get(e) or [e]) if v] or [e]
                    echo = any(O.build_fuzzy_regex(k).search(y["text"]) for k in keys)
                    pr = b5[it["id"]]["probes"].get(f"{e}|redact")
                    pa = b5[it["id"]]["probes"].get(f"{e}|abstract")
                    rows.append((echo, bool(pr), bool(pa)))
            for echo, pr, pa in rows:
                k = "echo" if echo else "noecho"
                g[k] += 1
                g[f"{k}_redact_pass"] += pr
                g[f"{k}_abstract_pass"] += pa
            d = [int(pr) for e_, pr, _ in rows if e_]
            dn = [int(pr) for e_, pr, _ in rows if not e_]
            diff_ci = None
            if d and dn:
                rng = random.Random(0)
                bs = []
                for _ in range(2000):
                    s1 = [d[rng.randrange(len(d))] for _ in d]
                    s2 = [dn[rng.randrange(len(dn))] for _ in dn]
                    bs.append(sum(s1) / len(s1) - sum(s2) / len(s2))
                bs.sort()
                diff_ci = [round(100 * bs[50], 1), round(100 * bs[1949], 1)]
            out[f"{ds}:{grp}"] = {
                "entities": len(rows), "echo_share%": round(100 * g["echo"] / max(1, len(rows)), 1),
                "redact_alone_pass%": {"echo": round(100 * g["echo_redact_pass"] / max(1, g["echo"]), 1),
                                       "noecho": round(100 * g["noecho_redact_pass"] / max(1, g["noecho"]), 1)},
                "abstract_alone_pass%": {"echo": round(100 * g["echo_abstract_pass"] / max(1, g["echo"]), 1),
                                         "noecho": round(100 * g["noecho_abstract_pass"] / max(1, g["noecho"]), 1)},
                "redact_pass_diff_echo_minus_noecho": [
                    round(100 * (g["echo_redact_pass"] / max(1, g["echo"]) - g["noecho_redact_pass"] / max(1, g["noecho"])), 1),
                    diff_ci]}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def L0ok(r):
    """only items whose original prompt passes (b0 not failed): otherwise every probe fails regardless of the span."""
    return not r.get("b0_fail", False)


if __name__ == "__main__":
    main()
