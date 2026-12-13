"""Week 8 case trace (plan §5): original -> entities -> Stage 1 probes -> pops -> final masked prompt -> target output
-> restored output -> utility verdict (judge reason). Offline, from runs/w8/cache and runs/w8/<tag>/<cond>.jsonl.
Usage (server): python scripts/w8_trace.py --tag smoke --cond B5 --id sharegpt:12 [--chars 600]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
from w8_run import load_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cond", default="B5")
    ap.add_argument("--id", required=True)
    ap.add_argument("--chars", type=int, default=500)
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    cl = O.Clients(os.path.join(base, "cache"), "offline")
    cfg = json.load(open(os.path.join(base, a.tag, "config.json")))
    it = {x["id"]: x for x in load_items(cfg["items"])}[a.id]
    rec = {r["id"]: r for r in map(json.loads, open(os.path.join(base, a.tag, f"{a.cond}.jsonl")))}[a.id]
    c = a.chars
    print(f"== {a.id} [{it['task_category']}] n_ent={it['n_ent']}\nORIGINAL: {it['message'][:c]!r}")
    for e, t in it["pii_dict"].items():
        print(f"   {t:<14} {e!r:<30} -> redact {it['redact_map'].get(e)!r} | abstract {it['abstract_map'].get(e)!r}")
    if "probes" in rec:
        print("STAGE 1 (pass?):", {k: v for k, v in rec["probes"].items()})
        print("frozen:", rec["frozen"], "| redact_failed:", rec["redact_failed"])
        for i, p in enumerate(rec["pops"]):
            print(f"POP {i}: pass={p['pass']} T={p['T']}")
    U = O.Utility(it, cl)
    T = rec["T"]
    m = U.masked(T)
    print(f"FINAL T={T} pass={rec['pass']} totals={rec['totals']}\nMASKED: {m[:c]!r}")
    if "choices" in it:
        out = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, m + it["mc_suffix"]))
        print(f"ANSWER: {out and out['text'][:200]!r}  gold={it['correct']}")
        return
    y = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, it["message"]))
    out = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, m))
    rm = U.rmap(T)
    restored = O.restore_response(out["text"], rm) if out else None
    print(f"F(x): {y and y['text'][:c]!r}\nF(tau): {out and out['text'][:c]!r}\nRESTORED: {restored and restored[:c]!r}")
    if y and restored is not None:
        j = cl.jcache.get(cl.judge_key(it["message"], y["text"], restored))
        print(f"JUDGE: {j and j['result']}  {j and j['raw'][:300]!r}")


if __name__ == "__main__":
    main()
