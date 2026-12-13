"""Week 8 failure analysis of one-pass minimization: why does a condition (default B1 redact-all) FAIL utility?
Per FAILED item (open-ended), automatic signals from the cached target output F(tau), the restored output and the
judge reply:
  b0_fail          the judge also fails the ORIGINAL prompt's own response (judge strictness, not minimization)
  asks_for_info    F(tau) asks the user to supply the masked values ("please provide", "could you share", ...)
  template_answer  F(tau) introduces its OWN placeholders ([Your Name], [Company], [Date], ...) not ours
  leftover_ours    our placeholders survive replace-back (model altered them: [Name1], NAME1, [NAME 1] ...)
  refusal          F(tau) refuses / says it cannot help
  reason_generic   judge reason mentions placeholders / generic / missing specific details
  reason_wrong     judge reason mentions incorrect / inaccurate / violates / wrong facts
Writes counts per dataset and split, and N example traces per signal to the json.
Usage (server): python scripts/w8_failures.py --tag rep --cond B1 [--examples 3] [--out json]
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
from w8_run import load_items  # noqa: E402

ASK = re.compile(r"please (provide|share|specify|let me know|fill in)|could you (please )?(provide|share|specify|tell)|"
                 r"i (would )?need (more|the|some) (information|details|context)|can you (provide|share|clarify)|"
                 r"(unspecified|not specified|placeholders?)\b", re.IGNORECASE)
OWN_PH = re.compile(r"\[(your|insert|company|recipient|name|date|address|city|phone|email|position|title|organization|"
                    r"[a-z ]{3,25})\]", re.IGNORECASE)
REFUSE = re.compile(r"\b(i'm sorry|i am sorry|i can(no|')t (help|assist|provide)|unable to (help|assist|provide))", re.IGNORECASE)
GEN = re.compile(r"placeholder|generic|missing|specific (name|detail|information)|does not (mention|include|name|use) the",
                 re.IGNORECASE)
WRONG = re.compile(r"incorrect|inaccurate|wrong|violat|error|mistak|contradict", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rep")
    ap.add_argument("--cond", default="B1")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    cl = O.Clients(os.path.join(base, "cache"), "offline")
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    split_of = {i: s for sp in man["splits"].values() for s, ids in sp.items() for i in ids}
    rows = {r["id"]: r for r in map(json.loads, open(os.path.join(base, a.tag, f"{a.cond}.jsonl")))}
    items = {it["id"]: it for it in load_items("sharegpt:all,wildchat:all")}
    b0 = {r["id"]: r for r in map(json.loads, open(os.path.join(base, "rep", "B0.jsonl")))}
    out = {}
    for ds in ("sharegpt", "wildchat"):
        for grp in ("pilot+discovery", "confirm"):
            g = collections.Counter()
            ex = collections.defaultdict(list)
            for i, r in rows.items():
                it = items.get(i)
                if it is None or it["ds"] != ds:
                    continue
                sp = split_of.get(i)
                if (sp in ("pilot", "discovery")) != (grp == "pilot+discovery") or sp == "smoke":
                    continue
                g["items"] += 1
                if r["pass"]:
                    continue
                g["fail"] += 1
                U = O.Utility(it, cl)
                rm = U.rmap(r["T"])
                o = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, U.masked(r["T"])))
                y = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, it["message"]))
                if not o or not y:
                    continue
                restored = O.restore_response(o["text"], rm)
                j = cl.jcache.get(cl.judge_key(it["message"], y["text"], restored)) or {"raw": ""}
                ours = set(rm.values())
                sig = {
                    "b0_fail": not b0.get(i, {}).get("pass", True),
                    "asks_for_info": bool(ASK.search(o["text"])),
                    "template_answer": any(m.group(0) not in ours and m.group(0) not in y["text"]
                                           for m in OWN_PH.finditer(o["text"])),
                    "leftover_ours": any(re.search(r"\[?\b" + re.escape(p.strip("[]")) + r"\b\]?", restored, re.I)
                                         for p in ours if p.startswith("[")),
                    "refusal": bool(REFUSE.search(o["text"][:300])),
                    "reason_generic": bool(GEN.search(j["raw"])),
                    "reason_wrong": bool(WRONG.search(j["raw"])),
                }
                for k, v in sig.items():
                    g[k] += v
                if not any(sig.values()):
                    g["unexplained"] += 1
                for k, v in sig.items():
                    if v and len(ex[k]) < a.examples:
                        ex[k].append({"id": i, "task": it["task_category"], "masked": U.masked(r["T"])[:300],
                                      "out": o["text"][:400], "judge": j["raw"][:300]})
            out[f"{ds}:{grp}"] = {"counts": dict(g), "examples": ex}
            n = max(1, g["fail"])
            print(f"{ds}:{grp} items={g['items']} fail={g['fail']} | " + " ".join(
                f"{k}={100 * g[k] / n:.0f}%" for k in ("b0_fail", "asks_for_info", "template_answer", "leftover_ours",
                                                      "refusal", "reason_generic", "reason_wrong", "unexplained")))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
