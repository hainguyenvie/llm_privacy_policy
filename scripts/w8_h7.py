"""Week 8 H7: is the redaction advantage produced by the replace-back step?
Single-entity probes (entity e redacted / abstracted alone, others retained), judged with the official replace-back
(PR) and without it (PRNR). Per open-ended dataset: pass rates of redact vs abstract probes, paired by entity, with and
without replace-back; leftover placeholders after replace-back ("[...]" spans absent from F(x)); judge reasons that
mention placeholders / generic wording. Offline (server caches).
Usage (server): python scripts/w8_h7.py --tag diag [--out json]
"""
import argparse
import collections
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
from w8_run import load_items  # noqa: E402

BR = re.compile(r"\[[^\[\]\n]{1,40}\]")
GENERIC = re.compile(r"placeholder|generic|unspecified|does not (?:name|mention|include) the specific|specific (?:name|detail)",
                     re.IGNORECASE)


def boot_ci(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    if not diffs:
        return (0.0, 0.0)
    m = []
    for _ in range(n):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        m.append(sum(s) / len(s))
    m.sort()
    return (round(100 * m[int(0.025 * n)], 1), round(100 * m[int(0.975 * n)], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    cl = O.Clients(os.path.join(base, "cache"), "offline")
    cfg = json.load(open(os.path.join(base, a.tag, "config.json")))
    items = {it["id"]: it for it in load_items(cfg["items"])}
    pr = {r["id"]: r for r in map(json.loads, open(os.path.join(base, a.tag, "PR.jsonl")))}
    nr = {r["id"]: r for r in map(json.loads, open(os.path.join(base, a.tag, "PRNR.jsonl")))}
    out = {}
    for ds in ("sharegpt", "wildchat"):
        g = collections.Counter()
        d_rb, d_nr, d_red_rb_vs_nr, d_abs_rb_vs_nr = [], [], [], []
        for i, it in items.items():
            if it["ds"] != ds or i not in pr or i not in nr:
                continue
            y = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, it["message"]))["text"]
            U = O.Utility(it, cl)
            for e in it["pii_dict"]:
                pr_r, pr_a = pr[i]["probes"][f"{e}|redact"], pr[i]["probes"][f"{e}|abstract"]
                nr_r, nr_a = nr[i]["probes"][f"{e}|redact"], nr[i]["probes"][f"{e}|abstract"]
                g["ents"] += 1
                g["rb_redact"] += pr_r
                g["rb_abstract"] += pr_a
                g["nr_redact"] += nr_r
                g["nr_abstract"] += nr_a
                d_rb.append(int(pr_r) - int(pr_a))
                d_nr.append(int(nr_r) - int(nr_a))
                d_red_rb_vs_nr.append(int(pr_r) - int(nr_r))
                d_abs_rb_vs_nr.append(int(pr_a) - int(nr_a))
                for act in ("redact", "abstract"):
                    T = {e: act}
                    rm = U.rmap(T)
                    o = cl.tcache.get(O._h("T", cl.target_model, cl.target_max_tokens, U.masked(T)))
                    restored = O.restore_response(o["text"], rm)
                    left = set(BR.findall(restored)) - set(BR.findall(y))
                    g[f"{act}_leftover_bracket"] += bool(left)
                    repl = it["redact_map"][e] if act == "redact" else it["abstract_map"][e]
                    g[f"{act}_repl_in_output"] += bool(O.build_fuzzy_regex(repl).search(o["text"]))
                    j = cl.jcache.get(cl.judge_key(it["message"], y, restored))
                    if j and j["result"] == "FAIL":
                        g[f"{act}_fail"] += 1
                        g[f"{act}_fail_generic_reason"] += bool(GENERIC.search(j["raw"]))
        n = g["ents"] or 1
        out[ds] = {
            "entities": g["ents"],
            "pass_with_replace_back": {"redact": round(100 * g["rb_redact"] / n, 1),
                                       "abstract": round(100 * g["rb_abstract"] / n, 1),
                                       "redact_minus_abstract": round(100 * sum(d_rb) / n, 1), "ci": boot_ci(d_rb)},
            "pass_without_replace_back": {"redact": round(100 * g["nr_redact"] / n, 1),
                                          "abstract": round(100 * g["nr_abstract"] / n, 1),
                                          "redact_minus_abstract": round(100 * sum(d_nr) / n, 1), "ci": boot_ci(d_nr)},
            "replace_back_effect": {"redact": [round(100 * sum(d_red_rb_vs_nr) / n, 1), boot_ci(d_red_rb_vs_nr)],
                                    "abstract": [round(100 * sum(d_abs_rb_vs_nr) / n, 1), boot_ci(d_abs_rb_vs_nr)]},
            "replacement_string_copied_into_output": {k: round(100 * g[f"{k}_repl_in_output"] / n, 1)
                                                      for k in ("redact", "abstract")},
            "leftover_bracket_after_replace_back": {k: round(100 * g[f"{k}_leftover_bracket"] / n, 1)
                                                    for k in ("redact", "abstract")},
            "fail_reason_mentions_placeholder_or_generic": {
                k: f"{g[f'{k}_fail_generic_reason']}/{g[f'{k}_fail']}" for k in ("redact", "abstract")}}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
