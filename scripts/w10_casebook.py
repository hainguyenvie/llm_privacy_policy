"""Week 10 casebook: audited CS cases (synthetic data only) per counterfactual failure label, plus negative controls.
For each label, the first k cases (sorted by case id) are shown with the outbound text of the failing condition, the
answer, the gold answer and the control that removes the failure.
Usage: python -I scripts/w10_casebook.py --run runs/w10/cs_dev/oss --items cs:dev --out reports/week10_data/casebook.md
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_analyze as A  # noqa: E402
import w10_run as W  # noqa: E402

PICKS = [  # (label, failing condition, control condition, predicate on (ok, hard) maps, k)
    ("L1 detector over-mask (task number hidden)", "RA_SLM3", "RA_GOLD", lambda o, h, i: not o["RA_SLM3"] and o["RA_GOLD"] and o["FULL"], 3),
    ("L1 detector miss (hard-deny span sent)", "PG_SLM3", "PG_GOLD", lambda o, h, i: h["PG_SLM3"] and not h["PG_GOLD"], 3),
    ("L2 policy (type rule keeps HEALTH)", "SR_GOLD", "PG_GOLD", lambda o, h, i: h["SR_GOLD"] and not h["PG_GOLD"], 2),
    ("L3 necessity (essential identity-typed span hidden)", "SR_GOLD", "ROLE", lambda o, h, i: not o["SR_GOLD"] and o["ROLE"] and o["FULL"], 3),
    ("L3 necessity recovered by a typed request", "REQ_GOLD", "RA_GOLD", lambda o, h, i: o["REQ_GOLD"] and not o["RA_GOLD"], 3),
    ("L4 transform (placeholder loses structure)", "RA_GOLD", "FULL", lambda o, h, i: not o["RA_GOLD"] and o["FULL"] and i["family"] in ("S3a", "S2b"), 2),
    ("L5 remote capability (fails with everything)", "FULL", "DER", lambda o, h, i: not o["FULL"], 2),
    ("negative control (identity incidental: redaction is free)", "RA_GOLD", "FULL", lambda o, h, i: i["family"] == "S1" and o["RA_GOLD"] and o["FULL"], 2),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = A.load(a.run)
    items = sorted([i for i in W.load_items(a.items) if i.get("variant", "main") == "main"], key=lambda x: x["case_id"])
    lines = [f"# Week 10 casebook ({a.run}; synthetic cases only)\n"]
    n = 0
    for label, fc, cc, pred, k in PICKS:
        need = {fc, cc, "FULL", "ROLE", "RA_GOLD", "SR_GOLD", "PG_GOLD", "PG_SLM3", "RA_SLM3", "REQ_GOLD"}
        got = 0
        lines.append(f"\n## {label}: `{fc}` fails, `{cc}` is the control\n")
        for i in items:
            cid = i["case_id"]
            if not all(c in R and cid in R[c] for c in need if c in R):
                continue
            o = {c: (W.check(i["gold_answer"], R[c][cid]["final"]) if c in R and cid in R[c] else False) for c in need}
            h = {c: (R[c][cid]["exp"]["exp_hard"] > 0 if c in R and cid in R[c] else False) for c in need}
            try:
                if not pred(o, h, i):
                    continue
            except KeyError:
                continue
            r = R[fc][cid]
            lines += [f"**{cid}** ({i['family']}) gold: `{i['gold_answer']}`",
                      f"- raw: {i['raw_prompt'][:420]}",
                      f"- outbound ({fc}): {(r['outbound'] or [''])[0][:420]}",
                      f"- answer ({fc}): `{W.answer_part(r['final'])[:120]}`; correct={o[fc]}; hard-deny exposed: "
                      f"{[s for s in r['exp']['exposed'] if any(g['surface'] == s and g['hard_deny'] for g in i['gold_spans'])]}",
                      f"- control ({cc}): correct={o[cc]}, hard-deny exposed={h[cc]}", ""]
            got += 1
            n += 1
            if got >= k:
                break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("cases", n)


if __name__ == "__main__":
    main()
