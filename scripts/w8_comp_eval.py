"""Week 8 M0: does the released comparator reproduce the paper's human alignment (Table 1: 71% all, 89% at consensus
>= 0.8), and does the input format matter?

Pairs: external/odm/human_labeled_datasets/question-submissions_data_with_messages_anonymized.jsonl (150, tagged
spans as released). Formats: tagged (as released, matches the comparator system prompt); plain (tags stripped, which
is what the released run_pipeline.py feeds the comparator during search). Orders: AB (as released) and BA (swapped;
label flipped back) to measure position bias. Official prompt and parse (w8_odm.Clients.compare).
Usage (server, target servers up): python scripts/w8_comp_eval.py --target-urls URL0,URL1 --out runs/w8/comp_eval.json
"""
import argparse
import collections
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402

TAG = re.compile(r"</?(?:redacted|abstracted|retained)>")
FLIP = {"A": "B", "B": "A", "SAME": "SAME", "ERROR": "ERROR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-urls", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w8")
    cl = O.Clients(os.path.join(base, "cache"), "target", target_urls=a.target_urls.split(","))
    pairs = [json.loads(x) for x in open(os.path.join(ROOT, "external", "odm", "human_labeled_datasets",
                                                       "question-submissions_data_with_messages_anonymized.jsonl"))]
    jobs = []
    for i, p in enumerate(pairs):
        for fmt in ("tagged", "plain"):
            A, B = p["message_A"], p["message_B"]
            if fmt == "plain":
                A, B = TAG.sub("", A), TAG.sub("", B)
            jobs.append((i, fmt, "AB", A, B))
            jobs.append((i, fmt, "BA", B, A))
    with ThreadPoolExecutor(64) as ex:
        outs = list(ex.map(lambda j: cl.compare(j[3], j[4]), jobs))
    pred = collections.defaultdict(dict)
    for (i, fmt, order, _, _), r in zip(jobs, outs):
        pred[(fmt, order)][i] = r if order == "AB" else FLIP[r]
    res = {}
    hi = [i for i, p in enumerate(pairs) if float(p["consensus_ratio"]) >= 0.8]
    for (fmt, order), d in sorted(pred.items()):
        acc = sum(d[i] == pairs[i]["consensus"] for i in d) / len(d)
        acc_hi = sum(d[i] == pairs[i]["consensus"] for i in hi) / len(hi)
        res[f"{fmt}_{order}"] = {"acc_all": round(100 * acc, 1), "acc_consensus>=0.8": round(100 * acc_hi, 1),
                                 "n_hi": len(hi), "dist": dict(collections.Counter(d.values()))}
    for fmt in ("tagged", "plain"):
        ab, ba = pred[(fmt, "AB")], pred[(fmt, "BA")]
        res[f"{fmt}_order_consistency"] = round(100 * sum(ab[i] == ba[i] for i in ab) / len(ab), 1)
        raw = [r for (i, f, o, _, _), r in zip(jobs, outs) if f == fmt]
        res[f"{fmt}_raw_first_position_rate"] = round(100 * sum(r == "A" for r in raw) / len(raw), 1)
    res["human_dist"] = dict(collections.Counter(p["consensus"] for p in pairs))
    res["paper_table1"] = {"acc_all": 71, "acc_consensus>=0.8": 89}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
