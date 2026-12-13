"""Week 8 surrogate-transfer test: export the paper's per-sample ORACLE maps (external/odm/website/data/*.json) of
selected models as precomputed maps (runs/w8/maps/PAPER_<model>.json), to evaluate them ONE-PASS on our target and
judge (PM_PAPER_<model>). Question: does a minimization found by searching against a small model (local surrogate,
e.g. Qwen2.5-0.5B) transfer to the large target, so that the search never needs to expose anything remotely?
Usage: python -I scripts/w8_papermaps.py --out-dir runs/w8/maps
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAPER = {"sharegpt": "ShareGPT", "wildchat": "wildchat", "casehold": "casehold", "medqa": "medQA"}
MODELS = {"q05": "local_qwen2.5-0.5b-instruct", "nano": "gpt-4.1-nano", "gpt5": "gpt-5", "q7": "qwen_qwen-2.5-7b-instruct",
          "mistral": "mistralai_mistral-small-3.1-24b-instruct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    items = {}
    for ds in PAPER:
        for line in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl")):
            x = json.loads(line)
            items[x["id"]] = x
    maps = {k: {} for k in MODELS}
    for ds, fn in PAPER.items():
        by_key = {}
        for it in items.values():
            if it["ds"] == ds:
                by_key[str(it["src_index"])] = it["id"]
                if it.get("conv_id"):
                    by_key[str(it["conv_id"])] = it["id"]
        d = json.load(open(os.path.join(ROOT, "external", "odm", "website", "data", f"{fn}.json")))
        for rec in d["records"]:
            iid = by_key.get(str(rec["oracle_index_value"])) or by_key.get(str(rec["index"]))
            if not iid:
                continue
            for k, m in MODELS.items():
                o = rec["models"].get(m, {}).get("oracle")
                if o is not None:
                    maps[k][iid] = {e: x for e, x in o["transformation"].items()
                                    if x in ("redact", "abstract") and e in items[iid]["pii_dict"]}
    os.makedirs(a.out_dir, exist_ok=True)
    for k, m in maps.items():
        json.dump(m, open(os.path.join(a.out_dir, f"PAPER_{k}.json"), "w"), ensure_ascii=False)
        c = collections.Counter(x for T in m.values() for x in T.values())
        print(k, len(m), dict(c))


if __name__ == "__main__":
    main()
