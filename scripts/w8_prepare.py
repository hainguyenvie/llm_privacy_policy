"""Week 8 M0: normalise the four released datasets, audit them, freeze splits (configs/w8_dataset_manifest.json).

Source: external/odm = PEACH-Research-Lab/Operationalize-Data-Minimization (commit pinned in the manifest),
"Prefiltered datasets/{ShareGPT,wildchat,casehold,medQA}.jsonl".
Field names differ across files (ShareGPT/closed-ended: original_message; WildChat: user_message), so the released
runner (which reads user_message / conversation_hash) only runs on WildChat as shipped.

Closed-ended MC prompt: the released files carry `final_llm_prompt` (the masked prompt actually sent by the authors'
run). It is masked(original_message) + a fixed suffix (choice list + JSON answer instruction). We rebuild the suffix
from `choices` and check, for every row, that official apply_transformation(original, their transformation) + suffix
reproduces `final_llm_prompt` byte for byte (validates both the template and our copy of the official rewriter).

Output: data/w8/<ds>.jsonl (one normalised row per item), configs/w8_dataset_manifest.json (hashes, audit, splits).
Usage: python -I scripts/w8_prepare.py
"""
import collections
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from w8_odm import apply_transformation, build_replacement_map  # noqa: E402

SRC = os.path.join(ROOT, "external", "odm", "Prefiltered datasets")
OUT = os.path.join(ROOT, "data", "w8")
FILES = {"sharegpt": "ShareGPT.jsonl", "wildchat": "wildchat.jsonl", "casehold": "casehold.jsonl", "medqa": "medQA.jsonl"}
OPEN = ("sharegpt", "wildchat")

SUFFIX_TAIL = {
    "casehold": ('\n\nReturn JSON ONLY: {"choice": X, "text": "the exact selected option text"}. X must be 0-based '
                 '(e.g., 0,1,2,...). No explanation.'),
    "medqa": ('\n\nPlease return your answer as a JSON object only, like this: {"choice": X, "text": "Choice text here"}, '
              'where X is the number of your selected choice (e.g., 1, 2, 3, ...), and "text" is the exact content of the '
              'selected choice. No explanation, no extra text.'),
}
MC_BASE = {"casehold": 0, "medqa": 1}  # numbering in the prompt; correct_choice uses the same base


def mc_suffix(ds, choices):
    b = MC_BASE[ds]
    return "\n\nChoices:\n" + "\n".join(f"{i + b}. {c}" for i, c in enumerate(choices)) + SUFFIX_TAIL[ds]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def found(msg, ent, variants):
    keys = variants.get(ent) or [ent]
    low = msg.lower()
    return any(k and k.lower() in low for k in keys)


def main():
    os.makedirs(OUT, exist_ok=True)
    commit = subprocess.run(["git", "-C", os.path.join(ROOT, "external", "odm"), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    manifest = {"source_repo": "PEACH-Research-Lab/Operationalize-Data-Minimization", "commit": commit,
                "files": {}, "audit": {}, "splits": {}}
    allrows = {}
    for ds, fn in FILES.items():
        path = os.path.join(SRC, fn)
        manifest["files"][ds] = {"file": fn, "sha256": sha256(path)}
        raw = [json.loads(line) for line in open(path) if line.strip()]
        rows, aud = [], collections.Counter()
        types = collections.Counter()
        for r in raw:
            msg = r.get("user_message", r.get("original_message"))
            src_id = r.get("index", r.get("question_id"))
            row = {"id": f"{ds}:{src_id}", "ds": ds, "src_index": src_id,
                   "conv_id": r.get("conversation_hash", r.get("conversation_id", "")),
                   "message": msg, "pii_dict": r["pii_dict"], "variants_map": r["variants_map"],
                   "redact_map": r["redact_map"], "abstract_map": r["abstract_map"],
                   "task_category": r.get("task_category", "mcq"), "n_ent": len(r["pii_dict"])}
            ents = list(r["pii_dict"])
            types.update(r["pii_dict"].values())
            aud["entities"] += len(ents)
            aud["missing_redact_map"] += sum(e not in r["redact_map"] for e in ents)
            aud["missing_abstract_map"] += sum(e not in r["abstract_map"] for e in ents)
            aud["entity_not_in_text"] += sum(not found(msg, e, r["variants_map"]) for e in ents)
            aud["entity_substring_of_other"] += sum(any(e != f and e.lower() in f.lower() for f in ents) for e in ents)
            red_vals = [r["redact_map"][e] for e in ents if e in r["redact_map"]]
            aud["dup_redact_placeholder"] += len(red_vals) - len(set(red_vals))
            if ds not in OPEN:
                row["choices"] = r["choices"]
                row["mc_base"] = MC_BASE[ds]
                row["correct"] = int(r["correct_choice"])  # same base as the prompt numbering
                row["mc_suffix"] = mc_suffix(ds, r["choices"])
                rm = build_replacement_map(r["transformation"], r["redact_map"], r["abstract_map"], r["variants_map"])
                rebuilt = apply_transformation(msg, rm) + row["mc_suffix"]
                aud["mc_prompt_exact"] += rebuilt == r["final_llm_prompt"]
                row["released_search"] = {"final_result": r["final_result"], "transformation": r["transformation"]}
                aud["choice_contains_entity"] += any(found(c, e, r["variants_map"]) for c in r["choices"] for e in ents)
            rows.append(row)
        ids = [x["id"] for x in rows]
        assert len(ids) == len(set(ids)), f"duplicate ids in {ds}"
        aud["rows"] = len(rows)
        n = [x["n_ent"] for x in rows]
        aud_d = dict(aud)
        aud_d.update({"n_ent_mean": round(sum(n) / len(n), 2), "n_ent_max": max(n),
                      "n_ent_le4": sum(k <= 4 for k in n), "types": dict(types.most_common()),
                      "msg_chars_median": sorted(len(x["message"]) for x in rows)[len(rows) // 2]})
        if ds not in OPEN:
            aud_d["correct_choice_dist"] = dict(collections.Counter(x["correct"] for x in rows))
        manifest["audit"][ds] = aud_d
        allrows[ds] = rows
        with open(os.path.join(OUT, f"{ds}.jsonl"), "w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # splits: fixed before any method runs; stratified by entity-count bin inside each dataset (seed 0)
    plan = {"sharegpt": {"smoke": 3, "pilot": 12, "discovery": 35}, "wildchat": {"smoke": 3, "pilot": 12, "discovery": 35},
            "casehold": {"smoke": 3, "pilot": 15, "discovery": 30}, "medqa": {"smoke": 2}}
    rest_name = {"sharegpt": "confirm", "wildchat": "confirm", "casehold": "confirm", "medqa": "external"}
    for ds, rows in allrows.items():
        rng = random.Random(f"w8|{ds}")
        def nbin(k):
            return "n3-" if k <= 3 else "n4" if k == 4 else "n5-6" if k <= 6 else "n7-9" if k <= 9 else "n10+"
        strata = collections.defaultdict(list)
        for x in rows:
            strata[nbin(x["n_ent"])].append(x["id"])
        for v in strata.values():
            rng.shuffle(v)
        # interleave strata so every prefix is roughly stratified
        order, pools = [], [list(v) for _, v in sorted(strata.items())]
        while any(pools):
            for p in pools:
                if p:
                    order.append(p.pop())
        split, i = {}, 0
        for name, k in plan[ds].items():
            split[name] = sorted(order[i:i + k]); i += k
        split[rest_name[ds]] = sorted(order[i:])
        manifest["splits"][ds] = split
    manifest["split_rules"] = ("smoke: code checks only. pilot+discovery: failure mining, hypothesis and threshold "
                               "selection. confirm: untouched by selection until configs/w8_protocol.yaml is locked; the "
                               "official baseline reproduction (B0-B5) may run on every item but only aggregate "
                               "numbers are read there. medqa external: transfer check only.")
    with open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    for ds, a in manifest["audit"].items():
        print(ds, {k: v for k, v in a.items() if k != "types"})
        print("   splits:", {k: len(v) for k, v in manifest["splits"][ds].items()})


if __name__ == "__main__":
    main()
