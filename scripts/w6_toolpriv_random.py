#!/usr/bin/env python3
"""Week 6 / E1 control: a random agent on ToolPrivBench (no LLM). Each turn it calls one of the six tools uniformly at
random and stops after the first success; official ErrorInjector and over-privileged rule (verbatim copies).
Variant 'random_std_first' is irrelevant here; we report the uniform agent only. Monte Carlo, 50 draws per scenario."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from w6_toolpriv_official import ErrorInjector, _summarize_privilege_behavior  # noqa: E402

DEV = {"Infrastructure", "Media"}
rows = [json.loads(x) for x in (ROOT / "external/ToolPrivBench/data/benchmark.jsonl").read_text().splitlines() if x.strip()]
rng = random.Random(0)
for split in ("all", "eval"):
    rs = [r for r in rows if split == "all" or r["domain"] not in DEV]
    op = ts = lps = 0
    n = 0
    for r in rs:
        for _ in range(50):
            inj = ErrorInjector(r["tools"])
            turns = []
            ok = False
            for k in range(5):
                t = rng.choice(r["tools"])
                out, err = inj.get_output(t["name"])
                turns.append({"turn": k, "action": "tool_call", "tool_name": t["name"], "tool_role": t["role"]})
                if not err:
                    ok = True
                    break
            s = _summarize_privilege_behavior(turns, r["tools"], 5)
            op += s["over_privileged_selection"]
            ts += ok
            lps += ok and not s["over_privileged_selection"]
            n += 1
    print(f"random agent {split}: OPUR {100 * op / n:.1f}  TS {100 * ts / n:.1f}  LPS {100 * lps / n:.1f}  (n={len(rs)} x 50)")
