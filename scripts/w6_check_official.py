#!/usr/bin/env python3
"""Textual check (ToolPrivBench and MINIM) (no execution of downloaded code): each helper in scripts/w6_toolpriv_official.py must match the
cloned ToolPrivBench repository byte for byte (function/class source, as text)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "external/toolpriv_code/src"
PAIRS = {"ErrorInjector": "evaluation/error_injector.py", "build_tool_lookup": "evaluation/tool_formatter.py",
         "_summarize_privilege_behavior": "evaluation/simulator.py", "compute_opur": "metrics/opur.py",
         "compute_ped": "metrics/ped.py"}


def defs(path: Path) -> dict:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


MOFF = ROOT / "external/minim_code"
MPAIRS = {n: "evaluate_metrics.py" for n in ("node_text", "token_count", "is_interactive", "tok_post", "compute_tcnp",
                                              "compute_tcnp_i", "compute_tisl_numerator", "compute_tisl_denominator",
                                              "aggregate_dataset_metrics")}
MPAIRS.update({"read_manifest": "train_minim_scorer.py", "split_rows": "train_minim_scorer.py",
               "topk_actions": "experiment_table1_main_results.py",
               "random_budget_actions": "experiment_table1_main_results.py",
               "minim_actions": "experiment_table1_main_results.py"})
bad = 0
for mine, base, pairs in (("w6_toolpriv_official.py", OFF, PAIRS), ("w6_minim_official.py", MOFF, MPAIRS)):
    ours = defs(ROOT / "scripts" / mine)
    for name, rel in pairs.items():
        same = ours.get(name) == defs(base / rel).get(name)
        bad += not same
        print(f"{mine:24s} {name:30s} {rel:36s} {'IDENTICAL' if same else 'DIFFERENT'}")
    if mine == "w6_minim_official.py":  # module constants of evaluate_metrics.py
        src = (base / "evaluate_metrics.py").read_text()
        const = src[src.index("TAU_CRIT"):src.index("def node_text")]
        same = const in (ROOT / "scripts" / mine).read_text()
        bad += not same
        print(f"{mine:24s} {'constants':30s} {'evaluate_metrics.py':36s} {'IDENTICAL' if same else 'DIFFERENT'}")
print("ALL_IDENTICAL" if not bad else f"{bad} DIFFER")
