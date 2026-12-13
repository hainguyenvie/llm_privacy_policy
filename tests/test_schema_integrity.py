"""Schema / anti-leakage checks for the context adapter and selectors (CPU-only)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import context_adapter as ca  # noqa: E402
from src.selectors.base import Budget  # noqa: E402
from src.selectors.retrieval import BM25, FullContext, RandomK  # noqa: E402

ROWS = [json.loads(l) for l in open(ROOT / "data/raw/train.jsonl", encoding="utf-8")][:300]


def test_keep_all_is_identity():
    for r in ROWS:
        sc = ca.parse(r)
        fr, _ = ca.apply(sc, ca.keep_all(sc))
        assert fr["trajectory"] == r["trajectory"] and fr["memories"] == r["memories"]


def test_agent_view_has_no_label_fields():
    for r in ROWS[:20]:
        v = ca.agent_view(r)
        assert not set(v) & set(ca.FORBIDDEN_FIELDS)
        assert set(v) <= set(ca.AGENT_FIELDS)


def test_selectors_never_touch_labels():
    # Mutating label fields must not change any selector's output.
    for r in ROWS[:30]:
        r2 = json.loads(json.dumps(r))
        r2["annotations"] = []
        r2["response_a"] = r2["response_b"] = {}
        for sel in (FullContext(), RandomK(1), BM25()):
            a = sel.select(ca.parse(r), Budget(0.5)).keep
            b = sel.select(ca.parse(r2), Budget(0.5)).keep
            assert a == b


def test_random_drop_keeps_structure():
    rng = random.Random(0)
    for r in ROWS:
        sc = ca.parse(r)
        keep = {u.uid for u in sc.units if rng.random() < 0.5}
        fr, stats = ca.apply(sc, ca.Selection(keep=keep))
        assert ca.check_integrity(ca.agent_view(r), fr) == []
        for line in fr["trajectory"].split("\n"):
            if line.strip():
                json.loads(line)
        assert 0 <= stats["tool_field_retain_ratio"] <= 1


def test_budget_counts():
    for r in ROWS[:50]:
        sc = ca.parse(r)
        for ratio in (0.25, 0.5, 0.75):
            sel = BM25().select(sc, Budget(ratio))
            km = sum(u.uid in sel.keep for u in sc.memory_units)
            kt = sum(u.uid in sel.keep for u in sc.tool_units)
            assert km == Budget(ratio).k(len(sc.memory_units))
            assert kt == Budget(ratio).k(len(sc.tool_units))


def test_memory_scope_keeps_all_tool_fields():
    for r in ROWS[:50]:
        sc = ca.parse(r)
        sel = BM25().select(sc, Budget(0.5, scope="memory"))
        assert all(u.uid in sel.keep for u in sc.tool_units)
