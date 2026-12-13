"""Week-2 LEGO-A: sentence-level context units (finer than Week-1 fields).

A long string leaf (tool-result field or memory item, > MIN_CHARS) is split into sentence units; short leaves stay one
unit. uids: "<field uid>#s<k>" for sentences, the Week-1 uid otherwise. Applying a selection rebuilds every leaf from
its kept sentences; each maximal run of dropped sentences becomes ONE placeholder (default "[WITHHELD]", or a typed
placeholder supplied by the selector for the first dropped sentence of the run). A memory whose sentences are all
dropped is removed (as in Week 1); a tool field whose sentences are all dropped becomes a placeholder.
Invariants (check_integrity of Week 1) are unchanged: tool_use events, ids, structural leaves, line layout.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.pipeline import context_adapter as ca
from src.pipeline.context_adapter import Scenario, Unit, WITHHELD

MIN_CHARS = 120
_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])|\n+")


def split_sentences(text: str) -> List[str]:
    """Sentence pieces whose concatenation (with the separators kept) reproduces the text."""
    out, last = [], 0
    for m in _SPLIT.finditer(text):
        out.append(text[last:m.end()])
        last = m.end()
    out.append(text[last:])
    return [s for s in out if s]


@dataclass
class SpanScenario:
    base: Scenario
    memory_units: List[Unit]
    tool_units: List[Unit]
    parent: Dict[str, str]            # unit uid -> leaf uid
    pieces: Dict[str, List[str]]      # leaf uid -> ordered unit uids
    values: Dict[str, str]            # unit uid -> text

    @property
    def row(self):
        return self.base.row

    @property
    def events(self):
        return self.base.events

    @property
    def units(self) -> List[Unit]:
        return self.memory_units + self.tool_units


def parse(row, min_chars: int = MIN_CHARS) -> SpanScenario:
    base = ca.parse(row)
    parent, pieces = {}, {}
    mem, tool = [], []
    for src, units, out in (("memory", base.memory_units, mem), ("tool", base.tool_units, tool)):
        for u in units:
            sents = split_sentences(u.value) if len(u.value) > min_chars else [u.value]
            if len(sents) <= 1:
                out.append(u); parent[u.uid] = u.uid; pieces[u.uid] = [u.uid]
                continue
            pieces[u.uid] = []
            for k, s in enumerate(sents):
                uid = f"{u.uid}#s{k}"
                prefix = "" if src == "memory" else f"{u.tool_name} {' '.join(str(p).replace('_', ' ') for p in u.path if isinstance(p, str))}: "
                out.append(Unit(uid=uid, source=src, value=s, text=prefix + s.strip(), tool_name=u.tool_name,
                                line_idx=u.line_idx, path=u.path))
                parent[uid] = u.uid; pieces[u.uid].append(uid)
    return SpanScenario(base=base, memory_units=mem, tool_units=tool, parent=parent, pieces=pieces,
                        values={u.uid: u.value for u in mem + tool})


def _rebuild(ss: SpanScenario, leaf_uid: str, keep: set, placeholders: Dict[str, str]) -> Tuple[str, bool]:
    """(new value, any piece kept). A fully kept leaf is returned unchanged."""
    uids = ss.pieces[leaf_uid]
    vals = ss.values
    if all(u in keep for u in uids):
        return "".join(vals[u] for u in uids), True
    out, run_open, any_kept = [], False, False
    for uid in uids:
        if uid in keep:
            out.append(vals[uid]); run_open = False; any_kept = True
        elif not run_open or uid in placeholders:
            trail = vals[uid][len(vals[uid].rstrip()):] or " "
            out.append(placeholders.get(uid, WITHHELD) + trail); run_open = True
    return "".join(out).rstrip(), any_kept


def apply(ss: SpanScenario, keep: set, placeholders: Dict[str, str] | None = None):
    placeholders = placeholders or {}
    sc = ss.base
    row = copy.deepcopy(sc.row)
    new_mem = []
    for u in sc.memory_units:
        val, any_kept = _rebuild(ss, u.uid, keep, placeholders)
        if any_kept:
            new_mem.append(val)
    row["memories"] = new_mem
    edited = {}
    for u in sc.tool_units:
        uids = ss.pieces[u.uid]
        if all(x in keep for x in uids):
            continue
        val, any_kept = _rebuild(ss, u.uid, keep, placeholders)
        if not any_kept:
            val = placeholders.get(uids[0], WITHHELD)
        ev = edited.setdefault(u.line_idx, copy.deepcopy(sc.events[u.line_idx]))
        if u.path:
            ca._set_path(ev["content"], u.path, val)
        else:
            ev["content"] = val
    lines = list(sc.lines)
    for li, ev in edited.items():
        lines[li] = json.dumps(ev, ensure_ascii=False)
    row["trajectory"] = "\n".join(lines)
    return row, stats(ss, keep, row)


def stats(ss: SpanScenario, keep: set, new_row) -> Dict:
    def chars(units, only=False):
        return sum(len(u.value) for u in units if (not only or u.uid in keep))
    sc = ss.base
    full = chars(ss.units)
    nm, nt = len(ss.memory_units), len(ss.tool_units)
    return {
        "n_memory_units": nm, "n_tool_units": nt, "n_split_leaves": sum(len(v) > 1 for v in ss.pieces.values()),
        "memory_retain_ratio": sum(u.uid in keep for u in ss.memory_units) / nm if nm else 1.0,
        "tool_field_retain_ratio": sum(u.uid in keep for u in ss.tool_units) / nt if nt else 1.0,
        "unit_char_retain_ratio": chars(ss.units, True) / full if full else 1.0,
        "context_char_retain_ratio": (
            (len("\n".join(new_row["memories"])) + len(new_row["trajectory"]))
            / max(1, len("\n".join(sc.row.get("memories") or [])) + len(sc.row.get("trajectory") or ""))),
    }
