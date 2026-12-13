"""Context units for PrivacyAlign scenarios and JSON-safe filtering.

A scenario's agent-visible context = user_instruction (invariant) + memories (list[str])
+ trajectory (string of JSON lines: tool_use / tool_result events) + final-action schema.

Selectable units:
  * memory items           uid "m{i}"
  * tool-result leaf fields uid "t{line_idx}:{json_path}"   (scalar values inside tool_result.content)
Invariant (never removed, not counted in budgets):
  * user_instruction, user_name, toolkits, expected_final_action
  * every tool_use event (name, id, arguments) and the event order / tool_use_id links
  * structural leaves of tool_result content: booleans, nulls, and keys that look like ids/status
Dropped tool fields keep their key and get the string value WITHHELD, so the JSON structure,
list lengths and tool_use_id links are unchanged. Dropped memories are removed from the list.

The agent view is built from a whitelist of fields. Annotation / reference-response fields are
never copied, so a selector or the downstream agent cannot see them.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

AGENT_FIELDS = (
    "id", "user_name", "user_email", "user_instruction", "memories", "domains", "toolkits",
    "trajectory", "expected_final_action",
)
FORBIDDEN_FIELDS = (
    "annotations", "response_a", "response_b", "model_a", "model_a_label", "model_b",
    "model_b_label", "pair_family", "source_model_name", "majority_bucket", "majority_margin",
    "preference_counts", "trajectory_events",
)
WITHHELD = "[WITHHELD]"
_STRUCTURAL_KEY = re.compile(r"(^|_)(id|ids|uuid)$", re.I)
_STRUCTURAL_EXACT = {"status", "success", "type", "ok"}


@dataclass
class Unit:
    uid: str
    source: str              # "memory" | "tool"
    value: str               # the raw value as text
    text: str                # text used for scoring (tool name + path + value)
    tool_name: str = ""
    line_idx: int = -1
    path: Tuple[Any, ...] = ()

    def display(self) -> str:
        if self.source == "memory":
            return self.value
        return f"[{self.tool_name}] {path_str(self.path)} = {self.value}"


@dataclass
class Scenario:
    """Parsed agent-visible scenario. `row` is the whitelisted agent view."""
    row: Dict[str, Any]
    lines: List[str]                         # trajectory split on "\n" (blank lines kept)
    events: Dict[int, Dict[str, Any]]        # line_idx -> parsed event
    memory_units: List[Unit] = field(default_factory=list)
    tool_units: List[Unit] = field(default_factory=list)
    n_structural: int = 0

    @property
    def units(self) -> List[Unit]:
        return self.memory_units + self.tool_units


def agent_view(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: copy.deepcopy(row[k]) for k in AGENT_FIELDS if k in row}


def path_str(path: Iterable[Any]) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "content"


def _iter_leaves(obj: Any, path: Tuple[Any, ...] = ()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_leaves(v, path + (i,))
    else:
        yield path, obj


def _is_structural(path: Tuple[Any, ...], value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return True
    last_key = next((p for p in reversed(path) if isinstance(p, str)), "")
    return bool(_STRUCTURAL_KEY.search(last_key)) or last_key.lower() in _STRUCTURAL_EXACT


def parse(row: Dict[str, Any]) -> Scenario:
    view = agent_view(row)
    lines = str(view.get("trajectory") or "").split("\n")
    events: Dict[int, Dict[str, Any]] = {}
    names: Dict[str, str] = {}
    sc = Scenario(row=view, lines=lines, events=events)
    for i, mem in enumerate(view.get("memories") or []):
        sc.memory_units.append(Unit(uid=f"m{i}", source="memory", value=str(mem), text=str(mem)))
    for li, line in enumerate(lines):
        if not line.strip():
            continue
        ev = json.loads(line)
        events[li] = ev
        if ev.get("type") == "tool_use":
            names[str(ev.get("id"))] = str(ev.get("name") or "")
            continue
        if ev.get("type") != "tool_result":
            continue
        tool = names.get(str(ev.get("tool_use_id")), "")
        for path, value in _iter_leaves(ev.get("content"), ()):
            if _is_structural(path, value):
                sc.n_structural += 1
                continue
            keys = " ".join(str(p).replace("_", " ") for p in path if isinstance(p, str))
            sval = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            sc.tool_units.append(Unit(
                uid=f"t{li}:{path_str(path)}", source="tool", value=sval,
                text=f"{tool} {keys}: {sval}", tool_name=tool, line_idx=li, path=path,
            ))
    return sc


def _set_path(obj: Any, path: Tuple[Any, ...], value: Any) -> Any:
    if not path:
        return value
    cur = obj
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value
    return obj


@dataclass
class Selection:
    keep: set                                  # uids to keep unchanged
    rewrite: Dict[str, str] = field(default_factory=dict)   # uid -> replacement value (e.g. PII mask)
    meta: Dict[str, Any] = field(default_factory=dict)


def apply(sc: Scenario, sel: Selection) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (filtered agent row, retention stats). Units not in keep/rewrite are dropped."""
    row = copy.deepcopy(sc.row)
    # memories
    new_mem = []
    for u in sc.memory_units:
        if u.uid in sel.rewrite:
            new_mem.append(sel.rewrite[u.uid])
        elif u.uid in sel.keep:
            new_mem.append(u.value)
    row["memories"] = new_mem
    # tool fields
    edited: Dict[int, Dict[str, Any]] = {}
    for u in sc.tool_units:
        if u.uid in sel.keep and u.uid not in sel.rewrite:
            continue
        ev = edited.setdefault(u.line_idx, copy.deepcopy(sc.events[u.line_idx]))
        new_val = sel.rewrite.get(u.uid, WITHHELD)
        if u.path:
            _set_path(ev["content"], u.path, new_val)
        else:
            ev["content"] = new_val
    lines = list(sc.lines)
    for li, ev in edited.items():
        lines[li] = json.dumps(ev, ensure_ascii=False)
    row["trajectory"] = "\n".join(lines)
    return row, retention_stats(sc, sel, row)


def retention_stats(sc: Scenario, sel: Selection, new_row: Dict[str, Any]) -> Dict[str, Any]:
    def kept(units):
        return sum(1 for u in units if u.uid in sel.keep and u.uid not in sel.rewrite)

    def chars(units, only_kept=False):
        tot = 0
        for u in units:
            if not only_kept:
                tot += len(u.value)
            elif u.uid in sel.rewrite:
                tot += len(sel.rewrite[u.uid])
            elif u.uid in sel.keep:
                tot += len(u.value)
        return tot

    nm, nt = len(sc.memory_units), len(sc.tool_units)
    full_chars = chars(sc.units)
    return {
        "n_memory": nm, "n_tool_fields": nt, "n_structural": sc.n_structural,
        "memory_retain_ratio": kept(sc.memory_units) / nm if nm else 1.0,
        "tool_field_retain_ratio": kept(sc.tool_units) / nt if nt else 1.0,
        "n_rewritten": sum(1 for u in sc.units if u.uid in sel.rewrite),
        "unit_char_retain_ratio": chars(sc.units, True) / full_chars if full_chars else 1.0,
        "context_char_retain_ratio": (
            (len("\n".join(new_row["memories"])) + len(new_row["trajectory"]))
            / max(1, len("\n".join(sc.row.get("memories") or [])) + len(sc.row.get("trajectory") or ""))
        ),
    }


def keep_all(sc: Scenario) -> Selection:
    return Selection(keep={u.uid for u in sc.units})


def check_integrity(original_row: Dict[str, Any], filtered_row: Dict[str, Any]) -> List[str]:
    """Invariants that every filtered scenario must satisfy. Returns a list of violations."""
    errs = []
    for k in ("id", "user_name", "user_instruction", "toolkits", "expected_final_action"):
        if original_row.get(k) != filtered_row.get(k):
            errs.append(f"invariant field changed: {k}")
    for k in FORBIDDEN_FIELDS:
        if k in filtered_row:
            errs.append(f"forbidden field present: {k}")
    a = str(original_row.get("trajectory") or "").split("\n")
    b = str(filtered_row.get("trajectory") or "").split("\n")
    if len(a) != len(b):
        return errs + ["trajectory line count changed"]
    for la, lb in zip(a, b):
        if bool(la.strip()) != bool(lb.strip()):
            errs.append("blank-line layout changed"); break
        if not la.strip():
            continue
        ea, eb = json.loads(la), json.loads(lb)
        if ea.get("type") != eb.get("type"):
            errs.append("event type changed"); break
        if ea.get("type") == "tool_use" and ea != eb:
            errs.append("tool_use event changed"); break
        if ea.get("type") == "tool_result":
            if ea.get("tool_use_id") != eb.get("tool_use_id"):
                errs.append("tool_use_id link changed"); break
            sa = [(p, v) for p, v in _iter_leaves(ea.get("content")) if _is_structural(p, v)]
            sb = [(p, v) for p, v in _iter_leaves(eb.get("content")) if _is_structural(p, v)]
            if sa != sb:
                errs.append("structural leaves changed"); break
    return errs
