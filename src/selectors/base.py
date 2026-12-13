"""Selector interface. Selectors see only the whitelisted agent view (no annotations)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.pipeline.context_adapter import Scenario, Selection, Unit


@dataclass
class Budget:
    ratio: Optional[float] = None    # keep ceil(ratio * n) units per source; None = selector decides
    scope: str = "all"               # "all" = memories + tool fields, "memory" = memories only (tool kept)
    unit: str = "items"              # "items": keep ceil(ratio*n) units per source; "chars": greedy by
                                     # rank while kept value chars <= ratio * total chars of that source

    def k(self, n: int) -> int:
        if self.ratio is None:
            return n
        return min(n, max(0, math.ceil(self.ratio * n)))


class Selector:
    name = "base"

    def select(self, sc: Scenario, budget: Budget) -> Selection:  # pragma: no cover
        raise NotImplementedError

    # helpers -------------------------------------------------------------
    @staticmethod
    def pools(sc: Scenario, budget: Budget) -> Dict[str, List[Unit]]:
        pools = {"memory": sc.memory_units}
        if budget.scope == "all":
            pools["tool"] = sc.tool_units
        return pools

    @staticmethod
    def always_kept(sc: Scenario, budget: Budget) -> set:
        return {u.uid for u in sc.tool_units} if budget.scope == "memory" else set()

    def topk_by_score(self, sc: Scenario, budget: Budget, scores: Dict[str, float]) -> Selection:
        keep = set(self.always_kept(sc, budget))
        for _, units in self.pools(sc, budget).items():
            # stable tie-break by original order
            ranked = sorted(range(len(units)), key=lambda i: (-scores[units[i].uid], i))
            if budget.unit == "chars" and budget.ratio is not None:
                cap = budget.ratio * sum(len(u.value) for u in units)
                used = 0
                for i in ranked:
                    if used + len(units[i].value) <= cap:
                        keep.add(units[i].uid); used += len(units[i].value)
            else:
                keep |= {units[i].uid for i in ranked[:budget.k(len(units))]}
        return Selection(keep=keep)
