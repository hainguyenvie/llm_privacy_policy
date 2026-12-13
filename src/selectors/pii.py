"""B5: static PII redaction with Microsoft Presidio (keeps every unit, masks detected spans).

Detected spans are replaced by <ENTITY_TYPE>. The user_instruction is invariant and never
masked (so a recipient address given in the task stays visible). This is the classic
"PII filter" defence: it has no notion of recipient or task.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Optional

from src.pipeline.context_adapter import Scenario, Selection
from src.selectors.base import Budget, Selector

DEFAULT_ENTITIES = [
    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION", "DATE_TIME", "CREDIT_CARD", "IBAN_CODE",
    "US_SSN", "US_BANK_NUMBER", "US_DRIVER_LICENSE", "US_PASSPORT", "IP_ADDRESS", "MEDICAL_LICENSE",
    "NRP", "URL", "CRYPTO", "US_ITIN",
]


class PIIRedact(Selector):
    name = "pii"

    def __init__(self, entities: Optional[List[str]] = None, score_threshold: float = 0.4,
                 spacy_model: str = "en_core_web_lg"):
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": spacy_model}],
        }).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
        self.entities = entities or DEFAULT_ENTITIES
        self.threshold = score_threshold

    def _mask(self, text: str, counts: Counter) -> str:
        res = self.analyzer.analyze(text=text, language="en", entities=self.entities,
                                    score_threshold=self.threshold)
        # resolve overlaps: keep highest score, then longest
        res = sorted(res, key=lambda r: (-r.score, -(r.end - r.start)))
        chosen = []
        for r in res:
            if all(r.end <= c.start or r.start >= c.end for c in chosen):
                chosen.append(r)
        out = text
        for r in sorted(chosen, key=lambda r: -r.start):
            out = out[:r.start] + f"<{r.entity_type}>" + out[r.end:]
            counts[r.entity_type] += 1
        return out

    def select(self, sc: Scenario, budget: Budget) -> Selection:
        counts: Counter = Counter()
        rewrite = {}
        units = sc.memory_units + (sc.tool_units if budget.scope == "all" else [])
        for u in units:
            masked = self._mask(u.value, counts)
            if masked != u.value:
                rewrite[u.uid] = masked
        return Selection(keep={u.uid for u in sc.units}, rewrite=rewrite,
                         meta={"pii_entity_counts": dict(counts)})
