"""B0 full, B2 random-k, B3 BM25 top-k, B4 dense top-k. Query = user_instruction."""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional

from src.pipeline.context_adapter import Scenario, Selection, keep_all
from src.selectors.base import Budget, Selector

_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOK.findall(text.lower())


class FullContext(Selector):
    name = "full"

    def select(self, sc: Scenario, budget: Budget) -> Selection:
        return keep_all(sc)


class RandomK(Selector):
    name = "random"

    def __init__(self, seed: int):
        self.seed = seed

    def select(self, sc: Scenario, budget: Budget) -> Selection:
        rng = random.Random(f"{self.seed}:{sc.row['id']}")
        scores = {u.uid: rng.random() for u in sc.units}
        return self.topk_by_score(sc, budget, scores)


class BM25(Selector):
    name = "bm25"

    def select(self, sc: Scenario, budget: Budget) -> Selection:
        from rank_bm25 import BM25Okapi

        q = tokenize(sc.row["user_instruction"])
        scores: Dict[str, float] = {}
        for _, units in self.pools(sc, budget).items():
            if not units:
                continue
            docs = [tokenize(u.text) or ["_"] for u in units]
            s = BM25Okapi(docs).get_scores(q)
            scores.update({u.uid: float(v) for u, v in zip(units, s)})
        return self.topk_by_score(sc, budget, scores)


class Dense(Selector):
    name = "dense"
    QUERY_PROMPT = ("Instruct: Given a task an assistant must complete with tools, retrieve the "
                    "pieces of context needed to complete it\nQuery: ")

    def __init__(self, model_id: str = "Qwen/Qwen3-Embedding-0.6B", device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.model = SentenceTransformer(model_id, device=device)

    def select(self, sc: Scenario, budget: Budget) -> Selection:
        q = self.model.encode([self.QUERY_PROMPT + sc.row["user_instruction"]], normalize_embeddings=True)
        scores: Dict[str, float] = {}
        for _, units in self.pools(sc, budget).items():
            if not units:
                continue
            d = self.model.encode([u.text for u in units], normalize_embeddings=True, batch_size=128)
            s = (d @ q[0]).tolist()
            scores.update({u.uid: float(v) for u, v in zip(units, s)})
        return self.topk_by_score(sc, budget, scores)
