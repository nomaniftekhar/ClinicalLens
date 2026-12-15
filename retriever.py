"""Lightweight TF-IDF retriever (no GPU, deploys easily on Streamlit Cloud)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", sublinear_tf=True
        )
        self._matrix = (
            self._vectorizer.fit_transform([c.text for c in chunks]) if chunks else None
        )

    def search(self, query: str, k: int = 5, min_score: float = 0.03) -> list[Hit]:
        if self._matrix is None or not query.strip():
            return []
        scores = cosine_similarity(self._vectorizer.transform([query]), self._matrix).ravel()
        order = np.argsort(scores)[::-1][:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]


def retrieval_confidence(hits: list[Hit]) -> float:
    """Heuristic 0-1 score from the strength of the top matches.

    TF-IDF cosine similarity for a good match is usually ~0.2-0.4, so the
    mean of the top 3 scores is scaled by 0.30 and capped at 1.
    """
    if not hits:
        return 0.0
    top = [h.score for h in hits[:3]]
    return float(min(1.0, (sum(top) / len(top)) / 0.30))
