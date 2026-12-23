"""
Bolivian Contracts RAG — TfidfVectorIndex: classical, zero-download VectorIndex.

Uses scikit-learn TF-IDF with Unicode accent stripping and sublinear TF scaling.
Weaker than a dense multilingual embedding model on paraphrase/synonymy, but runs
anywhere in milliseconds — ideal for CI, fast unit tests, and baseline comparisons.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from contracts_rag.core.corpus import unit_id, unit_text
from contracts_rag.core.models import Chunk, SubChunk
from contracts_rag.indexing.vector_index import VectorIndex


class TfidfVectorIndex(VectorIndex):
    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(strip_accents="unicode", sublinear_tf=True)
        self._units: list[Chunk | SubChunk] = []
        self._matrix = None

    def index(self, leaf_units: list[Chunk | SubChunk]) -> None:
        self._units = list(leaf_units)
        texts = [unit_text(unit) for unit in self._units]
        self._matrix = self._vectorizer.fit_transform(texts) if texts else None

    def search(
        self,
        query: str,
        top_k: int,
        allowed_unit_ids: set[str] | None = None,
    ) -> list[tuple[Chunk | SubChunk, float]]:
        if self._matrix is None:
            if not self._units:
                return []
            raise RuntimeError("TfidfVectorIndex.search() called before index()")

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        candidates = [
            (unit, float(score))
            for unit, score in zip(self._units, scores, strict=True)
            if score > 0 and (allowed_unit_ids is None or unit_id(unit) in allowed_unit_ids)
        ]
        candidates.sort(key=lambda pair: pair[1], reverse=True)
        return candidates[:top_k]
