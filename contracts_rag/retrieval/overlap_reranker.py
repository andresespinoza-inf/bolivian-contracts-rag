"""
Bolivian Contracts RAG — NaiveOverlapReranker: classical, zero-download Reranker.

Scores candidates by accent-normalized content-token overlap with the query.
Used in CI and zero-download baseline runs.
"""

from __future__ import annotations

import re
import unicodedata

from contracts_rag.core.corpus import unit_text
from contracts_rag.core.models import Chunk, SubChunk
from contracts_rag.retrieval.reranker import Reranker

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

_STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "que", "los", "las", "un", "una",
    "por", "con", "del", "se", "su", "al", "es", "lo", "como", "para",
    "o", "si", "no", "mas", "pero", "cual", "cuales", "sobre",
}


def _content_tokens(text: str) -> set[str]:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    tokens = _TOKEN_PATTERN.findall(stripped.lower())
    return {t for t in tokens if t not in _STOPWORDS}


class NaiveOverlapReranker(Reranker):
    def rerank(
        self, query: str, candidates: list[Chunk | SubChunk], top_k: int
    ) -> list[tuple[Chunk | SubChunk, float]]:
        if not candidates or top_k <= 0:
            return []
        query_tokens = _content_tokens(query)

        scored = []
        for unit in candidates:
            doc_tokens = _content_tokens(unit_text(unit))
            overlap = len(query_tokens & doc_tokens)
            score = overlap / max(len(query_tokens), 1)
            scored.append((unit, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
