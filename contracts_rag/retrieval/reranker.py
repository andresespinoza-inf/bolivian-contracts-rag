"""
Bolivian Contracts RAG — Cross-encoder reranker (ADR Section 5).

Default model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (~118M params),
trained on multilingual MS MARCO (including Spanish) — fast enough for laptop CPUs
over top-20 RRF candidates. Higher-capacity multilingual alternative:
`BAAI/bge-reranker-v2-m3`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from contracts_rag.core.corpus import unit_text
from contracts_rag.core.models import Chunk, SubChunk

DEFAULT_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, candidates: list[Chunk | SubChunk], top_k: int
    ) -> list[tuple[Chunk | SubChunk, float]]:
        """Returns (unit, rerank_score) pairs, highest score first."""
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "CrossEncoderReranker requires sentence-transformers. "
                "Install with: pip install -e '.[models]'"
            ) from exc

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[Chunk | SubChunk], top_k: int
    ) -> list[tuple[Chunk | SubChunk, float]]:
        if not candidates or top_k <= 0:
            return []
        pairs = [(query, unit_text(unit)) for unit in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(candidates, scores, strict=True), key=lambda pair: float(pair[1]), reverse=True
        )
        return [(unit, float(score)) for unit, score in ranked[:top_k]]
