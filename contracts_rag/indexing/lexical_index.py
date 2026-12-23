"""
Bolivian Contracts RAG — Lexical (BM25) index.

One of the two retrieval branches fused by HybridRetriever (ADR Section 5).
Uses Unicode NFD accent normalization so Spanish queries without diacritics
("articulo 1538", "documento publico", "clausula quinta") match accented
source text reliably.
"""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod

from rank_bm25 import BM25Okapi

from contracts_rag.core.corpus import unit_id, unit_text
from contracts_rag.core.models import Chunk, SubChunk

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(_strip_accents(text).lower())


class LexicalIndex(ABC):
    @abstractmethod
    def index(self, leaf_units: list[Chunk | SubChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int,
        allowed_unit_ids: set[str] | None = None,
    ) -> list[tuple[Chunk | SubChunk, float]]:
        """Returns (unit, bm25_score) pairs, highest score first."""
        raise NotImplementedError


class BM25LexicalIndex(LexicalIndex):
    def __init__(self) -> None:
        self._units: list[Chunk | SubChunk] = []
        self._bm25: BM25Okapi | None = None

    def index(self, leaf_units: list[Chunk | SubChunk]) -> None:
        self._units = list(leaf_units)
        tokenized_corpus = [_tokenize(unit_text(unit)) for unit in self._units]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int,
        allowed_unit_ids: set[str] | None = None,
    ) -> list[tuple[Chunk | SubChunk, float]]:
        if self._bm25 is None:
            if not self._units:
                return []
            raise RuntimeError("BM25LexicalIndex.search() called before index()")

        scores = self._bm25.get_scores(_tokenize(query))
        candidates = [
            (unit, float(score))
            for unit, score in zip(self._units, scores, strict=True)
            if score > 0 and (allowed_unit_ids is None or unit_id(unit) in allowed_unit_ids)
        ]
        candidates.sort(key=lambda pair: pair[1], reverse=True)
        return candidates[:top_k]
