"""
Bolivian Contracts RAG — Contradiction detection contracts (ADR Section 6 & 7).

Combines two complementary mechanisms:
  1. Deterministic structural checks (e.g., `party_mismatch` between opening
     parties clause and closing signature block).
  2. Topic-bounded textual verification (`TopicGrouper` + reused
     `EntailmentVerifier`) with legal `resolution_hint`s (hierarchy, temporality,
     or consent review — never automatic legal resolution).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from contracts_rag.core.models import Chunk
from contracts_rag.core.verification import EntailmentVerifier, VerificationResult


class ContradictionKind(str, Enum):
    PARTY_MISMATCH = "party_mismatch"
    TEXTUAL_CONTRADICTION = "textual_contradiction"


@dataclass
class Contradiction:
    chunk_a_id: str
    chunk_b_id: str
    topic: str
    entailment_result: VerificationResult
    resolution_hint: str | None = None
    kind: ContradictionKind = ContradictionKind.TEXTUAL_CONTRADICTION
    chunk_a_label: str | None = None
    chunk_b_label: str | None = None
    explanation: str | None = None


class TopicGrouper(ABC):
    @abstractmethod
    def group(self, chunks: list[Chunk]) -> dict[str, list[Chunk]]:
        """Group chunks by shared legal topic to avoid O(n^2) all-pairs comparison."""
        raise NotImplementedError


class ContradictionDetector(ABC):
    @abstractmethod
    def find_contradictions(
        self,
        chunks: list[Chunk],
        topic_grouper: TopicGrouper,
        verifier: EntailmentVerifier | None = None,
    ) -> list[Contradiction]:
        raise NotImplementedError
