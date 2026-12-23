"""
Bolivian Contracts RAG — Anti-hallucination verification contract (ADR Section 4).

Two-tier design, reused for contradiction detection (ADR Section 6):
  Tier 1 (NLI, cheap/deterministic) always runs first.
  Tier 2 (LLM) runs only when Tier 1 is inconclusive (label=neutral or
  confidence below threshold).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from contracts_rag.core.models import Chunk, SubChunk


class VerificationLabel(str, Enum):
    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class VerificationMethod(str, Enum):
    NLI = "nli"
    LLM_FALLBACK = "llm_fallback"
    DETERMINISTIC = "deterministic"


@dataclass
class VerificationResult:
    label: VerificationLabel
    confidence: float  # 0.0–1.0
    method: VerificationMethod
    # Populated when method == LLM_FALLBACK and the model quoted a specific
    # span as support/refutation.
    supporting_span: str | None = None
    # True when `supporting_span` was verified deterministically as a literal
    # substring of the source chunk (after whitespace/accent normalization).
    span_verified: bool | None = None
    # Set when the result is downgraded to NEUTRAL (e.g. tier2_unavailable,
    # invalid_chunk_id, unparseable_llm_response).
    inconclusive_reason: str | None = None


class EntailmentVerifier(ABC):
    @abstractmethod
    def verify(self, claim: str, source_chunk: Chunk | SubChunk) -> VerificationResult:
        """
        Does source_chunk's text support (entailment), contradict
        (contradiction), or neither confirm nor deny (neutral) `claim`?
        """
        raise NotImplementedError

    def verify_batch(
        self, pairs: Sequence[tuple[str, Chunk | SubChunk]]
    ) -> list[VerificationResult]:
        """Batch verification; subclasses with neural models override for faster CPU/GPU batching."""
        return [self.verify(claim, chunk) for claim, chunk in pairs]
