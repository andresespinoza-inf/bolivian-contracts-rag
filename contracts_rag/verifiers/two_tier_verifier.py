"""
Bolivian Contracts RAG — TwoTierEntailmentVerifier (ADR Section 4).

Composes Tier 1 (fast NLI classifier) and optional Tier 2 (LLM fallback) behind
the single EntailmentVerifier interface. Without Tier 2, ambiguous cases return
NEUTRAL with `inconclusive_reason="tier2_unavailable"` — a low-confidence NLI
prediction is never promoted to verified.
"""

from __future__ import annotations

from collections.abc import Sequence

from contracts_rag.core.models import Chunk, SubChunk
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationResult,
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.6


class TwoTierEntailmentVerifier(EntailmentVerifier):
    def __init__(
        self,
        tier1_verifier: EntailmentVerifier,
        tier2_verifier: EntailmentVerifier | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self._tier1 = tier1_verifier
        self._tier2 = tier2_verifier
        self._confidence_threshold = confidence_threshold

    def _should_escalate(self, tier1_result: VerificationResult) -> bool:
        return (
            tier1_result.label == VerificationLabel.NEUTRAL
            or tier1_result.confidence < self._confidence_threshold
        )

    def _escalate_one(
        self,
        claim: str,
        source_chunk: Chunk | SubChunk,
        tier1_result: VerificationResult,
    ) -> VerificationResult:
        if self._tier2 is None:
            return VerificationResult(
                label=VerificationLabel.NEUTRAL,
                confidence=tier1_result.confidence,
                method=tier1_result.method,
                inconclusive_reason="tier2_unavailable",
            )
        return self._tier2.verify(claim, source_chunk)

    def verify(self, claim: str, source_chunk: Chunk | SubChunk) -> VerificationResult:
        tier1_result = self._tier1.verify(claim, source_chunk)
        if not self._should_escalate(tier1_result):
            return tier1_result
        return self._escalate_one(claim, source_chunk, tier1_result)

    def verify_batch(
        self, pairs: Sequence[tuple[str, Chunk | SubChunk]]
    ) -> list[VerificationResult]:
        if not pairs:
            return []
        tier1_results = self._tier1.verify_batch(pairs)
        final_results: list[VerificationResult] = []
        for (claim, chunk), t1 in zip(pairs, tier1_results, strict=True):
            if not self._should_escalate(t1):
                final_results.append(t1)
            else:
                final_results.append(self._escalate_one(claim, chunk, t1))
        return final_results
