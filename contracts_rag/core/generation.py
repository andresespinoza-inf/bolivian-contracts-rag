"""
Bolivian Contracts RAG — Answer generation & response assembly contracts (ADR Sections 7 & 8).

Separates proposal from certification:
  - `AnswerGenerator.generate()` produces a `RawAnswer` containing atomic
    claims and LLM-proposed `source_chunk_id`s (UNTRUSTED).
  - `ResponseAssembler.assemble()` verifies every proposed claim against its
    actual source chunk via `EntailmentVerifier` and produces the final
    segmented `AnswerResponse` for the API/UI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from contracts_rag.core.contradiction import Contradiction
from contracts_rag.core.models import Chunk, ExtractionConfidence
from contracts_rag.core.retrieval import RankedChunk
from contracts_rag.core.verification import VerificationMethod, VerificationResult


class GenerationMode(str, Enum):
    QA = "qa"
    RISK_ANALYSIS = "risk_analysis"


class VerificationStatus(str, Enum):
    VERIFICADO = "verificado"
    NO_VERIFICADO = "no_verificado"
    CONTRADICCION_DETECTADA = "contradiccion_detectada"


@dataclass
class ProposedClaim:
    """Single atomic statement proposed by the LLM before verification."""

    text: str
    source_chunk_id: str | None = None
    risk_category: str | None = None  # e.g. "consentimiento", "forma_registro", "objeto", "gravamenes"


@dataclass
class RawAnswer:
    """Untrusted generator output prior to entailment verification."""

    text: str
    proposed_claims: list[ProposedClaim] = field(default_factory=list)
    abstained: bool = False
    mode: GenerationMode = GenerationMode.QA

    @property
    def proposed_citations(self) -> list[tuple[str, str | None]]:
        return [(c.text, c.source_chunk_id) for c in self.proposed_claims]


@dataclass
class AnswerSegment:
    """Verified (or explicitly unverified) claim segment ready for UI highlighting (ADR Section 8)."""

    text: str
    verification_status: VerificationStatus
    source_chunk_id: str | None = None
    source_label: str | None = None
    source_document_title: str | None = None
    confidence: float | None = None
    verification_method: VerificationMethod | None = None
    supporting_span: str | None = None
    span_verified: bool | None = None
    inconclusive_reason: str | None = None
    extraction_confidence: ExtractionConfidence | None = None
    vigencia_no_verificada: bool = False
    risk_category: str | None = None


@dataclass
class GroundingSummary:
    total_segments: int
    verified_count: int
    unverified_count: int
    contradicted_count: int
    grounding_rate: float  # verified_count / total_segments (0.0 if empty)


@dataclass
class AnswerResponse:
    query: str
    mode: GenerationMode
    answer_segments: list[AnswerSegment]
    contradictions_detected: list[Contradiction] = field(default_factory=list)
    summary: GroundingSummary = field(
        default_factory=lambda: GroundingSummary(0, 0, 0, 0, 0.0)
    )
    abstained: bool = False
    llm_used: bool = True


class AnswerGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        query: str,
        ranked_chunks: list[RankedChunk],
        *,
        mode: GenerationMode = GenerationMode.QA,
    ) -> RawAnswer:
        raise NotImplementedError


class ResponseAssembler(ABC):
    @abstractmethod
    def assemble(
        self,
        query: str,
        raw_answer: RawAnswer,
        chunks_by_id: dict[str, Chunk],
        verifications: list[VerificationResult | None],
        contradictions: list[Contradiction],
        *,
        doc_titles_by_id: dict[str, str] | None = None,
        doc_vigencia_unverified_by_id: dict[str, bool] | None = None,
        llm_used: bool = True,
    ) -> AnswerResponse:
        raise NotImplementedError
