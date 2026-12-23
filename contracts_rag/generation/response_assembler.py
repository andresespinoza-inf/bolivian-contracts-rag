"""
Bolivian Contracts RAG — VerifyingResponseAssembler (ADR Sections 4, 7 & 8).

Takes untrusted `RawAnswer` proposed claims, verifies every claim against its
actual source `Chunk` via `EntailmentVerifier` (batched), and produces the
segmented `AnswerResponse` contract consumed by the API and frontend.

Core invariants enforced here:
  1. Never trust the LLM's citation — fabricated chunk IDs are explicitly caught
     and marked `no_verificado` (`inconclusive_reason="invalid_chunk_id"`).
  2. Never hide unverified or contradicted claims — every segment is returned
     with its explicit status (`verificado` / `no_verificado` / `contradiccion_detectada`).
  3. Surface extraction uncertainty (`extraction_confidence`) and unverified
     statutory validity (`vigencia_no_verificada`) on every segment.
"""

from __future__ import annotations

from contracts_rag.core.contradiction import Contradiction
from contracts_rag.core.generation import (
    AnswerResponse,
    AnswerSegment,
    GroundingSummary,
    RawAnswer,
    ResponseAssembler,
    VerificationStatus,
)
from contracts_rag.core.models import Chunk
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationResult,
)


def _label_to_status(label: VerificationLabel) -> VerificationStatus:
    if label == VerificationLabel.ENTAILMENT:
        return VerificationStatus.VERIFICADO
    if label == VerificationLabel.CONTRADICTION:
        return VerificationStatus.CONTRADICCION_DETECTADA
    return VerificationStatus.NO_VERIFICADO


class VerifyingResponseAssembler(ResponseAssembler):
    def verify_and_assemble(
        self,
        *,
        query: str,
        raw_answer: RawAnswer,
        chunks_by_id: dict[str, Chunk],
        verifier: EntailmentVerifier | None,
        contradictions: list[Contradiction],
        doc_titles_by_id: dict[str, str] | None = None,
        doc_vigencia_unverified_by_id: dict[str, bool] | None = None,
        llm_used: bool = True,
    ) -> AnswerResponse:
        """Run batched verification over all valid `(claim, source_chunk)` pairs, then assemble."""
        pairs: list[tuple[str, Chunk]] = []
        pair_indices: list[int] = []

        for idx, claim in enumerate(raw_answer.proposed_claims):
            if claim.source_chunk_id and claim.source_chunk_id in chunks_by_id and verifier is not None:
                pairs.append((claim.text, chunks_by_id[claim.source_chunk_id]))
                pair_indices.append(idx)

        verifications: list[VerificationResult | None] = [None] * len(raw_answer.proposed_claims)
        if pairs and verifier is not None:
            batch_results = verifier.verify_batch(pairs)
            for idx, res in zip(pair_indices, batch_results, strict=True):
                verifications[idx] = res

        return self.assemble(
            query=query,
            raw_answer=raw_answer,
            chunks_by_id=chunks_by_id,
            verifications=verifications,
            contradictions=contradictions,
            doc_titles_by_id=doc_titles_by_id,
            doc_vigencia_unverified_by_id=doc_vigencia_unverified_by_id,
            llm_used=llm_used,
        )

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
        doc_titles = doc_titles_by_id or {}
        doc_vigencia = doc_vigencia_unverified_by_id or {}
        segments: list[AnswerSegment] = []

        for claim, result in zip(raw_answer.proposed_claims, verifications, strict=True):
            cid = claim.source_chunk_id

            if cid is None:
                segments.append(
                    AnswerSegment(
                        text=claim.text,
                        verification_status=VerificationStatus.NO_VERIFICADO,
                        source_chunk_id=None,
                        inconclusive_reason="abstained" if raw_answer.abstained else "no_source_cited",
                        risk_category=claim.risk_category,
                    )
                )
                continue

            chunk = chunks_by_id.get(cid)
            if chunk is None:
                segments.append(
                    AnswerSegment(
                        text=claim.text,
                        verification_status=VerificationStatus.NO_VERIFICADO,
                        source_chunk_id=None,
                        inconclusive_reason="invalid_chunk_id",
                        risk_category=claim.risk_category,
                    )
                )
                continue

            doc_title = doc_titles.get(chunk.document_id)
            vigencia_flag = doc_vigencia.get(chunk.document_id, False)

            if result is None:
                segments.append(
                    AnswerSegment(
                        text=claim.text,
                        verification_status=VerificationStatus.NO_VERIFICADO,
                        source_chunk_id=chunk.chunk_id,
                        source_label=chunk.label,
                        source_document_title=doc_title,
                        inconclusive_reason="verifier_unavailable",
                        extraction_confidence=chunk.extraction_confidence,
                        vigencia_no_verificada=vigencia_flag,
                        risk_category=claim.risk_category,
                    )
                )
                continue

            status = _label_to_status(result.label)
            segments.append(
                AnswerSegment(
                    text=claim.text,
                    verification_status=status,
                    source_chunk_id=chunk.chunk_id,
                    source_label=chunk.label,
                    source_document_title=doc_title,
                    confidence=round(result.confidence, 4),
                    verification_method=result.method,
                    supporting_span=result.supporting_span,
                    span_verified=result.span_verified,
                    inconclusive_reason=result.inconclusive_reason,
                    extraction_confidence=chunk.extraction_confidence,
                    vigencia_no_verificada=vigencia_flag,
                    risk_category=claim.risk_category,
                )
            )

        verified_count = sum(
            1 for s in segments if s.verification_status == VerificationStatus.VERIFICADO
        )
        unverified_count = sum(
            1 for s in segments if s.verification_status == VerificationStatus.NO_VERIFICADO
        )
        contradicted_count = sum(
            1
            for s in segments
            if s.verification_status == VerificationStatus.CONTRADICCION_DETECTADA
        )
        total = len(segments)
        summary = GroundingSummary(
            total_segments=total,
            verified_count=verified_count,
            unverified_count=unverified_count,
            contradicted_count=contradicted_count,
            grounding_rate=round(verified_count / total, 4) if total else 0.0,
        )

        return AnswerResponse(
            query=query,
            mode=raw_answer.mode,
            answer_segments=segments,
            contradictions_detected=contradictions,
            summary=summary,
            abstained=raw_answer.abstained,
            llm_used=llm_used,
        )
