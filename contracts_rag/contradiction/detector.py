"""
Bolivian Contracts RAG — HybridContradictionDetector (ADR Section 6).

Combines:
  1. Deterministic contract checks (`check_party_consistency`) -> `party_mismatch`
     contradictions with zero model cost and exact evidence chunk IDs.
  2. Topic-bounded pair verification via `EntailmentVerifier` (reusing the same
     two-tier verifier used for anti-hallucination checking).
  3. Explicit legal `resolution_hint` rules (hierarchy, temporality, consent review)
     — surfacing the legal criterion without automating the lawyer's decision.
"""

from __future__ import annotations

from contracts_rag.analysis.party_consistency import check_party_consistency
from contracts_rag.core.contradiction import (
    Contradiction,
    ContradictionDetector,
    ContradictionKind,
    TopicGrouper,
)
from contracts_rag.core.models import Chunk, Document, DocumentType
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)


def build_resolution_hint(doc_a: Document | None, doc_b: Document | None) -> str | None:
    """
    Deterministic legal criterion hint (ADR Section 6, layer 3):
      - Same contract -> review internal consistency / consent formation.
      - Contract vs. statute -> legal hierarchy (mandatory statutory rules prevail
        over contrary contractual clauses).
      - Two statutes with effective_date -> temporal criterion (lex posterior).
      - Statute with missing effective_date -> warn that validity is unverified.
    """
    if doc_a is None or doc_b is None:
        return None

    if doc_a.document_id == doc_b.document_id:
        if doc_a.document_type == DocumentType.CONTRATO:
            return (
                "Contradicción interna dentro del mismo contrato: revisar consistencia "
                "de cláusulas y formación del consentimiento con un abogado."
            )
        return "Posible tensión interna en la misma norma: verificar contexto sistemático."

    types = {doc_a.document_type, doc_b.document_type}
    norm_types = {DocumentType.LEY, DocumentType.NORMA_REGLAMENTARIA}

    if DocumentType.CONTRATO in types and (types & norm_types):
        vigencia_note = ""
        if doc_a.vigencia_no_verificada or doc_b.vigencia_no_verificada:
            vigencia_note = " (Nota: vigencia de la norma no verificada)."
        return (
            "Criterio de jerarquía normativa: verificar si la norma legal es de orden "
            "público/imperativa frente a lo pactado en el contrato" + vigencia_note
        )

    if doc_a.document_type in norm_types and doc_b.document_type in norm_types:
        if doc_a.effective_date and doc_b.effective_date:
            if doc_a.effective_date != doc_b.effective_date:
                newer = doc_a if doc_a.effective_date > doc_b.effective_date else doc_b
                assert newer.effective_date is not None
                return (
                    f"Criterio temporal (lex posterior): '{newer.title}' "
                    f"({newer.effective_date.isoformat()}) es posterior; verificar derogación "
                    "y criterio de especialidad."
                )
        return "Verificar vigencia, jerarquía y especialidad entre ambas normas."

    return "Contradicción entre documentos distintos: revisar ámbito de aplicación y jurisdicción."


class HybridContradictionDetector(ContradictionDetector):
    def __init__(
        self,
        documents: list[Document] | None = None,
        min_confidence: float = 0.65,
        max_pairs_per_topic: int = 12,
    ) -> None:
        self._docs_by_id: dict[str, Document] = {d.document_id: d for d in (documents or [])}
        self.min_confidence = min_confidence
        self.max_pairs_per_topic = max_pairs_per_topic

    def find_contradictions(
        self,
        chunks: list[Chunk],
        topic_grouper: TopicGrouper,
        verifier: EntailmentVerifier | None = None,
    ) -> list[Contradiction]:
        findings: list[Contradiction] = []
        seen_pairs: set[tuple[str, str]] = set()

        # 1. Deterministic contract checks (party consistency for every BO contract in scope).
        chunk_ids_in_scope = {c.chunk_id for c in chunks}
        for doc in self._docs_by_id.values():
            if doc.document_type != DocumentType.CONTRATO:
                continue
            report = check_party_consistency(doc)
            if report.status == "inconsistent" and len(report.evidence_chunk_ids) == 2:
                cid_a, cid_b = report.evidence_chunk_ids
                if cid_a in chunk_ids_in_scope or cid_b in chunk_ids_in_scope:
                    pair_key = (min(cid_a, cid_b), max(cid_a, cid_b))
                    seen_pairs.add(pair_key)
                    findings.append(
                        Contradiction(
                            chunk_a_id=cid_a,
                            chunk_b_id=cid_b,
                            topic="consentimiento_y_partes",
                            entailment_result=VerificationResult(
                                label=VerificationLabel.CONTRADICTION,
                                confidence=1.0,
                                method=VerificationMethod.DETERMINISTIC,
                                supporting_span=(
                                    f"Cláusula partes: {', '.join(report.names_in_parties_clause)} | "
                                    f"Cierre/firmas: {', '.join(report.names_in_closing)}"
                                ),
                                span_verified=True,
                            ),
                            resolution_hint=(
                                "Posible problema en la formación del consentimiento (revisar "
                                "Arts. 452, 473–482 y 549–559 del Código Civil). Alerta para "
                                "revisión jurídica, no declaración de nulidad."
                            ),
                            kind=ContradictionKind.PARTY_MISMATCH,
                            chunk_a_label=report.parties_clause_label,
                            chunk_b_label=report.closing_clause_label,
                            explanation=report.explanation,
                        )
                    )

        # 2. Topic-bounded NLI/LLM verification over candidate pairs.
        if verifier is None:
            return findings

        grouped = topic_grouper.group(chunks)
        for topic, topic_chunks in grouped.items():
            candidate_pairs = self._select_pairs(topic_chunks, seen_pairs)
            if not candidate_pairs:
                continue

            verify_inputs = [(a.full_text, b) for a, b in candidate_pairs]
            results = verifier.verify_batch(verify_inputs)

            for (chunk_a, chunk_b), result in zip(candidate_pairs, results, strict=True):
                if (
                    result.label == VerificationLabel.CONTRADICTION
                    and result.confidence >= self.min_confidence
                ):
                    pair_key = (min(chunk_a.chunk_id, chunk_b.chunk_id), max(chunk_a.chunk_id, chunk_b.chunk_id))
                    seen_pairs.add(pair_key)
                    doc_a = self._docs_by_id.get(chunk_a.document_id)
                    doc_b = self._docs_by_id.get(chunk_b.document_id)
                    findings.append(
                        Contradiction(
                            chunk_a_id=chunk_a.chunk_id,
                            chunk_b_id=chunk_b.chunk_id,
                            topic=topic,
                            entailment_result=result,
                            resolution_hint=build_resolution_hint(doc_a, doc_b),
                            kind=ContradictionKind.TEXTUAL_CONTRADICTION,
                            chunk_a_label=chunk_a.label,
                            chunk_b_label=chunk_b.label,
                            explanation=(
                                f"Contradicción textual detectada en el tema '{topic}' "
                                f"({result.method.value}, confianza {result.confidence:.2f})."
                            ),
                        )
                    )

        return findings

    def _select_pairs(
        self,
        topic_chunks: list[Chunk],
        seen_pairs: set[tuple[str, str]],
    ) -> list[tuple[Chunk, Chunk]]:
        """
        Bound candidate pairs cleanly:
          - Skip pairs of two articles from the SAME statute (a statute's own
            articles are rarely contradictory; comparing all of them explodes O(n^2)).
          - Skip pairs from different jurisdictions unless comparing two contracts.
          - Cap at `max_pairs_per_topic`.
        """
        pairs: list[tuple[Chunk, Chunk]] = []
        n = len(topic_chunks)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = topic_chunks[i], topic_chunks[j]
                pair_key = (min(a.chunk_id, b.chunk_id), max(a.chunk_id, b.chunk_id))
                if pair_key in seen_pairs:
                    continue

                doc_a = self._docs_by_id.get(a.document_id)
                doc_b = self._docs_by_id.get(b.document_id)
                if doc_a and doc_b:
                    # Do not compare law articles against each other within the same code.
                    if (
                        doc_a.document_id == doc_b.document_id
                        and doc_a.document_type in (DocumentType.LEY, DocumentType.NORMA_REGLAMENTARIA)
                    ):
                        continue
                    # Do not compare a statute from jurisdiction A with a contract from jurisdiction B.
                    if doc_a.jurisdiction != doc_b.jurisdiction and (
                        doc_a.document_type != DocumentType.CONTRATO
                        or doc_b.document_type != DocumentType.CONTRATO
                    ):
                        continue

                pairs.append((a, b))
                if len(pairs) >= self.max_pairs_per_topic:
                    return pairs
        return pairs
