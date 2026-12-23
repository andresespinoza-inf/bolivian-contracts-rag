from datetime import date

from contracts_rag.contradiction.detector import HybridContradictionDetector, build_resolution_hint
from contracts_rag.contradiction.topic_grouper import KeywordTopicGrouper
from contracts_rag.core.contradiction import ContradictionKind
from contracts_rag.core.models import Document, DocumentType
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)


class _AlwaysContradictVerifier(EntailmentVerifier):
    def verify(self, claim, source_chunk):
        return VerificationResult(
            label=VerificationLabel.CONTRADICTION,
            confidence=0.9,
            method=VerificationMethod.NLI,
        )


def test_topic_grouper_groups_bo_contract_clauses_by_legal_matter(bo_contract):
    grouper = KeywordTopicGrouper()
    groups = grouper.group(bo_contract.all_chunks())
    assert "consentimiento_y_partes" in groups
    assert "precio_y_pago" in groups
    assert len(groups["consentimiento_y_partes"]) >= 2


def test_contradiction_detector_integrates_flagship_party_mismatch(bo_contract):
    detector = HybridContradictionDetector(documents=[bo_contract])
    findings = detector.find_contradictions(
        chunks=bo_contract.all_chunks(),
        topic_grouper=KeywordTopicGrouper(),
        verifier=None,
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.kind == ContradictionKind.PARTY_MISMATCH
    assert finding.entailment_result.method == VerificationMethod.DETERMINISTIC
    assert finding.resolution_hint and "473" in finding.resolution_hint


def test_contradiction_detector_combines_deterministic_and_verifier_findings(
    bo_contract, bo_civil_code
):
    preamble = next(
        c for c in bo_contract.all_chunks() if c.label.startswith("CONTRATO DE COMPRAVENTA")
    )
    art_1538 = next(c for c in bo_civil_code.all_chunks() if c.label.startswith("Artículo 1538"))
    detector = HybridContradictionDetector(documents=[bo_contract, bo_civil_code])
    findings = detector.find_contradictions(
        chunks=[preamble, art_1538],
        topic_grouper=KeywordTopicGrouper(),
        verifier=_AlwaysContradictVerifier(),
    )
    assert any(f.kind == ContradictionKind.TEXTUAL_CONTRADICTION for f in findings)
    textual = next(f for f in findings if f.kind == ContradictionKind.TEXTUAL_CONTRADICTION)
    assert textual.resolution_hint and "jerarquía" in textual.resolution_hint.lower()


def test_resolution_hint_applies_lex_posterior_between_statutes():
    old_law = Document("BO", DocumentType.LEY, "Ley Vieja", "s", "t", effective_date=date(1976, 4, 2))
    new_law = Document("BO", DocumentType.LEY, "Ley Nueva", "s", "t", effective_date=date(2020, 1, 1))
    hint = build_resolution_hint(old_law, new_law)
    assert hint is not None
    assert "Ley Nueva" in hint
    assert "lex posterior" in hint
