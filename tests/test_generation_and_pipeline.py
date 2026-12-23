import json
from datetime import date

from contracts_rag.core.corpus import CorpusStore, RetrievalFilter
from contracts_rag.core.generation import GenerationMode, VerificationStatus
from contracts_rag.core.models import DocumentType
from contracts_rag.core.retrieval import RankedChunk
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)
from contracts_rag.generation.llm_answer_generator import LLMAnswerGenerator
from contracts_rag.generation.response_assembler import VerifyingResponseAssembler
from contracts_rag.pipeline import ContractsRAGPipeline


class _KeywordFakeVerifier(EntailmentVerifier):
    """Test double: entails if '46.000' appears in both claim and chunk, contradicts '99.000'."""

    def verify(self, claim, source_chunk):
        text = getattr(source_chunk, "full_text", None) or source_chunk.text
        if "99.000" in claim:
            return VerificationResult(VerificationLabel.CONTRADICTION, 0.92, VerificationMethod.NLI)
        if "46.000" in claim and "46.000" in text:
            return VerificationResult(VerificationLabel.ENTAILMENT, 0.96, VerificationMethod.NLI)
        return VerificationResult(VerificationLabel.NEUTRAL, 0.55, VerificationMethod.NLI)


def test_generator_and_assembler_verify_claims_and_catch_fake_chunk_ids(bo_contract):
    corpus = CorpusStore()
    corpus.add_document(bo_contract)
    quinta = next(c for c in bo_contract.all_chunks() if c.label.startswith("QUINTA"))
    ranked = [RankedChunk(unit=quinta, final_rank=1, final_score=1.0, parent_chunk=quinta)]

    fake_llm_output = json.dumps(
        {
            "abstained": False,
            "claims": [
                {"text": "El precio acordado es de Bs 46.000.", "source_ref": "C1"},
                {"text": "El precio acordado es de Bs 99.000.", "source_ref": "C1"},
                {"text": "Existe una penalidad de USD 5.000.", "source_ref": "C99"},
                {"text": "Recomendación general sin cita.", "source_ref": None},
            ],
        }
    )
    generator = LLMAnswerGenerator(lambda _: fake_llm_output, corpus=corpus)
    raw = generator.generate("¿Cuál es el precio?", ranked, mode=GenerationMode.QA)

    assembler = VerifyingResponseAssembler()
    response = assembler.verify_and_assemble(
        query="¿Cuál es el precio?",
        raw_answer=raw,
        chunks_by_id={quinta.chunk_id: quinta},
        verifier=_KeywordFakeVerifier(),
        contradictions=[],
        doc_titles_by_id={bo_contract.document_id: bo_contract.title},
    )

    statuses = [s.verification_status for s in response.answer_segments]
    assert statuses == [
        VerificationStatus.VERIFICADO,
        VerificationStatus.CONTRADICCION_DETECTADA,
        VerificationStatus.NO_VERIFICADO,
        VerificationStatus.NO_VERIFICADO,
    ]
    assert response.answer_segments[2].inconclusive_reason == "invalid_chunk_id"
    assert response.answer_segments[3].inconclusive_reason == "no_source_cited"
    assert response.summary.verified_count == 1
    assert response.summary.contradicted_count == 1
    assert response.summary.unverified_count == 2
    assert response.summary.grounding_rate == 0.25


def test_pipeline_end_to_end_works_with_and_without_llm(bo_contract, bo_civil_code):
    # 1. Without LLM -> extractive fallback + deterministic contradiction detection
    pipe_no_llm = ContractsRAGPipeline.create(stack="classical", llm_client=None)
    bo_doc, _ = pipe_no_llm.add_document_text(
        raw_text=bo_contract.raw_text,
        jurisdiction="BO",
        document_type=DocumentType.CONTRATO,
        title="BO Contract",
        source="test",
    )
    pipe_no_llm.add_document_text(
        raw_text=bo_civil_code.raw_text,
        jurisdiction="BO",
        document_type=DocumentType.LEY,
        title="Civil Code BO",
        source="test",
        effective_date=date(1976, 4, 2),
    )

    outcome = pipe_no_llm.query(
        "¿Quiénes firman el contrato y cuál es el precio?",
        mode=GenerationMode.RISK_ANALYSIS,
        filters=RetrievalFilter(jurisdiction="BO"),
    )
    assert outcome.response.llm_used is False
    assert len(outcome.response.answer_segments) >= 1
    assert len(outcome.retrieved_chunks) >= 1

    audit = pipe_no_llm.analyze_contract(bo_doc.document_id)
    assert audit.party_consistency.status == "inconsistent"
    assert len(audit.contradictions) == 1
