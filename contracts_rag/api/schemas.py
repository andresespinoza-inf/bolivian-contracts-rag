"""Pydantic v2 API contracts for Bolivian Contracts RAG (ADR Section 8)."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from contracts_rag.core.generation import GenerationMode
from contracts_rag.core.models import DocumentType


class HealthResponse(BaseModel):
    status: str = "ok"
    stack: str
    llm_configured: bool
    llm_provider: str | None = None
    llm_model: str | None = None
    documents_count: int
    leaf_units_count: int


class DocumentSummary(BaseModel):
    document_id: str
    title: str
    jurisdiction: str
    document_type: str
    chunks_count: int
    leaf_units_count: int
    vigencia_no_verificada: bool
    effective_date: date | None = None


class ChunkView(BaseModel):
    chunk_id: str
    label: str
    chunk_type: str
    order: int
    full_text: str
    extraction_confidence: str
    references_to: list[str]
    is_atomic: bool
    sub_chunks_count: int


class DocumentDetail(DocumentSummary):
    chunks: list[ChunkView]


class IngestTextRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    raw_text: str = Field(..., min_length=10)
    jurisdiction: str = Field(default="BO", pattern="^[A-Za-z]{2,4}$")
    document_type: DocumentType = DocumentType.CONTRATO
    effective_date: date | None = None


class IngestResponse(BaseModel):
    document: DocumentSummary
    added: bool
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: GenerationMode = GenerationMode.QA
    jurisdiction: str | None = None
    document_type: DocumentType | None = None
    document_ids: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=15)
    expand_cross_refs: bool = True


class AnswerSegmentOut(BaseModel):
    text: str
    verification_status: str
    source_chunk_id: str | None = None
    source_label: str | None = None
    source_document_title: str | None = None
    confidence: float | None = None
    verification_method: str | None = None
    supporting_span: str | None = None
    span_verified: bool | None = None
    inconclusive_reason: str | None = None
    extraction_confidence: str | None = None
    vigencia_no_verificada: bool = False
    risk_category: str | None = None


class ContradictionOut(BaseModel):
    chunk_a_id: str
    chunk_b_id: str
    chunk_a_label: str | None = None
    chunk_b_label: str | None = None
    topic: str
    kind: str
    confidence: float
    method: str
    supporting_span: str | None = None
    resolution_hint: str | None = None
    explanation: str | None = None


class GroundingSummaryOut(BaseModel):
    total_segments: int
    verified_count: int
    unverified_count: int
    contradicted_count: int
    grounding_rate: float


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    label: str
    chunk_type: str
    final_rank: int
    final_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    expanded_from_crossref: bool = False
    snippet: str


class QueryResponse(BaseModel):
    query: str
    mode: str
    abstained: bool
    llm_used: bool
    summary: GroundingSummaryOut
    answer_segments: list[AnswerSegmentOut]
    contradictions_detected: list[ContradictionOut]
    retrieved_chunks: list[RetrievedChunkOut]


class PartyConsistencyOut(BaseModel):
    status: str
    explanation: str
    parties_clause_label: str | None = None
    closing_clause_label: str | None = None
    names_in_parties_clause: list[str]
    names_in_closing: list[str]
    only_in_parties_clause: list[str]
    only_in_closing: list[str]
    evidence_chunk_ids: list[str]


class ContractAuditOut(BaseModel):
    document_id: str
    document_title: str
    jurisdiction: str
    total_chunks: int
    total_leaf_units: int
    low_confidence_chunk_ids: list[str]
    forced_split_chunk_ids: list[str]
    cross_references_count: int
    party_consistency: PartyConsistencyOut
    contradictions: list[ContradictionOut]
