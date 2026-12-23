"""
Bolivian Contracts RAG — FastAPI backend serving the verifiable RAG API and source-highlighting UI.

Run locally:
    pip install -e ".[api]"
    GROQ_API_KEY=... uvicorn contracts_rag.api.app:app --reload
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from contracts_rag.api.schemas import (
    AnswerSegmentOut,
    ChunkView,
    ContractAuditOut,
    ContradictionOut,
    DocumentDetail,
    DocumentSummary,
    GroundingSummaryOut,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    PartyConsistencyOut,
    QueryRequest,
    QueryResponse,
    RetrievedChunkOut,
)
from contracts_rag.core.contradiction import Contradiction
from contracts_rag.core.corpus import RetrievalFilter, unit_text
from contracts_rag.core.models import Document, DocumentType
from contracts_rag.extractors.regex_extractor import ConfigNotFoundError
from contracts_rag.ingestion.loader import UnsupportedFileError, extract_text_from_bytes
from contracts_rag.llm.openai_compatible import OpenAICompatibleClient
from contracts_rag.pipeline import ContractsRAGPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"
WEB_INDEX = REPO_ROOT / "web" / "index.html"


def _doc_summary(doc: Document) -> DocumentSummary:
    chunks = doc.all_chunks()
    return DocumentSummary(
        document_id=doc.document_id,
        title=doc.title,
        jurisdiction=doc.jurisdiction,
        document_type=doc.document_type.value,
        chunks_count=len(chunks),
        leaf_units_count=sum(len(c.leaf_units()) for c in chunks),
        vigencia_no_verificada=doc.vigencia_no_verificada,
        effective_date=doc.effective_date,
    )


def _contradiction_out(c: Contradiction) -> ContradictionOut:
    return ContradictionOut(
        chunk_a_id=c.chunk_a_id,
        chunk_b_id=c.chunk_b_id,
        chunk_a_label=c.chunk_a_label,
        chunk_b_label=c.chunk_b_label,
        topic=c.topic,
        kind=c.kind.value,
        confidence=round(c.entailment_result.confidence, 4),
        method=c.entailment_result.method.value,
        supporting_span=c.entailment_result.supporting_span,
        resolution_hint=c.resolution_hint,
        explanation=c.explanation,
    )


def _load_default_demo_corpus(pipeline: ContractsRAGPipeline) -> None:
    fixtures = [
        (
            DATA_DIR / "synthetic/contrato_bo_sintetico.txt",
            "BO",
            DocumentType.CONTRATO,
            "Contrato de Compraventa — Bolivia (sintético)",
            None,
        ),
        (
            DATA_DIR / "synthetic/contrato_es_sintetico.txt",
            "ES",
            DocumentType.CONTRATO,
            "Contrato de Compraventa — España (sintético)",
            None,
        ),
        (
            DATA_DIR / "legal/codigo_civil_bo_extracto.txt",
            "BO",
            DocumentType.LEY,
            "Código Civil Boliviano (extracto compraventa)",
            date(1976, 4, 2),
        ),
    ]
    for path, jur, dtype, title, eff_date in fixtures:
        if path.exists():
            pipeline.add_file(
                path,
                jurisdiction=jur,
                document_type=dtype,
                title=title,
                effective_date=eff_date,
            )
    pipeline.ensure_indexed()


def _build_default_pipeline() -> ContractsRAGPipeline:
    llm_client = OpenAICompatibleClient.from_env()
    stack = os.getenv("RAG_STACK", "classical").strip().lower()
    cache_dir = os.getenv("RAG_CACHE_DIR", str(REPO_ROOT / ".cache/index"))
    pipeline = ContractsRAGPipeline.create(
        stack=stack, llm_client=llm_client, cache_dir=cache_dir
    )
    _load_default_demo_corpus(pipeline)
    return pipeline


def create_app(
    pipeline: ContractsRAGPipeline | None = None,
    *,
    load_demo_corpus: bool = True,
) -> FastAPI:
    rag = pipeline if pipeline is not None else _build_default_pipeline()
    if pipeline is not None and load_demo_corpus and not rag.corpus.documents:
        _load_default_demo_corpus(rag)

    app = FastAPI(
        title="Bolivian Contracts RAG",
        version="0.2.0",
        description="Structure-aware, verifiable RAG for multi-jurisdiction contracts and civil-code norms.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.pipeline = rag

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        if not WEB_INDEX.exists():
            return HTMLResponse("<h1>Bolivian Contracts RAG API</h1><p>Open /docs for Swagger UI.</p>")
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        llm = rag.llm_client
        return HealthResponse(
            status="ok",
            stack=rag.stack_name,
            llm_configured=llm is not None,
            llm_provider=getattr(llm, "provider_name", "custom") if llm is not None else None,
            llm_model=getattr(llm, "model", None) if llm is not None else None,
            documents_count=len(rag.corpus.documents),
            leaf_units_count=len(rag.corpus.all_leaf_units()),
        )

    @app.get("/api/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return [_doc_summary(doc) for doc in rag.corpus.documents]

    @app.get("/api/documents/{document_id}", response_model=DocumentDetail)
    def get_document(document_id: str) -> DocumentDetail:
        doc = rag.corpus.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        summary = _doc_summary(doc)
        return DocumentDetail(
            **summary.model_dump(),
            chunks=[
                ChunkView(
                    chunk_id=c.chunk_id,
                    label=c.label,
                    chunk_type=c.chunk_type.value,
                    order=c.order,
                    full_text=c.full_text,
                    extraction_confidence=c.extraction_confidence.value,
                    references_to=c.references_to,
                    is_atomic=c.is_atomic,
                    sub_chunks_count=len(c.sub_chunks),
                )
                for c in doc.all_chunks()
            ],
        )

    @app.post("/api/documents/ingest", response_model=IngestResponse)
    def ingest_text(req: IngestTextRequest) -> IngestResponse:
        try:
            doc, added = rag.add_document_text(
                raw_text=req.raw_text,
                jurisdiction=req.jurisdiction.upper(),
                document_type=req.document_type,
                title=req.title,
                source="api:text",
                effective_date=req.effective_date,
            )
            rag.ensure_indexed()
        except ConfigNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            document=_doc_summary(doc),
            added=added,
            message="Documento indexado." if added else "Documento duplicado (ya existe por hash SHA-256).",
        )

    @app.post("/api/documents/upload", response_model=IngestResponse)
    async def upload_file(
        file: Annotated[UploadFile, File(...)],
        jurisdiction: Annotated[str, Form()] = "BO",
        document_type: Annotated[DocumentType, Form()] = DocumentType.CONTRATO,
        title: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        data = await file.read()
        filename = file.filename or "upload.txt"
        try:
            raw_text = extract_text_from_bytes(data, filename)
            doc, added = rag.add_document_text(
                raw_text=raw_text,
                jurisdiction=jurisdiction.upper(),
                document_type=document_type,
                title=title or filename,
                source=f"api:upload:{filename}",
            )
            rag.ensure_indexed()
        except (UnsupportedFileError, ConfigNotFoundError, ValueError, ImportError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            document=_doc_summary(doc),
            added=added,
            message="Archivo indexado." if added else "Archivo duplicado (ya existe por hash SHA-256).",
        )

    @app.post("/api/query", response_model=QueryResponse)
    def query_rag(req: QueryRequest) -> QueryResponse:
        filters = RetrievalFilter(
            jurisdiction=req.jurisdiction.upper() if req.jurisdiction else None,
            document_type=req.document_type,
            document_ids=frozenset(req.document_ids) if req.document_ids else None,
        )
        outcome = rag.query(
            req.question,
            mode=req.mode,
            top_k=req.top_k,
            filters=filters if not filters.is_empty() else None,
            expand_cross_refs=req.expand_cross_refs,
        )
        resp = outcome.response
        doc_titles = {d.document_id: d.title for d in rag.corpus.documents}

        retrieved_out: list[RetrievedChunkOut] = []
        for rc in outcome.retrieved_chunks:
            parent = rc.parent_chunk or rag.corpus.get_parent_chunk(rc.unit)
            snippet = re.sub(r"\s+", " ", unit_text(rc.unit)).strip()
            if len(snippet) > 220:
                snippet = snippet[:220].rsplit(" ", 1)[0] + "…"
            retrieved_out.append(
                RetrievedChunkOut(
                    chunk_id=parent.chunk_id,
                    document_id=parent.document_id,
                    document_title=doc_titles.get(parent.document_id, ""),
                    label=parent.label,
                    chunk_type=parent.chunk_type.value,
                    final_rank=rc.final_rank,
                    final_score=round(rc.final_score, 4),
                    bm25_rank=rc.bm25_rank,
                    vector_rank=rc.vector_rank,
                    rrf_score=round(rc.rrf_score, 5) if rc.rrf_score is not None else None,
                    rerank_score=round(rc.rerank_score, 4) if rc.rerank_score is not None else None,
                    expanded_from_crossref=rc.expanded_from_crossref,
                    snippet=snippet,
                )
            )

        return QueryResponse(
            query=resp.query,
            mode=resp.mode.value,
            abstained=resp.abstained,
            llm_used=resp.llm_used,
            summary=GroundingSummaryOut(
                total_segments=resp.summary.total_segments,
                verified_count=resp.summary.verified_count,
                unverified_count=resp.summary.unverified_count,
                contradicted_count=resp.summary.contradicted_count,
                grounding_rate=resp.summary.grounding_rate,
            ),
            answer_segments=[
                AnswerSegmentOut(
                    text=s.text,
                    verification_status=s.verification_status.value,
                    source_chunk_id=s.source_chunk_id,
                    source_label=s.source_label,
                    source_document_title=s.source_document_title,
                    confidence=s.confidence,
                    verification_method=s.verification_method.value if s.verification_method else None,
                    supporting_span=s.supporting_span,
                    span_verified=s.span_verified,
                    inconclusive_reason=s.inconclusive_reason,
                    extraction_confidence=(
                        s.extraction_confidence.value if s.extraction_confidence else None
                    ),
                    vigencia_no_verificada=s.vigencia_no_verificada,
                    risk_category=s.risk_category,
                )
                for s in resp.answer_segments
            ],
            contradictions_detected=[_contradiction_out(c) for c in resp.contradictions_detected],
            retrieved_chunks=retrieved_out,
        )

    @app.post("/api/analyze/{document_id}", response_model=ContractAuditOut)
    def analyze_contract(document_id: str) -> ContractAuditOut:
        try:
            report = rag.analyze_contract(document_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        pc = report.party_consistency
        return ContractAuditOut(
            document_id=report.document_id,
            document_title=report.document_title,
            jurisdiction=report.jurisdiction,
            total_chunks=report.total_chunks,
            total_leaf_units=report.total_leaf_units,
            low_confidence_chunk_ids=report.low_confidence_chunk_ids,
            forced_split_chunk_ids=report.forced_split_chunk_ids,
            cross_references_count=report.cross_references_count,
            party_consistency=PartyConsistencyOut(
                status=pc.status,
                explanation=pc.explanation,
                parties_clause_label=pc.parties_clause_label,
                closing_clause_label=pc.closing_clause_label,
                names_in_parties_clause=pc.names_in_parties_clause,
                names_in_closing=pc.names_in_closing,
                only_in_parties_clause=pc.only_in_parties_clause,
                only_in_closing=pc.only_in_closing,
                evidence_chunk_ids=pc.evidence_chunk_ids,
            ),
            contradictions=[_contradiction_out(c) for c in report.contradictions],
        )

    return app


def run_server() -> None:
    import uvicorn

    uvicorn.run(
        "contracts_rag.api.app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )


app = create_app()
