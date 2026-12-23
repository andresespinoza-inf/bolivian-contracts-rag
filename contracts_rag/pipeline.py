"""
Bolivian Contracts RAG — End-to-end verifiable RAG pipeline facade.

Orchestrates every layer behind clean defaults:
  StructureExtractor -> CorpusStore (dedupe + metadata filters + parent/cross-ref expansion)
  -> CombinedIndexer (VectorIndex + BM25LexicalIndex)
  -> RRFHybridRetriever (RRF + Reranker)
  -> LLMAnswerGenerator (optional, falls back to extractive mode without an API key)
  -> TwoTierEntailmentVerifier (Tier 1 NLI + optional Tier 2 LLM)
  -> HybridContradictionDetector (deterministic party check + topic-bounded verifier)
  -> VerifyingResponseAssembler
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from contracts_rag.analysis.party_consistency import PartyConsistencyReport, check_party_consistency
from contracts_rag.contradiction.detector import HybridContradictionDetector
from contracts_rag.contradiction.topic_grouper import KeywordTopicGrouper
from contracts_rag.core.contradiction import Contradiction
from contracts_rag.core.corpus import CorpusStore, RetrievalFilter
from contracts_rag.core.generation import AnswerResponse, GenerationMode
from contracts_rag.core.models import Chunk, Document, DocumentType, ExtractionConfidence, SplitReason
from contracts_rag.core.retrieval import RankedChunk
from contracts_rag.core.verification import EntailmentVerifier
from contracts_rag.extractors.regex_extractor import RegexStructureExtractor
from contracts_rag.generation.llm_answer_generator import (
    LLMAnswerGenerator,
    build_extractive_fallback,
)
from contracts_rag.generation.response_assembler import VerifyingResponseAssembler
from contracts_rag.indexing.combined_indexer import CombinedIndexer
from contracts_rag.indexing.lexical_index import BM25LexicalIndex
from contracts_rag.indexing.tfidf_vector_index import TfidfVectorIndex
from contracts_rag.indexing.vector_index import VectorIndex
from contracts_rag.ingestion.loader import load_text_from_path
from contracts_rag.retrieval.hybrid_retriever import RRFHybridRetriever
from contracts_rag.retrieval.overlap_reranker import NaiveOverlapReranker
from contracts_rag.retrieval.reranker import Reranker
from contracts_rag.verifiers.llm_verifier import LLMClient, LLMEntailmentVerifier
from contracts_rag.verifiers.two_tier_verifier import TwoTierEntailmentVerifier


@dataclass
class QueryOutcome:
    response: AnswerResponse
    retrieved_chunks: list[RankedChunk]


@dataclass
class ContractAuditReport:
    document_id: str
    document_title: str
    jurisdiction: str
    total_chunks: int
    total_leaf_units: int
    low_confidence_chunk_ids: list[str]
    forced_split_chunk_ids: list[str]
    cross_references_count: int
    party_consistency: PartyConsistencyReport
    contradictions: list[Contradiction] = field(default_factory=list)


class ContractsRAGPipeline:
    def __init__(
        self,
        *,
        vector_index: VectorIndex | None = None,
        reranker: Reranker | None = None,
        tier1_verifier: EntailmentVerifier | None = None,
        llm_client: LLMClient | None = None,
        stack_name: str = "classical",
        confidence_threshold: float = 0.6,
    ) -> None:
        self.stack_name = stack_name
        self.corpus = CorpusStore()
        self.extractor = RegexStructureExtractor()
        self.lexical_index = BM25LexicalIndex()
        self.vector_index = vector_index or TfidfVectorIndex()
        self.reranker = reranker if reranker is not None else NaiveOverlapReranker()
        self.indexer = CombinedIndexer(self.vector_index, self.lexical_index)
        self.retriever = RRFHybridRetriever(
            vector_index=self.vector_index,
            lexical_index=self.lexical_index,
            reranker=self.reranker,
        )
        self.llm_client = llm_client
        self.topic_grouper = KeywordTopicGrouper()
        self.assembler = VerifyingResponseAssembler()

        self._tier2_verifier = LLMEntailmentVerifier(llm_client) if llm_client is not None else None
        if tier1_verifier is not None:
            self.verifier: EntailmentVerifier | None = TwoTierEntailmentVerifier(
                tier1_verifier=tier1_verifier,
                tier2_verifier=self._tier2_verifier,
                confidence_threshold=confidence_threshold,
            )
        else:
            # If no Tier 1 NLI model is loaded (classical zero-download stack),
            # fall back to Tier 2 LLM verifier when an LLM client is available.
            self.verifier = self._tier2_verifier

        self.generator = (
            LLMAnswerGenerator(llm_client, corpus=self.corpus) if llm_client is not None else None
        )
        self._index_dirty = True

    @classmethod
    def create(
        cls,
        *,
        stack: str = "classical",
        llm_client: LLMClient | None = None,
        cache_dir: str | Path | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        nli_model: str | None = None,
    ) -> ContractsRAGPipeline:
        """
        Factory for either:
          - `stack="classical"` (zero downloads: TF-IDF + BM25 + token overlap)
          - `stack="neural"` (multilingual CPU-friendly HF models: E5-small + mMARCO + mDeBERTa-v3-xnli)
        """
        if stack == "neural":
            from contracts_rag.indexing.vector_index import (
                DEFAULT_MODEL_NAME as DEFAULT_EMB,
            )
            from contracts_rag.indexing.vector_index import (
                SentenceTransformerVectorIndex,
            )
            from contracts_rag.retrieval.reranker import (
                DEFAULT_MODEL_NAME as DEFAULT_RERANK,
            )
            from contracts_rag.retrieval.reranker import (
                CrossEncoderReranker,
            )
            from contracts_rag.verifiers.nli_verifier import (
                DEFAULT_MODEL_NAME as DEFAULT_NLI,
            )
            from contracts_rag.verifiers.nli_verifier import (
                NLIEntailmentVerifier,
            )

            return cls(
                vector_index=SentenceTransformerVectorIndex(
                    model_name=embedding_model or DEFAULT_EMB,
                    cache_dir=cache_dir,
                ),
                reranker=CrossEncoderReranker(model_name=reranker_model or DEFAULT_RERANK),
                tier1_verifier=NLIEntailmentVerifier(model_name=nli_model or DEFAULT_NLI),
                llm_client=llm_client,
                stack_name="neural",
            )

        if stack != "classical":
            raise ValueError(f"Unknown stack {stack!r}. Use 'classical' or 'neural'.")

        return cls(llm_client=llm_client, stack_name="classical")

    def add_document_text(
        self,
        *,
        raw_text: str,
        jurisdiction: str,
        document_type: DocumentType,
        title: str,
        source: str,
        effective_date: date | None = None,
    ) -> tuple[Document, bool]:
        doc = self.extractor.extract(
            raw_text=raw_text,
            jurisdiction=jurisdiction,
            document_type=document_type,
            title=title,
            source=source,
            effective_date=effective_date,
        )
        stored, added = self.corpus.add_document(doc)
        if added:
            self._index_dirty = True
        return stored, added

    def add_file(
        self,
        path: str | Path,
        *,
        jurisdiction: str,
        document_type: DocumentType,
        title: str | None = None,
        effective_date: date | None = None,
    ) -> tuple[Document, bool]:
        file_path = Path(path)
        raw_text = load_text_from_path(file_path)
        return self.add_document_text(
            raw_text=raw_text,
            jurisdiction=jurisdiction,
            document_type=document_type,
            title=title or file_path.name,
            source=str(file_path),
            effective_date=effective_date,
        )

    def ensure_indexed(self) -> None:
        if self._index_dirty:
            self.indexer.index(self.corpus.all_leaf_units())
            self._index_dirty = False

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        filters: RetrievalFilter | None = None,
        expand_cross_refs: bool = True,
        max_cross_refs: int = 2,
    ) -> list[RankedChunk]:
        self.ensure_indexed()
        allowed_ids = self.corpus.filter_unit_ids(filters)
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        ranked = self.retriever.retrieve(query, top_k_final=top_k, allowed_unit_ids=allowed_ids)
        # Attach parent chunk for Small-to-Big generation & UI highlighting.
        seen_parent_ids: set[str] = set()
        for item in ranked:
            parent = self.corpus.get_parent_chunk(item.unit)
            item.parent_chunk = parent
            seen_parent_ids.add(parent.chunk_id)

        if expand_cross_refs and max_cross_refs > 0:
            added_refs = 0
            for item in list(ranked):
                if added_refs >= max_cross_refs:
                    break
                assert item.parent_chunk is not None
                for target in self.corpus.resolve_cross_references(item.parent_chunk):
                    if target.chunk_id in seen_parent_ids:
                        continue
                    seen_parent_ids.add(target.chunk_id)
                    ranked.append(
                        RankedChunk(
                            unit=target,
                            final_rank=len(ranked) + 1,
                            final_score=0.0,
                            parent_chunk=target,
                            expanded_from_crossref=True,
                        )
                    )
                    added_refs += 1
                    if added_refs >= max_cross_refs:
                        break

        return ranked

    def query(
        self,
        question: str,
        *,
        mode: GenerationMode = GenerationMode.QA,
        top_k: int = 6,
        filters: RetrievalFilter | None = None,
        expand_cross_refs: bool = True,
        detect_contradictions: bool = True,
    ) -> QueryOutcome:
        ranked = self.retrieve(
            question,
            top_k=top_k,
            filters=filters,
            expand_cross_refs=expand_cross_refs,
        )

        # Collect parent chunks in scope for verification and contradiction checking.
        context_chunks: dict[str, Chunk] = {}
        for item in ranked:
            parent = item.parent_chunk or self.corpus.get_parent_chunk(item.unit)
            context_chunks[parent.chunk_id] = parent

        # Also make all corpus chunks resolvable if deterministic contradiction checks
        # reference another clause of an already-retrieved contract.
        all_chunks_by_id = {c.chunk_id: c for c in self.corpus.all_chunks()}

        llm_used = self.generator is not None
        if self.generator is not None:
            raw_answer = self.generator.generate(question, ranked, mode=mode)
        else:
            raw_answer = build_extractive_fallback(
                question, ranked, corpus=self.corpus, mode=mode
            )

        contradictions: list[Contradiction] = []
        if detect_contradictions and context_chunks:
            detector = HybridContradictionDetector(documents=self.corpus.documents)
            contradictions = detector.find_contradictions(
                chunks=list(context_chunks.values()),
                topic_grouper=self.topic_grouper,
                verifier=self.verifier if mode == GenerationMode.RISK_ANALYSIS else None,
            )

        doc_titles = {d.document_id: d.title for d in self.corpus.documents}
        doc_vigencia = {d.document_id: d.vigencia_no_verificada for d in self.corpus.documents}

        # Verification runs strictly against retrieved context_chunks (so citing an
        # unretrieved chunk is caught as invalid unless present in context_chunks).
        response = self.assembler.verify_and_assemble(
            query=question,
            raw_answer=raw_answer,
            chunks_by_id=context_chunks,
            verifier=self.verifier if llm_used else None,
            contradictions=contradictions,
            doc_titles_by_id=doc_titles,
            doc_vigencia_unverified_by_id=doc_vigencia,
            llm_used=llm_used,
        )
        # Ensure contradiction chunk labels are always populated.
        for c in response.contradictions_detected:
            if not c.chunk_a_label and c.chunk_a_id in all_chunks_by_id:
                c.chunk_a_label = all_chunks_by_id[c.chunk_a_id].label
            if not c.chunk_b_label and c.chunk_b_id in all_chunks_by_id:
                c.chunk_b_label = all_chunks_by_id[c.chunk_b_id].label

        return QueryOutcome(response=response, retrieved_chunks=ranked)

    def analyze_contract(
        self,
        document_id: str,
        *,
        run_verifier_contradictions: bool = True,
    ) -> ContractAuditReport:
        doc = self.corpus.get_document(document_id)
        if doc is None:
            raise KeyError(f"Document {document_id!r} not found.")

        chunks = doc.all_chunks()
        low_conf = [
            c.chunk_id for c in chunks if c.extraction_confidence == ExtractionConfidence.BAJA
        ]
        forced_splits = [
            c.chunk_id
            for c in chunks
            if any(s.split_reason == SplitReason.VENTANA_FORZADA for s in c.sub_chunks)
        ]
        total_refs = sum(len(c.references_to) for c in chunks)
        leaf_count = sum(len(c.leaf_units()) for c in chunks)

        party_report = check_party_consistency(doc)
        detector = HybridContradictionDetector(documents=self.corpus.documents)
        contradictions = detector.find_contradictions(
            chunks=chunks,
            topic_grouper=self.topic_grouper,
            verifier=self.verifier if run_verifier_contradictions else None,
        )

        return ContractAuditReport(
            document_id=doc.document_id,
            document_title=doc.title,
            jurisdiction=doc.jurisdiction,
            total_chunks=len(chunks),
            total_leaf_units=leaf_count,
            low_confidence_chunk_ids=low_conf,
            forced_split_chunk_ids=forced_splits,
            cross_references_count=total_refs,
            party_consistency=party_report,
            contradictions=contradictions,
        )
