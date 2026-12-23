from contracts_rag.core.corpus import CorpusStore, RetrievalFilter
from contracts_rag.core.models import Chunk, DocumentType, SubChunk
from contracts_rag.extractors.regex_extractor import RegexStructureExtractor
from contracts_rag.indexing.combined_indexer import CombinedIndexer
from contracts_rag.indexing.lexical_index import BM25LexicalIndex
from contracts_rag.indexing.tfidf_vector_index import TfidfVectorIndex
from contracts_rag.retrieval.hybrid_retriever import RRFHybridRetriever
from contracts_rag.retrieval.overlap_reranker import NaiveOverlapReranker


def test_corpus_deduplicates_by_raw_text_hash(bo_contract):
    corpus = CorpusStore()
    doc1, added1 = corpus.add_document(bo_contract)
    # Re-extract identical text (generates a fresh UUID, same SHA-256 hash)
    duplicate = RegexStructureExtractor().extract(
        raw_text=bo_contract.raw_text,
        jurisdiction="BO",
        document_type=DocumentType.CONTRATO,
        title="duplicate",
        source="test",
    )
    doc2, added2 = corpus.add_document(duplicate)
    assert added1 is True
    assert added2 is False
    assert doc1.document_id == doc2.document_id
    assert len(corpus.documents) == 1


def test_bm25_normalizes_spanish_accents(all_leaf_units):
    index = BM25LexicalIndex()
    index.index(all_leaf_units)
    hits = index.search("articulo 1538 publicidad derechos reales", top_k=5)
    assert any(isinstance(u, Chunk) and u.label.startswith("Artículo 1538") for u, _ in hits)


def test_metadata_filter_isolates_jurisdictions(bo_contract, es_contract, bo_civil_code):
    corpus = CorpusStore()
    for doc in (bo_contract, es_contract, bo_civil_code):
        corpus.add_document(doc)

    indexer = CombinedIndexer(TfidfVectorIndex(), BM25LexicalIndex())
    indexer.index(corpus.all_leaf_units())
    retriever = RRFHybridRetriever(indexer.vector_index, indexer.lexical_index, NaiveOverlapReranker())

    bo_only_ids = corpus.filter_unit_ids(
        RetrievalFilter(jurisdiction="BO", document_type=DocumentType.CONTRATO)
    )
    results = retriever.retrieve("precio y forma de pago", top_k_final=5, allowed_unit_ids=bo_only_ids)
    assert len(results) > 0
    for r in results:
        parent = corpus.get_parent_chunk(r.unit)
        assert parent.document_id == bo_contract.document_id
    assert any(corpus.get_parent_chunk(r.unit).label.startswith("QUINTA") for r in results)


def test_parent_chunk_expansion_from_subchunk(es_contract):
    corpus = CorpusStore()
    corpus.add_document(es_contract)
    sub_units = [u for u in corpus.all_leaf_units() if isinstance(u, SubChunk)]
    assert len(sub_units) > 0
    parent = corpus.get_parent_chunk(sub_units[0])
    assert isinstance(parent, Chunk)
    assert parent.chunk_id == sub_units[0].parent_chunk_id


def test_cross_reference_resolution_within_contract_and_code(bo_contract, es_contract, bo_civil_code):
    corpus = CorpusStore()
    for doc in (bo_contract, es_contract, bo_civil_code):
        corpus.add_document(doc)

    # BO contract SEXTA references "cláusula quinta"
    sexta_bo = next(c for c in bo_contract.all_chunks() if c.label.startswith("SEXTA"))
    resolved_bo = corpus.resolve_cross_references(sexta_bo)
    assert any(c.label.startswith("QUINTA") for c in resolved_bo)

    # ES contract PRIMERA references "Expositivo I"
    primera_es = next(c for c in es_contract.all_chunks() if c.label.startswith("PRIMERA"))
    resolved_es = corpus.resolve_cross_references(primera_es)
    assert any(c.label.startswith("I.") for c in resolved_es)

    # Civil Code Art. 599 references "artículo 597"
    art_599 = next(c for c in bo_civil_code.all_chunks() if c.label.startswith("Artículo 599"))
    resolved_law = corpus.resolve_cross_references(art_599)
    assert any(c.label.startswith("Artículo 597") for c in resolved_law)
