"""
Bolivian Contracts RAG — CorpusStore (registry, deduplication, filtering, parent & cross-ref expansion).

Solves three production RAG responsibilities cleanly in one place:
  1. Deduplication via Document.raw_text_hash (defined in ADR 2.1).
  2. Metadata filtering (jurisdiction, document_type, document_ids) -> allowed leaf unit IDs
     so Bolivian and Spanish contracts do not pollute each other's retrieval results.
  3. Small-to-Big expansion: maps any retrieved SubChunk back to its parent Chunk
     (ADR 2.4) and resolves extracted `Chunk.references_to` ("cláusula quinta",
     "artículo 1538", "expositivo I") into actual linked Chunks.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from contracts_rag.core.models import Chunk, ChunkType, Document, DocumentType, SubChunk


def unit_id(unit: Chunk | SubChunk) -> str:
    return unit.chunk_id if isinstance(unit, Chunk) else unit.subchunk_id


def unit_text(unit: Chunk | SubChunk) -> str:
    return unit.full_text if isinstance(unit, Chunk) else unit.text


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip().lower()


@dataclass(frozen=True)
class UnitLocation:
    document: Document
    parent_chunk: Chunk
    sub_chunk: SubChunk | None = None

    @property
    def unit(self) -> Chunk | SubChunk:
        return self.sub_chunk if self.sub_chunk is not None else self.parent_chunk


@dataclass(frozen=True)
class RetrievalFilter:
    jurisdiction: str | None = None
    document_type: DocumentType | None = None
    document_ids: frozenset[str] | None = None

    def is_empty(self) -> bool:
        return (
            self.jurisdiction is None
            and self.document_type is None
            and not self.document_ids
        )


class CorpusStore:
    """In-memory document registry with deduplication, metadata filters, and legal graph links."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._hash_to_doc_id: dict[str, str] = {}
        self._chunks_by_id: dict[str, Chunk] = {}
        self._units_by_id: dict[str, UnitLocation] = {}

    def add_document(self, document: Document) -> tuple[Document, bool]:
        """
        Register a Document. Returns `(stored_document, added)`.
        If a document with the same `raw_text_hash` already exists, returns the
        existing document with `added=False` instead of duplicating chunks in the index.
        """
        existing_id = self._hash_to_doc_id.get(document.raw_text_hash)
        if existing_id is not None:
            return self._documents[existing_id], False

        self._documents[document.document_id] = document
        self._hash_to_doc_id[document.raw_text_hash] = document.document_id

        for chunk in document.all_chunks():
            self._chunks_by_id[chunk.chunk_id] = chunk
            if chunk.is_atomic:
                self._units_by_id[chunk.chunk_id] = UnitLocation(
                    document=document, parent_chunk=chunk, sub_chunk=None
                )
            else:
                for sub in chunk.sub_chunks:
                    self._units_by_id[sub.subchunk_id] = UnitLocation(
                        document=document, parent_chunk=chunk, sub_chunk=sub
                    )
        return document, True

    @property
    def documents(self) -> list[Document]:
        return list(self._documents.values())

    def get_document(self, document_id: str) -> Document | None:
        return self._documents.get(document_id)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks_by_id.get(chunk_id)

    def locate_unit(self, uid: str) -> UnitLocation | None:
        return self._units_by_id.get(uid)

    def get_parent_chunk(self, unit: Chunk | SubChunk) -> Chunk:
        if isinstance(unit, Chunk):
            return unit
        parent = self._chunks_by_id.get(unit.parent_chunk_id)
        if parent is None:
            raise KeyError(f"Parent chunk {unit.parent_chunk_id!r} not found in CorpusStore")
        return parent

    def all_leaf_units(self) -> list[Chunk | SubChunk]:
        return [loc.unit for loc in self._units_by_id.values()]

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks_by_id.values())

    def filter_unit_ids(self, filters: RetrievalFilter | None) -> set[str] | None:
        """Return matching leaf unit IDs, or None when no filter is active."""
        if filters is None or filters.is_empty():
            return None

        allowed: set[str] = set()
        for uid, loc in self._units_by_id.items():
            doc = loc.document
            if filters.jurisdiction and doc.jurisdiction.upper() != filters.jurisdiction.upper():
                continue
            if filters.document_type and doc.document_type != filters.document_type:
                continue
            if filters.document_ids and doc.document_id not in filters.document_ids:
                continue
            allowed.add(uid)
        return allowed

    def resolve_cross_references(self, chunk: Chunk) -> list[Chunk]:
        """
        Resolve `chunk.references_to` strings (e.g. 'cláusula quinta', 'expositivo I',
        'artículo 1538') to actual Chunk objects in the corpus:
          - Clause/recital references resolve within the same Document.
          - Article references resolve within the same Document first, then across
            `DocumentType.LEY` / `NORMA_REGLAMENTARIA` in the same jurisdiction.
        """
        source_doc = self._documents.get(chunk.document_id)
        if source_doc is None or not chunk.references_to:
            return []

        resolved: list[Chunk] = []
        seen_ids: set[str] = {chunk.chunk_id}

        for ref in chunk.references_to:
            norm_ref = _normalize_text(ref)

            # 1. Clause reference: "clausula quinta", "clausula segunda", etc.
            clause_match = re.match(r"^clausula\s+(.+)$", norm_ref)
            if clause_match:
                ordinal = clause_match.group(1).strip()
                target = self._find_by_prefix(
                    source_doc.all_chunks(), ChunkType.CLAUSULA, ordinal
                )
                if target and target.chunk_id not in seen_ids:
                    seen_ids.add(target.chunk_id)
                    resolved.append(target)
                continue

            # 2. Recital reference: "expositivo i", "expositivo ii"
            recital_match = re.match(r"^expositivo\s+([ivxlcdm]+)$", norm_ref)
            if recital_match:
                numeral = recital_match.group(1).strip()
                target = self._find_by_prefix(
                    source_doc.all_chunks(), ChunkType.ANTECEDENTE, numeral
                )
                if target and target.chunk_id not in seen_ids:
                    seen_ids.add(target.chunk_id)
                    resolved.append(target)
                continue

            # 3. Statutory article reference: "articulo 1538"
            art_match = re.match(r"^articulo\s+(\d+)", norm_ref)
            if art_match:
                art_num = art_match.group(1)
                candidate_docs = [source_doc] + [
                    d
                    for d in self._documents.values()
                    if d.document_id != source_doc.document_id
                    and d.jurisdiction.upper() == source_doc.jurisdiction.upper()
                    and d.document_type in (DocumentType.LEY, DocumentType.NORMA_REGLAMENTARIA)
                ]
                for cand_doc in candidate_docs:
                    target = self._find_article(cand_doc.all_chunks(), art_num)
                    if target and target.chunk_id not in seen_ids:
                        seen_ids.add(target.chunk_id)
                        resolved.append(target)
                        break

        return resolved

    @staticmethod
    def _find_by_prefix(chunks: list[Chunk], chunk_type: ChunkType, token: str) -> Chunk | None:
        pattern = re.compile(rf"^{re.escape(token)}\b")
        for c in chunks:
            if c.chunk_type != chunk_type:
                continue
            if pattern.match(_normalize_text(c.label)):
                return c
        return None

    @staticmethod
    def _find_article(chunks: list[Chunk], art_num: str) -> Chunk | None:
        pattern = re.compile(rf"^articulo\s+{re.escape(art_num)}(?:°|\b)")
        for c in chunks:
            if c.chunk_type != ChunkType.ARTICULO:
                continue
            if pattern.match(_normalize_text(c.label)):
                return c
        return None
