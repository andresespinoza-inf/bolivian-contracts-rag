"""
Bolivian Contracts RAG — Vector (semantic) index with CPU-friendly multilingual defaults
and optional on-disk embedding cache.

Default model: `intfloat/multilingual-e5-small` (~118M params, ~470 MB).
  - Strong Spanish & cross-lingual recall while running smoothly on laptop CPUs
    (5–10x faster than `BAAI/bge-m3` on CPU).
  - Automatically applies E5's required `"passage: "` / `"query: "` prefixes when
    an E5 model is selected.
  - Larger models (`BAAI/bge-m3`, `intfloat/multilingual-e5-large`) remain a
    one-parameter swap via `model_name`.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from contracts_rag.core.corpus import unit_id, unit_text
from contracts_rag.core.models import Chunk, SubChunk

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"


def _corpus_fingerprint(model_name: str, texts: list[str]) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for text in texts:
        h.update(b"\x00")
        h.update(text.encode("utf-8"))
    return h.hexdigest()


class VectorIndex(ABC):
    @abstractmethod
    def index(self, leaf_units: list[Chunk | SubChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int,
        allowed_unit_ids: set[str] | None = None,
    ) -> list[tuple[Chunk | SubChunk, float]]:
        """Returns (unit, cosine_similarity) pairs, highest score first."""
        raise NotImplementedError


class SentenceTransformerVectorIndex(VectorIndex):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: str | Path | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerVectorIndex requires sentence-transformers. "
                "Install with: pip install -e '.[models]'"
            ) from exc

        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._is_e5 = "e5" in model_name.lower()
        self._model = SentenceTransformer(model_name)
        self._units: list[Chunk | SubChunk] = []
        self._embeddings: Any = None  # numpy ndarray, shape (n_units, dim)

    def _format_passage(self, text: str) -> str:
        return f"passage: {text}" if self._is_e5 else text

    def _format_query(self, query: str) -> str:
        return f"query: {query}" if self._is_e5 else query

    def index(self, leaf_units: list[Chunk | SubChunk]) -> None:
        import numpy as np

        self._units = list(leaf_units)
        if not self._units:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            return

        raw_texts = [unit_text(unit) for unit in self._units]
        fingerprint = _corpus_fingerprint(self.model_name, raw_texts)

        if self.cache_dir is not None:
            cached = self._try_load_cache(fingerprint)
            if cached is not None and cached.shape[0] == len(self._units):
                self._embeddings = cached
                return

        encoded_inputs = [self._format_passage(t) for t in raw_texts]
        self._embeddings = np.asarray(
            self._model.encode(encoded_inputs, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

        if self.cache_dir is not None:
            self._save_cache(fingerprint, self._embeddings)

    def search(
        self,
        query: str,
        top_k: int,
        allowed_unit_ids: set[str] | None = None,
    ) -> list[tuple[Chunk | SubChunk, float]]:
        import numpy as np

        if self._embeddings is None:
            raise RuntimeError("SentenceTransformerVectorIndex.search() called before index()")
        if not self._units:
            return []

        query_vec = np.asarray(
            self._model.encode(
                [self._format_query(query)], normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )[0]
        # Embeddings are L2-normalized, so dot product == cosine similarity.
        scores = self._embeddings @ query_vec

        if allowed_unit_ids is not None:
            eligible_indices = [
                i for i, u in enumerate(self._units) if unit_id(u) in allowed_unit_ids
            ]
            if not eligible_indices:
                return []
            eligible_scores = scores[eligible_indices]
            order = np.argsort(-eligible_scores)[:top_k]
            return [(self._units[eligible_indices[i]], float(eligible_scores[i])) for i in order]

        ranked_idx = np.argsort(-scores)[:top_k]
        return [(self._units[int(i)], float(scores[int(i)])) for i in ranked_idx]

    def _cache_paths(self, fingerprint: str) -> tuple[Path, Path]:
        assert self.cache_dir is not None
        prefix = fingerprint[:16]
        return self.cache_dir / f"embeddings_{prefix}.npy", self.cache_dir / f"embeddings_{prefix}.json"

    def _try_load_cache(self, fingerprint: str):
        import numpy as np

        vec_path, meta_path = self._cache_paths(fingerprint)
        if not (vec_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") != fingerprint or meta.get("model_name") != self.model_name:
                return None
            return np.load(vec_path)
        except (OSError, ValueError):
            return None

    def _save_cache(self, fingerprint: str, embeddings) -> None:
        import numpy as np

        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vec_path, meta_path = self._cache_paths(fingerprint)
        np.save(vec_path, embeddings)
        meta_path.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "model_name": self.model_name,
                    "n_units": int(embeddings.shape[0]),
                    "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
