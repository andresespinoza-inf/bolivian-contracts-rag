"""
Bolivian Contracts RAG — KeywordTopicGrouper (config-driven, zero-model topic grouper).

Loads topic definitions from `configs/topics.yaml` (data, not code) and groups
chunks using accent-normalized keyword matching. A chunk may belong to multiple
topics if it regulates multiple legal matters (e.g. price and default).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

from contracts_rag.core.contradiction import TopicGrouper
from contracts_rag.core.models import Chunk

DEFAULT_TOPICS_PATH = Path(__file__).resolve().parent.parent / "configs" / "topics.yaml"


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped).lower()


class KeywordTopicGrouper(TopicGrouper):
    def __init__(
        self,
        topics: dict[str, list[str]] | None = None,
        config_path: str | Path = DEFAULT_TOPICS_PATH,
    ) -> None:
        if topics is not None:
            raw_topics = topics
        else:
            raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            raw_topics = {
                name: list(spec.get("keywords", []))
                for name, spec in (raw.get("topics") or {}).items()
            }

        self._compiled: dict[str, list[re.Pattern[str]]] = {
            topic: [
                re.compile(rf"\b{re.escape(_normalize(kw))}\b")
                for kw in keywords
                if kw.strip()
            ]
            for topic, keywords in raw_topics.items()
        }

    def group(self, chunks: list[Chunk]) -> dict[str, list[Chunk]]:
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            norm_text = _normalize(chunk.full_text)
            for topic, patterns in self._compiled.items():
                if any(p.search(norm_text) for p in patterns):
                    grouped.setdefault(topic, []).append(chunk)
        # Only keep topics that have at least 2 chunks to compare.
        return {topic: items for topic, items in grouped.items() if len(items) >= 2}
