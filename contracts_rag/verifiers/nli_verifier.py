"""
Bolivian Contracts RAG — Tier 1 verifier: Multilingual NLI cross-encoder (ADR Section 4).

Default model: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
  - Trained on XNLI + multilingual NLI (including Spanish), unlike English-only
    `cross-encoder/nli-deberta-v3-base`.
  - Reads `model.config.id2label` dynamically instead of hardcoding logit index
    order, preventing silent label inversion when swapping Hugging Face NLI models.
  - Supports batched inference (`verify_batch`) for lower latency on CPU.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from contracts_rag.core.corpus import unit_text
from contracts_rag.core.models import Chunk, SubChunk
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)

DEFAULT_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

_FALLBACK_LABEL_ORDER = [
    VerificationLabel.CONTRADICTION,
    VerificationLabel.ENTAILMENT,
    VerificationLabel.NEUTRAL,
]


def _resolve_label_order(id2label: dict[int, str] | None) -> list[VerificationLabel]:
    """Map model logit indices to VerificationLabel using Hugging Face config metadata."""
    if not id2label:
        return list(_FALLBACK_LABEL_ORDER)

    mapping: dict[int, VerificationLabel] = {}
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        name = str(raw_name).strip().lower()
        if "entail" in name:
            mapping[idx] = VerificationLabel.ENTAILMENT
        elif "contra" in name:
            mapping[idx] = VerificationLabel.CONTRADICTION
        elif "neutr" in name:
            mapping[idx] = VerificationLabel.NEUTRAL

    if len(mapping) != 3:
        return list(_FALLBACK_LABEL_ORDER)
    return [mapping[i] for i in sorted(mapping)]


class NLIEntailmentVerifier(EntailmentVerifier):
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "NLIEntailmentVerifier requires sentence-transformers. "
                "Install with: pip install -e '.[models]'"
            ) from exc

        self.model_name = model_name
        # Some HF checkpoints (e.g. mDeBERTa-v3-xnli) are stored in float16, which
        # emulates slowly on x86 CPUs. Force float32 when running on CPU.
        model_kwargs = {} if torch.cuda.is_available() else {"dtype": torch.float32}
        self._model = CrossEncoder(model_name, model_kwargs=model_kwargs)
        id2label = getattr(getattr(self._model, "model", None), "config", None)
        self._label_order = _resolve_label_order(getattr(id2label, "id2label", None))

    def verify(self, claim: str, source_chunk: Chunk | SubChunk) -> VerificationResult:
        return self.verify_batch([(claim, source_chunk)])[0]

    def verify_batch(
        self, pairs: Sequence[tuple[str, Chunk | SubChunk]]
    ) -> list[VerificationResult]:
        if not pairs:
            return []
        # NLI convention: (premise, hypothesis) = (source_text, claim)
        model_inputs = [(unit_text(chunk), claim) for claim, chunk in pairs]
        raw_scores = self._model.predict(model_inputs)

        results: list[VerificationResult] = []
        for scores in raw_scores:
            probs = _softmax([float(s) for s in scores])
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            results.append(
                VerificationResult(
                    label=self._label_order[best_idx],
                    confidence=float(probs[best_idx]),
                    method=VerificationMethod.NLI,
                )
            )
        return results


def _softmax(scores: list[float]) -> list[float]:
    max_score = max(scores)
    exps = [math.exp(s - max_score) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
