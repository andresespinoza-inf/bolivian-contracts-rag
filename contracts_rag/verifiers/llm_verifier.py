"""
Bolivian Contracts RAG — Tier 2 verifier: constrained LLM fallback (ADR Section 4).

Only invoked by TwoTierEntailmentVerifier when Tier 1 (NLI) returns
`neutral` or low confidence — this is deliberately the expensive,
rarely-used path.

Improvements over naive LLM-as-judge:
  - Three-way constrained response (`RESPALDA` / `CONTRADICE` / `NO_APLICA`).
  - Deterministic span grounding check: verifies that the `CITA:` returned by
    the LLM actually occurs in the source chunk (after whitespace/accent
    normalization). If the LLM claims support/contradiction with a fabricated
    quote, `span_verified=False` is flagged explicitly.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Protocol

from contracts_rag.core.corpus import unit_text
from contracts_rag.core.models import Chunk, SubChunk
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)

_PROMPT_TEMPLATE = """\
Fragmento fuente:
\"\"\"
{source_text}
\"\"\"

Afirmación a verificar:
\"\"\"
{claim}
\"\"\"

¿Cuál es la relación entre el fragmento fuente y la afirmación?
Responde en exactamente dos líneas, sin texto adicional:
RESPUESTA: RESPALDA, CONTRADICE o NO_APLICA
CITA: <copia literal del fragmento exacto del texto fuente que respalda o refuta la afirmación, \
o "ninguno" si RESPUESTA es NO_APLICA>
"""


class LLMClient(Protocol):
    """Anything that turns a prompt string into a completion string."""

    def __call__(self, prompt: str) -> str: ...


def _norm_for_span_check(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    cleaned = stripped.strip().strip('"').strip("'").strip("«»").strip()
    return re.sub(r"\s+", " ", cleaned).lower()


def _is_span_in_source(span: str, source_text: str) -> bool:
    norm_span = _norm_for_span_check(span)
    if len(norm_span) < 4:
        return False
    norm_source = _norm_for_span_check(source_text)
    if norm_span in norm_source:
        return True
    # Allow ellipsis-trimmed quotes ("inicio ... fin") by checking each non-trivial part.
    parts = [p.strip() for p in re.split(r"\.\.\.|…", norm_span) if len(p.strip()) >= 6]
    if parts and all(part in norm_source for part in parts):
        return True
    return False


class LLMEntailmentVerifier(EntailmentVerifier):
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def verify(self, claim: str, source_chunk: Chunk | SubChunk) -> VerificationResult:
        source_text = unit_text(source_chunk)
        prompt = _PROMPT_TEMPLATE.format(source_text=source_text, claim=claim)
        raw_response = self._llm_client(prompt)
        return self._parse_response(raw_response, source_text=source_text)

    _LABEL_MAP = {
        "RESPALDA": VerificationLabel.ENTAILMENT,
        "CONTRADICE": VerificationLabel.CONTRADICTION,
        "NO_APLICA": VerificationLabel.NEUTRAL,
    }

    @classmethod
    def _parse_response(
        cls, raw_response: str, source_text: str | None = None
    ) -> VerificationResult:
        answer_match = re.search(
            r"RESPUESTA:\s*(RESPALDA|CONTRADICE|NO_APLICA)", raw_response, re.IGNORECASE
        )
        quote_match = re.search(r"CITA:\s*(.+)", raw_response, re.IGNORECASE)

        if not answer_match:
            return VerificationResult(
                label=VerificationLabel.NEUTRAL,
                confidence=0.0,
                method=VerificationMethod.LLM_FALLBACK,
                inconclusive_reason="unparseable_llm_response",
            )

        label = cls._LABEL_MAP[answer_match.group(1).strip().upper()]
        quote = quote_match.group(1).strip().strip('"').strip("«»").strip() if quote_match else None
        if quote and quote.lower() in ("ninguno", "ninguna", "none", "n/a", "-"):
            quote = None

        span_verified: bool | None = None
        if quote is not None and source_text is not None:
            span_verified = _is_span_in_source(quote, source_text)

        confidence = 0.85 if span_verified is True else 0.75
        if label == VerificationLabel.NEUTRAL:
            confidence = 0.75

        return VerificationResult(
            label=label,
            confidence=confidence,
            method=VerificationMethod.LLM_FALLBACK,
            supporting_span=quote,
            span_verified=span_verified,
        )
