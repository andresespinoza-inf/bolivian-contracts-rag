"""
Bolivian Contracts RAG — LLMAnswerGenerator (ADR Section 7).

Produces structured atomic claims paired with proposed `source_chunk_id`s
(`RawAnswer`). These citations are explicitly UNTRUSTED until verified by
`EntailmentVerifier` inside `VerifyingResponseAssembler`.

Key engineering choices:
  - Uses compact reference tags (`C1`, `C2`, ...) in the prompt and maps them
    back to real UUID `chunk_id`s to prevent UUID transcription typos.
  - Expands retrieved `SubChunk`s to their parent `Chunk` so the LLM never
    reasons over a clause severed from its exception or heading (ADR 2.4).
  - Supports two modes:
      * `QA`: strict grounded question answering with explicit abstention when
        the corpus does not contain the answer.
      * `RISK_ANALYSIS`: analyzes contract formation & enforceability risks
        (consentimiento, objeto, causa, forma/oponibilidad registral, gravámenes)
        strictly grounded in the provided chunks.
"""

from __future__ import annotations

import json
import re
from typing import Any

from contracts_rag.core.corpus import CorpusStore, unit_text
from contracts_rag.core.generation import (
    AnswerGenerator,
    GenerationMode,
    ProposedClaim,
    RawAnswer,
)
from contracts_rag.core.models import Chunk
from contracts_rag.core.retrieval import RankedChunk
from contracts_rag.verifiers.llm_verifier import LLMClient

_QA_SYSTEM_PROMPT = """\
Eres un asistente jurídico riguroso especializado en análisis de contratos y normativa civil.
REGLAS ESTRICTAS:
1. Responde ÚNICAMENTE con información que conste literalmente en los fragmentos proporcionados.
2. Divide tu respuesta en afirmaciones atómicas claras y verificables (una idea concreta por afirmación).
3. Cada afirmación DEBE citar exactamente un `source_ref` (por ejemplo "C1", "C2") del fragmento que la respalda, o `null` si no existe respaldo directo.
4. Si la información necesaria NO aparece en los fragmentos, establece `"abstained": true` y devuelve una única afirmación explicando brevemente que los documentos proporcionados no contienen esa información (con `"source_ref": null`).
5. Nunca inventes artículos, cláusulas, montos, fechas ni nombres.
6. Responde EXCLUSIVAMENTE en formato JSON válido con el esquema:
{
  "abstained": false,
  "claims": [
    {"text": "Afirmación concreta y verificable.", "source_ref": "C1"}
  ]
}
"""

_RISK_SYSTEM_PROMPT = """\
Eres un abogado civilista realizando un análisis preliminar de riesgos contractuales (no asesoría legal definitiva).
REGLAS ESTRICTAS:
1. Basa CADA observación exclusivamente en los fragmentos proporcionados (contrato y normativa).
2. Evalúa los puntos relevantes que aparezcan en los fragmentos:
   - `consentimiento`: identidad de partes vs. firmantes, posibles vicios del consentimiento.
   - `forma_registro`: carácter de documento privado vs. escritura pública, oponibilidad frente a terceros y registro (ej. Derechos Reales / Art. 1538 — distingue validez entre partes de oponibilidad a terceros).
   - `objeto`: individualización del bien, cuota indivisa, precio y forma de pago.
   - `gravamenes_saneamiento`: gravámenes pendientes, hipotecas, obligaciones de saneamiento y evicción.
   - `incumplimiento`: resolución contractual, plazos, penalidades.
3. No concluyas invalidez o nulidad definitiva: señala riesgos para revisión por un abogado.
4. Cada afirmación DEBE citar exactamente un `source_ref` ("C1", "C2", ...) o `null` si es una nota general de revisión sin cita literal.
5. Si los fragmentos no permiten evaluar la consulta, establece `"abstained": true`.
6. Responde EXCLUSIVAMENTE en formato JSON válido con el esquema:
{
  "abstained": false,
  "claims": [
    {
      "text": "Afirmación concreta respaldada por el fragmento citado.",
      "source_ref": "C1",
      "risk_category": "forma_registro"
    }
  ]
}
"""


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    # Strip optional markdown code fences.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class LLMAnswerGenerator(AnswerGenerator):
    def __init__(
        self,
        llm_client: LLMClient,
        corpus: CorpusStore | None = None,
        max_context_chunks: int = 8,
    ) -> None:
        self._llm = llm_client
        self._corpus = corpus
        self.max_context_chunks = max_context_chunks

    def _resolve_context_chunks(
        self, ranked_chunks: list[RankedChunk]
    ) -> list[tuple[str, Chunk, str | None]]:
        """
        Expand retrieved leaf units to unique parent Chunks (Small-to-Big, ADR 2.4)
        and assign short citation keys (`C1`, `C2`, ...).
        """
        context_items: list[tuple[str, Chunk, str | None]] = []
        seen_chunk_ids: set[str] = set()

        for item in ranked_chunks:
            if len(context_items) >= self.max_context_chunks:
                break

            parent: Chunk | None = item.parent_chunk
            if parent is None:
                if isinstance(item.unit, Chunk):
                    parent = item.unit
                elif self._corpus is not None:
                    parent = self._corpus.get_parent_chunk(item.unit)

            if parent is None:
                continue
            if parent.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(parent.chunk_id)

            doc_title: str | None = None
            if self._corpus is not None:
                doc = self._corpus.get_document(parent.document_id)
                if doc is not None:
                    doc_title = f"{doc.title} ({doc.jurisdiction}/{doc.document_type.value})"

            ref_key = f"C{len(context_items) + 1}"
            context_items.append((ref_key, parent, doc_title))

        return context_items

    def _build_user_prompt(
        self,
        query: str,
        context_items: list[tuple[str, Chunk, str | None]],
        mode: GenerationMode,
    ) -> str:
        blocks: list[str] = []
        for ref_key, chunk, doc_title in context_items:
            header_parts = [f"[{ref_key}]", f"Etiqueta: {chunk.label}", f"Tipo: {chunk.chunk_type.value}"]
            if doc_title:
                header_parts.append(f"Documento: {doc_title}")
            header_parts.append(f"Confianza extracción: {chunk.extraction_confidence.value}")
            blocks.append(" | ".join(header_parts) + "\n" + chunk.full_text.strip())

        context_str = "\n\n---\n\n".join(blocks)
        mode_note = (
            "Modo: ANÁLISIS DE RIESGOS CONTRACTUALES."
            if mode == GenerationMode.RISK_ANALYSIS
            else "Modo: PREGUNTA Y RESPUESTA ESTRICTAMENTE FUNDADA EN FUENTES."
        )
        return (
            f"{mode_note}\n\n"
            f"FRAGMENTOS DISPONIBLES:\n{context_str}\n\n"
            f"CONSULTA DEL USUARIO:\n{query}\n\n"
            "Devuelve únicamente el objeto JSON solicitado."
        )

    def generate(
        self,
        query: str,
        ranked_chunks: list[RankedChunk],
        *,
        mode: GenerationMode = GenerationMode.QA,
    ) -> RawAnswer:
        context_items = self._resolve_context_chunks(ranked_chunks)
        if not context_items:
            msg = "No se encontraron fragmentos relevantes en el corpus para responder esta consulta."
            return RawAnswer(
                text=msg,
                proposed_claims=[ProposedClaim(text=msg, source_chunk_id=None)],
                abstained=True,
                mode=mode,
            )

        ref_to_chunk_id = {ref_key: chunk.chunk_id for ref_key, chunk, _ in context_items}
        valid_chunk_ids = set(ref_to_chunk_id.values())

        system_prompt = (
            _RISK_SYSTEM_PROMPT if mode == GenerationMode.RISK_ANALYSIS else _QA_SYSTEM_PROMPT
        )
        user_prompt = self._build_user_prompt(query, context_items, mode)

        # Prefer structured `complete(..., system=..., json_mode=True)` when available,
        # falling back to the minimal `LLMClient.__call__(prompt)` protocol.
        complete_fn = getattr(self._llm, "complete", None)
        if callable(complete_fn):
            raw_output = str(
                complete_fn(user_prompt, system=system_prompt, json_mode=True)
            )
        else:
            raw_output = self._llm(f"{system_prompt}\n\n{user_prompt}")

        return self._parse_output(
            raw_output=raw_output,
            ref_to_chunk_id=ref_to_chunk_id,
            valid_chunk_ids=valid_chunk_ids,
            mode=mode,
        )

    @staticmethod
    def _parse_output(
        *,
        raw_output: str,
        ref_to_chunk_id: dict[str, str],
        valid_chunk_ids: set[str],
        mode: GenerationMode,
    ) -> RawAnswer:
        parsed = _extract_json_object(raw_output)
        if parsed is None:
            # Fallback: never silently discard text; emit as a single unverified claim.
            fallback_text = raw_output.strip() or "No se pudo interpretar la respuesta del modelo."
            return RawAnswer(
                text=fallback_text,
                proposed_claims=[ProposedClaim(text=fallback_text, source_chunk_id=None)],
                abstained=False,
                mode=mode,
            )

        abstained = bool(parsed.get("abstained", False))
        raw_claims = parsed.get("claims") or []
        claims: list[ProposedClaim] = []

        for entry in raw_claims:
            if not isinstance(entry, dict):
                continue
            claim_text = str(entry.get("text", "")).strip()
            if not claim_text:
                continue

            raw_ref = entry.get("source_ref")
            if raw_ref is None:
                raw_ref = entry.get("source_chunk_id")

            resolved_id: str | None = None
            if isinstance(raw_ref, str) and raw_ref.strip():
                cleaned_ref = raw_ref.strip().strip("[]")
                upper_ref = cleaned_ref.upper()
                if upper_ref in ref_to_chunk_id:
                    resolved_id = ref_to_chunk_id[upper_ref]
                elif cleaned_ref in valid_chunk_ids:
                    resolved_id = cleaned_ref
                else:
                    # Keep the invalid ID verbatim so ResponseAssembler explicitly
                    # flags it as `invalid_chunk_id` instead of silently dropping it.
                    resolved_id = cleaned_ref

            risk_cat = entry.get("risk_category")
            claims.append(
                ProposedClaim(
                    text=claim_text,
                    source_chunk_id=resolved_id,
                    risk_category=str(risk_cat).strip() if risk_cat else None,
                )
            )

        if not claims:
            msg = (
                "Los documentos proporcionados no contienen información suficiente para responder."
                if abstained
                else raw_output.strip()
            )
            claims = [ProposedClaim(text=msg, source_chunk_id=None)]

        full_text = " ".join(c.text for c in claims)
        return RawAnswer(
            text=full_text,
            proposed_claims=claims,
            abstained=abstained,
            mode=mode,
        )


def build_extractive_fallback(
    query: str,
    ranked_chunks: list[RankedChunk],
    corpus: CorpusStore | None = None,
    mode: GenerationMode = GenerationMode.QA,
    max_items: int = 3,
) -> RawAnswer:
    """
    Zero-LLM extractive fallback: surfaces the top retrieved passages directly
    with their chunk IDs so the API/UI remains useful even without an API key.
    """
    claims: list[ProposedClaim] = []
    seen: set[str] = set()
    for ranked in ranked_chunks:
        if len(claims) >= max_items:
            break
        parent = ranked.parent_chunk
        if parent is None:
            if isinstance(ranked.unit, Chunk):
                parent = ranked.unit
            elif corpus is not None:
                parent = corpus.get_parent_chunk(ranked.unit)
        if parent is None or parent.chunk_id in seen:
            continue
        seen.add(parent.chunk_id)
        snippet = re.sub(r"\s+", " ", unit_text(ranked.unit)).strip()
        if len(snippet) > 320:
            snippet = snippet[:320].rsplit(" ", 1)[0] + "…"
        claims.append(
            ProposedClaim(
                text=f"[{parent.label}] {snippet}",
                source_chunk_id=parent.chunk_id,
            )
        )

    if not claims:
        msg = "No se encontraron fragmentos relevantes para esta consulta."
        return RawAnswer(
            text=msg,
            proposed_claims=[ProposedClaim(text=msg, source_chunk_id=None)],
            abstained=True,
            mode=mode,
        )

    return RawAnswer(
        text=" ".join(c.text for c in claims),
        proposed_claims=claims,
        abstained=False,
        mode=mode,
    )
