import json

import httpx
import pytest

from contracts_rag.core.models import Chunk, ChunkType, ExtractionConfidence
from contracts_rag.core.verification import (
    EntailmentVerifier,
    VerificationLabel,
    VerificationMethod,
    VerificationResult,
)
from contracts_rag.llm.openai_compatible import LLMError, OpenAICompatibleClient
from contracts_rag.verifiers.llm_verifier import LLMEntailmentVerifier
from contracts_rag.verifiers.nli_verifier import _resolve_label_order
from contracts_rag.verifiers.two_tier_verifier import TwoTierEntailmentVerifier


def test_openai_compatible_client_sends_groq_payload_and_retries_429():
    attempts = {"count": 0}
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"abstained": false, "claims": []}'}}]},
        )

    client = OpenAICompatibleClient.for_groq(
        api_key="test-key",
        model="llama-3.3-70b-versatile",
        transport=httpx.MockTransport(handler),
    )
    result = client.complete("Hola", system="Eres asistente", json_mode=True)
    assert attempts["count"] == 2
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert '"abstained": false' in result


def test_openai_compatible_client_raises_llm_error_on_http_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid_api_key"})

    client = OpenAICompatibleClient.for_groq(
        api_key="bad-key",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    with pytest.raises(LLMError):
        client("hola")


def test_from_env_picks_groq_when_set(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_demo")

    client = OpenAICompatibleClient.from_env()
    assert client is not None
    assert client.provider_name == "groq"


def test_llm_verifier_checks_literal_supporting_span():
    chunk = Chunk(
        "d",
        ChunkType.CLAUSULA,
        "QUINTA",
        5,
        "Las partes convienen el precio total de Bs 46.000 pagaderos en efectivo.",
        ExtractionConfidence.ALTA,
    )
    grounded = LLMEntailmentVerifier(
        lambda _: "RESPUESTA: RESPALDA\nCITA: precio total de Bs 46.000 pagaderos en efectivo"
    ).verify("El precio es Bs 46.000.", chunk)
    assert grounded.label == VerificationLabel.ENTAILMENT
    assert grounded.span_verified is True
    assert grounded.confidence == 0.85

    fabricated = LLMEntailmentVerifier(
        lambda _: "RESPUESTA: RESPALDA\nCITA: texto inventado que no existe en la cláusula"
    ).verify("El precio es Bs 46.000.", chunk)
    assert fabricated.span_verified is False


def test_nli_dynamic_label_order_handles_both_deberta_and_mdeberta():
    mdeberta_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    assert _resolve_label_order(mdeberta_map) == [
        VerificationLabel.ENTAILMENT,
        VerificationLabel.NEUTRAL,
        VerificationLabel.CONTRADICTION,
    ]
    deberta_en_map = {0: "contradiction", 1: "entailment", 2: "neutral"}
    assert _resolve_label_order(deberta_en_map) == [
        VerificationLabel.CONTRADICTION,
        VerificationLabel.ENTAILMENT,
        VerificationLabel.NEUTRAL,
    ]


def test_two_tier_verify_batch_escalates_only_ambiguous_items():
    class BatchTier1(EntailmentVerifier):
        def __init__(self):
            self.batch_calls = 0

        def verify(self, claim, source_chunk):
            raise AssertionError("Expected verify_batch to be called")

        def verify_batch(self, pairs):
            self.batch_calls += 1
            return [
                VerificationResult(VerificationLabel.ENTAILMENT, 0.95, VerificationMethod.NLI),
                VerificationResult(VerificationLabel.NEUTRAL, 0.50, VerificationMethod.NLI),
            ]

    class CountingTier2(EntailmentVerifier):
        def __init__(self):
            self.calls = 0

        def verify(self, claim, source_chunk):
            self.calls += 1
            return VerificationResult(
                VerificationLabel.CONTRADICTION, 0.85, VerificationMethod.LLM_FALLBACK
            )

    chunk = Chunk("d", ChunkType.CLAUSULA, "X", 1, "texto", ExtractionConfidence.ALTA)
    t1, t2 = BatchTier1(), CountingTier2()
    results = TwoTierEntailmentVerifier(t1, t2).verify_batch([("c1", chunk), ("c2", chunk)])
    assert t1.batch_calls == 1
    assert t2.calls == 1
    assert results[0].label == VerificationLabel.ENTAILMENT
    assert results[1].label == VerificationLabel.CONTRADICTION
