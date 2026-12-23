import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from contracts_rag.api.app import create_app  # noqa: E402
from contracts_rag.pipeline import ContractsRAGPipeline  # noqa: E402


@pytest.fixture(scope="module")
def client():
    pipeline = ContractsRAGPipeline.create(stack="classical", llm_client=None)
    app = create_app(pipeline=pipeline, load_demo_corpus=True)
    return TestClient(app)


def test_health_and_ui_routes(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["documents_count"] == 3
    assert body["leaf_units_count"] > 100

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Bolivian Contracts RAG" in ui.text


def test_list_and_inspect_documents(client):
    docs = client.get("/api/documents").json()
    assert len(docs) == 3
    bo_doc = next(d for d in docs if d["jurisdiction"] == "BO" and d["document_type"] == "contrato")

    detail = client.get(f"/api/documents/{bo_doc['document_id']}").json()
    assert detail["chunks_count"] == 11
    assert any(c["label"].startswith("QUINTA") for c in detail["chunks"])


def test_query_and_contract_audit_endpoints(client):
    q_res = client.post(
        "/api/query",
        json={"question": "¿Cuál es el precio de la compraventa?", "jurisdiction": "BO"},
    )
    assert q_res.status_code == 200
    payload = q_res.json()
    assert len(payload["retrieved_chunks"]) > 0
    assert len(payload["answer_segments"]) > 0

    docs = client.get("/api/documents").json()
    bo_doc = next(d for d in docs if d["jurisdiction"] == "BO" and d["document_type"] == "contrato")
    audit = client.post(f"/api/analyze/{bo_doc['document_id']}").json()
    assert audit["party_consistency"]["status"] == "inconsistent"
    assert len(audit["contradictions"]) == 1


def test_ingest_text_and_deduplication(client):
    sample = {
        "title": "Contrato Prueba API",
        "jurisdiction": "BO",
        "document_type": "contrato",
        "raw_text": "PRIMERA (PARTES).- JUAN PEREZ RIOS y ANA SOTO VEGA.\nSEGUNDA (PRECIO).- Bs 10.000.",
    }
    r1 = client.post("/api/documents/ingest", json=sample)
    assert r1.status_code == 200
    assert r1.json()["added"] is True

    r2 = client.post("/api/documents/ingest", json=sample)
    assert r2.status_code == 200
    assert r2.json()["added"] is False
