"""
End-to-end verifiable RAG demo using ContractsRAGPipeline.

Runs out-of-the-box with zero downloads (`--stack classical`), or with real
multilingual neural models (`--stack neural`, requires `pip install -e ".[models]"`).
If `GROQ_API_KEY` (or `OLLAMA_MODEL` / `OPENAI_API_KEY`) is set, uses the real LLM
for grounded generation + Tier 2 verification; otherwise runs in extractive fallback mode.

Usage:
    python examples/05_full_rag_pipeline.py
    GROQ_API_KEY=gsk_... python examples/05_full_rag_pipeline.py --mode risk_analysis
"""

import argparse
from datetime import date
from pathlib import Path

from contracts_rag.core.corpus import RetrievalFilter
from contracts_rag.core.generation import GenerationMode
from contracts_rag.core.models import DocumentType
from contracts_rag.llm.openai_compatible import OpenAICompatibleClient
from contracts_rag.pipeline import ContractsRAGPipeline

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack", choices=["classical", "neural"], default="classical")
    parser.add_argument("--mode", choices=["qa", "risk_analysis"], default="risk_analysis")
    parser.add_argument(
        "--query",
        default="¿Qué riesgos legales tiene el contrato boliviano respecto a la forma de documento privado, los gravámenes y las partes firmantes?",
    )
    args = parser.parse_args()

    llm = OpenAICompatibleClient.from_env()
    print(f"Stack: {args.stack} | LLM: {f'{llm.provider_name}/{llm.model}' if llm else 'None (extractive fallback)'}")

    pipeline = ContractsRAGPipeline.create(stack=args.stack, llm_client=llm)
    bo_doc, _ = pipeline.add_file(
        DATA / "synthetic/contrato_bo_sintetico.txt",
        jurisdiction="BO",
        document_type=DocumentType.CONTRATO,
        title="Contrato Compraventa Bolivia (sintético)",
    )
    pipeline.add_file(
        DATA / "synthetic/contrato_es_sintetico.txt",
        jurisdiction="ES",
        document_type=DocumentType.CONTRATO,
        title="Contrato Compraventa España (sintético)",
    )
    pipeline.add_file(
        DATA / "legal/codigo_civil_bo_extracto.txt",
        jurisdiction="BO",
        document_type=DocumentType.LEY,
        title="Código Civil Boliviano (extracto)",
        effective_date=date(1976, 4, 2),
    )

    outcome = pipeline.query(
        args.query,
        mode=GenerationMode(args.mode),
        filters=RetrievalFilter(jurisdiction="BO"),
    )
    resp = outcome.response
    print(f"\nQuery: {resp.query}")
    print(f"Summary: verified={resp.summary.verified_count}, unverified={resp.summary.unverified_count}, "
          f"contradicted={resp.summary.contradicted_count}, grounding={resp.summary.grounding_rate:.0%}\n")

    for i, seg in enumerate(resp.answer_segments, start=1):
        print(f"  [{i}] ({seg.verification_status.value}) {seg.text}")
        if seg.source_label:
            print(f"      source: {seg.source_label} | reason: {seg.inconclusive_reason}")

    if resp.contradictions_detected:
        print("\nContradictions detected:")
        for c in resp.contradictions_detected:
            print(f"  - [{c.kind.value} / {c.topic}] {c.chunk_a_label} <-> {c.chunk_b_label}")
            if c.resolution_hint:
                print(f"    hint: {c.resolution_hint}")

    audit = pipeline.analyze_contract(bo_doc.document_id, run_verifier_contradictions=False)
    print(f"\nContract audit ({audit.document_title}): party_consistency={audit.party_consistency.status}")


if __name__ == "__main__":
    main()
