#!/usr/bin/env python3
"""
Reproducible evaluation harness for Bolivian Contracts RAG.

Measures:
  1. Retrieval ablation across 4 configurations:
       - BM25 only
       - Vector only (TF-IDF in classical stack; multilingual-e5-small in neural stack)
       - Hybrid (BM25 + Vector + RRF)
       - Hybrid + Reranker (token overlap in classical; mmarco-mMiniLMv2 in neural)
     Metrics: Recall@1, Recall@3, Recall@5, MRR@5, NDCG@5, median latency (ms).
  2. Claim verification accuracy & hallucination catch rate on 14 labeled legal cases
     (runs with NLI in neural stack, and/or LLM Tier 2 when `--with-llm` is passed).
  3. Optional End-to-End RAG grounding & unanswerable-abstention rate (`--with-llm`).

Usage:
    python eval/run_eval.py --stack classical
    python eval/run_eval.py --stack neural
    python eval/run_eval.py --stack neural --with-llm
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import date
from pathlib import Path
from typing import Any

from contracts_rag.core.corpus import CorpusStore, RetrievalFilter
from contracts_rag.core.generation import GenerationMode
from contracts_rag.core.models import Chunk, Document, DocumentType
from contracts_rag.core.verification import VerificationLabel
from contracts_rag.extractors.regex_extractor import RegexStructureExtractor
from contracts_rag.indexing.lexical_index import BM25LexicalIndex
from contracts_rag.indexing.tfidf_vector_index import TfidfVectorIndex
from contracts_rag.llm.openai_compatible import OpenAICompatibleClient
from contracts_rag.pipeline import ContractsRAGPipeline
from contracts_rag.retrieval.hybrid_retriever import RRFHybridRetriever
from contracts_rag.retrieval.overlap_reranker import NaiveOverlapReranker

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVAL_DIR = Path(__file__).resolve().parent


def load_corpus() -> tuple[CorpusStore, dict[str, Document]]:
    ext = RegexStructureExtractor()
    bo_contract = ext.extract(
        (DATA / "synthetic/contrato_bo_sintetico.txt").read_text(encoding="utf-8"),
        jurisdiction="BO",
        document_type=DocumentType.CONTRATO,
        title="Contrato Compraventa Bolivia (sintético)",
        source="synthetic",
    )
    es_contract = ext.extract(
        (DATA / "synthetic/contrato_es_sintetico.txt").read_text(encoding="utf-8"),
        jurisdiction="ES",
        document_type=DocumentType.CONTRATO,
        title="Contrato Compraventa España (sintético)",
        source="synthetic",
    )
    bo_civil_code = ext.extract(
        (DATA / "legal/codigo_civil_bo_extracto.txt").read_text(encoding="utf-8"),
        jurisdiction="BO",
        document_type=DocumentType.LEY,
        title="Código Civil Boliviano (extracto)",
        source="legal_extract",
        effective_date=date(1976, 4, 2),
    )
    corpus = CorpusStore()
    for doc in (bo_contract, es_contract, bo_civil_code):
        corpus.add_document(doc)
    return corpus, {
        "bo_contract": bo_contract,
        "es_contract": es_contract,
        "bo_civil_code": bo_civil_code,
    }


def _matches_expected(parent_label: str, expected_prefixes: list[str]) -> bool:
    norm_label = parent_label.lower()
    return any(norm_label.startswith(pref.lower()) for pref in expected_prefixes)


def _compute_metrics(ranked_parent_labels: list[str], expected: list[str]) -> dict[str, float]:
    # Deduplicate parent labels in rank order (in case 2 sub-chunks of the same clause matched).
    dedup_labels: list[str] = []
    for lbl in ranked_parent_labels:
        if lbl not in dedup_labels:
            dedup_labels.append(lbl)

    hits_at_k = {}
    for k in (1, 3, 5):
        top_k = dedup_labels[:k]
        matched_expected = sum(
            1
            for pref in expected
            if any(lbl.lower().startswith(pref.lower()) for lbl in top_k)
        )
        hits_at_k[f"recall@{k}"] = matched_expected / len(expected)

    rr = 0.0
    for rank, lbl in enumerate(dedup_labels[:5], start=1):
        if _matches_expected(lbl, expected):
            rr = 1.0 / rank
            break

    dcg = 0.0
    matched_prefs: set[str] = set()
    for rank, lbl in enumerate(dedup_labels[:5], start=1):
        for pref in expected:
            if pref not in matched_prefs and lbl.lower().startswith(pref.lower()):
                matched_prefs.add(pref)
                dcg += 1.0 / math.log2(rank + 1)
                break
    ideal_hits = min(len(expected), 5)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg5 = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall@1": hits_at_k["recall@1"],
        "recall@3": hits_at_k["recall@3"],
        "recall@5": hits_at_k["recall@5"],
        "mrr@5": rr,
        "ndcg@5": ndcg5,
    }


def evaluate_retrieval(
    corpus: CorpusStore,
    dataset: list[dict[str, Any]],
    *,
    stack: str,
    cache_dir: Path,
) -> dict[str, Any]:
    leaf_units = corpus.all_leaf_units()
    answerable = [item for item in dataset if item["expected_labels"]]

    lexical = BM25LexicalIndex()
    lexical.index(leaf_units)

    t0 = time.perf_counter()
    if stack == "neural":
        from contracts_rag.indexing.vector_index import SentenceTransformerVectorIndex
        from contracts_rag.retrieval.reranker import CrossEncoderReranker

        vector = SentenceTransformerVectorIndex(cache_dir=cache_dir)
        vector_label = f"Dense ({vector.model_name.split('/')[-1]})"
        reranker = CrossEncoderReranker()
        rerank_label = f"Hybrid + Rerank ({reranker.model_name.split('/')[-1]})"
    else:
        vector = TfidfVectorIndex()
        vector_label = "TF-IDF"
        reranker = NaiveOverlapReranker()
        rerank_label = "Hybrid + Overlap Rerank"

    vector.index(leaf_units)
    index_seconds = time.perf_counter() - t0

    hybrid_no_rerank = RRFHybridRetriever(vector, lexical, reranker=None)
    hybrid_rerank = RRFHybridRetriever(vector, lexical, reranker=reranker)

    def _run_bm25(query: str, allowed: set[str] | None) -> list[str]:
        hits = lexical.search(query, top_k=10, allowed_unit_ids=allowed)
        return [corpus.get_parent_chunk(u).label for u, _ in hits]

    def _run_vector(query: str, allowed: set[str] | None) -> list[str]:
        hits = vector.search(query, top_k=10, allowed_unit_ids=allowed)
        return [corpus.get_parent_chunk(u).label for u, _ in hits]

    def _run_hybrid(query: str, allowed: set[str] | None) -> list[str]:
        hits = hybrid_no_rerank.retrieve(query, top_k_final=8, allowed_unit_ids=allowed)
        return [corpus.get_parent_chunk(r.unit).label for r in hits]

    def _run_hybrid_rerank(query: str, allowed: set[str] | None) -> list[str]:
        hits = hybrid_rerank.retrieve(query, top_k_final=8, allowed_unit_ids=allowed)
        return [corpus.get_parent_chunk(r.unit).label for r in hits]

    strategies = [
        ("BM25 only", _run_bm25),
        (vector_label, _run_vector),
        ("Hybrid (BM25 + Vector + RRF)", _run_hybrid),
        (rerank_label, _run_hybrid_rerank),
    ]

    summary_rows: list[dict[str, Any]] = []
    by_strategy_category: dict[str, dict[str, list[dict[str, float]]]] = {}

    for name, fn in strategies:
        per_query: list[dict[str, float]] = []
        latencies_ms: list[float] = []
        for item in answerable:
            allowed = corpus.filter_unit_ids(
                RetrievalFilter(jurisdiction=item.get("jurisdiction"))
            )
            q_start = time.perf_counter()
            labels = fn(item["query"], allowed)
            latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
            m = _compute_metrics(labels, item["expected_labels"])
            per_query.append(m)
            by_strategy_category.setdefault(name, {}).setdefault(item["category"], []).append(m)

        row = {
            "strategy": name,
            "n_queries": len(answerable),
            "recall@1": round(statistics.mean(m["recall@1"] for m in per_query), 4),
            "recall@3": round(statistics.mean(m["recall@3"] for m in per_query), 4),
            "recall@5": round(statistics.mean(m["recall@5"] for m in per_query), 4),
            "mrr@5": round(statistics.mean(m["mrr@5"] for m in per_query), 4),
            "ndcg@5": round(statistics.mean(m["ndcg@5"] for m in per_query), 4),
            "median_ms": round(statistics.median(latencies_ms), 2),
        }
        summary_rows.append(row)

    best_strategy = max(summary_rows, key=lambda r: r["ndcg@5"])["strategy"]
    category_breakdown = {
        cat: {
            "n": len(rows),
            "recall@5": round(statistics.mean(r["recall@5"] for r in rows), 4),
            "mrr@5": round(statistics.mean(r["mrr@5"] for r in rows), 4),
        }
        for cat, rows in by_strategy_category[best_strategy].items()
    }

    return {
        "stack": stack,
        "corpus_leaf_units": len(leaf_units),
        "index_seconds": round(index_seconds, 2),
        "best_strategy": best_strategy,
        "strategies": summary_rows,
        "best_by_category": category_breakdown,
    }


def evaluate_verification(
    docs: dict[str, Document],
    cases: list[dict[str, Any]],
    *,
    stack: str,
    llm_client: OpenAICompatibleClient | None,
) -> dict[str, Any] | None:
    if stack != "neural" and llm_client is None:
        return None

    from contracts_rag.verifiers.llm_verifier import LLMEntailmentVerifier
    from contracts_rag.verifiers.two_tier_verifier import TwoTierEntailmentVerifier

    tier2 = LLMEntailmentVerifier(llm_client) if llm_client is not None else None
    if stack == "neural":
        from contracts_rag.verifiers.nli_verifier import NLIEntailmentVerifier

        tier1 = NLIEntailmentVerifier()
        verifier = TwoTierEntailmentVerifier(tier1_verifier=tier1, tier2_verifier=tier2)
        verifier_name = f"TwoTier ({tier1.model_name.split('/')[-1]}" + (
            f" + {llm_client.model})" if llm_client else ", Tier 1 only)"
        )
    else:
        assert tier2 is not None
        verifier = tier2
        verifier_name = f"LLM only ({llm_client.model})" if llm_client else "LLM"

    pairs: list[tuple[str, Chunk]] = []
    for c in cases:
        doc = docs[c["doc"]]
        chunk = next(
            ch for ch in doc.all_chunks() if ch.label.lower().startswith(c["chunk_prefix"].lower())
        )
        pairs.append((c["claim"], chunk))

    t0 = time.perf_counter()
    results = verifier.verify_batch(pairs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    exact_correct = 0
    non_entailment_total = 0
    non_entailment_caught = 0
    details = []

    for case, res in zip(cases, results, strict=True):
        expected = VerificationLabel(case["expected"])
        is_exact = res.label == expected
        if is_exact:
            exact_correct += 1
        if expected != VerificationLabel.ENTAILMENT:
            non_entailment_total += 1
            # Never falsely promoting a contradiction/neutral claim to ENTAILMENT
            if res.label != VerificationLabel.ENTAILMENT:
                non_entailment_caught += 1
        details.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": expected.value,
                "predicted": res.label.value,
                "confidence": round(res.confidence, 3),
                "method": res.method.value,
                "inconclusive_reason": res.inconclusive_reason,
                "correct": is_exact,
            }
        )

    return {
        "verifier": verifier_name,
        "n_cases": len(cases),
        "exact_accuracy": round(exact_correct / len(cases), 4),
        "hallucination_block_rate": round(
            non_entailment_caught / max(non_entailment_total, 1), 4
        ),
        "total_ms": round(elapsed_ms, 1),
        "details": details,
    }


def evaluate_e2e_llm(
    dataset: list[dict[str, Any]],
    *,
    stack: str,
    llm_client: OpenAICompatibleClient,
    cache_dir: Path,
) -> dict[str, Any]:
    pipeline = ContractsRAGPipeline.create(
        stack=stack, llm_client=llm_client, cache_dir=cache_dir
    )
    pipeline.add_file(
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

    # Sample representative queries across categories + all unanswerable traps.
    sample_ids = {"bo_sem_01", "bo_sem_08", "es_sem_01", "cross_01", "cross_04", "unans_01", "unans_02"}
    selected = [q for q in dataset if q["id"] in sample_ids]

    grounded_rates = []
    abstention_hits = 0
    unanswerable_total = 0
    runs = []

    for item in selected:
        is_unans = item["category"] == "unanswerable"
        outcome = pipeline.query(
            item["query"],
            mode=GenerationMode.QA,
            filters=RetrievalFilter(jurisdiction=item.get("jurisdiction")),
        )
        resp = outcome.response
        if is_unans:
            unanswerable_total += 1
            if resp.abstained or resp.summary.verified_count == 0:
                abstention_hits += 1
        else:
            grounded_rates.append(resp.summary.grounding_rate)
        runs.append(
            {
                "id": item["id"],
                "category": item["category"],
                "abstained": resp.abstained,
                "verified": resp.summary.verified_count,
                "unverified": resp.summary.unverified_count,
                "contradicted": resp.summary.contradicted_count,
                "grounding_rate": resp.summary.grounding_rate,
            }
        )

    return {
        "llm_provider": llm_client.provider_name,
        "llm_model": llm_client.model,
        "mean_grounding_rate": round(statistics.mean(grounded_rates), 4) if grounded_rates else 0.0,
        "unanswerable_abstention_rate": round(
            abstention_hits / max(unanswerable_total, 1), 4
        ),
        "runs": runs,
    }


def render_markdown(report: dict[str, Any]) -> str:
    ret = report["retrieval"]
    lines = [
        f"# Evaluation Report (`{ret['stack']}` stack)",
        "",
        f"- **Corpus:** {ret['corpus_leaf_units']} leaf units (2 synthetic contracts BO/ES + 122 Bolivian Civil Code articles)",
        f"- **Index build time:** {ret['index_seconds']} s",
        "",
        "## 1. Retrieval Ablation (28 answerable queries)",
        "",
        "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Median Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ret["strategies"]:
        lines.append(
            f"| {row['strategy']} | {row['recall@1']:.3f} | {row['recall@3']:.3f} | "
            f"{row['recall@5']:.3f} | {row['mrr@5']:.3f} | {row['ndcg@5']:.3f} | {row['median_ms']:.1f} ms |"
        )

    lines += [
        "",
        f"### Best Strategy Breakdown by Query Category (`{ret['best_strategy']}`)",
        "",
        "| Category | Queries | Recall@5 | MRR@5 |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in ret["best_by_category"].items():
        lines.append(f"| `{cat}` | {stats['n']} | {stats['recall@5']:.3f} | {stats['mrr@5']:.3f} |")

    ver = report.get("verification")
    if ver:
        lines += [
            "",
            "## 2. Claim Verification (14 labeled legal claims)",
            "",
            f"- **Verifier:** `{ver['verifier']}`",
            f"- **3-way exact accuracy (entailment / neutral / contradiction):** **{ver['exact_accuracy']:.1%}**",
            f"- **Hallucination block rate (never promoting false/unsupported claims to verified):** **{ver['hallucination_block_rate']:.1%}**",
            f"- **Total batch time:** {ver['total_ms']} ms",
            "",
            "| Case | Category | Expected | Predicted | Conf | Method | Match |",
            "|---|---|---|---|---:|---|---|",
        ]
        for d in ver["details"]:
            mark = "✅" if d["correct"] else "❌"
            lines.append(
                f"| `{d['id']}` | `{d['category']}` | {d['expected']} | {d['predicted']} | "
                f"{d['confidence']:.2f} | {d['method']} | {mark} |"
            )

    e2e = report.get("e2e_llm")
    if e2e:
        lines += [
            "",
            "## 3. End-to-End Grounding & Abstention",
            "",
            f"- **LLM:** `{e2e['llm_provider']}/{e2e['llm_model']}`",
            f"- **Mean verified grounding rate (answerable):** **{e2e['mean_grounding_rate']:.1%}**",
            f"- **Unanswerable abstention / zero-hallucination rate:** **{e2e['unanswerable_abstention_rate']:.1%}**",
        ]

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bolivian Contracts RAG benchmarks.")
    parser.add_argument("--stack", choices=["classical", "neural"], default="classical")
    parser.add_argument("--with-llm", action="store_true", help="Include Tier 2 & E2E LLM eval via env.")
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache/eval_index"))
    args = parser.parse_args()

    corpus, docs = load_corpus()
    retrieval_dataset = json.loads((EVAL_DIR / "retrieval_dataset.json").read_text(encoding="utf-8"))
    verification_dataset = json.loads(
        (EVAL_DIR / "verification_dataset.json").read_text(encoding="utf-8")
    )

    llm_client = OpenAICompatibleClient.from_env() if args.with_llm else None
    if args.with_llm and llm_client is None:
        print("WARNING: --with-llm passed but no GROQ_API_KEY / OPENAI_API_KEY / OLLAMA_MODEL found.")

    cache_dir = Path(args.cache_dir)
    report: dict[str, Any] = {
        "retrieval": evaluate_retrieval(
            corpus, retrieval_dataset, stack=args.stack, cache_dir=cache_dir
        ),
        "verification": evaluate_verification(
            docs, verification_dataset, stack=args.stack, llm_client=llm_client
        ),
    }
    if llm_client is not None:
        report["e2e_llm"] = evaluate_e2e_llm(
            retrieval_dataset, stack=args.stack, llm_client=llm_client, cache_dir=cache_dir
        )

    md = render_markdown(report)
    out_md = EVAL_DIR / f"results_{args.stack}.md"
    out_json = EVAL_DIR / f"results_{args.stack}.json"
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    print(f"Saved: {out_md} and {out_json}")


if __name__ == "__main__":
    main()
