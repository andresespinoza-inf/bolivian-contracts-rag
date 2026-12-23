# Evaluation Report (`neural` stack)

- **Corpus:** 157 leaf units (2 synthetic contracts BO/ES + 122 Bolivian Civil Code articles)
- **Index build time:** 11.22 s

## 1. Retrieval Ablation (28 answerable queries)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.554 | 0.732 | 0.798 | 0.768 | 0.739 | 0.4 ms |
| Dense (multilingual-e5-small) | 0.625 | 0.893 | 0.917 | 0.833 | 0.832 | 26.9 ms |
| Hybrid (BM25 + Vector + RRF) | 0.643 | 0.786 | 0.863 | 0.833 | 0.812 | 28.1 ms |
| Hybrid + Rerank (mmarco-mMiniLMv2-L12-H384-v1) | 0.595 | 0.809 | 0.911 | 0.801 | 0.814 | 1947.8 ms |

### Best Strategy Breakdown by Query Category (`Dense (multilingual-e5-small)`)

| Category | Queries | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| `exact_reference` | 6 | 1.000 | 1.000 |
| `semantic_bo` | 9 | 0.889 | 0.630 |
| `semantic_es` | 7 | 1.000 | 1.000 |
| `cross_document` | 6 | 0.778 | 0.778 |

## 2. Claim Verification (14 labeled legal claims)

- **Verifier:** `TwoTier (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 + openai/gpt-oss-120b)`
- **3-way exact accuracy (entailment / neutral / contradiction):** **100.0%**
- **Hallucination block rate (never promoting false/unsupported claims to verified):** **100.0%**
- **Total batch time:** 7060.2 ms

| Case | Category | Expected | Predicted | Conf | Method | Match |
|---|---|---|---|---:|---|---|
| `ver_01` | `entailment_direct` | entailment | entailment | 0.96 | nli | ✅ |
| `ver_02` | `contradiction_number` | contradiction | contradiction | 0.96 | nli | ✅ |
| `ver_03` | `contradiction_form` | contradiction | contradiction | 0.99 | nli | ✅ |
| `ver_04` | `entailment_form` | entailment | entailment | 1.00 | nli | ✅ |
| `ver_05` | `contradiction_party_swap` | contradiction | contradiction | 0.99 | nli | ✅ |
| `ver_06` | `entailment_possession` | entailment | entailment | 1.00 | nli | ✅ |
| `ver_07` | `contradiction_encumbrance` | contradiction | contradiction | 0.99 | nli | ✅ |
| `ver_08` | `neutral_unrelated` | neutral | neutral | 0.75 | llm_fallback | ✅ |
| `ver_09` | `entailment_statute` | entailment | entailment | 0.85 | llm_fallback | ✅ |
| `ver_10` | `contradiction_statute` | contradiction | contradiction | 0.85 | llm_fallback | ✅ |
| `ver_11` | `entailment_statute` | entailment | entailment | 1.00 | nli | ✅ |
| `ver_12` | `entailment_es_contract` | entailment | entailment | 0.90 | nli | ✅ |
| `ver_13` | `contradiction_es_contract` | contradiction | contradiction | 0.92 | nli | ✅ |
| `ver_14` | `neutral_es_contract` | neutral | neutral | 0.75 | llm_fallback | ✅ |

## 3. End-to-End Grounding & Abstention

- **LLM:** `groq/openai/gpt-oss-120b`
- **Mean verified grounding rate (answerable):** **56.7%**
- **Unanswerable abstention / zero-hallucination rate:** **100.0%**
