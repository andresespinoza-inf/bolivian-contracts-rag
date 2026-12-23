# Evaluation Report (`classical` stack)

- **Corpus:** 157 leaf units (2 synthetic contracts BO/ES + 122 Bolivian Civil Code articles)
- **Index build time:** 0.05 s

## 1. Retrieval Ablation (28 answerable queries)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.554 | 0.732 | 0.798 | 0.768 | 0.739 | 0.6 ms |
| TF-IDF | 0.524 | 0.804 | 0.821 | 0.750 | 0.742 | 1.9 ms |
| Hybrid (BM25 + Vector + RRF) | 0.559 | 0.768 | 0.816 | 0.771 | 0.749 | 2.9 ms |
| Hybrid + Overlap Rerank | 0.548 | 0.762 | 0.774 | 0.750 | 0.713 | 3.9 ms |

### Best Strategy Breakdown by Query Category (`Hybrid (BM25 + Vector + RRF)`)

| Category | Queries | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| `exact_reference` | 6 | 1.000 | 1.000 |
| `semantic_bo` | 9 | 0.611 | 0.481 |
| `semantic_es` | 7 | 0.929 | 0.821 |
| `cross_document` | 6 | 0.806 | 0.917 |
