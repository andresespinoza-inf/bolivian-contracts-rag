# Bolivian Contracts RAG

**English** · [Español](README.es.md)

**Structure-aware, verifiable RAG over Bolivian (and multi-jurisdiction) contracts and civil-code norms** — built so every claim traces to the exact clause or article it came from, and anything unsupported is marked **"not verified"** instead of hallucinated.

The legal corpus and worked examples are in Spanish; the code, tests, API, benchmarks, and docs are in English.

![ci](https://github.com/andresespinoza-inf/bolivian-contracts-rag/actions/workflows/tests.yml/badge.svg)

---

## Architecture at a Glance

```mermaid
flowchart LR
    DOC["Contract / Statute (.txt, .pdf)"] --> EXT["RegexStructureExtractor\n(YAML per jurisdiction)"]
    EXT --> STORE["CorpusStore\nSHA-256 dedupe · Metadata filters\nParent & Cross-Ref graph"]
    STORE --> IDX["CombinedIndexer\nBM25 (accent-norm) + VectorIndex (cached)"]
    Q["User Query\n(QA or Risk Analysis)"] --> RET["RRFHybridRetriever\nBM25 + Dense -> RRF -> Rerank\n+ Cross-Ref Expansion"]
    IDX --> RET
    RET --> GEN["LLMAnswerGenerator\n(Groq / Ollama / OpenAI-compat)\nSmall-to-Big parent context"]
    GEN --> VER["TwoTierEntailmentVerifier\nTier 1: Multilingual NLI (batched)\nTier 2: Constrained LLM + span check"]
    STORE --> DET["HybridContradictionDetector\nParty consistency + Topic-bounded NLI\n+ Legal resolution hints"]
    VER --> ASM["VerifyingResponseAssembler\nSegmented claims (verificado / no_verificado / contradicción)"]
    DET --> ASM
    ASM --> UI["FastAPI + Interactive\nSource-Highlighting UI"]
```

## Why This Is Not "Chat with Your PDF"

| Generic RAG assumption | What breaks in legal contracts & codes | What this system does instead |
|---|---|---|
| Fixed-size token chunking | Cuts a rule away from its exception; loses preambles and cross-references | Splits on legal structure (clause / article / recital), keeps preambles as `fragmento_sin_clasificar` (`confidence=baja`), sub-splits long clauses on their own numbered items, and expands back to parent chunks at generation time |
| Pure vector similarity | Misses exact citations (`Artículo 1538`, `Cláusula Quinta`) and fails when Spanish diacritics are omitted | Hybrid retrieval (accent-normalized BM25 + multilingual E5 embeddings fused via Reciprocal Rank Fusion), jurisdiction/type metadata filtering, and automatic cross-reference expansion (`Chunk.references_to`) |
| Trust the LLM's citations | A fabricated clause or article is a legal liability | Two-tier verification: Tier 1 multilingual NLI (`mDeBERTa-v3-xnli`) checks every claim first; only ambiguous cases escalate to Tier 2 LLM with deterministic literal-span verification; invalid `chunk_id`s are caught explicitly |
| One parser for all jurisdictions | Bolivian contracts lack recitals (`EXPONEN`); Spanish notarial contracts have them | Per-jurisdiction regex configs in YAML ([`configs/`](contracts_rag/configs)); adding a jurisdiction is a data change |
| Prompt an LLM for everything | Mechanical checks (do signatories match Clause 1?) are cheaper and 100% deterministic in code | Deterministic [`party_consistency.py`](contracts_rag/analysis/party_consistency.py) + config-driven `KeywordTopicGrouper` integrated directly into `HybridContradictionDetector` |

---

## Measured Benchmarks (Reproducible)

All numbers below come directly from [`eval/run_eval.py`](eval/run_eval.py) on the bundled corpus (157 leaf units: synthetic BO & ES purchase contracts + 122 Bolivian Civil Code articles) over **28 answerable queries** (exact reference, semantic BO, semantic ES, cross-document) + **2 unanswerable traps** + **14 labeled legal claims**, measured on a **Surface Laptop 4 (Ryzen 5, CPU only, no discrete GPU)**.

### 1. Retrieval Ablation (`eval/retrieval_dataset.json`)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Median Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 only (accent-normalized) | 0.554 | 0.732 | 0.798 | 0.768 | 0.739 | 0.4 ms |
| TF-IDF (classical baseline) | 0.524 | 0.804 | 0.821 | 0.750 | 0.742 | 1.9 ms |
| Hybrid Classical (`BM25 + TF-IDF + RRF`) | 0.559 | 0.768 | 0.816 | 0.771 | 0.749 | 2.9 ms |
| Hybrid Classical + Overlap Rerank | 0.548 | 0.762 | 0.774 | 0.750 | 0.713 | 3.9 ms |
| **Dense (`intfloat/multilingual-e5-small`)** | 0.625 | **0.893** | **0.917** | **0.833** | **0.832** | 32.0 ms |
| **Hybrid Neural (`BM25 + E5-small + RRF`)** | **0.643** | 0.786 | 0.863 | **0.833** | 0.812 | 30.7 ms |
| Hybrid Neural + Rerank (`mmarco-mMiniLMv2`) | 0.595 | 0.809 | 0.911 | 0.801 | 0.814 | 2680.0 ms |

**Key empirical takeaways:**
- **Multilingual dense embeddings boost semantic BO recall dramatically:** `semantic_bo` Recall@5 jumps from **0.611** (classical) to **0.889** (neural), and `semantic_es` reaches **1.000** — at **~31 ms/query on CPU**.
- **Hybrid RRF delivers the highest Recall@1 (0.643)** while preserving **1.000 Recall@5 / 1.000 MRR@5** on exact statutory references (`Artículo 1538`, `Artículo 452`).
- **Naive token-overlap reranking hurts quality** (`0.816 → 0.774` Recall@5) because it discards IDF weighting; cross-encoder reranking recovers Recall@5 (`0.911`), at a clear CPU latency cost (~2.7 s vs ~31 ms).

### 2. Two-Tier Claim Verification (`eval/verification_dataset.json`, 14 labeled legal claims)

Tier 1: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (forced to `torch.float32` on CPU — reduced 14-claim batch latency from **28.7 s → 5.3 s**, a **5.4× speedup**). Tier 2: `groq/openai/gpt-oss-120b` (invoked **only** when Tier 1 returns `neutral` or confidence `< 0.6`).

| Configuration | 3-Way Exact Accuracy | Hallucination Block Rate | LLM Calls Used | Batch Latency (CPU) |
|---|---:|---:|---:|---:|
| **Tier 1 NLI only** (zero LLM) | 85.7% (12 / 14) | **100.0%** | 0 / 14 (0%) | 5.3 s |
| **Two-Tier (NLI + Groq LLM fallback)** | **100.0% (14 / 14)** | **100.0%** | **4 / 14 (28.6%)** | **7.1 s** |

- **Empirical proof of the two-tier design:** Tier 1 resolves **71.4%** of claims locally with zero LLM calls (catching price distortion Bs 46k → Bs 95k, private-vs-public overclaim, party name swap in Clause 10, false encumbrance claim, and wrong venue Madrid → Barcelona at confidence ≥ 0.92). The 2 statutory nuance cases on Art. 552 (*imprescriptibilidad*) were classified `neutral` by Tier 1 and escalated automatically to Tier 2, which resolved both correctly with literal `span_verified=True` citations.

### 3. End-to-End Grounding & Abstention (`groq/openai/gpt-oss-120b`)

| Metric | Result | Notes |
|---|---:|---|
| **Unanswerable abstention (zero-hallucination) rate** | **100.0% (2 / 2)** | Refused out-of-corpus traps (Cochabamba rent, Commercial Code checks) |
| **Verified grounding rate on answered queries** | **94.4% (9 / 10 claims)** | 1 over-claim on `cross_01` was caught as `contradiccion_detectada` |
| **Overall answerable mean grounding (incl. abstentions)** | **56.7%** | On 2/5 sample queries where top-6 missed a target chunk, the LLM abstained honestly rather than fabricating from parametric memory |

Full reports: [`eval/results_classical.md`](eval/results_classical.md) · [`eval/results_neural.md`](eval/results_neural.md) · [`eval/results_neural.json`](eval/results_neural.json).

---

## Quickstart

### 1. Run tests, lint, and type-check (zero downloads, zero API keys)

```bash
git clone https://github.com/andresespinoza-inf/bolivian-contracts-rag.git
cd bolivian-contracts-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[api,pdf,dev]"

pytest -q                                              # 54 tests
ruff check contracts_rag tests eval examples
mypy contracts_rag
```

### 2. Launch the Interactive Web UI + FastAPI Backend

Works immediately with **Groq's free tier** (recommended — get a free key at [console.groq.com/keys](https://console.groq.com/keys)), local **Ollama**, or **no LLM** (extractive fallback + deterministic audit):

```bash
cp .env.example .env                                   # set GROQ_API_KEY (or use export below)
export GROQ_API_KEY="gsk_..."                          # optional; works without it too
export RAG_STACK="classical"                           # or "neural" after installing .[models]
uvicorn contracts_rag.api.app:app --reload
```

Open **http://127.0.0.1:8000** for the source-highlighting UI (or **http://127.0.0.1:8000/docs** for OpenAPI Swagger).

- Click any **verified / unverified / contradicted** answer segment to scroll and highlight the exact source clause or article in the right-hand document viewer.
- Click **Auditar Contrato BO (Flagship)** to trigger deterministic consent-formation party checking (`PRIMERA` vs. `DÉCIMA`).
- Toggle **Análisis de Riesgo** to evaluate private-document enforceability (`Art. 1538` vs. preamble), encumbrances, and consent formation.

### 3. Optional: CPU-friendly Neural Stack & Benchmarks

```bash
# On CPU-only laptops, install CPU PyTorch first to avoid ~2.5 GB CUDA downloads:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models]"

python eval/run_eval.py --stack classical
python eval/run_eval.py --stack neural
GROQ_API_KEY="gsk_..." python eval/run_eval.py --stack neural --with-llm
```

### 4. Docker

```bash
docker build -t bolivian-contracts-rag .
docker run -p 8000:8000 -e GROQ_API_KEY="gsk_..." bolivian-contracts-rag
```

---

## Engineering Decisions & Lessons Learned

Detailed rationale lives in [`docs/architecture-decisions.md`](docs/architecture-decisions.md). Highlights:

1. **Spanish-native model selection matters:** English-only `nli-deberta-v3-base` and EN/ZH `bge-reranker-base` degrade on Spanish legal prose. Switching to `intfloat/multilingual-e5-small` (with automatic `"query: "` / `"passage: "` prefixes), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, and `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` runs comfortably on a laptop CPU while achieving 0.917 Recall@5 and 100% hallucination blocking.
2. **Dynamic `id2label` resolution in NLI:** Hugging Face NLI models do not share a standard logit index order (`mDeBERTa-v3-xnli` is `{0: entailment, 1: neutral, 2: contradiction}` while `nli-deberta-v3-base` is `{0: contradiction, 1: entailment, 2: neutral}`). Reading `model.config.id2label` prevents silent label inversion.
3. **CPU `float32` guard for `float16` checkpoints:** Forcing `dtype=torch.float32` on CPU gave a **5.4× speedup** on `mDeBERTa-v3-xnli`.
4. **Compact citation tags + deterministic span checks:** Prompting the LLM with short tags (`C1`, `C2`, …) mapped back to UUID `chunk_id`s eliminates UUID transcription errors; `VerifyingResponseAssembler` catches any fabricated ID (`invalid_chunk_id`), and `LLMEntailmentVerifier` checks deterministically whether Tier 2's quoted `CITA:` is a literal substring of the source chunk.
5. **Real PDF quirks:** Wrapped headings (`SEXTA (OBLIGACIONES\nDE LAS PARTES).-`), case-sensitive marker matching (preventing lowercase `"la cláusula\nsegunda"` from splitting chunks), and zero silent text loss (regression-tested: sub-chunks always reconstruct the exact parent text).

---

## Repository Layout

```text
contracts_rag/
  core/          data models, CorpusStore (dedupe/filters/parent & cross-ref graph), ABC interfaces
  configs/       per-jurisdiction YAML patterns (BO_contrato, ES_contrato, BO_ley, topics)
  extractors/    RegexStructureExtractor
  ingestion/     text & optional PDF loader (pypdf)
  indexing/      BM25 (accent-normalized), TF-IDF, SentenceTransformerVectorIndex (with disk cache)
  retrieval/     RRF fusion, RRFHybridRetriever, CrossEncoderReranker, NaiveOverlapReranker
  llm/           OpenAICompatibleClient (Groq, Ollama, OpenAI, OpenRouter, vLLM)
  verifiers/     multilingual NLI Tier 1 (batched), constrained LLM Tier 2 (span-verified), TwoTier
  analysis/      deterministic party-consistency check
  contradiction/ KeywordTopicGrouper + HybridContradictionDetector + legal resolution hints
  generation/    LLMAnswerGenerator (QA + Risk Analysis) + VerifyingResponseAssembler
  pipeline.py    high-level ContractsRAGPipeline facade
  api/           FastAPI app + Pydantic v2 schemas
web/             single-file interactive source-highlighting UI
eval/            30 retrieval queries, 14 labeled NLI claims, ablation harness & published results
data/            synthetic BO/ES contracts + Bolivian Civil Code extract (zero private data)
examples/        5 runnable scripts (extraction, party audit, retrieval, NLI, full pipeline)
tests/           54 unit & integration tests (CI: pytest + ruff + mypy)
```

## Limitations

- **Corpus size:** Bundled fixtures are 2 synthetic contracts (BO, ES) and a 122-article extract of the Bolivian Civil Code (verify against official texts before relying on it).
- **OCR not included:** Scanned image PDFs require OCR upstream before text extraction.
- **Party-consistency heuristic:** Calibrated for uppercase Bolivian contract conventions; returns `not_evaluable` for other jurisdictions rather than guessing.
- **Not legal advice:** Flags and risk notes assist a lawyer's review; they are never legal conclusions.

## About

Built by **Andres Maximiliano Espinoza Romero** — Bolivian lawyer (law degree, 2022; master's in civil and family law in progress) and Computer Science student (AI & Data Science track, UMSA).

## License

MIT — see [LICENSE](LICENSE).
