# Bolivian Contracts RAG

[English](README.md) · **Español**

**RAG verificable y consciente de la estructura jurídica sobre contratos (Bolivia / multi-jurisdicción) y normativa del Código Civil** — diseñado para que cada afirmación apunte a la cláusula o artículo exacto que la respalda, y todo lo que no pueda verificarse se muestre explícitamente como **"no verificado"** en lugar de alucinar.

![ci](https://github.com/andresespinoza-inf/bolivian-contracts-rag/actions/workflows/tests.yml/badge.svg)

---

## Arquitectura

```mermaid
flowchart LR
    DOC["Contrato / Ley (.txt, .pdf)"] --> EXT["RegexStructureExtractor\n(YAML por jurisdicción)"]
    EXT --> STORE["CorpusStore\nDeduplicación SHA-256 · Filtros\nGrafo padre y referencias cruzadas"]
    STORE --> IDX["CombinedIndexer\nBM25 (sin tildes) + VectorIndex (con caché)"]
    Q["Consulta\n(Q&A o Análisis de Riesgo)"] --> RET["RRFHybridRetriever\nBM25 + Denso -> RRF -> Rerank\n+ Expansión de referencias cruzadas"]
    IDX --> RET
    RET --> GEN["LLMAnswerGenerator\n(Groq / Ollama / OpenAI-compat)\nContexto expandido al Chunk padre"]
    GEN --> VER["TwoTierEntailmentVerifier\nTier 1: NLI multilingüe (batch)\nTier 2: LLM acotado + chequeo literal de cita"]
    STORE --> DET["HybridContradictionDetector\nConsistencia de partes + NLI por tema\n+ Criterios jurídicos de resolución"]
    VER --> ASM["VerifyingResponseAssembler\nAfirmaciones segmentadas (verificado / no_verificado / contradicción)"]
    DET --> ASM
    ASM --> UI["FastAPI + Interfaz Web\ncon resaltado de fuente"]
```

## Por qué esto no es un "chat con tu PDF"

| Supuesto de un RAG genérico | Qué falla en contratos y leyes | Qué hace este sistema |
|---|---|---|
| Cortar texto cada N tokens | Separa una regla de su excepción; pierde preámbulos y referencias cruzadas | Divide por estructura jurídica (cláusula / artículo / antecedente), conserva preámbulos como `fragmento_sin_clasificar` (`confianza=baja`), sub-divide cláusulas largas por numerales/incisos y expande al `Chunk` padre al generar |
| Solo similitud semántica | Falla en citas exactas (`Artículo 1538`, `Cláusula Quinta`) y en consultas sin tildes | Retrieval híbrido (BM25 normalizado sin tildes + embeddings multilingües E5 fusionados con RRF), filtros de metadata por jurisdicción/tipo y expansión automática de referencias cruzadas (`Chunk.references_to`) |
| Confiar en las citas del LLM | Inventar un artículo o cláusula es responsabilidad profesional | Verificación en dos niveles: Tier 1 NLI multilingüe (`mDeBERTa-v3-xnli`) verifica primero cada afirmación; solo los casos ambiguos escalan a Tier 2 LLM con verificación determinista de cita literal; cualquier `chunk_id` inventado se detecta explícitamente |
| Un solo parser fijo | Los contratos bolivianos no tienen expositivos (`EXPONEN`); los españoles sí | Patrones por jurisdicción en YAML ([`configs/`](contracts_rag/configs)); agregar una jurisdicción es un cambio de datos, no de motor |
| Usar LLM para todo | Verificar si los firmantes coinciden con la Cláusula Primera es mecánico | Función determinista [`party_consistency.py`](contracts_rag/analysis/party_consistency.py) + `KeywordTopicGrouper` integrados en `HybridContradictionDetector` |

---

## Benchmarks medidos (reproducibles)

Resultados ejecutados con [`eval/run_eval.py`](eval/run_eval.py) sobre el corpus incluido (157 unidades hoja: contratos sintéticos de Bolivia y España + 122 artículos del Código Civil boliviano), **28 consultas con respuesta** + **2 trampas sin respuesta** + **14 afirmaciones jurídicas etiquetadas**, medidos en una **Surface Laptop 4 (Ryzen 5, solo CPU)**.

### 1. Ablación de Retrieval (`eval/retrieval_dataset.json`)

| Estrategia | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Latencia mediana (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| Solo BM25 (normalizado sin tildes) | 0.554 | 0.732 | 0.798 | 0.768 | 0.739 | 0.4 ms |
| TF-IDF (baseline clásico) | 0.524 | 0.804 | 0.821 | 0.750 | 0.742 | 1.9 ms |
| Híbrido Clásico (`BM25 + TF-IDF + RRF`) | 0.559 | 0.768 | 0.816 | 0.771 | 0.749 | 2.9 ms |
| Híbrido Clásico + Overlap Rerank | 0.548 | 0.762 | 0.774 | 0.750 | 0.713 | 3.9 ms |
| **Denso (`intfloat/multilingual-e5-small`)** | 0.625 | **0.893** | **0.917** | **0.833** | **0.832** | 32.0 ms |
| **Híbrido Neuronal (`BM25 + E5-small + RRF`)** | **0.643** | 0.786 | 0.863 | **0.833** | 0.812 | 30.7 ms |
| Híbrido Neuronal + Rerank (`mmarco-mMiniLMv2`) | 0.595 | 0.809 | 0.911 | 0.801 | 0.814 | 2680.0 ms |

### 2. Verificación anti-alucinación en dos niveles (`eval/verification_dataset.json`, 14 afirmaciones)

Tier 1: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (forzado a `torch.float32` en CPU: redujo el lote de **28.7 s → 5.3 s**, aceleración **5.4×**). Tier 2: `groq/openai/gpt-oss-120b` (invocado **solo** cuando Tier 1 devuelve `neutral` o confianza `< 0.6`).

| Configuración | Exactitud 3 clases | Bloqueo de alucinaciones | Llamadas al LLM | Tiempo total (CPU) |
|---|---:|---:|---:|---:|
| **Solo Tier 1 NLI** (sin LLM) | 85.7% (12 / 14) | **100.0%** | 0 / 14 (0%) | 5.3 s |
| **Dos niveles (NLI + Groq Tier 2)** | **100.0% (14 / 14)** | **100.0%** | **4 / 14 (28.6%)** | **7.1 s** |

Tier 1 resuelve localmente el **71.4%** de los casos sin gastar tokens de LLM; los 2 casos ambiguos del Art. 552 (*imprescriptibilidad*) escalan automáticamente a Tier 2, logrando **100% de exactitud** con citas literales verificadas.

### 3. Evaluación End-to-End con Groq (`openai/gpt-oss-120b`)

- **Abstención en preguntas trampa fuera de corpus:** **100.0% (2/2)** (cero alucinaciones).
- **Tasa de afirmaciones verificadas en consultas respondidas:** **94.4% (9/10)** (la afirmación restante fue detectada como `contradiccion_detectada`).
- **Promedio global sobre consultas respondibles (incluyendo abstenciones):** **56.7%** — en 2/5 consultas de muestra donde el top-6 no trajo el chunk esperado, el modelo prefirió abstenerse antes que inventar desde memoria paramétrica.

Reportes completos: [`eval/results_classical.md`](eval/results_classical.md) · [`eval/results_neural.md`](eval/results_neural.md) · [`eval/results_neural.json`](eval/results_neural.json).

---

## Inicio rápido

### 1. Tests, lint y verificación de tipos (sin descargas ni API keys)

```bash
git clone https://github.com/andresespinoza-inf/bolivian-contracts-rag.git
cd bolivian-contracts-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[api,pdf,dev]"

pytest -q                                              # 54 tests
ruff check contracts_rag tests eval examples
mypy contracts_rag
```

### 2. Levantar el backend FastAPI y la UI interactiva

Funciona con el **tier gratuito de Groq** (recomendado: [console.groq.com/keys](https://console.groq.com/keys)), con **Ollama local**, o **sin LLM** (modo extractivo + auditoría determinista):

```bash
cp .env.example .env                                   # define GROQ_API_KEY (o usa export abajo)
export GROQ_API_KEY="gsk_..."                          # opcional
export RAG_STACK="classical"                           # o "neural" tras instalar .[models]
uvicorn contracts_rag.api.app:app --reload
```

Abre **http://127.0.0.1:8000** (UI con resaltado de fuente) o **http://127.0.0.1:8000/docs** (Swagger).

### 3. Stack neuronal multilingüe y benchmarks

```bash
# En laptops sin GPU dedicada, instala PyTorch solo CPU primero (~210 MB vs ~2.5 GB):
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

## Decisiones de ingeniería y aprendizajes

El detalle completo está en [`docs/architecture-decisions.md`](docs/architecture-decisions.md). Puntos clave:

1. **Modelos nativos para español y CPU:** cambiar de modelos centrados en inglés/chino (`nli-deberta-v3-base`, `bge-reranker-base`) a `intfloat/multilingual-e5-small` (con prefijos `query:`/`passage:` y caché `.npy`), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` y `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` elevó `semantic_bo` Recall@5 de `0.611 → 0.889` corriendo en CPU (~31 ms/consulta).
2. **Lectura dinámica de `id2label` en NLI:** evita la inversión silenciosa de etiquetas entre distintos checkpoints de Hugging Face.
3. **Optimización `float32` en CPU:** forzar `dtype=torch.float32` en `mDeBERTa-v3-xnli` aceleró **5.4×** la inferencia en CPU (28.7 s → 5.3 s) sin pérdida de precisión.
4. **Salvaguardas deterministas de citas:** el generador usa tags compactos (`C1`, `C2`, …) mapeados a UUIDs reales; `VerifyingResponseAssembler` atrapa cualquier `chunk_id` inventado (`invalid_chunk_id`) y `LLMEntailmentVerifier` verifica literalmente si la `CITA:` existe en el fragmento fuente.
5. **Resiliencia a rate limits:** `OpenAICompatibleClient` interpreta `Retry-After` y el tiempo de espera devuelto por Groq en errores `429`.

---

## Estructura del repositorio

```text
contracts_rag/
  core/          modelos de datos, CorpusStore (dedupe/filtros/padre/refs), interfaces ABC
  configs/       patrones YAML por jurisdicción (BO_contrato, ES_contrato, BO_ley, topics)
  extractors/    RegexStructureExtractor
  ingestion/     carga de texto y PDF opcional (pypdf)
  indexing/      BM25 (sin tildes), TF-IDF, SentenceTransformerVectorIndex (caché en disco)
  retrieval/     RRF, RRFHybridRetriever, CrossEncoderReranker, NaiveOverlapReranker
  llm/           OpenAICompatibleClient (Groq, Ollama, OpenAI, OpenRouter, vLLM)
  verifiers/     NLI multilingüe Tier 1 (batch), LLM Tier 2 (cita verificada), TwoTier
  analysis/      verificación determinista de consistencia de partes
  contradiction/ KeywordTopicGrouper + HybridContradictionDetector + criterios jurídicos
  generation/    LLMAnswerGenerator (Q&A + Riesgo) + VerifyingResponseAssembler
  pipeline.py    fachada de alto nivel ContractsRAGPipeline
  api/           FastAPI + esquemas Pydantic v2
web/             interfaz web interactiva con resaltado de fuente
eval/            30 consultas, 14 claims etiquetados, ablación y reportes reproducibles
data/            contratos sintéticos BO/ES + extracto del Código Civil (sin datos privados)
examples/        5 scripts ejecutables
tests/           54 tests unitarios y de integración (CI: pytest + ruff + mypy)
```

## Limitaciones

- **Corpus acotado:** los fixtures incluidos son 2 contratos sintéticos (BO, ES) y un extracto de 122 artículos del Código Civil boliviano (verificar contra texto oficial antes de cualquier uso real).
- **Sin OCR:** PDFs escaneados como imagen requieren OCR previo.
- **Heurística de consistencia de partes:** calibrada para contratos bolivianos en mayúsculas; en otras jurisdicciones devuelve `not_evaluable` en lugar de adivinar.
- **No constituye asesoramiento legal:** las alertas apoyan la revisión de un abogado, no reemplazan su criterio.

## Acerca del autor

Desarrollado por **Andres Maximiliano Espinoza Romero** — abogado titulado en Bolivia (2022, maestrante en Derecho Civil y Familiar) y estudiante de Informática (mención IA y Ciencia de Datos, UMSA).

## Licencia

MIT — ver [LICENSE](LICENSE).
