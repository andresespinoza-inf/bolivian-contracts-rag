FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY contracts_rag ./contracts_rag
COPY data ./data
COPY web ./web

RUN pip install --no-cache-dir -e ".[api,pdf]"

ENV HOST=0.0.0.0
ENV PORT=8000
ENV RAG_STACK=classical

EXPOSE 8000

CMD ["uvicorn", "contracts_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
