FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependências mínimas de sistema para pacotes científicos/onnxruntime
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Instala PyTorch + dependências do projeto (excluindo pacotes Windows-only como pywin32)
COPY requirements.txt .
RUN grep -viE "^(pywin32|torch==|torchaudio==|torchvision==)" requirements.txt > requirements.docker.txt \
    && pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cu124 \
    && pip install -r requirements.docker.txt \
    && pip install fastembed redis bcrypt PyJWT psycopg2-binary

COPY api.py rag_core.py database.py auth.py memory_store.py mlflow_router.py ./

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
