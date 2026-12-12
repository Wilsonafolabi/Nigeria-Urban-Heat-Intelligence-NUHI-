FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8001

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r services/nuhi_api/requirements.txt && \
    pip install --no-cache-dir langgraph langchain-groq groq psycopg2-binary

EXPOSE 8001

CMD ["sh", "-c", "uvicorn services.nuhi_api.app.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
