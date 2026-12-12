FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8001

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN pip install --no-cache-dir --upgrade pip && \
    if [ -f services/nuhi_api/requirements.txt ]; then pip install --no-cache-dir -r services/nuhi_api/requirements.txt; fi && \
    if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi && \
    pip install --no-cache-dir fastapi "uvicorn[standard]" sqlalchemy "psycopg[binary]" psycopg2-binary langgraph langchain-groq groq python-dotenv pydantic

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir numpy pandas lightgbm gymnasium stable-baselines3

EXPOSE 8001

CMD ["sh", "-c", "uvicorn services.nuhi_api.app.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
