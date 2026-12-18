FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends default-jdk-headless \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/default-java
# 1. CPU-only torch FIRST (small image)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2. Then the rest of your requirements
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 3. Bake the model into the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY src/ ./src/
COPY app/ ./app/
COPY index/economics ./index/economics
COPY reteco_data/track1_tempo/economics ./reteco_data/track1_tempo/economics

ENV RETECO_DATA=reteco_data
ENV PYTHONPATH=/app:/app/app
ENV DEVICE=cpu
ENV TORCH_THREADS=2
ENV MODEL_SLOTS=2
EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]