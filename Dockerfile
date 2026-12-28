FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/sentence_transformers

# Hugging Face Spaces menjalankan container dengan UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Instal PyTorch versi CPU lebih dulu agar image ramping & build cepat
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Salin kode inti, API, dan PDF contoh bawaan
COPY src/ ./src/
COPY api/ ./api/
COPY data/samples/ ./data/samples/

RUN mkdir -p /home/user/.cache /tmp/tanyapdf_uploads /tmp/tanyapdf_sample_cache && \
    chown -R user:user /app /home/user/.cache /tmp/tanyapdf_uploads /tmp/tanyapdf_sample_cache

USER user

# Pre-download model embedding saat build agar cold start di HF Spaces jauh lebih cepat
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]