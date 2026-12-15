FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/opt/huggingface \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libenchant-2-2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.9.0" \
    && pip install --no-cache-dir -r requirements.txt

RUN python -m spacy download en_core_web_sm \
    && python -m nltk.downloader -d "$NLTK_DATA" gutenberg punkt punkt_tab reuters \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY . .

RUN mkdir -p /app/data/input /app/cache

ENTRYPOINT ["python", "core/atlas.py"]
CMD ["--help"]