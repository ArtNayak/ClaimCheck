FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.cache/huggingface
RUN useradd --create-home --uid 10001 app && mkdir -p /app/logs && chown -R app /app
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app app
COPY config config
COPY scripts scripts
COPY data/policies data/policies
COPY data/cases data/cases
RUN chown -R app /app
USER app
# downloads the embedding model into the image and builds the index
RUN python -m scripts.build_index
ENV HF_HUB_OFFLINE=1 LLM_BACKEND=rules
EXPOSE 8000
# CLAIMCHECK_API_KEYS must be set at run time (ADR-023); no default key is baked in
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
