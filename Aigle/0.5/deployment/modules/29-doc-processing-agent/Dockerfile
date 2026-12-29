FROM python:3.11-slim

WORKDIR /app

# System deps (pymupdf needs libmupdf; python-docx needs libxml2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libmupdf-dev \
        libxml2-dev \
        libxslt1-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY 29-doc-processing-agent/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY 29-doc-processing-agent/app/ ./app/
# Shared tracing helper; outside the app dir so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

ENV DA_HOST=0.0.0.0 \
    DA_PORT=8290 \
    DA_LOG_LEVEL=INFO

EXPOSE 8290

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8290/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8290"]
