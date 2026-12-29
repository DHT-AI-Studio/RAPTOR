FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY 35-inference-service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY 35-inference-service/app/ ./app/
# Shared tracing helper; outside the app dir so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

EXPOSE 8035
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8035"]
