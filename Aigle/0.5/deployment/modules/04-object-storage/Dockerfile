FROM python:3.10-slim

WORKDIR /app

COPY 04-object-storage/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y \
    libmagic1 \
    # file \
    # build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY 04-object-storage/asset_management ./asset_management
# Shared tracing helper; outside the app dir so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

EXPOSE 8000

CMD ["uvicorn", "asset_management.endpoints:app", "--host", "0.0.0.0", "--port", "8000"]
