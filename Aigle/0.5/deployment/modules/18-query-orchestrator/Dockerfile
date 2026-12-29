FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY 18-query-orchestrator/requirements.txt .
# sentence-transformers pulls in torch with no pin of its own -- PyPI's
# default wheel bundles a CUDA runtime newer than this deployment's host
# driver supports, so torch.cuda.is_available() silently comes back False
# and embedding falls back to CPU. Pin the same torch+cu128 build as
# 08-media-worker/17-hybrid-search instead -- confirmed working with real
# GPU memory usage on this host (09/10/11/12, which share module 08's
# image, via ./deploy.sh --status).
RUN pip install --no-cache-dir "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# faiss-cpu's AVX512 auto-detection is unreliable on this deployment's CPU
# (virtualized, no real AVX512) -- it still tries to load the AVX512-compiled
# module and SIGILLs the first time it actually runs. Deleting the file makes
# faiss's own loader hit ImportError and cleanly fall back to AVX2 instead,
# which this CPU does support. Verified: faiss still works correctly with
# just this file removed (IndexFlatIP add/search both still pass).
RUN find /usr/local/lib -name '_swigfaiss_avx512*.so' -delete

COPY 18-query-orchestrator/app/ ./app/
# Shared tracing helper; outside /app so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
