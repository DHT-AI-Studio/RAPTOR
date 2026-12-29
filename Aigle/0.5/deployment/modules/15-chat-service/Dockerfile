# Chat Service Dockerfile
# Aigle Platform v0.2

FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY 15-chat-service/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY 15-chat-service/src/ /app/src/
# Shared tracing helper; outside /app so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/

# Set environment variables
ENV PYTHONPATH=/app:/opt/raptor-common
ENV PYTHONUNBUFFERED=1
ENV PYTHONWARNINGS=ignore

# Expose port
EXPOSE 8021

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8021/health || exit 1

# Run the application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8021"]
