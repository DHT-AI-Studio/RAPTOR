# Dockerfile - AI Model Lifecycle Management Platform
# Multi-stage build for optimized production deployment

# --- Stage 1: Base Image ---
# 使用一個官方的、輕量級的 Python 映像檔作為基礎
FROM python:3.10-slim

# Upgrade system packages to address vulnerabilities
RUN apt-get update && apt-get upgrade -y && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# --- 環境變數 ---
# 設定工作目錄
WORKDIR /app

# 防止 Python 寫入 .pyc 檔案
ENV PYTHONDONTWRITEBYTECODE=1
# 確保 Python 輸出是即時的，方便在 Docker logs 中查看
ENV PYTHONUNBUFFERED=1

# --- 安裝 Python 依賴 ---
# 使用 requirements.lock.txt 確保版本一致（從 uv.lock 導出）
# 這確保了與本地開發環境完全相同的依賴版本
COPY 07-ai-ml-services/requirements.lock.txt ./

# 安裝 uv 並使用鎖定文件安裝依賴
# --system: 安裝到系統 Python（Docker 容器中不需要虛擬環境）
# --no-cache: 不使用快取，確保全新安裝
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache -r requirements.lock.txt
# --- 複製應用程式程式碼 ---
# 將 src 目錄下的所有內容複製到工作目錄的 src 子目錄中
COPY 07-ai-ml-services/src ./src
# Shared tracing helper; outside /app so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

# --- 端口暴露 ---
# 我們的 FastAPI 應用預計在 8010 端口運行
ARG PORT_AI_LIFECYCLE_API=8010
ENV PORT_AI_LIFECYCLE_API=${PORT_AI_LIFECYCLE_API}
EXPOSE ${PORT_AI_LIFECYCLE_API}

# --- 啟動命令 ---
# 當容器啟動時，執行此命令來啟動 Uvicorn 伺服器
# 綁定到 0.0.0.0 以便從容器外部訪問
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT_AI_LIFECYCLE_API}"]