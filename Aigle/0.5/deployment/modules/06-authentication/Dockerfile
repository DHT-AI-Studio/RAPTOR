# 選擇官方 Python 3.12 slim 版本
FROM python:3.10-slim

# 設定工作目錄
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# 複製依賴檔案
COPY 06-authentication/requirements.txt .

# 安裝依賴
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 複製專案程式碼
COPY 06-authentication/app app
# Shared tracing helper; outside the app dir so a source bind mount can't hide it (build context: deployment/modules/)
COPY common/raptor_tracing/ /opt/raptor-common/raptor_tracing/
ENV PYTHONPATH=/opt/raptor-common

# 暴露 port
EXPOSE 8800

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800"]