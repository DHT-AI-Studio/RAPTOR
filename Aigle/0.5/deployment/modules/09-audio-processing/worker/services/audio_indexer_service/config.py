import os

# services/audio_indexer_service/config.py


# Kafka 配置
KAFKA_TOPIC_SAVE_REQUEST = "audio-indexer-requests"
KAFKA_TOPIC_SAVE_RESULT = "audio-indexer-results"
KAFKA_GROUP_ID = "audio_indexer_service_group"

# 服務配置
SERVICE_NAME = "audio_indexer_service"
LOG_LEVEL = "INFO"

# Qdrant API 配置

# 重試配置
MAX_RETRIES = 3
RETRY_DELAY = 5  # 秒

# CM-4 / VIE01-403
M09_MODERATION_SCAN_ENABLED: bool = os.getenv("M09_MODERATION_SCAN_ENABLED", "true").lower() == "true"
M09_MODERATION_SCAN_TIMEOUT_MS: int = int(os.getenv("M09_MODERATION_SCAN_TIMEOUT_MS", "20000"))
M09_MODERATION_SCAN_FAIL_MODE: str = os.getenv("M09_MODERATION_SCAN_FAIL_MODE", "open").strip().lower()  # open: index unflagged; closed: fail the job
GUARDRAIL_URL = os.getenv("GUARDRAIL_URL", "").strip()
