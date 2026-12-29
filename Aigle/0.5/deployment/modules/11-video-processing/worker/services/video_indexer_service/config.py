# services/video_indexer_service/config.py

import os

# Kafka 配置
KAFKA_TOPIC_SAVE_REQUEST = "video-indexer-requests"
KAFKA_TOPIC_SAVE_RESULT = "video-indexer-results"
KAFKA_GROUP_ID = "video_indexer_service_group"
# Defense-in-depth alongside chunking_moments_path/contextualized_moments_path
# (file-based, not inline): the broker's own message.max.bytes/
# replica.fetch.max.bytes (05-kafka-cluster/docker-compose.yml) are raised to match.
KAFKA_MAX_REQUEST_SIZE = 10 * 1024 * 1024

# 服務配置
SERVICE_NAME = "video_indexer_service"
LOG_LEVEL = "INFO"

# Qdrant API 配置

# 重試配置
MAX_RETRIES = 3
RETRY_DELAY = 5  # 秒

# CM-4 parity: scan each moment's synthesized text, which CM-3's keyframe-only scan never covered.
GUARDRAIL_URL = os.getenv("GUARDRAIL_URL", "").strip()
VIDEO_MOMENT_TEXT_SCAN_ENABLED: bool = os.getenv("VIDEO_MOMENT_TEXT_SCAN_ENABLED", "true").lower() == "true"
VIDEO_MOMENT_TEXT_SCAN_TIMEOUT_MS: int = int(os.getenv("VIDEO_MOMENT_TEXT_SCAN_TIMEOUT_MS", "20000"))
VIDEO_MOMENT_TEXT_SCAN_FAIL_MODE: str = os.getenv("VIDEO_MOMENT_TEXT_SCAN_FAIL_MODE", "open").strip().lower()  # open: index unflagged; closed: fail the job
