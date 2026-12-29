# services/image_indexer_service/config.py


# Kafka 配置
KAFKA_TOPIC_SAVE_REQUEST = "image-indexer-requests"
KAFKA_TOPIC_SAVE_RESULT = "image-indexer-results"
KAFKA_GROUP_ID = "image_indexer_service_group"

# 服務配置
SERVICE_NAME = "image_indexer_service"
LOG_LEVEL = "INFO"

# Qdrant API 配置

# 重試配置
MAX_RETRIES = 3
RETRY_DELAY = 5  # 秒
