# services/audio_indexer_service/kafka_handler.py

import json
import logging
import os
from typing import Any

import config

# import aiohttp  -- only used by the retired ingest_to_search() below
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from dotenv import load_dotenv
from message_utils import create_response_message
from moderation_scan import scan_entries
from personal_index_publisher import _load_entries, publish_personal_index
from raptor_tracing import consume

# 計算上層資料夾的路徑
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 構建 .env 檔案的完整路徑
dotenv_path = os.path.join(parent_dir, ".env")

# 載入上層資料夾的 .env 檔案
load_dotenv(dotenv_path)
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS")
# HYBRID_SEARCH_INGEST_URL = os.getenv("HYBRID_SEARCH_INGEST_URL")  -- module 17 retired

logger = logging.getLogger(__name__)

class AudioIndexerKafkaHandler:
    def __init__(self):
        self.consumer = None
        self.producer = None
        
    async def start_consumer(self):
        """啟動 Kafka consumer"""
        self.consumer = AIOKafkaConsumer(
            config.KAFKA_TOPIC_SAVE_REQUEST,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=config.KAFKA_GROUP_ID,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True
        )
        
        self.producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        await self.consumer.start()
        await self.producer.start()
        logger.info(f"Kafka consumer started, listening to {config.KAFKA_TOPIC_SAVE_REQUEST}")
        
        try:
            async for message in self.consumer:
                await consume(message, self.process_message(message.value))
        finally:
            await self.consumer.stop()
            await self.producer.stop()
    
    async def process_message(self, message: dict[str, Any]):
        """處理接收到的訊息"""
        payload = message.get("payload", {})
        parameters = payload.get("parameters", {})
        summary_result_path = parameters.get("summary_result_path")
        try:
            logger.info(f"Received message: {message.get('message_id')}")

            if not summary_result_path:
                raise ValueError("Missing summary_result_path in parameters")

            # Module 17/20 retired -- personal-db (25) is the only index now.
            # results kept as {} (not deleted from the response message) since
            # module 17's own response shape already fell back to {} via
            # result.get("results", {}) in the commented-out ingest_to_search()
            # below, so downstream consumers of this Kafka response already
            # tolerate an empty dict here.
            results = {}
            # results = await self.ingest_to_search(summary_result_path)

            # CM-4 / VIE01-403: load entries first so we can scan before publishing
            entries = _load_entries(None, summary_result_path)

            if config.M09_MODERATION_SCAN_ENABLED and config.GUARDRAIL_URL and entries:
                _unsafe_count, flagged_chunks = await scan_entries(
                    entries,
                    config.GUARDRAIL_URL,
                    config.M09_MODERATION_SCAN_TIMEOUT_MS,
                    scan_module="09",
                    fail_mode=config.M09_MODERATION_SCAN_FAIL_MODE,
                )
                if flagged_chunks:
                    # GB-6: reported later by the orchestrator, not here (see moderation_scan.py)
                    results["moderation_flagged_chunks"] = flagged_chunks
            # Personal DB side-output (VIE01-190). Before the `finally` block
            # deletes summary_result_path — that file is the only copy of the
            # entries here. Fire-and-forget: never fails this handler.
            await publish_personal_index(
                self.producer,
                source_module="09-audio",
                entries=entries,
                correlation_id=message.get("correlation_id", ""),
            )

            # 發送成功回應
            response = create_response_message(
                message,
                status="success",
                results=results
            )

            await self.send_response(response)
            logger.info(f"Successfully processed message: {message.get('message_id')}")

        except Exception as e:  # noqa: BLE001 -- dispatch spans kafka/IO failures; already reports error downstream
            logger.error(f"Error processing message: {e}")

            # 發送錯誤回應
            response = create_response_message(
                message,
                status="failed",
                error=str(e)
            )

            await self.send_response(response)
        finally:
            if summary_result_path:
                try:
                    if os.path.exists(summary_result_path):
                        os.remove(summary_result_path)
                except OSError as cleanup_err:
                    logger.warning(f"Failed to clean up summary file {summary_result_path}: {cleanup_err}")
    
    # Module 17 retired -- kept for rollback, not deleted.
    # async def ingest_to_search(self, file_path: str) -> Dict[str, Any]:
    #     """調用 Qdrant API 保存數據"""
    #     try:
    #         async with aiohttp.ClientSession() as session:
    #             with open(file_path, 'rb') as f:
    #                 data = aiohttp.FormData()
    #                 data.add_field('file',
    #                                f,
    #                                filename=file_path.split('/')[-1],
    #                                content_type='application/json')
    #
    #                 async with session.post(HYBRID_SEARCH_INGEST_URL, data=data) as resp:
    #                     if resp.status != 200:
    #                         raise Exception(f"Qdrant API error: {resp.status}")
    #
    #                     result = await resp.json()
    #                     logger.info(f"Qdrant API response: {result}")
    #                     return result.get("results", {})
    #
    #     except Exception as e:
    #         logger.error(f"Error calling Qdrant API: {e}")
    #         raise


    async def send_response(self, response: dict[str, Any]):
        """發送回應到 Kafka"""
        try:
            await self.producer.send_and_wait(
                config.KAFKA_TOPIC_SAVE_RESULT,
                response
            )
            logger.info(f"Response sent: {response.get('message_id')}")
        except Exception as e:
            logger.error(f"Error sending response: {e}")
            raise
