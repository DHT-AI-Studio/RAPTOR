# services/document_indexer_service/kafka_handler.py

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
from pii_scan import scan_chunks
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


def _contextual_block_flagged_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """CM-4 parity: picks up the contextual_block_categories marker document_analysis.py stamps on a blocked batch's chunks."""
    flagged = []
    for entry in chunks:
        payload = entry.get("payload", entry)
        categories = payload.pop("contextual_block_categories", None)
        chunk_id, branch_id = entry.get("id"), payload.get("branch_id")
        version_id, asset_path = payload.get("version_id"), payload.get("asset_path")
        if categories and chunk_id and branch_id and version_id and asset_path:
            flagged.append({"chunk_id": chunk_id, "branch_id": branch_id, "version_id": version_id,
                            "asset_path": asset_path, "categories": categories})
    return flagged


class DocumentIndexerKafkaHandler:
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

            # Side-output for downstream consumers (Module 25's personal index)
            flagged_chunks = await self._publish_side_outputs(message, parameters, results)
            if flagged_chunks:
                results["moderation_flagged_chunks"] = flagged_chunks  # GB-6

            # 發送成功回應
            response = create_response_message(
                message,
                status="success",
                results=results
            )

            await self.send_response(response)
            logger.info(f"Successfully processed message: {message.get('message_id')}")

        except Exception as e:  # noqa: BLE001 -- spans side-output dict access, Kafka send and PII-scan HTTP; already logged + reported as failed response
            logger.error(f"Error processing message: {e}")

            response = create_response_message(
                message,
                status="failed",
                error=str(e)
            )

            await self.send_response(response)

        finally:
            # Clean up summary result file after ingest (chunks are now in Qdrant)
            if summary_result_path:
                try:
                    if os.path.exists(summary_result_path):
                        os.remove(summary_result_path)
                        logger.info(f"Cleaned up summary result file: {summary_result_path}")
                except OSError as cleanup_err:
                    logger.warning(f"Failed to cleanup summary result file: {cleanup_err}")
    
    async def _publish_side_outputs(
        self,
        original_message: dict[str, Any],
        parameters: dict[str, Any],
        qdrant_results: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Publish the chunks to Module 25 (personal-index-requests); returns chunks flagged by the moderation scan (GB-6).

        The document-graph-requests side-output is gone with document_graph_service
        (retired, temporal plan P12): it was gated on parameters["chunks"], which
        document_orchestrator_service never populates, so it never sent anything.
        Module 25's temporal job now builds documents' entities and temporal facts
        from the chunks published below."""
        # parameters["chunks"] is always empty (see above) -- fall back to reading
        # summary_result_path directly. _load_entries() already exists for exactly
        # this case (09/10's own entries_path fallback) -- reuse it rather than
        # re-reading the file with new logic.
        chunks = parameters.get("chunks") or _load_entries(None, parameters.get("summary_result_path"))
        if not chunks:
            logger.warning(
                "_publish_side_outputs: no chunks in parameters or summary_result_path=%s",
                parameters.get("summary_result_path"))
            return []

        # opensearch-index-requests feeds module 17's OpenSearch index,
        # retired along with the direct ingest_to_search() call above. (Restoring it
        # needs the message envelope `base` this method used to build as well.)
        # if chunks:
        #     index_msg = {**base, "payload": {"parameters": {"chunks": chunks}}}
        #     try:
        #         await self.producer.send_and_wait(config.KAFKA_TOPIC_INDEX_REQUEST, index_msg)
        #         logger.info(f"Published {len(chunks)} chunks to {config.KAFKA_TOPIC_INDEX_REQUEST}")
        #     except Exception as e:
        #         logger.warning(f"Failed to publish opensearch side-output: {e}")

        # GD-6 / VIE01-251: mark chunks containing PII (pii_detected) before
        # they reach Module 25. Fail-open -- never blocks ingestion.
        if config.M12_PII_SCAN_ENABLED and config.GUARDRAIL_URL:
            await scan_chunks(chunks, config.GUARDRAIL_URL, config.M12_PII_SCAN_TIMEOUT_MS)

        # CM-4 / VIE01-403: content moderation category scan, fail-open by default.
        flagged_chunks: list[dict[str, Any]] = []
        if config.M12_MODERATION_SCAN_ENABLED and config.GUARDRAIL_URL:
            _unsafe_count, flagged_chunks = await scan_entries(
                chunks, config.GUARDRAIL_URL, config.M12_MODERATION_SCAN_TIMEOUT_MS, scan_module="12",
                fail_mode=config.M12_MODERATION_SCAN_FAIL_MODE)
        flagged_chunks += _contextual_block_flagged_chunks(chunks)

        # Personal DB side-output (VIE01-190). Fire-and-forget.
        await publish_personal_index(
            self.producer,
            source_module="12-document",
            entries=chunks,
            branch_id=original_message.get("payload", {}).get("user_id", ""),
            asset_path=parameters.get("asset_path", ""),
            version_id=parameters.get("version_id", ""),
            correlation_id=original_message.get("correlation_id", ""),
        )
        return flagged_chunks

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
