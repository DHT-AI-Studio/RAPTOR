# services/video_contextualize_service/kafka_handler.py

import asyncio
import json
import logging
import os
from typing import Any

import httpx
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.errors import KafkaError
from dotenv import load_dotenv

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(parent_dir, ".env"))
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS")

from config import (
    KAFKA_GROUP_ID,
    KAFKA_MAX_REQUEST_SIZE,
    KAFKA_TOPIC_DLQ,
    KAFKA_TOPIC_REQUEST,
    KAFKA_TOPIC_RESULT,
    TEMP_FILE_DIR,
)
from contextualize import generate_contextual_prefixes
from message_utils import MessageBuilder
from raptor_tracing import consume

logger = logging.getLogger(__name__)


class VideoContextualizeKafkaHandler:
    def __init__(self):
        self.bootstrap_servers = KAFKA_BOOTSTRAP_SERVERS
        self.service_name = "video_contextualize_service"
        logger.info("VideoContextualizeKafkaHandler initialized")

    async def start_consumer(self):
        consumer = AIOKafkaConsumer(
            KAFKA_TOPIC_REQUEST,
            bootstrap_servers=self.bootstrap_servers,
            group_id=KAFKA_GROUP_ID,
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
            max_partition_fetch_bytes=KAFKA_MAX_REQUEST_SIZE,
        )
        producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
            max_request_size=KAFKA_MAX_REQUEST_SIZE,
        )

        await consumer.start()
        await producer.start()
        logger.info("Video Contextualize Kafka consumer started, waiting for messages...")

        try:
            async for message in consumer:
                asyncio.create_task(consume(message, self.process_message(message.value, producer)))
        finally:
            await consumer.stop()
            await producer.stop()

    async def process_message(self, message: dict[str, Any], producer: AIOKafkaProducer):
        message_id = message.get("message_id", "unknown")
        try:
            logger.info("Processing message: %s", message_id)

            if not self._validate_message(message):
                await self._send_error(producer, message, "Invalid message format", "INVALID_FORMAT")
                return

            if message["target_service"] != self.service_name:
                await self._send_error(
                    producer, message,
                    f"Wrong target service: {message['target_service']}",
                    "WRONG_TARGET",
                )
                return

            if message["payload"]["action"] == "video_contextualize":
                result = await self._handle_contextualize(message)
                response = MessageBuilder.create_contextualize_result_message(message, result)
                await self._send(producer, KAFKA_TOPIC_RESULT, response)
            else:
                await self._send_error(
                    producer, message,
                    f"Unknown action: {message['payload']['action']}",
                    "UNKNOWN_ACTION",
                )

        except Exception as exc:  # noqa: BLE001 -- dispatches to multiple handlers, broad guard to still emit an error response
            logger.error("Error processing message %s: %s", message_id, exc)
            # Must go through _send_error (KAFKA_TOPIC_RESULT), not _send_to_dlq
            # (KAFKA_TOPIC_DLQ) — nothing consumes the DLQ topic, so a failure
            # sent there vanishes silently instead of reaching whatever is
            # waiting for this job's result.
            await self._send_error(producer, message, str(exc), "PROCESSING_ERROR")

    async def _handle_contextualize(self, message: dict[str, Any]) -> dict[str, Any]:
        parameters = message["payload"].get("parameters", {})
        video_id = parameters.get("video_id", "unknown")
        global_summary = parameters.get("global_summary", "")
        request_id = message["payload"].get("request_id")

        # VIE01: the orchestrator writes the per-moment list to a file rather than
        # embedding it inline -- a long video's moment list can exceed Kafka's
        # max_request_size. Left on disk (not deleted here): this consumer's
        # auto-commit isn't tied to processing success, so a redelivery after a
        # crash needs the file to still be there -- the video-cleanup cron
        # (05-kafka-cluster sibling, see video_processing's own docker-compose)
        # sweeps anything under this directory after 24h either way.
        moments_path = parameters.get("moments_path")
        moments: list[dict[str, Any]] = []
        if moments_path:
            try:
                moments = await asyncio.to_thread(self._load_json, moments_path)
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Failed to read moments_path %s: %s", moments_path, exc)

        logger.info("Contextualizing video_id=%s with %d moments", video_id, len(moments))

        try:
            enriched_moments, flagged_moment_texts = await generate_contextual_prefixes(global_summary, moments)
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.error("Contextualization failed for video_id=%s: %s", video_id, exc)
            enriched_moments = [{**m, "contextual_prefix": ""} for m in moments]
            flagged_moment_texts = []

        result_moments_path = await asyncio.to_thread(
            self._write_json, enriched_moments, f"{request_id}_moments.json")

        return {
            "request_id": request_id,
            "action": "video_contextualize",
            "status": "success",
            "parameters": {
                "video_id": video_id,
                "moments_path": result_moments_path,
                "moderation_flagged_moment_texts": flagged_moment_texts,  # CM-4 parity: flagged instead of silently discarded
                # Passthrough: orchestrator forwards these to indexer unchanged
                "summary_result_path": parameters.get("summary_result_path"),
                "video_analysis_path": parameters.get("video_analysis_path"),
                "audio_analysis_path": parameters.get("audio_analysis_path"),
                "asset_path": parameters.get("asset_path"),
                "version_id": parameters.get("version_id"),
                "status": parameters.get("status"),
                "filename": parameters.get("filename"),
            },
        }

    @staticmethod
    def _load_json(path: str) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(data: Any, filename: str) -> str:
        os.makedirs(TEMP_FILE_DIR, exist_ok=True)
        path = os.path.join(TEMP_FILE_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path

    def _validate_message(self, message: dict[str, Any]) -> bool:
        if not all(k in message for k in ("message_id", "target_service", "payload")):
            logger.error("Missing required top-level fields: %s", message)
            return False
        payload = message.get("payload", {})
        if not all(k in payload for k in ("request_id", "action")):
            logger.error("Missing required payload fields: %s", payload)
            return False
        return True

    async def _send(self, producer: AIOKafkaProducer, topic: str, message: dict[str, Any]):
        try:
            await producer.send_and_wait(topic, message)
            logger.info("Sent message %s to %s", message.get("message_id"), topic)
        except KafkaError as exc:
            logger.error("Failed to send to %s: %s", topic, exc)

    async def _send_error(self, producer, original_message, error_message, error_code):
        try:
            resp = MessageBuilder.create_error_response(original_message, error_message, error_code)
            await self._send(producer, KAFKA_TOPIC_RESULT, resp)
        except (KeyError, TypeError) as exc:
            logger.error("Failed to send error response: %s", exc)

    async def _send_to_dlq(self, producer, message, error):
        try:
            dlq_msg = MessageBuilder.create_dlq_message(message, error, message.get("retry_count", 0))
            await self._send(producer, KAFKA_TOPIC_DLQ, dlq_msg)
        except (KeyError, TypeError) as exc:
            logger.error("Failed to send to DLQ: %s", exc)
