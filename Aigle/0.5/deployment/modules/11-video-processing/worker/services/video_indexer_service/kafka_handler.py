# services/video_indexer_service/kafka_handler.py
# Enriches each entry with moment metadata before hybrid-search upload.

import asyncio
import json
import logging
import os

# import tempfile  -- only used by the retired HYBRID_SEARCH_INGEST_URL POST in ingest_to_search()
import uuid
from datetime import datetime, timezone
from typing import Any

import config
import opencc

# import aiohttp  -- only used by the retired HYBRID_SEARCH_INGEST_URL POST in ingest_to_search()
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from dotenv import load_dotenv
from message_utils import create_response_message
from moderation_fields import with_moment_moderation, with_summary_moderation
from moment_text_scan import scan_moments
from personal_index_publisher import publish_personal_index
from raptor_tracing import consume

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(parent_dir, ".env"))
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS")
# HYBRID_SEARCH_INGEST_URL = os.getenv("HYBRID_SEARCH_INGEST_URL")  -- module 17 retired

logger = logging.getLogger(__name__)

_cc = opencc.OpenCC("s2twp")


def _load_json_file_sync(file_path: str) -> Any:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


class VideoIndexerKafkaHandler:
    def __init__(self):
        self.consumer = None
        self.producer = None

    async def start_consumer(self):
        self.consumer = AIOKafkaConsumer(
            config.KAFKA_TOPIC_SAVE_REQUEST,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=config.KAFKA_GROUP_ID,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=True,
            max_partition_fetch_bytes=config.KAFKA_MAX_REQUEST_SIZE,
        )

        self.producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            max_request_size=config.KAFKA_MAX_REQUEST_SIZE,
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

    @staticmethod
    async def _load_moments(path: str | None) -> list[dict[str, Any]]:
        if not path:
            return []
        try:
            data = await asyncio.to_thread(_load_json_file_sync, path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"Failed to load moments from {path}: {exc}")
            return []
        return data if isinstance(data, list) else []

    async def process_message(self, message: dict[str, Any]):
        payload = message.get("payload", {})
        parameters = payload.get("parameters", {})
        summary_result_path = parameters.get("summary_result_path")
        video_analysis_path: str | None = None
        audio_analysis_path: str | None = None
        chunking_moments_path: str | None = None
        contextualized_moments_path: str | None = None
        try:
            logger.info(f"Received message: {message.get('message_id')}")

            if not summary_result_path:
                raise ValueError("Missing summary_result_path in parameters")

            # VIE01: both moment lists scale with video length and are passed as a
            # file path, not embedded inline -- see MOMENTS_DIR's comment in
            # video_orchestrator_service/config.py. A missing/unreadable path
            # degrades to an empty list, same as the old inline default.
            chunking_moments_path = parameters.get("chunking_moments_path")
            chunking_moments: list[dict[str, Any]] = await self._load_moments(chunking_moments_path)
            video_analysis_path = parameters.get("video_analysis_path")
            audio_analysis_path = parameters.get("audio_analysis_path")
            logger.info(f"[DEBUG] video_analysis_path={video_analysis_path}, exists={video_analysis_path and os.path.exists(video_analysis_path)}")
            contextualized_moments_path = parameters.get("contextualized_moments_path")
            contextualized_moments: list[dict[str, Any]] = await self._load_moments(contextualized_moments_path)
            filename: str = parameters.get("filename", "")
            asset_path: str = parameters.get("asset_path", "")
            version_id: str = parameters.get("version_id", "")
            status: str = parameters.get("status", "active")
            branch_id: str = payload.get("user_id", "")

            results = await self.ingest_to_search(
                summary_result_path, chunking_moments,
                video_analysis_path, audio_analysis_path,
                filename, asset_path, version_id, status,
                contextualized_moments=contextualized_moments,
                branch_id=branch_id,
            )

            published_moments = with_moment_moderation(contextualized_moments or chunking_moments, chunking_moments)
            # CM-4 parity: scan each moment's synthesized text; reported from video_orchestrator_service once indexing is done.
            if config.VIDEO_MOMENT_TEXT_SCAN_ENABLED and config.GUARDRAIL_URL and published_moments:
                _unsafe_count, flagged_moment_texts = await scan_moments(
                    published_moments,
                    config.GUARDRAIL_URL,
                    config.VIDEO_MOMENT_TEXT_SCAN_TIMEOUT_MS,
                    fail_mode=config.VIDEO_MOMENT_TEXT_SCAN_FAIL_MODE,
                )
                if flagged_moment_texts:
                    results["moderation_flagged_moment_texts"] = flagged_moment_texts

            # Personal DB side-output (VIE01-190). Unlike 09/10 this module
            # holds the whole-asset fields directly, so they are passed rather
            # than sniffed out of the entries. Fire-and-forget: never fails
            # this handler.
            #
            # entries=summary_entries (not entries_path=summary_result_path)
            # -- unlike 09/10/12 (where entries_path points at the exact same
            # enriched entries that went to Module 17), summary_result_path
            # for video is raw, pre-enrichment content: a mix of the summary
            # entry and one entry per individual ASR sentence, never itself
            # sent to 17 (ingest_to_search() reads it but writes the real
            # enriched content -- summary + moment_text_entries -- to a
            # different path). Passing the whole file as entries_path
            # published every one of those raw per-sentence entries as a
            # second, duplicate Chunk per sentence alongside the real
            # per-moment Chunk from `moments`, for every video ever indexed
            # since VIE01-190 -- fixed by dropping entries_path entirely.
            # That fix was too broad: summary_result_path's first entry is
            # the one genuinely valuable thing in that file (the whole-video
            # summary, embedding_type="summary" -- video_summary_service
            # always prepends it), and dropping entries_path took that with
            # it. ingest_to_search() already extracts just this entry via
            # _enrich_summary() for the Module 17 path; reuse that same
            # result (now returned as summary_entries) here instead of
            # re-deriving it a second time.
            await publish_personal_index(
                self.producer,
                source_module="11-video",
                # CM-3: the video's moderation rollup rides on the summary entry,
                # each moment's own flags on its moment.
                entries=with_summary_moderation(results.get("summary_entries", []),
                                                parameters.get("moderation_flags")),
                moments=published_moments,
                branch_id=branch_id,
                asset_path=asset_path,
                version_id=version_id,
                correlation_id=message.get("correlation_id", ""),
            )

            response = create_response_message(message, status="success", results=results)
            await self.send_response(response)
            logger.info(f"Successfully processed message: {message.get('message_id')}")

        except Exception as e:  # noqa: BLE001 -- spans Module 25 publish, file I/O, and Kafka send; already logged + error response sent
            logger.error(f"Error processing message: {e}")
            response = create_response_message(message, status="error", error=str(e))
            await self.send_response(response)
        finally:
            for cleanup_path in [summary_result_path, video_analysis_path, audio_analysis_path,
                                  chunking_moments_path, contextualized_moments_path]:
                if cleanup_path:
                    try:
                        if os.path.exists(cleanup_path):
                            os.remove(cleanup_path)
                    except OSError as cleanup_err:
                        logger.warning(f"Failed to clean up file {cleanup_path}: {cleanup_err}")

    async def ingest_to_search(
        self,
        file_path: str,
        chunking_moments: list[dict[str, Any]] | None = None,
        video_analysis_path: str | None = None,
        audio_analysis_path: str | None = None,
        filename: str = "",
        asset_path: str = "",
        version_id: str = "",
        status: str = "active",
        contextualized_moments: list[dict[str, Any]] | None = None,
        branch_id: str = "",
    ) -> dict[str, Any]:
        """
        Read summary JSON, keep only the summary entry,
        then build one text entry per 10-second moment (OCR+ASR+LVLM).

        Module 17 (the actual HYBRID_SEARCH_INGEST_URL upload) retired -- the
        local enrichment steps below are kept as-is, not just commented out
        with the rest, because their output is a real dependency of a caller
        that is NOT retired: process_message() reads results["summary_entries"]
        to feed publish_personal_index() (module 25's side-output, published
        in-memory via Kafka -- never through a file on disk).

        results["records_path"] used to point at a file written for
        video_graph_service to consume; that reader is retired too (commented
        out in module 20's own kafka_handler.py) and nothing else reads this
        path, so the write itself was dropped below (confirmed unbounded disk
        leak otherwise -- nothing ever cleaned these files up). The path is
        still computed and returned under the same key, in case something
        still inspects it without expecting the file to exist.
        """
        try:
            data = await asyncio.to_thread(_load_json_file_sync, file_path)

            summary_entries = self._enrich_summary(data, video_analysis_path, branch_id=branch_id)
            moment_text_entries = self._build_moment_text_entries(
                chunking_moments or [],
                video_analysis_path,
                audio_analysis_path,
                filename, asset_path, version_id, status,
                contextualized_moments=contextualized_moments or [],
                branch_id=branch_id,
            )

            enriched = summary_entries + moment_text_entries
            logger.info(f"Total entries: {len(enriched)} (summary + {len(moment_text_entries)} moments)")

            if os.getenv("DEBUG_DUMP_PAYLOAD", "").lower() in ("1", "true", "yes"):
                # version_id-keyed, not random -- but this only runs when an
                # operator explicitly opts into a debug env var, and
                # version_id here is an internal Kafka message field, not
                # directly attacker-supplied.
                debug_dir = "/tmp/media_processing/video_processing/qdrant_debug"  # nosec B108
                os.makedirs(debug_dir, exist_ok=True)
                debug_path = os.path.join(debug_dir, f"{version_id}_qdrant_payload.json")
                with open(debug_path, "w", encoding="utf-8") as dbf:  # noqa: ASYNC230 -- debug-only, gated behind DEBUG_DUMP_PAYLOAD env var, off by default
                    json.dump(enriched, dbf, indent=2, ensure_ascii=False)
                logger.info(f"[DEBUG] Qdrant payload saved to: {debug_path}")

            # Was: write enriched records to a file for video_graph_service to
            # consume (Kafka's max_request_size can't take the full list for
            # a long video). That reader is retired (commented out in module
            # 20's own kafka_handler.py), and nothing else reads this path --
            # module 25's side-output above goes through summary_entries
            # in-memory, never through records_path. Confirmed unused, so
            # stopped actually writing it (it was an unbounded disk leak,
            # nothing ever cleaned these files up) while leaving the path
            # computed and returned below, unchanged, in case something
            # still inspects the key without touching the file.
            graph_records_dir = "/tmp/media_processing/video_processing/graph_records"  # nosec B108
            records_path = os.path.join(graph_records_dir, f"{version_id}_graph_records.json")
            # os.makedirs(graph_records_dir, exist_ok=True)
            # with open(records_path, "w", encoding="utf-8") as rf:
            #     json.dump(enriched, rf, ensure_ascii=False)

            return {
                "records_path": records_path,
                "text_entries": moment_text_entries[:100],
                "summary_entries": summary_entries,
            }

            # if not HYBRID_SEARCH_INGEST_URL:
            #     logger.info("[DEBUG] HYBRID_SEARCH_INGEST_URL not set — skipping upload (dry-run)")
            #     return {"dry_run": True, "total_entries": len(enriched), "debug_file": debug_path, "records_path": records_path, "text_entries": moment_text_entries[:100], "summary_entries": summary_entries}
            #
            # tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json")
            # try:
            #     with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp:
            #         json.dump(enriched, tmp, ensure_ascii=False)
            #
            #     async with aiohttp.ClientSession() as session:
            #         with open(tmp_path, "rb") as f:
            #             form = aiohttp.FormData()
            #             form.add_field(
            #                 "file", f,
            #                 filename=os.path.basename(file_path),
            #                 content_type="application/json",
            #             )
            #             async with session.post(HYBRID_SEARCH_INGEST_URL, data=form) as resp:
            #                 if resp.status != 200:
            #                     raise Exception(f"Search API error: {resp.status}")
            #                 result = await resp.json()
            #                 logger.info(f"Search API response: {result}")
            #                 return {**result.get("results", {}), "records_path": records_path, "text_entries": moment_text_entries[:100], "summary_entries": summary_entries}
            # finally:
            #     os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Error calling search ingest API: {e}")
            raise

    def _enrich_summary(
        self,
        data: Any,
        video_analysis_path: str | None = None,
        branch_id: str = "",
    ) -> list[dict[str, Any]]:
        """Keep only the summary entry; summary was built by video_summary_service from OCR+ASR+LVLM."""
        if not isinstance(data, list):
            return []
        entries = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            if entry.get("payload", entry).get("embedding_type") != "summary":
                continue
            if branch_id:
                entry = dict(entry)
                entry["payload"] = {**entry.get("payload", {}), "branch_id": branch_id}
            entries.append(entry)
        return entries

    def _assign_asr_to_moment(
        self,
        audio_chunks: list[dict[str, Any]],
        start: float,
        end: float,
    ):
        """
        Use word-level timestamps to precisely extract ASR text within a moment window.
        Falls back to segment center-point if no word timestamps available.
        Returns (asr_text, speaker).
        """
        words_in_moment = []
        speakers_in_moment = []

        for segment in audio_chunks:
            if not isinstance(segment, dict):
                continue
            speaker = segment.get("speaker")
            words = segment.get("words", [])

            if words:
                for w in words:
                    word_start = float(w.get("start", -1))
                    if start <= word_start < end:
                        words_in_moment.append(w.get("word", ""))
                        if speaker:
                            speakers_in_moment.append(speaker)
            else:
                seg_start = float(segment.get("start_time", 0))
                seg_end = float(segment.get("end_time", 0))
                center = (seg_start + seg_end) / 2
                if start <= center < end and segment.get("text"):
                    words_in_moment.append(segment["text"])
                    if speaker:
                        speakers_in_moment.append(speaker)

        asr_text = _cc.convert("".join(words_in_moment))
        speakers = list(dict.fromkeys(speakers_in_moment))
        speaker = speakers[0] if len(speakers) == 1 else ", ".join(speakers) if speakers else "Unknown"
        return asr_text, speaker

    def _build_moment_text_entries(
        self,
        chunking_moments: list[dict[str, Any]],
        video_analysis_path: str | None,
        audio_analysis_path: str | None,
        filename: str,
        asset_path: str,
        version_id: str,
        status: str,
        contextualized_moments: list[dict[str, Any]] | None = None,
        branch_id: str = "",
    ) -> list[dict[str, Any]]:
        """Build one text entry per 10-second moment with combined OCR + ASR + LVLM text.
        When contextualized_moments is provided, prepends [上下文補充] prefix (Contextual RAG).
        """
        if not chunking_moments:
            return []

        # Build contextual_prefix lookup: moment_index → prefix
        prefix_map: dict[int, str] = {}
        for cm in (contextualized_moments or []):
            idx = cm.get("moment_index")
            if idx is not None:
                prefix_map[idx] = cm.get("contextual_prefix", "")
        if prefix_map:
            logger.info(f"Contextual prefixes available for {len(prefix_map)} moments")

        # Load video analysis (OCR frames + per-moment LVLM descriptions)
        video_frames = []
        moment_desc_map: dict = {}
        if video_analysis_path and os.path.exists(video_analysis_path):
            try:
                with open(video_analysis_path, "r", encoding="utf-8") as f:
                    va = json.load(f)
                video_frames = va.get("frames", [])
                for md in va.get("moment_descriptions", []):
                    moment_desc_map[md.get("moment_index")] = md.get("lvlm_description", "")
                logger.info(f"Loaded {len(moment_desc_map)} per-moment VLM descriptions")
            except (OSError, json.JSONDecodeError) as e:
                logger.warning(f"Failed to load video analysis: {e}")

        # Load audio analysis
        audio_chunks = []
        if audio_analysis_path and os.path.exists(audio_analysis_path):
            try:
                with open(audio_analysis_path, "r", encoding="utf-8") as f:
                    audio_chunks = json.load(f)
                if not isinstance(audio_chunks, list):
                    audio_chunks = []
            except (OSError, json.JSONDecodeError) as e:
                logger.warning(f"Failed to load audio analysis: {e}")

        upload_time = datetime.now(timezone.utc).isoformat()
        entries = []

        for moment in chunking_moments:
            start = moment.get("start_time", 0.0)
            end = moment.get("end_time", 0.0)
            moment_index = moment.get("moment_index", 0)

            # OCR: frames whose timestamp falls within [start, end)
            moment_frames = sorted(
                [f for f in video_frames
                 if isinstance(f, dict) and start <= f.get("timestamp", -1) < end and f.get("text")],
                key=lambda f: f.get("timestamp", 0)
            )
            ocr_parts = [f"frame{i+1}:{{{f['text']}}}" for i, f in enumerate(moment_frames)]
            ocr_text = ", ".join(ocr_parts)

            # ASR: word-level timestamp slicing
            asr_text, speaker = self._assign_asr_to_moment(audio_chunks, start, end)

            # Per-moment LVLM description
            lvlm_description = moment_desc_map.get(moment_index, "")

            parts = []
            if ocr_text:
                parts.append(f"ocr:{{{ocr_text}}}")
            if asr_text:
                parts.append(f"asr:{{{asr_text}}}")
            if lvlm_description:
                parts.append(f"lvlm:{{{lvlm_description}}}")
            combined = " / ".join(parts)
            if not combined:
                continue

            # Contextual RAG: prepend contextual_prefix when available
            contextual_prefix = prefix_map.get(moment_index, "")
            if contextual_prefix:
                combined = f"contextual:{{{contextual_prefix}}} / {combined}"

            entries.append({
                "id": str(uuid.uuid4()),
                "payload": {
                    "video_id": f"{filename}_moment_{moment_index}",
                    "text": combined,
                    "filename": filename,
                    "chunk_index": moment_index,
                    "start_time": str(start),
                    "end_time": str(end),
                    "speaker": speaker,
                    "type": "videos",
                    "source": filename.rsplit('.', 1)[-1].lower(),
                    "upload_time": upload_time,
                    "embedding_type": "text",
                    "asset_path": asset_path,
                    "version_id": version_id,
                    "branch_id": branch_id,
                    "status": status,
                },
            })

        logger.info(f"Built {len(entries)} moment text entries")
        return entries

    async def send_response(self, response: dict[str, Any]):
        try:
            await self.producer.send_and_wait(config.KAFKA_TOPIC_SAVE_RESULT, response)
            logger.info(f"Response sent: {response.get('message_id')}")
        except Exception as e:
            logger.error(f"Error sending response: {e}")
            raise
