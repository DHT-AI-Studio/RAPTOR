import gc
import os
import platform
import queue
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future

import torch
import whisperx
from dotenv import load_dotenv

load_dotenv('.env')
import logging
from typing import Any

import ffmpeg
from config import ASYNC_PROCESSING_CONFIG
from langsmith import traceable
from transformers import pipeline as _hf_pipeline

logger = logging.getLogger(__name__)

# ctranslate2's aarch64 wheel has no CUDA support -- swap the ASR step only
# (see _transcribe_hf) to HF transformers' Whisper on arm64 (GX10).
_IS_ARM64 = platform.machine() in ("aarch64", "arm64")


# Known lowerCamelCase-style compound names that the fused-boundary regex below
# would otherwise incorrectly split (e.g. "OpenAI" -> "Open AI"). Re-glued after
# the blind regex runs. Extend as new false positives turn up in real audio.
_KNOWN_COMPOUNDS = [
    "OpenAI", "YouTube", "GitHub", "GitLab", "iPhone", "iPad", "iOS", "macOS",
    "eBay", "PayPal", "WeChat", "TikTok", "LinkedIn", "PowerPoint", "MacBook",
    "JavaScript", "TypeScript", "WordPress", "FaceTime", "AirPods", "WhatsApp",
    "DeepSeek", "DeepMind",
]


def _fix_fused_word_boundaries(text: str) -> str:
    """Best-effort safety net for whisperx dropping the word-separating space
    (and/or punctuation) at a sentence boundary inside a single decoded chunk.
    Not a guarantee -- can misfire on other compound proper nouns not in the
    list above, but the current unconditional break is worse."""
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'([.!?,;:])([A-Z])', r'\1 \2', text)
    for compound in _KNOWN_COMPOUNDS:
        spaced = re.sub(r'([a-z])([A-Z])', r'\1 \2', compound)
        if spaced != compound:
            text = text.replace(spaced, compound)
    return text


def _hf_chunks_to_segments(chunks: list[dict]) -> list[dict]:
    """HF ``return_timestamps=True`` chunks -> whisperx.align() input; a None timestamp carries the previous end."""
    segments: list[dict] = []
    last_end = 0.0
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        start, end = chunk.get("timestamp") or (None, None)
        start = last_end if start is None else start
        end = start if end is None else end
        segments.append({"start": start, "end": end, "text": text})
        last_end = end
    return segments


class _HFBatcher:
    """Runs concurrent single-chunk requests through the HF pipeline as one batch (identical text, ~2.5x faster at 8)."""

    def __init__(self, pipe: Any, size: int, wait_s: float, sem: threading.Semaphore, kwargs: dict[str, Any]):
        self._pipe, self._size, self._wait_s, self._sem, self._kwargs = pipe, max(1, size), wait_s, sem, kwargs
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="hf-asr-batcher").start()

    def __call__(self, audio: Any) -> dict[str, Any]:
        fut: Future = Future()
        self._q.put((audio, fut))
        return fut.result()

    def _take(self) -> list:
        items = [self._q.get()]
        deadline = time.monotonic() + self._wait_s
        while len(items) < self._size:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                items.append(self._q.get(timeout=left))
            except queue.Empty:
                break
        return items

    def _run(self, audios: list) -> list:
        with self._sem:
            if len(audios) == 1:
                return [self._pipe(audios[0], **self._kwargs)]
            try:
                return list(self._pipe(audios, batch_size=len(audios), **self._kwargs))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                logger.warning(f"OOM at ASR batch {len(audios)}, running the chunks one by one")
        return [self._run([a])[0] for a in audios]

    def _loop(self) -> None:
        while True:
            items = self._take()
            try:
                outs = self._run([a for a, _ in items])
            except Exception as e:  # noqa: BLE001 -- handed to every waiting caller, the loop must survive
                for _, fut in items:
                    fut.set_exception(e)
                continue
            for (_, fut), out in zip(items, outs):
                fut.set_result(out)


class SpeechRecognizer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"

        self.model_name = "large-v3"
        self.batch_size = 16
        self._inference_sem = threading.Semaphore(ASYNC_PROCESSING_CONFIG["max_inference_concurrency"])
        self._align_models: OrderedDict[str, tuple[Any, Any]] = OrderedDict()

        logger.info(f"Loading WhisperX model '{self.model_name}' on {self.device}")

        try:
            if _IS_ARM64:
                self.model = _hf_pipeline(
                    "automatic-speech-recognition",
                    model=f"openai/whisper-{self.model_name}",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device=self.device,
                )
                self._hf_batcher = _HFBatcher(
                    self.model, ASYNC_PROCESSING_CONFIG["hf_batch_size"], ASYNC_PROCESSING_CONFIG["hf_batch_wait_s"],
                    self._inference_sem, {"return_timestamps": True, "generate_kwargs": {"task": "transcribe"}},
                )
            else:
                self.model = whisperx.load_model(self.model_name, self.device, compute_type=self.compute_type)
            logger.info("ASR model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load WhisperX model: {e}")
            raise

    def _transcribe_whisperx(self, audio: Any) -> dict[str, Any]:
        for batch_size in [self.batch_size, self.batch_size // 2, 1]:
            try:
                with self._inference_sem:
                    result = self.model.transcribe(audio, batch_size=batch_size)
                break
            except torch.cuda.OutOfMemoryError:
                logger.warning(f"OOM at batch_size={batch_size}, retrying smaller")
                torch.cuda.empty_cache()
        else:
            raise RuntimeError("Transcription OOM at all batch sizes")

        language = result.get("language", "zh")

        # Align for word-level timestamps
        try:
            with self._inference_sem:
                align_model, metadata = self._get_align_model(language)
                result = whisperx.align(
                    result["segments"], align_model, metadata, audio, self.device,
                    return_char_alignments=False,
                )
            logger.info("Word-level alignment completed")
        except Exception as align_err:  # noqa: BLE001 -- whisperx align/torch inference spans multiple error types; degrades gracefully without word timestamps
            logger.warning(f"Alignment failed (word timestamps unavailable): {align_err}")

        # whisperx.align() drops language and has no top-level text/duration;
        # restore it so callers don't need to reconstruct from segments.
        result["language"] = language
        return result

    def _detect_language_hf(self, audio: Any) -> str | None:
        # The ASR pipeline drops the language token even with return_language=True.
        try:
            whisper = self.model.model
            feats = self.model.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                ids = whisper.detect_language(input_features=feats.to(whisper.device, dtype=whisper.dtype))
            return self.model.tokenizer.convert_ids_to_tokens([ids[0].item()])[0].strip("<|>") or None
        except (RuntimeError, ValueError, AttributeError, IndexError) as e:
            logger.warning(f"Language detection failed: {e}")
            return None

    def _get_align_model(self, language: str) -> tuple[Any, Any]:
        # Kept per language (LRU): reloading from disk per chunk was ~3/4 of amd64 ASR time
        if language in self._align_models:
            self._align_models.move_to_end(language)
            return self._align_models[language]
        logger.info(f"Loading align model for language: {language}")
        self._align_models[language] = whisperx.load_align_model(language_code=language, device=self.device)
        while len(self._align_models) > ASYNC_PROCESSING_CONFIG["align_cache_languages"]:
            evicted, _ = self._align_models.popitem(last=False)
            logger.info(f"Evicted align model for language: {evicted}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self._align_models[language]

    def _align_hf(self, segments: list[dict], audio: Any, language: str) -> list[dict]:
        model, metadata = self._get_align_model(language)
        return whisperx.align(segments, model, metadata, audio, self.device, return_char_alignments=False)["segments"]

    def _transcribe_hf(self, audio: Any) -> dict[str, Any]:
        # Segment timestamps keep SDPA; "word" forces output_attentions, ~8x slower on GB10 and drops edge words.
        batcher = getattr(self, "_hf_batcher", None)
        try:
            if batcher is not None:
                hf_result = batcher(audio)
            else:
                with self._inference_sem:
                    hf_result = self.model(audio, return_timestamps=True, generate_kwargs={"task": "transcribe"})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError("Transcription OOM")
        with self._inference_sem:
            language = self._detect_language_hf(audio) or "zh"
            segments = _hf_chunks_to_segments(hf_result.get("chunks") or [])
            if segments:
                try:
                    segments = self._align_hf(segments, audio, language)
                except Exception as align_err:  # noqa: BLE001 -- same graceful degrade as the whisperx path
                    logger.warning(f"Alignment failed (word timestamps unavailable): {align_err}")
        return {"segments": segments, "language": language}

    @traceable(run_type="llm", name="SpeechRecognizer", project_name=os.getenv("LANGSMITH_PROJECT", "audioprocess"))
    def transcribe(self, audio_path: str) -> tuple[dict[str, Any], Any]:
        """ Transcribe audio to text using WhisperX model, then align for word-level timestamps.
        Args:
            audio_path (str): Path to the audio file.
        Returns:
            tuple: (transcription_result, audio_data)
        """
        try:
            logger.info(f"Loading audio file: {audio_path}")
            audio = whisperx.load_audio(audio_path)

            logger.info("Starting transcription...")
            result = self._transcribe_hf(audio) if _IS_ARM64 else self._transcribe_whisperx(audio)

            language = result.get("language", "zh")
            logger.info(f"Transcription completed. Language detected: {language}")
            result["language"] = language

            # whisperx can drop the word-separating space itself at a sentence
            # boundary INSIDE a single ~30s chunk (not just the punctuation), e.g.
            # "...replacedThe AI...", and even when punctuation does come through
            # it can still be glued to the next word, e.g. "...finds out.So
            # what...". This has to run per-segment, before any joining: downstream
            # consumers (e.g. audio_analysis_service/result_merger.py::
            # merge_all_data) read each segment's own `text` directly, they never
            # see the joined string built below. Best-effort regex, not a
            # guarantee -- can rarely misfire on compound proper nouns (e.g.
            # "McDonald"), but the current unconditional break is worse.
            for seg in result.get("segments", []):
                seg["text"] = _fix_fused_word_boundaries(seg.get("text", "").strip())

            result["text"] = " ".join(
                seg.get("text", "") for seg in result.get("segments", [])
            )
            result["audio_info"] = {"duration": round(len(audio) / 16000, 3)}

            return result, audio

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

    def extract_audio_if_video(self, file_path: str) -> str:
        """
        如果是視頻檔案則提取音頻，否則返回原檔案路徑
        
        Args:
            file_path (str): 輸入檔案路徑
            
        Returns:
            str: 音頻檔案路徑
        """
        base_name = os.path.splitext(file_path)[0]
        audio_path = f"{base_name}.wav"
        
        try:
            probe = ffmpeg.probe(file_path)
            has_video = any(stream['codec_type'] == 'video' for stream in probe['streams'])
            
            if has_video:
                logger.info(f"Extracting audio from video: {file_path}")
                ffmpeg.input(file_path).output(
                    audio_path, 
                    ac=1,  # 單聲道
                    ar=16000  # 16kHz 採樣率
                ).run(overwrite_output=True, quiet=True)
                return audio_path
            else:
                return file_path
                
        except Exception as e:  # noqa: BLE001 -- ffmpeg probe/run mixes subprocess, JSON, and stream-parsing errors
            logger.error(f"ffmpeg probe failed for {file_path}: {e}")
            raise RuntimeError(f"ffmpeg probe failed: {e}")
    
    def process_audio_file(self, file_path: str, request_id: str) -> dict[str, Any]:
        """
        處理音頻檔案並返回結果
        
        Args:
            file_path (str): 輸入檔案路徑（可能是音頻或視頻）
            request_id (str): 請求 ID
            
        Returns:
            dict: 處理結果
        """
        extracted_audio_path = None
        
        try:
            # 檢查是否為視頻檔案，如果是則提取音頻
            audio_path = self.extract_audio_if_video(file_path)
            
            # 記錄是否創建了新的音頻檔案
            if audio_path != file_path:
                extracted_audio_path = audio_path
                logger.info(f"Audio extracted to: {audio_path}")
            
            # 執行轉錄
            result, audio_data = self.transcribe(audio_path)
            del audio_data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            return result
        except Exception as e:  # noqa: BLE001 -- whisperx/torch inference and ffmpeg span multiple error types; fail-open with logged error result
            logger.error(f"Failed to process audio file {file_path}: {e}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "error": str(e)
            }
            
        finally:
            # 清理提取的音頻檔案（如果有的話）
            if extracted_audio_path and os.path.exists(extracted_audio_path):
                try:
                    os.remove(extracted_audio_path)
                    logger.info(f"Cleaned up extracted audio file: {extracted_audio_path}")
                except OSError as cleanup_error:
                    logger.warning(f"Failed to cleanup extracted audio file: {cleanup_error}")
    
    def cleanup(self):
        """清理資源"""
        try:
            if hasattr(self, 'model'):
                del self.model
            self._align_models.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("SpeechRecognizer resources cleaned up")
        except RuntimeError as e:
            logger.error(f"Error during cleanup: {e}")
