# services/video_summary_service/video_summary.py

import json
import logging
from typing import Any

import opencc
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_incrementing,
)
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class _TransientInferenceError(Exception):
    """Raised by _call_inference on a non-200 status (other than a
    guardrail content-policy block, see _ContentPolicyBlockedError below)
    or an empty model response -- both are more likely transient contention
    on the shared Ollama instance (also used by other media types' summary/
    analysis services and Module 25's personal-graph extraction) than a
    permanent failure. Caught at generate_summary()'s boundary and
    converted back to the existing string-return contract; callers never
    see this type."""


class _ContentPolicyBlockedError(Exception):
    """Raised by _call_inference when module 07 returns its guardrail-block
    shape (HTTP 400, {"error_type": "PolicyViolationError", ...}) -- a
    permanent result, unlike _TransientInferenceError: retrying the exact
    same content will never succeed, so this is deliberately NOT one of
    the exception types @retry below watches for. Caught at
    generate_summary()'s boundary same as _TransientInferenceError, just
    without the pointless 3x retry first. Input-direction only (GB-6)."""

    def __init__(self, category: str | None, direction: str | None):
        self.category = category
        self.direction = direction
        super().__init__(f"內容被guardrail政策擋下 (category={category}, direction={direction})")


class VideoSummary:
    def __init__(self, model_name="gemma4:12b", max_tokens_per_batch=4000, max_summary_length=300, inference_url="http://raptor-ai-lifecycle-api:8010", think=False, num_ctx=262144):
        self.model_name = model_name
        self.max_tokens_per_batch = max_tokens_per_batch
        self.max_summary_length = max_summary_length
        self.inference_url = inference_url
        self.think = think
        self.num_ctx = num_ctx
        # revision pinned to BAAI/bge-m3's main HEAD as of 2026-10-15 (bandit B615)
        self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181")
        self.cc = opencc.OpenCC('s2twp')
    
    def load_json_data(self, file_path: str) -> Any:
        """載入JSON檔案"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")
            return None
    
    def extract_video_analysis_info(self, video_data: dict) -> tuple:
        """提取視頻分析資訊，包含 per-moment VLM descriptions"""
        event_summary = video_data.get("event_summary", "")
        frames = video_data.get("frames", [])
        moment_descriptions = video_data.get("moment_descriptions", [])

        scene_info = ""
        for frame in frames:
            timestamp = frame.get('timestamp', 'Unknown')
            ocr_text = frame.get('text', 'No text')
            if ocr_text and ocr_text.strip():
                scene_info += f"- 時間點 {timestamp}s: {ocr_text}\n"

        return event_summary, scene_info, moment_descriptions

    def sample_moment_descriptions(self, moment_descriptions: list[dict], token_budget: int) -> str:
        """
        Uniformly sample moment descriptions to stay within token budget.
        Controls visual description length regardless of video duration.
        """
        if not moment_descriptions:
            return ""

        valid = [m for m in moment_descriptions if m.get("lvlm_description", "").strip()]
        if not valid:
            return ""

        sample_size = min(5, len(valid))
        avg_tokens = sum(
            self.calculate_tokens(valid[i]["lvlm_description"])
            for i in range(0, len(valid), max(1, len(valid) // sample_size))
        ) / sample_size

        max_moments = max(1, int(token_budget / max(avg_tokens, 30)))

        if len(valid) <= max_moments:
            selected = valid
        else:
            step = len(valid) / max_moments
            selected = [valid[int(i * step)] for i in range(max_moments)]

        lines = []
        for m in selected:
            lines.append(f"- {m['start_time']:.1f}s-{m['end_time']:.1f}s: {m['lvlm_description']}")
        return "\n".join(lines)
    
    def extract_audio_analysis_info(self, audio_data: list[dict]) -> str:
        """提取音頻分析資訊"""
        audio_info = ""
        
        for segment in audio_data:
            start_time = segment.get('start_time', 0)
            text = segment.get('text', '')
            speaker = segment.get('speaker', 'Unknown')
            if text and text.strip():
                audio_info += f"- {start_time:.1f}s [{speaker}]: {text}\n"
        
        return audio_info if audio_info else "無音頻轉錄資訊。"
    
    def calculate_tokens(self, text: str) -> int:
        """計算文本的token數量"""
        try:
            return len(self.tokenizer.encode(text))
        except Exception as e:  # noqa: BLE001 -- HF tokenizer encode, failure modes vary, logged, falls back to a character-count estimate
            logger.warning(f"Token calculation error: {e}, using character count estimation")
            return len(text) // 2  # 估算
    
    def create_summary_prompt(self, event_summary: str, scene_info: str, audio_info: str) -> str:
        """創建摘要生成的prompt"""
        prompt = f'''
<background>
你是一個視訊媒體分析專家，負責整合多元資訊並且生成中文總結(Summary)。
</background>

<Goal>
請根據相關資訊的畫面文字資訊(包含時間點及OCR文字)及音頻轉錄資訊以及視覺描述總結這段影片的主要內容，
</Goal>

<Rules>
- 分析視覺描述與畫面文字資訊及音頻轉錄資訊的關聯性
- 生成詳細的中文總結(Summary)，請盡可能的保留細節。
- 以文字敘述的方式呈現，不需要條列。
- 字數限制：{self.max_summary_length}字以內
- 請用繁體中文回答
- 不要提及你自己的名字或身份
</Rules>

<Information>
##以下是相關資訊

畫面文字資訊：
{scene_info if scene_info else '無畫面文字資訊。'}

音頻轉錄資訊：
{audio_info}

視覺描述：
{event_summary if event_summary else 'No visual description available'}
</Information>
'''
        return prompt

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_incrementing(start=5, increment=5),  # 5s, then 10s between attempts
        retry=retry_if_exception_type((
            _TransientInferenceError, requests.exceptions.Timeout, requests.exceptions.RequestException,
        )),
        reraise=True,
    )
    def _call_inference(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """One inference call. Raises on anything retryable; returns the raw model response plus guardrail flag."""
        headers = {'accept': 'application/json', 'Content-Type': 'application/json'}
        response = requests.post(
            f"{self.inference_url}/inference/infer",
            json=payload,
            headers=headers,
            timeout=300  # 5分鐘超時
        )
        if response.status_code == 400:
            try:
                body = response.json()
            except ValueError:
                body = {}
            # FastAPI's HTTPException(detail={...}) nests the payload under
            # "detail" -- it is never at the top level of the response body.
            detail = body.get("detail")
            if not isinstance(detail, dict):
                detail = {}
            if detail.get("error_type") == "PolicyViolationError":
                raise _ContentPolicyBlockedError(detail.get("category"), detail.get("direction"))  # input-direction only
        if response.status_code != 200:
            raise _TransientInferenceError(f"摘要生成失敗: HTTP {response.status_code}")

        result = response.json()
        # 07 的 /inference/infer 回應統一用 "response" 這個 key 裝生成文字
        # （不管底層是 ollama 還是 hf-transformers runtime；"generated_text"
        # 只是 HF pipeline 內部中繼變數名稱，07 對外回應從未用過這個 key）
        summary = result.get('result', {}).get('response', '').strip()
        if not summary:
            logger.warning(f"未找到 response，完整回應: {json.dumps(result, ensure_ascii=False, indent=2)}")
            raise _TransientInferenceError("模型未返回有效回應")

        logger.info("\n模型回應:")
        logger.info("-" * 40)
        logger.info(summary)
        logger.info("-" * 40)
        return summary, result.get("guardrail_flag")

    def generate_summary(self, prompt: str) -> tuple[str, dict[str, Any] | None]:
        """使用本地Ollama生成摘要。回傳 (summary_text, guardrail_flag)，見 GB-6。"""
        payload = {
            "task": "text-generation-ollama",
            "engine": "ollama",
            "model_name": self.model_name,
            "data": {
                "inputs": prompt
            },
            "options": {
                "max_length": self.max_summary_length * 4,
                "temperature": 0.3,
                "num_ctx": self.num_ctx,
                "think": self.think
            },
            "on_output_block": "flag",  # GB-6: keep the summary instead of discarding it on an output block
        }

        logger.info("\n" + "="*80)
        logger.info("發送給模型的 PROMPT:")
        logger.info("="*80)
        logger.info(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        logger.info("="*80)
        logger.info("等待模型回應...")

        try:
            summary, guardrail_flag = self._call_inference(payload)
        except _ContentPolicyBlockedError as e:
            # Permanent, input-direction only -- a placeholder, not the "摘要生成失敗"/"錯誤:" failure prefix.
            logger.warning(f"摘要輸入被 guardrail 擋下: {e}")
            placeholder = f"本影片摘要因來源內容被 guardrail 判定為 {e.category or '未知'} 類別疑慮，未生成摘要"
            return placeholder, {"category": e.category, "direction": e.direction}
        except _TransientInferenceError as e:
            logger.error(f"摘要生成重試 3 次後仍失敗: {e}")
            return str(e), None
        except requests.exceptions.Timeout:
            error_msg = "摘要生成失敗: 請求超時(300秒)"
            logger.error(f"摘要生成重試 3 次後仍失敗: {error_msg}")
            return error_msg, None
        except requests.exceptions.RequestException as e:
            error_msg = f"摘要生成失敗: 連接錯誤 - {e!s}"
            logger.error(f"摘要生成重試 3 次後仍失敗: {error_msg}")
            return error_msg, None
        except Exception as e:  # noqa: BLE001 -- not a transient network/load issue (bad response shape, a bug, etc.); tenacity never retried this, fail immediately
            error_msg = f"摘要生成失敗: {e!s}"
            logger.error(error_msg)
            import traceback
            traceback.print_exc()
            return error_msg, None

        # 轉換為繁體中文
        return self.cc.convert(summary), guardrail_flag
    
    # def generate_summary(self, prompt: str) -> str:
    #     """使用本地Ollama生成摘要"""
    #     try:
    #         response = requests.post(
    #             f"{self.ollama_url}/api/generate",
    #             json={
    #                 "model": self.model_name,
    #                 "prompt": prompt,
    #                 "stream": False
    #             },
    #             timeout=300  # 5分鐘超時
    #         )
            
    #         if response.status_code == 200:
    #             result = response.json()
    #             summary = result.get('response', '').strip()
    #             summary = self.cc.convert(summary)
    #             return summary
    #         else:
    #             return f"摘要生成失敗: HTTP {response.status_code}"
                
    #     except requests.exceptions.RequestException as e:
    #         return f"摘要生成失敗: 連接錯誤 - {str(e)}"
    #     except Exception as e:
    #         return f"摘要生成失敗: {str(e)}"
    
    def process_summary(self, video_analysis_path: str, audio_analysis_path: str | None = None) -> tuple[str, dict[str, Any] | None]:
        """主要處理函數。回傳 (summary_text, guardrail_flag)，見 generate_summary()。"""
        video_data = self.load_json_data(video_analysis_path)
        if video_data is None:
            return f"錯誤: 無法載入視頻分析檔案 {video_analysis_path}", None

        audio_data = self.load_json_data(audio_analysis_path) if audio_analysis_path else None
        if audio_analysis_path and audio_data is None:
            return f"錯誤: 無法載入音頻分析檔案 {audio_analysis_path}", None

        event_summary, scene_info, moment_descriptions = self.extract_video_analysis_info(video_data)
        audio_info = self.extract_audio_analysis_info(audio_data) if audio_data else ""

        # Base prompt without visual descriptions
        base_prompt = self.create_summary_prompt("", scene_info, audio_info)
        used_tokens = self.calculate_tokens(base_prompt)

        # Fill remaining token budget with moment descriptions (uniformly sampled)
        moment_budget = max(500, self.max_tokens_per_batch - used_tokens)
        if moment_descriptions:
            event_summary = self.sample_moment_descriptions(moment_descriptions, moment_budget)
            logger.info(f"Using {len(moment_descriptions)} moment descriptions, sampled to token budget {moment_budget}")
        # fallback: use event_summary field if no moment_descriptions
        # (event_summary already set from video_data above)

        prompt = self.create_summary_prompt(event_summary, scene_info, audio_info)
        total_tokens = self.calculate_tokens(prompt)
        logger.info(f"總token數: {total_tokens} / {self.max_tokens_per_batch}")

        if total_tokens > self.max_tokens_per_batch:
            logger.warning(f"Token數({total_tokens})超過限制，壓縮內容")
            if len(scene_info) > 500:
                scene_info = scene_info[:500] + "..."
            if len(audio_info) > 800:
                audio_info = audio_info[:800] + "..."
            prompt = self.create_summary_prompt(event_summary, scene_info, audio_info)

        logger.info("開始生成視頻摘要...")
        return self.generate_summary(prompt)
