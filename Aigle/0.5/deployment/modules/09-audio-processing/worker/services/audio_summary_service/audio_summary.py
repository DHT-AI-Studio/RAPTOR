# services/audio_summary_service/audio_summary.py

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


def _is_failed_summary(text: str) -> bool:
    """True if `text` is one of this service's own error-marker strings
    (see generate_summary()/process_summary()'s early-return branches)
    rather than a real generated summary. process_summary()'s multi-layer
    loop checks this after every batch/layer call and skips (does not
    append) a hit, rather than feeding it into the next layer's combine
    prompt -- an LLM would otherwise happily paraphrase it into something
    that no longer starts with a recognizable error prefix, silently
    defeating this same check further up the chain (kafka_handler.py's
    final result check). One failed/blocked batch doesn't fail the whole
    file; only running out of batches entirely at some layer does (see the
    `if not batch_summaries/new_summaries` checks right after each loop)."""
    return text.startswith(("錯誤:", "摘要生成失敗"))


class AudioSummary:
    def __init__(self, model_name="gemma4:12b", max_tokens_per_batch=1600, max_summary_length=200, inference_url="http://raptor-ai-lifecycle-api:8010", think=False, num_ctx=262144):
        self.model_name = model_name
        self.max_tokens_per_batch = max_tokens_per_batch
        self.max_summary_length = max_summary_length
        self.inference_url = inference_url
        self.think = think
        self.num_ctx = num_ctx
        self.cc = opencc.OpenCC('s2twp')
    
    def load_audio_data(self, file_path: str) -> list[dict]:
        """載入音訊分析結果檔案"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def extract_audio_info(self, data: list[dict]) -> tuple:
        """提取音訊資訊和標籤"""
        audio_info = ""
        all_labels = set()
        
        for item in data:
            payload = item.get("payload", {})
            start_time = payload.get("start_time", "0")
            speaker = payload.get("speaker", "Unknown")
            text = payload.get("text", "")
            labels = payload.get("audio_labels", [])
            
            audio_info += f"- {start_time}s [{speaker}]: {text}\n"
            all_labels.update(labels)
        
        return audio_info, list(all_labels)
    
    def calculate_tokens(self, text: str) -> int:
        # Heuristic: CJK chars ~1 token each, ASCII/space ~0.25 token each.
        # Avoids loading a HuggingFace tokenizer into CPU memory just for batch splitting.
        cjk = sum(1 for c in text if '一' <= c <= '鿿')
        other = len(text) - cjk
        return cjk + max(1, other // 4)
    
    def split_into_batches(self, audio_info: str) -> list[str]:
        """將音訊資訊分批處理，確保每批不超過token限制"""
        lines = audio_info.strip().split('\n')
        batches = []
        current_batch = ""
        
        for line in lines:
            test_batch = current_batch + line + '\n'
            if self.calculate_tokens(test_batch) > self.max_tokens_per_batch:
                if current_batch:  # 如果當前批次不為空，保存它
                    batches.append(current_batch.strip())
                    current_batch = line + '\n'
                else:  # 如果單行就超過限制，強制添加
                    batches.append(line)
                    current_batch = ""
            else:
                current_batch = test_batch
        
        if current_batch.strip():
            batches.append(current_batch.strip())
        
        return batches
    
    def generate_summary(self, content: str, is_final=False) -> tuple[str, dict[str, Any] | None]:
        """使用本地Ollama生成摘要。回傳 (summary_text, guardrail_flag)，見 GB-6。"""
        if is_final:
            prompt = f"""請將以下內容整合成一個簡潔的摘要，限制在{self.max_summary_length}字以內，概述音訊的主要內容：

{content}

摘要要求：
- 字數限制：{self.max_summary_length}字以內
- 概述音訊的主要內容和重點
- 保持客觀和準確
- 請用繁體中文回答"""
        else:
            prompt = f"""請對以下音訊內容進行詳細摘要，保留重要細節和時間點：

{content}

摘要要求：
- 保留重要的時間點和說話者資訊
- 詳細描述內容要點
- 不要添加額外說明，只根據內容進行摘要
- 請用繁體中文回答
- 不要提及你自己的名字或身份"""
        payload = {
            "task": "text-generation-ollama",
            "engine": "ollama",
            "model_name": self.model_name,
            "data": {
                "inputs": prompt
            },
            "options": {
                "max_length": self.max_summary_length if is_final else 200,
                "temperature": 0.3,
                "num_ctx": self.num_ctx,
                "think": self.think
            },
            "on_output_block": "flag",  # GB-6: keep the summary instead of discarding it on an output block
        }

        try:
            summary, guardrail_flag = self._call_inference(payload)
        except _ContentPolicyBlockedError as e:
            # Permanent, input-direction only -- category returned for process_summary() to report (GB-6).
            logger.warning(f"摘要生成被 guardrail 擋下: {e}")
            return f"摘要生成失敗: {e}", {"category": e.category, "direction": e.direction}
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
        except Exception as e:  # noqa: BLE001 -- last-resort after all known transient/policy types handled above; detail preserved in the returned message, not lost
            # Not a transient network/load issue -- tenacity never retried this.
            return f"摘要生成失敗: {e!s}", None

        # 轉換為繁體中文
        return self.cc.convert(summary), guardrail_flag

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
                raise _ContentPolicyBlockedError(detail.get("category"), detail.get("direction"))
        if response.status_code != 200:
            raise _TransientInferenceError(f"摘要生成失敗: HTTP {response.status_code}")

        result = response.json()
        # 07 的 /inference/infer 回應統一用 "response" 這個 key 裝生成文字
        # （不管底層是 ollama 還是 hf-transformers runtime；"generated_text"
        # 只是 HF pipeline 內部中繼變數名稱，07 對外回應從未用過這個 key）
        summary = result.get('result', {}).get('response', '').strip()
        if not summary:
            logger.warning(f"警告: 未找到 response，完整回應: {json.dumps(result, ensure_ascii=False, indent=2)}")
            raise _TransientInferenceError("模型未返回有效回應")
        return summary, result.get("guardrail_flag")
        
        # try:
        #     response = requests.post(
        #         f"{self.ollama_url}/api/generate",
        #         json={
        #             "model": self.model_name,
        #             "prompt": prompt,
        #             "stream": False
        #         },
        #         timeout=300  # 5分鐘超時
        #     )
            
        #     if response.status_code == 200:
        #         result = response.json()
        #         summary = result.get('response', '').strip()
        #         summary = self.cc.convert(summary)
        #         return summary
        #     else:
        #         return f"摘要生成失敗: HTTP {response.status_code}"
                
        # except requests.exceptions.RequestException as e:
        #     return f"摘要生成失敗: 連接錯誤 - {str(e)}"
        # except Exception as e:
        #     return f"摘要生成失敗: {str(e)}"
    
    def process_summary(self, file_path: str) -> tuple[str, dict[str, Any] | None]:
        """主要處理函數。回傳 (summary_text, guardrail_flag)，見 GB-6。"""
        # 載入數據
        try:
            data = self.load_audio_data(file_path)
        except FileNotFoundError:
            return f"錯誤: 找不到檔案 {file_path}", None
        except json.JSONDecodeError:
            return f"錯誤: 檔案 {file_path} 不是有效的JSON格式", None

        if not data:
            return "無音訊數據可供摘要", None

        # 提取音訊資訊和標籤
        audio_info, labels = self.extract_audio_info(data)

        # 添加標籤資訊
        labels_info = f"音訊類別標籤: {', '.join(labels)}\n\n" if labels else ""
        full_content = labels_info + audio_info

        # 計算總token數
        total_tokens = self.calculate_tokens(full_content)
        logger.info(f"總token數: {total_tokens}")

        if total_tokens <= self.max_tokens_per_batch:
            # 單次摘要
            logger.info("執行單次摘要...")
            summary, flag = self.generate_summary(full_content, is_final=True)
            if flag and _is_failed_summary(summary):
                return self._all_batches_blocked_result([flag], "")  # GB-6: same rule as _all_batches_blocked_result below
            return summary, flag
        else:
            # 多層摘要
            logger.info(f"執行多層摘要，總token數: {total_tokens}")
            batches = self.split_into_batches(audio_info)
            batch_summaries = []
            collected_flags: list[dict[str, Any]] = []

            # 第一層：對每個批次進行詳細摘要
            logger.info(f"第一層摘要：處理 {len(batches)} 個批次")
            for i, batch in enumerate(batches):
                batch_content = labels_info + batch if i == 0 else batch
                summary, flag = self.generate_summary(batch_content, is_final=False)
                if flag:
                    collected_flags.append(flag)
                if _is_failed_summary(summary):
                    # Skip this batch -- its error text must not be blended
                    # into a later combine prompt (see _is_failed_summary()'s
                    # docstring) -- but other batches' content is unaffected,
                    # so keep going rather than failing the whole file.
                    logger.warning(f"第 {i+1}/{len(batches)} 批次摘要失敗，略過此批次: {summary}")
                    continue
                batch_summaries.append(summary)
                logger.info(f"完成第 {i+1}/{len(batches)} 批次摘要")

            if not batch_summaries:
                return self._all_batches_blocked_result(collected_flags, "所有批次均無法生成摘要")

            # 第二層：整合所有批次摘要
            combined_summaries = labels_info + "\n".join(batch_summaries)

            # 檢查是否需要更多層次的摘要
            layer = 2
            while self.calculate_tokens(combined_summaries) > self.max_tokens_per_batch:
                logger.info(f"第{layer}層摘要：token數仍超過限制，繼續分層處理")
                # 將批次摘要再次分批
                summary_batches = self.split_into_batches("\n".join(batch_summaries))
                new_summaries = []

                for i, batch in enumerate(summary_batches):
                    summary, flag = self.generate_summary(batch, is_final=False)
                    if flag:
                        collected_flags.append(flag)
                    if _is_failed_summary(summary):
                        logger.warning(f"第{layer}層第 {i+1}/{len(summary_batches)} 批次摘要失敗，略過此批次: {summary}")
                        continue
                    new_summaries.append(summary)
                    logger.info(f"完成第{layer}層第 {i+1}/{len(summary_batches)} 批次摘要")

                if not new_summaries:
                    return self._all_batches_blocked_result(collected_flags, "所有批次均無法生成摘要")
                batch_summaries = new_summaries
                combined_summaries = labels_info + "\n".join(batch_summaries)
                layer += 1

            # 最終摘要
            logger.info("生成最終摘要...")
            final_summary, final_flag = self.generate_summary(combined_summaries, is_final=True)
            if _is_failed_summary(final_summary):
                if final_flag is None:
                    return final_summary, None  # this call's own failure, not an earlier batch's unrelated flag
                return self._all_batches_blocked_result(collected_flags + [final_flag], "最終摘要生成失敗")
            return final_summary, final_flag or (collected_flags[0] if collected_flags else None)

    @staticmethod
    def _all_batches_blocked_result(flags: list[dict[str, Any]], generic_error: str) -> tuple[str, dict[str, Any] | None]:
        """GB-6: every batch failed -- a placeholder+flag if any was a guardrail block, else the generic failure."""
        if not flags:
            return f"摘要生成失敗: {generic_error}", None
        categories = sorted({c for f in flags for c in (f.get("category") or "").split(",") if c})
        merged = {"category": ",".join(categories), "direction": flags[0].get("direction")}
        return f"本段摘要因來源內容被 guardrail 判定為 {merged['category'] or '未知'} 類別疑慮，未生成摘要", merged
