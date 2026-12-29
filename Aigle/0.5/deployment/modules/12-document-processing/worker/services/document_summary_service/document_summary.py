# services/document_analysis_service/document_summary.py

import json
import logging
import re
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
    """Raised on an empty model response (other than a guardrail content-
    policy block, see _ContentPolicyBlockedError below) -- more likely
    transient contention on the shared Ollama instance (also used by other
    media types' summary/analysis services and Module 25's personal-graph
    extraction) than a permanent failure. Caught at call_ollama()'s
    boundary and converted back to the existing string-return contract;
    callers never see this type."""


class _ContentPolicyBlockedError(Exception):
    """Raised by _call_inference when module 07 returns its guardrail-block
    shape (HTTP 400, {"error_type": "PolicyViolationError", ...}) -- a
    permanent result, unlike _TransientInferenceError: retrying the exact
    same content will never succeed, so this is deliberately NOT one of
    the exception types @retry below watches for. Caught at call_ollama()'s
    boundary same as _TransientInferenceError, just without the pointless
    3x retry first.

    Input-direction only -- payload sets on_output_block="flag", see GB-6."""

    def __init__(self, category: str | None, direction: str | None):
        self.category = category
        self.direction = direction
        super().__init__(f"內容被guardrail政策擋下 (category={category}, direction={direction})")


def _is_failed_summary(text: str) -> bool:
    """True if `text` is one of this service's own error-marker strings
    (see call_ollama()/summarize_from_json()'s early-return branches)
    rather than a real generated summary. summarize_from_json()'s
    multi-layer loop checks this after EVERY chunk-group/layer call and
    skips (does not append) a hit, rather than feeding it into the next
    layer's create_higher_level_prompt()/create_final_prompt() -- an LLM
    would otherwise happily paraphrase it into a fluent-looking paragraph
    that no longer starts with a recognizable error prefix, silently
    defeating this same check further up the chain. One failed/blocked
    group doesn't fail the whole document; only running out of groups
    entirely at some layer does (see the `if not summaries/new_summaries`
    checks right after each loop)."""
    return (text.startswith(("錯誤:", "摘要生成失敗", "處理文件時發生錯誤", "JSON解析錯誤", "FORMAT ERROR")))

class DocumentSummarizer:
    def __init__(self, inference_url: str = "http://raptor-ai-lifecycle-api:8010", model_name: str = "gemma4:12b", think: bool = False,
                 num_ctx: int = 262144):
        self.inference_url = inference_url
        self.model_name = model_name
        self.think = think
        self.num_ctx = num_ctx
        self.max_model_tokens = 6000
        self.chunk_group_size = 5
        self.max_summary_tokens = 800
        self.safety_buffer = 0.8
        self.converter = opencc.OpenCC('s2twp')
    
    def count_tokens_estimate(self, text: str) -> int:
        """估算文本的token數量"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_words = len(re.findall(r'[a-zA-Z]+', text))
        other_chars = len(text) - chinese_chars - len(re.findall(r'[a-zA-Z\s]', text))
        
        estimated_tokens = int(chinese_chars * 1.5 + english_words * 1.3 + other_chars * 1.2)
        return estimated_tokens
    
    # def call_ollama(self, prompt: str, system_prompt: str = "") -> str:
    #     """調用Ollama API"""
    #     url = f"{self.ollama_url}/api/generate"
        
    #     payload = {
    #         "model": self.model_name,
    #         "prompt": prompt,
    #         "system": system_prompt,
    #         "stream": False,
    #         "options": {
    #             "temperature": 0.3,
    #             "top_p": 0.9,
    #             "max_tokens": self.max_summary_tokens
    #         }
    #     }
        
    #     # 顯示發送給模型的內容
    #     print("\n" + "="*80)
    #     print("發送給模型的 PROMPT:")
    #     print("="*80)
    #     if system_prompt:
    #         print("SYSTEM PROMPT:")
    #         print("-" * 40)
    #         print(system_prompt)
    #         print("-" * 40)
    #     print("USER PROMPT:")
    #     print("-" * 40)
    #     print(prompt)
    #     print("="*80)
    #     print("等待模型回應...")
        
    #     try:
    #         response = requests.post(url, json=payload, timeout=300)
    #         response.raise_for_status()
    #         result = response.json()
    #         model_response = result.get('response', '').strip()
            
    #         # 顯示模型回應
    #         print("\n模型回應:")
    #         print("-" * 40)
    #         print(model_response)
    #         print("-" * 40)
            
    #         return model_response
    #     except Exception as e:
    #         error_msg = f"摘要生成失敗: {str(e)}"
    #         print(f"\n錯誤: {error_msg}")
    #         return error_msg

    def call_ollama(self, prompt: str, system_prompt: str = "") -> tuple[str, dict[str, Any] | None]:
        """調用Ollama API。回傳 (text, guardrail_flag)，見 GB-6。"""
        url = f"{self.inference_url}/inference/infer"

        # 合併 system_prompt 和 prompt
        combined_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        payload = {
            "task": "text-generation-ollama",
            "engine": "ollama",
            "model_name": self.model_name,
            "data": {
                "inputs": combined_prompt
            },
            "options": {
                "max_length": self.max_summary_tokens,
                "temperature": 0.3,
                "max_input_length": 32000,
                "num_ctx": self.num_ctx,
                "think": self.think
            },
            "on_output_block": "flag",  # GB-6: keep the summary instead of discarding it on an output block
        }

        # 顯示發送給模型的內容
        logger.debug("發送給模型的 PROMPT:\n%s", combined_prompt)

        try:
            model_response, guardrail_flag = self._call_inference(url, payload)
        except _ContentPolicyBlockedError as e:
            # Permanent, input-direction only -- category returned for summarize_from_json() to report (GB-6).
            error_msg = f"摘要生成失敗: {e!s}"
            logger.warning(f"摘要生成被 guardrail 擋下: {error_msg}")
            return error_msg, {"category": e.category, "direction": e.direction}
        except (requests.exceptions.Timeout, requests.exceptions.RequestException,
                requests.exceptions.HTTPError, _TransientInferenceError) as e:
            error_msg = f"摘要生成失敗: {e!s}"
            logger.error(f"摘要生成重試 3 次後仍失敗: {error_msg}")
            return error_msg, None
        except Exception as e:  # noqa: BLE001 -- catch-all after requests/_TransientInferenceError/_ContentPolicyBlockedError already narrowed above (e.g. malformed non-dict response body); recorded via error_msg
            # Not a transient network/load issue -- tenacity never retried this.
            error_msg = f"摘要生成失敗: {e!s}"
            logger.error(f"錯誤: {error_msg}")
            return error_msg, None

        # 顯示模型回應
        logger.debug("模型回應:\n%s", model_response)
        return model_response, guardrail_flag

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_incrementing(start=5, increment=5),  # 5s, then 10s between attempts
        retry=retry_if_exception_type((
            _TransientInferenceError, requests.exceptions.Timeout,
            requests.exceptions.RequestException, requests.exceptions.HTTPError,
        )),
        reraise=True,
    )
    def _call_inference(self, url: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """One inference call. Raises on anything retryable; returns the raw
        model response text plus the guardrail flag (see on_output_block)
        on success."""
        headers = {'accept': 'application/json', 'Content-Type': 'application/json'}
        response = requests.post(url, json=payload, headers=headers, timeout=300)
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
        response.raise_for_status()
        result = response.json()

        # 07 的 /inference/infer 回應統一用 "response" 這個 key 裝生成文字
        # （不管底層是 ollama 還是 hf-transformers runtime；"generated_text"
        # 只是 HF pipeline 內部中繼變數名稱，07 對外回應從未用過這個 key）
        model_response = result.get('result', {}).get('response', '').strip()
        if not model_response:
            logger.warning(f"警告: 未找到 response，完整回應: {result}")
            raise _TransientInferenceError("模型未返回有效回應")
        return model_response, result.get("guardrail_flag")

    def create_first_level_prompt(self, chunks: list[dict], group_index: int) -> str:
        """創建第一層摘要的prompt"""
        system_prompt = """你是一個專業的文檔摘要助手。請仔細閱讀以下內容並生成簡潔而全面的摘要。

要求：
1. 保留所有關鍵信息和重要概念
2. 保持邏輯結構和前後文關係
3. 保留重要的數據、日期、人名、地名等具體信息
4. 摘要長度控制在原文的30-40%
5. 使用繁體中文回答
重要：請直接根據內容提供摘要，不要加入額外的說明文字，只需要摘要本身的內容。"""
        
        combined_text = ""
        for i, chunk in enumerate(chunks):
            chunk_text = chunk['payload']['text']
            combined_text += f"\n=== 段落 {i+1} ===\n{chunk_text}\n"
        
        prompt = f"""請為以下第{group_index+1}組內容生成摘要：

{combined_text}

請生成一個簡潔而完整的摘要，保留所有重要信息："""
        
        return prompt, system_prompt
    
    def create_higher_level_prompt(self, summaries: list[str], level: int, group_index: int) -> str:
        """創建高層摘要的prompt"""
        system_prompt = f"""你是一個專業的文檔摘要助手。請整合以下第{level}層的部分摘要，生成更高層次的整合摘要。

要求：
1. 整合所有摘要中的關鍵信息
2. 消除重複內容，但保留重要信息
3. 保持整體邏輯連貫性和結構
4. 確保摘要涵蓋所有重要主題
5. 使用繁體中文回答"""

        combined_summaries = ""
        for i, summary in enumerate(summaries):
            combined_summaries += f"\n=== 摘要 {i+1} ===\n{summary}\n"
        
        prompt = f"""請整合以下第{level}層的摘要內容：

{combined_summaries}

請生成一個整合性的摘要，涵蓋所有重要信息："""
        
        return prompt, system_prompt
    
    def create_final_prompt(self, summaries: list[str], filename: str) -> str:
        """創建最終摘要的prompt"""
#         system_prompt = """你是一個專業的文檔摘要助手。請基於提供的所有摘要內容，生成一個完整、專業的最終文檔摘要。

# 要求：
# 1. 生成完整的文檔概述
# 2. 包含文檔的主要主題和關鍵結論
# 3. 保持專業性和可讀性
# 4. 結構清晰，邏輯連貫
# 5. 使用繁體中文回答"""
#         system_prompt = """你是一個專業的文檔摘要助手。請基於提供的所有摘要內容，生成一個極簡的文檔概述。

# 要求：
# 1. 用5-8句話概括整個文檔的核心內容
# 2. 語言簡潔明瞭，避免冗長描述
# 3. 直接說明文檔的主要目的或內容
# 4. 使用繁體中文回答"""
        system_prompt = """你是一個專業的文檔摘要助手。請分析文檔的整體目的和核心內容，生成概述。

分析要點：
1. 識別文檔的主要目的和功能
2. 抓取最重要的核心訊息
3. 區分主要內容與次要細節
4. 關注文檔想要傳達的關鍵資訊

輸出要求：
- 用5-8句話概括文檔的核心內容
- 重點說明文檔的主要目的或價值
- 語言簡潔明瞭，避免冗長描述
- 使用繁體中文回答"""

        combined_summaries = ""
        for i, summary in enumerate(summaries):
            combined_summaries += f"\n=== 部分摘要 {i+1} ===\n{summary}\n"
        
        # prompt = f"""請為文檔「{filename}」生成最終摘要。

# 基於以下所有部分摘要：
# {combined_summaries}

# 請生成一個完整的文檔摘要，包含：
# 1. 文檔主要內容概述
# 2. 關鍵主題和重點
# 重要：請只根據內容提供摘要，不要加入額外的說明文字，不要加入任何前綴或後綴說明，只需要摘要本身的內容。"""
#         prompt = f"""請為文檔「{filename}」生成極簡摘要。

# 基於以下所有部分摘要：
# {combined_summaries}

# 請用5-8句話簡潔說明文檔的核心內容。

# 重要：請只用短短幾句話概略說明，不要詳細描述，不要加入額外的說明文字。"""
        prompt = f"""請為文檔「{filename}」生成簡單摘要。

基於以下摘要內容：
{combined_summaries}

請重點說明這份文檔的核心目的和最重要的關鍵資訊。"""
        
        return prompt, system_prompt
    
    def group_chunks(self, chunks: list[dict], group_size: int) -> list[list[dict]]:
        """將chunks分組"""
        groups = []
        for i in range(0, len(chunks), group_size):
            group = chunks[i:i + group_size]
            groups.append(group)
        return groups
    
    def calculate_summary_layers(self, total_chunks: int) -> int:
        """計算需要多少層摘要"""
        if total_chunks <= 0:
            return 0
        
        layers = 1
        current_items = (total_chunks + self.chunk_group_size - 1) // self.chunk_group_size
        
        while current_items > 1:
            current_items = (current_items + 3) // 4
            layers += 1
            
            estimated_tokens = current_items * self.max_summary_tokens
            if estimated_tokens <= self.max_model_tokens * self.safety_buffer:
                break
        
        return layers
    
    def summarize_from_json(self, json_file_path: str) -> tuple[str, dict[str, Any] | None]:
        """從JSON文件生成摘要。回傳 (summary_text, guardrail_flag)，見 GB-6。"""
        try:
            logger.info(f"正在讀取分析文件: {json_file_path}")
            # 讀取JSON文件
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if not isinstance(data, list):
                return f"FORMAT ERROR: expect list, get {type(data)}", None


            chunks = data

            filename = "unknown"
            if chunks and isinstance(chunks[0], dict):
                payload = chunks[0].get('payload', {})
                filename = payload.get('filename', 'unknown')

            logger.info(f"讀取到 {len(chunks)} 個chunks，文件名: {filename}")

            if not chunks:
                return "文檔為空，無法生成摘要", None

            # 驗證chunks格式
            valid_chunks = []
            for i, chunk in enumerate(chunks):
                if isinstance(chunk, dict) and 'payload' in chunk:
                    payload = chunk['payload']
                    if isinstance(payload, dict) and 'text' in payload:
                        valid_chunks.append(chunk)
                    else:
                        logger.warning(f"警告: 第 {i+1} 個chunk的payload格式不正確")
                else:
                    logger.warning(f"警告: 第 {i+1} 個chunk格式不正確")

            if not valid_chunks:
                return "沒有找到有效的文字內容塊", None

            chunks = valid_chunks
            total_chunks = len(chunks)
            layers_needed = self.calculate_summary_layers(total_chunks)

            logger.info(f"開始處理文檔: {filename}")
            logger.info(f"有效chunks: {total_chunks} 個，需要 {layers_needed} 層摘要")

            current_items = chunks
            current_layer = 1
            collected_flags: list[dict[str, Any]] = []

            # 執行多層摘要
            while current_layer <= layers_needed:
                logger.info(f"正在處理第 {current_layer} 層摘要...")

                if current_layer == 1:
                    # 第一層：處理原始chunks
                    groups = self.group_chunks(current_items, self.chunk_group_size)
                    summaries = []

                    for i, group in enumerate(groups):
                        logger.info(f"處理第 {i+1}/{len(groups)} 組 chunks...")
                        prompt, system_prompt = self.create_first_level_prompt(group, i)
                        summary, flag = self.call_ollama(prompt, system_prompt)
                        if flag:
                            collected_flags.append(flag)
                        if _is_failed_summary(summary):
                            # Skip this group -- its error text must not be
                            # blended into a later layer's combine prompt
                            # (see _is_failed_summary()'s docstring) -- but
                            # other groups' content is unaffected, so keep
                            # going rather than failing the whole document.
                            logger.warning(f"第 {i+1}/{len(groups)} 組摘要失敗，略過此組: {summary}")
                            continue
                        summaries.append(summary)

                    if not summaries:
                        return self._all_groups_blocked_result(collected_flags, "所有內容區塊均無法生成摘要")
                    current_items = summaries

                else:
                    # 後續層：處理摘要
                    groups = self.group_chunks(current_items, 4)
                    new_summaries = []

                    for i, group in enumerate(groups):
                        logger.info(f"整合第 {i+1}/{len(groups)} 組摘要...")
                        prompt, system_prompt = self.create_higher_level_prompt(group, current_layer-1, i)
                        summary, flag = self.call_ollama(prompt, system_prompt)
                        if flag:
                            collected_flags.append(flag)
                        if _is_failed_summary(summary):
                            logger.warning(f"第{current_layer}層第 {i+1}/{len(groups)} 組摘要失敗，略過此組: {summary}")
                            continue
                        new_summaries.append(summary)

                    if not new_summaries:
                        return self._all_groups_blocked_result(collected_flags, "所有內容區塊均無法生成摘要")
                    current_items = new_summaries

                current_layer += 1

                # 檢查是否可以進行最終摘要
                total_tokens = sum(self.count_tokens_estimate(item) for item in current_items)
                if total_tokens <= self.max_model_tokens * self.safety_buffer:
                    break

            # 生成最終摘要
            logger.info("正在生成最終摘要...")
            final_flag = None
            if len(current_items) == 1:
                final_summary = current_items[0]
            else:
                prompt, system_prompt = self.create_final_prompt(current_items, filename)
                final_summary, final_flag = self.call_ollama(prompt, system_prompt)
                if _is_failed_summary(final_summary):
                    if final_flag is None:
                        return final_summary, None  # this call's own failure, not an earlier group's unrelated flag
                    return self._all_groups_blocked_result(collected_flags + [final_flag], "最終摘要生成失敗")

            final_summary = self.converter.convert(final_summary)
            logger.info("摘要生成完成！")

            return final_summary, final_flag or (collected_flags[0] if collected_flags else None)

        except json.JSONDecodeError as e:
            error_msg = f"JSON解析錯誤: {e!s}"
            logger.error(error_msg)
            return error_msg, None
        except Exception as e:  # noqa: BLE001 -- spans multi-layer summarization (inference calls, token counting, opencc conversion); already recorded via error_msg
            error_msg = f"處理文件時發生錯誤: {e!s}"
            logger.error(error_msg)
            return error_msg, None

    @staticmethod
    def _all_groups_blocked_result(flags: list[dict[str, Any]], generic_error: str) -> tuple[str, dict[str, Any] | None]:
        """GB-6: every group failed -- a placeholder+flag if any was a guardrail block, else the generic failure."""
        if not flags:
            return f"摘要生成失敗: {generic_error}", None
        categories = sorted({c for f in flags for c in (f.get("category") or "").split(",") if c})
        merged = {"category": ",".join(categories), "direction": flags[0].get("direction")}
        return f"本份文件摘要因來源內容被 guardrail 判定為 {merged['category'] or '未知'} 類別疑慮，未生成摘要", merged

