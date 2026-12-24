"""LLM 翻译器（使用 OpenAI）"""

import json
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import json_repair
import openai

from videocaptioner.core.llm import call_llm
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate.base import BaseTranslator, SubtitleProcessData, logger
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import generate_cache_key

_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")


class LLMTranslator(BaseTranslator):
    """LLM 翻译器（OpenAI兼容API）"""

    MAX_STEPS = 3

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        model: str,
        custom_prompt: str,
        is_reflect: bool,
        update_callback: Optional[Callable],
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            update_callback=update_callback,
        )

        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        self._context_lock = threading.Lock()
        self._recent_context: List[Tuple[str, str]] = []  # last 3 (orig, trans) pairs

    def _build_effective_custom_prompt(self) -> str:
        parts = []
        if self.custom_prompt and self.custom_prompt.strip():
            parts.append(self.custom_prompt.strip())
        with self._context_lock:
            recent = list(self._recent_context)
        if recent:
            ctx_lines = "\n".join(f"- {orig} => {trans}" for orig, trans in recent)
            parts.append(
                "Previous lines (read-only context for consistent character names, gender/pronouns, and tone; do NOT include these in output JSON):\n"
                + ctx_lines
            )
        return "\n\n".join(parts)

    def _record_context(self, chunk: List[SubtitleProcessData]) -> None:
        pairs = [
            (d.original_text.strip(), d.translated_text.strip())
            for d in chunk
            if d.original_text.strip() and d.translated_text.strip()
        ]
        if not pairs:
            return
        with self._context_lock:
            self._recent_context = (self._recent_context + pairs)[-3:]

    def _is_chinese_target(self) -> bool:
        val = (
            self.target_language.value
            if hasattr(self.target_language, "value")
            else str(self.target_language)
        )
        return "中文" in val or "chinese" in val.lower()

    def _fix_kana_leaks(self, subtitle_chunk: List[SubtitleProcessData]) -> None:
        """Re-translate individual lines if Japanese kana leaked into Chinese output."""
        if not self._is_chinese_target():
            return
        target_lang_name = (
            self.target_language.value
            if hasattr(self.target_language, "value")
            else str(self.target_language)
        )
        fix_sys = (
            f"You are a professional {target_lang_name} subtitle translator.\n"
            f"Translate the text completely into natural {target_lang_name}. "
            f"Convert all Japanese names and words into Chinese characters (zero hiragana or katakana left). "
            f"Return ONLY the translated text."
        )
        for data in subtitle_chunk:
            if data.translated_text and _KANA_RE.search(data.translated_text):
                try:
                    resp = call_llm(
                        messages=[
                            {"role": "system", "content": fix_sys},
                            {"role": "user", "content": data.original_text},
                        ],
                        model=self.model,
                        temperature=0.2,
                    )
                    fixed = resp.choices[0].message.content.strip()
                    if fixed and not _KANA_RE.search(fixed):
                        data.translated_text = fixed
                except Exception as exc:
                    logger.debug("Kana leak retry ignored for #%s: %s", data.index, exc)

    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块"""
        logger.debug(
            f"[+]正在翻译字幕: {subtitle_chunk[0].index} - {subtitle_chunk[-1].index}"
        )

        # 转换为字典格式用于API调用
        subtitle_dict = {str(data.index): data.original_text for data in subtitle_chunk}

        target_lang_name = (
            self.target_language.value
            if hasattr(self.target_language, "value")
            else str(self.target_language)
        )
        effective_custom_prompt = self._build_effective_custom_prompt()

        # 获取提示词
        if self.is_reflect:
            prompt = get_prompt(
                "translate/reflect",
                target_language=target_lang_name,
                custom_prompt=effective_custom_prompt,
            )
        else:
            prompt = get_prompt(
                "translate/standard",
                target_language=target_lang_name,
                custom_prompt=effective_custom_prompt,
            )

        try:
            # 使用agent loop进行翻译，自动验证和修正
            result_dict = self._agent_loop(prompt, subtitle_dict)

            # 处理反思翻译模式的结果
            if self.is_reflect and isinstance(result_dict, dict):
                processed_result = {
                    k: f"{v.get('native_translation', v) if isinstance(v, dict) else v}"
                    for k, v in result_dict.items()
                }
            else:
                processed_result = {k: f"{v}" for k, v in result_dict.items()}

            # 将结果填充回SubtitleProcessData
            for data in subtitle_chunk:
                data.translated_text = processed_result.get(
                    str(data.index), data.original_text
                ).strip()

            self._fix_kana_leaks(subtitle_chunk)
            self._record_context(subtitle_chunk)
            return subtitle_chunk
        except openai.RateLimitError as e:
            logger.error(f"OpenAI Rate Limit Error: {str(e)}")
            raise
        except openai.AuthenticationError as e:
            logger.error(f"OpenAI Authentication Error: {str(e)}")
            raise
        except openai.NotFoundError as e:
            logger.error(f"OpenAI NotFound Error: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"LLM batch translation error: {e}; falling back to single-line translation")
            return self._translate_chunk_single(subtitle_chunk)

    def _agent_loop(
        self, system_prompt: str, subtitle_dict: Dict[str, str]
    ) -> Dict[str, str]:
        """Agent loop翻译字幕块"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(subtitle_dict, ensure_ascii=False)},
        ]
        last_response_dict = None
        # llm 反馈循环
        for _ in range(self.MAX_STEPS):
            response = call_llm(messages=messages, model=self.model)
            response_dict = json_repair.loads(
                response.choices[0].message.content.strip()
            )
            last_response_dict = response_dict
            is_valid, error_message = self._validate_llm_response(
                response_dict, subtitle_dict
            )
            if is_valid:
                return response_dict
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": json.dumps(response_dict, ensure_ascii=False),
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Error: {error_message}\n\nFix the errors above and output ONLY a valid JSON dictionary with ALL {len(subtitle_dict)} keys",
                    }
                )

        return last_response_dict

    def _validate_llm_response(
        self, response_dict: Any, subtitle_dict: Dict[str, str]
    ) -> Tuple[bool, str]:
        """验证LLM翻译结果（支持普通和反思模式）

        Returns: (is_valid, error_feedback)
        """
        if not isinstance(response_dict, dict):
            return (
                False,
                f"Output must be a dict, got {type(response_dict).__name__}. Use format: {{'0': 'text', '1': 'text'}}",
            )

        expected_keys = set(subtitle_dict.keys())
        actual_keys = set(response_dict.keys())

        def sort_keys(keys):
            return sorted(keys, key=lambda x: int(x) if x.isdigit() else x)

        # 检查键是否匹配
        if expected_keys != actual_keys:
            missing = expected_keys - actual_keys
            extra = actual_keys - expected_keys
            error_parts = []

            if missing:
                error_parts.append(
                    f"Missing keys {sort_keys(missing)} - you must translate these items"
                )
            if extra:
                error_parts.append(
                    f"Extra keys {sort_keys(extra)} - these keys are not in input, remove them"
                )

            return (False, "; ".join(error_parts))

        # 如果是反思模式，检查嵌套结构
        if self.is_reflect:
            for key, value in response_dict.items():
                if not isinstance(value, dict):
                    return (
                        False,
                        f"Key '{key}': value must be a dict with 'native_translation' field. Got {type(value).__name__}.",
                    )

                if "native_translation" not in value:
                    available_keys = list(value.keys())
                    return (
                        False,
                        f"Key '{key}': missing 'native_translation' field. Found keys: {available_keys}. Must include 'native_translation'.",
                    )

        # 禁止模型合并行导致某条译文留空
        empty_keys = [
            k
            for k, orig in subtitle_dict.items()
            if orig.strip()
            and (
                (not self.is_reflect and not str(response_dict.get(k, "")).strip())
                or (
                    self.is_reflect
                    and isinstance(response_dict.get(k), dict)
                    and not str(response_dict[k].get("native_translation", "")).strip()
                )
            )
        ]
        if empty_keys:
            return (
                False,
                f"Empty translations for keys {sort_keys(empty_keys)} — do NOT merge adjacent subtitles; every key must have its own non-empty translation",
            )

        return True, ""

    def _translate_chunk_single(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """单条翻译模式"""
        target_lang_name = (
            self.target_language.value
            if hasattr(self.target_language, "value")
            else str(self.target_language)
        )
        single_prompt = get_prompt(
            "translate/single", target_language=target_lang_name
        )

        for data in subtitle_chunk:
            try:
                response = call_llm(
                    messages=[
                        {"role": "system", "content": single_prompt},
                        {"role": "user", "content": data.original_text},
                    ],
                    model=self.model,
                    temperature=0.3,
                )
                translated_text = response.choices[0].message.content.strip()
                data.translated_text = translated_text
            except Exception as e:
                logger.error(f"Single item translation failed {data.index}: {str(e)}")

        return subtitle_chunk

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        model = self.model
        return f"{class_name}:v2:{chunk_key}:{lang}:{model}"
