"""Cancellable 4-step subtitle pipeline runner for SubGen Studio."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

import psutil
from PyQt5.QtCore import QObject, Qt, pyqtSignal

from videocaptioner.config import MODEL_PATH
from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.asr.faster_whisper import FasterWhisperASR
from videocaptioner.core.asr.transcribe import transcribe
from videocaptioner.core.entities import (
    LANGUAGES,
    LLMServiceEnum,
    SubtitleConfig,
    SubtitleLayoutEnum,
    TranscribeConfig,
    TranscribeLanguageEnum,
    TranscribeModelEnum,
    TranscribeOutputFormatEnum,
    TranslatorServiceEnum,
    VideoInfo,
)
from videocaptioner.core.llm.check_llm import check_llm_connection
from videocaptioner.core.llm.context import clear_task_context, set_task_context, update_stage
from videocaptioner.core.subtitle.style_manager import load_style
from videocaptioner.core.translate.factory import TranslatorFactory
from videocaptioner.core.translate.types import TranslatorType
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.ollama_manager import ensure_ollama_started
from videocaptioner.core.utils.video_utils import get_video_info
from videocaptioner.ui.common.config import cfg

logger = setup_logger("subgen.job_runner")

SERVICE_TO_TYPE = {
    TranslatorServiceEnum.OPENAI: TranslatorType.OPENAI,
    TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
    TranslatorServiceEnum.BING: TranslatorType.BING,
    TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
}


@dataclass
class StudioJob:
    """Single queued video/audio job in SubGen Studio."""

    file_path: str
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    status: str = "pending"  # pending | running | done | cancelled | failed
    language_label: str = "自动检测"
    audio_track_index: int = 0
    vocal_separation: bool = False
    batched: bool = True
    video_info: Optional[VideoInfo] = None
    output_srt: str = ""
    output_ass: str = ""
    error_message: str = ""
    preview_rows: list[tuple[int, str, str, str]] = field(default_factory=list)


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    m, s = divmod(total_sec, 60)
    h, m = divmod(int(m), 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:04.1f}"
    return f"{m:02d}:{s:04.1f}"


def asr_to_preview_rows(asr_data: ASRData) -> list[tuple[int, str, str, str]]:
    rows: list[tuple[int, str, str, str]] = []
    for idx, seg in enumerate(asr_data.segments, start=1):
        ts = f"{_format_ms(seg.start_time)} → {_format_ms(seg.end_time)}"
        rows.append((idx, ts, seg.text or "", seg.translated_text or ""))
    return rows


def _kill_process_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            try:
                child.kill()
            except Exception:
                pass
        parent.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class MediaProbeHelper(QObject):
    """Non-blocking background media metadata prober using a daemon thread."""

    probed = pyqtSignal(str, object)  # job_id, Optional[VideoInfo]

    def probe_async(self, job_id: str, file_path: str) -> None:
        def _run():
            try:
                info = get_video_info(file_path, thumbnail_path=None)
            except Exception as exc:
                logger.warning("Failed to probe media %s: %s", file_path, exc)
                info = None
            self.probed.emit(job_id, info)

        threading.Thread(target=_run, name=f"probe-{job_id}", daemon=True).start()


class SubGenPipelineWorker(QObject):
    """Runs one StudioJob end-to-end on a daemon Python thread with clean cancellation."""

    # (job_id, stage_idx: 0..3, stage_title, detail_text, progress_pct: -1 for indeterminate or 0..100)
    progressUpdated = pyqtSignal(str, int, str, str, int)
    # (job_id, list of (idx, ts_range, original, translated), translated_count)
    previewUpdated = pyqtSignal(str, list, int)
    # (job_id, srt_path, ass_path)
    jobCompleted = pyqtSignal(str, str, str)
    # (job_id, error_msg)
    jobFailed = pyqtSignal(str, str)
    # (job_id,)
    jobCancelled = pyqtSignal(str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._cancel_event = threading.Event()
        self._active_ffmpeg: Optional[subprocess.Popen] = None
        self._active_asr: Optional[FasterWhisperASR] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start_job(self, job: StudioJob) -> None:
        if self.is_running:
            return
        self._cancel_event.clear()
        self._active_ffmpeg = None
        self._active_asr = None
        self._thread = threading.Thread(
            target=self._run_job, args=(job,), name=f"subgen-job-{job.job_id}", daemon=True
        )
        self._thread.start()

    def cancel(self) -> None:
        self._cancel_event.set()
        _kill_process_tree(self._active_ffmpeg)
        if self._active_asr is not None:
            try:
                self._active_asr.cancel()
            except Exception:
                pass

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise InterruptedError("任务已取消")

    def _extract_audio(self, video_path: Path, wav_path: Path, track_index: int) -> None:
        cmd = [
            "ffmpeg",
            "-i",
            str(video_path),
            "-map",
            f"0:a:{track_index}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-y",
            str(wav_path),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        self._active_ffmpeg = proc
        try:
            _, stderr = proc.communicate()
        finally:
            self._active_ffmpeg = None

        self._check_cancelled()
        if proc.returncode != 0 or not wav_path.is_file():
            tail = (stderr or "").strip().splitlines()[-4:]
            raise RuntimeError("提取音频失败：" + (" ".join(tail) or f"exit={proc.returncode}"))

    def _get_llm_credentials(self) -> tuple[str, str, str]:
        svc = cfg.llm_service.value
        mapping = {
            LLMServiceEnum.OPENAI: (cfg.openai_api_base.value, cfg.openai_api_key.value, cfg.openai_model.value),
            LLMServiceEnum.SILICON_CLOUD: (cfg.silicon_cloud_api_base.value, cfg.silicon_cloud_api_key.value, cfg.silicon_cloud_model.value),
            LLMServiceEnum.DEEPSEEK: (cfg.deepseek_api_base.value, cfg.deepseek_api_key.value, cfg.deepseek_model.value),
            LLMServiceEnum.OLLAMA: (cfg.ollama_api_base.value, cfg.ollama_api_key.value, cfg.ollama_model.value),
            LLMServiceEnum.LM_STUDIO: (cfg.lm_studio_api_base.value, cfg.lm_studio_api_key.value, cfg.lm_studio_model.value),
            LLMServiceEnum.GEMINI: (cfg.gemini_api_base.value, cfg.gemini_api_key.value, cfg.gemini_model.value),
            LLMServiceEnum.CHATGLM: (cfg.chatglm_api_base.value, cfg.chatglm_api_key.value, cfg.chatglm_model.value),
        }
        return mapping.get(svc, ("", "", ""))

    def _run_job(self, job: StudioJob) -> None:
        video_path = Path(job.file_path)
        set_task_context(task_id=job.job_id, file_name=video_path.name, stage="extract")

        temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav_path = Path(temp_audio.name)
        temp_audio.close()

        try:
            if not video_path.exists():
                raise FileNotFoundError(f"找不到文件：{video_path}")

            # ── Stage 0: Extract Audio ────────────────────────────────────────
            self._check_cancelled()
            is_unc = str(video_path).startswith("\\\\")
            src_hint = "（NAS 源文件读取中）" if is_unc else ""
            self.progressUpdated.emit(
                job.job_id, 0, "提取音频", f"正在提取 16kHz 音轨{src_hint}...", -1
            )
            self._extract_audio(video_path, temp_wav_path, job.audio_track_index)

            # ── Stage 1: GPU ASR Transcription ────────────────────────────────
            self._check_cancelled()
            update_stage("transcribe")
            lang_code = LANGUAGES.get(job.language_label, "")
            asr_model_label = cfg.faster_whisper_model.value.value
            batch_hint = (
                f"{cfg.faster_whisper_batch_size.value} 路并行 GPU"
                if job.batched
                else cfg.faster_whisper_vad_method.value.value
            )
            self.progressUpdated.emit(
                job.job_id,
                1,
                "GPU 听写",
                f"正在加载 {asr_model_label} ({batch_hint}) 听写中...",
                -1,
            )

            def _asr_progress(pct: int, msg: str):
                if self._cancel_event.is_set():
                    if self._active_asr is not None:
                        self._active_asr.cancel()
                    return
                pct_int = max(0, min(100, int(pct)))
                # 在真正收到子进程进度百分比前，保持平滑流动进度条，避免停在 5% 显得卡死
                if pct_int <= 5:
                    self.progressUpdated.emit(
                        job.job_id,
                        1,
                        "GPU 听写",
                        f"GPU 听写中 ({asr_model_label} · {batch_hint})...",
                        -1,
                    )
                    return
                self.progressUpdated.emit(
                    job.job_id,
                    1,
                    "GPU 听写",
                    f"GPU 听写中 ({asr_model_label}) · {pct_int}%",
                    pct_int,
                )

            if cfg.transcribe_model.value == TranscribeModelEnum.FASTER_WHISPER:
                asr_engine = FasterWhisperASR(
                    audio_input=str(temp_wav_path),
                    use_cache=True,
                    need_word_time_stamp=False,
                    faster_whisper_program=cfg.faster_whisper_program.value or "faster-whisper-xxl.exe",
                    language=lang_code,
                    whisper_model=asr_model_label,
                    model_dir=str(MODEL_PATH),
                    device=cfg.faster_whisper_device.value,
                    vad_filter=cfg.faster_whisper_vad_filter.value,
                    vad_threshold=cfg.faster_whisper_vad_threshold.value,
                    vad_method=cfg.faster_whisper_vad_method.value.value,
                    ff_mdx_kim2=job.vocal_separation,
                    batched=job.batched,
                    batch_size=cfg.faster_whisper_batch_size.value,
                    one_word=0,
                    prompt=cfg.faster_whisper_prompt.value or None,
                )
                self._active_asr = asr_engine
                try:
                    asr_data = asr_engine.run(callback=_asr_progress)
                finally:
                    self._active_asr = None
            else:
                t_cfg = TranscribeConfig(
                    transcribe_model=cfg.transcribe_model.value,
                    transcribe_language=lang_code,
                    need_word_time_stamp=False,
                    output_format=TranscribeOutputFormatEnum.SRT,
                    whisper_model=cfg.whisper_model.value,
                    whisper_api_key=cfg.whisper_api_key.value,
                    whisper_api_base=cfg.whisper_api_base.value,
                    whisper_api_model=cfg.whisper_api_model.value,
                    whisper_api_prompt=cfg.whisper_api_prompt.value,
                )
                asr_data = transcribe(str(temp_wav_path), t_cfg, callback=_asr_progress)

            self._check_cancelled()
            if not asr_data.segments:
                raise RuntimeError("未识别到有效语音内容，请检查音轨或调低 VAD 阈值")

            asr_data.optimize_timing()
            total_lines = len(asr_data.segments)
            rows = asr_to_preview_rows(asr_data)
            self.previewUpdated.emit(job.job_id, rows, 0)

            # ── Stage 2: Local AI Translation ─────────────────────────────────
            if cfg.need_translate.value:
                self._check_cancelled()
                update_stage("translate")

                base_url, api_key, llm_model = self._get_llm_credentials()
                if cfg.llm_service.value == LLMServiceEnum.OLLAMA:
                    self.progressUpdated.emit(
                        job.job_id, 2, "AI 翻译", "正在检查本地 Ollama 服务...", 2
                    )
                    if not ensure_ollama_started():
                        raise RuntimeError("本地 Ollama 服务未启动，请先在右上角打开 Ollama 开关")

                if cfg.translator_service.value == TranslatorServiceEnum.OPENAI:
                    ok, msg = check_llm_connection(base_url, api_key, llm_model)
                    if not ok:
                        raise RuntimeError(f"LLM 连接失败：{msg}")
                    os.environ["OPENAI_BASE_URL"] = base_url
                    os.environ["OPENAI_API_KEY"] = api_key

                self.progressUpdated.emit(
                    job.job_id,
                    2,
                    "AI 翻译",
                    f"正在用 {llm_model} 翻译 0 / {total_lines} 句...",
                    5,
                )

                # Maintain mutable live preview table by 1-based index
                translated_map: dict[int, str] = {}

                def _on_translate_batch(chunk_results):
                    if self._cancel_event.is_set():
                        raise InterruptedError("任务已取消")
                    for item in chunk_results:
                        translated_map[item.index] = item.translated_text or ""
                    done_count = len(translated_map)
                    pct = int(5 + (done_count / max(1, total_lines)) * 95)
                    self.progressUpdated.emit(
                        job.job_id,
                        2,
                        "AI 翻译",
                        f"AI 翻译中 ({llm_model}) · {done_count} / {total_lines} 句",
                        min(99, pct),
                    )
                    updated_rows = []
                    for idx, seg in enumerate(asr_data.segments, start=1):
                        ts = f"{_format_ms(seg.start_time)} → {_format_ms(seg.end_time)}"
                        updated_rows.append(
                            (idx, ts, seg.text or "", translated_map.get(idx, seg.translated_text or ""))
                        )
                    self.previewUpdated.emit(job.job_id, updated_rows, done_count)

                translator = TranslatorFactory.create_translator(
                    translator_type=SERVICE_TO_TYPE[cfg.translator_service.value],
                    thread_num=cfg.thread_num.value,
                    batch_num=cfg.batch_size.value,
                    target_language=cfg.target_language.value,
                    model=llm_model,
                    custom_prompt=cfg.custom_prompt_text.value or "",
                    is_reflect=cfg.need_reflect_translate.value,
                    update_callback=_on_translate_batch,
                )
                asr_data = translator.translate_subtitle(asr_data)
                self._check_cancelled()
                asr_data.remove_punctuation()
                final_rows = asr_to_preview_rows(asr_data)
                self.previewUpdated.emit(job.job_id, final_rows, len(final_rows))

            # ── Stage 3: Export Bilingual Subtitles ───────────────────────────
            self._check_cancelled()
            self.progressUpdated.emit(job.job_id, 3, "导出字幕", "正在写入双语 .srt 与 .ass 字幕...", 85)

            style_obj = load_style(cfg.subtitle_style_name.value, mode="ass")
            ass_style_str = style_obj.to_ass_string() if style_obj else ""
            layout = cfg.subtitle_layout.value

            srt_path = video_path.parent / f"{video_path.stem}.srt"
            ass_path = video_path.parent / f"{video_path.stem}.ass"

            asr_data.to_srt(save_path=str(srt_path), layout=layout)
            asr_data.to_ass(save_path=str(ass_path), layout=layout, style_str=ass_style_str)

            # Archive copy in work_dir
            work_sub_dir = Path(cfg.work_dir.value) / video_path.stem / "subtitle"
            work_sub_dir.mkdir(parents=True, exist_ok=True)
            asr_data.to_ass(
                save_path=str(work_sub_dir / f"{video_path.stem}.ass"),
                layout=layout,
                style_str=ass_style_str,
            )

            self.progressUpdated.emit(job.job_id, 3, "导出字幕", "双语字幕已生成并保存到视频目录", 100)
            self.jobCompleted.emit(job.job_id, str(srt_path), str(ass_path))

        except InterruptedError:
            logger.info("Job %s cancelled by user", job.job_id)
            self.jobCancelled.emit(job.job_id)
        except Exception as exc:
            if self._cancel_event.is_set():
                self.jobCancelled.emit(job.job_id)
            else:
                logger.exception("Job %s failed: %s", job.job_id, exc)
                self.jobFailed.emit(job.job_id, str(exc))
        finally:
            self._active_ffmpeg = None
            self._active_asr = None
            clear_task_context()
            try:
                temp_wav_path.unlink(missing_ok=True)
            except Exception:
                pass
