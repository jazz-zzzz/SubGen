import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

try:
    import GPUtil
except ImportError:
    GPUtil = None  # type: ignore[assignment]

from ..utils.logger import setup_logger
from ..utils.subprocess_helper import StreamReader
from .asr_data import ASRData, ASRDataSeg
from .base import BaseASR
from .status import ASRStatus

logger = setup_logger("faster_whisper")


class FasterWhisperASR(BaseASR):
    """Faster-Whisper local ASR implementation.

    Runs whisper model locally using faster-whisper/faster-whisper-xxl binary.
    Supports CPU/CUDA acceleration and various VAD methods.
    """

    def __init__(
        self,
        audio_input: Union[str, bytes],
        faster_whisper_program: str,
        whisper_model: str,
        model_dir: str,
        language: str = "zh",
        device: str = "cpu",
        output_dir: Optional[str] = None,
        output_format: str = "srt",
        use_cache: bool = False,
        need_word_time_stamp: bool = False,
        # VAD 相关参数
        vad_filter: bool = True,
        vad_threshold: float = 0.4,
        vad_method: str = "",  # https://github.com/Purfview/whisper-standalone-win/discussions/231
        # 音频处理
        ff_mdx_kim2: bool = False,
        # GPU 并行加速（30s 分块并行）
        batched: bool = True,
        batch_size: int = 16,
        # 文本处理参数
        one_word: int = 0,
        sentence: bool = False,
        max_line_width: int = 100,
        max_line_count: int = 1,
        max_comma: int = 20,
        max_comma_cent: int = 50,
        prompt: Optional[str] = None,
    ):
        super().__init__(audio_input, use_cache)

        # 基本参数
        self.model_path = whisper_model
        self.model_dir = model_dir
        self.faster_whisper_program = faster_whisper_program
        self.need_word_time_stamp = need_word_time_stamp
        self.language = language
        self.device = device
        self.output_dir = output_dir
        self.output_format = output_format

        # VAD 参数
        self.vad_filter = vad_filter
        self.vad_threshold = vad_threshold
        self.vad_method = vad_method

        # 音频处理参数
        self.ff_mdx_kim2 = ff_mdx_kim2
        self.batched = batched
        self.batch_size = max(1, int(batch_size))

        # 文本处理参数
        self.one_word = one_word
        self.sentence = sentence
        self.max_line_width = max_line_width
        self.max_line_count = max_line_count
        self.max_comma = max_comma
        self.max_comma_cent = max_comma_cent
        self.prompt = prompt

        self.process = None
        self._cancelled = False

        # 断句宽度
        if self.language in ["zh", "ja", "ko"]:
            self.max_line_width = 30
        else:
            self.max_line_width = 90

        # 断句选项
        if self.need_word_time_stamp:
            self.one_word = 1
        else:
            self.one_word = 0
            self.sentence = True

        # 支持 device="auto" 自动优先选择 cuda
        if self.device == "auto":
            self.device = "cuda" if shutil.which("faster-whisper-xxl") else "cpu"

        # 根据设备选择程序
        if self.device == "cpu":
            if shutil.which("faster-whisper-xxl"):
                self.faster_whisper_program = "faster-whisper-xxl"
            else:
                if not shutil.which("faster-whisper"):
                    raise EnvironmentError("faster-whisper program not found，请确保已经下载。")
                self.faster_whisper_program = "faster-whisper"
                self.vad_method = ""
        elif self.device == "cuda":
            if not shutil.which("faster-whisper-xxl"):
                raise EnvironmentError(
                    "faster-whisper-xxl 程序未找到，请确保已经下载。"
                )
            self.faster_whisper_program = "faster-whisper-xxl"

    def _build_command(self, audio_input: str) -> List[str]:
        """Build command line arguments for faster-whisper."""

        cmd = [
            str(self.faster_whisper_program),
            "-m",
            str(self.model_path),
            # "--verbose", "true",
            "--print_progress",
        ]

        # 添加模型目录参数
        if self.model_dir:
            cmd.extend(["--model_dir", str(self.model_dir)])

        cmd.extend([str(audio_input), "-d", self.device, "--output_format", self.output_format])

        # 有指定语言才传 -l，空字符串让 faster-whisper 自动检测
        if self.language:
            cmd.extend(["-l", self.language])

        # 输出目录
        if self.output_dir:
            cmd.extend(["-o", str(self.output_dir)])
        else:
            cmd.extend(["-o", "source"])

        # VAD 相关参数
        if self.vad_filter:
            cmd.extend(
                [
                    "--vad_filter",
                    "true",
                    "--vad_threshold",
                    f"{self.vad_threshold:.2f}",
                ]
            )
            if self.vad_method:
                cmd.extend(["--vad_method", self.vad_method])
        else:
            cmd.extend(["--vad_filter", "false"])

        # 人声分离
        if self.ff_mdx_kim2 and self.faster_whisper_program.startswith(
            "faster-whisper-xxl"
        ):
            cmd.append("--ff_mdx_kim2")

        # 文本处理参数
        if self.one_word:
            self.one_word = 1
        else:
            self.one_word = 0
        if self.one_word in [0, 1, 2]:
            cmd.extend(["--one_word", str(self.one_word)])

        if self.sentence:
            cmd.extend(
                [
                    "--sentence",
                    "--max_line_width",
                    str(self.max_line_width),
                    "--max_line_count",
                    str(self.max_line_count),
                    "--max_comma",
                    str(self.max_comma),
                    "--max_comma_cent",
                    str(self.max_comma_cent),
                ]
            )

        # 提示词
        if self.prompt:
            cmd.extend(["--initial_prompt", self.prompt])

        # 完成的提示音
        cmd.extend(["--beep_off"])

        # GPU 提速参数：float16 + 标准 patience 1.0 + 抗幻觉阈值 + 可选 30 秒分块并行
        if self.device == "cuda":
            cmd.extend(
                [
                    "--compute_type",
                    "float16",
                    "--patience",
                    "1.0",
                    "--no_speech_threshold",
                    "0.55",
                    "--compression_ratio_threshold",
                    "2.2",
                ]
            )
            if self.batched and self.faster_whisper_program.startswith(
                "faster-whisper-xxl"
            ):
                cmd.extend(["--batched", "--batch_size", str(self.batch_size)])
        elif is_rtx_50_series():
            cmd.extend(["--compute_type", "float16"])

        return cmd

    def _is_gibberish_hallucination(self, seg: ASRDataSeg) -> bool:
        """Detect obvious Whisper hallucination segments (impossible bursts & cross-script noise)."""
        text = seg.text.strip()
        if not text:
            return True

        duration_ms = seg.end_time - seg.start_time
        # 0ms ghost cues or physically impossible burst (>24 chars/sec under 250ms)
        if duration_ms <= 80:
            return True
        if duration_ms < 250 and len(text) > 6:
            return True

        # Cross-script gibberish when source language is CJK (e.g. Spanish 'habían' or random English noise)
        if self.language in {"ja", "zh", "ko"}:
            if re.search(r"[áéíóúñüàèìòùç¿¡]", text, re.IGNORECASE):
                return True
            # 2+ lowercase multi-letter Latin words mixed into CJK speech (keep ALL-CAPS acronyms like GPU/AI/TV)
            lower_latin_words = re.findall(r"\b[a-z]{3,}\b", text)
            if len(lower_latin_words) >= 2:
                return True

        return False

    def _make_segments(self, resp_data: str) -> List[ASRDataSeg]:
        asr_data = ASRData.from_srt(resp_data)

        # 幻觉文本关键词列表
        hallucination_keywords = [
            "请不吝点赞 订阅 转发",
            "打赏支持明镜",
            "ご視聴ありがとうございました",
            "チャンネル登録",
            "高評価お願いします",
            "Subtitles by",
            "Amara.org",
        ]
        # 过滤掉音乐标记、畸形时间戳和明显幻觉文本
        filtered_segments = []
        for seg in asr_data.segments:
            text = seg.text.strip()

            # 跳过音乐标记
            if text.startswith(("【", "[", "(", "（")):
                continue

            # 跳过包含幻觉关键词的文本
            if any(keyword in text for keyword in hallucination_keywords):
                continue

            # 跳过 Whisper 畸形时间戳与跨语种乱码幻觉
            if self._is_gibberish_hallucination(seg):
                logger.debug(
                    "Filtered Whisper hallucination [%d-%dms]: %s",
                    seg.start_time,
                    seg.end_time,
                    text,
                )
                continue

            # 收紧被过度拉伸的稀疏字幕（例如 9 个字持续 25 秒）
            duration_ms = seg.end_time - seg.start_time
            if duration_ms > 10000 and (duration_ms / max(1, len(text))) > 1200:
                seg.end_time = seg.start_time + max(3500, min(8000, len(text) * 450))

            filtered_segments.append(seg)

        return filtered_segments

    def cancel(self) -> None:
        """Terminate the running faster-whisper subprocess tree immediately."""
        self._cancelled = True
        proc = self.process
        if proc is not None and proc.poll() is None:
            try:
                import psutil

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

    def _run(
        self, callback: Optional[Callable[[int, str], None]] = None, **kwargs: Any
    ) -> str:
        def _default_callback(x, y):
            pass

        if callback is None:
            callback = _default_callback

        with tempfile.TemporaryDirectory() as temp_path:
            temp_dir = Path(temp_path)
            if isinstance(self.audio_input, str) and Path(self.audio_input).is_file():
                input_audio = Path(self.audio_input)
                self.output_dir = str(temp_dir)
                output_path = temp_dir / f"{input_audio.stem}.srt"
                cmd = self._build_command(str(input_audio))
            else:
                wav_path = temp_dir / "audio.wav"
                output_path = wav_path.with_suffix(".srt")
                if self.file_binary:
                    wav_path.write_bytes(self.file_binary)
                else:
                    raise ValueError("No audio data available")
                cmd = self._build_command(str(wav_path))

            logger.debug("Faster Whisper command: %s", " ".join(cmd))
            callback(*ASRStatus.TRANSCRIBING.with_progress(5))

            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="ignore",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )

            # 使用 StreamReader 处理输出
            reader = StreamReader(self.process)
            reader.start_reading()

            is_finish = False
            error_msg = ""
            last_progress = 0

            # 实时处理输出
            while True:
                if self._cancelled:
                    self.cancel()
                    raise InterruptedError("任务已取消")

                # 检查进程状态
                if self.process.poll() is not None:
                    # 进程已ended，Reading剩余输出
                    for stream_name, line in reader.get_remaining_output():
                        line = line.strip()
                        if line:
                            if "error" in line:
                                error_msg += line
                            else:
                                logger.debug(line)
                    break

                # Reading输出
                output = reader.get_output(timeout=0.1)
                if output:
                    stream_name, line = output
                    line = line.strip()
                    if line:
                        # 解析进度百分比
                        if match := re.search(r"(\d+)%", line):
                            progress = int(match.group(1))
                            if progress == 100:
                                is_finish = True
                            mapped_progress = int(5 + (progress * 0.9))
                            # 只允许进度单调递增
                            if mapped_progress > last_progress:
                                last_progress = mapped_progress
                                callback(mapped_progress, f"{mapped_progress}%")
                        if "Subtitles are written to" in line:
                            is_finish = True
                            callback(*ASRStatus.COMPLETED.callback_tuple())
                        if "error" in line or "Error" in line:
                            error_msg += line
                            logger.error(line)
                        else:
                            logger.debug(line)

            if self._cancelled:
                raise InterruptedError("任务已取消")

            if not is_finish:
                logger.error("Faster Whisper Error: %s", error_msg)
                raise RuntimeError(error_msg)

            # 判断是否识别成功
            if not output_path.exists():
                # Fallback: pick first generated .srt inside temp_dir
                srt_candidates = list(temp_dir.glob("*.srt"))
                if srt_candidates:
                    output_path = srt_candidates[0]
                else:
                    logger.debug("Faster Whisper 返回值: %s", self.process.returncode)
                    raise RuntimeError(f"Faster Whisper 输出文件不存在: {output_path}")

            logger.debug("Faster Whisper ASR completed")

            callback(*ASRStatus.COMPLETED.callback_tuple())

            return output_path.read_text(encoding="utf-8")

    def _get_key(self):
        """获取缓存key"""
        cmd = self._build_command("")
        cmd_hash = hashlib.md5(str(cmd).encode()).hexdigest()
        return f"{self.crc32_hex}-{cmd_hash}"


def is_rtx_50_series() -> bool:
    """检测是否为 RTX 50 系显卡"""
    if GPUtil is None:
        logger.debug("GPUtil 未安装，无法检测 GPU 型号")
        return False
    try:
        gpus = GPUtil.getGPUs()
        for gpu in gpus:
            gpu_name = gpu.name.lower()
            # 检测是否包含 50 系列标识，如 RTX 5090, RTX 5080 等
            if re.search(r"rtx\s*50\d{2}", gpu_name):
                logger.debug(f"Detected RTX 50 系显卡: {gpu.name}")
                return True
    except Exception as e:
        logger.debug(f"无法检测 GPU 型号: {e}")
    return False
