"""SubGen Studio — Unified one-screen drag-and-drop subtitle workbench."""

from __future__ import annotations

import datetime
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from PyQt5.QtCore import QStandardPaths, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    HyperlinkButton,
    IndeterminateProgressBar,
    InfoBar,
    InfoBarPosition,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SubtitleLabel,
    TableWidget,
    TitleLabel,
    ToolButton,
)

from videocaptioner.config import VERSION
from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.entities import (
    SubtitleLayoutEnum,
    SupportedAudioFormats,
    SupportedVideoFormats,
    VideoInfo,
)
from videocaptioner.core.utils.platform_utils import open_folder, reveal_in_explorer
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.components.OllamaStatusWidget import OllamaStatusBarWidget
from videocaptioner.ui.thread.subgen_job_runner import (
    MediaProbeHelper,
    StudioJob,
    SubGenPipelineWorker,
    asr_to_preview_rows,
)
from videocaptioner.ui.view.log_window import LogWindow

QUICK_LANGUAGES = [
    "自动检测",
    "日本語",
    "英语",
    "中文",
    "韩语",
    "粤语",
    "法语",
    "德语",
    "西班牙语",
    "俄语",
]

STAGE_NAMES = ["① 提取音频", "② GPU 听写", "③ AI 翻译", "④ 导出字幕"]


def _is_supported_media(path: str) -> bool:
    ext = Path(path).suffix.lstrip(".").lower()
    valid = {f.value for f in SupportedVideoFormats} | {f.value for f in SupportedAudioFormats}
    return ext in valid


def _format_duration(seconds: float) -> str:
    if not seconds or seconds <= 0:
        return ""
    return str(datetime.timedelta(seconds=int(seconds)))


def _status_badge_style(status: str) -> tuple[str, str]:
    mapping = {
        "pending": ("待开始", "background: rgba(255,255,255,0.08); color: #D0D0D0;"),
        "running": ("处理中", "background: rgba(40,240,139,0.18); color: #28F08B;"),
        "done": ("已完成", "background: rgba(40,240,139,0.22); color: #28F08B;"),
        "cancelled": ("已取消", "background: rgba(245,166,35,0.20); color: #F5A623;"),
        "failed": ("失败", "background: rgba(255,90,90,0.22); color: #FF6B6B;"),
    }
    return mapping.get(status, ("待开始", "background: rgba(255,255,255,0.08); color: #D0D0D0;"))


class DropZoneCard(QFrame):
    """Drag-and-drop area accepting single or multiple media files (local or NAS)."""

    filesDropped = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DropZoneCard")
        self.setAcceptDrops(True)
        self.setMinimumHeight(96)
        self.setMaximumHeight(112)
        self._set_hover_style(False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(14)

        text_box = QVBoxLayout()
        text_box.setSpacing(4)
        self.title_lbl = BodyLabel("拖入一个或多个视频 / 音频到此处", self)
        self.title_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #F2F2F2; background: transparent;")
        self.hint_lbl = CaptionLabel("支持本地与 NAS 路径 · 拖入后先停在任务卡片，可调参数再开始", self)
        self.hint_lbl.setStyleSheet("font-size: 12px; color: #9A9A9A; background: transparent;")
        text_box.addWidget(self.title_lbl)
        text_box.addWidget(self.hint_lbl)

        self.pick_btn = PushButton(FIF.FOLDER_ADD, "添加文件", self)
        self.pick_btn.setFixedHeight(34)
        self.pick_btn.clicked.connect(self._browse_files)

        layout.addLayout(text_box, 1)
        layout.addWidget(self.pick_btn, 0, Qt.AlignVCenter)

    def _set_hover_style(self, active: bool) -> None:
        if active:
            self.setStyleSheet(
                """
                QFrame#DropZoneCard {
                    background-color: rgba(40, 240, 139, 0.10);
                    border: 1.5px dashed #28F08B;
                    border-radius: 12px;
                }
                """
            )
        else:
            self.setStyleSheet(
                """
                QFrame#DropZoneCard {
                    background-color: rgba(255, 255, 255, 0.035);
                    border: 1.5px dashed rgba(255, 255, 255, 0.18);
                    border-radius: 12px;
                }
                """
            )

    def _browse_files(self) -> None:
        exts = " ".join(
            f"*.{f.value}" for f in [*SupportedVideoFormats, *SupportedAudioFormats]
        )
        start_dir = QStandardPaths.writableLocation(QStandardPaths.MoviesLocation)
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择视频或音频文件", start_dir, f"音视频文件 ({exts});;所有文件 (*.*)"
        )
        if files:
            self.filesDropped.emit(files)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = [u.toLocalFile() for u in event.mimeData().urls()]
            if any(_is_supported_media(p) for p in urls if p):
                self._set_hover_style(True)
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event):
        self._set_hover_style(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._set_hover_style(False)
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        valid = [p for p in files if p and _is_supported_media(p)]
        if valid:
            self.filesDropped.emit(valid)
            event.acceptProposedAction()
        else:
            event.ignore()


class JobQueueCard(QFrame):
    """Per-video queue card with inline parameter controls (language, track, MDX-Net)."""

    selected = pyqtSignal(str)
    removeRequested = pyqtSignal(str)
    openFolderRequested = pyqtSignal(str)

    def __init__(self, job: StudioJob, parent=None):
        super().__init__(parent)
        self.job = job
        self._is_selected = False
        self.setObjectName("JobQueueCard")
        self.setCursor(Qt.PointingHandCursor)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 12, 10)
        root.setSpacing(8)

        # Top row: filename + status pill + folder/remove buttons
        top = QHBoxLayout()
        top.setSpacing(8)

        self.name_lbl = BodyLabel(Path(job.file_path).name, self)
        self.name_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #F0F0F0; background: transparent;")
        self.name_lbl.setWordWrap(False)

        self.badge_lbl = QLabel(self)
        self.badge_lbl.setAlignment(Qt.AlignCenter)
        self.badge_lbl.setFixedHeight(22)

        self.folder_btn = ToolButton(FIF.FOLDER, self)
        self.folder_btn.setFixedSize(26, 26)
        self.folder_btn.setToolTip("打开输出目录")
        self.folder_btn.hide()
        self.folder_btn.clicked.connect(lambda: self.openFolderRequested.emit(self.job.job_id))

        self.remove_btn = ToolButton(FIF.CLOSE, self)
        self.remove_btn.setFixedSize(26, 26)
        self.remove_btn.setToolTip("移除任务")
        self.remove_btn.clicked.connect(lambda: self.removeRequested.emit(self.job.job_id))

        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.badge_lbl, 0)
        top.addWidget(self.folder_btn, 0)
        top.addWidget(self.remove_btn, 0)
        root.addLayout(top)

        # Metadata row
        self.meta_lbl = CaptionLabel("正在读取媒体信息...", self)
        self.meta_lbl.setStyleSheet("font-size: 11px; color: #9A9A9A; background: transparent;")
        root.addWidget(self.meta_lbl)

        # Inline parameter controls row (editable when pending/failed/cancelled)
        params = QHBoxLayout()
        params.setSpacing(8)

        lang_lbl = CaptionLabel("语言", self)
        lang_lbl.setStyleSheet("font-size: 11px; color: #A0A0A0; background: transparent;")
        self.lang_combo = ComboBox(self)
        self.lang_combo.addItems(QUICK_LANGUAGES)
        if job.language_label in QUICK_LANGUAGES:
            self.lang_combo.setCurrentText(job.language_label)
        self.lang_combo.setFixedHeight(28)
        self.lang_combo.setMinimumWidth(92)
        self.lang_combo.currentTextChanged.connect(self._on_lang_changed)

        self.track_combo = ComboBox(self)
        self.track_combo.setFixedHeight(28)
        self.track_combo.setMinimumWidth(96)
        self.track_combo.hide()
        self.track_combo.currentIndexChanged.connect(self._on_track_changed)

        self.mdx_check = CheckBox("人声分离", self)
        self.mdx_check.setChecked(job.vocal_separation)
        self.mdx_check.setToolTip("开启 MDX-Net 降噪分离背景音，适合 BGM 很重的视频")
        self.mdx_check.stateChanged.connect(self._on_mdx_changed)

        self.batched_check = CheckBox("并行加速", self)
        self.batched_check.setChecked(job.batched)
        self.batched_check.setToolTip("30 秒分块 16 路并行 GPU 听写（快 3–4 倍，默认开启；硬核长演讲可取消）")
        self.batched_check.stateChanged.connect(self._on_batched_changed)

        params.addWidget(lang_lbl)
        params.addWidget(self.lang_combo)
        params.addWidget(self.track_combo)
        params.addSpacing(4)
        params.addWidget(self.batched_check)
        params.addWidget(self.mdx_check)
        params.addStretch(1)
        root.addLayout(params)

        self.refresh_state()

    def mousePressEvent(self, event):
        self.selected.emit(self.job.job_id)
        super().mousePressEvent(event)

    def _on_lang_changed(self, text: str) -> None:
        self.job.language_label = text

    def _on_track_changed(self, idx: int) -> None:
        if idx >= 0:
            self.job.audio_track_index = idx

    def _on_mdx_changed(self, state: int) -> None:
        self.job.vocal_separation = state == Qt.Checked

    def _on_batched_changed(self, state: int) -> None:
        self.job.batched = state == Qt.Checked

    def set_selected(self, selected: bool) -> None:
        self._is_selected = selected
        self._apply_card_border()

    def _apply_card_border(self) -> None:
        if self._is_selected:
            self.setStyleSheet(
                """
                QFrame#JobQueueCard {
                    background-color: rgba(40, 240, 139, 0.08);
                    border: 1px solid rgba(40, 240, 139, 0.55);
                    border-radius: 10px;
                }
                """
            )
        else:
            self.setStyleSheet(
                """
                QFrame#JobQueueCard {
                    background-color: rgba(255, 255, 255, 0.04);
                    border: 1px solid rgba(255, 255, 255, 0.09);
                    border-radius: 10px;
                }
                """
            )

    def set_video_info(self, info: Optional[VideoInfo]) -> None:
        self.job.video_info = info
        parts: list[str] = []
        try:
            size_mb = os.path.getsize(self.job.file_path) / (1024 * 1024)
            parts.append(f"{size_mb / 1024:.2f} GB" if size_mb >= 1024 else f"{size_mb:.1f} MB")
        except OSError:
            pass

        if info:
            if info.duration_seconds > 0:
                parts.insert(0, _format_duration(info.duration_seconds))
            if info.width and info.height:
                parts.insert(1, f"{info.width}×{info.height}")
            if len(info.audio_streams) > 1:
                self.track_combo.blockSignals(True)
                self.track_combo.clear()
                for i, st in enumerate(info.audio_streams):
                    lbl = f"音轨 {i + 1}" + (f" ({st.language})" if st.language else "")
                    self.track_combo.addItem(lbl)
                self.track_combo.setCurrentIndex(0)
                self.track_combo.blockSignals(False)
                self.track_combo.show()
                parts.append(f"{len(info.audio_streams)} 音轨")

        if str(self.job.file_path).startswith("\\\\"):
            parts.append("NAS")

        self.meta_lbl.setText(" · ".join(parts) if parts else str(Path(self.job.file_path).parent))

    def refresh_state(self) -> None:
        label, css = _status_badge_style(self.job.status)
        self.badge_lbl.setText(f" {label} ")
        self.badge_lbl.setStyleSheet(
            f"font-size: 11px; font-weight: 600; border-radius: 11px; padding: 0 8px; {css}"
        )

        editable = self.job.status in {"pending", "failed", "cancelled"}
        self.lang_combo.setEnabled(editable)
        self.track_combo.setEnabled(editable)
        self.batched_check.setEnabled(editable)
        self.mdx_check.setEnabled(editable)
        self.remove_btn.setVisible(self.job.status != "running")
        self.folder_btn.setVisible(self.job.status == "done")
        self._apply_card_border()


class StudioInterface(QWidget):
    """Unified one-screen SubGen workbench: drop, tweak params, run 4-step pipeline, live preview."""

    openSubtitleEditorRequested = pyqtSignal(str, str)  # subtitle_path, video_path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StudioInterface")
        self.setWindowTitle("工作台")
        self.setAcceptDrops(True)

        self._jobs: List[StudioJob] = []
        self._cards: Dict[str, JobQueueCard] = {}
        self._selected_job_id: Optional[str] = None
        self._running_job_id: Optional[str] = None
        self._run_started_at: float = 0.0
        self._log_window: Optional[LogWindow] = None

        self._prober = MediaProbeHelper(self)
        self._prober.probed.connect(self._on_media_probed, Qt.QueuedConnection)

        self._worker = SubGenPipelineWorker(self)
        self._worker.progressUpdated.connect(self._on_progress_updated, Qt.QueuedConnection)
        self._worker.previewUpdated.connect(self._on_preview_updated, Qt.QueuedConnection)
        self._worker.jobCompleted.connect(self._on_job_completed, Qt.QueuedConnection)
        self._worker.jobFailed.connect(self._on_job_failed, Qt.QueuedConnection)
        self._worker.jobCancelled.connect(self._on_job_cancelled, Qt.QueuedConnection)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 14, 24, 16)
        root.setSpacing(14)

        # ── Top Header Bar ────────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = TitleLabel("工作台", self)
        title_lbl.setStyleSheet("font-size: 22px; font-weight: 700; color: #F5F5F5;")
        self.config_summary_lbl = CaptionLabel(self._build_config_summary(), self)
        self.config_summary_lbl.setStyleSheet("font-size: 12px; color: #9E9E9E;")
        title_col.addWidget(title_lbl)
        title_col.addWidget(self.config_summary_lbl)

        self.ollama_status_widget = OllamaStatusBarWidget(self)

        header.addLayout(title_col, 1)
        header.addWidget(self.ollama_status_widget, 0, Qt.AlignVCenter)
        root.addLayout(header)

        # ── Main 2-Column Split Area ──────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.setHandleWidth(10)
        splitter.setStyleSheet("QSplitter::handle { background: transparent; }")

        # LEFT: Dropzone + Queue + Start/Cancel Controls
        left_widget = QWidget(self)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(10)

        self.drop_zone = DropZoneCard(left_widget)
        self.drop_zone.filesDropped.connect(self.add_files)
        left_layout.addWidget(self.drop_zone)

        queue_hdr = QHBoxLayout()
        self.queue_count_lbl = BodyLabel("任务队列 (0)", left_widget)
        self.queue_count_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #E0E0E0;")
        self.clear_done_btn = HyperlinkButton("", "清空已完成", left_widget)
        self.clear_done_btn.clicked.connect(self._clear_completed)
        queue_hdr.addWidget(self.queue_count_lbl)
        queue_hdr.addStretch(1)
        queue_hdr.addWidget(self.clear_done_btn)
        left_layout.addLayout(queue_hdr)

        self.queue_scroll = QScrollArea(left_widget)
        self.queue_scroll.setWidgetResizable(True)
        self.queue_scroll.setFrameShape(QFrame.NoFrame)
        self.queue_scroll.setStyleSheet("QScrollArea, QWidget#QueueContainer { background: transparent; }")
        self.queue_container = QWidget()
        self.queue_container.setObjectName("QueueContainer")
        self.queue_list_layout = QVBoxLayout(self.queue_container)
        self.queue_list_layout.setContentsMargins(0, 0, 4, 0)
        self.queue_list_layout.setSpacing(8)

        self.empty_queue_lbl = CaptionLabel("还没有任务，拖入视频或点上方「添加文件」开始", self.queue_container)
        self.empty_queue_lbl.setAlignment(Qt.AlignCenter)
        self.empty_queue_lbl.setStyleSheet("color: #7A7A7A; font-size: 12px; padding: 36px 12px;")
        self.queue_list_layout.addWidget(self.empty_queue_lbl)
        self.queue_list_layout.addStretch(1)

        self.queue_scroll.setWidget(self.queue_container)
        left_layout.addWidget(self.queue_scroll, 1)

        # Primary Start / Cancel row
        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.start_btn = PrimaryPushButton(FIF.PLAY, "开始处理", left_widget)
        self.start_btn.setFixedHeight(38)
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._on_primary_action)

        self.cancel_btn = PushButton(FIF.CANCEL, "取消当前任务", left_widget)
        self.cancel_btn.setFixedHeight(38)
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)

        action_row.addWidget(self.start_btn, 1)
        action_row.addWidget(self.cancel_btn, 1)
        left_layout.addLayout(action_row)

        # RIGHT: 4-Step Pipeline Progress + Live Bilingual Subtitle Preview
        right_widget = QWidget(self)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(10)

        # 4-Step Progress Card
        self.progress_card = CardWidget(right_widget)
        prog_layout = QVBoxLayout(self.progress_card)
        prog_layout.setContentsMargins(16, 14, 16, 14)
        prog_layout.setSpacing(10)

        # Stepper row
        steps_row = QHBoxLayout()
        steps_row.setSpacing(6)
        self._step_labels: list[QLabel] = []
        for idx, text in enumerate(STAGE_NAMES):
            lbl = QLabel(text, self.progress_card)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedHeight(28)
            self._step_labels.append(lbl)
            steps_row.addWidget(lbl, 1)
        prog_layout.addLayout(steps_row)

        # Status text + elapsed time
        status_row = QHBoxLayout()
        self.stage_detail_lbl = BodyLabel("等待添加视频任务", self.progress_card)
        self.stage_detail_lbl.setStyleSheet("font-size: 13px; color: #E8E8E8;")
        self.elapsed_lbl = CaptionLabel("", self.progress_card)
        self.elapsed_lbl.setStyleSheet("font-size: 12px; color: #9E9E9E;")
        status_row.addWidget(self.stage_detail_lbl, 1)
        status_row.addWidget(self.elapsed_lbl, 0)
        prog_layout.addLayout(status_row)

        # Determinate + Indeterminate progress bars
        self.progress_bar = ProgressBar(self.progress_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.indeterminate_bar = IndeterminateProgressBar(self.progress_card)
        self.indeterminate_bar.hide()
        prog_layout.addWidget(self.progress_bar)
        prog_layout.addWidget(self.indeterminate_bar)

        # Completed result quick actions (hidden until a done job is selected)
        self.result_bar = QWidget(self.progress_card)
        res_layout = QHBoxLayout(self.result_bar)
        res_layout.setContentsMargins(0, 4, 0, 0)
        res_layout.setSpacing(8)
        self.result_path_lbl = CaptionLabel("", self.result_bar)
        self.result_path_lbl.setStyleSheet("font-size: 12px; color: #28F08B;")
        self.open_out_btn = PushButton(FIF.FOLDER, "打开目录", self.result_bar)
        self.open_out_btn.setFixedHeight(30)
        self.open_out_btn.clicked.connect(self._open_selected_output)
        self.edit_sub_btn = PushButton(FIF.EDIT, "微调字幕", self.result_bar)
        self.edit_sub_btn.setFixedHeight(30)
        self.edit_sub_btn.clicked.connect(self._open_selected_in_editor)
        res_layout.addWidget(self.result_path_lbl, 1)
        res_layout.addWidget(self.open_out_btn)
        res_layout.addWidget(self.edit_sub_btn)
        self.result_bar.hide()
        prog_layout.addWidget(self.result_bar)

        right_layout.addWidget(self.progress_card)

        # Live Bilingual Subtitle Preview Card
        preview_card = CardWidget(right_widget)
        prev_layout = QVBoxLayout(preview_card)
        prev_layout.setContentsMargins(14, 12, 14, 12)
        prev_layout.setSpacing(8)

        prev_hdr = QHBoxLayout()
        prev_title = SubtitleLabel("字幕实时预览", preview_card)
        prev_title.setStyleSheet("font-size: 14px; font-weight: 600; color: #F0F0F0;")
        self.preview_count_lbl = CaptionLabel("开始处理后将实时流式展示听写与翻译文本", preview_card)
        self.preview_count_lbl.setStyleSheet("font-size: 12px; color: #9A9A9A;")
        self.log_btn = HyperlinkButton("", "查看日志", preview_card)
        self.log_btn.clicked.connect(self._show_log_window)
        prev_hdr.addWidget(prev_title)
        prev_hdr.addSpacing(8)
        prev_hdr.addWidget(self.preview_count_lbl, 1)
        prev_hdr.addWidget(self.log_btn)
        prev_layout.addLayout(prev_hdr)

        self.preview_table = TableWidget(preview_card)
        self.preview_table.setColumnCount(4)
        self.preview_table.setHorizontalHeaderLabels(["#", "时间轴", "译文", "原文"])
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.preview_table.setWordWrap(True)
        self.preview_table.setBorderVisible(True)
        self.preview_table.setBorderRadius(8)

        hdr = self.preview_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.preview_table.setColumnWidth(0, 42)
        self.preview_table.setColumnWidth(1, 118)

        prev_layout.addWidget(self.preview_table, 1)
        right_layout.addWidget(preview_card, 1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 44)
        splitter.setStretchFactor(1, 56)
        root.addWidget(splitter, 1)

        # Footer
        footer = QHBoxLayout()
        footer_lbl = CaptionLabel(f"SubGen {VERSION}", self)
        footer_lbl.setStyleSheet("font-size: 11px; color: #787878;")
        footer.addStretch(1)
        footer.addWidget(footer_lbl)
        footer.addStretch(1)
        root.addLayout(footer)

        self._update_stepper(-1)

    def showEvent(self, event):
        super().showEvent(event)
        self.config_summary_lbl.setText(self._build_config_summary())

    def _build_config_summary(self) -> str:
        asr = cfg.faster_whisper_model.value.value
        vad = cfg.faster_whisper_vad_method.value.value
        llm = cfg.ollama_model.value if cfg.llm_service.value.value == "Ollama" else cfg.llm_service.value.value
        style = cfg.subtitle_style_name.value
        return f"听写: {asr} ({vad})  ·  翻译: {llm}  ·  样式: {style}"

    def _update_stepper(self, active_stage: int, all_done: bool = False) -> None:
        for i, lbl in enumerate(self._step_labels):
            if all_done or i < active_stage:
                lbl.setStyleSheet(
                    "font-size: 12px; font-weight: 600; color: #28F08B;"
                    "background: rgba(40,240,139,0.14); border-radius: 6px; padding: 0 6px;"
                )
            elif i == active_stage:
                lbl.setStyleSheet(
                    "font-size: 12px; font-weight: 700; color: #FFFFFF;"
                    "background: rgba(40,240,139,0.32); border: 1px solid #28F08B; border-radius: 6px; padding: 0 6px;"
                )
            else:
                lbl.setStyleSheet(
                    "font-size: 12px; color: #888888;"
                    "background: rgba(255,255,255,0.04); border-radius: 6px; padding: 0 6px;"
                )

    # ── Queue Management ──────────────────────────────────────────────────────
    def add_files(self, paths: list[str]) -> None:
        existing = {j.file_path for j in self._jobs if j.status in {"pending", "running"}}
        added_any = False
        default_lang = cfg.transcribe_language.value.value
        if default_lang not in QUICK_LANGUAGES:
            default_lang = "自动检测"

        for p in paths:
            if not p or not _is_supported_media(p) or p in existing:
                continue
            job = StudioJob(
                file_path=p,
                language_label=default_lang,
                vocal_separation=bool(cfg.faster_whisper_ff_mdx_kim2.value),
                batched=bool(cfg.faster_whisper_batched.value),
            )
            self._jobs.append(job)
            card = JobQueueCard(job, self.queue_container)
            card.selected.connect(self._select_job)
            card.removeRequested.connect(self._remove_job)
            card.openFolderRequested.connect(self._open_job_folder)
            self._cards[job.job_id] = card
            # Insert before trailing stretch
            self.queue_list_layout.insertWidget(self.queue_list_layout.count() - 1, card)
            self._prober.probe_async(job.job_id, job.file_path)
            if self._selected_job_id is None:
                self._select_job(job.job_id)
            added_any = True

        if added_any:
            self.empty_queue_lbl.hide()
            self._refresh_queue_controls()
            if not self._worker.is_running:
                self.stage_detail_lbl.setText("已就绪：可微调左侧语言 / 音轨 / 人声分离后点击「开始处理」")

    def _find_job(self, job_id: Optional[str]) -> Optional[StudioJob]:
        if not job_id:
            return None
        for j in self._jobs:
            if j.job_id == job_id:
                return j
        return None

    def _on_media_probed(self, job_id: str, info: Optional[VideoInfo]) -> None:
        card = self._cards.get(job_id)
        if card:
            card.set_video_info(info)

    def _select_job(self, job_id: str) -> None:
        self._selected_job_id = job_id
        for jid, card in self._cards.items():
            card.set_selected(jid == job_id)

        job = self._find_job(job_id)
        if not job:
            return

        if job.job_id != self._running_job_id:
            if job.status == "done":
                self._update_stepper(3, all_done=True)
                self.progress_bar.show()
                self.indeterminate_bar.hide()
                self.progress_bar.setValue(100)
                self.stage_detail_lbl.setText(f"已完成：{Path(job.file_path).name}")
                self.result_path_lbl.setText(f"已输出：{Path(job.output_ass).name} / .srt")
                self.result_bar.show()
                if not job.preview_rows and job.output_ass and Path(job.output_ass).exists():
                    try:
                        reloaded = ASRData.from_subtitle_file(job.output_ass)
                        if (
                            cfg.subtitle_layout.value == SubtitleLayoutEnum.TRANSLATE_ON_TOP
                            and any(seg.translated_text for seg in reloaded.segments)
                        ):
                            for seg in reloaded.segments:
                                seg.text, seg.translated_text = seg.translated_text, seg.text
                        job.preview_rows = asr_to_preview_rows(reloaded)
                    except Exception:
                        pass
                self._render_preview(job.preview_rows, sum(1 for r in job.preview_rows if r[3]))
            elif job.status == "failed":
                self._update_stepper(-1)
                self.stage_detail_lbl.setText(f"失败：{job.error_message}")
                self.result_bar.hide()
                self._render_preview(job.preview_rows, sum(1 for r in job.preview_rows if r[3]))
            elif job.status == "cancelled":
                self._update_stepper(-1)
                self.stage_detail_lbl.setText("任务已取消，点击「开始处理」可重新运行")
                self.result_bar.hide()
                self._render_preview(job.preview_rows, sum(1 for r in job.preview_rows if r[3]))
            else:
                self._update_stepper(-1)
                self.progress_bar.show()
                self.indeterminate_bar.hide()
                self.progress_bar.setValue(0)
                self.stage_detail_lbl.setText(f"待开始：{Path(job.file_path).name}（调整参数后点「开始处理」）")
                self.result_bar.hide()
                self._render_preview([], 0)

    def _remove_job(self, job_id: str) -> None:
        if job_id == self._running_job_id:
            return
        self._jobs = [j for j in self._jobs if j.job_id != job_id]
        card = self._cards.pop(job_id, None)
        if card:
            self.queue_list_layout.removeWidget(card)
            card.deleteLater()
        if self._selected_job_id == job_id:
            self._selected_job_id = self._jobs[0].job_id if self._jobs else None
            if self._selected_job_id:
                self._select_job(self._selected_job_id)
            else:
                self._render_preview([], 0)
                self.result_bar.hide()
                self.stage_detail_lbl.setText("等待添加视频任务")
        if not self._jobs:
            self.empty_queue_lbl.show()
        self._refresh_queue_controls()

    def _clear_completed(self) -> None:
        done_ids = [j.job_id for j in self._jobs if j.status in {"done", "cancelled", "failed"}]
        for jid in done_ids:
            self._remove_job(jid)

    def _refresh_queue_controls(self) -> None:
        self.queue_count_lbl.setText(f"任务队列 ({len(self._jobs)})")
        runnable = [j for j in self._jobs if j.status in {"pending", "failed", "cancelled"}]
        is_running = self._worker.is_running
        self.start_btn.setVisible(not is_running)
        self.cancel_btn.setVisible(is_running)
        self.start_btn.setEnabled(bool(runnable))
        if len(runnable) > 1:
            self.start_btn.setText(f"开始处理 ({len(runnable)} 个任务)")
        else:
            self.start_btn.setText("开始处理")

    # ── Pipeline Execution ────────────────────────────────────────────────────
    def _on_primary_action(self) -> None:
        if self._worker.is_running:
            return
        self._start_next_runnable()

    def _start_next_runnable(self) -> None:
        # Prefer selected job if runnable; otherwise first pending/failed/cancelled
        target = self._find_job(self._selected_job_id)
        if not target or target.status not in {"pending", "failed", "cancelled"}:
            target = next((j for j in self._jobs if j.status in {"pending", "failed", "cancelled"}), None)
        if not target:
            self._running_job_id = None
            self._elapsed_timer.stop()
            self._refresh_queue_controls()
            return

        target.status = "running"
        target.error_message = ""
        target.preview_rows = []
        self._running_job_id = target.job_id
        self._select_job(target.job_id)
        if target.job_id in self._cards:
            self._cards[target.job_id].refresh_state()

        self.result_bar.hide()
        self._render_preview([], 0)
        self._run_started_at = time.monotonic()
        self.elapsed_lbl.setText("已耗时 00:00")
        self._elapsed_timer.start()
        self._refresh_queue_controls()
        self._worker.start_job(target)

    def _on_cancel_clicked(self) -> None:
        if self._worker.is_running:
            self.cancel_btn.setEnabled(False)
            self.stage_detail_lbl.setText("正在取消任务并清理子进程...")
            self._worker.cancel()

    def _tick_elapsed(self) -> None:
        if not self._worker.is_running:
            self._elapsed_timer.stop()
            return
        sec = int(time.monotonic() - self._run_started_at)
        m, s = divmod(sec, 60)
        self.elapsed_lbl.setText(f"已耗时 {m:02d}:{s:02d}")

    def _on_progress_updated(
        self, job_id: str, stage_idx: int, stage_title: str, detail: str, pct: int
    ) -> None:
        if job_id != self._running_job_id:
            return
        self._update_stepper(stage_idx)
        self.stage_detail_lbl.setText(detail)
        if pct < 0:
            self.progress_bar.hide()
            self.indeterminate_bar.show()
            self.indeterminate_bar.start()
        else:
            self.indeterminate_bar.stop()
            self.indeterminate_bar.hide()
            self.progress_bar.show()
            self.progress_bar.setValue(pct)

    def _on_preview_updated(self, job_id: str, rows: list, translated_count: int) -> None:
        job = self._find_job(job_id)
        if job:
            job.preview_rows = rows
        if job_id == self._selected_job_id or job_id == self._running_job_id:
            self._render_preview(rows, translated_count)

    def _render_preview(self, rows: list, translated_count: int) -> None:
        total = len(rows)
        if total == 0:
            self.preview_table.setRowCount(0)
            self.preview_count_lbl.setText("开始处理后将实时流式展示听写与翻译文本")
            return

        if translated_count > 0:
            self.preview_count_lbl.setText(f"共 {total} 句 · 已翻译 {translated_count} 句")
        else:
            self.preview_count_lbl.setText(f"已听写 {total} 句 · 等待翻译")

        vbar = self.preview_table.verticalScrollBar()
        at_bottom = vbar.value() >= max(0, vbar.maximum() - 40)

        self.preview_table.setUpdatesEnabled(False)
        self.preview_table.setRowCount(total)
        for row_idx, (num, ts, orig, trans) in enumerate(rows):
            num_item = QTableWidgetItem(str(num))
            num_item.setTextAlignment(Qt.AlignCenter)
            num_item.setForeground(QColor("#8E8E8E"))

            ts_item = QTableWidgetItem(ts)
            ts_item.setForeground(QColor("#9E9E9E"))

            if trans:
                trans_item = QTableWidgetItem(trans)
                trans_item.setForeground(QColor("#F5F5F5"))
            else:
                trans_item = QTableWidgetItem("待翻译...")
                trans_item.setForeground(QColor("#6E6E6E"))

            orig_item = QTableWidgetItem(orig)
            orig_item.setForeground(QColor("#B5BEC7"))

            self.preview_table.setItem(row_idx, 0, num_item)
            self.preview_table.setItem(row_idx, 1, ts_item)
            self.preview_table.setItem(row_idx, 2, trans_item)
            self.preview_table.setItem(row_idx, 3, orig_item)

        self.preview_table.setUpdatesEnabled(True)
        self.preview_table.resizeRowsToContents()

        if at_bottom and translated_count > 0:
            # Scroll to latest translated line
            target_row = min(total - 1, max(0, translated_count - 1))
            self.preview_table.scrollToItem(self.preview_table.item(target_row, 0))

    def _on_job_completed(self, job_id: str, srt_path: str, ass_path: str) -> None:
        self._elapsed_timer.stop()
        self.indeterminate_bar.stop()
        self.indeterminate_bar.hide()
        self.progress_bar.show()
        self.progress_bar.setValue(100)
        self.cancel_btn.setEnabled(True)

        job = self._find_job(job_id)
        if job:
            job.status = "done"
            job.output_srt = srt_path
            job.output_ass = ass_path
            if job_id in self._cards:
                self._cards[job_id].refresh_state()

        self._update_stepper(3, all_done=True)
        self.stage_detail_lbl.setText(f"完成：{Path(ass_path).name}")
        self.result_path_lbl.setText(f"已输出：{Path(ass_path).name} / .srt")
        self.result_bar.show()

        InfoBar.success(
            title="双语字幕生成完成",
            content=f"已保存到视频目录：{Path(ass_path).name}",
            duration=4000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

        self._running_job_id = None
        # Auto-advance if more pending jobs remain in queue
        next_pending = next((j for j in self._jobs if j.status == "pending"), None)
        if next_pending:
            self._select_job(next_pending.job_id)
            self._start_next_runnable()
        else:
            self._refresh_queue_controls()

    def _on_job_failed(self, job_id: str, error_msg: str) -> None:
        self._elapsed_timer.stop()
        self.indeterminate_bar.stop()
        self.indeterminate_bar.hide()
        self.progress_bar.show()
        self.cancel_btn.setEnabled(True)

        job = self._find_job(job_id)
        if job:
            job.status = "failed"
            job.error_message = error_msg
            if job_id in self._cards:
                self._cards[job_id].refresh_state()

        self._running_job_id = None
        self.stage_detail_lbl.setText(f"任务失败：{error_msg}")
        self._refresh_queue_controls()

        InfoBar.error(
            title="处理失败",
            content=error_msg,
            duration=6000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _on_job_cancelled(self, job_id: str) -> None:
        self._elapsed_timer.stop()
        self.indeterminate_bar.stop()
        self.indeterminate_bar.hide()
        self.progress_bar.show()
        self.progress_bar.setValue(0)
        self.cancel_btn.setEnabled(True)

        job = self._find_job(job_id)
        if job:
            job.status = "cancelled"
            if job_id in self._cards:
                self._cards[job_id].refresh_state()

        self._running_job_id = None
        self._update_stepper(-1)
        self.stage_detail_lbl.setText("任务已取消，可修改参数后重新点击「开始处理」")
        self._refresh_queue_controls()

    # ── Result Helpers ────────────────────────────────────────────────────────
    def _open_job_folder(self, job_id: str) -> None:
        job = self._find_job(job_id)
        if not job:
            return
        if job.output_ass and Path(job.output_ass).exists():
            reveal_in_explorer(job.output_ass)
        else:
            open_folder(str(Path(job.file_path).parent))

    def _open_selected_output(self) -> None:
        if self._selected_job_id:
            self._open_job_folder(self._selected_job_id)

    def _open_selected_in_editor(self) -> None:
        job = self._find_job(self._selected_job_id)
        if job and job.output_ass and Path(job.output_ass).exists():
            self.openSubtitleEditorRequested.emit(job.output_ass, job.file_path)

    def _show_log_window(self) -> None:
        if self._log_window is None:
            self._log_window = LogWindow()
        if self._log_window.isHidden():
            self._log_window.show()
        else:
            self._log_window.activateWindow()

    def stop_active_job(self) -> None:
        self._elapsed_timer.stop()
        if self._worker.is_running:
            self._worker.cancel()

    # Allow dropping files anywhere on the workbench window
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = [u.toLocalFile() for u in event.mimeData().urls()]
            if any(_is_supported_media(p) for p in urls if p):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        valid = [p for p in files if p and _is_supported_media(p)]
        if valid:
            self.add_files(valid)
            event.acceptProposedAction()
        else:
            event.ignore()
