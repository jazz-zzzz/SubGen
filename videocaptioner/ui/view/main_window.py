import atexit
import os
import shutil

import psutil
from PyQt5.QtCore import QSize, QThread, QUrl
from PyQt5.QtGui import QDesktopServices, QIcon
from PyQt5.QtWidgets import QApplication
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    MessageBox,
    NavigationItemPosition,
    SplashScreen,
)

from videocaptioner.config import ASSETS_PATH, GITHUB_REPO_URL
from videocaptioner.core.constant import INFOBAR_DURATION_FOREVER
from videocaptioner.core.entities import LLMServiceEnum
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.common.ollama_controller import ollama_controller
from videocaptioner.ui.thread.version_checker_thread import VersionChecker
from videocaptioner.ui.view.llm_logs_interface import LLMLogsInterface
from videocaptioner.ui.view.setting_interface import SettingInterface
from videocaptioner.ui.view.studio_interface import StudioInterface
from videocaptioner.ui.view.subtitle_interface import SubtitleInterface
from videocaptioner.ui.view.subtitle_style_interface import SubtitleStyleInterface

LOGO_PATH = ASSETS_PATH / "logo.png"


class MainWindow(FluentWindow):
    def __init__(self):
        super().__init__()
        self.initWindow()

        # 创建子界面
        self.studioInterface = StudioInterface(self)
        self.subtitleInterface = SubtitleInterface(self)
        self.subtitleInterface.setObjectName("SubtitleInterface")
        self.subtitleStyleInterface = SubtitleStyleInterface(self)
        self.llmLogsInterface = LLMLogsInterface(self)
        self.settingInterface = SettingInterface(self)

        self.studioInterface.openSubtitleEditorRequested.connect(
            self._open_subtitle_in_editor
        )

        # 仅在显式开启启动检查更新时运行版本检查线程
        if cfg.get(cfg.checkUpdateAtStartUp):
            self.versionChecker = VersionChecker()
            self.versionChecker.newVersionAvailable.connect(self.onNewVersion)
            self.versionChecker.announcementAvailable.connect(self.onAnnouncement)

            self.versionThread = QThread()
            self.versionChecker.moveToThread(self.versionThread)
            self.versionThread.started.connect(self.versionChecker.perform_check)
            self.versionThread.start()

        # 初始化导航界面
        self.initNavigation()
        self.splashScreen.finish()

        # 检查系统依赖
        self._check_ffmpeg()

        # App 内自主管理本地 Ollama 状态监测与启停
        ollama_controller.actionCompleted.connect(self._on_ollama_action_completed)
        ollama_controller.start_monitoring()
        if cfg.llm_service.value == LLMServiceEnum.OLLAMA:
            ollama_controller.set_enabled(True, notify=False)

        # 注册退出处理，清理子进程与本地 Ollama
        atexit.register(self.stop)

    def initNavigation(self):
        """初始化导航栏"""
        # 添加导航项
        self.addSubInterface(self.studioInterface, FIF.HOME, self.tr("工作台"))
        self.addSubInterface(self.subtitleInterface, FIF.EDIT, self.tr("字幕微调"))
        self.addSubInterface(self.subtitleStyleInterface, FIF.FONT, self.tr("字幕样式"))
        self.addSubInterface(self.llmLogsInterface, FIF.HISTORY, self.tr("请求日志"))

        self.navigationInterface.addSeparator()

        # 在底部添加自定义小部件
        self.navigationInterface.addItem(
            routeKey="avatar",
            text="GitHub",
            icon=FIF.GITHUB,
            onClick=self.onGithubDialog,
            position=NavigationItemPosition.BOTTOM,
        )
        self.addSubInterface(
            self.settingInterface,
            FIF.SETTING,
            self.tr("Settings"),
            NavigationItemPosition.BOTTOM,
        )

        # 设置默认界面
        self.switchTo(self.studioInterface)

    def _open_subtitle_in_editor(self, subtitle_path: str, video_path: str):
        self.subtitleInterface.load_subtitle_file(subtitle_path)
        self.switchTo(self.subtitleInterface)

    def switchTo(self, interface):
        if interface.windowTitle():
            self.setWindowTitle(f"SubGen - {interface.windowTitle()}")
        else:
            self.setWindowTitle("SubGen")
        self.stackedWidget.setCurrentWidget(interface, popOut=False)

    def initWindow(self):
        """初始化窗口"""
        self.resize(1180, 780)
        self.setMinimumWidth(860)
        self.setWindowIcon(QIcon(str(LOGO_PATH)))
        self.setWindowTitle("SubGen")

        self.setMicaEffectEnabled(cfg.get(cfg.micaEnabled))

        # 创建启动画面
        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(106, 106))
        self.splashScreen.raise_()

        # 设置窗口位置, 居中
        desktop = QApplication.desktop().availableGeometry()
        w, h = desktop.width(), desktop.height()
        self.move(w // 2 - self.width() // 2, h // 2 - self.height() // 2)

        self.show()
        QApplication.processEvents()

    def onGithubDialog(self):
        """直接打开 SubGen GitHub 仓库"""
        QDesktopServices.openUrl(QUrl(GITHUB_REPO_URL))

    def onNewVersion(self, version, update_required, update_info, download_url):
        """新版本提示"""
        if update_required:
            title = "发现新版本, 需要更新"
            content = f"发现新版本 {version}\n\n" f"更新内容：\n{update_info}"
        else:
            title = "发现新版本"
            content = f"发现新版本 {version}\n\n{update_info}"

        w = MessageBox(title, content, self)
        w.yesButton.setText("立即更新")
        w.cancelButton.setText("稍后再说")

        if w.exec() or update_required:
            QDesktopServices.openUrl(QUrl(download_url))

        if update_required:
            self.homeInterface.setEnabled(False)
            self.batchProcessInterface.setEnabled(False)
            InfoBar.error(
                title="需要更新",
                content=self.tr("当前版本部分功能已被禁用。请尽快更新。"),
                isClosable=False,
                position=InfoBarPosition.BOTTOM,
                duration=-1,
                parent=self,
            )

    def onAnnouncement(self, content):
        """显示公告"""
        w = MessageBox("公告", content, self)
        w.yesButton.setText("我知道了")
        w.cancelButton.hide()
        w.exec()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "splashScreen"):
            self.splashScreen.resize(self.size())

    def _on_ollama_action_completed(self, ok: bool, message: str):
        if ok:
            InfoBar.success(
                title="Ollama",
                content=message,
                duration=2500,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
        else:
            InfoBar.error(
                title="Ollama",
                content=message,
                duration=4000,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )

    def closeEvent(self, event):
        super().closeEvent(event)
        self.stop()

        # 强制退出应用程序
        QApplication.quit()

    def stop(self):
        # 停止进行中的工作台任务
        if hasattr(self, "studioInterface"):
            try:
                self.studioInterface.stop_active_job()
            except Exception:
                pass

        # 找到 FFmpeg 等子进程并关闭
        try:
            process = psutil.Process(os.getpid())
            for child in process.children(recursive=True):
                child.kill()
        except Exception:
            pass

        # App 退出时自动卸载显存并关闭本地 Ollama
        if cfg.llm_service.value == LLMServiceEnum.OLLAMA or ollama_controller.is_running:
            ollama_controller.shutdown_sync()

    def _check_ffmpeg(self):
        """检查 FFmpeg 是否已安装"""
        if shutil.which("ffmpeg") is None:
            InfoBar.warning(
                self.tr("FFmpeg 未安装"),
                self.tr("软件处理音视频文件时需要 FFmpeg，请先安装"),
                duration=INFOBAR_DURATION_FOREVER,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
