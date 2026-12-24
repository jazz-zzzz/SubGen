# SubGen

本地 GPU 双语字幕工作站：使用 **Faster-Whisper (CUDA)** 本地听译语音，配合 **Ollama 本地翻译大模型** 一键生成高质量双语外挂字幕（`.srt` / `.ass`）。

## 核心特性

- **全本地 GPU 加速**：支持 `Faster-Whisper-XXL (CUDA)` + `large-v3-turbo` / `large-v3`，配合 `silero_v4` VAD 与可选人声分离（MDX-Net）。
- **App 内自主管理 Ollama**：
  - 打开 SubGen 自动异步拉起本地 Ollama 服务；
  - 主页右上角 & 设置页实时显示运行状态与显存占用，支持一键手动启停；
  - 退出 SubGen 自动卸载显存并彻底关闭 Ollama 进程，不留后台驻留；
  - 自动绕过 Windows 系统代理（`127.0.0.1` / `localhost` 直连），批量 JSON 翻译异常时自动降级单句翻译。
- **Babel YouTube 同款双语 ASS 样式**：内置 `babel-youtube` 预设（ASS 原生 `BorderStyle=3` 半透明黑底框 + 译文在上/原文在下 + 柔和阴影），PotPlayer / MPV / Plex / Infuse 外挂直接生效。
- **绿色便携目录结构**：模型、缓存、日志与工作目录全部留在项目目录下，不占用系统盘。

## 快速启动

```powershell
# 启动桌面界面（无黑框）
pythonw.exe scripts\launch_subgen.py
```

或在配置好虚拟环境后直接运行：

```powershell
subgen
```

## 开源协议

本项目遵循 [GPL-3.0](LICENSE) 开源协议。
