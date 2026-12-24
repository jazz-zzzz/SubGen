# SubGen

本地 GPU 双语字幕工作站：使用 **Faster-Whisper (CUDA)** 本地听译语音，配合 **Ollama 本地翻译大模型** 一键生成高质量双语外挂字幕（`.srt` / `.ass`），同时支持 **桌面 GUI** 与 **完整 CLI 命令行调用**。

## 核心特性

- **全本地 GPU 加速**：支持 `Faster-Whisper-XXL (CUDA)` + `large-v3` / `large-v3-turbo`，配合 `pyannote_v3` / `silero_v4` VAD 与可选人声分离（MDX-Net）。
- **App 内自主管理 Ollama**：
  - 打开桌面端自动异步拉起本地 Ollama 服务；
  - 主页右上角 & 设置页实时显示运行状态与显存占用，支持一键手动启停；
  - 退出 App 自动卸载显存并彻底关闭 Ollama 进程，不留后台驻留；
  - 自动绕过 Windows 系统代理（`127.0.0.1` / `localhost` 直连），批量 JSON 翻译异常时自动降级单句翻译。
- **Babel YouTube 同款双语 ASS 样式**：内置 `babel-youtube` 预设（ASS 原生 `BorderStyle=3` 半透明黑底框 + 译文在上/原文在下 + 柔和阴影），PotPlayer / MPV / Plex / Infuse 外挂直接生效。
- **绿色便携目录结构**：模型、缓存、日志与工作目录全部留在项目目录下，不占用系统盘。

## 快速启动（GUI 桌面端）

```powershell
# 无参数直接启动桌面界面
subgen
# 或使用无黑框启动脚本
pythonw.exe scripts\launch_subgen.py
```

也可以直接从 [GitHub Releases](https://github.com/jazz-zzzz/SubGen/releases) 下载 `SubGen-*-win64.zip` 解压后双击 `SubGen.exe` 运行（免装 Python）。

## CLI 命令行调用

SubGen 内置完整命令行工具，方便脚本自动化、批处理或供 Agent 调用。

### 常用子命令

| 命令 | 说明 |
| :--- | :--- |
| `subgen` / `subgen gui` | 启动桌面 GUI |
| `subgen process <视频>` | 全流程：听写 → 断句/优化 → 翻译 →（可选）合成 |
| `subgen transcribe <音视频>` | 仅语音听写为字幕（支持 `faster-whisper` / `whisper-cpp` / `whisper-api` / `bijian` / `jianying`） |
| `subgen subtitle <字幕>` | 对已有 `.srt` / `.ass` / `.vtt` 进行翻译、断句或校正 |
| `subgen synthesize <视频> -s <字幕>` | 将字幕软封装或硬烧录到视频中 |
| `subgen style` | 查看全部可用字幕样式预设（含 `babel-youtube`） |
| `subgen download <URL>` | 下载在线视频（YouTube、Bilibili 等） |
| `subgen dub <字幕>` | 基于字幕生成配音音频/视频 |
| `subgen config` / `subgen doctor` | 管理 CLI 配置 / 环境依赖自检 |

### 典型 CLI 用法示例

```powershell
# 1. 查看帮助与版本
subgen --version
subgen --help
subgen process --help

# 2. 本地 GPU 听写 + 本地 Ollama 翻译，直接输出双语外挂 ASS（不重编码视频）
subgen process movie.mp4 `
  --asr faster-whisper `
  --translator llm `
  --api-base http://127.0.0.1:11434/v1 `
  --api-key ollama `
  --model huihui_ai/gemma3-abliterated:12b-q8_0 `
  --to zh-Hans `
  --layout target-above `
  --style babel-youtube `
  --format ass `
  --no-split --no-optimize --no-synthesize

# 3. 仅用本地 Faster-Whisper 听写日语视频为 SRT
subgen transcribe episode.mkv --asr faster-whisper --language ja -o episode.ja.srt

# 4. 仅翻译已有字幕为中日双语 ASS
subgen subtitle episode.ja.srt `
  --translator llm `
  --api-base http://127.0.0.1:11434/v1 `
  --api-key ollama `
  --model huihui_ai/gemma3-abliterated:12b-q8_0 `
  --target-language zh-Hans `
  --layout target-above `
  --format ass `
  --no-split --no-optimize

# 5. 查看内置样式与环境自检
subgen style
subgen doctor
```

> 注：CLI 模式下调用本地 Ollama 前需先启动 `ollama serve`（或在 GUI 中打开右上角 Ollama 开关）。

## 开源协议

本项目遵循 [GPL-3.0](LICENSE) 开源协议。
