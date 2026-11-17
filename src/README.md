# src/ —— 主流程代码

13 个 Python 文件，**全部平铺在这一层**。这么放不是懒：`voice_chat.py` 一条链上
依赖 12 个同目录模块，一旦分子目录就要改 import 或者操作 `sys.path`，很容易坏。

全部 `import config`，所以**必须在 `src/` 目录下运行**，或者用
`python3 src/voice_chat.py`（Python 会把脚本所在目录加进 `sys.path`）。

## 调用关系

```
voice_chat.py                        主循环
 ├── config.py                       所有路径的唯一来源
 ├── asr_llm_tts.py                  QwenPipe（千问子进程）+ Tts + load_asr
 │    ├── vad_recorder.py             VAD 录音，也提供 arecord 公共函数
 │    └── zipformer1.py               ASR 模型封装
 ├── kws.py                          唤醒词监听
 ├── camera.py                        拍照
 ├── vision.py                        看图问答 ──► vl_embed.py
 └── facts.py                         时间和天气注入 ──► fastdns.py
```

## 逐个说明

### 主流程

| 文件 | 行数 | 做什么 |
|---|---:|---|
| `config.py` | 290 | **所有路径的唯一来源。** 换目录、换板子只改这一个文件。`python3 config.py` 会逐个检查模型齐全性 |
| `voice_chat.py` | 355 | **入口。** 主循环：等唤醒词 → 录音 → ASR → 判断要不要拍照 → 千问 → TTS 播放 |
| `asr_llm_tts.py` | 540 | 三个类：`QwenPipe`（千问子进程管道协议）、`Tts`（合成+重采样）、`load_asr`。也支持文件→文件的单次全链路（`--audio_path`） |
| `vad_recorder.py` | 443 | VAD 录音：读 arecord 裸 PCM，开口才录、说完即停。模块级还提供 `spawn_arecord` / `kill_arecord` 等函数 |
| `zipformer1.py` | 564 | **第三方代码**（Rockchip 官方 Zipformer demo）。ASR 的模型加载和推理，本项目只是调用 |
| `kws.py` | 480 | 唤醒词监听。**自包含**，不依赖 `vad_recorder`（板上那份可能是旧版）。用 sherpa-onnx `KeywordSpotter` |
| `camera.py` | 171 | 拍照：`v4l2-ctl` 抓 NV12 → `ffmpeg` 转 JPEG。带黑帧检测和重抓 |
| `vision.py` | 216 | 看图问答：图片 → `vl_embed.py` 算特征 → `vl_probe` 送千问。两个步骤都走子进程 |
| `vl_embed.py` | 150 | 图片 → 视觉塔 `.rknn` → `image_embed.bin`。4 个输出张量沿特征维交错 |
| `facts.py` | 492 | 时间和天气注入：判断意图 → 取真实数据 → 拼在 prompt 前面 |
| `fastdns.py` | 316 | 自带 DNS 解析，并发问三个公共服务器。绕开板子上 8 秒的系统解析器 |
| `tts_say.py` | 138 | 单句合成并播放，调试用。路径全部来自 `config.py` |
| `vad_selftest.py` | 417 | VAD 切段逻辑自测，5 个场景，**不需要麦克风** |

### 能单独跑的

| 命令 | 作用 |
|---|---|
| `python3 config.py` | 检查所有模型是否齐全，缺什么列什么 |
| `python3 kws.py --list` | 只显示唤醒词，不录音 |
| `python3 kws.py` | 监听唤醒词，命中一次就退出 |
| `python3 camera.py` | 拍一张照片存到 `output/shot.jpg` |
| `python3 vision.py 图片.jpg "问题"` | 单张图片问答 |
| `python3 facts.py` | 自检：时间 + 天气能不能取到 |
| `python3 facts.py 今天天气怎么样` | 只看这句话会注入什么，不调模型 |
| `python3 fastdns.py` | 各 DNS 服务器往返时间对比 |
| `python3 tts_say.py "你好"` | 合成一句并播放 |
| `python3 vad_selftest.py` | VAD 切段逻辑自测 |
| `python3 asr_llm_tts.py --audio_path xxx.wav` | 文件→文件全链路 |

### 不能单独跑的

`voice_chat.py` 需要麦克风和喇叭；`vl_embed.py` 被 `vision.py` 调用，也可以手动
跑（`python3 vl_embed.py 图片.jpg`），但要先有 `.rknn` 模型。

## 几个容易踩的点

- **不要在 `src/` 以外的地方 `python3 src/xxx.py`** —— `import config` 会失败。
  用 `python3 src/xxx.py` 是对的（Python 自动把脚本目录加进 `sys.path`）。
- **`tts_say.py` 和 `bench_tts.py` 是两回事**：前者在 `src/`，是项目代码；
  后者在 `tools/py/`，是第三方风格的一次性测量脚本。
- **`zipformer1.py` 不要随便改**。它里面有跨 chunk 的缓存状态，改错的表现是
  「第二次识别开始乱码」，很难查。
- **`VISION_PYTHON` 和当前解释器可能不同**。`vision.py` 启动 `vl_embed.py` 时用
  `config.VISION_PYTHON`（默认 `python3`），因为 rknnlite 可能装在别的 conda
  环境里。如果报 `ModuleNotFoundError: rknnlite`，改这一个配置项。
