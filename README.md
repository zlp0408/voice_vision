# voice_vision · RK3588 本地中文语音视觉助手

> 唤醒词 → ASR → 千问/视觉 → TTS，全程在 RK3588 上本地运行。
> 不需要联网，不上传语音，不依赖云端大模型。

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-RK3588-green.svg)](#实测环境)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](#实测环境)

---

## 它是什么

对着板子说「小爱同学」，然后说一句话。它听完、想完、答完，用语音回你。

如果这句话里带「拍张照看看这是什么」，它会先拍一张，再把照片交给模型，
根据你看到的东西回答。

```
麦克风 ─► 唤醒词(KWS) ─► VAD 录音 ─► ASR ─┬─► 千问 ─► TTS ─► 喇叭
                                           │
摄像头 ───────────────────────────────────┴─► 视觉塔 ─┘
```

几个具体的能力：

| 你说 | 会发生什么 |
|---|---|
| 「小爱同学，今天天气怎么样」 | 取真实天气数据注入 prompt，按实况回答 |
| 「小爱同学，现在几点了」 | 报当前时间（不联网） |
| 「小爱同学，拍张照看看这是什么」 | 拍照 → 视觉塔 → 千问 → 念出你看到的东西 |
| 「小爱同学，讲个笑话」 | 纯文本对话 |

---

## 为什么值得看

这个项目不是「调通一个 demo」，而是把一条完整链路的**每一环都踩过坑、量过数据**：

| 问题 | 现象 | 根因 |
|---|---|---|
| 模型说「这是一张完全黑暗的图像」 | 照片明明很亮 | `.rknn` 里已烧进归一化，外面再归一化一次就变成纯黑 |
| 回答全是乱码 | 形状检查全部通过 | 4 个张量沿错误维度拼接，长度对但内容错位 |
| 国内地址也要 8 秒 | `ping` 只 252 ms | 板子上 `getaddrinfo()` 卡在某个不响应的 nameserver |
| 千问启动失败 | `failed to malloc npu memory` | `errno 14` 是 `EFAULT` 不是 `ENOMEM`，两个进程抢 NPU |
| 唤醒词进程直接退出 | 只打一行 `Encode keywords failed` | 词表里有注释，sherpa 的 `std::stof("")` 抛异常 |

27 个坑的完整「错误原文 → 原因 → 修法」对照表在
[`docs/07-踩坑记录.md`](docs/07-踩坑记录.md)。

---

## 实测环境

| 项 | 版本 / 型号 |
|---|---|
| 板子 | 正点原子 ATK-DLRK3588（RK3588，16 GB） |
| 系统 | Buildroot 2021.11，内核 5.10.209 |
| NPU | RKNN Runtime 2.3.2 / RKLLM Runtime 1.2.3 |
| 摄像头 | ATK-MCIMX415（IMX415，4-lane MIPI，3864×2192） |
| 音频 | ES8388 codec，`plughw:3,0` |
| Python | 3.12（板上系统 python3） |

> **本项目只能在 RK3588 板上运行。**
> 代码里指模型用的是 `/userdata/install/...` 绝对路径，在 x86 电脑上只能做
> 语法检查，跑不了任何功能。

---

## 需要的模型

**模型不随仓库分发**（合计约 3.5 GB，且各有独立许可证）。来源、转换命令、
校验值见 [`models/README.md`](models/README.md)。

| 环节 | 模型 | 格式 | 大小 | 跑在哪 |
|---|---|---|---:|---|
| 唤醒词 | sherpa-onnx KWS zipformer 3.3M | `.onnx` ×3 | 4.9 MB | CPU |
| VAD | silero_vad | `.onnx` | 643 KB | CPU |
| ASR | Zipformer 流式（中英） | `.rknn` ×3 | 62 MB | **NPU** |
| 千问 | Qwen3-VL-2B-Instruct W8A8 | `.rkllm` | 2.2 GB | **NPU** |
| 视觉塔 | Qwen3-VL vision encoder | `.rknn` | 811 MB | **NPU** |
| TTS | matcha-icefall-zh-baker + vocos | `.onnx` | 54 MB | CPU |

**为什么唤醒词和 TTS 跑 CPU**：NPU 那 1.6 GB 要留给千问。3.3 MB 的 KWS 在
CPU 上常驻几乎不耗资源，放 NPU 反而会和千问抢内存。

---

## 目录

```
voice_vision/
├── src/        主流程 Python（13 个文件，平铺保证 import 不坏）
├── cpp/        C++ 桥接层（llm_demo、vl_probe）+ librkllmrt.so
├── scripts/    一键运行脚本（拍照问答、看图问答、模型检查）
├── tools/      只读诊断工具（摄像头、音频、NPU、网络）—— 出问题时用
├── docs/       7 篇原理与排障文档
└── models/     模型清单与获取方式（实际文件不入库）
```

每个目录都有自己的 `README.md`，从那里看比翻文档快。

---

## 快速开始

### 1. 把仓库放到板上

```bash
git clone https://github.com/zlp0408/voice_vision.git \
          /userdata/install/project/voice_assistant
cd /userdata/install/project/voice_assistant
```

### 2. 准备模型

```bash
sh scripts/setup_models.sh
```

它会逐个检查 6 类模型，缺什么列什么。按
[`models/README.md`](models/README.md) 补齐，直到全部变绿。

### 3. 编译 C++ 桥接层

```bash
cd cpp && mkdir -p build && cd build
cmake .. && make -j4
# 产出 llm_demo 和 vl_probe
```

### 4. 自检

```bash
cd ../..
python3 src/config.py      # 模型齐全性
python3 src/kws.py --list  # 唤醒词能否解析
```

### 5. 跑起来

```bash
python3 src/voice_chat.py --wake
```

说「小爱同学」，然后说你的问题。

不带 `--wake` 时按回车开始录音 —— 调试时免去每次说唤醒词。

---

## 单独测某一环

链路长，出问题时先定位到具体环节：

```bash
# 只测唤醒词（命中一次就退出）
python3 src/kws.py

# 只测拍照
python3 src/camera.py

# 只测看图问答
python3 src/vision.py output/shot.jpg "这是什么"

# 只测时间和天气
python3 src/facts.py

# 只测单句 TTS
python3 src/tts_say.py "你好，今天天气不错"
```

`src/README.md` 里有每个文件的用途和能不能单独跑。

---

## 设计上几个刻意的选择

这几个决定都是踩过坑之后定下来的，不是随手写的：

### 视觉塔和千问走子进程，绝不同时持有模型

`rkllm_run` 要申请约 **1.6 GB NPU 内存**。两个进程同时持有同一份模型会直接失败：

```
E rkllm: failed to malloc npu memory, size: 1720451072, flags: 0x2
```

注意 `errno 14` 是 `EFAULT` 不是 `ENOMEM` —— 系统内存再空也没用，这是 NPU
设备侧的内存池。

所以看图前先 `llm.close()`，看完再 `llm.start()`（约 2.7 秒）。
代价明确，收益是不出错。

### 自带 DNS 解析

板子上 `getaddrinfo()` **稳定耗时 8.0~8.1 秒**，而同一域名的 TCP 连接只要
0.05 秒。原因是某个 nameserver 不响应，等满超时才换下一个。

`fastdns.py` 自己构造 DNS 报文，并发问三个公共 DNS，**47 毫秒**。

### 事实注入，而不是联网检索

千问是本地 2B 模型，不知道现在几点，也上不了网。问它天气，它会编一个看着很
合理的答案 —— 温度、湿度、风向都有，全是假的。

`facts.py` 判断意图，取真实数据，拼在 prompt 前面。查不到时明确告诉模型
「查不到」，否则它还是会编。

---

## 文档

| 文档 | 内容 |
|---|---|
| [01-环境与硬件](docs/01-环境与硬件.md) | 板子、系统、外设的具体配置 |
| [02-模型准备](docs/02-模型准备.md) | 每个模型从哪来、怎么转、怎么验 |
| [03-摄像头接入](docs/03-摄像头接入.md) | IMX415 原理图分析、v4l2 排障全流程 |
| [04-唤醒词](docs/04-唤醒词.md) | 拼音词表规则、阈值调参 |
| [05-事实注入](docs/05-事实注入.md) | 时间/天气注入、DNS 优化原理 |
| [06-排障手册](docs/06-排障手册.md) | NPU 内存、音频设备号、黑帧 |
| [07-踩坑记录](docs/07-踩坑记录.md) | 27 个坑的错误原文 → 原因 → 修法 |

出问题先看 [`tools/README.md`](tools/README.md) —— 每个诊断脚本对应一个
可复现的故障，写了怎么读输出。

---

## 授权

本项目代码以 [Apache-2.0](LICENSE) 发布。

---

## 鸣谢

本项目的整体架构和链路设计参考了
**[zyp0424/Qwen-Chat-Assistant](https://github.com/zyp0424/Qwen-Chat-Assistant)**
—— 同一位作者在 RK3588 上用 Qwen3-VL 做语音助手的完整实践。它把
「唤醒词 → ASR → 视觉 → 千问 → TTS」这条链路的整体思路、模块划分和文档组织
方式讲得比我清楚得多，建议先看那个项目。

本项目在此基础上做了不同的技术选择（ASR 走 NPU、千问用自定义管道协议、
增加了事实注入和 DNS 优化），并把过程中踩的坑单独记录了下来。

用到的第三方组件：

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)（Apache-2.0）——
  唤醒词、VAD、TTS 的本地 ONNX 推理
- [Rockchip RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2) 与
  [RKNN-LLM](https://github.com/airockchip/rknn-llm)（Rockchip）—— NPU 推理运行时
- `src/zipformer1.py` 改编自 Rockchip 官方 Zipformer ASR demo，文件头保留了
  原始声明和改动说明
- `cpp/llm_demo.cpp` 基于 Rockchip 官方 llm_demo 改造，新增 `--pipe` 管道模式
- 天气数据来自 [t.weather.itboy.net](http://t.weather.itboy.net)（中国天气网镜像）
  与 [open-meteo](https://open-meteo.com)

> `cpp/lib/librkllmrt.so` 是 Rockchip 的运行时库，随仓库一起分发以便直接编译
> 运行；它遵循 Rockchip 自己的授权条款，不是本项目的 Apache-2.0 授权范围。
