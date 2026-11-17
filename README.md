# 语音助手：唤醒词 → ASR → 千问/视觉 → TTS

在 RK3588 开发板上跑的**全本地**中文语音助手。说一句唤醒词，说一句话，它听完、
想完、答完、念出来。全程不联网（除了查天气这一个可选功能）。

```
麦克风 ──► 唤醒词(KWS) ──► VAD录音 ──► ASR ──┬──► 千问 ──► TTS ──► 喇叭
                                              │
  摄像头 ─────────────────────────────────────┴──► 视觉塔 ──┘
```

说「小爱同学，拍张照看看这是什么」时，走的是下面这条带摄像头的支路。

## 实测环境

| 项 | 版本 / 型号 |
|---|---|
| 板子 | 正点原子 ATK-DLRK3588（RK3588，16 GB） |
| 系统 | Buildroot 2021.11，内核 5.10.209 |
| NPU | RKNN Runtime 2.3.2 / RKLLM Runtime 1.2.3 |
| 摄像头 | ATK-MCIMX415（IMX415，4-lane MIPI，3864×2192） |
| 音频 | ES8388 codec，`plughw:3,0` |
| Python | 3.12（板上系统 python3） |

**这个项目只能在 RK3588 板上跑。** 代码里大量使用 `/userdata/install/...`
绝对路径指向模型，在 x86 电脑上只能做语法检查，跑不了任何功能。

## 各环节用到的模型

| 环节 | 模型 | 格式 | 大小 |
|---|---|---|---|
| 唤醒词 | sherpa-onnx KWS zipformer 3.3M | `.onnx` ×3 | 4.9 MB |
| VAD | silero_vad | `.onnx` | 643 KB |
| ASR | Zipformer 流式（中英） | `.rknn` ×3 | 62 MB |
| 千问 | Qwen3-VL-2B-Instruct W8A8 | `.rkllm` | 2.2 GB |
| 视觉塔 | Qwen3-VL vision encoder | `.rknn` | 811 MB |
| TTS | matcha-icefall-zh-baker + vocos | `.onnx` | 54 MB |

**模型不随仓库分发**（总量约 3.5 GB）。来源、转换命令、校验值见
[`models/README.md`](models/README.md)。

## 目录

```
├── src/        主流程 Python（13 个文件，平铺保证 import 不坏）
├── cpp/        C++ 桥接层（llm_demo、vl_probe）+ librkllmrt.so
├── scripts/    一键运行脚本（拍照问答、看图问答、模型检查）
├── tools/      只读诊断工具（摄像头、音频、NPU、网络）—— 出问题时用
├── docs/       7 篇原理与排障文档
└── models/     模型清单与获取方式（实际文件不入库）
```

每个目录都有自己的 `README.md`，从那里看起比读文档快。

## 快速开始

### 1. 准备模型

```bash
# 把仓库放到板上任意位置
git clone https://github.com/zlp0408/voice_vision.git /userdata/install/project/voice_assistant
cd /userdata/install/project/voice_assistant

# 检查缺什么
sh scripts/setup_models.sh
```

按 `models/README.md` 的说明把模型放到对应位置，直到检查全绿。

### 2. 编译 C++ 桥接层

```bash
cd cpp && mkdir -p build && cd build
cmake .. && make -j4
# 产出 llm_demo 和 vl_probe
```

### 3. 自检

```bash
cd ../..
python3 src/config.py      # 模型齐全性
python3 src/kws.py --list  # 唤醒词能否解析
```

### 4. 跑起来

```bash
python3 src/voice_chat.py --wake
```

说「小爱同学」，然后说你的问题。

不带 `--wake` 时按回车开始录音（调试用，免去每次说唤醒词）。

## 为什么这么设计

几个决定值得单独说，都是踩过坑之后定下来的：

**视觉塔和 LLM 走子进程，不共进程**
`rkllm_run` 申请约 1.6 GB NPU 内存，两个进程同时持有同一份模型会直接失败
（`failed to malloc npu memory`）。所以看图前先关掉常驻的千问，看完再拉回来
（约 2.7 秒）。详见 [`docs/06-排障手册.md`](docs/06-排障手册.md)。

**自带 DNS 解析**
板上 `getaddrinfo` 稳定卡 8 秒（某个 nameserver 不响应，等满超时），而链路本身
只要 0.1 秒。`fastdns.py` 自己发 DNS 报文并发问三个公共服务器，47 毫秒。
详见 [`docs/05-事实注入.md`](docs/05-事实注入.md)。

**唤醒词跑 CPU，不占 NPU**
KWS 只有 3.3 MB，跑在 CPU 上几乎不耗资源。放 NPU 会和千问抢那 1.6 GB。

**事实注入而不是联网检索**
千问是本地模型，不知道现在几点。`facts.py` 在 prompt 前面塞一段真实数据
（时间、天气），让它照着说 —— 不微调、不改模型。查不到时明确告诉它「查不到」，
否则它会编一个看着合理的答案。

## 文档

| 文档 | 内容 |
|---|---|
| [01-环境与硬件](docs/01-环境与硬件.md) | 板子、系统、外设的具体配置 |
| [02-模型准备](docs/02-模型准备.md) | 每个模型从哪来、怎么转、怎么验 |
| [03-摄像头接入](docs/03-摄像头接入.md) | IMX415 原理图分析、v4l2 排障全流程 |
| [04-唤醒词](docs/04-唤醒词.md) | 拼音词表规则、阈值调参 |
| [05-事实注入](docs/05-事实注入.md) | 时间/天气注入、DNS 优化原理 |
| [06-排障手册](docs/06-排障手册.md) | NPU 内存、音频设备号、黑帧 |
| [07-踩坑记录](docs/07-踩坑记录.md) | 错误 → 原因 → 修法 对照表 |

## 授权与致谢

本项目代码以 Apache-2.0 发布（见 `LICENSE`）。

用到的第三方组件：

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)（Apache-2.0）——
  唤醒词、VAD、TTS
- [RKLLM](https://github.com/airockchip/rkllm) / RKNN Toolkit2（Rockchip）——
  NPU 推理运行时
- `src/zipformer1.py` 来自 Rockchip 官方 Zipformer demo，文件头保留了原始声明
- `cpp/llm_demo.cpp` 基于 Rockchip 官方 llm_demo 改造，新增 `--pipe` 管道模式
- 天气数据来自 [t.weather.itboy.net](http://t.weather.itboy.net)（中国天气网镜像）
  和 [open-meteo](https://open-meteo.com)

`cpp/lib/librkllmrt.so` 是 Rockchip 的运行时库，随仓库一起分发以便直接编译运行；
它遵循 Rockchip 自己的授权条款。
