# 模型清单

**模型不随仓库分发。** 总量约 3.5 GB，GitHub 单文件上限 100 MB，而且各个模型
有自己的许可证，随仓库分发不一定合规。

这里写清楚每个模型**从哪来、放哪、多大、怎么校验**。

板的布局：

```
/userdata/install/kws/                        唤醒词        4.9 MB
/userdata/install/zipformer/model/            ASR            62 MB
/userdata/install/demo_Linux_aarch64/         千问 + 视觉    3.0 GB
/userdata/install/demo_Linux_aarch64/tts/     TTS            54 MB
<仓库根>/models/silero_vad.onnx               VAD            643 KB
```

一把梭检查：

```bash
sh scripts/setup_models.sh
python3 src/config.py
```

---

## 1. 唤醒词（KWS）

| | |
|---|---|
| 文件 | `encoder.onnx` `decoder.onnx` `joiner.onnx` `tokens.txt` |
| 位置 | `/userdata/install/kws/` |
| 来源 | [sherpa-onnx KWS 模型发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models) |
| 包名 | `sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2` |
| 大小 | 32,654,866 字节（压缩包） |

```bash
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
tar xjf sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
cd sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01

mkdir -p /userdata/install/kws
cp encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx /userdata/install/kws/encoder.onnx
cp decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx /userdata/install/kws/decoder.onnx
cp joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx  /userdata/install/kws/joiner.onnx
cp tokens.txt /userdata/install/kws/
```

`epoch-12` 和 `epoch-99` 两个版本 md5 完全相同，随便挑一个。

**校验**

| 文件 | 字节 |
|---|---:|
| encoder.onnx | 4,777,666 |
| decoder.onnx | 181,069 |
| joiner.onnx | 65,242 |
| tokens.txt | 1,627 |

**唤醒词表是你自己写的**，不是下载的。格式见
[docs/04-唤醒词.md](../docs/04-唤醒词.md)。

```bash
cp models/kws/keywords.txt.example /userdata/install/kws/keywords.txt
# 然后编辑成你要的词
```

---

## 2. VAD（silero）

| | |
|---|---|
| 文件 | `silero_vad.onnx` |
| 位置 | **仓库的 `models/` 下**（不是板上别处） |
| 来源 | [sherpa-onnx asr-models 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |

```bash
curl -L -o models/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

**校验**：`643,854` 字节

```
sha256  9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6
```

---

## 3. ASR（Zipformer）

| | |
|---|---|
| 文件 | `encoder.rknn` `decoder.rknn` `joiner.rknn` `tokens.txt` |
| 位置 | `/userdata/install/zipformer/model/` |
| 格式 | RKNN（从 ONNX 转） |

**需要自己转。** 原始的 `.onnx` 从 sherpa-onnx 的 Zipformer 模型发布页拿，
然后用 rknn-toolkit2（**在 x86 电脑上跑**）转，或者用RockChip官方已经转换好的rknn模型，随便csdn上搜索就有。

```bash
python3 convert.py encoder-epoch-99-avg-1.onnx rk3588 fp
python3 convert.py decoder-epoch-99-avg-1.onnx rk3588 fp
python3 convert.py joiner-epoch-99-avg-1.onnx  rk3588 fp
```

**注意**：三个都用 `fp`（不量化）。量化 decoder 会让输出完全错乱。

**校验**

| 文件 | 字节 |
|---|---:|
| encoder.rknn | 47,754,084 |
| decoder.rknn | 8,017,833 |
| joiner.rknn | 6,495,894 |
| tokens.txt | 56,317 |

`tokens.txt` 是 **56 KB 的 BPE 词表**，和唤醒词那个 1.6 KB 拼音词表**完全不同**，
不要弄混。

---

## 4. 千问（Qwen3-VL-2B）

| | |
|---|---|
| 文件 | `qwen3-vl-2b-instruct_w8a8_rk3588.rkllm` |
| 位置 | `/userdata/install/demo_Linux_aarch64/` |
| 大小 | **2,375,022,956 字节（2.2 GB）** |

从 HuggingFace 下载 `Qwen3-VL-2B-Instruct`，用 **rkllm-toolkit 1.2.3** 转换：

```python
from rkllm.api import RKLLM

llm = RKLLM()
llm.load_huggingface(model='./Qwen3-VL-2B-Instruct', device='cpu')
llm.build(do_quantization=True, optimization_level=1,
          quantized_dtype='w8a8',
          target_platform='rk3588',
          dataset='./quant_data.json')
```

**版本必须严格对上**：toolkit 1.2.3 转的模型，runtime 也必须 1.2.3。
用 1.1.4 运行时加载只报 `load model file error`，看不出是版本问题。

→ 这也是仓库里带 `cpp/lib/librkllmrt.so`（1.2.3）的原因。

---

## 5. 视觉塔（Qwen3-VL ViT）

| | |
|---|---|
| 文件 | `qwen3-vl-2b_vision_rk3588.rknn` |
| 位置 | `/userdata/install/demo_Linux_aarch64/` |
| 大小 | 约 811 MB |

**转换比较复杂**，关键参数：

| 参数 | 值 | 说明 |
|---|---|---|
| 输入 | `448×448×3` NHWC | static shape，不能变 |
| 值域 | **0~255** | **归一化必须烧进模型里** |
| 输出 | 4 × `(196, 2048)` float32 | deepstack 层 |

`196 = 14×14`，`448/14 = 32` 个 patch/side，再除 `spatial_merge=2`。

**拼接时注意**（`src/vl_embed.py` 里那一行不要改）：

```python
vec = np.concatenate(flat, axis=1)     # ✓ 按 token 交错
vec = np.concatenate(flat)             # ✗ 层排在 token 前，全错位
```

---

## 6. TTS（matcha + vocos）

### matcha 声学模型

| | |
|---|---|
| 目录 | `matcha-icefall-zh-baker/` |
| 位置 | `/userdata/install/demo_Linux_aarch64/tts/` |
| 来源 | [sherpa-onnx tts-models 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) |

```bash
cd /userdata/install/demo_Linux_aarch64/tts
tar xjf matcha-icefall-zh-baker.tar.bz2
```

解压后必须有：

| 文件 | 说明 |
|---|---|
| `model-steps-3.onnx` | 声学模型 |
| `lexicon.txt` | 中文词典 |
| `tokens.txt` | 音素表 |
| `phone.fst` | 数字/单位规则 |
| `date.fst` | 日期规则 |
| `number.fst` | 数字规则 |

**三个 `.fst` 缺一个，`OfflineTts` 就构造失败**，但报错很难认。所以
`config.py` 的 `check()` 逐个列出来。

### vocos 声码器

| | |
|---|---|
| 文件 | `vocos-22khz-univ.onnx` |
| 位置 | `/userdata/install/demo_Linux_aarch64/tts/` |
| 大小 | 53,884,024 字节 |

同一个 `tts-models` 发布页里有。

---

## 7. 音频样例（可选）

| | |
|---|---|
| 文件 | `check.wav` |
| 位置 | `/userdata/install/zipformer/model/` |
| 大小 | 288,078 字节 |

用来测 ASR：

```bash
python3 src/asr_llm_tts.py \
    --audio_path /userdata/install/zipformer/model/check.wav \
    --no_llm --no_tts
```

---

## 上传到板子

```bash
# 唤醒词
scp -r /path/to/kws user@<板子IP>:/userdata/install/

# ASR
scp -r /path/to/zipformer/model user@<板子IP>:/userdata/install/zipformer/

# 千问 + 视觉 + TTS
scp -r /path/to/demo_Linux_aarch64 user@<板子IP>:/userdata/install/

# VAD（放仓库里）
cp silero_vad.onnx models/
```

2.2 GB 的 `.rkllm` 传起来慢，建议用 `rsync --progress` 或者先把板子和电脑接
同一个千兆网。

---

## 检查

```bash
sh scripts/setup_models.sh
```

输出会逐个列出：文件在不在、实际大小、期望大小。

```
=== 唤醒词（CPU）===
  [✓] KWS encoder          4 MB  /userdata/install/kws/encoder.onnx
  [✓] KWS decoder          0 MB  /userdata/install/kws/decoder.onnx
  ...
  [✗] 千问模型            缺失    /userdata/install/demo_Linux_aarch64/qwen3-vl-...rkllm
```

---

## 为什么不入库

| 原因 | 说明 |
|---|---|
| GitHub 限制 | 单文件 ≤ 100 MB，`.rkllm` 是 2.2 GB |
| 仓库体积 | 超过 1 GB 的仓库 clone 很慢，Git 操作也卡 |
| 可重新获取 | 上游都有发布页，转换命令在本文档里 |
| 授权 | 各模型有自己的许可证 |

**唯一随仓库分发的二进制是 `cpp/lib/librkllmrt.so`（7.5 MB）** —— 它是运行时
不是模型，编译和运行都要用，分发它才能让人 clone 下来直接编。
