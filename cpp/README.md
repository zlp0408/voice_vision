# cpp/ —— C++ 桥接层

板上没有 aarch64 的 Python `rkllm` 包，所以千问只能通过这两个 C++ 程序访问。

## 两个程序

### `llm_demo.cpp`（311 行）

Rockchip 官方 `llm_demo` 的改造版，**新增 `--pipe` 管道模式**，让 Python 能用
`subprocess` 驱动它。

原版是交互式 REPL：`printf("user: ")` → `getline(stdin)` → 流式打印。
没有结束标记，程序不知道一次回答什么时候结束，也没法判断是「回答完了」还是
「卡住了」。

加 `--pipe` 之后变成一问一答的过滤器：

```
程序 → 调用方   <<<READY>>>              模型加载完成，可以提问了
调用方 → 程序   一行 prompt（不含换行）
程序 → 调用方   回答正文（可能多行）
程序 → 调用方   <<<END>>> 或 <<<FAILED>>>  回答结束
```

另外三个改动：

- **`enable_thinking = false`** —— 否则 Qwen3 会先吐 ` thinking…<｜end▁of▁thinking｜>`，
  TTS 会把思考过程念出来
- **不做 `"0"`/`"1"` 预置题替换** —— ASR 识别出一个「1」被换成鸡兔同笼题，是这条
  链路里的真实隐患
- **`setrlimit(RLIMIT_NOFILE)`** —— 手动敲的 `ulimit -HSn` 在 `subprocess` 里不生效

不在 `--pipe` 模式下时**行为与上游完全一致**，原来的用法
`./llm_demo model 2048 4096` 不受影响。

### `vl_probe.cpp`（168 行）

多模态输入探针。它做的只有一件事：把一个 `image_embed.bin` 塞进
`RKLLM_INPUT_MULTIMODAL`，看 `.rkllm` 接不接受，以及接受什么样的参数组合。

```
用法:
  ./vl_probe <模型> <n_image> <n_tokens> <embed_len> <width> <height> \
             [特征文件] --img-start S --img-content S --img-end S --prompt S

实测可用的参数:
  ./vl_probe qwen3-vl-....rkllm 1 196 8192 448 448 output/image_embed.bin \
      --img-start '<|vision_start|>' \
      --img-content '<|image_pad|>' \
      --img-end '<|vision_end|>' \
      --prompt '<image>\n请描述这张图片的内容。'
```

**不传特征文件时用假特征**（全 0 附近的小扰动），这时回答必然没意义，只看
「报不报错」—— 用来验证通路。

三个关键参数的含义：

| 参数 | 值 | 为什么 |
|---|---:|---|
| `n_image_tokens` | 196 | 14×14 = 448/14/2，视觉塔输出的 token 数 |
| `embed_len` | 8192 | 4 个输出张量 × 2048，按 token 交错堆叠 |
| `width/height` | 448 | 视觉塔的输入边长，static shape 不能变 |

`--img-start/content/end` 必须显式传：`rkllm_createDefaultParam()` 里这三个字段
是 **NULL**，不设置的话模型会说「没有收到图像」。

## 编译

```bash
cd cpp
mkdir -p build && cd build
cmake .. && make -j4
```

产出 `build/llm_demo` 和 `build/vl_probe`。

`config.py` 里 `VL_PROBE` 先找 `cpp/build/vl_probe`，找不到再找 `cpp/vl_probe`
（兼容直接 `g++` 编译到当前目录的情况）。

不用 CMake 的话也可以手工编：

```bash
cd cpp
g++ -O2 -std=c++11 llm_demo.cpp -I. ./lib/librkllmrt.so -o llm_demo
g++ -O2 vl_probe.cpp -I. ./lib/librkllmrt.so -o vl_probe
```

## 运行时必须指定库

系统 `/usr/lib/librkllmrt.so` 可能是 **1.1.4**，读不了 1.2.3 toolkit 转出来的
模型，报错是 `failed to load model`，看不出是版本问题。

```bash
LD_LIBRARY_PATH=./lib ./llm_demo model.rkllm 512 4096 --pipe
```

`src/asr_llm_tts.py` 的 `QwenPipe` 已经处理了这件事——它给子进程单独设
`LD_LIBRARY_PATH`，不污染当前进程（ASR 还要用它的 `librknnrt`）。

## 文件

| 文件 | 说明 |
|---|---|
| `llm_demo.cpp` | 千问管道程序（上游 206 行 → 改造后 311 行） |
| `vl_probe.cpp` | 多模态探针 |
| `rkllm.h` | RKLLM 头文件，编译必需 |
| `CMakeLists.txt` | 一条命令编两个程序 |
| `lib/librkllmrt.so` | RKLLM 运行时 1.2.3（7.5 MB，随仓库分发） |

`rkllm.h` 和 `lib/librkllmrt.so` 都来自 Rockchip 的 rkllm-runtime，版本必须和
转换 `.rkllm` 时用的 rkllm-toolkit 一致（本项目是 1.2.3）。
