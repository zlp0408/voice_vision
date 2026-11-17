# tools/ —— 诊断工具

**平时不用跑，出问题才用。** 每个脚本针对一个具体故障，全程只读
（除了往仓库目录写日志），不改 `/etc`、不 `rmmod`、不动 `rknn_server`。

板子是借的，所以这些脚本的设计原则是：**随便跑，跑完系统跟没跑一样。**

---

## 摄像头

### `cam_probe.sh` — 摄像头根本认不到

**症状**：`/dev/video*` 找不到摄像头节点，或者 `dmesg` 里没有任何 `imx415` 记录。

**它查什么**：板子型号、内核版本、`/boot` 配置、video/media 节点、v4l2 工具、
每个节点的格式、media 拓扑、i2c 总线、设备树里的 camera 节点、dmesg。

```bash
sh tools/cam_probe.sh
cat cam_probe.log
```

**怎么读**：

| 看到什么 | 说明 |
|---|---|
| `media-ctl` 拓扑里没有 `xxx_imx415` | 驱动没 probe 成功，看 dmesg 里的 `Unexpected sensor id` |
| `Unexpected sensor id(000000)` | I2C 通了但 sensor 没应答 —— 排线/供电问题 |
| `Detected imx415 id 0000e0` | **成功**，chip id 是 0xe0 |
| `dphy0 matches ... bus type 5` | MIPI 链路匹配成功 |

### `cam_capture.sh` — 认到了但抓不到图

**症状**：摄像头节点在，但 `v4l2-ctl` 抓帧失败或者得到全黑图。

**它查什么**：完整的开机 probe 记录、i2c 绑定状态、设备树参数、传感器
subdev 的 controls（**有 exposure/gain 才说明 I2C 真通了**）、各节点抓帧 + 像素统计。

```bash
sh tools/cam_capture.sh
cat cam_capture.log
```

**怎么读**：

- `analogue_gain` / `exposure` 能列出来 → I2C 通信成功
- 像素统计 `std > 5` → 真有画面；`std ≈ 0` → 没曝光或全黑
- `link_frequency: 446000000` + `lane 4` → 4-lane 配置正确

---

## 音频

### `audio_probe.sh` — 录音/放音设备找不到

**症状**：`arecord: audio open error: No such file or directory`，或者
`aplay` 不出声。

**背景**：`config.py` 里的 `AUDIO_DEVICE` 是硬编码的 `plughw:3,0`。重启后
声卡编号可能变，或者 ES8388 根本没 probe 起来。

**它查什么**：`/proc/asound/cards`（权威编号）、`arecord -l` / `aplay -l`、
逐张声卡试打开、录 1 秒算峰值和标准差、`/etc/asound.conf`。

```bash
sh tools/audio_probe.sh
cat audio_probe.log
```

**怎么读**：

| 看到什么 | 说明 |
|---|---|
| 某张卡「录音 OK」 | 那就是 `config.py` 该填的号 |
| 标准差 < 20 | 设备能开但麦克风没信号（增益太低或接错） |
| 所有卡都失败 | ES8388 驱动没起来，看 `dmesg \| grep es8388` |

**注意**：`plughw:5,0` 曾经是对的，某次重启后变成 `3,0`。这个号会变，别写死。

---

## NPU

### `npu_diag.sh` — 千问启动失败，NPU 内存不够

**症状**：

```
E rkllm: failed to allocate handle, ret: -1, errno: 14, errstr: Bad address
E rkllm: failed to malloc npu memory, size: 1720451072
```

**关键**：`errno 14` 是 `EFAULT`，**不是 `ENOMEM`**。所以 `free -h` 显示还有
几个 GB 空闲也没用 —— 这是 NPU 设备侧的内存池，和系统内存不是一回事。

**最可能的原因**：上一次 `llm_demo` 或 `vl_probe` 被 `kill -9` 或者终端直接关掉，
NPU 上下文没释放，残留进程还占着 1.6 GB。

**它查什么**：残留的 `llm_demo`/`vl_probe` 进程、它们的 `/proc/PID/maps`、
`/sys/kernel/debug/rknpu/` 状态、dma-buf、CMA、dmesg、**谁打开了 `/dev/rknpu`**
（用 `/proc/*/fd` 反查，不依赖 lsof）。

```bash
sh tools/npu_diag.sh
cat npu_diag.log
```

**怎么修**：

```bash
# 有残留进程
pkill -f llm_demo; pkill -f vl_probe; sleep 1

# 没有残留但还是失败 → 驱动层泄漏，只能重启
reboot
```

---

## 网络（Python）

### `py/net_diag.py` — 天气/HTTPS 请求超时

**症状**：`facts.py` 查天气失败，或者任何 HTTPS 请求超时。

**它查什么**：把一次 HTTPS 请求拆成六个阶段分别计时 —— CA 证书、DNS、
TCP 连接、TLS 握手、发请求、等响应。

```bash
python3 tools/py/net_diag.py
```

**怎么读**：

| 卡在哪 | 原因 |
|---|---|
| 0. CA 证书「可用: 否」 | 没有根证书，装 `ca-certificates` 或 `pip install certifi` |
| 1. DNS 失败 | 域名解析不了 |
| 2. TCP 失败 | 端口不通，防火墙 |
| **3. TLS 握手失败** | **境外 IP 的握手被中途 RST —— 国内访问 open-meteo 的典型症状** |
| 4. 等响应超时 | 连上了但服务器不回数据 |

### `py/net_probe.py` — 「国内源也要 8 秒」

**症状**：访问国内地址也要 8~17 秒，而且每次不一样。

**它查什么**：代理环境变量、DNS 解析耗时、**IPv6 连通性**、走代理 vs 绕开代理、
裸 socket 连 IP。

```bash
python3 tools/py/net_probe.py
```

**怎么读**：

- 第 3 节慢、第 4 节快 → **代理**是元凶
- 第 2b 节连 IPv6 失败 → **IPv6 黑洞**（有 AAAA 记录但连不上，SYN 被静默丢弃）
- 第 3、4 节都慢、第 5 节快 → **DNS** 慢
- 第 5 节也慢 → 链路本身慢

**本项目实测**：DNS 稳定卡 8.0 秒（某个 nameserver 不响应等满超时），
链路本身只要 0.1 秒。`src/fastdns.py` 就是为解决这个写的。

---

## 视觉（Python）

### `py/vl_check.py` — 视觉塔到底看见图没有

**症状**：千问回答里说的东西和照片完全无关。

**它查什么**：用纯色图（红/绿/蓝/黑/白）当探针，这几张图的特征必须明显不同。
算余弦相似度矩阵，还对比 RGB 和 BGR。

```bash
python3 tools/py/vl_check.py                  # 只用合成图
python3 tools/py/vl_check.py 照片.jpg          # 再加上真图
```

**注意**：脚本里的模型名是 **cwd 相对**的，要在模型所在目录下运行：

```bash
cd /userdata/install/demo_Linux_aarch64
python3 /path/to/tools/py/vl_check.py
```

**怎么读**：纯色图两两相似度应该在 0.6~0.85 之间（不同但不是完全无关）。
真图在 0.3~0.4 是正常的（内容和纯色差得远）。

### `py/probe_vision_shape.py` — 不知道模型输入输出是什么形状

**症状**：`rknnlite` 没有 `get_input_details()`，不知道喂多大、输出几维。

**它查什么**：试喂不同边长（224~560），反推能接受哪个、输出什么形状。

```bash
python3 tools/py/probe_vision_shape.py /path/to/vision.rknn
```

**注意**：不传参时默认路径指向 `demo_Linux_aarch64`，那是旧的目录布局。
**建议总是显式传模型路径。**

---

## TTS（Python）

### `py/bench_tts.py` — TTS 太慢，想知道时间花在哪

**症状**：一句话合成要好几秒。

**它做什么**：测不同 `num_threads` 下的 RTF（实时率），以及绑核的影响。

```bash
cd /userdata/install/demo_Linux_aarch64
# 需要先把 matcha 模型解压到脚本同级
python3 /path/to/tools/py/bench_tts.py
```

**注意**：脚本假设 `matcha-icefall-zh-baker/` 和 `vocos-22khz-univ.onnx` 在
**脚本同级目录**。当前布局下要先解压 matcha：

```bash
cd /userdata/install/demo_Linux_aarch64/tts
tar xjf matcha-icefall-zh-baker.tar.bz2
```

**实测结论**：4 线程最快，8 线程反而慢（小核拖后腿）。

---

## 其它工具

以下两个是调参时用的，确认过一次之后就不用再跑：

| 工具 | 用途 | 结论 |
|---|---|---|
| `vl_norm_test.sh` | 图片归一化方式（qwen/clip/unit/raw/none）逐个试 | **raw** 才对，其它都会看成全黑 |
| `vl_sweep.sh` | 预处理组合全遍历（2×3×2 组合 ×2 布局） | **nhwc / raw / concat** |

```bash
sh tools/vl_norm_test.sh 照片.jpg
sh tools/vl_sweep.sh 照片.jpg
```

两个都需要 `cpp/build/vl_probe` 已编译。

---

## 看日志的顺序

出问题时建议按这个顺序：

1. `python3 src/config.py` —— 模型齐不齐
2. `python3 src/kws.py --list` —— 唤醒词能不能解析
3. 对应环节的诊断脚本
4. `docs/07-踩坑记录.md` —— 看看是不是已经遇到过
