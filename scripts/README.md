# scripts/ —— 一键运行脚本

三个脚本，都是**在板上**跑的，不涉及文件传输。

上传代码时自己用 `scp`：

```bash
scp -r src cpp scripts tools models user@<板子IP>:/userdata/install/project/voice_assistant/
```

脚本都用 `SCRIPT_DIR` 相对定位，所以放在哪个目录都能用，不写死绝对路径。

---

## `setup_models.sh`

**什么时候用**：第一次部署，或者怀疑模型丢了。

**做什么**：逐个检查 6 类模型文件是否存在、大小对不对，缺什么列什么，
按 `models/README.md` 的说明补齐就行。

```bash
sh scripts/setup_models.sh
```

输出示例：

```
=== 模型检查 ===
[✓] KWS encoder         4.6 MB  /userdata/install/kws/encoder.onnx
[✓] KWS decoder         0.2 MB  /userdata/install/kws/decoder.onnx
[✗] 千问模型             缺失    /userdata/install/demo_Linux_aarch64/qwen3-vl-....rkllm
...
共 5 项就绪，1 项缺失
```

---

## `cam_see.sh`

**什么时候用**：想验证「拍照 + 看图问答」这条链路，但不想走语音。

**做什么**：`camera.py` 拍一张存在 `src/output/shot.jpg`，然后调 `vl_see.sh`
交给千问回答。

```bash
sh scripts/cam_see.sh                       # 默认问题
sh scripts/cam_see.sh "这是什么"             # 指定问题
sh scripts/cam_see.sh "" 1280 720           # 空问题用默认，后两个是分辨率
```

接进 `voice_chat.py` 之后日常不需要它，只在排查视觉问题时用。

---

## `vl_see.sh`

**什么时候用**：手上已经有一张图，想单独测视觉链路。

**做什么**：图片 → 视觉塔 → `image_embed.bin` → `vl_probe` → 回答。
和 `cam_see.sh` 的后半段是同一条路径，区别是图片由你提供。

```bash
sh scripts/vl_see.sh 照片.jpg
sh scripts/vl_see.sh 照片.jpg "这个杯子是什么颜色"
```

---

## 相关

- 出问题先看 [`tools/README.md`](../tools/README.md) —— 里面有专门针对各个
  环节的诊断脚本
- 原理和背景看 [`docs/`](../docs/)
