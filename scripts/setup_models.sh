#!/bin/sh
# 检查所有模型是否齐全，缺什么列什么。
#
# 用法: sh scripts/setup_models.sh
#
# 只读，不下载。模型没有公开直链（千问和视觉塔都是自己转的），
# 按 models/README.md 的说明补齐。

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
INSTALL=/userdata/install

ok=0
miss=0

# check <显示名> <期望大小MB> <路径>
check() {
    label=$1; want=$2; path=$3
    if [ -f "$path" ]; then
        size=$(stat -c %s "$path" 2>/dev/null || echo 0)
        mb=$((size / 1048576))
        # 期望大小允许 ±5% 误差（不同版本转换结果会略有出入）
        if [ "$want" -gt 0 ]; then
            lo=$((want * 95 / 100))
            hi=$((want * 105 / 100 + 1))
            if [ "$mb" -lt "$lo" ] || [ "$mb" -gt "$hi" ]; then
                printf '  [!] %-18s %5d MB  大小异常（期望约 %d MB）  %s\n' \
                       "$label" "$mb" "$want" "$path"
                miss=$((miss + 1))
                return
            fi
        fi
        printf '  [✓] %-18s %5d MB  %s\n' "$label" "$mb" "$path"
        ok=$((ok + 1))
    else
        printf '  [✗] %-18s   缺失    %s\n' "$label" "$path"
        miss=$((miss + 1))
    fi
}

echo "=== 唤醒词（CPU）==="
check "KWS encoder" 1 "$INSTALL/kws/encoder.onnx"
check "KWS decoder" 0 "$INSTALL/kws/decoder.onnx"
check "KWS joiner"  0 "$INSTALL/kws/joiner.onnx"
check "KWS tokens"  0 "$INSTALL/kws/tokens.txt"
check "唤醒词表"     0 "$INSTALL/kws/keywords.txt"

echo
echo "=== 语音活动检测 ==="
check "silero VAD" 1 "$ROOT/models/silero_vad.onnx"

echo
echo "=== ASR（NPU）==="
check "ASR encoder" 46 "$INSTALL/zipformer/model/encoder.rknn"
check "ASR decoder"  8 "$INSTALL/zipformer/model/decoder.rknn"
check "ASR joiner"   6 "$INSTALL/zipformer/model/joiner.rknn"
check "ASR tokens"   0 "$INSTALL/zipformer/model/tokens.txt"

echo
echo "=== 千问（NPU）==="
check "千问模型" 2265 "$INSTALL/demo_Linux_aarch64/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm"
check "视觉塔"      774 "$INSTALL/demo_Linux_aarch64/qwen3-vl-2b_vision_rk3588.rknn"

echo
echo "=== TTS（CPU）==="
check "vocos 声码器" 51 "$INSTALL/demo_Linux_aarch64/tts/vocos-22khz-univ.onnx"
check "matcha 声学"   0 "$INSTALL/demo_Linux_aarch64/tts/matcha-icefall-zh-baker/model-steps-3.onnx"

echo
echo "=== C++ 程序 ==="
check "llm_demo" 0 "$INSTALL/demo_Linux_aarch64/llm_demo.new"
for p in "$ROOT/cpp/build/vl_probe" "$ROOT/cpp/vl_probe"; do
    [ -x "$p" ] && { printf '  [✓] %-18s         %s\n' "vl_probe" "$p"; ok=$((ok+1)); break; }
done
[ -x "$ROOT/cpp/build/vl_probe" ] || [ -x "$ROOT/cpp/vl_probe" ] || {
    printf '  [✗] %-18s   缺失    %s\n' "vl_probe" "$ROOT/cpp/build/vl_probe"
    echo "       编译：cd $ROOT/cpp && mkdir -p build && cd build && cmake .. && make"
    miss=$((miss + 1))
}

echo
echo "----------------------------------------"
if [ "$miss" -eq 0 ]; then
    echo "全部就绪（$ok 项）。"
    echo "下一步：python3 src/config.py  然后  python3 src/voice_chat.py --wake"
    exit 0
fi
echo "$ok 项就绪，$miss 项缺失或异常。"
echo "按 models/README.md 补齐缺失项。"
exit 1
