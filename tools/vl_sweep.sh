#!/bin/sh
# 把所有可能的预处理组合跑一遍，看哪个能让模型认出图。
# 用法: sh tools/vl_sweep.sh 照片.jpg
# 每个组合约 4 秒视觉塔 + 3 秒语言模型，一共 2x3x2 = 12 组合 ×2 布局，约 3 分钟。
#
# 这个脚本只在调参时用一次。确认 trans=nhwc / norm=raw / layout=concat
# 之后就不用再跑。

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
SRC="$ROOT/src"
CPP="$ROOT/cpp"

IMG=${1:-test.jpg}
MODEL=qwen3-vl-2b-instruct_w8a8_rk3588.rkllm

if [ ! -f "$IMG" ]; then
    echo "图片不存在: $IMG"
    exit 1
fi

PROBE="$CPP/build/vl_probe"
[ -x "$PROBE" ] || PROBE="$CPP/vl_probe"
if [ ! -x "$PROBE" ]; then
    echo "找不到 vl_probe，先编译："
    echo "  cd $CPP && mkdir -p build && cd build && cmake .. && make"
    exit 1
fi

echo "图片: $IMG"
echo "========================================"

cd "$SRC"
mkdir -p output

for trans in nhwc nchw; do
for norm in clip raw none; do
    echo
    echo "### trans=$trans norm=$norm"
    python3 vl_embed.py "$IMG" --trans $trans --norm $norm --out output/e.bin 2>&1 \
        | grep -E "布局|已写入" | sed 's/^/    /'
    [ -f output/e.bin ] || continue

    # concat: 1 x 196 x 8192
    printf '  concat -> '
    LD_LIBRARY_PATH="$CPP/lib" "$PROBE" "$MODEL" 1 196 8192 448 448 output/e.bin \
        2>/dev/null | sed -n '/发送多模态/,/FINISH/p' | grep -v "发送多模态" | tr -d '\n'
    echo

    # stack: 4 x 196 x 2048
    python3 vl_embed.py "$IMG" --trans $trans --norm $norm --layout stack \
        --out output/e.bin >/dev/null 2>&1
    printf '  stack  -> '
    LD_LIBRARY_PATH="$CPP/lib" "$PROBE" "$MODEL" 4 196 2048 448 448 output/e.bin \
        2>/dev/null | sed -n '/发送多模态/,/FINISH/p' | grep -v "发送多模态" | tr -d '\n'
    echo
done
done

echo
echo "========================================"
echo "哪个组合的回答和图片对得上，就用那个组合（本机实测 nhwc/raw/concat）。"
