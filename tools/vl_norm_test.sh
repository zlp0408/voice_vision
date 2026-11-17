#!/bin/sh
# 用不同的图片归一化方式各跑一次，看哪个能让模型认出图。
# 用法: sh tools/vl_norm_test.sh 照片.jpg
#
# 前提：拼接顺序已修正（沿特征维交错）、img_start/content/end 已设对。
# 这两点都是实测确认过的，所以这里只变归一化这一个变量。
#
# 这个脚本只在调参时用一次。确认 norm=raw 之后就不用再跑。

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

# vl_probe 在 cpp/build 下编译出来，模型在千问目录
PROBE="$CPP/build/vl_probe"
[ -x "$PROBE" ] || PROBE="$CPP/vl_probe"
if [ ! -x "$PROBE" ]; then
    echo "找不到 vl_probe，先编译："
    echo "  cd $CPP && mkdir -p build && cd build && cmake .. && make"
    exit 1
fi

echo "图片: $IMG"
echo "预期内容: 请对照下面每次的回答，看是否出现图中的物体"
echo "============================================================"

cd "$SRC"
mkdir -p output

for norm in qwen clip unit raw none; do
    echo
    echo "########## norm=$norm ##########"
    python3 vl_embed.py "$IMG" --norm $norm --out output/e.bin 2>&1 \
        | grep -E "归一化|布局" | sed 's/^/  /'

    LD_LIBRARY_PATH="$CPP/lib" "$PROBE" "$MODEL" 1 196 8192 448 448 output/e.bin \
        --img-start '<|vision_start|>' \
        --img-content '<|image_pad|>' \
        --img-end '<|vision_end|>' 2>/dev/null \
        | sed -n '/发送多模态/,/FINISH/p' | grep -v "发送多模态"
done

echo
echo "============================================================"
echo "哪个回答里出现了图中真实的物体，就用那个 --norm 值（本机实测是 raw）。"
