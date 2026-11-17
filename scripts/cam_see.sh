#!/bin/sh
# 拍照 + 问答一条龙：camera.py 拍一张 -> vl_see.sh 交给千问看
#
# 用法:
#   sh scripts/cam_see.sh
#   sh scripts/cam_see.sh "这是什么"
#   sh scripts/cam_see.sh "" 1280 720        # 空问题用默认，后两个是分辨率
#
# 这个脚本只做验证。接进 voice_chat 之后日常不需要它。
set -e

# 脚本在 scripts/ 下，代码在 src/ 下 —— 用相对位置定位，不写死绝对路径。
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
SRC="$ROOT/src"

ASK=${1:-请描述这张图片的内容。}
W=${2:-}
H=${3:-}

cd "$SRC"

echo "========================================"
echo "第 1 步：拍照"
if [ -n "$W" ] && [ -n "$H" ]; then
    python3 camera.py --width "$W" --height "$H"
else
    python3 camera.py
fi

IMG="$SRC/output/shot.jpg"
if [ ! -f "$IMG" ]; then
    echo "没拍到照片，后面不用跑了"
    exit 1
fi

echo "========================================"
echo "第 2 步：看图回答"
echo "问题: $ASK"
echo "========================================"
exec sh "$HERE/vl_see.sh" "$IMG" "$ASK"
