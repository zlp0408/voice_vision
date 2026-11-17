#!/bin/sh
# 一张图跑完视觉链路：图片 -> vision.rknn -> image_embed -> rkllm -> 回答
#
# 用法:
#   sh scripts/vl_see.sh 照片.jpg
#   sh scripts/vl_see.sh 照片.jpg "这个杯子是什么颜色"
#
# 参数全部来自 config.py，所以不用手工同步。这个脚本只做验证；
# 接进 voice_chat 之后日常不需要它。
set -e

# 脚本在 scripts/ 下，代码在 src/ 下 —— 用相对位置定位，不写死绝对路径。
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$HERE")/src

IMG=${1:-test.jpg}
ASK=${2:-请描述这张图片的内容。}

# 图片可以是相对路径（相对调用者的当前目录），转成绝对路径后再 cd
case "$IMG" in
    /*) ;;
    *) IMG=$(cd "$(dirname "$IMG")" 2>/dev/null && pwd)/$(basename "$IMG") ;;
esac

if [ ! -f "$IMG" ]; then
    echo "图片不存在: $IMG"
    exit 1
fi

echo "图片: $IMG"
echo "问题: $ASK"
echo "========================================"

cd "$SRC"

# 第 1 步：视觉塔
python3 vl_embed.py "$IMG" 2>&1 \
    | grep -vE "^[IWED] rknn:|^W Query|^I RKNN" | sed 's/^/[VIS] /'

# 第 2 步：语言模型。参数从 config.py 里读，和 Python 侧同一个来源。
exec python3 - "$IMG" "$ASK" <<'PY'
import os
import subprocess
import sys

import config

ask = sys.argv[2]
prompt = '<image>\n' + ask
cmd = [str(config.VL_PROBE), str(config.LLM_MODEL),
       '1', str(config.VISION_TOKENS), str(config.VISION_EMBED_LEN),
       str(config.VISION_SIZE), str(config.VISION_SIZE),
       str(config.VISION_EMBED_BIN),
       '--img-start', config.IMG_START,
       '--img-content', config.IMG_CONTENT,
       '--img-end', config.IMG_END,
       '--prompt', prompt]

env = dict(os.environ)
env['LD_LIBRARY_PATH'] = str(config.LLM_LIB_DIR)
p = subprocess.run(cmd, env=env, capture_output=True, text=True)

for line in p.stdout.splitlines():
    # 只留回答正文和结论，其余是诊断信息
    if line.startswith(('I rkllm:', 'W rkllm:', 'rkllm init', '=== ',
                        '模型:', 'n_image=', '特征:', 'prompt:', '---',
                        'img_', '覆盖后', '读入')):
        continue
    if line.strip():
        print(line)
print('========================================')
sys.exit(0 if p.returncode == 0 else 2)
PY
