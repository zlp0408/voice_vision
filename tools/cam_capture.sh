#!/bin/sh
# IMX415 第二阶段：确认驱动是否真的认到传感器，再试抓一帧。
# 只读 + 只在 $OUT/camtmp 下写临时文件。不改 /etc，不改设备树，不动 rknn_server。
# 用法: sh cam_capture.sh   （root）

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(dirname "$HERE")
LOG="$OUT/cam_capture.log"
TMP="$OUT/camtmp"
mkdir -p "$OUT" "$TMP" || exit 1
rm -f "$TMP"/*

exec 3>&1
exec >"$LOG" 2>&1
sec() { echo; echo "================ $* ================"; }

sec "0. 基本信息"
date
printf 'model: '; tr -d '\000' < /proc/device-tree/model; echo

sec "1. 开机时 imx415 的完整 probe 记录"
# 上一次 dmesg 过滤用了 tail -80，把开机 probe 全截掉了，这次抓全。
dmesg | grep -i -E "imx415|m02_b" | head -100
echo "--- imx415/m02_b 行数: $(dmesg | grep -ic -E 'imx415|m02_b') ---"

sec "2. 0x1a 在几条总线上，各是什么驱动"
# probe 里看到 2-001a / 3-001a / 4-001a / 7-001a 四个节点，
# 说明板子声明了多个摄像头槽位。要看哪个真的绑上了 imx415。
for d in /sys/bus/i2c/devices/*-001a; do
    [ -e "$d" ] || continue
    printf '%-24s name=' "$d"
    cat "$d/name" 2>/dev/null
    printf '%-24s driver=' ""
    readlink -f "$d/driver" 2>/dev/null | sed 's|.*/||'
    echo
done

sec "3. 7-001a 的设备树参数（哪一路 CSI、几 lane、谁供电）"
N=/sys/bus/i2c/devices/7-001a/of_node
for f in rockchip,camera-module-name rockchip,camera-module-index \
         rockchip,camera-module-facing rockchip,camera-module-lens-name \
         status reg data-lanes clock-frequency; do
    printf '%-34s: ' "$f"
    v=$(cat "$N/$f" 2>/dev/null | tr -d '\000')
    [ -n "$v" ] && echo "$v" || echo "(无)"
done
echo "--- 该节点下的子节点/属性 ---"
ls "$N" 2>&1 | head -30

sec "4. 传感器 subdev 是否真的初始化了（有 controls 就说明 probe 成功）"
echo "--- /dev/v4l-subdev2 --info ---"
v4l2-ctl -d /dev/v4l-subdev2 --info 2>&1 | head -12
echo "--- 可调参数（exposure/gain 在，说明 I2C 通了）---"
v4l2-ctl -d /dev/v4l-subdev2 --list-ctrls 2>&1 | head -30
echo "--- 当前格式 ---"
v4l2-ctl -d /dev/v4l-subdev2 --get-subdev-fmt pad=0 2>&1 | head -10

sec "5. media0 的 dphy / csi2 / sensor 三段的格式是否一致"
media-ctl -d /dev/media0 -p 2>&1 | sed -n '/rockchip-csi2-dphy0/,$p' | head -30

sec "6. 抓帧 A：ISP 输出（/dev/video62，NV12 3840x2160）"
# video-camera0 就软链到 video62，说明这就是系统认的那颗摄像头。
if [ -e /dev/video62 ]; then
    echo "--- 尝试设置 3840x2160 NV12 并抓一帧 ---"
    v4l2-ctl -d /dev/video62 \
        --set-fmt-video=width=3840,height=2160,pixelformat=NV12 \
        --stream-mmap --stream-count=1 --stream-to="$TMP/v62.raw" \
        >"$TMP/v62.txt" 2>&1
    echo "退出码: $?"
    sed -n '1,15p' "$TMP/v62.txt"
    if [ -s "$TMP/v62.raw" ]; then
        echo "文件 $(stat -c %s "$TMP/v62.raw") 字节"
        python3 - "$TMP/v62.raw" <<'PY' 2>&1
import sys
try:
    import numpy as np
except ImportError:
    print("  (无 numpy，跳过统计)"); raise SystemExit
a = np.fromfile(sys.argv[1], dtype=np.uint8)
print("  字节 %d  min %d  max %d  mean %.1f  std %.1f  唯一值 %d"
      % (a.size, a.min(), a.max(), a.mean(), a.std(), len(np.unique(a))))
# NV12 的 Y 平面在前。全 0 或全 16 都是没曝光。
y = a[:len(a)*2//3]
print("  Y 平面: mean %.1f std %.1f" % (y.mean(), y.std()))
print("  判定: %s" % ("有真实画面" if y.std() > 5 else "Y 平面几乎恒定 —— 没出图或没曝光"))
PY
    else
        echo "没有产生数据"
    fi
    rm -f "$TMP/v62.raw" "$TMP/v62.txt"
else
    echo "/dev/video62 不存在"
fi

sec "7. 抓帧 B：CIF 直出 RAW（/dev/video0，SGBRG10 3864x2192）"
# 如果 ISP 那条路走不通，直出 RAW 能区分「传感器没出图」还是「ISP 没配对」。
if [ -e /dev/video0 ]; then
    v4l2-ctl -d /dev/video0 --get-fmt-video 2>&1 | head -8
    v4l2-ctl -d /dev/video0 \
        --stream-mmap --stream-count=1 --stream-to="$TMP/v0.raw" \
        >"$TMP/v0.txt" 2>&1
    echo "退出码: $?"
    sed -n '1,15p' "$TMP/v0.txt"
    if [ -s "$TMP/v0.raw" ]; then
        echo "文件 $(stat -c %s "$TMP/v0.raw") 字节"
        python3 - "$TMP/v0.raw" <<'PY' 2>&1
import sys
try:
    import numpy as np
except ImportError:
    print("  (无 numpy，跳过统计)"); raise SystemExit
a = np.fromfile(sys.argv[1], dtype=np.uint8)
print("  字节 %d  min %d  max %d  mean %.1f  std %.1f  唯一值 %d"
      % (a.size, a.min(), a.max(), a.mean(), a.std(), len(np.unique(a))))
print("  判定: %s" % ("有真实数据" if a.std() > 3 else "几乎恒定 —— 没出图"))
PY
    else
        echo "没有产生数据"
    fi
    rm -f "$TMP/v0.raw" "$TMP/v0.txt"
fi

sec "8. 抓帧期间的 dmesg 新增"
dmesg | tail -40

sec "9. 结束"
date
exec >&3 2>&3
echo "日志已写入: $LOG"
wc -l "$LOG"
