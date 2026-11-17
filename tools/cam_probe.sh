#!/bin/sh
# 摄像头接入探测：全程只读。不改 /etc，不改 /dev，不卸载模块，不动 rknn_server。
# 所有输出写到仓库根目录的 cam_probe.log
# 用法: sh cam_probe.sh   （root）

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(dirname "$HERE")
LOG="$OUT/cam_probe.log"
mkdir -p "$OUT" || exit 1

exec 3>&1
exec >"$LOG" 2>&1

sec() { echo; echo "================ $* ================"; }

sec "0. 基本信息"
date
echo "hostname: $(hostname)"
echo "whoami:   $(id -un)"

sec "1. 板子型号"
for f in model compatible; do
    if [ -f "/proc/device-tree/$f" ]; then
        printf '%s: ' "$f"
        tr -d '\0' < "/proc/device-tree/$f"
        echo
    fi
done
printf 'bootargs: '
tr -d '\0' < /proc/device-tree/chosen/bootargs 2>/dev/null
echo

sec "2. 系统 / 内核"
uname -a
[ -f /etc/os-release ] && cat /etc/os-release

sec "3. 启动配置（决定设备树里有没有 camera 节点）"
for f in /boot/uEnv.txt /boot/armbianEnv.txt /boot/extlinux/extlinux.conf; do
    [ -f "$f" ] && { echo "--- $f ---"; cat "$f"; }
done
echo "--- /boot ---"
ls -l /boot/ 2>/dev/null | head -40

sec "4. video / media 节点"
ls -l /dev/video* /dev/media* /dev/v4l-subdev* 2>&1

sec "5. 工具"
for t in v4l2-ctl media-ctl i2cdetect ffmpeg gst-launch-1.0; do
    printf '%-18s' "$t"
    command -v "$t" || echo "(无)"
done

sec "6. v4l2-ctl --list-devices 与各节点格式"
if command -v v4l2-ctl >/dev/null 2>&1; then
    v4l2-ctl --list-devices 2>&1
    for v in /dev/video*; do
        [ -e "$v" ] || continue
        echo "--- $v ---"
        v4l2-ctl -d "$v" --info 2>&1
        v4l2-ctl -d "$v" --list-formats-ext 2>&1
    done
else
    echo "(没有 v4l2-ctl，先 apt install v4l-utils)"
fi

sec "7. media-ctl 拓扑"
if command -v media-ctl >/dev/null 2>&1; then
    for m in /dev/media*; do
        [ -e "$m" ] || continue
        echo "--- $m ---"
        media-ctl -d "$m" -p 2>&1
    done
else
    echo "(没有 media-ctl，先 apt install v4l-utils)"
fi

sec "8. I2C 总线"
ls /sys/bus/i2c/devices/ 2>&1
command -v i2cdetect >/dev/null 2>&1 && i2cdetect -l 2>&1 || echo "(没有 i2cdetect，先 apt install i2c-tools)"

# 扫总线会对总线上每个地址发一次读命令。摄像头没接之前没必要碰 PMIC 那条总线，
# 所以默认跳过；接线之后想找 0x1a 再手动开： SCAN_I2C=1 sh cam_probe.sh
if [ "$SCAN_I2C" = "1" ] && command -v i2cdetect >/dev/null 2>&1; then
    for b in $(i2cdetect -l 2>/dev/null | sed -n 's/^i2c-\([0-9][0-9]*\).*/\1/p'); do
        echo "--- i2c-$b ---"
        i2cdetect -y -r "$b" 2>&1
    done
else
    echo "(跳过总线扫描；需要时用 SCAN_I2C=1 sh cam_probe.sh)"
fi

sec "9. 设备树里的 camera 节点"
find /proc/device-tree \( -iname '*csi*' -o -iname '*cam*' -o -iname '*imx*' -o -iname '*isp*' \) 2>/dev/null | head -60

sec "10. 相关内核模块"
lsmod 2>/dev/null | grep -iE 'video|v4l|imx|rkisp|rkcif|dphy|mipi|i2c'

sec "11. dmesg（camera 相关）"
dmesg 2>&1 | grep -iE 'imx415|imx|rkcif|rkisp|csi|mipi|dphy|v4l|rockchip-i2c' | tail -80

sec "12. 现有工程目录"
ls -la "$OUT" 2>&1

echo
echo "================ 结束 ================"
exec >&3 2>&3
echo "日志已写入: $LOG"
wc -l "$LOG"
