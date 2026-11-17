#!/bin/sh
# 音频设备探测：找出 ES8388 现在挂在哪个 card 号上，并实测能不能录音。
# 只在 $OUT 下写日志和临时 wav，不改 /etc，不改 any asound.conf。
# 用法: sh audio_probe.sh   （root）

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(dirname "$HERE")
LOG="$OUT/audio_probe.log"
TMP="$OUT/audiotmp"
mkdir -p "$OUT" "$TMP" || exit 1
rm -f "$TMP"/*.wav

exec 3>&1
exec >"$LOG" 2>&1
sec() { echo; echo "================ $* ================"; }

sec "0. 基本信息"
date
printf 'model: '; tr -d '\000' < /proc/device-tree/model; echo

sec "1. /proc/asound/cards（最权威的编号来源）"
cat /proc/asound/cards 2>&1

sec "2. arecord -l（录音设备）"
arecord -l 2>&1

sec "3. aplay -l（放音设备）"
aplay -l 2>&1

sec "4. /dev/snd 下的节点"
ls -l /dev/snd/ 2>&1

sec "5. config.py 里现在写的设备"
grep -n "AUDIO_DEVICE" "$OUT/src/config.py" 2>&1

sec "6. 逐张声卡试着打开（不录音，只 open）"
# 挨个试 pcmC?D0c，看哪张卡真的能当录音用
for c in $(sed -n 's/^ *\([0-9]\+\) \[.*/\1/p' /proc/asound/cards 2>/dev/null); do
    printf 'card %-2s  ' "$c"
    name=$(sed -n "s/^ *$c \[\([^]]*\)\].*/\1/p" /proc/asound/cards)
    printf '%-24s ' "$name"
    if timeout 3 arecord -q -D "plughw:$c,0" -t raw -f S16_LE -r 16000 -c 1 \
        --duration=1 /dev/null >/dev/null 2>"$TMP/e$c"; then
        echo "录音 OK"
    else
        echo "打开失败: $(tr -d '\n' < "$TMP/e$c" | cut -c1-90)"
    fi
done

sec "7. 用上一轮能录音的设备各录 1 秒，看有没有波形"
# 空白判断：全是 0 或标准差极小，说明麦克风没进信号（静音或接错）
for c in $(sed -n 's/^ *\([0-9]\+\) \[.*/\1/p' /proc/asound/cards 2>/dev/null); do
    w="$TMP/c$c.wav"
    if ! timeout 4 arecord -q -D "plughw:$c,0" -t wav -f S16_LE -r 16000 -c 1 \
        --duration=1 "$w" >/dev/null 2>&1; then
        continue
    fi
    [ -s "$w" ] || continue
    echo "--- card $c ---"
    python3 - "$w" <<'PY' 2>&1
import sys, wave
try:
    import numpy as np
except ImportError:
    print("  (无 numpy)"); raise SystemExit
try:
    with wave.open(sys.argv[1]) as f:
        n = f.getnframes()
        a = np.frombuffer(f.readframes(n), dtype=np.int16)
except Exception as e:
    print("  读不了: %s" % e); raise SystemExit
if a.size == 0:
    print("  空"); raise SystemExit
print("  采样点 %d  最小 %d  最大 %d  峰值 %d  标准差 %.1f"
      % (a.size, a.min(), a.max(), int(np.abs(a).max()), a.std()))
print("  判定: %s" % ("有声音信号" if a.std() > 20 else "几乎静音（麦克风没信号或增益太低）"))
PY
    rm -f "$w"
done

sec "8. 板上的 asound 配置（可能覆盖了默认设备名）"
for f in /etc/asound.conf ~/.asoundrc /usr/share/alsa/alsa.conf.d/*; do
    [ -f "$f" ] && { echo "--- $f ---"; head -30 "$f"; }
done

sec "9. 结束"
date
exec >&3 2>&3
echo "日志已写入: $LOG"
wc -l "$LOG"
