#!/bin/sh
# NPU 内存诊断：为什么 llm_demo 申请不到 1.6 GB
#
# 报错长这样：
#   E rkllm: failed to allocate handle, ret: -1, errno: 14, errstr: Bad address
#   E rkllm: failed to malloc npu memory, size: 1720451072, flags: 0x2
# errno 14 是 EFAULT —— 不是系统内存不够（那个是 ENOMEM=12），
# 而是 NPU 那边要不到一块设备内存。最常见的原因是别的进程还占着。
#
# 全程只读。用法: sh npu_diag.sh
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(dirname "$HERE")
LOG="$OUT/npu_diag.log"
mkdir -p "$OUT" || exit 1
exec 3>&1
exec >"$LOG" 2>&1
sec() { echo; echo "================ $* ================"; }

sec "0. 基本信息"
date
printf 'uptime: '; uptime
echo "系统内存:"
free -h

sec "1. 谁在占用 NPU —— 找残留进程"
# llm_demo 和 vl_probe 是唯一会 malloc 1.6 GB NPU 内存的两个程序。
# voice_chat.py 被 Ctrl+C 或崩溃时，它的子进程可能变成孤儿继续活着。
echo "--- llm_demo ---"
ps -ef | grep -E "[l]lm_demo" || echo "  （无）"
echo "--- vl_probe ---"
ps -ef | grep -E "[v]l_probe" || echo "  （无）"
echo "--- 其它 rknn/rknpu 相关 ---"
ps -ef | grep -iE "[r]knn|[r]kllm|[r]knn_server" || echo "  （无）"

sec "2. 这些进程的 NPU 内存账"
# 逐个看 fd 和内存映射，确认是不是真占着设备内存
for pid in $(pgrep -f "llm_demo|vl_probe" 2>/dev/null); do
    echo "--- PID $pid: $(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ') ---"
    grep -iE "rknpu|npu|dma" /proc/$pid/maps 2>/dev/null | head -5 || echo "  maps 里没有 npu"
    echo "  RSS: $(grep VmRSS /proc/$pid/status 2>/dev/null | tr -s ' ')"
done

sec "3. RKNPU 驱动状态"
for f in /sys/kernel/debug/rknpu/version \
         /sys/kernel/debug/rknpu/load \
         /sys/kernel/debug/rknpu/freq \
         /sys/kernel/debug/rknpu/power; do
    [ -e "$f" ] && { printf '%-40s: ' "$f"; cat "$f" 2>&1 | head -3; }
done
echo "--- debugfs 目录 ---"
ls /sys/kernel/debug/rknpu/ 2>&1 | head -20 || echo "  （无法访问，可能没挂 debugfs）"

sec "4. 设备内存 / CMA"
echo "--- dma-buf ---"
ls -l /sys/kernel/debug/dma_buf/bufinfo 2>/dev/null && head -30 /sys/kernel/debug/dma_buf/bufinfo 2>&1
echo "--- CMA 预留 ---"
grep -iE "cma|reserved" /proc/meminfo 2>/dev/null
echo "--- IOMMU ---"
ls /sys/class/iommu/ 2>&1 | head

sec "5. dmesg 里的 NPU 记录"
dmesg 2>&1 | grep -iE "rknpu|rknn|iommu|dma_alloc|cma" | tail -40

sec "6. 当前谁打开了 rknpu 设备节点"
ls -l /dev/rknpu* /dev/dri/* 2>&1 | head
echo "--- 用 lsof 看（没有就跳过）---"
command -v lsof >/dev/null 2>&1 && lsof /dev/rknpu* 2>&1 | head || echo "  （没有 lsof）"
echo "--- 用 /proc/*/fd 反查 ---"
for d in /dev/rknpu* /dev/dri/renderD*; do
    [ -e "$d" ] || continue
    echo "  $d:"
    for p in /proc/[0-9]*; do
        pid=${p#/proc/}
        if ls -l "$p/fd" 2>/dev/null | grep -q "$(basename $d)"; then
            echo "    PID $pid: $(cat $p/comm 2>/dev/null)"
        fi
    done
done

sec "7. 结论提示"
cat <<'TIP'
如果第 1 段里有 llm_demo 或 vl_probe，那就是它占着 NPU 内存：
  先杀掉，再重跑 voice_chat.py：
    kill <PID>            # 先温柔地杀
    kill -9 <PID>         # 不听话再来这个
  或者一次清干净：
    pkill -f llm_demo; pkill -f vl_probe

如果第 1 段是空的，但依然报错，那就是驱动层的内存没释放：
  大概率是上一次进程被 SIGKILL 掉、NPU 上下文泄漏。
  重启开发板能彻底清掉。

如果 CPU 侧内存充足（free 显示还有几个 GB）却报 NPU 内存不足，
  说明这是**设备侧**的内存池，和 free 看到的不是一回事。
TIP

sec "8. 结束"
exec >&3 2>&3
echo "日志已写入: $LOG"
wc -l "$LOG"
