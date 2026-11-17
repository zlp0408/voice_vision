#!/usr/bin/env python3
"""拍一张照片存成 JPEG。

链路（实测，见 cam_capture.log）：
    imx415 7-001a -> csi2-dphy0 -> mipi0-csi2 -> rkisp1-vir0 -> /dev/video62
`/dev/video-camera0` 是系统建好的软链，指向 video62。

为什么用 v4l2-ctl 和 ffmpeg 而不是 OpenCV：
  - 板上没有 OpenCV（vl_embed.py 里 PIL/cv2 的 import 都是兜底写法）。
  - v4l2-ctl、ffmpeg 都已在板上（见 cam_probe.log 第 5 段），不引入新依赖。
  - 裸 NV12 一帧 4K 是 12.4 MB，转完立刻删，不占盘。

用法：
    python3 camera.py                     # 存到 config.SHOT_JPG
    python3 camera.py 别的地方.jpg
    python3 camera.py --width 1280 --height 720
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

try:
    import config
except ImportError:
    sys.exit('找不到 config.py，请在本目录下运行')

PIXFMT = 'NV12'


def available(dev=None):
    """摄像头设备在不在。voice_chat 启动时用它决定要不要开拍照分支。"""
    return os.path.exists(str(dev or config.CAMERA_DEVICE))


def _run(cmd, timeout):
    """跑命令，超时返回 124 而不是抛异常。"""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, '', '超时（%ds）' % timeout
    except FileNotFoundError as e:
        return 127, '', '找不到命令: %s' % e.filename


def capture_raw(dev, width, height, raw_path, timeout):
    """抓一帧 NV12 到 raw_path。返回 (ok, 说明)。"""
    cmd = ['v4l2-ctl', '-d', dev,
           '--set-fmt-video=width=%d,height=%d,pixelformat=%s'
           % (width, height, PIXFMT),
           '--stream-mmap', '--stream-count=1',
           '--stream-to=%s' % raw_path]
    rc, out, err = _run(cmd, timeout)
    if rc != 0:
        return False, 'v4l2-ctl 退出码 %d: %s' % (rc, (err or out).strip()[:300])
    if not os.path.exists(raw_path):
        return False, 'v4l2-ctl 没产出文件'
    size = os.path.getsize(raw_path)
    need = width * height * 3 // 2      # NV12 = Y 全尺寸 + UV 各 1/4
    if size < need:
        return False, '文件只有 %d 字节，不足一帧（需要 %d）' % (size, need)
    return True, '%d 字节' % size


def raw_luma_stats(raw_path, width, height, samples=40000):
    """取样统计 NV12 的 Y 平面，判断是不是黑帧。

    不依赖 numpy/PIL —— 板上装没装不确定，而这一步只需要一个粗略判断。
    Y 平面是文件开头 width*height 个字节，等间隔跳着读。
    """
    n = width * height
    try:
        with open(raw_path, 'rb') as f:
            data = f.read(n)
    except OSError as e:
        return None, '读不出 raw: %s' % e
    if not data:
        return None, 'raw 是空的'
    step = max(1, len(data) // samples)
    vals = data[::step]
    cnt = len(vals)
    mean = sum(vals) / float(cnt)
    var = sum((v - mean) ** 2 for v in vals) / float(cnt)
    return (mean, var ** 0.5), 'Y 均值 %.1f 标准差 %.1f' % (mean, var ** 0.5)


def raw_to_jpg(raw_path, jpg_path, width, height):
    """NV12 裸帧 -> JPEG。返回 (ok, 说明)。"""
    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'nv12',
           '-s', '%dx%d' % (width, height),
           '-i', raw_path,
           '-frames:v', '1', '-q:v', '3',
           jpg_path]
    rc, out, err = _run(cmd, 30)
    if rc != 0 or not os.path.exists(jpg_path):
        return False, 'ffmpeg 失败: %s' % (err or out).strip()[:300]
    return True, '%d 字节' % os.path.getsize(jpg_path)


def shoot(dest=None, width=None, height=None, verbose=True):
    """拍一张 JPEG。成功返回路径，失败返回 None。"""
    dest = str(dest or config.SHOT_JPG)
    width = int(width or config.CAMERA_WIDTH)
    height = int(height or config.CAMERA_HEIGHT)
    dev = str(config.CAMERA_DEVICE)
    timeout = int(getattr(config, 'CAMERA_TIMEOUT', 15))
    retries = int(getattr(config, 'CAMERA_RETRIES', 2))
    black_thr = float(getattr(config, 'CAMERA_BLACK_LUMA', 8.0))

    if not os.path.exists(dev):
        print('摄像头设备不存在: %s' % dev, file=sys.stderr)
        return None

    outdir = os.path.dirname(dest)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    for attempt in range(1, retries + 2):
        fd, raw = tempfile.mkstemp(suffix='.nv12', dir=outdir or '.')
        os.close(fd)
        try:
            ok, msg = capture_raw(dev, width, height, raw, timeout)
            if verbose:
                print('第 %d 次抓帧: %s' % (attempt, msg))
            if not ok:
                time.sleep(0.3)
                continue

            stats, why = raw_luma_stats(raw, width, height)
            if verbose:
                print('画面检查: %s' % why)
            # 全黑就重抓。ISP 刚上电那几帧确实会黑，
            # 直接把黑图喂给视觉塔，模型只会说「一张全黑的图片」。
            if stats is not None and stats[0] < black_thr and attempt <= retries:
                time.sleep(0.3)
                continue

            ok, msg = raw_to_jpg(raw, dest, width, height)
            if verbose:
                print('转 JPEG: %s' % msg)
            if not ok:
                continue
            return dest
        finally:
            if os.path.exists(raw):
                os.unlink(raw)
    return None


def main():
    ap = argparse.ArgumentParser(description='拍一张照片')
    ap.add_argument('out', nargs='?', default=None)
    ap.add_argument('--width', type=int, default=None)
    ap.add_argument('--height', type=int, default=None)
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    p = shoot(args.out, args.width, args.height, verbose=not args.quiet)
    if p:
        print('已保存: %s' % p)
        return 0
    print('拍照失败', file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
