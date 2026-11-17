#!/usr/bin/env python3
"""量出 TTS 的时间花在哪，以及不同配置下的 RTF。

用法：
    python3 bench_tts.py

它做三件事：
  1. 把“加载 / 合成 / 重采样 / 写盘”四段分别计时
  2. 对 num_threads = 2 / 4 / 8 各跑三次，取最好的一次
  3. 打印当前进程的 CPU 亲和性，提醒是否绑到了大核

RK3588 是 4×Cortex-A55(0-3) + 4×Cortex-A76(4-7)，
TTS 应该跑在 4-7 上。绑核要在启动前用 taskset，见脚本末尾的提示。
"""
import os
import time

import numpy as np
import sherpa_onnx

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'matcha-icefall-zh-baker')
VOCODER = os.path.join(BASE, 'vocos-22khz-univ.onnx')
TEXT = '你好，今天天气不错，我们一起来测试语音合成的速度。'
OUT_RATE = 48000


def make_config(num_threads):
    return sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                acoustic_model=os.path.join(MODEL_DIR, 'model-steps-3.onnx'),
                vocoder=VOCODER,
                lexicon=os.path.join(MODEL_DIR, 'lexicon.txt'),
                tokens=os.path.join(MODEL_DIR, 'tokens.txt'),
            ),
            num_threads=num_threads,
            debug=False,
            provider='cpu',
        ),
        rule_fsts=','.join(
            os.path.join(MODEL_DIR, n)
            for n in ('phone.fst', 'date.fst', 'number.fst')
        ),
        max_num_sentences=1,
        silence_scale=0.2,
    )


def resample(samples, rate_in, rate_out):
    g = np.gcd(rate_in, rate_out)
    try:
        from scipy.signal import resample_poly
        return resample_poly(samples, rate_out // g, rate_in // g).astype(np.float32)
    except ImportError:
        count = int(round(len(samples) * rate_out / rate_in))
        x_new = np.linspace(0, len(samples) - 1, count)
        return np.interp(x_new, np.arange(len(samples), dtype=np.float64),
                         samples).astype(np.float32)


def cores():
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return []


def main():
    print('CPU 亲和性: %s  (4-7 是大核 A76)' % cores())
    print('scipy: %s' % ('有' if _has_scipy() else '没有，重采样会退化成线性插值'))
    print()

    results = []
    for threads in (2, 4, 8):
        t0 = time.time()
        tts = sherpa_onnx.OfflineTts(make_config(threads))
        t_load = time.time() - t0

        # 第一次调用包含 ONNX Runtime 的图优化/内存分配，单独排除掉
        t0 = time.time()
        warm = tts.generate(TEXT, sid=0, speed=1.0)
        t_warm = time.time() - t0
        seconds = len(warm.samples) / max(warm.sample_rate, 1)

        best = None
        for _ in range(3):
            t0 = time.time()
            audio = tts.generate(TEXT, sid=0, speed=1.0)
            t_synth = time.time() - t0
            if best is None or t_synth < best:
                best = t_synth

        t0 = time.time()
        out = resample(np.asarray(audio.samples, dtype=np.float32),
                       audio.sample_rate, OUT_RATE)
        t_rs = time.time() - t0

        t0 = time.time()
        sherpa_onnx.write_wave(os.path.join(BASE, 'bench_%d.wav' % threads), out, OUT_RATE)
        t_write = time.time() - t0

        print('threads=%d  加载 %.2fs  预热 %.2fs  |  合成 最好 %.3fs (RTF %.3f)  '
              '重采样 %.3fs  写盘 %.3fs  |  音频 %.2fs'
              % (threads, t_load, t_warm, best, best / max(seconds, 1e-9),
                 t_rs, t_write, seconds))
        results.append((threads, best / max(seconds, 1e-9)))

    best_threads, best_rtf = min(results, key=lambda item: item[1])
    print()
    print('最快配置: num_threads=%d, RTF=%.3f' % (best_threads, best_rtf))
    if best_rtf > 0.5:
        print('RTF 仍偏高，尝试绑核后重跑：')
        print('  taskset -c 4-7 python3 %s' % os.path.basename(__file__))
    else:
        print('已接近这台机器的合理水平。')


def _has_scipy():
    try:
        import scipy  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == '__main__':
    main()
