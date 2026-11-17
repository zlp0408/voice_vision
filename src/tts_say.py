#!/usr/bin/env python3
"""把一句话合成为 WAV 并播放。单句调试用，路径全部来自 config.py。

用法：
    python3 tts_say.py "你好，今天天气不错。"
    python3 tts_say.py --no-play "只生成不播放"
    echo "从标准输入读" | python3 tts_say.py

为什么必须重采样到 48 kHz：
    matcha 模型原生输出 22050 Hz，而板上的 ES8388 codec 由 MCLK 驱动，
    mclk = rate × 256（rk_multicodecs 的 mclk_fs 默认值）。
    es8323_pcm_hw_params() 拿这个 mclk 去查 coeff_div[] 系数表，
    表里没有这一行就返回 -EINVAL，aplay 报 'Unable to install hw params'。

    22050 × 256 = 5,644,800 —— 表里恰好没有这一格。
    48000 × 256 = 12,288,000 —— 在表里，所以选 48000（音质损失最小）。
    44100 × 256 = 11,289,600 也在表里，也能用；
    11025 / 88200 / 96000 都不行。

    48000 这个值来自 config.TTS_OUTPUT_RATE，不要在代码里写死。
"""
import argparse
import sys
import time

import numpy as np

import config


def resample(samples, rate_in, rate_out):
    """重采样。22050 -> 48000 是 320/147 的精确整数比，用多相滤波。"""
    if rate_in == rate_out:
        return np.asarray(samples, dtype=np.float32)
    g = np.gcd(rate_in, rate_out)
    x = np.asarray(samples, dtype=np.float32)
    try:
        from scipy.signal import resample_poly
        return resample_poly(x, rate_out // g, rate_in // g).astype(np.float32)
    except ImportError:
        count = int(round(len(x) * rate_out / rate_in))
        x_new = np.linspace(0, len(x) - 1, count)
        return np.interp(x_new, np.arange(len(x), dtype=np.float64), x).astype(np.float32)


def build_tts(threads=4):
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                acoustic_model=str(config.TTS_ACOUSTIC_MODEL),
                vocoder=str(config.TTS_VOCODER),
                lexicon=str(config.TTS_LEXICON),
                tokens=str(config.TTS_TOKENS),
            ),
            num_threads=threads,
            debug=False,
            provider='cpu',
        ),
        rule_fsts=','.join(str(p) for p in config.TTS_RULE_FSTS),
        max_num_sentences=1,
        silence_scale=0.2,
    )
    if not cfg.validate():
        raise SystemExit('TTS 配置无效，先跑 python3 config.py 检查文件')
    return sherpa_onnx.OfflineTts(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('text', nargs='*', help='要朗读的文字；省略则读标准输入')
    parser.add_argument('--out', default=str(config.REPLY_WAV))
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--device', default=config.AUDIO_DEVICE)
    parser.add_argument('--no-play', action='store_true')
    args = parser.parse_args()

    text = ' '.join(args.text).strip() if args.text else sys.stdin.read().strip()
    if not text:
        parser.error('没有输入文字')

    import sherpa_onnx

    t0 = time.time()
    tts = build_tts()
    t_load = time.time() - t0

    t0 = time.time()
    audio = tts.generate(text, sid=0, speed=args.speed)
    samples = np.asarray(audio.samples, dtype=np.float32)
    if samples.size == 0:
        raise SystemExit('合成结果为空')
    out = resample(samples, audio.sample_rate, config.TTS_OUTPUT_RATE)
    seconds = len(out) / float(config.TTS_OUTPUT_RATE)
    t_synth = time.time() - t0

    sherpa_onnx.write_wave(args.out, out, config.TTS_OUTPUT_RATE)
    print('文本 : %s' % text)
    print('音频 : %.2f 秒 @ %d Hz -> %s' % (seconds, config.TTS_OUTPUT_RATE, args.out))
    print('耗时 : 加载 %.2fs，合成 %.2fs（RTF %.2f）'
          % (t_load, t_synth, t_synth / max(seconds, 1e-9)))

    if not args.no_play:
        import subprocess
        rc = subprocess.call(['aplay', '-q', '-D', args.device, args.out])
        if rc != 0:
            raise SystemExit('aplay 返回 %d' % rc)


if __name__ == '__main__':
    main()
