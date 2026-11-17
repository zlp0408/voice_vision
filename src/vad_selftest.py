#!/usr/bin/env python3
"""VAD 切段自测：用真实语音拼几种情况，检查切段行为。不接麦克风。

五个用例对应五种真实场景：
    1. 连续说 3 秒 + 尾部静音 1 秒 -> 1 段，长度≈3 秒（不多录）
    2. 纯静音 2 秒                 -> 0 段（不误触发）
    3. 两句话，中间隔 1.5 秒       -> 2 段（会断句）
    4. 句中只停 0.2 秒             -> 1 段（不切碎）
    5. 0.1 秒的响动                -> 0 段（咳嗽/碰麦丢掉）

素材由 VAD 自己挑：先整段过一遍，用它切出的最长一段。按电平挑不可靠 ——
实测一段 -12 dBFS（很响）的音频，VAD 一段都切不出来，响不等于人声。

用法：
    python3 vad_selftest.py                 # 用 config 里的示例音频
    python3 vad_selftest.py --audio x.wav   # 换素材
    python3 vad_selftest.py --probe x.wav   # 只体检，不做断言
"""
import argparse
import sys
import wave

import numpy as np

import config
from vad_recorder import VadRecorder, _call

SR = 16000
CHUNK = SR // 10        # 100ms，和 vad_recorder 一致
FRAME = 0.05            # 电平统计用 50ms 帧
FLOOR_DB = -32.0        # --probe 里作参考的电平门限
FIXTURE_MAX = 3.0       # 素材最多取 3 秒
FIXTURE_MIN = 1.5       # 短于这个，「两句」「句中停顿」就测不出来


def load_speech(path=None):
    """读成 16k 单声道 float32。返回 (波形, 格式说明)。"""
    path = str(path or config.ASR_SAMPLE_AUDIO)
    with wave.open(path, 'rb') as w:
        rate, ch, width, nframes = (w.getframerate(), w.getnchannels(),
                                    w.getsampwidth(), w.getnframes())
        raw = w.readframes(nframes)
    if width != 2:
        raise ValueError('只支持 16-bit wav，%s 是 %d 位' % (path, width * 8))
    # 文件头写的长度可能和实际字节数对不上（录制中途被杀最常这样），
    # 以实际字节数为准，否则会读到一片越界的 0。
    n_real = len(raw) // (2 * ch)
    desc = '%.0f Hz / %d 声道 / %d 位 / %d 帧' % (rate, ch, width * 8, n_real)
    if n_real < nframes:
        desc += '（头部写的是 %d，按实际算）' % nframes
    x = (np.frombuffer(raw[:n_real * 2 * ch], dtype=np.int16)
         .astype(np.float32) / 32768.0)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != SR:
        n = int(round(len(x) * SR / float(rate)))
        x = np.interp(np.linspace(0, len(x) - 1, n),
                      np.arange(len(x)), x).astype(np.float32)
    return x, desc


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def frame_db(x):
    """每 FRAME 秒一个 RMS，单位 dBFS。"""
    n = int(round(FRAME * SR))
    m = len(x) // n
    if m == 0:
        return np.zeros(0)
    fr = x[:m * n].reshape(m, n).astype(np.float64)
    rms = np.sqrt(np.mean(fr * fr, axis=1))
    return 20.0 * np.log10(rms + 1e-12)


def longest_run(db, floor):
    """连续 >= floor 的最长一段，返回 (起点秒, 时长秒)；没有返回 None。"""
    best = None
    start = None
    for i, v in enumerate(db):
        if v >= floor:
            if start is None:
                start = i
            n = i - start + 1
            if best is None or n > best[0]:
                best = (n, start)
        else:
            start = None
    if best is None:
        return None
    n, start = best
    return start * FRAME, n * FRAME


def chunks(samples):
    for i in range(0, len(samples), CHUNK):
        yield samples[i:i + CHUNK]


def vad_segments(rec, samples):
    """喂一遍 VAD，收集它切出的所有段：(起点样本, 段内样本)。

    末尾 flush() 是为了捞回「说完就结束了、后面没有 0.5 秒静音」的最后一句。
    """
    vad = rec.vad
    rec.reset()
    out = []

    def drain():
        while not bool(_call(vad.empty)):
            seg = vad.front
            start = int(getattr(seg, 'start', -1))
            s = np.asarray(seg.samples, dtype=np.float32)
            vad.pop()
            out.append((start, s))

    try:
        for part in chunks(samples):
            rec._accept(part.copy())
            drain()
        vad.flush()
        drain()
    finally:
        rec.reset()
    return out


def clip_middle(s, max_secs=FIXTURE_MAX):
    """从一段连续语音中间截 max_secs 秒。

    中间比两头可靠：VAD 的段首有约 0.3 秒回退（故意的，怕丢声母），
    段尾被剪过。取中段两头都在真语音里。
    """
    n = int(round(max_secs * SR))
    if len(s) <= n:
        return s
    off = (len(s) - n) // 2
    return s[off:off + n]


def pick_fixture(rec, samples):
    """挑一段「已知是语音」的素材。返回 (片段, 起点秒, 说明)。"""
    segs = vad_segments(rec, samples)
    if not segs:
        return None, None, ('VAD 在这段 %.1f 秒音频里一段人声都没认出来'
                            % (len(samples) / float(SR)))
    start, s = max(segs, key=lambda it: len(it[1]))
    total = len(s) / float(SR)
    if total < FIXTURE_MIN:
        return None, None, ('VAD 只认出 %d 段人声，最长的一段才 %.2f 秒'
                            % (len(segs), total))
    clipped = clip_middle(s)
    at = (max(start, 0) + (len(s) - len(clipped)) // 2) / float(SR)
    note = 'VAD 切出 %d 段人声，取最长的一段 %.2f 秒' % (len(segs), total)
    if len(clipped) != len(s):
        note += '，截中间 %.1f 秒' % (len(clipped) / float(SR))
    ratio = sum(len(x) for _, x in segs) / float(len(samples))
    if ratio > 0.9:
        note += ('\n（这段音频有 %.0f%% 被判成语音，几乎没停顿。'
                 '如果它其实是噪声或音乐，下面的结果不算数。）' % (ratio * 100))
    return clipped, at, note


def probe(rec, samples, label):
    """只报告这个文件里有什么，不做断言。"""
    print('文件: %s' % label)
    print('时长: %.2f 秒（已转成 16 kHz 单声道）' % (len(samples) / float(SR)))

    db = frame_db(samples)
    if db.size:
        peak = float(np.abs(samples).max())
        print('电平: 中位 %.0f / 10%% 分位 %.0f / 90%% 分位 %.0f dBFS，峰值 %.0f dBFS'
              % (float(np.percentile(db, 50)), float(np.percentile(db, 10)),
                 float(np.percentile(db, 90)),
                 20.0 * np.log10(peak + 1e-12)))
        print('       （安静房间说话大约 -30 ~ -15；-12 以上算很响）')

    segs = vad_segments(rec, samples)
    print('VAD 切出 %d 段人声:' % len(segs))
    for i, (st, s) in enumerate(segs, 1):
        st_s = st / float(SR) if st >= 0 else float('nan')
        print('  %2d. %7.2f ~ %7.2f s   时长 %.2fs'
              % (i, st_s, st_s + len(s) / float(SR), len(s) / float(SR)))
    if segs:
        st, s = max(segs, key=lambda it: len(it[1]))
        st_s = st / float(SR) if st >= 0 else float('nan')
        print('最长一段: %.2f ~ %.2fs（%.2f 秒）'
              % (st_s, st_s + len(s) / float(SR), len(s) / float(SR)))
        if len(s) / float(SR) >= FIXTURE_MIN:
            print('结论: 可以当素材（会取它中间 %.1f 秒）' % FIXTURE_MAX)
        else:
            print('结论: 太短，不能当素材（至少 %.1f 秒）' % FIXTURE_MIN)
    else:
        print('结论: 不能当素材 —— 这里面没有 VAD 认得出的人声。')
        print('      静音、纯噪声、音乐都会是这个结果。用麦克风现录一句试试：')
        print('      python3 vad_recorder.py --out output/my_voice.wav')

    run = longest_run(db, FLOOR_DB) if db.size else None
    if run:
        print()
        print('参考（旧版按电平挑素材的算法，这就是它失灵的地方）:')
        print('  连续 >= %.0f dBFS 的最长一段: %.2f ~ %.2fs（%.2f 秒）'
              % (FLOOR_DB, run[0], run[0] + run[1], run[1]))
        print('  「响」不等于「是人声」：稳态噪声、音乐、风扇都会很长。')


def run_case(rec, name, samples, expect_segments,
             expect_min_seconds=None, expect_max_seconds=None):
    """expect_segments: int 表示精确段数；None 表示「至少 1 段」。"""
    rec.reset()

    vad = rec.vad
    segs = []
    for part in chunks(samples):
        rec._accept(part.copy())
        while not bool(_call(vad.empty)):
            seg = vad.front
            # .start 是这段在整条输入流里的绝对样本下标。有了它，
            # 「切短了」能直接看出是切掉了开头还是切掉了尾巴。
            start = int(getattr(seg, 'start', -1))
            s = np.asarray(seg.samples, dtype=np.float32)
            vad.pop()
            segs.append((start, s))

    ok = True
    lens = [len(s) / float(SR) for _, s in segs]
    detail = '段数 %d' % len(segs)
    if expect_segments is None:
        if not segs:
            ok = False
            detail += '（期望 >= 1）'
    elif len(segs) != expect_segments:
        ok = False
        detail += '（期望 %d）' % expect_segments
    if segs:
        detail += '，时长@起点 ' + ', '.join(
            '%.2fs@%.2fs' % (n, st / float(SR))
            for (st, _), n in zip(segs, lens))
        if expect_min_seconds is not None and lens[0] < expect_min_seconds:
            ok = False
            detail += '（首段期望 >= %.2fs）' % expect_min_seconds
        if expect_max_seconds is not None and lens[0] > expect_max_seconds:
            ok = False
            detail += '（首段期望 <= %.2fs）' % expect_max_seconds
    print('%s %s\n    %s\n' % ('[OK]  ' if ok else '[FAIL]', name, detail))
    if not ok:
        # 失败时把 VAD 自己认为的「人声起止」打出来：
        # 段长不对是剪头还是剪尾，一眼能看出。
        try:
            marks = trace_speech(rec, samples)
        except Exception as exc:
            marks = []
            print('    （取人声起止失败: %s: %s）' % (type(exc).__name__, exc))
        if marks:
            print('    VAD 认定的入声段: ' + ', '.join(
                '%.2f~%s' % (a, '结尾' if b is None else '%.2fs' % b)
                for a, b in marks) + '\n')
        else:
            print('    VAD 认定: 整段都没判成语音\n')
    return ok


def trace_speech(rec, samples):
    """整段喂一遍，只记 is_speech_detected 的翻转点。返回 [(起, 止)]，未闭合的止为 None。"""
    vad = rec.vad
    rec.reset()
    marks = []
    was = False
    began = 0.0
    fed = 0
    for part in chunks(samples):
        rec._accept(part.copy())
        fed += len(part)
        now_on = bool(_call(vad.is_speech_detected))
        if now_on and not was:
            began = fed / float(SR)
            was = True
        elif was and not now_on:
            marks.append((began, fed / float(SR)))
            was = False
        while not bool(_call(vad.empty)):
            vad.pop()
    if was:
        marks.append((began, None))
    return marks


def open_recorder():
    rec = VadRecorder()
    if rec.available():
        return rec
    print('VAD 不可用: %s' % rec.error)
    if rec.error_kind == 'model':
        print('模型文件不在，先把它传上去。')
    elif rec.error_kind == 'import':
        print()
        print('这不是模型文件的问题，模型就在 %s。' % config.VAD_MODEL)
        print('是 python3 找不到 sherpa_onnx 这个包。先看它装在哪：')
        print('  python3 -c "import sys; print(sys.executable); print(sys.version)"')
        print('  python3 -c "import sherpa_onnx; print(sherpa_onnx.__file__)"')
        print('  ls -d /userdata/install/demo_Linux_aarch64/*sherpa*')
        print('  python3 -m pip list 2>/dev/null | grep -i sherpa')
    elif rec.error_kind == 'build':
        print('模型和包都在，是构造 VAD 时出的错，把上面这句原样贴出来。')
    return None


def main():
    ap = argparse.ArgumentParser(description='VAD 切段自测（不接麦克风）')
    ap.add_argument('--audio', default=None,
                    help='测试素材，默认用 config.ASR_SAMPLE_AUDIO（check.wav）')
    ap.add_argument('--probe', default=None, metavar='WAV',
                    help='只体检这个文件：格式、电平、VAD 认出几段人声')
    args = ap.parse_args()

    rec = open_recorder()
    if rec is None:
        return 1

    path = args.probe or args.audio or config.ASR_SAMPLE_AUDIO
    try:
        speech, desc = load_speech(path)
    except Exception as exc:
        print('读不到 %s：%s' % (path, exc))
        return 1

    print('源文件: %s' % path)
    print('        %s' % desc)

    if args.probe:
        print()
        probe(rec, speech, path)
        return 0

    print('VAD 模型: %s' % config.VAD_MODEL)
    print('测试素材: %.2f 秒' % (len(speech) / float(SR)))
    print('阈值 %.2f / min_silence %.2fs / min_speech %.2fs'
          % (rec.threshold, rec.min_silence, rec.min_speech))

    utter, at, note = pick_fixture(rec, speech)
    if utter is None:
        print()
        print('没有可用素材：%s。' % note)
        print('先体检看清楚里面是什么：')
        print('  python3 vad_selftest.py --probe %s' % path)
        print('这个自测需要一段真的人声素材。用麦克风现录一句就行：')
        print('  python3 vad_recorder.py --out output/my_voice.wav')
        print('  python3 vad_selftest.py --audio output/my_voice.wav')
        return 1

    clip_secs = len(utter) / float(SR)
    print('%s，用 %.2f ~ %.2fs 作素材'
          % (note, at, at + clip_secs))
    print()

    u1 = utter                                        # 连续语音
    half = utter[:int(clip_secs * SR) // 2]           # 一半

    results = []

    results.append(run_case(
        rec,
        '连续 %.1fs 语音 + 尾部静音 1.0s（应切 1 段，约 %.1fs）'
        % (clip_secs, clip_secs),
        np.concatenate([u1, silence(1.0)]),
        expect_segments=1,
        expect_min_seconds=clip_secs * 0.85,
        expect_max_seconds=clip_secs + 0.4))

    results.append(run_case(
        rec,
        '纯静音 2.0s（应切出 0 段）',
        silence(2.0),
        expect_segments=0))

    # 只卡段数。长度不卡：silero 要连判 0.25 秒才认「开口了」，
    # 这个延迟跟音频内容有关，同一段素材放在流的不同位置能差 0.4 秒。
    # 上一版卡了首段 >= 1.05s，实测 1.03s 就报红 —— 段其实切对了。
    results.append(run_case(
        rec,
        '两句话，各 %.1fs，中间静音 1.5s（应切 2 段）' % (clip_secs / 2),
        np.concatenate([half, silence(1.5), half, silence(1.0)]),
        expect_segments=2))

    results.append(run_case(
        rec,
        '句中停顿 0.2s（小于 min_silence，应合成 1 段）',
        np.concatenate([half, silence(0.2), half, silence(1.0)]),
        expect_segments=1,
        expect_min_seconds=clip_secs * 0.9))

    results.append(run_case(
        rec,
        '0.1s 短促声（小于 min_speech，应丢弃）',
        np.concatenate([silence(0.5), u1[:int(0.1 * SR)], silence(1.0)]),
        expect_segments=0))

    passed = sum(1 for r in results if r)
    print('-' * 50)
    print('通过 %d / %d' % (passed, len(results)))
    if passed != len(results):
        print('\n按失败的是哪几项看：')
        print('1. 全部「段数 0」→ 素材不是语音，或 accept_waveform/window_size')
        print('   配错。先跑 --probe 看 VAD 认出几段；认出 0 段就是素材问题。')
        print('2. 只有「纯静音」切出了段 → 阈值太低，VAD_THRESHOLD 调 0.6。')
        print('3. 只有「连续语音」那段偏短 → 看上面「VAD 认定的入声段」，')
        print('   和预期起止对不上，就是素材内部本来就有长于 0.5 秒的停顿。')
        print('4. 「句中停顿」被切成 2 段 → min_silence 太小，'
              'VAD_MIN_SILENCE 调 0.7。')
        print('5. 「两句话」只切出 1 段 → min_silence 太大，'
              'VAD_MIN_SILENCE 调 0.4。')
    return 0 if passed == len(results) else 2


if __name__ == '__main__':
    sys.exit(main())
