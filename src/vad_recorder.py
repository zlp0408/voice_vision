#!/usr/bin/env python3
"""VAD 录音：开口才开始，说完就停。

为什么要自己读 arecord 的裸 PCM 流：
    `arecord -d N` 只能录固定时长。中途把正在写 wav 的 arecord 杀掉，
    文件头里的长度字段会停在 0（或者写成最大值），后面 torchaudio 读进来
    要么报错、要么全是噪声。所以这里用 `-t raw` 拿裸流，wav 头由 Python
    在拿到确切长度之后自己写。

为什么让 VAD 自己切段，而不是我在外面数帧：
    sherpa-onnx 的 VoiceActivityDetector 内部（voice-activity-detector.cc）
    已经处理好了三件我在外面做不好、或者做重了的事：
      1. 起点回退：start_ = Tail - 2*WindowSize - MinSpeechDuration，
         第一个字的声母不会丢；
      2. 尾巴剪裁：end = Tail - MinSilenceDuration，句末那段静音被剪掉；
      3. 滞回：开口满 min_speech 才认，说完满 min_silence 才断。
    所以正确用法是「喂 → 看 empty() → 拿 front」。empty() 变假的那一刻，
    切好的整句就在 front 里，直接取 .samples。

单独测：
    python3 vad_recorder.py --out output/vad_test.wav
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

import config

CHUNK_MS = 100          # 每 100ms 喂一次，够灵敏也不至于太碎


def _call(fn_or_value):
    """兼容 property 和方法两种写法（不同版本 pybind 导出方式不同）。"""
    return fn_or_value() if callable(fn_or_value) else fn_or_value


def _read_exact(stream, n):
    """从管道读满 n 字节。

    直接 read(n) 在管道上一般会读满，但偶尔短读；短读一次就当成麦克风
    断开是错的，所以这里循环补齐。真读到 EOF 才返回更短的 bytes。
    """
    buf = b''
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            break
        buf += part
    return buf


class RecordResult(object):
    def __init__(self, ok, seconds, reason, detail=''):
        self.ok = ok
        self.seconds = seconds
        self.reason = reason
        self.detail = detail

    def __repr__(self):
        return 'RecordResult(ok=%s, %.2fs, %s%s)' % (
            self.ok, self.seconds, self.reason,
            (', ' + self.detail) if self.detail else '')


class VadRecorder(object):
    def __init__(self, device=config.AUDIO_DEVICE,
                 model_path=config.VAD_MODEL,
                 sample_rate=16000,
                 threshold=config.VAD_THRESHOLD,
                 min_silence=config.VAD_MIN_SILENCE,
                 min_speech=config.VAD_MIN_SPEECH,
                 max_wait=config.VAD_MAX_WAIT,
                 max_total=config.VAD_MAX_TOTAL):
        self.device = device
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.min_silence = float(min_silence)
        self.min_speech = float(min_speech)
        self.max_wait = float(max_wait)
        self.max_total = float(max_total)
        self.model_path = str(model_path)
        self.vad = None
        self._accept_arity = None
        self._error = None

    # ================= 初始化 =================
    def available(self):
        """返回 True 表示 VAD 能用；不能用时 self.error 说明原因。

        error_kind 区分三种失败，因为处理方式完全不同：
            'model'   模型文件不在 → 去传文件
            'import'  sherpa_onnx 导不进来 → 和模型文件毫无关系，是解释器/包路径问题
            'build'   配置或运行时构造失败 → 看具体异常
        混在一起报「先确认模型在…」是最容易带偏人的写法。
        """
        if self.vad is not None:
            return True

        if not os.path.isfile(self.model_path):
            self._error = '找不到 VAD 模型文件: %s' % self.model_path
            self._error_kind = 'model'
            return False

        # import 单独做一次：ModuleNotFoundError 说明是 Python 找不到包，
        # 这时再说「模型不在」是彻头彻尾的错误方向。
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError as exc:
            self._error = ('当前 python3 里没有 sherpa_onnx（%s）。'
                           '模型文件没问题，是这个解释器找不到包。' % exc)
            self._error_kind = 'import'
            return False

        try:
            self._build()
            self._error_kind = None
            return True
        except Exception as exc:          # 版本差异/配置不合法都在这里兜住
            self._error = '%s: %s' % (type(exc).__name__, exc)
            self._error_kind = 'build'
            self.vad = None
            return False

    @property
    def error(self):
        return self._error

    @property
    def error_kind(self):
        return getattr(self, '_error_kind', None)

    def _build(self):
        import sherpa_onnx

        # 构造参数名各版本有出入，用 kwargs + 兜底赋值，不猜。
        silero_kwargs = dict(
            model=self.model_path,
            threshold=self.threshold,
            min_silence_duration=self.min_silence,
            min_speech_duration=self.min_speech,
            window_size=512,              # 16 kHz 下 silero 固定 512
            max_speech_duration=max(self.max_total, 20.0),
        )
        try:
            silero = sherpa_onnx.SileroVadModelConfig(**silero_kwargs)
        except TypeError:
            silero = sherpa_onnx.SileroVadModelConfig()
            for k, v in silero_kwargs.items():
                setattr(silero, k, v)

        cfg_kwargs = dict(
            silero_vad=silero,
            sample_rate=self.sample_rate,
            num_threads=1,
            provider='cpu',
            debug=False,
        )
        try:
            cfg = sherpa_onnx.VadModelConfig(**cfg_kwargs)
        except TypeError:
            cfg = sherpa_onnx.VadModelConfig()
            for k, v in cfg_kwargs.items():
                setattr(cfg, k, v)

        validate = getattr(cfg, 'validate', None)
        if callable(validate):
            try:
                if validate() is False:
                    raise RuntimeError('VadModelConfig.validate() 返回 False')
            except TypeError:
                pass

        try:
            self.vad = sherpa_onnx.VoiceActivityDetector(
                cfg, buffer_size_in_seconds=int(self.max_total) + 10)
        except TypeError:
            self.vad = sherpa_onnx.VoiceActivityDetector(cfg)

        # 探参数个数：新版 accept_waveform(samples)，老版 (sample_rate, samples)
        probe = np.zeros(self.sample_rate // 10, dtype=np.float32)
        last_exc = None
        for arity in (1, 2):
            try:
                if arity == 1:
                    self.vad.accept_waveform(probe)
                else:
                    self.vad.accept_waveform(self.sample_rate, probe)
                self._accept_arity = arity
                break
            except TypeError as exc:
                last_exc = exc
        if self._accept_arity is None:
            raise RuntimeError('accept_waveform 的参数形式不认识: %s' % last_exc)
        self.vad.reset()

    def _accept(self, samples):
        if self._accept_arity == 2:
            self.vad.accept_waveform(self.sample_rate, samples)
        else:
            self.vad.accept_waveform(samples)

    def reset(self):
        if self.vad is not None:
            self.vad.reset()

    def _take_segment(self):
        """取出 VAD 切好的一段；没有就返回 None。"""
        if bool(_call(self.vad.empty)):
            return None
        seg = self.vad.front
        samples = np.asarray(seg.samples, dtype=np.float32)
        self.vad.pop()
        return samples

    # ================= arecord =================
    def _arecord_cmds(self):
        """给出 arecord 的候选参数组合，第一个失败就退到下一个。

        --period-size 能让人声更快送到 Python（不用等攒满几百毫秒的
        period），但老版本/BusyBox 的 arecord 不认这个参数，会直接退出。
        所以这里按优先级排好，起不来就退化。
        """
        base = ['arecord', '-q', '-D', self.device, '-t', 'raw',
                '-f', 'S16_LE', '-r', str(self.sample_rate), '-c', '1']
        return [
            base + ['--period-size=%d' % (self.sample_rate // 10),
                    '--buffer-size=%d' % (self.sample_rate // 2)],
            base,
        ]

    def _spawn(self):
        last = '没有可用的 arecord 参数组合'
        for cmd in self._arecord_cmds():
            errf = tempfile.TemporaryFile()
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=errf)
            except OSError as exc:
                errf.close()
                last = str(exc)
                continue
            # 参数不被接受时 arecord 会立刻退出；给它一点时间活着才算成功。
            time.sleep(0.15)
            if proc.poll() is None:
                # 活了：保住 stderr 句柄，进程结束/被杀时一起关
                proc._vad_errfile = errf
                return proc
            # 立刻退出 = 打不开设备或参数不认。它的 stderr 才是真正原因
            # （'Device or resource busy' / 'Invalid argument'）。
            errf.seek(0)
            msg = errf.read().decode('utf-8', 'replace').strip()
            errf.close()
            last = 'arecord 立刻退出（rc=%s）：%s%s' % (
                proc.returncode, ' '.join(cmd),
                ('\n    ' + msg[-300:]) if msg else '（stderr 为空）')
            try:
                proc.stdout.close()
            except Exception:
                pass
        self._error = last
        return None

    @staticmethod
    def _kill(proc):
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.stdout.close()
        except Exception:
            pass
        errf = getattr(proc, '_vad_errfile', None)
        if errf is not None:
            try:
                errf.close()
            except Exception:
                pass

    # ================= 录音 =================
    def record(self, out_wav, on_speech=None):
        """录一句话并写成 16k 单声道 wav。

        返回 RecordResult。reason:
            ok          正常录到一句话
            no_speech   等满了 max_wait 也没听到人声
            too_short   听到了声音，但短于 min_speech（咳嗽、碰麦）
            too_long    超过 max_total，取已经录到的部分
            mic_closed  麦克风断了 / arecord 自己退出
            no_vad      VAD 模型不可用，调用方应退回固定时长
        """
        if not self.available():
            return RecordResult(False, 0.0, 'no_vad', self._error)

        self.reset()
        proc = self._spawn()
        if proc is None:
            return RecordResult(False, 0.0, 'mic_closed', self._error)

        bytes_per_chunk = self.sample_rate * CHUNK_MS // 1000 * 2   # int16
        reason = 'ok'
        heard_speech = False
        wait_from = time.time()      # 本轮「等开口」的起点，试听失败会重置
        t0 = time.time()
        samples = None

        try:
            while True:
                data = _read_exact(proc.stdout, bytes_per_chunk)
                if len(data) < bytes_per_chunk:
                    reason = 'mic_closed'
                    # arecord 中途退出（掉线/被抢占）时 stderr 里有原因
                    errf = getattr(proc, '_vad_errfile', None)
                    if errf is not None:
                        try:
                            errf.seek(0)
                            tail = errf.read().decode('utf-8', 'replace').strip()
                            if tail:
                                self._error = tail[-300:]
                        except Exception:
                            pass
                    break

                chunk = (np.frombuffer(data, dtype=np.int16)
                         .astype(np.float32) / 32768.0)
                self._accept(chunk)
                is_speech = bool(_call(self.vad.is_speech_detected))

                if is_speech and not heard_speech:
                    heard_speech = True
                    if on_speech:
                        on_speech()

                # 队列里有段 = silero 已经切出完整一句了。队列是权威信号：
                # 它只在「语音够长 + 后面静音够久」时才会推一段进来。
                if not bool(_call(self.vad.empty)):
                    samples = self._take_segment()
                    if samples is not None and samples.size > 0:
                        break
                    # 空段（理论上不会有）当没听见，重新等
                    heard_speech = False
                    wait_from = time.time()

                if not is_speech and heard_speech:
                    # 说过话但队列里没有段 = 这段太短被 silero 丢了
                    # （咳嗽、碰麦）。重新开始等，计时起点一并重置。
                    heard_speech = False
                    wait_from = time.time()

                now = time.time()
                if not heard_speech and now - wait_from > self.max_wait:
                    reason = 'no_speech'
                    break
                if now - t0 > self.max_total:
                    # 还没说完就到上限：flush 让最后一段落地，取多少算多少
                    try:
                        self.vad.flush()
                    except Exception:
                        pass
                    samples = self._take_segment()
                    reason = 'too_long'
                    break
        finally:
            self._kill(proc)

        if samples is None or samples.size == 0:
            detail = (self._error or '') if reason == 'mic_closed' else ''
            return RecordResult(False, 0.0,
                                reason if reason != 'ok' else 'no_speech',
                                detail)

        seconds = len(samples) / float(self.sample_rate)
        if seconds < self.min_speech:
            return RecordResult(False, 0.0, 'too_short',
                                '只有 %.2f 秒人声' % seconds)

        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(out_wav), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm.tobytes())

        return RecordResult(True, seconds, reason)


# ================= 固定时长兜底（VAD 模型缺失时用）=================
def record_fixed(seconds, path, device=config.AUDIO_DEVICE):
    """录一段固定时长的 16 kHz 单声道 wav。

    arecord 的 -d 只接受整数秒，传 "5.0" 会报
    'invalid duration argument'，所以这里强制取整。
    """
    cmd = ['arecord', '-q', '-D', device, '-t', 'wav',
           '-f', 'S16_LE', '-r', '16000', '-c', '1',
           '-d', str(int(round(seconds))), str(path)]
    rc = subprocess.call(cmd)
    return rc == 0


def main():
    parser = argparse.ArgumentParser(description='VAD 录音自测')
    parser.add_argument('--out', default=str(config.OUTPUT_DIR / 'vad_test.wav'))
    parser.add_argument('--device', default=config.AUDIO_DEVICE)
    args = parser.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = VadRecorder(device=args.device)

    t0 = time.time()
    if not rec.available():
        print('VAD 不可用: %s' % rec.error)
        return 1
    print('VAD 就绪（%.2fs）' % (time.time() - t0))
    print('阈值 %.2f / 静音判定 %.2fs / 开头最多等 %.0fs / 最长 %.0fs'
          % (rec.threshold, rec.min_silence, rec.max_wait, rec.max_total))
    print('现在开始说话……')

    t0 = time.time()
    res = rec.record(args.out,
                     on_speech=lambda: print('  听到人声，录音中…', flush=True))
    print('结果: %r  用时 %.2fs' % (res, time.time() - t0))
    if res.ok:
        print('已写入: %s（%.2f 秒音频）' % (args.out, res.seconds))
        print('回放: aplay -D %s %s' % (args.device, args.out))
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
