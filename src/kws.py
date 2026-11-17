#!/usr/bin/env python3
"""常驻唤醒词监听：一直听着，听到唤醒词就返回。

用 sherpa-onnx 的 KeywordSpotter（zipformer KWS，拼音建模）。
和 VAD 的分工：
    VAD        —— 「有没有人在说话」，用来切一句完整的话
    KWS        —— 「说的是不是唤醒词」，用来决定要不要开始一句对话

为什么不用 ASR 自己判断：
    ASR 要等一整句录完才出结果（VAD 说完才停），延迟 1 秒以上，
    而且它跑在 NPU 上，常驻监听会一直占着 NPU，和千问抢资源。
    KWS 是 CPU 上的 3.3 MB 小模型，一直跑着几乎不占资源。

为什么 KWS 用自己的 VAD 而不是复用 vad_recorder 的：
    这里要的是「持续喂流」，不能等一句话说完。sherpa 的 KWS 内部
    自带端点处理，只要 create_stream 之后不停 accept_waveform 就行。

用法：
    python3 kws.py                 # 一直听，命中一次就退出
    python3 kws.py --loop 3        # 命中 3 次后退出
    python3 kws.py --list          # 只列出当前唤醒词，不录音

单独测唤醒词是否灵敏：
    python3 kws.py --threshold 0.25     # 更松（默认）
    python3 kws.py --threshold 0.5      # 更严，误触发少
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import config

CHUNK_MS = 100          # 每 100ms 喂一次，和 VAD 一致


def _call(fn_or_value):
    """兼容 property 和方法两种写法。"""
    return fn_or_value() if callable(fn_or_value) else fn_or_value


# ================= arecord =================
# 这几个函数和 vad_recorder.py 里的是同一套逻辑，但这里单独写一份，
# 不从那边 import。原因：
#   1. kws.py 要能独立跑（python3 kws.py 就是单独测唤醒词的工具），
#      不该因为另外一个模块的版本对不上而起不来 —— 踩过这个坑：
#      板上 vad_recorder.py 是旧的，没有 spawn_arecord，import 直接崩。
#   2. vad_recorder.py 现在撑着能用的 VAD 录音路径，为了共用而改它，
#      是拿已经跑通的东西冒险。
# 两边各自的实现如果有天真的漂移了，影响面也各自独立。

def _arecord_cmds(device, sample_rate):
    """arecord 的候选参数组合，第一个失败就退到下一个。

    --period-size 能让声音更快送到 Python（不用等攒满几百毫秒的
    period），但老版本/BusyBox 的 arecord 不认这个参数，会直接退出。
    所以按优先级排好，起不来就退化。
    """
    base = ['arecord', '-q', '-D', device, '-t', 'raw',
            '-f', 'S16_LE', '-r', str(sample_rate), '-c', '1']
    return [
        base + ['--period-size=%d' % (sample_rate // 10),
                '--buffer-size=%d' % (sample_rate // 2)],
        base,
    ]


def _spawn_arecord(device, sample_rate):
    """启动 arecord，返回 (proc, 出错说明)。成功后 proc 上挂着 stderr 句柄。

    打不开设备时把 stderr 原文带回来 —— 'Device or resource busy' 和
    'No such file or directory' 是完全不同的两个问题，笼统报「录音失败」
    只会让人往错的方向查。
    """
    last = '没有可用的 arecord 参数组合'
    for cmd in _arecord_cmds(device, sample_rate):
        errf = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
        except OSError as exc:
            errf.close()
            last = str(exc)
            continue
        # 参数不被接受时 arecord 会立刻退出；给它一点时间活着才算成功。
        time.sleep(0.15)
        if proc.poll() is None:
            proc._kws_errfile = errf     # 进程结束/被杀时一起关
            return proc, None
        # 立刻退出 = 打不开设备或参数不认。它的 stderr 才是真正原因。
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
    return None, last


def _kill_arecord(proc):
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
    errf = getattr(proc, '_kws_errfile', None)
    if errf is not None:
        try:
            errf.close()
        except Exception:
            pass


def _arecord_error_tail(proc):
    """arecord 中途退出时，把它的 stderr 读出来（最后 300 字）。"""
    errf = getattr(proc, '_kws_errfile', None)
    if errf is None:
        return ''
    try:
        errf.seek(0)
        return errf.read().decode('utf-8', 'replace').strip()[-300:]
    except Exception:
        return ''


def load_keywords(path):
    """读唤醒词文件，返回 (行列表, 可读词列表)。

    格式（每行一个词）：
        n ǐ h ǎo x iǎo zh ì @你好小智
    拼音之间用空格分开，@ 后面是显示用的汉字。
    空行和 # 开头的注释行会被跳过。
    """
    lines, words = [], []
    if not os.path.isfile(path):
        return lines, words
    with open(path, encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            lines.append(s)
            words.append(s.split('@')[-1] if '@' in s else s)
    return lines, words


def read_vocab(path):
    """读 tokens.txt 得到符号集合，用来在编码前校验拼音。"""
    symbols = set()
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if parts:
                    symbols.add(parts[0])
    except OSError:
        pass
    return symbols


def sanitize_keywords(src, dst, vocab=None):
    """把唤醒词文件过滤成 sherpa 能吃的形式，写到 dst。

    为什么必须有这一步：
        sherpa 的 C++ 解析器（utils.cc 的 EncodeBase）逐词判断，
        遇到不在词表里的词就按首字符当特殊标记处理：
            case ':': score = std::stof(word.substr(1))
            case '#': threshold = std::stof(word.substr(1))
            case '@': phrase = word.substr(1)
        它不认注释。一行 "# 唤醒词表" 会让 word 变成 "#"，
        word.substr(1) 是空串，std::stof("") 抛异常，
        pybind11 转成 Python 的 ValueError: stof。
        所以注释必须在喂给 sherpa 之前就删掉。

    同时校验拼音是否都在 tokens.txt 里 —— 不在的话 sherpa 只会打一行
    OOV 日志然后继续跑，唤醒词静默失效，比直接报错还难查。

    返回 (成功_行数, 问题_列表)。
    """
    lines, _ = load_keywords(src)
    problems = []
    good = []
    for line in lines:
        py = line.split('@')[0].strip()
        toks = py.split()
        if not toks:
            problems.append('空拼音行: %r' % line)
            continue
        if vocab:
            # :score / #threshold 是 sherpa 的合法后缀，不是拼音，别校验。
            # 但数字部分必须能解析，否则它照样会 stof 失败。
            missing = []
            for t in toks:
                if t[0] in ':#':
                    try:
                        float(t[1:])
                    except ValueError:
                        missing.append(t + '（分数格式错误）')
                elif t not in vocab:
                    missing.append(t)
            if missing:
                problems.append('这些符号无效：%s  → %r'
                                % (' '.join(missing), line))
                continue
        good.append(line)

    with open(dst, 'w', encoding='utf-8') as f:
        for line in good:
            f.write(line + '\n')
    return len(good), problems


class WakeWord(object):
    """唤醒词监听器。await_wakeup() 会一直阻塞到命中或超时。"""

    def __init__(self, device=None, threshold=None):
        self.device = device or config.AUDIO_DEVICE
        self.threshold = float(threshold if threshold is not None
                               else getattr(config, 'KWS_THRESHOLD', 0.25))
        self.sample_rate = int(getattr(config, 'KWS_SAMPLE_RATE', 16000))
        self.kws = None
        self._error = None
        self._error_kind = None

    # ---------------- 初始化 ----------------
    def available(self):
        """返回 True 表示能用；否则 self.error 说明原因。

        和 VadRecorder.available() 一样区分三种失败：
            'model'   模型文件不在 → 去传文件
            'import'  sherpa_onnx 导不进来 → 解释器/包路径问题
            'build'   配置或构造失败 → 看具体异常
        """
        if self.kws is not None:
            return True

        for label, path in (('encoder', config.KWS_ENCODER),
                            ('decoder', config.KWS_DECODER),
                            ('joiner', config.KWS_JOINER),
                            ('tokens', config.KWS_TOKENS),
                            ('keywords', config.KWS_KEYWORDS)):
            if not os.path.isfile(str(path)):
                self._error = '找不到 KWS %s: %s' % (label, path)
                self._error_kind = 'model'
                return False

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
        except ValueError as exc:
            # sherpa 的 std::stof 抛出来的就是这个。绝大多数情况是词表里
            # 有它解析不了的行（注释、中文、多写了 :score 之类的格式错误）。
            self._error = ('词表格式有问题（%s）。'
                           '每行必须是「拼音... @汉字」，不能有注释或中文拼音。'
                           % exc)
            self._error_kind = 'build'
            self.close()          # 顺带删掉可能已经写出来的临时词表
            return False
        except Exception as exc:
            self._error = '%s: %s' % (type(exc).__name__, exc)
            self._error_kind = 'build'
            self.close()
            return False

    @property
    def error(self):
        return self._error

    @property
    def error_kind(self):
        return getattr(self, '_error_kind', None)

    def _build(self):
        import sherpa_onnx
        # 先过滤词表再交给 sherpa：注释行会让它的 C++ 解析器
        # 抛 ValueError: stof（见 sanitize_keywords 的说明）。
        self._keywords_file = self._prepare_keywords()
        self.kws = sherpa_onnx.KeywordSpotter(
            tokens=str(config.KWS_TOKENS),
            encoder=str(config.KWS_ENCODER),
            decoder=str(config.KWS_DECODER),
            joiner=str(config.KWS_JOINER),
            keywords_file=self._keywords_file,
            num_threads=2,
            sample_rate=self.sample_rate,
            feature_dim=80,
            max_active_paths=getattr(config, 'KWS_MAX_ACTIVE_PATHS', 4),
            keywords_score=getattr(config, 'KWS_SCORE', 1.0),
            keywords_threshold=self.threshold,
            num_trailing_blanks=getattr(config, 'KWS_TRAILING_BLANKS', 1),
            provider='cpu',
        )

    def _prepare_keywords(self):
        """把过滤后的词表写到临时文件，返回它的路径。

        写到 /tmp 而不是覆盖原文件：原文件是用户的，保留注释方便阅读；
        sherpa 只需要一个「干净」的输入。
        """
        import tempfile
        vocab = read_vocab(str(config.KWS_TOKENS))
        fd, path = tempfile.mkstemp(prefix='kws_keywords_', suffix='.txt')
        os.close(fd)
        n, problems = sanitize_keywords(str(config.KWS_KEYWORDS), path, vocab)
        self._keywords_used = n
        self._keywords_problems = problems
        if n == 0:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise RuntimeError(
                '唤醒词表里没有一行能用：%s'
                % ('；'.join(problems) if problems else '文件是空的'))
        return path

    # ---------------- 监听 ----------------
    def await_wakeup(self, timeout=None, on_chunk=None):
        """阻塞直到听到唤醒词。

        返回 (词, 用时)；超时返回 (None, 用时)；麦克风打不开返回 (None, 0)。
        超时和「没听到」要用不同返回值区分 —— 前者是配置问题，
        后者是用户没说话，两者对调用方含义完全相反。
        """
        if not self.available():
            return None, 0.0

        # 上一次失败留下的错误要清掉，否则调用方会拿旧原因误判这一次。
        self._error = None

        proc, err = _spawn_arecord(self.device, self.sample_rate)
        if proc is None:
            self._error = err
            return None, 0.0

        stream = self.kws.create_stream()
        bytes_per_chunk = self.sample_rate * CHUNK_MS // 1000 * 2   # int16
        t0 = time.time()
        try:
            while True:
                if timeout is not None and time.time() - t0 > timeout:
                    return None, time.time() - t0

                data = _read_exact(proc.stdout, bytes_per_chunk)
                if len(data) < bytes_per_chunk:
                    # arecord 挂了（被抢占 / 设备消失）
                    self._error = _arecord_error_tail(proc) or 'arecord 退出'
                    return None, time.time() - t0

                samples = (np.frombuffer(data, dtype=np.int16)
                           .astype(np.float32) / 32768.0)
                stream.accept_waveform(self.sample_rate, samples)
                if on_chunk:
                    on_chunk()

                while self.kws.is_ready(stream):
                    self.kws.decode_stream(stream)
                    result = self.kws.get_result(stream)
                    if result:
                        # 命中后必须 reset，否则同一个词会被反复报出来
                        self.kws.reset_stream(stream)
                        return result, time.time() - t0
        finally:
            _kill_arecord(proc)

    def close(self):
        """释放临时词表文件。不调用也不影响功能，只是会给 /tmp 留垃圾。

        available() 失败路径也会调它 —— 那时 self.kws 可能还没建出来，
        但临时文件已经写好了，不删就漏了。
        """
        self.kws = None
        path = getattr(self, '_keywords_file', None)
        if path and os.path.isfile(path):
            try:
                os.unlink(path)
            except OSError:
                pass
        self._keywords_file = None


def _read_exact(stream, n):
    """从管道读满 n 字节。和 vad_recorder 里的同一份逻辑。"""
    buf = b''
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            break
        buf += part
    return buf


def main():
    ap = argparse.ArgumentParser(description='唤醒词监听')
    ap.add_argument('--device', default=config.AUDIO_DEVICE)
    ap.add_argument('--threshold', type=float, default=None,
                    help='触发阈值，越大越难触发（默认取 config.KWS_THRESHOLD）')
    ap.add_argument('--loop', type=int, default=1, metavar='N',
                    help='命中多少次后退出，0 表示一直听')
    ap.add_argument('--timeout', type=float, default=None,
                    help='每次等待的超时秒数，默认不限')
    ap.add_argument('--list', action='store_true',
                    help='只列出唤醒词，不录音')
    args = ap.parse_args()

    lines, words = load_keywords(config.KWS_KEYWORDS)
    print('唤醒词 %d 个: %s' % (len(words), '、'.join(words) or '（空）'))
    if args.list:
        return 0
    if not words:
        print('唤醒词文件是空的: %s' % config.KWS_KEYWORDS)
        return 1

    t0 = time.time()
    kws = WakeWord(device=args.device, threshold=args.threshold)
    if not kws.available():
        print('KWS 不可用: %s' % kws.error)
        kws.close()
        return 1
    print('KWS 就绪（%.2fs, 阈值 %.2f）' % (time.time() - t0, kws.threshold))
    # sanitize 阶段剔掉的行走这里报出来 —— 它们是被静默忽略的，
    # 不说的话用户会以为「词表写了但没生效」是模型的问题。
    problems = getattr(kws, '_keywords_problems', None)
    if problems:
        print('词表里有 %d 行被跳过：' % len(problems))
        for p in problems:
            print('  ' + p)
    print('设备 %s，现在开始说唤醒词……' % kws.device)
    print('-' * 50)

    hits = 0
    try:
        while True:
            word, secs = kws.await_wakeup(timeout=args.timeout)
            if word is None:
                if kws.error:
                    print('监听中断: %s' % kws.error)
                    return 2
                print('%.1fs 内没听到唤醒词' % secs)
                if args.loop and args.timeout:
                    return 3
                continue
            hits += 1
            print('命中: %s  （第 %d 次，等了 %.1fs）' % (word, hits, secs))
            if args.loop and hits >= args.loop:
                return 0
    except KeyboardInterrupt:
        print('\n停止')
        return 0
    finally:
        kws.close()


if __name__ == '__main__':
    sys.exit(main())
