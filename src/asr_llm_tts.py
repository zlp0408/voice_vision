#!/usr/bin/env python3
"""ASR -> 千问 -> TTS 全链路（文件 -> 文件，先验证整链）。

用法：
    # 全链路：识别 -> 千问 -> 合成 -> 播放
    python3 asr_llm_tts.py --audio_path check.wav

    # 只到文字（不合成、不播放）
    python3 asr_llm_tts.py --audio_path check.wav --no_tts

    # 跳过 ASR，手动给一句话，只测千问 + TTS
    python3 asr_llm_tts.py --text "你好，你是谁"

    # 只测 ASR
    python3 asr_llm_tts.py --audio_path check.wav --no_llm --no_tts

所有路径都来自 config.py，换机器只改那一个文件。
先跑 `python3 config.py` 确认所有模型和二进制都在位。
"""
import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import config

# --- 常量 -------------------------------------------------------------------
# ASR 输出没有任何标点（tokens.txt 里一个标点都没有），所以这段说明是刚需：
# 不告诉模型，千问会把一串没有断句的汉字当成病句。
PROMPT_TEMPLATE = (
    '下面是一段语音识别结果，可能缺少标点、有同音字错误，'
    '请你理解意图后用简洁、口语化的中文回答，不要复述问题，'
    '回答控制在三句话以内。\n'
    '语音识别结果：{text}'
)

# 模型卡住时不能让整个程序一起挂死：rkllm_run 是同步阻塞的。
LLM_TIMEOUT = 180.0
LLM_BOOT_TIMEOUT = 600.0      # 2.4 GB 模型冷加载，给足时间
MAX_PROMPT_CHARS = 1500       # max_context_len=4096，给生成留出 token
PROTOCOL_MARKERS = ('<<<READY>>>', '<<<END>>>', '<<<FAILED>>>', '<<<INIT_FAILED>>>')
_EOF = object()               # 队列里的 EOF 哨兵；用独立对象，避免和 None/空行混淆

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_NO_SPEECH = 3            # 静音/没识别出字；调用方可以和崩溃区分开


def log(stage, message):
    print('[%s] %s' % (stage, message), flush=True)


# --- 千问子进程 --------------------------------------------------------------
class QwenPipe:
    """用 --pipe 版 llm_demo 当一次一答的黑盒。

    协议（见 llm_demo.cpp 顶部注释）：
        程序 -> 我们   <<<READY>>>            模型加载完成
        我们 -> 程序   一行 prompt
        程序 -> 我们   回答正文（多行，可能同一次回答分成多行）
        程序 -> 我们   <<<END>>> / <<<FAILED>>>
    """

    def __init__(self, exe=config.LLM_EXE, model_path=config.LLM_MODEL,
                 max_new_tokens=512, max_context_len=4096,
                 lib_dir=config.LLM_LIB_DIR):
        self.exe = str(exe)
        self.model_path = str(model_path)
        self.lib_dir = str(lib_dir)
        self.max_new_tokens = int(max_new_tokens)
        self.max_context_len = int(max_context_len)
        self.proc = None
        self.lines = queue.Queue()
        self.thread = None

    def start(self):
        if not os.path.isfile(self.exe):
            raise FileNotFoundError('llm_demo 不存在: %s' % self.exe)
        if not os.access(self.exe, os.X_OK):
            # 传文件时丢了执行位是最常见的原因（scp -p / 解压 / U 盘拷贝都会）。
            # 这里不自己 chmod，只是把下一步动作说清楚。
            raise PermissionError(
                'llm_demo 没有执行权限: %s\n'
                '  试一下: chmod +x %s' % (self.exe, self.exe))
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError('.rkllm 模型不存在: %s' % self.model_path)

        # 关键：子进程必须拿到正确的 librkllmrt.so（1.2.3）。
        # 系统 /usr/lib 里那份可能是 1.1.4，读不了 1.2.3 toolkit 转出来的模型。
        # 只改子进程的环境，不污染当前进程（ASR 还要用它的 librknnrt）。
        env = dict(os.environ)
        existing = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = (self.lib_dir + ':' + existing) if existing else self.lib_dir

        cmd = [self.exe, self.model_path,
               str(self.max_new_tokens), str(self.max_context_len), '--pipe']
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, env=env,
            universal_newlines=True, text=True, bufsize=1)
        self.thread = threading.Thread(target=self._reader,
                                       args=(self.proc.stdout,), daemon=True)
        self.thread.start()

        marker, lines, why = self._read_until(
            lambda line: line == '<<<READY>>>', LLM_BOOT_TIMEOUT)
        if marker is not None:
            return

        self.close()
        tail = '\n'.join(lines)[-400:]
        if why == 'eof':
            # 进程在握手前就退出了。最常见的两种原因：
            #   1. 传上去的还是旧的 REPL 版 llm_demo（不认 --pipe）
            #   2. 模型加载失败（会打 <<<INIT_FAILED>>>）
            raise RuntimeError(
                'llm_demo 在输出 <<<READY>>> 之前就退出了。\n'
                '  如果是 "init failed" 之类的输出，检查模型路径和 librkllmrt 版本；\n'
                '  如果输出里有 "***可输入以下问题***"，说明这是旧的 REPL 版二进制，'
                '没有 --pipe。\n'
                '  最后几行输出：\n%s' % (tail or '（无输出）'))
        raise RuntimeError('llm_demo 在 %.0fs 内没有输出 <<<READY>>>（模型加载很慢？）\n'
                           '  最后几行输出：\n%s'
                           % (LLM_BOOT_TIMEOUT, tail or '（无输出）'))

    def _reader(self, stream):
        # stream 是显式传进来的，不通过 self.proc 取：close()/重启会把
        # self.proc 换成新进程甚至置 None，老线程再去读 self.proc.stdout
        # 就会读到别人的管道（或者 AttributeError 直接死在后台）。
        try:
            for line in stream:
                self.lines.put(line)
        except (ValueError, OSError):
            pass          # 主线程关掉了管道，不是错误
        finally:
            self.lines.put(_EOF)  # 真正的 EOF 标记，和「超时」区分开

    def _read_until(self, predicate, timeout):
        """读到 predicate 成立为止。

        返回 (标记, 正文行列表, 结束原因)，结束原因：
            'match'    读到 predicate（标记非 None）
            'timeout'  等超时了
            'eof'      子进程死了 / 关掉了 stdout
        三种情况必须分开：子进程崩溃报成「超时」，会把人往错误的方向带。
        """
        collected = []
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                return None, collected, 'timeout'
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                return None, collected, 'timeout'
            if line is _EOF:                      # 子进程退出
                return None, collected, 'eof'
            # 协议标记必须完全匹配才认，正文里出现 <<<END>>> 只能算巧合——
            # 但正因为共用 stdout，这种巧合没法彻底排除，所以 _drain()
            # 兜住「提前收尾」的后果。要根治得改成带长度前缀的分帧。
            stripped = line.strip()
            if predicate(stripped):
                return stripped, collected, 'match'
            # 运行时日志和正文共用一个 stdout，必须滤掉，
            # 否则 TTS 会把 "I rkllm: loading ..." 念出来。
            if len(stripped) >= 2 and stripped[0] in 'IWED' and stripped[1] == ' ' \
                    and 'rkllm:' in stripped:
                continue
            collected.append(line.rstrip('\n'))

    def _drain(self, keep_eof=True):
        """丢掉队列里上一轮残留的行。

        协议把「回答正文」和「控制标记」放在同一个 stdout 上，模型如果
        自己吐出 <<<END>>>，剩下的正文就会滞留。不先清干净，后面每一轮
        都会错位一格（这一轮拿到上一轮的答案）。

        keep_eof=True 时遇到 EOF 放回队尾：同一轮里下一次读还得知道
        进程已经死了。close() 之后要走 keep_eof=False —— 否则残留的
        EOF 会让新起的进程一上来就被判成「已退出」。
        """
        dropped = 0
        while True:
            try:
                item = self.lines.get_nowait()
            except queue.Empty:
                return dropped
            if item is _EOF:
                if keep_eof:
                    self.lines.put(_EOF)
                return dropped
            dropped += 1

    def ask(self, text, timeout=LLM_TIMEOUT):
        """提问并返回回答正文。生成失败时抛异常，绝不把半截输出当答案。"""
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError('llm_demo 已退出，无法提问')

        # 上一轮如果因为「回答里自带 <<<END>>>」提前收尾，剩下的正文会留在
        # 队列里。不清掉的话，这一轮会拿到上一轮的尾巴，之后每轮都错位一格。
        # 只清不报：真正会触发的情况极少（模型自己吐出协议标记），为它
        # 抛异常会让 voice_chat 白重启一次千问（约 6 秒）。
        stale = self._drain()
        if stale:
            log('LLM', '警告：清掉上一轮残留的 %d 行输出' % stale)

        # 协议是行式的，prompt 必须压成一行，并且不能含有协议标记。
        one_line = ' '.join(text.split())
        for marker in PROTOCOL_MARKERS:
            one_line = one_line.replace(marker, '')
        one_line = one_line[:MAX_PROMPT_CHARS]
        if not one_line:
            return ''

        try:
            self.proc.stdin.write(one_line + '\n')
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            raise RuntimeError('llm_demo 的 stdin 已关闭')

        marker, lines, why = self._read_until(
            lambda line: line in ('<<<END>>>', '<<<FAILED>>>'), timeout)

        if marker is None:
            if why == 'eof':
                # 子进程在回答中途死了（段错误 / 被 OOM 杀掉）。
                # 报「超时 180 秒」会把人往完全错误的方向带。
                rc = self._returncode()      # close() 之后 proc 就没了，先取
                self.close()
                raise RuntimeError(
                    'llm_demo 在回答中途退出（rc=%s）。这是崩溃，不是超时；'
                    '检查 dmesg 有没有 oom / segfault。\n'
                    '  已收到 %d 行：%s'
                    % (rc, len(lines),
                       '\n'.join(lines).strip()[:300] or '（无）'))
            self.close()
            raise RuntimeError('千问在 %.0fs 内没有回答，已终止子进程' % timeout)

        if marker == '<<<FAILED>>>':
            # rkllm_run 出错时 llm_demo 可能已经把半截 token 打出来了。
            # 那不是答案，不能拿去合成语音。
            raise RuntimeError('千问生成失败（llm_demo 返回 <<<FAILED>>>）：%s'
                               % '\n'.join(lines).strip()[:200])
        return '\n'.join(lines).strip()

    def _returncode(self):
        if self.proc is None:
            return '?'
        rc = self.proc.poll()
        return '?' if rc is None else rc

    def close(self):
        """关掉子进程。

        先发 SIGINT 而不是 terminate()：llm_demo.cpp 只注册了 SIGINT 的
        处理函数（里面调 rkllm_destroy 释放 NPU 上下文）。SIGTERM 走默认
        行为，进程直接死，destroy 不会执行——超时恰好发生在生成中途时，
        这正是下一次重新 init 最容易失败的情形。
        """
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            if self.proc.poll() is None:
                try:
                    self.proc.send_signal(signal.SIGINT)   # 让 exit_handler 跑
                    self.proc.wait(timeout=10)
                except Exception:
                    try:
                        self.proc.terminate()
                        self.proc.wait(timeout=5)
                    except Exception:
                        try:
                            self.proc.kill()
                            self.proc.wait(timeout=5)
                        except Exception:
                            pass
            else:
                try:
                    self.proc.wait(timeout=1)
                except Exception:
                    pass
        # 等读线程真正收尾再清队列。否则它可能在 _drain() 之后才把
        # _EOF 塞进去，新起的进程一上来就被判成「已退出」。
        thread = self.thread
        self.thread = None
        if thread is not None:
            thread.join(timeout=2)
        self.proc = None
        # 队列也要清干净：下一次 start() 会复用同一个 QwenPipe 对象
        # （voice_chat 重启千问时就是这么做的），残留的 EOF 会让新进程
        # 立刻被判成「已退出」。这里是「这一轮结束了」，所以要连 EOF 一起丢。
        self._drain(keep_eof=False)


# --- TTS ---------------------------------------------------------------------
def resample(samples, rate_in, rate_out):
    """重采样到 rate_out。scipy 在就用多相滤波，否则退化成线性插值。"""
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


class Tts:
    """matcha 模型常驻 CPU。加载一次约 3.4s，之后每句合成 RTF≈0.12。"""

    def __init__(self, out_rate=config.TTS_OUTPUT_RATE, threads=4):
        import sherpa_onnx
        self.vo = sherpa_onnx
        self.out_rate = out_rate
        config_tts = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=str(config.TTS_ACOUSTIC_MODEL),
                    vocoder=str(config.TTS_VOCODER),
                    lexicon=str(config.TTS_LEXICON),
                    tokens=str(config.TTS_TOKENS),
                ),
                num_threads=threads,   # 4 最快；8 反而慢（小核拖后腿）
                debug=False,
                provider='cpu',
            ),
            # phone/date/number 把“3个”“2026年”转成可读拼音，
            # 少了它们，答案里的数字会被直接丢掉。
            rule_fsts=','.join(str(p) for p in config.TTS_RULE_FSTS),
            max_num_sentences=1,
            silence_scale=0.2,
        )
        if not config_tts.validate():
            raise RuntimeError('TTS 配置无效，检查模型文件是否齐全')
        self.tts = sherpa_onnx.OfflineTts(config_tts)

    def say(self, text, out_wav, speed=1.0):
        audio = self.tts.generate(text, sid=0, speed=speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.size == 0:
            raise RuntimeError('合成结果为空（文本里没有可读的汉字？）')
        out = resample(samples, audio.sample_rate, self.out_rate)
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        # 先写临时文件再原子替换：write_wave 返回 False 时不能让它把
        # 上一轮的 reply.wav 留在原地——否则 aplay 放的是上一句的回答，
        # 听起来像「整条链路都通了」，实际是 TTS 这一步根本没成功。
        tmp = out_wav.with_name(out_wav.name + '.tmp.wav')
        ok = self.vo.write_wave(str(tmp), out, self.out_rate)
        # 老版本 sherpa-onnx 的 write_wave 返回 None，只有明确返回 False
        # 才算失败——写 `if not ok` 会把正常情况也判成失败。
        if ok is False or not tmp.is_file() or tmp.stat().st_size <= 44:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise RuntimeError('写 wav 失败: %s' % tmp)
        os.replace(str(tmp), str(out_wav))
        return len(out) / float(self.out_rate)


def play(wav, device=config.AUDIO_DEVICE):
    # 一定要留住 aplay 的 stderr。它真正的报错（比如
    # 'Unable to install hw params'）全在 stderr 上，静默吞掉的话，
    # 现象就只是「不出声」，看不出是设备号错、采样率不支持还是文件坏。
    proc = subprocess.run(['aplay', '-q', '-D', device, str(wav)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()
        log('PLAY', 'aplay 失败（rc=%d, 设备 %s）%s'
            % (proc.returncode, device, ('：' + detail[-300:]) if detail else '（无输出）'))
        return False
    return True


# --- ASR ---------------------------------------------------------------------
class Asr:
    def __init__(self, z, model, vocab):
        self.z = z
        self.model = model
        self.vocab = vocab

    def transcribe(self, audio_path):
        z = self.z
        audio, sr = z.sf.read(str(audio_path), dtype='float32')
        if audio.size == 0:
            raise ValueError('音频为空: %s' % audio_path)
        audio = z.ensure_channels(audio)
        audio, sr = z.ensure_sample_rate(audio, sr)
        audio = z.torch.tensor(audio, dtype=z.torch.float32)
        # 缓存是跨 chunk 的状态，每段音频前必须清零，
        # 否则上一句的缓存会污染这一句（第二次识别开始乱码）。
        self.model.init_encoder_input()
        hyp, timestamps = z.run_model(self.model, audio, sr)
        text, _ = z.post_process(hyp, self.vocab, timestamps)
        return text


def load_asr(python_dir=config.ASR_PYTHON_DIR):
    """导入 zipformer1 并构建模型。模型常驻，不要每句重建。"""
    sys.path.insert(0, str(python_dir))
    import zipformer1 as z
    ns = argparse.Namespace(
        encoder_model_path=str(config.ASR_ENCODER),
        decoder_model_path=str(config.ASR_DECODER),
        joiner_model_path=str(config.ASR_JOINER),
        chunk_size=32,
    )
    # 先读词表：tokens.txt 坏掉时必须在这里失败，而不是先 build_model。
    # build_model 会建 3 个 RKNN runtime（encoder/decoder/joiner），
    # 建完再抛异常的话，那三个 NPU 上下文就这么漏掉了，下一次运行
    # 可能因为显存/上下文不够而 init 失败，症状看起来像「模型坏了」。
    vocab = z.read_vocab(str(config.ASR_TOKENS))
    if not vocab:
        raise RuntimeError('tokens.txt 是空的: %s' % config.ASR_TOKENS)
    model = z.build_model(ns)
    model.init_encoder_input()
    return Asr(z, model, vocab)


# --- 主流程 ------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    source = p.add_mutually_exclusive_group()
    source.add_argument('--audio_path', default=None,
                        help='输入的 wav（默认用 config.ASR_SAMPLE_AUDIO）')
    source.add_argument('--text', default=None,
                        help='跳过 ASR，直接用这段文字')

    p.add_argument('--no_llm', action='store_true', help='跳过千问，直接把识别结果交给 TTS')
    p.add_argument('--no_tts', action='store_true', help='跳过 TTS（只到文字）')
    p.add_argument('--no_play', action='store_true', help='合成但不播放')

    p.add_argument('--llm_exe', default=str(config.LLM_EXE))
    p.add_argument('--llm_model_path', default=str(config.LLM_MODEL))
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--max_context_len', type=int, default=4096)

    p.add_argument('--out_wav', default=str(config.REPLY_WAV))
    p.add_argument('--device', default=config.AUDIO_DEVICE)
    p.add_argument('--check', action='store_true', help='只检查文件是否齐全后退出')
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.check:
        missing = config.check()
        return EXIT_FAIL if missing else EXIT_OK
    if args.no_tts and args.no_play:
        parser.error('--no_tts 已经表示不播放，--no_play 只在不跳过 TTS 时有意义')

    total = time.time()
    text = args.text
    source = 'text' if args.text is not None else 'asr'

    # ---- ASR ----
    if source == 'asr':
        audio_path = args.audio_path or str(config.ASR_SAMPLE_AUDIO)
        t0 = time.time()
        log('ASR', '加载模型…')
        asr = load_asr()
        log('ASR', '识别 %s …' % audio_path)
        text = asr.transcribe(audio_path)
        log('ASR', '%.2fs -> %r' % (time.time() - t0, text))

    if not (text or '').strip():
        # 静音或识别不出字：不进 LLM，免得它对着空字符串编一段。
        # 这是“没有说清”，不是崩溃，所以和异常用不同的退出码。
        log('ASR' if source == 'asr' else 'ARGS', '没有可用的文字，结束')
        print('\n识别: （空）')
        return EXIT_NO_SPEECH

    # ---- LLM ----
    answer = text
    if not args.no_llm:
        t0 = time.time()
        llm = QwenPipe(args.llm_exe, args.llm_model_path,
                       args.max_new_tokens, args.max_context_len)
        try:
            log('LLM', '启动 llm_demo --pipe …')
            llm.start()
            prompt = PROMPT_TEMPLATE.format(text=text)
            log('LLM', '提问 %d 字' % len(prompt))
            try:
                answer = llm.ask(prompt)
            except RuntimeError as exc:
                log('LLM', '失败: %s' % exc)
                return EXIT_FAIL
            log('LLM', '%.2fs -> %s' % (time.time() - t0, answer))
        finally:
            llm.close()

    if not (answer or '').strip():
        log('LLM', '回答为空，结束')
        return EXIT_FAIL

    # ---- TTS ----
    if not args.no_tts:
        t0 = time.time()
        tts = Tts()
        try:
            seconds = tts.say(answer, args.out_wav)
        except Exception as exc:
            log('TTS', '合成/写文件失败：%s' % exc)
            return EXIT_FAIL
        log('TTS', '%.2fs -> %s（%.2f 秒音频）'
            % (time.time() - t0, args.out_wav, seconds))
        if not args.no_play:
            if not play(args.out_wav, args.device):
                return EXIT_FAIL

    log('TOTAL', '%.2fs' % (time.time() - total))
    print('\n识别: %s' % (text if source == 'asr' else '（未运行，用户直接输入）'))
    print('输入: %s' % text)
    print('回答: %s' % answer)
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
