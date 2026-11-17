#!/usr/bin/env python3
"""常驻语音对话：说一句，它答一句。说到「拍照」就先拍一张再回答。

用法：
    python3 voice_chat.py                 # 按回车开始，说完自动停（VAD）
    python3 voice_chat.py --wake          # 说唤醒词开始，不用按回车
    python3 voice_chat.py --fixed 5       # 不用 VAD，退回固定录 5 秒
    python3 voice_chat.py --text          # 不录音，从键盘输入一句话
    python3 voice_chat.py --no_vision     # 关掉拍照分支（只走纯文本）

默认走 VAD：开始听之后你一开口就录，说完停顿 0.5 秒自动停，
只把真正说话的那一段交给 ASR。这样你说 3 秒就只识别 3 秒，
而不是每次都干等 5 秒。

--wake 把「按回车」换成「说唤醒词」。唤醒词跑在 CPU 上（3.3 MB 的
zipformer KWS），不占 NPU，千问要用 NPU。

第一次启动要加载四样东西（KWS 忽略不计、ASR ~3s、千问 ~6s、TTS ~3.4s），
之后每轮只有推理时间。输入 exit 退出。

为什么不做回声消除：
    录音和放音不同时进行，喇叭的声音不会被录进去，天然没有回声。
"""
import argparse
import sys
import time

import config
from asr_llm_tts import (EXIT_OK, QwenPipe, Tts, load_asr, log,
                         play, PROMPT_TEMPLATE)
from vad_recorder import VadRecorder, record_fixed
from kws import WakeWord, load_keywords

import camera
import facts
import vision

NO_SPEECH_REPLY = '没有听清，请再说一次。'
PHOTO_FAIL_REPLY = '摄像头没有拍到照片，请稍后再试。'
VISION_FAIL_REPLY = '我看不清这张照片，请再说一次。'


def say_and_play(tts, text, reply_path, device):
    """合成并播放；失败只记日志，不中断整场对话。

    Tts.say 现在会在写 wav 失败时抛异常（以前是静默留下上一轮的
    reply.wav，结果喇叭里放的是上一句的回答）。单独成函数是为了让
    「没听清」和「正常回答」两条路径共用同一套容错。
    """
    t = time.time()
    try:
        seconds = tts.say(text, reply_path)
    except Exception as exc:
        log('TTS', '合成失败：%s' % exc)
        return False
    log('TTS', '%.2fs -> %.2f 秒音频' % (time.time() - t, seconds))
    play(reply_path, device)
    return True


def answer_with_photo(llm, text, reply_path, tts, device):
    """拍照 -> 视觉塔 -> 千问，结果直接念出来。

    NPU 内存只有一份，两个 rkllm 进程不能同时活着。
    常驻的 llm_demo 已经占着 1.6 GB，vl_probe 再去申请同样的量就报：
        failed to allocate handle, ret: -1, errno: 14, errstr: Bad address
        failed to malloc npu memory, size: 1720451072
    所以看图前先 close()，看完再 start() 拉回来（约 2.7 秒，
    模型还在 page cache 里，比冷启动快得多）。

    这个函数不抛异常：它挂在语音主循环里，抛出去会让整场对话结束。
    """
    t0 = time.time()
    log('CAM', '拍照…')
    shot = camera.shoot()
    if shot is None:
        log('CAM', '没拍到')
        say_and_play(tts, PHOTO_FAIL_REPLY, reply_path, device)
        return
    log('CAM', '%.2fs -> %s' % (time.time() - t0, shot))

    # 「拍照 这是什么」-> 「这是什么」；只说「拍照」-> 用默认问题
    q = vision.question_from(text)
    log('VIS', '问题: %s' % q)

    # 腾出 NPU 内存给 vl_probe。放在拍照之后：拍不到就不用白关一次千问。
    llm.close()
    answer, err, secs = None, None, 0.0
    try:
        t = time.time()
        answer, err = vision.ask(shot, q, verbose=False)
        secs = time.time() - t
    except Exception as exc:
        # vision.ask 自己会把常见错误变成 (None, 说明)，
        # 这里兜的是意料之外的（磁盘满、权限、解释器崩了）。
        err = '视觉链路异常：%s' % exc
    finally:
        # 无论看不看得成，都要把千问拉回来，否则下一句文本问答就没有后端了。
        # 这里失败也不致命：llm.ask 那条路径会再试一次。
        try:
            llm.start()
            log('LLM', '已重新就绪')
        except Exception as exc:
            log('LLM', '重启失败：%s（下一句文本问答会再试）' % exc)

    if err:
        log('VIS', '失败：%s' % err)
        say_and_play(tts, VISION_FAIL_REPLY, reply_path, device)
        return
    log('VIS', '%.2fs -> %s' % (secs, answer))
    say_and_play(tts, answer, reply_path, device)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fixed', type=float, default=None, metavar='SECONDS',
                        help='不用 VAD，录固定秒数（VAD 调不通时的退路）')
    parser.add_argument('--device', default=config.AUDIO_DEVICE)
    parser.add_argument('--text', action='store_true',
                        help='不录音，改为从键盘读一句话（没有麦克风时用）')
    parser.add_argument('--no_vision', action='store_true',
                        help='关掉拍照分支，只做纯文本问答')
    parser.add_argument('--wake', action='store_true',
                        help='唤醒词模式：不用按回车，说唤醒词就开始录音')
    parser.add_argument('--wake_threshold', type=float, default=None,
                        help='唤醒词触发阈值，越大越难触发（默认取 config）')
    parser.add_argument('--max_new_tokens', type=int, default=512)
    parser.add_argument('--max_context_len', type=int, default=4096)
    args = parser.parse_args()

    if args.fixed is not None and args.fixed <= 0:
        parser.error('--fixed 必须大于 0')
    if args.wake and args.text:
        parser.error('--wake 和 --text 不能同时用'
                     '（一个要麦克风，一个不要）')
    if args.wake and args.fixed is not None:
        parser.error('--wake 需要 VAD 来切句子，不能和 --fixed 一起用')

    work = config.OUTPUT_DIR
    work.mkdir(parents=True, exist_ok=True)
    record_path = work / 'input.wav'
    reply_path = work / 'reply.wav'

    # 摄像头不在不代表整个程序不能跑：只把拍照分支关掉，
    # 纯文本问答照常工作。用日志说清楚为什么，别让人猜。
    vision_ok = not args.no_vision
    if vision_ok and not camera.available():
        log('INIT', '摄像头不可用（%s），拍照分支关闭' % config.CAMERA_DEVICE)
        vision_ok = False
    elif vision_ok:
        log('INIT', '摄像头就绪（%s）' % config.CAMERA_DEVICE)

    # ---- 录音器就绪 ----
    recorder = None
    if not args.text and args.fixed is None:
        t0 = time.time()
        recorder = VadRecorder(device=args.device)
        if recorder.available():
            log('INIT', 'VAD 就绪（%.2fs）' % (time.time() - t0))
        else:
            log('INIT', 'VAD 不可用（%s），退回固定 5 秒录音' % recorder.error)
            recorder = None

    # ---- 唤醒词就绪 ----
    # 唤醒词是可选的前置：模型不在就退回「按回车开始」，不影响其他功能。
    wake = None
    if args.wake:
        t0 = time.time()
        wake = WakeWord(device=args.device, threshold=args.wake_threshold)
        if not wake.available():
            log('INIT', '唤醒词不可用（%s），退回按回车模式' % wake.error)
            wake = None
        else:
            _, words = load_keywords(config.KWS_KEYWORDS)
            log('INIT', '唤醒词就绪（%.2fs）：%s'
                % (time.time() - t0, '、'.join(words) or '（空表）'))
            problems = getattr(wake, '_keywords_problems', None)
            if problems:
                log('INIT', '词表里有 %d 行被跳过：%s'
                    % (len(problems), '；'.join(problems)))
            if recorder is None:
                # 唤醒后还得靠 VAD 切句子，两个必须都可用
                log('INIT', '唤醒词模式需要 VAD，但 VAD 不可用，退回按回车模式')
                wake = None

    # ---- 一次性加载 ----
    t0 = time.time()
    log('INIT', '加载 ASR…')
    asr = load_asr()
    log('INIT', 'ASR 就绪（%.1fs）' % (time.time() - t0))

    t0 = time.time()
    log('INIT', '加载 TTS…')
    tts = Tts()
    log('INIT', 'TTS 就绪（%.1fs）' % (time.time() - t0))

    t0 = time.time()
    log('INIT', '启动千问…')
    llm = QwenPipe(max_new_tokens=args.max_new_tokens,
                   max_context_len=args.max_context_len)
    try:
        llm.start()
    except Exception as exc:
        log('INIT', '千问启动失败：%s' % exc)
        return 1
    log('INIT', '千问就绪（%.1fs）' % (time.time() - t0))

    # 后台预取天气：跑在守护线程里，不阻塞启动，失败也不影响任何功能。
    # 这样用户第一次问天气时大概率直接命中缓存，省掉 8~17 秒的首次延迟。
    facts.prefetch_async()

    print()
    if args.text:
        print('输入一句话后按回车；输入 exit 退出。')
    elif wake is not None:
        print('说出唤醒词开始对话；输入 exit 退出。')
    elif recorder is not None:
        print('按回车开始说话，说完自动停止；输入 exit 退出。')
    else:
        print('按回车开始录音（%.0f 秒），输入 exit 退出。' % (args.fixed or 5))
    if vision_ok:
        print('说「拍照」或「看看这是什么」会先拍一张再回答。')
    print('-' * 60)

    try:
        while True:
            # ---- 等触发 ----
            # 唤醒词模式：说唤醒词就直接开始录，不按回车。
            # 非唤醒词模式：仍然靠回车，保持原来的手感和调试便利。
            if wake is not None:
                print('（等待唤醒词…）', flush=True)
                wake_word, secs = wake.await_wakeup()
                if wake_word is None:
                    if wake.error:
                        # 麦克风被抢/设备消失：报出来并退回按回车模式，
                        # 否则会在这里静默死循环。
                        log('KWS', '监听中断（%s），退回按回车模式' % wake.error)
                        wake = None
                    continue
                log('KWS', '唤醒：%s（%.1fs）' % (wake_word, secs))
                # 消抖：唤醒词本身也被录进去的话，VAD 会立刻切出一段。
                # 等一下让这段声音过去，再开始正式录音。
                time.sleep(float(getattr(config, 'KWS_COOLDOWN', 1.0)))
            else:
                try:
                    line = input('> ').strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if line.lower() in ('exit', 'quit', 'q'):
                    break

            started = time.time()

            # ---- 取输入 ----
            if args.text:
                text = line
                if not text:
                    continue
            else:
                seconds = args.fixed or 5.0   # 只有固定时长路径会用到
                t = time.time()
                if recorder is not None:
                    res = recorder.record(
                        record_path,
                        on_speech=lambda: log('REC', '听到人声，录音中…'))
                    if res.ok:
                        log('REC', '%.2f 秒音频（耗时 %.2fs）'
                            % (res.seconds, time.time() - t))
                    elif res.reason in ('no_speech', 'too_short'):
                        # 没听到人声，或者只听到一个响动（碰麦、咳嗽）。
                        # 两种情况对用户来说都是「它没理我」，用同一句话回应。
                        log('REC', '没听到有效语音（%s）' % res.reason)
                        say_and_play(tts, NO_SPEECH_REPLY, reply_path, args.device)
                        continue
                    elif res.reason == 'no_vad':
                        # 启动时能用、录的时候不行了（模型被移走？）。
                        # 不要每轮都失败，直接退到固定时长。
                        log('REC', 'VAD 失效（%s），改用固定 %.0f 秒录音'
                            % (res.detail, seconds))
                        recorder = None
                    else:
                        log('REC', '录音失败：%s %s' % (res.reason, res.detail))
                        continue

                if recorder is None:
                    log('REC', '录音 %.0f 秒…' % seconds)
                    if not record_fixed(seconds, record_path, args.device):
                        log('REC', 'arecord 失败')
                        continue

                t = time.time()
                text = asr.transcribe(record_path)
                log('ASR', '%.2fs -> %r' % (time.time() - t, text))

            if not (text or '').strip():
                log('ASR', '没有识别到文字')
                say_and_play(tts, NO_SPEECH_REPLY, reply_path, args.device)
                continue

            # ---- 拍照分支 ----
            # 问句里带「拍照」「看看」「这是什么」时先拍一张，再让千问看图回答。
            # 走这条路径时不经过 QwenPipe —— 看图用的是 vl_probe，是另一个
            # 进程（它带自己的多模态输入），两套不能混。
            if vision_ok and vision.want_photo(text):
                answer_with_photo(llm, text, reply_path, tts, args.device)
                log('ROUND', '%.2fs' % (time.time() - started))
                print()
                continue

            # ---- 千问 ----
            # 时间和天气先取真实数据塞进 prompt。千问本地跑，查不到这些，
            # 不给它数据它就会编。不需要注入时 facts.build() 返回空串。
            t = time.time()
            prefix = facts.build(text)
            if prefix:
                log('FACT', '注入 %d 字：%s'
                    % (len(prefix), prefix.splitlines()[1]
                       if len(prefix.splitlines()) > 1 else ''))
            try:
                answer = llm.ask(prefix + PROMPT_TEMPLATE.format(text=text))
            except RuntimeError as exc:
                log('LLM', '失败：%s' % exc)
                # 子进程已经不可用，重建一个，别让整场对话结束
                llm.close()
                try:
                    llm.start()
                    log('LLM', '已重启千问')
                except Exception as exc2:
                    log('LLM', '重启失败：%s' % exc2)
                    break
                continue
            log('LLM', '%.2fs -> %s' % (time.time() - t, answer))

            if not (answer or '').strip():
                log('LLM', '回答为空')
                continue

            # ---- TTS + 播放 ----
            say_and_play(tts, answer, reply_path, args.device)

            log('ROUND', '%.2fs' % (time.time() - started))
            print()
    finally:
        llm.close()
        if wake is not None:
            wake.close()          # 删掉 /tmp 下的临时词表

    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
