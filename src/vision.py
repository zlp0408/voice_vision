#!/usr/bin/env python3
"""拍照问答：图片 -> 视觉塔 -> 千问 -> 文字答案。

这是 vl_see.sh 的 Python 版，供 voice_chat.py 直接调用。
链路和 vl_see.sh 完全一样，参数全部取 config.py：

    camera.py 拍图 --(vl_embed.py)--> image_embed.bin --(vl_probe)--> 答案

为什么不在本进程里直接调 rknnlite / rkllm：
    rkllm 没有 aarch64 的 Python 包，vl_probe 是唯一的入口；
    而视觉塔要在另一个解释器里跑才不和 ASR 的 librknnrt 抢上下文。
    所以两个步骤都走子进程 —— 和已经验证通过的 vl_see.sh 一致。

用法：
    python3 vision.py 照片.jpg "这是什么"
    python3 vision.py 照片.jpg          # 默认问题
"""
import argparse
import os
import re
import subprocess
import sys

try:
    import config
except ImportError:
    sys.exit('找不到 config.py，请在本目录下运行')

# 强触发：明确提到拍照或相机，不用再判断上下文。
PHOTO_STRONG = (
    '拍照', '拍一张', '拍个照', '拍张', '拍一下', '照相', '相机', '摄像头',
)

# 「看」类动词。单独出现说明不了什么（「看一下时间」「看看天气」都会命中），
# 必须再带上指代眼前东西的词才算要看摄像头。
SEE_WORDS = ('看', '瞧', '识别', '是什么', '是谁')

# 指代词：说话人指的是眼前能看到的东西。
DEICTIC = ('这', '那', '它', '前面', '后面', '左边', '右边', '上面', '下面')

# 说这些话的时候，问题就是这个意思，不需要再补一句。
DEFAULT_QUESTION = '请描述这张图片的内容。'

# 开头这些客套词和触发词去掉之后，剩下的才是真正的提问。
# 只说 "帮我拍张照" 时剩不下什么东西，就用默认问题。
_LEADING = re.compile(
    r'^(请|帮我|给我|麻烦)?'
    r'(摄像头|相机|拍照|拍一张|拍个照|拍张照|拍张|拍一下|照相|'
    r'看看|看一下|看一眼|瞧一瞧)+')

# 子进程统一超时。视觉塔约 2s，千问冷加载约 6s，生成几秒 —— 120s 很宽了。
EMBED_TIMEOUT = 60
PROBE_TIMEOUT = 120


def want_photo(text):
    """这句话是不是在让摄像头拍照。

    「看」这个动词太泛：「看一下时间」「看看天气」都不是要看摄像头。
    所以要求它和指代词同时出现 —— 「看看这是什么」才成立。
    """
    if not text:
        return False
    if any(t in text for t in PHOTO_STRONG):
        return True
    return (any(d in text for d in DEICTIC)
            and any(w in text for w in SEE_WORDS))


def question_from(text):
    """从「拍照 这是什么」里剥出真正的问题。

    剥完只剩一两个字（"帮我拍张照" 剥完只剩 "照"）说明整句就是
    「拍照」的意思，没有额外问题，用默认的。
    """
    if not text:
        return DEFAULT_QUESTION
    s = _LEADING.sub('', text.strip())
    s = s.strip('，,。.、 ')
    return s if len(s) >= 2 else DEFAULT_QUESTION


def _run(cmd, timeout, env=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None
    except FileNotFoundError as e:
        raise RuntimeError('找不到命令: %s' % e.filename)


def make_embed(image_path, embed_path=None):
    """图片 -> image_embed.bin。返回 (路径, 出错说明)。"""
    embed_path = str(embed_path or config.VISION_EMBED_BIN)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vl_embed.py')
    if not os.path.isfile(script):
        return None, 'vl_embed.py 不在 %s' % script
    # 解释器不一定是当前这个：rknnlite 装在 rknn-toolkitlite2 环境里，
    # 而 voice_chat.py 跑在系统 python3 上。用 sys.executable 会
    # ModuleNotFoundError: rknnlite。
    py = str(getattr(config, 'VISION_PYTHON', 'python3'))
    try:
        p = _run([py, script, str(image_path), '--out', embed_path],
                 EMBED_TIMEOUT)
    except RuntimeError as exc:
        # 解释器本身不存在（config.VISION_PYTHON 写错 / conda 环境没建）
        return None, str(exc)
    if p is None:
        return None, '视觉塔超时（%ds）' % EMBED_TIMEOUT
    # vl_embed.py 把进度打在 stdout，失败原因打在 stderr
    if p.returncode != 0:
        return None, 'vl_embed.py 失败（rc=%d）：%s' % (
            p.returncode, (p.stderr or p.stdout).strip()[-400:])
    if not os.path.isfile(embed_path):
        return None, '没有产出 %s' % embed_path
    return embed_path, None


def _extract_answer(stdout):
    """从 vl_probe 的混合输出里抠出回答正文。

    vl_probe 的输出顺序是固定的：
        ... rkllm_init 成功
        ... 读入 N / N 个 float32
        --- 发送多模态输入 ---        <- 正文从这行之后开始
        <模型回答>
        --- 结果 ---                  <- 正文到这行之前结束

    用前缀过滤不行：正文本身可能以 I/W/D 开头，会被误杀；
    而这两行固定标记不会出现在正常回答里。
    """
    if 'rkllm_init 成功' not in stdout:
        return None
    # 以 "发送多模态输入" 为界，前面是诊断，后面是回答
    if '--- 发送多模态输入 ---' not in stdout:
        return None
    body = stdout.split('--- 发送多模态输入 ---', 1)[1]
    body = body.split('--- 结果 ---', 1)[0]
    keep = []
    for line in body.splitlines():
        s = line.strip()
        if not s:
            continue
        # 运行时日志和正文共用一个 stdout，必须滤掉，否则 TTS 会把它们念出来
        if len(s) >= 2 and s[0] in 'IWED' and s[1] == ' ' and 'rkllm:' in s:
            continue
        keep.append(s)
    return '\n'.join(keep).strip()


def ask(image_path, question=None, verbose=False):
    """图片 + 问题 -> 答案文字。失败返回 (None, 原因)。"""
    if not os.path.isfile(str(image_path)):
        return None, '图片不存在: %s' % image_path

    q = question or DEFAULT_QUESTION

    if verbose:
        print('[VIS] 算特征…', flush=True)
    embed, err = make_embed(image_path)
    if err:
        return None, err

    if verbose:
        print('[VIS] 千问看图…', flush=True)

    probe = config.VL_PROBE if config.VL_PROBE.exists() else config.VL_PROBE_ALT
    cmd = [str(probe), str(config.LLM_MODEL),
           '1', str(config.VISION_TOKENS), str(config.VISION_EMBED_LEN),
           str(config.VISION_SIZE), str(config.VISION_SIZE),
           str(embed),
           '--img-start', config.IMG_START,
           '--img-content', config.IMG_CONTENT,
           '--img-end', config.IMG_END,
           '--prompt', '<image>\n' + q]

    # 和 vl_see.sh 一样：子进程必须拿到 1.2.3 版的 librkllmrt，
    # 系统 /usr/lib 那份是 1.1.4，读不了这个模型。
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = str(config.LLM_LIB_DIR)

    try:
        p = _run(cmd, PROBE_TIMEOUT, env=env)
    except RuntimeError as exc:
        return None, str(exc)
    if p is None:
        return None, 'vl_probe 超时（%ds）' % PROBE_TIMEOUT
    out = (p.stdout or '') + (p.stderr or '')
    if p.returncode != 0:
        # vl_probe 的返回码：0 正常，2 模型拒绝，1 初始化失败
        return None, 'vl_probe 失败（rc=%d）：%s' % (
            p.returncode, out.strip()[-400:])

    answer = _extract_answer(out)
    if not answer:
        return None, 'vl_probe 没有给出回答：%s' % out.strip()[-400:]
    return answer, None


def main():
    ap = argparse.ArgumentParser(description='图片 -> 千问 -> 文字答案')
    ap.add_argument('image')
    ap.add_argument('question', nargs='?', default=None)
    ap.add_argument('--verbose', '-v', action='store_true')
    args = ap.parse_args()

    ans, err = ask(args.image, args.question, verbose=args.verbose)
    if err:
        print('失败: %s' % err, file=sys.stderr)
        return 1
    print(ans)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
