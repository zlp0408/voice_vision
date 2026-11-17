"""语音助手管道的路径配置 —— 换机器/换目录时只改这一个文件。

板上的目录分工：
    /userdata/install/zipformer/             ASR：zipformer1.py + 三个 .rknn + tokens.txt
    /userdata/install/kws/                   唤醒词：KWS 的 3 个 .onnx + tokens.txt
    /userdata/install/demo_Linux_aarch64/    千问：llm_demo + .rkllm 模型
        └── tts/                             TTS：matcha 模型 + vocos 声码器
    <仓库根>/                                 本项目的代码（src/ cpp/ scripts/ tools/）

模型和二进制保持原位不动（总共 2.6 GB，搬动既慢又有写坏的风险），
代码集中在这个仓库里，靠这里的绝对路径指过去。

仓库布局（和上面这份代码一致，别随意改）：
    <仓库根>/src/config.py      ← 本文件
    <仓库根>/cpp/               ← llm_demo.cpp / vl_probe.cpp / lib/librkllmrt.so
    <仓库根>/cpp/build/         ← 编译产物（llm_demo、vl_probe）
"""
import os
from pathlib import Path

# --- 两个根目录 -------------------------------------------------------------
# SRC_ROOT 是本文件所在目录（src/），产物和缓存都放这里。
# REPO_ROOT 是仓库根，C++ 编译产物和运行库在它的 cpp/ 下。
SRC_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SRC_ROOT.parent

# 兼容旧名字：以前代码都在一个目录里，VOICE_ROOT 既是代码目录也是产物目录
VOICE_ROOT = SRC_ROOT

# --- 各组件安装位置 ---------------------------------------------------------
INSTALL_ROOT = Path('/userdata/install')

ASR_ROOT = INSTALL_ROOT / 'zipformer'
ASR_PYTHON_DIR = ASR_ROOT / 'python'
ASR_MODEL_DIR = ASR_ROOT / 'model'

QWEN_ROOT = INSTALL_ROOT / 'demo_Linux_aarch64'

# TTS 目录：默认假设模型解压到 <千问目录>/tts 下。
# 但 demo_Linux_aarch64 自带的 tts_say.py / bench_tts.py 是按
# 「模型和脚本平级」写的（BASE/ matcha-icefall-zh-baker），
# 所以如果当初是直接解压在千问目录里，这里也要认。
TTS_MODEL_NAME = 'matcha-icefall-zh-baker'
TTS_ROOT = next(
    (p for p in (QWEN_ROOT / 'tts', QWEN_ROOT)
     if (p / TTS_MODEL_NAME).is_dir()),
    QWEN_ROOT / 'tts')

# --- ASR 具体文件 -----------------------------------------------------------
ASR_ENCODER = ASR_MODEL_DIR / 'encoder.rknn'
ASR_DECODER = ASR_MODEL_DIR / 'decoder.rknn'
ASR_JOINER = ASR_MODEL_DIR / 'joiner.rknn'
ASR_TOKENS = ASR_MODEL_DIR / 'tokens.txt'
ASR_SAMPLE_AUDIO = ASR_MODEL_DIR / 'check.wav'

# --- 编译器产物位置 ---------------------------------------------------------
# C++ 编出来的东西在仓库的 cpp/ 下，不在 src/ 里。
CPP_ROOT = REPO_ROOT / 'cpp'

# --- 千问 -------------------------------------------------------------------
# llm_demo 是 --pipe 版，编译产物在仓库的 cpp/build/ 下。
# 板上如果已经有一份（不管叫 llm_demo 还是 llm_demo.new），用板上那份更省事。
LLM_EXE_BOARD = QWEN_ROOT / 'llm_demo.new'
LLM_EXE_BOARD_ALT = QWEN_ROOT / 'llm_demo'
LLM_EXE_REPO = CPP_ROOT / 'build' / 'llm_demo'
LLM_EXE = next(
    (p for p in (LLM_EXE_BOARD, LLM_EXE_BOARD_ALT, LLM_EXE_REPO) if p.exists()),
    LLM_EXE_REPO)

LLM_MODEL = QWEN_ROOT / 'qwen3-vl-2b-instruct_w8a8_rk3588.rkllm'

# librkllmrt.so 的查找顺序：板上千问目录的 lib/ → 仓库 cpp/lib/。
# 两者的版本都是 1.2.3；工厂里那份可能被系统 1.1.4 覆盖，所以子进程
# 一定要显式指定这个目录（见 asr_llm_tts.QwenPipe.start）。
LLM_LIB_DIR_BOARD = QWEN_ROOT / 'lib'
LLM_LIB_DIR_REPO = CPP_ROOT / 'lib'
LLM_LIB_DIR = (LLM_LIB_DIR_BOARD
               if (LLM_LIB_DIR_BOARD / 'librkllmrt.so').is_file()
               else LLM_LIB_DIR_REPO)

# --- TTS --------------------------------------------------------------------
TTS_MODEL_DIR = TTS_ROOT / TTS_MODEL_NAME
TTS_ACOUSTIC_MODEL = TTS_MODEL_DIR / 'model-steps-3.onnx'
TTS_VOCODER = TTS_ROOT / 'vocos-22khz-univ.onnx'
TTS_LEXICON = TTS_MODEL_DIR / 'lexicon.txt'
TTS_TOKENS = TTS_MODEL_DIR / 'tokens.txt'
TTS_RULE_FSTS = tuple(TTS_MODEL_DIR / name
                      for name in ('phone.fst', 'date.fst', 'number.fst'))

# --- 视觉（拍照问答）--------------------------------------------------------
# 视觉塔是独立的 .rknn，用 rknnlite 跑；它算出的特征交给 .rkllm 的多模态输入。
# 这几个数是实测出来的，不是文档抄的，改动前先读 vl_see.sh 顶部的说明。
VISION_RKNN = QWEN_ROOT / 'qwen3-vl-2b_vision_rk3588.rknn'
VISION_SIZE = 448           # 输入边长，必须是 448（模型 static shape）
VISION_TOKENS = 196         # 14 x 14，(448/14)/2 = 16，再除 spatial_merge
VISION_EMBED_LEN = 8192     # 4 个输出张量沿特征维交错：4 x 2048
VISION_LAYERS = 4           # 视觉塔输出的张量个数（deepstack 层）

# 输入值域必须是 0~255。归一化已经烧进 .rknn 里了，
# 外面再归一化一次会变成「双重归一化」，模型看到的就是纯黑。
VISION_NORM = 'raw'

# prompt 里的 <image> 由 rkllm 运行时展开成下面三个标记。
# 默认参数里这三个字段是空串，不显式设置的话模型会说「没有收到图像」。
IMG_START = '<|vision_start|>'
IMG_CONTENT = '<|image_pad|>'
IMG_END = '<|vision_end|>'

# 编译产物和中间文件
VL_PROBE = CPP_ROOT / 'build' / 'vl_probe'   # 由 vl_probe.cpp 编译
# 兼容：有人可能直接在 cpp/ 下 g++ -o vl_probe 编译
VL_PROBE_ALT = CPP_ROOT / 'vl_probe'

# 跑 vl_embed.py 用哪个解释器。
# 不能直接沿用 voice_chat.py 的 sys.executable：板上 rknnlite 装在
# rknn-toolkitlite2 那个 conda 环境里，而 ASR/TTS 用的是系统 python3。
# 两者不是同一个解释器，混用会报 ModuleNotFoundError: rknnlite。
VISION_PYTHON = 'python3'

# --- 输出与设备 -------------------------------------------------------------
OUTPUT_DIR = VOICE_ROOT / 'output'
REPLY_WAV = OUTPUT_DIR / 'reply.wav'
VISION_EMBED_BIN = OUTPUT_DIR / 'image_embed.bin'

# --- 摄像头 -----------------------------------------------------------------
# 实测链路（见 cam_capture.log）：
#   imx415 (i2c-7 0x1a) -> rockchip-csi2-dphy0 -> rockchip-mipi-csi2
#     -> rkisp1-vir0 mainpath -> /dev/video62
# /dev/video-camera0 是系统建好的软链，指向 video62，用它比写死 62 稳。
# 输出 NV12，ffmpeg 直接能转 JPEG，不需要 OpenCV。
CAMERA_DEVICE = '/dev/video-camera0'
CAMERA_WIDTH = 1920          # sensor 原生 3864x2192(4K有效区)，ISP 可缩放
CAMERA_HEIGHT = 1080
CAMERA_TIMEOUT = 15          # 秒。ISP 首次上电要配 3A，比后面每次慢
CAMERA_RETRIES = 2           # 第一帧偶尔是黑的，重试几次
CAMERA_BLACK_LUMA = 8.0      # Y 均值低于它当黑帧处理，重抓

SHOT_JPG = OUTPUT_DIR / 'shot.jpg'

# TTS 输出采样率。
#   ES8323 这边 MCLK 是跟着采样率走的：mclk = rate * 256（rk_multicodecs
#   的 mclk_fs 默认值），不是固定的 12.288 MHz。es8323_pcm_hw_params()
#   拿这个 mclk 去查 coeff_div[] 系数表，表里没有这一行就返回 -EINVAL，
#   aplay 报 'Unable to install hw params'。
#   matcha 原生输出 22050 -> 22050*256 = 5,644,800，表里恰好没有这一格。
#   48000*256 = 12,288,000 是表里的行，所以选 48000。
#   （44100*256 = 11,289,600 也在表里，能用；11025/88200/96000 不行。）
TTS_OUTPUT_RATE = 48000
AUDIO_DEVICE = 'plughw:3,0'      # card 3 = ES8388（实测可用；5 号已不存在）

# --- VAD 录音 ---------------------------------------------------------------
# sherpa-onnx 2.0.1 自带 VoiceActivityDetector，但模型文件要单独下（643 KB）：
#   curl -L -o models/silero_vad.onnx \
#     https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
# 下完核对大小，应该是 643854 字节（sha256
# 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6）。
# 仓库里 models/ 在根目录，不是 src/ 下。
VAD_MODEL = REPO_ROOT / 'models' / 'silero_vad.onnx'

# 语音概率超过它才算「在说话」。调高更抗噪、但小声说话会漏；
# 调低更灵敏、但风扇/键盘声容易误触发。0.5 是 silero 的默认值。
VAD_THRESHOLD = 0.5

# 停顿多久判定「说完了」。这个直接决定说完到停止的延迟：
# 0.5 秒够用户换气，又不会等太久。太小会把句中停顿当成句尾。
VAD_MIN_SILENCE = 0.5

# 短于这个时长的声音不算一句话（咳嗽、碰麦、椅子响）。
VAD_MIN_SPEECH = 0.25

# 开头等用户开口的上限；超时就提示「没听到」。
VAD_MAX_WAIT = 5.0

# 一句话最长录多久。sherpa 到点会强制切段，只保留前面这部分，
# 所以这是「一口气说不完」时的保护，不是正常路径。
VAD_MAX_TOTAL = 15.0

# --- 唤醒词（KWS）----------------------------------------------------------
# zipformer KWS，3.3 MB，跑在 CPU 上（不占 NPU，千问要用 NPU）。
# 建模单元是拼音（声母 + 韵母），所以词表是拼音而不是汉字。
# 模型来源：sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01
#
# 模型单独放在 /userdata/install/kws/，和 ASR 的 /userdata/install/zipformer/
# 平级 —— 两套模型互不相干，也不跟着本目录的代码一起搬。
KWS_DIR = INSTALL_ROOT / 'kws'
KWS_ENCODER = KWS_DIR / 'encoder.onnx'
KWS_DECODER = KWS_DIR / 'decoder.onnx'
KWS_JOINER = KWS_DIR / 'joiner.onnx'
KWS_TOKENS = KWS_DIR / 'tokens.txt'

# 唤醒词表是你要编辑的文件，所以允许放在仓库里（models/kws/keywords.txt）。
# 板上 /userdata/install/kws/keywords.txt 存在就用板上的，否则用仓库里的。
# 仓库自带的是 keywords.txt.example —— 复制成 keywords.txt 再改。
KWS_KEYWORDS_BOARD = KWS_DIR / 'keywords.txt'
KWS_KEYWORDS_REPO = REPO_ROOT / 'models' / 'kws' / 'keywords.txt'
KWS_KEYWORDS = (KWS_KEYWORDS_BOARD if KWS_KEYWORDS_BOARD.is_file()
                else KWS_KEYWORDS_REPO)

KWS_SAMPLE_RATE = 16000

# 触发阈值。越大越难触发、误报越少；越小越灵敏、越容易被电视/聊天带响。
# 0.25 是 sherpa 的默认值，实测这个模型在 0.25~0.35 之间比较好用。
KWS_THRESHOLD = 0.25

# 每个唤醒词的加权分。加大它，唤醒词在 beam search 里更容易活下来，
# 代价是别的词也更容易被误认成唤醒词。1.0 是默认。
KWS_SCORE = 1.0

# 解码时保留的候选路径数。唤醒词之间如果有重叠音节，需要调大。
KWS_MAX_ACTIVE_PATHS = 4

# 唤醒词末尾要求几个 blank 才算命中。两个唤醒词共享前缀时调大
# （比如「你好小智」和「你好小美」），否则可能只匹配到前半截。
KWS_TRAILING_BLANKS = 1

# 命中后多久内不再响应，避免一句话触发两次。
KWS_COOLDOWN = 1.0

# --- 事实注入（时间 / 天气）-------------------------------------------------
# 千问是本地模型，不知道当前时间，也上不了网。问它「现在几点」它可能
# 编一个看着合理的答案，问天气更是纯胡说。facts.py 在 prompt 前面塞一段
# 真实数据，让它照着说 —— 不改模型，只改输入。
FACT_TIME = True
FACT_WEATHER = True

# 天气位置。默认北京，按你所在地改。
# 经纬度在 OpenStreetMap 或任意地图上右键就能拿到，小数点后 4 位够用。
WEATHER_CITY = '北京'
WEATHER_LAT = 39.9042
WEATHER_LON = 116.4074

# 国内天气源的城市编码（和风/searchcode 那套 9 位码）。
# 这个源比 open-meteo 快 20 倍（50~90ms vs 1.4~4.7s），而且不走 TLS，
# 所以是国内网络下的首选；经纬度那组只在它失败时才用。
# 常用城市：
#   北京 101010100   上海 101020100   广州 101280101   深圳 101280601
#   杭州 101210101   南京 101190101   成都 101270101   武汉 101200101
#   西安 101110101   天津 101030100   重庆 101040100   苏州 101190401
# 其它城市搜「城市名 + 天气代码 101」就能查到。
WEATHER_CITY_CODE = '101010100'

# 天气缓存的寿命。每次问都去请求的话，一句话要等 1~3 秒，
# 而且接口有限流。10 分钟内复用上次结果，天气本来也不会秒变。
WEATHER_CACHE_SEC = 600

# 单次请求超时。板子的网络可能很慢，但这个值不能大 ——
# 它直接加在用户说完话到开始回答的延迟上。
# 实测：TLS 握手约 1.1s，总耗时 1.4~4.7s 波动（看链路），
# 所以 3 秒经常不够，第一次超时后会自动按 WEATHER_RETRY_MULT 放宽再试。
WEATHER_TIMEOUT = 3.0
WEATHER_RETRY_MULT = 3.0

# 启动后在后台预取一次天气。
# IPv6 黑洞 / 慢 DNS 这类问题会让第一次请求花 8~17 秒，
# 与其优化请求本身，不如在用户还没问的时候先取好 —— 之后整段对话
# 都命中 10 分钟的缓存，问天气是瞬时的。
WEATHER_PREFETCH = True


def check(verbose=True):
    """检查所有必需文件是否存在，返回缺失列表。"""
    required = {
        'ASR encoder': ASR_ENCODER,
        'ASR decoder': ASR_DECODER,
        'ASR joiner': ASR_JOINER,
        'ASR tokens': ASR_TOKENS,
        'ASR module': ASR_PYTHON_DIR / 'zipformer1.py',
        'ASR sample': ASR_SAMPLE_AUDIO,
        'LLM executable': LLM_EXE,
        'LLM model': LLM_MODEL,
        'LLM library': LLM_LIB_DIR / 'librkllmrt.so',
        'TTS acoustic': TTS_ACOUSTIC_MODEL,
        'TTS vocoder': TTS_VOCODER,
        'TTS lexicon': TTS_LEXICON,
        'TTS tokens': TTS_TOKENS,
        'VAD model': VAD_MODEL,
        'Vision model': VISION_RKNN,
        'Camera': CAMERA_DEVICE,
        'KWS encoder': KWS_ENCODER,
        'KWS decoder': KWS_DECODER,
        'KWS joiner': KWS_JOINER,
        'KWS tokens': KWS_TOKENS,
        'KWS keywords': KWS_KEYWORDS,
    }
    # 三个 rule fst 缺一个都会让 TTS 构造失败（但报错很难认），逐个列出来。
    for fst in TTS_RULE_FSTS:
        required['TTS %s' % fst.name] = fst

    # vl_probe 可能在 cpp/build/ 也可能直接在 cpp/ 下，两处都认。
    # 都没有时**必须报缺失** —— 少了它拍照问答那一支跑不起来。
    if VL_PROBE.exists():
        required['VL probe'] = VL_PROBE
    elif VL_PROBE_ALT.exists():
        required['VL probe'] = VL_PROBE_ALT
    else:
        required['VL probe'] = VL_PROBE     # 报首选路径，提示去编译

    missing = []
    for label, path in required.items():
        if not Path(path).exists():
            missing.append((label, str(path)))
        elif verbose:
            size = Path(path).stat().st_size / 1048576
            print('  %-15s %8.1f MB  %s' % (label, size, path))
    if missing:
        print('\n缺少以下文件：')
        for label, path in missing:
            print('  %-15s %s' % (label, path))
    # 文件在、但没有执行位——传文件时很容易丢，报错却是
    # PermissionError，不容易联想到 chmod。
    if LLM_EXE.exists() and not os.access(str(LLM_EXE), os.X_OK):
        print('\n注意：llm_demo 没有执行权限，先跑 chmod +x %s' % LLM_EXE)
    probe = VL_PROBE if VL_PROBE.exists() else VL_PROBE_ALT
    if probe.exists() and not os.access(str(probe), os.X_OK):
        print('注意：vl_probe 没有执行权限，先跑 chmod +x %s' % probe)
    return missing


if __name__ == '__main__':
    print('代码目录: %s' % SRC_ROOT)
    print('仓库根目录: %s' % REPO_ROOT)
    print()
    missing = check()
    if not missing:
        print('\n全部就绪。')
    raise SystemExit(1 if missing else 0)
