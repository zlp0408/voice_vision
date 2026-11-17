#!/usr/bin/env python3
"""给千问补上它本来查不到的事实：时间和天气。

千问是本地模型，不知道现在几点，也上不了网。但「现在几点」「今天天气
怎么样」在日常对话里占比不低，直接问它只会编一个看着合理的答案 ——
时间还能编对个大概，天气纯属胡说。

做法是「事实注入」，不是微调：
    用户问题 -> 判断意图 -> 取真实数据 -> 拼在 prompt 前面 -> 千问照着实话说

这样模型本身不用动，数据源换了也只改这一个文件。

时间不需要网络。天气需要，所以：
  - 板子没网 / 接口挂了 -> 明确告诉模型「查不到」，让它如实回，不要编
  - 有网 -> 真实数据，缓存 10 分钟，避免每句话都去请求

用法：
    python3 facts.py              # 自检：当前时间 + 天气能不能取到
    python3 facts.py 今天天气怎么样   # 模拟一句话，看会注入什么
"""
import json
import os
import queue
import socket
import sys
import threading
import time
import urllib.request

import config

# ---- 意图识别 --------------------------------------------------------------
# 只做子串匹配，因为 ASR 输出没有标点，正则反而更难写对。
# 这些词太泛，单独出现不算（"热" 可能是 "热牛奶"）：
#   冷 / 热 / 温度 —— 必须和「今天」「现在」「外面」之类一起出现
TIME_WORDS = (
    '几点', '现在时间', '当前时间', '什么时候', '几号', '日期',
    '星期几', '礼拜几', '今天几', '现在是几',
)
WEATHER_WORDS = (
    '天气', '下雨', '下雪', '气温', '带伞', '穿什么', '冷不冷', '热不热',
    '外面冷', '外面热', '紫外线', '雾霾', '空气质量',
)

# ---- 天气代码 -> 中文（open-meteo 用 WMO 标准）------------------------------
WMO = {
    0: '晴', 1: '晴间多云', 2: '多云', 3: '阴',
    45: '有雾', 48: '雾凇',
    51: '小毛毛雨', 53: '毛毛雨', 55: '大毛毛雨',
    56: '冻毛毛雨', 57: '强冻毛毛雨',
    61: '小雨', 63: '中雨', 65: '大雨',
    66: '冻雨', 67: '强冻雨',
    71: '小雪', 73: '中雪', 75: '大雪', 77: '米雪',
    80: '小阵雨', 81: '阵雨', 82: '强阵雨',
    85: '小阵雪', 86: '大阵雪',
    95: '雷阵雨', 96: '雷阵雨伴小冰雹', 99: '雷阵雨伴大冰雹',
}

WEEKDAYS = ('星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日')


# ---- 时间 ------------------------------------------------------------------
def now_text():
    """'2026年11月13日 星期四 22:45'"""
    t = time.localtime()
    return '%d年%d月%d日 %s %02d:%02d' % (
        t.tm_year, t.tm_mon, t.tm_mday,
        WEEKDAYS[t.tm_wday], t.tm_hour, t.tm_min)


def wants_time(text):
    return any(w in text for w in TIME_WORDS)


# ---- 天气 ------------------------------------------------------------------
_cache = {'at': 0.0, 'text': None, 'src': None}

_prefetch_thread = None


def wants_weather(text):
    return any(w in text for w in WEATHER_WORDS)


def _resolve_ipv4(host, port):
    """解析出所有 IPv4 地址。

    走 fastdns（自己发 DNS 报文并发问公共服务器），不走系统的
    getaddrinfo —— 板子上那个解析器稳定卡 8 秒（见 fastdns.py 顶部说明），
    而链路本身只要 0.1 秒。fastdns 内部有 30 分钟缓存。
    """
    try:
        import fastdns
    except ImportError:
        # fastdns.py 没传上去时退回系统解析器，慢但能用
        infos = socket.getaddrinfo(host, port, socket.AF_INET,
                                   socket.SOCK_STREAM)
        ips = []
        for info in infos:
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
        if not ips:
            raise OSError('没有 IPv4 地址: %s' % host)
        return ips

    return fastdns.resolve_ipv4(host)


def _get(url, timeout):
    """GET 一个 http:// 地址，绕开代理 + 只用 IPv4，返回响应体 bytes。

    为什么不用 urllib.request.urlopen：

    1. IPv6 回落 —— 这是本次「国内源也要 8 秒」的原因。
       t.weather.itboy.net 同时有 A 和 AAAA 记录：
           A     117.148.177.194
           AAAA  2409:8c28:801:221:ea61:1fff:fe14:de54
       getaddrinfo 按 RFC 6724 会优先返回 IPv6。板子如果开了 IPv6 但
       实际不通（很多镜像默认开，没有可用路由），SYN 发出去没有任何
       回应 —— 不是拒绝，是静默丢弃，所以要挂满重传超时才回退到 IPv4。
       Linux 默认 tcp_syn_retries=6，一次完整回落是 1+2+4+8+16+32 ≈ 127 秒，
       但被 Python 的 timeout 提前截断，所以表现为「有时 8 秒，有时 17 秒」
       这种和网速无关的随机值。

    2. 代理 —— 环境里有 http_proxy 时，urlopen 会把**所有**请求
       （包括国内地址）都送进代理，多一跳就多几秒。

    直接用 http.client + 只解析 IPv4，两个问题都绕开。不替换全局的
    socket.getaddrinfo，多线程下也不会互相干扰。

    调用方传的是完整 URL；这里只处理 http://（本模块的国内源）。
    """
    import http.client
    from urllib.parse import urlsplit

    u = urlsplit(url)
    host = u.hostname
    port = u.port or 80
    path = u.path or '/'
    if u.query:
        path += '?' + u.query

    # 只取 IPv4。没有 A 记录会抛 socket.gaierror，由调用方捕获。
    # CDN 会有多个 A 记录，挨个试 —— 第一个不通不代表全都不通。
    ips = _resolve_ipv4(host, port)

    last = None
    for ip in ips:
        conn = http.client.HTTPConnection(ip, port, timeout=timeout)
        try:
            # Host 头必须是原域名，不能是 IP —— 否则 CDN 找不到站点。
            # 证书和 SNI 都不涉及（这里是明文 HTTP）。
            conn.request('GET', path,
                         headers={'Host': host,
                                  'User-Agent': 'Mozilla/5.0',
                                  'Accept': 'application/json',
                                  'Connection': 'close'})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise ValueError('HTTP %d %s（%s）'
                                 % (resp.status, resp.reason, ip))
            return body
        except Exception as exc:
            last = '%s: %s' % (ip, exc)
        finally:
            conn.close()

    raise OSError(last or '没有可用的 IPv4 地址（%s）' % host)


def _fetch_itboy(city_code, timeout):
    """中国天气网镜像（t.weather.itboy.net），国内 CDN，明文 HTTP。

    为什么把它放第一位：
        open-meteo 的服务器在境外（OVH 美国节点），TLS 握手动辄 1 秒以上，
        而且国内到某些境外 IP 的握手会被中途 RST —— 表现为「ping 通、
        HTTPS 超时或直接断」。
        这个接口走国内又拍云 CDN，没有 TLS 握手的问题。

    城市码是 searchcode 那套：北京 101010100、上海 101020100、
    广州 101280101、深圳 101280601。完整表见 config 里。
    """
    url = 'http://t.weather.itboy.net/api/weather/city/%s' % city_code
    # 加 UA：有些 CDN 对空 UA 会返回 403
    data = json.loads(_get(url, timeout).decode('utf-8'))

    if int(data.get('status') or 0) != 200:
        raise ValueError('status=%s %s'
                         % (data.get('status'), data.get('message')))
    d = data.get('data') or {}
    if 'wendu' not in d:
        raise ValueError('返回里没有温度字段')

    f = (d.get('forecast') or [{}])[0]
    parts = []
    if f.get('type'):
        parts.append('天气%s' % f['type'])
    if d.get('wendu'):
        parts.append('%s℃' % d['wendu'])
    if f.get('low') and f.get('high'):
        # 原样是 "低温 4℃" / "高温 14℃"，去掉前缀拼成 "4℃~14℃"
        low = str(f['low']).replace('低温', '').strip()
        high = str(f['high']).replace('高温', '').strip()
        parts.append('%s~%s' % (low, high))
    if d.get('shidu'):
        parts.append('湿度%s' % d['shidu'])
    if f.get('fx'):
        parts.append('%s%s' % (f['fx'], f.get('fl', '')))
    if d.get('quality'):
        parts.append('空气%s' % d['quality'])

    name = (data.get('cityInfo') or {}).get('city') or \
        getattr(config, 'WEATHER_CITY', '本地')
    return '%s，%s' % (name, '，'.join(parts))


def _fetch_openmeteo(lat, lon, timeout, scheme='https'):
    """open-meteo：免费、不用 key，境外。

    留作备用源。国内访问它的 TLS 握手经常超过 1 秒，偶尔被 RST，
    所以只在国内源失败时才用。
    """
    url = ('%s://api.open-meteo.com/v1/forecast'
           '?latitude=%.4f&longitude=%.4f'
           '&current=temperature_2m,relative_humidity_2m,'
           'apparent_temperature,weather_code,wind_speed_10m'
           '&timezone=auto' % (scheme, lat, lon))
    # 同样绕开代理：国内环境里 http_proxy/https_proxy 常常是为了访问
    # 境外站点设的，让境外请求走它反而是对的，但和环境变量耦合太紧，
    # 这里统一按「不依赖环境」处理，代理要自己配在 no_proxy 之外。
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    cur = data.get('current') or {}
    if 'temperature_2m' not in cur:
        raise ValueError('返回里没有温度字段: %s' % list(cur))
    code = int(cur.get('weather_code', -1))
    parts = [
        '天气%s' % WMO.get(code, '代码%d' % code),
        '%d℃' % round(cur['temperature_2m']),
    ]
    if 'apparent_temperature' in cur:
        parts.append('体感%d℃' % round(cur['apparent_temperature']))
    if 'relative_humidity_2m' in cur:
        parts.append('湿度%d%%' % round(cur['relative_humidity_2m']))
    if 'wind_speed_10m' in cur:
        parts.append('风速%.0fkm/h' % cur['wind_speed_10m'])
    return '%s，%s' % (getattr(config, 'WEATHER_CITY', '本地'), '，'.join(parts))


def _fetch_with_deadline(fn, timeout):
    """在子线程里跑 fn，超时就放弃。

    为什么还要这一层（socket 已经有 timeout 了）：
        socket 的 timeout 只管单次收发。IPv6 黑洞、DNS 解析卡住、
        服务器接受连接但不回数据 —— 这些情况下 socket 层的 timeout
        可能按「每个地址各算一次」累计，总耗时远超预期。
        放进守护线程，超时后主线程立刻拿到结果继续走，
        那个卡住的线程是 daemon，进程退出时会被一起收掉。
    """
    box = queue.Queue()

    def run():
        try:
            box.put((True, fn()))
        except Exception as exc:
            box.put((False, '%s: %s' % (type(exc).__name__, exc)))

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        ok, value = box.get(timeout=timeout)
    except queue.Empty:
        return False, '超时（%.0fs）' % timeout
    return ok, value


def weather_text(force=False):
    """返回 (文本, 是否成功)。

    成功: ('北京市，天气霾，6.8℃，4℃~14℃，湿度80%', True)
    失败: ('（获取失败：两次都超时）', False)

    数据源按顺序试，第一个成功就停：
        1. 国内源（t.weather.itboy.net，明文 HTTP，50~90ms）
        2. open-meteo（境外 HTTPS，TLS 握手 1 秒以上，偶尔被 RST）

    为什么要两个源：
        境外源在国内不稳 —— ping 通但 TLS 握手被中途 RST 是常见现象，
        表现为「超时」而不是明确的错误。国内源快 20 倍且不经 TLS，
        正常情况根本轮不到第二个。留它是因为国内镜像哪天挂了还能兜住。
    """
    if not getattr(config, 'FACT_WEATHER', True):
        return '（天气功能已关闭）', False

    ttl = float(getattr(config, 'WEATHER_CACHE_SEC', 600))
    if not force and _cache['text'] and time.time() - _cache['at'] < ttl:
        return _cache['text'], True

    timeout = float(getattr(config, 'WEATHER_TIMEOUT', 3.0))
    retry_mult = float(getattr(config, 'WEATHER_RETRY_MULT', 3.0))
    city_code = str(getattr(config, 'WEATHER_CITY_CODE', '101010100'))
    lat = float(getattr(config, 'WEATHER_LAT', 39.9042))
    lon = float(getattr(config, 'WEATHER_LON', 116.4074))

    tries = [
        ('国内源', lambda b: _fetch_itboy(city_code, b)),
        ('open-meteo', lambda b: _fetch_openmeteo(lat, lon, b)),
    ]

    errors = []
    for label, fn in tries:
        for budget in (timeout, timeout * retry_mult):
            ok, value = _fetch_with_deadline(lambda b=budget: fn(b), budget)
            if ok:
                _cache['at'] = time.time()
                _cache['text'] = value
                _cache['src'] = label
                return value, True
            errors.append('%s: %s' % (label, value))
            # 只有超时才值得换更大的预算重试。
            # DNS 失败、404、证书错误，再等一遍也是一样的结果。
            if '超时' not in str(value):
                break

    return '（获取失败：%s）' % '；'.join(errors[-2:]), False


# ---- 预取 ------------------------------------------------------------------
def prefetch_async():
    """后台偷偷把天气取回来，用户问的时候直接命中缓存。

    这是解决「问天气要等 8 秒」最有效的办法 —— 不优化请求，
    改成在用户没问的时候先取好。对话几轮之后缓存里就有数据了。

    只取一次、不重试、失败就算了：它跑在后台线程里，
    失败了下次真问的时候再走正常路径。
    """
    global _prefetch_thread

    if not getattr(config, 'FACT_WEATHER', True):
        return
    if not getattr(config, 'WEATHER_PREFETCH', True):
        return
    if _cache['text'] and time.time() - _cache['at'] < \
            float(getattr(config, 'WEATHER_CACHE_SEC', 600)):
        return                      # 缓存还是新的，不用取
    if _prefetch_thread is not None and _prefetch_thread.is_alive():
        return                      # 上一次还没结束

    def run():
        try:
            timeout = float(getattr(config, 'WEATHER_TIMEOUT', 3.0)) * 3
            ok, value = _fetch_with_deadline(
                lambda: _fetch_itboy(
                    str(getattr(config, 'WEATHER_CITY_CODE', '101010100')),
                    timeout), timeout)
            if ok:
                _cache['at'] = time.time()
                _cache['text'] = value
                _cache['src'] = '国内源（预取）'
        except Exception:
            pass                    # 后台任务，失败不打扰用户

    _prefetch_thread = threading.Thread(target=run, daemon=True)
    _prefetch_thread.start()


# ---- 拼装 ------------------------------------------------------------------
def build(text):
    """根据问题返回要注入的 prompt 前缀；不需要注入时返回 ''。

    格式刻意写得很硬 —— 小模型容易被软话带跑，
    「请参考」它可能就不参考了，「必须」才会照着说。
    """
    if not text:
        return ''

    need_t = getattr(config, 'FACT_TIME', True) and wants_time(text)
    need_w = wants_weather(text)
    if not need_t and not need_w:
        return ''

    lines = ['【以下是系统提供的真实数据，回答时直接使用】']
    if need_t:
        lines.append('当前时间：%s（北京时间）' % now_text())
    if need_w:
        wt, ok = weather_text()
        if ok:
            lines.append('当前天气：%s' % wt)
        else:
            # 关键：不能因为查不到就不提，否则模型会自己编一个天气出来。
            # 明确告诉它失败了，它才会如实说「查不到」。
            lines.append('当前天气：%s。请如实告诉用户现在查不到实时天气，'
                         '不要编造温度或天气状况。' % wt)
    return '\n'.join(lines) + '\n\n'


def describe(text):
    """调试用：说明这句话会触发什么。"""
    return {
        '时间': wants_time(text),
        '天气': wants_weather(text),
        '注入': bool(build(text)),
    }


def dns_status(host='t.weather.itboy.net'):
    """自检：对比系统解析器和 fastdns 的耗时。

    板子上 getaddrinfo 稳定卡 8 秒，fastdns 几十毫秒 ——
    这一行就是这件事的证据。
    """
    parts = []

    t0 = time.time()
    try:
        socket.getaddrinfo(host, 80, socket.AF_INET, socket.SOCK_STREAM)
        parts.append('系统解析 %.2fs' % (time.time() - t0))
    except Exception as exc:
        parts.append('系统解析 失败(%.2fs)' % (time.time() - t0))

    try:
        import fastdns
        t0 = time.time()
        ips = fastdns.resolve_ipv4(host, use_cache=False)
        parts.append('fastdns %.3fs -> %s'
                     % (time.time() - t0, ', '.join(ips)))
    except ImportError:
        parts.append('fastdns 未安装（facts.py 会退回系统解析器）')
    except Exception as exc:
        parts.append('fastdns 失败: %s' % exc)

    return '  |  '.join(parts)


def main():
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
        block = build(text)
        print('问题: %s' % text)
        print('触发: %s' % describe(text))
        print('--- 注入内容 ---')
        print(block if block else '（不注入）')
        return 0

    print('=== 自检 ===')
    print('当前时间: %s' % now_text())
    print('城市编码: %s（%s）'
          % (getattr(config, 'WEATHER_CITY_CODE', '101010100'),
             getattr(config, 'WEATHER_CITY', '本地')))
    print('DNS: %s' % dns_status())

    # 逐个数据源单独计时，这样失败时能直接看出是哪个源的问题
    for label, fn in (
            ('国内源', lambda: _fetch_itboy(
                str(getattr(config, 'WEATHER_CITY_CODE', '101010100')),
                float(getattr(config, 'WEATHER_TIMEOUT', 3.0)) * 3)),
            ('open-meteo', lambda: _fetch_openmeteo(
                float(getattr(config, 'WEATHER_LAT', 39.9042)),
                float(getattr(config, 'WEATHER_LON', 116.4074)),
                float(getattr(config, 'WEATHER_TIMEOUT', 3.0)) * 3)),
    ):
        t0 = time.time()
        ok, value = _fetch_with_deadline(fn, 20)
        print('  %-12s %s  %.2fs  %s'
              % (label, '✓' if ok else '✗', time.time() - t0, value))

    print()
    t0 = time.time()
    wt, ok = weather_text(force=True)
    print('实际取数: %s（%.2fs）' % ('成功' if ok else '失败', time.time() - t0))
    print('  内容: %s' % wt)
    if not ok:
        print()
        print('两个源都失败的话，检查：')
        print('  1. 板子有没有网 —— ping 一下 t.weather.itboy.net')
        print('  2. 城市编码对不对 —— config.WEATHER_CITY_CODE')
        print('     北京 101010100  上海 101020100  广州 101280101')
        print('  3. 运行 python3 net_diag.py 看卡在哪个阶段')
        print()
        print('时间功能不依赖网络，可以照常用。')
    else:
        print('  数据源: %s' % (_cache.get('src') or '缓存'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
