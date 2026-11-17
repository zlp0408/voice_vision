#!/usr/bin/env python3
"""定位「国内源也要 8 秒」的原因。

日志里国内源成功了但用了 8.09 秒，而同一台机器上正常情况下是 0.05 秒。
差 160 倍，不是网络慢能解释的 —— 通常是下面三种之一，这个脚本逐个排除：

    1. 代理环境变量    http_proxy / https_proxy 会让 urllib 把所有请求
                       （包括国内的）都送进代理，多一跳就多几秒
    2. DNS 慢          每次请求都重新解析域名，解析本身可能就占几秒
    3. 连接没复用      每个请求重建 TCP，慢速链路上尤其明显

用法: python3 net_probe.py
"""
import os
import socket
import sys
import time
import urllib.request

HOST = 't.weather.itboy.net'
PATH = '/api/weather/city/101010100'

PROXY_VARS = ('http_proxy', 'https_proxy', 'all_proxy',
              'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
              'no_proxy', 'NO_PROXY')


def section(title):
    print()
    print('=' * 56)
    print(title)
    print('=' * 56)


def get(url, timeout, proxy=True):
    """proxy=False 时绕开环境变量里的代理。"""
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    if proxy:
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)


def timed(label, fn, timeout=25):
    t0 = time.time()
    try:
        with fn() as resp:
            body = resp.read()
        print('  %-24s ✓ %6.2fs  %d 字节' % (label, time.time() - t0, len(body)))
        return True, body
    except Exception as exc:
        print('  %-24s ✗ %6.2fs  %s: %s'
              % (label, time.time() - t0, type(exc).__name__, exc))
        return False, None


# ---------------------------------------------------------------- 1. 代理
section('1. 代理环境变量')
any_proxy = False
for k in PROXY_VARS:
    v = os.environ.get(k)
    if v:
        print('  %-12s = %s' % (k, v))
        if k.lower() not in ('no_proxy',):
            any_proxy = True
if not any_proxy:
    print('  （没有设置代理变量）')
    print('  → 代理不是原因，看下一节')

print()
print('  urllib 的默认行为：环境里有 http_proxy 时，')
print('  **所有** http 请求都会走它，包括国内地址。')

# ---------------------------------------------------------------- 2. DNS
section('2. DNS 解析耗时')
for i in range(3):
    t0 = time.time()
    try:
        infos = socket.getaddrinfo(HOST, 80, type=socket.SOCK_STREAM)
        ips = sorted({x[4][0] for x in infos})
        print('  第 %d 次  %.3fs  -> %s' % (i + 1, time.time() - t0, ', '.join(ips)))
    except Exception as exc:
        print('  第 %d 次  %.3fs  失败: %s' % (i + 1, time.time() - t0, exc))
        break

# ---------------------------------------------------------------- 2b. IPv6
section('2b. IPv6 —— 最常见的「莫名其妙 8 秒」元凶')
# getaddrinfo 会同时返回 A(IPv4) 和 AAAA(IPv6) 记录，按系统偏好排序。
# 如果板子开了 IPv6 但实际不通，连接会先试 IPv6、挂满超时才回退到 IPv4。
# 一次典型是 5~21 秒 —— 和这里观察到的 8 秒高度吻合。
try:
    infos = socket.getaddrinfo(HOST, 80, type=socket.SOCK_STREAM)
    v6 = [x[4][0] for x in infos if ':' in x[4][0]]
    print('  DNS 返回的 IPv6 地址: %s' % (', '.join(v6) if v6 else '（无）'))
    if v6:
        for i, addr in enumerate(v6[:2]):
            t0 = time.time()
            try:
                s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                s.settimeout(8)
                s.connect((addr, 80))
                print('  连 [%s]:80  ✓ %.2fs' % (addr, time.time() - t0))
                s.close()
            except Exception as exc:
                print('  连 [%s]:80  ✗ %.2fs  %s  ← 会先卡在这里'
                      % (addr, time.time() - t0, exc))
    else:
        print('  → 没有 IPv6 记录，排除这个原因')
except Exception as exc:
    print('  检查失败: %s' % exc)

# ---------------------------------------------------------------- 3. 分阶段
section('3. 单次请求分阶段（走代理）')
url = 'http://%s%s' % (HOST, PATH)
timed('第 1 次（含 DNS）', lambda: get(url, 25, proxy=True))
timed('第 2 次（DNS 已缓存）', lambda: get(url, 25, proxy=True))
timed('第 3 次', lambda: get(url, 25, proxy=True))

# ---------------------------------------------------------------- 4. 绕开代理
section('4. 单次请求分阶段（绕开代理）')
timed('第 1 次（含 DNS）', lambda: get(url, 25, proxy=False))
timed('第 2 次', lambda: get(url, 25, proxy=False))
timed('第 3 次', lambda: get(url, 25, proxy=False))

# ---------------------------------------------------------------- 5. 裸 socket
section('5. 裸 socket 连 IP（跳过 DNS 和代理，只看链路）')
try:
    ip = socket.getaddrinfo(HOST, 80, type=socket.SOCK_STREAM)[0][4][0]
except Exception as exc:
    ip = None
    print('  DNS 失败，跳过: %s' % exc)
if ip:
    for i in range(2):
        t0 = time.time()
        try:
            s = socket.create_connection((ip, 80), timeout=20)
            t_conn = time.time() - t0
            req = ('GET %s HTTP/1.1\r\nHost: %s\r\n'
                   'User-Agent: probe\r\nConnection: close\r\n\r\n'
                   % (PATH, HOST))
            s.sendall(req.encode())
            buf = b''
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
            s.close()
            print('  %s  %d 次: 连接 %.3fs  总 %.2fs  %d 字节'
                  % (ip, i + 1, t_conn, time.time() - t0, len(buf)))
        except Exception as exc:
            print('  %s  %d 次: 失败 %.2fs  %s'
                  % (ip, i + 1, time.time() - t0, exc))

# ---------------------------------------------------------------- 结论
section('结论怎么读')
print('  第 3 节慢、第 4 节快   → 代理是元凶，facts.py 应该绕开代理')
print('  第 2b 节连 IPv6 失败    → IPv6 是元凶，facts.py 应该强制 IPv4')
print('  第 3、4 节都慢、第 5 节快 → DNS 慢，改用 IP 或换 DNS 服务器')
print('  第 5 节也慢            → 链路本身慢，只能换源或做后台预取')
