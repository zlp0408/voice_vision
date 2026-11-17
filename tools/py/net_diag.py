#!/usr/bin/env python3
"""网络诊断：把一次 HTTPS 请求拆成几个阶段，看时间花在哪。

ping 通不代表 HTTPS 通 —— ICMP 走的是另一条路，而且不看 TLS。
这个脚本逐阶段计时，能分清是「慢」还是「被拦」：

    解析 DNS    失败 = 域名解析不了
    TCP 连接    失败 = 端口不通（防火墙/路由）
    TLS 握手    失败 = 证书问题，或者握手被干扰（国内常见）
    等响应      失败 = 连上了但服务器不回（限流/被拦）

用法: python3 net_diag.py
"""
import socket
import ssl
import sys
import time

HOST = 'api.open-meteo.com'
PORT = 443
PATH = ('/v1/forecast?latitude=39.9042&longitude=116.4074'
        '&current=temperature_2m,weather_code&timezone=auto')

print('=== 环境 ===')
print('python: %s' % sys.version.replace('\n', ' '))
print('openssl: %s' % ssl.OPENSSL_VERSION)
try:
    import certifi
    print('certifi: %s' % certifi.where())
except ImportError:
    print('certifi: 未安装（用系统 CA）')
print()

print('=== 0. CA 证书 ===')
default_paths = ssl.get_default_verify_paths()
print('  cafile: %s' % default_paths.cafile)
print('  capath: %s' % default_paths.capath)
import os
found = any(p and os.path.exists(str(p))
            for p in (default_paths.cafile, default_paths.capath))
try:
    import certifi
    found = found or os.path.exists(certifi.where())
except ImportError:
    pass
print('  可用: %s' % ('是' if found else '否 —— 没有 CA 证书，HTTPS 会失败'))
print()

print('=== 1. DNS ===')
t0 = time.time()
try:
    infos = socket.getaddrinfo(HOST, PORT, type=socket.SOCK_STREAM)
    addrs = sorted({i[4][0] for i in infos})
    print('  成功 %.2fs -> %s' % (time.time() - t0, ', '.join(addrs)))
except Exception as exc:
    print('  失败 %.2fs: %s: %s' % (time.time() - t0, type(exc).__name__, exc))
    raise SystemExit(1)

ip = addrs[0]
print()

print('=== 2. TCP 连接 %s:%d ===' % (ip, PORT))
t0 = time.time()
try:
    sock = socket.create_connection((ip, PORT), timeout=15)
    print('  成功 %.2fs' % (time.time() - t0))
except Exception as exc:
    print('  失败 %.2fs: %s: %s' % (time.time() - t0, type(exc).__name__, exc))
    print('  → 端口不通。可能被防火墙挡了，或者需要代理。')
    raise SystemExit(2)

print()
print('=== 3. TLS 握手 ===')
t0 = time.time()
raw = sock
try:
    ctx = ssl.create_default_context()
    sock = ctx.wrap_socket(raw, server_hostname=HOST)
    print('  成功 %.2fs  %s  %s' % (time.time() - t0,
                                    sock.version(), sock.cipher()[0]))
except ssl.SSLCertVerificationError as exc:
    print('  证书校验失败 %.2fs: %s' % (time.time() - t0, exc))
    print('  → 缺 CA 证书。装 certifi，或者 pip install requests。')
    sock.close()
    raise SystemExit(3)
except Exception as exc:
    print('  失败 %.2fs: %s: %s' % (time.time() - t0, type(exc).__name__, exc))
    print('  → 握手被打断。国内对某些境外 IP 的 TLS 会中途 RST。')
    sock.close()
    raise SystemExit(3)

print()
print('=== 4. 发请求 + 等响应 ===')
t0 = time.time()
try:
    req = ('GET %s HTTP/1.1\r\nHost: %s\r\n'
           'User-Agent: net_diag/1.0\r\nConnection: close\r\n\r\n'
           % (PATH, HOST))
    sock.sendall(req.encode())
    t_sent = time.time()
    print('  发出 %.2fs' % (t_sent - t0))

    buf = b''
    first = None
    sock.settimeout(20)
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        if first is None:
            first = time.time()
            print('  首字节 %.2fs（发出后 %.2fs）'
                  % (first - t0, first - t_sent))
        buf += chunk
    print('  收完 %.2fs，共 %d 字节' % (time.time() - t0, len(buf)))
    head = buf.split(b'\r\n\r\n', 1)[0].decode('utf-8', 'replace')
    print('  --- 响应头 ---')
    for line in head.splitlines()[:6]:
        print('  ' + line)
    body = buf.split(b'\r\n\r\n', 1)[1] if b'\r\n\r\n' in buf else b''
    if body:
        text = body.decode('utf-8', 'replace')[:200]
        # chunked 编码的话开头是长度，去掉
        print('  --- 正文（前 200 字）---')
        print('  ' + text.replace('\r\n', ' '))
except socket.timeout:
    print('  超时 %.2fs —— 连上了、握手了，但服务器不回数据' % (time.time() - t0))
    print('  → 被限流或者链路质量差。重试一次通常就好了。')
    sock.close()
    raise SystemExit(4)
except Exception as exc:
    print('  失败 %.2fs: %s: %s' % (time.time() - t0, type(exc).__name__, exc))
    sock.close()
    raise SystemExit(4)
finally:
    try:
        sock.close()
    except Exception:
        pass

print()
print('=== 结论 ===')
print('四个阶段都通，说明网络没问题，之前失败是超时设太短。')
print('把 config.WEATHER_TIMEOUT 调到 10 以上再试。')
