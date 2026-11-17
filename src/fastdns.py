#!/usr/bin/env python3
"""自带 DNS 解析：绕开板子上那个 8 秒的解析器。

## 问题

net_probe.py 测出来的结果：

    DNS 解析耗时
      第 1 次  8.049s
      第 2 次  8.051s
      第 3 次  8.035s        ← 每次都是 8.0~8.1 秒
    裸 socket 连 IP
      连接 0.054s  总 0.13s   ← 链路本身快得很

8 秒全在解析上，而且稳定得可疑 —— 一个能用的 nameserver 不会每次都
刚好卡 8 秒。这是「某个 nameserver 不响应、等满超时、再问下一个」的
特征。常见成因：
  - /etc/resolv.conf 里第一个 nameserver 是坏的（比如 8.8.8.8 在
    国内某些网络上被丢包，或者指向一个已经关掉的本地缓存）
  - systemd-resolved 走了 127.0.0.53，而它的上游不通
  - 容器/镜像里写了个内网 DNS，那个地址现在没人应答

## 做法

不调 getaddrinfo。自己构造 DNS 查询报文，用 UDP 直接问一个已知可用的
公共 DNS，问完自己解析响应。

为什么要在代码里做而不是改 /etc/resolv.conf：
    板子是借的，改系统配置要还原，而且在别人机器上动 DNS 影响面太大。
    在进程内做解析，程序退出就没了，零副作用。

为什么不用 dnspython：
    板上不一定装，而这一步只需要 A 记录查询，报文格式很固定。

## 用法

    import fastdns
    ips = fastdns.resolve_ipv4('t.weather.itboy.net')
    # -> ['117.148.177.194', ...]

失败抛 OSError，调用方按普通网络错误处理。
"""
import os
import random
import socket
import struct
import threading
import time

# 候选 DNS 服务器，按国内可达性排序。
# 223.5.5.5 (阿里) / 119.29.29.29 (腾讯) 在国内基本都通；
# 114.114.114.114 是老牌的，也留着。
DEFAULT_SERVERS = (
    '223.5.5.5',
    '119.29.29.29',
    '114.114.114.114',
)

# 单次查询的超时。公共 DNS 正常 10~100ms，2 秒足够，
# 超了就是那个服务器有问题，立刻换下一个 —— 绝不累计等待。
QUERY_TIMEOUT = 2.0

# 解析结果缓存：(host -> (timestamp, ips))
_cache = {}
CACHE_TTL = 1800

_lock = threading.Lock()

# 上一次成功的服务器，下次优先用它（避免每次都从头试）
_preferred = [None]


def _encode_name(name):
    """域名 -> DNS 报文的 QNAME 格式（长度前缀 + 标签 + 结尾 0）。"""
    out = bytearray()
    for label in name.rstrip('.').split('.'):
        b = label.encode('idna') if label.isascii() else label.encode('utf-8')
        if len(b) > 63:
            raise ValueError('标签太长: %r' % label)
        out.append(len(b))
        out.extend(b)
    out.append(0)
    return bytes(out)


def _build_query(name, txid):
    """构造一个标准的 A 查询报文（递归请求）。"""
    header = struct.pack('>HHHHHH', txid, 0x0100, 1, 0, 0, 0)
    qname = _encode_name(name)
    question = qname + struct.pack('>HH', 1, 1)      # QTYPE=A, QCLASS=IN
    return header + question


def _skip_name(data, off):
    """跳过报文里的域名，返回下一个字段的偏移。

    DNS 用「压缩指针」省空间：0xC0 开头的两字节表示「去报文开头第 N 个
    字节继续读」。不处理它就会把指针当成标签长度，解析全乱。
    """
    while off < len(data):
        b = data[off]
        if b == 0:
            return off + 1
        if (b & 0xC0) == 0xC0:      # 压缩指针，占两字节，后面没有了
            return off + 2
        off += 1 + b
    return off


def _parse_response(data, txid):
    """解析响应报文，返回 A 记录的 IP 列表。"""
    if len(data) < 12:
        raise ValueError('响应太短（%d 字节）' % len(data))

    rid, flags, qd, an, _ns, _ar = struct.unpack('>HHHHHH', data[:12])
    if rid != txid:
        raise ValueError('事务 ID 不匹配')

    rcode = flags & 0x000F
    if rcode == 3:
        raise OSError('NXDOMAIN：域名不存在')
    if rcode != 0:
        raise OSError('DNS 返回错误码 %d' % rcode)
    if an == 0:
        raise OSError('没有 A 记录')

    off = 12
    for _ in range(qd):                 # 跳过问题段
        off = _skip_name(data, off) + 4

    ips = []
    for _ in range(an):
        off = _skip_name(data, off)
        if off + 10 > len(data):
            break
        rtype, _rclass, _ttl, rdlen = struct.unpack('>HHIH', data[off:off + 10])
        off += 10
        if off + rdlen > len(data):
            break
        if rtype == 1 and rdlen == 4:   # A 记录
            ips.append('.'.join(str(x) for x in data[off:off + 4]))
        off += rdlen
    return ips


def _query_server(server, name, timeout, results, index):
    """向单个服务器发一次查询，结果写进 results[index]。"""
    sock = None
    try:
        txid = random.randint(0, 0xFFFF)
        pkt = _build_query(name, txid)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        t0 = time.time()
        sock.sendto(pkt, (server, 53))

        # 可能收到不相关的包（ID 不对），循环丢弃直到超时
        deadline = t0 + timeout
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise socket.timeout('超时')
            sock.settimeout(left)
            data, _addr = sock.recvfrom(2048)
            try:
                ips = _parse_response(data, txid)
            except ValueError:
                continue                # ID 对不上，不是我们的包
            results[index] = (time.time() - t0, ips)
            return
    except Exception as exc:
        results[index] = (None, exc)
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _query_parallel(name, servers, timeout):
    """同时向所有服务器发查询，取最快返回的成功结果。

    为什么并发而不是串行：
        串行时如果第一个服务器挂了，要等满超时才开始问第二个 ——
        两个坏的服务器就是 2×timeout。并发则总耗时 = min(最快的那个)。
        板上原来是串行地等系统解析器，所以稳定 8 秒；并发之后是几十毫秒。
    """
    results = [None] * len(servers)
    threads = []
    for i, s in enumerate(servers):
        th = threading.Thread(target=_query_server,
                              args=(s, name, timeout, results, i),
                              daemon=True)
        th.start()
        threads.append(th)

    deadline = time.time() + timeout + 0.5
    while time.time() < deadline:
        # 先看有没有成功的
        for i, r in enumerate(results):
            if r and r[0] is not None:
                return r[0], r[1], servers[i]
        # 全部结束（无论成败）就不用再等了
        if all(r is not None for r in results):
            break
        time.sleep(0.01)

    errors = []
    for i, r in enumerate(results):
        if r is None:
            errors.append('%s 未响应' % servers[i])
        elif r[0] is None:
            errors.append('%s: %s' % (servers[i], r[1]))
    raise OSError('所有 DNS 服务器都失败：%s' % '；'.join(errors))


def server_list():
    """候选服务器：上次成功的排第一，其余照原顺序。"""
    servers = list(DEFAULT_SERVERS)
    extra = os.environ.get('FASTDNS_SERVERS')
    if extra:
        servers = [s.strip() for s in extra.split(',') if s.strip()] + servers

    pref = _preferred[0]
    if pref in servers:
        servers.remove(pref)
        servers.insert(0, pref)
    return servers


def resolve_ipv4(host, timeout=QUERY_TIMEOUT, use_cache=True):
    """把域名解析成 IPv4 地址列表。绕开系统解析器。

    失败抛 OSError。结果缓存 30 分钟。
    """
    if not host:
        raise OSError('域名为空')

    # 已经是 IP 就直接返回 —— 上游可能直接给了 IP
    try:
        socket.inet_aton(host)
        return [host]
    except OSError:
        pass

    now = time.time()
    if use_cache:
        with _lock:
            hit = _cache.get(host)
        if hit and now - hit[0] < CACHE_TTL:
            return list(hit[1])

    elapsed, ips, server = _query_parallel(host, server_list(), timeout)

    with _lock:
        _cache[host] = (time.time(), list(ips))
        _preferred[0] = server        # 下次优先问这个，省一次尝试

    return list(ips)


def describe_server(server, timeout=QUERY_TIMEOUT, host='www.baidu.com'):
    """测一个服务器的往返时间，自检用。返回 (毫秒, 说明)。"""
    results = [None]
    t0 = time.time()
    _query_server(server, host, timeout, results, 0)
    r = results[0]
    if r and r[0] is not None:
        return r[0] * 1000.0, '✓ %d 条 A 记录' % len(r[1])
    return (time.time() - t0) * 1000.0, '✗ %s' % (r[1] if r else '无响应')


def main():
    import sys

    host = sys.argv[1] if len(sys.argv) > 1 else 't.weather.itboy.net'

    print('=== 各 DNS 服务器往返时间（查 %s）===' % host)
    for s in server_list():
        ms, msg = describe_server(s, host=host)
        print('  %-16s %8.0f ms  %s' % (s, ms, msg))

    print()
    print('=== 实际解析 ===')
    t0 = time.time()
    try:
        ips = resolve_ipv4(host, use_cache=False)
    except OSError as exc:
        print('  失败（%.2fs）: %s' % (time.time() - t0, exc))
        return 1
    print('  %.3fs -> %s' % (time.time() - t0, ', '.join(ips)))

    print()
    print('=== 第二次（命中缓存）===')
    t0 = time.time()
    ips = resolve_ipv4(host)
    print('  %.4fs -> %s' % (time.time() - t0, ', '.join(ips)))

    print()
    print('=== 对比系统解析器 ===')
    t0 = time.time()
    try:
        infos = socket.getaddrinfo(host, 80, socket.AF_INET,
                                   socket.SOCK_STREAM)
        addrs = sorted({i[4][0] for i in infos})
        print('  getaddrinfo  %.3fs -> %s'
              % (time.time() - t0, ', '.join(addrs)))
    except Exception as exc:
        print('  getaddrinfo  失败 %.3fs: %s' % (time.time() - t0, exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
