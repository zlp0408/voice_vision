#!/usr/bin/env python3
"""诊断视觉塔到底有没有「看见」图。

用纯色图当探针：红/绿/蓝/黑/白。这几张图的特征必须明显不同。
如果它们的输出几乎一样（余弦相似度接近 1），说明像素根本没进到模型里 ——
那问题在预处理或输入格式，不在 rkllm 那一侧。

用法：
    python3 vl_check.py                 # 只用合成图
    python3 vl_check.py test.jpg        # 再加上真图，并对比 RGB/BGR
"""
import sys

import numpy as np
from rknnlite.api import RKNNLite

RKNN = 'qwen3-vl-2b_vision_rk3588.rknn'
SIZE = 448
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def solid(rgb):
    """生成一张纯色图，返回 float32 (H, W, 3)，值域 0~255。"""
    img = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    img[...] = rgb
    return img


def stats(out):
    """一组输出张量的统计，用来判断「有没有信号」。"""
    parts = []
    for i, o in enumerate(out):
        o = np.asarray(o, dtype=np.float32)
        parts.append('o%d[mean %+8.3f  std %7.3f  min %+8.2f  max %+8.2f]'
                     % (i, o.mean(), o.std(), o.min(), o.max()))
    return '\n    '.join(parts)


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float('nan')
    return float(np.dot(a, b) / (na * nb))


def load_photo(path):
    try:
        from PIL import Image
        im = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC)
        return np.asarray(im, dtype=np.float32)
    except ImportError:
        import cv2
        bgr = cv2.imread(path)
        if bgr is None:
            sys.exit('读不了: %s' % path)
        bgr = cv2.resize(bgr, (SIZE, SIZE))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)


def run(r, x):
    outs = r.inference(inputs=[x[None, ...].astype(np.float32)],
                       data_format='nhwc')
    if not outs:
        sys.exit('推理没有输出')
    return [np.asarray(o, dtype=np.float32) for o in outs]


def main():
    photo = sys.argv[1] if len(sys.argv) > 1 else None

    r = RKNNLite()
    if r.load_rknn(RKNN) != 0:
        sys.exit('load_rknn 失败: %s' % RKNN)
    if r.init_runtime() != 0:
        sys.exit('init_runtime 失败')

    probes = [
        ('红', solid([255, 0, 0])),
        ('绿', solid([0, 255, 0])),
        ('蓝', solid([0, 0, 255])),
        ('黑', solid([0, 0, 0])),
        ('白', solid([255, 255, 255])),
    ]
    if photo:
        p = load_photo(photo)
        probes.append(('真图RGB', p))
        probes.append(('真图BGR', p[:, :, ::-1].copy()))

    got = {}
    print('=== 原始像素（0~255 float32）直接喂 ===')
    for name, img in probes:
        out = run(r, img)
        got[name] = out
        print('\n[%s]' % name)
        print('    %s' % stats(out))

    names = [n for n, _ in probes]
    print('\n=== 纯色图之间的余弦相似度（越接近 1 越说明没看见）===')
    print('        ' + ''.join('%8s' % n for n in names))
    for a in names:
        row = ''.join('%8.3f' % cos(got[a][0], got[b][0]) for b in names)
        print('%6s  %s' % (a, row))

    if photo:
        print('\n真图 vs 纯色图（全部 4 个输出平均）:')
        for c in ('红', '绿', '蓝', '黑', '白'):
            v = np.mean([cos(got['真图RGB'][i], got[c][i])
                         for i in range(len(got['真图RGB']))])
            print('  真图RGB ~ %s : %+.3f' % (c, v))
        v = np.mean([cos(got['真图RGB'][i], got['真图BGR'][i])
                     for i in range(len(got['真图RGB']))])
        print('  真图RGB ~ 真图BGR : %+.3f  （BGR 若明显更接近纯色，说明通道顺序反了）' % v)

    r.release()

    print('\n=== 怎么读这张表 ===')
    print('  1. 所有输出 std 都是 0.000 / 或者全行余弦都是 1.000')
    print('     -> 像素没进去。问题在输入格式（dtype / 布局 / 尺寸），与 rkllm 无关。')
    print('  2. 纯色之间 0.9 以上、红蓝之间却接近 1')
    print('     -> 模型对颜色不敏感，可能输入被压缩或量化错。')
    print('  3. 纯色之间明显不同（比如 0.3~0.8），真图也和它们都不同')
    print('     -> 视觉塔是好的，问题在 embed 怎么交给 rkllm（布局/长度）。')


if __name__ == '__main__':
    main()
