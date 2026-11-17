#!/usr/bin/env python3
"""图片 -> vision.rknn -> image_embed .bin（给 vl_probe 用）

参数默认值全部来自 config.py，所以放到项目目录里也不用改。
物化确认过的几点：输入 448x448 NHWC、值域 0~255（归一化烧在模型里）、
4 个输出张量沿特征维交错成 196x8192。

用法：
    python3 vl_embed.py 图片.jpg
    python3 vl_embed.py 图片.jpg --out output/embed.bin
    python3 vl_embed.py 图片.jpg --rknn 别的.rknn
"""
import argparse
import os
import sys

import numpy as np
from rknnlite.api import RKNNLite

try:
    import config
except ImportError:
    config = None

SIZE = getattr(config, 'VISION_SIZE', 448) if config else 448
# CLIP / SigLIP 常用的归一化参数（仅 --norm clip 用；本模型不要它）
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def load_image(path):
    """读成 (SIZE, SIZE, 3) 的 float32，值域 0~255。"""
    try:
        from PIL import Image
        im = Image.open(path).convert('RGB')
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
        return np.asarray(im, dtype=np.float32)
    except ImportError:
        pass
    try:
        import cv2
    except ImportError:
        sys.exit('读图片需要 PIL 或 opencv，两者都没有：\n'
                 '  pip install pillow\n'
                 '  # 或\n'
                 '  apt install python3-opencv')
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit('cv2 读不了这个文件: %s' % path)
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description='图片 -> 视觉塔 -> image_embed')
    ap.add_argument('image')
    ap.add_argument('--rknn',
                    default=str(config.VISION_RKNN) if config
                    else 'qwen3-vl-2b_vision_rk3588.rknn')
    ap.add_argument('--out',
                    default=str(config.VISION_EMBED_BIN) if config
                    else 'output/embed.bin')
    ap.add_argument('--norm', choices=('raw', 'none', 'qwen', 'clip', 'unit'),
                    default=getattr(config, 'VISION_NORM', 'raw') if config else 'raw',
                    help='raw: 0~255 原始像素（本模型要这个）；'
                         'none: 同上但传 uint8；'
                         'qwen: (x/255-0.5)/0.5；clip: (x/255-mean)/std；'
                         'unit: x/255')
    ap.add_argument('--layout', choices=('concat', 'stack'), default='concat')
    ap.add_argument('--layers', type=int,
                    default=getattr(config, 'VISION_LAYERS', 4) if config else 4,
                    help='用前几个输出张量（默认 4 个全用，即 embed_len=8192）')
    ap.add_argument('--order', default='',
                    help='4 个输出张量的使用顺序，如 0,1,2,3（默认原样）')
    ap.add_argument('--trans', choices=('nchw', 'nhwc'), default='nhwc',
                    help='喂给 rknn 的布局，模型声明的和实际处理的可能不同')
    args = ap.parse_args()

    if not os.path.exists(args.image):
        sys.exit('图片不存在: %s' % args.image)

    x = load_image(args.image)
    if args.norm == 'qwen':
        # Qwen2-VL / Qwen3-VL 官方预处理用的是 0.5 / 0.5，跨度 [-1,1]。
        # 不是 CLIP 那套 —— CLIP 均值除以标准差后会把整幅图压到 0 附近，
        # 在模型看来就是「全黑」。
        x = (x / 255.0 - 0.5) / 0.5
    elif args.norm == 'clip':
        x = (x / 255.0 - MEAN) / STD
    elif args.norm == 'unit':
        x = x / 255.0
    elif args.norm == 'none':
        x = x.astype(np.uint8)      # 让 rknn 相信「原始图像」，它自己会做预处理

    print('归一化 %s -> 范围 [%.3f, %.3f] 均值 %.3f'
          % (args.norm, float(x.min()), float(x.max()), float(x.mean())))

    r = RKNNLite()
    if r.load_rknn(args.rknn) != 0:
        sys.exit('load_rknn 失败: %s' % args.rknn)
    if r.init_runtime() != 0:
        sys.exit('init_runtime 失败')

    # 模型要 NHWC。之前 nchw 也能过，是因为运行时自动转了 ——
    # 但「自动转」到底是只换内存排布、还是顺带做了归一化，没有文档。
    # 所以布局也给成参数，两种都试。
    batch = x[None, ...]
    outs = r.inference(inputs=[batch], data_format=args.trans)
    r.release()

    if not outs:
        sys.exit('推理没有输出')
    shapes = [tuple(o.shape) for o in outs]
    print('视觉塔输出 %d 个张量: %s' % (len(outs), shapes))

    flat = [np.asarray(o, dtype=np.float32).reshape(shapes[0]) for o in outs]
    if args.order:
        perm = [int(p) for p in args.order.split(',')]
        if sorted(perm) != list(range(len(flat))):
            sys.exit('--order 要是 0..%d 的一个排列，比如 0,1,2,3' % (len(flat) - 1))
        flat = [flat[i] for i in perm]
    if args.layers < len(flat):
        print('只用前 %d 个张量（丢掉 %s）'
              % (args.layers, [i for i in range(args.layers, len(flat))]))
        flat = flat[:args.layers]

    if args.layout == 'concat':
        # 关键：按 token 交错，不是整块拼接。
        # rkllm 读的是 image_embed[t*8192 : (t+1)*8192] = 第 t 个 token 的 8192 维，
        # 所以每个 token 必须拿到 4 个张量各自的那一行。
        # np.concatenate(flat) 不带 axis 是沿第 0 维拼，会把「层」排到「token」前面，
        # 形状照样通过检查，内容全错位 —— 模型只会胡言乱语。
        vec = np.concatenate(flat, axis=1).reshape(-1).astype(np.float32)
        print('布局 concat -> 参数: n_image=1 n_image_tokens=%d embed_len=%d'
              % (shapes[0][0], int(vec.size // shapes[0][0])))
    else:
        vec = np.stack(flat).reshape(-1).astype(np.float32)
        print('布局 stack  -> 参数: n_image=%d n_image_tokens=%d embed_len=%d'
              % (len(outs), shapes[0][0], shapes[0][1]))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    vec.tofile(args.out)
    print('已写入 %s（%d 个 float32，%.2f MB）'
          % (args.out, vec.size, vec.nbytes / 1048576.0))


if __name__ == '__main__':
    main()
