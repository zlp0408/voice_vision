#!/usr/bin/env python3
"""探出 qwen3-vl 视觉塔 rknn 的输入输出形状。

rknn-toolkit-lite2 是纯推理 API，没有 get_input_details()，
所以这里用「试喂」的办法反推：模型是 static shape（日志里写的），
只有唯一一个输入尺寸能成功，其余都返回 None。

用法：
    python3 probe_vision_shape.py                      # 用默认路径
    python3 probe_vision_shape.py /path/to/xxx.rknn
"""
import sys

import numpy as np
from rknnlite.api import RKNNLite

PATH = (sys.argv[1] if len(sys.argv) > 1
        else '/userdata/install/demo_Linux_aarch64/qwen3-vl-2b_vision_rk3588.rknn')

# Qwen2/3-VL 的 patch_size=14，边长要能整除 28。
SIZES = [224, 252, 280, 308, 336, 364, 392, 420, 448, 476, 504, 532, 560]

r = RKNNLite()
if r.load_rknn(PATH) != 0:
    print('load_rknn 失败: %s' % PATH)
    sys.exit(1)
print('load_rknn 成功')
# 不同版本暴露的查询接口不一样，先看看有没有现成的。
print('可用接口: %s' % ', '.join(
    n for n in dir(r) if not n.startswith('_')))
print()

if r.init_runtime() != 0:
    print('init_runtime 失败')
    sys.exit(1)
print()

hit = None
for fmt in ('nchw', 'nhwc'):
    for s in SIZES:
        x = np.zeros((1, 3, s, s), dtype=np.float32)   # 内容无所谓，只看形状对不对
        try:
            out = r.inference(inputs=[x], data_format=fmt)
        except Exception as exc:
            print('%-4s %3d  异常 %s: %s' % (fmt, s, type(exc).__name__, exc))
            continue
        if out is None:
            continue
        shapes = [tuple(o.shape) for o in out]
        dtypes = [str(o.dtype) for o in out]
        print('%-4s %3dx%-3d  ->  %s  %s' % (fmt, s, s, shapes, dtypes))
        hit = (fmt, s, shapes)
        break
    if hit:
        break

r.release()

print()
if hit:
    print('输入尺寸: %dx%d（data_format=%s）' % (hit[1], hit[1], hit[0]))
    print('输出: %s' % (hit[2],))
    print('下一步：拿这个输出尺寸去核对 .rkllm 期望的 '
          'n_image_tokens * image_embed_length')
else:
    print('所有候选尺寸都没成功。可能是非正方形输入，或需要不同的 dtype/量化输入。')
    print('把上面 RKNN 的报错原样贴出来。')
    sys.exit(1)
