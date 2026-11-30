"""只读核对 scene1/ISO3200 的首个打包帧及其对应原始 TIFF。"""
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np


def check(root):
    packed = np.load(root / 'packed_two_scene/ratio_noisy_all/scene1_ISO3200/1/lq.npy',
                     mmap_mode='r', allow_pickle=False)
    print('lq.npy:', packed.shape, packed.dtype)
    if packed.ndim != 4 or packed.shape[-1] != 4:
        raise ValueError('Expected packed RAW in [T,H,W,4] layout')
    frame = packed[0]
    h, w = frame.shape[:2]
    if not np.issubdtype(frame.dtype, np.floating) or not np.isfinite(frame).all() or np.ptp(frame) < 1e-3:
        raise ValueError('Expected a finite, nonconstant, normalized floating-point frame')
    # 检查全幅或居中裁剪的四种 Bayer 位置；通道排列也由数据匹配。
    tol = 2e-7 if frame.dtype.itemsize >= 4 else 5e-4
    for path in sorted((root / 'indoor_raw_noisy/scene1/ISO3200').glob('frame*_noisy*.tif*')):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2:
            continue
        dh, dw = raw.shape[0] - 2*h, raw.shape[1] - 2*w
        if dh < 0 or dw < 0:
            continue
        for y, x in sorted({(0, 0), (dh//2, dw//2)}):
            crop = raw[y:y+2*h, x:x+2*w].astype(np.float32)
            norm = np.clip((crop - 240) / 3855, 0, 1)
            planes = [norm[i::2, j::2] for i,j in ((0,0),(0,1),(1,0),(1,1))]
            # 稀疏像素仅用于快速定位，最终结果必须经过整帧逐像素验证。
            candidates = [[np.allclose(frame[::19,::23,k], p[::19,::23], rtol=0, atol=tol)
                           for p in planes] for k in range(4)]
            for order in permutations(range(4)):
                if all(candidates[k][j] for k,j in enumerate(order)):
                    error = max(float(np.max(np.abs(frame[...,k] - planes[j]))) for k,j in enumerate(order))
                    if error <= tol:
                        print(f'PASS: frame 0 = clip((TIFF - 240) / 3855); {path}; '
                              f'crop_origin={(y,x)}; plane_order={order}; max_abs_error={error:.3g}')
                        return
    raise SystemExit('NO MATCH: check TIFF selection, crop, layout or scaling; this alone does not prove a scale error')


if __name__ == '__main__':
    check(Path('datasets/CRVD'))
