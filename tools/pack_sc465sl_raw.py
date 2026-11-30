# -*- coding: utf-8 -*-
"""
将国科微 shimetapi-picog1 + SC465SL 采集的原始 Bayer RAW 帧序列
一键打包转换为 BRVE/LLRVDDataset 所需的 (T, H/2, W/2, 4) RG1G2B .npy 格式
"""
import os
import glob
import numpy as np
import cv2
import argparse
import json
import re

# ==================== 根据你的 SC465SL 实际配置修改以下参数 ====================
WIDTH = 2560              # SC465SL 原始 RAW 宽度 (如 2560 或 1920)
HEIGHT = 1440             # SC465SL 原始 RAW 高度 (如 1440 或 1080)
BLACK_LEVEL = 240.0       # 12-bit 通常为 240 或 256 (10-bit 通常为 64)，可用全黑帧均值标定
WHITE_LEVEL = 4095.0      # 12-bit 为 4095.0，10-bit 为 1023.0
BAYER_PATTERN = 'BGGR'    # 支持 'RGGB', 'BGGR', 'GRBG', 'GBRG' (自动对齐到模型的 RG1G2B)
EXPOSURE_RATIO = 10.0     # GT 曝光时间 / LQ 曝光时间 的比值 (用于将暗光 LQ 线性提亮对齐 GT)
# ==============================================================================

def read_raw_frame(filepath, height, width):
    """支持读取裸二进制 .raw/.bin 或 16-bit .tiff/.png"""
    ext = os.path.splitext(filepath)[-1].lower()
    if ext in ['.raw', '.bin']:
        raw = np.fromfile(filepath, dtype=np.uint16)
        assert raw.size == height * width, f"文件大小与分辨率 {width}x{height} 不匹配: {filepath}"
        return raw.reshape((height, width)).astype(np.float32)
    else:
        img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        assert img is not None, f"无法读取图像: {filepath}"
        if img.ndim != 2 or img.shape != (height, width) or img.dtype != np.uint16:
            raise ValueError('Expected a single-channel uint16 Bayer image of the configured size')
        return img.astype(np.float32)

def pack_bayer_to_rg1g2b(raw_2d, pattern='BGGR'):
    """将任意单通道 Bayer (H, W) 严格按预训练模型的 RG1G2B 顺序打包为 (H/2, W/2, 4)"""
    H, W = raw_2d.shape
    if H % 2 or W % 2:
        raise ValueError('Bayer height and width must both be even')
    c00 = raw_2d[0:H:2, 0:W:2]
    c01 = raw_2d[0:H:2, 1:W:2]
    c10 = raw_2d[1:H:2, 0:W:2]
    c11 = raw_2d[1:H:2, 1:W:2]

    pattern = pattern.upper()
    if pattern in ['RGGB', 'RG1G2B']:
        r, g1, g2, b = c00, c01, c10, c11
    elif pattern == 'BGGR':
        b, g2, g1, r = c00, c01, c10, c11
    elif pattern == 'GRBG':
        g1, r, b, g2 = c00, c01, c10, c11
    elif pattern == 'GBRG':
        g2, b, r, g1 = c00, c01, c10, c11
    else:
        raise ValueError(f"不支持的 Bayer 格式: {pattern}")

    return np.stack([r, g1, g2, b], axis=2)  # (H/2, W/2, 4)

def normalize_and_pack(raw_2d, ratio=1.0):
    """扣除黑电平、归一化至 [0, 1] 并打包为 4 通道"""
    if not (np.isfinite([BLACK_LEVEL, WHITE_LEVEL, ratio]).all()
            and WHITE_LEVEL > BLACK_LEVEL >= 0 and ratio > 0):
        raise ValueError('Invalid black/white levels or exposure ratio')
    if not np.isfinite(raw_2d).all() or raw_2d.min() < 0 or raw_2d.max() > WHITE_LEVEL:
        raise ValueError('RAW values exceed configured sensor range; check bit alignment/format')
    norm = (raw_2d - BLACK_LEVEL) / (WHITE_LEVEL - BLACK_LEVEL)
    norm = np.clip(norm * ratio, 0.0, 1.0)
    return pack_bayer_to_rg1g2b(norm, BAYER_PATTERN).astype(np.float32)

def process_scene(lq_raw_dir, gt_raw_dir, out_root, scene_name, gain_tag='100'):
    """处理单个场景的 LQ 序列与 GT 序列"""
    def files_in(folder):
        files = [p for p in glob.glob(os.path.join(folder, '*'))
                 if os.path.isfile(p) and os.path.splitext(p)[1].lower()
                 in ('.raw', '.bin', '.tif', '.tiff', '.png')]
        return sorted(files, key=lambda p: [int(s) if s.isdigit() else s.lower()
                                           for s in re.split(r'(\d+)', os.path.basename(p))])
    lq_files = files_in(lq_raw_dir)
    gt_files = files_in(gt_raw_dir)
    if not scene_name or scene_name in ('.', '..') or '/' in scene_name or '\\' in scene_name:
        raise ValueError('scene_name must be one directory name')
    if not np.isfinite(float(gain_tag)) or float(gain_tag) <= 0:
        raise ValueError('gain_tag must be a positive numeric directory label')
    lq_target = os.path.join(out_root, 'ratio_noisy_all', scene_name, str(gain_tag), 'lq.npy')
    gt_target = os.path.join(out_root, 'ratio_gt', scene_name, 'gt.npy')
    if os.path.exists(lq_target) or os.path.exists(gt_target):
        raise FileExistsError('Output already exists; choose a new scene name')
    if len(lq_files) < 10 or not gt_files:
        raise ValueError('Need at least 10 LQ frames and one GT frame for a static training scene')
    assert len(lq_files) > 0 and len(gt_files) > 0, "未找到 RAW 文件！"

    # 1. 处理暗光带噪序列 LQ: 逐帧打包 -> (T, H/2, W/2, 4)
    lq_list = [normalize_and_pack(read_raw_frame(f, HEIGHT, WIDTH), ratio=EXPOSURE_RATIO) for f in lq_files]
    lq_npy = np.stack(lq_list, axis=0)
    num_frames = lq_npy.shape[0]

    # 2. 处理干净真值 GT: 对多帧长曝光原始 RAW 先求均值消除残余噪声，再打包并复制 T 份与 LQ 帧数对齐
    gt_raw_acc = np.mean([read_raw_frame(f, HEIGHT, WIDTH) for f in gt_files], axis=0)
    gt_single = normalize_and_pack(gt_raw_acc, ratio=1.0)  # (H/2, W/2, 4)
    gt_npy = np.repeat(gt_single[np.newaxis, ...], num_frames, axis=0)  # (T, H/2, W/2, 4)

    # 3. 按 LLRVDDataset 目录规范保存
    lq_save_dir = os.path.join(out_root, 'ratio_noisy_all', scene_name, str(gain_tag))
    gt_save_dir = os.path.join(out_root, 'ratio_gt', scene_name)
    os.makedirs(lq_save_dir, exist_ok=True)
    os.makedirs(gt_save_dir, exist_ok=True)

    np.save(os.path.join(lq_save_dir, 'lq.npy'), lq_npy)
    np.save(os.path.join(gt_save_dir, 'gt.npy'), gt_npy)
    metadata = dict(width=WIDTH, height=HEIGHT, black_level=BLACK_LEVEL,
                    white_level=WHITE_LEVEL, bayer_pattern=BAYER_PATTERN,
                    pack_order='R,G_on_R_row,G_on_B_row,B',
                    exposure_ratio=EXPOSURE_RATIO, input_normalized=True,
                    gt_mode='static_mean_repeated', lq_files=lq_files, gt_files=gt_files)
    with open(os.path.join(lq_save_dir, 'capture_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Packed {scene_name}: {lq_npy.shape}, LQ mean={lq_npy.mean():.4f}, GT mean={gt_npy.mean():.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pack calibrated STATIC paired Bayer RAW, not RGB/ISP output')
    parser.add_argument('--lq-dir', required=True)
    parser.add_argument('--gt-dir', required=True)
    parser.add_argument('--out-root', required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--black-level', type=float, required=True)
    parser.add_argument('--white-level', type=float, required=True)
    parser.add_argument('--bayer-pattern', choices=['RGGB', 'BGGR', 'GRBG', 'GBRG'], required=True)
    parser.add_argument('--exposure-ratio', type=float, required=True)
    parser.add_argument('--static-scene', action='store_true', required=True)
    args = parser.parse_args()
    WIDTH, HEIGHT = args.width, args.height
    BLACK_LEVEL, WHITE_LEVEL = args.black_level, args.white_level
    BAYER_PATTERN, EXPOSURE_RATIO = args.bayer_pattern, args.exposure_ratio
    if WIDTH <= 0 or HEIGHT <= 0 or WIDTH % 2 or HEIGHT % 2:
        parser.error('Width and height must be positive even values')
    process_scene(args.lq_dir, args.gt_dir, args.out_root, args.scene,
                  gain_tag=format(EXPOSURE_RATIO, 'g'))
