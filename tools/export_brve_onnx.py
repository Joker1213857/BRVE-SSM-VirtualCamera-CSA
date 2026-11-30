"""导出 BRVE 的固定时间窗口推理图，并用 ONNXRuntime 做数值核对。

第一轮只导出共享 CSA 分支。输入是
    lq:            [B, T, 4, H, W]
    camera_params: [B, 6]，顺序为 a_r,a_g,a_b,b_r,b_g,b_b

camera_id 选择的是 Python ModuleList 分支，暂不放进第一轮 ONNX 图。
"""

import argparse
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from mmcv import Config
from mmcv.runner import load_checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmedit.models import build_model


class BRVEONNXWrapper(nn.Module):
    """把 MMEditing 的 BRVE 包装成 ONNX 需要的纯 Tensor 接口。"""

    def __init__(self, model):
        super().__init__()
        self.generator = model.generator

    def forward(self, lq, camera_params):
        # 固定使用共享 CSA，避免把 camera_id 的 Python 分支导入 ONNX。
        return self.generator(lq, camera_params=camera_params)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--output', default='brve_shared_csa.onnx')
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--height', type=int, default=128)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--opset', type=int, default=11)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames < 3:
        raise ValueError('--frames 至少为 3，ShiftClipEncoder 需要三帧输入')

    cfg = Config.fromfile(args.config)
    if hasattr(cfg.model, 'pretrained'):
        cfg.model.pretrained = None

    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    wrapper = BRVEONNXWrapper(model).eval()

    # 使用固定形状先跑通导出。动态 H/W 放到第一轮成功后再加入。
    lq = torch.rand(1, args.frames, 4, args.height, args.width)
    camera_params = torch.tensor(
        [[1.48630231465922e-05, 1.26190059530607e-05,
          3.28843757715754e-05, 2.21702595770969e-08,
          1.78812899404473e-08, 1.7179942861664e-08]],
        dtype=torch.float32)

    with torch.no_grad():
        torch_output = wrapper(lq, camera_params)

    torch.onnx.export(
        wrapper,
        (lq, camera_params),
        args.output,
        input_names=['lq', 'camera_params'],
        output_names=['output'],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    onnx.checker.check_model(onnx.load(args.output))
    session = ort.InferenceSession(args.output, providers=['CPUExecutionProvider'])
    ort_output = session.run(
        ['output'],
        {'lq': lq.numpy(), 'camera_params': camera_params.numpy()},
    )[0]

    reference = torch_output.numpy()
    max_abs_error = float(np.max(np.abs(reference - ort_output)))
    mean_abs_error = float(np.mean(np.abs(reference - ort_output)))
    np.testing.assert_allclose(reference, ort_output, rtol=1e-3, atol=1e-4)
    print(f'PASS: ONNX checker and ONNXRuntime inference')
    print(f'output: {args.output}')
    print(f'shape: {ort_output.shape}')
    print(f'max_abs_error: {max_abs_error:.6g}')
    print(f'mean_abs_error: {mean_abs_error:.6g}')


if __name__ == '__main__':
    main()
