# -*- coding: utf-8 -*-
"""统计 BRVE 生成器的参数量、权重大小、推理时间和峰值显存。

时间统计只覆盖一次 10 帧 128x128 RAW patch 的网络前向，不包含磁盘读取、切块、
ISP 和 PSNR/SSIM 计算。这样原版和改进版使用的是同一口径。
"""

import argparse
import inspect
import io
import json
import time

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmedit.models import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--camera", type=float, nargs=2, metavar=("A", "B"))
    parser.add_argument("--out", default="efficiency.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames < 2 or args.warmup < 0 or args.runs < 1:
        raise ValueError("frames must be >= 2, warmup >= 0 and runs >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for latency and peak-memory statistics")

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"),
                        test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
    model.cuda().eval()
    generator = model.generator

    # 参数量按当前 checkpoint 的完整生成器统计，另列出仍可训练的参数量。
    params = sum(p.numel() for p in generator.parameters())
    trainable = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    state = generator.state_dict()
    payload = io.BytesIO()
    torch.save(state, payload)
    input_tensor = torch.randn(1, args.frames, 4, args.height, args.width,
                               device="cuda")
    kwargs = {}
    if args.camera is not None:
        # CRVD 的一对传感器级参数由模型内部广播到 RGB 三个通道。
        if "camera_params" not in inspect.signature(generator.forward).parameters:
            raise ValueError("the selected generator does not accept camera_params")
        kwargs["camera_params"] = [list(args.camera)]

    def run_once():
        with torch.inference_mode():
            generator(input_tensor, **kwargs)

    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(args.runs):
        start = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - start) * 1000.0)

    result = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "input": [1, args.frames, 4, args.height, args.width],
        "camera_condition": args.camera is not None,
        "params": params,
        "trainable_params": trainable,
        "generator_state_payload_mib": len(payload.getvalue()) / 2**20,
        "checkpoint_file_mib": __import__("os").path.getsize(args.checkpoint) / 2**20,
        "latency_ms_mean": sum(elapsed) / len(elapsed),
        "latency_ms_median": sorted(elapsed)[len(elapsed) // 2],
        "latency_ms_per_frame_mean": sum(elapsed) / len(elapsed) / args.frames,
        "peak_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
