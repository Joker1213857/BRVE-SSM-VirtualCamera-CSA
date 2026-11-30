"""主消融冒烟检查：原版权重等价性、训练入口反传、严格加载推理权重。"""
import argparse
from pathlib import Path
import sys

import torch
from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmedit.models import build_model


def build(group, device, training=True):
    cfg = Config.fromfile(str(ROOT / 'configs' / f'BRVE_LLRVD_{group}.py'))
    return build_model(cfg.model, train_cfg=cfg.train_cfg if training else None,
                       test_cfg=cfg.test_cfg).to(device)


def check(shift_only):
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    clip = torch.rand(1, 4, 4, 32, 32, device=device)
    state = torch.load(ROOT / 'pretrained_models/BRVE_LLRVD.pth', map_location='cpu')['state_dict']
    original = build('original', device, False).eval()
    shift = build('shift_virtual', device, False).eval()
    # 同一权重和输入，核对四帧递推（包含一次以上的移位窗口）。
    original.load_state_dict(state, strict=True)
    shift.load_state_dict(state, strict=True)
    with torch.no_grad():
        torch.testing.assert_close(shift.generator(clip), original.generator(clip), rtol=0, atol=0)
    print('PASS: strict baseline checkpoint, identical ShiftEncoder output', flush=True)
    groups = ['shift_virtual', 'shift_virtual_csa']
    if not shift_only:
        groups.extend(['spatial_ssm', 'sidd_global'])
    for group in groups:
        model = build(group, device)
        optimizer = torch.optim.Adam(model.generator.parameters(), lr=2e-4)
        before = model.generator.conv_out.weight.detach().clone()
        result = model.train_step(dict(lq=clip, gt=clip * 0.7), dict(generator=optimizer))
        logs = result['log_vars']
        expected = {'loss_pix'} if group == 'spatial_ssm' else {'loss_real', 'loss_virtual'}
        assert {k for k in logs if k.startswith('loss_')} == expected
        assert all(torch.isfinite(torch.tensor(logs[k])) and logs[k] > 0 for k in expected)
        assert not torch.equal(model.generator.conv_out.weight, before)
        if group != 'spatial_ssm':
            assert len(model.noise_generator.profiles) == 6
        if group in ('shift_virtual_csa', 'sidd_global'):
            assert len(model.generator.virtual_adapters) == 6
            assert sum(any(p.grad is not None for p in adapter.parameters())
                       for adapter in model.generator.virtual_adapters) == 1
        else:
            assert not model.generator.use_csa
        # 部署时不建立虚拟相机；训练状态字典仍须可严格加载。
        build(group, device, False).load_state_dict(model.state_dict(), strict=True)
        print('PASS:', group, sorted(expected), 'train_step and strict inference load', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shift-only', action='store_true', help='仅在缺少 Mamba 的环境检查 Shift 分组')
    check(parser.parse_args().shift_only)
