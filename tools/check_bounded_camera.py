"""在项目根目录运行。默认只查噪声与 CSA；--model 再查真实 CUDA 训练及分块推理。"""
import argparse
import importlib.util
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def module(name):
    path = ROOT / 'mmedit/models/backbones' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_components():
    torch.manual_seed(31)
    Camera = module('bounded_camera').BoundedCamera
    old, cam = Camera(), Camera(include_sidd=True)
    assert len(old.records) == 46 and len(cam.records) == 54
    assert torch.equal(cam.records[:46], old.records) and cam.profiles[:4] == old.profiles
    assert cam.profiles[4:] == ('Google Pixel', 'Motorola Nexus 6')
    for idx, name in enumerate(cam.profiles):
        p = cam.sample(12000, 'cpu', idx)
        rows = cam.records[cam.ids == idx]
        matches = (p[:, None] == rows).all(-1)
        assert matches.sum(1).eq(1).all() and matches.any(0).all()
        high = cam.iso[cam.ids == idx] >= 12800
        rate = matches[:, high].any(1).float().mean()
        expected = high.sum() * .25 / ((~high).sum() + high.sum() * .25)
        assert abs(rate - expected) < .02
        print(name, 'records:', len(rows), 'high ISO fraction:', round(float(rate),3))

    # 同片段两个灰阶分别核对方差；配错批内参数、重复增益或方差/标准差混用会失败。
    clean = torch.full((8, 4, 4, 64, 96), 0.20)
    clean[..., 48:] = 0.50
    noisy, params = cam(clean)
    for x, region in [(0.20, slice(0, 48)), (0.50, slice(48, 96))]:
        residual = (noisy - clean)[..., region].transpose(1, 2).flatten(2)
        target = (params[:, :3] * x + params[:, 3:])[:, [0,1,1,2]]
        assert ((residual.var(2) / target - 1).abs() < 0.09).all()

    csa = module('video_csa').VideoCSA(8, camera_condition=True).eval()
    x = torch.randn(2, 3, 8, 8, 8)
    pair = params[:2]
    assert torch.equal(csa(x), csa(x, camera_params=pair))
    csa(x, camera_params=pair).square().mean().backward()
    w = csa.noise_affine.weight
    assert w.grad.abs().sum() > 0
    with torch.no_grad():
        w.add_(w.grad, alpha=-0.1)
    assert not torch.equal(csa(x, camera_params=pair), csa(x, camera_params=pair.flip(0)))
    print('PASS: effective noise, tail frequency, identity initialization and condition gradient')


def check_mixed():
    cam = module('bounded_camera').BoundedCamera()
    gt = torch.full((1, 3, 4, 32, 32), 0.45)
    real = torch.full_like(gt, 0.11).requires_grad_()
    real_gain = torch.nn.Parameter(torch.tensor(1.0))
    gains = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(1.0)) for _ in cam.profiles])
    active = []
    def routed(lq, camera_params=None, camera_id=None):
        if camera_id is None:
            assert lq is real and camera_params is None
            return lq * real_gain
        active.append(camera_id)
        # 核对同一编号生成参数、选择分支；不同工作点必须落在同一条指定曲线上。
        choices = cam.records[cam.ids == camera_id]
        assert (choices == camera_params[0]).all(1).any()
        return lq * gains[camera_id]
    losses = cam.paired_step(routed, torch.nn.MSELoss(), real, gt)['losses']
    assert torch.allclose(losses['loss_real'], 0.5 * (real - gt).square().mean())
    sum(losses.values()).backward()
    assert real.grad.abs().sum() > 0 and real_gain.grad.abs() > 0
    assert len(active) == 1 and [i for i,g in enumerate(gains) if g.grad is not None] == active
    print('PASS: real RAW contributes gradients, synthetic parameters match the routed camera')


def check_global_condition():
    # 相同随机种子重放真实合成过程，检查变化只发生在传给模型的系数上。
    cam = module('bounded_camera').BoundedCamera(mix_global_condition=True)
    gt = torch.full((64, 2, 4, 8, 8), 0.4)
    real = torch.zeros_like(gt)
    torch.manual_seed(41)
    idx = int(torch.randint(len(cam.profiles), ()).item())
    expected, params = cam(gt, camera_id=idx)
    rgb = params.reshape(-1, 2, 3)
    mean = rgb[:, :, [0, 1, 1, 2]].mean(-1, keepdim=True).expand_as(rgb).reshape_as(params)
    def verify(lq, camera_params=None, camera_id=None):
        if camera_id is None:
            assert lq is real and camera_params is None
        else:
            assert camera_id == idx and torch.equal(lq, expected)
            full = (params == camera_params).all(1)
            global_pair = torch.isclose(mean, camera_params, rtol=1e-6, atol=0).all(1)
            assert (full | global_pair).all() and full.any() and global_pair.any()
        return lq
    torch.manual_seed(41)
    cam.paired_step(verify, torch.nn.MSELoss(), real, gt)
    print('PASS: full and global conditions share the same original noisy RAW')


def check_model():
    from mmcv import Config
    from mmedit.models import build_model
    cfg = Config.fromfile(str(ROOT / 'configs/BRVE_LLRVD_sidd_global.py'))
    model = build_model(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg).cuda()
    assert len(model.generator.virtual_adapters) == len(model.noise_generator.profiles) == 6
    torch.manual_seed(11)
    x = torch.rand(1, 3, 4, 32, 32, device='cuda')
    # 做一次真正反传；训练会随机遮蔽条件，因此允许少数重试。
    w = model.generator.csa_feat.noise_affine.weight
    for _ in range(8):
        model.zero_grad(set_to_none=True)
        losses = model(lq=x * 0.6, gt=x)['losses']
        assert set(losses) == {'loss_real', 'loss_virtual'}
        loss = sum(losses.values())
        loss.backward()
        if w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0:
            break
    else:
        raise AssertionError('Missing condition gradient in real BRVE')
    # 每步只有一组虚拟 CSA 接收梯度；新相机微调不能更新虚拟分支或主干。
    active = [any(p.grad is not None for p in group.parameters())
              for group in model.generator.virtual_adapters]
    assert sum(active) == 1 and model.generator.csa_feat.gamma.grad is not None
    model.generator.freeze_for_csa_finetune()
    assert all(p.requires_grad == name.startswith(('csa_feat.', 'csa_ssm.', 'csa_out.'))
               for name, p in model.generator.named_parameters())
    with torch.no_grad():
        w.add_(w.grad / w.grad.norm(), alpha=-0.05)
    model.eval()
    model.test_cfg.update(dict(tile=24, tile_overlap=8, temporal_window=2,
                               temporal_overlap=1, metrics=[]))
    params = [[0.003, 0.000016]]
    blind = model(lq=x, test_mode=True)['output']
    known = model(lq=x, camera_params=params, test_mode=True)['output']
    model.test_cfg.camera_by_iso = {'3200': params[0]}
    table = model(lq=x, meta=[dict(key='scene1_ISO3200/1')], test_mode=True)['output']
    assert torch.isfinite(known).all() and not torch.equal(known, blind)
    assert torch.allclose(table, known, rtol=1e-4, atol=1e-5)
    print('PASS: real BRVE backward, blind and calibrated window/tile inference (no weights saved)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', action='store_true')
    args = parser.parse_args()
    check_components()
    check_mixed()
    check_global_condition()
    if args.model:
        check_model()
