"""Regression checks; --models additionally requires the real CUDA/Mamba environment."""
import argparse
import os
import sys
import tempfile
import importlib.util
from pathlib import Path
from pprint import pformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
from mmcv import Config, ConfigDict
from mmcv.runner import load_checkpoint
from mmedit.models import build_model
from mmedit.models.restorers.brve import BRVE
from mmedit.datasets import build_dataset
from mmedit.datasets.pipelines.llrvd_pipeline import (
    rescale, LLRVDTrainPipeline, LLRVDValPipeline, LLRVDTestPipeline)


def expect_error(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('Expected invalid input to be rejected')


def check_data():
    x = np.full((12, 32, 40, 4), 0.25, dtype=np.float32)
    raw = x * (15360 - 512) + 512
    a, b = rescale(raw, raw, 2)
    np.testing.assert_allclose(a, 0.5)
    np.testing.assert_allclose(b, 0.25)
    results = dict(lq=x, gt=x.copy(), key='scene/10', lq_path='lq',
                   gt_path='gt', sequence_length=12, num_input_frames=10)
    for pipe in [LLRVDTrainPipeline((16, 16), input_normalized=True),
                 LLRVDValPipeline((16, 16), 10, input_normalized=True),
                 LLRVDTestPipeline(input_normalized=True)]:
        got = pipe(results)
        assert got['lq'].shape[1] == 4
        assert torch.all(got['lq'] == 0.25) and torch.all(got['gt'] == 0.25)
    expect_error(lambda: rescale(x * float('nan'), x, 10, True))
    expect_error(lambda: rescale(x * 8, x, 10, True))
    expect_error(lambda: LLRVDTrainPipeline((64, 64), input_normalized=True)(results))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'lq/scene/10').mkdir(parents=True)
        (root / 'gt/scene').mkdir(parents=True)
        np.save(str(root / 'lq/scene/10/lq.npy'), x)
        np.save(str(root / 'gt/scene/gt.npy'), x)
        (root / 'scenes.txt').write_text('scene\n')
        ds = build_dataset(dict(type='LLRVDDataset', lq_folder=str(root / 'lq'),
            gt_folder=str(root / 'gt'), ann_file=str(root / 'scenes.txt'),
            pipeline=[dict(type='LLRVDTestPipeline', input_normalized=True)], test_mode=True))
        assert ds[0]['lq'].shape == (12, 4, 32, 40)
        score = ds.evaluate([dict(gain='10', eval_result=dict(PSNR=30.0))])
        assert score['PSNR'] == 30.0
        del ds  # Release mmap files before TemporaryDirectory cleanup on Windows.
    print('PASS: raw/normalized pipelines, invalid data, dataset paths and custom gain')


class IdentityVideo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape)
        return x


def check_windows():
    model = BRVE.__new__(BRVE)
    torch.nn.Module.__init__(model)
    model.clip_length = 50
    for mode in [{}, dict(pad=8), dict(tile=24, tile_overlap=8)]:
        model.test_cfg = ConfigDict(temporal_window=10, temporal_overlap=5, **mode)
        for t in [2, 7, 10, 11, 17, 50, 51]:
            model.generator = IdentityVideo()
            x = torch.rand(1, t, 4, 33, 41)
            y = model.forward_test(x)['output']
            assert y.shape == x.shape and torch.allclose(x, y, atol=1e-6)
            assert max(shape[1] for shape in model.generator.calls) <= 10
            if not mode and t == 50:
                assert len(model.generator.calls) == 9
    model.test_cfg = ConfigDict(temporal_window=10, temporal_overlap=10)
    expect_error(lambda: model.forward_test(x))
    print('PASS: short/odd/full windows, 50-frame nine-window coverage, pad/tile dispatch')


def check_configs():
    names = ['BRVE_LLRVD_original.py', 'BRVE_LLRVD_ssm.py',
             'BRVE_LLRVD_ssm_csa.py', 'BRVE_SC465SL_ssm_csa.py',
             'BRVE_SC465SL_ssm_csa_full.py']
    for name in names:
        cfg = Config.fromfile(str(ROOT / 'configs' / name))
        assert cfg.test_cfg.temporal_window == 10 and cfg.test_cfg.temporal_overlap == 5
        assert cfg.data.test.pipeline[0]['type'] == 'LLRVDTestPipeline'
        assert cfg.train_cfg.use_virtual_noise is False
        if 'SC465SL' in name:
            assert cfg.strict_load and cfg.resume_from is None
            for split in ['train', 'val', 'test']:
                assert cfg.data[split].pipeline[0]['input_normalized'] is True
            assert cfg.data.val.pipeline[0]['type'] == 'LLRVDTestPipeline'
        # Same stdlib serialization as tools/train.py, without the MMCV/YAPF mismatch.
        with tempfile.TemporaryDirectory() as tmp:
            target = str(Path(tmp) / 'resolved.py')
            text = '\n\n'.join('{} = {}'.format(k, pformat(v, width=100))
                               for k, v in cfg._cfg_dict.to_dict().items()) + '\n'
            Path(target).write_text(text, encoding='utf-8')
            assert Config.fromfile(target).model == cfg.model
    print('PASS: five merged configs and config dump/reload')


def check_packer():
    spec = importlib.util.spec_from_file_location('pack_sc465sl_check', str(ROOT / 'tools/pack_sc465sl_raw.py'))
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    expected = np.array([1, 2, 3, 4], dtype=np.float32)
    for pattern, tile in [('RGGB', [[1, 2], [3, 4]]), ('BGGR', [[4, 3], [2, 1]]),
                          ('GRBG', [[2, 1], [4, 3]]), ('GBRG', [[3, 4], [1, 2]])]:
        np.testing.assert_array_equal(pack.pack_bayer_to_rg1g2b(np.array(tile), pattern)[0, 0], expected)
    pack.BLACK_LEVEL, pack.WHITE_LEVEL = 100., 1100.
    pack.WIDTH, pack.HEIGHT, pack.BAYER_PATTERN, pack.EXPOSURE_RATIO = 4, 4, 'RGGB', 2.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'lq').mkdir()
        (root / 'gt').mkdir()
        for index in range(1, 11):
            np.full((4, 4), 100 + index * 10, dtype=np.uint16).tofile(str(root / 'lq' / f'{index}.raw'))
        np.full((4, 4), 200, dtype=np.uint16).tofile(str(root / 'gt/1.raw'))
        pack.process_scene(str(root / 'lq'), str(root / 'gt'), str(root / 'out'), 'scene', '2')
        lq = np.load(str(root / 'out/ratio_noisy_all/scene/2/lq.npy'))
        gt = np.load(str(root / 'out/ratio_gt/scene/gt.npy'))
        assert lq.shape == gt.shape == (10, 2, 2, 4)
        np.testing.assert_allclose(lq[:, 0, 0, 0], np.arange(1, 11) * .02)
        np.testing.assert_allclose(gt, .1)
        assert (root / 'out/ratio_noisy_all/scene/2/capture_metadata.json').exists()
        try:
            pack.process_scene(str(root / 'lq'), str(root / 'gt'), str(root / 'out'), 'scene', '2')
        except FileExistsError:
            pass
        else:
            raise AssertionError('Packer overwrote existing data')
    print('PASS: four Bayer orders, natural frame ordering, single normalization, metadata, overwrite guard')


def check_models(source_root, all_models):
    cases = [('BRVE_LLRVD_original.py', 'pretrained_models/BRVE_LLRVD.pth')]
    if all_models:
        cases += [('BRVE_LLRVD_spatial_ssm.py', 'work_dirs/brve_spatial_ssm_100k_nq5EQplG/iter_100000.pth'),
                  ('BRVE_LLRVD_spatial_ssm_csa_finetune.py', 'work_dirs/brve_spatial_ssm_csa_10k_7hRKpW6N/iter_8000.pth'),
                  ('BRVE_LLRVD_ssm_csa.py', 'work_dirs/brve_ssm_csa_full_llrvd/iter_20000.pth')]
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the model smoke checks')
    for name, checkpoint in cases:
        cfg = Config.fromfile(str(ROOT / 'configs' / name))
        model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
        load_checkpoint(model, str(source_root / checkpoint), map_location='cpu', strict=True)
        model = model.cuda().eval()
        with torch.no_grad():
            x = torch.rand(1, 10, 4, 64, 64, device='cuda')
            y = model.generator(x)
            assert y.shape == x.shape and torch.isfinite(y).all()
        print('PASS: strict load and real CUDA forward:', checkpoint)
        del model, x, y
        torch.cuda.empty_cache()
    if all_models:
        cfg = Config.fromfile(str(ROOT / 'configs/BRVE_SC465SL_ssm_csa.py'))
        model = build_model(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)
        load_checkpoint(model, str(source_root / cfg.load_from), map_location='cpu', strict=True)
        model = model.cuda().train()
        assert sum(p.numel() for p in model.generator.parameters() if p.requires_grad) == 2124
        x = torch.rand(1, 10, 4, 32, 32, device='cuda')
        optimizer = torch.optim.Adam([p for p in model.generator.parameters() if p.requires_grad], lr=1e-4)
        frozen = {k: p.detach().clone() for k, p in model.generator.named_parameters() if not p.requires_grad}
        result = model.train_step(dict(lq=x, gt=x), dict(generator=optimizer))
        assert all(torch.isfinite(p).all() for p in model.generator.parameters())
        assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0
                   for p in model.generator.parameters() if p.requires_grad)
        assert all(torch.equal(p, frozen[k]) for k, p in model.generator.named_parameters() if k in frozen)
        print('PASS: real frozen-CSA train_step, 2124 trainable parameters, backbone unchanged')


def check_real_data(config):
    cfg = Config.fromfile(config)
    scenes = {}
    for split in ['train', 'val', 'test']:
        ann = Path(cfg.data[split].ann_file)
        rows = [s.strip() for s in ann.read_text().splitlines() if s.strip()]
        if not rows or len(rows) != len(set(rows)):
            raise ValueError(f'Empty or duplicate scene list: {ann}')
        scenes[split] = set(rows)
    if any(scenes[a] & scenes[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Scene leakage across train/validation/test splits')
    for split in ['train', 'val', 'test']:
        ds = build_dataset(cfg.data[split])
        # Test pipeline checks complete arrays, not only one sampled crop.
        for info in ds.data_infos:
            lq = np.load(os.path.join(info['lq_path'], 'lq.npy'), mmap_mode='r')
            gt = np.load(os.path.join(info['gt_path'], 'gt.npy'), mmap_mode='r')
            if lq.shape != gt.shape or lq.ndim != 4 or lq.shape[-1] != 4:
                raise ValueError('Mismatched RAW arrays: ' + info['key'])
            if lq.shape[0] < (10 if split == 'train' else 2):
                raise ValueError('Not enough frames: ' + info['key'])
            for label, array in [('lq', lq), ('gt', gt)]:
                if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                    raise ValueError('Invalid normalized ' + label + ': ' + info['key'])
                if not np.any(array > 0):
                    raise ValueError('All-zero ' + label + ': ' + info['key'])
            print(split, info['key'], lq.shape, 'means', float(lq.mean()), float(gt.mean()))
        assert len(ds) > 0
        ds[0]
    print('PASS: real paired data and scene split checks (not a camera calibration)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT, help='Root containing trained checkpoints')
    parser.add_argument('--models', action='store_true', help='Real CUDA/Mamba checks for all four weights')
    parser.add_argument('--baseline', action='store_true', help='Original BRVE CUDA/weight check only')
    parser.add_argument('--data-config', help='After capture: inspect all real arrays and scene splits')
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_configs()
    check_data()
    check_windows()
    check_packer()
    if args.models or args.baseline:
        check_models(args.source_root, args.models)
    if args.data_config:
        check_real_data(args.data_config)
    print('ALL REQUESTED CHECKS PASSED')
