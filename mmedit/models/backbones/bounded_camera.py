import csv
from pathlib import Path

import torch
from torch import nn


class BoundedCamera(nn.Module):
    """从真实机型逐 ISO 的 RGB 方差记录采样，整段视频共享同一条记录。"""

    # 顺序也是权重里 CSA 的编号；改顺序会改变 checkpoint 语义。
    profiles = ('EOS 5D Mark IV', 'EOS 700D', 'EOS 70D', 'D850')
    sidd_profiles = ('Google Pixel', 'Motorola Nexus 6')

    @classmethod
    def profile_names(cls, include_sidd):
        return cls.profiles + cls.sidd_profiles if include_sidd else cls.profiles

    def __init__(self, mix_global_condition=False, include_sidd=False):
        super().__init__()
        self.mix_global_condition = mix_global_condition
        with Path(__file__).with_name('camera_iso.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        if include_sidd:
            # 只在六机实验中追加两个编号，四机实验可继续严格加载原权重。
            self.profiles = self.profile_names(True)
            with Path(__file__).with_name('camera_iso_sidd.csv').open(encoding='utf8') as f:
                rows.extend(csv.DictReader(f))
        keys = [(r['model'], int(r['iso'])) for r in rows]
        if len(set(keys)) != len(rows) or set(r[0] for r in keys) != set(self.profiles):
            raise ValueError('Duplicate ISO record or wrong camera list')
        coefs = torch.tensor([[float(r[k]) for k in ('a_r','a_g','a_b','b_r','b_g','b_b')]
                              for r in rows], dtype=torch.float32)
        if not (torch.isfinite(coefs) & (coefs > 0)).all():
            raise ValueError('Invalid calibrated coefficients')
        # 非持久 buffer 随模型上 GPU，来源表不冒充可训练权重。
        self.register_buffer('records', coefs, persistent=False)
        self.register_buffer('ids', torch.tensor([self.profiles.index(k) for k,_ in keys]), persistent=False)
        self.register_buffer('iso', torch.tensor([i for _,i in keys]), persistent=False)

    def sample(self, batch, device, camera_id=None):
        ids = (torch.randint(len(self.profiles), (batch,), device=device) if camera_id is None
               else torch.full((batch,), camera_id, dtype=torch.long, device=device))
        # 高 ISO 档只降采样频率，不修改标定值，不在两个机型/档位之间插值。
        weights = (ids[:, None] == self.ids) * torch.where(self.iso >= 12800, 0.25, 1.0)
        index = torch.multinomial(weights, 1).squeeze(1)
        return self.records[index]

    @torch.no_grad()
    def forward(self, clean, camera_id=None):
        if clean.ndim != 5 or clean.shape[2] != 4 or clean.shape[1] < 1:
            raise ValueError('Expected normalized packed RAW [B,T,4,H,W]')
        if not torch.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1:
            raise ValueError('Expected finite clean RAW in [0,1]')
        batch, frames, channels, height, width = clean.shape
        params = self.sample(batch, clean.device, camera_id)
        # 表里是 RGB；BRVE 的 packed RAW 排列是 R,G1,G2,B。两绿共用绿色系数。
        a, b = [v[:, [0, 1, 1, 2], None, None] for v in params.chunk(2, dim=1)]
        noisy = []
        for t in range(frames):
            # 来源表没有行噪、帧间相关标定；这里只合成已知的 P-G 二阶统计量。
            shot = torch.poisson(clean[:, t].float() / a) * a
            read = torch.randn_like(shot) * b.sqrt()
            noisy.append((shot + read).clamp(0, 1))
        return torch.stack(noisy, dim=1).to(clean.dtype), params

    def paired_step(self, generator, pixel_loss, real_lq, gt, real_params=None, conditioned=True):
        # 每步只抽一台虚拟相机，同一裁剪、同一 GT 同时监督真实与合成两路。
        camera_id = int(torch.randint(len(self.profiles), ()).item())
        target = gt.expand(-1, real_lq.size(1), -1, -1, -1) if gt.size(1) == 1 else gt
        if target.shape != real_lq.shape:
            raise ValueError('Expected aligned packed RAW clips [B,T,4,H,W]')
        synth, params = self(target, camera_id=camera_id)
        if conditioned and self.mix_global_condition:
            # 图像已用逐色系数合成。每段以一半概率只告知全局近似值，按 Bayer 像素数给绿色双倍权重。
            rgb = params.reshape(-1, 2, 3)
            pair = (rgb[:, :, 0] + 2 * rgb[:, :, 1] + rgb[:, :, 2]) / 4
            shared = pair.unsqueeze(-1).expand_as(rgb).reshape_as(params)
            params = torch.where(torch.rand(len(params), 1, device=params.device) < 0.5, shared, params)
        # 仅虚拟相机组使用同一套噪声和损失，网络只看到 RAW。
        real_out = generator(real_lq, camera_params=real_params) if conditioned else generator(real_lq)
        synth_out = generator(synth, camera_params=params, camera_id=camera_id) if conditioned else generator(synth)
        # runner 会将所有 loss_* 相加；日志两项是各自的加权贡献。
        losses = dict(loss_real=0.5 * pixel_loss(real_out, target),
                      loss_virtual=0.5 * pixel_loss(synth_out, target))
        return dict(losses=losses, num_samples=len(gt),
                    results=dict(lq=real_lq.detach().cpu(), gt=gt.detach().cpu(),
                                 output=real_out.detach().cpu()))
