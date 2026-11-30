# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class VideoCSA(nn.Module):
    """
    模块3：Video Camera-Specific Adapter (轻量级视频跨相机适配器)
    支持训练-测试分辨率自适应对齐 (Local Windowed Gate)，完美兼容已训练权重。
    """
    def __init__(self, channels=24, reduction=4, train_patch_size=128, camera_condition=False):
        super().__init__()
        # 仅浅层 CSA 接收标定量；零初始化使挂载时保持原模型输出。
        self.noise_affine = nn.Linear(7, 2 * channels, bias=False) if camera_condition else None
        if self.noise_affine is not None:
            nn.init.zeros_(self.noise_affine.weight)
        self.channels = channels
        self.train_patch_size = train_patch_size
        mid_c = max(channels // reduction, 4)

        # 1. 传感器静态通道仿射校准参数
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        # 2. 时序感知残差瓶颈适配器
        self.down_proj = nn.Conv3d(channels, mid_c, kernel_size=1, bias=True)
        self.temporal_dwconv = nn.Conv3d(
            mid_c, mid_c, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=mid_c, bias=True
        )
        self.act = nn.GELU()
        self.up_proj = nn.Conv3d(mid_c, channels, kernel_size=1, bias=True)

        # 3. 相机噪声强度自适应门控 (权重 key 与之前 100% 保持一致)
        self.cam_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, mid_c, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid_c, channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 零初始化，确保刚挂载时恒等映射
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def _compute_gate(self, feat_calib):
        """
        训练时 (H,W <= 128) 使用全局池化；
        测试大图时 (如 700x1300) 自动按 128x128 局部网格计算门控并平滑插值，消除训练-测试尺度失配。
        """
        B, C, T, H, W = feat_calib.shape
        ps = self.train_patch_size
        if H <= ps and W <= ps:
            return self.cam_gate(feat_calib)

        # 计算局部网格尺寸 (例如 700x1300 -> 5x10 网格，每个网格对应约 128x128 区域)
        gh = max(1, round(H / ps))
        gw = max(1, round(W / ps))
        pooled = F.adaptive_avg_pool3d(feat_calib, (1, gh, gw))
        # 复用 self.cam_gate[1:] 的 1x1x1 卷积层计算每个局部网格的门控值
        gate_grid = self.cam_gate[1:](pooled)  # (B, C, 1, gh, gw)
        # 双线性平滑插值回原图尺寸 (B, C, 1, H, W)
        # gate = F.interpolate(gate_grid.squeeze(2), size=(H, W), mode='bilinear', align_corners=False).unsqueeze(2)
        
        gate_2d = gate_grid.reshape(gate_grid.shape[0], gate_grid.shape[1], gh, gw)
        gate= F.interpolate(gate_2d, size=(H, W), mode='bilinear', align_corners=False).unsqueeze(2)
        return gate

    def forward(self, x, num_frames=None, camera_params=None, condition_layer=None):
        is_4d = (x.dim() == 4)
        if is_4d:
            assert num_frames is not None, "当输入为 4D (B*T, C, H, W) 时必须提供 num_frames (T)"
            BT, C, H, W = x.shape
            B = BT // num_frames
            T = num_frames
            x_5d = x.view(B, T, C, H, W)
        else:
            B, T, C, H, W = x.shape
            x_5d = x

        feat = x_5d.permute(0, 2, 1, 3, 4).contiguous()

        # Step 1: 静态传感器通道仿射变换
        feat_calib = feat * self.gamma.unsqueeze(2) + self.beta.unsqueeze(2)

        if camera_params is not None:
            # 标定量的含义在各相机间相同，使用所有分支共享的映射。
            layer = self.noise_affine if condition_layer is None else condition_layer
            if layer is None:
                raise ValueError('Enable camera_condition to pass camera_params')
            p = torch.as_tensor(camera_params, device=feat.device, dtype=torch.float32)
            if p.shape == (B, 2):
                # 只有一对传感器级标定值时，在 RGB 上广播；不从目标 GT 估参。
                p = torch.cat((p[:, :1].expand(-1, 3), p[:, 1:].expand(-1, 3)), dim=1)
            if p.shape != (B, 6) or not torch.isfinite(p).all() or not (p > 0).all():
                raise ValueError('Expected positive finite [B,2] or [B,6] noise profile')
            v = torch.cat((p[:, :3].log10() + 2.5, p[:, 3:].log10() * 0.5 + 2.5,
                           torch.ones_like(p[:, :1])), dim=1)
            if self.training:
                v = v * (torch.rand(B, 1, device=feat.device) >= 0.15)
            scale, bias = layer(v.to(layer.weight.dtype)).to(feat.dtype).chunk(2, dim=1)
            feat_calib = feat_calib * (1 + scale[:, :, None, None, None]) + bias[:, :, None, None, None]

        # Step 2: 时序残差调制 + 分辨率自适应门控
        delta = self.down_proj(feat_calib)
        delta = self.act(self.temporal_dwconv(delta))
        delta = self.up_proj(delta)
        gate = self._compute_gate(feat_calib)

        out = feat_calib + delta * gate

        out = out.permute(0, 2, 1, 3, 4).contiguous()
        if is_4d:
            out = out.view(BT, C, H, W)
        return out