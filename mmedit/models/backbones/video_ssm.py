from mamba_ssm import Mamba
import torch.nn as nn

class VideoSSMBlock(nn.Module):
    """
    受 DarkVRAI 的 BOSS 启发，将 Mamba SSM 引入 BNN 视频降噪框架。
    插在 BNN 主干的特征提取后，作为帧间时序建模层。
    本身为全精度，不影响 BNN 主干的推理效率。
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, spatial_context=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,   # 状态维度，控制长程记忆容量
            d_conv=d_conv,     # 局部卷积窗口
            expand=expand,     # 通道扩展比例
        )

        # 零初始化使空间分支初始贡献为零，旧配置不创建额外参数。
        self.spatial = None
        if spatial_context:
            self.spatial = nn.Conv2d(d_model, d_model, 3, padding=1,
                                     groups=d_model, bias=False)
            nn.init.zeros_(self.spatial.weight)

    def forward(self, feats):
        # feats: (B, T, C, H, W)
        B, T, C, H, W = feats.shape
        # 每帧先融合每个位置周围的 3×3 邻域，再按位置沿时间扫描。
        if self.spatial is not None:
            local = self.spatial(feats.reshape(B * T, C, H, W))
            feats = feats + local.reshape(B, T, C, H, W)
        # 空间维度展平，沿时序方向做 SSM（必须加 .contiguous()）
        x = feats.permute(0, 3, 4, 1, 2).contiguous().reshape(B * H * W, T, C)
        x = x + self.mamba(self.norm(x))   # 残差连接
        x = x.reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()
        return x