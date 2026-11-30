# Original BRVE architecture from repository HEAD; parameter names preserved.
import torch
import torch.nn as nn
from mmedit.models.registry import BACKBONES
from mmedit.models.common import make_layer
from mmedit.utils import get_root_logger
from .bnnvd import DABCWithInputConv, BNNUnet, ShiftEncoder, load_checkpoint
from .DABC import BinaryConv2dSkip1x1

@BACKBONES.register_module()
class BNNVDOriginal(nn.Module):
    """ Binarized Video Denoising
    ShiftBlock2 有4个encoder
    """

    def __init__(self,
                 in_channels=4,
                 mid_channels=24,
                 feat_extract_blocks=3,
                 num_unets=1,
                 unet_n_feat=[24, 48, 96],
                 unet_n_block=[1, 3, 3],
                 stage1_n_feat=[24, 48, 48, 48],
                 task='Raw2Raw'):

        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.task = task

        # 按照BBCU的方法初始化一个k，固定值
        self.k = self.k = (130*mid_channels) / 64.0
        self.feat_extract = DABCWithInputConv(in_channels, mid_channels, feat_extract_blocks)

        self.stage0 = make_layer(
            BNNUnet, num_unets,
            n_feat=unet_n_feat,
            n_block=unet_n_block
        )

        self.stage1 = ShiftEncoder(stage1_n_feat)

        self.fusion = BinaryConv2dSkip1x1(3*mid_channels, mid_channels, 3)
        self.stage2 = make_layer(
            BNNUnet, num_unets,
            n_feat=unet_n_feat,
            n_block=unet_n_block
        )

        self.conv_out = nn.Conv2d(mid_channels, 4, 3, 1, 1, bias=True)

    def forward(self, lqs):
        """Forward function for BasicVSR++.

        Args:
            lqs (tensor): Input low quality (LQ) sequence with
                shape (n, t, c, h, w).

        Returns:
            Tensor: Output HR sequence with shape (n, t, c, 4h, 4w).
        """
        n, t, c, h, w = lqs.size()
        lqs = lqs * self.k

        # stage0 feature extraction
        feat_in = self.feat_extract(lqs.view(-1, c, h, w))
        stage0_feat = self.stage0(feat_in)
        stage0_feat = stage0_feat.view(n, t, -1, h, w)

        # stage1 shift enoder
        stage1_feat = []
        feat_l = stage0_feat[:, 0, :, :, :]
        feat_m = stage0_feat[:, 1, :, :, :]

        for i in range(2, t):
            feat_r = stage0_feat[:, i, :, :, :]
            out, feat_l, feat_m = self.stage1(torch.stack([feat_l, feat_m, feat_r], dim=1))
            stage1_feat.append(out)

        stage1_feat.append(feat_l)
        stage1_feat.append(feat_m)
        stage1_feat = torch.stack(stage1_feat, dim=1)

        # stage2
        fusion_in = torch.cat([feat_in, stage0_feat.view(n*t, -1, h, w), stage1_feat.view(n*t, -1, h, w)], dim=1)
        out = lqs[:, :, :4, :, :] + self.conv_out(self.stage2(self.fusion(fusion_in))).view(n, t, -1, h, w)

        return out / self.k

    def init_weights(self, pretrained=None, strict=True):
        """Init weights for models.

        Args:
            pretrained (str, optional): Path for pretrained weights. If given
                None, pretrained weights will not be loaded. Default: None.
            strict (bool, optional): Whether strictly load the pretrained
                model. Default: True.
        """
        if isinstance(pretrained, str):
            logger = get_root_logger()
            load_checkpoint(self, pretrained, strict=strict, logger=logger, revise_keys=[(r'^generator\.', '')])
        elif pretrained is not None:
            raise TypeError(f'"pretrained" must be a str or None. '
                            f'But received {type(pretrained)}.')
