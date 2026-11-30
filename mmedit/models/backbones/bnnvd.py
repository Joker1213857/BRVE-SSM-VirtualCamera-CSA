# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import constant_init
from mmcv.runner import _load_checkpoint, load_state_dict

from mmedit.models.common import make_layer
from mmedit.models.registry import BACKBONES
from mmedit.utils import get_root_logger

from .DABC import BinaryConv2dSkip1x1, BNNDownSample, BNNUpSample, BNNSkipUpSample
from .DABC import DABCConv2d as BinaryConv2d
from .video_csa import VideoCSA
from .bounded_camera import BoundedCamera

import pdb


import io
import logging
import os
import os.path as osp
import pkgutil
import re
import time
import warnings
from collections import OrderedDict
from importlib import import_module
from tempfile import TemporaryDirectory
from typing import Callable, Dict, List, Optional, Tuple, Union

def load_checkpoint(
    model: torch.nn.Module,
    filename: str,
    map_location: Union[str, Callable, None] = None,
    strict: bool = False,
    logger: Optional[logging.Logger] = None,
    revise_keys: list = [(r'^module\.', '')]) -> Union[dict, OrderedDict]:
    """Load checkpoint from a file or URI.

    Args:
        model (Module): Module to load checkpoint.
        filename (str): Accept local filepath, URL, ``torchvision://xxx``,
            ``open-mmlab://xxx``. Please refer to ``docs/model_zoo.md`` for
            details.
        map_location (str): Same as :func:`torch.load`.
        strict (bool): Whether to allow different params for the model and
            checkpoint.
        logger (:mod:`logging.Logger` or None): The logger for error message.
        revise_keys (list): A list of customized keywords to modify the
            state_dict in checkpoint. Each item is a (pattern, replacement)
            pair of the regular expression operations. Default: strip
            the prefix 'module.' by [(r'^module\\.', '')].

    Returns:
        dict or OrderedDict: The loaded checkpoint.
    """
    checkpoint = _load_checkpoint(filename, map_location, logger)
    # OrderedDict is a subclass of dict
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f'No state_dict found in checkpoint file {filename}')

    # get state_dict from checkpoint
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # strip prefix of state_dict
    metadata = getattr(state_dict, '_metadata', OrderedDict())
    for p, r in revise_keys:
        state_dict = OrderedDict(
            {re.sub(p, r, k): v
            for k, v in state_dict.items()})
        
    # state_dict.pop('step_counter')
    state_dict.pop('step_counter', None)

    # Keep metadata in state_dict
    state_dict._metadata = metadata

    # load state_dict
    load_state_dict(model, state_dict, strict, logger)
    return checkpoint


class DABCWithInputConv(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()

        main = []

        # a convolution used to match the channels of the residual blocks
        main.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True))
        main.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))

        # residual blocks
        main.append(
            make_layer(
                BinaryConv2d, num_blocks,
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                bias=False))

        self.main = nn.Sequential(*main)

    def forward(self, feat):
        return self.main(feat)
    
class BBCUWithBinarizedInputConv(nn.Module):
    def __init__(self, in_channels, in_groups, out_channels=64, num_blocks=30, kernel_size=3):
        super().__init__()

        main = []

        # a convolution used to match the channels of the residual blocks
        main.append(BinaryConv2dSkip1x1(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            groups=in_groups,
            bias=False
        ))

        # residual blocks
        main.append(
            make_layer(
                BinaryConv2d, num_blocks,
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                bias=False))

        self.main = nn.Sequential(*main)

    def forward(self, feat):
        return self.main(feat)
    

class BNNUnet(nn.Module):
    def __init__(self, n_feat=[24, 36, 48], n_block=[1, 3, 3]):
        super(BNNUnet, self).__init__()
        # Encoder
        self.encoder_level1 = make_layer(
                BinaryConv2d, n_block[0],
                in_channels=n_feat[0],
                out_channels=n_feat[0],
                kernel_size=3,
                bias=False)
        self.down12 = BNNDownSample(n_feat[0], n_feat[1])
        
        self.encoder_level2 = make_layer(
                BinaryConv2d, n_block[1],
                in_channels=n_feat[1],
                out_channels=n_feat[1],
                kernel_size=3,
                bias=False)
        self.down23 = BNNDownSample(n_feat[1], n_feat[2])
        
        self.encoder_level3 = make_layer(
                BinaryConv2d, n_block[2],
                in_channels=n_feat[2],
                out_channels=n_feat[2],
                kernel_size=3,
                bias=False)
        
        # Decoder
        self.decoder_level3 = make_layer(
                BinaryConv2d, n_block[2],
                in_channels=n_feat[2],
                out_channels=n_feat[2],
                kernel_size=3,
                bias=False)
        
        self.skip_conv2 = BinaryConv2d(n_feat[1], n_feat[1], 3)
        self.up32 = BNNSkipUpSample(n_feat[2], n_feat[1])
        self.decoder_level2 = make_layer(
                BinaryConv2d, n_block[1],
                in_channels=n_feat[1],
                out_channels=n_feat[1],
                kernel_size=3,
                bias=False)
        
        self.skip_conv1 = BinaryConv2d(n_feat[0], n_feat[0], 3)
        self.up21 = BNNSkipUpSample(n_feat[1], n_feat[0])
        self.decoder_level1 = make_layer(
                BinaryConv2d, n_block[0],
                in_channels=n_feat[0],
                out_channels=n_feat[0],
                kernel_size=3,
                bias=False)
        
    def forward(self, x):
        shortcut = x 
        enc1 = self.encoder_level1(x)
        x = self.down12(enc1)
        enc2 = self.encoder_level2(x)
        x = self.down23(enc2)
        enc3 = self.encoder_level3(x)

        dec3 = self.decoder_level3(enc3)
        x = self.up32(dec3, self.skip_conv2(enc2))
        dec2 = self.decoder_level2(x)
        x = self.up21(dec2, self.skip_conv1(enc1))
        dec1 = self.decoder_level1(x)
        return dec1 + shortcut
    
class ShiftBlock1(nn.Module):
    """
    Channel 维度进行 shift
    """
    def __init__(self, n_feat, kernel_size, num_frame=3):
        super(ShiftBlock1, self).__init__()
        self.T = num_frame
        self.body = BinaryConv2d(n_feat, n_feat, kernel_size)

    def channel_shift(self, x, div=2, reverse=False):
        B, T, C, H, W = x.shape
        slice_c = C // div
        if reverse:
            slice_c = -slice_c
        
        y = x.view(B, T*C, H, W)
        y = torch.roll(y, slice_c, 1).view(B, T, C, H, W)

        return y

    def forward(self, x, reverse=False):
        _, C, H, W = x.shape
        x = self.channel_shift(x.view(-1, self.T, C, H, W), reverse=reverse)
        res = self.body(x.view(-1, C, H, W))
        return res
    
class ShiftBlock2(nn.Module):
    """
    Channel, Spatial 维度进行 shift
    """
    def __init__(self, n_feat, kernel_size=5, num_frame=3):
        super(ShiftBlock2, self).__init__()
        number = n_feat // 2 // 8
        self.number = number
        self.T = num_frame
        self.encoder_1 = BBCUWithBinarizedInputConv(n_feat + 8*self.number, 1, n_feat, 1, kernel_size)
        self.encoder_2 = BBCUWithBinarizedInputConv(n_feat + 8*self.number, 1, n_feat, 1, kernel_size)
        self.encoder_3 = BBCUWithBinarizedInputConv(n_feat + 8*self.number, 1, n_feat, 1, kernel_size)
        self.encoder_4 = BBCUWithBinarizedInputConv(n_feat + 8*self.number, 1, n_feat, 1, kernel_size)

    def spatial_shift(self, hw):
        n2 = (self.number-1)//2
        n1 = self.number-2*n2
        s = 4
        s_list = []
        _, _, _, H, W = hw.shape
        s_out = torch.zeros_like(hw)
        s_out[:,0*n2:1*n2,s*2:,s*2:] = hw[:,0*n2:1*n2,:-s*2,:-s*2]
        s_out[:,1*n2:2*n2,s*2:,s:] = hw[:,1*n2:2*n2,:-s*2,:-s]
        s_out[:,2*n2:3*n2,s*2:,0:] = hw[:,2*n2:3*n2,:-s*2,:]
        s_out[:,3*n2:4*n2,s*2:,0:-s] = hw[:,3*n2:4*n2,:-s*2,s:]
        s_out[:,4*n2:5*n2,s*2:,0:-s*2] = hw[:,4*n2:5*n2,:-s*2,s*2:]

        s_out[:,5*n2:6*n2,0:-s*2,s*2:] = hw[:,5*n2:6*n2,s*2:,:-s*2]
        s_out[:,6*n2:7*n2,0:-s*2,s:] = hw[:,6*n2:7*n2,s*2:,:-s]
        s_out[:,7*n2:8*n2,0:-s*2,0:] = hw[:,7*n2:8*n2,s*2:,:]
        s_out[:,8*n2:9*n2,0:-s*2,0:-s] = hw[:,8*n2:9*n2,s*2:,s:]
        s_out[:,9*n2:10*n2,0:-s*2,0:-s*2] = hw[:,9*n2:10*n2,s*2:,s*2:]

        s_out[:,10*n2:11*n2,s:,s*2:] = hw[:,10*n2:11*n2,  :-s,:-s*2]
        s_out[:,11*n2:12*n2,s:,0:-s*2] = hw[:,11*n2:12*n2,:-s,s*2:]
        s_out[:,12*n2:13*n2,:,s*2:] = hw[:,12*n2:13*n2,  :,:-s*2]
        s_out[:,13*n2:14*n2,:,0:-s*2] = hw[:,13*n2:14*n2,:,s*2:]
        s_out[:,14*n2:15*n2,0:-s,s*2:] = hw[:,14*n2:15*n2,  s:,:-s*2]
        s_out[:,15*n2:16*n2,0:-s,0:-s*2] = hw[:,15*n2:16*n2,s:,s*2:]
        s_out[:,16*n2+0*n1:16*n2+1*n1,s:,s:] = hw[:,16*n2+0*n1:16*n2+1*n1,:-s,:-s]
        s_out[:,16*n2+1*n1:16*n2+2*n1,s:,0:] = hw[:,16*n2+1*n1:16*n2+2*n1,:-s,:]
        s_out[:,16*n2+2*n1:16*n2+3*n1,s:,0:-s] = hw[:,16*n2+2*n1:16*n2+3*n1,:-s,s:]
        s_out[:,16*n2+3*n1:16*n2+4*n1,:,s:] = hw[:,16*n2+3*n1:16*n2+4*n1,:,:-s]
        s_out[:,16*n2+4*n1:16*n2+5*n1,:,0:-s] = hw[:,16*n2+4*n1:16*n2+5*n1,:,s:]
        s_out[:,16*n2+5*n1:16*n2+6*n1,0:-s,s:] = hw[:,16*n2+5*n1:16*n2+6*n1,s:,:-s]
        s_out[:,16*n2+6*n1:16*n2+7*n1,0:-s,0:] = hw[:,16*n2+6*n1:16*n2+7*n1,s:,:]
        s_out[:,16*n2+7*n1:16*n2+8*n1,0:-s,0:-s] = hw[:,16*n2+7*n1:16*n2+8*n1,s:,s:]
        return s_out 

    def channel_spatial_shift(self, x, div=2, reverse=False):
        B, T, C, H, W = x.shape
        slice_c = C // div
        if reverse:
            slice_c = -slice_c
        
        y = x.view(B, T*C, H, W)
        y = torch.roll(y, slice_c, 1).view(B, T, C, H, W)

        if reverse == False:
            hw = y[:, :, 0:8*self.number, :, :]
        else:
            hw = y[:, :, -8*self.number:, :, :]
        hw = self.spatial_shift(hw)

        return torch.cat((y, hw), dim=2)

    def forward(self, x):
        _, C, H, W = x.shape
        x = self.channel_spatial_shift(x.view(-1, self.T, C, H, W), reverse=False)
        C1 = x.shape[2]
        x = self.encoder_1(x.view(-1, C1, H, W))
        x = self.channel_spatial_shift(x.view(-1, self.T, C, H, W), reverse=True)
        x = self.encoder_2(x.view(-1, C1, H, W))
        x = self.channel_spatial_shift(x.view(-1, self.T, C, H, W), reverse=False)
        x = self.encoder_3(x.view(-1, C1, H, W))
        x = self.channel_spatial_shift(x.view(-1, self.T, C, H, W), reverse=True)
        x = self.encoder_4(x.view(-1, C1, H, W))

        return x


class ShiftEncoder(nn.Module):
    def __init__(self, n_feat=[24, 80, 80, 80]):
        super(ShiftEncoder, self).__init__()
        self.conv_in = BinaryConv2d(n_feat[0], n_feat[0], kernel_size=3)
        self.encoder_level0 = ShiftBlock1(n_feat[0], kernel_size=3)
        self.encoder_level0_1 = ShiftBlock1(n_feat[0], kernel_size=3)
        self.down01 = BNNDownSample(n_feat[0], n_feat[1])

        self.encoder_level1 = ShiftBlock1(n_feat[1], kernel_size=3)
        self.encoder_level1_1 = ShiftBlock1(n_feat[1], kernel_size=3)
        self.down12 = BNNDownSample(n_feat[1], n_feat[2])

        self.encoder_level2 = BinaryConv2d(n_feat[2], n_feat[2], kernel_size=3)
        self.encoder_level2_1 = BinaryConv2d(n_feat[2], n_feat[2], kernel_size=3)
        self.down23 = BNNDownSample(n_feat[2], n_feat[3])

        self.encoder_level3 = BinaryConv2d(n_feat[3], n_feat[3], kernel_size=3)
        self.encoder_level3_1 = BinaryConv2d(n_feat[3], n_feat[3], kernel_size=3)
        
        self.skip_conv0 = BinaryConv2d(n_feat[0], n_feat[0], kernel_size=3)
        self.skip_conv1 = BinaryConv2d(n_feat[1], n_feat[1], kernel_size=3)
        self.skip_conv2 = BinaryConv2d(n_feat[2], n_feat[2], kernel_size=3)

        self.decoder_level3 = ShiftBlock2(n_feat[3], kernel_size=5)
        self.decoder_level3_1 = ShiftBlock2(n_feat[3], kernel_size=5)
        self.up32 = BNNSkipUpSample(n_feat[3], n_feat[2])

        self.decoder_level2 = ShiftBlock2(n_feat[2], kernel_size=5)
        self.decoder_level2_1 = ShiftBlock2(n_feat[2], kernel_size=5)
        self.up21 = BNNSkipUpSample(n_feat[2], n_feat[1])

        self.decoder_level1 = ShiftBlock2(n_feat[1], kernel_size=5)
        self.decoder_level1_1 = ShiftBlock2(n_feat[1], kernel_size=5)
        self.decoder_level1_2 = ShiftBlock2(n_feat[1], kernel_size=5)
        self.up10 = BNNUpSample(n_feat[1], n_feat[0])

        self.conv_hr = BinaryConv2dSkip1x1(2*n_feat[0], n_feat[0], 3)
        self.conv_out = BinaryConv2d(n_feat[0], n_feat[0], 3)

    def forward(self, x):
        n, t, c, h, w = x.shape
        x = self.conv_in(x.view(n*t, c, h, w))
        enc0 = self.encoder_level0(x, reverse=False)
        enc0 = self.encoder_level0_1(enc0, reverse=True)
        enc0_down = self.down01(enc0)

        enc1 = self.encoder_level1(enc0_down, reverse=False)
        enc1 = self.encoder_level1_1(enc1, reverse=True)
        enc1_down = self.down12(enc1)

        enc2 = self.encoder_level2(enc1_down)
        enc2 = self.encoder_level2_1(enc2)
        enc2_down = self.down23(enc2)

        enc3 = self.encoder_level3(enc2_down)
        enc3 = self.encoder_level3_1(enc3)

        dec3 = self.decoder_level3(enc3)
        dec3 = self.decoder_level3_1(dec3)
        dec3_up = self.up32(dec3, self.skip_conv2(enc2))

        dec2 = self.decoder_level2(dec3_up)
        dec2 = self.decoder_level2_1(dec2)
        dec2_up = self.up21(dec2, self.skip_conv1(enc1))

        dec1 = self.decoder_level1(dec2_up)
        dec1 = self.decoder_level1_1(dec1)
        dec1 = self.decoder_level1_2(dec1)
        out = self.conv_out(self.conv_hr(torch.cat((self.up10(dec1), self.skip_conv0(x)), dim=1))).view(n, t, -1, h, w)

        return out[:, 0, :, :, :], out[:, 1, :, :, :], out[:, 2, :, :, :]


class ShiftClipEncoder(ShiftEncoder):
    """沿用原版三帧递推，保留 stage1 的参数名，供无 CSA 和有 CSA 两组共用。"""

    def forward(self, feats):
        if feats.size(1) < 3:
            return feats
        left, middle = feats[:, 0], feats[:, 1]
        outputs = []
        for right in feats[:, 2:].unbind(1):
            out, left, middle = super().forward(torch.stack((left, middle, right), dim=1))
            outputs.append(out)
        return torch.stack(outputs + [left, middle], dim=1)


@BACKBONES.register_module()
class BNNVD(nn.Module):
    """ Binarized Video Denoising with VideoSSM and VideoCSA """

    def __init__(self,
                 in_channels=4,
                 mid_channels=24,
                 feat_extract_blocks=3,
                 num_unets=1,
                 unet_n_feat=[24, 48, 96],
                 unet_n_block=[1, 3, 3],
                 stage1_n_feat=[24, 48, 48, 48],
                 task='Raw2Raw',
                 use_csa=False,
                 freeze_backbone=False,
                 spatial_context=False, camera_condition=False, camera_bank=False, include_sidd=False,
                 use_shift_encoder=False):

        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.task = task
        if camera_condition and not use_csa:
            raise ValueError("camera_condition requires use_csa")
        if camera_bank and not camera_condition:
            raise ValueError('camera_bank requires camera_condition')
        self.camera_bank = camera_bank
        self.include_sidd = include_sidd
        self.camera_condition = camera_condition
        self.use_csa = use_csa
        self.freeze_backbone = freeze_backbone
        if freeze_backbone and not use_csa:
            raise ValueError('freeze_backbone requires use_csa=True')

        # 按照BBCU的方法初始化一个k，固定值
        self.k = (130 * mid_channels) / 64.0
        self.feat_extract = DABCWithInputConv(in_channels, mid_channels, feat_extract_blocks)

        self.stage0 = make_layer(
            BNNUnet, num_unets,
            n_feat=unet_n_feat,
            n_block=unet_n_block
        )

        if use_shift_encoder:
            if spatial_context:
                raise ValueError('spatial_context is only defined for the SSM encoder')
            self.stage1 = ShiftClipEncoder(stage1_n_feat)
        else:
            from .video_ssm import VideoSSMBlock
            self.stage1 = VideoSSMBlock(d_model=mid_channels, spatial_context=spatial_context)

        self.fusion = BinaryConv2dSkip1x1(3 * mid_channels, mid_channels, 3)
        self.stage2 = make_layer(
            BNNUnet, num_unets,
            n_feat=unet_n_feat,
            n_block=unet_n_block
        )

        self.conv_out = nn.Conv2d(mid_channels, 4, 3, 1, 1, bias=True)

        # 挂载 3 处轻量级 Video-CSA 跨相机适配器 (浅层特征后、SSM时序建模后、解码输出前)
        if self.use_csa:
            self.csa_feat = VideoCSA(channels=mid_channels, camera_condition=camera_condition)
            self.csa_ssm = VideoCSA(channels=mid_channels)
            self.csa_out = VideoCSA(channels=mid_channels)
            if camera_bank:
                # 三个位置各有机型专属 CSA；原来的三个 CSA 专门学习真实 RAW。
                self.virtual_adapters = nn.ModuleList([
                    nn.ModuleList([VideoCSA(mid_channels) for _ in range(3)])
                    for _ in BoundedCamera.profile_names(include_sidd)])

        if self.freeze_backbone:
            self.freeze_for_csa_finetune()

    def freeze_for_csa_finetune(self):
        """微调阶段调用：冻结预训练 BNNVD+VideoSSM 主干，仅训练轻量级 Video-CSA 适配器"""
        for name, param in self.named_parameters():
            if 'csa_' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    # def forward_test(self, lqs, win_t=10, overlap_t=5):
    #     """
    #     测试阶段采用时序重叠滑窗 (默认窗口长度 win_t=10，严格对齐训练时的 10 帧序列长度)，
    #     消除 Mamba 在长视频测试时的时序长度外推衰减。
    #     """
    #     n, t, c, h, w = lqs.size()
    #     if t <= win_t:
    #         return self.forward(lqs)

    #     out_sum = torch.zeros_like(lqs[:, :, :4, :, :])
    #     count = torch.zeros((n, t, 1, 1, 1), device=lqs.device, dtype=lqs.dtype)

    #     stride = max(1, win_t - overlap_t)
    #     starts = list(range(0, t - win_t + 1, stride))
    #     if starts[-1] != t - win_t:
    #         starts.append(t - win_t)

    #     for s in starts:
    #         clip_lq = lqs[:, s:s + win_t, :, :, :]
    #         clip_out = self.forward(clip_lq)
    #         out_sum[:, s:s + win_t] += clip_out
    #         count[:, s:s + win_t] += 1.0

    #     return out_sum / count

    def forward(self, lqs, camera_params=None, camera_id=None):
        """Forward function.

        Args:
            lqs (tensor): Input low quality (LQ) sequence with
                shape (n, t, c, h, w).

        Returns:
            Tensor: Output HR sequence with shape (n, t, c, h, w).
        """
        if camera_id is not None and (not self.camera_bank or not 0 <= camera_id < len(self.virtual_adapters)):
            raise ValueError('Unknown virtual camera branch')
        if self.use_csa:
            shallow, temporal, out_adapter = ((self.csa_feat, self.csa_ssm, self.csa_out)
                                               if camera_id is None else self.virtual_adapters[camera_id])
        if camera_params is not None and not self.camera_condition:
            raise ValueError("Enable camera_condition to pass camera_params")
        n, t, c, h, w = lqs.size()
        lqs = lqs * self.k

        # 1. 浅层特征提取 + CSA 传感器底层噪声分布校准
        feat_in = self.feat_extract(lqs.view(-1, c, h, w))
        if self.use_csa:
            feat_in = shallow(feat_in, num_frames=t, camera_params=camera_params,
                              condition_layer=self.csa_feat.noise_affine)

        # 2. Stage0 空间特征编码
        stage0_feat = self.stage0(feat_in)
        stage0_feat = stage0_feat.view(n, t, -1, h, w)

        # 3. Stage1 Video-SSM 多帧时序状态空间扫描 + CSA 帧间相关性校准
        stage1_feat = self.stage1(stage0_feat)
        if self.use_csa:
            stage1_feat = temporal(stage1_feat)

        # 4. Stage2 时空特征融合与解码 + CSA 输出残差校准
        fusion_in = torch.cat([feat_in, stage0_feat.view(n * t, -1, h, w), stage1_feat.view(n * t, -1, h, w)], dim=1)
        stage2_feat = self.stage2(self.fusion(fusion_in))
        if self.use_csa:
            stage2_feat = out_adapter(stage2_feat, num_frames=t)

        out = lqs[:, :, :4, :, :] + self.conv_out(stage2_feat).view(n, t, -1, h, w)

        return out / self.k

    def init_weights(self, pretrained=None, strict=False):
        """Init weights for models (strict=False by default to allow new CSA keys)."""
        if isinstance(pretrained, str):
            logger = get_root_logger()
            load_checkpoint(self, pretrained, strict=strict, logger=logger, revise_keys=[(r'^generator\.', '')])
            if self.freeze_backbone:
                self.freeze_for_csa_finetune()
        elif pretrained is not None:
            raise TypeError(f'"pretrained" must be a str or None. '
                            f'But received {type(pretrained)}.')
