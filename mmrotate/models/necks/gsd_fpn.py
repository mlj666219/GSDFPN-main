# mmrotate/models/necks/gsd_fpn.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.ops import DeformConv2dPack
from mmdet.models.necks import FPN

from mmrotate.registry import MODELS


@MODELS.register_module()
class GHSRM(nn.Module):

    def __init__(self,
                 in_channels: int,
                 reduction: int = 4,
                 dilation: int = 2) -> None:
        super().__init__()
        assert in_channels > 0
        self.in_channels = in_channels
        mid_channels = max(in_channels // reduction, 1)

        self.gauss_dwconv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_channels,
            bias=False)
        self.gauss_bn = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, mid_channels, kernel_size=1, stride=1, padding=0,
            bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(
            mid_channels, in_channels, kernel_size=1, stride=1, padding=0,
            bias=False)
        self.bn3 = nn.BatchNorm2d(in_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gauss_dwconv(x)
        g = self.gauss_bn(g)
        g = self.relu(g)
        F_g = x + g  

        out = self.conv1(F_g)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = self.relu(x + out)
        return out

@MODELS.register_module()
class SDFM(nn.Module):


    def __init__(self,
                 in_channels: int,
                 spatial_ratio: float = 0.6) -> None:
        super().__init__()
        assert 0.0 < spatial_ratio < 1.0
        assert in_channels > 1

        self.in_channels = in_channels
        self.spatial_ratio = float(spatial_ratio)

        Cs = max(1, int(round(in_channels * spatial_ratio)))
        Cd = in_channels - Cs
        assert Cd > 0, 'semantic branch channels must be > 0'

        self.Cs = Cs
        self.Cd = Cd

        self.semantic_conv = DeformConv2dPack(
            in_channels=Cd,
            out_channels=Cd,
            kernel_size=3,
            stride=1,
            padding=1)
        self.semantic_relu = nn.ReLU(inplace=True)

        self.spatial_conv = nn.Conv2d(
            Cs, Cs, kernel_size=1, stride=1, padding=0, bias=False)
        self.spatial_bn = nn.BatchNorm2d(Cs)
        self.spatial_relu = nn.ReLU(inplace=True)

        self.dw_conv_c = nn.Conv2d(
            Cd, Cd, kernel_size=3, stride=1, padding=1, groups=Cd, bias=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Conv2d(
            Cd, Cs, kernel_size=1, stride=1, padding=0, bias=True)

        self.spatial_att_conv = nn.Conv2d(
            Cs, 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.spatial_att_bn = nn.BatchNorm2d(1)

        self.fuse_conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0,
            bias=False)
        self.fuse_bn = nn.BatchNorm2d(in_channels)
        self.fuse_relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()

        B, C, H, W = x.shape
        assert C == self.in_channels
        Cs, Cd = self.Cs, self.Cd

        x_s = x[:, :Cs, :, :].contiguous()
        x_d = x[:, Cs:, :, :].contiguous()

        x_s_hat = self.spatial_conv(x_s)
        x_s_hat = self.spatial_bn(x_s_hat)
        x_s_hat = self.spatial_relu(x_s_hat)       
        x_d_hat = self.semantic_relu(self.semantic_conv(x_d))  # (B, Cd, H, W)
        u_c = self.dw_conv_c(x_d_hat)              # (B, Cd, H, W)
        v_c = self.gap(u_c)                        # (B, Cd, 1, 1)
        w_c = torch.sigmoid(self.channel_fc(v_c))  # (B, Cs, 1, 1)
        x_s_tilde = x_s_hat * w_c                  # (B, Cs, H, W)
        w_s = self.spatial_att_conv(x_s_tilde)     # (B, 1, H, W)
        w_s = self.spatial_att_bn(w_s)
        w_s = torch.sigmoid(w_s)                   # (B, 1, H, W)
        x_d_tilde = x_d_hat * w_s                  # (B, Cd, H, W)
        out = torch.cat([x_s_tilde, x_d_tilde], dim=1)  # (B, C, H, W)
        out = self.fuse_conv(out)
        out = self.fuse_bn(out)
        out = self.fuse_relu(out)
        return out


@MODELS.register_module()
class GSDFPN(FPN):

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 stage_modules=None,
                 **kwargs) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            num_outs=num_outs,
            **kwargs)

        stage_modules = stage_modules if stage_modules is not None else []
        self.stage_modules_cfg = stage_modules

        modules = {}
        for cfg in stage_modules:
            stage_idx = int(cfg['stage_idx'])
            assert 0 <= stage_idx < len(in_channels)
            module_cfg = cfg['module_cfg']
            module = MODELS.build(module_cfg)
            modules[str(stage_idx)] = module

        self.stage_modules = nn.ModuleDict(modules)

    def forward(self, inputs):
        """inputs: tuple/list of backbone features, e.g. (C2, C3, C4, C5)."""
        assert len(inputs) == len(self.in_channels)

        feats = list(inputs)
        for k, module in self.stage_modules.items():
            idx = int(k)
            feats[idx] = module(feats[idx])
        return super().forward(tuple(feats))
