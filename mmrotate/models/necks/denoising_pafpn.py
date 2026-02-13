# mmrotate/models/necks/denoising_pafpn.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Tuple, List

from mmengine.model import BaseModule
from mmdet.models.necks import PAFPN
from mmrotate.registry import MODELS


class NoiseSuppressBlock(BaseModule):

    def __init__(self,
                 channels: int,
                 kernel_size: int = 3,
                 reduction: int = 4,
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        assert reduction >= 1
        padding = kernel_size // 2

                                  
        self.blur = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=False)

        mid_channels = max(channels // reduction, 1)
                                                       
        self.gate_net = nn.Sequential(
            nn.Conv2d(2 * channels, mid_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, H, W]
        blur = self.blur(x)
        residual = x - blur        

        gate = self.gate_net(torch.cat([blur, residual], dim=1))
                             
        out = blur + gate * residual
        return out


@MODELS.register_module()
class DenoisingPAFPN(PAFPN):

    def __init__(self,
                 denoise_levels: Sequence[int] = (0, 1),
                 denoise_reduction: int = 4,
                 **kwargs) -> None:
                       
        super().__init__(**kwargs)

        self.denoise_levels = tuple(denoise_levels)
        self.denoise_reduction = denoise_reduction

                                                                    
        used_levels = self.backbone_end_level - self.start_level  # = len(self.lateral_convs)

                                                   
        self.denoise_blocks = nn.ModuleList()
        for _ in range(used_levels):
            block = NoiseSuppressBlock(
                channels=self.out_channels,
                kernel_size=3,
                reduction=denoise_reduction)
            self.denoise_blocks.append(block)

    def forward(self, inputs: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        """Forward function with top-down denoising."""
        assert len(inputs) == len(self.in_channels)

                                                       
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
                                                        

                                               
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            upsampled = F.interpolate(
                laterals[i], size=prev_shape, mode='nearest')
            fused = laterals[i - 1] + upsampled
            laterals[i - 1] = fused

                                                         
        for level in self.denoise_levels:
            if 0 <= level < used_backbone_levels:
                laterals[level] = self.denoise_blocks[level](laterals[level])

                                                                    
        # part 1: from original levels
        inter_outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]

        # part 2: add bottom-up path
        for i in range(0, used_backbone_levels - 1):
            inter_outs[i + 1] = inter_outs[i + 1] +\
                self.downsample_convs[i](inter_outs[i])

        outs: List[torch.Tensor] = []
        outs.append(inter_outs[0])
        outs.extend([
            self.pafpn_convs[i - 1](inter_outs[i])
            for i in range(1, used_backbone_levels)
        ])

                                                
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            if not self.add_extra_convs:
                for _ in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            else:
                if self.add_extra_convs == 'on_input':
                    orig = inputs[self.backbone_end_level - 1]
                    outs.append(self.fpn_convs[used_backbone_levels](orig))
                elif self.add_extra_convs == 'on_lateral':
                    outs.append(
                        self.fpn_convs[used_backbone_levels](laterals[-1]))
                elif self.add_extra_convs == 'on_output':
                    outs.append(self.fpn_convs[used_backbone_levels](outs[-1]))
                else:
                    raise NotImplementedError
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))

        return tuple(outs)
