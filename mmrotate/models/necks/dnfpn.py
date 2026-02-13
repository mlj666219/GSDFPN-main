import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Tuple, List

from mmengine.model import BaseModule, constant_init, xavier_init

from mmrotate.registry import MODELS
from mmdet.models.necks import FPN
from mmdet.registry import MODELS as MMDET_MODELS


class ASPP(BaseModule):
    """ASPP (Atrous Spatial Pyramid Pooling) for DNFPN.

    Args:
        in_channels (int): Input channels.
        out_channels (int): Output channels for each ASPP branch.
        dilations (Sequence[int]): Dilation rates for branches. The last
            branch uses global average pooling.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 dilations: Sequence[int],
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dilations = dilations

        self.aspp = nn.ModuleList()
        for dilation in dilations:
                                                          
            if dilation > 1:
                kernel_size = 3
                padding = dilation
            else:
                kernel_size = 1
                padding = 0
            conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation,
                padding=padding,
                bias=True)
            self.aspp.append(conv)

                  
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
                                    
        avg_x = self.gap(x)
        outs = []
        for idx, conv in enumerate(self.aspp):
            inp = avg_x if (idx == len(self.aspp) - 1) else x
            out = F.relu_(conv(inp))
            outs.append(out)

                                         
        outs[-1] = outs[-1].expand_as(outs[-2])
        out = torch.cat(outs, dim=1)
        return out


@MODELS.register_module()
class DNFPN(FPN):

    def __init__(self,
                 rfp_steps: int,
                 rfp_backbone: dict,
                 aspp_out_channels: int,
                 aspp_dilations: Sequence[int] = (1, 3, 6, 1),
                 init_cfg=None,
                 **kwargs) -> None:
                                     
        assert init_cfg is None, (
            'To prevent abnormal initialization behavior, '
            'init_cfg is not allowed to be set for DNFPN.')
        super().__init__(init_cfg=None, **kwargs)

        self.rfp_steps = rfp_steps
        assert self.rfp_steps >= 1

                                                 
        self.rfp_modules = nn.ModuleList()
        for _ in range(1, rfp_steps):
            rfp_module = MMDET_MODELS.build(rfp_backbone)
            self.rfp_modules.append(rfp_module)

                                      
        self.rfp_aspp = ASPP(
            in_channels=self.out_channels,
            out_channels=aspp_out_channels,
            dilations=aspp_dilations)

                                 
        self.rfp_weight = nn.Conv2d(
            self.out_channels,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True)

    def init_weights(self) -> None:
                                       
        for convs in [self.lateral_convs, self.fpn_convs]:
            for m in convs.modules():
                if isinstance(m, nn.Conv2d):
                    xavier_init(m, distribution='uniform')

                             
        for rfp_module in self.rfp_modules:
            if hasattr(rfp_module, 'init_weights'):
                rfp_module.init_weights()

                                            
        constant_init(self.rfp_weight, 0)

    def forward(
        self,
        inputs: Tuple[torch.Tensor, ...]
    ) -> Tuple[torch.Tensor, ...]:
        inputs = list(inputs)
                              
        assert len(inputs) == len(self.in_channels) + 1,\
            f'Expect {len(self.in_channels)+1} inputs (img + feats), '\
            f'but got {len(inputs)}'

        img = inputs.pop(0)

                    
        x = super().forward(tuple(inputs))  # List[Tensor]

                          
        for rfp_idx in range(self.rfp_steps - 1):
                                      
                                            
            rfp_feats: List[torch.Tensor] = [x[0]]
            for i in range(1, len(x)):
                rfp_feats.append(self.rfp_aspp(x[i]))

                                                              
            rfp_backbone = self.rfp_modules[rfp_idx]
            if not hasattr(rfp_backbone, 'rfp_forward'):
                raise RuntimeError(
                    'rfp_backbone must implement `rfp_forward(img, rfp_feats)` '
                    'to be used in DNFPN.')

            x_idx = rfp_backbone.rfp_forward(img, tuple(rfp_feats))

                      
            x_idx = super().forward(x_idx)

                                                        
            x_new: List[torch.Tensor] = []
            for ft_old, ft_new in zip(x, x_idx):
                add_weight = torch.sigmoid(self.rfp_weight(ft_new))
                x_new.append(add_weight * ft_new + (1.0 - add_weight) * ft_old)
            x = x_new

        return tuple(x)
