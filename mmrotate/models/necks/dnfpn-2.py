# mmrotate/models/necks/dnfpn.py

from typing import List, Tuple, Optional

import torch
import torch.nn as nn
from torch import Tensor

from mmengine.model import BaseModule
from mmdet.models.necks import FPN
from mmrotate.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType


@MODELS.register_module()
class DNFPN(FPN):

    def __init__(self,
                 in_channels: List[int],
                 out_channels: int,
                 num_outs: int,
                           
                 start_level: int = 0,
                 end_level: int = -1,
                 add_extra_convs: bool = False,
                 relu_before_extra_convs: bool = False,
                 no_norm_on_lateral: bool = False,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: OptConfigType = None,
                 act_cfg: OptConfigType = None,
                 upsample_cfg: ConfigType = dict(mode='nearest'),
                               
                 geo_embed_channels: int = 128,
                 sem_embed_channels: int = 128,
                 dn_loss_weight: float = 1.0,
                 init_cfg: OptConfigType = dict(
                     type='Xavier',
                     layer='Conv2d',
                     distribution='uniform')):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            num_outs=num_outs,
            start_level=start_level,
            end_level=end_level,
            add_extra_convs=add_extra_convs,
            relu_before_extra_convs=relu_before_extra_convs,
            no_norm_on_lateral=no_norm_on_lateral,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            upsample_cfg=upsample_cfg,
            init_cfg=init_cfg)

        self.geo_embed_channels = geo_embed_channels
        self.sem_embed_channels = sem_embed_channels
        self.dn_loss_weight = dn_loss_weight

                                        
                              
        self.geo_encoders = nn.ModuleList()
                                                  
        self.sem_encoders = nn.ModuleList()

        num_in_levels = len(self.in_channels)
        for _ in range(num_in_levels):
            self.geo_encoders.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(self.out_channels, geo_embed_channels, 1),
                    nn.ReLU(inplace=True)
                ))
            self.sem_encoders.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(self.out_channels, sem_embed_channels, 1),
                    nn.ReLU(inplace=True)
                ))

                                                                                    
                                        

                             
        self._latest_geo_embeds: Optional[List[Tensor]] = None
        self._latest_sem_embeds: Optional[List[Tensor]] = None

    def forward(self, inputs: List[Tensor]) -> Tuple[List[Tensor]]:
                  
        outs = super().forward(inputs)

        if self.training:
                                                   
                                                             
                                                           
            geo_embeds = []
            sem_embeds = []

                                                       
            for i, x in enumerate(inputs):
                                                                    
                if x.size(1) != self.out_channels:
                                                 
                    pooled = x.mean(dim=[2, 3], keepdim=True)
                    embed = nn.functional.relu(pooled)
                else:
                    embed = self.geo_encoders[min(i, len(self.geo_encoders)-1)](x)
                geo_embeds.append(embed.squeeze(-1).squeeze(-1))

                                     
            for i, p in enumerate(outs):
                embed = self.sem_encoders[min(i, len(self.sem_encoders)-1)](p)
                sem_embeds.append(embed.squeeze(-1).squeeze(-1))

            self._latest_geo_embeds = geo_embeds
            self._latest_sem_embeds = sem_embeds

        return outs

    def get_dnfpn_loss(self) -> dict:
        if (self._latest_geo_embeds is None or
                self._latest_sem_embeds is None):
            return dict()

        geo_embeds = self._latest_geo_embeds
        sem_embeds = self._latest_sem_embeds

                               
        loss_geo = 0.0
        loss_sem = 0.0
        num_levels = min(len(geo_embeds), len(sem_embeds))
        for i in range(num_levels):
            g = geo_embeds[i]
            s = sem_embeds[i]
                          
            loss_geo = loss_geo + nn.functional.mse_loss(g, s)

                                                
        loss_dnfpn = self.dn_loss_weight * loss_geo

                         
        self._latest_geo_embeds = None
        self._latest_sem_embeds = None

        return dict(loss_dnfpn=loss_dnfpn)
