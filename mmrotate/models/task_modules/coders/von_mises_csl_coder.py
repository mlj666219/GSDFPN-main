# mmrotate/models/bbox_coders/von_mises_csl_coder.py
                                               

import math
import torch
from torch import Tensor

from mmcv.cnn import force_fp32
from mmdet.models import BBOX_CODERS                                             
from .base_angle_coder import BaseAngleCoder                         


@BBOX_CODERS.register_module()
class VonMisesCSLCoder(BaseAngleCoder):

    def __init__(self,
                 angle_version='le90',
                 omega=1,
                 kappa=4.0):
        super().__init__(angle_version=angle_version)
        self.omega = omega
        self.kappa = kappa

                                    
        if angle_version == 'le90':
            self.start_deg, self.end_deg = -90.0, 90.0   # [-90, 90)
        elif angle_version == 'oc':
            self.start_deg, self.end_deg = 0.0, 180.0    # [0, 180)
        elif angle_version == 'le135':
            self.start_deg, self.end_deg = -135.0, 45.0  # [-135, 45)
        else:
                     
            self.start_deg, self.end_deg = -90.0, 90.0

        self.range_deg = self.end_deg - self.start_deg
                          
        self.num_bins = int(round(self.range_deg / float(self.omega)))

                             
        idx = torch.arange(self.num_bins).float()
        centers_deg = self.start_deg + (idx + 0.5) * self.omega
        self.register_buffer('centers_rad',
                             centers_deg * math.pi / 180.0)

    @force_fp32(apply_to=('angle', ))
    def encode(self, angle: Tensor) -> Tensor:
                    
        angle = angle.view(-1)  # [N]
        device = angle.device

        centers = self.centers_rad.to(device)  # [K]
        K = centers.size(0)

        # angle[..., 1] (N,1) -> (N,K)
        angle_expanded = angle.unsqueeze(-1)   # [N, 1]
        # Δθ = centers - angle
        dtheta = centers.unsqueeze(0) - angle_expanded  # [N, K]

        # von Mises: p_k ∝ exp(kappa * cos(Δθ))
        kappa = self.kappa
        logits = kappa * torch.cos(dtheta)     # [N, K]
                             
        logits = logits - logits.max(dim=-1, keepdim=True)[0]
        prob = torch.exp(logits)
        prob = prob / prob.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # [N, K]

                    
        out_shape = angle.shape + (K, )
        prob = prob.view(out_shape).contiguous()
        return prob

    @force_fp32(apply_to=('pred', ))
    def decode(self, pred: Tensor) -> Tensor:
                     
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        N, K = pred.shape
        device = pred.device

        prob = pred.sigmoid()
        prob = prob / prob.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        centers = self.centers_rad.to(device)  # [K]
        cos_c = torch.cos(centers).unsqueeze(0)  # [1, K]
        sin_c = torch.sin(centers).unsqueeze(0)  # [1, K]

        mx = (prob * cos_c).sum(dim=-1)  # [N]
        my = (prob * sin_c).sum(dim=-1)  # [N]

              
        angle_pred = torch.atan2(my, mx)  # [-pi, pi]

                                                    
                                                                     
        angle_pred = self._norm_angle(angle_pred)

        return angle_pred.view(pred.shape[:-1])

    def _norm_angle(self, angle: Tensor) -> Tensor:
        if self.angle_version == 'le90':
            # [-90, 90) -> [-pi/2, pi/2)
                                                        
            angle = (angle + math.pi/2) % math.pi - math.pi/2
        elif self.angle_version == 'oc':
            # [0, 180) -> [0, pi)
            angle = angle % math.pi
        elif self.angle_version == 'le135':
            # [-135, 45) -> [-3pi/4, pi/4)
            angle = (angle + 3*math.pi/4) % math.pi - 3*math.pi/4
        else:
            angle = angle
        return angle
