# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Dict

import torch
from mmdet.models.task_modules.coders.base_bbox_coder import BaseBBoxCoder
from torch import Tensor

from mmrotate.registry import TASK_UTILS
from mmrotate.structures.bbox.transforms import norm_angle


@TASK_UTILS.register_module()
class CFUCRAngleCoder(BaseBBoxCoder):

    def __init__(self,
                 num_bins: int = 8,
                 angle_version: str = 'le90',
                 max_residual_ratio: float = 0.5,
                 eps: float = 1e-6) -> None:
        super().__init__()
        assert num_bins > 1
        self.num_bins = int(num_bins)
        self.angle_version = angle_version
        self.eps = eps

                                 
        if angle_version == 'le90':
            min_angle = -math.pi / 2.0
            max_angle = math.pi / 2.0
        elif angle_version == 'le135':
                                                         
            min_angle = -math.pi / 4.0
            max_angle = 3.0 * math.pi / 4.0
        elif angle_version == 'r360':
            min_angle = -math.pi
            max_angle = math.pi
        else:
                                            
                                
            min_angle = -math.pi
            max_angle = math.pi

        self.min_angle = float(min_angle)
        self.max_angle = float(max_angle)
        self.total_range = self.max_angle - self.min_angle
        self.bin_size = self.total_range / float(self.num_bins)

                                 
        self.max_residual = float(max_residual_ratio) * self.bin_size

                                           
        self.encode_size = self.num_bins + 2

    # ------------------------ helper ------------------------ #
    def _angle_to_bin(self, angle: Tensor) -> Tensor:
                           
        pos = (angle - self.min_angle) / self.bin_size
        idx = torch.floor(pos).to(dtype=torch.long)
        return idx.clamp(min=0, max=self.num_bins - 1)

    def _bin_centers(self, device, dtype) -> Tensor:
        start = self.min_angle + 0.5 * self.bin_size
        end = self.max_angle - 0.5 * self.bin_size
        return torch.linspace(
            start,
            end,
            steps=self.num_bins,
            device=device,
            dtype=dtype)

    def _bin_center_by_idx(self, idx: Tensor) -> Tensor:
        centers = self._bin_centers(idx.device, idx.dtype)
        return centers[idx]

    # ---------------------- main encode / decode ---------------------- #
    def encode(self, angle_targets: Tensor) -> Dict[str, Tensor]:
        if angle_targets.dim() == 2 and angle_targets.size(-1) == 1:
            angle_targets = angle_targets[..., 0]

                                 
        angle_norm = norm_angle(angle_targets, self.angle_version)

              
        bin_idx = self._angle_to_bin(angle_norm)
        center = self._bin_center_by_idx(bin_idx)

                    
        delta = angle_norm - center
        delta = delta.clamp(
            min=-self.max_residual,
            max=self.max_residual)

        return dict(bin_idx=bin_idx, delta=delta)

    def decode(self, angle_preds: Tensor, keepdim: bool = False) -> Tensor:
        assert angle_preds.size(-1) == self.encode_size,\
            f'Expect last dim = {self.encode_size}, got {angle_preds.size(-1)}'

        logits = angle_preds[..., :self.num_bins]
        residual_vec = angle_preds[..., self.num_bins:self.num_bins + 2]

                                         
        prob = torch.softmax(logits, dim=-1)
        centers = self._bin_centers(
            device=angle_preds.device, dtype=angle_preds.dtype)
        theta_coarse = (prob * centers).sum(dim=-1)

                              
        x = residual_vec[..., 0]
        y = residual_vec[..., 1]
        norm = torch.sqrt(x * x + y * y).clamp(min=self.eps)
        x_n = x / norm
        y_n = y / norm
        delta = torch.atan2(y_n, x_n)
                     
        delta = delta.clamp(
            min=-self.max_residual,
            max=self.max_residual)

        angle = theta_coarse + delta
        angle = norm_angle(angle, self.angle_version)
        if keepdim:
            angle = angle.unsqueeze(-1)
        return angle
