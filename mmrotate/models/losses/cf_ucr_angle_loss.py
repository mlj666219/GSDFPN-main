# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import weight_reduce_loss
from torch import Tensor

from mmrotate.registry import MODELS


def cfucr_angle_loss(pred: Tensor,
                     target: dict,
                     num_bins: int,
                     bin_loss_weight: float = 1.0,
                     delta_loss_weight: float = 1.0,
                     uc_loss_weight: float = 0.01,
                     eps: float = 1e-6,
                     reduction: str = 'mean',
                     avg_factor: Optional[float] = None) -> Tensor:
    assert isinstance(target, dict), 'CFUCRAngleLoss expects dict target.'
    bin_idx: Tensor = target['bin_idx'].long()
    delta_gt: Tensor = target['delta']

            
    logits = pred[..., :num_bins]        # (N, K)
    residual_vec = pred[..., num_bins:num_bins + 2]  # (N, 2)

                     
    cls_loss = F.cross_entropy(
        logits, bin_idx, reduction='none')  # (N,)

                                          
    x = residual_vec[..., 0]
    y = residual_vec[..., 1]
    norm = torch.sqrt(x * x + y * y).clamp(min=eps)
    x_n = x / norm
    y_n = y / norm
    delta_pred = torch.atan2(y_n, x_n)

    reg_loss = F.smooth_l1_loss(
        delta_pred, delta_gt, reduction='none')  # (N,)

                                           
    uc_loss = (norm.pow(2.0) - 1.0).abs()

            
    loss = (bin_loss_weight * cls_loss
            + delta_loss_weight * reg_loss
            + uc_loss_weight * uc_loss)

    loss = weight_reduce_loss(
        loss, weight=None, reduction=reduction, avg_factor=avg_factor)
    return loss


@MODELS.register_module()
class CFUCRAngleLoss(nn.Module):

    def __init__(self,
                 num_bins: int,
                 bin_loss_weight: float = 1.0,
                 delta_loss_weight: float = 1.0,
                 uc_loss_weight: float = 0.01,
                 eps: float = 1e-6,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        assert num_bins > 1
        self.num_bins = int(num_bins)
        self.bin_loss_weight = float(bin_loss_weight)
        self.delta_loss_weight = float(delta_loss_weight)
        self.uc_loss_weight = float(uc_loss_weight)
        self.eps = float(eps)
        assert reduction in ('none', 'mean', 'sum')
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

    def forward(self,
                pred: Tensor,
                target,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[float] = None,
                reduction_override: Optional[str] = None,
                **kwargs) -> Tensor:
        reduction = reduction_override if reduction_override else self.reduction
        loss = cfucr_angle_loss(
            pred,
            target,
            num_bins=self.num_bins,
            bin_loss_weight=self.bin_loss_weight,
            delta_loss_weight=self.delta_loss_weight,
            uc_loss_weight=self.uc_loss_weight,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
        )
        return self.loss_weight * loss
