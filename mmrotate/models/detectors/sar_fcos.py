# mmrotate/models/detectors/sar_fcos.py
import torch
from mmdet.models import FCOS
from mmrotate.registry import MODELS


@MODELS.register_module()
class SARFPNDNFCOS(FCOS):

    def __init__(self, sar_denoiser=None, **kwargs):
        super().__init__(**kwargs)
        if sar_denoiser is not None:
            self.sar_denoiser = MODELS.build(sar_denoiser)
        else:
            self.sar_denoiser = None
        self._sar_cache = None

    def extract_feat(self, batch_inputs: torch.Tensor):
        backbone_feats = self.backbone(batch_inputs)
        if self.with_neck:
            fpn_feats = self.neck(backbone_feats)
        else:
            fpn_feats = backbone_feats

        if self.training and self.sar_denoiser is not None:
            self._sar_cache = dict(
                backbone_feats=backbone_feats,
                fpn_feats=fpn_feats,
            )
        else:
            self._sar_cache = None

        return fpn_feats

    def loss(self, batch_inputs, batch_data_samples, **kwargs):
        x = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples, **kwargs)

        if self.training and self.sar_denoiser is not None\
                and self._sar_cache is not None:
            sar_losses = self.sar_denoiser(
                self._sar_cache['backbone_feats'],
                self._sar_cache['fpn_feats'],
                batch_data_samples)
            losses.update(sar_losses)

        return losses
