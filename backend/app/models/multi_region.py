"""Experimental shared-backbone fusion, requiring separately trained regional weights."""
import torch
from torch import nn
from torch.nn import functional as F


class MultiRegionXception(nn.Module):
    """Initialize fusion to exactly the old full-face linear classifier.

    Eyes/mouth weights start at zero. This is a trainable experimental architecture,
    not an improved pretrained detector or a source of per-region confidence scores.
    """
    def __init__(self, backbone, feature_dim=2048, freeze_backbone=True):
        super().__init__()
        original = backbone.last_linear
        if not isinstance(original,nn.Linear) or original.in_features != feature_dim or original.out_features != 2:
            raise ValueError('Expected a two-class full-face linear head')
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.freeze_backbone = freeze_backbone
        self.fusion = nn.Linear(feature_dim*3,2)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.weight[:,:feature_dim].copy_(original.weight)
            self.fusion.bias.copy_(original.bias)
        # The legacy head is unused by the new forward path.
        self.backbone.last_linear.requires_grad_(False)
        if freeze_backbone:
            self.backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, full_face, eyes, mouth):
        if full_face.ndim != 4:
            raise ValueError('A batched full-face tensor is required')
        inputs = ((full_face,(256,256)),(eyes,(64,128)),(mouth,(96,128)))
        batch = full_face.shape[0]
        features = []
        for tensor, shape in inputs:
            if (tensor.ndim != 4 or tensor.shape != (batch,3,*shape) or batch < 1 or
                not tensor.is_floating_point() or not torch.isfinite(tensor).all() or
                tensor.min() < -1.00001 or tensor.max() > 1.00001):
                raise ValueError('All three normalized RGB regions with matching batch size are required')
            feature = F.adaptive_avg_pool2d(F.relu(self.backbone.features(tensor)),1).flatten(1)
            if feature.shape[1] != self.feature_dim:
                raise ValueError('Unexpected backbone feature dimensions')
            features.append(feature)
        return self.fusion(torch.cat(features,dim=1))
