"""Experimental video classifiers over frozen Xception features and FFT maps.

No production integration or calibrated probability contract is provided here.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

MODES = ('full', 'regional', 'frequency', 'temporal', 'fusion')

def mean_frame_log_prob(logits):
    if logits.ndim != 2 or logits.shape[0] < 1 or logits.shape[1] != 2:
        raise ValueError('Expected nonempty Tx2 frame logits')
    return torch.logsumexp(F.log_softmax(logits, dim=1), dim=0) - math.log(len(logits))

class FourBranchVideo(nn.Module):
    def __init__(self, original_head, full_mean, full_std, region_mean, region_std):
        super().__init__()
        self.full_head = nn.Linear(2048, 2)
        self.full_head.load_state_dict(original_head.state_dict())
        self.region_head = nn.Linear(4096, 2)
        self.spectral = nn.Sequential(nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 2))
        self.temporal_projection = nn.Linear(2048, 32)
        self.temporal_gru = nn.GRU(33, 32, batch_first=True)
        self.temporal_head = nn.Linear(32, 2)
        self.fusion_head = nn.Linear(8, 2)
        with torch.no_grad():
            self.fusion_head.weight.zero_(); self.fusion_head.bias.zero_()
            self.fusion_head.weight[:, :2].copy_(torch.eye(2))
        for name, value in (('full_mean', full_mean), ('full_std', full_std),
                            ('region_mean', region_mean), ('region_std', region_std)):
            self.register_buffer(name, value.detach().clone())

    def set_mode(self, mode):
        if mode not in MODES: raise ValueError('Unknown experimental branch')
        self.requires_grad_(mode == 'fusion')
        modules = {'full': [self.full_head], 'regional': [self.region_head], 'frequency': [self.spectral],
                   'temporal': [self.temporal_projection, self.temporal_gru, self.temporal_head]}
        if mode != 'fusion':
            for module in modules[mode]: module.requires_grad_(True)

    def forward(self, clip, mode):
        if mode not in MODES: raise ValueError('Unknown experimental branch')
        full, regions, spectra, times = (clip[k] for k in ('full', 'regional', 'frequency', 'times'))
        count = full.shape[0]
        if (full.shape != (count,2048) or regions.shape != (count,4096) or
                spectra.shape != (count,1,32,32) or times.shape != (count,) or count < 4):
            raise ValueError('Four branches require at least four matching valid frames')
        if any(not torch.isfinite(x).all() for x in (full, regions, spectra, times)):
            raise ValueError('Nonfinite branch input')
        if torch.any(times[1:] <= times[:-1]): raise ValueError('Timestamps must be strictly increasing')
        outputs = {}
        if mode in ('full','fusion'): outputs['full'] = mean_frame_log_prob(self.full_head(full))
        if mode in ('regional','fusion'):
            features = ((regions-self.region_mean)/self.region_std).clamp(-6,6)
            outputs['regional'] = mean_frame_log_prob(self.region_head(features))
        if mode in ('frequency','fusion'): outputs['frequency'] = mean_frame_log_prob(self.spectral(spectra))
        if mode in ('temporal','fusion'):
            features = ((full-self.full_mean)/self.full_std).clamp(-6,6)
            projected = torch.tanh(self.temporal_projection(features))
            dt = torch.cat((times.new_zeros(1), times[1:]-times[:-1])).clamp(0,5)/5
            sequence = torch.cat((projected,dt[:,None]),1)[None]
            _, hidden = self.temporal_gru(sequence)
            outputs['temporal'] = self.temporal_head(hidden[-1,0])
        if mode == 'fusion':
            return self.fusion_head(torch.cat([outputs[k] for k in MODES[:4]]))
        return outputs[mode]
