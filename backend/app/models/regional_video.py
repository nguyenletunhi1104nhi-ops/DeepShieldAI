"""Standalone experimental eyes/mouth head; requires verified frozen ROI features."""
import torch
from torch import nn
from .four_branch import mean_frame_log_prob

REGION_MODES=('eyes','mouth','both')

class RegionalVideoHead(nn.Module):
    """Model scores are not calibrated probabilities or regional forgery annotations."""
    def __init__(self, mean, std, mode='both'):
        super().__init__()
        if mode not in REGION_MODES:raise ValueError('Unknown regional mode')
        if (mean.shape!=(4096,) or std.shape!=(4096,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or torch.any(std<=0)):
            raise ValueError('Expected finite 4096-dimensional train statistics with positive std')
        self.mode=mode
        self.register_buffer('mean',mean.detach().clone())
        self.register_buffer('std',std.detach().clone())
        self.head=nn.Linear(4096 if mode=='both' else 2048,2)

    def frame_logits(self, eyes, mouth, times):
        count=eyes.shape[0]
        if eyes.shape!=(count,2048) or mouth.shape!=(count,2048) or times.shape!=(count,) or count<4:
            raise ValueError('At least four matching eyes/mouth features and timestamps required')
        if any(not torch.isfinite(value).all() for value in (eyes,mouth,times)):
            raise ValueError('Nonfinite regional sequence')
        if torch.any(times[1:]<=times[:-1]):raise ValueError('Timestamps must increase')
        features=((torch.cat((eyes,mouth),1)-self.mean)/self.std).clamp(-6,6)
        if self.mode=='eyes':features=features[:,:2048]
        elif self.mode=='mouth':features=features[:,2048:]
        return self.head(features)

    def forward(self,eyes,mouth,times):
        return mean_frame_log_prob(self.frame_logits(eyes,mouth,times))

    def initialize_shared(self,weight,bias):
        """Use matching initial weights/bias across ablations; no validation fitting."""
        if weight.shape!=(2,4096) or bias.shape!=(2,):raise ValueError('Expected a two-region linear head')
        selected=weight if self.mode=='both' else weight[:,:2048] if self.mode=='eyes' else weight[:,2048:]
        with torch.no_grad():self.head.weight.copy_(selected);self.head.bias.copy_(bias)
