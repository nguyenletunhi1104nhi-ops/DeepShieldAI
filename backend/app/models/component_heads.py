"""Standalone experimental global, spectral and temporal video heads."""
import torch
from torch import nn
from .four_branch import mean_frame_log_prob

VARIANTS={'full':('linear',),'frequency':('pooled_cnn','linear_spectrum','layout_cnn'),
          'temporal':('mean_mlp','gru','residual_gru')}

class ComponentVideoHead(nn.Module):
    def __init__(self,family,variant,original_head,mean,std):
        super().__init__()
        if family not in VARIANTS or variant not in VARIANTS[family]:raise ValueError('Unknown component variant')
        if mean.shape!=(2048,) or std.shape!=(2048,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std<=0):
            raise ValueError('Invalid train-only feature statistics')
        self.family,self.variant=family,variant
        self.register_buffer('mean',mean.detach().clone());self.register_buffer('std',std.detach().clone())
        self.full_head=nn.Linear(2048,2);self.full_head.load_state_dict(original_head.state_dict())
        self.full_head.requires_grad_(family=='full')
        if family=='frequency':
            if variant=='linear_spectrum':self.network=nn.Sequential(nn.Flatten(),nn.Linear(1024,2))
            else:
                layers=[nn.Conv2d(1,8,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(8,16,3,stride=2,padding=1),nn.ReLU()]
                if variant=='pooled_cnn':layers += [nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(16,2)]
                else:layers += [nn.Flatten(),nn.Linear(16*8*8,32),nn.ReLU(),nn.Linear(32,2)]
                self.network=nn.Sequential(*layers)
        if family=='temporal':
            self.project=nn.Linear(2048,32);self.head=nn.Linear(32,2)
            if variant!='mean_mlp':self.gru=nn.GRU(33,32,batch_first=True)
            if variant=='residual_gru':
                with torch.no_grad():self.head.weight.zero_();self.head.bias.zero_()

    def forward(self,clip):
        full,times=clip['full'],clip['times'];count=full.shape[0]
        if full.shape!=(count,2048) or times.shape!=(count,) or count<4:raise ValueError('Invalid sequence shape/length')
        if not torch.isfinite(full).all() or not torch.isfinite(times).all() or torch.any(times[1:]<=times[:-1]):
            raise ValueError('Invalid features/timestamp order')
        if self.family=='full':return mean_frame_log_prob(self.full_head(full))
        if self.family=='frequency':
            spectrum=clip['frequency']
            if spectrum.shape!=(count,1,32,32) or not torch.isfinite(spectrum).all():raise ValueError('Invalid spectral maps')
            return mean_frame_log_prob(self.network(spectrum))
        inputs=torch.tanh(self.project(((full-self.mean)/self.std).clamp(-6,6)))
        if self.variant=='mean_mlp':return self.head(inputs.mean(0))
        dt=torch.cat((times.new_zeros(1),times[1:]-times[:-1])).clamp(0,5)/5
        _,hidden=self.gru(torch.cat((inputs,dt[:,None]),1)[None])
        evidence=self.head(hidden[-1,0])
        if self.variant=='residual_gru':evidence=evidence+mean_frame_log_prob(self.full_head(full))
        return evidence
