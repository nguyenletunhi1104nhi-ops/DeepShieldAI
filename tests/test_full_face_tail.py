import torch
from torch import nn
from torch.nn import functional as F

from backend.full_face_tail import prefix_features,tail_logits,configure_tail


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3=nn.Conv2d(3,4,1)
        self.bn3=nn.BatchNorm2d(4)
        self.conv4=nn.Conv2d(4,6,1)
        self.bn4=nn.BatchNorm2d(6)
        self.last_linear=nn.Linear(6,2)
        self.relu=nn.ReLU()
    def fea_part1(self,x):return x
    def fea_part2(self,x):return x
    def fea_part3(self,x):return x
    def fea_part4(self,x):return x
    def classifier(self,x):return self.last_linear(F.adaptive_avg_pool2d(F.relu(x),1).flatten(1))
    def forward(self,x):return tail_logits(self,prefix_features(self,x))


def test_tail_updates_only_final_convolution_and_head_with_fixed_batchnorm():
    torch.manual_seed(42)
    model=ToyModel().eval()
    x=torch.rand(2,3,8,8)
    with torch.no_grad():
        prefix=prefix_features(model,x)
        expected=model(x)
    torch.testing.assert_close(tail_logits(model,prefix),expected)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    groups=configure_tail(model)
    assert not model.training and not model.bn3.training and not model.bn4.training
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={
        'conv4.weight','conv4.bias','last_linear.weight','last_linear.bias'}
    optimizer=torch.optim.AdamW(groups)
    loss=F.cross_entropy(tail_logits(model,prefix),torch.tensor([0,1]))
    loss.backward();optimizer.step()
    changed=[]
    for name,value in model.state_dict().items():
        if not torch.equal(value,before[name]):
            changed.append(name)
            assert name.startswith(('conv4.','last_linear.'))
    assert any(n.startswith('conv4.') for n in changed)
    with torch.no_grad():torch.testing.assert_close(model(x),tail_logits(model,prefix))
