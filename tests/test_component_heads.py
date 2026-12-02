import pytest
import torch
from backend.app.models.component_heads import ComponentVideoHead,VARIANTS

def model_and_clip(family,variant):
    torch.manual_seed(8);head=torch.nn.Linear(2048,2)
    model=ComponentVideoHead(family,variant,head,torch.zeros(2048),torch.ones(2048))
    clip={'full':torch.randn(6,2048),'frequency':torch.randn(6,1,32,32),'times':torch.arange(6).float()}
    return head,model,clip

@pytest.mark.parametrize('family,variant',[(f,v) for f,vs in VARIANTS.items() for v in vs])
def test_component_logits_and_gradients(family,variant):
    _,model,clip=model_and_clip(family,variant)
    logits=model(clip);assert logits.shape==(2,) and torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits[None],torch.tensor([1])).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

def test_residual_gru_initially_preserves_pretrained_probability():
    head,model,clip=model_and_clip('temporal','residual_gru')
    torch.testing.assert_close(model(clip).softmax(0),head(clip['full']).softmax(1).mean(0))

def test_mean_temporal_control_is_order_invariant_but_gru_responds_to_order():
    _,model,clip=model_and_clip('temporal','mean_mlp')
    reverse={**clip,'full':clip['full'].flip(0)}
    torch.testing.assert_close(model(clip),model(reverse),atol=1e-6,rtol=1e-6)
    _,model,clip=model_and_clip('temporal','gru')
    assert not torch.allclose(model(clip),model({**clip,'full':clip['full'].flip(0)}),atol=1e-6,rtol=0)
