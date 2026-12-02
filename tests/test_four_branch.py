import pytest
import torch
from backend.app.models.four_branch import FourBranchVideo, mean_frame_log_prob, MODES

def fixture():
    torch.manual_seed(2)
    head=torch.nn.Linear(2048,2)
    model=FourBranchVideo(head,torch.zeros(2048),torch.ones(2048),torch.zeros(4096),torch.ones(4096))
    clip={'full':torch.randn(5,2048),'regional':torch.randn(5,4096),
          'frequency':torch.randn(5,1,32,32),'times':torch.arange(5).float()}
    return head,model,clip

def test_initial_fusion_exactly_preserves_full_face_video_probability():
    head,model,clip=fixture()
    expected=torch.softmax(head(clip['full']),1).mean(0)
    for mode in ('full','fusion'):
        torch.testing.assert_close(torch.softmax(model(clip,mode),0),expected)

@pytest.mark.parametrize('mode',MODES)
def test_all_modes_have_finite_trainable_gradients(mode):
    _,model,clip=fixture();model.set_mode(mode)
    loss=torch.nn.functional.cross_entropy(model(clip,mode)[None],torch.tensor([1]));loss.backward()
    gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)

def test_temporal_branch_rejects_out_of_order_and_short_sequences():
    _,model,clip=fixture();clip['times'][2]=clip['times'][1]
    with pytest.raises(ValueError,match='increasing'):model(clip,'temporal')
    for k in clip:clip[k]=clip[k][:3]
    with pytest.raises(ValueError,match='four'):model(clip,'temporal')

def test_log_probability_aggregation_stays_finite_for_extreme_logits():
    result=mean_frame_log_prob(torch.tensor([[1000.,-1000.],[-1000.,1000.]]))
    torch.testing.assert_close(result.exp(),torch.tensor([.5,.5]))
