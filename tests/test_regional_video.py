import pytest
import torch
from backend.app.models.regional_video import RegionalVideoHead,REGION_MODES

def inputs():
    torch.manual_seed(5)
    return torch.randn(5,2048),torch.randn(5,2048),torch.arange(5).float()

@pytest.mark.parametrize('mode,unused', [('eyes',1),('mouth',0)])
def test_single_region_cannot_use_the_other_region(mode,unused):
    model=RegionalVideoHead(torch.zeros(4096),torch.ones(4096),mode)
    data=list(inputs());before=model(*data)
    data[unused]=torch.full_like(data[unused],5.)
    torch.testing.assert_close(model(*data),before,atol=0,rtol=0)

@pytest.mark.parametrize('mode',REGION_MODES)
def test_video_score_is_mean_of_frame_scores_and_trains(mode):
    model=RegionalVideoHead(torch.zeros(4096),torch.ones(4096),mode)
    data=inputs();video=model(*data);frames=model.frame_logits(*data)
    torch.testing.assert_close(video.softmax(0),frames.softmax(1).mean(0))
    torch.nn.functional.cross_entropy(video[None],torch.tensor([1])).backward()
    assert torch.isfinite(model.head.weight.grad).all()

def test_rejects_invalid_statistics_and_temporal_contract():
    with pytest.raises(ValueError,match='statistics'):
        RegionalVideoHead(torch.zeros(4096),torch.zeros(4096))
    model=RegionalVideoHead(torch.zeros(4096),torch.ones(4096));eyes,mouth,times=inputs()
    times[2]=times[1]
    with pytest.raises(ValueError,match='increase'):model(eyes,mouth,times)
    with pytest.raises(ValueError,match='four'):model(eyes[:3],mouth[:3],times[:3])
    eyes[0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):model(eyes,mouth,times)
