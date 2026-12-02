import numpy as np
import pytest
import torch
from types import SimpleNamespace
from backend.app.services.ai_image_detector import AIImageDetector,ai_label

@pytest.mark.parametrize('score,label',[(.1,'PHOTO_LIKE'),(.3,'PHOTO_LIKE'),(.5,'UNCERTAIN'),(.7,'AI_GENERATED'),(.9,'AI_GENERATED')])
def test_image_generation_labels_are_not_face_swap_labels(score,label):assert ai_label(score)==label

def test_ai_is_column_zero_not_xception_column_one():
    model=AIImageDetector.__new__(AIImageDetector);model.device=torch.device('cpu')
    model.processor=lambda **kw:{'pixel_values':torch.zeros(1,3,224,224)}
    class Stub:
        def __call__(self,**kw):return SimpleNamespace(logits=torch.tensor([[2.,0.]]))
    model.model=Stub()
    scores=model.predict_rgb_batch([np.zeros((32,48,3),np.uint8)])
    assert scores[0]==pytest.approx(.880797,rel=1e-5)

def test_invalid_scores_fail_closed():
    with pytest.raises(RuntimeError):ai_label(float('nan'))
