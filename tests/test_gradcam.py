import numpy as np
import pytest
import torch

from backend.app.services.gradcam import cam_map, render_region, safe_explain
from backend.app.services.video_prediction import predict_preprocessed_video
from tests.test_video_prediction import Classifier, processed


def test_signed_channel_weights_and_relu():
    activation=torch.tensor([[[[1.,2.],[3.,4.]],[[4.,3.],[2.,1.]]]])
    gradient=torch.tensor([[[[1.,1.],[1.,1.]],[[-1.,-1.],[-1.,-1.]]]])
    np.testing.assert_allclose(cam_map(activation,gradient),[[0,0],[1/3,1]])


def test_zero_and_nonfinite_maps():
    value=torch.ones(1,2,3,3)
    assert not cam_map(value,-value).any()
    with pytest.raises(ValueError):cam_map(value,value*float('nan'))
    item=render_region(np.full((20,40,3),128,np.uint8),np.zeros((2,4),np.float32),'test')
    assert item['empty'] and item['native_map_size_wh']==[4,2]
    assert item['overlay'].startswith('data:image/jpeg;base64,')


def test_one_peak_explanation_only_and_no_explanation_for_invalid_video():
    class Model(Classifier):
        def __init__(self):super().__init__();self.explained=[]
        def explain_sample(self,sample):
            self.explained.append(sample.metadata['frame_index'])
            return {'status':'AVAILABLE','regions':[]}
    model=Model();result=predict_preprocessed_video(processed(),model)
    assert model.explained==[24]
    assert result['fake_score']==pytest.approx(.55)
    assert 'gradcam' not in result['frame_scores'][0]
    assert result['suspicious_frames'][0]['gradcam']['status']=='AVAILABLE'
    model=Model();predict_preprocessed_video(processed(multiple=True),model)
    assert not model.explained
    model=Model();predict_preprocessed_video(processed(),model,thumbnails=False)
    assert not model.explained


def test_explanation_failure_does_not_invent_heatmap():
    def fail():raise RuntimeError('no gradient')
    result=safe_explain(fail)
    assert result['status']=='UNAVAILABLE' and not result['regions']
