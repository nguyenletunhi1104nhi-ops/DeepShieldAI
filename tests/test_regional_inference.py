import numpy as np
import pytest
from dataclasses import replace
from backend.app.services.preprocessing import FaceSample
from backend.app.services.deepfake_detector import MODEL_CONFIG
from backend.app.services.face_regions import RegionError
from backend.app.services import video_prediction
from tests.test_video_prediction import processed

class RegionalStub:
    preprocess_config=replace(MODEL_CONFIG,min_valid_frames=2)
    model_version='regional-test'
    def __init__(self):self.calls=0
    def metadata(self):return {'inference_method':'mean_three_regional_heads'}
    def predict_samples(self,samples):
        self.calls+=1
        if self.calls==2:raise RegionError('missing region')
        return np.array([.9])

def test_insufficient_regional_coverage_never_uses_partial_scores():
    model=RegionalStub()
    result=video_prediction.predict_preprocessed_video(processed(),model,thumbnails=False)
    assert result['status']=='INSUFFICIENT_DATA' and result['fake_score'] is None
    assert result['frame_scores'][1]['status']=='INVALID_REGIONS'
    assert all(row['fake_score'] is None for row in result['frame_scores'])
    assert result['suspicious_frames']==[] and result['suspicious_moments']==[]
