import numpy as np
import pytest

from backend.app.services.preprocessing import FaceSample, PreprocessResult
from backend.app.services.deepfake_detector import MODEL_CONFIG
from backend.app.services import video_prediction as module


class Classifier:
    preprocess_config = MODEL_CONFIG
    model_version = 'test'

    def __init__(self):
        self.scores = iter([.2, .9])
        self.calls = 0

    def predict_batch(self, batch):
        self.calls += 1
        return np.array([next(self.scores)])


def processed(multiple=False, sufficient=True):
    records = [{'frame_index': i*24, 'timestamp_seconds': float(i),
                'faces_detected': 2 if multiple else 1, 'status': 'READY'} for i in range(2)]
    return PreprocessResult('video', 'READY' if sufficient else 'INSUFFICIENT_DATA',
        [FaceSample(np.zeros((256,256,3),np.uint8), np.zeros((3,256,256),np.float32), r) for r in records],
        records, frames_sampled=2, frames_expected=2 if sufficient else 8)


def test_scores_keep_timestamps_and_uncertainty(monkeypatch):
    monkeypatch.setattr(module, 'preprocess_video', lambda *args: processed())
    classifier = Classifier()
    result = module.predict_video('unused', None, classifier)
    assert result['fake_score'] == pytest.approx(.55)
    assert result['label'] == 'UNCERTAIN'
    assert result['suspicious_frames'][0]['timestamp_seconds'] == 1
    assert result['suspicious_frames'][0]['thumbnail'].startswith('data:image/jpeg;base64,')
    assert result['video_summary']['high_score_frames']==1
    assert result['video_summary']['peak']['timestamp_seconds']==1
    assert result['suspicious_moments'][0]['start_seconds']==1


@pytest.mark.parametrize('multiple,sufficient', [(True,True),(False,False)])
def test_unsupported_media_does_not_produce_scores(monkeypatch, multiple, sufficient):
    monkeypatch.setattr(module, 'preprocess_video', lambda *args: processed(multiple,sufficient))
    classifier = Classifier()
    result = module.predict_video('unused', None, classifier)
    assert classifier.calls == 0
    assert result['status'] == 'INSUFFICIENT_DATA'
    assert result['label'] is None and result['fake_score'] is None
    assert all(r['fake_score'] is None for r in result['frame_scores'])
    assert result['video_summary']['peak'] is None
    assert result['suspicious_moments']==[]


def test_context_preview_is_separate_from_model_crop_and_can_be_disabled():
    import base64
    import cv2
    item=processed()
    for sample in item.samples:sample.context_rgb=np.zeros((180,320,3),np.uint8)
    result=module.predict_preprocessed_video(item,Classifier())
    encoded=result['suspicious_frames'][0]['context_thumbnail'].split(',')[1]
    context=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
    assert context.shape[:2]==(180,320)
    clean=module.predict_preprocessed_video(item,Classifier(),thumbnails=False)
    assert all('thumbnail' not in f and 'context_thumbnail' not in f for f in clean['frame_scores'])


def test_two_fps_policy_is_passed_to_preprocessing(monkeypatch):
    from backend.app.services.video_aggregation import VideoPolicy
    def preprocess(path,detector,config):
        assert config.sample_fps==2 and config.max_frames==60
        return processed()
    monkeypatch.setattr(module,'preprocess_video',preprocess)
    result=module.predict_video('unused',None,Classifier(),policy=VideoPolicy(2,'mean_or_sustained_run'))
    assert result['sampling_fps']==2 and result['sampling_max_frames']==60
    assert result['aggregation_method']=='mean_or_sustained_run'
    assert result['mean_fake_score']==pytest.approx(.55)


@pytest.mark.parametrize('multiple,sufficient', [(False,True),(True,True),(False,False)])
def test_preprocessed_baseline_matches_web_wrapper(monkeypatch, multiple, sufficient):
    item = processed(multiple, sufficient)
    monkeypatch.setattr(module, 'preprocess_video', lambda *args: item)
    web = module.predict_video('unused', None, Classifier(), thumbnails=False)
    baseline = module.predict_preprocessed_video(item, Classifier(), thumbnails=False)
    web.pop('processing_ms'); baseline.pop('processing_ms')
    assert web == baseline
