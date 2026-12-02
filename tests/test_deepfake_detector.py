from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.services.deepfake_detector import (
    DEFAULT_CHECKPOINT, MODEL_CONFIG, ModelError, PredictionThresholds,
    XceptionDetector, classify_score, download_checkpoint, predict_image,
)
from backend.app.services.preprocessing import Detection


@pytest.mark.parametrize('score,label,binary,risk', [
    (0, 'REAL', 'REAL', 'LOW'), (.3, 'REAL', 'REAL', 'LOW'),
    (.30001, 'UNCERTAIN', 'REAL', 'MEDIUM'), (.5, 'UNCERTAIN', 'FAKE', 'MEDIUM'),
    (.69999, 'UNCERTAIN', 'FAKE', 'MEDIUM'), (.7, 'FAKE', 'FAKE', 'HIGH'),
    (1, 'FAKE', 'FAKE', 'HIGH'),
])
def test_threshold_boundaries(score, label, binary, risk):
    assert classify_score(score, PredictionThresholds()) == (label, binary, risk)


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -.1, 1.1])
def test_invalid_scores_fail_closed(score):
    with pytest.raises(ModelError):
        classify_score(score, PredictionThresholds())


class FaceDetector:
    def __init__(self, face=True):
        self.face = face

    def detect(self, image):
        return [Detection((10, 10, 60, 60), .95)] if self.face else []


class StubClassifier:
    preprocess_config = MODEL_CONFIG
    model_version = 'test-double'

    def predict_batch(self, batch):
        assert batch.dtype == np.float32 and batch.shape == (1, 3, 256, 256)
        self.called = True
        return np.array([.8], dtype=np.float32)


def test_predict_image_reuses_checkpoint_preprocessing_and_score(tmp_path):
    path = tmp_path / 'face.png'
    Image.new('RGB', (90, 90), 'red').save(path)
    result = predict_image(path, FaceDetector(), StubClassifier())
    assert result['status'] == 'SUCCESS' and result['label'] == 'FAKE'
    assert result['analysis_task']=='face_manipulation_signals'
    assert result['ai_generation_assessment']['supported'] is False
    assert result['ai_generation_assessment']['label'] is None
    assert result['binary_label'] == 'FAKE' and result['fake_score'] == pytest.approx(.8)
    assert result['real_score'] == pytest.approx(.2)
    assert result['face']['output_size'] == 256


def test_no_face_never_calls_classifier_or_assigns_label(tmp_path):
    path = tmp_path / 'empty.png'
    Image.new('RGB', (90, 90)).save(path)
    classifier = StubClassifier()
    result = predict_image(path, FaceDetector(face=False), classifier)
    assert not hasattr(classifier, 'called')
    assert result['status'] == 'INSUFFICIENT_DATA'
    assert all(result[key] is None for key in ('label', 'binary_label', 'fake_score', 'real_score', 'risk_level'))


def test_multiple_image_faces_do_not_score_one_person_as_the_whole_image(tmp_path):
    class MultipleFaces:
        def detect(self, image):
            return [Detection((10, 10, 60, 60), .95), Detection((95, 10, 60, 60), .96)]
    path = tmp_path / 'group.png'
    Image.new('RGB', (180, 100), 'red').save(path)
    classifier = StubClassifier()
    result = predict_image(path, MultipleFaces(), classifier)
    assert result['faces_detected'] == 2 and result['status'] == 'INSUFFICIENT_DATA'
    assert not hasattr(classifier, 'called')
    assert result['face'] is None and 'MULTIPLE_FACES_NOT_SUPPORTED' in result['warnings']
    assert all(result[key] is None for key in ('label', 'binary_label', 'fake_score', 'real_score', 'risk_level'))


class LogitModel(torch.nn.Module):
    def forward(self, batch):
        assert not torch.is_grad_enabled()
        return torch.tensor([[0., 2.]]).repeat(len(batch), 1), None


def unloaded_classifier():
    classifier = XceptionDetector.__new__(XceptionDetector)
    classifier.model = LogitModel().eval()
    classifier.device = torch.device('cpu')
    return classifier


def test_softmax_uses_fake_index_one_in_inference_mode():
    classifier = unloaded_classifier()
    batch = np.zeros((2, 3, 256, 256), dtype=np.float32)
    scores = classifier.predict_batch(batch)
    np.testing.assert_allclose(scores, [0.880797, 0.880797], rtol=1e-5)


@pytest.mark.parametrize('batch', [
    np.zeros((1, 3, 299, 299), dtype=np.float32),
    np.zeros((1, 256, 256, 3), dtype=np.float32),
    np.zeros((1, 3, 256, 256), dtype=np.uint8),
    np.full((1, 3, 256, 256), np.nan, dtype=np.float32),
    np.full((1, 3, 256, 256), 255, dtype=np.float32),
])
def test_bad_tensor_rejected(batch):
    with pytest.raises(ValueError):
        unloaded_classifier().predict_batch(batch)


def test_missing_or_tampered_weights_never_use_random_model(tmp_path):
    with pytest.raises(ModelError, match='missing'):
        XceptionDetector(tmp_path / 'missing.pth')
    path = tmp_path / 'bad.pth'
    path.write_bytes(b'invalid checkpoint')
    with pytest.raises(ModelError, match='checksum'):
        XceptionDetector(path)
    with pytest.raises(ModelError, match='checksum'):
        download_checkpoint(path)
    assert path.read_bytes() == b'invalid checkpoint'


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason='Download verified Xception weights for integration test')
def test_actual_verified_pretrained_checkpoint():
    classifier = XceptionDetector()
    scores = classifier.predict_batch(np.zeros((1, 3, 256, 256), dtype=np.float32))
    assert not classifier.model.training
    assert scores.shape == (1,) and np.isfinite(scores).all()
    assert 0 <= scores[0] <= 1


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        PredictionThresholds(real_max=.7, fake_min=.3)


def test_bad_download_is_rejected_without_leaving_checkpoint(tmp_path, monkeypatch):
    import io
    import urllib.request
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'bad weights'))
    destination = tmp_path / 'model.pth'
    with pytest.raises(ModelError, match='checksum'):
        download_checkpoint(destination)
    assert not destination.exists()
    assert not list(tmp_path.glob('*.download'))
