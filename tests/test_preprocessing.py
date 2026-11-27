from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image
import pytest

from backend.app.services.image_processor import preprocess_image
from backend.app.services.preprocessing import Detection, MediaError, PreprocessConfig, normalize_rgb, process_frame
from backend.app.services.video_processor import preprocess_video
from backend.preprocess_cli import save_result
from scripts.prepare_dataset import extract_dataset


class StubDetector:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.images = []

    def detect(self, image):
        self.images.append(image.copy())
        return self.detections


def test_rgb_channels_normalization_and_chw():
    config = PreprocessConfig()
    rgb = np.array([[[255, 127, 0]]], dtype=np.uint8)
    tensor = normalize_rgb(rgb, config)
    assert tensor.shape == (3, 1, 1) and tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[:, 0, 0], [1, 127/127.5-1, -1], atol=1e-6)


def test_largest_face_clipping_padding_and_inverse_transform():
    image = np.full((80, 100, 3), (0, 0, 255), dtype=np.uint8)
    detector = StubDetector([Detection((30, 30, 32, 32), .99), Detection((-10, -10, 70, 70), .9)])
    sample, record = process_frame(image, detector, PreprocessConfig())
    assert record['bbox_xywh'] == [0, 0, 60, 60]
    assert record['padding_tblr'][0] > 0
    assert record['padding_tblr'][2] > 0
    assert record['faces_detected'] == 2
    assert sample.tensor.shape == (3, 299, 299)
    assert tuple(sample.rgb[150, 150]) == (255, 0, 0)
    left, top, right, bottom = record['crop_xyxy_unclipped']
    assert right-left == bottom-top


def test_no_face_is_insufficient_not_real(tmp_path):
    path = tmp_path / 'blank.png'
    Image.new('RGB', (100, 100)).save(path)
    result = preprocess_image(path, StubDetector())
    assert result.status == 'INSUFFICIENT_DATA' and not result.samples
    assert 'label' not in result.summary() and 'fake_score' not in result.summary()


def test_image_exif_orientation_and_transparency(tmp_path):
    path = tmp_path / 'rotate.jpg'
    image = Image.new('RGB', (80, 40), 'red')
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    detector = StubDetector()
    preprocess_image(path, detector)
    assert detector.images[0].shape == (80, 40, 3)
    path = tmp_path / 'alpha.png'
    Image.new('RGBA', (50, 50), (0, 0, 0, 0)).save(path)
    preprocess_image(path, detector)
    assert np.all(detector.images[-1] == 255)


@pytest.mark.parametrize('kind,code', [('broken', 'DECODE_ERROR'), ('wrong', 'CONTENT_FORMAT_MISMATCH'),
                                      ('large', 'FILE_TOO_LARGE'), ('pixels', 'TOO_MANY_PIXELS')])
def test_invalid_images(tmp_path, kind, code):
    path = tmp_path / 'input.png'
    config = PreprocessConfig()
    if kind == 'broken':
        path.write_bytes(b'not an image')
    else:
        Image.new('RGB', (100, 100)).save(path, format='JPEG' if kind == 'wrong' else 'PNG')
        if kind == 'large':
            config = PreprocessConfig(max_image_bytes=10)
        elif kind == 'pixels':
            config = PreprocessConfig(max_pixels=100)
    with pytest.raises(MediaError) as error:
        preprocess_image(path, StubDetector(), config)
    assert error.value.code == code


def make_video(path: Path, seconds=3, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (80, 80))
    assert writer.isOpened()
    for _ in range(seconds*fps):
        writer.write(np.full((80, 80, 3), 100, dtype=np.uint8))
    writer.release()


def test_video_sampling_timestamps_and_duration_limit(tmp_path):
    path = tmp_path / 'clip.mp4'
    make_video(path)
    detector = StubDetector([Detection((10, 10, 50, 50), .95)])
    result = preprocess_video(path, detector)
    assert result.status == 'READY'
    assert result.frames_sampled == 3 and result.coverage == 1
    assert [r['frame_index'] for r in result.records] == [0, 10, 20]
    assert [r['timestamp_seconds'] for r in result.records] == [0., 1., 2.]
    with pytest.raises(MediaError) as error:
        preprocess_video(path, detector, PreprocessConfig(max_duration=2))
    assert error.value.code == 'VIDEO_TOO_LONG'


def test_video_coverage_and_frame_limit(tmp_path):
    path = tmp_path / 'clip.mp4'
    make_video(path)

    class OneFace:
        calls = 0

        def detect(self, image):
            self.calls += 1
            return [Detection((10, 10, 50, 50), .95)] if self.calls == 1 else []

    result = preprocess_video(path, OneFace())
    assert result.status == 'INSUFFICIENT_DATA'
    assert result.coverage == pytest.approx(1/3)
    result = preprocess_video(path, StubDetector(), PreprocessConfig(max_frames=2))
    assert result.frames_sampled == 2
    assert 'FRAME_LIMIT_REACHED' in result.warnings


def test_video_wrong_content(tmp_path):
    path = tmp_path / 'fake.mp4'
    path.write_bytes(b'this is not mp4 data')
    with pytest.raises(MediaError) as error:
        preprocess_video(path, StubDetector())
    assert error.value.code == 'CONTENT_FORMAT_MISMATCH'


def test_result_tensor_and_metadata_written_together(tmp_path):
    image = tmp_path / 'face.png'
    Image.new('RGB', (80, 80), 'red').save(image)
    config = PreprocessConfig()
    result = preprocess_image(image, StubDetector([Detection((0, 0, 60, 60), .9)]), config)
    destination = tmp_path / 'out'
    save_result(result, destination, config)
    np.testing.assert_equal(np.load(destination / 'faces.npy', allow_pickle=False)[0], result.samples[0].tensor)
    assert (destination / 'face_000.png').is_file()
    import json
    metadata = json.loads((destination / 'metadata.json').read_text())
    assert metadata['frames'][0]['tensor_index'] == 0
    assert metadata['tensor_contract']['checkpoint_compatibility'] == 'UNVERIFIED'
    with pytest.raises(FileExistsError):
        save_result(result, destination, config)


def test_zip_traversal_rejected_before_extracting(tmp_path):
    archive = tmp_path / 'unsafe.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../escape.txt', 'bad')
    with pytest.raises(ValueError):
        extract_dataset(archive, tmp_path / 'dataset')
    assert not (tmp_path / 'escape.txt').exists()


def test_invalid_config():
    with pytest.raises(ValueError):
        PreprocessConfig(std=(0, .5, .5))
    with pytest.raises(ValueError):
        PreprocessConfig(sample_fps=0)


def test_truncated_video_does_not_inflate_coverage(tmp_path, monkeypatch):
    path = tmp_path / 'truncated.mp4'
    path.write_bytes(b'\x00\x00\x00\x18ftypisom' + b'\x00'*20)

    class TruncatedCapture:
        index = -1
        released = False

        def isOpened(self):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_COUNT: 30,
                    cv2.CAP_PROP_FRAME_WIDTH: 80, cv2.CAP_PROP_FRAME_HEIGHT: 80,
                    cv2.CAP_PROP_POS_MSEC: 0}.get(prop, 0)

        def grab(self):
            self.index += 1
            return self.index == 0

        def retrieve(self):
            return True, np.zeros((80, 80, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    capture = TruncatedCapture()
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _: capture)
    result = preprocess_video(path, StubDetector([Detection((0, 0, 50, 50), .95)]))
    assert capture.released
    assert result.status == 'INSUFFICIENT_DATA' and result.coverage == pytest.approx(1/3)
    assert result.frames_expected == 3 and result.frames_sampled == 1
    assert [r['status'] for r in result.records] == ['READY', 'DECODE_ERROR', 'DECODE_ERROR']


def test_video_capture_released_on_detector_failure(tmp_path, monkeypatch):
    path = tmp_path / 'clip.mp4'
    make_video(path, seconds=1)
    original = cv2.VideoCapture
    capture = original(str(path))
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _: capture)

    class BrokenDetector:
        def detect(self, image):
            raise RuntimeError('Detector failed')

    with pytest.raises(RuntimeError):
        preprocess_video(path, BrokenDetector())
    assert not capture.isOpened()
