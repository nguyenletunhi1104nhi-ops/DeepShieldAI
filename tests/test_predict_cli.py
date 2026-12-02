import json
import io

import pytest

from backend import predict_cli as cli
from backend.app.services.preprocessing import MediaError


@pytest.mark.parametrize('status,score,exit_code', [('SUCCESS', .8, 0), ('INSUFFICIENT_DATA', None, 2)])
def test_video_uses_normalized_media_and_cleans_temporary_files(tmp_path, monkeypatch, capsys, status, score, exit_code):
    original = tmp_path / 'source.mov'
    original.write_bytes(b'original')
    output = tmp_path / 'result.json'
    normalized_paths = []
    classifier, detector = object(), object()

    def normalize(source, destination):
        assert source == original
        destination.write_bytes(b'normalized')
        normalized_paths.append(destination)
        return {'normalization': 'web-contract', 'source_duration_seconds': 2.}

    def predict(source, faces, model, *, thumbnails, policy):
        assert source == normalized_paths[0] and source.read_bytes() == b'normalized'
        assert model is classifier and faces is detector
        assert not thumbnails and policy.sample_fps == 2 and policy.aggregation == 'mean'
        return {'media_type': 'video', 'status': status, 'fake_score': score}

    monkeypatch.setattr(cli, 'normalize_video', normalize)
    monkeypatch.setattr(cli, 'XceptionDetector', lambda *a, **kw: classifier)
    monkeypatch.setattr(cli, 'YuNetDetector', lambda *a: detector)
    monkeypatch.setattr(cli, 'predict_video', predict)
    code = cli.main(['video', '--input', str(original), '--output', str(output), '--sample-fps', '2', '--no-thumbnails',
                     '--temp-dir', str(tmp_path)])
    assert code == exit_code
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(output.read_text(encoding='utf-8'))
    assert result['fake_score'] == score and result['normalization'] == 'web-contract'
    assert not normalized_paths[0].parent.exists()
    assert original.read_bytes() == b'original'


def test_invalid_video_fails_before_loading_weights_and_never_writes_prediction(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'result.json'
    def reject(*args):
        raise MediaError('VIDEO_TOO_LONG', 'Video quá dài.', 422)
    def model_must_not_load(*args, **kwargs):
        raise AssertionError('Invalid video must not load the classifier')
    monkeypatch.setattr(cli, 'normalize_video', reject)
    monkeypatch.setattr(cli, 'XceptionDetector', model_must_not_load)
    assert cli.main(['video', '--input', 'bad.mp4', '--output', str(output), '--temp-dir', str(tmp_path)]) == 1
    result = json.loads(capsys.readouterr().err)
    assert result['code'] == 'VIDEO_TOO_LONG' and result['http_status'] == 422
    assert 'fake_score' not in result and not output.exists()


def test_existing_output_is_preserved_without_running_inference(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'result.json'
    output.write_text('keep', encoding='utf-8')
    def unexpected(*args, **kwargs):
        raise AssertionError('Must reject existing output before inference')
    monkeypatch.setattr(cli, 'normalize_video', unexpected)
    assert cli.main(['video', '--input', 'unused.mp4', '--output', str(output)]) == 1
    assert output.read_text() == 'keep'
    assert json.loads(capsys.readouterr().err)['code'] == 'MODEL_OR_CONFIGURATION_ERROR'


def test_image_command_keeps_using_the_original_image_pipeline(tmp_path, monkeypatch, capsys):
    source = tmp_path / 'image.jpg'
    model, detector = object(), object()
    monkeypatch.setattr(cli, 'XceptionDetector', lambda *args, **kw: model)
    monkeypatch.setattr(cli, 'YuNetDetector', lambda *args: detector)
    def predict(path, faces, classifier):
        assert path == source and faces is detector and classifier is model
        return {'media_type': 'image', 'status': 'SUCCESS', 'fake_score': .2}
    monkeypatch.setattr(cli, 'predict_image', predict)
    assert cli.main(['image', '--input', str(source)]) == 0
    assert json.loads(capsys.readouterr().out)['media_type'] == 'image'


def test_vietnamese_json_works_with_windows_legacy_stdout_encoding(tmp_path, monkeypatch):
    message = 'Chưa phát hiện dấu hiệu giả mạo khuôn mặt.'
    output = tmp_path / 'result.json'
    monkeypatch.setattr(cli, 'XceptionDetector', lambda *a, **kw: object())
    monkeypatch.setattr(cli, 'YuNetDetector', lambda *a: object())
    monkeypatch.setattr(cli, 'predict_image', lambda *a: {'status': 'SUCCESS', 'message': message})
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding='cp1252')
    with monkeypatch.context() as patch:
        patch.setattr(cli.sys, 'stdout', stream)
        assert cli.main(['image', '--input', 'unused.jpg', '--output', str(output)]) == 0
    stream.flush()
    assert json.loads(buffer.getvalue().decode('ascii'))['message'] == message
    assert json.loads(output.read_text(encoding='utf-8'))['message'] == message
