from PIL import Image
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import create_face_crops as module


def test_segments_cover_long_source_without_changing_split():
    assert module.segment_ranges(30) == [(0, 30.)]
    assert module.segment_ranges(50.76) == [(0, 30.), (30, pytest.approx(20.76))]
    assert module.segment_ranges(30.04) == [(0, 30.), (30, pytest.approx(.04))]
    with pytest.raises(ValueError):
        module.segment_ranges(float('nan'))


def test_multiple_face_frame_rejects_whole_video_and_missing_frames_reduce_coverage():
    one = {'status': 'READY', 'crop_path': 'face.png', 'faces_detected': 1}
    multi = {'status': 'READY', 'crop_path': None, 'faces_detected': 2}
    assert module.quality_decision([one, multi])[0] is False
    missing = {'status': 'NO_FACE', 'crop_path': None, 'faces_detected': 0}
    assert module.quality_decision([one, missing])[0] is True
    assert module.quality_decision([one, missing, missing])[0] is False
    assert module.quality_decision([one], has_error=True)[0] is False


def test_export_preserves_rgb_source_group_label_and_long_video_timestamps(tmp_path, monkeypatch):
    root, out = tmp_path / 'raw', tmp_path / 'out'
    root.mkdir()
    out.mkdir()
    source = root / 'source.mp4'
    source.write_bytes(b'source fixture')
    row = {'id': 'video_fake_001.mp4', 'path': 'source.mp4', 'split': 'val', 'label': '1',
           'class_name': 'FAKE', 'group_id': 'ffpp:001', 'source': 'fixture',
           'original_path': '001_002.mp4', 'sha256': module.digest_file(source),
           'rights_status': 'NOT_VERIFIED', 'source_ids': ['001', '002'], 'duration_seconds': '31'}
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[:, :, 0] = 220
    metadata = {'frame_index': 0, 'timestamp_seconds': 0., 'faces_detected': 1, 'status': 'READY',
                'bbox_xywh': [10, 10, 40, 50], 'crop_xyxy_unclipped': [0, 0, 70, 70]}
    sample = SimpleNamespace(rgb=rgb, metadata=metadata)
    calls = []
    monkeypatch.setattr(module, 'normalize_segment', lambda src, dest, start, length, full: calls.append((start, length)))
    monkeypatch.setattr(module, 'preprocess_video', lambda *args: SimpleNamespace(samples=[sample], records=[metadata]))
    video, frames, crops = module.process_video(row, root.resolve(), out, object())
    assert calls == [(0, 30.), (30, 1.)]
    assert video['quality_eligible']
    assert [r['timestamp_seconds'] for r in frames] == [0., 30.]
    for crop in crops:
        assert crop['split'] == 'val' and crop['group_id'] == 'ffpp:001' and crop['label'] == '1'
        assert crop['rights_status'] == 'NOT_VERIFIED'
        saved = np.asarray(Image.open(out / crop['crop_path']).convert('RGB'))
        np.testing.assert_array_equal(saved, rgb)
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Source changed'):
        module.process_video(row, root.resolve(), out, object())


def test_manifest_loader_rejects_source_group_leakage(tmp_path):
    fixtures = []
    for index, split in enumerate(('train', 'val', 'test')):
        row = {'id': f'video_{index}.mp4', 'split': split, 'type': 'video', 'group_id': f'g{index}',
               'label': '0', 'class_name': 'REAL', 'decode_status': 'OK', 'integrity_issues': [],
               'source_ids': [f'{index:03d}'], 'sha256': f'hash{index}'}
        fixtures.append(row)
        module.write_csv(tmp_path / f'{split}.csv', [row], list(row))
    rows = module.load_rows(tmp_path)
    assert len(rows) == 3
    assert {r['type'] for r in rows} == {'video'}
    fixtures[1]['group_id'] = fixtures[0]['group_id']
    module.write_csv(tmp_path / 'val.csv', [fixtures[1]], list(fixtures[1]))
    with pytest.raises(ValueError, match='Cross-split leakage'):
        module.load_rows(tmp_path)
