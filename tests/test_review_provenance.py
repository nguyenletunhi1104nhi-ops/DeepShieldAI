import io
import json
from pathlib import Path
import zlib

import pytest

from scripts.finalize_crop_review import quality_decision, verify_source_labels
from scripts.fetch_mirror_zip_index import RangeReader
from scripts.audit_momo_dataset import write_csv


def test_review_keeps_compression_and_excludes_reflection_without_relabeling():
    base = {'source_video_id': 'video_real_020.mp4', 'auto_review_flags': '["LOW_LAPLACIAN_VARIANCE"]',
            'source_label': 'REAL'}
    assert quality_decision(base)[0] == 'KEEP_LOW_DETAIL'
    assert base['source_label'] == 'REAL'
    assert quality_decision({**base, 'source_video_id': 'video_real_012.mp4'})[0] == 'EXCLUDE_CROP_ARTIFACT'
    assert quality_decision({**base, 'auto_review_flags': '["REFLECTION_PADDING_REVIEW"]'})[0] == 'KEEP_MILD_PADDING'


def test_source_correspondence_rejects_tampered_payload_and_label(tmp_path):
    source = tmp_path / 'clip.mp4'
    source.write_bytes(b'fixture video bytes')
    row = {'id': 'v.mp4', 'path': 'clip.mp4', 'type': 'video', 'label': '0',
           'original_path': 'FaceForensics++_C23/real/001.mp4'}
    write_csv(tmp_path / 'metadata.csv', [row], list(row))
    entry = {'path': row['original_path'], 'bytes': source.stat().st_size,
             'crc32': f'{zlib.crc32(source.read_bytes()):08x}'}
    index = tmp_path / 'index.json'
    index.write_text(json.dumps({'entries': [entry]}))
    result = verify_source_labels(tmp_path, index)
    assert result['v.mp4']['mirror_size_crc32_match']
    assert not result['v.mp4']['independent_forensic_label_verified']
    source.write_bytes(b'different data')
    with pytest.raises(ValueError, match='correspondence mismatch'):
        verify_source_labels(tmp_path, index)
    source.write_bytes(b'fixture video bytes')
    row['label'] = '1'
    write_csv(tmp_path / 'metadata.csv', [row], list(row))
    with pytest.raises(ValueError, match='correspondence mismatch'):
        verify_source_labels(tmp_path, index)


def test_remote_index_never_reads_full_archive_when_server_ignores_range(monkeypatch):
    class Response:
        status = 200
        headers = {}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, count): raise AssertionError('Full archive body must not be read')
    monkeypatch.setattr('urllib.request.urlopen', lambda *args, **kwargs: Response())
    with pytest.raises(ValueError, match='bounded range'):
        RangeReader('https://example.org/archive.zip', 100).read(10)


def test_remote_index_validates_exact_range_and_budget(monkeypatch):
    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range': 'bytes 90-99/100'}
    monkeypatch.setattr('urllib.request.urlopen', lambda *args, **kwargs: Response(b'1234567890'))
    reader = RangeReader('https://example.org/archive.zip', 100)
    reader.seek(-10, 2)
    assert reader.read() == b'1234567890'
    assert reader.bytes_read == 10 and reader.read() == b''
    with pytest.raises(ValueError): reader.seek(-1)
    with pytest.raises(ValueError, match='limit'):
        RangeReader('https://example.org/large.zip', 20*1024**2).read(9*1024**2)
