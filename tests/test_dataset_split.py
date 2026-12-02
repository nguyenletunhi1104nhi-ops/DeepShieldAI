"""Dataset leakage checks: related sources, duplicate pixels, conflicts and unknown IDs."""
import copy
from pathlib import Path
import shutil

import pytest

from scripts.audit_momo_dataset import Groups, assign_splits, load_official


def row(name, original, label='1', sha=None, decoded=None):
    return {'id': name, 'original_path': 'FaceForensics++_C23/' + original,
            'source': 'bitmind/FaceForensicsC23', 'type': 'video', 'label': label,
            'sha256': sha or name, 'decoded_sha256': decoded or name,
            'width': 640, 'height': 480, 'decode_status': 'OK', 'integrity_issues': []}


def test_original_and_both_swap_directions_share_group_and_split():
    rows = [row('r', 'real/001.mp4', '0'), row('a', 'fake/FaceSwap/001_002.mp4'),
            row('b', 'fake/Deepfakes/002_001.mp4')]
    assign_splits(rows, {'001': 'train', '002': 'train'}, Groups())
    assert {r['split'] for r in rows} == {'train'}
    assert len({r['group_id'] for r in rows}) == 1


def test_pair_links_missing_local_original_via_official_groups():
    groups = Groups()
    groups.join('ffpp:001', 'ffpp:002')
    rows = [row('r', 'real/001.mp4', '0'), row('r2', 'real/002.mp4', '0')]
    assign_splits(rows, {'001': 'val', '002': 'val'}, groups)
    assert len({r['group_id'] for r in rows}) == 1


def test_cross_split_manipulation_and_unknown_lineage_are_quarantined():
    rows = [row('bad', 'fake/FaceSwap/001_002.mp4'),
            row('dfd', 'fake/DeepFakeDetection/05_16__walking.mp4')]
    assign_splits(rows, {'001': 'train', '002': 'test'}, Groups())
    assert all(r['split'] == 'quarantine' for r in rows)


def test_decoded_duplicate_across_source_splits_quarantines_component():
    rows = [row('a', 'real/001.mp4', '0', decoded='same_pixels'),
            row('b', 'real/002.mp4', '0', decoded='same_pixels')]
    assign_splits(rows, {'001': 'train', '002': 'test'}, Groups())
    assert all(r['split'] == 'quarantine' for r in rows)


def test_duplicate_copy_is_excluded_and_label_conflict_is_quarantined():
    rows = [row('a', 'real/001.mp4', '0', sha='same'),
            row('b', 'real/001.mp4', '0', sha='same')]
    conflict = copy.deepcopy(rows)
    assign_splits(rows, {'001': 'train'}, Groups())
    assert [r['split'] for r in rows] == ['train', 'excluded']
    assert rows[1]['duplicate_of'] == 'a'
    conflict[1].update(label='1', original_path='FaceForensics++_C23/fake/FaceSwap/001_002.mp4')
    assign_splits(conflict, {'001': 'train', '002': 'train'}, Groups())
    assert all(r['split'] == 'quarantine' for r in conflict)


def test_corrupt_media_quarantines_related_sources_and_stylegan_is_excluded():
    rows = [row('a', 'real/001.mp4', '0'), row('b', 'fake/FaceSwap/001_002.mp4')]
    rows[1]['decode_status'] = 'ERROR'
    rows.append({**row('image', '', '1'), 'type': 'image', 'source': 'RajuFace/140k-Real-and-Fake-Faces'})
    assign_splits(rows, {'001': 'train', '002': 'train'}, Groups())
    assert [r['split'] for r in rows] == ['quarantine', 'quarantine', 'excluded']


def test_pinned_official_splits_have_disjoint_720_140_140_sources():
    path = Path(__file__).resolve().parents[1] / 'configs/datasets/ffpp-official-splits'
    membership, _, _ = load_official(path)
    assert len(membership) == 1000
    assert {s: sum(v == s for v in membership.values()) for s in ('train', 'val', 'test')} == {
        'train': 720, 'val': 140, 'test': 140}


def test_modified_official_split_is_rejected(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'configs/datasets/ffpp-official-splits'
    target = tmp_path / 'splits'
    shutil.copytree(source, target)
    (target / 'train.json').write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_official(target)
