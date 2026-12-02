import hashlib
import csv
from collections import defaultdict

import numpy as np
from PIL import Image
import pytest
import torch

from backend.training import fit_head, read_crop, video_balanced_weights, video_metrics, load_crop_rows, better_checkpoint


def row(video, label):
    return {'source_video_id': video, 'label': str(label)}


def test_weights_balance_classes_and_videos_not_crop_counts():
    rows = [row('real_a', 0)]*4 + [row('real_b', 0)] + [row('fake_a', 1)]*2
    weights = video_balanced_weights(rows)
    totals = defaultdict(float)
    for r, w in zip(rows, weights):
        totals[r['source_video_id']] += float(w)
    assert totals == pytest.approx({'real_a': .25, 'real_b': .25, 'fake_a': .5})


def test_metrics_average_frames_per_video_and_report_uncertainty():
    rows = [row('r', 0)]*4 + [row('f', 1)]*2
    result = video_metrics([.1]*4+[.6]*2, rows)
    assert result['videos'] == 2 and result['binary_accuracy'] == 1
    assert result['outcomes'] == {'REAL': 1, 'UNCERTAIN': 1}
    assert result['confusion_matrix'] == {'tn': 1, 'fp': 0, 'fn': 0, 'tp': 1}
    assert result['video_log_loss'] == pytest.approx((-np.log(.9)-np.log(.6))/2)
    with pytest.raises(ValueError): video_metrics([float('nan')], [row('r', 0)])
    with pytest.raises(ValueError): video_metrics([.1], rows)


def test_epoch_zero_can_win_without_silently_promoting_changed_head():
    torch.manual_seed(42)
    head = torch.nn.Linear(2, 2)
    before = {k: v.clone() for k, v in head.state_dict().items()}
    features = torch.tensor([[1., 0.], [0., 1.]])
    rows = [row('r', 0), row('f', 1)]
    report = fit_head(head, features, rows, features, rows, epochs=8, lr=0., patience=2)
    assert report['best_epoch'] == 0 and len(report['history']) == 2
    assert report['selected_validation'] == report['baseline_validation']
    for key, value in head.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_head_learns_and_uses_loss_to_break_equal_balanced_accuracy():
    head = torch.nn.Linear(2, 2)
    with torch.no_grad():
        head.weight.zero_(); head.bias.zero_()
    features = torch.tensor([[1., 0.], [0., 1.]])
    rows = [row('r', 0), row('f', 1)]
    report = fit_head(head, features, rows, features, rows, epochs=4, lr=.1)
    assert report['best_epoch'] == 4
    assert report['selected_validation']['video_log_loss'] < report['baseline_validation']['video_log_loss']


def test_balanced_accuracy_exposes_majority_class_only_classifier():
    rows = [row('r' + str(i), 0) for i in range(9)] + [row('f', 1)]
    metrics = video_metrics([.1] * 10, rows)
    assert metrics['binary_accuracy'] == .9
    assert metrics['balanced_accuracy'] == .5
    assert metrics['real_recall'] == 1 and metrics['fake_recall'] == 0
    assert video_metrics([.1], [row('r', 0)])['balanced_accuracy'] is None


def test_selection_prioritizes_balanced_accuracy_over_lower_loss():
    incumbent = {'balanced_accuracy': .6, 'video_log_loss': .5}
    assert better_checkpoint({'balanced_accuracy': .7, 'video_log_loss': .8}, incumbent)
    assert not better_checkpoint({'balanced_accuracy': .5, 'video_log_loss': .2}, incumbent)
    assert better_checkpoint({'balanced_accuracy': .6, 'video_log_loss': .4}, incumbent)
    assert not better_checkpoint(incumbent, incumbent)
    with pytest.raises(ValueError, match='both video classes'):
        better_checkpoint({'balanced_accuracy': None, 'video_log_loss': .3}, incumbent)


def test_crop_rgb_normalization_and_integrity(tmp_path):
    rgb = np.zeros((256, 256, 3), np.uint8)
    rgb[:, :, 0] = 255
    path = tmp_path / 'face.png'
    Image.fromarray(rgb).save(path)
    record = {'crop_path': 'face.png', 'crop_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    batch = read_crop(tmp_path, record)
    assert batch.shape == (3, 256, 256) and batch.dtype == torch.float32
    assert batch[0].min() == 1 and batch[1:].max() == -1
    record['crop_sha256'] = 'bad'
    with pytest.raises(ValueError, match='hash mismatch'): read_crop(tmp_path, record)


def test_loader_rejects_video_leak_even_when_group_ids_and_crops_differ(tmp_path):
    for split in ('train', 'val', 'test'):
        records = [{'source_video_id': 'same_video', 'split': split, 'label': '0', 'class_name': 'REAL',
                    'group_id': 'different_' + split, 'source_ids': '["' + split + '"]',
                    'crop_sha256': 'different_hash_' + split, 'quality_eligible': 'True',
                    'crop_path': split + '/different_frame.png'}]
        with (tmp_path / f'{split}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    with pytest.raises(ValueError, match='Cross-split leakage'):
        load_crop_rows(tmp_path)
