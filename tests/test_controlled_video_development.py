import json

import numpy as np
import pytest
import torch

from scripts.controlled_video_development import fixed_crop, metrics, prediction, MatchedHead
from scripts.report_controlled_video_development import stability


def test_report_keeps_uncertain_fake_in_denominator():
    rows = [prediction('real', 0, .2), prediction('fake', 1, .63)]
    report = metrics(rows)
    assert report['binary_accuracy_scored_only'] == 1
    assert report['fake_alert_rate_all_fake_inputs'] == 0
    assert report['confident_coverage_all_inputs'] == .5
    assert report['label_or_status_counts']['UNCERTAIN'] == 1
    assert report['video_roc_auc_scored_only'] == 1


def test_saved_geometry_rejects_changed_dimensions():
    row = {'source_size_wh': json.dumps([12, 10])}
    with pytest.raises(ValueError, match='dimensions'):
        fixed_crop(np.zeros((10, 14, 3), dtype=np.uint8), row)


def test_head_gives_one_video_equal_weight_and_ignores_frame_order():
    torch.manual_seed(42)
    head = MatchedHead(torch.zeros(8), torch.ones(8))
    features = torch.randn(5, 8)
    expected = head(features)
    torch.testing.assert_close(head(features.flip(0)), expected)
    torch.testing.assert_close(head(features.repeat(3, 1)), expected)


def test_stability_separates_binary_flips_and_warning_changes():
    original = [prediction('r', 0, .2), prediction('f', 1, .8)]
    altered = [prediction('f', 1, .65), prediction('r', 0, .55)]
    result = stability({'original': original, 'h264_crf32': altered,
                        'half_resolution_crf20': original})
    assert result['h264_crf32']['binary_flips'] == 1
    assert result['h264_crf32']['ui_label_changes'] == 2
    assert result['half_resolution_crf20']['mean_absolute_score_change'] == 0
