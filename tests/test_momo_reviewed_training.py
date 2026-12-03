import pytest
import torch

from scripts.train_momo_reviewed import match_features


def test_reviewed_feature_selection_keeps_exact_crop_hash_and_order():
    old = [{'crop_path': 'a', 'crop_sha256': 'x'}, {'crop_path': 'b', 'crop_sha256': 'y'}]
    values = torch.arange(4096).reshape(2, 2048)
    torch.testing.assert_close(match_features(old, [old[1], old[0]], values), values.flip(0))
    with pytest.raises(ValueError, match='differs'):
        match_features(old, [{'crop_path': 'a', 'crop_sha256': 'wrong'}], values)


def test_reviewed_feature_selection_rejects_ambiguous_source_rows():
    row = {'crop_path': 'a', 'crop_sha256': 'x'}
    with pytest.raises(ValueError, match='cache'):
        match_features([row, row], [row], torch.zeros(2, 2048))
