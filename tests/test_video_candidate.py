import pytest
import torch

from scripts.controlled_video_development import prediction
from scripts.verify_video_candidate import compare_conditions, ensemble_score


def test_matched_comparison_rejects_different_videos_and_labels():
    with pytest.raises(ValueError, match='IDs'):
        compare_conditions([prediction('a', 0, .1)], [prediction('b', 0, .1)])
    with pytest.raises(ValueError, match='labels'):
        compare_conditions([prediction('a', 0, .1)], [prediction('a', 1, .1)])


def test_candidate_averages_member_probabilities_instead_of_logits():
    class Head:
        def __init__(self, score):
            self.score = score
        def __call__(self, features):
            return torch.tensor([1-self.score, self.score]).log()
    assert ensemble_score([Head(.1), Head(.2), Head(.9)], None) == pytest.approx(.4)


def test_encode_comparison_separates_warning_and_binary_changes():
    result = compare_conditions([prediction('a', 1, .8)], [prediction('a', 1, .6)])
    assert result['binary_flips'] == 0
    assert result['ui_label_changes'] == 1
    assert result['mean_absolute_score_change'] == pytest.approx(.2)
