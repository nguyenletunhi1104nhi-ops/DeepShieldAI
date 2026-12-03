"""Guard the experiment's domain weighting and the distinction between labels."""
import pytest

from scripts.train_joint_cached_heads import evaluate, loss_weights


def test_large_domain_and_long_video_cannot_dominate_training_loss():
    rows = []
    for domain, videos_per_class in [('small', 1), ('large', 5)]:
        for label in (0, 1):
            for video in range(videos_per_class):
                for _ in range(1 if video == 0 else 17):
                    rows.append({'domain': domain, 'label': str(label),
                                 'source_video_id': f'{label}-{video}'})
    weights = loss_weights(rows)
    for domain in ('small', 'large'):
        for label in (0, 1):
            total = sum(float(w) for r, w in zip(rows, weights)
                        if r['domain'] == domain and int(r['label']) == label)
            assert total == pytest.approx(.25)


def test_binary_success_does_not_become_a_fake_alert_or_certain_result():
    rows = [{'source_video_id': 'real', 'label': '0'},
            {'source_video_id': 'fake', 'label': '1'}]
    result = evaluate([.4, .6], rows)
    assert result['binary_accuracy'] == 1
    assert result['auc'] == 1
    assert result['alert_tpr'] == 0
    assert result['alert_fpr'] == 0
    assert result['uncertain_rate'] == 1


def test_statistics_use_videos_not_frames_and_keep_threshold_boundaries():
    rows = [{'source_video_id': 'real', 'label': '0'}] * 9 + [
        {'source_video_id': 'fake', 'label': '1'}]
    result = evaluate([.7] * 9 + [.3], rows)
    assert result['videos'] == 2
    assert result['binary_accuracy'] == 0
    assert result['alert_fpr'] == 1
    assert result['alert_tpr'] == 0
    assert result['uncertain_rate'] == 0
    assert result['auc'] == 0
