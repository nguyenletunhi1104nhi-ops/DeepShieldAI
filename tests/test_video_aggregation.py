import numpy as np
import pytest
from backend.app.services.video_aggregation import VideoPolicy, aggregate_frames
from backend.app.services.deepfake_detector import ModelError


def rows(scores):
    return [{'timestamp_seconds':i/2,'fake_score':score,'faces_detected':1} for i,score in enumerate(scores)]


def test_isolated_peak_does_not_trigger_run():
    result=aggregate_frames(rows([.1,.1,.99,.1,.1]),VideoPolicy(2,'mean_or_sustained_run'))
    assert result['fake_score']==pytest.approx(.278)
    assert result['sustained_runs']==[]


def test_sustained_segment_is_preserved_alongside_global_mean():
    result=aggregate_frames(rows([.1]*10+[.8,.9,.85]+[.1]*10),VideoPolicy(2,'mean_or_sustained_run'))
    assert result['mean_fake_score']<.3
    assert result['fake_score']==pytest.approx(.85)
    assert result['sustained_runs']==[{'start_seconds':5.,'end_seconds':6.,'samples':3,'mean_fake_score':pytest.approx(.85)}]
    baseline=aggregate_frames(rows([.1]*10+[.8,.9,.85]+[.1]*10),VideoPolicy(2,'mean'))
    assert baseline['fake_score']==baseline['mean_fake_score']


@pytest.mark.parametrize('sequence',[[.8,None,.9,.8],[.8,.9,None,.8,.9]])
def test_missing_samples_break_continuity(sequence):
    assert aggregate_frames(rows(sequence),VideoPolicy(2,'mean_or_sustained_run'))['sustained_runs']==[]


def test_timestamp_gap_and_duplicate_break_continuity():
    sequence=rows([.9,.9,.9])
    sequence[2]['timestamp_seconds']=3
    assert aggregate_frames(sequence,VideoPolicy(2))['sustained_runs']==[]
    sequence[2]['timestamp_seconds']=.5
    assert aggregate_frames(sequence,VideoPolicy(2))['sustained_runs']==[]


def test_policy_limits_and_empty_scores():
    assert VideoPolicy(1).max_frames==30 and VideoPolicy(2).max_frames==60
    assert aggregate_frames(rows([None,None]))['fake_score'] is None
    with pytest.raises(ValueError): VideoPolicy(3)
    with pytest.raises(ValueError): VideoPolicy(2,'unknown')
    with pytest.raises(ModelError): aggregate_frames(rows([float('nan')]))


def test_two_frames_are_not_a_sustained_run():
    result=aggregate_frames(rows([.9,.9]),VideoPolicy(2,'mean_or_sustained_run'))
    assert result['sustained_runs']==[]
