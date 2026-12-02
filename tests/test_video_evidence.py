import pytest
from backend.app.services.deepfake_detector import ModelError
from backend.app.services.video_evidence import video_evidence

def frames(scores,step=1.):
    return [{'frame_index':i*12,'timestamp_seconds':i*step,'fake_score':score} for i,score in enumerate(scores)]

def test_moments_break_at_low_or_missing_samples_and_keep_fractional_timestamps():
    result=video_evidence(frames([.8,.9,None,.85,.2,.95],.5),2.)
    moments=result['suspicious_moments']
    assert [(m['start_seconds'],m['end_seconds'],m['samples']) for m in moments]==[(0.,.5,2),(1.5,1.5,1),(2.5,2.5,1)]
    assert result['video_summary']['peak']['timestamp_seconds']==2.5
    assert result['video_summary']['scored_frames']==5
    assert result['video_summary']['high_score_frames']==4

def test_timestamp_gap_never_claims_unobserved_interval():
    data=frames([.9,.8]);data[1]['timestamp_seconds']=7.
    assert len(video_evidence(data)['suspicious_moments'])==2

def test_unsupported_no_scores_has_no_suspicion_or_peak():
    result=video_evidence(frames([None,None]))
    assert result['suspicious_moments']==[]
    assert result['video_summary']['peak'] is None
    assert result['video_summary']['unscored_frames']==2

def test_invalid_timestamp_and_score_fail_closed():
    with pytest.raises(ModelError):video_evidence(frames([float('nan')]))
    data=frames([.8]);data[0]['timestamp_seconds']=-1
    with pytest.raises(ValueError):video_evidence(data)
