import pytest
from backend.app.services.decision_policy import decision_policy,PROFILE
from backend.app.services.deepfake_detector import PredictionThresholds,classify_score
from backend.app.services.video_aggregation import VideoPolicy
from backend.app.services.video_prediction import predict_preprocessed_video
from tests.test_video_prediction import processed,Classifier


@pytest.mark.parametrize('score,label',[(0,'REAL'),(.3,'REAL'),(.300001,'UNCERTAIN'),
    (.499999,'UNCERTAIN'),(.5,'UNCERTAIN'),(.699999,'UNCERTAIN'),(.7,'FAKE'),(1,'FAKE')])
def test_fixed_alert_boundaries_do_not_use_binary_threshold(score,label):
    thresholds=PredictionThresholds()
    assert classify_score(score,thresholds)[0]==label
    assert decision_policy(thresholds)['alert_min']==.7


def test_policy_scope_and_experimental_overrides_are_explicit():
    policy=decision_policy(PredictionThresholds(),VideoPolicy())
    assert policy['version']==PROFILE and policy['purpose']=='review_only'
    assert not policy['independent_test_validated'] and not policy['probability_calibrated']
    assert decision_policy(PredictionThresholds(fake_min=.8))['version']=='experimental-override'
    assert decision_policy(PredictionThresholds(),VideoPolicy(2.))['version']=='experimental-override'
    assert decision_policy(PredictionThresholds(),VideoPolicy(aggregation='mean_or_sustained_run'))['version']=='experimental-override'


def test_insufficient_data_has_no_verdict_even_with_policy_metadata():
    result=predict_preprocessed_video(processed(sufficient=False),Classifier(),thumbnails=False)
    assert result['decision_policy']['version']==PROFILE
    assert result['status']=='INSUFFICIENT_DATA'
    assert result['fake_score'] is None and result['label'] is None
