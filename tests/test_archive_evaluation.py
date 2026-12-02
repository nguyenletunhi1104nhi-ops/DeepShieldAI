import pytest

from scripts.evaluate_media_archive import summarize


def test_binary_uncertainty_and_unsupported_denominators_are_kept_separate():
    rows=[{'source_label':0,'status':'SUCCESS','label':'FAKE','binary_label':'FAKE','fake_score':.8},
          {'source_label':1,'status':'SUCCESS','label':'UNCERTAIN','binary_label':'FAKE','fake_score':.6},
          {'source_label':1,'status':'INSUFFICIENT_DATA','label':None,'fake_score':None}]
    result=summarize(rows)
    assert result['scored_inputs']==2 and result['total_inputs']==3
    assert result['scored_coverage']==pytest.approx(2/3)
    assert result['binary_confusion_matrix_scored_only']=={'tn':0,'fp':1,'fn':0,'tp':1}
    assert result['binary_accuracy_scored_only']==.5
    assert result['confident_accuracy_scored_confident_only']==0
    assert result['confident_coverage_all_inputs']==pytest.approx(1/3)
    assert result['fake_alert_rate_all_fake_inputs']==0
    assert result['decisions_by_source_label']['FAKE']['INSUFFICIENT_DATA']==1


def test_no_scored_inputs_does_not_report_zero_or_perfect_accuracy():
    result=summarize([{'source_label':0,'status':'ERROR','label':None,'fake_score':None}])
    assert result['binary_accuracy_scored_only'] is None
    assert result['binary_balanced_accuracy_scored_only'] is None
    assert result['confident_accuracy_scored_confident_only'] is None
    assert result['scored_coverage']==0
