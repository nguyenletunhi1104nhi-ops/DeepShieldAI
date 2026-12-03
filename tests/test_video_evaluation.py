from dataclasses import asdict,replace
from types import SimpleNamespace

import pytest

from backend.app.services.deepfake_detector import MODEL_CONFIG,ModelError
from backend.app.services.regional_contract import validate_contract,NORMALIZATION
from backend.app.services.regional_detector import RegionalDetector
from backend.video_evaluation import audit_split,video_summary
from backend.app.main import create_app
from fastapi.testclient import TestClient
from tests.test_web_api import finish


def row(name,label,group):
    return {'source_video_id':name,'label':str(label),'source_sha256':name[0]*64,
            'group_id':group,'pair_id':group+'-pair','lineage_component_id':group+'-lineage',
            'donor_group_id':group+'-donor','split':'test','training_allowed':'False',
            'target_person_id':group+'-person','donor_person_ids':'["'+group+'-donor-person"]',
            'donor_image_ids':'["'+group+'-image"]','rights_status':'CLEARED_FOR_EVALUATION',
            'rights_evidence_id':'unit-test-fixture-only'}


ATTESTATION={'never_used_for_training_or_model_selection':True,'groups_and_donors_reviewed':True,
             'labels_and_rights_reviewed':True,'person_ids_and_cross_roles_reviewed':True,'reviewer':'test fixture only'}


def test_contract_matches_and_wrong_runtime_alignment_fails_before_loading_weights():
    contract={'preprocessing':asdict(MODEL_CONFIG),'normalization':NORMALIZATION}
    validate_contract(contract,MODEL_CONFIG)
    with pytest.raises(ModelError,match='square-crop'):
        RegionalDetector(encoder=SimpleNamespace(preprocess_config=replace(MODEL_CONFIG,alignment='yunet_5pt')))
    contract['preprocessing']['interpolation']='auto'
    with pytest.raises(ModelError,match='interpolation'):validate_contract(contract)


def test_empty_test_and_missing_provenance_cannot_pass():
    development=[row('z',0,'train')]
    assert 'EMPTY_TEST' in audit_split([],development)['reasons']
    candidate=[row('a',0,'test'),row('b',1,'test')]
    assert 'MISSING_TEST_PROVENANCE_REVIEW' in audit_split(candidate,development)['reasons']
    assert audit_split(candidate,development,ATTESTATION)['eligible_for_declared_separate_test']
    assert not audit_split(candidate,[],ATTESTATION)['eligible_for_declared_separate_test']


@pytest.mark.parametrize('key',['group_id','pair_id','donor_group_id','lineage_component_id','source_sha256'])
def test_leakage_by_source_donor_pair_or_hash_blocks_test(key):
    development=[row('z',0,'train')];candidate=[row('a',0,'test'),row('b',1,'test')]
    candidate[1][key]=development[0][key]
    audit=audit_split(candidate,development,ATTESTATION)
    assert 'DEVELOPMENT_LINEAGE_OVERLAP' in audit['reasons']


def test_previously_seen_and_relabelled_validation_not_admitted():
    development=[row('z',0,'train')];candidate=[row('a',0,'test'),row('b',1,'test')]
    audit=audit_split(candidate,development,ATTESTATION,observed=[candidate[0]])
    assert 'PREVIOUSLY_OBSERVED_SOURCE_OR_LINEAGE' in audit['reasons']
    candidate[0]['split']='val'
    assert 'NOT_DECLARED_TEST' in audit_split(candidate,development,ATTESTATION)['reasons']


def test_metrics_include_abstentions_and_tied_auc():
    rows=[{'source_label':0,'status':'SUCCESS','fake_score':.5,'label':'UNCERTAIN','binary_label':'FAKE'},
          {'source_label':1,'status':'SUCCESS','fake_score':.5,'label':'UNCERTAIN','binary_label':'FAKE'},
          {'source_label':1,'status':'INSUFFICIENT_DATA','fake_score':None,'label':None}]
    result=video_summary(rows)
    assert result['total_inputs']==3 and result['scored_inputs']==2
    assert result['video_roc_auc_scored_only']==.5 and result['binary_accuracy_scored_only']==.5
    assert result['confident_coverage_all_inputs']==0


def test_alignment_error_is_visible_in_job_instead_of_silent_fallback(tmp_path):
    def wrong_model():raise ModelError('Regional model requires its trained square-crop contract: alignment')
    with TestClient(create_app(tmp_path,wrong_model)) as client:
        key=client.post('/api/jobs?filename=test.mp4',content=b'test').json()['request_id']
        result=finish(client,key)
        assert result['state']=='error' and result['error_code']=='MODEL_CONFIGURATION_ERROR'
        assert 'square-crop' in result['error'] and 'result' not in result
