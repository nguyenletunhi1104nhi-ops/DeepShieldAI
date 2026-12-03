import json

import pytest

from backend.video_evaluation import audit_split
from backend.evaluation_statistics import connected_groups,evaluate_statistics,tpr_at_fpr,auc,assess_acceptance
from backend.evaluation_protocol import write_lock,verify_lock
from tests.test_video_evaluation import row,ATTESTATION


def score(name,label,value,status='SUCCESS'):
    return {'source_video_id':name,'source_label':label,'fake_score':value,'status':status}


def test_person_cross_role_and_image_overlap_block_test():
    dev=[row('z',0,'train')]
    candidate=[row('a',0,'test'),row('b',1,'other')]
    candidate[1]['donor_person_ids']=json.dumps([dev[0]['target_person_id']])
    assert 'DEVELOPMENT_LINEAGE_OVERLAP' in audit_split(candidate,dev,ATTESTATION)['reasons']
    candidate[1]['donor_person_ids']='["new-donor"]'
    dev[0]['donor_image_ids']='["photo-1"]'
    candidate[1]['donor_image_ids']='["photo-1"]'
    assert 'DEVELOPMENT_LINEAGE_OVERLAP' in audit_split(candidate,dev,ATTESTATION)['reasons']


def test_unknown_people_never_become_independent_by_relabelling_groups():
    dev=[row('z',0,'train')];candidate=[row('a',0,'test'),row('b',1,'other')]
    candidate[1]['target_person_id']=''
    audit=audit_split(candidate,dev,ATTESTATION)
    assert 'MISSING_REVIEWED_PERSON_OR_DONOR_IMAGE_IDENTITIES' in audit['reasons']
    assert not audit['eligible_for_declared_separate_test']


def test_connected_people_join_transitively_across_roles():
    a,b,c=row('a',0,'one'),row('b',1,'two'),row('c',0,'three')
    b['donor_person_ids']=json.dumps([a['target_person_id']])
    c['target_person_id']=b['target_person_id']
    groups=connected_groups([a,b,c])
    assert len(set(groups.values()))==1


def test_low_fpr_is_flagged_with_five_reals_and_ties_not_interpolated():
    rows=[score(str(i),0,.5) for i in range(5)]+[score('f',1,.5)]
    result=tpr_at_fpr(rows)
    for item in result.values():
        assert item['fpr_resolution']==.2
        assert not item['resolution_sufficient']
        assert item['empirical_tpr_at_or_below_fpr']==0
    assert auc([.5],[.5])==.5


def test_bootstrap_one_source_does_not_invent_independent_people():
    rows=[score('r',0,.1),score('f',1,.9)]
    result=evaluate_statistics(rows,{'r':'same-person','f':'same-person'},100)
    assert result['bootstrap']['status']=='INSUFFICIENT_INDEPENDENT_GROUPS'
    assert all(v is None for v in result['cluster_bootstrap_ci95'].values())
    assert result['zero_false_positive_upper95_one_sided_binomial']==pytest.approx(.95)


def test_cluster_bootstrap_reproducible_and_errors_remain_in_denominator():
    rows=[score('r',0,.1),score('f',1,.9),score('r2',0,.4),score('f2',1,None,'ERROR')]
    groups={'r':'a','f':'a','r2':'b','f2':'b'}
    a=evaluate_statistics(rows,groups,100,42)
    assert a==evaluate_statistics(rows,groups,100,42)
    assert a['point_estimates']['abstention_rate_all_inputs']==.5
    assert a['point_estimates']['alert_tpr_all_fake_inputs']==.5
    assert a['point_estimates']['unscorable_rate_all_inputs']==.25
    assert a['cluster_bootstrap_ci95']['abstention_rate_all_inputs'] is not None


def test_duplicate_videos_missing_groups_or_invalid_scores_rejected():
    with pytest.raises(ValueError,match='one aggregate'):
        evaluate_statistics([score('a',0,.1)]*2,{'a':'one'},100)
    with pytest.raises(ValueError,match='groups'):
        evaluate_statistics([score('a',0,.1)],{},100)
    with pytest.raises(ValueError,match='scores'):
        evaluate_statistics([score('a',0,float('nan'))],{'a':'one'},100)


def test_write_once_freeze_detects_modified_contract_and_rejects_unreviewed_test(tmp_path):
    path=tmp_path/'lock.json';refs={'manifest':{'sha256':'a'}}
    with pytest.raises(ValueError,match='not eligible'):
        write_lock(path,refs,{'eligible_for_declared_separate_test':False})
    assert not path.exists()
    write_lock(path,refs,{'eligible_for_declared_separate_test':True})
    verify_lock(path,refs)
    with pytest.raises(FileExistsError):write_lock(path,refs,{'eligible_for_declared_separate_test':True})
    with pytest.raises(ValueError,match='changed'):verify_lock(path,{'manifest':{'sha256':'b'}})


def test_acceptance_cannot_pass_from_perfect_points_on_one_observed_source():
    result=evaluate_statistics([score('r',0,.1),score('f',1,.9)],{'r':'same','f':'same'},100)
    protocol={'acceptance_targets':{'tpr_min':.8,'fpr_max':.05,'abstention_rate_max':.3}}
    decision=assess_acceptance(result,protocol)
    assert decision['point_targets_met']
    assert decision['status']=='NOT_VALIDATED'
