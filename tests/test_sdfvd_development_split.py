import copy

import pytest

from scripts.split_sdfvd_development import assign_groups, assert_disjoint


def fixtures():
    return [{'candidate_pair_id':f'pair_{pair}', 'source_video_id':f'video_{pair}_{label}',
             'source_label':str(label), 'split':'external_candidate_holdout', 'group_id':'old_all_source',
             'crop_sha256':f'full_{pair}_{label}', 'eyes_sha256':f'eyes_{pair}_{label}',
             'mouth_sha256':f'mouth_{pair}_{label}'}
            for pair in range(8) for label in (0,1)]


def test_split_is_deterministic_and_keeps_pairs_together():
    left=assign_groups(fixtures())
    right=assign_groups(fixtures())
    assert left==right
    assert_disjoint(left)
    for pair in range(8):
        rows=[r for r in left if r['candidate_pair_id']==f'pair_{pair}']
        assert len({r['split'] for r in rows})==1
        assert {r['label'] for r in rows}=={'0','1'}
    assert all(r['original_split']=='external_candidate_holdout' for r in left)


def test_near_duplicate_edges_and_exact_region_copies_join_groups():
    rows=fixtures()
    rows[4]['eyes_sha256']=rows[0]['eyes_sha256']
    assign_groups(rows,[('pair_0','pair_1')])
    selected=[r for r in rows if r['candidate_pair_id'] in {'pair_0','pair_1','pair_2'}]
    assert len({r['group_id'] for r in selected})==1
    assert len({r['split'] for r in selected})==1


def test_leakage_guard_rejects_cross_split_copies():
    rows=assign_groups(fixtures())
    duplicate=copy.deepcopy(rows[0])
    duplicate['split']='val' if rows[0]['split']=='train' else 'train'
    with pytest.raises(ValueError,match='leakage'):
        assert_disjoint(rows+[duplicate])
