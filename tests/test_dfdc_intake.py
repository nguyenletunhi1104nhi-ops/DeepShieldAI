import json

import pytest

from scripts.prepare_dfdc_intake import prepare


def test_intake_links_parent_but_never_invents_people_or_adopts_publisher_split(tmp_path):
    (tmp_path/'r.mp4').write_bytes(b'real-fixture-not-a-decoded-video')
    (tmp_path/'f.mp4').write_bytes(b'fake-fixture-not-a-decoded-video')
    (tmp_path/'metadata.json').write_text(json.dumps({'r.mp4':{'label':'REAL','split':'train'},
        'f.mp4':{'label':'FAKE','split':'train','original':'r.mp4'}}))
    rows,evidence=prepare(tmp_path,'fixture-v1')
    assert len(rows)==2 and len(evidence)==1
    assert {r['source_ids'] for r in rows}=={'["dfdc:fixture-v1:r.mp4"]'}
    assert all(r['split']=='quarantine' and r['training_allowed']=='False' for r in rows)
    assert all(r['target_person_id']=='' and r['rights_status']=='NOT_VERIFIED' for r in rows)


def test_missing_original_and_media_remain_explicitly_in_inventory(tmp_path):
    (tmp_path/'metadata.json').write_text(json.dumps({'f.mp4':{'label':'FAKE'}}))
    rows,_=prepare(tmp_path,'v1')
    assert rows[0]['source_sha256']==''
    assert 'MISSING_PARENT_ORIGINAL' in rows[0]['intake_issues']
    assert 'MISSING_MEDIA' in rows[0]['intake_issues']


@pytest.mark.parametrize('name',['../outside.mp4','sub/file.mp4','C:\\outside.mp4'])
def test_intake_rejects_traversal(tmp_path,name):
    (tmp_path/'metadata.json').write_text(json.dumps({name:{'label':'REAL'}}))
    with pytest.raises(ValueError,match='filename'):prepare(tmp_path,'v1')


def test_unknown_labels_and_missing_metadata_do_not_get_guessed(tmp_path):
    with pytest.raises(ValueError,match='metadata'):prepare(tmp_path,'v1')
    (tmp_path/'metadata.json').write_text(json.dumps({'x.mp4':{'label':'MAYBE'}}))
    with pytest.raises(ValueError,match='label'):prepare(tmp_path,'v1')


def test_duplicate_ids_across_chunks_rejected(tmp_path):
    for name in ['part1','part2']:
        folder=tmp_path/name;folder.mkdir()
        (folder/'metadata.json').write_text(json.dumps({'r.mp4':{'label':'REAL'}}))
    with pytest.raises(ValueError,match='Duplicate'):prepare(tmp_path,'v1')
