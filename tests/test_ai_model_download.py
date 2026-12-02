import sys
import os
import hashlib
import pytest
from scripts import download_ai_image_model as download

def test_rejects_bad_local_file_before_network_or_copy(tmp_path,monkeypatch):
    candidate=tmp_path/'wrong.safetensors';candidate.write_bytes(b'not a model')
    destination=tmp_path/'models'
    monkeypatch.setattr(download,'DEST',destination)
    monkeypatch.setattr(sys,'argv',['download','--local-file',str(candidate)])
    monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**k:pytest.fail('No network for invalid import'))
    with pytest.raises(ValueError,match='size'):download.main()
    assert not (destination/'model.safetensors').exists()
    assert not (destination/'manifest.json').exists()
    assert candidate.read_bytes()==b'not a model'

def test_verified_hard_link_import_is_idempotent(tmp_path,monkeypatch):
    candidate=tmp_path/'downloaded.safetensors';candidate.write_bytes(b'abc')
    destination=tmp_path/'models';destination.mkdir()
    for name in ('README.md','config.json','preprocessor_config.json'):(destination/name).write_text('{}')
    monkeypatch.setattr(download,'DEST',destination)
    monkeypatch.setattr(download,'WEIGHT_BYTES',3)
    monkeypatch.setattr(download,'WEIGHT_SHA',hashlib.sha256(b'abc').hexdigest())
    monkeypatch.setattr(sys,'argv',['download','--local-file',str(candidate),'--hard-link'])
    monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**k:pytest.fail('No network for local import'))
    download.main();download.main()
    assert os.path.samefile(candidate,destination/'model.safetensors')
    assert (destination/'manifest.json').exists() and candidate.read_bytes()==b'abc'
