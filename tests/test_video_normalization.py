import json
from subprocess import CompletedProcess
import pytest
from backend.app.services import video_normalization as module
from backend.app.services.preprocessing import MediaError


@pytest.mark.parametrize('duration,pixels,code', [(31,100,'VIDEO_TOO_LONG'),
    (5,30_000_000,'INVALID_RESOLUTION')])
def test_validation_reason_survives_error_mapping(tmp_path, monkeypatch, duration, pixels, code):
    source=tmp_path/'clip.mp4'
    source.write_bytes(b'\0\0\0\x18ftypisom'+b'\0'*20)
    monkeypatch.setattr(module,'ffmpeg_binary',lambda name:name)
    def run(*args,**kwargs):
        return CompletedProcess(args,0,stdout=json.dumps({'format':{'duration':str(duration)},
            'streams':[{'codec_type':'video','width':pixels,'height':1}]}).encode())
    monkeypatch.setattr(module.subprocess,'run',run)
    with pytest.raises(MediaError) as error:
        module.normalize_video(source,tmp_path/'output.mp4')
    assert error.value.code==code
    assert not (tmp_path/'output.mp4').exists()
