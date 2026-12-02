from pathlib import Path
import time
import threading
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.preprocessing import MediaError


class Engine:
    def analyze(self, path, directory, progress):
        if path.read_bytes() == b'broken':
            raise MediaError('BAD_IMAGE', 'Ảnh không hợp lệ.')
        progress(.9)
        (directory / 'preview.mp4').write_bytes(b'preview')
        return {'media_type':'video', 'status':'SUCCESS', 'label':'UNCERTAIN', 'fake_score':.5}


def finish(client, key):
    for _ in range(100):
        result = client.get('/api/jobs/'+key).json()
        if result['state'] not in {'queued','running'}:
            return result
        time.sleep(.01)
    raise AssertionError('Job did not complete')


def test_job_media_and_explicit_deletion(tmp_path):
    app = create_app(tmp_path, Engine)
    with TestClient(app) as client:
        response = client.post('/api/jobs?filename=../../sample.mp4', content=b'video')
        assert response.status_code == 202
        key = response.json()['request_id']
        assert finish(client,key)['result']['fake_score'] == .5
        assert not list(tmp_path.glob('*/input*'))
        assert client.get('/api/jobs/'+key+'/media').content == b'preview'
        assert client.delete('/api/jobs/'+key).status_code == 200
        assert client.get('/api/jobs/'+key).status_code == 404
        assert not list(tmp_path.iterdir())


def test_rejected_and_failed_uploads_are_removed(tmp_path):
    with TestClient(create_app(tmp_path, Engine)) as client:
        assert client.post('/api/jobs?filename=a.exe',content=b'x').status_code == 415
        assert client.post('/api/jobs?filename=a.png',content=b'').status_code == 400
        response = client.post('/api/jobs?filename=a.png',content=b'broken')
        result = finish(client,response.json()['request_id'])
        assert result['state']=='error' and result['error_code']=='BAD_IMAGE'
        assert not list(tmp_path.iterdir())


def test_oversize_and_cross_origin_are_rejected(tmp_path):
    with TestClient(create_app(tmp_path, Engine)) as client:
        assert client.post('/api/jobs?filename=a.png',content=b'x'*(10*1024*1024+1)).status_code==413
        assert not list(tmp_path.iterdir())
        assert client.post('/api/jobs?filename=a.png',content=b'x',headers={'Origin':'https://example.com'}).status_code==403


def test_expiry_removes_video_and_result(tmp_path):
    with TestClient(create_app(tmp_path, Engine, ttl=0)) as client:
        key=client.post('/api/jobs?filename=a.mp4',content=b'video').json()['request_id']
        for _ in range(100):
            if client.get('/api/jobs/'+key).status_code==404:
                break
            time.sleep(.01)
        else:
            raise AssertionError('Result did not expire')
        assert not list(tmp_path.iterdir())


def test_queue_capacity_and_cancel_clean_up(tmp_path):
    gate=threading.Event()
    class BlockingEngine:
        def analyze(self,path,directory,progress):
            gate.wait(5)
            progress(.5)
            return {'status':'SUCCESS','label':'REAL','fake_score':.1}
    app=create_app(tmp_path,BlockingEngine)
    with TestClient(app) as client:
        try:
            keys=[client.post('/api/jobs?filename=a.png',content=b'image').json()['request_id'] for _ in range(4)]
            assert client.post('/api/jobs?filename=a.png',content=b'image').status_code==429
            client.delete('/api/jobs/'+keys[0])
        finally:
            gate.set()
        assert finish(client,keys[0])['state']=='cancelled'
        assert not app.state.jobs.items[keys[0]]['directory'].exists()
