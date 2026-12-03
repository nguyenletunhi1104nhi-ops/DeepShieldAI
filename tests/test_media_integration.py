from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.services import ai_image_detector as ai
from tests.test_web_api import finish


def test_image_ai_does_not_load_unrelated_face_or_video_models(monkeypatch,tmp_path):
    def forbidden(*args,**kwargs):raise AssertionError('Unrelated model loaded')
    monkeypatch.setattr(main,'YuNetDetector',forbidden)
    monkeypatch.setattr(main,'XceptionDetector',forbidden)
    class AI:
        def __init__(self,**kw):pass
        def analyze(self,path):return {'status':'SUCCESS','analysis_task':'ai_image_generation','label':'AI_GENERATED'}
    monkeypatch.setattr(ai,'AIImageDetector',AI)
    engine=main.Engine(image_model='pretrained')
    result=engine.analyze(Path('test.png'),tmp_path,lambda _:None,analysis_task='ai_image_generation')
    assert result['analysis_task']=='ai_image_generation'
    assert engine._classifier is None and engine._detector is None and engine._video_classifier is None


def test_explicit_face_task_does_not_silently_use_ai(monkeypatch,tmp_path):
    monkeypatch.setattr(ai,'ai_model_available',lambda:True)
    monkeypatch.setattr(ai,'AIImageDetector',lambda **kw:(_ for _ in ()).throw(AssertionError('Wrong model')))
    monkeypatch.setattr(main,'YuNetDetector',lambda:object())
    monkeypatch.setattr(main,'XceptionDetector',lambda **kw:object())
    monkeypatch.setattr(main,'predict_image',lambda *a:{'status':'SUCCESS','label':'UNCERTAIN','faces_detected':1,
          'analysis_task':'face_manipulation_signals'})
    result=main.Engine().analyze(Path('test.png'),tmp_path,lambda _:None,analysis_task='face_manipulation_signals')
    assert result['analysis_task']=='face_manipulation_signals'


def test_job_routes_requested_task_and_rejects_unsupported_combination(tmp_path):
    calls=[]
    class Engine:
        def analyze(self,path,directory,progress,analysis_task='auto'):
            calls.append(analysis_task)
            return {'status':'SUCCESS','analysis_task':analysis_task,'label':'UNCERTAIN'}
    app=main.create_app(tmp_path,Engine)
    with TestClient(app) as client:
        for task in ('ai_image_generation','face_manipulation_signals'):
            upload=client.post('/api/jobs',params={'filename':'test.png','analysis_task':task},content=b'test')
            assert upload.status_code==202
            key=upload.json()['request_id']
            assert finish(client,key)['result']['analysis_task']==task
            assert client.delete('/api/jobs/'+key).status_code==200
        assert calls==['ai_image_generation','face_manipulation_signals']
        assert client.post('/api/jobs?filename=test.mp4&analysis_task=ai_image_generation',content=b'test').status_code==422
        assert client.post('/api/jobs?filename=test.png&analysis_task=unknown',content=b'test').status_code==422
        assert not list(tmp_path.iterdir())
        assert client.get('/health').json()['analysis_tasks']['video']==['face_manipulation_signals']
