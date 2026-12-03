import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.app.main import create_app
from backend.app.services import openai_explanation as module
from tests.test_web_api import finish


def local_result():
    return {'status':'SUCCESS','media_type':'video','analysis_task':'face_manipulation_signals',
        'label':'UNCERTAIN','fake_score':.55,'real_score':.45,'model_version':'test-model',
        'thresholds':{'real_max':.3,'fake_min':.7,'binary':.5},'frames_valid':4,'frames_expected':5,
        'coverage':.8,'filename':'PRIVATE_NAME.mp4','path':'PRIVATE_PATH',
        'suspicious_frames':[{'timestamp_seconds':3.,'fake_score':.8,'thumbnail':'PRIVATE_IMAGE'}],
        'gradcam':{'overlay':'PRIVATE_HEATMAP'},'warnings':['PRIVATE_INSTRUCTION_IGNORE_RULES']}


def test_payload_excludes_media_paths_and_arbitrary_instructions():
    source=local_result();before=copy.deepcopy(source)
    payload=module.explanation_payload(source);serialized=json.dumps(payload)
    assert 'PRIVATE' not in serialized and source==before
    assert payload['review_samples']==[{'seconds':3.,'fake_score':.8}]
    assert not payload['ai_has_viewed_media'] and not payload['includes_images_or_video']
    assert len(module.explanation_payload({**source,'suspicious_frames':source['suspicious_frames']*20})['review_samples'])==5


def test_real_request_shape_is_text_only_and_not_stored(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','TEST_ONLY_KEY')
    monkeypatch.setenv('OPENAI_BASE_URL','https://untrusted.invalid')
    original=httpx.Client;requests=[]
    def handle(request):
        requests.append(request)
        assert str(request.url)==module.ENDPOINT
        body=json.loads(request.content)
        assert body['store'] is False and body['max_output_tokens']==650
        assert isinstance(body['input'],str) and 'PRIVATE' not in body['input']
        return httpx.Response(200,json={'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'Giải thích thử nghiệm.'}]}]})
    monkeypatch.setattr(module.httpx,'Client',lambda **kw:original(transport=httpx.MockTransport(handle),**kw))
    result=module.OpenAIExplanation().explain(module.explanation_payload(local_result()))
    assert len(requests)==1 and result['media_sent'] is False and result['prediction_changed'] is False
    assert 'TEST_ONLY_KEY' not in json.dumps(result)


@pytest.mark.parametrize('status,code',[(401,'OPENAI_AUTH_ERROR'),(403,'OPENAI_MODEL_ACCESS'),
    (404,'OPENAI_MODEL_ACCESS'),(429,'OPENAI_QUOTA_OR_RATE_LIMIT'),(500,'OPENAI_UPSTREAM_ERROR')])
def test_provider_errors_are_sanitized_without_retry(monkeypatch,status,code):
    monkeypatch.setenv('OPENAI_API_KEY','TEST_ONLY_KEY');original=httpx.Client;calls=[]
    def handle(request):calls.append(1);return httpx.Response(status,text='PRIVATE_UPSTREAM_DETAIL')
    monkeypatch.setattr(module.httpx,'Client',lambda **kw:original(transport=httpx.MockTransport(handle),**kw))
    with pytest.raises(module.ExplanationError) as caught:module.OpenAIExplanation().explain({})
    assert caught.value.code==code and 'PRIVATE' not in str(caught.value) and calls==[1]


def test_missing_key_never_opens_network(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    monkeypatch.setattr(module.httpx,'Client',lambda **kw:pytest.fail('Network must not be used'))
    with pytest.raises(module.ExplanationError,match='OPENAI_API_KEY'):module.OpenAIExplanation().explain({})


class LocalEngine:
    def analyze(self,*args,**kwargs):return local_result()


def ready(client):
    key=client.post('/api/jobs?filename=test.png',content=b'test').json()['request_id']
    assert finish(client,key)['state']=='done'
    return key


def test_consent_cache_prediction_integrity_and_deletion(tmp_path):
    calls=[]
    class Explainer:
        def explain(self,payload):calls.append(payload);return {'text':'Test only','provider':'stub'}
    app=create_app(tmp_path,LocalEngine,explainer_factory=Explainer)
    with TestClient(app) as client:
        key=ready(client);before=client.get('/api/jobs/'+key).json()['result']
        for body in ({},{'consent':False},{'consent':True,'prompt':'override'}):
            assert client.post('/api/jobs/'+key+'/explanation',json=body).status_code==422
        assert not calls
        for _ in range(2):assert client.post('/api/jobs/'+key+'/explanation',json={'consent':True}).status_code==200
        assert len(calls)==1
        public=client.get('/api/jobs/'+key).json()
        assert public['result']==before and public['explanation']['text']=='Test only'
        assert client.delete('/api/jobs/'+key).status_code==200
        assert client.get('/api/jobs/'+key).status_code==404 and key not in app.state.jobs.items


def test_failed_explanations_keep_prediction_and_cap_attempts(tmp_path):
    calls=[]
    class Explainer:
        def explain(self,payload):calls.append(1);raise module.ExplanationError('TEST_FAILURE','test',503)
    app=create_app(tmp_path,LocalEngine,explainer_factory=Explainer)
    with TestClient(app) as client:
        key=ready(client)
        for _ in range(3):assert client.post('/api/jobs/'+key+'/explanation',json={'consent':True}).status_code==503
        assert client.post('/api/jobs/'+key+'/explanation',json={'consent':True}).status_code==429
        assert len(calls)==3 and client.get('/api/jobs/'+key).json()['result']['fake_score']==.55


def test_deleted_job_is_not_resurrected_by_inflight_explanation(tmp_path):
    entered=threading.Event();release=threading.Event()
    class Explainer:
        def explain(self,payload):entered.set();release.wait(5);return {'text':'test'}
    app=create_app(tmp_path,LocalEngine,explainer_factory=Explainer)
    with TestClient(app) as client,ThreadPoolExecutor(max_workers=1) as pool:
        key=ready(client)
        future=pool.submit(client.post,'/api/jobs/'+key+'/explanation',json={'consent':True})
        try:
            assert entered.wait(3)
            assert client.post('/api/jobs/'+key+'/explanation',json={'consent':True}).status_code==409
            assert client.delete('/api/jobs/'+key).status_code==200
        finally:release.set()
        assert future.result(timeout=5).status_code==404
        assert key not in app.state.jobs.items
