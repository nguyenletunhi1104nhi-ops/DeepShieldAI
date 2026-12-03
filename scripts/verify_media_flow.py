"""Real offline API smoke: AI image, face image, regional video and invalid media."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.main import create_app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image',type=Path,default=ROOT/'data/raw/images/real/face_real_001.jpg')
    parser.add_argument('--video',type=Path,default=ROOT/'data/custom/DeepShield_FaceSwap_Dataset_v1/fake/fake_001.mp4')
    parser.add_argument('--mock-explanations',action='store_true',help='Exercise explanation endpoint/cache without paid OpenAI calls')
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a fresh output directory')
    args.output.mkdir(parents=True)
    explanation_calls=[]
    class ExplanationStub:
        def explain(self,payload):
            explanation_calls.append(payload)
            return {'provider':'mock-integration-test','model':'not-a-live-openai-model',
                    'text':'Mock response for local-result explanation integration.',
                    'scope':'local_result_summary_only','media_sent':False,'prediction_changed':False}
    options={'explainer_factory':ExplanationStub} if args.mock_explanations else {}
    app=create_app(args.output/'runtime',**options);reports=[]
    image=args.image;video=args.video
    cases=[(image.name,image.read_bytes(),'ai_image_generation','image'),
           (image.name,image.read_bytes(),'face_manipulation_signals','image'),
           (video.name,video.read_bytes(),'face_manipulation_signals','video')]
    with TestClient(app) as client:
        assert client.get('/').status_code==200
        assert client.get('/health').json()['analysis_tasks']['video']==['face_manipulation_signals']
        for name,payload,task,media in cases+[('broken.jpg',b'broken','ai_image_generation','error')]:
            start=time.perf_counter()
            response=client.post('/api/jobs',params={'filename':name,'analysis_task':task},content=payload)
            assert response.status_code==202,response.text
            key=response.json()['request_id'];deadline=time.monotonic()+240
            while time.monotonic()<deadline:
                job=client.get('/api/jobs/'+key).json()
                if job['state'] not in ('queued','running'):break
                time.sleep(.1)
            if media=='error':
                assert job['state']=='error' and 'result' not in job
                record={'input':name,'state':'error','error_code':job['error_code'],'no_prediction':True}
            else:
                assert job['state']=='done',job
                result=job['result']
                assert result['status']=='SUCCESS' and result['analysis_task']==task
                assert result['media_type']==media
                record={'input':name,'task':task,'media_type':media,'model_version':result['model_version'],
                        'label':result['label'],'score':result.get('ai_score') if task=='ai_image_generation' else result['fake_score']}
                if task=='ai_image_generation':
                    assert app.state.jobs.engine._classifier is None and app.state.jobs.engine._detector is None
                    assert app.state.jobs.engine._video_classifier is None
                    assert result['fake_score'] is None and result['ai_generation_assessment']['supported']
                    assert result['gradcam']['status']=='AVAILABLE'
                    record['unrelated_models_not_loaded']=True
                elif media=='image':
                    assert not result['ai_generation_assessment']['supported']
                    assert result['decision_policy']['version']=='face-manipulation-demo-review-v1'
                    assert result['gradcam']['status']=='AVAILABLE'
                else:
                    assert result['inference_method']=='mean_three_regional_heads'
                    assert result['train_runtime_alignment_match']
                    assert result['decision_policy']['version']=='face-manipulation-demo-review-v1'
                    scored=[f for f in result['frame_scores'] if f.get('fake_score') is not None]
                    np.testing.assert_allclose(result['fake_score'],np.mean([f['fake_score'] for f in scored]),atol=1e-8,rtol=0)
                    peak=max(scored,key=lambda f:f['fake_score'])
                    assert peak['gradcam']['status']=='AVAILABLE'
                    assert all('thumbnail' in f and 'context_thumbnail' in f for f in scored)
                    preview=client.get('/api/jobs/'+key+'/media')
                    assert preview.status_code==200 and preview.headers['content-type']=='video/mp4'
                    record.update(scored_frames=len(scored),peak_timestamp=peak['timestamp_seconds'],preview_available=True)
                if args.mock_explanations:
                    endpoint='/api/jobs/'+key+'/explanation'
                    assert client.post(endpoint,json={'consent':False}).status_code==422
                    previous_calls=len(explanation_calls)
                    first=client.post(endpoint,json={'consent':True})
                    second=client.post(endpoint,json={'consent':True})
                    assert first.status_code==200 and second.json()==first.json()
                    assert len(explanation_calls)==previous_calls+1
                    assert client.get('/api/jobs/'+key).json()['result']==result
                    record['explanation_endpoint_and_cache']='verified with mocked provider; no paid call'
                report={k:v for k,v in result.items() if k not in ('frame_scores','suspicious_frames','gradcam')}
                (args.output/(media+'-'+task+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            assert not list((args.output/'runtime').glob('*/input*'))
            assert client.delete('/api/jobs/'+key).status_code==200
            assert client.get('/api/jobs/'+key).status_code==404
            assert not list((args.output/'runtime').iterdir())
            record.update(job_deleted=True,wall_seconds=time.perf_counter()-start);reports.append(record)
            print(json.dumps(record),flush=True)
        assert client.post('/api/jobs?filename=test.mp4&analysis_task=ai_image_generation',content=b'broken').status_code==422
    summary={'cases':reports,'static_frontend_served':True,'invalid_task_media_rejected':True,
             'raw_uploads_removed':True,'jobs_deleted':True,'independent_accuracy_evaluation':False,'explanation_provider_mocked':args.mock_explanations,
             'explanation_calls':len(explanation_calls),'live_openai_requests_made':False}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
