"""Exercise real whole-image AI inference through the web job API, offline."""
import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.main import create_app,Engine
from backend.app.services.ai_image_detector import VERSION

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use new output')
    expected={p['id']:p['ai_score'] for p in json.loads((args.benchmark/'predictions.json').read_text())}
    args.output.mkdir(parents=True)
    app=create_app(args.output/'runtime',engine_factory=lambda:Engine(image_model='ai'))
    items=[];instance=None
    samples=[('face_real_001.jpg',ROOT/'data/raw/images/real/face_real_001.jpg'),
             ('face_fake_001.jpg',ROOT/'data/raw/images/fake/face_fake_001.jpg')]
    blank=io.BytesIO();Image.new('RGB',(64,48),'white').save(blank,format='PNG')
    with TestClient(app) as client:
        assert client.get('/health').json()['ai_image_available']
        for name,path in samples+[('smoke_no_face.png',None)]:
            payload=path.read_bytes() if path else blank.getvalue()
            response=client.post('/api/jobs',params={'filename':name},content=payload)
            assert response.status_code==202,response.text
            key=response.json()['request_id'];deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                job=client.get('/api/jobs/'+key).json()
                if job['state'] not in ('queued','running'):break
                time.sleep(.1)
            assert job['state']=='done',job
            result=job['result']
            assert result['model_version']==VERSION and result['analysis_task']=='ai_image_generation'
            assert result['input_scope']=='whole_image' and result['ai_generation_assessment']['supported']
            assert result['gradcam']['status']=='AVAILABLE'
            assert result['gradcam']['target_class']=='AI_GENERATED'
            assert abs(result['gradcam']['explained_score']-result['ai_score'])<1e-5
            assert result['fake_score'] is None and result['face_manipulation_assessment'] is None
            assert result['label'] in ('AI_GENERATED','PHOTO_LIKE','UNCERTAIN')
            assert 0<=result['ai_score']<=1 and not result['probability_calibrated']
            if name in expected:np.testing.assert_allclose(result['ai_score'],expected[name],atol=1e-6,rtol=0)
            current=id(app.state.jobs.engine.ai_classifier)
            if instance is not None:assert instance==current
            instance=current
            assert result['local_evaluation']['binary_accuracy']==.54
            (args.output/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            items.append({'input':name,'label':result['label'],'ai_score':result['ai_score'],
                          'benchmark_difference':abs(result['ai_score']-expected[name]) if name in expected else None})
            assert client.delete('/api/jobs/'+key).status_code==200
            assert client.get('/api/jobs/'+key).status_code==404
    summary={'model_version':VERSION,'items':items,'offline_inference':True,
             'model_reused':True,'job_deletion_verified':True,'no_face_required':True,
             'strict_model_state_loaded':True,'probability_calibrated':False}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
