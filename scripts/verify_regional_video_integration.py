"""Real new-model API/CLI inference, timestamps, preview thumbnails and trained-score parity."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.main import create_app

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output directory')
    args.output.mkdir(parents=True)
    os.environ['DEEPSHIELD_VIDEO_MODEL']='regional'
    os.environ['DEEPSHIELD_VIDEO_FPS']='1';os.environ['DEEPSHIELD_VIDEO_AGGREGATION']='mean'
    app=create_app(args.output/'runtime')
    start=time.perf_counter()
    with TestClient(app) as client:
        response=client.post('/api/jobs',params={'filename':args.video.name},content=args.video.read_bytes())
        assert response.status_code==202,response.text
        key=response.json()['request_id']
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            job=client.get('/api/jobs/'+key).json()
            if job['state'] not in ('queued','running'):break
            time.sleep(.15)
        assert job['state']=='done',job
        result=job['result']
        assert result['status']=='SUCCESS',result
        assert result['model_version']=='deepshield-regional-eyes-mouth-3seed-v1'
        assert result['ensemble_seeds']==[42,43,44] and not result['probability_calibrated']
        frames=result['frame_scores'];scored=[f for f in frames if f['fake_score'] is not None]
        np.testing.assert_allclose(result['fake_score'],np.mean([f['fake_score'] for f in scored]),atol=1e-8,rtol=0)
        assert result['video_summary']['scored_frames']==len(scored)
        assert result['video_summary']['high_score_frames']==sum(f['fake_score']>=.7 for f in scored)
        for frame in scored:
            np.testing.assert_allclose(frame['timestamp_seconds'],frame['frame_index']/24,atol=1e-6,rtol=0)
            image=cv2.imdecode(np.frombuffer(base64.b64decode(frame['context_thumbnail'].split(',')[1]),np.uint8),cv2.IMREAD_COLOR)
            assert max(image.shape[:2])<=480
        assert client.get('/api/jobs/'+key+'/media').status_code==200
        (args.output/'api-video.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        assert client.delete('/api/jobs/'+key).status_code==200
        assert client.get('/api/jobs/'+key).status_code==404
    command=[sys.executable,'-m','backend.predict_cli','video','--input',str(args.video.resolve()),
             '--model','regional','--no-thumbnails','--output',str((args.output/'cli-video.json').resolve())]
    completed=subprocess.run(command,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=240)
    assert completed.returncode==0,completed.stderr
    cli=json.loads((args.output/'cli-video.json').read_text(encoding='utf-8'))
    np.testing.assert_allclose(cli['fake_score'],result['fake_score'],atol=1e-6,rtol=0)
    assert cli['model_version']==result['model_version']
    assert all('context_thumbnail' not in f and 'thumbnail' not in f for f in cli['frame_scores'])
    report=json.loads((ROOT/'outputs/training/custom-regional-component-v1/report.json').read_text())
    values=[]
    for seed in (42,43,44):
        predictions=report['experiments'][f'both-seed{seed}']['selected_validation']['predictions']
        values.extend(p['fake_score'] for p in predictions if p['source_video_id']==args.video.name)
    if len(values)==3:np.testing.assert_allclose(result['fake_score'],np.mean(values),atol=1e-6,rtol=0)
    summary={'model_version':result['model_version'],'inference_method':result['inference_method'],
             'label':result['label'],'fake_score':result['fake_score'],'video_summary':result['video_summary'],
             'api_cli_score_difference':abs(cli['fake_score']-result['fake_score']),
             'training_cache_score_difference':abs(result['fake_score']-np.mean(values)) if len(values)==3 else None,
             'timestamps_and_context_thumbnails_checked':True,'preview_download_checked':True,
             'job_deletion_checked':True,'no_thumbnails_cli_checked':True,'wall_seconds':time.perf_counter()-start}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
