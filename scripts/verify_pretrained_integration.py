"""Exercise real YuNet + verified pretrained Xception through web jobs and video CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from backend.app.main import create_app, Engine
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256, MODEL_VERSION, XceptionDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    app = create_app(args.output / 'runtime',engine_factory=lambda:Engine(video_model='pretrained',image_model='pretrained'))
    results = {}
    engine_id = None
    start = time.perf_counter()
    with TestClient(app) as client:
        assert not client.get('/health').json()['model_loaded']
        for kind, source in (('image', args.image), ('video', args.video)):
            print(f'API {kind}: uploading {source.name}', flush=True)
            response = client.post('/api/jobs', params={'filename': source.name}, content=source.read_bytes())
            assert response.status_code == 202, response.text
            key = response.json()['request_id']
            deadline = time.monotonic() + 300
            last = None
            while time.monotonic() < deadline:
                response = client.get('/api/jobs/' + key)
                assert response.status_code == 200
                job = response.json()
                marker = (job['state'], job['progress'] // 20)
                if marker != last:
                    print(f'API {kind}: {job["state"]} {job["progress"]}%', flush=True)
                    last = marker
                if job['state'] not in ('queued', 'running'):
                    break
                time.sleep(.1)
            assert job['state'] == 'done', job
            result = job['result']
            assert result['status'] == 'SUCCESS', result
            assert result['model_version'] == MODEL_VERSION
            assert 0 <= result['fake_score'] <= 1
            assert abs(result['real_score'] + result['fake_score'] - 1) < 1e-6
            engine = app.state.jobs.engine
            assert isinstance(engine.classifier, XceptionDetector) and not engine.classifier.model.training
            if engine_id is not None:
                assert id(engine) == engine_id, 'Engine must be reused between jobs'
            engine_id = id(engine)
            assert client.get('/health').json()['model_loaded']
            assert not list((args.output/'runtime').glob('*/input*'))
            if kind == 'video':
                assert result['normalization'] == 'h264_24fps_max720_crf20'
                media = client.get(f'/api/jobs/{key}/media')
                assert media.status_code == 200 and media.headers['content-type'].startswith('video/mp4')
                assert media.content[4:8] == b'ftyp'
            (args.output/f'api-{kind}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            results[kind] = {k:result.get(k) for k in ('status','model_version','label','binary_label','fake_score',
                'frames_sampled','frames_valid','coverage','end_to_end_ms')}
            assert client.delete('/api/jobs/' + key).status_code == 200
            assert client.get('/api/jobs/' + key).status_code == 404
    print('CLI video: scoring the same source with the same checkpoint and normalization', flush=True)
    command = [sys.executable,'-m','backend.predict_cli','video','--input',str(args.video.resolve()),
        '--output',str((args.output/'cli-video.json').resolve()),'--no-thumbnails']
    completed = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=300)
    assert completed.returncode == 0, completed.stderr
    cli_result = json.loads(completed.stdout)
    assert cli_result['model_version'] == MODEL_VERSION
    difference = abs(cli_result['fake_score'] - results['video']['fake_score'])
    assert difference < 1e-6, f'CLI and API video scores differ by {difference}'
    assert cli_result['frames_valid'] == results['video']['frames_valid']
    summary = {'model_version':MODEL_VERSION,'checkpoint_sha256':CHECKPOINT_SHA256,
        'real_checkpoint_used':True,'api':results,'cli_api_video_score_difference':difference,
        'engine_reused':True,'explicit_delete_verified':True,'accuracy_evaluation':False,
        'production_checkpoint_changed':False,'wall_seconds':round(time.perf_counter()-start,2)}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
