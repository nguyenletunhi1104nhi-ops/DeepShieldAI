"""Exercise an already-running local demo; no OpenAI requests or media in reports."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-video', required=True, type=Path)
    parser.add_argument('--fake-video', required=True, type=Path)
    parser.add_argument('--face-image', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    base = 'http://127.0.0.1:8000'

    def request(path, method='GET', data=None):
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, method=method), timeout=20) as response:
            return response.status, response.read()

    report = {'created_at': datetime.now(timezone(timedelta(hours=7))).isoformat(),
              'openai_called': False, 'checks': [],
              'purpose': 'Software smoke check on previously observed media; not model accuracy evaluation'}
    try:
        report['health_before'] = json.loads(request('/health')[1])
        report['frontend_http_status'] = request('/')[0]
        for kind, path in [('observed-real-video', args.real_video),
                           ('observed-fake-video', args.fake_video), ('observed-face-image', args.face_image)]:
            started = time.perf_counter()
            query = urllib.parse.urlencode({'filename': 'demo' + path.suffix,
                                            'analysis_task': 'face_manipulation_signals'})
            status, body = request('/api/jobs?' + query, 'POST', path.read_bytes())
            key = json.loads(body)['request_id']
            item = {'sample': kind, 'upload_http_status': status}
            report['checks'].append(item)
            try:
                while True:
                    public = json.loads(request('/api/jobs/' + key)[1])
                    if public['state'] in ('done', 'error', 'cancelled'):
                        break
                    if time.perf_counter() - started > 120:
                        raise TimeoutError('Local job did not finish within 120 seconds')
                    time.sleep(.5)
                item['state'] = public['state']
                item['elapsed_seconds'] = time.perf_counter() - started
                result = public.get('result') or {}
                item['result'] = {k: result.get(k) for k in (
                    'status', 'label', 'binary_label', 'fake_score', 'model_version', 'coverage',
                    'valid_frames', 'sampled_frames', 'processing_ms')}
                frames = result.get('frame_scores', [])
                item['frame_scores_count'] = len(frames)
                heatmaps = [result.get('gradcam', {})] + [f.get('gradcam', {}) for f in frames]
                item['gradcam_statuses'] = [v['status'] for v in heatmaps if v.get('status')]
                if path.suffix.lower() in ('.mp4', '.mov') and public['state'] == 'done':
                    item['preview_http_status'] = request('/api/jobs/' + key + '/media')[0]
                if public['state'] != 'done':
                    raise RuntimeError('Local analysis job failed')
            finally:
                item['delete_http_status'] = request('/api/jobs/' + key, 'DELETE')[0]
                try:
                    request('/api/jobs/' + key)
                    item['deleted_verified_404'] = False
                except urllib.error.HTTPError as exc:
                    item['deleted_verified_404'] = exc.code == 404
            print(json.dumps(item, ensure_ascii=True), flush=True)
        report['health_after'] = json.loads(request('/health')[1])
        report['passed'] = all(v['state'] == 'done' and v['deleted_verified_404'] for v in report['checks'])
    except Exception as exc:
        report.update(passed=False, error_type=type(exc).__name__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding='utf-8')
    if not report['passed']:
        raise SystemExit('Local smoke check failed; inspect the sanitized report')


if __name__ == '__main__':
    main()
