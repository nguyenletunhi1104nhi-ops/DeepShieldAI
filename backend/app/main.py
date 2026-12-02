"""Single-user local demo. Raw uploads are streamed with explicit byte limits."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from urllib.parse import urlsplit
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .services.deepfake_detector import XceptionDetector, predict_image
from .services.face_detector import YuNetDetector
from .services.preprocessing import MediaError
from .services.video_normalization import normalize_video
from .services.video_prediction import MESSAGES, predict_video
from .services.video_aggregation import VideoPolicy

ROOT = Path(__file__).resolve().parents[2]


class Engine:
    def __init__(self,video_model=None,image_model=None):
        self.image_model=image_model or os.environ.get('DEEPSHIELD_IMAGE_MODEL','auto')
        if self.image_model not in ('auto','ai','pretrained'):raise ValueError('Unknown DEEPSHIELD_IMAGE_MODEL')
        self.ai_classifier=None
        self.detector = YuNetDetector()
        self.classifier = XceptionDetector(device=os.environ.get('DEEPSHIELD_DEVICE', 'cpu'),
            alignment=os.environ.get('DEEPSHIELD_ALIGNMENT', 'square'))
        self.video_policy = VideoPolicy(sample_fps=float(os.environ.get('DEEPSHIELD_VIDEO_FPS', '1')),
            aggregation=os.environ.get('DEEPSHIELD_VIDEO_AGGREGATION', 'mean'))
        video_model=video_model or os.environ.get('DEEPSHIELD_VIDEO_MODEL','regional')
        if video_model=='regional':
            from .services.regional_detector import RegionalDetector
            self.video_classifier=RegionalDetector(encoder=self.classifier)
        elif video_model=='pretrained':self.video_classifier=self.classifier
        else:raise ValueError('Unknown DEEPSHIELD_VIDEO_MODEL')

    def analyze(self, path, directory, progress):
        if path.suffix.lower() in {'.mp4', '.mov'}:
            normalized = directory / 'preview.mp4'
            metadata = normalize_video(path, normalized)
            progress(.15)
            result = predict_video(normalized, self.detector, self.video_classifier,
                                   progress=lambda value: progress(.15 + .8*value), policy=self.video_policy)
            result.update(metadata)
        else:
            from .services.ai_image_detector import AIImageDetector,ai_model_available
            from .services.deepfake_detector import ModelError
            if self.image_model=='ai' or (self.image_model=='auto' and ai_model_available()):
                try:
                    if self.ai_classifier is None:self.ai_classifier=AIImageDetector(device=str(self.classifier.device))
                    result=self.ai_classifier.analyze(path)
                except ModelError as exc:
                    raise MediaError('AI_IMAGE_MODEL_UNAVAILABLE',str(exc),503) from exc
                progress(.95)
                return result
            result = predict_image(path, self.detector, self.classifier)
            result['message'] = MESSAGES.get(result['label'], MESSAGES['UNCERTAIN'])
            result['coverage'] = 1.0 if result['status'] == 'SUCCESS' else 0.0
            result['frame_scores'] = []
            result['suspicious_frames'] = []
            if result.get('faces_detected', 0) > 1:
                result.update(status='INSUFFICIENT_DATA', label=None, binary_label=None,
                    fake_score=None, real_score=None, risk_level=None, message=MESSAGES['UNCERTAIN'],
                    reason='Ảnh có nhiều mặt; hãy chọn ảnh một khuôn mặt.')
            progress(.95)
        return result


class Jobs:
    def __init__(self, directory, engine_factory=Engine, ttl=600):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine_factory, self.engine, self.ttl = engine_factory, None, ttl
        self.lock = threading.RLock()
        self.slots = threading.BoundedSemaphore(4)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='deepfake')
        self.items = {}

    def sweep(self):
        with self.lock:
            done = [(key, item) for key, item in self.items.items()
                    if item['state'] in {'done', 'error', 'cancelled'}]
            for key, item in sorted(done, key=lambda pair: pair[1].get('finished', time.time())):
                if time.time()-item.get('finished', time.time()) > self.ttl or len(self.items) > 12:
                    self.remove(key)

    def remove(self, key):
        with self.lock:
            item = self.items.get(key)
            if item:
                if item['state'] in {'queued', 'running'}:
                    item['cancel'] = True
                else:
                    shutil.rmtree(item['directory'], ignore_errors=True)
                    del self.items[key]

    def run(self, key):
        item = self.items[key]
        started = time.perf_counter()
        terminal, updates = 'error', {}

        def progress(value):
            with self.lock:
                if item['cancel']:
                    raise InterruptedError()
                item['progress'] = round(value*100)
        try:
            with self.lock:
                item['state'] = 'running'
            progress(.02)
            if self.engine is None:
                self.engine = self.engine_factory()
            result = self.engine.analyze(item['input'], item['directory'], progress)
            progress(1)
            result['request_id'] = key
            result['end_to_end_ms'] = round((time.perf_counter()-started)*1000, 2)
            terminal, updates = 'done', {'result': result}
        except InterruptedError:
            terminal, updates = 'cancelled', {'error': 'Đã hủy xử lý.'}
        except MediaError as exc:
            updates = {'error': str(exc), 'error_code': exc.code}
        except Exception:
            logging.exception('Analysis failed for job %s', key)
            updates = {'error': 'Không thể phân tích. Kiểm tra model hoặc thử file khác.',
                       'error_code': 'ANALYSIS_FAILED'}
        finally:
            item['input'].unlink(missing_ok=True)
            with self.lock:
                if item['cancel']:
                    terminal, updates = 'cancelled', {'error': 'Đã hủy xử lý.'}
                if terminal != 'done':
                    shutil.rmtree(item['directory'], ignore_errors=True)
                item.update(**updates, state=terminal, finished=time.time())
            self.slots.release()

    def public(self, key):
        self.sweep()
        with self.lock:
            item = self.items.get(key)
            if not item:
                raise HTTPException(404, 'Tác vụ không tồn tại hoặc đã hết hạn.')
            return {k: item[k] for k in ['state', 'progress', 'result', 'error', 'error_code'] if k in item}


def create_app(runtime=None, engine_factory=Engine, ttl=600):
    jobs = Jobs(runtime or ROOT / 'outputs' / 'web-runtime', engine_factory, ttl)

    @asynccontextmanager
    async def lifespan(app):
        async def reap():
            while True:
                await asyncio.sleep(15)
                jobs.sweep()
        task = asyncio.create_task(reap())
        yield
        task.cancel()
        for item in jobs.items.values():
            item['cancel'] = True
        jobs.pool.shutdown(wait=True)
        for key in list(jobs.items):
            jobs.remove(key)

    app = FastAPI(title='DeepShieldAI local demo', lifespan=lifespan)
    app.state.jobs = jobs
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', 'testserver'])

    @app.middleware('http')
    async def local_origin(request, call_next):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail': 'Nguồn yêu cầu không hợp lệ.'}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.get('/health')
    def health():
        from .services.ai_image_detector import ai_model_available
        return {'status': 'ok', 'model_loaded': jobs.engine is not None,
                'ai_image_available':ai_model_available(),
                'video_model':os.environ.get('DEEPSHIELD_VIDEO_MODEL','regional'),
                'video_model_version':getattr(getattr(jobs.engine,'video_classifier',None),'model_version',None),
                'device': os.environ.get('DEEPSHIELD_DEVICE', 'cpu'), 'local_demo': True}

    @app.post('/api/jobs', status_code=202)
    async def upload(request: Request, filename: str):
        jobs.sweep()
        suffix = Path(filename).suffix.lower()
        if suffix not in {'.jpg', '.jpeg', '.png', '.mp4', '.mov'}:
            raise HTTPException(415, 'Chỉ hỗ trợ JPG, PNG, MP4 hoặc MOV.')
        limit = (50 if suffix in {'.mp4', '.mov'} else 10)*1024*1024
        if not jobs.slots.acquire(blocking=False):
            raise HTTPException(429, 'Hàng đợi đã đầy. Hãy thử lại sau.')
        directory = Path(tempfile.mkdtemp(prefix='job-', dir=jobs.root))
        source = directory / ('input' + suffix)
        key = uuid.uuid4().hex
        try:
            size = 0
            with source.open('xb') as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, 'File vượt giới hạn dung lượng.')
                    output.write(chunk)
            if not size:
                raise HTTPException(400, 'File rỗng.')
            with jobs.lock:
                jobs.items[key] = {'state': 'queued', 'progress': 0, 'cancel': False,
                                   'directory': directory, 'input': source}
            jobs.pool.submit(jobs.run, key)
        except BaseException:
            with jobs.lock:
                jobs.items.pop(key, None)
            shutil.rmtree(directory, ignore_errors=True)
            jobs.slots.release()
            raise
        return {'request_id': key, 'expires_after_seconds': ttl}

    @app.get('/api/jobs/{key}')
    def status(key: str):
        return jobs.public(key)

    @app.delete('/api/jobs/{key}')
    def delete(key: str):
        jobs.public(key)
        jobs.remove(key)
        return {'message': 'Đã yêu cầu hủy/xóa dữ liệu.'}

    @app.get('/api/jobs/{key}/media')
    def media(key: str):
        item = jobs.public(key)
        if item['state'] != 'done':
            raise HTTPException(409, 'Video chưa sẵn sàng.')
        path = jobs.items[key]['directory'] / 'preview.mp4'
        if not path.is_file():
            raise HTTPException(404, 'Không có video xem lại.')
        return FileResponse(path, media_type='video/mp4')

    dist = ROOT / 'frontend' / 'dist'
    if dist.is_dir():
        app.mount('/', StaticFiles(directory=dist, html=True), name='web')
    return app


app = create_app()
