"""Verified DeepfakeBench Xception inference; REAL=0, FAKE=1.

No fallback to ImageNet weights, random initialization or fabricated scores.
Weights are downloaded explicitly, outside request processing.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path
import tempfile
import time
import urllib.request

import numpy as np
import torch

from backend.app.models.xception import Xception
from .image_processor import preprocess_image
from .preprocessing import Detector, PreprocessConfig

CHECKPOINT_URL = 'https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth'
CHECKPOINT_SHA256 = 'dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47'
CHECKPOINT_BYTES = 87_763_531
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / 'models' / 'xception_best.pth'
MODEL_VERSION = 'deepfakebench-xception-ffpp-c23-v1.0.1'
MODEL_CONFIG = PreprocessConfig(size=256, interpolation='cubic')
DISCLAIMER = ('Diem mo hinh chua duoc hieu chinh thanh xac suat. '
              'AI co the sai; khong dung lam can cu duy nhat de xac minh hay giao dich.')
CROP_WARNING = 'YUNET_CROP_DIFFERS_FROM_DEEPFAKEBENCH_TRAINING_ALIGNMENT'


class ModelError(RuntimeError):
    """Model configuration or inference failure, never a REAL/FAKE result."""


def checkpoint_hash(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def download_checkpoint(destination: str | Path = DEFAULT_CHECKPOINT) -> Path:
    destination = Path(destination)
    if destination.exists():
        if checkpoint_hash(destination) != CHECKPOINT_SHA256:
            raise ModelError('Checkpoint checksum mismatch; existing file was not modified.')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.download', delete=False) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as source:
                count = 0
                while block := source.read(1024 * 1024):
                    count += len(block)
                    if count > CHECKPOINT_BYTES:
                        raise ModelError('Unexpected checkpoint size')
                    output.write(block)
        if temporary.stat().st_size != CHECKPOINT_BYTES or checkpoint_hash(temporary) != CHECKPOINT_SHA256:
            raise ModelError('Downloaded checkpoint size/checksum mismatch')
        # A concurrent downloader may already have completed; never replace it.
        try:
            with destination.open('xb') as final, temporary.open('rb') as source:
                import shutil
                shutil.copyfileobj(source, final)
        except FileExistsError:
            if checkpoint_hash(destination) != CHECKPOINT_SHA256:
                raise ModelError('Concurrent download produced an invalid checkpoint')
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PredictionThresholds:
    real_max: float = 0.30
    fake_min: float = 0.70
    binary: float = 0.50

    def __post_init__(self):
        if not (0 <= self.real_max < self.binary < self.fake_min <= 1):
            raise ValueError('Thresholds must satisfy 0 <= real_max < binary < fake_min <= 1')


def classify_score(score: float, thresholds: PredictionThresholds) -> tuple[str, str, str]:
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ModelError('Model returned an invalid fake score')
    label, risk = ('REAL', 'LOW') if score <= thresholds.real_max else (
        ('FAKE', 'HIGH') if score >= thresholds.fake_min else ('UNCERTAIN', 'MEDIUM'))
    return label, ('FAKE' if score >= thresholds.binary else 'REAL'), risk


class XceptionDetector:
    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = 'cpu',
                 threads: int | None = 4, alignment: str = 'square'):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise ModelError('Xception checkpoint missing. Run: python -m backend.predict_cli download-model')
        if checkpoint.stat().st_size != CHECKPOINT_BYTES or checkpoint_hash(checkpoint) != CHECKPOINT_SHA256:
            raise ModelError('Xception checkpoint size/checksum mismatch')
        if threads is not None:
            if not isinstance(threads, int) or threads < 1:
                raise ValueError('threads must be a positive integer or None')
            torch.set_num_threads(threads)
        if device not in {'cpu', 'cuda'}:
            raise ValueError('device must be cpu or cuda')
        if device == 'cuda' and not torch.cuda.is_available():
            raise ModelError('CUDA requested but unavailable')
        self.device = torch.device(device)
        self.model_version = MODEL_VERSION
        self.preprocess_config = replace(MODEL_CONFIG, alignment=alignment)
        self.model = Xception({'num_classes': 2, 'mode': 'original', 'inc': 3, 'dropout': False})
        try:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or not state or not all(k.startswith('backbone.') for k in state):
                raise ModelError('Unexpected Xception checkpoint format')
            self.model.load_state_dict({k.removeprefix('backbone.'): v for k, v in state.items()}, strict=True)
        except (RuntimeError, ValueError, KeyError) as exc:
            raise ModelError('Could not load the verified Xception state dict') from exc
        self.model.to(self.device).eval()

    def explain_sample(self,sample):
        from .gradcam import cam_map,render_region,explanation
        with torch.no_grad():
            features=self.model.features(torch.from_numpy(sample.tensor[None]).to(self.device))
            features=torch.relu(features)
        with torch.enable_grad():
            activation=features.detach().clone().requires_grad_(True)
            pooled=torch.nn.functional.adaptive_avg_pool2d(activation,1).flatten(1)
            logits=self.model.last_linear(pooled)
            gradient,=torch.autograd.grad(logits[0,1],activation)
            heat=cam_map(activation,gradient)
        return explanation('FAKE','Xception final features after ReLU',torch.softmax(logits,1)[0,1].detach(),
                           [render_region(sample.rgb,heat,'Crop mặt')],'face_crop')

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Accept normalized float32 [N,3,256,256], return FAKE scores [N]."""
        if (not isinstance(batch, np.ndarray) or batch.dtype != np.float32
                or batch.ndim != 4 or batch.shape[0] < 1 or batch.shape[1:] != (3, 256, 256)):
            raise ValueError('Expected float32 NCHW batch [N,3,256,256]')
        if not np.isfinite(batch).all() or batch.min() < -1.00001 or batch.max() > 1.00001:
            raise ValueError('Expected finite normalized RGB values in [-1,1]')
        with torch.inference_mode():
            logits, _ = self.model(torch.from_numpy(np.ascontiguousarray(batch)).to(self.device))
            if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
                raise ModelError('Xception returned invalid logits')
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return scores


def predict_image(path: str | Path, face_detector: Detector, classifier: XceptionDetector,
                  thresholds: PredictionThresholds | None = None) -> dict:
    """Reusable T06 interface. Initialize both detectors once at service startup."""
    start = time.perf_counter()
    thresholds = thresholds or PredictionThresholds()
    processed = preprocess_image(path, face_detector, classifier.preprocess_config)
    result = {
        'media_type': 'image', 'status': 'INSUFFICIENT_DATA',
        'label': None, 'binary_label': None, 'fake_score': None, 'real_score': None,
        'risk_level': None, 'model_version': classifier.model_version,
        'analysis_task':'face_manipulation_signals',
        'ai_generation_assessment':{'supported':False,'label':None,
            'message':'Lần phân tích này dùng nhánh ghép/thay mặt. Chọn mục tiêu Ảnh AI / ảnh thật để phân tích nguồn ảnh bằng SigLIP.'},
        'faces_detected': processed.summary()['faces_detected'],
        'frames_sampled': 1, 'frames_valid': len(processed.samples),
        'face': processed.records[0] if processed.samples else None,
        'alignment_mode': classifier.preprocess_config.alignment,
        'preprocessing_status': processed.records[0].get('status'),
        'warnings': [CROP_WARNING if classifier.preprocess_config.alignment == 'square' else
                     'YUNET_LANDMARKS_DIFFER_FROM_DLIB_TRAINING_POINTS'], 'thresholds': asdict(thresholds),
        'message': 'Khong phat hien duoc khuon mat hop le.', 'disclaimer': DISCLAIMER,
    }
    from .decision_policy import decision_policy
    result['decision_policy']=decision_policy(thresholds)
    if result['faces_detected'] > 1:
        result.update(face=None, reason='Ảnh có nhiều mặt; hãy chọn ảnh một khuôn mặt.',
                      message='Không đủ dữ liệu để phân tích riêng từng người.')
        result['warnings'].append('MULTIPLE_FACES_NOT_SUPPORTED')
    elif processed.status == 'READY':
        score = float(classifier.predict_batch(np.stack([s.tensor for s in processed.samples]))[0])
        label, binary_label, risk = classify_score(score, thresholds)
        result.update(status='SUCCESS', label=label, binary_label=binary_label,
                      fake_score=score, real_score=1-score, risk_level=risk,
                      message='Da phan tich anh.' if label != 'UNCERTAIN' else 'Mo hinh chua du co so de ket luan.')
        result['warnings'].extend(processed.records[0]['warnings'])
        if hasattr(classifier,'explain_sample'):
            from .gradcam import safe_explain
            result['gradcam']=safe_explain(lambda:classifier.explain_sample(processed.samples[0]))
    elif processed.records[0].get('status') == 'INVALID_LANDMARKS':
        result['reason'] = 'Không đủ dữ liệu căn chỉnh khuôn mặt; không dùng crop thay thế.'
        result['warnings'].extend(processed.records[0]['warnings'])
    result['processing_ms'] = round((time.perf_counter()-start)*1000, 2)
    return result
