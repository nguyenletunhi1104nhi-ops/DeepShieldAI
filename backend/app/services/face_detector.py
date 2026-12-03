"""YuNet CPU detector. Download weights explicitly before starting the service."""
import hashlib
from pathlib import Path
import threading
import urllib.request

import cv2
import numpy as np

from .preprocessing import Detection

MODEL_NAME = 'face_detection_yunet_2023mar.onnx'
MODEL_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
MODEL_URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/' + MODEL_NAME
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / 'models' / MODEL_NAME


def download_model(destination: Path = DEFAULT_MODEL) -> Path:
    destination = Path(destination)
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError('Existing YuNet model has an unexpected SHA256; choose another destination.')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('Downloaded YuNet model SHA256 does not match')
    with destination.open('xb') as output:
        output.write(data)
    return destination


class YuNetDetector:
    def __init__(self, model: str | Path = DEFAULT_MODEL, confidence: float = 0.85,
                 max_side: int = 640):
        if not 0 < confidence <= 1 or max_side < 32:
            raise ValueError('Invalid detector confidence or max_side')
        model = Path(model)
        if not model.is_file():
            raise FileNotFoundError('YuNet model missing. Run: python -m backend.preprocess_cli download-model')
        model_bytes=model.read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != MODEL_SHA256:
            raise ValueError('YuNet model checksum mismatch')
        self.max_side = max_side
        self.confidence = confidence
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create('onnx',np.frombuffer(model_bytes,dtype=np.uint8),
            np.empty(0,dtype=np.uint8),(320,320),confidence,0.3,5000)

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        height, width = bgr.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        resized = cv2.resize(bgr, (max(1, round(width*scale)), max(1, round(height*scale)))) if scale < 1 else bgr
        dh, dw = resized.shape[:2]
        sx, sy = width/dw, height/dh
        with self._lock:
            self._detector.setInputSize((dw, dh))
            _, faces = self._detector.detect(resized)
        if faces is None:
            return []
        return [Detection((float(f[0]*sx), float(f[1]*sy), float(f[2]*sx), float(f[3]*sy)),
                          float(f[14]), tuple((float(f[i]*sx), float(f[i+1]*sy)) for i in range(4, 14, 2)))
                for f in faces if f[14] >= self.confidence]
