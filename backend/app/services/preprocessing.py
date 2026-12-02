"""Shared configuration, result contract and lossless face preprocessing."""
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class MediaError(ValueError):
    """Public validation error, suitable for mapping to an API response."""

    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 299
    margin: float = 0.2  # added on EACH side of the longest bounding-box edge
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    min_face_size: int = 32
    max_image_bytes: int = 10 * 1024 * 1024
    max_video_bytes: int = 50 * 1024 * 1024
    max_pixels: int = 25_000_000
    sample_fps: float = 1.0
    max_frames: int = 30
    max_duration: float = 30.0
    min_video_coverage: float = 0.5
    min_valid_frames: int = 1
    interpolation: str = 'auto'
    alignment: str = 'square'
    alignment_scale: float = 1.3

    def __post_init__(self):
        if self.alignment not in {'square', 'yunet_5pt'}:
            raise ValueError('alignment must be square or yunet_5pt')
        if not math.isfinite(self.alignment_scale) or not 1 <= self.alignment_scale <= 2:
            raise ValueError('alignment_scale must be between 1 and 2')
        if self.interpolation not in {'auto', 'cubic'}:
            raise ValueError('interpolation must be auto or cubic')
        if self.size < 1 or self.min_face_size < 1:
            raise ValueError('Image and face sizes must be positive')
        if not math.isfinite(self.margin) or not 0 <= self.margin <= 1:
            raise ValueError('margin must be between 0 and 1')
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError('mean/std must have three RGB values')
        if not all(math.isfinite(x) for x in (*self.mean, *self.std)) or min(self.std) <= 0:
            raise ValueError('mean/std must be finite and std positive')
        if not math.isfinite(self.sample_fps) or self.sample_fps <= 0:
            raise ValueError('sample_fps must be positive')
        if not math.isfinite(self.max_duration) or self.max_duration <= 0:
            raise ValueError('max_duration must be positive')
        if min(self.max_frames, self.min_valid_frames, self.max_pixels,
               self.max_image_bytes, self.max_video_bytes) < 1:
            raise ValueError('Limits must be positive')
        if not 0 <= self.min_video_coverage <= 1:
            raise ValueError('min_video_coverage must be between 0 and 1')


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]  # x, y, width, height in original image
    confidence: float
    landmarks: tuple[tuple[float, float], ...] = ()


class Detector(Protocol):
    def detect(self, bgr: np.ndarray) -> list[Detection]: ...


@dataclass
class FaceSample:
    rgb: np.ndarray
    tensor: np.ndarray  # float32 CHW; add batch dimension for PyTorch
    metadata: dict
    context_rgb: np.ndarray | None = None  # bounded video preview; never used as model input


@dataclass
class PreprocessResult:
    media_type: str
    status: str
    samples: list[FaceSample] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    processing_ms: float = 0.0
    frames_sampled: int = 0
    frames_expected: int = 0
    duration_seconds: float | None = None

    @property
    def coverage(self) -> float:
        return len(self.samples) / self.frames_expected if self.frames_expected else 0.0

    def summary(self) -> dict:
        return {
            'media_type': self.media_type, 'status': self.status,
            'processing_ms': round(self.processing_ms, 2),
            'faces_detected': sum(r.get('faces_detected', 0) for r in self.records),
            'frames_sampled': self.frames_sampled, 'frames_expected': self.frames_expected,
            'frames_valid': len(self.samples), 'coverage': round(self.coverage, 4),
            'duration_seconds': self.duration_seconds, 'warnings': self.warnings,
            'frames': self.records,
        }


def validate_file(path: str | Path, extensions: set[str], max_bytes: int) -> Path:
    path = Path(path)
    if path.suffix.lower() not in extensions:
        raise MediaError('UNSUPPORTED_FORMAT', 'Dinh dang file khong duoc ho tro.', 415)
    if not path.is_file():
        raise MediaError('FILE_NOT_FOUND', 'Khong tim thay file.')
    size = path.stat().st_size
    if size == 0:
        raise MediaError('EMPTY_FILE', 'File rong.')
    if size > max_bytes:
        raise MediaError('FILE_TOO_LARGE', 'File vuot gioi han dung luong.', 413)
    return path


def normalize_rgb(rgb: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    values = rgb.astype(np.float32) / np.float32(255.0)
    values = (values - np.asarray(config.mean, dtype=np.float32)) / np.asarray(config.std, dtype=np.float32)
    return np.ascontiguousarray(values.transpose(2, 0, 1), dtype=np.float32)


def crop_face(bgr: np.ndarray, detection: Detection, config: PreprocessConfig) -> FaceSample:
    """Square crop with reflected borders; retain the inverse heatmap transform."""
    height, width = bgr.shape[:2]
    x, y, w, h = detection.bbox
    side = max(1, math.ceil(max(w, h) * (1 + 2 * config.margin)))
    left, top = math.floor(x + w / 2 - side / 2), math.floor(y + h / 2 - side / 2)
    right, bottom = left + side, top + side
    x1, y1, x2, y2 = max(0, left), max(0, top), min(width, right), min(height, bottom)
    padding = [max(0, -top), max(0, bottom-height), max(0, -left), max(0, right-width)]
    crop = bgr[y1:y2, x1:x2]
    crop = cv2.copyMakeBorder(crop, *padding, cv2.BORDER_REFLECT_101)
    interpolation = (cv2.INTER_CUBIC if config.interpolation == 'cubic' else
                     cv2.INTER_AREA if side > config.size else cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(cv2.resize(crop, (config.size, config.size), interpolation=interpolation), cv2.COLOR_BGR2RGB)
    blur = float(cv2.Laplacian(cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return FaceSample(rgb, normalize_rgb(rgb, config), {
        'bbox_xywh': [round(v, 3) for v in detection.bbox],
        'confidence': round(detection.confidence, 6),
        'landmarks_xy': detection.landmarks,
        'source_size_wh': [width, height],
        'crop_xyxy_unclipped': [left, top, right, bottom],
        'crop_xyxy_clipped': [x1, y1, x2, y2],
        'padding_tblr': padding, 'output_size': config.size,
        'blur_laplacian_variance': round(blur, 3),
    })


def process_frame(bgr: np.ndarray, detector: Detector, config: PreprocessConfig,
                  frame_index: int = 0, timestamp_seconds: float = 0.0) -> tuple[FaceSample | None, dict]:
    height, width = bgr.shape[:2]
    if height * width > config.max_pixels:
        raise MediaError('TOO_MANY_PIXELS', 'Do phan giai vuot gioi han.', 413)
    candidates = []
    for d in detector.detect(bgr):
        x, y, w, h = d.bbox
        if (not all(math.isfinite(v) for v in (*d.bbox, d.confidence))
                or w <= 0 or h <= 0 or not 0 <= d.confidence <= 1):
            continue
        # Clip detections to real pixels before ranking/cropping.
        x1, y1, x2, y2 = max(0., x), max(0., y), min(float(width), x+w), min(float(height), y+h)
        if min(x2-x1, y2-y1) >= config.min_face_size:
            candidates.append(Detection((x1, y1, x2-x1, y2-y1), d.confidence, d.landmarks))
    record = {'frame_index': frame_index, 'timestamp_seconds': round(timestamp_seconds, 6),
              'faces_detected': len(candidates), 'status': 'NO_FACE', 'warnings': []}
    if not candidates:
        return None, record
    # Largest face is the MVP main-face policy; it does not track identity.
    selected = max(candidates, key=lambda d: (d.bbox[2]*d.bbox[3], d.confidence))
    sample = crop_face(bgr, selected, config)
    if config.alignment == 'yunet_5pt':
        from .face_alignment import AlignmentError, align_face
        try:
            aligned, alignment_metadata = align_face(bgr, selected, config.size, config.alignment_scale)
        except AlignmentError as exc:
            record.update(status='INVALID_LANDMARKS')
            record['warnings'].append('ALIGNMENT_FAILED: ' + str(exc))
            return None, record
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        sample = FaceSample(rgb, normalize_rgb(rgb, config), {
            'bbox_xywh': list(selected.bbox), 'landmarks_xy': selected.landmarks,
            'confidence': selected.confidence, 'source_size_wh': [width,height],
            'output_size': config.size, **alignment_metadata})
    record.update(sample.metadata)
    record['status'] = 'READY'
    if len(candidates) > 1:
        record['warnings'].append('MULTIPLE_FACES_LARGEST_SELECTED')
    sample.metadata = record
    return sample, record


def config_dict(config: PreprocessConfig) -> dict:
    return asdict(config)
