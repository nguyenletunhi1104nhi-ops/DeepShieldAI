"""Sample MP4 frames in presentation order, retaining timestamps and coverage."""
import math
from pathlib import Path
import time

import cv2

from .preprocessing import Detector, MediaError, PreprocessConfig, PreprocessResult, process_frame, validate_file


def preprocess_video(path: str | Path, detector: Detector,
                     config: PreprocessConfig | None = None) -> PreprocessResult:
    start = time.perf_counter()
    config = config or PreprocessConfig()
    path = validate_file(path, {'.mp4'}, config.max_video_bytes)
    # MP4 must contain an ISO-BMFF ftyp header; extension alone is insufficient.
    with path.open('rb') as source:
        header = source.read(32)
    if len(header) < 12 or header[4:8] != b'ftyp':
        raise MediaError('CONTENT_FORMAT_MISMATCH', 'Noi dung file khong phai MP4.', 415)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise MediaError('DECODE_ERROR', 'Khong mo duoc video hoac codec khong ho tro.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(frame_count) or frame_count < 1:
            raise MediaError('INVALID_VIDEO_METADATA', 'Video thieu FPS/so frame hop le.', 422)
        count = int(frame_count)
        duration = count/fps
        if duration > config.max_duration + 0.001:
            raise MediaError('VIDEO_TOO_LONG', 'Video vuot gioi han thoi luong.', 422)
        width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not all(math.isfinite(v) and v > 0 for v in (width, height)) or width*height > config.max_pixels:
            raise MediaError('INVALID_RESOLUTION', 'Do phan giai video khong hop le.', 413)
        # Round UP to the first frame at or after each requested second.
        targets = sorted({min(count-1, math.ceil(k*fps/config.sample_fps - 1e-8))
                          for k in range(min(config.max_frames, math.ceil(duration*config.sample_fps)))})
        result = PreprocessResult('video', 'INSUFFICIENT_DATA', frames_expected=len(targets),
                                  duration_seconds=round(duration, 6))
        result.warnings.append('MAIN_FACE_SELECTED_PER_FRAME_NO_IDENTITY_TRACKING')
        if duration*config.sample_fps > config.max_frames:
            result.warnings.append('FRAME_LIMIT_REACHED')
        target_set = set(targets)
        for index in range(targets[-1]+1):
            if not capture.grab():
                result.warnings.append('VIDEO_DECODE_INCOMPLETE')
                break
            if index not in target_set:
                continue
            result.frames_sampled += 1
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                result.records.append({'frame_index': index, 'timestamp_seconds': round(index/fps, 6),
                                       'status': 'DECODE_ERROR', 'faces_detected': 0, 'warnings': []})
                continue
            # POS_MSEC uses presentation timestamps; FPS is a documented fallback.
            reported_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            timestamp = reported_time if math.isfinite(reported_time) and (index == 0 or reported_time > 0) else index/fps
            sample, record = process_frame(frame, detector, config, index, timestamp)
            result.records.append(record)
            if sample:
                scale=min(1.,480/max(frame.shape[:2]))
                context=cv2.resize(frame,(max(1,round(frame.shape[1]*scale)),max(1,round(frame.shape[0]*scale))))
                sample.context_rgb=cv2.cvtColor(context,cv2.COLOR_BGR2RGB)
                result.samples.append(sample)
        recorded = {r['frame_index'] for r in result.records}
        for index in targets:
            if index not in recorded:
                result.records.append({'frame_index': index, 'timestamp_seconds': round(index/fps, 6),
                                       'status': 'DECODE_ERROR', 'faces_detected': 0, 'warnings': []})
        result.records.sort(key=lambda r: r['frame_index'])
        if len(result.samples) >= config.min_valid_frames and result.coverage >= config.min_video_coverage:
            result.status = 'READY'
        else:
            result.warnings.append('LOW_FACE_COVERAGE')
        result.processing_ms = (time.perf_counter()-start)*1000
        return result
    finally:
        capture.release()
