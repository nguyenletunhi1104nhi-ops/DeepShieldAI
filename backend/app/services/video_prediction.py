"""Sampled video inference. A frame score is not evidence of a particular edit."""
import base64
from dataclasses import asdict, replace
import time

import cv2
import numpy as np

from .deepfake_detector import CROP_WARNING, DISCLAIMER, PredictionThresholds, classify_score
from .video_processor import preprocess_video
from .video_aggregation import VideoPolicy, aggregate_frames
from .video_evidence import video_evidence
from .face_regions import RegionError
from .decision_policy import decision_policy

MESSAGES = {
    'REAL': 'Chưa phát hiện dấu hiệu rõ',
    'FAKE': 'Có dấu hiệu nghi ngờ ghép/thay mặt',
    'UNCERTAIN': 'Chưa đủ căn cứ',
}


def predict_video(path, face_detector, classifier, thresholds=None, progress=None, thumbnails=True, policy=None):
    start = time.perf_counter()
    thresholds = thresholds or PredictionThresholds()
    policy = policy or VideoPolicy()
    config = replace(classifier.preprocess_config, sample_fps=policy.sample_fps, max_frames=policy.max_frames)
    processed = preprocess_video(path, face_detector, config)
    result = predict_preprocessed_video(processed, classifier, thresholds, progress, thumbnails, policy)
    result['processing_ms'] = round((time.perf_counter()-start)*1000, 2)
    return result


def predict_preprocessed_video(processed, classifier, thresholds=None, progress=None, thumbnails=True, policy=None):
    """Score the exact exported samples; same rules as the web video wrapper.

    Caller must prepare samples with the classifier crop contract and supplied policy.
    This helper neither normalizes media nor changes preprocessing acceptance rules.
    """
    start = time.perf_counter()
    thresholds = thresholds or PredictionThresholds()
    policy = policy or VideoPolicy()
    multiple = any(r.get('faces_detected', 0) > 1 for r in processed.records)
    warnings = [CROP_WARNING if classifier.preprocess_config.alignment == 'square' else
                'YUNET_LANDMARKS_DIFFER_FROM_DLIB_TRAINING_POINTS', *processed.warnings,
                'SAMPLING_MAY_MISS_SHORT_EDITS', 'NO_IDENTITY_TRACKING']
    result = {**processed.summary(), 'analysis_task':'face_manipulation_signals',
              'status': 'INSUFFICIENT_DATA', 'label': None,
              'binary_label': None, 'fake_score': None, 'real_score': None,
              'risk_level': None, 'model_version': classifier.model_version,
              'alignment_mode': classifier.preprocess_config.alignment,
              'sampling_fps': policy.sample_fps, 'sampling_max_frames': policy.max_frames,
              'video_policy': asdict(policy),
              'thresholds': asdict(thresholds), 'aggregation_method': ('mean_valid_sampled_frames'
                    if policy.aggregation=='mean' else policy.aggregation),
              'frame_scores': [], 'suspicious_frames': [], 'warnings': warnings,
              'message': MESSAGES['UNCERTAIN'], 'disclaimer': DISCLAIMER,
              'decision_policy':decision_policy(thresholds,policy)}
    if hasattr(classifier,'metadata'):result.update(classifier.metadata())
    if multiple:
        result['warnings'].append('MULTIPLE_FACES_NOT_SUPPORTED')
        result['reason'] = 'Video có nhiều khuôn mặt; bản này chưa theo dõi từng người.'
    elif processed.status != 'READY':
        result['reason'] = 'Không đủ khung hình có khuôn mặt để phân tích.'
    else:
        result['status'] = 'SUCCESS'
    samples = {s.metadata['frame_index']: s for s in processed.samples}
    for index, record in enumerate(processed.records):
        item = {'frame_index': record['frame_index'], 'timestamp_seconds': record['timestamp_seconds'],
                'faces_detected': record.get('faces_detected', 0), 'status': record['status'],
                'fake_score': None, 'label': None}
        sample = samples.get(record['frame_index'])
        if sample is not None:
            if result['status'] == 'SUCCESS':
                try:
                    score=float(classifier.predict_samples([sample])[0] if hasattr(classifier,'predict_samples') else
                                classifier.predict_batch(np.stack([sample.tensor]))[0])
                    item.update(fake_score=score,label=classify_score(score,thresholds)[0])
                except RegionError as exc:
                    item.update(status='INVALID_REGIONS',reason=str(exc))
            if thumbnails:
                thumb = cv2.resize(cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR), (160, 160))
                ok, encoded = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    item['thumbnail'] = 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')
                if sample.context_rgb is not None:
                    context=cv2.cvtColor(sample.context_rgb,cv2.COLOR_RGB2BGR)
                    ok,encoded=cv2.imencode('.jpg',context,[cv2.IMWRITE_JPEG_QUALITY,80])
                    if ok:item['context_thumbnail']='data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii')
        result['frame_scores'].append(item)
        if progress:
            progress((index + 1) / max(1, len(processed.records)))
    scores = [r['fake_score'] for r in result['frame_scores'] if r['fake_score'] is not None]
    if hasattr(classifier,'predict_samples') and result['status']=='SUCCESS':
        result['frames_region_valid']=len(scores)
        result['region_coverage']=len(scores)/processed.frames_expected if processed.frames_expected else 0.
        if len(scores)<classifier.preprocess_config.min_valid_frames or result['region_coverage']<classifier.preprocess_config.min_video_coverage:
            result.update(status='INSUFFICIENT_DATA',reason='Không đủ mẫu mắt/miệng hợp lệ để tổng hợp video.')
            result['warnings'].append('LOW_REGIONAL_COVERAGE')
            for row in result['frame_scores']:row.update(fake_score=None,label=None)
            scores=[]
    if scores:
        aggregate = aggregate_frames(result['frame_scores'],policy,thresholds)
        result.update(aggregate)
        score = aggregate['fake_score']
        label, binary, risk = classify_score(score, thresholds)
        result.update(label=label, binary_label=binary, fake_score=score, real_score=1-score,
                      risk_level=risk, message=MESSAGES[label], max_fake_score=max(scores))
        result['suspicious_frames'] = sorted(
            [r for r in result['frame_scores'] if r['fake_score'] is not None and
             r['fake_score'] >= thresholds.fake_min], key=lambda r: r['fake_score'], reverse=True)
    if scores and thumbnails and hasattr(classifier,'explain_sample'):
        from .gradcam import safe_explain
        peak=max((r for r in result['frame_scores'] if r['fake_score'] is not None),key=lambda r:r['fake_score'])
        peak['gradcam']=safe_explain(lambda:classifier.explain_sample(samples[peak['frame_index']]))
        result['gradcam_policy']='highest_scored_valid_sample_only; not full video localization'
    result.update(video_evidence(result['frame_scores'],policy.sample_fps,thresholds))
    result['processing_ms'] = round((time.perf_counter()-start)*1000, 2)
    return result
