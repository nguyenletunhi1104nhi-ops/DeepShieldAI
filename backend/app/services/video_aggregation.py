"""Explicit, testable video policies. Experimental rules do not change defaults."""
from dataclasses import dataclass
import math
import numpy as np

from .deepfake_detector import PredictionThresholds, classify_score


@dataclass(frozen=True)
class VideoPolicy:
    sample_fps: float = 1.0
    aggregation: str = 'mean'
    run_min_samples: int = 3
    run_min_seconds: float = 1.0

    def __post_init__(self):
        if self.sample_fps not in (1., 2.):
            raise ValueError('Video sample_fps must be 1 or 2')
        if self.aggregation not in {'mean', 'mean_or_sustained_run'}:
            raise ValueError('Unknown video aggregation')
        if not isinstance(self.run_min_samples, int) or self.run_min_samples < 3:
            raise ValueError('At least three samples are required for a sustained run')
        if not math.isfinite(self.run_min_seconds) or self.run_min_seconds < 1:
            raise ValueError('A sustained run must span at least one second')

    @property
    def max_frames(self):
        return int(30*self.sample_fps)


def aggregate_frames(frames, policy=None, thresholds=None):
    policy = policy or VideoPolicy()
    thresholds = thresholds or PredictionThresholds()
    scores=[]
    run=[]
    runs=[]

    def finish():
        if len(run) >= policy.run_min_samples and (
                run[-1]['timestamp_seconds']-run[0]['timestamp_seconds'] >= policy.run_min_seconds-1e-6):
            runs.append({'start_seconds': run[0]['timestamp_seconds'],
                         'end_seconds': run[-1]['timestamp_seconds'],
                         'samples': len(run),
                         'mean_fake_score': float(np.mean([r['fake_score'] for r in run]))})

    for row in frames:
        score=row.get('fake_score')
        timestamp=row.get('timestamp_seconds')
        if score is not None:
            classify_score(score,thresholds)  # fail closed on NaN/out-of-range scores
            scores.append(score)
        high=(score is not None and score >= thresholds.fake_min and
              timestamp is not None and math.isfinite(timestamp) and row.get('faces_detected',1)==1)
        connected=(not run or 0 < timestamp-run[-1]['timestamp_seconds'] <= 1.5/policy.sample_fps) if high else False
        if not high or not connected:
            finish()
            run=[]
        if high:
            run.append(row)
    finish()
    mean=float(np.mean(scores)) if scores else None
    selected=mean
    if mean is not None and policy.aggregation=='mean_or_sustained_run' and runs:
        selected=max(mean,max(r['mean_fake_score'] for r in runs))
    return {'fake_score':selected,'mean_fake_score':mean,'sustained_runs':runs,
            'aggregation_method': 'mean_valid_sampled_frames' if policy.aggregation=='mean' else policy.aggregation}
