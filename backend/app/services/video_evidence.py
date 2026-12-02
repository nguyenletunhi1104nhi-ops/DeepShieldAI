"""Describe scored sample timestamps, never infer exact edit boundaries."""
import math
from .deepfake_detector import PredictionThresholds, classify_score

def video_evidence(frames, sample_fps=1., thresholds=None):
    thresholds=thresholds or PredictionThresholds()
    if not math.isfinite(sample_fps) or sample_fps<=0:raise ValueError('Invalid sampling rate')
    ordered=sorted(frames,key=lambda row:row['timestamp_seconds'])
    scored=[];moments=[];run=[]
    def finish():
        if not run:return
        peak=max(run,key=lambda row:row['fake_score'])
        moments.append({'start_seconds':run[0]['timestamp_seconds'],'end_seconds':run[-1]['timestamp_seconds'],
                        'samples':len(run),'frame_indices':[row['frame_index'] for row in run],
                        'peak_seconds':peak['timestamp_seconds'],'peak_fake_score':peak['fake_score'],
                        'extent':'sampled_timestamps_only'})
    for row in ordered:
        timestamp=row['timestamp_seconds'];score=row.get('fake_score')
        if not math.isfinite(timestamp) or timestamp<0:raise ValueError('Invalid frame timestamp')
        if score is not None:
            classify_score(score,thresholds);scored.append(row)
        high=score is not None and score>=thresholds.fake_min
        connected=not run or 0<timestamp-run[-1]['timestamp_seconds']<=1.5/sample_fps
        if not high or not connected:finish();run=[]
        if high:run.append(row)
    finish()
    peak=max(scored,key=lambda row:row['fake_score']) if scored else None
    return {'video_summary':{'sampled_frames':len(ordered),'scored_frames':len(scored),
             'unscored_frames':len(ordered)-len(scored),
             'high_score_frames':sum(row['fake_score']>=thresholds.fake_min for row in scored),
             'high_score_threshold':thresholds.fake_min,
             'peak':({key:peak[key] for key in ('frame_index','timestamp_seconds','fake_score')} if peak else None),
             'timestamp_reference':'normalized_preview_video','probability_calibrated':False},
            'suspicious_moments':moments}
