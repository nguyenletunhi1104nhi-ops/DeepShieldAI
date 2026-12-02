"""Fixed diagnostic ablation: 1/2 fps x mean/mean-or-sustained. No tuning."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import time
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.services.deepfake_detector import XceptionDetector, classify_score, PredictionThresholds
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.video_aggregation import VideoPolicy, aggregate_frames
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_prediction import predict_video, MESSAGES

IDS=['video_real_001.mp4','video_real_009.mp4','video_real_010.mp4',
     'video_fake_001.mp4','video_fake_008.mp4','video_fake_014.mp4']


def stats(clips,key):
    entries=[(r['source_label'],r['policies'][key]) for r in clips if key in r.get('policies',{})]
    counts=Counter(p.get('label') or p.get('status') or 'ERROR' for _,p in entries)
    return {'clips':len(entries),'outcomes':dict(counts),
        'fake_source_detected_FAKE':sum(y==1 and p.get('label')=='FAKE' for y,p in entries),
        'fake_source_missed_as_REAL':sum(y==1 and p.get('label')=='REAL' for y,p in entries),
        'real_source_flagged_FAKE':sum(y==0 and p.get('label')=='FAKE' for y,p in entries),
        'real_source_inconclusive':sum(y==0 and p.get('label')=='UNCERTAIN' for y,p in entries),
        'mean_sampling_inference_seconds':sum(p.get('measured_seconds',0) for _,p in entries)/len(entries) if entries else None}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=Path('data/raw'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-videos',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[r for r in csv.DictReader((args.dataset/'metadata.csv').open(encoding='utf-8-sig')) if r['type']=='video']
    if not args.all_videos:
        rows=[next(r for r in rows if r['id']==name) for name in IDS]
    classifier,detector=XceptionDetector(),YuNetDetector()
    report={'purpose':'diagnostic ablation, not independent validation/test',
        'model':classifier.model_version,'alignment':'square','crop_margin':classifier.preprocess_config.margin,
        'thresholds':{'real_max':.3,'fake_min':.7,'binary':.5},
        'run_rule':{'minimum_samples':3,'minimum_span_seconds':1.,'maximum_gap': '1.5 / sample_fps',
                    'all_run_scores_at_least':.7},
        'notes':['Same normalized file used for both sampling rates.',
                 'Mean and sustained rule share exactly the same predictions for each sampling rate.',
                 'Runtime excludes shared normalization/model loading; aggregation adds negligible overhead.',
                 'Six default debugging clips were previously inspected; no quality/generalization claim.',
                 'No threshold tuning. Production default remains 1 fps + mean.'],
        'clips':[]}
    start=time.perf_counter()
    for row in rows:
        clip={'id':row['id'],'source_label':int(row['label']),'policies':{}}
        try:
            path=(args.dataset/row['path']).resolve()
            if not path.is_relative_to(args.dataset.resolve()): raise ValueError('Invalid manifest path')
            with tempfile.TemporaryDirectory(dir=args.output) as temp:
                video=Path(temp)/'normalized.mp4'
                norm_start=time.perf_counter()
                clip['normalization']=normalize_video(path,video)
                clip['normalization_seconds']=round(time.perf_counter()-norm_start,3)
                for fps in [1,2]:
                    begin=time.perf_counter()
                    result=predict_video(video,detector,classifier,thumbnails=False,policy=VideoPolicy(fps,'mean'))
                    elapsed=round(time.perf_counter()-begin,3)
                    for method in ['mean','mean_or_sustained_run']:
                        policy=VideoPolicy(fps,method)
                        aggregate=aggregate_frames(result['frame_scores'],policy)
                        score=aggregate['fake_score']
                        label=classify_score(score,PredictionThresholds())[0] if score is not None else None
                        clip['policies'][f'{fps}fps_{method}']={**aggregate,'label':label,'status':result['status'],
                            'measured_seconds':elapsed,'frames_valid':result['frames_valid'],
                            'frames_expected':result['frames_expected'],'coverage':result['coverage']}
                    clip.setdefault('frame_predictions',{})[str(fps)]=result['frame_scores']
        except Exception as exc:
            clip.update(error=str(exc),error_code=getattr(exc,'code',type(exc).__name__))
        report['clips'].append(clip)
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in clip.items() if k not in {'frame_predictions','normalization'}}),flush=True)
    report['wall_seconds']=round(time.perf_counter()-start,3)
    report['summary']={key:stats(report['clips'],key) for key in [f'{fps}fps_{method}' for fps in [1,2] for method in ['mean','mean_or_sustained_run']]}
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':main()
