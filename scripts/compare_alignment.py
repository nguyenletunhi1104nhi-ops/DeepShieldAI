"""Paired, fixed-frame ablation; six diagnostic clips, NOT validation/test."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import time
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.services.image_io import write_image
from backend.app.services.deepfake_detector import XceptionDetector, PredictionThresholds, classify_score
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.preprocessing import process_frame
from backend.app.services.video_normalization import normalize_video

IDS=['video_real_001.mp4','video_real_009.mp4','video_real_010.mp4',
     'video_fake_001.mp4','video_fake_008.mp4','video_fake_014.mp4']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=Path('data/raw'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows={r['id']:r for r in csv.DictReader((args.dataset/'metadata.csv').open(encoding='utf-8-sig'))}
    detector,classifier=YuNetDetector(),XceptionDetector()
    report={'purpose':'fixed six-clip diagnostic ablation; not independent validation/test',
        'checkpoint':classifier.model_version,'changed_factor':'square crop versus YuNet 5-point alignment',
        'fixed_factors':['same normalized video bytes','same frame indices','same detections',
                         'same checkpoint','same thresholds','same RGB/normalization'],
        'clips':[]}
    start=time.perf_counter()
    for name in IDS:
        row=rows[name]
        clip={'id':name,'source_label':int(row['label']),'frames':[]}
        with tempfile.TemporaryDirectory(dir=args.output) as temp:
            video=Path(temp)/'input.mp4'
            normalize_video(args.dataset/row['path'],video)
            cap=cv2.VideoCapture(str(video))
            fps,count=cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            indices=np.linspace(0,count-1,min(6,count),dtype=int)
            saved=False
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
                ok,frame=cap.read()
                record={'frame_index':int(index),'timestamp_seconds':round(index/fps,4)}
                if not ok:
                    record['error']='DECODE_FAILED';clip['frames'].append(record);continue
                detections=detector.detect(frame)
                class FixedDetector:
                    def detect(self,bgr): return detections
                samples=[]
                for mode in ['square','yunet_5pt']:
                    config=replace(classifier.preprocess_config,alignment=mode)
                    sample,metadata=process_frame(frame,FixedDetector(),config,int(index),index/fps)
                    record[mode]={'status':metadata['status'],'faces_detected':metadata.get('faces_detected',0),
                                  'fake_score':None,'warnings':metadata.get('warnings',[])}
                    samples.append(sample)
                if all(samples) and len(detections)==1:
                    scores=classifier.predict_batch(np.stack([s.tensor for s in samples]))
                    for mode,score in zip(['square','yunet_5pt'],scores):
                        record[mode]['fake_score']=float(score)
                    if not saved:
                        tiles=[]
                        for mode,sample in zip(['square','yunet_5pt'],samples):
                            rgb=cv2.cvtColor(sample.rgb,cv2.COLOR_RGB2BGR)
                            rgb=cv2.copyMakeBorder(rgb,30,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
                            cv2.putText(rgb,mode,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                            tiles.append(rgb)
                        write_image(args.output/(name+'.jpg'),cv2.hconcat(tiles))
                        saved=True
                clip['frames'].append(record)
            cap.release()
        for mode in ['square','yunet_5pt']:
            scores=[f[mode]['fake_score'] for f in clip['frames'] if mode in f and f[mode]['fake_score'] is not None]
            score=float(np.mean(scores)) if scores else None
            clip[mode]={'mean_common_frame_score':score,'common_frames_scored':len(scores),
                'diagnostic_label':classify_score(score,PredictionThresholds())[0] if score is not None else None}
        report['clips'].append(clip)
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in clip.items() if k!='frames'}),flush=True)
    report['wall_seconds']=round(time.perf_counter()-start,2)
    report['limitations']=['Six chosen debugging clips overlap previously inspected data; no claim of generalization.',
        'YuNet landmarks differ from dlib points in original preprocessing.',
        'Means use common valid frames, not full-video production aggregation.',
        'No threshold tuning and no weights changed. Default square pipeline is retained.']
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
