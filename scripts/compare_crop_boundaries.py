"""Paired border-crop ablation on the already-observed SDFVD development validation."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.crop_boundary import render_crop,CropBoundaryError
from backend.app.services.face_regions import values
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256,PredictionThresholds,classify_score
from backend.app.services.preprocessing import normalize_rgb
from backend.app.services.video_normalization import normalize_video
from backend.training import video_metrics
from scripts.audit_momo_dataset import digest_file,write_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/manifests/sdfvd-multiregion-development-v1/val.csv'))
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--videos',type=Path,default=Path('data/external/sdfvd-v1-release/raw/SDFVD'))
    parser.add_argument('--baseline',type=Path,default=Path('data/processed/sdfvd-baseline-v1/predictions.jsonl'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output directory')
    rows=list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    if any(r['split']!='val' for r in rows):raise ValueError('Only development validation is used')
    grouped=defaultdict(list)
    for row in rows:grouped[row['source_video_id']].append(row)
    baseline={r['id']:r for r in [json.loads(line) for line in args.baseline.read_text(encoding='utf-8').splitlines()]}
    engine=XceptionDetector(device='cpu',threads=4)
    engine.model.to(memory_format=torch.channels_last)
    args.output.mkdir(parents=True)
    config={'checkpoint_sha256':CHECKPOINT_SHA256,'manifest_sha256':digest_file(args.manifest),
        'mode':'reflect_vs_shift_inside','thresholds':{'real_max':.3,'fake_min':.7,'binary':.5},
        'sampling_fps':1,'normalization':'h264_24fps_max720_crf20','face_retention_min':.999,
        'detector_rerun':False,'source':'previously observed SDFVD development validation',
        'training_performed':False,'production_default_changed':False}
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    begin=time.perf_counter();frames=[];videos=[]
    with (args.output/'frames.jsonl').open('x',encoding='utf-8') as log:
        for number,(video_id,items) in enumerate(grouped.items(),1):
            video_begin=time.perf_counter()
            source=(args.videos/items[0]['source_path']).resolve()
            if not source.is_relative_to(args.videos.resolve()) or digest_file(source)!=items[0]['source_sha256']:
                raise ValueError('Source video changed')
            original=baseline[video_id]
            scores=[];errors=[]
            with tempfile.TemporaryDirectory(dir=args.output) as temp:
                path=Path(temp)/'normalized.mp4';normalize_video(source,path)
                targets={int(row['frame_index']):row for row in items}
                capture=cv2.VideoCapture(str(path))
                try:
                    for index in range(max(targets)+1):
                        if not capture.grab():raise ValueError('Normalized video decode failed')
                        if index not in targets:continue
                        ok,bgr=capture.retrieve()
                        if not ok:raise ValueError('Frame retrieval failed')
                        row=targets[index];requested=values(row['crop_xyxy_unclipped']);bbox=values(row['bbox_xywh'])
                        reference,metadata=render_crop(bgr,requested,bbox,mode='reflect')
                        source_png=(args.regions/row['full_path']).resolve()
                        if not source_png.is_relative_to(args.regions.resolve()) or digest_file(source_png)!=row['crop_sha256']:
                            raise ValueError('Parent crop hash changed')
                        with Image.open(source_png) as image:
                            if not np.array_equal(reference,np.asarray(image)):
                                raise ValueError('Reference reconstruction differs from original baseline PNG')
                        item={'source_video_id':video_id,'source_label':int(row['label']),
                            'frame_index':index,'timestamp_seconds':float(row['timestamp_seconds']),
                            'reference_reconstruction_exact':True,'reference_score':float(row['baseline_full_face_frame_score']),
                            'status':'READY','shift_score':None}
                        try:
                            shifted,shift_metadata=render_crop(bgr,requested,bbox,mode='shift_inside')
                            item.update(shift_metadata)
                            changed=not np.array_equal(reference,shifted)
                            item['pixels_changed']=changed
                            if changed:
                                batch=np.stack([normalize_rgb(reference,engine.preprocess_config),normalize_rgb(shifted,engine.preprocess_config)])
                                prediction=engine.predict_batch(batch)
                                np.testing.assert_allclose(prediction[0],item['reference_score'],rtol=1e-4,atol=1e-5)
                                item['reference_score_recomputed']=float(prediction[0])
                                item['shift_score']=float(prediction[1])
                            else:item['shift_score']=item['reference_score']
                            for name,pixels in [('reflect',reference),('shift_inside',shifted)]:
                                relative=Path(name)/video_id.removesuffix('.mp4')/f'f{index:06d}.png'
                                destination=args.output/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                                Image.fromarray(pixels).save(destination)
                                item[name+'_path']=relative.as_posix();item[name+'_sha256']=digest_file(destination)
                            scores.append(item['shift_score'])
                        except CropBoundaryError as exc:
                            item.update(status='REJECTED',reason=str(exc));errors.append(str(exc))
                        frames.append(item);log.write(json.dumps(item)+'\n');log.flush()
                finally:capture.release()
            coverage=len(scores)/original['frames_expected']
            valid=bool(scores) and coverage>=.5
            score=float(np.mean(scores)) if valid else None
            label=classify_score(score,PredictionThresholds())[0] if valid else None
            videos.append({'source_video_id':video_id,'source_label':int(items[0]['label']),
                'reference_score':original['fake_score'],'reference_label':original['label'],
                'shift_score':score,'shift_label':label,'status':'SUCCESS' if valid else 'INSUFFICIENT_DATA',
                'coverage':coverage,'frames_valid':len(scores),'frames_expected':original['frames_expected'],
                'rejected_frame_reasons':errors,'wall_seconds':time.perf_counter()-video_begin})
            print(f'{number}/{len(grouped)} {video_id}: {original["label"]} -> {label}; coverage={coverage:.2f}',flush=True)
    reference_scores=[r['reference_score'] for r in videos]
    source_rows=[{'source_video_id':r['source_video_id'],'label':str(r['source_label'])} for r in videos]
    common=[i for i,r in enumerate(videos) if r['status']=='SUCCESS']
    shifted_metrics=video_metrics([videos[i]['shift_score'] for i in common],[source_rows[i] for i in common])
    reference_common=video_metrics([reference_scores[i] for i in common],[source_rows[i] for i in common])
    summary={'input_videos':len(videos),'input_valid_face_frames':len(frames),
        'reference_reconstructions_exact':sum(r['reference_reconstruction_exact'] for r in frames),
        'changed_frames':sum(r.get('pixels_changed',False) for r in frames),
        'rejected_frames':sum(r['status']=='REJECTED' for r in frames),
        'context_reduced_frames':sum(r.get('context_reduced',False) for r in frames),
        'reference_all':video_metrics(reference_scores,source_rows),
        'reference_common_videos':reference_common,'shift_common_videos':shifted_metrics,
        'shift_status_counts':dict(Counter(r['status'] for r in videos)),
        'decision_counts_by_source':{label:dict(Counter(r['shift_label'] or r['status'] for r in videos if r['source_label']==target)) for target,label in [(0,'REAL'),(1,'FAKE')]},
        'video_label_changes':sum(r['reference_label']!=r['shift_label'] for r in videos),
        'wall_seconds':time.perf_counter()-begin,'training_performed':False,'production_default_changed':False}
    write_csv(args.output/'frames.csv',frames,list(dict.fromkeys(k for r in frames for k in r)))
    write_csv(args.output/'videos.csv',videos,list(videos[0]))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    changed=[r for r in frames if r.get('pixels_changed')][:8]
    sheet=Image.new('RGB',(800,max(1,(len(changed)+1)//2)*230),'white');draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(changed):
        x,y=(i%2)*400,(i//2)*230
        for j,name in enumerate(('reflect','shift_inside')):
            with Image.open(args.output/row[name+'_path']) as image:sheet.paste(image.resize((196,196)),(x+j*200,y))
            draw.text((x+j*200+3,y+198),name,fill='black')
        draw.text((x+3,y+213),f'{row["source_video_id"]} {row["timestamp_seconds"]:.1f}s',fill='black')
    sheet.save(args.output/'preview.jpg',quality=94)
    print(json.dumps({k:v for k,v in summary.items() if k not in {'reference_all','reference_common_videos','shift_common_videos'}},indent=2))


if __name__=='__main__':main()
