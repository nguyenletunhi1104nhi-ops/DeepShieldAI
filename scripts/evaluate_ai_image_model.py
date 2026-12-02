"""Diagnostic AI-image benchmark on the observed 100-image legacy source; never train."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.ai_image_detector import AIImageDetector,ai_label,VERSION
from backend.app.services.image_processor import decode_image_rgb
from backend.training import sha256

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/raw');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=1)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output folder')
    if args.batch_size<1:parser.error('Batch size must be positive')
    # Load before creating results; missing weights must not produce a fake benchmark.
    detector=AIImageDetector()
    rows=list(csv.DictReader((args.data/'metadata_images.csv').open(encoding='utf-8-sig')))
    args.output.mkdir(parents=True);start=time.perf_counter();predictions=[]
    for offset in range(0,len(rows),args.batch_size):
        selected=rows[offset:offset+args.batch_size];images=[]
        for row in selected:
            path=(args.data/row['path']).resolve()
            if not path.is_relative_to(args.data.resolve()) or sha256(path)!=row['sha256']:raise ValueError('Image content/path changed')
            images.append(decode_image_rgb(path))
        scores=detector.predict_rgb_batch(images)
        for row,score in zip(selected,scores,strict=True):
            predictions.append({'id':row['id'],'source_label':int(row['label']),
                'ai_score':float(score),'binary_ai':int(score>=.5),'label':ai_label(float(score)),
                'source_sha256':row['sha256'],'model_version':VERSION})
        (args.output/'predictions.json').write_text(json.dumps(predictions,indent=2),encoding='utf-8')
        print(f'AI-image benchmark {len(predictions)}/{len(rows)}',flush=True)
    matrix={'tn':0,'fp':0,'fn':0,'tp':0}
    for row in predictions:matrix[{(0,0):'tn',(0,1):'fp',(1,0):'fn',(1,1):'tp'}[(row['source_label'],row['binary_ai'])]]+=1
    summary={'model_version':VERSION,'total':len(rows),'confusion_matrix':matrix,
             'binary_accuracy':(matrix['tn']+matrix['tp'])/len(rows),
             'uncertain':sum(r['label']=='UNCERTAIN' for r in predictions),'wall_seconds':time.perf_counter()-start,
             'scope':'Observed legacy 50 REAL/50 StyleGAN images; not an independent test',
             'limitations':['Source labels inherited; rights/source verification incomplete.',
                            'Training-data overlap with external model unknown.','Does not establish accuracy on diffusion/screenshots/new generators.'],
             'training_performed':False,'threshold_tuning':False,'probability_calibrated':False}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
