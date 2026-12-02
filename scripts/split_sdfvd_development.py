"""Explicitly repurpose SDFVD as development data; group pairs and repeated scene images."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_momo_dataset import Groups, digest_file, write_csv


def signature(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    dct=cv2.dct(cv2.resize(gray,(32,32)).astype(np.float32))[:8,:8].flatten()[1:]
    phash=sum(int(v>np.median(dct))<<i for i,v in enumerate(dct))
    small=cv2.resize(gray,(9,8))
    dhash=sum(int(v)<<i for i,v in enumerate((small[:,1:]>small[:,:-1]).flatten()))
    color=np.mean(frame,axis=(0,1))/255.
    return phash,dhash,color.tolist()


def signatures(path):
    capture=cv2.VideoCapture(str(path))
    result=[]
    try:
        count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in (0,count//2,max(0,count-1)):
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame=capture.read()
            if not ok: raise ValueError('Cannot read scene-check frame')
            result.append(signature(frame))
    finally: capture.release()
    return result


def assign_groups(rows, edges=(), seed=42):
    groups=Groups()
    pairs=sorted({r['candidate_pair_id'] for r in rows})
    for pair in pairs: groups.find(pair)
    for left,right in edges: groups.join(left,right)
    exact=defaultdict(list)
    for row in rows:
        for field in ('crop_sha256','eyes_sha256','mouth_sha256'):
            exact[(field,row[field])].append(row['candidate_pair_id'])
    for members in exact.values():
        for member in members[1:]:groups.join(members[0],member)
    roots=sorted({groups.find(pair) for pair in pairs})
    if len(roots)<5: raise ValueError('Too few independent scene groups to form development validation')
    random.Random(seed).shuffle(roots)
    validation=set(roots[:max(1,round(.2*len(roots)))])
    for row in rows:
        row['original_split']=row['split']
        row['original_group_id']=row['group_id']
        row['group_id']='sdfvd_scene:'+groups.find(row['candidate_pair_id'])
        row['split']='val' if groups.find(row['candidate_pair_id']) in validation else 'train'
        row['label']=str(row['source_label'])
        row['class_name']='FAKE' if row['label']=='1' else 'REAL'
        row['training_allowed']=row['split']=='train'
        row['grouping_level']='pair_and_near_duplicate_scene_not_verified_identity'
    assert_disjoint(rows)
    return rows


def assert_disjoint(rows):
    seen={}
    for row in rows:
        for field in ('group_id','candidate_pair_id','source_video_id','crop_sha256','eyes_sha256','mouth_sha256'):
            key=(field,row[field])
            if key in seen and seen[key]!=row['split']:
                raise ValueError('Development split leakage: '+field)
            seen[key]=row['split']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--videos',type=Path,default=Path('data/external/sdfvd-v1-release/raw/SDFVD'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Use a new output directory')
    rows=list(csv.DictReader((args.regions/'ready.csv').open(encoding='utf-8-sig')))
    real={r['candidate_pair_id']:r for r in rows if r['source_label']=='0'}
    if len(real)!=53 or len({r['source_video_id'] for r in rows})!=106:
        raise ValueError('Expected 53 original/forged filename families')
    fingerprints={}
    for pair,row in real.items():
        path=(args.videos/row['source_path']).resolve()
        if not path.is_relative_to(args.videos.resolve()) or digest_file(path)!=row['source_sha256']:
            raise ValueError('Source video changed')
        fingerprints[pair]=signatures(path)
    evidence=[]
    pairs=sorted(fingerprints)
    for i,left in enumerate(pairs):
        for right in pairs[i+1:]:
            for a in fingerprints[left]:
                for b in fingerprints[right]:
                    p=(a[0]^b[0]).bit_count();d=(a[1]^b[1]).bit_count()
                    color=float(np.mean(np.abs(np.array(a[2])-b[2])))
                    if p<=6 and d<=6 and color<=.05:
                        evidence.append({'left':left,'right':right,'phash_distance':p,'dhash_distance':d,'mean_color_difference':color})
            # Multiple matching frames produce one union; evidence retains all matches.
    assign_groups(rows,[(e['left'],e['right']) for e in evidence])
    args.output.mkdir(parents=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    for split in ('train','val'):
        write_csv(args.output/f'{split}.csv',[r for r in rows if r['split']==split],fields)
    write_csv(args.output/'all.csv',rows,fields)
    summary={'purpose':'SDFVD repurposed for training/development by explicit user instruction',
        'seed':42,'input_manifest_sha256':digest_file(args.regions/'ready.csv'),
        'prior_baseline_observed':True,'independent_final_test_available':False,
        'near_duplicate_scene_edges':evidence,
        'scene_signature_rule':{'frames':'first/middle/last of original videos','phash_max_hamming':6,'dhash_max_hamming':6,'max_mean_color_difference':.05},
        'splits':{s:{'crops':sum(r['split']==s for r in rows),
            'videos':len({r['source_video_id'] for r in rows if r['split']==s}),
            'groups':len({r['group_id'] for r in rows if r['split']==s}),
            'video_labels':dict(Counter(label for _,label in {(r['source_video_id'],r['class_name']) for r in rows if r['split']==s}))}
            for s in ('train','val')},
        'limitations':['Pairs follow matching filename numbers and previously inspected first-frame scene correspondence.',
            'Scene pHash/dHash checks are conservative heuristics; they do not prove near-duplicate absence.',
            'Person identities and face donor reuse are not verified; validation is pair/scene-disjoint only.',
            'All SDFVD baseline scores already observed; validation is development evidence, not final independent accuracy.',
            'No MoMo/FF++ media added to training.']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
