"""Export full-face + eye + mouth inputs without scoring regions or training."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.face_regions import RegionError, extract_regions
from scripts.audit_momo_dataset import digest_file, write_csv


def prepare(source, output):
    source = source.resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    manifest = source / 'crops.csv'
    rows = list(csv.DictReader(manifest.open(encoding='utf-8-sig', newline='')))
    paths = set()
    for row in rows:
        relative = Path(row['crop_path'])
        path = (source / relative).resolve()
        if not path.is_relative_to(source) or relative.is_absolute() or '..' in relative.parts or row['crop_path'] in paths:
            raise ValueError('Unsafe or repeated input crop path')
        paths.add(row['crop_path'])
    output.mkdir(parents=True)
    config = {'mode':'experimental_full_eyes_mouth', 'input_manifest_sha256':digest_file(manifest),
              'input_config_sha256':digest_file(source/'config.json'),
              'full_face_size_wh':[256,256], 'eyes_size_wh':[128,64], 'mouth_size_wh':[128,96],
              'minimum_native_short_side':8,'minimum_retained_area':.8,
              'minimum_region_training_status':'Not trained; no region confidence is produced',
              'full_face_changed':False,'reflection_padding_excluded_from_regional_ROIs':True,
              'labels':'Inherited video labels; not verified per-region manipulation labels',
              'training_performed':False,'baseline_scores_recomputed':False}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    records, previews = [], []
    for index, original in enumerate(rows):
        row = dict(original)
        relative = Path(row['crop_path'])
        source_path = source/relative
        if digest_file(source_path) != row['crop_sha256']:
            raise ValueError('Input crop hash changed: '+row['crop_path'])
        with Image.open(source_path) as image:
            if image.mode != 'RGB' or image.size != (256,256):
                raise ValueError('RGB 256x256 crop required')
            rgb = np.asarray(image).copy()
        full_relative = Path('full')/relative
        target = output/full_relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source_path,target)
        row.update(original_crop_path=relative.as_posix(),crop_path=full_relative.as_posix(),
                   full_path=full_relative.as_posix(),eyes_path='',mouth_path='',
                   three_regions_ready=False,region_status='INVALID_LANDMARKS',region_error='',
                   baseline_full_face_frame_score=row.pop('fake_score',''),
                   region_model_scores='',region_training_performed=False)
        metadata = {'model_scores':None}
        try:
            result = extract_regions(rgb,original)
            row.update(three_regions_ready=result['three_regions_ready'],
                       region_status='READY' if result['three_regions_ready'] else 'INCOMPLETE')
            metadata = {k:v for k,v in result.items() if k!='images'}
            for name,image in result['images'].items():
                region_relative = Path(name)/relative
                destination = output/region_relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(image).save(destination)
                row[name+'_path'] = region_relative.as_posix()
                row[name+'_sha256'] = digest_file(destination)
            for name,item in result['regions'].items():
                row[name+'_status'] = item['status']
            video = row['source_video_id']
            if result['three_regions_ready'] and video not in {r['source_video_id'] for r in previews} and len(previews)<18:
                previews.append(row)
        except RegionError as exc:
            row['region_error'] = str(exc)
            metadata['error'] = str(exc)
        metadata_relative = Path('metadata')/relative.with_suffix('.json')
        metadata_path = output/metadata_relative
        metadata_path.parent.mkdir(parents=True,exist_ok=True)
        metadata_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        row['region_metadata_path'] = metadata_relative.as_posix()
        records.append(row)
        if (index+1)%100==0 or index+1==len(rows):
            print(f'{index+1}/{len(rows)} region inputs prepared',flush=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    write_csv(output/'regions.csv',records,fields)
    write_csv(output/'ready.csv',[r for r in records if r['three_regions_ready']],fields)
    write_csv(output/'needs-review.csv',[r for r in records if not r['three_regions_ready']],fields)
    for split in sorted({r['split'] for r in records}):
        if split not in {'train','val','test','external_candidate_holdout'}:
            raise ValueError('Unexpected split')
        write_csv(output/f'{split}.csv',[r for r in records if r['split']==split and r['three_regions_ready']],fields)
    # Each panel shows the unchanged face and actual exported eyes/mouth patches.
    sheet = Image.new('RGB',(900,max(1,(len(previews)+2)//3)*230),'white')
    draw = ImageDraw.Draw(sheet)
    for index,row in enumerate(previews):
        x,y=(index%3)*300,(index//3)*230
        with Image.open(output/row['full_path']) as im: sheet.paste(im.resize((160,160)),(x,y))
        with Image.open(output/row['eyes_path']) as im: sheet.paste(im,(x+165,y+10))
        with Image.open(output/row['mouth_path']) as im: sheet.paste(im,(x+165,y+85))
        draw.text((x+3,y+184),row['source_video_id'],fill='black')
        draw.text((x+3,y+199),f"{row['split']} | t={float(row['timestamp_seconds']):.1f}s",fill='black')
        draw.text((x+3,y+214),'No regional model scores',fill='black')
    sheet.save(output/'preview.jpg',quality=94)
    summary = {'input_crops':len(rows),'three_regions_ready':sum(r['three_regions_ready'] for r in records),
               'status_counts':dict(Counter(r['region_status'] for r in records)),
               'eyes_status_counts':dict(Counter(r.get('eyes_status','INVALID_LANDMARKS') for r in records)),
               'mouth_status_counts':dict(Counter(r.get('mouth_status','INVALID_LANDMARKS') for r in records)),
               'ready_by_split':dict(Counter(r['split'] for r in records if r['three_regions_ready'])),
               'model_scores_produced':False,'training_performed':False,'full_face_changed':False,
               'config':config}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.source,args.output),indent=2))
