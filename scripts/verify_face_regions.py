"""Verify regional artifacts and show that an untrained fusion starts at baseline."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.multi_region_data import RegionDataset
from backend.app.models.multi_region import MultiRegionXception
from backend.app.services.deepfake_detector import XceptionDetector
from scripts.audit_momo_dataset import digest_file


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--regions',type=Path,required=True)
    parser.add_argument('--check-model',action='store_true')
    args=parser.parse_args()
    config=json.loads((args.regions/'config.json').read_text())
    if config['input_manifest_sha256']!=digest_file(args.source/'crops.csv'):
        raise ValueError('Parent manifest changed')
    source={r['crop_path']:r for r in csv.DictReader((args.source/'crops.csv').open(encoding='utf-8-sig'))}
    dataset=RegionDataset(args.regions,allow_holdout=True)
    checked=0
    for index,row in enumerate(dataset.rows):
        original=source[row['original_crop_path']]
        for key in ('split','source_video_id','group_id','crop_sha256'):
            if row[key]!=original[key]:
                raise ValueError('Source split/group/full-face hash changed')
        item=dataset[index]
        if item['label']!=int(original.get('label',original.get('source_label'))):
            raise ValueError('Source label changed')
        metadata=json.loads((args.regions/row['region_metadata_path']).read_text())
        if metadata['model_scores'] is not None:
            raise ValueError('Untrained region score was fabricated')
        real=metadata['real_pixel_bounds_on_face']
        for region in metadata['regions'].values():
            box=region['used_xyxy_on_face']
            if not (real[0]<=box[0]<box[2]<=real[2] and real[1]<=box[1]<box[3]<=real[3]):
                raise ValueError('A region includes recorded reflection padding')
        checked+=1
    result={'ready_triplets_verified':checked,'source_full_image_bytes_unchanged':True,
            'split_group_and_labels_preserved':True,'regional_png_hashes_shapes_verified':True,
            'regional_bounds_exclude_reflection_padding':True,'training_performed':False,
            'regional_scores_produced':False}
    if args.check_model and len(dataset):
        item=dataset[0]
        engine=XceptionDetector()
        expected=engine.predict_batch(item['full'].numpy()[None])[0]
        model=MultiRegionXception(engine.model).eval()
        with torch.no_grad():
            logits=model(item['full'][None],item['eyes'][None],item['mouth'][None])
            actual=torch.softmax(logits,1)[0,1].item()
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
        result['initial_fusion_vs_baseline_abs_difference']=abs(actual-float(expected))
        result['region_weights_initially_zero']=True
        result['quality_improvement_claimed']=False
    (args.regions/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
