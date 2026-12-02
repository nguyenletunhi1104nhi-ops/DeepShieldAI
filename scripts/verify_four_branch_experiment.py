"""Rebuild cached video inputs and independently replay experimental checkpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.training import load_crop_rows,read_crop,sha256,video_metrics
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.app.services.face_regions import extract_regions
from backend.app.models.four_branch import FourBranchVideo,MODES
from scripts.train_four_branch_experiment import fft_map

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('crops','full-features','cache','run'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    run=json.loads((args.run/'run.json').read_text());reports=json.loads((args.run/'report.json').read_text())
    contract=json.loads((args.cache/'contract.json').read_text())
    assert run['contract']==contract
    split_rows=load_crop_rows(args.crops)
    assert not split_rows['test']
    assert {s:sha256(args.crops/f'{s}.csv') for s in ('train','val','test')}==contract['manifests']
    assert sha256(args.full_features)==contract['full_cache_sha256']
    assert sha256(args.crops/'config.json')==contract['crop_config_sha256']
    assert sha256(ROOT/'scripts/train_four_branch_experiment.py')==contract['experiment_code_sha256']
    assert sha256(ROOT/'backend/app/services/face_regions.py')==contract['region_code_sha256']
    reference=torch.load(args.full_features,map_location='cpu',weights_only=True)
    rows=split_rows['train']+split_rows['val']
    full=torch.cat([reference['features'][s] for s in ('train','val')])
    regions=[];spectra=[]
    for offset in range(0,len(rows),2):
        chosen=rows[offset:offset+2]
        batch=torch.load(args.cache/f'batch-{offset:05d}.pt',map_location='cpu',weights_only=True)
        assert batch['paths']==[r['crop_path'] for r in chosen]
        for j,row in enumerate(chosen):
            read_crop(args.crops,row)
            with Image.open(args.crops/row['crop_path']) as image:rgb=np.asarray(image).copy()
            torch.testing.assert_close(batch['frequency'][j],torch.from_numpy(fft_map(rgb)[None]),atol=0,rtol=0)
        regions.append(batch['regional']);spectra.append(batch['frequency'])
    regions=torch.cat(regions);spectra=torch.cat(spectra)
    count=len(split_rows['train'])
    stats=[full[:count].mean(0),full[:count].std(0,unbiased=False).clamp_min(1e-3),
           regions[:count].mean(0),regions[:count].std(0,unbiased=False).clamp_min(1e-3)]
    engine=XceptionDetector(device='cpu',threads=4)
    engine.model.to(memory_format=torch.channels_last).eval()
    # Re-extract a regional sample through the actual frozen network.
    with Image.open(args.crops/rows[0]['crop_path']) as image:roi=extract_regions(np.asarray(image).copy(),rows[0])
    actual=[]
    with torch.inference_mode():
        for name in ('eyes','mouth'):
            pixels=roi['images'][name].astype(np.float32)/255
            tensor=torch.from_numpy(((pixels-.5)/.5).transpose(2,0,1))[None].contiguous(memory_format=torch.channels_last)
            actual.append(F.adaptive_avg_pool2d(F.relu(engine.model.features(tensor)),1).flatten(1))
    actual=torch.cat(actual,1)[0]
    torch.testing.assert_close(actual,regions[0],atol=1e-4,rtol=1e-4)
    grouped=defaultdict(list)
    for i,row in enumerate(rows):
        if row['split']=='val':grouped[row['source_video_id']].append(i)
    clips=[]
    for video,indices in sorted(grouped.items()):
        indices.sort(key=lambda i:float(rows[i]['timestamp_seconds']))
        clips.append({'full':full[indices],'regional':regions[indices],'frequency':spectra[indices],
                      'times':torch.tensor([float(rows[i]['timestamp_seconds']) for i in indices]),
                      'rows':[rows[i] for i in indices]})
    replay={}
    for mode in MODES:
        path=args.run/f'{mode}-best.pt'
        assert sha256(path)==reports[mode]['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['mode']==mode and saved['contract']==contract
        model=FourBranchVideo(engine.model.last_linear,*stats)
        model.load_state_dict(saved['state_dict'],strict=True);model.eval()
        for name,value in zip(('full_mean','full_std','region_mean','region_std'),stats):
            torch.testing.assert_close(getattr(model,name),value,atol=0,rtol=0)
        scores=[];metadata=[]
        with torch.inference_mode():
            for clip in clips:
                p=float(torch.softmax(model(clip,mode),0)[1])
                scores.extend([p]*len(clip['rows']));metadata.extend(clip['rows'])
        metrics=video_metrics(scores,metadata)
        expected=reports[mode]['selected_validation']
        assert metrics['confusion_matrix']==expected['confusion_matrix']
        np.testing.assert_allclose([p['fake_score'] for p in metrics['predictions']],
                                   [p['fake_score'] for p in expected['predictions']],atol=1e-6,rtol=0)
        replay[mode]={'strict_reload':True,'validation_reproduced':True,'stats_train_only_reproduced':True}
    result={'modes':replay,'actual_source_crops_verified':len(rows),'fft_maps_reproduced':len(rows),
            'regional_full_network_sample_checked':True,
            'regional_sample_max_difference':float((actual-regions[0]).abs().max()),
            'production_checkpoint_sha256':sha256(ROOT/'backend/models/xception_best.pth'),
            'probability_calibrated':False,'independent_test_evaluated':False,'production_updated':False}
    assert result['production_checkpoint_sha256']==CHECKPOINT_SHA256
    (args.run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
