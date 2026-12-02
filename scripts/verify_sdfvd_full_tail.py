"""Verify partial-backbone updates and reproduce full-face validation metrics."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector
from backend.region_training import load_development
from backend.training import sha256,read_crop,video_metrics,load_crop_rows
from backend.full_face_tail import tail_logits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--manifests',type=Path,default=Path('data/manifests/sdfvd-multiregion-development-v1'))
    parser.add_argument('--crops',type=Path,help='Generic whole-face development crop directory')
    args=parser.parse_args()
    report=json.loads((args.run/'report.json').read_text());run=json.loads((args.run/'run.json').read_text())
    if args.crops:
        if run.get('dataset_mode')!='generic_whole_face_crops':raise ValueError('Run is not generic whole-face mode')
        args.regions=args.crops;args.manifests=args.crops
    checkpoint=args.run/'full_face_tail_best.pth'
    if sha256(checkpoint)!=report['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    for split,digest in run['split_manifest_sha256'].items():
        if sha256(args.manifests/f'{split}.csv')!=digest:raise ValueError('Split changed')
    if args.crops:
        if sha256(args.crops/'config.json')!=run['crop_config_sha256']:raise ValueError('Crop configuration changed')
        manifests={s:sha256(args.crops/f'{s}.csv') for s in ('train','val','test')}
        if manifests!=run['source_region_manifest_sha256']:raise ValueError('Source manifests changed')
        contract=json.loads((args.cache/'contract.json').read_text())
        if contract['source_manifest_sha256']!=manifests or contract['checkpoint_sha256']!=run['pretrained_sha256']:
            raise ValueError('Prefix cache contract changed')
        if contract['crop_config_sha256']!=run['crop_config_sha256']:raise ValueError('Cache crop config differs')
        split_rows=load_crop_rows(args.crops)
        if split_rows['test']:raise ValueError('Unexpected test data')
        source=SimpleNamespace(rows=split_rows['train']+split_rows['val'])
        datasets={s:SimpleNamespace(rows=split_rows[s]) for s in ('train','val')}
    else:
        if sha256(args.regions/'ready.csv')!=run['source_region_manifest_sha256']:
            raise ValueError('Source manifest changed')
        source,datasets=load_development(args.regions,args.manifests)
    model=XceptionDetector(device='cpu',threads=4).model.to(memory_format=torch.channels_last).eval()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    original=model.state_dict();changed=[]
    if set(saved)!={'backbone.'+k for k in original}:raise ValueError('State keys differ')
    for key,value in original.items():
        if not torch.equal(value,saved['backbone.'+key]):
            changed.append(key)
            if not key.startswith(('conv4.','last_linear.')):raise ValueError('Frozen model tensor changed: '+key)
    model.load_state_dict({k.removeprefix('backbone.'):v for k,v in saved.items()},strict=True)
    indexes={r['crop_path']:i for i,r in enumerate(source.rows)}
    rows=datasets['val'].rows;scores=[]
    with torch.no_grad():
        for offset in range(0,len(rows),8):
            selected=rows[offset:offset+8]
            batch=torch.from_numpy(np.stack([np.load(args.cache/f'prefix-{indexes[r["crop_path"]]:04d}.npy',allow_pickle=False) for r in selected])).contiguous(memory_format=torch.channels_last)
            scores.extend(torch.softmax(tail_logits(model,batch),1)[:,1].tolist())
        row=rows[0]
        full=torch.softmax(model(read_crop(args.regions,row)[None].contiguous(memory_format=torch.channels_last))[0],1)[0,1].item()
    metrics=video_metrics(scores,rows)
    if metrics['confusion_matrix']!=report['selected_validation']['confusion_matrix']:
        raise ValueError('Metrics differ from saved report')
    np.testing.assert_allclose(metrics['video_log_loss'],report['selected_validation']['video_log_loss'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(full,scores[0],atol=1e-5,rtol=1e-4)
    result={'changed_tensor_names':changed,'frozen_prefix_and_all_BatchNorm_tensors_unchanged':True,
        'checkpoint_strict_reload':True,'validation_metrics_reproduced':True,
        'full_forward_vs_cached_prefix_score_abs_difference':abs(full-scores[0]),
        'test_evaluated':False,'production_updated':False}
    (args.run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
