"""Train a frozen-Xception fusion head on the agreed SDFVD development split."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.app.models.multi_region import MultiRegionXception
from backend.region_training import load_development,cached_features
from backend.training import fit_head,sha256,CHECKPOINT_SELECTION


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--manifests',type=Path,default=Path('data/manifests/sdfvd-multiregion-development-v1'))
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--channels-last',action='store_true')
    args=parser.parse_args()
    if args.output.exists() or min(args.epochs,args.patience,args.batch_size)<1 or not 0<args.lr<1:
        parser.error('Output must be new and training arguments valid')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    source,datasets=load_development(args.regions,args.manifests)
    engine=XceptionDetector(device='cpu',threads=4)
    model=MultiRegionXception(engine.model,freeze_backbone=True).eval()
    if args.channels_last:model.to(memory_format=torch.channels_last)
    control_head=copy.deepcopy(model.backbone.last_linear)
    args.output.mkdir(parents=True)
    run={'mode':'frozen_shared_Xception_full_eyes_mouth_linear_fusion','seed':42,
         'device':'cpu','torch_version':str(torch.__version__),'backbone_trainable':False,
         'memory_format':'channels_last' if args.channels_last else 'contiguous',
         'epochs':args.epochs,'learning_rate':args.lr,'patience':args.patience,'batch_size':args.batch_size,
         'pretrained_sha256':CHECKPOINT_SHA256,
         'source_region_manifest_sha256':sha256(args.regions/'ready.csv'),
         'region_config_sha256':sha256(args.regions/'config.json'),
         'split_manifest_sha256':{s:sha256(args.manifests/f'{s}.csv') for s in ('train','val')},
         'source_decision_sha256':sha256(args.manifests/'decision.json'),
         'counts':{s:{'crops':len(d.rows),'videos':len({r['source_video_id'] for r in d.rows}),
                      'groups':len({r['group_id'] for r in d.rows})} for s,d in datasets.items()},
         'test_split_available':False,'prior_SDFVD_baseline_observed':True,
         'selection':CHECKPOINT_SELECTION,
         'loss':'class-balanced and source-video-balanced cross entropy',
         'thresholds':{'real_max':.3,'fake_min':.7,'binary':.5},
         'production_updated':False,
         'limitations':['SDFVD is now development data, not an independent final benchmark.',
             'Split is pair/scene-disjoint; person identities and donor reuse are unverified.',
             'Video-level source labels are weak labels for individual frames and regions.',
             'No MoMo/FF++ training; only fusion and comparator linear heads are updated.']}
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    contract={'source_region_manifest_sha256':run['source_region_manifest_sha256'],
              'region_config_sha256':run['region_config_sha256'],'checkpoint_sha256':CHECKPOINT_SHA256,
              'torch_version':str(torch.__version__),'batch_size':args.batch_size,
              'feature_order':['full','eyes','mouth'],'per_region_features':2048,'dtype':'float32',
              'normalization':'RGB/255 then (x-.5)/.5; ReLU + adaptive average pooling'}
    begin=time.perf_counter()
    def progress(done,total):
        (args.output/'progress.json').write_text(json.dumps({'stage':'feature_extraction','completed':done,'total':total,
            'elapsed_seconds':round(time.perf_counter()-begin,2)}),encoding='utf-8')
        if done%20==0 or done==total:print(f'Features full+eyes+mouth {done}/{total}',flush=True)
    features=cached_features(model.backbone,source,args.cache,contract,args.batch_size,progress,args.channels_last)
    feature_seconds=time.perf_counter()-begin
    indexes={row['crop_path']:i for i,row in enumerate(source.rows)}
    selected={s:features[[indexes[r['crop_path']] for r in d.rows]].clone() for s,d in datasets.items()}
    with torch.no_grad():
        initial=torch.softmax(model.fusion(features),1)[:,1].numpy()
    expected=np.array([float(r['baseline_full_face_frame_score']) for r in source.rows])
    np.testing.assert_allclose(initial,expected,rtol=1e-4,atol=1e-5)
    print('Feature cache verified against stored original baseline scores',flush=True)
    full_report=fit_head(control_head,selected['train'][:,:2048],datasets['train'].rows,
        selected['val'][:,:2048],datasets['val'].rows,args.epochs,args.lr,args.patience)
    print(f'Full-only comparator: best epoch {full_report["best_epoch"]}',flush=True)
    fusion_report=fit_head(model.fusion,selected['train'],datasets['train'].rows,
        selected['val'],datasets['val'].rows,args.epochs,args.lr,args.patience)
    checkpoint=args.output/'multiregion_best.pth'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint)
    torch.save({k:v.detach().cpu() for k,v in control_head.state_dict().items()},args.output/'full_only_comparator_head.pth')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    regional_norms={name:float(model.fusion.weight[:,i*2048:(i+1)*2048].detach().norm())
                    for i,name in enumerate(('full','eyes','mouth'))}
    report={'full_only_control':full_report,'multi_region':fusion_report,
            'fusion_branch_weight_norms':regional_norms,'feature_seconds':round(feature_seconds,3),
            'wall_seconds':round(time.perf_counter()-begin,3),
            'initial_fusion_vs_stored_baseline_max_abs_difference':float(np.max(abs(initial-expected))),
            'checkpoint_sha256':sha256(checkpoint),'checkpoint_bytes':checkpoint.stat().st_size,
            'checkpoint_strict_reload':True,'test_evaluated':False,'production_updated':False}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output/'progress.json').write_text(json.dumps({'stage':'complete','completed':len(source),'total':len(source)}),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'multi_region','full_only_control'}},indent=2),flush=True)
    print('Fusion selected validation:',json.dumps(fusion_report['selected_validation']),flush=True)


if __name__=='__main__':main()
