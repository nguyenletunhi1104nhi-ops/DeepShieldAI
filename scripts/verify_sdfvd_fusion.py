"""Verify trained fusion weights, frozen backbone and development metrics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.app.models.multi_region import MultiRegionXception
from backend.region_training import load_development,cached_features
from backend.training import sha256,video_metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--manifests',type=Path,default=Path('data/manifests/sdfvd-multiregion-development-v1'))
    args=parser.parse_args()
    run=json.loads((args.run/'run.json').read_text())
    report=json.loads((args.run/'report.json').read_text())
    for split,digest in run['split_manifest_sha256'].items():
        if sha256(args.manifests/f'{split}.csv')!=digest:raise ValueError('Development split changed')
    if (sha256(args.regions/'ready.csv')!=run['source_region_manifest_sha256'] or
        sha256(args.regions/'config.json')!=run['region_config_sha256'] or
        sha256(args.manifests/'decision.json')!=run['source_decision_sha256']):
        raise ValueError('Source configuration changed')
    checkpoint=args.run/'multiregion_best.pth'
    if sha256(checkpoint)!=report['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    source,datasets=load_development(args.regions,args.manifests)
    engine=XceptionDetector(device='cpu',threads=4)
    model=MultiRegionXception(engine.model).eval()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    for key,value in model.backbone.state_dict().items():
        if not torch.equal(value,saved['backbone.'+key]):raise ValueError('Frozen backbone changed: '+key)
    model.load_state_dict(saved,strict=True)
    contract=json.loads((args.cache/'contract.json').read_text())
    if contract['checkpoint_sha256']!=CHECKPOINT_SHA256 or contract['source_region_manifest_sha256']!=run['source_region_manifest_sha256']:
        raise ValueError('Cache does not belong to this run')
    features=cached_features(model.backbone,source,args.cache,contract,run['batch_size'])
    indexes={r['crop_path']:i for i,r in enumerate(source.rows)}
    for split,dataset in datasets.items():
        selected=features[[indexes[r['crop_path']] for r in dataset.rows]]
        with torch.no_grad():scores=torch.softmax(model.fusion(selected),1)[:,1].numpy()
        metrics=video_metrics(scores,dataset.rows)
        expected=report['multi_region']['selected_'+('validation' if split=='val' else 'train')]
        if metrics['confusion_matrix']!=expected['confusion_matrix']:
            raise ValueError('Saved model confusion matrix differs from report')
        np.testing.assert_allclose(metrics['video_log_loss'],expected['video_log_loss'],atol=1e-8,rtol=0)
    sample=datasets['val'][0]
    feature_index=indexes[datasets['val'].rows[0]['crop_path']]
    with torch.no_grad():
        actual=torch.softmax(model(sample['full'][None],sample['eyes'][None],sample['mouth'][None]),1)
        expected=torch.softmax(model.fusion(features[feature_index:feature_index+1]),1)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
    result={'frozen_backbone_tensors_unchanged':True,'checkpoint_strict_reload':True,
        'split_and_region_manifest_hashes_match':True,'train_and_val_metrics_reproduced':True,
        'full_three_branch_vs_cache_max_abs_difference':float((actual-expected).abs().max()),
        'nonzero_eyes_weights':bool(model.fusion.weight[:,2048:4096].detach().abs().sum()>0),
        'nonzero_mouth_weights':bool(model.fusion.weight[:,4096:].detach().abs().sum()>0),
        'independent_test_evaluated':False,'production_updated':False}
    (args.run/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
