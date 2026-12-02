"""Fine-tune the final full-face convolution and classifier on the agreed development split."""
import argparse
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.region_training import load_development
from backend.training import read_crop,sha256,video_balanced_weights,video_metrics,better_checkpoint,CHECKPOINT_SELECTION,load_crop_rows
from backend.full_face_tail import prefix_features,tail_logits,configure_tail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions',type=Path,default=Path('data/processed/multi-region-sdfvd-v1'))
    parser.add_argument('--manifests',type=Path,default=Path('data/manifests/sdfvd-multiregion-development-v1'))
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--crops',type=Path,help='Optional generic whole-face development crop directory')
    parser.add_argument('--baseline-features',type=Path,help='Verified epoch-zero features cache for --crops')
    args=parser.parse_args()
    if args.output.exists() or args.epochs<1:parser.error('Output must be new; epochs positive')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if args.crops:
        if not args.baseline_features:parser.error('--crops requires --baseline-features')
        crop_rows=load_crop_rows(args.crops)
        config=json.loads((args.crops/'config.json').read_text(encoding='utf-8'))
        p=config['preprocessing']
        if (p['size']!=256 or p['alignment']!='square' or p['margin']!=.2
                or p['mean']!=[.5]*3 or p['std']!=[.5]*3):
            raise ValueError('Generic crop preprocessing differs from verified checkpoint contract')
        if crop_rows['test']:raise ValueError('This development experiment requires an empty test placeholder')
        reference=torch.load(args.baseline_features,map_location='cpu',weights_only=True)
        manifest_hashes={s:sha256(args.crops/f'{s}.csv') for s in ('train','val','test')}
        if reference['manifest_sha256']!=manifest_hashes or reference['pretrained_sha256']!=CHECKPOINT_SHA256:
            raise ValueError('Epoch-zero reference cache does not match model/manifests')
        source=SimpleNamespace(rows=crop_rows['train']+crop_rows['val'])
        datasets={s:SimpleNamespace(rows=crop_rows[s]) for s in ('train','val')}
        args.regions=args.crops;args.manifests=args.crops
    else:
        source,datasets=load_development(args.regions,args.manifests)
    engine=XceptionDetector(device='cpu',threads=4)
    model=engine.model.to(memory_format=torch.channels_last).eval()
    model.requires_grad_(False)
    args.output.mkdir(parents=True);args.cache.mkdir(parents=True,exist_ok=True)
    contract={'checkpoint_sha256':CHECKPOINT_SHA256,'source_manifest_sha256':(
              manifest_hashes if args.crops else sha256(args.regions/'ready.csv')),
              'prefix':'fea_part1/2/3/4 + conv3/bn3/relu','shape':[1536,8,8],
              'torch_version':str(torch.__version__),'dtype':'float32','memory_format':'channels_last'}
    if args.crops:contract['crop_config_sha256']=sha256(args.crops/'config.json')
    cache_contract=args.cache/'contract.json'
    if cache_contract.exists():
        if json.loads(cache_contract.read_text())!=contract:raise ValueError('Prefix cache contract mismatch')
    else:
        if list(args.cache.iterdir()):raise ValueError('Unidentified prefix cache files')
        cache_contract.write_text(json.dumps(contract,indent=2),encoding='utf-8')
    run={'mode':'full_face_conv4_and_head_finetune','seed':42,'epochs_max':args.epochs,
         'batch_size':8,'prefix_batch_size':2,'conv4_lr':1e-5,'head_lr':1e-4,'weight_decay':1e-4,
         'all_batchnorm_stats_and_affine_frozen':True,'augmentation':False,
         'pretrained_sha256':CHECKPOINT_SHA256,'source_region_manifest_sha256':contract['source_manifest_sha256'],
         'split_manifest_sha256':{s:sha256(args.manifests/f'{s}.csv') for s in ('train','val')},
         'counts':{s:{'crops':len(d.rows),'videos':len({r['source_video_id'] for r in d.rows})} for s,d in datasets.items()},
         'selection':CHECKPOINT_SELECTION,'patience':2,
         'crop_policy':'original reflect square margin .2; shift ablation did not improve frozen checkpoint',
         'thresholds':{'real_max':.3,'fake_min':.7,'binary':.5},
         'test_available':False,'production_updated':False,
         'limitations':['SDFVD development validation already observed; not independent final test.',
             'Pair/scene-disjoint split, identity/donor separation unverified.',
             'Weak video labels inherited by frames; no MoMo/FF++ training.']}
    if args.crops:
        run.update(dataset_mode='generic_whole_face_crops',crop_directory=str(args.crops),
                   crop_policy='unchanged square RGB256 cubic crop, reflect padding, margin .2 each side',
                   crop_config_sha256=contract['crop_config_sha256'],
                   reference_features_sha256=sha256(args.baseline_features),
                   limitations=['Custom development data and validation already observed; not independent test.',
                     'Train B 006-012,014-015; validation A 001-005; reserve 013,016-021.',
                     'Source-group/donor-record disjoint subset; cross-role identities not verified.',
                     'Only one source group in validation; 5 pairs do not establish general accuracy.',
                     'REAL labels user-attested; FAKE video labels inherited by frames.'])
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    begin=time.perf_counter()
    for offset in range(0,len(source.rows),2):
        chunk=source.rows[offset:offset+2]
        inputs=[];missing=[]
        for i,row in enumerate(chunk):
            path=args.cache/f'prefix-{offset+i:04d}.npy'
            # Always validate actual source RGB before reusing prefix tensors.
            tensor=read_crop(args.regions,row)
            if not path.exists():inputs.append(tensor);missing.append((path,row))
        if inputs:
            batch=torch.stack(inputs).contiguous(memory_format=torch.channels_last)
            with torch.no_grad():features=prefix_features(model,batch).cpu().numpy()
            if features.shape[1:]!=(1536,8,8) or not np.isfinite(features).all():raise ValueError('Invalid prefix shape')
            for item,(path,_) in zip(features,missing):
                temporary=path.with_suffix('.partial')
                with temporary.open('wb') as stream:np.save(stream,item)
                temporary.replace(path)
        done=min(offset+2,len(source.rows))
        (args.output/'progress.json').write_text(json.dumps({'stage':'prefix_cache','completed':done,'total':len(source.rows)}),encoding='utf-8')
        if done%40==0 or done==len(source.rows):print(f'Full-face prefix {done}/{len(source.rows)}',flush=True)
    cache_seconds=time.perf_counter()-begin
    indexes={r['crop_path']:i for i,r in enumerate(source.rows)}
    def batch_features(rows):
        data=np.stack([np.load(args.cache/f'prefix-{indexes[r["crop_path"]]:04d}.npy',allow_pickle=False) for r in rows])
        return torch.from_numpy(data).contiguous(memory_format=torch.channels_last)
    def evaluate(rows):
        model.eval();scores=[]
        with torch.no_grad():
            for offset in range(0,len(rows),8):
                logits=tail_logits(model,batch_features(rows[offset:offset+8]))
                scores.extend(torch.softmax(logits,1)[:,1].tolist())
        return video_metrics(scores,rows),scores
    train_rows=datasets['train'].rows;val_rows=datasets['val'].rows
    baseline,baseline_scores=evaluate(val_rows)
    if args.crops:
        if reference['features']['val'].shape!=(len(val_rows),2048):raise ValueError('Invalid reference shape')
        with torch.no_grad():expected=torch.softmax(model.last_linear(reference['features']['val']),1)[:,1].tolist()
    else:expected=[float(r['baseline_full_face_frame_score']) for r in val_rows]
    np.testing.assert_allclose(baseline_scores,expected,rtol=1e-4,atol=1e-5)
    params=configure_tail(model)
    optimizer=torch.optim.AdamW(params,weight_decay=1e-4)
    weights=video_balanced_weights(train_rows)
    targets=torch.tensor([int(r['label']) for r in train_rows])
    better_checkpoint(baseline,baseline)
    best_metrics=baseline;best_epoch=0;stale=0;history=[]
    # Store only parameters that may change; all other tensors stay frozen.
    trainable={name for name,p in model.named_parameters() if p.requires_grad}
    best={k:v.detach().clone() for k,v in model.state_dict().items() if k in trainable}
    for epoch in range(1,args.epochs+1):
        model.eval()  # keep all BN state frozen; gradients on conv4/head remain enabled
        order=torch.randperm(len(train_rows));epoch_loss=0.
        for offset in range(0,len(order),8):
            selected=order[offset:offset+8]
            rows=[train_rows[i] for i in selected.tolist()]
            optimizer.zero_grad()
            logits=tail_logits(model,batch_features(rows))
            terms=F.cross_entropy(logits,targets[selected],reduction='none')*weights[selected]
            loss=terms.sum()*len(train_rows)/len(selected)
            loss.backward();optimizer.step()
            epoch_loss+=float(terms.detach().sum())
        validation,_=evaluate(val_rows)
        item={'epoch':epoch,'weighted_train_loss':epoch_loss,'validation':validation}
        history.append(item)
        print(f'Epoch {epoch}: val video loss={validation["video_log_loss"]:.6f}, binary={validation["binary_accuracy"]:.4f}',flush=True)
        (args.output/'progress.json').write_text(json.dumps({'stage':'training','epoch':epoch,'maximum':args.epochs}),encoding='utf-8')
        if better_checkpoint(validation,best_metrics):
            best_metrics=validation;best_epoch=epoch;stale=0
            best={k:v.detach().clone() for k,v in model.state_dict().items() if k in trainable}
        else:stale+=1
        if stale>=2:break
    state=model.state_dict();state.update(best);model.load_state_dict(state,strict=True)
    selected_validation,_=evaluate(val_rows)
    selected_train,_=evaluate(train_rows)
    checkpoint=args.output/'full_face_tail_best.pth'
    torch.save({'backbone.'+k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint)
    model.load_state_dict({k.removeprefix('backbone.'):v for k,v in torch.load(checkpoint,map_location='cpu',weights_only=True).items()},strict=True)
    # Check saved full-network forward versus cached prefix on one validation sample.
    row=val_rows[0];rgb=read_crop(args.regions,row)[None].contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        full=torch.softmax(model(rgb)[0],1)
        cached=torch.softmax(tail_logits(model,batch_features([row])),1)
    torch.testing.assert_close(full,cached,atol=1e-5,rtol=1e-4)
    report={'best_epoch':best_epoch,'history':history,'baseline_validation':baseline,
        'selected_validation':selected_validation,'selected_train':selected_train,
        'prefix_seconds':cache_seconds,'wall_seconds':time.perf_counter()-begin,
        'checkpoint_sha256':sha256(checkpoint),'checkpoint_bytes':checkpoint.stat().st_size,
        'checkpoint_strict_reload':True,'full_vs_cached_max_abs_difference':float((full-cached).abs().max()),
        'test_evaluated':False,'production_updated':False}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output/'progress.json').write_text(json.dumps({'stage':'complete','best_epoch':best_epoch,'epochs_run':len(history)}),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'history','selected_train','selected_validation','baseline_validation'}},indent=2),flush=True)


if __name__=='__main__':main()
