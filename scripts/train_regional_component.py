"""Phase one: independent eyes/mouth ablations, repeated seeds, frozen split/cache."""
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.training import load_crop_rows,read_crop,sha256,video_metrics,better_checkpoint,CHECKPOINT_SELECTION
from backend.app.models.regional_video import RegionalVideoHead,REGION_MODES
from backend.app.services.face_regions import extract_regions
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256

def load_inputs(args):
    rows_by_split=load_crop_rows(args.crops)
    if rows_by_split['test']:raise ValueError('No independent test access in development experiment')
    contract=json.loads((args.cache/'contract.json').read_text())
    if contract['manifests']!={s:sha256(args.crops/f'{s}.csv') for s in ('train','val','test')}:
        raise ValueError('Frozen manifests changed')
    if contract['crop_config_sha256']!=sha256(args.crops/'config.json'):
        raise ValueError('Preprocessing config changed')
    if contract['region_code_sha256']!=sha256(ROOT/'backend/app/services/face_regions.py'):
        raise ValueError('ROI definition differs from cached features')
    if contract['pretrained_sha256']!=CHECKPOINT_SHA256:raise ValueError('Unexpected ROI encoder')
    rows=rows_by_split['train']+rows_by_split['val'];chunks=[];quality=[]
    for offset in range(0,len(rows),2):
        selected=rows[offset:offset+2]
        batch=torch.load(args.cache/f'batch-{offset:05d}.pt',map_location='cpu',weights_only=True)
        if batch['paths']!=[r['crop_path'] for r in selected]:raise ValueError('Cache row order changed')
        features=batch['regional']
        if features.shape!=(len(selected),4096) or not torch.isfinite(features).all():raise ValueError('Invalid regional cache')
        chunks.append(features)
        for row in selected:
            read_crop(args.crops,row)
            with Image.open(args.crops/row['crop_path']) as image:result=extract_regions(np.asarray(image).copy(),row)
            if not result['three_regions_ready']:raise ValueError('All regions must remain ready; no dropped frames')
            quality.append({'video':row['source_video_id'],'timestamp':float(row['timestamp_seconds']),
                            'crop_path':row['crop_path'],'roll_degrees':result['head_roll_degrees'],
                            'eyes':result['regions']['eyes'],'mouth':result['regions']['mouth']})
    features=torch.cat(chunks);n=len(rows_by_split['train'])
    mean=features[:n].mean(0);std=features[:n].std(0,unbiased=False).clamp_min(1e-3)
    grouped=defaultdict(list);clips={'train':[],'val':[]}
    for i,row in enumerate(rows):grouped[(row['split'],row['source_video_id'])].append(i)
    for (split,video),indices in sorted(grouped.items()):
        indices.sort(key=lambda i:float(rows[i]['timestamp_seconds']))
        clips[split].append({'video':video,'eyes':features[indices,:2048],'mouth':features[indices,2048:],
                            'times':torch.tensor([float(rows[i]['timestamp_seconds']) for i in indices]),
                            'label':int(rows[indices[0]]['label']),'rows':[rows[i] for i in indices]})
    return clips,mean,std,contract,quality

def metrics(model,clips):
    scores=[];rows=[];model.eval()
    with torch.no_grad():
        for clip in clips:
            score=float(model(clip['eyes'],clip['mouth'],clip['times']).softmax(0)[1])
            scores.extend([score]*len(clip['rows']));rows.extend(clip['rows'])
    return video_metrics(scores,rows)

def verify(args,clips,mean,std,contract):
    run=json.loads((args.output/'run.json').read_text());report=json.loads((args.output/'report.json').read_text())
    assert run['input_contract']==contract
    assert run['model_code_sha256']==sha256(ROOT/'backend/app/models/regional_video.py')
    assert run['training_script_sha256']==sha256(Path(__file__))
    checked=[]
    for key,item in report['experiments'].items():
        path=args.output/item['checkpoint']
        assert sha256(path)==item['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=RegionalVideoHead(mean,std,item['mode']);model.load_state_dict(saved['state_dict'],strict=True)
        torch.testing.assert_close(model.mean,mean,atol=0,rtol=0)
        torch.testing.assert_close(model.std,std,atol=0,rtol=0)
        actual=metrics(model,clips['val']);expected=item['selected_validation']
        assert actual['confusion_matrix']==expected['confusion_matrix']
        np.testing.assert_allclose([p['fake_score'] for p in actual['predictions']],
                                   [p['fake_score'] for p in expected['predictions']],atol=1e-6,rtol=0)
        checked.append(key)
    assert sha256(ROOT/'backend/models/xception_best.pth')==CHECKPOINT_SHA256
    result={'checkpoint_count':len(checked),'experiments':checked,'strict_reload':True,
            'validation_reproduced':True,'normalization_train_only_reproduced':True,
            'frozen_source_and_roi_contract_verified':True,'production_updated':False,
            'calibrated_probability':False}
    (args.output/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('crops','cache','source-run','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--seeds',default='42,43,44')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    seeds=[int(s) for s in args.seeds.split(',')]
    if not args.verify and (args.output.exists() or args.epochs<1):parser.error('Use new output and positive epochs')
    clips,mean,std,contract,quality=load_inputs(args)
    if args.verify:return verify(args,clips,mean,std,contract)
    args.output.mkdir(parents=True)
    start=time.perf_counter()
    old_report=json.loads((args.source_run/'report.json').read_text())
    legacy_path=args.source_run/'regional-best.pt'
    if sha256(legacy_path)!=old_report['regional']['checkpoint_sha256']:raise ValueError('Legacy regional model changed')
    legacy=torch.load(legacy_path,map_location='cpu',weights_only=True)
    if legacy['contract']!=contract:raise ValueError('Legacy checkpoint feature contract differs')
    old=RegionalVideoHead(mean,std,'both')
    old.head.load_state_dict({k:legacy['state_dict']['region_head.'+k] for k in ('weight','bias')},strict=True)
    torch.testing.assert_close(mean,legacy['state_dict']['region_mean'],atol=0,rtol=0)
    torch.testing.assert_close(std,legacy['state_dict']['region_std'],atol=0,rtol=0)
    replay=metrics(old,clips['val'])
    np.testing.assert_allclose([p['fake_score'] for p in replay['predictions']],
        [p['fake_score'] for p in old_report['regional']['selected_validation']['predictions']],atol=1e-6,rtol=0)
    run={'phase':'regional_component_v1','modes':list(REGION_MODES),'seeds':seeds,'epochs_max':args.epochs,
         'input_contract':contract,'counts':{s:{'videos':len(v),'frames':sum(len(c['rows']) for c in v)} for s,v in clips.items()},
         'model_code_sha256':sha256(ROOT/'backend/app/models/regional_video.py'),'training_script_sha256':sha256(Path(__file__)),
         'lr':1e-3,'weight_decay':1e-3,'batch_videos':4,'patience':3,'gradient_clip':1.,
         'initialization':'Matching slice of the same random 4096-input linear head for each seed',
         'shuffle':'Identical epoch orders across modes within seed; generator seed+1000',
         'selection':CHECKPOINT_SELECTION,'stats_fit_on':'train crop features only',
         'no_independent_test_or_calibration':True,'production_updated':False,
         'prior_regional_checkpoint_replayed_in_standalone_module':True}
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    (args.output/'roi-quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    report={'legacy_replay_validation':replay,'experiments':{}}
    counts=Counter(c['label'] for c in clips['train'])
    weights=torch.tensor([1/counts[c['label']] for c in clips['train']]);weights/=weights.sum()
    for seed in seeds:
        torch.manual_seed(seed);shared=nn.Linear(4096,2)
        generator=torch.Generator().manual_seed(seed+1000)
        orders=[torch.randperm(len(clips['train']),generator=generator) for _ in range(args.epochs)]
        for mode in REGION_MODES:
            model=RegionalVideoHead(mean,std,mode);model.initialize_shared(shared.weight,shared.bias)
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
            initial=metrics(model,clips['val']);best_metrics=initial;best_epoch=0;best=copy.deepcopy(model.state_dict());stale=0;history=[]
            for epoch,order in enumerate(orders,1):
                model.train();train_loss=0.
                for offset in range(0,len(order),4):
                    selected=order[offset:offset+4];optimizer.zero_grad()
                    logits=torch.stack([model(clips['train'][i]['eyes'],clips['train'][i]['mouth'],clips['train'][i]['times']) for i in selected.tolist()])
                    labels=torch.tensor([clips['train'][i]['label'] for i in selected.tolist()])
                    terms=F.cross_entropy(logits,labels,reduction='none')*weights[selected]
                    loss=terms.sum()*len(clips['train'])/len(selected)
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();train_loss+=float(terms.detach().sum())
                validation=metrics(model,clips['val']);history.append({'epoch':epoch,'weighted_train_loss':train_loss,'validation':validation})
                if better_checkpoint(validation,best_metrics):
                    best_metrics=validation;best_epoch=epoch;best=copy.deepcopy(model.state_dict());stale=0
                else:stale+=1
                if stale>=3:break
            model.load_state_dict(best,strict=True);selected=metrics(model,clips['val'])
            key=f'{mode}-seed{seed}';path=args.output/(key+'.pt')
            torch.save({'mode':mode,'state_dict':model.state_dict(),'input_contract':contract,'probability_calibrated':False},path)
            report['experiments'][key]={'mode':mode,'seed':seed,'best_epoch':best_epoch,'checkpoint':path.name,
                'checkpoint_sha256':sha256(path),'initial_validation':initial,'selected_validation':selected,
                'selected_train':metrics(model,clips['train']),'history':history}
            (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(f'{key}: epoch={best_epoch}, val accuracy={selected["binary_accuracy"]:.3f}, matrix={selected["confusion_matrix"]}',flush=True)
    report['summary']={}
    for mode in REGION_MODES:
        entries=[e for e in report['experiments'].values() if e['mode']==mode]
        values=[e['selected_validation']['binary_accuracy'] for e in entries]
        report['summary'][mode]={'seed_accuracies':values,'mean_accuracy':float(np.mean(values)),
             'min_accuracy':min(values),'max_accuracy':max(values),'selected_epoch_zero_runs':sum(e['best_epoch']==0 for e in entries)}
    report['wall_seconds']=time.perf_counter()-start
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    verify(args,clips,mean,std,contract)
    print(json.dumps(report['summary'],indent=2))

if __name__=='__main__':main()
