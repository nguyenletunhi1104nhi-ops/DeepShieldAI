"""Develop global/frequency/temporal components separately, with matched fixed seeds."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.models.component_heads import ComponentVideoHead,VARIANTS
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.training import video_metrics,better_checkpoint,sha256,CHECKPOINT_SELECTION
from scripts.train_four_branch_experiment import prepare

def evaluate(model,clips,reverse=False):
    scores=[];rows=[];model.eval()
    with torch.no_grad():
        for clip in clips:
            inputs={**clip,'full':clip['full'].flip(0)} if reverse else clip
            score=float(model(inputs).softmax(0)[1])
            scores.extend([score]*len(clip['rows']));rows.extend(clip['rows'])
    return video_metrics(scores,rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('crops','full-features','cache','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=5);parser.add_argument('--seeds',default='42,43,44')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    if not args.verify:
        if args.output.exists() or args.epochs<1:parser.error('Use a new output and positive epochs')
        args.output.mkdir(parents=True)
    engine=XceptionDetector(device='cpu',threads=4)
    engine.model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    # Reuse the already verified cache. No encoder retraining or changed crop definition.
    if args.verify:
        previous_progress=(args.output/'progress.json').read_text()
    clips,stats,contract=prepare(args,engine)
    if args.verify:
        (args.output/'progress.json').write_text(previous_progress)
        run=json.loads((args.output/'run.json').read_text());report=json.loads((args.output/'report.json').read_text())
        assert run['input_contract']==contract
        assert run['model_code_sha256']==sha256(ROOT/'backend/app/models/component_heads.py')
        assert run['script_sha256']==sha256(Path(__file__))
        for item in report['experiments'].values():
            path=args.output/item['checkpoint'];assert sha256(path)==item['checkpoint_sha256']
            saved=torch.load(path,map_location='cpu',weights_only=True)
            model=ComponentVideoHead(item['family'],item['variant'],engine.model.last_linear,*stats[:2])
            model.load_state_dict(saved['state_dict'],strict=True)
            torch.testing.assert_close(model.mean,stats[0],atol=0,rtol=0);torch.testing.assert_close(model.std,stats[1],atol=0,rtol=0)
            metrics=evaluate(model,clips['val']);expected=item['selected_validation']
            assert metrics['confusion_matrix']==expected['confusion_matrix']
            np.testing.assert_allclose([p['fake_score'] for p in metrics['predictions']],
                                       [p['fake_score'] for p in expected['predictions']],atol=1e-6,rtol=0)
        assert sha256(ROOT/'backend/models/xception_best.pth')==CHECKPOINT_SHA256
        result={'checkpoint_count':len(report['experiments']),'validation_reproduced':True,
                'strict_reload':True,'train_only_statistics_reproduced':True,
                'production_updated':False,'probability_calibrated':False}
        (args.output/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return
    seeds=[int(s) for s in args.seeds.split(',')]
    run={'phase':'global_spectral_temporal_component_development','variants':VARIANTS,'seeds':seeds,
         'epochs_max':args.epochs,'patience':3,'batch_videos':4,'lr_full':1e-4,'lr_other':1e-3,
         'weight_decay':1e-3,'gradient_clip':1.,'selection':CHECKPOINT_SELECTION,
         'shuffle':'Identical epoch orders within seed, generator seed+1000',
         'input_contract':contract,'model_code_sha256':sha256(ROOT/'backend/app/models/component_heads.py'),
         'script_sha256':sha256(Path(__file__)),'stats_fit_on':'train only',
         'probability_calibrated':False,'production_updated':False,
         'counts':{s:{'videos':len(v),'frames':sum(len(c['rows']) for c in v)} for s,v in clips.items()},
         'limitations':['Validation already observed; one source group, five pairs, no independent test.',
                        'Same 1fps input; rapid facial motion cannot be established.',
                        'Frequency cues may reflect compression history rather than forgery.',
                        'Reversed features are a diagnostic, not a realistic second test dataset.',
                        'Repeated seeds do not add independent data; no best seed promoted.']}
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    report={'experiments':{}};start=time.perf_counter()
    counts=Counter(c['label'] for c in clips['train'])
    weights=torch.tensor([1/counts[c['label']] for c in clips['train']]);weights/=weights.sum()
    for family,variants in VARIANTS.items():
        for seed in seeds:
            generator=torch.Generator().manual_seed(seed+1000)
            orders=[torch.randperm(len(clips['train']),generator=generator) for _ in range(args.epochs)]
            for variant in variants:
                torch.manual_seed(seed)
                model=ComponentVideoHead(family,variant,engine.model.last_linear,*stats[:2])
                params=[p for p in model.parameters() if p.requires_grad]
                optimizer=torch.optim.AdamW(params,lr=1e-4 if family=='full' else 1e-3,weight_decay=1e-3)
                initial=evaluate(model,clips['val']);best_metrics=initial;best_epoch=0;best=copy.deepcopy(model.state_dict());stale=0;history=[]
                for epoch,order in enumerate(orders,1):
                    model.train();loss_total=0.
                    for offset in range(0,len(order),4):
                        selected=order[offset:offset+4];optimizer.zero_grad()
                        logits=torch.stack([model(clips['train'][i]) for i in selected.tolist()])
                        labels=torch.tensor([clips['train'][i]['label'] for i in selected.tolist()])
                        terms=F.cross_entropy(logits,labels,reduction='none')*weights[selected]
                        loss=terms.sum()*len(clips['train'])/len(selected)
                        loss.backward();nn.utils.clip_grad_norm_(params,1.);optimizer.step();loss_total+=float(terms.detach().sum())
                    metrics=evaluate(model,clips['val']);history.append({'epoch':epoch,'weighted_train_loss':loss_total,'validation':metrics})
                    if better_checkpoint(metrics,best_metrics):
                        best_metrics=metrics;best_epoch=epoch;best=copy.deepcopy(model.state_dict());stale=0
                    else:stale+=1
                    if stale>=3:break
                model.load_state_dict(best,strict=True);selected=evaluate(model,clips['val'])
                key=f'{family}-{variant}-seed{seed}';path=args.output/(key+'.pt')
                torch.save({'family':family,'variant':variant,'state_dict':model.state_dict(),'input_contract':contract,'probability_calibrated':False},path)
                item={'family':family,'variant':variant,'seed':seed,'best_epoch':best_epoch,
                      'checkpoint':path.name,'checkpoint_sha256':sha256(path),'initial_validation':initial,
                      'selected_validation':selected,'selected_train':evaluate(model,clips['train']),'history':history}
                if family=='temporal':item['reversed_features_diagnostic']=evaluate(model,clips['val'],reverse=True)
                report['experiments'][key]=item
                (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                print(f'{key}: epoch={best_epoch}, accuracy={selected["binary_accuracy"]:.3f}, matrix={selected["confusion_matrix"]}',flush=True)
    report['summary']={}
    for family,variants in VARIANTS.items():
        for variant in variants:
            entries=[e for e in report['experiments'].values() if e['family']==family and e['variant']==variant]
            values=[e['selected_validation']['binary_accuracy'] for e in entries]
            report['summary'][f'{family}/{variant}']={'seed_accuracies':values,'mean_accuracy':float(np.mean(values)),
                 'min_accuracy':min(values),'max_accuracy':max(values),'selected_epoch_zero_runs':sum(e['best_epoch']==0 for e in entries)}
    report['wall_seconds_training_only']=time.perf_counter()-start
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert sha256(ROOT/'backend/models/xception_best.pth')==CHECKPOINT_SHA256
    (args.output/'progress.json').write_text(json.dumps({'stage':'complete','production_updated':False}))
    print(json.dumps(report['summary'],indent=2))

if __name__=='__main__':main()
