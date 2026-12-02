"""Exploratory four-branch ablation on frozen development splits; no web update."""
import argparse
from collections import defaultdict, Counter
import copy
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.training import load_crop_rows,read_crop,sha256,video_metrics,better_checkpoint,CHECKPOINT_SELECTION
from backend.app.services.deepfake_detector import XceptionDetector,CHECKPOINT_SHA256
from backend.app.services.face_regions import extract_regions
from backend.app.models.four_branch import FourBranchVideo,MODES

def fft_map(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    window=np.outer(np.hanning(256),np.hanning(256)).astype(np.float32)
    spectrum=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray-gray.mean())*window))))
    spectrum[128,128]=0
    small=cv2.resize(spectrum,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small-small.mean())/max(float(small.std()),1e-6)

def prepare(args,engine):
    split_rows=load_crop_rows(args.crops)
    if split_rows['test']:raise ValueError('Observed development experiment must not access test')
    reference=torch.load(args.full_features,map_location='cpu',weights_only=True)
    hashes={s:sha256(args.crops/f'{s}.csv') for s in ('train','val','test')}
    if reference['manifest_sha256']!=hashes or reference['pretrained_sha256']!=CHECKPOINT_SHA256:
        raise ValueError('Full-face cache differs from frozen split/model')
    contract={'pretrained_sha256':CHECKPOINT_SHA256,'manifests':hashes,
              'torch_version':str(torch.__version__),'encoder_batch_size':2,
              'crop_config_sha256':sha256(args.crops/'config.json'),'full_cache_sha256':sha256(args.full_features),
              'region_code_sha256':sha256(ROOT/'backend/app/services/face_regions.py'),
              'experiment_code_sha256':sha256(Path(__file__)),
              'frequency':'gray mean subtraction, Hann window, log1p abs centered FFT, DC zero, 32x32 area, per-frame mean/std',
              'regional':'frozen Xception features of 128x64 eyes and 128x96 mouth',
              'temporal':'full features in original timestamp order; 1fps; no duplicated/padded frames',
              'encoder_memory_format':'channels_last','dtype':'float32'}
    args.cache.mkdir(parents=True,exist_ok=True)
    path=args.cache/'contract.json'
    if path.exists():
        if json.loads(path.read_text())!=contract:raise ValueError('Cache contract changed; use a new folder')
    else:
        if list(args.cache.iterdir()):raise ValueError('Unidentified cache files')
        path.write_text(json.dumps(contract,indent=2),encoding='utf-8')
    rows=split_rows['train']+split_rows['val']
    full=torch.cat([reference['features'][s] for s in ('train','val')])
    assert full.shape==(len(rows),2048)
    chunks=[];spectra=[];preview=Image.new('RGB',(900,4*210),'white');preview_count=0;preview_videos=set()
    for offset in range(0,len(rows),2):
        chosen=rows[offset:offset+2]
        eyes=[];mouth=[];freq=[]
        for row in chosen:
            read_crop(args.crops,row)  # validate actual unchanged source bytes
            with Image.open(args.crops/row['crop_path']) as image:rgb=np.asarray(image).copy()
            result=extract_regions(rgb,row)
            if not result['three_regions_ready']:raise ValueError('Incomplete regions: no fallback or dropped frame allowed')
            eyes.append(torch.from_numpy(((result['images']['eyes'].astype(np.float32)/255-.5)/.5).transpose(2,0,1)))
            mouth.append(torch.from_numpy(((result['images']['mouth'].astype(np.float32)/255-.5)/.5).transpose(2,0,1)))
            freq.append(torch.from_numpy(fft_map(rgb)[None]))
            video=row['source_video_id']
            if video not in preview_videos and preview_count<12:
                preview_videos.add(video);x=(preview_count%3)*300;y=(preview_count//3)*210
                preview.paste(Image.fromarray(rgb).resize((150,150)),(x,y))
                preview.paste(Image.fromarray(result['images']['eyes']),(x+155,y))
                preview.paste(Image.fromarray(result['images']['mouth']),(x+155,y+65))
                ImageDraw.Draw(preview).text((x,y+167),f'{video} | {row["split"]}',fill='black');preview_count+=1
        destination=args.cache/f'batch-{offset:05d}.pt'
        if destination.exists():
            saved=torch.load(destination,map_location='cpu',weights_only=True)
            if saved['paths']!=[r['crop_path'] for r in chosen]:raise ValueError('Cache order differs')
            regional=saved['regional'];frequency=saved['frequency']
            torch.testing.assert_close(frequency,torch.stack(freq),atol=0,rtol=0)
        else:
            branches=[]
            with torch.inference_mode():
                for inputs in (eyes,mouth):
                    batch=torch.stack(inputs).contiguous(memory_format=torch.channels_last)
                    branches.append(F.adaptive_avg_pool2d(F.relu(engine.model.features(batch)),1).flatten(1).cpu())
            regional=torch.cat(branches,1);frequency=torch.stack(freq)
            temporary=destination.with_suffix('.partial')
            torch.save({'paths':[r['crop_path'] for r in chosen],'regional':regional,'frequency':frequency},temporary)
            temporary.replace(destination)
        if regional.shape!=(len(chosen),4096) or not torch.isfinite(regional).all():raise ValueError('Invalid region feature cache')
        chunks.append(regional);spectra.append(frequency)
        done=min(offset+2,len(rows))
        (args.output/'progress.json').write_text(json.dumps({'stage':'features','completed':done,'total':len(rows)}))
        if done%40==0 or done==len(rows):print(f'Regional features {done}/{len(rows)}',flush=True)
    preview.save(args.output/'regions-preview.jpg')
    regional=torch.cat(chunks);frequency=torch.cat(spectra)
    train_count=len(split_rows['train'])
    stats=[full[:train_count].mean(0),full[:train_count].std(0,unbiased=False).clamp_min(1e-3),
           regional[:train_count].mean(0),regional[:train_count].std(0,unbiased=False).clamp_min(1e-3)]
    clips={s:[] for s in ('train','val')};groups=defaultdict(list)
    for i,row in enumerate(rows):groups[(row['split'],row['source_video_id'])].append(i)
    for (split,video),indices in sorted(groups.items()):
        indices.sort(key=lambda i:float(rows[i]['timestamp_seconds']))
        clip={'full':full[indices], 'regional':regional[indices], 'frequency':frequency[indices],
              'times':torch.tensor([float(rows[i]['timestamp_seconds']) for i in indices]),
              'rows':[rows[i] for i in indices],'label':int(rows[indices[0]]['label']),'video':video}
        if len(indices)<4 or {int(rows[i]['label']) for i in indices}!={clip['label']}:
            raise ValueError('Insufficient or conflicting sequence labels')
        clips[split].append(clip)
    return clips,stats,contract

def evaluate(model,clips,mode):
    scores=[];rows=[]
    model.eval()
    with torch.no_grad():
        for clip in clips:
            score=float(torch.softmax(model(clip,mode),0)[1])
            scores.extend([score]*len(clip['rows']));rows.extend(clip['rows'])
    return video_metrics(scores,rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crops',type=Path,required=True);parser.add_argument('--full-features',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=5)
    args=parser.parse_args()
    if args.output.exists() or args.epochs<1:parser.error('Use a new output and positive epochs')
    args.output.mkdir(parents=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    engine=XceptionDetector(device='cpu',threads=4)
    engine.model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    start=time.perf_counter();clips,stats,contract=prepare(args,engine)
    cache_seconds=time.perf_counter()-start
    original_head=copy.deepcopy(engine.model.last_linear)
    run={'mode':'four_branch_frozen_encoder_development_ablation','modes':list(MODES),'seed':42,
         'epochs_max':args.epochs,'batch_size_videos':4,'head_lr':1e-4,'other_lr':1e-3,'weight_decay':1e-3,
         'gradient_clip_norm':1.,'patience':3,'selection':CHECKPOINT_SELECTION,'encoder_trainable':False,
         'stats_fit_on':'train crop features only','frequency_cnn_and_temporal_gru_pretrained':False,
         'contract':contract,'cache_seconds':cache_seconds,
         'counts':{s:{'videos':len(v),'frames':sum(len(c['rows']) for c in v)} for s,v in clips.items()},
         'no_test_or_calibration_split_available':True,'probability_calibrated':False,'production_updated':False,
         'limitations':['Only 18 training videos and 10 validation videos; one source group in each.',
           'Validation previously observed; exploratory comparison, not final accuracy.',
           'FFT CNN and GRU start randomly; regional encoder transferred from full-face Xception.',
           'Temporal sample rate 1fps cannot establish rapid facial motion/eye-blink detection.',
           'Current regional branch covers eyes/mouth, not an explicit face-boundary branch.',
           'Each branch and joint fusion trained separately; scores are not calibrated probabilities.']}
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    reports={}
    for mode in MODES:
        torch.manual_seed(42)
        model=FourBranchVideo(original_head,*stats);model.set_mode(mode)
        full_ids={id(p) for p in model.full_head.parameters()}
        parameters=[p for p in model.parameters() if p.requires_grad]
        groups=[{'params':[p for p in parameters if id(p) in full_ids],'lr':1e-4},
                {'params':[p for p in parameters if id(p) not in full_ids],'lr':1e-3}]
        optimizer=torch.optim.AdamW([g for g in groups if g['params']],weight_decay=1e-3)
        initial=evaluate(model,clips['val'],mode);best_metrics=initial;best_epoch=0;best=copy.deepcopy(model.state_dict());stale=0
        counts=Counter(c['label'] for c in clips['train'])
        if set(counts)!={0,1}:raise ValueError('Both training classes are required')
        weights=torch.tensor([1/counts[c['label']] for c in clips['train']]);weights/=weights.sum()
        history=[]
        for epoch in range(1,args.epochs+1):
            model.train();order=torch.randperm(len(clips['train']));total_loss=0.
            for offset in range(0,len(order),4):
                selected=order[offset:offset+4];optimizer.zero_grad()
                logits=torch.stack([model(clips['train'][i],mode) for i in selected.tolist()])
                targets=torch.tensor([clips['train'][i]['label'] for i in selected.tolist()])
                terms=F.cross_entropy(logits,targets,reduction='none')*weights[selected]
                loss=terms.sum()*len(clips['train'])/len(selected)
                loss.backward();nn.utils.clip_grad_norm_(parameters,1.);optimizer.step();total_loss+=float(terms.detach().sum())
            metrics=evaluate(model,clips['val'],mode)
            history.append({'epoch':epoch,'weighted_train_loss':total_loss,'validation':metrics})
            if better_checkpoint(metrics,best_metrics):
                best_metrics=metrics;best_epoch=epoch;best=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            (args.output/'progress.json').write_text(json.dumps({'stage':'training','mode':mode,'epoch':epoch}))
            print(f'{mode} epoch {epoch}: val balanced accuracy={metrics["balanced_accuracy"]:.3f}',flush=True)
            if stale>=3:break
        model.load_state_dict(best,strict=True)
        selected=evaluate(model,clips['val'],mode)
        checkpoint=args.output/f'{mode}-best.pt'
        torch.save({'state_dict':model.state_dict(),'mode':mode,'contract':contract,'stats_fit_on':'train_only'},checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state_dict'],strict=True)
        assert evaluate(model,clips['val'],mode)==selected
        reports[mode]={'initial_validation':initial,'selected_validation':selected,
                       'selected_train':evaluate(model,clips['train'],mode),'best_epoch':best_epoch,'history':history,
                       'checkpoint_sha256':sha256(checkpoint),'strict_reload_and_metrics_reproduced':True}
        (args.output/'report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    if sha256(ROOT/'backend/models/xception_best.pth')!=CHECKPOINT_SHA256:raise ValueError('Production model changed')
    run['wall_seconds']=time.perf_counter()-start
    (args.output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    (args.output/'progress.json').write_text(json.dumps({'stage':'complete','production_updated':False}))
    print(json.dumps({m:{k:v for k,v in r['selected_validation'].items() if k!='predictions'} for m,r in reports.items()},indent=2))

if __name__=='__main__':main()
