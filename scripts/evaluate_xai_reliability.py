"""Offline exploratory case study, fixed checkpoint/thresholds; no calibration fit."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image,ImageEnhance
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.ai_image_detector import AIImageDetector,VERSION,WEIGHT_SHA
from backend.app.services.image_processor import decode_image_rgb
from backend.app.services.gradcam import direct_token_cam


def reliability(rows):
    probabilities=np.array([r['ai_score'] for r in rows])
    labels=np.array([r['source_label'] for r in rows])
    predicted=probabilities>=.5
    bins=[];ece=0.
    # Positive-class calibration: compare mean AI score to source FAKE fraction.
    for index in range(10):
        selected=(np.minimum((probabilities*10).astype(int),9)==index)
        count=int(selected.sum())
        if not count:continue
        score=float(probabilities[selected].mean());fraction=float(labels[selected].mean())
        ece+=count/len(rows)*abs(score-fraction)
        bins.append({'lower':index/10,'upper':(index+1)/10,'count':count,'mean_ai_score':score,'source_fake_fraction':fraction})
    return {'total':len(rows),'brier_score':float(np.mean((probabilities-labels)**2)),
        'positive_class_ece_10_equal_width_bins':ece,'reliability_bins':bins,
        'confusion_matrix':{'TN':int(((labels==0)&~predicted).sum()),'FP':int(((labels==0)&predicted).sum()),
                            'FN':int(((labels==1)&~predicted).sum()),'TP':int(((labels==1)&predicted).sum())},
        'independent_test':False,'label_status':'metadata labels; origin not independently verified',
        'interpretation':'Exploratory statistics only; source FAKE images are StyleGAN, not a face-swap test.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output directory')
    args.output.mkdir(parents=True)
    rows=list(csv.DictReader((ROOT/'data/raw/metadata.csv').open(encoding='utf-8-sig')))
    row=next(r for r in rows if r['id']=='face_real_001.jpg')
    source=ROOT/'data/raw'/row['path'];rgb=decode_image_rgb(source)
    actual_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual_sha==row['sha256']
    model=AIImageDetector();image=Image.fromarray(rgb)
    expected=(np.array(image.resize((224,224),Image.Resampling.BILINEAR)).astype(np.float32)/255-.5)/.5
    actual=model.processor(images=[image],return_tensors='pt')['pixel_values'][0].numpy()
    preprocessing_error=float(np.max(np.abs(actual-expected.transpose(2,0,1))))
    assert preprocessing_error<1e-6 and model.labels=={0:'ai',1:'hum'}
    started=time.perf_counter();base_score=float(model.predict_rgb_batch([rgb])[0])
    explanation=model.explain_rgb(rgb);elapsed=time.perf_counter()-started
    assert explanation['direct_cam_check']['equivalent_within_tolerance']
    variants=[('original',rgb),('resize_192_restore',np.array(image.resize((192,192),Image.Resampling.BILINEAR).resize(image.size,Image.Resampling.BILINEAR))),
              ('brightness_1.05',np.array(ImageEnhance.Brightness(image).enhance(1.05)))]
    for quality in (70,40):
        buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=quality);buffer.seek(0)
        variants.append((f'jpeg_{quality}',np.array(Image.open(buffer).convert('RGB'))))
    stability=[]
    for name,pixels in variants:
        item=model.explain_rgb(pixels)
        stability.append({'name':name,'ai_score':item['explained_score'],'score_delta':item['explained_score']-base_score,
                          'direct_cam_check':item['direct_cam_check']})
    # Use exactly the model-sized RGB image; perturb disjoint 16x16 patches.
    resized=np.array(image.resize((224,224),Image.Resampling.BILINEAR))
    inputs=model.processor(images=[Image.fromarray(resized)],return_tensors='pt')
    with torch.no_grad():
        tokens=model.model.vision_model(**inputs).last_hidden_state
        _,heat,_=direct_token_cam(tokens,model.model.classifier,0)
    importance=heat.reshape(14,14).cpu().numpy()
    rng=np.random.default_rng(42)
    orders={'cam_descending':np.argsort(-importance.ravel(),kind='stable'),
            'cam_ascending':np.argsort(importance.ravel(),kind='stable')}
    orders.update({f'random_{i}':rng.permutation(196) for i in range(3)})
    fractions=np.linspace(0,1,5);curves=[]
    for name,order in orders.items():
        deletion=[];insertion=[]
        for fraction in fractions:
            patch_mask=np.zeros(196,bool);patch_mask[order[:round(fraction*196)]]=True
            mask=patch_mask.reshape(14,14).repeat(16,0).repeat(16,1)[...,None]
            deletion.append(float(model.predict_rgb_batch([np.where(mask,128,resized).astype(np.uint8)])[0]))
            insertion.append(float(model.predict_rgb_batch([np.where(mask,resized,128).astype(np.uint8)])[0]))
        curves.append({'order':name,'fractions':fractions.tolist(),'deletion_scores':deletion,'insertion_scores':insertion,
                       'deletion_auc':float(np.trapezoid(deletion,fractions)),
                       'insertion_auc':float(np.trapezoid(insertion,fractions))})
    benchmark=json.loads((ROOT/'outputs/evaluation/ai-image-initial-20261202/predictions.json').read_text(encoding='utf-8'))
    assessment=reliability(benchmark)
    report={'model_version':VERSION,'checkpoint_sha256':WEIGHT_SHA,'thresholds_unchanged':True,
        'source':{**row,'sha256_verified':True,'ground_truth_independently_verified':False},
        'preprocessing':{'rgb':True,'resize':'224x224 PIL bilinear','normalization':'(RGB/255 - 0.5)/0.5',
                         'manual_vs_processor_max_error':preprocessing_error,'labels':model.labels},
        'original_ai_score':base_score,'direct_cam_check':explanation['direct_cam_check'],
        'inference_plus_explanation_seconds':elapsed,'stability':stability,'source_label_reliability':assessment,
        'faithfulness_case_study':{'sample_count':1,'patch_size':16,'mask_baseline_rgb':[128,128,128],
             'seed':42,'curves':curves,'masking_can_be_out_of_distribution':True,
             'interpretation':'Lower deletion AUC and higher insertion AUC are favorable relative to random; one mislabeled-or-false-positive case cannot validate localization or general faithfulness.'},
        'limitations':['No independent test or edit masks available.','No calibration fitting, threshold change or checkpoint update.',
                      'Source-label metrics use the already observed 100-image development set.']}
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for region in explanation['regions']:
        import base64
        for key in ('original','heatmap','heat_overlay','overlay'):
            suffix='.png' if key=='heat_overlay' else '.jpg'
            (args.output/(key+suffix)).write_bytes(base64.b64decode(region[key].split(',')[1]))
    print(json.dumps({'score':base_score,'preprocessing_error':preprocessing_error,
                      'cam_check':explanation['direct_cam_check'],'reliability':assessment,
                      'stability':[(s['name'],s['ai_score']) for s in stability],
                      'curves':[(c['order'],c['deletion_auc'],c['insertion_auc']) for c in curves]}))


if __name__=='__main__':main()
