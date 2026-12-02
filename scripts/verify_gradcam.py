"""Offline real-checkpoint smoke checks; save bounded overlays and score parity."""
import ast
import base64
import csv
import gc
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.services.ai_image_detector import AIImageDetector
from backend.app.services.regional_detector import RegionalDetector
from backend.app.services.preprocessing import FaceSample


def main():
    output=ROOT/'outputs/gradcam-smoke-20261202'
    output.mkdir(exist_ok=True)
    report=[]
    def save(name,cam,expected):
        assert cam['status']=='AVAILABLE'
        error=abs(cam['explained_score']-expected)
        assert error<1e-5,(name,error)
        for i,region in enumerate(cam['regions']):
            payload=base64.b64decode(region.pop('overlay').split(',')[1])
            path=output/f'{name}-{i}.jpg';path.write_bytes(payload)
            with Image.open(path) as image:image.verify()
            region['artifact']=path.name
            for field in ('original','heatmap','heat_overlay'):region.pop(field,None)
        report.append({'name':name,'score_error':error,'cam':cam})
    model=AIImageDetector()
    rgb=np.array(Image.open(ROOT/'data/raw/images/real/face_real_001.jpg').convert('RGB'))
    score=float(model.predict_rgb_batch([rgb])[0])
    save('siglip',model.explain_rgb(rgb),score)
    assert all(p.grad is None for p in model.model.parameters())
    del model;gc.collect()
    model=RegionalDetector()
    directory=ROOT/'data/processed/custom-v3-development-v1'
    with (directory/'val.csv').open(encoding='utf-8-sig',newline='') as stream:row=next(csv.DictReader(stream))
    rgb=np.array(Image.open(directory/row['crop_path']).convert('RGB'))
    metadata={key:ast.literal_eval(row[key]) for key in ('landmarks_xy','source_size_wh','crop_xyxy_unclipped')}
    sample=FaceSample(rgb,((rgb.astype(np.float32)/255-.5)/.5).transpose(2,0,1).copy(),metadata)
    score=float(model.predict_samples([sample])[0]);save('regional',model.explain_sample(sample),score)
    assert all(p.grad is None for p in model.encoder.model.parameters())
    score=float(model.encoder.predict_batch(sample.tensor[None])[0]);save('xception',model.encoder.explain_sample(sample),score)
    (output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([{'name':r['name'],'score_error':r['score_error']} for r in report]))


if __name__=='__main__':main()
