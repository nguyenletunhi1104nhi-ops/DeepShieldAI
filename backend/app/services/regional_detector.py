"""Verified three-seed eyes/mouth inference using the new training artifacts."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from backend.app.models.regional_video import RegionalVideoHead
from .deepfake_detector import XceptionDetector,MODEL_CONFIG,ModelError,CHECKPOINT_SHA256,checkpoint_hash
from .face_regions import extract_regions,RegionError
from .regional_contract import validate_contract

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST=ROOT/'configs/models/regional-ensemble-v1.json'

class RegionalDetector:
    def __init__(self,manifest=DEFAULT_MANIFEST,encoder=None,device='cpu'):
        manifest=Path(manifest)
        if not manifest.is_file():raise ModelError('Thiếu manifest model mắt/miệng mới.')
        config=json.loads(manifest.read_text(encoding='utf-8'))
        self.training_contract=config.get('training_contract',{})
        validate_contract(self.training_contract,getattr(encoder,'preprocess_config',None))
        if config['encoder_sha256']!=CHECKPOINT_SHA256 or config['labels']!={'REAL':0,'FAKE':1}:
            raise ModelError('Regional model encoder/label contract differs')
        if checkpoint_hash(Path(__file__).parents[1]/'models/regional_video.py')!=config['head_code_sha256']:
            raise ModelError('Regional head code differs from trained model')
        if checkpoint_hash(Path(__file__).with_name('face_regions.py'))!=config['roi_code_sha256']:
            raise ModelError('Regional crop definition differs from training')
        self.encoder=encoder or XceptionDetector(device=device)
        self.device=self.encoder.device
        self.encoder.model.to(memory_format=torch.channels_last).eval()
        self.preprocess_config=replace(MODEL_CONFIG,min_valid_frames=4)
        self.model_version=config['model_version'];self.model_display_name=config['display_name']
        self.heads=[];self.members=config['members']
        if len(self.members)!=3 or {m['seed'] for m in self.members}!={42,43,44}:
            raise ModelError('Expected the fixed three-seed ensemble')
        for member in self.members:
            path=(ROOT/member['path']).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or checkpoint_hash(path)!=member['sha256']:
                raise ModelError('Missing or changed regional checkpoint; no pretrained fallback')
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['mode']!='both' or saved['input_contract']['pretrained_sha256']!=CHECKPOINT_SHA256:
                raise ModelError('Wrong regional checkpoint contract')
            if saved['input_contract']['crop_config_sha256']!=self.training_contract['crop_config_sha256']:
                raise ModelError('Checkpoint crop configuration differs from deployment manifest')
            state=saved['state_dict']
            head=RegionalVideoHead(state['mean'],state['std'],'both')
            head.load_state_dict(state,strict=True);head.to(self.device).eval().requires_grad_(False)
            self.heads.append(head)

    def predict_samples(self,samples):
        if not samples:raise ValueError('At least one valid face sample is required')
        eyes=[];mouth=[]
        for sample in samples:
            result=extract_regions(sample.rgb,sample.metadata)
            if not result['three_regions_ready']:raise RegionError('Thiếu vùng mắt/miệng hợp lệ.')
            for name,target in (('eyes',eyes),('mouth',mouth)):
                pixels=result['images'][name].astype(np.float32)/255
                target.append(torch.from_numpy(np.ascontiguousarray(((pixels-.5)/.5).transpose(2,0,1))))
        with torch.inference_mode():
            parts=[]
            for inputs in (eyes,mouth):
                batch=torch.stack(inputs).to(self.device).contiguous(memory_format=torch.channels_last)
                parts.append(F.adaptive_avg_pool2d(F.relu(self.encoder.model.features(batch)),1).flatten(1))
            features=torch.cat(parts,1)
            scores=[torch.softmax(head.head(((features-head.mean)/head.std).clamp(-6,6)),1)[:,1] for head in self.heads]
            values=torch.stack(scores).mean(0).cpu().numpy()
        if not np.isfinite(values).all():raise ModelError('Regional model returned invalid scores')
        return values

    def explain_sample(self,sample):
        from .gradcam import cam_map,render_region,explanation
        result=extract_regions(sample.rgb,sample.metadata)
        if not result['three_regions_ready']:raise RegionError('Thiếu vùng mắt/miệng hợp lệ.')
        activations=[]
        for name in ('eyes','mouth'):
            pixels=result['images'][name].astype(np.float32)/255
            batch=torch.from_numpy(np.ascontiguousarray(((pixels-.5)/.5).transpose(2,0,1)))[None].to(self.device)
            with torch.no_grad():
                value=F.relu(self.encoder.model.features(batch))
            activations.append(value.detach().clone())
        with torch.enable_grad():
            activations=[v.requires_grad_(True) for v in activations]
            features=torch.cat([F.adaptive_avg_pool2d(v,1).flatten(1) for v in activations],1)
            score=torch.stack([torch.softmax(head.head(((features-head.mean)/head.std).clamp(-6,6)),1)[0,1]
                               for head in self.heads]).mean()
            gradients=torch.autograd.grad(score,activations)
            regions=[render_region(result['images'][name],cam_map(value,grad),name,
                     result['regions'][name]['used_xyxy_on_face'])
                     for name,value,grad in zip(('eyes','mouth'),activations,gradients)]
        return explanation('FAKE','Xception features after ReLU; mean three regional probabilities',
                           score.detach(),regions,'eyes_mouth_on_face_crop')

    def metadata(self):
        return {'model_display_name':self.model_display_name,'inference_method':'mean_three_regional_heads',
                'preprocessing_contract':self.training_contract,'train_runtime_alignment_match':True,
                'ensemble_seeds':[m['seed'] for m in self.members],'probability_calibrated':False,
                'training_scope':'custom development; eyes+mouth; frozen Xception encoder; no independent test'}
