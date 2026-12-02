"""Pinned whole-image AI generation classifier; separate from face manipulation."""
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .deepfake_detector import ModelError,checkpoint_hash
from .image_processor import decode_image_rgb

DEFAULT_DIRECTORY=Path(__file__).resolve().parents[2]/'models/ai-image-siglip-v1'
WEIGHT_SHA='ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f'
VERSION='ateeqq-siglip-ai-image-60e8240-v1'

def ai_model_available(directory=DEFAULT_DIRECTORY):
    directory=Path(directory)
    return (directory/'manifest.json').is_file() and (directory/'model.safetensors').is_file() and (directory/'model.safetensors').stat().st_size==371567992

def ai_label(score):
    if not np.isfinite(score) or not 0<=score<=1:raise ModelError('Invalid AI-image score')
    return 'AI_GENERATED' if score>=.7 else 'PHOTO_LIKE' if score<=.3 else 'UNCERTAIN'

class AIImageDetector:
    def __init__(self,directory=DEFAULT_DIRECTORY,device='cpu'):
        directory=Path(directory)
        if not (directory/'manifest.json').is_file():raise ModelError('Chưa có model ảnh AI; chạy scripts/download_ai_image_model.py.')
        manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        if manifest['revision']!='60e82406916921b823616bee33397baab38af3f0':raise ModelError('Unexpected AI-image model revision')
        for name,record in manifest['files'].items():
            path=directory/name
            if not path.is_file() or checkpoint_hash(path)!=record['sha256']:raise ModelError('Changed AI-image artifact: '+name)
        if checkpoint_hash(directory/'model.safetensors')!=WEIGHT_SHA:raise ModelError('AI-image checkpoint checksum mismatch')
        from transformers import SiglipForImageClassification,SiglipImageProcessor
        torch.set_num_threads(4)
        self.processor=SiglipImageProcessor.from_pretrained(directory,local_files_only=True)
        self.model,loading=SiglipForImageClassification.from_pretrained(directory,local_files_only=True,use_safetensors=True,output_loading_info=True)
        if any(loading.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ModelError('AI-image state dict does not exactly match the classifier architecture')
        self.labels={int(k):v for k,v in self.model.config.id2label.items()}
        if self.labels!={0:'ai',1:'hum'}:raise ModelError('Unexpected AI-image class order')
        self.device=torch.device(device);self.model.to(self.device).eval().requires_grad_(False)
        self.manifest=manifest
        profile=Path(__file__).resolve().parents[3]/'configs/models/ai-image-siglip-v1.json'
        self.local_evaluation=None
        if profile.is_file():
            assessment=json.loads(profile.read_text(encoding='utf-8'))
            if assessment.get('model_version')==VERSION and assessment.get('weight_sha256')==WEIGHT_SHA:
                self.local_evaluation=assessment.get('local_evaluation')

    def predict_rgb_batch(self,images):
        if not images:raise ValueError('At least one image required')
        for rgb in images:
            if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('Expected RGB uint8 image')
        inputs=self.processor(images=[Image.fromarray(rgb) for rgb in images],return_tensors='pt')
        with torch.inference_mode():
            logits=self.model(**{k:v.to(self.device) for k,v in inputs.items()}).logits
            if logits.shape!=(len(images),2) or not torch.isfinite(logits).all():raise ModelError('Invalid AI-image logits')
            # Publisher order is AI=0, HUMAN=1, unlike Xception REAL=0, FAKE=1.
            return torch.softmax(logits,1)[:,0].cpu().numpy()

    def explain_rgb(self,rgb):
        from .gradcam import cam_map,render_region,explanation,direct_token_cam
        inputs=self.processor(images=[Image.fromarray(rgb)],return_tensors='pt')
        # Only the classifier suffix needs a graph: Grad-CAM differentiates at the target activation.
        with torch.no_grad():
            tokens=self.model.vision_model(**{k:v.to(self.device) for k,v in inputs.items()}).last_hidden_state
        with torch.enable_grad():
            activations=tokens.detach().clone().requires_grad_(True)
            logits=self.model.classifier(activations.mean(1))
            gradient,=torch.autograd.grad(logits[0,0],activations)
            size=self.model.config.vision_config.image_size//self.model.config.vision_config.patch_size
            if activations.shape[1]!=size*size:raise ValueError('Unexpected patch grid')
            reshape=lambda x:x.transpose(1,2).reshape(1,-1,size,size)
            heat=cam_map(reshape(activations),reshape(gradient))
            score=torch.softmax(logits,1)[0,0].detach()
        _,direct,reconstructed=direct_token_cam(tokens,self.model.classifier,0)
        direct=direct.reshape(size,size).cpu().numpy()
        error=float((reconstructed-logits[0,0].detach()).abs().max())
        difference=float(np.max(np.abs(direct-heat)))
        if error>1e-4 or difference>1e-4:raise ValueError('Direct CAM equivalence failed')
        result=explanation('AI_GENERATED','vision_model.post_layernorm',score,
                           [render_region(rgb,heat,'Toàn ảnh')],'whole_image')
        result['direct_cam_check']={'method':'Direct CAM; mean token contribution + classifier bias',
            'target_logit':float(logits[0,0].detach()),'reconstructed_logit':float(reconstructed[0]),
            'logit_absolute_error':error,'normalized_map_max_absolute_error':difference,
            'equivalent_within_tolerance':True,'tolerance':1e-4}
        return result

    def analyze(self,path):
        start=time.perf_counter();rgb=decode_image_rgb(path)
        score=float(self.predict_rgb_batch([rgb])[0]);label=ai_label(score)
        messages={'AI_GENERATED':'Có dấu hiệu ảnh do AI tạo','PHOTO_LIKE':'Nghiêng về ảnh thật','UNCERTAIN':'Chưa đủ căn cứ phân biệt ảnh AI và ảnh thật'}
        from .gradcam import safe_explain
        cam=safe_explain(lambda:self.explain_rgb(rgb))
        return {'media_type':'image','status':'SUCCESS','analysis_task':'ai_image_generation','gradcam':cam,
                'model_version':VERSION,'model_display_name':'Ảnh AI / ảnh thật · SigLIP · thử nghiệm',
                'label':label,'binary_label':'AI_GENERATED' if score>=.5 else 'PHOTO_LIKE',
                'ai_score':score,'photo_like_score':1-score,'fake_score':None,'real_score':None,
                'probability_calibrated':False,'message':messages[label],
                'local_evaluation':self.local_evaluation,
                'ai_generation_assessment':{'supported':True,'label':label,'ai_score':score,'model_version':VERSION},
                'input_scope':'whole_image','face_manipulation_assessment':None,
                'frames_sampled':1,'frames_expected':1,'frames_valid':1,'coverage':1.,
                'frame_scores':[],'suspicious_frames':[],
                'thresholds':{'photo_like_max':.3,'ai_min':.7,'binary':.5},
                'warnings':['UNCALIBRATED_MODEL_SCORE','NOT_PROOF_OF_CAMERA_OR_IDENTITY','PUBLISHER_REPORTS_OVERFITTING'],
                'disclaimer':'Điểm tham khảo, không xác minh nguồn gốc máy ảnh hoặc danh tính người.',
                'processing_ms':round((time.perf_counter()-start)*1000,2)}
