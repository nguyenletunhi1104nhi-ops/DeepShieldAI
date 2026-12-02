import numpy as np
import pytest
import torch
import csv
import hashlib
from PIL import Image
from torch import nn
from torch.nn import functional as F

from backend.app.services.face_regions import extract_regions, RegionError
from backend.app.models.multi_region import MultiRegionXception
from backend.multi_region_data import RegionDataset


def metadata():
    return {'faces_detected':1,'landmarks_xy':[(80,85),(175,85),(128,130),(100,170),(155,170)],
            'crop_xyxy_unclipped':[0,0,256,256],'source_size_wh':[256,256]}


def test_regions_have_expected_sizes_and_unchanged_input():
    rgb=np.zeros((256,256,3),np.uint8); rgb[:,:,0]=220
    before=rgb.copy()
    result=extract_regions(rgb,metadata())
    assert result['three_regions_ready'] and result['model_scores'] is None
    assert result['images']['eyes'].shape==(64,128,3)
    assert result['images']['mouth'].shape==(96,128,3)
    assert result['images']['eyes'][0,0,0]==220
    np.testing.assert_array_equal(rgb,before)
    np.testing.assert_allclose(result['landmarks_on_face'],metadata()['landmarks_xy'])


def test_source_landmarks_are_mapped_after_crop_and_resize():
    data=metadata();data['source_size_wh']=[512,512];data['crop_xyxy_unclipped']=[100,80,612,592]
    points=np.array(metadata()['landmarks_xy'],float)*2+[100.5,80.5]
    data['landmarks_xy']=points.tolist()
    # Use a large source to avoid unrelated source-border clipping.
    data['source_size_wh']=[1000,1000]
    result=extract_regions(np.zeros((256,256,3),np.uint8),data)
    np.testing.assert_allclose(result['landmarks_on_face'],metadata()['landmarks_xy'])


def test_reflection_padding_is_not_used_for_eye_region():
    data=metadata();data['crop_xyxy_unclipped']=[0,-64,256,192]
    data['landmarks_xy']=[(x,y-64) for x,y in data['landmarks_xy']]
    result=extract_regions(np.zeros((256,256,3),np.uint8),data)
    assert result['real_pixel_bounds_on_face'][1]==66
    assert result['regions']['eyes']['status']=='INSUFFICIENT_REAL_PIXELS'
    assert 'eyes' not in result['images'] and not result['three_regions_ready']


def test_native_resolution_gate_and_no_dummy_fallback():
    data=metadata();data['crop_xyxy_unclipped']=[0,0,16,16];data['source_size_wh']=[16,16]
    data['landmarks_xy']=(np.array(data['landmarks_xy'])/16).tolist()
    result=extract_regions(np.zeros((256,256,3),np.uint8),data)
    assert not result['three_regions_ready']
    assert result['regions']['eyes']['status']=='LOW_NATIVE_RESOLUTION'
    assert result['images']=={}


@pytest.mark.parametrize('change',[
    {'landmarks_xy':[]}, {'landmarks_xy':[(float('nan'),1)]*5}, {'faces_detected':2},
    {'crop_xyxy_unclipped':[0,0,256,128]}, {'landmarks_xy':'invalid()'}])
def test_invalid_geometry_fails_explicitly(change):
    with pytest.raises(RegionError):
        extract_regions(np.zeros((256,256,3),np.uint8),{**metadata(),**change})


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(3,4,1)
        self.bn=nn.BatchNorm2d(4)
        self.last_linear=nn.Linear(4,2)
    def features(self,x): return self.bn(self.conv(x))


def test_initial_fusion_equals_full_face_and_keeps_bn_frozen():
    torch.manual_seed(42)
    backbone=ToyBackbone().eval()
    face=torch.zeros(1,3,256,256)
    with torch.no_grad():
        expected=backbone.last_linear(F.adaptive_avg_pool2d(F.relu(backbone.features(face)),1).flatten(1))
    model=MultiRegionXception(backbone,4).train()
    assert not model.backbone.training and not model.backbone.bn.training
    actual=model(face,torch.ones(1,3,64,128),torch.zeros(1,3,96,128))
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    assert model.fusion.weight.grad is not None
    assert all(p.grad is None for p in backbone.parameters())
    with pytest.raises(ValueError): model(face,torch.zeros(1,3,63,128),torch.zeros(1,3,96,128))


def test_loader_requires_holdout_opt_in_and_checks_region_hashes(tmp_path):
    row={'three_regions_ready':'True','region_status':'READY','source_label':'1',
         'source_video_id':'v','group_id':'whole_external_source','split':'external_candidate_holdout'}
    for name,size,key in [('full',(256,256),'crop_sha256'),('eyes',(128,64),'eyes_sha256'),('mouth',(128,96),'mouth_sha256')]:
        p=tmp_path/(name+'.png')
        Image.new('RGB',size,(255,0,0)).save(p)
        row[name+'_path']=p.name
        row[key]=hashlib.sha256(p.read_bytes()).hexdigest()
    with (tmp_path/'ready.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    with pytest.raises(ValueError,match='holdout'):
        RegionDataset(tmp_path)
    data=RegionDataset(tmp_path,allow_holdout=True)
    item=data[0]
    assert item['label']==1 and item['eyes'].shape==(3,64,128)
    assert item['full'][0].min()==1 and item['full'][1:].max()==-1
    (tmp_path/'eyes.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'): data[0]
