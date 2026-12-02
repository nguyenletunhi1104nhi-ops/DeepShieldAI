import hashlib
from pathlib import Path
import copy
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch import nn

from backend.region_training import cached_features,load_development


class Dataset:
    def __init__(self,root):
        self.root=root
        row={'crop_path':'full.png'}
        for name,key in [('full','crop_sha256'),('eyes','eyes_sha256'),('mouth','mouth_sha256')]:
            path=root/f'{name}.png';path.write_bytes(name.encode())
            row[name+'_path']=path.name;row[key]=hashlib.sha256(path.read_bytes()).hexdigest()
        self.rows=[row]
    def __len__(self):return 1
    def __getitem__(self,index):
        return {'full':torch.ones(3,256,256),'eyes':torch.zeros(3,64,128),'mouth':torch.full((3,96,128),-.5)}


class Backbone(nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def features(self,x):
        self.calls+=1
        return x.mean((1,2,3))[:,None,None,None].expand(-1,2048,1,1)


def test_feature_cache_preserves_branch_order_and_resumes_without_inference(tmp_path):
    data=Dataset(tmp_path)
    model=Backbone()
    contract={'checkpoint':'fixture','normalization':'fixture'}
    features=cached_features(model,data,tmp_path/'cache',contract)
    assert model.calls==3 and features.shape==(1,6144)
    assert features[:,:2048].min()==1
    assert features[:,2048:].max()==0  # ReLU after zero / negative features
    again=cached_features(model,data,tmp_path/'cache',contract)
    assert model.calls==3
    torch.testing.assert_close(features,again)
    with pytest.raises(ValueError,match='contract differs'):
        cached_features(model,data,tmp_path/'cache',{'checkpoint':'different'})
    (tmp_path/'eyes.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed after caching'):
        cached_features(model,data,tmp_path/'cache',contract)


def fixture_partitions():
    all_rows=[]
    for split in ('train','val'):
        for label in ('0','1'):
            name=split+label
            all_rows.append({'crop_path':name,'source_label':label,'label':label,
                'source_video_id':name,'source_sha256':'source_'+name,'group_id':split,
                'candidate_pair_id':split,'split':split,'training_allowed':str(split=='train'),
                'crop_sha256':'full_'+name,'eyes_sha256':'eyes_'+name,'mouth_sha256':'mouth_'+name})
    originals=copy.deepcopy(all_rows)
    for row in originals:row['split']='external_candidate_holdout'
    return originals,{s:[copy.deepcopy(r) for r in all_rows if r['split']==s] for s in ('train','val')}


def test_development_loader_checks_source_labels_and_split_permissions(tmp_path,monkeypatch):
    originals,parts=fixture_partitions()
    def dataset(root,manifest='ready.csv',allow_holdout=False):
        return SimpleNamespace(rows=originals if allow_holdout else parts[Path(manifest).stem])
    monkeypatch.setattr('backend.region_training.RegionDataset',dataset)
    load_development(tmp_path,tmp_path)
    parts['train'][0]['training_allowed']='False'
    with pytest.raises(ValueError,match='role/permission'):
        load_development(tmp_path,tmp_path)
    parts['train'][0]['training_allowed']='True'
    parts['train'][0]['source_label']='1'
    with pytest.raises(ValueError,match='content or label changed'):
        load_development(tmp_path,tmp_path)


def test_development_loader_rejects_omitted_source_crop(tmp_path,monkeypatch):
    originals,parts=fixture_partitions()
    parts['val'].pop()
    monkeypatch.setattr('backend.region_training.RegionDataset',lambda root,manifest='ready.csv',allow_holdout=False:
        SimpleNamespace(rows=originals if allow_holdout else parts[Path(manifest).stem]))
    with pytest.raises(ValueError,match='partition'):
        load_development(tmp_path,tmp_path)
