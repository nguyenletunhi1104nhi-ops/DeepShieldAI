"""Strict loader for experimental three-region inputs, with explicit holdout access."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from backend.training import sha256


class RegionDataset(Dataset):
    def __init__(self, root, manifest='ready.csv', allow_holdout=False):
        self.root=Path(root).resolve()
        self.rows=list(csv.DictReader((self.root/manifest).open(encoding='utf-8-sig',newline='')))
        for row in self.rows:
            if row['three_regions_ready']!='True' or row['region_status']!='READY':
                raise ValueError('All three regions must be ready')
            if row['split']=='external_candidate_holdout' and not allow_holdout:
                raise ValueError('External holdout access must be explicit; it is not a training split')
            if str(row.get('label',row.get('source_label'))) not in {'0','1'}:
                raise ValueError('Source label must be REAL=0 or FAKE=1')

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        result={}
        for name,size,hash_key in [('full',(256,256),'crop_sha256'),
                                   ('eyes',(128,64),'eyes_sha256'),('mouth',(128,96),'mouth_sha256')]:
            path=(self.root/row[name+'_path']).resolve()
            if not path.is_relative_to(self.root) or sha256(path)!=row[hash_key]:
                raise ValueError('Region path/hash mismatch')
            with Image.open(path) as image:
                if image.mode!='RGB' or image.size!=size:
                    raise ValueError('Region RGB/size mismatch')
                pixels=np.asarray(image,dtype=np.float32)
            result[name]=torch.from_numpy(np.ascontiguousarray(((pixels/255-.5)/.5).transpose(2,0,1)))
        result.update(label=int(row.get('label',row.get('source_label'))),
                      source_video_id=row['source_video_id'],group_id=row['group_id'],split=row['split'])
        return result
