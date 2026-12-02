"""Frozen three-region feature caching and validation of development split inputs."""
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from backend.multi_region_data import RegionDataset
from backend.training import sha256
from scripts.split_sdfvd_development import assert_disjoint


def load_development(regions, manifests):
    datasets={split:RegionDataset(regions,(Path(manifests)/f'{split}.csv').resolve()) for split in ('train','val')}
    all_rows=[r for dataset in datasets.values() for r in dataset.rows]
    assert_disjoint(all_rows)
    source=RegionDataset(regions,allow_holdout=True)
    originals={r['crop_path']:r for r in source.rows}
    if len({r['crop_path'] for r in all_rows})!=len(all_rows) or set(originals)!={r['crop_path'] for r in all_rows}:
        raise ValueError('Development manifests must partition the source region inputs exactly')
    for split,dataset in datasets.items():
        if {r['label'] for r in dataset.rows}!={'0','1'}:
            raise ValueError('Both source classes are required in each development split')
        for row in dataset.rows:
            original=originals[row['crop_path']]
            if row['split']!=split or row['training_allowed']!=str(split=='train'):
                raise ValueError('Invalid development role/permission flag')
            for key in ('source_video_id','source_sha256','source_label','crop_sha256','eyes_sha256','mouth_sha256'):
                if row[key]!=original[key]:raise ValueError('Development source content or label changed')
            if row['label']!=row['source_label']:
                raise ValueError('Development label differs from publisher label')
    return source,datasets


def cached_features(backbone,dataset,cache,contract,batch_size=2,progress=None,channels_last=False):
    cache=Path(cache)
    cache.mkdir(parents=True,exist_ok=True)
    metadata=cache/'contract.json'
    if metadata.exists():
        if json.loads(metadata.read_text())!=contract:
            raise ValueError('Feature cache contract differs; use a new cache directory')
    else:
        if list(cache.iterdir()):raise ValueError('Unidentified cache files already exist')
        metadata.write_text(json.dumps(contract,indent=2),encoding='utf-8')
    backbone.eval()
    chunks=[]
    with torch.no_grad():
        for offset in range(0,len(dataset),batch_size):
            stop=min(offset+batch_size,len(dataset))
            rows=dataset.rows[offset:stop]
            keys=[r['crop_path'] for r in rows]
            destination=cache/f'batch-{offset:05d}.pt'
            if destination.exists():
                # Cached features must still refer to the actual unchanged RGB files.
                for row in rows:
                    for name,key in [('full','crop_sha256'),('eyes','eyes_sha256'),('mouth','mouth_sha256')]:
                        path=(dataset.root/row[name+'_path']).resolve()
                        if not path.is_relative_to(dataset.root) or sha256(path)!=row[key]:
                            raise ValueError('Input region changed after caching')
                saved=torch.load(destination,map_location='cpu',weights_only=True)
                if saved['crop_paths']!=keys:raise ValueError('Cache row order mismatch')
                features=saved['features']
            else:
                samples=[dataset[index] for index in range(offset,stop)]
                branches=[]
                for name in ('full','eyes','mouth'):
                    batch=torch.stack([sample[name] for sample in samples])
                    if channels_last:
                        batch=batch.contiguous(memory_format=torch.channels_last)
                    branches.append(F.adaptive_avg_pool2d(F.relu(backbone.features(batch)),1).flatten(1).cpu())
                features=torch.cat(branches,1)
                temporary=destination.with_suffix('.partial')
                torch.save({'crop_paths':keys,'features':features},temporary)
                temporary.replace(destination)
            if features.shape!=(stop-offset,6144) or not torch.isfinite(features).all():
                raise ValueError('Invalid regional feature tensor')
            chunks.append(features)
            if progress:progress(stop,len(dataset))
    return torch.cat(chunks)
