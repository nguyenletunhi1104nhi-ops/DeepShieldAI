"""Verify an experimental head checkpoint against its immutable data and backbone."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector
from backend.training import load_crop_rows, read_crop, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--crops', type=Path, default=Path('data/processed/momo-face-crops-v1'))
    args = parser.parse_args()
    run = json.loads((args.run / 'run.json').read_text(encoding='utf-8'))
    report = json.loads((args.run / 'report.json').read_text(encoding='utf-8'))
    if sha256(args.run / 'experimental_best.pth') != report['checkpoint_sha256']:
        raise ValueError('Experimental checkpoint hash mismatch')
    if sha256(args.crops / 'config.json') != run['crop_config_sha256']:
        raise ValueError('Crop configuration changed')
    for split, digest in run['manifest_sha256'].items():
        if sha256(args.crops / f'{split}.csv') != digest:
            raise ValueError('Input crop manifest changed')
    rows = load_crop_rows(args.crops)
    cache = torch.load(args.run / 'features.pt', map_location='cpu', weights_only=True)
    if set(cache['features']) != {'train', 'val'} or cache['manifest_sha256'] != run['manifest_sha256']:
        raise ValueError('Unexpected test features or mismatched feature cache')
    for split in ('train', 'val'):
        if cache['features'][split].shape != (len(rows[split]), 2048):
            raise ValueError('Feature cache shape mismatch')
    candidate = torch.load(args.run / 'experimental_best.pth', map_location='cpu', weights_only=True)
    engine = XceptionDetector()
    if run['pretrained_sha256'] != cache['pretrained_sha256']:
        raise ValueError('Feature cache model mismatch')
    original = engine.model.state_dict()
    if set(candidate) != {'backbone.' + k for k in original}:
        raise ValueError('Checkpoint parameter keys differ')
    changed = []
    for key, value in original.items():
        if not torch.equal(value, candidate['backbone.' + key]):
            changed.append(key)
            if not key.startswith('last_linear.'):
                raise ValueError('Frozen backbone changed: ' + key)
    engine.model.load_state_dict({k.removeprefix('backbone.'): v for k, v in candidate.items()}, strict=True)
    batch_rows = rows['val'][:2]
    batch = torch.stack([read_crop(args.crops, r) for r in batch_rows])
    with torch.no_grad():
        expected = torch.softmax(engine.model.last_linear(cache['features']['val'][:2]), 1)
        actual = torch.softmax(engine.model(batch)[0], 1)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    result = {'backbone_tensors_unchanged': True, 'changed_parameter_names': changed,
              'strict_checkpoint_reload': True, 'input_manifest_hashes_match': True,
              'feature_cache_contains_test': False,
              'cached_head_vs_full_network_max_abs_difference': float((actual-expected).abs().max()),
              'full_network_crop_samples_checked': len(batch_rows),
              'production_checkpoint_updated': False}
    (args.run / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
