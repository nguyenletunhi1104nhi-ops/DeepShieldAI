"""Run a small experimental fine-tune of the last linear layer; freeze backbone."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.deepfake_detector import XceptionDetector, CHECKPOINT_SHA256
from backend.training import extract_features, fit_head, load_crop_rows, sha256, CHECKPOINT_SELECTION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crops', type=Path, default=Path('data/processed/momo-face-crops-v1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    if args.output.exists() or min(args.batch_size, args.epochs) < 1 or not 0 < args.lr < 1:
        parser.error('Output must be new; batch size/epochs positive; learning rate in (0,1)')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    rows = load_crop_rows(args.crops)
    config = json.loads((args.crops / 'config.json').read_text(encoding='utf-8'))
    p = config['preprocessing']
    if p['size'] != 256 or p['alignment'] != 'square' or p['margin'] != .2 or p['mean'] != [.5]*3 or p['std'] != [.5]*3:
        raise ValueError('Crop contract differs from this training pipeline')
    detector = XceptionDetector(device=args.device)
    model = detector.model.requires_grad_(False).eval()
    args.output.mkdir(parents=True)
    run = {'mode': 'frozen_backbone_linear_head_only', 'seed': 42, 'device': args.device,
           'torch': torch.__version__, 'batch_size': args.batch_size, 'epochs': args.epochs,
           'lr': args.lr, 'pretrained_sha256': CHECKPOINT_SHA256, 'selection': CHECKPOINT_SELECTION,
           'crop_config_sha256': sha256(args.crops / 'config.json'),
           'manifest_sha256': {s: sha256(args.crops / f'{s}.csv') for s in ('train', 'val', 'test')},
           'counts': {s: len(rows[s]) for s in rows}, 'test_used_for_feature_extraction_or_selection': False,
           'limitations': ['Small development set; not independent evaluation.',
                           'Weak video labels inherited by frames; manual review not complete.',
                           'Rights remain NOT_VERIFIED; experimental artifact, not cleared for deployment.',
                           'Frozen-backbone head fine-tune only; does not implement temporal modeling.',
                           'Production checkpoint is not modified or automatically replaced.']}
    (args.output / 'run.json').write_text(json.dumps(run, indent=2), encoding='utf-8')
    start = time.perf_counter()
    features = {}
    for split in ('train', 'val'):
        def progress(done, total):
            if done % 20 == 0 or done == total:
                print(f'{split} features {done}/{total}', flush=True)
        features[split] = extract_features(model, args.crops, rows[split], args.batch_size, args.device, progress)
    feature_seconds = time.perf_counter() - start
    torch.save({'features': features, 'manifest_sha256': run['manifest_sha256'],
                'pretrained_sha256': CHECKPOINT_SHA256}, args.output / 'features.pt')
    report = fit_head(model.last_linear, features['train'], rows['train'], features['val'], rows['val'], args.epochs, args.lr)
    state = {'backbone.' + k: v.detach().cpu() for k, v in model.state_dict().items()}
    checkpoint = args.output / 'experimental_best.pth'
    torch.save(state, checkpoint)
    # Reload strictly: verify the saved artifact has all model tensors and the selected head.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('backbone.'): v for k, v in saved.items()}, strict=True)
    report.update(feature_seconds=round(feature_seconds, 3), wall_seconds=round(time.perf_counter()-start, 3),
                  checkpoint_sha256=sha256(checkpoint), checkpoint_bytes=checkpoint.stat().st_size,
                  checkpoint_strict_reload=True, test_evaluated=False, production_updated=False)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
