"""Train frozen-Xception heads on verified legacy MoMo videos; no web update."""
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.training import (load_crop_rows, read_crop, sha256, video_metrics,
    better_checkpoint, video_balanced_weights, CHECKPOINT_SELECTION)
from backend.app.services.deepfake_detector import XceptionDetector, CHECKPOINT_SHA256
from backend.app.services.regional_detector import DEFAULT_MANIFEST


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def match_features(old_rows, retained_rows, features):
    indices = {r['crop_path']: (i, r['crop_sha256']) for i, r in enumerate(old_rows)}
    if len(indices) != len(old_rows) or features.shape != (len(old_rows), 2048):
        raise ValueError('Invalid source feature cache')
    chosen = []
    for row in retained_rows:
        index, digest = indices[row['crop_path']]
        if digest != row['crop_sha256']:
            raise ValueError('Retained crop differs from cached source')
        chosen.append(index)
    return features[chosen]


def evaluate(head, features, rows):
    with torch.no_grad():
        scores = head(features).softmax(1)[:, 1].tolist()
    return video_metrics(scores, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('zip', 'archive', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error('Output must be new and epochs positive')
    args.output.mkdir(parents=True)
    # Archive metadata is evidence only. No extracted README or script is executed.
    with zipfile.ZipFile(args.zip) as archive:
        entries = archive.namelist()
        if len(set(entries)) != len(entries):
            raise ValueError('Duplicate ZIP entries')
        metadata = list(csv.DictReader(io.StringIO(archive.read('metadata.csv').decode('utf-8-sig'))))
        by_id = {}
        for row in metadata:
            source = (args.archive/'data/raw'/row['path']).resolve()
            if not source.is_relative_to((args.archive/'data/raw').resolve()):
                raise ValueError('Unsafe source path')
            digest = hashlib.sha256(archive.read(row['path'])).hexdigest()
            if sha256(source) != digest:
                raise ValueError('ZIP differs from audited media; re-audit before training')
            if row.get('sha256') and row['sha256'] != digest:
                raise ValueError('ZIP declared media hash differs')
            by_id[row['id']] = digest
    crops = args.archive/'data/processed/momo-face-crops-reviewed-v2'
    original = args.archive/'data/processed/momo-face-crops-v1'
    rows, old = load_crop_rows(crops), load_crop_rows(original)
    for split in ('train', 'val'):
        for row in rows[split]:
            if by_id[row['source_video_id']] != row['source_sha256']:
                raise ValueError('Retained manifest source differs from supplied ZIP')
            read_crop(crops, row)
    cache_path = args.archive/'outputs/training/xception-head-v1/features.pt'
    cache = torch.load(cache_path, weights_only=True)
    if cache['manifest_sha256'] != {s: sha256(original/f'{s}.csv') for s in ('train', 'val', 'test')}:
        raise ValueError('Original feature cache manifest changed')
    if cache['pretrained_sha256'] != CHECKPOINT_SHA256 or set(cache['features']) != {'train', 'val'}:
        raise ValueError('Unexpected encoder or test feature cache')
    new_config = json.loads((crops/'config.json').read_text(encoding='utf-8'))
    old_config = json.loads((original/'config.json').read_text(encoding='utf-8'))
    if new_config['preprocessing'] != old_config['preprocessing']:
        raise ValueError('Reviewed preprocessing changed')
    features = {s: match_features(old[s], rows[s], cache['features'][s]) for s in ('train', 'val')}
    torch.set_num_threads(4)
    engine = XceptionDetector(device='cpu', threads=4)
    engine.model.eval().requires_grad_(False)
    # Recompute four crops to validate the old full-face cache before reusing it.
    cache_errors = []
    with torch.no_grad():
        for split in ('train', 'val'):
            chosen = [0, len(rows[split])-1]
            batch = torch.stack([read_crop(crops, rows[split][i]) for i in chosen])
            actual = F.adaptive_avg_pool2d(F.relu(engine.model.features(batch)), 1).flatten(1)
            torch.testing.assert_close(actual, features[split][chosen], atol=1e-5, rtol=1e-5)
            cache_errors.append(float((actual-features[split][chosen]).abs().max()))
    plan = {'purpose': 'LEGACY_MOMO_REVIEWED_VIDEO_DEVELOPMENT_NOT_INDEPENDENT_TEST',
        'zip_sha256': sha256(args.zip), 'media_verified_against_archive': len(metadata),
        'encoder_sha256': CHECKPOINT_SHA256, 'feature_cache_sha256': sha256(cache_path),
        'script_sha256': sha256(Path(__file__)),
        'deployment_manifest_sha256': sha256(DEFAULT_MANIFEST),
        'manifest_sha256': {s: sha256(crops/f'{s}.csv') for s in ('train', 'val', 'test')},
        'crop_config_sha256': sha256(crops/'config.json'),
        'training': {'architecture': 'Xception frozen encoder + trainable 2048-to-2 linear head',
            'initialization': 'same verified pretrained head for each seed', 'epochs_max': args.epochs,
            'seeds': [42, 43, 44], 'batch_frames': 32, 'optimizer': 'AdamW', 'lr': 1e-4,
            'weight_decay': 1e-4, 'patience': 5, 'selection': CHECKPOINT_SELECTION,
            'sample_weights': 'equal video weight within each class, equal class weight'},
        'counts': {s: {'crops': len(rows[s]), 'videos': len({r['source_video_id'] for r in rows[s]})}
                   for s in ('train', 'val')}, 'images_excluded': 100,
        'test_features_extracted': False, 'test_evaluated': False, 'production_updated': False,
        'rights_status': 'NOT_VERIFIED; inherited source metadata, not cleared for deployment/distribution',
        'limitations': ['All legacy data previously observed; test not independent of pretrained FF++ exposure.',
            'Video source labels are weak labels for frames; no manipulated-region masks.',
            'Only 5 validation videos; no independent generalization or calibrated probability claim.',
            'Custom-video diagnostic is observed development and never used for checkpoint selection.']}
    save(args.output/'plan.json', plan)
    custom_crops = args.archive/'data/processed/custom-v3-development-v1'
    custom_rows = load_crop_rows(custom_crops)
    custom_path = args.archive/'outputs/training/custom-v3-head-v1/features.pt'
    custom_cache = torch.load(custom_path, weights_only=True)
    if (custom_cache['pretrained_sha256'] != CHECKPOINT_SHA256 or custom_cache['manifest_sha256'] !=
            {s: sha256(custom_crops/f'{s}.csv') for s in ('train', 'val', 'test')}):
        raise ValueError('Custom diagnostic cache mismatch')
    baseline_head = copy.deepcopy(engine.model.last_linear).cpu()
    report = {'baseline_validation': evaluate(baseline_head, features['val'], rows['val']),
              'baseline_custom_diagnostic': evaluate(baseline_head, custom_cache['features']['val'], custom_rows['val']),
              'experiments': {}}
    labels = torch.tensor([int(r['label']) for r in rows['train']])
    weights = video_balanced_weights(rows['train'])
    selected_heads = []
    for seed in (42, 43, 44):
        head = copy.deepcopy(baseline_head).requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed)
        best = copy.deepcopy(head.state_dict())
        best_metrics = evaluate(head, features['val'], rows['val'])
        best_epoch, stale, history = 0, 0, []
        for epoch in range(1, args.epochs+1):
            order = torch.randperm(len(rows['train']), generator=generator)
            loss_total = 0.
            for offset in range(0, len(order), 32):
                chosen = order[offset:offset+32]
                optimizer.zero_grad()
                terms = F.cross_entropy(head(features['train'][chosen]), labels[chosen], reduction='none')*weights[chosen]
                loss = terms.sum()*len(rows['train'])/len(chosen)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.)
                optimizer.step()
                loss_total += float(terms.detach().sum())
            current = evaluate(head, features['val'], rows['val'])
            history.append({'epoch': epoch, 'weighted_train_loss': loss_total, 'validation': current})
            if better_checkpoint(current, best_metrics):
                best, best_metrics, best_epoch, stale = copy.deepcopy(head.state_dict()), current, epoch, 0
            else:
                stale += 1
            if stale >= 5:
                break
        head.load_state_dict(best, strict=True)
        path = args.output/f'momo-reviewed-head-seed{seed}.pt'
        torch.save({'head_state_dict': head.state_dict(), 'encoder_sha256': CHECKPOINT_SHA256,
                    'seed': seed, 'plan_sha256': sha256(args.output/'plan.json')}, path)
        reloaded = copy.deepcopy(baseline_head)
        reloaded.load_state_dict(torch.load(path, weights_only=True)['head_state_dict'], strict=True)
        assert evaluate(reloaded, features['val'], rows['val']) == best_metrics
        selected_heads.append(reloaded)
        report['experiments'][str(seed)] = {'best_epoch': best_epoch, 'epochs_run': len(history),
            'checkpoint_sha256': sha256(path), 'history': history, 'selected_validation': best_metrics,
            'selected_train': evaluate(reloaded, features['train'], rows['train']),
            'custom_diagnostic': evaluate(reloaded, custom_cache['features']['val'], custom_rows['val'])}
        save(args.output/'report.json', report)
        print(f'Seed {seed}: selected epoch={best_epoch}; validation={best_metrics["binary_accuracy"]:.3f}', flush=True)
    with torch.no_grad():
        for name, x, records in [('validation', features['val'], rows['val']),
                                ('custom_diagnostic', custom_cache['features']['val'], custom_rows['val'])]:
            scores = torch.stack([head(x).softmax(1)[:, 1] for head in selected_heads]).mean(0).tolist()
            report['ensemble_'+name] = video_metrics(scores, records)
    report.update(production_updated=False, test_evaluated=False, independent_test_performed=False,
                  fresh_cache_verification_max_errors=cache_errors, cached_encoder_only=True)
    save(args.output/'report.json', report)
    assert sha256(ROOT/'backend/models/xception_best.pth') == CHECKPOINT_SHA256
    assert sha256(DEFAULT_MANIFEST) == plan['deployment_manifest_sha256']
    save(args.output/'verification.json', {'checkpoints_strict_reloaded': 3, 'media_hashes_verified': len(metadata),
        'test_evaluated': False, 'production_updated': False, 'fresh_cache_verification_max_errors': cache_errors})
    print('Completed MoMo video head training; web model unchanged.', flush=True)


if __name__ == '__main__':
    main()
