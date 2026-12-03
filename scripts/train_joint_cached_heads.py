"""Bounded, development-only custom/SDFVD comparison; never changes web models."""
import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.training import load_crop_rows, read_crop, sha256, video_metrics
from backend.region_training import load_development
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256


def evaluate(scores, rows):
    result = video_metrics(scores, rows)
    predictions = result['predictions']
    real = [p for p in predictions if p['source_label'] == 0]
    fake = [p for p in predictions if p['source_label'] == 1]
    result.update(
        binary_fpr=sum(p['fake_score'] >= .5 for p in real) / len(real),
        alert_tpr=sum(p['fake_score'] >= .7 for p in fake) / len(fake),
        alert_fpr=sum(p['fake_score'] >= .7 for p in real) / len(real),
        uncertain_rate=sum(p['label'] == 'UNCERTAIN' for p in predictions) / len(predictions),
        auc=float(np.mean([float(f['fake_score'] > r['fake_score']) +
                           .5 * (f['fake_score'] == r['fake_score']) for f in fake for r in real])),
    )
    return result


def loss_weights(rows):
    """Equal domain, then class, then video, then frames within each video."""
    frames = Counter((r['domain'], r['source_video_id']) for r in rows)
    videos = {(r['domain'], r['source_video_id']): int(r['label']) for r in rows}
    classes = Counter((domain, label) for (domain, _), label in videos.items())
    if any(classes[(domain, y)] == 0 for domain, _ in videos for y in (0, 1)):
        raise ValueError('Every training domain needs both labels')
    weights = torch.tensor([1 / (frames[(r['domain'], r['source_video_id'])] *
                                classes[(r['domain'], int(r['label']))]) for r in rows])
    return weights / weights.sum()


def load_inputs(archive):
    custom = archive / 'data/processed/custom-v3-development-v1'
    rows = load_crop_rows(custom)
    if rows['test']:
        raise ValueError('This experiment must not access test')
    full_cache = archive / 'outputs/training/custom-v3-head-v1/features.pt'
    cached = torch.load(full_cache, map_location='cpu', weights_only=True)
    hashes = {s: sha256(custom / f'{s}.csv') for s in ('train', 'val', 'test')}
    if cached['manifest_sha256'] != hashes or cached['pretrained_sha256'] != CHECKPOINT_SHA256:
        raise ValueError('Custom full cache contract mismatch')
    region_cache = archive / 'outputs/feature-cache/custom-four-branch-v1'
    contract = json.loads((region_cache / 'contract.json').read_text())
    expected = {'manifests': hashes, 'pretrained_sha256': CHECKPOINT_SHA256,
                'full_cache_sha256': sha256(full_cache),
                'crop_config_sha256': sha256(custom / 'config.json'),
                'region_code_sha256': sha256(ROOT / 'backend/app/services/face_regions.py')}
    if any(contract[k] != v for k, v in expected.items()):
        raise ValueError('Custom regional cache contract mismatch')
    combined = rows['train'] + rows['val']
    regional = []
    for offset in range(0, len(combined), 2):
        chosen = combined[offset:offset + 2]
        for row in chosen:
            read_crop(custom, row)
        batch = torch.load(region_cache / f'batch-{offset:05d}.pt', weights_only=True)
        if batch['paths'] != [r['crop_path'] for r in chosen]:
            raise ValueError('Custom cache order mismatch')
        regional.append(batch['regional'])
    regional = torch.cat(regional)
    boundary = len(rows['train'])
    data = {'custom': {s: {'rows': [dict(r, domain='custom') for r in rows[s]],
                          'full': cached['features'][s],
                          'regional': regional[:boundary] if s == 'train' else regional[boundary:]}
                       for s in ('train', 'val')}}
    regions = archive / 'data/processed/multi-region-sdfvd-v1'
    manifests = archive / 'data/manifests/sdfvd-multiregion-development-v1'
    source, splits = load_development(regions, manifests)
    cache = archive / 'outputs/feature-cache/sdfvd-three-regions-v1'
    sdf_contract = json.loads((cache / 'contract.json').read_text())
    if (sdf_contract['checkpoint_sha256'] != CHECKPOINT_SHA256 or
            sdf_contract['feature_order'] != ['full', 'eyes', 'mouth'] or
            sdf_contract['source_region_manifest_sha256'] != sha256(regions / 'ready.csv') or
            sdf_contract['region_config_sha256'] != sha256(regions / 'config.json')):
        raise ValueError('SDFVD cache contract mismatch')
    chunks = []
    for offset in range(0, len(source), 2):
        chosen = source.rows[offset:offset + 2]
        for i in range(offset, offset + len(chosen)):
            source[i]  # Validate region bytes, dimensions and RGB modes.
        saved = torch.load(cache / f'batch-{offset:05d}.pt', weights_only=True)
        if saved['crop_paths'] != [r['crop_path'] for r in chosen]:
            raise ValueError('SDFVD cache order mismatch')
        chunks.append(saved['features'])
    features = torch.cat(chunks)
    indexes = {r['crop_path']: i for i, r in enumerate(source.rows)}
    data['sdfvd'] = {}
    for split, dataset in splits.items():
        selected = features[[indexes[r['crop_path']] for r in dataset.rows]]
        data['sdfvd'][split] = {'rows': [dict(r, domain='sdfvd') for r in dataset.rows],
                                  'full': selected[:, :2048], 'regional': selected[:, 2048:]}
    # Exact crop/source duplicates across domains or splits fail; this does NOT prove identity disjointness.
    seen = {}
    for domain, splits in data.items():
        for split, sample in splits.items():
            for row in sample['rows']:
                for key in ('crop_sha256', 'source_sha256'):
                    tag = (key, row[key])
                    if tag in seen and seen[tag] != (domain, split):
                        raise ValueError('Cross-domain/split exact hash overlap')
                    seen[tag] = (domain, split)
            for branch, width in (('full', 2048), ('regional', 4096)):
                value = sample[branch]
                if value.shape != (len(sample['rows']), width) or not torch.isfinite(value).all():
                    raise ValueError('Invalid cached feature dimensions/values')
    inputs = {f'custom/{s}.csv': h for s, h in hashes.items()}
    inputs.update({f'sdfvd/{s}.csv': sha256(manifests / f'{s}.csv') for s in ('train', 'val')})
    inputs.update({'custom_regional_contract': sha256(region_cache / 'contract.json'),
                   'sdfvd_regional_contract': sha256(cache / 'contract.json')})
    return data, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output must be new')
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(4)
    plan = {'created_at': datetime.now(timezone(timedelta(hours=7))).isoformat(),
            'seeds': [42, 43, 44], 'branches': ['full', 'regional'],
            'regimes': ['custom_only', 'joint'], 'max_epochs': 40, 'patience': 8,
            'lr': .001, 'weight_decay': .01, 'hard_time_limit_seconds': 2700,
            'selection': 'equal-domain validation video balanced accuracy at .5, ties lower macro log loss; includes epoch 0',
            'thresholds': {'binary': .5, 'real_max': .3, 'fake_min': .7},
            'loss': 'domain/class/video/frame balanced cross entropy',
            'normalization': 'train weighted mean/std, min std .001, clamp [-6,6]',
            'test_evaluated': False, 'production_updated': False,
            'limitations': ['Both validation sets were previously observed development data.',
                           'Hash disjointness is not person/donor disjointness.',
                           'Input rights remain subject to existing source review.',
                           'Cached crop comparison is not a fresh end-to-end video benchmark.']}
    (args.output / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    data, inputs = load_inputs(args.archive)
    report = {'plan': plan, 'inputs_sha256': inputs,
              'script_sha256': sha256(Path(__file__)), 'encoder_sha256': CHECKPOINT_SHA256,
              'torch_version': str(torch.__version__), 'device': 'cpu', 'counts': {}, 'runs': [], 'ensembles': {}}
    for domain, splits in data.items():
        report['counts'][domain] = {s: {'crops': len(v['rows']),
            'videos': len({r['source_video_id'] for r in v['rows']})} for s, v in splits.items()}
    print(json.dumps({'verified_counts': report['counts']}), flush=True)
    for branch in plan['branches']:
        for regime in plan['regimes']:
            domains = ['custom'] if regime == 'custom_only' else ['custom', 'sdfvd']
            train = torch.cat([data[d]['train'][branch] for d in domains])
            rows = sum((data[d]['train']['rows'] for d in domains), [])
            weights = loss_weights(rows)
            targets = torch.tensor([int(r['label']) for r in rows])
            mean = (train * weights[:, None]).sum(0)
            std = (((train - mean).square() * weights[:, None]).sum(0)).sqrt().clamp_min(.001)
            x = ((train - mean) / std).clamp(-6, 6)
            val = {d: ((data[d]['val'][branch] - mean) / std).clamp(-6, 6) for d in data}
            ensemble = {d: [] for d in data}
            for seed in plan['seeds']:
                torch.manual_seed(seed)
                head = nn.Linear(train.shape[1], 2)
                optimizer = torch.optim.AdamW(head.parameters(), lr=plan['lr'], weight_decay=plan['weight_decay'])

                def validate():
                    with torch.no_grad():
                        return {d: evaluate(torch.softmax(head(v), 1)[:, 1].tolist(), data[d]['val']['rows'])
                                for d, v in val.items()}

                def rank(metrics):
                    # Control selects on custom only; joint selects equal-domain macro validation.
                    return (np.mean([metrics[d]['balanced_accuracy'] for d in domains]),
                            -np.mean([metrics[d]['video_log_loss'] for d in domains]))

                initial = validate()
                best_metrics, best_epoch, stale = initial, 0, 0
                best_state = copy.deepcopy(head.state_dict())
                history = []
                for epoch in range(1, plan['max_epochs'] + 1):
                    if time.perf_counter() - started > plan['hard_time_limit_seconds']:
                        raise TimeoutError('Experiment time limit exceeded; web unchanged')
                    optimizer.zero_grad()
                    loss = (F.cross_entropy(head(x), targets, reduction='none') * weights).sum()
                    loss.backward()
                    optimizer.step()
                    metrics = validate()
                    history.append({'epoch': epoch, 'train_loss': float(loss.detach()), 'rank': rank(metrics)})
                    if rank(metrics) > rank(best_metrics):
                        best_metrics, best_epoch, stale = metrics, epoch, 0
                        best_state = copy.deepcopy(head.state_dict())
                    else:
                        stale += 1
                    if stale >= plan['patience']:
                        break
                head.load_state_dict(best_state, strict=True)
                filename = f'{branch}-{regime}-seed{seed}.pt'
                torch.save({'state_dict': best_state, 'mean': mean, 'std': std,
                            'branch': branch, 'labels': {'REAL': 0, 'FAKE': 1}}, args.output / filename)
                restored = torch.load(args.output / filename, weights_only=True, map_location='cpu')
                reloaded = nn.Linear(train.shape[1], 2)
                reloaded.load_state_dict(restored['state_dict'], strict=True)
                if restored['labels'] != {'REAL': 0, 'FAKE': 1} or restored['branch'] != branch:
                    raise ValueError('Saved checkpoint metadata mismatch')
                torch.testing.assert_close(restored['mean'], mean, rtol=0, atol=0)
                torch.testing.assert_close(restored['std'], std, rtol=0, atol=0)
                with torch.no_grad():
                    for d, v in val.items():
                        torch.testing.assert_close(reloaded(v), head(v), rtol=0, atol=0)
                        ensemble[d].append(torch.softmax(head(v), 1)[:, 1])
                report['runs'].append({'branch': branch, 'regime': regime, 'seed': seed,
                    'best_epoch': best_epoch, 'initial': initial, 'selected': best_metrics, 'history': history,
                    'checkpoint': filename, 'sha256': sha256(args.output / filename),
                    'bytes': (args.output / filename).stat().st_size, 'strict_reload_exact': True})
                print(f'{branch} {regime} seed{seed} epoch{best_epoch}', flush=True)
            key = f'{branch}-{regime}'
            report['ensembles'][key] = {d: evaluate(torch.stack(v).mean(0).tolist(), data[d]['val']['rows'])
                                         for d, v in ensemble.items()}
    manifest = json.loads((ROOT / 'configs/models/regional-ensemble-v1.json').read_text(encoding='utf-8'))
    deployed = {d: [] for d in data}
    for member in manifest['members']:
        path = ROOT / member['path']
        if sha256(path) != member['sha256']:
            raise ValueError('Deployed head hash mismatch')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        if saved['mode'] != 'both' or saved['input_contract']['pretrained_sha256'] != CHECKPOINT_SHA256:
            raise ValueError('Deployed checkpoint contract mismatch')
        state = saved['state_dict']
        for d in data:
            features = ((data[d]['val']['regional'] - state['mean']) / state['std']).clamp(-6, 6)
            deployed[d].append(torch.softmax(F.linear(features, state['head.weight'], state['head.bias']), 1)[:, 1])
    report['ensembles']['deployed-regional'] = {d: evaluate(torch.stack(v).mean(0).tolist(), data[d]['val']['rows'])
                                               for d, v in deployed.items()}
    report['elapsed_seconds'] = time.perf_counter() - started
    report['finished_at'] = datetime.now(timezone(timedelta(hours=7))).isoformat()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'elapsed_seconds': report['elapsed_seconds'], 'metrics': {
        k: {d: {m: v[m] for m in ('binary_accuracy', 'auc', 'alert_tpr', 'alert_fpr', 'uncertain_rate')}
                for d, v in values.items()} for k, values in report['ensembles'].items()}}), flush=True)


if __name__ == '__main__':
    main()
