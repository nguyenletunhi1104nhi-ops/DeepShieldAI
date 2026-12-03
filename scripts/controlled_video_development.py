"""Matched video compression/resize development experiment; never promotes a model."""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.training import load_crop_rows, read_crop, sha256, video_metrics, better_checkpoint
from backend.video_evaluation import audit_split, read_rows, video_summary
from backend.app.services.deepfake_detector import XceptionDetector, CHECKPOINT_SHA256
from backend.app.services.face_regions import extract_regions
from backend.app.services.regional_detector import RegionalDetector, DEFAULT_MANIFEST
from backend.app.services.video_normalization import normalize_video, ffmpeg_binary

VARIANTS = ('original', 'h264_crf32', 'half_resolution_crf20')
SEEDS = (42, 43, 44)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fixed_crop(frame, row):
    """Use integer saved geometry, never rounded bbox or redetected landmarks."""
    if list(frame.shape[1::-1]) != json.loads(row['source_size_wh']):
        raise ValueError('Decoded dimensions changed')
    x1, y1, x2, y2 = json.loads(row['crop_xyxy_clipped'])
    crop = cv2.copyMakeBorder(frame[y1:y2, x1:x2],
                             *json.loads(row['padding_tblr']), cv2.BORDER_REFLECT_101)
    return cv2.cvtColor(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


def transcode(source, destination, variant, width, height):
    command = [ffmpeg_binary('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
               '-threads', '2', '-filter_threads', '1', '-i', str(source), '-map', '0:v:0', '-an']
    if variant == 'half_resolution_crf20':
        # Restore dimensions so detections/crop coordinates stay fixed.
        command += ['-vf', f'scale={max(2, width//4*2)}:{max(2, height//4*2)}:flags=area,'
                    f'scale={width}:{height}:flags=bicubic']
    elif variant != 'h264_crf32':
        raise ValueError('Unknown encoding variant')
    command += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf',
                '32' if variant == 'h264_crf32' else '20', '-pix_fmt', 'yuv420p',
                '-threads', '2', '-n', str(destination)]
    subprocess.run(command, check=True, capture_output=True, timeout=90)


def feature_rows(video, rows, engine, crops, verify_original):
    cap = cv2.VideoCapture(str(video))
    outputs = {'full': [], 'regional': []}
    try:
        for offset in range(0, len(rows), 2):
            tensors = {key: [] for key in ('full', 'eyes', 'mouth')}
            for row in rows[offset:offset+2]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(row['frame_index']))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Missing matched frame; experiment stops instead of dropping it')
                rgb = fixed_crop(frame, row)
                if verify_original:
                    read_crop(crops, row)  # validates hash/shape
                    with Image.open(crops/row['crop_path']) as image:
                        np.testing.assert_array_equal(rgb, np.asarray(image))
                regions = extract_regions(rgb, row)
                if not regions['three_regions_ready']:
                    raise ValueError('Invalid ROI; no silent fallback')
                for name, pixels in [('full', rgb), *regions['images'].items()]:
                    if name in tensors:
                        value = ((pixels.astype(np.float32)/255-.5)/.5).transpose(2, 0, 1)
                        tensors[name].append(torch.from_numpy(np.ascontiguousarray(value)))
            features = {}
            with torch.inference_mode():
                for name, values in tensors.items():
                    inputs = torch.stack(values).contiguous(memory_format=torch.channels_last)
                    features[name] = F.adaptive_avg_pool2d(F.relu(engine.model.features(inputs)), 1).flatten(1).cpu()
            outputs['full'].append(features['full'])
            outputs['regional'].append(torch.cat([features['eyes'], features['mouth']], 1))
    finally:
        cap.release()
    return {key: torch.cat(value) for key, value in outputs.items()}


def metrics(predictions):
    return video_summary([dict(status='SUCCESS', **p) for p in predictions])


def prediction(video, label, score):
    return {'source_video_id': video, 'source_label': label, 'fake_score': score,
            'binary_label': 'FAKE' if score >= .5 else 'REAL',
            'label': 'REAL' if score <= .3 else 'FAKE' if score >= .7 else 'UNCERTAIN'}


class MatchedHead(nn.Module):
    """Same linear architecture/loss/aggregation; input dimension is the ablated factor."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', mean.clone())
        self.register_buffer('std', std.clone())
        self.head = nn.Linear(len(mean), 2)

    def forward(self, features):
        values = ((features-self.mean)/self.std).clamp(-6, 6)
        probabilities = self.head(values).softmax(1).mean(0)
        return probabilities.clamp_min(1e-7).log()


def evaluate(head, clips, branch, variant):
    rows = []
    head.eval()
    with torch.no_grad():
        for clip in clips:
            score = float(head(clip['features'][variant][branch]).softmax(0)[1])
            rows.append(prediction(clip['video'], clip['label'], score))
    return rows


def selection_metrics(predictions):
    return video_metrics([p['fake_score'] for p in predictions],
                         [{'source_video_id': p['source_video_id'], 'label': str(p['source_label'])}
                          for p in predictions])


def train(clips, output, epochs):
    report = {}
    for branch in ('full', 'regional'):
        original = torch.cat([c['features']['original'][branch] for c in clips['train']])
        mean = original.mean(0)
        std = original.std(0, unbiased=False).clamp_min(1e-3)
        for seed in SEEDS:
            torch.manual_seed(seed)
            init = MatchedHead(mean, std).state_dict()
            generator = torch.Generator().manual_seed(seed+1000)
            orders = [torch.randperm(len(clips['train']), generator=generator) for _ in range(epochs)]
            for regime in ('clean', 'balanced_transforms'):
                head = MatchedHead(mean, std)
                head.load_state_dict(init)
                optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
                best = copy.deepcopy(head.state_dict())
                best_metrics = selection_metrics(evaluate(head, clips['val'], branch, 'original'))
                best_epoch = 0
                history = []
                for epoch, order in enumerate(orders, 1):
                    head.train()
                    for offset in range(0, len(order), 4):
                        selected = [clips['train'][i] for i in order[offset:offset+4].tolist()]
                        optimizer.zero_grad()
                        # Same transform for REAL/FAKE members of a pair, no label-dependent augmentation.
                        values = [head(c['features'][VARIANTS[(epoch-1+int(c['pair'].rsplit('_', 1)[1])) % 3]
                                       if regime == 'balanced_transforms' else 'original'][branch]) for c in selected]
                        loss = F.nll_loss(torch.stack(values), torch.tensor([c['label'] for c in selected]))
                        loss.backward()
                        nn.utils.clip_grad_norm_(head.parameters(), 1.)
                        optimizer.step()
                    current = selection_metrics(evaluate(head, clips['val'], branch, 'original'))
                    history.append({'epoch': epoch, 'validation': current})
                    if better_checkpoint(current, best_metrics):
                        best = copy.deepcopy(head.state_dict())
                        best_metrics, best_epoch = current, epoch
                head.load_state_dict(best)
                path = output/f'{branch}-{regime}-seed{seed}.pt'
                torch.save({'state_dict': best, 'branch': branch, 'regime': regime, 'seed': seed}, path)
                reloaded = MatchedHead(mean, std)
                reloaded.load_state_dict(torch.load(path, weights_only=True)['state_dict'], strict=True)
                evaluations = {v: evaluate(reloaded, clips['val'], branch, v) for v in VARIANTS}
                assert evaluations['original'] == evaluate(head, clips['val'], branch, 'original')
                key = f'{branch}-{regime}-seed{seed}'
                report[key] = {'branch': branch, 'regime': regime, 'seed': seed, 'best_epoch': best_epoch,
                               'parameters': sum(p.numel() for p in head.parameters()),
                               'checkpoint_sha256': sha256(path), 'history': history,
                               'predictions': evaluations, 'metrics': {v: metrics(p) for v, p in evaluations.items()}}
                save(output/'training.json', report)
                print(f'{key}: selected epoch {best_epoch}', flush=True)
    ensembles = {}
    for branch in ('full', 'regional'):
        for regime in ('clean', 'balanced_transforms'):
            selected = [report[f'{branch}-{regime}-seed{s}'] for s in SEEDS]
            evaluations = {}
            for variant in VARIANTS:
                grouped = defaultdict(list)
                for item in selected:
                    for p in item['predictions'][variant]:
                        grouped[(p['source_video_id'], p['source_label'])].append(p['fake_score'])
                evaluations[variant] = [prediction(video, label, float(np.mean(scores)))
                                        for (video, label), scores in sorted(grouped.items())]
            ensembles[f'{branch}-{regime}'] = {'predictions': evaluations,
                'metrics': {v: metrics(p) for v, p in evaluations.items()}}
    return ensembles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--frames-per-video', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.frames_per_video < 4 or (args.output.exists() and not args.resume):
        parser.error('Use a new output or explicit --resume; epochs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output/'features'
    cache.mkdir(exist_ok=True)
    crops = args.archive/'data/processed/custom-v3-development-v1'
    media = args.archive/'data/custom/DeepShield_FaceSwap_Dataset_v1'
    split_rows = load_crop_rows(crops)
    if split_rows['test']:
        raise ValueError('This experiment must never consume test data')
    groups = defaultdict(list)
    for split in ('train', 'val'):
        for row in split_rows[split]:
            groups[(split, row['source_video_id'])].append(row)
    frozen = {'purpose': 'OBSERVED_DEVELOPMENT_NOT_INDEPENDENT_TEST', 'seeds': list(SEEDS),
        'frames_per_video': args.frames_per_video,
        'sampling': 'uniform indices in existing valid crop manifest, fixed across every variant/head',
        'variants': list(VARIANTS), 'epochs': args.epochs, 'script_sha256': sha256(Path(__file__)),
        'encoder_sha256': CHECKPOINT_SHA256, 'deployment_manifest_sha256': sha256(DEFAULT_MANIFEST),
        'manifest_sha256': {s: sha256(crops/f'{s}.csv') for s in ('train', 'val', 'test')},
        'roi_code_sha256': sha256(ROOT/'backend/app/services/face_regions.py'),
        'crop_config_sha256': sha256(crops/'config.json'),
        'selection': 'original validation video balanced accuracy at .5, tie log loss; includes epoch 0',
        'statistics': 'original train features only; same statistics in both training regimes',
        'thresholds': {'real': .3, 'fake': .7, 'binary_metric_only': .5},
        'fixed_geometry': True, 'production_updated': False,
        'limitations': ['Previously inspected validation; no independent test available.',
            'Bounded uniformly sampled valid frames; not full production sampling or a new web benchmark.',
            'Additional encoding does not remove historical codec/tool differences.',
            'Fixed saved geometry isolates classifier sensitivity; not detector or end-to-end robustness.',
            'No per-frame manipulation masks; FAKE frames may contain unmodified facial regions.',
            'Different feature dimensions imply different linear-head parameter counts.',
            'No tool attribution or verified cross-role biometric identity separation.']}
    plan = args.output/'plan.json'
    if plan.exists() and json.loads(plan.read_text(encoding='utf-8')) != frozen:
        raise ValueError('Plan changed; do not reuse cached features')
    save(plan, frozen)
    save(args.output/'test-audit.json', {
        'test': audit_split(split_rows['test'], split_rows['train']+split_rows['val']),
        'reserve': audit_split(read_rows(crops/'reserved.csv'), split_rows['train']+split_rows['val']),
        'independent_test_performed': False})
    torch.set_num_threads(4)
    engine = XceptionDetector(device='cpu', threads=4)
    engine.model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    deployed = RegionalDetector(encoder=engine)
    clips = {'train': [], 'val': []}
    metadata = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='matched-', dir=args.output) as tmp:
        for (split, video), rows in sorted(groups.items()):
            rows.sort(key=lambda r: int(r['frame_index']))
            chosen = np.linspace(0, len(rows)-1, min(args.frames_per_video, len(rows)), dtype=int)
            rows = [rows[i] for i in chosen]
            if len(rows) < 4:
                raise ValueError('Too few original valid frames')
            source = (media/rows[0]['source_path']).resolve()
            if not source.is_relative_to(media.resolve()) or sha256(source) != rows[0]['source_sha256']:
                raise ValueError('Missing/changed source video')
            for row in rows:
                read_crop(crops, row)
            probe = subprocess.run([ffmpeg_binary('ffprobe'), '-v', 'error', '-show_entries',
                'stream=codec_name,codec_type,width,height,avg_frame_rate,bit_rate:format=duration,bit_rate',
                '-of', 'json', str(source)], capture_output=True, check=True, timeout=20)
            metadata.append({'video': video, 'label': int(rows[0]['label']), 'split': split,
                             'source_sha256': sha256(source), 'probe': json.loads(probe.stdout)})
            path = cache/f'{split}-{Path(video).stem}.pt'
            contract = {'crop_hashes': [r['crop_sha256'] for r in rows],
                        'source_sha256': rows[0]['source_sha256'], 'plan_sha256': sha256(plan)}
            if path.exists():
                saved = torch.load(path, weights_only=True)
                if saved['contract'] != contract:
                    raise ValueError('Feature cache contract differs')
                features = saved['features']
            else:
                normalized = Path(tmp)/'normalized.mp4'
                normalize_video(source, normalized)
                width, height = json.loads(rows[0]['source_size_wh'])
                features = {}
                for variant in VARIANTS:
                    altered = Path(tmp)/'altered.mp4'
                    if variant != 'original':
                        transcode(normalized, altered, variant, width, height)
                    features[variant] = feature_rows(normalized if variant == 'original' else altered,
                                                     rows, engine, crops, variant == 'original')
                    altered.unlink(missing_ok=True)
                normalized.unlink()
                torch.save({'contract': contract, 'features': features}, path)
            for variant in VARIANTS:
                for branch, size in (('full', 2048), ('regional', 4096)):
                    value = features[variant][branch]
                    if value.shape != (len(rows), size) or not torch.isfinite(value).all():
                        raise ValueError('Invalid cached features')
            clips[split].append({'video': video, 'label': int(rows[0]['label']),
                                 'pair': rows[0]['pair_id'], 'features': features})
            save(args.output/'source-metadata.json', metadata)
            save(args.output/'progress.json', {'stage': 'features', 'videos_complete': len(metadata),
                                             'videos_total': len(groups), 'seconds': time.perf_counter()-start})
            print(f'Features {len(metadata)}/{len(groups)}: {video}', flush=True)
    current = {}
    for variant in VARIANTS:
        predictions = []
        for clip in clips['val']:
            features = clip['features'][variant]['regional']
            with torch.no_grad():
                scores = [head.head(((features-head.mean)/head.std).clamp(-6, 6)).softmax(1)[:, 1]
                          for head in deployed.heads]
                score = float(torch.stack(scores).mean())
            predictions.append(prediction(clip['video'], clip['label'], score))
        current[variant] = {'predictions': predictions, 'metrics': metrics(predictions)}
    save(args.output/'deployed-robustness.json', current)
    ensembles = train(clips, args.output, args.epochs)
    assert sha256(DEFAULT_MANIFEST) == frozen['deployment_manifest_sha256']
    assert sha256(ROOT/'backend/models/xception_best.pth') == CHECKPOINT_SHA256
    report = {'purpose': frozen['purpose'], 'production_updated': False, 'independent_test_performed': False,
              'deployed': current, 'ensembles': ensembles, 'seconds': time.perf_counter()-start,
              'counts': {s: {'videos': len(c), 'frames': sum(len(v['features']['original']['full']) for v in c)}
                         for s, c in clips.items()}, 'limitations': frozen['limitations']}
    save(args.output/'summary.json', report)
    save(args.output/'progress.json', {'stage': 'complete', 'seconds': report['seconds']})
    print('Completed development experiment; deployment unchanged.', flush=True)


if __name__ == '__main__':
    main()
