"""Frozen candidate: full production sampling replay and matched CRF20 control."""
import argparse
from collections import defaultdict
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.training import load_crop_rows, read_crop, sha256
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.face_regions import extract_regions
from backend.app.services.regional_detector import RegionalDetector, DEFAULT_MANIFEST
from backend.app.services.video_processor import preprocess_video
from backend.app.services.video_normalization import normalize_video, ffmpeg_binary
from scripts.controlled_video_development import (MatchedHead, SEEDS, VARIANTS, save,
    feature_rows, prediction, metrics)


def encode_crf20(source, destination):
    """Same preset/CRF/pixel format as half-resolution pilot; omit only scale filters."""
    subprocess.run([ffmpeg_binary('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-threads', '2', '-filter_threads', '1', '-i', str(source), '-map', '0:v:0', '-an',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-threads', '2', '-n', str(destination)], check=True, capture_output=True, timeout=90)


def ensemble_score(heads, features):
    with torch.no_grad():
        return float(torch.stack([head(features).softmax(0)[1] for head in heads]).mean())


def deployed_score(model, features):
    with torch.no_grad():
        return float(torch.stack([head.head(((features-head.mean)/head.std).clamp(-6, 6))
                      .softmax(1)[:, 1] for head in model.heads]).mean())


def compare_conditions(before, after):
    """Compare identical video IDs; never silently compare different sample sets."""
    left = {r['source_video_id']: r for r in before}
    right = {r['source_video_id']: r for r in after}
    if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError('Matched condition video IDs differ')
    values = []
    for name in sorted(left):
        a, b = left[name], right[name]
        if a['source_label'] != b['source_label']:
            raise ValueError('Matched source labels differ')
        values.append({'video': name, 'source_label': a['source_label'],
            'before': a['fake_score'], 'after': b['fake_score'],
            'delta': b['fake_score']-a['fake_score'],
            'binary_flip': a['binary_label'] != b['binary_label'],
            'ui_label_change': a['label'] != b['label']})
    return {'mean_absolute_score_change': float(np.mean([abs(r['delta']) for r in values])),
            'binary_flips': sum(r['binary_flip'] for r in values),
            'ui_label_changes': sum(r['ui_label_change'] for r in values), 'videos': values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'pilot', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output; no overwrite of completed reports')
    args.output.mkdir(parents=True)
    crops = args.archive/'data/processed/custom-v3-development-v1'
    media = args.archive/'data/custom/DeepShield_FaceSwap_Dataset_v1'
    rows = load_crop_rows(crops)
    if rows['test']:
        raise ValueError('Development replay must not access test data')
    pilot_plan = json.loads((args.pilot/'plan.json').read_text(encoding='utf-8'))
    if pilot_plan['frames_per_video'] != 4:
        raise ValueError('Expected the frozen four-frame pilot')
    training = json.loads((args.pilot/'training.json').read_text(encoding='utf-8'))
    hashes = {s: sha256(crops/f'{s}.csv') for s in ('train', 'val', 'test')}
    if hashes != pilot_plan['manifest_sha256']:
        raise ValueError('Pilot split changed')
    heads = []
    members = {}
    for seed in SEEDS:
        name = f'full-balanced_transforms-seed{seed}'
        path = args.pilot/(name+'.pt')
        if sha256(path) != training[name]['checkpoint_sha256']:
            raise ValueError('Candidate checkpoint changed')
        saved = torch.load(path, weights_only=True)
        state = saved['state_dict']
        head = MatchedHead(state['mean'], state['std'])
        head.load_state_dict(state, strict=True)
        heads.append(head.eval().requires_grad_(False))
        members[name] = sha256(path)
    torch.set_num_threads(4)
    model = RegionalDetector()
    model.encoder.model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    detector = YuNetDetector()
    full_path = args.archive/'outputs/training/custom-v3-head-v1/features.pt'
    reference = torch.load(full_path, weights_only=True)
    cache = args.archive/'outputs/feature-cache/custom-four-branch-v1'
    contract = json.loads((cache/'contract.json').read_text())
    if (reference['manifest_sha256'] != hashes or contract['manifests'] != hashes or
        sha256(full_path) != contract['full_cache_sha256'] or
        contract['pretrained_sha256'] != pilot_plan['encoder_sha256'] or
        reference['pretrained_sha256'] != pilot_plan['encoder_sha256'] or
        contract['region_code_sha256'] != sha256(ROOT/'backend/app/services/face_regions.py') or
        contract['crop_config_sha256'] != sha256(crops/'config.json') or
        contract['torch_version'] != str(torch.__version__)):
        raise ValueError('Archived encoder feature cache does not match this run')
    all_rows = rows['train']+rows['val']
    regional_parts = []
    for offset in range(0, len(all_rows), 2):
        saved = torch.load(cache/f'batch-{offset:05d}.pt', weights_only=True)
        if saved['paths'] != [r['crop_path'] for r in all_rows[offset:offset+2]]:
            raise ValueError('Archived feature row order changed')
        regional_parts.append(saved['regional'])
    regional = torch.cat(regional_parts)[len(rows['train']):]
    full = reference['features']['val']
    assert full.shape == (len(rows['val']), 2048)
    assert regional.shape == (len(rows['val']), 4096)
    plan = {'purpose': 'OBSERVED_DEVELOPMENT_FOLLOWUP_NOT_INDEPENDENT_TEST',
        'pilot_plan_sha256': sha256(args.pilot/'plan.json'), 'candidate_members': members,
        'manifest_sha256': hashes, 'deployment_manifest_sha256': sha256(DEFAULT_MANIFEST),
        'full_feature_cache_sha256': sha256(full_path), 'script_sha256': sha256(Path(__file__)),
        'full_sampling': 'Current web: 1fps, max30, normalization/crop/coverage unchanged; cached encoder replay',
        'compression_control_sampling': 'Same four fixed frames as pilot; fixed crop/ROI geometry',
        'checkpoint_selection': 'None; freeze all three previously selected members and train statistics',
        'thresholds': {'real': .3, 'fake': .7, 'binary_metric_only': .5},
        'production_updated': False, 'independent_test_performed': False,
        'torch_version': str(torch.__version__)}
    save(args.output/'plan.json', plan)
    grouped = defaultdict(list)
    for index, row in enumerate(rows['val']):
        grouped[row['source_video_id']].append(index)
    results = {'full_sampling': {'deployed': [], 'candidate': []},
               'four_frame_control': {name: {v: [] for v in (*VARIANTS, 'h264_crf20')}
                                      for name in ('deployed', 'candidate')}}
    checks = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='candidate-', dir=args.output) as tmp:
        for video, indices in sorted(grouped.items()):
            selected = [rows['val'][i] for i in indices]
            source = (media/selected[0]['source_path']).resolve()
            if not source.is_relative_to(media.resolve()) or sha256(source) != selected[0]['source_sha256']:
                raise ValueError('Unsafe/changed video source')
            normalized = Path(tmp)/'normalized.mp4'
            normalize_video(source, normalized)
            processed = preprocess_video(normalized, detector, model.preprocess_config)
            expected = {int(row['frame_index']): row for row in selected}
            if (processed.status != 'READY' or any(r.get('faces_detected', 0)>1 for r in processed.records)
                    or {s.metadata['frame_index'] for s in processed.samples} != expected.keys()):
                raise ValueError('Production sampling/coverage differs from cached crops')
            for sample in processed.samples:
                row = expected[sample.metadata['frame_index']]
                read_crop(crops, row)
                with Image.open(crops/row['crop_path']) as image:
                    np.testing.assert_array_equal(sample.rgb, np.asarray(image))
                actual, stored = extract_regions(sample.rgb, sample.metadata), extract_regions(sample.rgb, row)
                for region in ('eyes', 'mouth'):
                    np.testing.assert_array_equal(actual['images'][region], stored['images'][region])
                assert abs(sample.metadata['timestamp_seconds']-float(row['timestamp_seconds'])) < 1e-6
            label = int(selected[0]['label'])
            results['full_sampling']['deployed'].append(prediction(video, label, deployed_score(model, regional[indices])))
            results['full_sampling']['candidate'].append(prediction(video, label, ensemble_score(heads, full[indices])))
            pilot_rows = [selected[i] for i in np.linspace(0, len(selected)-1, 4, dtype=int)]
            pilot_indices = [indices[i] for i in np.linspace(0, len(indices)-1, 4, dtype=int)]
            old = torch.load(args.pilot/f'features/val-{Path(video).stem}.pt', weights_only=True)
            if old['contract'] != {'crop_hashes': [r['crop_sha256'] for r in pilot_rows],
                                   'source_sha256': selected[0]['source_sha256'],
                                   'plan_sha256': plan['pilot_plan_sha256']}:
                raise ValueError('Pilot cache no longer matches selected samples')
            torch.testing.assert_close(old['features']['original']['full'], full[pilot_indices], rtol=0, atol=1e-5)
            torch.testing.assert_close(old['features']['original']['regional'], regional[pilot_indices], rtol=0, atol=1e-5)
            control = Path(tmp)/'crf20.mp4'
            encode_crf20(normalized, control)
            features = dict(old['features'])
            features['h264_crf20'] = feature_rows(control, pilot_rows, model.encoder, crops, False)
            torch.save({'source_sha256': selected[0]['source_sha256'],
                        'features': features['h264_crf20']}, args.output/(Path(video).stem+'-crf20.pt'))
            for variant, values in features.items():
                results['four_frame_control']['deployed'][variant].append(prediction(video, label, deployed_score(model, values['regional'])))
                results['four_frame_control']['candidate'][variant].append(prediction(video, label, ensemble_score(heads, values['full'])))
            checks.append({'video': video, 'full_frames': len(selected),
                'frames_expected': processed.frames_expected, 'coverage': processed.coverage,
                'production_pixels_landmarks_roi_verified': True, 'pilot_cache_matches_archived_features': True})
            control.unlink()
            normalized.unlink()
            save(args.output/'predictions.json', results)
            save(args.output/'verification.json', checks)
            print(f'Verified {len(checks)}/{len(grouped)}: {video}, full_frames={len(selected)}', flush=True)
    metrics_report = {'full_sampling': {name: metrics(p) for name, p in results['full_sampling'].items()},
        'four_frame_control': {name: {v: metrics(p) for v, p in cases.items()}
                               for name, cases in results['four_frame_control'].items()}}
    contrasts = {name: {
        'extra_encode_original_to_crf20': compare_conditions(cases['original'], cases['h264_crf20']),
        'resize_at_same_crf20': compare_conditions(cases['h264_crf20'], cases['half_resolution_crf20']),
        'compression_crf20_to_crf32': compare_conditions(cases['h264_crf20'], cases['h264_crf32'])}
        for name, cases in results['four_frame_control'].items()}
    prior = json.loads((args.archive/'outputs/video-alignment-validation-20261202/predictions.json').read_text(encoding='utf-8'))
    previous = {r['source_video_id']: r['fake_score'] for r in prior}
    max_error = max(abs(r['fake_score']-previous[r['source_video_id']]) for r in results['full_sampling']['deployed'])
    assert max_error < 1e-6
    assert sha256(DEFAULT_MANIFEST) == plan['deployment_manifest_sha256']
    report = {'purpose': plan['purpose'], 'production_updated': False, 'independent_test_performed': False,
        'validation_videos': len(grouped), 'full_frames': sum(c['full_frames'] for c in checks),
        'metrics': metrics_report, 'contrasts': contrasts,
        'production_baseline_max_score_error': max_error, 'seconds': time.perf_counter()-start,
        'limitations': ['Previously observed five validation pairs; not a new independent test.',
            'Candidate trained using four frames/video; only evaluation sampling changed here.',
            'Full baseline uses verified cached features and rerun preprocessing, not an HTTP latency test.',
            'Encoding contrasts use four fixed crops/video, not redetection of recompressed faces.',
            'Same-CRF comparisons isolate chosen processing settings, not all historical codec/tool effects.',
            'Scores are not calibrated probabilities; 0.5 binary results differ from web warning decisions.']}
    save(args.output/'summary.json', report)
    print(json.dumps({'status': 'complete', 'metrics': metrics_report['full_sampling'], 'production_updated': False}))


if __name__ == '__main__':
    main()
