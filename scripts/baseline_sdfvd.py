"""Export exact web-input face crops and evaluate the frozen baseline on SDFVD."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import tempfile
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.image_io import write_image
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256, MODEL_CONFIG, PredictionThresholds, XceptionDetector
from backend.app.services.face_detector import YuNetDetector, MODEL_SHA256
from backend.app.services.video_aggregation import VideoPolicy
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_prediction import predict_preprocessed_video
from backend.app.services.video_processor import preprocess_video
from scripts.audit_momo_dataset import digest_file, write_csv


def summarize(predictions):
    total = len(predictions)
    scored = [r for r in predictions if r['status'] == 'SUCCESS' and r.get('fake_score') is not None]
    matrix = {'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0}
    for row in scored:
        key = {(0, 0): 'tn', (0, 1): 'fp', (1, 0): 'fn', (1, 1): 'tp'}[
            (row['source_label'], int(row['binary_label'] == 'FAKE'))]
        matrix[key] += 1
    decisions = {name: dict(Counter(r.get('label') or r['status'] for r in predictions if r['source_label'] == label))
                 for label, name in ((0, 'REAL'), (1, 'FAKE'))}
    durations = [r['wall_seconds'] for r in predictions]
    return {'total_videos': total, 'scored_videos': len(scored),
        'status_counts': dict(Counter(r['status'] for r in predictions)),
        'label_or_status_counts': dict(Counter(r.get('label') or r['status'] for r in predictions)),
        'decisions_by_source_label': decisions,
        'scored_coverage': len(scored)/total if total else None,
        'confident_coverage_all_inputs': sum(r.get('label') in {'REAL', 'FAKE'} for r in predictions)/total if total else None,
        'binary_confusion_matrix_scored_only_threshold_0_5': matrix,
        'binary_accuracy_scored_only': (matrix['tp']+matrix['tn'])/len(scored) if scored else None,
        'mean_wall_seconds_per_input': sum(durations)/len(durations) if durations else None,
        'mean_inference_seconds_scored_video': sum(r.get('inference_seconds', 0) for r in scored)/len(scored) if scored else None,
        'saved_crops': sum(r.get('saved_crops', 0) for r in predictions),
        'saved_crops_from_scored_videos': sum(r.get('saved_crops', 0) for r in scored),
        'frames_expected': sum(r.get('frames_expected', 0) for r in predictions),
        'frames_valid': sum(r.get('frames_valid', 0) for r in predictions)}


def evaluate(row, root, output, face_detector, classifier):
    begin = time.perf_counter()
    prediction = {'id': row['id'], 'source_label': int(row['label']), 'source_path': row['path'],
                  'source_sha256': row['sha256'], 'source': row['source'],
                  'candidate_pair_id': row['candidate_pair_id'], 'group_id': row['group_id'],
                  'split': row['split'], 'saved_crops': 0}
    crops, frames = [], []
    try:
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or digest_file(path) != row['sha256']:
            raise ValueError('Source path/hash mismatch')
        with tempfile.TemporaryDirectory(dir=output) as temp:
            normalized = Path(temp) / 'normalized.mp4'
            norm_begin = time.perf_counter()
            metadata = normalize_video(path, normalized)
            prediction['normalization_seconds'] = time.perf_counter()-norm_begin
            prep_begin = time.perf_counter()
            processed = preprocess_video(normalized, face_detector, classifier.preprocess_config)
            prediction['preprocessing_seconds'] = time.perf_counter()-prep_begin
            inference_begin = time.perf_counter()
            result = predict_preprocessed_video(processed, classifier, thresholds=PredictionThresholds(),
                                                policy=VideoPolicy(), thumbnails=False)
            prediction['inference_seconds'] = time.perf_counter()-inference_begin
            prediction.update(result, **metadata)
            export_begin = time.perf_counter()
            scores = {r['frame_index']: r for r in result['frame_scores']}
            samples = {s.metadata['frame_index']: s for s in processed.samples}
            for record in processed.records:
                item = {**record, 'source_video_id': row['id'], 'source_label': int(row['label']),
                        'source_sha256': row['sha256'], 'source_path': row['path'],
                        'source': row['source'], 'group_id': row['group_id'], 'split': row['split'],
                        'candidate_pair_id': row['candidate_pair_id'], 'crop_path': None,
                        'video_status': result['status'], 'video_scored': result['status'] == 'SUCCESS',
                        'fake_score': scores[record['frame_index']]['fake_score'],
                        'label_origin': 'publisher_video_label_not_frame_annotation',
                        'training_allowed': False}
                sample = samples.get(record['frame_index'])
                if sample is not None and record.get('faces_detected') == 1 and record['status'] == 'READY':
                    relative = Path('crops') / row['id'].removesuffix('.mp4') / f'f{record["frame_index"]:06d}.png'
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not write_image(destination, cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR)):
                        raise OSError('PNG crop export failed')
                    item.update(crop_path=relative.as_posix(), crop_sha256=digest_file(destination))
                    crops.append(item)
                frames.append(item)
            prediction['saved_crops'] = len(crops)
            prediction['export_seconds'] = time.perf_counter()-export_begin
    except Exception as exc:
        prediction.update(status='ERROR', label=None, binary_label=None, fake_score=None, real_score=None,
                          saved_crops=len(crops), suspicious_frames=[], mean_fake_score=None,
                          max_fake_score=None, risk_level=None, sustained_runs=[], message='Video processing or crop export failed',
                          error_code=getattr(exc, 'code', type(exc).__name__), error=str(exc)[:500])
        for frame in prediction.get('frame_scores', []):
            frame.update(fake_score=None, label=None)
        for item in frames:
            item.update(video_status='ERROR', video_scored=False, fake_score=None)
    prediction['wall_seconds'] = round(time.perf_counter()-begin, 6)
    return prediction, frames, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/external/sdfvd-v1-release/raw/SDFVD'))
    parser.add_argument('--manifest', type=Path, default=Path('data/manifests/sdfvd-v1-candidate/inventory.csv'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig', newline='')))
    if len(rows) != 106 or len({r['id'] for r in rows}) != 106:
        raise ValueError('Expected the frozen 106-video SDFVD manifest')
    for row in rows:
        if (row['split'] != 'external_candidate_holdout' or row['label'] not in {'0', '1'} or
            row['class_name'] != ('REAL' if row['label'] == '0' else 'FAKE') or
            not re.fullmatch(r'[A-Za-z0-9_.-]+', row['id'])):
            raise ValueError('Invalid SDFVD manifest row')
    classifier, face_detector = XceptionDetector(device='cpu'), YuNetDetector()
    args.output.mkdir(parents=True)
    root = args.dataset.resolve()
    config = {'purpose': 'Frozen SDFVD external-source baseline, not a training run',
        'checkpoint_sha256': CHECKPOINT_SHA256, 'model_version': classifier.model_version,
        'detector_sha256': MODEL_SHA256, 'manifest_sha256': digest_file(args.manifest),
        'preprocessing': asdict(MODEL_CONFIG), 'thresholds': asdict(PredictionThresholds()),
        'policy': asdict(VideoPolicy()), 'device': 'cpu',
        'normalization': 'h264_24fps_max720_crf20',
        'training_performed': False, 'threshold_tuning_performed': False, 'production_model_updated': False,
        'crop_contract': 'Lossless RGB uint8 PNG, 256x256; exact samples scored by web inference helper',
        'crop_export_policy': 'Only single-face samples; retain diagnostic crops even from an insufficient-data video, explicitly marked unscored',
        'limitations': ['Source labels supplied by SDFVD publisher, not independently verified frame annotations.',
            'No verified person-level disjointness or unknown pretrained data exposure exclusion.',
            'Single-face-only policy and 1 fps sampling may miss edits.',
            'Binary accuracy is conditional on scored videos; uncertainty and no-result counts reported separately.',
            'These videos are evaluation data and are not added to training automatically.']}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    predictions, crops = [], []
    start = time.perf_counter()
    with (args.output / 'predictions.jsonl').open('x', encoding='utf-8') as results, (args.output / 'frames.jsonl').open('x', encoding='utf-8') as frames_file:
        for index, row in enumerate(rows):
            prediction, frames, items = evaluate(row, root, args.output, face_detector, classifier)
            predictions.append(prediction)
            crops.extend(items)
            results.write(json.dumps(prediction, ensure_ascii=False)+'\n'); results.flush()
            for frame in frames:
                frames_file.write(json.dumps(frame, ensure_ascii=False)+'\n')
            frames_file.flush()
            interim = {**summarize(predictions), 'completed': len(predictions), 'expected_total': len(rows)}
            (args.output / 'progress.json').write_text(json.dumps(interim, indent=2), encoding='utf-8')
            print(f'{index+1}/106 {row["id"]} {prediction["status"]} {prediction.get("label")} score={prediction.get("fake_score")} crops={len(items)}', flush=True)
    fields = list(dict.fromkeys(k for row in crops for k in row)) or ['source_video_id','crop_path']
    write_csv(args.output / 'crops.csv', crops, fields)
    write_csv(args.output / 'scored-crops.csv', [r for r in crops if r['video_scored']], fields)
    write_csv(args.output / 'unscored-diagnostic-crops.csv', [r for r in crops if not r['video_scored']], fields)
    summary = {**summarize(predictions), 'wall_seconds': round(time.perf_counter()-start, 3), 'config': config}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='config'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
