"""Check baseline denominators, crop artifacts and mean aggregation without rerunning all inference."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256, PredictionThresholds, classify_score, XceptionDetector
from backend.training import read_crop
from scripts.audit_momo_dataset import digest_file
from scripts.baseline_sdfvd import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifests/sdfvd-v1-candidate/inventory.csv'))
    args = parser.parse_args()
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    if config['manifest_sha256'] != digest_file(args.manifest) or config['checkpoint_sha256'] != CHECKPOINT_SHA256:
        raise ValueError('Source manifest/model mismatch')
    predictions = [json.loads(line) for line in (args.run / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    manifest = {r['id']: r for r in csv.DictReader(args.manifest.open(encoding='utf-8-sig'))}
    if len(predictions) != 106 or {r['id'] for r in predictions} != set(manifest):
        raise ValueError('Missing or duplicate video prediction')
    scored_frames = 0
    for row in predictions:
        source = manifest[row['id']]
        if row['source_sha256'] != source['sha256'] or row['source_label'] != int(source['label']):
            raise ValueError('Source labels/hashes changed')
        frame_scores = [r['fake_score'] for r in row.get('frame_scores', []) if r['fake_score'] is not None]
        if row['status'] == 'SUCCESS':
            if not frame_scores or not np.isclose(row['fake_score'], np.mean(frame_scores), atol=1e-8, rtol=0):
                raise ValueError('Score does not equal mean sampled-frame score')
            label, binary, _ = classify_score(row['fake_score'], PredictionThresholds())
            if row['label'] != label or row['binary_label'] != binary:
                raise ValueError('Result threshold differs from frozen configuration')
            scored_frames += len(frame_scores)
        elif row.get('fake_score') is not None or row.get('label') is not None or frame_scores:
            raise ValueError('Unsupported video contains model scores')
    crops = list(csv.DictReader((args.run / 'crops.csv').open(encoding='utf-8-sig')))
    cross_labels = {}
    for row in crops:
        path = (args.run / row['crop_path']).resolve()
        if not path.is_relative_to(args.run.resolve()) or digest_file(path) != row['crop_sha256']:
            raise ValueError('Crop path/hash mismatch')
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.size != (256, 256):
                raise ValueError('Crop geometry/mode mismatch')
        cross_labels.setdefault(row['crop_sha256'], set()).add(row['source_label'])
        if row['training_allowed'] != 'False' or int(row['source_label']) != int(manifest[row['source_video_id']]['label']):
            raise ValueError('Crop source label or holdout policy changed')
    if len(list((args.run / 'crops').rglob('*.png'))) != len(crops):
        raise ValueError('PNG file count differs from crop manifest')
    if any(len(labels) > 1 for labels in cross_labels.values()):
        raise ValueError('Identical crop files have conflicting source labels')
    for name, expected in [('scored-crops.csv', sum(r['video_scored'] == 'True' for r in crops)),
                           ('unscored-diagnostic-crops.csv', sum(r['video_scored'] == 'False' for r in crops))]:
        items = list(csv.DictReader((args.run / name).open(encoding='utf-8-sig')))
        if len(items) != expected:
            raise ValueError('Scored/diagnostic crop manifest count differs')
    saved = json.loads((args.run / 'summary.json').read_text(encoding='utf-8'))
    recomputed = summarize(predictions)
    for key in recomputed:
        if saved[key] != recomputed[key]:
            raise ValueError('Summary differs from predictions: ' + key)
    selected = []
    for label in ('0', '1'):
        candidates = [r for r in crops if r['source_label'] == label and r['video_scored'] == 'True']
        if candidates:
            selected.append(candidates[0])
    maximum_difference = None
    if selected:
        engine = XceptionDetector(device='cpu')
        batch = np.stack([read_crop(args.run, row).numpy() for row in selected])
        scores = engine.predict_batch(batch)
        expected = np.array([float(row['fake_score']) for row in selected])
        np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=1e-5)
        maximum_difference = float(np.max(np.abs(scores-expected)))
    result = {'videos_verified': len(predictions), 'source_label_counts': dict(Counter(r['source_label'] for r in predictions)),
              'crop_pngs_verified': len(crops), 'scored_frames_verified': scored_frames,
              'mean_aggregation_verified': True, 'frozen_thresholds_verified': True,
              'error_and_insufficient_results_have_no_scores': True, 'summary_denominators_verified': True,
              'crop_hashes_geometry_and_source_labels_verified': True, 'training_allowed': False}
    result.update(exported_png_reinference_samples=len(selected),
                  exported_png_reinference_max_abs_difference=maximum_difference)
    (args.run / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
