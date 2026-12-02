"""Run the web video pipeline over manifest video rows. Smoke metrics only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.services.deepfake_detector import XceptionDetector
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_prediction import predict_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.dataset.resolve()
    with (root / 'metadata.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = [r for r in csv.DictReader(source) if r['type'] == 'video']
    classifier, detector = XceptionDetector(), YuNetDetector()
    predictions = []
    started = time.perf_counter()
    with (args.output / 'predictions.jsonl').open('x', encoding='utf-8') as output:
        for index, row in enumerate(rows):
            record = {'id': row['id'], 'source_label': int(row['label']),
                      'source': row['source'], 'original_path': row['original_path']}
            try:
                path = (root / row['path']).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('Manifest path escapes dataset')
                with tempfile.TemporaryDirectory(dir=args.output) as temp:
                    normalized = Path(temp) / 'normalized.mp4'
                    metadata = normalize_video(path, normalized)
                    result = predict_video(normalized, detector, classifier, thumbnails=False)
                    record.update(**result, **metadata)
            except Exception as exc:
                record.update(status='ERROR', error_type=type(exc).__name__, error=str(exc),
                              error_code=getattr(exc, 'code', None),
                              cause=str(exc.__cause__)[:500] if exc.__cause__ else None)
            predictions.append(record)
            output.write(json.dumps(record, ensure_ascii=False) + '\n')
            output.flush()
            print(f'{index+1}/{len(rows)} {row["id"]} {record["status"]} {record.get("label")} {record.get("fake_score")}', flush=True)
    valid = [r for r in predictions if r.get('fake_score') is not None]
    matrix = {'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0}
    for row in valid:
        y, p = row['source_label'], int(row['binary_label'] == 'FAKE')
        matrix[{(0,0):'tn',(0,1):'fp',(1,0):'fn',(1,1):'tp'}[(y,p)]] += 1
    summary = {'purpose': 'smoke/debug; not independent benchmark', 'total': len(rows),
        'status_counts': dict(Counter(r['status'] for r in predictions)),
        'label_counts': dict(Counter(r.get('label') or 'NO_RESULT' for r in predictions)),
        'scored_videos': len(valid), 'binary_confusion_matrix_scored_only': matrix,
        'binary_accuracy_scored_only': (matrix['tn']+matrix['tp'])/len(valid) if valid else None,
        'wall_seconds': round(time.perf_counter()-started, 2),
        'limitations': ['Known FF++ train ID overlap; not independent from pretrained checkpoint.',
            'Source labels are inherited from manifest, not independently verified.',
            'No-score/error/uncertain counts must be reported alongside conditional metrics.',
            'Single-face-only policy; 1 fps can miss short manipulations.',
            'Normalization h264 24 fps max720 crf20 matches the web pipeline.']}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
