"""Reproducible smoke evaluation on source-labeled images; no threshold fitting."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import sys

# Allow invoking this script from the repository root without installing a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.services.deepfake_detector import CHECKPOINT_SHA256, XceptionDetector, predict_image
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.preprocessing import MediaError, config_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, default=Path('outputs/t06/image-smoke'))
    args = parser.parse_args()
    root = args.dataset.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    with (root / 'metadata.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = [r for r in csv.DictReader(source) if r['type'] == 'image']
    if not rows:
        raise ValueError('No labeled images found in metadata.csv')
    classifier, faces = XceptionDetector(), YuNetDetector()
    results = []
    for row in rows:
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Manifest path escapes dataset root')
        if row['label'] not in {'0', '1'}:
            raise ValueError('Expected source labels 0/1')
        try:
            result = predict_image(path, faces, classifier)
        except MediaError as exc:
            result = {'status': 'ERROR', 'code': exc.code, 'message': str(exc)}
        result.update(path=row['path'], source_label=int(row['label']), source=row['source'])
        results.append(result)
        print(f"[{len(results)}/{len(rows)}] {row['path']}: {result['status']} {result.get('label')}", flush=True)
    valid = [r for r in results if r['status'] == 'SUCCESS']
    confusion = Counter((r['source_label'], int(r['binary_label'] == 'FAKE')) for r in valid)
    tp, fp, fn, tn = (confusion[k] for k in [(1,1), (0,1), (1,0), (0,0)])
    confident = [r for r in valid if r['label'] != 'UNCERTAIN']
    summary = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'model_version': classifier.model_version, 'checkpoint_sha256': CHECKPOINT_SHA256,
        'preprocessing': config_dict(classifier.preprocess_config),
        'python': platform.python_version(), 'device': str(classifier.device), 'cpu': platform.processor(),
        'total': len(rows), 'successful': len(valid),
        'statuses': dict(Counter(r['status'] for r in results)),
        'labels': dict(Counter(r.get('label') for r in valid)),
        'binary_threshold': .5, 'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'binary_accuracy_all_inputs': (tp+tn)/len(rows),
        'fake_precision': tp/(tp+fp) if tp+fp else 0.,
        'fake_recall': tp/(tp+fn) if tp+fn else 0.,
        'fake_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'three_state_accuracy_all_inputs': sum(r['label'] == ('FAKE' if r['source_label'] else 'REAL') for r in valid)/len(rows),
        'confident_coverage_all_inputs': len(confident)/len(rows),
        'mean_processing_ms': statistics.mean(r['processing_ms'] for r in valid) if valid else None,
        'note': 'Smoke evaluation only; image fakes are StyleGAN, checkpoint trained on FF++ manipulations. '
                'Training overlap/identity independence unverified; not an independent benchmark. No thresholds fitted.',
    }
    (args.output / 'predictions.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in results)+'\n', encoding='utf-8')
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
