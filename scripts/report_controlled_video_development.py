"""Summarize a completed matched development run; metadata is diagnostic only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.controlled_video_development import metrics, prediction, VARIANTS


def stability(evaluations):
    original = {r['source_video_id']: r for r in evaluations['original']}
    output = {}
    for variant in VARIANTS[1:]:
        changed = []
        for row in evaluations[variant]:
            before = original[row['source_video_id']]
            changed.append({'video': row['source_video_id'], 'source_label': row['source_label'],
                'before': before['fake_score'], 'after': row['fake_score'],
                'delta': row['fake_score']-before['fake_score'],
                'binary_flip': row['binary_label'] != before['binary_label'],
                'ui_label_change': row['label'] != before['label']})
        output[variant] = {'mean_absolute_score_change': float(np.mean([abs(r['delta']) for r in changed])),
            'binary_flips': sum(r['binary_flip'] for r in changed),
            'ui_label_changes': sum(r['ui_label_change'] for r in changed),
            'by_label_mean_delta': {str(y): float(np.mean([r['delta'] for r in changed if r['source_label'] == y]))
                                    for y in (0, 1)}, 'videos': changed}
    return output


def metadata_diagnostic(rows):
    """Fixed training-only logistic regression; cannot demonstrate causality."""
    streams = [next(s for s in r['probe']['streams'] if s['codec_type'] == 'video') for r in rows]
    codecs = sorted({s.get('codec_name', 'unknown') for r, s in zip(rows, streams) if r['split'] == 'train'})
    vectors = []
    for row, stream in zip(rows, streams):
        n, d = stream['avg_frame_rate'].split('/')
        vectors.append([math.log1p(float(stream['width'])), math.log1p(float(stream['height'])),
            float(n)/float(d), float(row['probe']['format']['duration']),
            math.log1p(float(row['probe']['format'].get('bit_rate', 0))),
            *[float(stream.get('codec_name', 'unknown') == codec) for codec in codecs]])
    x = torch.tensor(vectors, dtype=torch.float32)
    labels = torch.tensor([r['label'] for r in rows])
    train = torch.tensor([r['split'] == 'train' for r in rows])
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-3)
    normalized = ((x-mean)/std).clamp(-6, 6)
    torch.manual_seed(42)
    model = nn.Linear(x.shape[1], 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    for _ in range(200):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(normalized[train]), labels[train])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        scores = model(normalized).softmax(1)[:, 1].tolist()
    predictions = [prediction(r['video'], r['label'], score)
                   for r, score in zip(rows, scores) if r['split'] == 'val']
    return {'purpose': 'metadata-only shortcut diagnostic; no pixel inputs, not causal evidence',
        'features': ['log1p_width', 'log1p_height', 'fps', 'duration', 'log1p_container_bit_rate',
                     *['codec_'+c for c in codecs]], 'fit_on': 'train only', 'epochs_fixed': 200,
        'validation_used_for_selection': False, 'seed': 42,
        'metrics': metrics(predictions), 'predictions': predictions,
        'source_profiles': {str(y): dict(Counter(f'{s.get("codec_name")}/{s["width"]}x{s["height"]}/{s["avg_frame_rate"]}'
            for r, s in zip(rows, streams) if r['label'] == y)) for y in (0, 1)},
        'limits': 'Success indicates metadata correlates with labels in this observed split; '
                  'it does not prove the pixel model uses metadata or that tool history has been eliminated.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--publish', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run/'summary.json').read_text(encoding='utf-8'))
    plan = json.loads((args.run/'plan.json').read_text(encoding='utf-8'))
    metadata = json.loads((args.run/'source-metadata.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2)
    report = {'purpose': summary['purpose'], 'counts': summary['counts'],
        'independent_test_performed': False, 'production_updated': False,
        'frames_per_video': plan['frames_per_video'],
        'sampling': 'uniformly spaced eligible frames per video; fixed saved geometry',
        'deployed': {'metrics': {v: r['metrics'] for v, r in summary['deployed'].items()},
                     'stability': stability({v: r['predictions'] for v, r in summary['deployed'].items()})},
        'controlled_training': {key: {'metrics': value['metrics'], 'stability': stability(value['predictions'])}
                                for key, value in summary['ensembles'].items()},
        'metadata_diagnostic': metadata_diagnostic(metadata),
        'test_audit': json.loads((args.run/'test-audit.json').read_text(encoding='utf-8')),
        'limitations': summary['limitations'] + [
            'Half-resolution variant also adds CRF20 encoding; no isolated resize causality '
            'without an extra full-resolution CRF20 control.'], 'seconds': summary['seconds']}
    args.publish.parent.mkdir(parents=True, exist_ok=True)
    args.publish.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'published': args.publish.name, 'independent_test_performed': False}))


if __name__ == '__main__':
    main()
