"""Experimental frozen-Xception head training; source splits remain immutable."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_crop_rows(directory):
    directory = Path(directory).resolve()
    result, seen_groups, seen_sources, seen_hashes, seen_videos = {}, {}, {}, {}, {}
    video_labels = {}
    for split in ('train', 'val', 'test'):
        with (directory / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        paths = set()
        for row in rows:
            path = (directory / row['crop_path']).resolve()
            if not path.is_relative_to(directory) or row['crop_path'] in paths:
                raise ValueError('Unsafe or duplicate crop path')
            paths.add(row['crop_path'])
            if row['split'] != split or row['quality_eligible'] != 'True' or row['label'] not in {'0', '1'}:
                raise ValueError('Invalid crop split/label/quality flag')
            if row['class_name'] != ('REAL' if row['label'] == '0' else 'FAKE'):
                raise ValueError('Inconsistent source label')
            source_ids = json.loads(row['source_ids'])
            if not row['group_id'] or not isinstance(source_ids, list) or not source_ids:
                raise ValueError('Missing source lineage')
            video = row['source_video_id']
            if video in video_labels and video_labels[video] != row['label']:
                raise ValueError('Conflicting labels within one video')
            video_labels[video] = row['label']
            for table, keys in ((seen_groups, [row['group_id']]),
                                (seen_sources, source_ids),
                                (seen_videos, [video]),
                                (seen_hashes, [row['crop_sha256']])):
                for key in keys:
                    if key in table and table[key] != split:
                        raise ValueError('Cross-split leakage detected')
                    table[key] = split
        result[split] = rows
    if any({int(r['label']) for r in result[s]} != {0, 1} for s in ('train', 'val')):
        raise ValueError('Train and validation both need REAL and FAKE examples')
    return result


def read_crop(directory, row):
    root = Path(directory).resolve()
    path = (root / row['crop_path']).resolve()
    if not path.is_relative_to(root) or sha256(path) != row['crop_sha256']:
        raise ValueError('Crop path/hash mismatch')
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.size != (256, 256):
            raise ValueError('Expected RGB 256x256 PNG')
        rgb = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(((rgb / 255. - .5) / .5).transpose(2, 0, 1)))


def video_balanced_weights(rows):
    counts = Counter(r['source_video_id'] for r in rows)
    labels = {}
    for row in rows:
        video, label = row['source_video_id'], int(row['label'])
        if video in labels and labels[video] != label:
            raise ValueError('Conflicting labels within one video')
        labels[video] = label
    classes = Counter(labels.values())
    if set(classes) != {0, 1}:
        raise ValueError('Both source classes are required')
    weights = torch.tensor([1. / (classes[int(r['label'])] * counts[r['source_video_id']]) for r in rows])
    return weights / weights.sum()


def video_metrics(scores, rows):
    grouped = defaultdict(list)
    labels = {}
    for score, row in zip(scores, rows, strict=True):
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid prediction')
        video = row['source_video_id']
        label = int(row['label'])
        if video in labels and labels[video] != label:
            raise ValueError('Conflicting source labels')
        labels[video] = label
        grouped[video].append(score)
    matrix = {'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0}
    losses, predictions = [], []
    outcomes = Counter()
    for video in sorted(grouped):
        p, y = float(np.mean(grouped[video])), labels[video]
        safe = min(1 - 1e-7, max(1e-7, p))
        losses.append(-math.log(safe if y else 1 - safe))
        matrix[{(0, 0): 'tn', (0, 1): 'fp', (1, 0): 'fn', (1, 1): 'tp'}[(y, int(p >= .5))]] += 1
        label = 'REAL' if p <= .3 else 'FAKE' if p >= .7 else 'UNCERTAIN'
        outcomes[label] += 1
        predictions.append({'source_video_id': video, 'source_label': y, 'fake_score': p,
                            'label': label, 'crops': len(grouped[video])})
    n = len(predictions)
    real_count, fake_count = matrix['tn'] + matrix['fp'], matrix['tp'] + matrix['fn']
    real_recall = matrix['tn'] / real_count if real_count else None
    fake_recall = matrix['tp'] / fake_count if fake_count else None
    return {'videos': n, 'video_log_loss': float(np.mean(losses)) if n else None,
            'binary_accuracy': (matrix['tn'] + matrix['tp']) / n if n else None,
            'balanced_accuracy': (real_recall + fake_recall) / 2 if real_count and fake_count else None,
            'real_recall': real_recall, 'fake_recall': fake_recall,
            'confusion_matrix': matrix, 'outcomes': dict(outcomes), 'predictions': predictions}


CHECKPOINT_SELECTION = ('maximum validation VIDEO balanced accuracy at 0.5; '
                        'ties: minimum video log loss; includes epoch 0; test not evaluated')


def better_checkpoint(candidate, incumbent):
    """Compare fixed-threshold video metrics; never select using test results."""
    for metrics in (candidate, incumbent):
        for key in ('balanced_accuracy', 'video_log_loss'):
            if metrics.get(key) is None or not math.isfinite(metrics[key]):
                raise ValueError('Checkpoint selection requires both video classes and finite metrics')
    delta = candidate['balanced_accuracy'] - incumbent['balanced_accuracy']
    return delta > 1e-12 or (abs(delta) <= 1e-12 and
                            candidate['video_log_loss'] < incumbent['video_log_loss'] - 1e-6)


def extract_features(model, directory, rows, batch_size=2, device='cpu', progress=None):
    model.eval()
    features = []
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            batch = torch.stack([read_crop(directory, r) for r in rows[offset:offset + batch_size]]).to(device)
            pooled = F.adaptive_avg_pool2d(F.relu(model.features(batch)), 1).flatten(1)
            if pooled.shape[1] != 2048 or not torch.isfinite(pooled).all():
                raise ValueError('Invalid Xception features')
            features.append(pooled.cpu())
            if progress:
                progress(min(offset + batch_size, len(rows)), len(rows))
    return torch.cat(features)


def fit_head(head, train_features, train_rows, val_features, val_rows,
             epochs=20, lr=1e-4, patience=5):
    """Select by video balanced accuracy, then log loss; include epoch zero."""
    head = head.cpu().requires_grad_(True).train()
    weights = video_balanced_weights(train_rows)
    targets = torch.tensor([int(r['label']) for r in train_rows], dtype=torch.long)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    def evaluate(features, rows):
        with torch.no_grad():
            return video_metrics(torch.softmax(head(features), 1)[:, 1].tolist(), rows)

    baseline = evaluate(val_features, val_rows)
    better_checkpoint(baseline, baseline)  # fail before optimization if validation lacks a class
    best_metrics, best_epoch = baseline, 0
    best = {k: v.detach().clone() for k, v in head.state_dict().items()}
    history, stale = [], 0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = (F.cross_entropy(head(train_features), targets, reduction='none') * weights).sum()
        loss.backward()
        optimizer.step()
        validation = evaluate(val_features, val_rows)
        history.append({'epoch': epoch, 'weighted_train_loss': float(loss.detach()),
                        'val_video_log_loss': validation['video_log_loss'], 'val_binary_accuracy': validation['binary_accuracy'],
                        'val_balanced_accuracy': validation['balanced_accuracy'], 'val_fake_recall': validation['fake_recall']})
        if better_checkpoint(validation, best_metrics):
            best_metrics, best_epoch, stale = validation, epoch, 0
            best = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    head.load_state_dict(best)
    head.eval()
    return {'baseline_validation': baseline, 'selected_validation': evaluate(val_features, val_rows),
            'selected_train': evaluate(train_features, train_rows), 'best_epoch': best_epoch,
            'history': history, 'selection': CHECKPOINT_SELECTION}
