"""Create traceable lossless face crops from source-disjoint video manifests."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.image_io import write_image
from backend.app.services.deepfake_detector import MODEL_CONFIG
from backend.app.services.face_detector import YuNetDetector, MODEL_SHA256
from backend.app.services.video_normalization import ffmpeg_binary, normalize_video
from backend.app.services.video_processor import preprocess_video
from scripts.audit_momo_dataset import assert_no_leakage, digest_file, write_csv


def load_rows(directory):
    rows = []
    for split in ('train', 'val', 'test'):
        with (directory / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['split'] != split or row['type'] != 'video':
                    raise ValueError('Unexpected media/split in input manifest')
                if not re.fullmatch(r'[A-Za-z0-9_.-]+', row['id']) or not row['group_id']:
                    raise ValueError('Unsafe ID or missing source group')
                if row['label'] not in {'0', '1'} or row['class_name'] != ('REAL' if row['label'] == '0' else 'FAKE'):
                    raise ValueError('Invalid source label')
                if row['decode_status'] != 'OK' or json.loads(row['integrity_issues']):
                    raise ValueError('Manifest contains failed integrity audit')
                row['source_ids'] = json.loads(row['source_ids'])
                rows.append(row)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate video IDs in input splits')
    assert_no_leakage(rows)
    return rows


def segment_ranges(duration):
    if not math.isfinite(duration) or not 0 < duration <= 3600:
        raise ValueError('Invalid source duration')
    return [(start, min(30., duration - start)) for start in range(0, math.ceil(duration), 30)]


def normalize_segment(source, destination, start, duration, full_duration):
    if full_duration <= 30.001:
        return normalize_video(source, destination)
    # Dataset-only segments cover long sources without changing the web upload limit.
    # Match web H.264/CRF/scale/FPS/thread settings; accurate output seeking after -i.
    subprocess.run([ffmpeg_binary('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-threads', '2', '-filter_threads', '1', '-i', str(source), '-ss', str(start),
        '-t', str(duration), '-map', '0:v:0', '-an', '-vf',
        "scale=w='min(720,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=24",
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-threads', '2', '-movflags', '+faststart', '-n', str(destination)],
        capture_output=True, check=True, timeout=90)
    return {'normalization': 'h264_24fps_max720_crf20', 'segment_start_seconds': start,
            'segment_duration_seconds': duration}


def quality_decision(frames, has_error=False):
    valid = sum(r.get('crop_path') is not None for r in frames)
    coverage = valid / len(frames) if frames else 0.
    reasons = []
    if has_error or any(r.get('status') == 'DECODE_ERROR' for r in frames):
        reasons.append('PROCESSING_OR_DECODE_ERROR')
    if any(r.get('faces_detected', 0) > 1 for r in frames):
        reasons.append('MULTIPLE_FACES_IN_SOURCE_VIDEO')
    if valid < MODEL_CONFIG.min_valid_frames or coverage < MODEL_CONFIG.min_video_coverage:
        reasons.append('LOW_SINGLE_FACE_COVERAGE')
    return not reasons, reasons, coverage


def process_video(row, root, output, detector):
    source = (root / row['path']).resolve()
    if not source.is_relative_to(root):
        raise ValueError('Media path escapes dataset')
    if digest_file(source) != row['sha256']:
        raise ValueError('Source changed since inventory audit')
    base = {k: row[k] for k in ('id', 'path', 'split', 'label', 'class_name', 'group_id',
                                'source', 'original_path', 'sha256', 'rights_status')}
    base['source_ids'] = row['source_ids']
    base['source_video_id'] = base.pop('id')
    base['source_path'] = base.pop('path')
    base['source_sha256'] = base.pop('sha256')
    base['label_origin'] = 'source_video_manifest_not_frame_level_annotation'
    frames, crops, errors = [], [], []
    duration = float(row['duration_seconds'])
    for segment_index, (start, length) in enumerate(segment_ranges(duration)):
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                normalized = Path(temp) / 'segment.mp4'
                normalize_segment(source, normalized, start, length, duration)
                processed = preprocess_video(normalized, detector, MODEL_CONFIG)
                samples = {s.metadata['frame_index']: s for s in processed.samples}
                for record in processed.records:
                    item = {**base, **record, 'segment_index': segment_index,
                            'segment_start_seconds': start, 'segment_frame_index': record['frame_index'],
                            'timestamp_seconds': round(start + record['timestamp_seconds'], 6),
                            'crop_path': None}
                    sample = samples.get(record['frame_index'])
                    if sample is not None and record['faces_detected'] == 1 and record['status'] == 'READY':
                        relative = Path(row['split']) / Path(row['id']).stem / f's{segment_index:03d}_f{record["frame_index"]:06d}.png'
                        target = output / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not write_image(target, cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR)):
                            raise OSError('Could not save PNG crop')
                        item.update(crop_path=relative.as_posix(), crop_sha256=digest_file(target))
                        crops.append(item)
                    frames.append(item)
        except Exception as exc:
            errors.append({'segment_index': segment_index, 'start_seconds': start,
                           'error_code': getattr(exc, 'code', type(exc).__name__), 'error': str(exc)[:500]})
    eligible, reasons, coverage = quality_decision(frames, bool(errors))
    for item in frames:
        item.update(quality_eligible=eligible, review_reasons=reasons)
    return {'source_video_id': row['id'], 'split': row['split'], 'label': row['label'],
            'group_id': row['group_id'], 'duration_seconds': duration,
            'segments': len(segment_ranges(duration)), 'frames_expected': len(frames),
            'single_face_crops': len(crops), 'single_face_coverage': coverage,
            'quality_eligible': eligible, 'review_reasons': reasons, 'errors': errors}, frames, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/raw'))
    parser.add_argument('--manifests', type=Path, default=Path('data/manifests/momo-v2-v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory; existing crops are never overwritten.')
    rows = load_rows(args.manifests)
    detector = YuNetDetector()
    args.output.mkdir(parents=True)
    root = args.dataset.resolve()
    start = time.perf_counter()
    config = {'preprocessing': asdict(MODEL_CONFIG), 'detector_sha256': MODEL_SHA256,
        'input_manifest_sha256': {s: digest_file(args.manifests / f'{s}.csv') for s in ('train', 'val', 'test')},
        'normalization': 'h264_24fps_max720_crf20',
        'long_video_policy': 'consecutive <=30 second segments covering the whole source; same split/group',
        'storage': 'RGB uint8 lossless PNG; normalize to float32 CHW using recorded mean/std at training time',
        'scope': 'Only train/val/test videos; excluded images and quarantined videos are not processed',
        'quality_policy': 'Reject all crops of a source video if any sampled frame has multiple faces, any processing/decode error, or <50% single-face coverage',
        'limitations': ['Source-video labels are weak frame labels; edited intervals not verified.',
            'All videos already observed during development; no independent test.',
            'Rights remain NOT_VERIFIED; quality eligibility does not grant usage rights.',
            'No face identity tracking or near-duplicate search; 1 fps can miss short edits.']}
    (args.output / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    all_frames, all_crops, videos = [], [], []
    with (args.output / 'frames.jsonl').open('x', encoding='utf-8') as records:
        for index, row in enumerate(rows):
            try:
                video, frames, crops = process_video(row, root, args.output, detector)
            except Exception as exc:
                video = {'source_video_id': row['id'], 'split': row['split'], 'label': row['label'],
                         'quality_eligible': False, 'single_face_crops': 0, 'review_reasons': ['SOURCE_INTEGRITY_ERROR'],
                         'errors': [{'error': str(exc)[:500]}]}
                frames, crops = [], []
            videos.append(video)
            all_frames.extend(frames)
            all_crops.extend(crops)
            for frame in frames:
                records.write(json.dumps(frame, ensure_ascii=False) + '\n')
            records.flush()
            print(f'{index+1}/{len(rows)} {row["id"]} crops={len(crops)} eligible={video["quality_eligible"]}', flush=True)
    fields = list(dict.fromkeys(k for row in all_crops for k in row)) or ['source_video_id', 'split', 'label', 'crop_path']
    write_csv(args.output / 'crops.csv', all_crops, fields)
    for split in ('train', 'val', 'test'):
        write_csv(args.output / f'{split}.csv', [r for r in all_crops if r['split'] == split and r['quality_eligible']], fields)
    write_csv(args.output / 'review.csv', [r for r in all_crops if not r['quality_eligible']], fields)
    summary = {'purpose': 'Face crop preparation, no training or classification performed',
        'source_videos': len(rows), 'sampled_frames': len(all_frames), 'saved_crops': len(all_crops),
        'quality_eligible_videos': sum(v['quality_eligible'] for v in videos),
        'frame_statuses': dict(Counter(r['status'] for r in all_frames)),
        'sampled_multiple_face_frames': sum(r.get('faces_detected', 0) > 1 for r in all_frames),
        'splits': {s: {'source_videos': sum(r['split'] == s for r in rows),
                      'quality_eligible_videos': sum(v['split'] == s and v['quality_eligible'] for v in videos),
                      'all_crops': sum(r['split'] == s for r in all_crops),
                      'quality_eligible_crops': sum(r['split'] == s and r['quality_eligible'] for r in all_crops),
                      'quality_eligible_labels': dict(Counter(r['class_name'] for r in all_crops if r['split'] == s and r['quality_eligible']))}
                   for s in ('train', 'val', 'test')},
        'errors': sum(bool(v['errors']) for v in videos), 'videos': videos,
        'wall_seconds': round(time.perf_counter() - start, 3)}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'videos'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
