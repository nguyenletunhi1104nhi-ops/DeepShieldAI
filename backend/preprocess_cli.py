"""Local commands for T05: preprocess media and audit the supplied dataset."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image

from backend.app.services.face_detector import DEFAULT_MODEL, MODEL_SHA256, YuNetDetector, download_model
from backend.app.services.image_processor import preprocess_image
from backend.app.services.preprocessing import MediaError, PreprocessConfig, PreprocessResult, config_dict
from backend.app.services.video_processor import preprocess_video


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def save_result(result: PreprocessResult, destination: Path, config: PreprocessConfig):
    destination.mkdir(parents=True, exist_ok=False)
    summary = result.summary()
    summary['config'] = config_dict(config)
    summary['detector'] = {'name': 'YuNet-2023mar', 'sha256': MODEL_SHA256}
    summary['tensor_contract'] = {'dtype': 'float32', 'layout': 'NCHW', 'color': 'RGB',
                                  'normalization': '(pixel / 255 - mean) / std',
                                  'checkpoint_compatibility': 'UNVERIFIED'}
    if result.samples:
        np.save(destination / 'faces.npy', np.stack([s.tensor for s in result.samples]), allow_pickle=False)
        for index, sample in enumerate(result.samples):
            filename = f'face_{index:03d}.png'
            Image.fromarray(sample.rgb).save(destination / filename)
            sample.metadata['crop_file'] = filename
            sample.metadata['tensor_index'] = index
    write_json(destination / 'metadata.json', summary)


def run_media(path: Path, detector, config):
    suffix = path.suffix.lower()
    if suffix in {'.jpg', '.jpeg', '.png'}:
        return preprocess_image(path, detector, config)
    if suffix == '.mp4':
        return preprocess_video(path, detector, config)
    raise MediaError('UNSUPPORTED_FORMAT', 'Dinh dang file khong duoc ho tro.', 415)


def process_dataset(root: Path, output: Path, detector, config: PreprocessConfig):
    """Use metadata.csv once (not the two overlapping per-media manifests)."""
    root = root.resolve()
    with (root / 'metadata.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    required = {'path', 'type', 'label', 'source'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('metadata.csv must include path/type/label/source and at least one row')
    output.mkdir(parents=True, exist_ok=False)
    records, seen_paths, seen_hashes = [], set(), {}
    start = time.perf_counter()
    for row in rows:
        entry = dict(row)
        try:
            relative = Path(row['path'])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root):
                raise MediaError('INVALID_PATH', 'Manifest path escapes dataset root')
            if row['path'] in seen_paths:
                raise MediaError('DUPLICATE_PATH', 'Repeated path in manifest')
            seen_paths.add(row['path'])
            if (row['type'] == 'image' and path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}
                    or row['type'] == 'video' and path.suffix.lower() != '.mp4'
                    or row['type'] not in {'image', 'video'}):
                raise MediaError('INVALID_TYPE', 'Manifest media type does not match file')
            if row['label'] not in {'0', '1'}:
                raise MediaError('INVALID_LABEL', 'Expected REAL=0 or FAKE=1')
            with path.open('rb') as media_file:
                digest = hashlib.file_digest(media_file, 'sha256').hexdigest()
            if row.get('sha256') and digest != row['sha256']:
                raise MediaError('HASH_MISMATCH', 'Source SHA256 differs from manifest')
            entry['verified_sha256'] = digest
            entry['duplicate_of'] = seen_hashes.get(digest)
            seen_hashes.setdefault(digest, row['path'])
            result = run_media(path, detector, config)
            # Keep the extension to avoid foo.jpg/foo.png output collisions.
            destination = output / 'media' / relative
            save_result(result, destination, config)
            entry.update({k: v for k, v in result.summary().items() if k != 'frames'})
            entry['output'] = destination.relative_to(output).as_posix()
        except MediaError as exc:
            entry.update(status='ERROR', error_code=exc.code, message=str(exc))
        except OSError:
            entry.update(status='ERROR', error_code='IO_ERROR', message='Could not read/write media')
        records.append(entry)
        print(f"[{len(records)}/{len(rows)}] {row['path']}: {entry['status']}", flush=True)
    with (output / 'manifest.jsonl').open('w', encoding='utf-8') as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False) + '\n')
    report = {
        'total': len(records), 'statuses': dict(Counter(r['status'] for r in records)),
        'errors': dict(Counter(r['error_code'] for r in records if r['status'] == 'ERROR')),
        'by_media_label_status': dict(Counter(f"{r['type']}/label={r['label']}/{r['status']}" for r in records)),
        'duplicate_files': sum(r.get('duplicate_of') is not None for r in records),
        'missing_split': sum(not r.get('split') for r in records),
        'frames_sampled': sum(r.get('frames_sampled', 0) for r in records),
        'faces_saved': sum(r.get('frames_valid', 0) for r in records),
        'elapsed_seconds': round(time.perf_counter()-start, 3),
        'python': platform.python_version(), 'platform': platform.platform(),
        'config': config_dict(config), 'detector_sha256': MODEL_SHA256,
        'note': 'Preprocessing validation only. No deepfake classification or accuracy measurement.',
        'split_note': 'Source split preserved. Missing split/identity metadata does not establish test independence.',
    }
    write_json(output / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='DeepShield AI face preprocessing (T05)')
    sub = parser.add_subparsers(dest='command', required=True)
    download = sub.add_parser('download-model')
    download.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    for command in ('image', 'video', 'dataset'):
        item = sub.add_parser(command)
        item.add_argument('--input', required=True, type=Path)
        item.add_argument('--output', required=True, type=Path, help='New output directory')
        item.add_argument('--model', type=Path, default=DEFAULT_MODEL)
        item.add_argument('--config', type=Path, help='JSON PreprocessConfig overrides')
    args = parser.parse_args(argv)
    try:
        if args.command == 'download-model':
            print(download_model(args.model))
            return 0
        config = PreprocessConfig(**json.loads(args.config.read_text(encoding='utf-8'))) if args.config else PreprocessConfig()
        detector = YuNetDetector(args.model)
        if args.command == 'dataset':
            report = process_dataset(args.input, args.output, detector, config)
            return 1 if report['errors'] else 0
        function = preprocess_image if args.command == 'image' else preprocess_video
        result = function(args.input, detector, config)
        save_result(result, args.output, config)
        print(json.dumps(result.summary(), ensure_ascii=False, indent=2))
        return 0 if result.status == 'READY' else 2
    except MediaError as exc:
        print(json.dumps({'status': 'ERROR', 'code': exc.code, 'message': str(exc), 'http_status': exc.http_status}), file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f'Configuration/output error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
