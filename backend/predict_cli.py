"""Download the verified deepfake checkpoint or run actual image inference."""
import argparse
import json
from pathlib import Path
import sys

from backend.app.services.deepfake_detector import (
    DEFAULT_CHECKPOINT, ModelError, XceptionDetector, download_checkpoint, predict_image,
)
from backend.app.services.face_detector import DEFAULT_MODEL, YuNetDetector
from backend.app.services.preprocessing import MediaError


def main(argv=None):
    parser = argparse.ArgumentParser(description='DeepShield AI Xception image prediction (T06)')
    commands = parser.add_subparsers(dest='command', required=True)
    download = commands.add_parser('download-model')
    download.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    image = commands.add_parser('image')
    image.add_argument('--input', required=True, type=Path)
    image.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    image.add_argument('--face-model', type=Path, default=DEFAULT_MODEL)
    image.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    image.add_argument('--output', type=Path, help='Optional new JSON output file')
    args = parser.parse_args(argv)
    try:
        if args.command == 'download-model':
            print(download_checkpoint(args.checkpoint))
            return 0
        if args.output and args.output.exists():
            raise ValueError('Output exists; choose a new filename')
        classifier = XceptionDetector(args.checkpoint, args.device)
        result = predict_image(args.input, YuNetDetector(args.face_model), classifier)
        serialized = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf-8') as output:
                output.write(serialized + '\n')
        print(serialized)
        return 0 if result['status'] == 'SUCCESS' else 2
    except MediaError as exc:
        print(json.dumps({'status': 'ERROR', 'code': exc.code, 'message': str(exc),
                          'http_status': exc.http_status}), file=sys.stderr)
        return 1
    except (ModelError, OSError, ValueError) as exc:
        print(json.dumps({'status': 'ERROR', 'code': 'MODEL_OR_CONFIGURATION_ERROR',
                          'message': str(exc)}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
