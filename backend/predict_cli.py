"""Download the verified checkpoint or analyze images/videos with pretrained Xception."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile

from backend.app.services.deepfake_detector import (
    DEFAULT_CHECKPOINT, ModelError, XceptionDetector, download_checkpoint, predict_image,
)
from backend.app.services.face_detector import DEFAULT_MODEL, YuNetDetector
from backend.app.services.preprocessing import MediaError
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_prediction import predict_video
from backend.app.services.video_aggregation import VideoPolicy


def main(argv=None):
    parser = argparse.ArgumentParser(description='DeepShield AI pretrained Xception image/video prediction')
    commands = parser.add_subparsers(dest='command', required=True)
    download = commands.add_parser('download-model')
    download.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    media_commands = {name: commands.add_parser(name) for name in ('image', 'video')}
    for command in media_commands.values():
        command.add_argument('--input', required=True, type=Path)
        command.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
        command.add_argument('--face-model', type=Path, default=DEFAULT_MODEL)
        command.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        command.add_argument('--alignment', choices=['square', 'yunet_5pt'], default='square',
                             help='Experimental 5-point alignment or existing square crop')
        command.add_argument('--output', type=Path, help='Optional new JSON output file')
    video = media_commands['video']
    video.add_argument('--model',choices=['pretrained','regional'],default='pretrained',help='Explicit trained regional ensemble or legacy pretrained baseline')
    video.add_argument('--sample-fps', type=float, choices=[1., 2.], default=1.)
    video.add_argument('--aggregation', choices=['mean', 'mean_or_sustained_run'], default='mean')
    video.add_argument('--no-thumbnails', action='store_true', help='Omit base64 face thumbnails from JSON')
    video.add_argument('--temp-dir', type=Path,
                       default=Path(__file__).resolve().parents[1] / 'outputs' / 'cli-runtime',
                       help='Writable parent for temporary normalized videos; each run cleans its own files')
    args = parser.parse_args(argv)
    try:
        if args.command == 'download-model':
            print(download_checkpoint(args.checkpoint))
            return 0
        if args.output and args.output.exists():
            raise ValueError('Output exists; choose a new filename')
        with ExitStack() as stack:
            source = args.input
            metadata = {}
            if args.command == 'video':
                args.temp_dir.mkdir(parents=True, exist_ok=True)
                temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix='deepshield-xception-', dir=args.temp_dir))
                source = Path(temporary) / 'preview.mp4'
                # Same format, byte/duration limits and normalization used by the web.
                metadata = normalize_video(args.input, source)
            classifier = XceptionDetector(args.checkpoint, args.device, alignment=args.alignment)
            if args.command=='video' and args.model=='regional':
                if args.alignment!='square':raise ValueError('Regional model requires its trained square-crop contract')
                from backend.app.services.regional_detector import RegionalDetector
                classifier=RegionalDetector(encoder=classifier)
            faces = YuNetDetector(args.face_model)
            if args.command == 'video':
                result = predict_video(source, faces, classifier, thumbnails=not args.no_thumbnails,
                                       policy=VideoPolicy(args.sample_fps, args.aggregation))
                result.update(metadata)
            else:
                result = predict_image(source, faces, classifier)
        serialized = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf-8') as output:
                output.write(serialized + '\n')
        # JSON escapes preserve Vietnamese text on Windows consoles/pipes whose
        # active encoding cannot represent it; the saved report remains UTF-8.
        print(json.dumps(result, ensure_ascii=True, indent=2))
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
