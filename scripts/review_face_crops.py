"""Audit crop pixels and export review sheets; quality flags are not ground truth."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.training import load_crop_rows, read_crop
from scripts.audit_momo_dataset import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crops', type=Path, default=Path('data/processed/momo-face-crops-v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    rows = [row for split in load_crop_rows(args.crops).values() for row in split]
    args.output.mkdir(parents=True)
    records, videos = [], defaultdict(list)
    for row in rows:
        # Integrity/mode/geometry check shares the exact training loader.
        read_crop(args.crops, row)
        with Image.open(args.crops / row['crop_path']) as image:
            rgb = np.asarray(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        bbox = json.loads(row['crop_xyxy_unclipped'])
        padding = json.loads(row['padding_tblr'])
        side = bbox[2] - bbox[0]
        padding_fraction = 1 - max(0, side-padding[0]-padding[1])*max(0, side-padding[2]-padding[3])/(side*side)
        flags = []
        if blur < 40:
            flags.append('LOW_LAPLACIAN_VARIANCE')
        if contrast < 10:
            flags.append('LOW_CONTRAST')
        if padding_fraction > .05:
            flags.append('REFLECTION_PADDING_REVIEW')
        record = {'crop_path': row['crop_path'], 'source_video_id': row['source_video_id'],
                  'split': row['split'], 'source_label': row['class_name'],
                  'timestamp_seconds': row['timestamp_seconds'], 'blur_laplacian_variance': round(blur, 3),
                  'gray_std': round(contrast, 3), 'padding_fraction': round(padding_fraction, 4),
                  'auto_review_flags': flags, 'manual_review_status': 'PENDING',
                  'manual_label_verified': False}
        records.append(record)
        videos[row['source_video_id']].append(row)
    write_csv(args.output / 'review.csv', records, list(records[0]))
    ids = sorted(videos)
    # Three spaced samples per source video, eight videos per contact-sheet page.
    for page, offset in enumerate(range(0, len(ids), 8), 1):
        subset = ids[offset:offset+8]
        canvas = Image.new('RGB', (800, 4*170), 'white')
        draw = ImageDraw.Draw(canvas)
        for item_index, video in enumerate(subset):
            candidates = sorted(videos[video], key=lambda r: float(r['timestamp_seconds']))
            x, y = (item_index % 2)*400, (item_index//2)*170
            for n, index in enumerate((0, len(candidates)//2, len(candidates)-1)):
                row = candidates[index]
                with Image.open(args.crops / row['crop_path']) as im:
                    canvas.paste(im.resize((128, 128)), (x+n*130, y+20))
                draw.text((x+n*130+3, y+150), f"{float(row['timestamp_seconds']):.1f}s", fill='black')
            draw.text((x+3, y+3), f"{video} | {candidates[0]['split']} | label={candidates[0]['class_name']}", fill='black')
        canvas.save(args.output / f'contact-sheet-{page:02d}.jpg', quality=92)
    summary = {'crops_audited': len(records), 'videos_represented': len(videos),
               'flagged_for_review': sum(bool(r['auto_review_flags']) for r in records),
               'flags': dict(Counter(flag for r in records for flag in r['auto_review_flags'])),
               'manual_review_complete': False, 'labels_independently_verified': False,
               'auto_thresholds': {'min_laplacian_variance': 40, 'min_gray_std': 10, 'max_padding_fraction': .05},
               'limitations': ['Heuristic flags prioritize review; no crops automatically removed or relabeled.',
                               'Contact sheets show three samples per video, not every crop.',
                               'Pixel quality cannot verify whether a face was manipulated.']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
