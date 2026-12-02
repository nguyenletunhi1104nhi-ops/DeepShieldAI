"""Export baseline failure lists and a small crop contact sheet; no threshold fitting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_momo_dataset import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    output = args.run / 'analysis'
    if output.exists():
        parser.error('Analysis output already exists')
    predictions = [json.loads(line) for line in (args.run / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    frames = [json.loads(line) for line in (args.run / 'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    output.mkdir()
    fields = ['id', 'source_label', 'source_path', 'candidate_pair_id', 'status', 'label',
              'fake_score', 'max_fake_score', 'binary_label', 'coverage', 'frames_valid', 'frames_expected',
              'saved_crops', 'wall_seconds', 'reason', 'error_code']
    categories = {
        'all-video-results': predictions,
        'fake-missed-as-REAL': [r for r in predictions if r['source_label'] == 1 and r.get('label') == 'REAL'],
        'real-false-alarm-FAKE': [r for r in predictions if r['source_label'] == 0 and r.get('label') == 'FAKE'],
        'uncertain': [r for r in predictions if r.get('label') == 'UNCERTAIN'],
        'insufficient-data': [r for r in predictions if r['status'] == 'INSUFFICIENT_DATA'],
        'errors': [r for r in predictions if r['status'] == 'ERROR']}
    for name, rows in categories.items():
        write_csv(output / f'{name}.csv', rows, fields)
    first_crop = {}
    for frame in frames:
        if frame.get('crop_path'):
            first_crop.setdefault(frame['source_video_id'], frame)
    # Show a fixed small set per source/result group for qualitative inspection only.
    selected = []
    groups = [(0, 'REAL'), (0, 'FAKE'), (0, 'UNCERTAIN'), (1, 'REAL'), (1, 'FAKE'), (1, 'UNCERTAIN')]
    for source_label, label in groups:
        selected.extend([r for r in predictions if r['source_label'] == source_label and
                         r.get('label') == label and r['id'] in first_crop][:2])
    sheet = Image.new('RGB', (800, max(1, (len(selected)+3)//4)*238), 'white')
    draw = ImageDraw.Draw(sheet)
    preview_index = []
    for index, row in enumerate(selected):
        x, y = (index % 4)*200, (index//4)*238
        frame = first_crop[row['id']]
        with Image.open(args.run / frame['crop_path']) as image:
            sheet.paste(image.resize((196,196)), (x, y))
        name = Path(row['source_path']).name
        draw.text((x+3, y+198), f"{name} source={'REAL' if row['source_label']==0 else 'FAKE'}", fill='black')
        draw.text((x+3, y+211), f"video: {row['label']} {row['fake_score']:.3f}", fill='black')
        draw.text((x+3, y+224), f"crop at {frame['timestamp_seconds']:.2f}s", fill='black')
        preview_index.append({'id': row['id'], 'source_label': row['source_label'], 'video_result': row['label'],
                              'video_fake_score': row['fake_score'], 'crop_path': frame['crop_path'],
                              'crop_timestamp_seconds': frame['timestamp_seconds']})
    sheet.save(output / 'baseline-examples.jpg', quality=94)
    (output / 'preview-index.json').write_text(json.dumps(preview_index, indent=2), encoding='utf-8')
    summary = {'csv_counts': {k:len(v) for k,v in categories.items()}, 'preview_crops': len(selected),
               'missed_fake_with_any_sample_score_at_least_0_7': sum(
                   r.get('max_fake_score', 0) >= .7 for r in categories['fake-missed-as-REAL']),
               'note': 'Preview uses first crop; shown score is the whole video mean, not a claim about that individual frame.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
