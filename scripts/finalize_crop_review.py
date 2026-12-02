"""Apply recorded visual quality decisions; retain provenance labels, never infer truth from looks."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_momo_dataset import digest_file, write_csv

REVIEWED_CSV_SHA256 = '74c992b0428f97923000372d9d591f7af0f0c376b1e5a66b05090101f39c7a6b'


def quality_decision(record):
    # Reviewed on flagged sheets 01/02: the reflected forehead/head repeats above the real head.
    if record['source_video_id'] == 'video_real_012.mp4':
        return 'EXCLUDE_CROP_ARTIFACT', 'Repeated head region introduced by reflection padding; label unchanged'
    if 'LOW_LAPLACIAN_VARIANCE' in json.loads(record['auto_review_flags']):
        return 'KEEP_LOW_DETAIL', 'Face remains visible; retain realistic compression/low detail rather than selecting only sharp images'
    return 'KEEP_MILD_PADDING', 'Face remains visible; sampled padding does not repeat the head as in real_012'


def verify_source_labels(dataset, index_path):
    index = json.loads(index_path.read_text(encoding='utf-8'))
    lookup = {e['path']: e for e in index['entries']}
    with (dataset / 'metadata.csv').open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['type'] == 'video']
    results = {}
    for row in rows:
        path = (dataset / row['path']).resolve()
        if not path.is_relative_to(dataset.resolve()):
            raise ValueError('Unsafe source video path')
        crc = 0
        with path.open('rb') as stream:
            while block := stream.read(1024*1024):
                crc = zlib.crc32(block, crc)
        entry = lookup.get(row['original_path'])
        folder_label = '0' if '/real/' in row['original_path'] else '1' if '/fake/' in row['original_path'] else None
        matches = bool(entry and entry['bytes'] == path.stat().st_size and entry['crc32'] == f'{crc:08x}'
                       and folder_label == row['label'])
        if not matches:
            raise ValueError('Source-label correspondence mismatch: ' + row['id'])
        results[row['id']] = {'source_label': row['label'], 'publisher_path': row['original_path'],
            'mirror_size_crc32_match': True, 'source_file_sha256': digest_file(path),
            'independent_forensic_label_verified': False,
            'rights_verified': False}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crops', type=Path, default=Path('data/processed/momo-face-crops-v1'))
    parser.add_argument('--review', type=Path, default=Path('outputs/crop-review-v2/review.csv'))
    parser.add_argument('--index', type=Path, default=Path('outputs/data-expansion-sources/bitmind-zip-index.json'))
    parser.add_argument('--dataset', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    if digest_file(args.review) != REVIEWED_CSV_SHA256:
        raise ValueError('Visual decisions apply only to the exact reviewed crop list; review changed input again')
    sources = verify_source_labels(args.dataset, args.index)
    review_rows = list(csv.DictReader(args.review.open(encoding='utf-8-sig')))
    decisions = {}
    for row in review_rows:
        if not json.loads(row['auto_review_flags']):
            continue
        decision, reason = quality_decision(row)
        row.update(visual_quality_decision=decision, visual_quality_reason=reason,
                   visual_review_resolution='148x148 contact sheet; all 253 flagged crops inspected',
                   source_label_correspondence_verified=True, independent_forensic_label_verified=False)
        decisions[row['crop_path']] = row
    if len(decisions) != 253:
        raise ValueError('Recorded visual review applies only to the audited 253-crop set')
    args.output.mkdir(parents=True)
    all_retained, excluded = [], []
    for split in ('train', 'val', 'test'):
        rows = list(csv.DictReader((args.crops / f'{split}.csv').open(encoding='utf-8-sig')))
        retained = []
        for row in rows:
            source = sources[row['source_video_id']]
            if row['label'] != source['source_label'] or row['source_sha256'] != source['source_file_sha256']:
                raise ValueError('Crop label/video hash does not match verified publisher correspondence')
            decision = decisions.get(row['crop_path'])
            row.update(visual_quality_decision=decision['visual_quality_decision'] if decision else 'NOT_FLAGGED_AUTOMATIC_AUDIT',
                       source_label_correspondence_verified=True, independent_forensic_label_verified=False)
            if row['visual_quality_decision'].startswith('EXCLUDE'):
                excluded.append(row)
                continue
            relative = Path(row['crop_path'])
            source_path = (args.crops / relative).resolve()
            if not source_path.is_relative_to(args.crops.resolve()) or digest_file(source_path) != row['crop_sha256']:
                raise ValueError('Crop integrity mismatch')
            target = args.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, target)
            retained.append(row)
        write_csv(args.output / f'{split}.csv', retained, list(rows[0]))
        all_retained.extend(retained)
    fields = list(all_retained[0])
    write_csv(args.output / 'crops.csv', all_retained, fields)
    write_csv(args.output / 'excluded-after-review.csv', excluded, fields)
    write_csv(args.output / 'visual-review-decisions.csv', list(decisions.values()), list(next(iter(decisions.values()))))
    config = json.loads((args.crops / 'config.json').read_text(encoding='utf-8'))
    config.update(review_parent_config_sha256=digest_file(args.crops / 'config.json'),
                  review_csv_sha256=REVIEWED_CSV_SHA256,
                  source_label_evidence='publisher mirror paths + file size/CRC32 + local SHA-256 trace',
                  visual_review_complete_for_flagged_crops_only=True,
                  source_rights_verified=False, independent_forensic_labels_verified=False)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    summary = {'input_crops': len(all_retained)+len(excluded), 'flagged_crops_visually_reviewed': len(decisions),
               'review_csv_sha256': REVIEWED_CSV_SHA256,
               'decisions': dict(Counter(r['visual_quality_decision'] for r in decisions.values())),
               'retained_crops': len(all_retained), 'excluded_crops': len(excluded),
               'retained_by_split': dict(Counter(r['split'] for r in all_retained)),
               'source_video_label_correspondence_checked': len(sources), 'source_label_changes': 0,
               'publisher_mirror_commit': json.loads(args.index.read_text())['commit'],
               'source_verification': sources,
               'limitations': ['CRC32/size correspondence to the mirror is not cryptographic authentication of original FF++.',
                   'No independent forensic REAL/FAKE or manipulated-interval verification.',
                   'Only 253 flagged crops visually reviewed in this pass, other crops retain automatic quality status.',
                   'FF++ access not granted; quality review does not clear usage rights.',
                   'Splits unchanged; no additional training performed.']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_verification'},indent=2))


if __name__ == '__main__':
    main()
