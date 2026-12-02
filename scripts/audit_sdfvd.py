"""Inventory the publisher SDFVD release as a separate, unused evaluation candidate."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_momo_dataset import audit_media, digest_file, duplicate_groups, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=Path('data/external/sdfvd-v1-release'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    source = json.loads((args.release / 'source.json').read_text(encoding='utf-8'))
    if digest_file(args.release / 'SDFVD.zip') != source['sha256']:
        raise ValueError('Publisher ZIP hash mismatch')
    root = args.release / 'raw' / 'SDFVD'
    paths = sorted(root.rglob('*.mp4'))
    if len(paths) != 106:
        raise ValueError('Publisher expected 106 videos; review unexpected file count')
    old = json.loads(Path('data/manifests/momo-v2-v1/inventory.json').read_text(encoding='utf-8'))
    old_sha = {r['sha256'] for r in old}
    old_decoded = {(r['type'], r['width'], r['height'], r['decoded_sha256']) for r in old}

    def inspect(path):
        relative = path.relative_to(root)
        match = re.fullmatch(r'v(s?)(\d+)\.mp4', path.name)
        folder_label = {'videos_real': 0, 'videos_fake': 1}.get(relative.parts[0])
        if match is None or folder_label is None or int(bool(match[1])) != folder_label:
            raise ValueError('Unexpected publisher naming/label: ' + str(relative))
        record = {'id': 'sdfvd_v1_' + relative.parts[0] + '_' + path.name,
                  'path': relative.as_posix(), 'type': 'video', 'label': folder_label,
                  'class_name': 'REAL' if folder_label == 0 else 'FAKE',
                  'source': source['doi'], 'publisher_declared_license': source['publisher_declared_license'],
                  'publisher_label_verified_from_folder': True, 'independent_forensic_label_verified': False,
                  'candidate_pair_id': 'sdfvd_number_' + match[2],
                  'pair_correspondence_status': 'FILENAME_INFERRED_NOT_CONFIRMED',
                  'group_id': 'sdfvd_v1_all_sources_pending_lineage_review',
                  'split': 'external_candidate_holdout', 'used_for_training': False,
                  'label_evidence': 'Publisher release, folder and filename; not model prediction'}
        try:
            record.update(audit_media(path, 'video'))
            record['exact_file_overlap_with_momo'] = record['sha256'] in old_sha
            record['exact_decoded_overlap_with_momo'] = ('video', record['width'], record['height'], record['decoded_sha256']) in old_decoded
        except Exception as exc:
            record.update(decode_status='ERROR', error=str(exc)[:500])
        return record

    rows = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        for record in executor.map(inspect, paths):
            rows.append(record)
            print(f"{len(rows)}/106 {record['path']} {record['decode_status']}", flush=True)
    pair_counts = Counter(r['candidate_pair_id'] for r in rows)
    if any(count != 2 for count in pair_counts.values()):
        raise ValueError('Unmatched publisher filename numbers')
    summary = {'dataset': source, 'download_sha256_verified': True, 'total_videos': len(rows),
        'labels': dict(Counter(r['class_name'] for r in rows)),
        'decode_status': dict(Counter(r['decode_status'] for r in rows)),
        'filename_candidate_pairs': len(pair_counts), 'pair_correspondence_confirmed': False,
        'within_dataset_exact_duplicates': duplicate_groups(rows, 'sha256'),
        'within_dataset_decoded_duplicates': duplicate_groups(rows, 'decoded_sha256'),
        'exact_file_overlap_with_momo': sum(r.get('exact_file_overlap_with_momo', False) for r in rows),
        'exact_decoded_overlap_with_momo': sum(r.get('exact_decoded_overlap_with_momo', False) for r in rows),
        'web_limit_issues': {r['id']:r.get('web_limit_issues') for r in rows if not r.get('web_limits_ok')},
        'split': 'external_candidate_holdout', 'training_performed': False, 'model_scoring_performed': False,
        'limitations': ['No frame-level manipulation labels or independent authenticity verification.',
            'Paired numbers are inferred from filenames; do not split until correspondence/lineage checked.',
            'Publisher CC BY 4.0 declaration recorded; underlying item-level rights/consent not independently audited.',
            'Exact hash checks do not exclude near duplicates, shared identities, or pretrained model exposure.',
            'No claims that this is an independent benchmark; preserve as unused candidate before evaluation.']}
    args.output.mkdir(parents=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(args.output / 'inventory.csv', rows, fields)
    (args.output / 'inventory.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
