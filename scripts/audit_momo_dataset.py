"""Audit local media and preserve FF++ source splits, without copying media or crops."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.video_normalization import ffmpeg_binary


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        self.parent[max(a, b)] = min(a, b)


def load_official(directory):
    sources = json.loads((directory / 'sources.json').read_text(encoding='utf-8'))
    membership, groups = {}, Groups()
    for split in ('train', 'val', 'test'):
        path = directory / f'{split}.json'
        if digest_file(path) != sources['files'][split]['sha256']:
            raise ValueError(f'Official split checksum mismatch: {split}')
        for pair in json.loads(path.read_text(encoding='utf-8')):
            if len(pair) != 2 or any(not re.fullmatch(r'\d{3}', x) for x in pair):
                raise ValueError('Malformed official source pair')
            groups.join('ffpp:' + pair[0], 'ffpp:' + pair[1])
            for item in pair:
                if item in membership and membership[item] != split:
                    raise ValueError('Official source ID crosses splits')
                membership[item] = split
    return membership, groups, sources


def source_details(row, membership):
    """A numeric ID identifies a source video, never a verified person identity."""
    original = row.get('original_path', '').replace('\\', '/')
    path = Path(original)
    method = path.parent.name if row['label'] == '1' else 'original'
    if row['type'] != 'video':
        return [], 'excluded', 'StyleGAN_image_outside_face_manipulation_video_scope', 'StyleGAN' if row['label'] == '1' else 'real_image'
    if row.get('source') != 'bitmind/FaceForensicsC23' or not original.startswith('FaceForensics++_C23/'):
        return [], 'quarantine', 'unverified_source_namespace', method
    pattern = r'(\d{3})' if row['label'] == '0' else r'(\d{3})_(\d{3})'
    match = re.fullmatch(pattern, path.stem)
    allowed = {'Deepfakes', 'FaceSwap', 'Face2Face', 'NeuralTextures', 'FaceShifter'}
    if not match or (row['label'] == '1' and method not in allowed):
        return [], 'quarantine', 'unmapped_source_lineage', method
    ids = list(match.groups())
    splits = {membership.get(item) for item in ids}
    if len(splits) != 1 or None in splits:
        return ids, 'quarantine', 'unknown_or_cross_split_source_ids', method
    return ids, splits.pop(), '', method


def audit_media(path, media_type):
    info = {'bytes': path.stat().st_size, 'sha256': digest_file(path), 'decode_status': 'OK'}
    if media_type == 'image':
        with Image.open(path) as source:
            source.load()
            rgb = ImageOps.exif_transpose(source).convert('RGB')
            info.update(width=rgb.width, height=rgb.height,
                        decoded_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        info['web_limit_issues'] = ['IMAGE_TOO_LARGE'] if info['bytes'] > 10 * 1024**2 else []
    elif media_type == 'video':
        probe = subprocess.run([ffmpeg_binary('ffprobe'), '-v', 'error', '-show_entries',
            'format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames',
            '-of', 'json', str(path)], capture_output=True, check=True, timeout=20)
        data = json.loads(probe.stdout)
        video = next(s for s in data['streams'] if s['codec_type'] == 'video')
        duration = float(data['format']['duration'])
        if not 0 < duration < 3600:
            raise ValueError('Invalid or unexpectedly long duration')
        decode = subprocess.run([ffmpeg_binary('ffmpeg'), '-v', 'error', '-nostdin', '-xerror',
            '-threads', '2', '-filter_threads', '1', '-i', str(path), '-map', '0:v:0', '-an',
            '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-fps_mode', 'passthrough', '-threads', '2',
            '-f', 'hash', '-hash', 'sha256', 'pipe:1'], capture_output=True, check=True, timeout=120)
        decoded = decode.stdout.decode('ascii').strip()
        if not re.fullmatch(r'SHA256=[0-9a-f]{64}', decoded) or decode.stderr.strip():
            raise ValueError('Full video decode reported an error')
        info.update(width=int(video['width']), height=int(video['height']),
                    duration_seconds=duration, fps=video['avg_frame_rate'],
                    frame_count=video.get('nb_frames'), codec=video['codec_name'],
                    decoded_sha256=decoded.split('=')[1])
        info['web_limit_issues'] = []
        if duration > 30.001:
            info['web_limit_issues'].append('VIDEO_TOO_LONG')
        if info['bytes'] > 50 * 1024**2:
            info['web_limit_issues'].append('VIDEO_TOO_LARGE')
    else:
        raise ValueError('Unknown media type')
    if info['width'] * info['height'] > 25_000_000:
        info['web_limit_issues'].append('INVALID_RESOLUTION')
    info['web_limits_ok'] = not info['web_limit_issues']
    return info


def assign_splits(rows, membership, groups):
    """Group source pairs + exact/decoded duplicates; quarantine conflicts, deduplicate."""
    buckets = defaultdict(list)
    for row in rows:
        ids, split, reason, method = source_details(row, membership)
        row.update(source_ids=ids, official_split=split, split=split, split_reason=reason,
                   manipulation=method, duplicate_of='', rights_status='NOT_VERIFIED',
                   independent_test=False, observed_during_development=True)
        node = 'file:' + row['id']
        groups.find(node)
        for item in ids:
            groups.join(node, 'ffpp:' + item)
        for field in ('sha256', 'decoded_sha256'):
            if row.get(field):
                # Include geometry and modality for decoded RGB hashes.
                key = (field, row.get('type') if field == 'decoded_sha256' else '',
                       row.get('width') if field == 'decoded_sha256' else '',
                       row.get('height') if field == 'decoded_sha256' else '', row[field])
                buckets[key].append(row)
    for members in buckets.values():
        for row in members[1:]:
            groups.join('file:' + members[0]['id'], 'file:' + row['id'])
    components = defaultdict(list)
    for row in rows:
        row['group_id'] = groups.find('file:' + row['id'])
        components[row['group_id']].append(row)
    for members in components.values():
        official = {r['official_split'] for r in members if r['official_split'] in {'train', 'val', 'test'}}
        invalid = any(r.get('decode_status') != 'OK' or r.get('integrity_issues') for r in members)
        unresolved = any(r['official_split'] in {'excluded', 'quarantine'} for r in members)
        if len(official) > 1 or invalid or (official and unresolved):
            for row in members:
                row.update(split='quarantine', split_reason='component_integrity_or_source_split_conflict')
    # Duplicate copies cannot silently reweight training; contradictory labels are quarantined.
    for members in buckets.values():
        if len(members) < 2:
            continue
        if len({r['label'] for r in members}) > 1:
            roots = {r['group_id'] for r in members}
            for row in rows:
                if row['group_id'] in roots:
                    row.update(split='quarantine', split_reason='duplicate_label_conflict')
        else:
            canonical = min(r['id'] for r in members)
            for row in members:
                if row['id'] != canonical and row['split'] in {'train', 'val', 'test'}:
                    row.update(split='excluded', split_reason='duplicate_copy', duplicate_of=canonical)
    assert_no_leakage(rows)


def assert_no_leakage(rows):
    seen = {}
    for row in rows:
        if row['split'] not in {'train', 'val', 'test'}:
            continue
        tokens = [('group', row['group_id'])] + [('source', i) for i in row['source_ids']]
        tokens += [('file_sha', row['sha256'])] if row.get('sha256') else []
        if row.get('decoded_sha256'):
            tokens.append(('decoded', row['type'], row['width'], row['height'], row['decoded_sha256']))
        for token in tokens:
            if token in seen and seen[token] != row['split']:
                raise ValueError(f'Cross-split leakage: {token}')
            seen[token] = row['split']


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/raw'))
    parser.add_argument('--official', type=Path, default=ROOT / 'configs/datasets/ffpp-official-splits')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory; existing manifests are never overwritten.')
    root = args.dataset.resolve()
    metadata = root / 'metadata.csv'
    rows = list(csv.DictReader(metadata.open(encoding='utf-8-sig')))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate manifest IDs')
    if any(r['label'] not in {'0', '1'} or r['class_name'] != ('REAL' if r['label'] == '0' else 'FAKE') for r in rows):
        raise ValueError('Invalid/inconsistent labels')
    membership, groups, sources = load_official(args.official)
    archive = zipfile.ZipFile(args.archive) if args.archive else None
    try:
        for index, row in enumerate(rows):
            path = (root / row['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Unsafe media path')
            row.update(original_split=row.get('split', ''), declared_sha256=row.get('sha256', ''), integrity_issues=[])
            try:
                info = audit_media(path, row['type'])
                row.update(info)
                if row['declared_sha256'] and row['declared_sha256'] != row['sha256']:
                    row['integrity_issues'].append('DECLARED_SHA_MISMATCH')
                if archive:
                    with archive.open(row['path']) as entry:
                        archived_hash = hashlib.file_digest(entry, 'sha256').hexdigest()
                    if archived_hash != row['sha256']:
                        row['integrity_issues'].append('ARCHIVE_SHA_MISMATCH')
            except Exception as exc:
                row.update(decode_status='ERROR', audit_error=str(exc)[:500], web_limits_ok=False)
            print(f"{index+1}/{len(rows)} {row['id']} {row['decode_status']}", flush=True)
    finally:
        if archive:
            archive.close()
    assign_splits(rows, membership, groups)
    listed = {(root / r['path']).resolve() for r in rows}
    unlisted = sorted(str(p.relative_to(root)).replace('\\', '/') for p in root.rglob('*')
                      if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.mp4', '.mov'} and p.resolve() not in listed)
    splits = ('train', 'val', 'test', 'quarantine', 'excluded')
    summary = {
        'purpose': 'Source-disjoint diagnostic/experimental split; NOT independent checkpoint validation',
        'metadata_sha256': digest_file(metadata), 'official_sources': sources,
        'archive_sha256': digest_file(args.archive) if args.archive else None,
        'total': len(rows), 'by_type_label': dict(Counter(f"{r['type']}/{r['class_name']}" for r in rows)),
        'decode_status': dict(Counter(r['decode_status'] for r in rows)),
        'integrity_issue_count': sum(bool(r['integrity_issues']) for r in rows),
        'splits': {s: {'total': sum(r['split'] == s for r in rows),
                       'labels': dict(Counter(r['class_name'] for r in rows if r['split'] == s)),
                       'methods': dict(Counter(r['manipulation'] for r in rows if r['split'] == s)),
                       'groups': len({r['group_id'] for r in rows if r['split'] == s})} for s in splits},
        'web_limit_issues': {r['id']: r.get('web_limit_issues', []) for r in rows if not r.get('web_limits_ok')},
        'quarantined': {r['id']: r['split_reason'] for r in rows if r['split'] == 'quarantine'},
        'unlisted_media': unlisted,
        'exact_duplicate_groups': duplicate_groups(rows, 'sha256'),
        'decoded_duplicate_groups': duplicate_groups(rows, 'decoded_sha256'),
        'cross_split_source_or_exact_duplicate_leakage': False,
        'rights_status': 'NOT_VERIFIED: upstream access/usage terms must be confirmed before training/use',
        'crop_contract': {'mode': 'square', 'margin_each_side': .2, 'output_size': 256,
                          'rgb': True, 'mean': [.5]*3, 'std': [.5]*3},
        'limitations': ['All 40 videos already used for development smoke checks; test is not blind.',
                       'Source IDs and duplicate hashes do not verify person identity separation.',
                       'No perceptual near-duplicate or face-identity audit; leakage absence is limited to known lineage/exact pixels.',
                       'FF++ train source overlap with pretrained checkpoint; official mapping is inferred from manifest paths, not authenticated provenance.',
                       '38 mapped videos are too few for reliable generalization claims; rights remain unverified.',
                       '100 StyleGAN/real images excluded from face-manipulation video training.',
                       'Long videos keep their source split; any later clips/crops must inherit it. No media transformed here.']}
    args.output.mkdir(parents=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(args.output / 'inventory.csv', rows, fields)
    for split in splits:
        write_csv(args.output / f'{split}.csv', [r for r in rows if r['split'] == split], fields)
    (args.output / 'inventory.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def duplicate_groups(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        if row.get(field):
            key = (row['type'], row.get('width'), row.get('height'), row[field]) if field == 'decoded_sha256' else row[field]
            grouped[key].append(row['id'])
    return [ids for ids in grouped.values() if len(ids) > 1]


if __name__ == '__main__':
    main()
