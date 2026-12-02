"""Download the public SDFVD v1 release, verify publisher SHA, safely extract."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_dataset import extract_dataset

SOURCE = {
    'dataset': 'SDFVD v1', 'doi': '10.17632/bcmkfgct2s.1',
    'page': 'https://data.mendeley.com/datasets/bcmkfgct2s/1',
    'authors': ['Shilpa Kaman', 'Dr. Aziz Makandar'],
    'publisher_declared_license': 'CC BY 4.0',
    'api': 'https://data.mendeley.com/public-api/datasets/bcmkfgct2s/files?folder_id=root&version=1',
    'file_id': 'a9ef71a3-b625-4682-a21c-f0579e85cdd4',
    'sha256': '734a101fdfd89d5b20ac69f510d6a7cf3b588a145c1993ba2488322ae50d95a5',
    'bytes': 182044263,
    'status': 'external_candidate_holdout_not_automatically_admitted_to_training',
    'limitations': ['Publisher supplies labels; independent forensic verification not performed.',
                    'Publisher cites Pexels video and Freepik face sources; item-level rights provenance is not supplied here.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    args.output.mkdir(parents=True)
    req = urllib.request.Request(SOURCE['api'], headers={'User-Agent': 'DeepShieldAI-dataset-audit'})
    with urllib.request.urlopen(req, timeout=30) as response:
        listing = json.loads(response.read(2_000_000))
    entry = next(item for item in listing if item['id'] == SOURCE['file_id'])
    details = entry['content_details']
    if details['sha256_hash'] != SOURCE['sha256'] or details['size'] != SOURCE['bytes']:
        raise ValueError('Publisher release changed; review source record before downloading')
    (args.output / 'publisher-files.json').write_text(json.dumps(listing, indent=2), encoding='utf-8')
    archive = args.output / 'SDFVD.zip'
    partial = args.output / 'SDFVD.zip.partial'
    digest, count = hashlib.sha256(), 0
    download = urllib.request.Request(details['download_url'], headers={'User-Agent': 'DeepShieldAI-dataset-audit'})
    with urllib.request.urlopen(download, timeout=90) as response, partial.open('xb') as target:
        while block := response.read(1024*1024):
            count += len(block)
            if count > SOURCE['bytes']:
                raise ValueError('Download larger than pinned release')
            digest.update(block)
            target.write(block)
            if count % (20*1024*1024) == 0:
                print(f'Downloaded {count//1024//1024} MiB', flush=True)
    if count != SOURCE['bytes'] or digest.hexdigest() != SOURCE['sha256']:
        raise ValueError('Downloaded release size/hash mismatch')
    partial.rename(archive)
    with zipfile.ZipFile(archive) as zipped:
        if sum(item.file_size for item in zipped.infolist()) > 512*1024**2:
            raise ValueError('Archive expansion exceeds dataset limit')
        names = zipped.namelist()
    extract_dataset(archive, args.output / 'raw')
    (args.output / 'source.json').write_text(json.dumps(SOURCE, indent=2), encoding='utf-8')
    print(json.dumps({'sha256_verified': True, 'entries': len(names), 'first_entries': names[:15]}, indent=2), flush=True)


if __name__ == '__main__':
    main()
