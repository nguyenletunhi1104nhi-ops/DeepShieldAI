"""Extract a local dataset ZIP into a NEW directory without path traversal."""
import argparse
from pathlib import Path
import shutil
import stat
import zipfile


def extract_dataset(archive: Path, destination: Path):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        total = 0
        seen = set()
        for member in source.infolist():
            relative = Path(member.filename)
            target = (destination / relative).resolve()
            if (relative.is_absolute() or not target.is_relative_to(destination)
                    or ':' in member.filename or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError('ZIP contains an unsafe path')
            key = str(target).casefold()
            if key in seen:
                raise ValueError('ZIP contains duplicate paths')
            seen.add(key)
            total += member.file_size
            if total > 2 * 1024**3:
                raise ValueError('ZIP expands beyond 2 GiB')
        destination.mkdir(parents=True, exist_ok=False)
        for member in source.infolist():
            target = destination / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as incoming, target.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/raw'))
    args = parser.parse_args()
    extract_dataset(args.zip, args.output)
    print(f'Extracted dataset to {args.output.resolve()}')
