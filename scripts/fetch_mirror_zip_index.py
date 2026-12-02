"""Read only the public MoMo mirror ZIP directory, never its video payloads."""
import argparse
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile


class RangeReader(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position, self.bytes_read = url, size, 0, 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if not 0 <= position <= self.size:
            raise ValueError('Invalid remote ZIP seek')
        self.position = position
        return position

    def tell(self):
        return self.position

    def read(self, count=-1):
        count = self.size - self.position if count < 0 else min(count, self.size - self.position)
        if not count:
            return b''
        if count > 8*1024**2 or self.bytes_read + count > 16*1024**2:
            raise ValueError('Remote ZIP metadata read limit exceeded')
        end = self.position + count - 1
        request = urllib.request.Request(self.url, headers={
            'User-Agent': 'DeepShieldAI-label-audit', 'Range': f'bytes={self.position}-{end}'})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {self.position}-{end}/{self.size}':
                raise ValueError('Server did not honor bounded range request')
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError('Unexpected remote ZIP range length')
        self.position += count
        self.bytes_read += count
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file')
    repo = 'bitmind/FaceForensicsC23'
    request = urllib.request.Request('https://huggingface.co/api/datasets/' + repo,
                                     headers={'User-Agent': 'DeepShieldAI-label-audit'})
    with urllib.request.urlopen(request, timeout=30) as response:
        commit = json.loads(response.read(2_000_000))['sha']
    archive = 'FaceForensics++_C23.zip'
    url = f'https://huggingface.co/datasets/{repo}/resolve/{commit}/' + urllib.parse.quote(archive)
    remote = RangeReader(url, 17883848075)
    with zipfile.ZipFile(remote) as zipped:
        entries = [{'path': item.filename, 'crc32': f'{item.CRC:08x}', 'bytes': item.file_size}
                   for item in zipped.infolist() if not item.is_dir()]
    result = {'repository': repo, 'commit': commit, 'archive_url': url,
              'metadata_bytes_downloaded': remote.bytes_read, 'video_payload_downloaded': False,
              'archive_lfs_sha256': '914870ed8dbadec6f6c40d6113fd66956ebadbb3e5197165ee503bdf46d97835',
              'entries': entries,
              'limitations': ['CRC32 + size are correspondence checks, not cryptographic authentication.',
                              'Mirror labels are not independently verified forensic ground truth or usage permission.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'entries'}, indent=2))
    print('First entries:', entries[:3])


if __name__ == '__main__':
    main()
