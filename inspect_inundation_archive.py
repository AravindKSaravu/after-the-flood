"""Read only the public ZIP directory, using bounded HTTP ranges, not test labels."""
import io
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


class RemoteFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def read(self, count=-1):
        count = min(self.size - self.position, count if count >= 0 else self.size - self.position)
        if count <= 0:
            return b''
        start, end = self.position, self.position + count - 1
        with urlopen(Request(self.url, headers={'Range': f'bytes={start}-{end}'}), timeout=90) as response:
            assert response.status == 206 and response.headers['Content-Range'].startswith(f'bytes {start}-')
            value = response.read(count)
        assert len(value) == count
        self.position += count
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nested-tiles', action='store_true', help='Stream the nested ZIP into a bounded tail buffer to inspect its file names')
    args = parser.parse_args()
    record = json.loads(Path('work/event_expansion/zenodo_record.json').read_text())
    file = next(f for f in record['files'] if f['key'] == 'Raw Data.zip')
    with ZipFile(RemoteFile(file['links']['self'], file['size'])) as archive:
        rows = [{'name': i.filename, 'bytes': i.file_size, 'compressed': i.compress_size, 'crc32': i.CRC}
                for i in archive.infolist()]
        Path('work/event_expansion/archive_inventory.json').write_text(json.dumps(rows, indent=2))
        print('Entries', len(rows))
        print('\n'.join(str(r) for r in rows[:65]))
        if args.nested_tiles:
            tail, total = b'', 0
            with archive.open('Raw Data/Tiles.zip') as source:
                while True:
                    block = source.read(32 * 1024 ** 2)
                    if not block:
                        break
                    total += len(block)
                    tail = (tail + block)[-64 * 1024 ** 2:]
                    print(f'Streamed nested directory source {total}/{2087602415} bytes; no files written', flush=True)
            class TailFile(io.BytesIO):
                def seek(self, offset, whence=0):
                    base = total - len(tail)
                    absolute = offset if whence == 0 else self.tell() + offset if whence == 1 else total + offset
                    assert absolute >= base
                    return super().seek(absolute - base) + base
                def tell(self):
                    return super().tell() + total - len(tail)
            with ZipFile(TailFile(tail)) as inner:
                entries = [{'name': i.filename, 'bytes': i.file_size, 'compressed': i.compress_size,
                            'crc32': i.CRC} for i in inner.infolist()]
            Path('work/event_expansion/tile_inventory.json').write_text(json.dumps(entries, indent=2))
            print('Nested entries', len(entries), json.dumps(entries[:35], indent=2), flush=True)


if __name__ == '__main__':
    main()
