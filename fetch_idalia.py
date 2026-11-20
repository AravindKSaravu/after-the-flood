"""Fetch the three pinned, checksum-verified CRASAR external-test source files."""
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from independent_idalia import DATA, OUT, sha


def main():
    p = json.loads((OUT / 'protocol.json').read_text())
    expected = json.loads((OUT / 'preprocessing.json').read_text())['source_sha256']
    DATA.mkdir(parents=True, exist_ok=True)
    for key, local in [('image', '20230830-SteinhatcheeRiver.geo.tif'),
                       ('road_labels', '20230830-SteinhatcheeRiver.geo.tif.json'),
                       ('road_alignment', 'alignment.json')]:
        path = DATA / local
        if path.exists() and sha(path) == expected[local]:
            print(f'Verified {local}', flush=True)
            continue
        url = f'https://huggingface.co/datasets/{p["dataset"]}/resolve/{p["revision"]}/{p[key]}'
        temporary = path.with_suffix(path.suffix + '.download')
        print(f'Downloading {url}', flush=True)
        with urlopen(url, timeout=120) as source, temporary.open('wb') as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        assert sha(temporary) == expected[local], f'Checksum mismatch: {local}'
        temporary.replace(path)


if __name__ == '__main__':
    main()
