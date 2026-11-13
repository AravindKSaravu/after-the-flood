"""Download and extract the public SpaceNet 8 Germany dataset."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

NAME = "Germany_Training_Public.tar.gz"
SHA256 = "2401e167864cd94637d4a88068311edf1f06218f74ccc9641291d724c918a737"
URL = f"https://spacenet-dataset.s3.amazonaws.com/spacenet/SN8_floods/tarballs/{NAME}"


def verify_archive(archive):
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256:
        raise RuntimeError(f"Unexpected SHA-256 for {archive}: {actual}")


def fetch(root, archive):
    root.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        with urlopen(URL, timeout=60) as response:
            expected = int(response.headers["Content-Length"])
            if shutil.disk_usage(archive.parent).free < expected + 1_000_000_000:
                raise RuntimeError("Insufficient disk space for archive download")
            print(f"Downloading {expected:,} bytes", flush=True)
            with temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        if temporary.stat().st_size != expected:
            raise RuntimeError("Incomplete download")
        verify_archive(temporary)
        temporary.replace(archive)
    else:
        verify_archive(archive)
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        size = sum(member.size for member in members)
        existing = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        free = shutil.disk_usage(root).free
        print(f"Archive {archive.stat().st_size:,} bytes; extraction {size:,} bytes; free {free:,} bytes",
              flush=True)
        if free + existing < size + 1_000_000_000:
            raise RuntimeError("Insufficient disk space for extraction plus 1 GB headroom")
        stream.extractall(root, members=members, filter="data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/Germany"))
    parser.add_argument("--archive", type=Path, default=Path("data") / NAME)
    args = parser.parse_args()
    fetch(args.data, args.archive)
