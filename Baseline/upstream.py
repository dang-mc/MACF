"""Fetch and check the pinned upstream source files required by the adapters."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DEFAULT_ROOT = Path(__file__).resolve().parent / 'upstream'
SOURCES = Path(os.environ.get('MACF_BASELINE_SOURCES', DEFAULT_ROOT)).expanduser().resolve()
MANIFEST = json.loads(Path(__file__).with_name('upstream-sources.json').read_text(encoding='utf-8'))
FILE_HASHES = {
    SOURCES / entry['directory'] / file: digest
    for entry in MANIFEST.values()
    for file, digest in entry['files'].items()
}


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_verified_source(path):
    expected = FILE_HASHES[path]
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing. Run python -m Baseline.upstream all')
    source = path.read_text(encoding='utf-8')
    if digest(source) != expected:
        raise ValueError(f'Upstream source checksum mismatch: {path}')
    return source


def download(entry, filename, expected):
    repo, commit = entry['repository'], entry['commit']
    urls = (
        f'https://raw.githubusercontent.com/{repo}/{commit}/{filename}',
        f'https://cdn.jsdelivr.net/gh/{repo}@{commit}/{filename}',
    )
    failures = []
    for url in urls:
        try:
            with urlopen(url, timeout=15) as response:
                source = response.read().decode('utf-8').replace('\r\n', '\n')
            if digest(source) != expected:
                raise ValueError('checksum mismatch')
            return source
        except (OSError, ValueError) as error:
            failures.append(f'{url}: {error}')
    raise OSError('\n'.join(failures))


def fetch(method, checkout_root=None):
    entry = MANIFEST[method]
    for file, expected in entry['files'].items():
        path = SOURCES / entry['directory'] / file
        if path.is_file() and digest(path.read_text(encoding='utf-8')) == expected:
            continue
        if checkout_root is None:
            source = download(entry, file, expected)
        else:
            repository = entry['repository'].split('/')[-1]
            local = checkout_root / repository / file
            source = local.read_text(encoding='utf-8')
            if digest(source) != expected:
                raise ValueError(f'Pinned source checksum mismatch: {local}')
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent,
                                delete=False) as file_stream:
            temp = Path(file_stream.name)
            try:
                file_stream.write(source)
                file_stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    print(f'{method}: {len(entry["files"])} verified files')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', nargs='?', choices=['all', *MANIFEST], default='all')
    parser.add_argument('--from-checkouts', type=Path,
                        help='Parent of the original repositories checked out at their pinned commits')
    args = parser.parse_args()
    try:
        for key in MANIFEST if args.method == 'all' else (args.method,):
            fetch(key, args.from_checkouts)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
