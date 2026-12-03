"""Download and extract the predictive PhyEvo-Bench data."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HASHES = {'SP': '85e776ec8cda04e3a82e3c54a22a8a277f546094eafd95dc8c63243ed12e853f',
          'IE': 'f84b4853e553fd3b457e2d4af4d1cfc7beac251330fa8c2e0b23e570431023f8'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, help='Folder containing downloaded SP.tar and IE.tar')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    if args.data_root.exists():
        parser.error('Data directory already exists; choose a new --data-root.')
    paths = {}
    for task in ['SP', 'IE']:
        if args.archives:
            path = args.archives / f'{task}.tar'
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download('limingwan/PhyEvo-Bench', f'predictive/{task}.tar', repo_type='dataset'))
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != HASHES[task]:
            raise RuntimeError(f'{task}.tar checksum mismatch.')
        paths[task] = path
    args.data_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='phyevo-extract-', dir=args.data_root.parent) as temp:
        staging = Path(temp) / 'data'
        staging.mkdir()
        for task, archive in paths.items():
            files = 0
            with tarfile.open(archive) as tar:
                for item in tar:
                    parts = PurePosixPath(item.name).parts
                    if not parts or parts[0] != 'data' or '..' in parts or not (item.isfile() or item.isdir()):
                        raise ValueError('Unexpected archive entry: ' + item.name)
                    destination = staging.joinpath(*parts[1:])
                    if item.isdir():
                        destination.mkdir(parents=True, exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(item) as source, destination.open('xb') as target:
                            shutil.copyfileobj(source, target)
                        files += 1
            assert files == 29100, (task, files)
            print(f'{task}: 300 pairs extracted.', flush=True)
        staging.rename(args.data_root)
    print('Data ready:', args.data_root)


if __name__ == '__main__':
    main()
