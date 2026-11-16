"""Package code, prebuilt data, and a PDF within 200 MB."""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grasp.io import write
from grasp.validate import validate

FILES = ['README.md', 'LICENSE', 'requirements.txt']
DIRECTORIES = ['grasp', 'configs', 'recipes', 'scripts', 'tests', 'licenses']


def release_members(destination):
    """Collect source and data only, excluding run artifacts and caches."""
    members = [destination / name for name in FILES]
    excluded = {
        'output', 'results', 'checkpoints', '__pycache__', '.pytest_cache',
        '.git'
    }
    for name in DIRECTORIES + ['datasets']:
        for path in (destination / name).rglob('*'):
            relative = path.relative_to(destination)
            if (not path.is_file() or excluded.intersection(relative.parts)
                    or path.suffix in ('.pyc', '.log')
                    or path.name.startswith('events.out.tfevents')):
                continue
            members.append(path)
    if any(p.is_symlink() or p.suffix in ('.pth', '.pt', '.ckpt')
           for p in members):
        raise RuntimeError(
            'Unexpected symlink or checkpoint in release members')
    return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'output/coco_025')
    parser.add_argument('--finalize-only',
                        action='store_true',
                        help='Package existing code/ without replacing it')
    parser.add_argument('--supplement',
                        type=Path,
                        help='Include this PDF in the SAME 200 MB archive')
    args = parser.parse_args()
    destination = ROOT / 'code'
    if destination.is_symlink():
        raise RuntimeError('Supplement directory must not be a symlink')
    if args.supplement and not args.supplement.is_file():
        raise FileNotFoundError(args.supplement)
    if args.finalize_only:
        required = FILES + ['grasp/generate.py', 'grasp/evaluate.py']
        missing = [
            name for name in required if not (destination / name).is_file()
        ]
        if missing:
            raise RuntimeError(f'Incomplete supplementary code: {missing}')
        data = destination / 'datasets/coco_025'
        validate(data, '025')
    else:
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(
                'Existing code/ is preserved; use --finalize-only')
        validate(args.data, '025')
        destination.mkdir(exist_ok=True)
        for name in FILES:
            shutil.copyfile(ROOT / name, destination / name)
        for name in DIRECTORIES:
            shutil.copytree(ROOT / name,
                            destination / name,
                            ignore=shutil.ignore_patterns(
                                '__pycache__', '*.pyc'))
        data = destination / 'datasets/coco_025'
        data.mkdir(parents=True)
        for name in [
                'annotations.json', 'content.json', 'layout.json',
                'provenance.json', 'manifest.json', 'coverage.json',
                'source_attribution.json'
        ]:
            shutil.copyfile(args.data / name, data / name)
        shutil.copytree(args.data / 'images', data / 'images')
    members = release_members(destination)
    archive = ROOT / 'output/GRASP_supplementary.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED,
                         compresslevel=9) as zf:
        for path in sorted(members):
            zf.write(path, Path('code') / path.relative_to(destination))
        if args.supplement:
            zf.write(args.supplement, 'supplement.pdf')
    size = temporary.stat().st_size
    if size >= 200_000_000:
        temporary.unlink()
        raise RuntimeError(f'Combined archive exceeds 200 MB: {size} bytes')
    temporary.replace(archive)
    report = dict(archive=archive.name,
                  bytes=size,
                  decimal_MB=size / 1e6,
                  MiB=size / 2**20,
                  limit_bytes=200_000_000,
                  remaining_bytes=200_000_000 - size,
                  files=len(members) + bool(args.supplement),
                  supplement_pdf_included=bool(args.supplement),
                  full_training_logs_included=False,
                  checkpoints_included=False)
    write(ROOT / 'output/package_report.json', report)
    print(report)


if __name__ == '__main__':
    main()
