"""Install the unified requirements with PyTorch ready before building MMCV."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def installation_commands(requirements):
    bootstrap_names = {
        'torch', 'torchvision', 'numpy', 'ninja', 'psutil', 'packaging',
        'setuptools', 'wheel'
    }
    bootstrap = []
    index_options = []
    for raw in requirements.read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith(('--index-url ', '--extra-index-url ')):
            index_options.extend(shlex.split(line))
        elif re.split(r'[<>=!~\[;\s]', line,
                      maxsplit=1)[0].lower() in bootstrap_names:
            bootstrap.append(line)
    pip = [sys.executable, '-m', 'pip', 'install']
    return [
        pip + index_options + bootstrap,
        pip +
        ['--no-build-isolation', '--no-binary=mmcv', '-r',
         str(requirements)],
        [sys.executable, '-m', 'pip', 'check'],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-r',
                        '--requirements',
                        type=Path,
                        default=Path(__file__).resolve().parents[1] /
                        'requirements.txt')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    requirements = args.requirements.resolve(strict=True)
    environment = os.environ.copy()
    environment.update(MMCV_WITH_OPS='1', FORCE_CUDA='1')
    environment.setdefault('MAX_JOBS', '8')
    for command in installation_commands(requirements):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command,
                           env=environment,
                           cwd=requirements.parent,
                           check=True)


if __name__ == '__main__':
    main()
