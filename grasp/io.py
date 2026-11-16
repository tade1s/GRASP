"""Portable JSON and source-image I/O."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import cv2


def read(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) +
        '\n',
        encoding='utf-8')
    temporary.replace(path)


@lru_cache(maxsize=32)
def source_rgb(coco_root, file_name):
    """OpenCV keeps BGR until the detector's standard BGR-to-RGB preprocessing."""
    root = (Path(coco_root) / 'train2017').resolve()
    path = (root / file_name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Source image escapes train2017')
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image
