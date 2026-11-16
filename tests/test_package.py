"""Keep previous runs, caches, and weights out of supplementary archives."""

import importlib.util
from pathlib import Path

import pytest


def packager():
    path = Path(
        __file__).resolve().parents[1] / 'scripts/package_supplement.py'
    spec = importlib.util.spec_from_file_location('package_supplement', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_archive_excludes_run_artifacts(tmp_path, monkeypatch):
    module = packager()
    monkeypatch.setattr(module, 'FILES', ['README.md'])
    monkeypatch.setattr(module, 'DIRECTORIES', ['grasp'])
    retained = [
        'README.md', 'grasp/generate.py',
        'datasets/coco_025/annotations.json', 'datasets/coco_025/images/1.png'
    ]
    excluded = [
        'pyproject.toml', 'SUPPLEMENT_MANIFEST.json',
        'START_HERE.md', '.grasp_supplement', 'requirements-extra.txt',
        'output/run/config.py', 'results/metrics.json', 'grasp/debug.log',
        'grasp/__pycache__/generate.pyc',
        'datasets/coco_025/events.out.tfevents.1',
        'datasets/coco_025/output/scalars.json'
    ]
    for name in retained + excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    actual = {
        str(p.relative_to(tmp_path))
        for p in module.release_members(tmp_path)
    }
    assert actual == set(retained)


def test_archive_rejects_checkpoint_in_source(tmp_path, monkeypatch):
    module = packager()
    monkeypatch.setattr(module, 'FILES', [])
    monkeypatch.setattr(module, 'DIRECTORIES', ['grasp'])
    path = tmp_path / 'grasp/weights.pth'
    path.parent.mkdir()
    path.write_bytes(b'not a release artifact')
    with pytest.raises(RuntimeError, match='checkpoint'):
        module.release_members(tmp_path)
