"""The three COCO settings reported in the paper."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    '025': dict(percent='0.25', images=297, targets=15000),
    '050': dict(percent='0.5', images=593, targets=30000),
    '100': dict(percent='1', images=1185, targets=60000),
}


def budget_code(value):
    aliases = {
        '0.25': '025',
        '0.5': '050',
        '0.50': '050',
        '1': '100',
        '1.0': '100',
        '1.00': '100'
    }
    code = aliases.get(str(value).rstrip('%'), str(value).rstrip('%'))
    if code not in PRESETS:
        raise ValueError('COCO budget must be 0.25, 0.5, or 1 (percent)')
    return code
