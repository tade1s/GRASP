"""Explicit local MMEngine checkpoint loading for PyTorch 2.6 and newer."""

from pathlib import Path

import torch
from mmengine.runner.checkpoint import CheckpointLoader


@CheckpointLoader.register_scheme(prefixes='', force=True)
def load_from_local_training_checkpoint(filename, map_location=None):
    """Restore trusted local training state, including optimizer/RNG metadata.

    MMEngine 0.10.7 predates torch.load's weights_only=True default. Its own
    training checkpoints contain NumPy RNG state and cannot be read in that
    mode. This preserves MMEngine's original full-state loading semantics.
    """
    path = Path(filename).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location=map_location, weights_only=False)
