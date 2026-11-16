"""Verify the training loader preserves subpixel supervision."""

import json
import numpy as np
import torch

from grasp.dataset import PositiveBoxCocoDataset


def test_small_positive_boxes_survive(tmp_path):
    path = tmp_path / 'annotations.json'
    path.write_text(
        json.dumps(
            dict(images=[dict(id=1, file_name='1.png', width=484, height=578)],
                 categories=[dict(id=1, name='person')],
                 annotations=[
                     dict(id=1,
                          image_id=1,
                          category_id=1,
                          bbox=[1.0, 2.0, .1, .2],
                          area=.02,
                          iscrowd=0)
                 ])))
    dataset = PositiveBoxCocoDataset(ann_file=str(path),
                                     data_prefix=dict(img=str(tmp_path)),
                                     pipeline=[],
                                     filter_cfg=dict(filter_empty_gt=False,
                                                     min_size=32))
    instances = dataset.get_data_info(0)['instances']
    assert len(instances) == 1
    assert instances[0]['bbox'] == [1.0, 2.0, 1.1, 2.2]


def test_mmengine_training_checkpoint_on_new_pytorch(tmp_path):
    from mmengine.logging import HistoryBuffer
    from mmengine.runner.checkpoint import CheckpointLoader
    import grasp.checkpoints  # Registers the explicit local-state loader.

    path = tmp_path / 'training.pth'
    history = HistoryBuffer()
    history.update(1.5)
    torch.save(
        dict(state_dict={'weight': torch.ones(2)},
             history=history,
             rng=np.random.get_state()), path)
    restored = CheckpointLoader.load_checkpoint(str(path), map_location='cpu')
    assert restored['history'].current() == 1.5
    assert torch.equal(restored['state_dict']['weight'], torch.ones(2))
    np.testing.assert_array_equal(restored['rng'][1], np.random.get_state()[1])
