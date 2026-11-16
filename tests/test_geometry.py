"""Numerical contracts for allocation and label-preserving rendering."""

import cv2
import numpy as np
import pytest

from grasp.geometry import context_crop, context_render, solve_tree
from grasp.partition import build_tree, integer_layout
from grasp.search import singleton_limit, valid_scene_counts
from grasp.selection import Universe


def scene(image_id=1):
    return dict(source_image_id=image_id,
                file_name=f'{image_id}.png',
                width=120,
                height=100,
                crop=[30, 20, 80, 70],
                annotations=[
                    dict(id=image_id,
                         bbox=[35, 25, 40, 40],
                         category_id=1,
                         area=1600)
                ])


@pytest.mark.parametrize('width,height', [(80, 20), (20, 80), (40, 40)])
def test_recover_context_keeps_scale_and_native_labels(tmp_path, width,
                                                       height):
    source = scene()
    folder = tmp_path / 'train2017'
    folder.mkdir()
    cv2.imwrite(str(folder / '1.png'), np.full((100, 120, 3), 73, np.uint8))
    canvas = dict(id=1,
                  width=width,
                  height=height,
                  leaves=[dict(scene=0, rect=[0, 0, width, height])])
    crop = context_crop(source, width, height)
    x1, y1, x2, y2 = crop
    assert x1 <= 30 and y1 <= 20 and x2 >= 80 and y2 >= 70
    assert min(width / (x2 - x1),
               height / (y2 - y1)) >= min(width / 50, height / 50)
    image, labels, transforms = context_render({0: source}, canvas, tmp_path)
    sx, sy = transforms[0]['actual_scale_xy']
    rw, rh = transforms[0]['effective_wh']
    np.testing.assert_allclose(labels[0]['bbox'],
                               [(35 - x1) * sx + (width - rw) // 2,
                                (25 - y1) * sy +
                                (height - rh) // 2, 40 * sx, 40 * sy])
    assert labels[0]['source_ann_id'] == 1
    assert image.shape == (height, width, 3)
    assert np.all(np.isin(image, [73, 114]))


def test_convex_solution_and_shared_integer_cuts():
    sources = [scene(1), scene(2)]
    tree = build_tree([0, 1], 484, 578, 'V')
    result = solve_tree(tree, sources, 1, 2, targets=2)
    assert result is not None and result['solver_status'] == 'optimal'
    assert result['constraint_violation'] <= 1e-4
    layout = integer_layout(result['tree'], dict(id=1, width=484, height=578))
    occupied = np.zeros((578, 484), dtype=np.int32)
    for leaf in layout['leaves']:
        x, y, w, h = leaf['rect']
        occupied[y:y + h, x:x + w] += 1
    assert np.all(occupied == 1)


def test_singleton_cap_tracks_scene_count():
    assert singleton_limit(100, 150) == 55
    assert singleton_limit(100, 200) == 5
    assert valid_scene_counts([2] * 100)
    assert not valid_scene_counts([1] * 10 + [2] * 80 + [3] * 10)


def test_source_filtering_and_count_balanced_exchanges():
    images = [
        dict(id=i, width=120, height=100, file_name=f'{i}.png')
        for i in range(30)
    ]
    anns = [
        dict(id=i,
             image_id=i,
             category_id=1,
             bbox=[10, 10, 20, 20],
             area=400,
             iscrowd=0) for i in range(20)
    ]
    anns.append(
        dict(id=100,
             image_id=0,
             category_id=1,
             bbox=[1, 1, 10, 10],
             area=100,
             iscrowd=1))
    universe = Universe(dict(images=images,
                             annotations=anns,
                             categories=[dict(id=1, name='object')]),
                        budget=8)
    selected = set(universe.initial(3407))
    assert universe.counts[list(selected)].sum() == 8
    rng = np.random.default_rng(42)
    for _ in range(100):
        move = universe.proposal(selected, rng)
        if move is not None:
            removed, added = move
            assert universe.counts[removed].sum(
            ) == universe.counts[added].sum()
            assert not selected.intersection(added)
