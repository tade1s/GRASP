"""Check exact native labels, affine maps, tiling, and decoded image sizes."""

from collections import Counter
from pathlib import Path
import argparse
import cv2
import numpy as np
from .io import read
from .geometry import WIDTH, HEIGHT, context_crop
from .search import valid_scene_counts, singleton_limit
from .presets import PRESETS, budget_code


def validate(folder, budget):
    if not __debug__:
        raise RuntimeError('Dataset validation requires Python without -O')
    folder = Path(folder)
    budget = budget_code(budget)
    TARGET_GT = PRESETS[budget]['targets']
    data = read(folder / 'annotations.json')
    assert len({im['id'] for im in data['images']}) == len(data['images'])
    assert len({a['id']
                for a in data['annotations']}) == len(data['annotations'])
    assert len({c['id'] for c in data['categories']}) == 80
    category_ids = {c['id'] for c in data['categories']}
    assert all(a['category_id'] in category_ids for a in data['annotations'])
    assert all(
        Path(im['file_name']).name == im['file_name'] for im in data['images'])
    content = read(folder / 'content.json')
    count = PRESETS[budget]['images']
    pixels = count * WIDTH * HEIGHT
    assert len(data['images']) == count and len(
        data['annotations']) == TARGET_GT
    assert all((im['width'], im['height']) == (WIDTH, HEIGHT)
               for im in data['images'])
    assert count * WIDTH * HEIGHT == pixels
    scenes = {s['index']: s for s in content['scenes']}
    assert len(scenes) == len({s['source_image_id'] for s in scenes.values()})
    assert sum(len(s['annotations']) for s in scenes.values()) == TARGET_GT
    expected = {
        a['id']: (s, a)
        for s in scenes.values()
        for a in s['annotations']
    }
    assert len(expected) == TARGET_GT
    assert len({a['source_ann_id'] for a in data['annotations']}) == TARGET_GT
    assert {a['source_ann_id'] for a in data['annotations']} == set(expected)
    layouts = read(folder / 'layout.json')
    assigned = [l['scene'] for canvas in layouts for l in canvas['leaves']]
    assert len(assigned) == len(set(assigned)) and set(assigned) == set(scenes)
    scene_counts = [len(c['leaves']) for c in layouts]
    assert valid_scene_counts(scene_counts)
    transforms = {
        t['scene']: t
        for c in read(folder / 'provenance.json')
        for t in c['transforms']
    }
    assert len(transforms) == len(scenes)
    by_image = {im['id']: im for im in data['images']}
    owners = {}
    for canvas in layouts:
        assert (canvas['width'], canvas['height']) == (WIDTH, HEIGHT)
        occupied = np.zeros((HEIGHT, WIDTH), bool)
        for leaf in canvas['leaves']:
            x, y, w, h = leaf['rect']
            assert x >= 0 and y >= 0 and min(
                w, h) >= 16 and x + w <= WIDTH and y + h <= HEIGHT
            assert not occupied[y:y + h, x:x + w].any()
            occupied[y:y + h, x:x + w] = True
            owners[leaf['scene']] = (canvas['id'], leaf['rect'])
            scene, transform = scenes[leaf['scene']], transforms[leaf['scene']]
            crop = context_crop(scene, w, h)
            assert transform['context_crop'] == crop
            ux1, uy1, ux2, uy2 = scene['crop']
            x1, y1, x2, y2 = crop
            assert 0 <= x1 <= ux1 and 0 <= y1 <= uy1 and ux2 <= x2 <= scene[
                'width'] and uy2 <= y2 <= scene['height']
            assert min(w / (x2 - x1),
                       h / (y2 - y1)) >= min(w / (ux2 - ux1), h /
                                             (uy2 - uy1)) - 1e-10
        assert occupied.all()
        decoded = cv2.imread(
            str(folder / 'images' / by_image[canvas['id']]['file_name']))
        assert decoded is not None and decoded.shape == (HEIGHT, WIDTH, 3)
    for ann in data['annotations']:
        scene, original = expected[ann['source_ann_id']]
        canvas_id, (left, top, w, h) = owners[scene['index']]
        assert ann['scene_id'] == scene['index'] and ann[
            'source_image_id'] == scene['source_image_id']
        assert ann['image_id'] == canvas_id and ann['category_id'] == original[
            'category_id']
        x1, y1, x2, y2 = context_crop(scene, w, h)
        cw, ch = x2 - x1, y2 - y1
        scale = min(w / cw, h / ch)
        rw, rh = max(1, round(cw * scale)), max(1, round(ch * scale))
        x, y, bw, bh = original['bbox']
        bbox = [(x - x1) * rw / cw + left + (w - rw) // 2,
                (y - y1) * rh / ch + top + (h - rh) // 2, bw * rw / cw,
                bh * rh / ch]
        np.testing.assert_allclose(ann['bbox'], bbox, rtol=0, atol=1e-8)
        assert np.isfinite(ann['bbox']).all()
        assert abs(ann['area'] - bbox[2] * bbox[3]) < 1e-6
        x, y, bw, bh = ann['bbox']
        assert min(
            bw, bh
        ) > 0 and x >= -1e-6 and y >= -1e-6 and x + bw <= WIDTH + 1e-6 and y + bh <= HEIGHT + 1e-6
    assert Counter(a['category_id'] for a in data['annotations']) == Counter(
        a['category_id'] for _, a in expected.values())
    coverage = read(folder / 'coverage.json')
    joint = np.zeros((80, 3), dtype=int)
    class_index = {c['id']: i for i, c in enumerate(data['categories'])}
    density, crop_bins = np.zeros(6, dtype=int), np.zeros(4, dtype=int)
    for scene in scenes.values():
        area = scene['width'] * scene['height']
        density[np.searchsorted([0, 1, 3, 7, 15],
                                len(scene['annotations']),
                                side='left')] += 1
        x1, y1, x2, y2 = scene['crop']
        crop_bins[np.searchsorted([.25, .5, .75], (x2 - x1) * (y2 - y1) / area,
                                  side='right')] += 1
        for ann in scene['annotations']:
            scale = np.sqrt(ann['bbox'][2] * ann['bbox'][3] / area)
            scale_bin = np.searchsorted(coverage['scale_edges'],
                                        scale,
                                        side='right')
            joint[class_index[ann['category_id']], scale_bin] += 1
    reference_joint = np.asarray(coverage['p_joint'])
    deviations = np.array([
        np.abs(joint.ravel() / TARGET_GT - reference_joint) @ np.asarray(
            coverage['weights']),
        np.abs(density / len(scenes) - coverage['p_density']).sum(),
        np.abs(crop_bins / len(scenes) - coverage['p_crop']).sum(),
    ])
    assert np.all(deviations <= np.asarray(coverage['maximum']) + 1e-10)
    expected_classes = reference_joint.reshape(80, 3).sum(1) * TARGET_GT
    assert np.all(
        np.abs(joint.sum(1) -
               expected_classes) <= np.asarray(coverage['class_tolerance']) +
        1e-10)
    assert abs(density[0] / len(scenes) -
               coverage['p_density'][0]) <= .02 + 1e-10
    return dict(images=count,
                GT=TARGET_GT,
                sources=len(scenes),
                pixels=pixels,
                fixed_width=WIDTH,
                fixed_height=HEIGHT,
                singletons=scene_counts.count(1),
                singleton_upper_bound=singleton_limit(count, len(scenes)),
                exact_identity_affine_mapping_and_context_containment=True,
                continuous_context_scale_nondecreasing=True,
                coverage_deviations=deviations.tolist(),
                integer_partition_complete=True,
                RGB_dimensions_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--budget', type=budget_code, required=True)
    args = parser.parse_args()
    print(validate(args.data, args.budget))


if __name__ == '__main__':
    main()
