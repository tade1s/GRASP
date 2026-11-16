"""Generate GRASP datasets, or replay the archived paper layouts."""

import argparse
import time
from pathlib import Path

import cv2

from .geometry import HEIGHT, WIDTH, context_render
from .io import read, source_rgb, write
from .partition import integer_layout, leaves
from .presets import PRESETS, ROOT, budget_code
from .search import Coverage, search, valid_scene_counts
from .selection import prepare_sources
from .validate import validate


def export(scenes, categories, layouts, folder, coco_root, budget, coverage):
    """Render lossless PNGs once and preserve every selected native box."""
    preset = PRESETS[budget]
    assigned = [leaf['scene'] for c in layouts for leaf in c['leaves']]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(scenes):
        raise ValueError('Each source scene must appear exactly once')
    if len(layouts) != preset['images']:
        raise ValueError('Wrong canvas count')
    if not valid_scene_counts([len(c['leaves']) for c in layouts]):
        raise ValueError('Invalid scene allocation')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'images').mkdir(exist_ok=True)
    records, annotations, provenance = [], [], []
    for canvas in layouts:
        if (canvas['width'], canvas['height']) != (WIDTH, HEIGHT):
            raise ValueError('Only the paper canvas dimensions are supported')
        image, objects, transforms = context_render(scenes, canvas, coco_root)
        name = f'{canvas["id"]:06d}.png'
        destination = folder / 'images' / name
        # Encoding compression changes file size only; pixel values are unchanged.
        if not cv2.imwrite(str(destination), image,
                           [cv2.IMWRITE_PNG_COMPRESSION, 9]):
            raise IOError(destination)
        records.append(
            dict(id=canvas['id'], width=WIDTH, height=HEIGHT, file_name=name))
        for annotation in objects:
            annotation.update(id=len(annotations) + 1, image_id=canvas['id'])
            annotations.append(annotation)
        provenance.append(dict(canvas_id=canvas['id'], transforms=transforms))
    source_rgb.cache_clear()
    write(folder / 'annotations.json',
          dict(images=records, annotations=annotations, categories=categories))
    write(
        folder / 'content.json',
        dict(targets=preset['targets'],
             categories=categories,
             scenes=[dict(index=i, **scenes[i]) for i in sorted(scenes)]))
    write(folder / 'layout.json', layouts)
    write(folder / 'provenance.json', provenance)
    write(folder / 'coverage.json', coverage)
    return validate(folder, budget)


def generate(coco_root, budget, output, replay=False):
    budget = budget_code(budget)
    preset = PRESETS[budget]
    coco_root, output = Path(coco_root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')
    if not (coco_root / 'train2017').is_dir():
        raise FileNotFoundError(coco_root / 'train2017')
    started = time.monotonic()
    if replay:
        recipe = read(ROOT / 'recipes' / f'coco_{budget}.json.gz')
        if recipe['targets'] != preset['targets'] or recipe['budget'] != budget:
            raise ValueError('Recipe does not match the requested budget')
        scenes = {
            s['index']: {
                k: v
                for k, v in s.items() if k != 'index'
            }
            for s in recipe['scenes']
        }
        categories, layouts = recipe['categories'], recipe['layout']
        coverage = recipe['coverage']
        attribution = recipe['source_attribution']
    else:
        universe, initial, reference = prepare_sources(output / 'construction',
                                                       coco_root,
                                                       preset['targets'],
                                                       minimum_scenes=1185)
        constraints = Coverage(universe,
                               universe.aggregate(initial),
                               maximum=[.10, .50, .25],
                               class_tolerance=reference.class_tolerance)
        if not constraints.feasible(universe.aggregate(initial),
                                    preset['images']):
            raise RuntimeError('Initialization violates paper coverage bounds')
        solutions, diagnostic = search(universe,
                                       initial,
                                       constraints,
                                       preset['images'],
                                       seed=213407 + int(budget))
        selected = [i for s in solutions for i in leaves(s['tree'])]
        scenes = {i: universe.scenes[i] for i in selected}
        categories = universe.categories
        layouts = [
            integer_layout(solution['tree'],
                           dict(id=i + 1, width=WIDTH, height=HEIGHT))
            for i, solution in enumerate(solutions)
        ]
        coverage = dict(maximum=constraints.maximum.tolist(),
                        class_tolerance=constraints.class_tolerance.tolist(),
                        full_images=len(universe.scenes),
                        full_valid_instances=int(universe.counts.sum()),
                        scale_edges=universe.scale_edges.tolist(),
                        p_joint=universe.p_joint.tolist(),
                        weights=universe.weights.tolist(),
                        p_density=universe.p_density.tolist(),
                        p_crop=universe.p_crop.tolist())
        write(output / 'construction' / 'search.json', diagnostic)
        write(output / 'construction' / 'solutions.json', solutions)
        source = read(coco_root / 'annotations/instances_train2017.json')
        selected_image_ids = {s['source_image_id'] for s in scenes.values()}
        attribution = dict(source_dataset='COCO train2017',
                           licenses=source.get('licenses', []),
                           images=[
                               im for im in source['images']
                               if im['id'] in selected_image_ids
                           ])
    result = export(scenes, categories, layouts, output, coco_root, budget,
                    coverage)
    result.update(method='GRASP',
                  budget=budget,
                  construction='paper_recipe' if replay else 'full_search',
                  seconds=time.monotonic() - started,
                  rgb_bytes=sum(p.stat().st_size
                                for p in (output / 'images').glob('*.png')))
    write(output / 'manifest.json', result)
    write(output / 'source_attribution.json', attribution)
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-root', type=Path, required=True)
    parser.add_argument('--budget', type=budget_code, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay',
                        action='store_true',
                        help='Render the archived paper layout without search')
    args = parser.parse_args()
    output = args.output or ROOT / 'output' / f'coco_{args.budget}'
    cv2.setNumThreads(1)
    generate(args.coco_root, args.budget, output, args.replay)


if __name__ == '__main__':
    main()
