"""GRASP fixed-tree convex node geometry and context-completing renderer."""

import copy
import warnings

import cv2
import cvxpy as cp
import numpy as np

from .partition import build_tree, integer_layout, leaves
from .io import source_rgb

WIDTH, HEIGHT = 484, 578
MIN_SIDE = 16
TAU = 16.
T_REF = .25
LAMBDA_PAD = 1.
LAMBDA_COMP = .1


def total_objective(components, canvases, positive_scenes, targets=15000):
    obj, pad, comp = np.asarray(components, dtype=float)
    return float(obj / targets + LAMBDA_PAD * pad / (canvases *
                                                     (WIDTH + HEIGHT)) +
                 LAMBDA_COMP * comp / max(1, positive_scenes))


def geometry_components(ids, scenes, widths, heights):
    """Evaluate at the maximum attainable capped scale, not solver slack t."""
    obj, padding, comp = 0., 0., 0.
    scales = []
    for i, w, h in zip(ids, widths, heights):
        scene = scenes[i]
        x1, y1, x2, y2 = scene['crop']
        a, b = x2 - x1, y2 - y1
        t = min(1., w / a, h / b)
        scales.append(t)
        lo, hi = a / scene['height'], scene['width'] / b
        padding += max(w - hi * h, 0.) + max(h - w / lo, 0.)
        if scene['annotations']:
            short = np.array(
                [min(ann['bbox'][2:]) for ann in scene['annotations']])
            obj += np.square(np.maximum(np.log(TAU / (short * t)), 0)).sum()
            comp += max(np.log(T_REF / t), 0.)**2
    return np.array([obj, padding, comp]), np.asarray(scales)


def solve_tree(tree,
               scenes,
               canvases,
               positive_scenes,
               targets=15000,
               width=WIDTH,
               height=HEIGHT):
    """Only affine node constraints; CVXPY verifies the complete DCP objective."""
    tree = copy.deepcopy(tree)
    all_nodes, leaf_nodes, ids = [], [], []

    def collect(node):
        index = len(all_nodes)
        all_nodes.append(node)
        if 'scene' in node:
            leaf_nodes.append(index)
            ids.append(node['scene'])
        else:
            collect(node['left'])
            collect(node['right'])

    collect(tree)
    indices = {id(node): j for j, node in enumerate(all_nodes)}
    w, h = cp.Variable(len(all_nodes)), cp.Variable(len(all_nodes))
    t = cp.Variable(len(ids), pos=True)
    constraints = [
        w[0] == width, h[0] == height, w >= MIN_SIDE, h >= MIN_SIDE, t <= 1, t
        >= 1e-8
    ]
    for j, node in enumerate(all_nodes):
        if 'scene' in node:
            continue
        left, right = indices[id(node['left'])], indices[id(node['right'])]
        if node['axis'] == 'V':
            constraints += [
                w[left] + w[right] == w[j], h[left] == h[j], h[right] == h[j]
            ]
        else:
            constraints += [
                h[left] + h[right] == h[j], w[left] == w[j], w[right] == w[j]
            ]
    crop = np.array([[
        scenes[i]['crop'][2] - scenes[i]['crop'][0],
        scenes[i]['crop'][3] - scenes[i]['crop'][1]
    ] for i in ids])
    lw, lh = w[leaf_nodes], h[leaf_nodes]
    constraints += [
        cp.multiply(crop[:, 0], t) <= lw,
        cp.multiply(crop[:, 1], t) <= lh
    ]
    owners, refs, positive = [], [], []
    for j, i in enumerate(ids):
        if scenes[i]['annotations']:
            positive.append(j)
        for ann in scenes[i]['annotations']:
            owners.append(j)
            refs.append(np.log(TAU / min(ann['bbox'][2:])))
    obj = (cp.sum_squares(cp.pos(np.array(refs) - cp.log(t[owners])))
           if owners else cp.Constant(0.))
    lo = crop[:, 0] / np.array([scenes[i]['height'] for i in ids])
    hi = np.array([scenes[i]['width'] for i in ids]) / crop[:, 1]
    pad = cp.sum(
        cp.pos(lw - cp.multiply(hi, lh)) +
        cp.pos(lh - cp.multiply(1 / lo, lw)))
    comp = (cp.sum_squares(cp.pos(np.log(T_REF) - cp.log(t[positive])))
            if positive else cp.Constant(0.))
    # Common positive scaling improves numerical magnitudes without changing argmin.
    expression = (obj + LAMBDA_PAD * targets / (canvases *
                                                (WIDTH + HEIGHT)) * pad +
                  LAMBDA_COMP * targets / max(1, positive_scenes) * comp)
    problem = cp.Problem(cp.Minimize(expression), constraints)
    assert problem.is_dcp()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            problem.solve(solver='CLARABEL',
                          max_iter=300,
                          tol_gap_abs=1e-7,
                          tol_gap_rel=1e-7,
                          tol_feas=1e-8)
    except cp.error.SolverError:
        return None
    if problem.status != cp.OPTIMAL:
        return None
    if not all(
            np.isfinite(value).all() for value in (w.value, h.value, t.value)):
        return None
    violation = max(float(np.max(c.violation())) for c in constraints)
    if violation > 1e-4:
        return None
    for j, node in enumerate(all_nodes):
        if 'scene' not in node:
            left = indices[id(node['left'])]
            node['alpha'] = float(w.value[left] / w.value[j] if node['axis'] ==
                                  'V' else h.value[left] / h.value[j])
    continuous, scales = geometry_components(ids, scenes, w.value[leaf_nodes],
                                             h.value[leaf_nodes])
    size = dict(id=0, width=width, height=height)
    try:
        integer = integer_layout(tree, size)
    except ValueError:
        return None
    rounded, rounded_scales = geometry_components(
        ids, scenes, [l['rect'][2] for l in integer['leaves']],
        [l['rect'][3] for l in integer['leaves']])
    return dict(tree=tree,
                components=continuous.tolist(),
                integer_components=rounded.tolist(),
                scales=scales.tolist(),
                integer_scales=rounded_scales.tolist(),
                objective=total_objective(continuous, canvases,
                                          positive_scenes, targets),
                solver_status=problem.status,
                constraint_violation=violation,
                solver_iterations=problem.solver_stats.num_iters,
                solver_objective=float(problem.value / targets),
                positive_scenes_normalizer=positive_scenes)


def best_tree(ids,
              scenes,
              canvases,
              positive_scenes,
              targets=15000,
              existing=None):
    candidates = [build_tree(ids, WIDTH, HEIGHT, axis) for axis in ('V', 'H')]
    if existing is not None:
        candidates.append(existing)
    solved = [
        solve_tree(tree, scenes, canvases, positive_scenes, targets)
        for tree in candidates
    ]
    solved = [solution for solution in solved if solution is not None]
    return min(solved, key=lambda s: s['objective']) if solved else None


def context_crop(scene, tile_width, tile_height):
    """Expand only the nonlimiting source axis; integer floor protects scale."""
    x1, y1, x2, y2 = scene['crop']
    if not scene['annotations']:
        return [0, 0, scene['width'], scene['height']]
    a, b = x2 - x1, y2 - y1
    ratio = tile_width / tile_height
    if ratio >= a / b:
        cw = min(scene['width'], max(a, int(np.floor(ratio * b + 1e-9))))
        left = min(max(0, (x1 + x2 - cw) // 2), scene['width'] - cw)
        return [left, y1, left + cw, y2]
    ch = min(scene['height'], max(b, int(np.floor(a / ratio + 1e-9))))
    top = min(max(0, (y1 + y2 - ch) // 2), scene['height'] - ch)
    return [x1, top, x2, top + ch]


def context_render(scenes, canvas, coco_root):
    image = np.full((canvas['height'], canvas['width'], 3), 114, np.uint8)
    annotations, provenance = [], []
    for leaf in canvas['leaves']:
        scene = scenes[leaf['scene']]
        left, top, width, height = leaf['rect']
        crop = context_crop(scene, width, height)
        x1, y1, x2, y2 = crop
        cw, ch = x2 - x1, y2 - y1
        ux1, uy1, ux2, uy2 = scene['crop']
        assert x1 <= ux1 and y1 <= uy1 and x2 >= ux2 and y2 >= uy2
        scale = min(width / cw, height / ch)
        tight_scale = min(width / (ux2 - ux1), height / (uy2 - uy1))
        assert scale >= tight_scale - 1e-10
        rw, rh = max(1, round(cw * scale)), max(1, round(ch * scale))
        dx, dy = (width - rw) // 2, (height - rh) // 2
        source = source_rgb(str(coco_root), scene['file_name'])
        assert source.shape[:2] == (scene['height'], scene['width'])
        image[top + dy:top + dy + rh, left + dx:left + dx + rw] = cv2.resize(
            source[y1:y2, x1:x2], (rw, rh), interpolation=cv2.INTER_LINEAR)
        for ann in scene['annotations']:
            x, y, w, h = ann['bbox']
            box = [(x - x1) * rw / cw + left + dx,
                   (y - y1) * rh / ch + top + dy, w * rw / cw, h * rh / ch]
            annotations.append(
                dict(bbox=box,
                     category_id=ann['category_id'],
                     iscrowd=0,
                     area=box[2] * box[3],
                     source_ann_id=ann['id'],
                     source_image_id=scene['source_image_id'],
                     scene_id=leaf['scene']))
        tight_rw = max(1, round((ux2 - ux1) * tight_scale))
        tight_rh = max(1, round((uy2 - uy1) * tight_scale))
        provenance.append(
            dict(**leaf,
                 source_image_id=scene['source_image_id'],
                 minimum_crop=scene['crop'],
                 context_crop=crop,
                 effective_wh=[rw, rh],
                 tight_effective_wh=[tight_rw, tight_rh],
                 scale=scale,
                 tight_scale=tight_scale,
                 actual_scale_xy=[rw / cw, rh / ch],
                 actual_scale_ratio_to_tight=[
                     (rw / cw) / (tight_rw / (ux2 - ux1)),
                     (rh / ch) / (tight_rh / (uy2 - uy1))
                 ],
                 restored_source_pixels=cw * ch - (ux2 - ux1) * (uy2 - uy1)))
    return image, annotations, provenance
