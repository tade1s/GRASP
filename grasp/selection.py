"""Full-COCO statistics and exactly count-balanced source replacements."""

from collections import Counter, defaultdict

import numpy as np

from .io import read, write


def crop_box(width, height, annotations, margin=0.1):
    if not annotations:
        return [0, 0, width, height]
    boxes = np.asarray([a['bbox'] for a in annotations], dtype=float)
    low = boxes[:, :2].min(0)
    high = (boxes[:, :2] + boxes[:, 2:]).max(0)
    if np.any(low < -1e-4) or np.any(high > [width + 1e-4, height + 1e-4]):
        raise ValueError('Valid source GT extends outside original RGB')
    pad = margin * (high - low)
    return [
        *np.maximum(0, np.floor(low - pad)).astype(int).tolist(),
        *np.minimum([width, height], np.ceil(high + pad)).astype(int).tolist()
    ]


class Universe:
    """Source statistics never depend on a candidate layout or rendered size."""

    def __init__(self, payload, budget=15000):
        self.budget = budget
        self.categories = payload['categories']
        annotation_ids = [a['id'] for a in payload['annotations']]
        if len(annotation_ids) != len(set(annotation_ids)):
            raise ValueError(
                'COCO source annotation IDs must be globally unique')
        category_index = {c['id']: k for k, c in enumerate(self.categories)}
        by_image = defaultdict(list)
        self.excluded = Counter()
        images = {im['id']: im for im in payload['images']}
        for ann in payload['annotations']:
            im = images[ann['image_id']]
            x, y, w, h = ann['bbox']
            if (ann.get('ignore', False) or ann.get('iscrowd', False)
                    or ann['area'] <= 0 or min(w, h) < 1
                    or ann['category_id'] not in category_index
                    or min(x + w, im['width']) <= max(x, 0)
                    or min(y + h, im['height']) <= max(y, 0)):
                self.excluded['ignored_or_invalid'] += 1
                continue
            by_image[im['id']].append(
                {k: ann[k]
                 for k in ('id', 'bbox', 'area', 'category_id')})
        self.scenes = []
        scales = []
        for im in sorted(images.values(), key=lambda x: x['id']):
            anns = by_image[im['id']]
            crop = crop_box(im['width'], im['height'], anns)
            self.scenes.append(
                dict(source_image_id=im['id'],
                     file_name=im['file_name'],
                     crop=crop,
                     width=im['width'],
                     height=im['height'],
                     annotations=anns))
            scales.extend(
                np.sqrt(a['bbox'][2] * a['bbox'][3] /
                        (im['width'] * im['height'])) for a in anns)
        self.scale_edges = np.quantile(scales, [1 / 3, 2 / 3])
        self.counts = np.array([len(s['annotations']) for s in self.scenes])
        self.hist = np.zeros((len(self.scenes), len(category_index) * 3),
                             np.int32)
        self.crop_bins = np.zeros(len(self.scenes), int)
        self.density_bins = np.searchsorted([0, 1, 3, 7, 15],
                                            self.counts,
                                            side='left')
        for i, scene in enumerate(self.scenes):
            area = scene['width'] * scene['height']
            for ann in scene['annotations']:
                scale = np.sqrt(ann['bbox'][2] * ann['bbox'][3] / area)
                b = np.searchsorted(self.scale_edges, scale, side='right')
                self.hist[i, category_index[ann['category_id']] * 3 + b] += 1
            x1, y1, x2, y2 = scene['crop']
            self.crop_bins[i] = np.searchsorted([.25, .5, .75],
                                                (x2 - x1) * (y2 - y1) / area,
                                                side='right')
        self.p_joint = self.hist.sum(0) / self.counts.sum()
        self.weights = 1 / np.sqrt(np.maximum(self.p_joint, 1 / budget))
        self.weights /= self.weights @ self.p_joint
        self.p_density = np.bincount(self.density_bins, minlength=6) / len(
            self.scenes)
        self.p_crop = np.bincount(self.crop_bins, minlength=4) / len(
            self.scenes)
        self.buckets = {
            k: np.flatnonzero(self.counts == k)
            for k in np.unique(self.counts)
        }

    def aggregate(self, ids):
        ids = list(ids)
        return (self.hist[ids].sum(0),
                np.bincount(self.density_bins[ids], minlength=6),
                np.bincount(self.crop_bins[ids], minlength=4), len(ids))

    def delta(self, state, removed, added):
        a, b = self.aggregate(removed), self.aggregate(added)
        return tuple(x - y + z for x, y, z in zip(state, a, b))

    def deviations(self, state):
        joint, density, crop, size = state
        return np.array([
            np.abs(joint / self.budget - self.p_joint) @ self.weights,
            np.abs(density / size - self.p_density).sum(),
            np.abs(crop / size - self.p_crop).sum()
        ])

    def class_counts(self, state):
        return state[0].reshape(-1, 3).sum(1)

    def initial(self, seed):
        rng = np.random.default_rng(seed)
        selected, remaining = [], self.budget
        for i in rng.permutation(len(self.scenes)):
            if self.counts[i] <= remaining:
                selected.append(int(i))
                remaining -= self.counts[i]
            if remaining == 0:
                break
        if remaining:
            # Greedy can strand a remainder even when an exact subset exists.
            # Bitset subset-sum fallback stores each newly reachable sum once.
            reachable = 1
            mask = (1 << (self.budget + 1)) - 1
            previous = {}
            for i in rng.permutation(len(self.scenes)):
                count = int(self.counts[i])
                if count == 0 or count > self.budget:
                    continue
                expanded = (reachable << count) & mask
                new = expanded & ~reachable
                while new:
                    bit = new & -new
                    total = bit.bit_length() - 1
                    previous[total] = (total - count, int(i))
                    new ^= bit
                reachable |= expanded
                if reachable & (1 << self.budget):
                    selected, total = [], self.budget
                    while total:
                        total, i = previous[total]
                        selected.append(i)
                    return selected
            raise RuntimeError(
                'Exact instance budget is not reachable in source universe')
        return selected

    def proposal(self, selected, rng):
        """1:1, 1:2, 2:1, 2:2 and zero-GT insertion/removal; full buckets."""
        ids = sorted(selected)
        operation = int(rng.integers(6))
        if operation == 4:
            removed, desired, total = [], 1, 0
        elif operation == 5:
            zeros = [i for i in ids if self.counts[i] == 0]
            if not zeros:
                return None
            return [int(rng.choice(zeros))], []
        else:
            count = 2 if operation in (2, 3) else 1
            removed = list(map(int, rng.choice(ids, count, replace=False)))
            total = int(self.counts[removed].sum())
            desired = 2 if operation in (1, 3) else 1
        if desired == 1:
            counts = [total]
        else:
            splits = [
                k for k in self.buckets
                if k <= total and total - k in self.buckets
            ]
            if not splits:
                return None
            k = int(rng.choice(splits))
            counts = [k, total - k]
        added = []
        for count in counts:
            bucket = self.buckets.get(count)
            if bucket is None:
                return None
            candidate = None
            for _ in range(32):
                i = int(rng.choice(bucket))
                if i not in selected and i not in added:
                    candidate = i
                    break
            if candidate is None:
                return None
            added.append(candidate)
        assert self.counts[removed].sum() == self.counts[added].sum()
        return removed, added


class Constraints:

    def __init__(self, universe, initial, maximum=None, class_tolerance=None):
        self.universe = universe
        self.expected = universe.p_joint.reshape(-1,
                                                 3).sum(1) * universe.budget
        self.maximum = (universe.deviations(initial)
                        if maximum is None else np.asarray(maximum))
        self.class_tolerance = (np.maximum(
            np.abs(universe.class_counts(initial) -
                   self.expected), np.ceil(2 * np.sqrt(self.expected) +
                                           3)) if class_tolerance is None else
                                np.asarray(class_tolerance))

    def feasible(self, state, minimum_scenes):
        return (state[3] >= minimum_scenes
                and state[0].sum() == self.universe.budget and np.all(
                    self.universe.deviations(state) <= self.maximum + 1e-10)
                and np.all(
                    np.abs(self.universe.class_counts(state) -
                           self.expected) <= self.class_tolerance + 1e-10))


def prepare_sources(root, coco_root, budget, minimum_scenes):
    proposals = 20000
    universe = Universe(read(coco_root /
                             'annotations/instances_train2017.json'),
                        budget=budget)
    path = root / 'source_selection.json'
    if path.exists():
        record = read(path)
        assert record['targets'] == budget, 'Source GT budget mismatch'
        selected = record['selected_indices']
        assert len(selected) == len(set(selected))
        constraint = Constraints(universe, universe.aggregate(selected),
                                 record['frozen_maximum'],
                                 record['class_tolerance'])
        assert constraint.feasible(universe.aggregate(selected),
                                   minimum_scenes)
        return universe, selected, constraint
    selected = universe.initial(3407)
    initial_ids = selected.copy()
    selected = set(selected)
    state = universe.aggregate(selected)
    initial = universe.deviations(state)
    constraint = Constraints(universe, state)
    rng = np.random.default_rng(203407)
    accepted, moves = 0, Counter()
    for step in range(proposals):
        proposal = universe.proposal(selected, rng)
        if proposal is None:
            continue
        removed, added = proposal
        candidate = universe.delta(state, removed, added)
        if (constraint.feasible(candidate, minimum_scenes)
                and universe.deviations(candidate).sum()
                < universe.deviations(state).sum() - 1e-12):
            selected.difference_update(removed)
            selected.update(added)
            state = candidate
            accepted += 1
            moves[f'{len(removed)}->{len(added)}'] += 1
        if (step + 1) % 2000 == 0:
            print('Source search',
                  step + 1,
                  'accepted',
                  accepted,
                  'M',
                  len(selected),
                  'D',
                  universe.deviations(state).tolist(),
                  flush=True)
    assert constraint.feasible(state, minimum_scenes)
    record = dict(initial_indices=initial_ids,
                  selected_indices=sorted(selected),
                  original_M=len(initial_ids),
                  final_M=len(selected),
                  targets=universe.budget,
                  initial_deviations=initial.tolist(),
                  frozen_maximum=constraint.maximum.tolist(),
                  source_phase_deviations=universe.deviations(state).tolist(),
                  class_tolerance=constraint.class_tolerance.tolist(),
                  proposals=proposals,
                  accepted=accepted,
                  moves=dict(moves),
                  full_images=len(universe.scenes),
                  full_valid_instances=int(universe.counts.sum()),
                  excluded=dict(universe.excluded),
                  scale_edges=universe.scale_edges.tolist(),
                  p_joint=universe.p_joint.tolist(),
                  weights=universe.weights.tolist(),
                  p_density=universe.p_density.tolist(),
                  p_crop=universe.p_crop.tolist())
    write(path, record)
    return universe, sorted(selected), constraint
