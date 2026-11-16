"""Binary scene trees and shared integer cuts."""

MIN_SIDE = 16


def leaves(tree):
    if 'scene' in tree:
        return [tree['scene']]
    return leaves(tree['left']) + leaves(tree['right'])


def build_tree(ids, width, height, orientation=None):
    if len(ids) == 1:
        return dict(scene=int(ids[0]))
    axis = orientation if orientation is not None else (
        'V' if width >= height else 'H')
    split = len(ids) // 2
    alpha = split / len(ids)
    first = (width * alpha, height) if axis == 'V' else (width, height * alpha)
    second = (width * (1 - alpha),
              height) if axis == 'V' else (width, height * (1 - alpha))
    return dict(axis=axis,
                alpha=alpha,
                left=build_tree(ids[:split], *first),
                right=build_tree(ids[split:], *second))


def nodes(tree):
    if 'scene' in tree:
        return []
    return [tree, *nodes(tree['left']), *nodes(tree['right'])]


def integer_layout(tree, dimensions):
    output = []

    def visit(node, x, y, width, height):
        if 'scene' in node:
            if min(width, height) < MIN_SIDE:
                raise ValueError('Integer leaf is below minimum size')
            output.append(dict(scene=node['scene'], rect=[x, y, width,
                                                          height]))
            return
        extent = width if node['axis'] == 'V' else height
        cut = round(extent * node['alpha'])
        if not 0 < cut < extent:
            raise ValueError('Degenerate integer cut')
        if node['axis'] == 'V':
            visit(node['left'], x, y, cut, height)
            visit(node['right'], x + cut, y, width - cut, height)
        else:
            visit(node['left'], x, y, width, cut)
            visit(node['right'], x, y + cut, width, height - cut)

    visit(tree, 0, 0, dimensions['width'], dimensions['height'])
    return dict(**dimensions, leaves=output)


def replace_scene(tree, old, new):
    if 'scene' in tree:
        if tree['scene'] == old:
            tree['scene'] = int(new)
    else:
        replace_scene(tree['left'], old, new)
        replace_scene(tree['right'], old, new)


def rotate_topology(tree, rng):
    """Associative rotations change depth/topology while preserving leaf IDs."""
    candidates = [
        node for node in nodes(tree)
        if 'scene' not in node['left'] or 'scene' not in node['right']
    ]
    if not candidates:
        return tree
    node = candidates[int(rng.integers(len(candidates)))]
    can_left = 'scene' not in node['left']
    can_right = 'scene' not in node['right']
    if can_left and (not can_right or rng.random() < .5):
        child = node['left']
        a, b, c = child['left'], child['right'], node['right']
        replacement = dict(axis=child['axis'],
                           alpha=.5,
                           left=a,
                           right=dict(axis=node['axis'],
                                      alpha=.5,
                                      left=b,
                                      right=c))
    else:
        child = node['right']
        a, b, c = node['left'], child['left'], child['right']
        replacement = dict(axis=child['axis'],
                           alpha=.5,
                           left=dict(axis=node['axis'],
                                     alpha=.5,
                                     left=a,
                                     right=b),
                           right=c)
    node.clear()
    node.update(replacement)
    return tree
