"""Joint source and partition search with fixed paper settings."""

import copy
from collections import Counter
import numpy as np
from .partition import leaves, nodes, replace_scene, rotate_topology
from .selection import Constraints
from .geometry import best_tree, solve_tree, total_objective


class Coverage(Constraints):

    def feasible(self, state, minimum_scenes):
        if not super().feasible(state, minimum_scenes):
            return False
        return abs(state[1][0] / state[3] -
                   self.universe.p_density[0]) <= .02 + 1e-10


def singleton_limit(canvases, scenes, delta=.05):
    return int(
        np.floor(max(0, 2 * canvases - scenes) + delta * canvases + 1e-9))


def valid_scene_counts(counts):
    counts = np.asarray(counts)
    return bool(
        np.all(counts >= 1) and np.sum(counts == 1) <= singleton_limit(
            len(counts), int(counts.sum())))


def component_sum(solutions):
    return np.sum([s['components'] for s in solutions], axis=0)


def search(universe, initial, constraints, canvases, seed, steps=500):
    rng = np.random.default_rng(seed)
    selected = set(initial)
    state = universe.aggregate(selected)
    positive = int(np.sum(universe.counts[list(selected)] > 0))
    groups = np.array_split(rng.permutation(initial), canvases)
    assert valid_scene_counts([len(g) for g in groups])
    solutions = []
    for j, ids in enumerate(groups):
        solution = best_tree(list(map(int, ids)), universe.scenes, canvases,
                             positive, universe.budget)
        if solution is None:
            raise RuntimeError(
                f'No valid convex initial layout for canvas {j}')
        solutions.append(solution)
        if (j + 1) % 50 == 0:
            print('Convex initialization', j + 1, '/', canvases, flush=True)
    initial_components = component_sum(solutions)
    initial_objective = total_objective(initial_components, canvases, positive,
                                        universe.budget)
    initial_M = len(selected)
    accepted, rejected, proposed, events = Counter(), Counter(), Counter(), []
    for step in range(steps):
        owner = {
            i: j
            for j, solution in enumerate(solutions)
            for i in leaves(solution['tree'])
        }
        current_counts = [len(leaves(s['tree'])) for s in solutions]
        candidate_selected, candidate_state, candidate_positive = selected, state, positive
        plans = {}
        operation = int(rng.integers(10))
        if operation < 7:
            move = universe.proposal(selected, rng)
            if move is None:
                rejected['no_balanced_proposal'] += 1
                continue
            removed, added = move
            kind = f'source_{len(removed)}->{len(added)}'
            proposed[kind] += 1
            candidate_state = universe.delta(state, removed, added)
            if not constraints.feasible(candidate_state, canvases):
                rejected['coverage'] += 1
                continue
            affected = sorted({owner[i] for i in removed})
            if not affected:
                affected = [int(rng.integers(canvases))]
            remaining = [
                i for j in affected
                for i in leaves(solutions[j]['tree']) if i not in removed
            ] + added
            if len(remaining) < len(affected):
                rejected['empty_canvas'] += 1
                continue
            plans = {
                j: (list(map(int, ids)), None)
                for j, ids in zip(affected,
                                  np.array_split(remaining, len(affected)))
            }
            candidate_selected = (selected - set(removed)) | set(added)
            candidate_positive = int(
                np.sum(universe.counts[list(candidate_selected)] > 0))
        elif operation == 7:
            kind = 'swap'
            proposed[kind] += 1
            a, b = map(int, rng.choice(canvases, 2, replace=False))
            first, second = copy.deepcopy(solutions[a]['tree']), copy.deepcopy(
                solutions[b]['tree'])
            i, j = int(rng.choice(leaves(first))), int(
                rng.choice(leaves(second)))
            replace_scene(first, i, j)
            replace_scene(second, j, i)
            plans = {a: (leaves(first), first), b: (leaves(second), second)}
        elif operation == 8:
            kind = 'relocate'
            proposed[kind] += 1
            a, b = map(int, rng.choice(canvases, 2, replace=False))
            first, second = leaves(solutions[a]['tree']), leaves(
                solutions[b]['tree'])
            if len(first) < 2:
                rejected['empty_canvas'] += 1
                continue
            i = int(rng.choice(first))
            first.remove(i)
            second.append(i)
            plans = {a: (first, None), b: (second, None)}
        else:
            kind = 'rotate_restructure'
            proposed[kind] += 1
            a = int(rng.integers(canvases))
            tree = copy.deepcopy(solutions[a]['tree'])
            internal = nodes(tree)
            if not internal:
                continue
            node = internal[int(rng.integers(len(internal)))]
            node['axis'] = 'H' if node['axis'] == 'V' else 'V'
            tree = rotate_topology(tree, rng)
            plans[a] = (list(map(int, rng.permutation(leaves(tree)))), tree)
        counts = current_counts.copy()
        for j, (ids, _) in plans.items():
            counts[j] = len(ids)
        assert sum(counts) == len(candidate_selected)
        if not valid_scene_counts(counts):
            rejected['singleton_limit'] += 1
            continue
        replacements = {
            j:
            best_tree(ids,
                      universe.scenes,
                      canvases,
                      candidate_positive,
                      universe.budget,
                      existing=existing)
            for j, (ids, existing) in plans.items()
        }
        if any(v is None for v in replacements.values()):
            rejected['convex_or_integer_infeasible'] += 1
            continue
        components = component_sum(solutions)
        candidate_components = components + sum(
            (np.asarray(v['components']) -
             np.asarray(solutions[j]['components'])
             for j, v in replacements.items()),
            start=np.zeros(3))
        old = total_objective(components, canvases, positive, universe.budget)
        new = total_objective(candidate_components, canvases,
                              candidate_positive, universe.budget)
        if new < old - 1e-9:
            selected, state, positive = candidate_selected, candidate_state, candidate_positive
            for j, solution in replacements.items():
                solutions[j] = solution
            accepted[kind] += 1
            events.append(
                dict(step=step,
                     kind=kind,
                     objective_before=old,
                     objective_after=new,
                     M=len(selected),
                     M_positive=positive,
                     singletons=int(np.sum(np.array(counts) == 1)),
                     source_deviations=universe.deviations(state).tolist()))
        else:
            rejected['objective'] += 1
        if (step + 1) % 50 == 0:
            print('Joint convex search',
                  step + 1,
                  '/',
                  steps,
                  'accepted',
                  sum(accepted.values()),
                  'M',
                  len(selected),
                  flush=True)
    # M+ is a global normalizer. At the final M+, solve every fixed tree again.
    before_refine = total_objective(component_sum(solutions), canvases,
                                    positive, universe.budget)
    final_refined, retained = 0, 0
    for j, solution in enumerate(solutions):
        refined = solve_tree(solution['tree'], universe.scenes, canvases,
                             positive, universe.budget)
        old = total_objective(solution['components'], canvases, positive,
                              universe.budget)
        # Repeat conic solves fluctuate below their stopping precision. Keep
        # the final-normalizer solution within an explicit absolute tolerance.
        if refined is not None and refined['objective'] <= old + 1e-8:
            solutions[j] = refined
            final_refined += 1
        else:
            retained += 1
        if (j + 1) % 100 == 0:
            print('Final fixed-M convex refinement',
                  j + 1,
                  '/',
                  canvases,
                  flush=True)
    assigned = [i for solution in solutions for i in leaves(solution['tree'])]
    assert len(set(assigned)) == len(assigned) and set(assigned) == selected
    assert constraints.feasible(universe.aggregate(assigned), canvases)
    counts = [len(leaves(s['tree'])) for s in solutions]
    assert valid_scene_counts(counts)
    final_components = component_sum(solutions)
    final = total_objective(final_components, canvases, positive,
                            universe.budget)
    assert final <= initial_objective + 1e-8
    return solutions, dict(
        initial_M=initial_M,
        final_M=len(selected),
        M_positive=positive,
        initial_objective=initial_objective,
        pre_refinement_objective=before_refine,
        final_objective=final,
        objective_domain='continuous_node_geometry_before_integer_rounding',
        initial_components=initial_components.tolist(),
        final_components=final_components.tolist(),
        source_deviations=universe.deviations(state).tolist(),
        proposed=dict(proposed),
        accepted=dict(accepted),
        rejected=dict(rejected),
        events=events,
        search_steps=steps,
        scene_counts=dict(Counter(counts)),
        singletons=counts.count(1),
        singleton_upper_bound=singleton_limit(canvases, len(selected)),
        final_refined=final_refined,
        final_refinement_retained=retained,
        final_refinement_absolute_tolerance=1e-8,
        max_solver_constraint_violation=max(s['constraint_violation']
                                            for s in solutions),
        continuous_fixed_tree_only=True,
        no_global_discrete_optimum_claim=True)
