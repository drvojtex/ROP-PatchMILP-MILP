"""Select a simple MIL explanation path without penalizing turns."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

LINE_SUPPORT_EDGE_STRENGTH = 0.12
MAX_EDGE_DISTANCE = 80


def solve_path(
    positions,
    scores,
    field,
    patch,
    *,
    time_limit=1.0,
    line_support=None,
    node_bonus=None,
    max_boxes=None,
):
    n = len(scores)
    if n == 0 or np.shape(positions) != (n, 2) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores and at least one pair of coordinates")
    if patch <= 0 or (line_support is not None and np.shape(line_support) != (n, n)):
        raise ValueError("Invalid patch size or edge support")
    costs, upper, integer = [], [], []
    row, col, values, lower_rows, upper_rows = [], [], [], [], []

    def variable(cost=0.0, bound=1, integral=True):
        j = len(costs)
        costs.append(cost)
        upper.append(bound)
        integer.append(int(integral))
        return j

    def constraint(terms, lo=-np.inf, hi=np.inf):
        for j, value in terms:
            row.append(len(lower_rows))
            col.append(j)
            values.append(value)
        lower_rows.append(lo)
        upper_rows.append(hi)

    if node_bonus is None:
        node_bonus = np.zeros(n)
    else:
        node_bonus = np.asarray(node_bonus)
        if node_bonus.shape != (n,) or not np.isfinite(node_bonus).all() or np.any(node_bonus < 0):
            raise ValueError("Expected one finite nonnegative bonus per node")
    selected = [variable(0.20 - float(bonus)) for bonus in node_bonus]
    if max_boxes is not None:
        if max_boxes < 1:
            raise ValueError("A path needs at least one box")
        constraint([(box, 1) for box in selected], hi=max_boxes)
    starts = [variable() for _ in scores]
    ends = [variable() for _ in scores]
    order = [variable(bound=n - 1, integral=False) for _ in scores]
    arcs = {}
    incoming = [[] for _ in scores]
    outgoing = [[] for _ in scores]
    for i, point in enumerate(positions):
        for j, other in enumerate(positions):
            if i == j or np.linalg.norm(point - other) > MAX_EDGE_DISTANCE:
                continue
            cost = 0.12
            if line_support is not None:
                cost -= LINE_SUPPORT_EDGE_STRENGTH * line_support[i, j]
            arcs[i, j] = e = variable(cost)
            incoming[j].append((i, e))
            outgoing[i].append((j, e))
            constraint([(order[j], 1), (order[i], -1), (e, -n)], lo=1 - n)
    for i in range(n):
        constraint([(starts[i], 1), (selected[i], -1)] + [(e, 1) for _, e in incoming[i]], 0, 0)
        constraint([(ends[i], 1), (selected[i], -1)] + [(e, 1) for _, e in outgoing[i]], 0, 0)
    constraint([(j, 1) for j in starts], 1, 1)
    constraint([(j, 1) for j in ends], 1, 1)

    # Each coverage cell earns the strongest selected box's reward, once.
    step = 28
    yy, xx = np.nonzero(field[step // 2 :: step, step // 2 :: step])
    xy = np.column_stack((xx, yy)) * step + step // 2
    covered = np.all(np.abs(xy[:, None, :] - positions[None, :, :]) < patch / 2, axis=2)
    coverage = {}
    reward = np.exp((scores - scores.max()) / 2)
    for membership in covered:
        boxes = sorted(np.flatnonzero(membership), key=lambda i: (reward[i], i))
        previous = 0.0
        for k, i in enumerate(boxes):
            group = tuple(sorted(boxes[k:]))
            coverage[group] = (
                coverage.get(group, 0.0) + (reward[i] - previous) * (step / patch) ** 2
            )
            previous = reward[i]
    for group, value in coverage.items():
        if value <= 0:
            continue
        used = variable(-value, integral=False)
        constraint([(used, 1)] + [(selected[i], -1) for i in group], hi=0)

    matrix = coo_matrix((values, (row, col)), shape=(len(lower_rows), len(costs))).tocsc()
    result = milp(
        costs,
        integrality=integer,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix, lower_rows, upper_rows),
        options={"time_limit": time_limit},
    )
    fallback = result.x is None
    if fallback:
        cell_counts = covered.sum(axis=0)
        path = [int(np.argmax(cell_counts * reward * (step / patch) ** 2 + node_bonus))]
    else:
        next_node = {i: j for (i, j), e in arcs.items() if result.x[e] > 0.5}
        path = [int(np.argmax(result.x[starts]))]
        while path[-1] in next_node:
            following = next_node[path[-1]]
            if following in path:
                raise RuntimeError("MILP solution contains a cycle")
            path.append(following)
        if set(path) != {i for i, j in enumerate(selected) if result.x[j] > 0.5}:
            raise RuntimeError("MILP solution contains disconnected selected boxes")
    gap = getattr(result, "mip_gap", None)
    return path, dict(
        status=int(result.status),
        fallback=fallback,
        gap=float(gap) if gap is not None and np.isfinite(gap) else None,
    )
