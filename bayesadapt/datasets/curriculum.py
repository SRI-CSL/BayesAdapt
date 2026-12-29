"""Index ordering shared by curriculum training and sequential posterior fits."""

from collections import defaultdict
from itertools import chain

import numpy as np


def _groups(dataset):
    """Datasets may expose one nonnegative integer curriculum level per example."""
    levels = getattr(dataset, "curriculum_levels", None)
    if levels is None:
        return {}
    if len(levels) != len(dataset):
        raise ValueError("Expected one curriculum level per example")
    groups = defaultdict(list)
    for index, level in enumerate(levels):
        groups[level].append(index)
    return dict(sorted(groups.items()))


def curriculum_order(dataset, seed):
    """Visit levels in order, shuffling only within a level."""
    groups = _groups(dataset) or {0: range(len(dataset))}
    return [i for level, indices in groups.items()
            for i in np.random.default_rng(seed + int(level)).permutation(indices).tolist()]


def slice_indices(dataset, count, seed):
    """Keep curriculum boundaries where possible, or use seeded random partitions."""
    if not 1 <= count <= len(dataset):
        raise ValueError("Need between one and len(dataset) nonempty slices")
    if hasattr(dataset, "predefined_slices"):
        slices = dataset.predefined_slices(count)
        if slices is not None:
            if (len(slices) != count or not all(slices)
                    or sorted(chain.from_iterable(slices)) != list(range(len(dataset)))):
                raise ValueError("Expected nonempty slices covering each example exactly once")
            return slices

    groups = list(_groups(dataset).values())
    if not groups:
        order = np.random.default_rng(seed).permutation(len(dataset))
    elif count == len(groups):
        return groups
    elif count % len(groups) == 0 and min(map(len, groups)) >= count // len(groups):
        per_level = count // len(groups)
        return [part.tolist() for group in groups for part in np.array_split(group, per_level)]
    else:
        order = list(chain.from_iterable(groups))
    return [part.tolist() for part in np.array_split(order, count)]
