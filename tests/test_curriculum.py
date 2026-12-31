import numpy as np
import pytest

from bayesadapt.datasets.curriculum import curriculum_order, slice_indices


class Difficulty:
    curriculum_levels = [3, 2, 3, 2, 2]

    def __len__(self):
        return len(self.curriculum_levels)


def test_curriculum_matches_seeded_within_level_shuffle():
    dataset = Difficulty()
    expected = np.random.default_rng(9).permutation([1, 3, 4]).tolist()
    expected += np.random.default_rng(10).permutation([0, 2]).tolist()
    assert curriculum_order(dataset, seed=7) == expected
    assert slice_indices(dataset, 2, 7) == [[1, 3, 4], [0, 2]]
    for count in (1, 2, 4, 5):
        parts = slice_indices(dataset, count, 7)
        assert sorted(sum(parts, [])) == list(range(5))
        assert len(parts) == count
    with pytest.raises(ValueError):
        slice_indices(dataset, 6, 7)


def test_ordinary_dataset_needs_no_metadata():
    dataset = range(17)
    parts = slice_indices(dataset, 3, seed=4)
    assert list(map(len, parts)) == [6, 6, 5]
    assert sum(parts, []) == curriculum_order(dataset, seed=4)
    assert parts != slice_indices(dataset, 3, seed=5)


def test_custom_slices_override_levels_and_validate_coverage():
    dataset = Difficulty()
    dataset.predefined_slices = lambda count: [[4], [3, 2, 1, 0]]
    assert slice_indices(dataset, 2, 0) == [[4], [3, 2, 1, 0]]
    dataset.predefined_slices = lambda count: [[4], [3, 2, 1, 4]]
    with pytest.raises(ValueError, match="exactly once"):
        slice_indices(dataset, 2, 0)
