"""Reproducible class-balanced subsets for BAG classification datasets."""
import random

from torch.utils.data import Subset


class ClassBalancedSubset(Subset):
    """Sample without replacement using a seed independent of training RNGs.

    BAG datasets expose class tokens as ``labels`` and return integer ``label``
    values from zero through ``len(labels) - 1``. Selection uses that public
    item interface so dataset-specific label transformations are respected.
    """

    def __init__(self, dataset, samples_per_class, seed=0):
        if not isinstance(samples_per_class, int) or isinstance(samples_per_class, bool) or samples_per_class < 1:
            raise ValueError('samples_per_class must be a positive integer')
        self.labels = dataset.labels
        if hasattr(dataset, 'classes'):
            self.classes = dataset.classes
        groups = {label: [] for label in range(len(self.labels))}
        question_ids = {}
        for index in range(len(dataset)):
            item = dataset[index]
            label = int(item['label'])
            if label not in groups:
                raise ValueError(f'Unexpected class label {label} at index {index}')
            groups[label].append(index)
            question_ids[index] = item.get('question_id', index)
        shortages = {label: len(indices) for label, indices in groups.items()
                     if len(indices) < samples_per_class}
        if shortages:
            raise ValueError(f'Cannot select {samples_per_class} per class without replacement; available: {shortages}')
        rng = random.Random(seed)
        indices = []
        for group in groups.values():
            # A per-class permutation also makes smaller subsets nested for
            # a fixed seed, independently of the requested subset size.
            shuffled = group.copy()
            rng.shuffle(shuffled)
            indices.extend(shuffled[:samples_per_class])
        rng.shuffle(indices)
        super().__init__(dataset, indices)
        self.manifest = {
            'seed': seed, 'samples_per_class': samples_per_class,
            'source_size': len(dataset), 'subset_size': len(indices),
            'indices': indices,
            'question_ids': [question_ids[i] for i in indices],
            'class_counts': {label: samples_per_class for label in groups},
        }
