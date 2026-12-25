import torch

from bayesadapt.utils import average_log_probs, brier_score, split_batch


def test_average_log_probs_averages_probabilities_across_samples():
    logits = torch.tensor([
        [[1000., -1000.], [0., 0.]],
        [[0., 0.], [-1000., 1000.]],
    ])
    expected = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
    torch.testing.assert_close(average_log_probs(logits), expected.log())


def test_brier_score_averages_per_example_squared_errors():
    probs = torch.tensor([[1., 0., 0.], [0.25, 0.25, 0.5]])
    labels = torch.tensor([0, 2])
    expected = (0.25**2 + 0.25**2 + 0.5**2) / 2
    assert brier_score(probs, labels).item() == expected


def test_split_batch_keeps_inputs_and_labels_aligned():
    inputs = {"input_ids": torch.arange(10).reshape(5, 2), "attention_mask": torch.ones(5, 2)}
    labels = torch.arange(5)
    chunks = split_batch(inputs, labels, num_chunks=2)

    assert len(chunks) == 2
    for batch, targets in chunks:
        for key, values in inputs.items():
            torch.testing.assert_close(batch[key], values[targets])
    torch.testing.assert_close(torch.cat([targets for _, targets in chunks]), labels)
