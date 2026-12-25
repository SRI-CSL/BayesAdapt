from unittest.mock import Mock

import torch
from PIL import Image

from bayesadapt.datasets.collate import base_collate_fn, vlm_collate_fn


def test_text_collation_keeps_prompts_labels_and_ids_in_order():
    tokenizer = Mock()
    batch = [
        {"prompt": "First", "label": 1, "question_id": "b"},
        {"prompt": "Second", "label": 0, "question_id": "a"},
    ]
    inputs, labels, ids = base_collate_fn(tokenizer, batch)

    assert tokenizer.call_args.args[0] == ["First\nAnswer:", "Second\nAnswer:"]
    assert inputs is tokenizer.return_value
    torch.testing.assert_close(labels, torch.tensor([1, 0]))
    assert ids == ["b", "a"]


def test_vlm_collation_preserves_dataset_image_size():
    processor = Mock()
    image = Image.new("RGB", (448, 320))
    batch = [{"image": image, "prompt": "Which digit?", "label": 5, "question_id": 7}]
    vlm_collate_fn(processor, batch)

    messages = processor.apply_chat_template.call_args.args[0]
    content = messages[0][0]["content"]
    assert content[0]["image"].size == (448, 320)
    assert content[1]["text"] == "Which digit?"
