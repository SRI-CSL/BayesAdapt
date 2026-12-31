from inspect import signature

import torch


def base_prompt(item):
    """Keep the answer cue on the same line for prompts that request a space."""
    separator = item.get("answer_separator", "\n")
    return item["prompt"] + separator + "Answer:"


def base_collate_fn(tokenizer, batch, max_length=None, pad_to_multiple_of=None):
    question_ids = [item["question_id"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    prompts = [base_prompt(item) for item in batch]
    # Truncate before padding: a 300-token limit can pad to 304 tokens.
    if pad_to_multiple_of is not None:
        tokens = tokenizer(prompts, truncation=max_length is not None, max_length=max_length)
        inputs = tokenizer.pad(tokens, padding=True, pad_to_multiple_of=pad_to_multiple_of,
                               return_tensors="pt")
    else:
        inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=True,
                           truncation=max_length is not None, max_length=max_length)

    if "num_choices" in batch[0]:
        inputs["num_choices"] = torch.tensor([item["num_choices"] for item in batch])
    return inputs, labels, question_ids


def vlm_collate_fn(tokenizer, batch):
    labels = torch.tensor([item['label'] for item in batch]).long()
    question_ids = [iten['question_id'] for iten in batch]
    messages = []
    for item in batch:
        image = item['image']
        content = [{'type': 'image', 'image': image},
                   {'type': 'text', 'text': item['prompt']}]
        messages.append([{"role": "user", "content": content}])
    
    # Older Transformers processors accept padding directly.
    options = {"padding": True}
    if "processor_kwargs" in signature(tokenizer.apply_chat_template).parameters:
        options = {"processor_kwargs": options}
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **options,
    )
    return inputs, labels, question_ids

def instruct_collate_fn(tokenizer, batch):
    question_ids = [iten['question_id'] for iten in batch]
    labels = torch.tensor([item['label'] for item in batch]).long()
    messages = [
        [{'role': 'user', 'content': item['prompt']}] 
        for item in batch
    ]
    text_prompts = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False #Qwen3 specific, doesnt seem to break other models
    )
    prompts = tokenizer(
        text_prompts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    return prompts, labels, question_ids
