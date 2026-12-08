import torch
from transformers.utils.chat_template_utils import _get_template_variables

def base_collate_fn(tokenizer, batch):
    question_ids = [iten['question_id'] for iten in batch]
    labels = torch.tensor([item['label'] for item in batch]).long()
    text_prompts = [item['prompt'] + "\nAnswer:" for item in batch]
    prompts = tokenizer(
        text_prompts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    return prompts, labels, question_ids

def vlm_collate_fn(tokenizer, batch, image_transform=None):
    labels = torch.tensor([item['label'] for item in batch]).long()
    question_ids = [iten['question_id'] for iten in batch]
    messages = []
    for item in batch:
        image = item['image']
        if image_transform is not None:
            image = image_transform(image)
        content = [{'type': 'image', 'image': image},
                   {'type': 'text', 'text': item['prompt']}]
        messages.append([{"role": "user", "content": content}])
    
    template_kwargs = {}
    template_vars = _get_template_variables(getattr(tokenizer, "chat_template", ""))
    if "enable_thinking" in template_vars:
        template_kwargs = {"enable_thinking": False}

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True},
        **template_kwargs,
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
        text=text_prompts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    return prompts, labels, question_ids
