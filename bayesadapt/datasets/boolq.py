from datasets import load_dataset
from torch.utils.data import Dataset

prompt_template = """Read the passage below and answer the question with the words 'true' or 'false'.
Passage: {passage}
Question: {question}?"""

class BoolQ(Dataset):
    labels = ['false', 'true']
    def __init__(self, split='train', transforms=None):
        self.transforms = transforms
        #boolq has no test set
        #so following prior work, we use validation as test
        if split == 'test':
            self.data = load_dataset("boolq")['validation']
        elif split == 'validation':
            import ipdb; ipdb.set_trace() # noqa
        elif split == 'train':
            self.data = load_dataset("boolq")['train']
        else:
            raise ValueError(f"Unknown split: {split}")
        self.split = split


    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = prompt_template.format(
            passage=item['passage'],
            question=item['question'],
        )
        sample = {
            'prompt': prompt,
            'label': int(item['answer']),
            'question_id': f"{self.split}_{idx}"
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample
