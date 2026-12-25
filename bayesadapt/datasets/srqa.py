from datasets import load_dataset
from torch.utils.data import Dataset

prompt_template = "For the provided image of a plot, which of following formulas best describes the relationship between the variables? Output the letter of your choice only.\nChoices:\n"
class SRQA(Dataset):
    labels = ['A', 'B', 'C', 'D']
    def __init__(self, split='train', transforms=None):
        self.transforms = transforms
        if split not in ['train', 'validation', 'test']:
            raise ValueError(f"Unknown split: {split}")

        self.data = load_dataset("csamplawski/SymbolicRegressionQA", split=split)


    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = prompt_template
        for letter, choice in zip(self.labels, item['choices']):
            prompt += f"{letter}) {choice}\n"

        sample = {
            'prompt': prompt.strip(),
            'label': self.labels.index(item['label']),
            'image': item['image'],
            'question_id': item['question_id']
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample
