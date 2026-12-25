from torch.utils.data import Dataset
from datasets import Dataset as HFDataset
import reasoning_gym

class CircuitLogic(Dataset):
    labels = ['0', '1']
    def __init__(self, split='train', representation='expression', transforms=None):
        self.transforms = transforms
        if split not in ['train', 'validation', 'test']:
            raise ValueError(f"Unknown split: {split}")

        if split == 'train':
            data = reasoning_gym.create_dataset('circuit_logic', size=10000, seed=42)
        elif split == 'validation':
            data = reasoning_gym.create_dataset('circuit_logic', size=1000, seed=43)
        else:  # test
            data = reasoning_gym.create_dataset('circuit_logic', size=1000, seed=44)

        self.data = []
        for i, x in enumerate(data):
            question = x['question']
            question_tokens = question.split('\n\n')
            header, gate, legend, assignments, final_question = question_tokens
            legend = legend.replace(' for gates', '').strip()
            if representation == 'expression':
                logic = x['metadata']['expression']

                #use same symbols as in gates, for more fair ood eval
                logic = logic.replace('&', '&&')
                logic = logic.replace('↑', '↑↑')
                logic = logic.replace('⊕', '⊕⊕')
                logic = logic.replace("'", ">o")
                logic = logic.replace('+', '++')
                header = header.replace('circuit', 'expression')
            elif representation == 'circuit':
                logic = gate.strip()
            else:
                raise ValueError(f"Unknown representation: {representation}")
            prompt = f"{header}\n{logic}\n{legend}\n{assignments}\n{final_question}"
            self.data.append({
                'prompt': prompt,
                'question_id': f"{split}_{i}",
                'answer': x['answer']
            })

        self.data = HFDataset.from_list(self.data)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        sample = {
            'prompt': item['prompt'].strip(),
            'label': self.labels.index(item['answer']),
            'question_id': item['question_id']
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample
