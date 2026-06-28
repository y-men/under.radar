# src/data/builder.py
# Now model_id is ONLY here, where it actually matters

from typing import List, Dict, Optional
from pathlib import Path
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from .parser import TrainingExample

class DatasetBuilder:
    
    def __init__(self, test_split: float = 0.15, seed: int = 42):
        self.test_split = test_split
        self.seed = seed
        self.dataset: Optional[DatasetDict] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model_id: Optional[str] = None
    
    def build_from_examples(self, examples: List[TrainingExample]) -> DatasetDict:
        examples_dict = [ex.to_dict() for ex in examples]
        dataset = Dataset.from_list(examples_dict)
        
        dataset_split = dataset.train_test_split(test_size=self.test_split, seed=self.seed)
        
        self.dataset = DatasetDict({
            'train': dataset_split['train'],
            'validation': dataset_split['test']
        })
        
        return self.dataset
    
    def apply_chat_template(self, model_id: str) -> DatasetDict:
        if self.dataset is None:
            raise ValueError("No dataset built yet. Call build_from_examples first.")
        
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        def format_chat(example: Dict[str, str]) -> Dict[str, str]:
            messages = [
                {"role": "user", "content": example['instruction']},
                {"role": "assistant", "content": example['output']}
            ]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            return {"text": text}
        
        self.dataset = self.dataset.map(format_chat, remove_columns=self.dataset['train'].column_names)
        
        return self.dataset
    
    def save(self, output_path: Path):
        if self.dataset is None:
            raise ValueError("No dataset to save. Build and format dataset first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.dataset.save_to_disk(str(output_path))
        
        return output_path
    
    def get_stats(self) -> Dict:
        if self.dataset is None:
            return {}
        
        train_lengths = [len(ex['text']) for ex in self.dataset['train']]
        val_lengths = [len(ex['text']) for ex in self.dataset['validation']]
        
        return {
            'train_examples': len(self.dataset['train']),
            'validation_examples': len(self.dataset['validation']),
            'train_avg_length': sum(train_lengths) / len(train_lengths) if train_lengths else 0,
            'val_avg_length': sum(val_lengths) / len(val_lengths) if val_lengths else 0,
            'train_total_chars': sum(train_lengths),
            'val_total_chars': sum(val_lengths)
        }