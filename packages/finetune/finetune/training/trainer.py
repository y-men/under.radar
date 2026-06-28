# src/training/trainer.py

from pathlib import Path
from typing import Optional
import torch
from datasets import load_from_disk
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model

from .model_loader import load_model_and_tokenizer
from .callbacks import CleanProgressCallback, JSONMetricsCallback

# LoRA fine-tuning pipeline using a fluent builder pattern.
# Wraps HuggingFace Trainer with LoRA (PEFT) adapters for Phi-3-mini.
# Auto-detects device: CUDA gets 4-bit quantization + paged_adamw_8bit,
# MPS/CPU gets float16 + adamw_torch.
#
# Usage:
#   FineTuner()
#       .load_model(model_id, use_4bit)
#       .load_dataset(dataset_path)
#       .add_lora(r, lora_alpha)
#       .configure_training(output_dir, num_epochs, ...)
#       .build()
#       .train()
#       .save()
class FineTuner:
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.dataset = None
        self.training_args = None
        self.trainer = None
        self._output_dir = Path("models/finetuned-model")
        self.callbacks = []
    
    def load_model(
        self,
        model_id: str = "microsoft/Phi-3-mini-4k-instruct",
        use_4bit: bool = True
    ) -> 'FineTuner':
        self.model, self.tokenizer = load_model_and_tokenizer(model_id, use_4bit)
        return self
    
    def load_dataset(self, dataset_path: Path) -> 'FineTuner':
        self.dataset = load_from_disk(str(dataset_path))
        
        # Tokenize the dataset if it only contains text
        if 'text' in self.dataset['train'].column_names and 'input_ids' not in self.dataset['train'].column_names:
            if self.tokenizer is None:
                raise ValueError("Tokenizer not loaded. Call load_model() before load_dataset().")
            
            def tokenize_function(examples):
                return self.tokenizer(
                    examples['text'],
                    truncation=True,
                    max_length=2048,
                    padding=False
                )
            
            self.dataset = self.dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=['text']
            )
        
        return self
    
    def add_lora(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[list] = None
    ) -> 'FineTuner':
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        return self
    
    def configure_training(
        self,
        output_dir: Optional[Path] = None,
        num_epochs: int = 3,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        warmup_ratio: float = 0.1,
        logging_steps: int = 10,
        eval_steps: int = 100,
        save_steps: int = 100,
        clean_output: bool = True
    ) -> 'FineTuner':
        if output_dir:
            self._output_dir = Path(output_dir)
        
        # Add clean progress callbacks
        if clean_output:
            self.callbacks = [
                CleanProgressCallback(),
                JSONMetricsCallback()
            ]
        
        # Use Mac-compatible optimizer when CUDA is not available
        optim = "paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch"
        
        self.training_args = TrainingArguments(
            output_dir=str(self._output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=0.01,
            max_grad_norm=1.0,
            warmup_ratio=warmup_ratio,
            optim=optim,
            lr_scheduler_type="cosine",
            logging_steps=logging_steps,
            save_steps=save_steps,
            eval_steps=eval_steps,
            save_total_limit=3,
            eval_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            report_to="tensorboard",
            bf16=True,
            fp16=False,
            seed=42,
            remove_unused_columns=False,
            disable_tqdm=True if self.callbacks else False,
            logging_first_step=True
        )
        return self
    
    def build(self) -> 'FineTuner':
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        if self.training_args is None:
            raise ValueError("Training not configured. Call configure_training() first.")
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        self.trainer = Trainer(
            model=self.model,
            args=self.training_args,
            train_dataset=self.dataset['train'],
            eval_dataset=self.dataset['validation'],
            data_collator=data_collator,
            callbacks=self.callbacks
        )
        return self
    
    def train(self) -> 'FineTuner':
        if self.trainer is None:
            raise ValueError("Trainer not built. Call build() first.")
        
        self.trainer.train()
        return self
    
    def save(self, output_path: Optional[Path] = None) -> Path:
        if output_path is None:
            output_path = self._output_dir / "final_model"
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(str(output_path))
        self.tokenizer.save_pretrained(str(output_path))
        
        return output_path

def create_colab_config() -> dict:
    return {
        'use_4bit': True,
        'batch_size': 4,
        'gradient_accumulation_steps': 2,
        'num_epochs': 3
    }

def create_mac_config() -> dict:
    return {
        'use_4bit': False,
        'batch_size': 1,
        'gradient_accumulation_steps': 8,
        'num_epochs': 3
    }

def create_quick_test_config() -> dict:
    return {
        'use_4bit': True,
        'batch_size': 2,
        'gradient_accumulation_steps': 2,
        'num_epochs': 1,
        'eval_steps': 50,
        'save_steps': 50
    }