# Architecture Decisions

This document explains the key architectural choices made during development and the reasoning behind them.

## Design Philosophy

**Goals:**
1. Clean, readable code following modern Python practices
2. Modular components that can be reused or replaced
3. Minimal abstractions - only add complexity when needed
4. Production-ready patterns (not just tutorial code)

## Key Decisions

### 1. Fluent Builder Pattern for Training

**Decision:** Use method chaining with `FineTuner` class instead of configuration classes or CLI arguments.

**Why:**
```python
# What we built - clean and readable
trainer = FineTuner()
trainer.load_model()
trainer.load_dataset(path)
trainer.add_lora(r=16)
trainer.configure_training(num_epochs=3)
trainer.build()
trainer.train()
trainer.save()
```

**Alternatives considered:**
- Complex configuration classes (rejected - too much boilerplate)
- CLI-heavy approach (rejected - less flexible for programmatic use)
- Functional pipeline (rejected - less discoverable)

**Benefits:**
- Self-documenting code
- Easy to customize any step
- IDE autocomplete works perfectly
- Clear execution order

### 2. No Separate LoRA Config Class

**Decision:** Inline LoRA configuration in `add_lora()` method.

**Why:**
- LoRA config is simple (5 parameters)
- Creating a class adds unnecessary abstraction
- Direct parameter passing is clearer
- Easier to provide sensible defaults

**Code:**
```python
# Simple and clear
trainer.add_lora(r=16, lora_alpha=32, lora_dropout=0.05)

# vs unnecessary abstraction
lora_config = LoRAConfig(r=16, alpha=32, dropout=0.05)
trainer.apply_lora_config(lora_config)
```

### 3. Template-Based Data Format

**Decision:** Simple text template with `### EXAMPLE`, `Q:`, `A:` markers.

**Why:**
- No JSON wrestling for non-technical users
- Natural to write and edit
- Version control friendly (readable diffs)
- Easy to review and validate

**Format:**
```
### EXAMPLE
Q: Your question?
A: Your detailed answer with examples and context.
```

**Alternatives considered:**
- JSON (rejected - error-prone, hard to edit)
- YAML (rejected - whitespace issues)
- CSV (rejected - multi-line answers are painful)

### 4. Datasets Library Integration

**Decision:** Use HuggingFace `datasets` library instead of manual data handling.

**Why datasets library:**
- Built-in train/test splitting with proper randomization
- Memory-mapped for efficiency
- Automatic caching
- Seamless integration with Trainer API
- Standard in the ML community

**What we avoided:**
```python
# Manual splitting (error-prone)
import json
with open('data.json') as f:
    data = json.load(f)
split = int(len(data) * 0.9)
train = data[:split]
val = data[split:]
```

**What we use:**
```python
# Automatic, reproducible, efficient
dataset = Dataset.from_list(examples)
dataset_dict = dataset.train_test_split(test_size=0.15, seed=42)
```

### 5. Tokenization During Dataset Loading

**Decision:** Tokenize once when loading dataset, not during training.

**Why:**
- Training sees `input_ids` and `labels` (required by Trainer)
- Tokenization happens once, cached efficiently
- No repeated tokenization overhead
- Clear separation: data prep vs training

**Implementation:**
```python
def _tokenize_dataset(self):
    def tokenize_function(examples):
        tokenized = self.tokenizer(
            examples['text'],
            truncation=True,
            max_length=2048,
            padding=False
        )
        tokenized['labels'] = tokenized['input_ids'].copy()
        return tokenized
    
    self.dataset = self.dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=self.dataset['train'].column_names
    )
```

### 6. Auto-Detection of Environment

**Decision:** Detect CUDA/MPS/CPU and adjust settings automatically.

**Why:**
- No manual configuration switching
- Same code works on Mac and Colab
- Prevents common errors (bitsandbytes on Mac, wrong optimizer)

**Implementation:**
```python
def _get_device(self) -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# Use device-specific settings
optim = "adamw_torch" if self._device != "cuda" else "paged_adamw_8bit"
bf16 = self._device == "cuda"
fp16 = self._device == "mps"
```

### 7. Separate Data and Training Modules

**Decision:** `src/data/` and `src/training/` as independent modules.

**Why:**
- Data preparation is separate concern from training
- Can run data prep once, train multiple times
- Clear boundaries and responsibilities
- Easy to test independently

**Structure:**
```
src/
├── data/           # Standalone data pipeline
│   ├── parser.py
│   ├── builder.py
│   └── prepare_data.py
└── training/       # Standalone training pipeline
    ├── model_loader.py
    └── trainer.py
```

### 8. Type Hints Throughout

**Decision:** Use type hints on all function signatures.

**Why:**
- IDE autocomplete and error detection
- Self-documenting code
- Easier refactoring
- Modern Python best practice

**Example:**
```python
def load_model_and_tokenizer(
    model_id: str,
    use_4bit: bool = True
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    ...
```

### 9. No Verbose Logging by Default

**Decision:** Minimal console output, rely on TensorBoard for monitoring.

**Why:**
- Less noise during training
- TensorBoard provides better visualization
- Training progress bar shows what matters
- Logs saved for debugging if needed

### 10. uv for Package Management

**Decision:** Use `uv` instead of pip/poetry/conda.

**Why:**
- 10-100x faster than pip
- Better dependency resolution
- Creates isolated environments automatically
- Modern standard (Rust-based, actively maintained)
- Single tool for version management and packages

**Usage:**
```bash
uv sync              # Install from pyproject.toml
uv run python train.py  # Run in isolated env
uv add new-package   # Add dependency
```

## Lessons Learned

### What Worked Well

1. **Fluent API** - Users found it intuitive
2. **Template format** - Easy to add examples
3. **Auto-detection** - No manual config switching
4. **Type hints** - Caught bugs early

### What We'd Change

1. Could add progress callbacks for long training runs
2. Might add experiment tracking (W&B) for larger projects
3. Could generate data validation reports automatically

## When to Deviate

These patterns work well for:
- Small to medium datasets (10-10,000 examples)
- Single-GPU training
- LoRA-based fine-tuning
- Phi-3 and similar instruction-tuned models

Consider different approaches for:
- Distributed training (multiple GPUs)
- Full fine-tuning (need different memory management)
- Pre-training from scratch (completely different pipeline)
- Production serving at scale (need optimization/quantization layer)
