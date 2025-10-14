# Key Concepts Explained

Deep dives into the technologies and techniques used in this project.

## Table of Contents

1. [What is LoRA and PEFT?](#what-is-lora-and-peft)
2. [Why Chat Templates Matter](#why-chat-templates-matter)
3. [The Datasets Library](#the-datasets-library)
4. [Tokenization Explained](#tokenization-explained)
5. [Training on Mac vs Colab](#training-on-mac-vs-colab)

---

## What is LoRA and PEFT?

### The Problem

Training a 3.8B parameter model traditionally requires:
- Updating ALL 3.8 billion parameters
- 60+ GB VRAM
- Days of training time
- $$$$ in compute costs

### The Solution: LoRA (Low-Rank Adaptation)

LoRA adds tiny "adapter" matrices that modify the model's behavior without changing the frozen base weights:

```
Original Weight Matrix: W₀ = 4096×4096 (16M params, FROZEN ❄️)

LoRA adds two small matrices:
  B = 4096×16 (65k params, TRAINABLE 🔥)
  A = 16×4096 (65k params, TRAINABLE 🔥)

New output = W₀·x + B·A·x

Total trainable: 130k params instead of 16M!
```

### Visual Representation

```
Original Model (All Frozen):
┌─────────────────────────────┐
│   Transformer Layer         │
│   ┌──────────────────┐      │
│   │  Q projection    │ ❄️   │
│   │  K projection    │ ❄️   │
│   │  V projection    │ ❄️   │
│   │  O projection    │ ❄️   │
│   └──────────────────┘      │
└─────────────────────────────┘

With LoRA Adapters:
┌─────────────────────────────┐
│   Transformer Layer         │
│   ┌──────────────────┐      │
│   │  Q projection    │ ❄️+🔥│ ← Adapter added
│   │  K projection    │ ❄️+🔥│ ← Adapter added
│   │  V projection    │ ❄️+🔥│ ← Adapter added
│   │  O projection    │ ❄️+🔥│ ← Adapter added
│   └──────────────────┘      │
└─────────────────────────────┘
```

### Real Numbers from Our Training

```
trainable params: 3,145,728
all params: 3,824,225,280
trainable%: 0.0823%
```

We're only training **0.08%** of the model!

### Benefits

| Full Fine-tuning | LoRA |
|-----------------|------|
| 3.8B params trained | 3.1M params trained |
| 60GB VRAM needed | 10GB VRAM needed |
| Days to train | Hours to train |
| 7GB model file | 8MB adapter file |
| Requires A100 GPU | Works on T4 (free Colab) |

### PEFT Library

PEFT (Parameter-Efficient Fine-Tuning) is HuggingFace's library that implements LoRA and other efficient methods:

```python
from peft import LoraConfig, get_peft_model

# Define which parts to adapt
lora_config = LoraConfig(
    r=16,                # Rank (size of adapter)
    lora_alpha=32,       # Scaling factor
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

# Wrap your model
model = get_peft_model(base_model, lora_config)
```

### Key Parameters

**r (rank):**
- r=8: Very efficient, less capacity
- r=16: Balanced (our choice)
- r=32: More capacity, more memory

**lora_alpha:**
- Usually set to 2×r
- Controls influence of adapters on output

**target_modules:**
- Query, Key, Value, Output projections in attention
- We DON'T adapt feedforward layers (memory savings)

---

## Why Chat Templates Matter

### The Critical Question

**Q:** "Why do I need to apply_chat_template?"

**A:** Without it, your model performs 20-30% worse and may not stop generating properly.

### The Problem

Your data looks like this:
```python
{
    'instruction': 'What is RSI?',
    'output': 'RSI is a momentum indicator...'
}
```

But Phi-3 was trained expecting THIS format:
```
<|user|>
What is RSI?<|end|>
<|assistant|>
RSI is a momentum indicator...<|end|>
```

### Model-Specific Templates

Each model family has its own format:

```python
# Phi-3
<|user|>content<|end|><|assistant|>content<|end|>

# Llama 3
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
content<|eot_id|><|start_header_id|>assistant<|end_header_id|>
content<|eot_id|>

# Mistral
[INST] content [/INST] content

# ChatGPT (OpenAI API)
{"role": "user", "content": "..."}
{"role": "assistant", "content": "..."}
```

### What Happens Without Template

**Without (wrong):**
```python
text = f"Q: {question}\nA: {answer}"
```

Problems:
- Model doesn't recognize conversational structure
- May not know when to stop generating
- Trained on different format, so performs worse
- During inference, generates in unexpected ways

**With (correct):**
```python
messages = [
    {"role": "user", "content": question},
    {"role": "assistant", "content": answer}
]
text = tokenizer.apply_chat_template(messages, tokenize=False)
```

Benefits:
- Model recognizes conversation format
- Knows exactly when to stop
- Maintains pre-training behavior
- Much better performance

### During Inference

The template is equally important when using your model:

```python
# Format user question with template
messages = [{"role": "user", "content": "What is oversold?"}]
prompt = tokenizer.apply_chat_template(
    messages, 
    tokenize=False,
    add_generation_prompt=True  # Adds <|assistant|> prefix
)

# Model now knows:
# 1. This is a user question
# 2. It should respond as assistant
# 3. When to stop generating
```

---

## The Datasets Library

### What Is It?

HuggingFace's `datasets` is like pandas for ML training data. It provides:
- Memory-efficient data loading (memory mapping)
- Automatic train/test splitting
- Built-in caching
- Seamless integration with Transformers

### Why Not Just Use Python?

**Manual approach (painful):**
```python
import json

# Load data manually
with open('train.json') as f:
    train_data = json.load(f)
with open('val.json') as f:
    val_data = json.load(f)

# Convert format
formatted_train = []
for item in train_data:
    formatted_train.append({
        'text': f"User: {item['q']}\nAssistant: {item['a']}"
    })

# Manual batching
def batch_generator(data, batch_size):
    for i in range(0, len(data), batch_size):
        yield data[i:i+batch_size]

# Problems:
# - No automatic caching
# - Have to write split logic yourself
# - Memory issues with large datasets
# - No integration with Trainer
```

**With datasets library (elegant):**
```python
from datasets import Dataset

# Create dataset
dataset = Dataset.from_list(examples_dict)

# Split automatically (reproducible)
dataset_dict = dataset.train_test_split(test_size=0.15, seed=42)

# Apply transformations (cached automatically)
dataset_dict = dataset_dict.map(format_function)

# Works seamlessly with Trainer
trainer = Trainer(
    train_dataset=dataset_dict['train'],
    eval_dataset=dataset_dict['validation']
)
```

### Key Features

**1. Memory Mapping:**
```python
# Loads data without loading into RAM
dataset = load_from_disk('data/processed/dataset')
# Can handle datasets larger than your RAM!
```

**2. Automatic Caching:**
```python
# First run: processes and caches
dataset = dataset.map(expensive_function)

# Second run: loads from cache instantly
# No manual cache management needed
```

**3. Easy Transformations:**
```python
# Apply function to all examples
def add_length(example):
    example['length'] = len(example['text'])
    return example

# Parallel processing built-in
dataset = dataset.map(add_length, num_proc=4)
```

**4. Built-in Splitting:**
```python
# Simple splits
dataset.train_test_split(test_size=0.2, seed=42)

# Complex splits
splits = dataset.train_test_split(test_size=0.2)
final = splits['train'].train_test_split(test_size=0.1)
# Now have train/val/test
```

### Integration with Training

This is where it shines:

```python
from transformers import Trainer
from datasets import load_from_disk

# Load prepared dataset
dataset = load_from_disk('data/processed/dataset')

# Trainer understands datasets natively
trainer = Trainer(
    model=model,
    train_dataset=dataset['train'],      # Just pass it in!
    eval_dataset=dataset['validation']   # That's it!
)

# No need to write:
# - Data loaders
# - Batching logic
# - Shuffling code
# - It's all handled automatically
```

---

## Tokenization Explained

### What Is Tokenization?

Converting text into numbers that neural networks can process.

**Three approaches:**
1. **Word-level**: "Hello world" → [152, 834]
2. **Character-level**: "Hello" → [72, 101, 108, 108, 111]
3. **Subword (BPE)**: "Hello world" → [15496, 1917] ← We use this!

### Why Subword?

**Word-level problems:**
- Huge vocabulary (100k+ words)
- Can't handle new words
- Poor for morphology

**Character-level problems:**
- Very long sequences
- Loses word meaning
- Slow to train

**Subword (Goldilocks):**
- Common words = single token
- Rare words = multiple tokens
- Reasonable vocab size (32k-50k)
- Handles new words

### When Does Tokenization Happen?

In our pipeline:

```python
# 1. Data prep: Create text with chat template
messages = [
    {"role": "user", "content": question},
    {"role": "assistant", "content": answer}
]
text = tokenizer.apply_chat_template(messages, tokenize=False)
# Result: "<|user|>question<|end|><|assistant|>answer<|end|>"

# 2. Dataset loading: Tokenize text to input_ids
def tokenize_function(examples):
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        max_length=2048,
        padding=False  # Done later by data collator
    )
    tokenized['labels'] = tokenized['input_ids'].copy()
    return tokenized

dataset = dataset.map(tokenize_function, batched=True)
# Result: {'input_ids': [234, 567, ...], 'labels': [234, 567, ...]}

# 3. Training: Data collator handles padding
# Trainer automatically pads to longest sequence in batch
```

### Why This Order?

1. **Template first**: Format text correctly
2. **Tokenize once**: Cache for efficiency
3. **Pad during training**: Dynamic padding saves memory

---

## Training on Mac vs Colab

### Mac (MPS)

**Pros:**
- Local development
- No time limits
- Your own hardware
- Good for iteration

**Cons:**
- Slower than GPU (6x slower)
- No 4-bit quantization (bitsandbytes unsupported)
- Limited to available RAM

**Our settings:**
```python
use_4bit=False
batch_size=1
gradient_accumulation_steps=8
optim="adamw_torch"
fp16=True  # Float16 precision
```

**Results:**
- 3 epochs in ~20 seconds (tiny dataset)
- Would be 2-3 hours for 100 examples

### Google Colab (CUDA)

**Pros:**
- Free T4 GPU (16GB VRAM)
- Much faster training
- 4-bit quantization available
- Can train larger models

**Cons:**
- 12-hour session limit
- Sessions can disconnect
- Less VRAM than paid options

**Our settings:**
```python
use_4bit=True
batch_size=4
gradient_accumulation_steps=2
optim="paged_adamw_8bit"
bf16=True  # BFloat16 precision
```

**Results:**
- 3 epochs in ~5-10 minutes
- Can handle 100+ examples easily

### Auto-Detection

Our code automatically detects and configures:

```python
def _get_device(self) -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# Then set appropriate options
optim = "adamw_torch" if device != "cuda" else "paged_adamw_8bit"
bf16 = device == "cuda"
fp16 = device == "mps"
```

Same code, different hardware, optimal settings!
