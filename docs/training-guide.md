# Training Guide

Comprehensive guide to training your financial AI assistant.

## Table of Contents

1. [Before You Start](#before-you-start)
2. [Preparing Training Data](#preparing-training-data)
3. [Training Configuration](#training-configuration)
4. [Running Training](#running-training)
5. [Monitoring and Evaluation](#monitoring-and-evaluation)
6. [Saving and Deployment](#saving-and-deployment)

---

## Before You Start

### Prerequisites

- Python 3.11+
- 16GB RAM minimum
- Mac with M1/M2/M3 or CUDA GPU
- ~10GB disk space

### Installation

```bash
cd ~/GitHub/financial-ai-assistant
uv sync
```

### Verify Setup

```bash
uv run python test_setup.py
```

Should show your device (MPS/CUDA/CPU) and confirm all packages loaded.

---

## Preparing Training Data

### 1. Understanding the Template Format

Your training examples go in: `data/raw/oversold_stocks_examples.txt`

Format:
```
### EXAMPLE
Q: Your question here?
A: Your detailed answer here with:
- Clear explanations
- Relevant examples
- Numbers and formulas when applicable
- Context and disclaimers

### EXAMPLE
Q: Next question?
A: Next answer...
```

### 2. Writing Quality Examples

**Good example:**
```
### EXAMPLE
Q: What is the RSI indicator?
A: RSI (Relative Strength Index) is a momentum oscillator that measures 
the speed and magnitude of price changes on a scale of 0-100.

Formula: RSI = 100 - (100 / (1 + RS))
Where RS = Average Gain / Average Loss over a period (typically 14 days)

Interpretation:
- RSI > 70: Potentially overbought
- RSI < 30: Potentially oversold
- RSI around 50: Neutral momentum

Example: If a stock has RSI of 25 after dropping 15% in two weeks, 
this suggests potential oversold conditions worth investigating.

Important: RSI alone is not a buy/sell signal. Always confirm with 
other indicators and fundamental analysis.
```

**What makes this good:**
- Clear definition
- Includes formula
- Provides concrete numbers
- Explains interpretation
- Gives real example
- Adds important disclaimer
- 150+ words of quality content

**Poor example (avoid):**
```
### EXAMPLE
Q: What is RSI?
A: It's an indicator that shows if stocks are overbought or oversold.
```

**Why it's poor:**
- Too brief (< 20 words)
- No examples
- No context
- Lacks actionable information

### 3. Topic Coverage

For oversold stocks, cover:

**Technical Indicators:**
- RSI (Relative Strength Index)
- Stochastic Oscillator
- Williams %R
- Bollinger Bands
- Moving averages

**Analysis Methods:**
- How to screen for oversold stocks
- Combining multiple indicators
- Volume analysis
- Support/resistance levels

**Strategy & Risk:**
- Entry and exit strategies
- Position sizing
- Stop losses
- Risk management
- Common mistakes

**Context & Education:**
- Difference between oversold and declining
- Market conditions that cause oversold
- Sector rotation effects
- Time frames for analysis

Aim for **50-100 high-quality examples** for production use.

### 4. Generate Dataset

After adding examples:

```bash
uv run python scripts/prepare_oversold_data.py
```

This creates:
- `data/processed/oversold_stocks_dataset/` - Tokenized HF dataset
- `data/processed/oversold_stocks_dataset_metadata.json` - Stats

Check output:
```bash
cat data/processed/oversold_stocks_dataset_metadata.json
```

---

## Training Configuration

### Understanding Hyperparameters

**LoRA Parameters:**

```python
r=16                 # Rank - adapter capacity
lora_alpha=32        # Scaling factor (usually 2×r)
lora_dropout=0.05    # Regularization
```

| Rank (r) | Parameters | Use Case |
|----------|-----------|----------|
| 8 | ~2M | Small datasets, fast iteration |
| 16 | ~4M | Balanced (recommended) |
| 32 | ~8M | Complex tasks, large datasets |

**Training Parameters:**

```python
num_epochs=3                      # Full passes through data
batch_size=2                      # Samples per forward pass
gradient_accumulation_steps=4     # Effective batch = batch_size × this
learning_rate=2e-4                # Step size for updates
warmup_ratio=0.1                  # % of steps for LR warmup
```

**Effective batch size = batch_size × gradient_accumulation_steps**
- Too small: Noisy gradients, slow convergence
- Too large: May not fit in memory, less stochastic
- Sweet spot: 8-16 for most tasks

### Environment-Specific Configs

**Mac (MPS):**
```python
from src.training import create_mac_config
config = create_mac_config()
# use_4bit=False
# batch_size=1
# gradient_accumulation_steps=8
# optim="adamw_torch"
```

**Google Colab (T4):**
```python
from src.training import create_colab_config
config = create_colab_config()
# use_4bit=True
# batch_size=4
# gradient_accumulation_steps=2
# optim="paged_adamw_8bit"
```

**Quick Test:**
```python
from src.training import create_quick_test_config
config = create_quick_test_config()
# num_epochs=1
# eval_steps=50
# Useful for pipeline testing
```

---

## Running Training

### Basic Training

```bash
uv run python scripts/train.py
```

Output you'll see:
```
Using Mac config
Model: microsoft/Phi-3-mini-4k-instruct
Dataset: data/processed/oversold_stocks_dataset
Output: models/oversold-phi3-lora
Epochs: 3

Loading model and tokenizer...
Loading checkpoint shards: 100%

Applying LoRA...
trainable params: 3,145,728 || all params: 3,824,225,280 || trainable%: 0.08%

Setting up trainer...
Map: 100%|████████| 3/3 [00:00<00:00]

Starting training...
{'loss': 2.456, 'learning_rate': 0.00019, 'epoch': 0.33}
{'loss': 2.187, 'learning_rate': 0.00018, 'epoch': 0.67}
{'loss': 1.923, 'learning_rate': 0.00016, 'epoch': 1.0}
...
```

### Custom Training

```python
from src.training import FineTuner
from pathlib import Path

trainer = FineTuner()
trainer.load_model(use_4bit=False)
trainer.load_dataset(Path("data/processed/oversold_stocks_dataset"))
trainer.add_lora(r=32, lora_alpha=64)
trainer.configure_training(
    output_dir=Path("models/custom-r32"),
    num_epochs=5,
    batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-4,
    warmup_ratio=0.15
)
trainer.build()
trainer.train()
trainer.save()
```

### Training Time Estimates

**Small dataset (3-10 examples):**
- Mac: 30 seconds - 2 minutes
- Colab T4: 10-30 seconds

**Medium dataset (50 examples):**
- Mac: 10-20 minutes
- Colab T4: 2-5 minutes

**Large dataset (200 examples):**
- Mac: 45-90 minutes
- Colab T4: 10-20 minutes

---

## Monitoring and Evaluation

### TensorBoard

Start monitoring:
```bash
tensorboard --logdir models/
```

Open: http://localhost:6006

**What to watch:**

1. **Training Loss** - Should steadily decrease
2. **Validation Loss** - Should track training loss
3. **Learning Rate** - Shows warmup and decay
4. **Gradient Norm** - Should be stable

### Interpreting Loss Values

```
Loss > 3.0:  Model not learning yet
Loss 2.0-3.0: Early training, making progress
Loss 1.0-2.0: Good progress, learning patterns
Loss 0.5-1.0: Excellent, well-fitted
Loss < 0.5:  Might be overfitting
```

---

## Saving and Deployment

### What Gets Saved

```
models/oversold-phi3-lora/
├── final_model/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors    # Your trained weights (~8MB!)
│   └── tokenizer files
├── checkpoint-100/
└── runs/
```

### Loading Your Model

```python
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_id = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = Path("models/oversold-phi3-lora/final_model")

tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model = PeftModel.from_pretrained(base_model, str(adapter_path))
model = model.to("mps")  # or "cuda" or "cpu"
```

### Generating Responses

```python
def generate_response(question: str, max_length: int = 512):
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_length,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.1
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("assistant\n")[-1].strip()

# Test it
print(generate_response("What does oversold mean?"))
```

### Best Practices

1. **Always use chat template** for inference
2. **Set max_new_tokens** to prevent runaway generation
3. **Adjust temperature** based on use case (0.3 = focused, 0.9 = creative)
4. **Save multiple checkpoints** during training
5. **Version your datasets** for reproducibility
6. **Document what you changed** between training runs

---

## Advanced Topics

### Hyperparameter Tuning

Try different combinations:

```python
# Experiment 1: Conservative
r=8, epochs=3, lr=1e-4

# Experiment 2: Balanced (recommended)
r=16, epochs=3, lr=2e-4

# Experiment 3: Aggressive
r=32, epochs=5, lr=5e-4
```

Compare in TensorBoard to find optimal settings.

### Curriculum Learning

Start with simple examples, gradually add complexity:

```bash
# Round 1: Basic concepts
# Add 20 simple Q&A pairs
uv run python scripts/prepare_oversold_data.py
uv run python scripts/train.py

# Round 2: Intermediate
# Add 30 more detailed examples
uv run python scripts/prepare_oversold_data.py
# Continue training from checkpoint
```

### Evaluation Metrics

Create test set for systematic evaluation:

```python
test_questions = [
    "What is RSI?",
    "How do I identify oversold stocks?",
    "What's the difference between oversold and declining?"
]

for q in test_questions:
    response = generate_response(q)
    print(f"Q: {q}\nA: {response}\n")
```

Rate responses on:
- Accuracy
- Completeness
- Clarity
- Appropriate disclaimers

### Production Deployment

For serving at scale:

1. **Quantize model** with llama.cpp or GGUF
2. **Use vLLM** for batch inference
3. **Add caching** for common queries
4. **Monitor** latency and quality
5. **Version control** adapters

---

## Summary Checklist

Before training:
- [ ] Added quality examples to template
- [ ] Generated dataset successfully
- [ ] Verified dataset stats look good
- [ ] Set appropriate hyperparameters

During training:
- [ ] TensorBoard running
- [ ] Loss decreasing steadily
- [ ] No memory errors
- [ ] Validation loss tracking training

After training:
- [ ] Model saved successfully
- [ ] Test responses make sense
- [ ] Document results
- [ ] Version adapter weights

Ready for production:
- [ ] Tested on diverse queries
- [ ] Performance acceptable
- [ ] Appropriate disclaimers present
- [ ] Deployment strategy planned
