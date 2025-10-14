# Troubleshooting Guide

Solutions to common issues encountered during development and training.

## Installation Issues

### uv command not found

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

### Module import errors

```bash
# Ensure dependencies are installed
uv sync

# If still failing, clean and reinstall
rm -rf .venv
uv sync
```

### Python version mismatch

```bash
# Check Python version
python --version  # Should be 3.11+

# Set correct version
uv python pin 3.11
uv sync
```

## Data Preparation Issues

### No examples parsed

**Symptoms:**
```
Parsed 0 examples from template
```

**Causes & Solutions:**

1. **Wrong file path:**
```bash
# Check file exists
ls -la data/raw/oversold_stocks_examples.txt

# Verify path in script
cat scripts/prepare_oversold_data.py
```

2. **Missing markers:**
```
# Every example needs:
### EXAMPLE
Q: Question here?
A: Answer here
```

3. **Incorrect indentation:**
Template file is plain text, no tabs/spaces required for Q:/A: lines

### Validation failed

**Error:**
```
Validation failed: Answer too short (35 words)
```

**Solution:**
Add more detail to your answers. Minimum 50 words recommended.

### Template parsing errors

**Error:**
```
ValueError: No question or answer found
```

**Solution:**
Check your template format:
- Each example starts with `### EXAMPLE`
- Question starts with `Q:`
- Answer starts with `A:`
- Blank line between examples

**Correct format:**
```
### EXAMPLE
Q: What is RSI?
A: RSI (Relative Strength Index) is a momentum indicator...
[detailed explanation]

### EXAMPLE
Q: Next question?
A: Next answer...
```

## Training Issues

### CUDA out of memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**

1. **Reduce batch size:**
```python
trainer.configure_training(
    batch_size=1,  # Reduce from 2 or 4
    gradient_accumulation_steps=8  # Increase to maintain effective batch size
)
```

2. **Use gradient checkpointing:**
Already enabled in our pipeline, but you can verify:
```python
model.gradient_checkpointing_enable()
```

3. **Use 4-bit quantization:**
```python
trainer.load_model(use_4bit=True)  # Saves ~75% memory
```

### bitsandbytes not available on Mac

**Error:**
```
ModuleNotFoundError: No module named 'bitsandbytes'
```

**Solution:**
This is expected on Mac. Our code automatically detects this:
```python
# Mac uses
use_4bit=False
optim="adamw_torch"

# Colab/GPU uses  
use_4bit=True
optim="paged_adamw_8bit"
```

If you see this error, the auto-detection failed. Manually set:
```python
config = create_mac_config()
trainer.load_model(use_4bit=False)
```

### Loss not decreasing

**Symptoms:**
```
Step 10: loss=2.456
Step 20: loss=2.443
Step 30: loss=2.441
...
Step 100: loss=2.428  # Barely moving!
```

**Causes & Solutions:**

1. **Learning rate too low:**
```python
trainer.configure_training(
    learning_rate=5e-4  # Increase from default 2e-4
)
```

2. **Not enough data:**
Add more examples to your template (aim for 50+)

3. **Data quality issues:**
Check your examples are well-formatted and varied

4. **Model already knows the content:**
If loss starts very low (< 1.0), the base model already knows this information

### Training crashes immediately

**Error:**
```
ValueError: You should supply an encoding or a list of encodings
```

**Cause:**
Dataset not tokenized properly.

**Solution:**
Ensure `_tokenize_dataset()` is called in `load_dataset()`:
```python
def load_dataset(self, dataset_path: Path) -> 'FineTuner':
    self.dataset = load_from_disk(str(dataset_path))
    self._tokenize_dataset()  # This line is critical!
    return self
```

### Evaluation strategy error

**Error:**
```
TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'evaluation_strategy'
```

**Solution:**
Update to use `eval_strategy` instead:
```python
TrainingArguments(
    eval_strategy="steps",  # Not evaluation_strategy
    ...
)
```

This is already fixed in our code, but if you copied old examples, update them.

## Model Loading Issues

### Model download fails

**Error:**
```
OSError: Can't load model for 'microsoft/Phi-3-mini-4k-instruct'
```

**Solutions:**

1. **Check internet connection**

2. **Use HuggingFace token for gated models:**
```python
from huggingface_hub import login
login(token="your_token_here")
```

3. **Download manually first:**
```bash
huggingface-cli download microsoft/Phi-3-mini-4k-instruct
```

### Out of memory on Mac

**Error:**
```
RuntimeError: MPS backend out of memory
```

**Solutions:**

1. **Reduce model precision:**
```python
# Already using float16, but can try float32
torch_dtype=torch.float32
```

2. **Clear memory:**
```python
import torch
torch.mps.empty_cache()
```

3. **Restart Python:**
Sometimes MPS doesn't release memory properly.

## Inference Issues

### Model generates gibberish

**Symptoms:**
```
Q: What is oversold?
A: ####### asdfk jjjjjjj !!!!
```

**Causes & Solutions:**

1. **Wrong temperature:**
```python
outputs = model.generate(
    temperature=0.7,  # Not too high (> 1.0)
    top_p=0.9,
    ...
)
```

2. **Missing chat template:**
```python
# Always format input
messages = [{"role": "user", "content": question}]
prompt = tokenizer.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=True
)
```

3. **Model not loaded correctly:**
Ensure you're loading the adapter:
```python
model = PeftModel.from_pretrained(base_model, adapter_path)
```

### Model won't stop generating

**Symptoms:**
Model generates thousands of tokens without stopping.

**Solutions:**

1. **Set max_new_tokens:**
```python
outputs = model.generate(
    max_new_tokens=512,  # Limit output length
    ...
)
```

2. **Enable early stopping:**
```python
outputs = model.generate(
    max_new_tokens=512,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    ...
)
```

### Slow inference on Mac

**Expected behavior:**
Mac MPS is slower than CUDA GPUs.

**Optimization tips:**

1. **Use smaller context:**
```python
inputs = tokenizer(prompt, return_tensors="pt", max_length=512)
```

2. **Reduce temperature (fewer samples):**
```python
temperature=0.3  # More deterministic, faster
```

3. **Consider quantization for deployment:**
Use tools like llama.cpp for 4-bit inference on CPU

## TensorBoard Issues

### TensorBoard not showing data

**Check:**
```bash
# Verify logs exist
ls -la models/my-model/runs/

# Try explicit path
tensorboard --logdir models/my-model/runs
```

### Port already in use

**Error:**
```
ERROR: TensorBoard could not bind to port 6006
```

**Solution:**
```bash
# Use different port
tensorboard --logdir models/ --port 6007

# Or kill existing instance
lsof -ti:6006 | xargs kill -9
```

## Performance Issues

### Training too slow

**On Mac:**
Expected. MPS is 3-6x slower than CUDA.

**Optimizations:**
```python
# Reduce logging
logging_steps=50  # Instead of 10

# Fewer evaluation steps
eval_steps=200  # Instead of 100

# Larger batch size (if memory allows)
batch_size=2
gradient_accumulation_steps=4
```

**For faster iteration:**
Use Google Colab for training, test on Mac.

### Memory usage keeps growing

**Cause:**
Gradient accumulation or caching issues.

**Solutions:**

1. **Clear cache periodically:**
```python
import gc
gc.collect()
torch.mps.empty_cache()  # Or torch.cuda.empty_cache()
```

2. **Disable caching during training:**
```python
model.config.use_cache = False  # Already in our code
```

## Dataset Issues

### Dataset format errors

**Error:**
```
KeyError: 'text'
```

**Solution:**
Check dataset was processed correctly:
```python
from datasets import load_from_disk
ds = load_from_disk('data/processed/oversold_stocks_dataset')
print(ds['train'][0].keys())  # Should show ['input_ids', 'labels', 'attention_mask']
```

If 'text' is present, dataset wasn't tokenized. Re-run preparation:
```bash
uv run python scripts/prepare_oversold_data.py
```

### Train/val split issues

**Symptoms:**
```
Validation set too small or empty
```

**Solution:**
Increase your training examples. With < 10 examples, you might get 0 validation samples.

Adjust split ratio:
```python
# In src/data/builder.py
dataset.train_test_split(test_size=0.15, seed=42)  # 15% validation
```

## Debugging Tips

### Enable verbose logging

```python
import logging
logging.basicConfig(level=logging.INFO)
```

### Check intermediate outputs

```python
# After parsing
print(f"Parsed {len(examples)} examples")
print(f"First example: {examples[0]}")

# After tokenization
print(f"Input IDs shape: {dataset['train'][0]['input_ids']}")
print(f"Length: {len(dataset['train'][0]['input_ids'])}")

# During training
trainer.train()  # Automatically shows progress
```

### Profile memory usage

```python
import torch

print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

### Test components independently

```python
# Test data parsing only
from src.data import TemplateParser
parser = TemplateParser(Path("data/raw/oversold_stocks_examples.txt"))
examples = parser.parse()
print(f"Successfully parsed {len(examples)} examples")

# Test model loading only
from src.training import load_model_and_tokenizer
model, tokenizer = load_model_and_tokenizer("microsoft/Phi-3-mini-4k-instruct", use_4bit=False)
print("Model loaded successfully")
```

## Getting Help

If you're still stuck:

1. **Check the logs:**
   - Training logs: `models/*/runs/`
   - Error messages are usually informative

2. **Verify your setup:**
   ```bash
   uv run python test_setup.py
   ```

3. **Search for specific error messages:**
   - HuggingFace forums
   - GitHub issues on transformers/peft
   - Stack Overflow

4. **Create a minimal reproduction:**
   Isolate the issue to the smallest possible code that fails

5. **Check versions:**
   ```bash
   uv pip list | grep -E "torch|transformers|peft"
   ```

## Common Warning Messages (Safe to Ignore)

These warnings don't affect training:

```
`torch_dtype` is deprecated! Use `dtype` instead!
```
Informational only, code works fine.

```
`flash-attention` package not found
```
Optional optimization, not required.

```
'pin_memory' argument is set as true but not supported on MPS
```
Expected on Mac, doesn't hurt performance.

```
You are not running the flash-attention implementation
```
Standard attention works perfectly fine.
