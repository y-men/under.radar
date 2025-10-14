# Quick Reference

Common commands and workflows for daily use.

## Setup

```bash
# First time setup
cd ~/GitHub/financial-ai-assistant
uv sync

# Activate environment
source .venv/bin/activate

# Or run commands directly with uv
uv run python scripts/train.py
```

## Adding Training Examples

1. Edit your template file:
```bash
code data/raw/oversold_stocks_examples.txt
```

2. Add examples in this format:
```
### EXAMPLE
Q: Your question here?
A: Your detailed answer with examples, context, and explanations.
Make sure to include relevant numbers, formulas, and real-world examples.
```

3. Regenerate dataset:
```bash
uv run python scripts/prepare_oversold_data.py
```

## Training

### Basic Training
```bash
uv run python scripts/train.py
```

### Monitor Training
```bash
# In another terminal
tensorboard --logdir models/
# Open http://localhost:6006
```

### Custom Training
```python
from src.training import FineTuner
from pathlib import Path

trainer = FineTuner()
trainer.load_model(use_4bit=False)  # Mac
trainer.load_dataset(Path("data/processed/oversold_stocks_dataset"))
trainer.add_lora(r=32, lora_alpha=64)  # More capacity
trainer.configure_training(
    output_dir=Path("models/custom-model"),
    num_epochs=5,
    learning_rate=1e-4
)
trainer.build()
trainer.train()
trainer.save()
```

## Testing Your Model

```bash
uv run python scripts/test_model.py
```

Or programmatically:
```python
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load fine-tuned model
base_model_id = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = Path("models/my-model/final_model")

tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model = PeftModel.from_pretrained(base_model, str(adapter_path))

# Generate response
messages = [{"role": "user", "content": "What does oversold mean?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## Common Workflows

### Iterative Development

```bash
# 1. Add more examples
code data/raw/oversold_stocks_examples.txt

# 2. Regenerate dataset
uv run python scripts/prepare_oversold_data.py

# 3. Train
uv run python scripts/train.py

# 4. Test
uv run python scripts/test_model.py

# 5. Monitor in TensorBoard
tensorboard --logdir models/
```

### Comparing Different Configurations

```bash
# Train with different settings
uv run python -c "
from src.training import FineTuner
from pathlib import Path

# Experiment 1: Low rank
FineTuner().load_model().load_dataset(Path('data/processed/oversold_stocks_dataset')).add_lora(r=8).configure_training(output_dir=Path('models/exp-r8')).build().train().save()

# Experiment 2: High rank
FineTuner().load_model().load_dataset(Path('data/processed/oversold_stocks_dataset')).add_lora(r=32).configure_training(output_dir=Path('models/exp-r32')).build().train().save()
"

# Compare in TensorBoard
tensorboard --logdir models/
```

## File Locations

### Input Files (You Edit)
- `data/raw/oversold_stocks_examples.txt` - Your training examples

### Generated Files (Auto-created)
- `data/processed/oversold_stocks_dataset/` - Processed dataset
- `models/*/final_model/` - Trained adapter weights
- `models/*/runs/` - TensorBoard logs

### Code
- `src/data/` - Data preparation pipeline
- `src/training/` - Training pipeline
- `scripts/` - Executable scripts

## Useful Commands

### Check dataset stats
```bash
uv run python -c "
from datasets import load_from_disk
ds = load_from_disk('data/processed/oversold_stocks_dataset')
print(f'Train: {len(ds[\"train\"])} examples')
print(f'Val: {len(ds[\"validation\"])} examples')
print(f'Sample: {ds[\"train\"][0][\"text\"][:200]}...')
"
```

### View model info
```bash
uv run python -c "
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('microsoft/Phi-3-mini-4k-instruct')
print(f'Parameters: {model.num_parameters() / 1e9:.2f}B')
"
```

### Clean up old checkpoints
```bash
# Keep only final models, remove intermediate checkpoints
rm -rf models/*/checkpoint-*
```

## Environment Variables

Optional configuration via `.env` file:

```bash
# .env
WANDB_API_KEY=your_key_here
HF_TOKEN=your_token_here
MODEL_ID=microsoft/Phi-3-mini-4k-instruct
```

Load in scripts:
```python
from dotenv import load_dotenv
load_dotenv()
```

## Jupyter Notebooks

```bash
# Start Jupyter
uv run jupyter lab

# Notebooks auto-reload modules
%load_ext autoreload
%autoreload 2

from src.training import FineTuner
from pathlib import Path
```

## Troubleshooting Quick Fixes

### "Module not found"
```bash
uv sync  # Reinstall dependencies
```

### "CUDA out of memory"
```python
# Reduce batch size
trainer.configure_training(batch_size=1, gradient_accumulation_steps=16)
```

### "Tokenizer has no pad_token"
Already handled automatically in our code, but if you see this:
```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

### Training loss not decreasing
- Check your examples are formatted correctly
- Try lower learning rate: `learning_rate=1e-5`
- Increase training epochs: `num_epochs=5`
- Check TensorBoard for issues

## Performance Benchmarks

### Mac M1 (MPS)
- Small dataset (3 train examples): ~20 seconds
- Medium dataset (50 examples): ~10 minutes
- Large dataset (200 examples): ~45 minutes

### Google Colab T4
- Small dataset: ~5 seconds
- Medium dataset: ~2 minutes
- Large dataset: ~10 minutes

### Memory Usage
- Base model (float16): ~7GB
- Base model (4-bit): ~2GB
- LoRA adapters: ~20MB
- Training peak: +2-4GB

## Next Steps

1. Add more examples → Better model
2. Experiment with LoRA rank → Find optimal capacity
3. Try longer context → `max_seq_length=4096`
4. Deploy for inference → Create API endpoint
5. Evaluate systematically → Build test suite
