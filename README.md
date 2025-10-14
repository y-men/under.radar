# 🎯 Under.Radar

Advanced AI system for comprehensive market analysis using fine-tuned LLMs with Phi-3-mini and LoRA.

## Quick Start

```bash
# Setup environment
uv sync

# Prepare your training data
uv run python scripts/prepare_oversold_data.py

# Train the model
uv run python scripts/train.py

# Test your model
uv run python scripts/test_model.py
```

## Project Overview

This project demonstrates modern LLM fine-tuning practices:
- **Modular data pipeline** with simple template system
- **LoRA fine-tuning** for efficient training (0.08% of parameters)
- **Fluent builder pattern** for clean, readable training code
- **Auto-detection** of environment (Mac/Colab/GPU)
- **Production-ready** structure with proper separation of concerns

## Architecture

```
under.radar/
├── data/
│   ├── raw/                    # Template files you edit
│   │   └── oversold_stocks_examples.txt
│   └── processed/              # Generated datasets
│       └── oversold_stocks_dataset/
├── src/
│   ├── data/                   # Data preparation pipeline
│   │   ├── parser.py          # Template parsing
│   │   ├── builder.py         # HuggingFace dataset creation
│   │   └── prepare_data.py    # Main entry point
│   └── training/              # Training pipeline
│       ├── model_loader.py    # Model & tokenizer loading
│       └── trainer.py         # Fluent training interface
├── scripts/                   # Executable scripts
│   ├── prepare_oversold_data.py
│   └── train.py
├── models/                    # Trained model outputs
└── docs/                      # Additional documentation
```

## Documentation

- [Quick Reference](docs/quick-reference.md) - Common commands and workflows
- [Architecture Decisions](docs/architecture-decisions.md) - Why we built it this way
- [Key Concepts Explained](docs/key-concepts.md) - Deep dives into LoRA, PEFT, chat templates
- [Training Guide](docs/training-guide.md) - Detailed training instructions
- [Troubleshooting](docs/troubleshooting.md) - Common issues and solutions

## Adding Training Data

Edit `data/raw/oversold_stocks_examples.txt`:

```
### EXAMPLE
Q: What does oversold mean in trading?
A: Oversold refers to a condition where a stock's price has declined 
significantly and may be trading below its intrinsic value...
[your detailed answer here]

### EXAMPLE
Q: [your next question]
A: [your answer]
```

Then regenerate:
```bash
uv run python scripts/prepare_oversold_data.py
```

## Training

```python
# Simple training with defaults
from src.training import FineTuner
from pathlib import Path

trainer = FineTuner()
trainer.load_model()
trainer.load_dataset(Path("data/processed/oversold_stocks_dataset"))
trainer.add_lora(r=16, lora_alpha=32)
trainer.configure_training(
    output_dir=Path("models/my-model"),
    num_epochs=3
)
trainer.build()
trainer.train()
trainer.save()
```

## Monitoring

```bash
# Start TensorBoard
tensorboard --logdir models/

# Open browser
open http://localhost:6006
```

## Environment Setup

Activate virtual environment:
```bash
source .venv/bin/activate
```

Or use uv commands directly:
```bash
uv run python scripts/train.py
uv run jupyter lab
```

## Technical Notes

### Why LoRA?

Traditional fine-tuning updates all 3.8B parameters. LoRA adds small adapter matrices that only train 0.08% of parameters:

```
Original Model (Frozen ❄️):
┌─────────────────────────────┐
│   Transformer Layer 1       │
│   ┌──────────────────┐      │
│   │  Attention       │      │
│   │  - Q, K, V, O    │      │  
│   └──────────────────┘      │
│   ┌──────────────────┐      │
│   │  Feed Forward    │      │
│   └──────────────────┘      │
└─────────────────────────────┘
           ↓
With LoRA (Adapters 🔥):
┌─────────────────────────────┐
│   Transformer Layer 1       │
│   ┌──────────────────┐      │
│   │  Attention ❄️    │ + 🔥 │ ← LoRA adapters added here!
│   │  - Q+ΔQ, K+ΔK... │      │
│   └──────────────────┘      │
│   ┌──────────────────┐      │
│   │  Feed Forward ❄️ │      │  ← No adapters here
│   └──────────────────┘      │
└─────────────────────────────┘
```

Benefits:
- Trains in minutes instead of days
- 20MB adapter file instead of 7GB full model
- Works on free Colab GPU
- No catastrophic forgetting of base knowledge

### Chat Templates

Each model has a specific conversational format:

```python
# Phi-3
<|user|>content<|end|><|assistant|>content<|end|>

# Llama 3
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
content<|eot_id|><|start_header_id|>assistant<|end_header_id|>
content<|eot_id|>

# Mistral
[INST] content [/INST] content
```

Using the wrong format dramatically hurts performance. Our pipeline automatically applies the correct template for Phi-3.

## Results

Training on Mac M1 (MPS):
- 3 epochs in ~20 seconds
- Training loss: 2.5 → 1.59
- Final model: ~8MB adapter file
- 0.08% parameters trained

## License

MIT

## Acknowledgments

Built with:
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT](https://github.com/huggingface/peft)
- [Microsoft Phi-3](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
