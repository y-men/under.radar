# finetune

Model fine-tuning and experimentation package for the Under.Radar system.

This package provides:
- LoRA-based fine-tuning for LLMs (currently Phi-3)
- Fluent training API via `FineTuner` class
- Data preparation pipeline for custom datasets
- Auto-detection of training environment (Mac MPS / CUDA / CPU)

## Quick Start

```python
from pathlib import Path
from finetune.training import FineTuner

trainer = (
    FineTuner()
    .load_model()
    .load_dataset(Path("data/processed/domain_dataset"))
    .add_lora(r=16, lora_alpha=32)
    .configure_training(
        output_dir=Path("models/my-model"),
        num_epochs=3
    )
    .build()
    .train()
    .save()
)
```

## Features

- **Efficient LoRA Training**: Train only 0.08% of model parameters
- **Builder Pattern API**: Clean, readable training configuration
- **Environment Auto-detection**: Automatically uses MPS on Mac, CUDA on GPU servers
- **Template-based Data**: Simple text format for training examples
- **TensorBoard Integration**: Monitor training progress in real-time

## Documentation

See the main workspace documentation:
- `docs/training-guide.md` - Detailed training instructions
- `docs/quick-reference.md` - Common commands and workflows
- `docs/key-concepts.md` - Deep dive into LoRA, PEFT, and chat templates
