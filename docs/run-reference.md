# run reference

Quick reference for running the current Under.Radar training pipeline.

## prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) installed
- (Optional) `wandb`, `HF_TOKEN`, etc. configured in a local `.env` if you use external services

## initial setup

```bash
# From your workspace root
cd ~/github/under.radar

# Install dependencies for the workspace (finetune + rag packages)
uv sync
```

This will create/refresh the local `.venv` and install the `finetune` training package plus the `rag` skeleton package.

## core training workflow

The main scripts live at the repo root and delegate into `src/`:

### 1. prepare data

Generate a processed HuggingFace dataset from your raw templates:

```bash
uv run python scripts/prepare_oversold_data.py
```

- Input: `data/raw/oversold_stocks_examples.txt`
- Output: `data/processed/oversold_stocks_dataset/`

### 2. train a model

Run the default fine-tuning loop (LoRA on Phi-3):

```bash
uv run python scripts/train.py
```

- Uses `src/training` under the hood
- Writes checkpoints and final adapters into `models/<run-name>/`

### 3. evaluate / smoke-test

```bash
uv run python scripts/test_model.py
```

This will load the base model + your adapters and run a simple inference pass to verify everything is wired correctly.

### 4. monitor training

```bash
# In a separate terminal
cd ~/github/under.radar
tensorboard --logdir models/
```

Then open `http://localhost:6006` in your browser.

## notebooks

For interactive experimentation:

```bash
cd ~/github/under.radar
uv run jupyter lab
```

Inside notebooks you can import and use the fluent training API, for example:

```python
from pathlib import Path
from src.training import FineTuner

trainer = (
    FineTuner()
    .load_model()
    .load_dataset(Path("data/processed/oversold_stocks_dataset"))
)
```

## uv workspace notes

- The workspace root is **`under-radar`** (minimal workspace configuration).
- The `packages/finetune` directory defines the `finetune` package for model training.
- The `packages/rag` directory defines the `rag` package, which is currently a stub and will eventually host RAG / retrieval logic.
- You can work with the workspace as a whole via:

```bash
# Install / update everything
uv sync

# Add a dependency to the finetune package
cd packages/finetune
uv add <package-name>

# Add a dependency to the rag package
cd packages/rag
uv add <package-name>
```

For more detail, see:

- `docs/quick-reference.md` – deeper training commands & examples
- `docs/training-guide.md` – step‑by‑step explanation of the training pipeline
- `docs/troubleshooting.md` – common issues and fixes

