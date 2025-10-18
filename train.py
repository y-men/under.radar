# train.py

import sys
import os
from pathlib import Path
from dotenv import load_dotenv
from pyfiglet import Figlet


sys.path.insert(0, str(Path(__file__).parent))

# Configure tqdm defaults globally before importing libraries that use tqdm
try:
    import tqdm as _tqdm_mod
    from tqdm import auto as _tqdm_auto
    from tqdm.std import tqdm as _StdTqdm

    class _PatchedTqdm(_StdTqdm):
        # Apply default styling only when caller doesn't provide values
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("desc", "Training")
            kwargs.setdefault("unit", "step")
            kwargs.setdefault("ncols", 80)
            kwargs.setdefault("bar_format", '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
            kwargs.setdefault("ascii", " ▪▪")
            super().__init__(*args, **kwargs)

    # Replace tqdm class references with our subclass while preserving type
    _tqdm_mod.tqdm = _PatchedTqdm  # type: ignore[attr-defined]
    _tqdm_auto.tqdm = _PatchedTqdm  # type: ignore[attr-defined]
    # Also patch std module to catch direct imports
    import tqdm.std as _tqdm_std
    _tqdm_std.tqdm = _PatchedTqdm  # type: ignore[attr-defined]
except Exception:
    pass

import torch

from src.training import FineTuner, create_colab_config, create_mac_config

# Load environment variables
load_dotenv()


# Print the ASCII art banner when service starts
def print_startup_banner() -> None:
    figlet = Figlet(font="small")
    print(figlet.renderText("under.radar"))


def main():
    # Load config from .env
    dataset_name = os.getenv("DATASET_NAME", "domain")
    model_name = os.getenv("MODEL_NAME", "phi3")
    model_id = os.getenv("MODEL_ID", "microsoft/Phi-3-mini-4k-instruct")
    
    num_epochs = int(os.getenv("NUM_EPOCHS", "3"))
    batch_size = int(os.getenv("BATCH_SIZE", "2"))
    gradient_accumulation_steps = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))
    learning_rate = float(os.getenv("LEARNING_RATE", "0.0002"))
    lora_r = int(os.getenv("LORA_R", "16"))
    lora_alpha = int(os.getenv("LORA_ALPHA", "32"))
    
    # Build paths
    dataset_path = Path(f"data/processed/{dataset_name}_dataset")
    output_dir = Path(f"models/{dataset_name}-{model_name}-lora")
    
    # Verify dataset exists
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}\n"
            f"Make sure DATASET_NAME in .env matches your dataset folder name.\n"
            f"Expected: data/processed/{dataset_name}_dataset"
        )

    # Auto-detect environment: Colab (CUDA) or Mac (MPS/CPU)
    if torch.cuda.is_available():
        config = create_colab_config()
        print("Detected Colab GPU - using 4-bit quantization")
    else:
        config = create_mac_config()
        print("Detected Mac - using float16")
    
    print_startup_banner()
    print(f"\nTraining Configuration:")
    print(f"  Dataset: {dataset_name}")
    print(f"  Model: {model_name} ({model_id})")
    print(f"  Output: {output_dir}")
    print(f"  Epochs: {num_epochs}, Batch: {batch_size}, LR: {learning_rate}\n")
    
    (FineTuner()
        .load_model(model_id=model_id, use_4bit=config['use_4bit'])
        .load_dataset(dataset_path)
        .add_lora(r=lora_r, lora_alpha=lora_alpha)
        .configure_training(
            output_dir=output_dir,
            num_epochs=num_epochs,
            batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate
        )
        .build()
        .train()
        .save()
    )


if __name__ == "__main__":
    main()
