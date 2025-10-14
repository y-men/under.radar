# Training Output Guide

## Overview

The training system now includes clean, formatted console output with real-time progress tracking and JSON metrics export.

## Features

### 1. Clean Progress Display
- No emoji/icon clutter
- Real-time progress updates
- Time estimates (elapsed & ETA)
- Loss tracking at each logging step

### 2. Intermediate Updates
Yes! The system logs progress at regular intervals (configurable via `logging_steps`):
- Default: Every 10 steps
- For long training: Set `logging_steps=1` for more frequent updates
- Shows: step number, loss, learning rate, elapsed time, ETA

### 3. JSON Metrics Export
All training metrics are automatically saved to `training_metrics.json` in your output directory:
```json
{
  "training_history": [
    {"step": 1, "epoch": 0.5, "loss": 2.34, "learning_rate": 0.0002},
    {"step": 2, "epoch": 1.0, "loss": 1.89, ...}
  ],
  "final_metrics": {...},
  "total_steps": 6,
  "total_epochs": 3.0
}
```

## Usage

### Default (Clean Output)
```python
trainer.configure_training(
    output_dir=Path("models/my-model"),
    num_epochs=3,
    logging_steps=10  # Log every 10 steps
)
```

### Disable Clean Output (Use Default HuggingFace)
```python
trainer.configure_training(
    output_dir=Path("models/my-model"),
    clean_output=False  # Reverts to default tqdm progress bars
)
```

### More Frequent Updates (For Long Training)
```python
trainer.configure_training(
    output_dir=Path("models/my-model"),
    num_epochs=10,
    logging_steps=1,  # Log every step
    eval_steps=50,    # Evaluate every 50 steps
    save_steps=100    # Save checkpoint every 100 steps
)
```

## Example Output

```
======================================================================
TRAINING STARTED
======================================================================
Start Time: 2025-10-03 12:15:30
Total Steps: 100
Epochs: 3
Batch Size: 2
Learning Rate: 0.0002
======================================================================

Step 10/100 (10.0%)
  Loss: 2.3456
  Learning Rate: 2.00e-04
  Elapsed: 0:00:45
  ETA: 0:06:45

Step 20/100 (20.0%)
  Loss: 1.8923
  Learning Rate: 1.95e-04
  Elapsed: 0:01:30
  ETA: 0:06:00

----------------------------------------------------------------------
EVALUATION RESULTS
----------------------------------------------------------------------
  eval_loss: 1.7234
  eval_runtime: 2.3456
  eval_samples_per_second: 4.56
----------------------------------------------------------------------

...

======================================================================
TRAINING COMPLETE
======================================================================
End Time: 2025-10-03 12:23:15
Total Duration: 0:07:45
Total Steps: 100
======================================================================

Metrics saved to: models/my-model/training_metrics.json
```

## Custom Callbacks

You can also use the callbacks directly for more control:

```python
from src.training import CleanProgressCallback, JSONMetricsCallback

# Custom configuration
custom_callback = CleanProgressCallback()
metrics_callback = JSONMetricsCallback(output_file="my_metrics.json")

# Add to trainer manually
trainer.callbacks = [custom_callback, metrics_callback]
```

## Benefits

1. **Readability**: Clean, structured output without visual clutter
2. **Monitoring**: Real-time progress for long-running training
3. **Analysis**: JSON export for post-training analysis
4. **Debugging**: Clear visibility into loss progression
5. **Time Management**: ETA helps plan your workflow
