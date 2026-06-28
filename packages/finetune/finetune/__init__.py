"""Fine-tuning pipeline for the Under.Radar system.

This package provides tools for fine-tuning LLMs using LoRA and PEFT.
Currently focused on Phi-3 models for financial domain adaptation.
"""

__version__ = "0.1.0"

# Export training utilities
from .training import (
    FineTuner,
    create_colab_config,
    create_mac_config,
    create_quick_test_config,
    load_model_and_tokenizer,
    CleanProgressCallback,
    JSONMetricsCallback
)

# Export dataset utilities
from .datasets import (
    TemplateParser,
    TrainingExample,
    DatasetBuilder,
    prepare_dataset
)

__all__ = [
    # Training
    'FineTuner',
    'create_colab_config',
    'create_mac_config',
    'create_quick_test_config',
    'load_model_and_tokenizer',
    'CleanProgressCallback',
    'JSONMetricsCallback',
    # Datasets
    'TemplateParser',
    'TrainingExample',
    'DatasetBuilder',
    'prepare_dataset'
]
