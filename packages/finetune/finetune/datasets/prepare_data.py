# src/data/prepare_data.py

from pathlib import Path
from typing import Optional, List
import json

from .parser import TemplateParser, TrainingExample
from .builder import DatasetBuilder

def prepare_dataset(
    data_folder: Path,
    output_path: Path,
    model_id: str = "microsoft/Phi-3-mini-4k-instruct",
    source_name: str = "domain",
    test_split: float = 0.15,
    seed: int = 42
) -> dict:
    
    # Find all files starting with data_ in the folder
    data_folder = Path(data_folder)
    data_files = sorted(data_folder.glob("data_*.md"))
    
    if not data_files:
        raise ValueError(f"No files starting with 'data_' found in {data_folder}")
    
    print(f"Found {len(data_files)} data files:")
    for f in data_files:
        print(f"  - {f.name}")
    
    # Parse all files and collect examples
    all_examples: List[TrainingExample] = []
    all_validations = {}
    skipped_files = []
    
    for data_file in data_files:
        file_source = f"{source_name}_{data_file.stem}"
        parser = TemplateParser(data_file, source_name=file_source)
        examples = parser.parse()
        
        # Skip empty files
        if not examples:
            print(f"  Skipped {data_file.name} (empty or no valid examples)")
            skipped_files.append(data_file.name)
            continue
        
        validation = parser.validate()
        all_validations[data_file.name] = validation
        
        if not validation['valid']:
            print(f"WARNING: {data_file.name} has validation issues: {validation['issues']}")
        
        all_examples.extend(examples)
        print(f"  Parsed {len(examples)} examples from {data_file.name}")
    
    if not all_examples:
        raise ValueError("No examples parsed from any file")
    
    # Build dataset from all examples
    builder = DatasetBuilder(test_split=test_split, seed=seed)
    builder.build_from_examples(all_examples)
    builder.apply_chat_template(model_id)
    
    saved_path = builder.save(output_path)
    stats = builder.get_stats()
    
    metadata = {
        'data_folder': str(data_folder),
        'data_files': [f.name for f in data_files],
        'output_path': str(saved_path),
        'model_id': model_id,
        'total_examples': len(all_examples),
        'validations': all_validations,
        'stats': stats
    }
    
    # metadata_path = output_path.parent / f"{output_path.name}_metadata.json"
    # with open(metadata_path, 'w') as f:
    #     json.dump(metadata, f, indent=2)
    print("\n" + "="*60)
    print("DATASET PREPARATION COMPLETE")
    print("="*60)
    print(json.dumps(metadata, indent=2))
    return metadata
# --------------------------------------------    
if __name__ == "__main__":
    prepare_dataset(
        data_folder=Path("data/raw"),
        output_path=Path("data/processed/domain_dataset"),
        model_id="microsoft/Phi-3-mini-4k-instruct",
        source_name="domain_examples",
        test_split=0.15,
        seed=42
    )
    