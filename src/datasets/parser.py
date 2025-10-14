# src/data/parser.py
# (stays exactly the same - no model_id needed)

from dataclasses import dataclass
from typing import List
from pathlib import Path
import json

@dataclass
class TrainingExample:
    instruction: str
    input: str
    output: str
    source: str
    word_count: int = 0
    
    def __post_init__(self):
        self.word_count = len(self.output.split())
    
    def to_dict(self) -> dict:
        return {
            'instruction': self.instruction,
            'input': self.input,
            'output': self.output,
            'source': self.source
        }

class TemplateParser:
    
    def __init__(self, template_path: Path, source_name: str = "domain"):
        self.template_path = template_path
        self.source_name = source_name
        self.examples: List[TrainingExample] = []
    
    def parse(self) -> List[TrainingExample]:
        if not self.template_path.exists():
            raise FileNotFoundError(f"Template file not found: {self.template_path}")
        
        with open(self.template_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        examples_raw = content.split('### EXAMPLE')
        
        for example_text in examples_raw:
            if not example_text.strip() or example_text.strip().startswith('#'):
                continue
            
            lines = example_text.strip().split('\n')
            question = None
            answer_lines = []
            in_answer = False
            
            for line in lines:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                
                if line.startswith('Q:'):
                    question = line[2:].strip()
                elif line.startswith('A:'):
                    in_answer = True
                    answer_lines.append(line[2:].strip())
                elif in_answer:
                    answer_lines.append(line)
            
            if question and answer_lines:
                answer = '\n'.join(answer_lines).strip()
                self.examples.append(TrainingExample(
                    instruction=question,
                    input='',
                    output=answer,
                    source=self.source_name
                ))
        
        return self.examples
    
    def get_examples(self) -> List[TrainingExample]:
        if not self.examples:
            self.parse()
        return self.examples
    
    def validate(self) -> dict:
        if not self.examples:
            return {
                'valid': False,
                'total_examples': 0,
                'issues': ['No examples parsed'],
                'warnings': []
            }
        
        issues = []
        warnings = []
        
        for i, ex in enumerate(self.examples, 1):
            if ex.word_count < 50:
                issues.append(f"Example {i}: Answer too short ({ex.word_count} words)")
            elif ex.word_count < 100:
                warnings.append(f"Example {i}: Consider more detail ({ex.word_count} words)")
            
            if ex.word_count > 800:
                warnings.append(f"Example {i}: Very long answer ({ex.word_count} words)")
            
            if not ex.instruction.strip().endswith('?'):
                warnings.append(f"Example {i}: Question should end with '?'")
        
        return {
            'valid': len(issues) == 0,
            'total_examples': len(self.examples),
            'issues': issues,
            'warnings': warnings,
            'avg_word_count': sum(ex.word_count for ex in self.examples) / len(self.examples) if self.examples else 0
        }

if __name__ == "__main__":
    parser = TemplateParser(Path("/Users/yanivmenuhin/GitHub/financial-ai-assistant/data/raw/oversold_stocks_examples.md"), source_name="domain")
    examples = parser.parse()
    validation = parser.validate()
    print(json.dumps(validation, indent=2))