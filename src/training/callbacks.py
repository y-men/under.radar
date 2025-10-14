# src/training/callbacks.py

from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
from datetime import datetime, timedelta
from tqdm import tqdm
import json

class CleanProgressCallback(TrainerCallback):
    
    def __init__(self, show_step_progress: bool = True):
        self.start_time = None
        self.last_log_time = None
        self.show_step_progress = show_step_progress
        self.pbar = None
        
    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self.start_time = datetime.now()
        print("\n" + "="*70)
        print("TRAINING STARTED")
        print("="*70)
        print(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Steps: {state.max_steps}")
        print(f"Epochs: {args.num_train_epochs}")
        print(f"Batch Size: {args.per_device_train_batch_size}")
        print(f"Learning Rate: {args.learning_rate}")
        print("="*70 + "\n")
        
        # Initialize tqdm progress bar
        if self.show_step_progress:
            self.pbar = tqdm(
                total=state.max_steps,
                desc="Training",
                unit="step",
                ncols=80,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                ascii=" ▪▪"
            )
    
    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.show_step_progress or self.pbar is None:
            return
        
        # Update tqdm progress bar
        self.pbar.update(1)
    
    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None:
            return
        
        # Filter out unwanted logs
        if 'loss' not in logs and 'eval_loss' not in logs:
            return
        
        current_time = datetime.now()
        elapsed = current_time - self.start_time
        
        # Calculate progress
        progress = (state.global_step / state.max_steps) * 100 if state.max_steps > 0 else 0
        
        # Estimate time remaining
        if state.global_step > 0:
            avg_time_per_step = elapsed.total_seconds() / state.global_step
            remaining_steps = state.max_steps - state.global_step
            eta_seconds = avg_time_per_step * remaining_steps
            eta = timedelta(seconds=int(eta_seconds))
        else:
            eta = "calculating..."
        
        # Temporarily close progress bar for clean logging
        if self.show_step_progress and self.pbar:
            self.pbar.clear()
        
        # Format output
        print(f"\nStep {state.global_step}/{state.max_steps} ({progress:.1f}%)")
        
        if 'loss' in logs:
            print(f"  Loss: {logs.get('loss'):.4f}")
        
        if 'eval_loss' in logs:
            print(f"  Eval Loss: {logs.get('eval_loss'):.4f}")
        
        if 'learning_rate' in logs:
            print(f"  Learning Rate: {logs.get('learning_rate'):.2e}")
        
        print(f"  Elapsed: {str(elapsed).split('.')[0]}")
        print(f"  ETA: {eta if isinstance(eta, str) else str(eta).split('.')[0]}")
    
    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        if metrics is None:
            return
        
        print("\n" + "-"*70)
        print("EVALUATION RESULTS")
        print("-"*70)
        
        # Format metrics nicely
        formatted_metrics = {
            k: f"{v:.4f}" if isinstance(v, float) else v 
            for k, v in metrics.items()
        }
        
        for key, value in formatted_metrics.items():
            print(f"  {key}: {value}")
        print("-"*70 + "\n")
    
    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        end_time = datetime.now()
        total_time = end_time - self.start_time
        
        # Close progress bar
        if self.show_step_progress and self.pbar:
            self.pbar.close()
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE")
        print("="*70)
        print(f"End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Duration: {str(total_time).split('.')[0]}")
        print(f"Total Steps: {state.global_step}")
        print("="*70 + "\n")


class JSONMetricsCallback(TrainerCallback):
    """Saves clean JSON metrics at the end of training"""
    
    def __init__(self, output_file: str = "training_metrics.json"):
        self.output_file = output_file
        self.metrics_history = []
    
    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs:
            self.metrics_history.append({
                'step': state.global_step,
                'epoch': state.epoch,
                **logs
            })
    
    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        output_path = args.output_dir + "/" + self.output_file
        
        metrics_data = {
            'training_history': self.metrics_history,
            'final_metrics': self.metrics_history[-1] if self.metrics_history else {},
            'total_steps': state.global_step,
            'total_epochs': state.epoch
        }
        
        # Save metrics to file
        with open(output_path, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        # Write metrics to console as formatted json
        print("\n" + "="*70)
        print("TRAINING METRICS")
        print("="*70)
        print(json.dumps(metrics_data, indent=2))
        print("="*70)
        print(f"\nMetrics saved to: {output_path}")
