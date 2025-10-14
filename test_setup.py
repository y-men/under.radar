# test_setup.py
"""
Quick test to verify your Mac ML environment is ready.
"""
import torch
import transformers
from rich.console import Console
from rich.table import Table
import platform


def test_environment():
    """Test ML environment setup."""
    console = Console()
    console.print("[bold cyan]\nEnvironment Check[/bold cyan]")
    
    # Determine device
    if torch.backends.mps.is_available():
        device = "mps"
        device_status = "Apple Silicon GPU (MPS)"
    elif torch.cuda.is_available():
        device = "cuda"
        device_status = "NVIDIA GPU (CUDA)"
    else:
        device = "cpu"
        device_status = "CPU (slower but works!)"
    
    # Quick tensor test
    try:
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        z = torch.matmul(x, y)
        tensor_test = f"Success on {device}"
    except Exception as e:
        tensor_test = f"Error: {e}"
    
    # Build the table
    table = Table(show_header=False)
    table.add_column(style="cyan", no_wrap=True)
    table.add_column(style="green")
    
    table.add_row("OS", f"{platform.system()} {platform.release()}")
    table.add_row("Machine", platform.machine())
    table.add_row("Python", platform.python_version())
    table.add_row("PyTorch", torch.__version__)
    table.add_row("Device", device_status)
    table.add_row("Tensor Test", tensor_test)
    table.add_row("Transformers", transformers.__version__)
    
    console.print(table)
    console.print("[bold green]Ready for fine-tuning![/bold green]\n")

if __name__ == "__main__":
    test_environment()