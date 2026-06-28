# 🚀 Google Colab Setup Guide

Complete guide for training your Financial AI Assistant on Google Colab's free GPU.

## Overview

This guide walks you through training your Phi-3 model with LoRA on Google Colab's T4 GPU. You'll learn how to set up the environment, troubleshoot issues, and compare performance with your Mac M1.

## Prerequisites

- GitHub account
- Google account (for Colab)
- Your financial-ai-assistant project ready locally
- Training data prepared (`data/raw/oversold_stocks_examples.txt`)

## Why Train on Colab?

**Advantages:**

- Free T4 GPU (16GB VRAM)
- No local resource usage
- Can train while your Mac does other work
- Test 4-bit quantization (not available on Mac)
- Validate pipeline portability

**When Colab Shines:**

- Larger models (>7B parameters)
- More training data (>1000 examples)
- Longer training runs (>1 hour)
- Experimenting with quantization

## Step-by-Step Setup

### 1. Prepare Your Local Repository

Make sure everything works locally first:

```bash
cd ~/GitHub/financial-ai-assistant

# Test training locally
uv run python train.py

# Should see:
# 💻 Detected Mac - using float16
# trainable params: 3,145,728 || trainable%: 0.0823
# Training completes in ~20 seconds
```

### 2. Commit and Push to GitHub

```bash
# Stage all your files
git add .

# Commit
git commit -m "Add Colab training support"

# Push to GitHub
git push origin main
```

**Critical files to include:**

- `data/raw/oversold_stocks_examples.txt`
- `src/training/` (all training code)
- `src/datasets/` (data preparation)
- `scripts/prepare_oversold_data.py`
- `train.py`
- `notebooks/train_on_colab.ipynb`
- `pyproject.toml`

### 3. Make Repository Public (Temporarily)

For easy cloning in Colab:

1. Go to your GitHub repository
2. Click **Settings**
3. Scroll to **Danger Zone**
4. Click **Change repository visibility**
5. Select **Make public**
6. Confirm the action

**Note:** You can make it private again after testing!

### 4. Open Google Colab

1. Visit: https://colab.research.google.com
2. Sign in with your Google account
3. Click: **File → Upload notebook**
4. Select: `notebooks/train_on_colab.ipynb` from your local machine

### 5. Configure GPU Runtime

**Critical step!**

1. In Colab, click: **Runtime → Change runtime type**
2. Set **Hardware accelerator** to: **GPU**
3. Set **GPU type** to: **T4** (free tier)
4. Click **Save**

### 6. Update GitHub Username

In the first code cell of the notebook, update:

```python
# Change this:
!git clone https://github.com/YOUR_USERNAME/financial-ai-assistant.git

# To your actual username:
!git clone https://github.com/yanivmenuhin/financial-ai-assistant.git
```

### 7. Run the Notebook

Execute cells sequentially:

1. **Cell 1:** Clone repository (~10 seconds)
2. **Cell 2:** Check GPU availability (~5 seconds)
3. **Cell 3:** Install dependencies (~2 minutes)
4. **Cell 4:** Prepare dataset (~10 seconds)
5. **Cell 5:** Check configuration (~5 seconds)
6. **Cell 6:** Train model (~5-10 minutes)
7. **Cell 7:** Download model (~30 seconds)

## Expected Results

### GPU Check (Cell 2)

You should see:

```
CUDA available: True
GPU: Tesla T4
VRAM: 15.36 GB
```

If you see `CUDA available: False`:

- Go to Runtime → Change runtime type
- Ensure GPU is selected
- Restart the runtime

### Configuration (Cell 5)

```
🚀 Using Colab GPU configuration:
  use_4bit: True
  num_epochs: 3
  batch_size: 2
  gradient_accumulation_steps: 4
```

### Training (Cell 6)

```
🚀 Detected Colab GPU - using 4-bit quantization
Loading checkpoint shards: 100%|████████████| 2/2
trainable params: 3,145,728 || all params: 3,824,225,280
trainable%: 0.0823

{'loss': 2.5, 'learning_rate': 0.0002, 'epoch': 1.0}
{'loss': 1.8, 'learning_rate': 0.00015, 'epoch': 2.0}
{'loss': 1.59, 'learning_rate': 0.0001, 'epoch': 3.0}

Training complete!
```

## Performance Comparison

### Mac M1 vs Colab T4

| Metric           | Mac M1 (MPS) | Colab T4 (GPU) |
| ---------------- | ------------ | -------------- |
| **First run**    | ~20 seconds  | ~5-10 minutes* |
| **Subsequent**   | ~20 seconds  | ~2-3 minutes*  |
| **Memory**       | 8GB unified  | 16GB VRAM      |
| **Quantization** | float16      | 4-bit          |
| **Model loaded** | ~7.5GB       | ~2GB (4-bit)   |
| **Final loss**   | 1.59         | 1.59           |
| **Quality**      | Identical    | Identical      |

*First run is slower due to model download (~7GB from HuggingFace)

### Why Colab Seems Slower

The paradox explained:

**Mac M1 advantages:**

- Model already cached locally
- No download overhead
- Unified memory architecture
- Warm start (everything ready)
- Optimized for small datasets

**Colab overhead:**

- Downloads model from HuggingFace (~7GB)
- Cold VM startup
- Network latency
- Library installation

**Colab advantages:**

- More VRAM (16GB vs 8GB)
- Better for larger models
- 4-bit quantization support
- Free compute
- Can run overnight

## Troubleshooting

### Common Warnings (Safe to Ignore)

```
torch_dtype is deprecated!
```

→ Minor API change, doesn't affect training

```
flash-attention package not found
```

→ Optional optimization, not required

```
pin_memory not supported on MPS
```

→ Expected, MPS doesn't support this feature

### Real Errors & Solutions

#### "CUDA available: False"

**Problem:** No GPU detected

**Solution:**

1. Runtime → Change runtime type
2. Hardware accelerator → GPU
3. GPU type → T4
4. Save and restart runtime

#### "No module named 'src'"

**Problem:** Code not found after cloning

**Solutions:**

1. Check GitHub username in clone command
2. Verify repository is public
3. Check files exist in GitHub repo
4. Re-run clone cell

#### "OutOfMemoryError"

**Problem:** Batch size too large for GPU

**Solution:**
Edit configuration in training code:

```python
config['batch_size'] = 1  # Reduce from 2
config['gradient_accumulation_steps'] = 8  # Increase
```

#### "Connection timeout" or "Rate limit exceeded"

**Problem:** HuggingFace download issues

**Solution:**

- Wait a few minutes and retry
- Colab's network can be flaky
- Just re-run the cell

#### Colab Disconnects Mid-Training

**Problem:** Browser tab idle too long

**Solutions:**

- Keep tab active
- Use browser extension to prevent sleep
- Upgrade to Colab Pro ($10/month)
- Enable GPU runtime before starting

## Downloading Your Model

After training completes, Cell 7 will:

1. Zip your trained model
2. Download automatically to your Mac
3. File: `trained_model.zip` (~8MB)

On your Mac:

```bash
cd ~/GitHub/financial-ai-assistant

# Unzip the model
unzip ~/Downloads/trained_model.zip

# Verify it worked
ls -lh models/oversold-phi3-lora/final_model/
# Should see: adapter_model.safetensors, adapter_config.json
```

## Experiments to Try

Once basic training works, try these experiments:

### Experiment 1: Compare Quantization

Train twice with different quantization:

```python
# Run 1: 4-bit (default on Colab)
.load_model(use_4bit=True)

# Run 2: 16-bit (like Mac)
.load_model(use_4bit=False)
```

**Compare:**

- Memory usage
- Training speed
- Final loss
- Inference quality

### Experiment 2: LoRA Rank Comparison

```python
# Small adapter (faster, less capacity)
.add_lora(r=8, lora_alpha=16)

# Current (balanced)
.add_lora(r=16, lora_alpha=32)

# Large adapter (slower, more capacity)
.add_lora(r=32, lora_alpha=64)
```

**Track:**

- Training time
- Adapter file size
- Final performance

### Experiment 3: Batch Size Impact

```python
batch_sizes = [1, 2, 4, 8]
```

**Measure:**

- Training time per epoch
- Memory usage
- Training stability

## Best Practices

### During Training

1. **Monitor loss** - Should decrease steadily
2. **Watch memory** - Should not hit limits
3. **Keep tab active** - Prevent disconnection
4. **Save checkpoints** - For long training runs

### After Training

1. **Download immediately** - Don't lose your work
2. **Test locally** - Verify model works
3. **Compare results** - Mac vs Colab
4. **Document findings** - For future reference

## Colab Limitations

**Free Tier:**

- ~12 hours GPU per day
- Sessions timeout after idle
- Can be interrupted during peak times
- Lower priority than paid users

**Colab Pro ($10/month):**

- Longer sessions (24+ hours)
- Faster GPUs (T4, A100)
- Higher priority
- More memory

## Next Steps

After successful Colab training:

1. **Download model** (already done!)

2. **Test locally:**
   
   ```bash
   uv run python scripts/evaluate.py
   ```

3. **Compare performance** - Mac vs Colab training

4. **Proceed to Module 5** - Evaluation & Inference

5. **Scale up data** - Add more training examples

## Tips for Success

1. **Start simple** - Run the notebook as-is first
2. **Save often** - Download models after each run
3. **Experiment gradually** - Change one thing at a time
4. **Document results** - Keep track of what works
5. **Use wisely** - Respect the free tier limits

## Resources

- **Colab FAQ:** https://research.google.com/colaboratory/faq.html
- **Colab Notebooks:** https://colab.research.google.com/notebooks/
- **HuggingFace Docs:** https://huggingface.co/docs
- **PEFT Documentation:** https://huggingface.co/docs/peft

## Getting Help

If you run into issues:

1. **Check this guide** - Most issues are covered
2. **Check error messages** - They're usually helpful
3. **Search Colab forums** - Common issues well-documented
4. **Check HuggingFace forums** - For model-specific issues

## Success Metrics

You'll know it worked when:

- ✅ Training completes without errors
- ✅ Loss decreases from ~2.5 to ~1.6
- ✅ Model zip downloads successfully (~8MB)
- ✅ You can unzip and use it on your Mac
- ✅ Results match your Mac training quality

## Conclusion

Congratulations! You've successfully trained your model on Google Colab. This validates that your pipeline is portable and can run anywhere - a critical step toward production deployment.

**What you've learned:**

- Cloud-based training workflows
- GPU vs CPU/MPS differences
- 4-bit quantization in practice
- Handling model downloads and uploads
- Troubleshooting remote training

**Next:** Move on to Module 5 (Evaluation & Inference) to test and measure your model's performance!
