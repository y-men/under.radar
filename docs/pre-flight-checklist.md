# 🚀 Pre-Flight Checklist for Colab Training

Run this before pushing to GitHub and opening Colab!

## 1. Verify Your Local Setup Works

```bash
cd ~/GitHub/financial-ai-assistant

# Test that your training still works locally
uv run python train.py
```

Expected output:
```
💻 Detected Mac - using float16
Loading checkpoint shards: 100%|████████| 2/2 [00:00<00:00]
trainable params: 3,145,728 || all params: 3,824,225,280 || trainable%: 0.0823
Training completed in ~20 seconds
```

## 2. Check Your Training Data Exists

```bash
ls -lh data/raw/oversold_stocks_examples.txt
# Should show your examples file

ls -lh data/processed/oversold_stocks_dataset/
# Should show: dataset_dict.json, train/, test/
```

If missing, regenerate:
```bash
uv run python scripts/prepare_oversold_data.py
```

## 3. Review Your .gitignore

Make sure these are NOT ignored (we need them in GitHub):
```bash
# Check what's being tracked
git status

# Should include:
# - data/raw/*.txt (your examples)
# - src/ (all code)
# - scripts/ (all scripts)
# - notebooks/ (the Colab notebook)
```

Make sure these ARE ignored (don't upload to GitHub):
```bash
# Should be in .gitignore:
.venv/
__pycache__/
*.pyc
models/*/*.safetensors  # Don't upload 7GB models!
.DS_Store
```

## 4. Commit and Push Everything

```bash
# Add all necessary files
git add data/raw/oversold_stocks_examples.txt
git add src/ scripts/ notebooks/
git add train.py pyproject.toml
git add docs/

# Commit
git commit -m "Add Colab training notebook and documentation"

# Push to GitHub
git push origin main
```

## 5. Quick GitHub Check

1. Open your repo: `https://github.com/YOUR_USERNAME/financial-ai-assistant`
2. Verify these files are visible:
   - ✅ `notebooks/train_on_colab.ipynb`
   - ✅ `data/raw/oversold_stocks_examples.txt`
   - ✅ `src/training/` directory
   - ✅ `scripts/prepare_oversold_data.py`
   - ✅ `train.py`

## 6. Make Repo Public (Temporary)

For easy cloning in Colab:

1. Go to Settings → General
2. Scroll to "Danger Zone"
3. Click "Change visibility"
4. Select "Make public"
5. Confirm

**Note:** We'll change this back to private after your Colab experiment!

## 7. Open Google Colab

1. Go to: https://colab.research.google.com
2. Sign in with your Google account
3. Click: **File → Upload notebook**
4. Navigate to and select: `notebooks/train_on_colab.ipynb`

## 8. Enable GPU

In Colab:
1. Click: **Runtime → Change runtime type**
2. Hardware accelerator: **GPU**
3. GPU type: **T4**
4. Click: **Save**

## 9. Update Notebook with Your GitHub Username

In the first code cell, replace:
```python
!git clone https://github.com/YOUR_USERNAME/financial-ai-assistant.git
```

With your actual username:
```python
!git clone https://github.com/yanivmenuhin/financial-ai-assistant.git
```

## 10. Ready to Launch! 🚀

Now you can run the cells sequentially and watch your model train on Colab's GPU!

---

## Quick Troubleshooting

### If train.py fails locally:
```bash
# Check Python version
python --version  # Should be 3.11+

# Reinstall dependencies
uv sync

# Try again
uv run python train.py
```

### If Git push fails:
```bash
# Check remote
git remote -v

# If not set:
git remote add origin https://github.com/YOUR_USERNAME/financial-ai-assistant.git
git push -u origin main
```

### If files are missing from GitHub:
```bash
# Check what's ignored
cat .gitignore

# Force add if needed
git add -f data/raw/oversold_stocks_examples.txt
git commit -m "Add training data"
git push
```

---

## ✅ Checklist Summary

Before opening Colab, confirm:
- [ ] Local training works (`uv run python train.py`)
- [ ] Training data exists in `data/raw/`
- [ ] All code committed and pushed to GitHub
- [ ] Repo is temporarily public
- [ ] Colab notebook uploaded
- [ ] GPU runtime enabled in Colab
- [ ] GitHub username updated in notebook

**Time to complete:** 10-15 minutes

**Then:** Run through the Colab notebook cells and watch the magic happen! ✨
