# ⚡ Colab Training - Quick Reference Card

## 🎯 The Experiment Goal

Test if your fine-tuning pipeline works on Google Colab's GPU and compare performance vs your Mac M1.

## 📋 30-Second Setup

```bash
# On your Mac:
cd ~/GitHub/financial-ai-assistant
git add .
git commit -m "Ready for Colab"
git push

# In browser:
# 1. Open https://colab.research.google.com
# 2. Upload notebooks/train_on_colab.ipynb
# 3. Runtime → Change runtime → GPU (T4)
# 4. Run all cells!
```

## 🔍 What to Expect

| Metric           | Mac M1  | Colab T4        |
| ---------------- | ------- | --------------- |
| **First run**    | 20s     | 5-10 min        |
| **Why?**         | Cached  | Downloads model |
| **Memory**       | 8GB     | 16GB VRAM       |
| **Quantization** | float16 | 4-bit available |
| **Final loss**   | ~1.59   | ~1.59 (same!)   |

## 📊 Success Indicators

**Cell 2: GPU Check**

```
✅ CUDA available: True
✅ GPU: Tesla T4
✅ VRAM: 15.36 GB
```

**Cell 6: Training**

```
✅ trainable params: 3,145,728 || all params: 3,824,225,280
✅ trainable%: 0.0823
✅ Training loss: 2.5 → 1.59
✅ {'epoch': 3.0, 'train_loss': 1.59}
```

## ⚠️ Common Warnings (Ignore These)

```
torch_dtype is deprecated         → Harmless API warning
flash-attention not found          → Optional optimization
pin_memory not supported           → Expected on Colab
```

## ❌ Real Errors (Fix These)

**"CUDA available: False"**
→ Fix: Runtime → Change runtime type → GPU

**"No module named 'src'"**
→ Fix: Make sure your code is on GitHub and cloned

**"OutOfMemoryError"**
→ Fix: Use 4-bit quantization: `use_4bit=True`

## 🎓 Quick Experiments

Once training works, try:

```python
# Experiment 1: Quantization
.load_model(use_4bit=True)   # vs False

# Experiment 2: LoRA rank
.add_lora(r=8)   # vs r=16 vs r=32

# Experiment 3: Batch size
batch_size=1     # vs 2 vs 4
```

## 📥 Download Your Model

```python
# In Colab, last cell:
!zip -r trained_model.zip models/
from google.colab import files
files.download('trained_model.zip')

# On Mac:
unzip ~/Downloads/trained_model.zip -d ~/GitHub/financial-ai-assistant/
```

## 🔄 After Colab

```bash
# Test your Colab-trained model locally
cd ~/GitHub/financial-ai-assistant
uv run python scripts/evaluate.py  # Coming next!
```

## 💡 Pro Tips

1. **Keep browser tab active** - Colab disconnects if idle
2. **Save checkpoints** - Training can be interrupted
3. **Use Colab Pro** ($10/mo) - For longer sessions
4. **Don't upload large models** - Clone from HuggingFace directly
5. **Free tier limits** - ~12 hours/day of GPU usage

## 🎯 Next Steps

After successful Colab training:

1. ✅ Download model
2. ✅ Test locally
3. ✅ Compare Mac vs Colab results
4. ✅ Move to Module 5: Evaluation & Inference

---

**Estimated time:** 30-45 minutes first run, then 5-10 minutes per subsequent run.

**You'll know it worked when:** Model downloads successfully and loss decreased to ~1.59!
