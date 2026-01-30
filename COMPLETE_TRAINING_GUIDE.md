# 🎓 Complete Training Guide: From Data to Results

## 📋 Table of Contents

1. [Overview](#overview)
2. [Data Preparation](#data-preparation)
3. [Google Colab Setup](#google-colab-setup)
4. [Training](#training)
5. [Monitoring & Results](#monitoring--results)
6. [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This guide covers everything you need to train the **Entropy-Gated Perceiver Fusion** model on Google Colab Pro.

### What You'll Get:

- ✅ Trained emotion recognition model
- ✅ Training/validation curves
- ✅ Test accuracy results
- ✅ Saved checkpoints
- ✅ Visualization plots

### Time Required:

- **Setup**: 15-30 minutes
- **Training**: 6-10 hours (100 epochs on T4 GPU)
- **Total**: ~10 hours

---

## 📊 Data Preparation

### Step 1: Check Your Data Format

Your dataset should have:

```
ravdess_preprocessing/
├── annotations.txt          # Required
├── video/                   # Required
│   ├── *.npy files
└── audio/                   # Required
    └── *.wav files
```

### Step 2: Verify Annotations Format

Open `annotations.txt` and check format:

```
video/file1.npy;audio/file1.wav;1;training
video/file2.npy;audio/file2.wav;2;validation
video/file3.npy;audio/file3.wav;3;testing
```

**Format:** `video_path;audio_path;label;split`

### Step 3: Upload to Google Drive

Create folder structure:

```
My Drive/
└── emotion_recognition/
    ├── code/                    # Your code files
    ├── data/                    # Your dataset
    │   └── ravdess_preprocessing/
    └── pretrained/              # Optional
        └── EfficientFace_Trained_on_AffectNet7.pth.tar
```

**Upload methods:**
- Drag & drop to Google Drive web interface
- Use Google Drive desktop app
- Use `rclone` for large datasets

---

## 💻 Google Colab Setup

### Step 1: Create New Notebook

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click `New notebook`
3. Rename to `Emotion_Recognition_Training.ipynb`

### Step 2: Set GPU Runtime

1. Click `Runtime` → `Change runtime type`
2. Select `GPU` (T4, V100, or A100)
3. Click `Save`

### Step 3: Verify GPU

Run this cell:

```python
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

Expected output:
```
GPU: Tesla T4
Memory: 15.0 GB
```

---

## 🚀 Training

### Quick Start (Copy-Paste Method)

1. **Open** `COLAB_TRAINING_NOTEBOOK.py`
2. **Copy** all content
3. **Split** into cells at `# CELL X:` markers
4. **Edit** CELL 1 configuration
5. **Run** all cells

### Configuration (CELL 1)

```python
# ============================================================================
# EDIT THIS SECTION
# ============================================================================

CONFIG = {
    # Model
    'model': 'multimodalcnn_entropy',
    'num_segments': 8,
    'num_latents': 8,
    'num_heads': 8,
    'shared_dim': 512,
    
    # Training
    'batch_size': 16,          # ← Adjust for your GPU
    'n_epochs': 100,           # ← Adjust for time
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    
    # Auxiliary loss
    'use_aux_loss': True,      # ← Enable for better performance
    'aux_loss_weight': 0.3,
    
    # Paths (update these!)
    'annotation_path': '/content/drive/MyDrive/emotion_recognition/data/ravdess_preprocessing/annotations.txt',
    'pretrain_path': '/content/drive/MyDrive/emotion_recognition/pretrained/EfficientFace_Trained_on_AffectNet7.pth.tar',
    'result_path': '/content/drive/MyDrive/emotion_recognition/results',
}
```

### Mount Google Drive (CELL 3)

```python
from google.colab import drive
drive.mount('/content/drive')

# Navigate to your code directory
%cd /content/drive/MyDrive/emotion_recognition/code
```

### Install Dependencies (CELL 2)

```python
!pip install librosa -q
!pip install scikit-learn -q
```

### Start Training (CELL 11)

Just run the cell! Training will start automatically.

---

## 📈 Monitoring & Results

### During Training

Watch for these outputs:

```
Epoch: [1][0/50]  lr: 0.00100
Time 2.345 (2.345)  Data 0.123 (0.123)
Loss 2.0456 (2.0456)  Main 1.8234  Aux 0.2222
Acc@1 25.000% (25.000%)

Validating...
Validation Loss: 1.8234
Validation Acc@1: 32.45%
✓ New best model saved! Accuracy: 32.45%
```

### Key Metrics to Watch:

| Metric | Good Sign | Bad Sign |
|--------|-----------|----------|
| **Loss** | Decreasing | Increasing or NaN |
| **Accuracy** | Increasing | Stuck at low value |
| **Val Loss** | Close to train loss | Much higher (overfitting) |
| **Learning Rate** | Decreasing gradually | Not changing |

### Training Curves (CELL 13)

After training, you'll see 4 plots:

1. **Loss Plot**: Train vs Val loss
2. **Accuracy Plot**: Train vs Val accuracy
3. **Learning Rate**: LR schedule
4. **Auxiliary Loss**: Main vs Aux loss

### Final Results

Check `test_results.txt`:

```
Test Loss: 0.4523
Test Accuracy: 87.34%
Best Validation Accuracy: 89.12%
```

### Download Results

```python
# Run this cell to download
!zip -r results.zip results_entropy_fusion
from google.colab import files
files.download('results.zip')
```

---

## 🐛 Troubleshooting

### Issue 1: CUDA Out of Memory

**Symptoms:**
```
RuntimeError: CUDA out of memory. Tried to allocate X GB
```

**Solutions:**

1. **Reduce batch size:**
```python
CONFIG = {
    'batch_size': 8,  # Reduce from 16
}
```

2. **Reduce model size:**
```python
CONFIG = {
    'num_latents': 4,   # Reduce from 8
    'num_heads': 4,     # Reduce from 8
    'shared_dim': 256,  # Reduce from 512
}
```

3. **Clear GPU memory:**
```python
import torch
torch.cuda.empty_cache()
```

### Issue 2: Dataset Not Found

**Symptoms:**
```
FileNotFoundError: annotations.txt not found
```

**Solutions:**

1. **Check path:**
```python
import os
print(os.path.exists('/content/drive/MyDrive/emotion_recognition/data/ravdess_preprocessing/annotations.txt'))
```

2. **Update CONFIG:**
```python
CONFIG = {
    'annotation_path': 'YOUR_CORRECT_PATH/annotations.txt',
}
```

3. **Verify Drive is mounted:**
```python
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
```

### Issue 3: Training Too Slow

**Symptoms:**
- Each epoch takes > 10 minutes
- GPU utilization < 50%

**Solutions:**

1. **Verify GPU is enabled:**
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

2. **Reduce data loading threads:**
```python
CONFIG = {
    'n_threads': 2,  # Reduce from 4
}
```

3. **Use smaller batch size:**
```python
CONFIG = {
    'batch_size': 8,  # Smaller batch = faster iteration
}
```

### Issue 4: Model Not Improving

**Symptoms:**
- Accuracy stuck at ~12.5% (random guessing for 8 classes)
- Loss not decreasing

**Solutions:**

1. **Check pretrained weights:**
```python
import os
print(os.path.exists(CONFIG['pretrain_path']))
```

2. **Reduce learning rate:**
```python
CONFIG = {
    'learning_rate': 0.0001,  # Reduce from 0.001
}
```

3. **Enable auxiliary loss:**
```python
CONFIG = {
    'use_aux_loss': True,
    'aux_loss_weight': 0.3,
}
```

4. **Train longer:**
```python
CONFIG = {
    'n_epochs': 150,  # Increase from 100
}
```

### Issue 5: Colab Disconnects

**Symptoms:**
- Training stops after a few hours
- "Reconnecting..." message

**Solutions:**

1. **Use Colab Pro** (longer runtime)

2. **Keep browser tab active**

3. **Auto-save to Drive:**
```python
# Already included in training loop
# Saves every 10 epochs to Drive
```

4. **Resume from checkpoint:**
```python
CONFIG = {
    'resume_path': '/path/to/checkpoint.pth',
    'begin_epoch': 50,  # Resume from epoch 50
}
```

### Issue 6: NaN Loss

**Symptoms:**
```
Loss: nan
```

**Solutions:**

1. **Reduce learning rate:**
```python
CONFIG = {
    'learning_rate': 0.0001,  # Much lower
}
```

2. **Add gradient clipping:**
```python
# In training loop, after loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

3. **Check data:**
```python
# Verify no NaN in data
for audio, video, target in train_loader:
    print(torch.isnan(audio).any(), torch.isnan(video).any())
    break
```

---

## 📊 Expected Performance

### Baseline Performance:

| Metric | Expected Value |
|--------|---------------|
| **Training Accuracy** | 85-95% |
| **Validation Accuracy** | 80-90% |
| **Test Accuracy** | 75-90% |
| **Training Time** | 6-10 hours (100 epochs) |

### With Entropy Gating:

| Configuration | Test Accuracy |
|--------------|---------------|
| Without aux loss | 75-85% |
| With aux loss (0.3) | 80-90% |
| With aux loss (0.5) | 78-88% |

### GPU Performance:

| GPU | Batch Size | Time/Epoch | Total (100 epochs) |
|-----|------------|------------|-------------------|
| T4 | 16 | ~5 min | ~8 hours |
| T4 | 8 | ~3 min | ~5 hours |
| V100 | 16 | ~2 min | ~3 hours |
| A100 | 16 | ~1 min | ~1.5 hours |

---

## ✅ Success Checklist

### Before Training:

- [ ] Dataset uploaded to Google Drive
- [ ] Annotations file verified
- [ ] Code files uploaded
- [ ] GPU runtime selected
- [ ] Configuration edited
- [ ] Paths updated in CONFIG

### During Training:

- [ ] Loss is decreasing
- [ ] Accuracy is increasing
- [ ] No error messages
- [ ] Checkpoints are saving
- [ ] GPU memory usage is stable

### After Training:

- [ ] Test accuracy > 75%
- [ ] Training curves look good
- [ ] Best model saved
- [ ] Results downloaded
- [ ] Checkpoints backed up to Drive

---

## 🎯 Quick Reference

### Start Training:
```python
# 1. Edit CONFIG in CELL 1
# 2. Run all cells
# 3. Wait for training to complete
```

### Monitor Progress:
```python
# Watch output for:
# - Loss decreasing
# - Accuracy increasing
# - "New best model saved" messages
```

### Download Results:
```python
!zip -r results.zip results_entropy_fusion
from google.colab import files
files.download('results.zip')
```

### Resume Training:
```python
CONFIG = {
    'resume_path': '/path/to/checkpoint.pth',
    'begin_epoch': 50,
}
```

---

## 📚 Additional Resources

- **Quick Start**: `COLAB_QUICK_START.md`
- **Data Preprocessing**: `DATA_PREPROCESSING_GUIDE.md`
- **Architecture Details**: `ARCHITECTURE_DIAGRAM.md`
- **Integration Guide**: `INTEGRATION_GUIDE.md`
- **Troubleshooting**: `FINAL_CHECKLIST.md`

---

## 🎉 You're Ready to Train!

Follow these steps:

1. ✅ Prepare your data
2. ✅ Upload to Google Drive
3. ✅ Open Google Colab
4. ✅ Copy training code
5. ✅ Edit configuration
6. ✅ Run all cells
7. ✅ Wait for results

**Estimated time to start training: 15-30 minutes**

Good luck! 🚀
