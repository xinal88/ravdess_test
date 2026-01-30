# 🚀 Google Colab Training Quick Start

## 📋 Prerequisites

1. **Google Colab Pro** account (recommended for GPU access)
2. **RAVDESS dataset** prepared with:
   - Video files (.npy format)
   - Audio files (.wav format)
   - Annotations file (annotations.txt)
3. **Pretrained weights** (optional): EfficientFace_Trained_on_AffectNet7.pth.tar

---

## 🎯 Quick Start (5 Steps)

### Step 1: Upload Files to Google Drive

Create this folder structure in your Google Drive:

```
My Drive/
└── emotion_recognition/
    ├── multimodal-emotion-recognition-ravdess/  (your code)
    ├── ravdess_data/                             (your dataset)
    │   ├── annotations.txt
    │   ├── video/
    │   └── audio/
    └── pretrained/
        └── EfficientFace_Trained_on_AffectNet7.pth.tar
```

### Step 2: Open Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Create a new notebook
3. Change runtime to GPU: `Runtime` → `Change runtime type` → `GPU` → `Save`

### Step 3: Copy Training Code

Copy the entire content from `COLAB_TRAINING_NOTEBOOK.py` into your Colab notebook, splitting it into cells as marked by the `# CELL X:` comments.

### Step 4: Edit Configuration (CELL 1)

```python
# Dataset Configuration
DATASET_URL = "YOUR_DATASET_URL_HERE"  # Not needed if using Google Drive

# Training Configuration
CONFIG = {
    'model': 'multimodalcnn_entropy',  # Use entropy-gated perceiver fusion
    'batch_size': 16,                   # Adjust based on GPU memory
    'n_epochs': 100,
    'learning_rate': 0.001,
    'use_aux_loss': True,               # Enable auxiliary loss
    'aux_loss_weight': 0.3,
    # ... (rest of config)
}
```

### Step 5: Run All Cells

Click `Runtime` → `Run all` and wait for training to complete!

---

## 📊 What Happens During Training

### Automatic Steps:

1. ✅ **Environment Setup** - Installs required packages
2. ✅ **Mount Google Drive** - Access your files
3. ✅ **Load Dataset** - Prepares data loaders
4. ✅ **Create Model** - Initializes entropy-gated perceiver fusion
5. ✅ **Training Loop** - Trains with auxiliary loss
6. ✅ **Validation** - Evaluates after each epoch
7. ✅ **Save Checkpoints** - Saves best model
8. ✅ **Testing** - Tests final model
9. ✅ **Visualization** - Plots training curves

### Output Files:

```
results_entropy_fusion/
├── config.json                    # Training configuration
├── train.log                      # Training metrics
├── val.log                        # Validation metrics
├── test.log                       # Test metrics
├── RAVDESS_multimodalcnn_entropy_15_best.pth  # Best model
├── RAVDESS_multimodalcnn_entropy_15_epochX.pth  # Checkpoints
├── training_curves.png            # Visualization
└── test_results.txt               # Final results
```

---

## 🎓 Training Configuration Guide

### For Quick Testing (Fast)
```python
CONFIG = {
    'batch_size': 32,      # Larger batch
    'n_epochs': 20,        # Fewer epochs
    'num_latents': 4,      # Smaller model
    'num_heads': 4,
    'use_aux_loss': False, # Disable aux loss
}
```

### For Best Performance (Recommended)
```python
CONFIG = {
    'batch_size': 16,      # Balanced
    'n_epochs': 100,       # Full training
    'num_latents': 8,      # Full model
    'num_heads': 8,
    'use_aux_loss': True,  # Enable aux loss
    'aux_loss_weight': 0.3,
}
```

### For Limited GPU Memory
```python
CONFIG = {
    'batch_size': 8,       # Smaller batch
    'num_latents': 4,      # Smaller model
    'num_heads': 4,
    'shared_dim': 256,     # Reduce dimension
}
```

---

## 📈 Expected Training Time

| GPU | Batch Size | Time per Epoch | Total (100 epochs) |
|-----|------------|----------------|-------------------|
| T4 (Colab) | 16 | ~5 min | ~8 hours |
| V100 | 16 | ~2 min | ~3 hours |
| A100 | 16 | ~1 min | ~1.5 hours |

---

## 🔍 Monitoring Training

### In Colab Output:

```
Epoch: [1][0/50]  lr: 0.00100
Time 2.345 (2.345)  Data 0.123 (0.123)
Loss 2.0456 (2.0456)  Main 1.8234  Aux 0.2222
Acc@1 25.000% (25.000%)
```

### Key Metrics:

- **Loss**: Should decrease over time
- **Main**: Main classification loss
- **Aux**: Auxiliary loss from entropy gating
- **Acc@1**: Top-1 accuracy (should increase)

### Good Training Signs:

- ✅ Loss decreases steadily
- ✅ Accuracy increases
- ✅ Validation accuracy follows training
- ✅ No NaN or Inf values

### Warning Signs:

- ⚠️ Loss increases or plateaus early
- ⚠️ Large gap between train/val accuracy (overfitting)
- ⚠️ NaN or Inf values (reduce learning rate)

---

## 🐛 Common Issues & Solutions

### Issue 1: CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```python
CONFIG = {
    'batch_size': 8,      # Reduce from 16
    'num_latents': 4,     # Reduce from 8
    'num_heads': 4,       # Reduce from 8
}
```

### Issue 2: Dataset Not Found

**Error:**
```
FileNotFoundError: annotations.txt not found
```

**Solution:**
1. Check file paths in CELL 3
2. Verify dataset is uploaded to Google Drive
3. Update `annotation_path` in CONFIG

### Issue 3: Slow Training

**Problem:** Training is very slow

**Solution:**
1. Verify GPU is enabled: `Runtime` → `Change runtime type` → `GPU`
2. Reduce `n_threads` to 2-4
3. Use smaller batch size but more epochs

### Issue 4: Model Not Improving

**Problem:** Accuracy stuck at low value

**Solution:**
1. Check if pretrained weights are loaded
2. Reduce learning rate: `learning_rate: 0.0001`
3. Enable auxiliary loss: `use_aux_loss: True`
4. Train for more epochs

---

## 💾 Saving Results

### Automatic Saves:

1. **Every epoch**: Checkpoint saved to `results_entropy_fusion/`
2. **Every 10 epochs**: Checkpoint copied to Google Drive
3. **Best model**: Saved when validation accuracy improves

### Manual Download:

```python
# In Colab, run this cell:
from google.colab import files
files.download('results.zip')
```

### Access from Google Drive:

Results are automatically saved to:
```
/content/drive/MyDrive/emotion_recognition_checkpoints/
```

---

## 📊 Understanding Results

### Training Curves:

The notebook generates `training_curves.png` with 4 plots:

1. **Loss**: Train vs Validation loss
   - Should both decrease
   - Gap indicates overfitting

2. **Accuracy**: Train vs Validation accuracy
   - Should both increase
   - Validation should be close to training

3. **Learning Rate**: LR schedule
   - Shows when LR is reduced
   - Helps understand training dynamics

4. **Auxiliary Loss**: Main vs Aux loss
   - Shows contribution of entropy gating
   - Aux loss should be lower than main

### Final Results:

Check `test_results.txt`:
```
Test Loss: 0.4523
Test Accuracy: 87.34%
Best Validation Accuracy: 89.12%
```

---

## 🎯 Next Steps After Training

### 1. Analyze Results
- Compare with baseline models
- Check confusion matrix
- Analyze per-class accuracy

### 2. Fine-tune
- Adjust learning rate
- Try different aux_loss_weight
- Experiment with num_latents

### 3. Deploy
- Export best model
- Create inference script
- Test on new data

---

## 📚 Additional Resources

- **Full Documentation**: See `INTEGRATION_GUIDE.md`
- **Architecture Details**: See `ARCHITECTURE_DIAGRAM.md`
- **Troubleshooting**: See `FINAL_CHECKLIST.md`

---

## ✅ Checklist

Before starting training:

- [ ] Google Colab Pro account with GPU
- [ ] Dataset uploaded to Google Drive
- [ ] Code files uploaded
- [ ] Pretrained weights available (optional)
- [ ] Configuration edited in CELL 1
- [ ] GPU runtime selected in Colab

During training:

- [ ] Monitor loss and accuracy
- [ ] Check for errors in output
- [ ] Verify checkpoints are saving
- [ ] Watch GPU memory usage

After training:

- [ ] Download results.zip
- [ ] Check test accuracy
- [ ] Review training curves
- [ ] Save best model to Drive

---

## 🎉 You're Ready!

Open Google Colab, paste the code, edit the configuration, and start training!

**Estimated time to start training: 10 minutes**

Good luck! 🚀
