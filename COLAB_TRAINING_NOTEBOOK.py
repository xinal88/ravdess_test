# ============================================================================
# Google Colab Training Notebook for Entropy-Gated Perceiver Fusion
# ============================================================================
# Copy this entire file into a Google Colab notebook cell by cell
# ============================================================================

# ============================================================================
# CELL 1: Configuration Block - EDIT THIS
# ============================================================================

# Dataset Configuration
DATASET_URL = "YOUR_DATASET_URL_HERE"  # ← PASTE YOUR DATASET LINK HERE
# Example: "https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing"
# Or: "https://www.kaggle.com/datasets/YOUR_DATASET"

# Training Configuration
CONFIG = {
    # Model settings
    'model': 'multimodalcnn_entropy',  # Use the new entropy-gated perceiver fusion
    'n_classes': 8,
    'num_segments': 8,
    'num_latents': 8,
    'num_heads': 8,
    'shared_dim': 512,
    'dropout': 0.1,
    
    # Training settings
    'batch_size': 16,  # Adjust based on GPU memory
    'n_epochs': 100,
    'learning_rate': 0.001,  # Lower LR for new fusion module
    'weight_decay': 1e-4,
    'momentum': 0.9,
    
    # Data settings
    'sample_size': 224,
    'sample_duration': 15,
    'n_threads': 4,
    
    # Paths
    'annotation_path': 'ravdess_preprocessing/annotations.txt',
    'pretrain_path': 'EfficientFace_Trained_on_AffectNet7.pth.tar',
    'result_path': 'results_entropy_fusion',
    
    # Auxiliary loss (for entropy gating)
    'use_aux_loss': True,
    'aux_loss_weight': 0.3,
}

print("✓ Configuration loaded")
print(f"Model: {CONFIG['model']}")
print(f"Batch size: {CONFIG['batch_size']}")
print(f"Epochs: {CONFIG['n_epochs']}")


# ============================================================================
# CELL 2: Setup Environment
# ============================================================================

# Check GPU
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Install required packages
!pip install librosa -q
!pip install scikit-learn -q

print("✓ Environment setup complete")


# ============================================================================
# CELL 3: Clone Repository and Download Dataset
# ============================================================================

import os
from google.colab import drive

# Mount Google Drive (optional, for saving results)
drive.mount('/content/drive')

# Clone your repository (or upload files)
# Option 1: Clone from GitHub
# !git clone https://github.com/YOUR_USERNAME/multimodal-emotion-recognition-ravdess.git
# %cd multimodal-emotion-recognition-ravdess

# Option 2: If files are already uploaded, just navigate
# %cd /content/multimodal-emotion-recognition-ravdess

# Download dataset
# This depends on your dataset source. Examples:

# From Google Drive:
# !gdown --id YOUR_FILE_ID -O dataset.zip

# From Kaggle:
# !pip install kaggle -q
# !kaggle datasets download -d YOUR_DATASET
# !unzip dataset.zip -d data/

# From direct URL:
# !wget DATASET_URL -O dataset.zip
# !unzip dataset.zip -d data/

print("✓ Repository and dataset ready")


# ============================================================================
# CELL 4: Verify Data Structure
# ============================================================================

# Check if data is properly structured
import os

# Expected structure:
# ravdess_preprocessing/
#   ├── annotations.txt
#   ├── video_files/
#   └── audio_files/

if os.path.exists('ravdess_preprocessing/annotations.txt'):
    print("✓ Annotations file found")
    with open('ravdess_preprocessing/annotations.txt', 'r') as f:
        lines = f.readlines()
        print(f"  Total samples: {len(lines)}")
        print(f"  First sample: {lines[0].strip()}")
else:
    print("✗ Annotations file not found!")
    print("  Please ensure your dataset is properly extracted")

# Check pretrained weights
if os.path.exists(CONFIG['pretrain_path']):
    print(f"✓ Pretrained weights found: {CONFIG['pretrain_path']}")
else:
    print(f"⚠ Pretrained weights not found: {CONFIG['pretrain_path']}")
    print("  Model will train from scratch")


# ============================================================================
# CELL 5: Import Libraries and Model
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import json
import time
from pathlib import Path

# Import your modules
from opts import parse_opts
from model import generate_model
import transforms
from dataset import get_training_set, get_validation_set, get_test_set
from utils import Logger, save_checkpoint, AverageMeter, calculate_accuracy
from train import train_epoch
from validation import val_epoch

print("✓ All modules imported successfully")


# ============================================================================
# CELL 6: Create Custom Training Function with Auxiliary Loss
# ============================================================================

def train_epoch_with_aux_loss(epoch, data_loader, model, criterion, optimizer, opt,
                               epoch_logger, batch_logger, aux_weight=0.3):
    """
    Training function that supports auxiliary loss for entropy gating.
    """
    print(f'Training epoch {epoch}')
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_main = AverageMeter()
    losses_aux = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
        
    end_time = time.time()
    
    for i, (audio_inputs, visual_inputs, targets) in enumerate(data_loader):
        data_time.update(time.time() - end_time)

        targets = targets.to(opt.device)
        
        # Reshape visual inputs
        visual_inputs = visual_inputs.permute(0,2,1,3,4)
        visual_inputs = visual_inputs.reshape(
            visual_inputs.shape[0]*visual_inputs.shape[1],
            visual_inputs.shape[2],
            visual_inputs.shape[3],
            visual_inputs.shape[4]
        )
        
        audio_inputs = audio_inputs.to(opt.device)
        visual_inputs = visual_inputs.to(opt.device)

        # Forward pass with auxiliary outputs
        if hasattr(model, 'module'):
            # DataParallel case
            outputs = model.module(audio_inputs, visual_inputs, return_aux=True)
        else:
            outputs = model(audio_inputs, visual_inputs, return_aux=True)
        
        # Handle outputs
        if isinstance(outputs, tuple) and len(outputs) == 3:
            logits, aux_logits_a, aux_logits_v = outputs
            
            # Main loss
            loss_main = criterion(logits, targets)
            
            # Auxiliary losses
            loss_aux_a = criterion(aux_logits_a, targets)
            loss_aux_v = criterion(aux_logits_v, targets)
            
            # Combined loss
            loss = loss_main + aux_weight * (loss_aux_a + loss_aux_v)
            
            losses_main.update(loss_main.item(), audio_inputs.size(0))
            losses_aux.update((loss_aux_a.item() + loss_aux_v.item()) / 2, audio_inputs.size(0))
        else:
            # No auxiliary loss
            logits = outputs
            loss = criterion(logits, targets)
            loss_main = loss

        losses.update(loss.item(), audio_inputs.size(0))
        prec1, prec5 = calculate_accuracy(logits.data, targets.data, topk=(1,5))
        top1.update(prec1, audio_inputs.size(0))
        top5.update(prec5, audio_inputs.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end_time)
        end_time = time.time()

        if i % 10 == 0:
            print(f'Epoch: [{epoch}][{i}/{len(data_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Main {losses_main.val:.4f}\t'
                  f'Aux {losses_aux.val:.4f}\t'
                  f'Acc@1 {top1.val:.3f}% ({top1.avg:.3f}%)')

    epoch_logger.log({
        'epoch': epoch,
        'loss': losses.avg,
        'loss_main': losses_main.avg,
        'loss_aux': losses_aux.avg,
        'prec1': top1.avg,
        'prec5': top5.avg,
        'lr': optimizer.param_groups[0]['lr']
    })

print("✓ Custom training function defined")


# ============================================================================
# CELL 7: Setup Training
# ============================================================================

# Create options object
class Options:
    def __init__(self, config):
        for key, value in config.items():
            setattr(self, key, value)
        
        # Set device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Set additional required attributes
        self.arch = f'{self.model}'
        self.store_name = f'RAVDESS_{self.model}_{self.sample_duration}'
        self.dataset = 'RAVDESS'
        self.video_norm_value = 255
        self.manual_seed = 1
        self.no_train = False
        self.no_val = False
        self.test = True
        self.test_subset = 'test'
        self.begin_epoch = 1
        self.resume_path = ''
        self.lr_patience = 10
        self.dampening = 0.9
        self.lr_steps = [40, 55, 65, 70, 200, 250]
        self.mask = 'softhard'
        self.fusion = 'ia'
        self.num_fusion_blocks = 2

opt = Options(CONFIG)

# Create result directory
os.makedirs(opt.result_path, exist_ok=True)

# Save configuration
with open(os.path.join(opt.result_path, 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print("✓ Training setup complete")
print(f"Device: {opt.device}")
print(f"Results will be saved to: {opt.result_path}")


# ============================================================================
# CELL 8: Create Model
# ============================================================================

# Set random seed
torch.manual_seed(opt.manual_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(opt.manual_seed)

# Generate model
print("Creating model...")
model, parameters = generate_model(opt)

# Print model info
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"✓ Model created: {opt.model}")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")

# Move to device
if opt.device == 'cuda':
    model = model.cuda()
    model = nn.DataParallel(model)
    print(f"  Using {torch.cuda.device_count()} GPU(s)")


# ============================================================================
# CELL 9: Setup Data Loaders
# ============================================================================

print("Setting up data loaders...")

# Training data
video_transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotate(),
    transforms.ToTensor(opt.video_norm_value)
])

training_data = get_training_set(opt, spatial_transform=video_transform_train)

train_loader = torch.utils.data.DataLoader(
    training_data,
    batch_size=opt.batch_size,
    shuffle=True,
    num_workers=opt.n_threads,
    pin_memory=True
)

print(f"✓ Training set: {len(training_data)} samples")
print(f"  Batches per epoch: {len(train_loader)}")

# Validation data
video_transform_val = transforms.Compose([
    transforms.ToTensor(opt.video_norm_value)
])

validation_data = get_validation_set(opt, spatial_transform=video_transform_val)

val_loader = torch.utils.data.DataLoader(
    validation_data,
    batch_size=opt.batch_size,
    shuffle=False,
    num_workers=opt.n_threads,
    pin_memory=True
)

print(f"✓ Validation set: {len(validation_data)} samples")

# Test data
test_data = get_test_set(opt, spatial_transform=video_transform_val)

test_loader = torch.utils.data.DataLoader(
    test_data,
    batch_size=opt.batch_size,
    shuffle=False,
    num_workers=opt.n_threads,
    pin_memory=True
)

print(f"✓ Test set: {len(test_data)} samples")


# ============================================================================
# CELL 10: Setup Training Components
# ============================================================================

# Loss function
criterion = nn.CrossEntropyLoss()
criterion = criterion.to(opt.device)

# Optimizer
optimizer = optim.AdamW(  # Using AdamW instead of SGD for better performance
    parameters,
    lr=opt.learning_rate,
    weight_decay=opt.weight_decay
)

# Learning rate scheduler
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', patience=opt.lr_patience, factor=0.5, verbose=True
)

# Loggers
train_logger = Logger(
    os.path.join(opt.result_path, 'train.log'),
    ['epoch', 'loss', 'loss_main', 'loss_aux', 'prec1', 'prec5', 'lr']
)

train_batch_logger = Logger(
    os.path.join(opt.result_path, 'train_batch.log'),
    ['epoch', 'batch', 'iter', 'loss', 'prec1', 'prec5', 'lr']
)

val_logger = Logger(
    os.path.join(opt.result_path, 'val.log'),
    ['epoch', 'loss', 'prec1', 'prec5']
)

test_logger = Logger(
    os.path.join(opt.result_path, 'test.log'),
    ['epoch', 'loss', 'prec1', 'prec5']
)

print("✓ Training components ready")
print(f"Optimizer: AdamW")
print(f"Learning rate: {opt.learning_rate}")
print(f"Scheduler: ReduceLROnPlateau")


# ============================================================================
# CELL 11: Training Loop
# ============================================================================

print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70 + "\n")

best_prec1 = 0
best_loss = 1e10
training_start_time = time.time()

for epoch in range(opt.begin_epoch, opt.n_epochs + 1):
    epoch_start_time = time.time()
    
    print(f"\n{'='*70}")
    print(f"Epoch {epoch}/{opt.n_epochs}")
    print(f"{'='*70}")
    
    # Training
    if CONFIG['use_aux_loss']:
        train_epoch_with_aux_loss(
            epoch, train_loader, model, criterion, optimizer, opt,
            train_logger, train_batch_logger, aux_weight=CONFIG['aux_loss_weight']
        )
    else:
        train_epoch(
            epoch, train_loader, model, criterion, optimizer, opt,
            train_logger, train_batch_logger
        )
    
    # Validation
    print("\nValidating...")
    validation_loss, prec1 = val_epoch(
        epoch, val_loader, model, criterion, opt, val_logger
    )
    
    # Update learning rate
    scheduler.step(validation_loss)
    
    # Save checkpoint
    is_best = prec1 > best_prec1
    best_prec1 = max(prec1, best_prec1)
    
    state = {
        'epoch': epoch,
        'arch': opt.arch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_prec1': best_prec1,
        'config': CONFIG
    }
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(opt.result_path, f'{opt.store_name}_epoch{epoch}.pth')
    torch.save(state, checkpoint_path)
    
    # Save best checkpoint
    if is_best:
        best_path = os.path.join(opt.result_path, f'{opt.store_name}_best.pth')
        torch.save(state, best_path)
        print(f"✓ New best model saved! Accuracy: {prec1:.2f}%")
    
    # Print epoch summary
    epoch_time = time.time() - epoch_start_time
    print(f"\nEpoch {epoch} Summary:")
    print(f"  Validation Loss: {validation_loss:.4f}")
    print(f"  Validation Acc@1: {prec1:.2f}%")
    print(f"  Best Acc@1: {best_prec1:.2f}%")
    print(f"  Epoch Time: {epoch_time/60:.2f} min")
    print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Save to Google Drive periodically
    if epoch % 10 == 0:
        drive_path = f'/content/drive/MyDrive/emotion_recognition_checkpoints/'
        os.makedirs(drive_path, exist_ok=True)
        torch.save(state, os.path.join(drive_path, f'checkpoint_epoch{epoch}.pth'))
        print(f"✓ Checkpoint saved to Google Drive")

training_time = time.time() - training_start_time
print(f"\n{'='*70}")
print(f"TRAINING COMPLETE")
print(f"{'='*70}")
print(f"Total training time: {training_time/3600:.2f} hours")
print(f"Best validation accuracy: {best_prec1:.2f}%")


# ============================================================================
# CELL 12: Test Best Model
# ============================================================================

print("\n" + "="*70)
print("TESTING BEST MODEL")
print("="*70 + "\n")

# Load best model
best_checkpoint = torch.load(os.path.join(opt.result_path, f'{opt.store_name}_best.pth'))
model.load_state_dict(best_checkpoint['state_dict'])

print(f"Loaded best model from epoch {best_checkpoint['epoch']}")
print(f"Best validation accuracy: {best_checkpoint['best_prec1']:.2f}%")

# Test
test_loss, test_prec1 = val_epoch(
    10000, test_loader, model, criterion, opt, test_logger
)

print(f"\n{'='*70}")
print(f"TEST RESULTS")
print(f"{'='*70}")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_prec1:.2f}%")

# Save test results
with open(os.path.join(opt.result_path, 'test_results.txt'), 'w') as f:
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_prec1:.2f}%\n")
    f.write(f"Best Validation Accuracy: {best_checkpoint['best_prec1']:.2f}%\n")

print(f"\n✓ Results saved to {opt.result_path}")


# ============================================================================
# CELL 13: Visualize Training Progress
# ============================================================================

import matplotlib.pyplot as plt
import pandas as pd

# Read training logs
train_log = pd.read_csv(os.path.join(opt.result_path, 'train.log'), sep='\t')
val_log = pd.read_csv(os.path.join(opt.result_path, 'val.log'), sep='\t')

# Create plots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Loss plot
axes[0, 0].plot(train_log['epoch'], train_log['loss'], label='Train Loss')
axes[0, 0].plot(val_log['epoch'], val_log['loss'], label='Val Loss')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training and Validation Loss')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Accuracy plot
axes[0, 1].plot(train_log['epoch'], train_log['prec1'], label='Train Acc')
axes[0, 1].plot(val_log['epoch'], val_log['prec1'], label='Val Acc')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].set_title('Training and Validation Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Learning rate plot
axes[1, 0].plot(train_log['epoch'], train_log['lr'])
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Learning Rate')
axes[1, 0].set_title('Learning Rate Schedule')
axes[1, 0].set_yscale('log')
axes[1, 0].grid(True)

# Auxiliary loss plot (if available)
if 'loss_aux' in train_log.columns:
    axes[1, 1].plot(train_log['epoch'], train_log['loss_main'], label='Main Loss')
    axes[1, 1].plot(train_log['epoch'], train_log['loss_aux'], label='Aux Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Main vs Auxiliary Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig(os.path.join(opt.result_path, 'training_curves.png'), dpi=150)
plt.show()

print("✓ Training curves saved")


# ============================================================================
# CELL 14: Download Results
# ============================================================================

# Zip results for download
!zip -r results.zip {opt.result_path}

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print(f"\nResults saved to: {opt.result_path}")
print(f"Best validation accuracy: {best_prec1:.2f}%")
print(f"Test accuracy: {test_prec1:.2f}%")
print("\nDownload results.zip to get all checkpoints and logs")
print("="*70)
