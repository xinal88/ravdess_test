"""
Training script for Entropy-Gated Perceiver Bottleneck Fusion
==============================================================
This script trains the multimodal emotion recognition model with:
1. Main classification loss
2. Auxiliary audio loss (optional, weighted by aux_weight)
3. Auxiliary video loss (optional, weighted by aux_weight)

Total loss: L = CE(main) + aux_weight * CE(audio) + aux_weight * CE(video)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import time
import os
import sys

from opts import parse_opts
from model import generate_model
from dataset import get_training_set, get_validation_set
from utils import Logger, adjust_learning_rate, save_checkpoint
from validation import val_epoch


def train_epoch(epoch, data_loader, model, criterion, optimizer, opt, epoch_logger, batch_logger):
    """
    Train for one epoch with auxiliary loss support.
    
    Args:
        epoch: Current epoch number
        data_loader: Training data loader
        model: Model to train
        criterion: Loss criterion (CrossEntropyLoss)
        optimizer: Optimizer
        opt: Options/arguments
        epoch_logger: Logger for epoch-level metrics
        batch_logger: Logger for batch-level metrics
    """
    print(f'Training epoch {epoch}')
    
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_main = AverageMeter()
    losses_aux_a = AverageMeter()
    losses_aux_v = AverageMeter()
    accuracies = AverageMeter()
    
    end_time = time.time()
    
    for i, (inputs_audio, inputs_visual, targets) in enumerate(data_loader):
        data_time.update(time.time() - end_time)
        
        # Move to device
        if opt.device != 'cpu':
            targets = targets.to(opt.device)
            inputs_audio = inputs_audio.to(opt.device)
            inputs_visual = inputs_visual.to(opt.device)
        
        # Forward pass
        if opt.model == 'multimodalcnn_entropy':
            # Get main and auxiliary logits
            outputs, outputs_aux_a, outputs_aux_v = model(
                inputs_audio, 
                inputs_visual, 
                return_aux=True
            )
            
            # Compute losses
            loss_main = criterion(outputs, targets)
            loss_aux_a = criterion(outputs_aux_a, targets)
            loss_aux_v = criterion(outputs_aux_v, targets)
            
            # Total loss with auxiliary loss weighting
            aux_weight = getattr(opt, 'aux_weight', 0.3)
            loss = loss_main + aux_weight * loss_aux_a + aux_weight * loss_aux_v
            
            # Update meters
            losses_main.update(loss_main.item(), inputs_audio.size(0))
            losses_aux_a.update(loss_aux_a.item(), inputs_audio.size(0))
            losses_aux_v.update(loss_aux_v.item(), inputs_audio.size(0))
        else:
            # Standard forward pass for other models
            outputs = model(inputs_audio, inputs_visual)
            loss = criterion(outputs, targets)
            loss_main = loss
        
        # Compute accuracy
        acc = calculate_accuracy(outputs, targets)
        
        # Update meters
        losses.update(loss.item(), inputs_audio.size(0))
        accuracies.update(acc, inputs_audio.size(0))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update time
        batch_time.update(time.time() - end_time)
        end_time = time.time()
        
        # Log batch
        if batch_logger is not None:
            batch_logger.log({
                'epoch': epoch,
                'batch': i + 1,
                'iter': (epoch - 1) * len(data_loader) + (i + 1),
                'loss': losses.val,
                'loss_main': losses_main.val if opt.model == 'multimodalcnn_entropy' else loss_main.item(),
                'loss_aux_a': losses_aux_a.val if opt.model == 'multimodalcnn_entropy' else 0.0,
                'loss_aux_v': losses_aux_v.val if opt.model == 'multimodalcnn_entropy' else 0.0,
                'acc': accuracies.val,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # Print progress
        if (i + 1) % opt.log_interval == 0:
            if opt.model == 'multimodalcnn_entropy':
                print(f'Epoch: [{epoch}][{i+1}/{len(data_loader)}]\t'
                      f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                      f'Main {losses_main.val:.4f} ({losses_main.avg:.4f})\t'
                      f'Aux_A {losses_aux_a.val:.4f} ({losses_aux_a.avg:.4f})\t'
                      f'Aux_V {losses_aux_v.val:.4f} ({losses_aux_v.avg:.4f})\t'
                      f'Acc {accuracies.val:.3f} ({accuracies.avg:.3f})')
            else:
                print(f'Epoch: [{epoch}][{i+1}/{len(data_loader)}]\t'
                      f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                      f'Acc {accuracies.val:.3f} ({accuracies.avg:.3f})')
    
    # Log epoch
    if epoch_logger is not None:
        epoch_logger.log({
            'epoch': epoch,
            'loss': losses.avg,
            'loss_main': losses_main.avg if opt.model == 'multimodalcnn_entropy' else losses.avg,
            'loss_aux_a': losses_aux_a.avg if opt.model == 'multimodalcnn_entropy' else 0.0,
            'loss_aux_v': losses_aux_v.avg if opt.model == 'multimodalcnn_entropy' else 0.0,
            'acc': accuracies.avg,
            'lr': optimizer.param_groups[0]['lr']
        })


def calculate_accuracy(outputs, targets):
    """Calculate classification accuracy."""
    batch_size = targets.size(0)
    _, pred = outputs.topk(1, 1, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1))
    n_correct_elems = correct.float().sum().item()
    return n_correct_elems / batch_size


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def main():
    """Main training function."""
    # Parse options
    opt = parse_opts()
    
    # Set default values for entropy-perceiver specific options
    if not hasattr(opt, 'aux_weight'):
        opt.aux_weight = 0.3  # Weight for auxiliary losses
    if not hasattr(opt, 'num_segments'):
        opt.num_segments = 8
    if not hasattr(opt, 'num_latents'):
        opt.num_latents = 8
    if not hasattr(opt, 'num_heads'):
        opt.num_heads = 8
    if not hasattr(opt, 'num_fusion_blocks'):
        opt.num_fusion_blocks = 2
    if not hasattr(opt, 'shared_dim'):
        opt.shared_dim = 512
    if not hasattr(opt, 'dropout'):
        opt.dropout = 0.1
    if not hasattr(opt, 'log_interval'):
        opt.log_interval = 10
    
    # Set device
    if opt.device != 'cpu':
        opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print('=' * 70)
    print('Training Configuration:')
    print(f'  Model: {opt.model}')
    print(f'  Device: {opt.device}')
    print(f'  Batch size: {opt.batch_size}')
    print(f'  Learning rate: {opt.learning_rate}')
    print(f'  Epochs: {opt.n_epochs}')
    if opt.model == 'multimodalcnn_entropy':
        print(f'  Auxiliary loss weight: {opt.aux_weight}')
        print(f'  Num segments: {opt.num_segments}')
        print(f'  Num latents: {opt.num_latents}')
        print(f'  Num heads: {opt.num_heads}')
        print(f'  Num fusion blocks: {opt.num_fusion_blocks}')
    print('=' * 70)
    
    # Create model
    model, parameters = generate_model(opt)
    
    # Loss criterion
    criterion = nn.CrossEntropyLoss()
    if opt.device != 'cpu':
        criterion = criterion.to(opt.device)
    
    # Optimizer
    if opt.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            parameters,
            lr=opt.learning_rate,
            momentum=opt.momentum,
            dampening=opt.dampening,
            weight_decay=opt.weight_decay,
            nesterov=opt.nesterov
        )
    elif opt.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            parameters,
            lr=opt.learning_rate,
            weight_decay=opt.weight_decay
        )
    elif opt.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            parameters,
            lr=opt.learning_rate,
            weight_decay=opt.weight_decay
        )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    # Data loaders
    print('Loading data...')
    train_data = get_training_set(opt)
    train_loader = DataLoader(
        train_data,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.n_threads,
        pin_memory=True
    )
    
    val_data = get_validation_set(opt)
    val_loader = DataLoader(
        val_data,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.n_threads,
        pin_memory=True
    )
    
    print(f'Training samples: {len(train_data)}')
    print(f'Validation samples: {len(val_data)}')
    
    # Loggers
    train_logger = Logger(
        os.path.join(opt.result_path, 'train.log'),
        ['epoch', 'loss', 'loss_main', 'loss_aux_a', 'loss_aux_v', 'acc', 'lr']
    )
    train_batch_logger = Logger(
        os.path.join(opt.result_path, 'train_batch.log'),
        ['epoch', 'batch', 'iter', 'loss', 'loss_main', 'loss_aux_a', 'loss_aux_v', 'acc', 'lr']
    )
    val_logger = Logger(
        os.path.join(opt.result_path, 'val.log'),
        ['epoch', 'loss', 'acc']
    )
    
    # Training loop
    best_acc = 0.0
    for epoch in range(1, opt.n_epochs + 1):
        # Train
        train_epoch(
            epoch,
            train_loader,
            model,
            criterion,
            optimizer,
            opt,
            train_logger,
            train_batch_logger
        )
        
        # Validate
        val_loss, val_acc = val_epoch(
            epoch,
            val_loader,
            model,
            criterion,
            opt,
            val_logger
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save checkpoint
        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)
        
        save_checkpoint({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_acc': best_acc,
        }, is_best, opt)
        
        print(f'Epoch {epoch} completed. Val Acc: {val_acc:.3f}, Best Acc: {best_acc:.3f}')
        print('-' * 70)
    
    print('=' * 70)
    print(f'Training completed! Best validation accuracy: {best_acc:.3f}')
    print('=' * 70)


if __name__ == '__main__':
    main()
