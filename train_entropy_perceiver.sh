#!/bin/bash

# Training script for Entropy-Gated Perceiver Bottleneck Fusion
# ==============================================================
# This script trains the multimodal emotion recognition model with the new
# entropy-gated perceiver fusion module.

# Configuration
MODEL="multimodalcnn_entropy"
DATASET="RAVDESS"
N_CLASSES=8
BATCH_SIZE=16
LEARNING_RATE=0.001
OPTIMIZER="adamw"
N_EPOCHS=100
SAMPLE_DURATION=15

# Entropy-Perceiver specific parameters
NUM_SEGMENTS=8
NUM_LATENTS=8
NUM_HEADS=8
NUM_FUSION_BLOCKS=2
SHARED_DIM=512
DROPOUT=0.1
AUX_WEIGHT=0.3  # Weight for auxiliary losses

# Paths
DATA_PATH="./datasets/RAVDESS"
PRETRAIN_PATH="./pretrained/efficientface.pth"
RESULT_PATH="./results/entropy_perceiver"

# Create result directory
mkdir -p $RESULT_PATH

# Run training
python train_entropy_perceiver.py \
    --model $MODEL \
    --dataset $DATASET \
    --n_classes $N_CLASSES \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --optimizer $OPTIMIZER \
    --n_epochs $N_EPOCHS \
    --sample_duration $SAMPLE_DURATION \
    --num_segments $NUM_SEGMENTS \
    --num_latents $NUM_LATENTS \
    --num_heads $NUM_HEADS \
    --num_fusion_blocks $NUM_FUSION_BLOCKS \
    --shared_dim $SHARED_DIM \
    --dropout $DROPOUT \
    --aux_weight $AUX_WEIGHT \
    --data_path $DATA_PATH \
    --pretrain_path $PRETRAIN_PATH \
    --result_path $RESULT_PATH \
    --n_threads 4 \
    --log_interval 10

echo "Training completed!"
