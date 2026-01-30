#!/bin/bash
# Training script for MultiModalCNN with Segment-Aware Cross-Modal Fusion
# Usage: bash train_segment_fusion.sh [fusion_config]
# fusion_config options: baseline, bottleneck, gated, full

FUSION_CONFIG=${1:-baseline}

echo "=========================================="
echo "Training with Segment Fusion"
echo "Fusion Config: $FUSION_CONFIG"
echo "=========================================="

python main.py \
    --model multimodalcnn_segment \
    --fusion_config $FUSION_CONFIG \
    --num_segments 8 \
    --dataset RAVDESS \
    --n_classes 8 \
    --sample_duration 15 \
    --sample_size 224 \
    --batch_size 8 \
    --learning_rate 0.001 \
    --momentum 0.9 \
    --weight_decay 1e-4 \
    --n_epochs 100 \
    --lr_patience 10 \
    --n_threads 4 \
    --pretrain_path EfficientFace_Trained_on_AffectNet7.pth.tar \
    --annotation_path ravdess_preprocessing/annotations.txt \
    --result_path results_segment_fusion_${FUSION_CONFIG} \
    --test

echo "=========================================="
echo "Training completed!"
echo "Results saved to: results_segment_fusion_${FUSION_CONFIG}"
echo "=========================================="
