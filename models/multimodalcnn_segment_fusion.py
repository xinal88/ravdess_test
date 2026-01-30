"""
MultiModalCNN with Segment-Aware Cross-Modal Fusion
====================================================
Updated architecture that replaces the original fusion methods with the new
segment-aware cross-modal attention fusion module.

This maintains the original audio and visual encoders but uses a lightweight
SOTA-inspired fusion approach.
"""

import torch
import torch.nn as nn
from models.modulator import Modulator
from models.efficientface import LocalFeatureExtractor, InvertedResidual
from models.segment_fusion import SegmentCrossModalFusion, FusionClassifier


def conv1d_block(in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True)
    )


def conv1d_block_audio(in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding='valid'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2, 1)
    )


class EfficientFaceTemporal(nn.Module):
    """Visual encoder - kept unchanged from original."""
    
    def __init__(self, stages_repeats, stages_out_channels, num_classes=7, im_per_sample=25):
        super(EfficientFaceTemporal, self).__init__()

        if len(stages_repeats) != 3:
            raise ValueError('expected stages_repeats as list of 3 positive ints')
        if len(stages_out_channels) != 5:
            raise ValueError('expected stages_out_channels as list of 5 positive ints')
        self._stage_out_channels = stages_out_channels

        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        input_channels = output_channels

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        stage_names = ['stage{}'.format(i) for i in [2, 3, 4]]
        for name, repeats, output_channels in zip(stage_names, stages_repeats, self._stage_out_channels[1:]):
            seq = [InvertedResidual(input_channels, output_channels, 2)]
            for i in range(repeats - 1):
                seq.append(InvertedResidual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        self.local = LocalFeatureExtractor(29, 116, 1)
        self.modulator = Modulator(116)

        output_channels = self._stage_out_channels[-1]

        self.conv5 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        self.conv1d_0 = conv1d_block(output_channels, 64)
        self.conv1d_1 = conv1d_block(64, 64)
        self.conv1d_2 = conv1d_block(64, 128)
        self.conv1d_3 = conv1d_block(128, 128)

        self.im_per_sample = im_per_sample

    def forward_features(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.modulator(self.stage2(x)) + self.local(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = x.mean([2, 3])  # global average pooling
        return x

    def forward_stage1(self, x):
        # Getting samples per batch
        assert x.shape[0] % self.im_per_sample == 0, "Batch size is not a multiple of sequence length."
        n_samples = x.shape[0] // self.im_per_sample
        x = x.view(n_samples, self.im_per_sample, x.shape[1])
        x = x.permute(0, 2, 1)
        x = self.conv1d_0(x)
        x = self.conv1d_1(x)
        return x

    def forward_stage2(self, x):
        x = self.conv1d_2(x)
        x = self.conv1d_3(x)
        return x


class AudioCNNPool(nn.Module):
    """Audio encoder - kept unchanged from original."""
    
    def __init__(self, num_classes=8):
        super(AudioCNNPool, self).__init__()

        input_channels = 10
        self.conv1d_0 = conv1d_block_audio(input_channels, 64)
        self.conv1d_1 = conv1d_block_audio(64, 128)
        self.conv1d_2 = conv1d_block_audio(128, 256)
        self.conv1d_3 = conv1d_block_audio(256, 128)

    def forward_stage1(self, x):
        x = self.conv1d_0(x)
        x = self.conv1d_1(x)
        return x

    def forward_stage2(self, x):
        x = self.conv1d_2(x)
        x = self.conv1d_3(x)
        return x


def init_feature_extractor(model, path):
    """Initialize visual encoder with pretrained weights."""
    if path == 'None' or path is None:
        return
    checkpoint = torch.load(path, map_location=torch.device('cpu'))
    pre_trained_dict = checkpoint['state_dict']
    pre_trained_dict = {key.replace("module.", ""): value for key, value in pre_trained_dict.items()}
    print('Initializing efficientnet')
    model.load_state_dict(pre_trained_dict, strict=False)


class SegmentPooling(nn.Module):
    """
    Pool temporal features into fixed number of segments.
    
    Args:
        num_segments (int): Number of output segments (default: 8)
    """
    
    def __init__(self, num_segments=8):
        super().__init__()
        self.num_segments = num_segments
    
    def forward(self, x):
        """
        Args:
            x: [B, C, T] - temporal features
        
        Returns:
            segments: [B, num_segments, C] - segmented features
        """
        B, C, T = x.shape
        
        # Adaptive average pooling to get fixed number of segments
        # Reshape to [B, C, num_segments, T//num_segments]
        if T >= self.num_segments:
            # Pool down to num_segments
            x = x.view(B, C, self.num_segments, -1)
            segments = x.mean(dim=-1)  # [B, C, num_segments]
        else:
            # If fewer than num_segments, interpolate
            segments = torch.nn.functional.interpolate(
                x, size=self.num_segments, mode='linear', align_corners=False
            )  # [B, C, num_segments]
        
        # Transpose to [B, num_segments, C]
        segments = segments.transpose(1, 2)
        
        return segments


class MultiModalCNNSegmentFusion(nn.Module):
    """
    Multimodal CNN with Segment-Aware Cross-Modal Fusion.
    
    This model:
    1. Extracts audio features using AudioCNNPool
    2. Extracts visual features using EfficientFaceTemporal
    3. Pools features into temporal segments
    4. Fuses modalities using SegmentCrossModalFusion
    5. Classifies emotions using FusionClassifier
    
    Args:
        num_classes (int): Number of emotion classes (default: 8)
        seq_length (int): Sequence length for video (default: 15)
        pretr_ef (str): Path to pretrained EfficientFace weights
        num_segments (int): Number of temporal segments (default: 8)
        fusion_config (str): Fusion configuration preset (default: 'baseline')
            Options: 'baseline', 'bottleneck', 'gated', 'full'
    """
    
    def __init__(
        self,
        num_classes=8,
        seq_length=15,
        pretr_ef='None',
        num_segments=8,
        fusion_config='baseline'
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_segments = num_segments
        self.fusion_config = fusion_config
        
        # Audio encoder
        self.audio_model = AudioCNNPool(num_classes=num_classes)
        
        # Visual encoder
        self.visual_model = EfficientFaceTemporal(
            [4, 8, 4],
            [29, 116, 232, 464, 1024],
            num_classes,
            seq_length
        )
        
        # Initialize visual encoder with pretrained weights
        init_feature_extractor(self.visual_model, pretr_ef)
        
        # Segment pooling layers
        self.audio_segment_pool = SegmentPooling(num_segments=num_segments)
        self.video_segment_pool = SegmentPooling(num_segments=num_segments)
        
        # Fusion module configuration
        audio_dim = 128  # Output dim from audio encoder stage2
        video_dim = 128  # Output dim from visual encoder stage2
        
        fusion_configs = {
            'baseline': {
                'audio_dim': audio_dim,
                'video_dim': video_dim,
                'shared_dim': 512,
                'num_segments': num_segments,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1,
                'use_bottleneck': False,
                'use_modality_gating': False,
                'use_segment_pe': True,
                'use_modality_embed': True
            },
            'bottleneck': {
                'audio_dim': audio_dim,
                'video_dim': video_dim,
                'shared_dim': 512,
                'num_segments': num_segments,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1,
                'use_bottleneck': True,
                'num_latents': 8,
                'use_modality_gating': False,
                'use_segment_pe': True,
                'use_modality_embed': True
            },
            'gated': {
                'audio_dim': audio_dim,
                'video_dim': video_dim,
                'shared_dim': 512,
                'num_segments': num_segments,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1,
                'use_bottleneck': False,
                'use_modality_gating': True,
                'use_segment_pe': True,
                'use_modality_embed': True
            },
            'full': {
                'audio_dim': audio_dim,
                'video_dim': video_dim,
                'shared_dim': 512,
                'num_segments': num_segments,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1,
                'use_bottleneck': True,
                'num_latents': 8,
                'use_modality_gating': True,
                'use_segment_pe': True,
                'use_modality_embed': True
            }
        }
        
        config = fusion_configs.get(fusion_config, fusion_configs['baseline'])
        
        # Segment-aware cross-modal fusion
        self.fusion = SegmentCrossModalFusion(**config)
        
        # Classifier head
        self.classifier = FusionClassifier(
            input_dim=config['shared_dim'],
            hidden_dim=256,
            num_classes=num_classes,
            dropout=0.3
        )
    
    def forward(self, x_audio, x_visual):
        """
        Forward pass.
        
        Args:
            x_audio: Audio input [B, C, T] where C=10 (mel bands)
            x_visual: Visual input [B*seq_length, 3, H, W]
        
        Returns:
            logits: Emotion class logits [B, num_classes]
        """
        # Extract audio features
        # Stage 1: [B, 10, T] -> [B, 128, T']
        audio_features = self.audio_model.forward_stage1(x_audio)
        # Stage 2: [B, 128, T'] -> [B, 128, T'']
        audio_features = self.audio_model.forward_stage2(audio_features)
        
        # Extract visual features
        # Features: [B*seq_length, 1024] -> [B, 1024, seq_length]
        visual_features = self.visual_model.forward_features(x_visual)
        # Stage 1: [B, 1024, seq_length] -> [B, 64, seq_length]
        visual_features = self.visual_model.forward_stage1(visual_features)
        # Stage 2: [B, 64, seq_length] -> [B, 128, seq_length]
        visual_features = self.visual_model.forward_stage2(visual_features)
        
        # Pool into segments
        # audio_segments: [B, num_segments, 128]
        # video_segments: [B, num_segments, 128]
        audio_segments = self.audio_segment_pool(audio_features)
        video_segments = self.video_segment_pool(visual_features)
        
        # Fuse modalities
        # fused_embedding: [B, 512]
        fused_embedding, attention_weights = self.fusion(audio_segments, video_segments)
        
        # Classify
        # logits: [B, num_classes]
        logits = self.classifier(fused_embedding)
        
        return logits
    
    def forward_with_attention(self, x_audio, x_visual):
        """
        Forward pass that also returns attention weights for visualization.
        
        Args:
            x_audio: Audio input [B, C, T]
            x_visual: Visual input [B*seq_length, 3, H, W]
        
        Returns:
            logits: Emotion class logits [B, num_classes]
            attention_weights: Dictionary of attention weights
        """
        # Extract features (same as forward)
        audio_features = self.audio_model.forward_stage1(x_audio)
        audio_features = self.audio_model.forward_stage2(audio_features)
        
        visual_features = self.visual_model.forward_features(x_visual)
        visual_features = self.visual_model.forward_stage1(visual_features)
        visual_features = self.visual_model.forward_stage2(visual_features)
        
        # Pool into segments
        audio_segments = self.audio_segment_pool(audio_features)
        video_segments = self.video_segment_pool(visual_features)
        
        # Fuse modalities
        fused_embedding, attention_weights = self.fusion(audio_segments, video_segments)
        
        # Classify
        logits = self.classifier(fused_embedding)
        
        return logits, attention_weights


# ============================================================================
# Factory function for easy model creation
# ============================================================================

def create_multimodal_segment_fusion(
    num_classes=8,
    seq_length=15,
    pretr_ef='None',
    num_segments=8,
    fusion_config='baseline'
):
    """
    Factory function to create MultiModalCNNSegmentFusion model.
    
    Args:
        num_classes (int): Number of emotion classes
        seq_length (int): Video sequence length
        pretr_ef (str): Path to pretrained EfficientFace weights
        num_segments (int): Number of temporal segments
        fusion_config (str): Fusion configuration
            - 'baseline': Simple cross-modal fusion
            - 'bottleneck': With Perceiver-lite bottleneck
            - 'gated': With uncertainty-aware gating
            - 'full': All features enabled
    
    Returns:
        model: MultiModalCNNSegmentFusion instance
    """
    model = MultiModalCNNSegmentFusion(
        num_classes=num_classes,
        seq_length=seq_length,
        pretr_ef=pretr_ef,
        num_segments=num_segments,
        fusion_config=fusion_config
    )
    return model


if __name__ == '__main__':
    # Test the model
    print("Testing MultiModalCNN with Segment-Aware Fusion")
    print("=" * 60)
    
    # Create dummy inputs
    batch_size = 4
    seq_length = 15
    audio_channels = 10
    audio_time = 100
    
    x_audio = torch.randn(batch_size, audio_channels, audio_time)
    x_visual = torch.randn(batch_size * seq_length, 3, 224, 224)
    
    # Test different fusion configurations
    for config in ['baseline', 'bottleneck', 'gated', 'full']:
        print(f"\nTesting fusion config: {config}")
        print("-" * 60)
        
        model = create_multimodal_segment_fusion(
            num_classes=8,
            seq_length=seq_length,
            pretr_ef='None',
            num_segments=8,
            fusion_config=config
        )
        
        # Forward pass
        logits = model(x_audio, x_visual)
        
        print(f"Input shapes:")
        print(f"  Audio: {x_audio.shape}")
        print(f"  Visual: {x_visual.shape}")
        print(f"Output shape:")
        print(f"  Logits: {logits.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters:")
        print(f"  Total: {total_params:,}")
        print(f"  Trainable: {trainable_params:,}")
        
        # Test with attention
        logits, attn = model.forward_with_attention(x_audio, x_visual)
        print(f"Attention shapes:")
        print(f"  Audio→Video: {attn['audio_to_video'].shape}")
        print(f"  Video→Audio: {attn['video_to_audio'].shape}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
