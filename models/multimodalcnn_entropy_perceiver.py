"""
MultiModalCNN with Entropy-Gated Perceiver Bottleneck Fusion
=============================================================
Updated architecture that uses the new entropy-gated perceiver fusion module.

This maintains the original audio and visual encoders but replaces the fusion
with a sophisticated entropy-based gating + perceiver bottleneck approach.

Key changes from previous versions:
1. Replaces LFM2Fusion or SegmentCrossModalFusion with EntropyGatedPerceiverFusion
2. Returns auxiliary logits for optional auxiliary loss training
3. Keeps encoders completely unchanged
"""

import torch
import torch.nn as nn
from models.modulator import Modulator
from models.efficientface import LocalFeatureExtractor, InvertedResidual
from models.fusion_entropy_perceiver import (
    EntropyGatedPerceiverFusion,
    FusionClassifier
)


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
    """
    Visual encoder - KEPT UNCHANGED from original.
    
    Extracts visual features from video frames.
    Output: [B, 128, seq_length] after stage2
    """
    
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
        """Extract spatial features from frames."""
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.modulator(self.stage2(x)) + self.local(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = x.mean([2, 3])  # global average pooling
        return x

    def forward_stage1(self, x):
        """
        Temporal processing stage 1.
        
        Input: [B, 1024, seq_length]
        Output: [B, 64, seq_length]
        """
        # Getting samples per batch
        assert x.shape[0] % self.im_per_sample == 0, "Batch size is not a multiple of sequence length."
        n_samples = x.shape[0] // self.im_per_sample
        x = x.view(n_samples, self.im_per_sample, x.shape[1])
        x = x.permute(0, 2, 1)
        x = self.conv1d_0(x)
        x = self.conv1d_1(x)
        return x

    def forward_stage2(self, x):
        """
        Temporal processing stage 2.
        
        Input: [B, 64, seq_length]
        Output: [B, 128, seq_length]
        """
        x = self.conv1d_2(x)
        x = self.conv1d_3(x)
        return x


class AudioCNNPool(nn.Module):
    """
    Audio encoder - KEPT UNCHANGED from original.
    
    Extracts audio features from mel spectrograms.
    Output: [B, 128, T] after stage2
    """
    
    def __init__(self, num_classes=8):
        super(AudioCNNPool, self).__init__()

        input_channels = 10
        self.conv1d_0 = conv1d_block_audio(input_channels, 64)
        self.conv1d_1 = conv1d_block_audio(64, 128)
        self.conv1d_2 = conv1d_block_audio(128, 256)
        self.conv1d_3 = conv1d_block_audio(256, 128)

    def forward_stage1(self, x):
        """
        Audio processing stage 1.
        
        Input: [B, 10, T]
        Output: [B, 128, T']
        """
        x = self.conv1d_0(x)
        x = self.conv1d_1(x)
        return x

    def forward_stage2(self, x):
        """
        Audio processing stage 2.
        
        Input: [B, 128, T']
        Output: [B, 128, T'']
        """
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


class MultiModalCNNEntropyPerceiver(nn.Module):
    """
    Multimodal CNN with Entropy-Gated Perceiver Bottleneck Fusion.
    
    This model:
    1. Extracts audio features using AudioCNNPool (UNCHANGED)
    2. Extracts visual features using EfficientFaceTemporal (UNCHANGED)
    3. Pools features into temporal segments
    4. Fuses modalities using EntropyGatedPerceiverFusion (NEW)
    5. Classifies emotions using FusionClassifier
    6. Returns auxiliary logits for optional auxiliary loss
    
    Args:
        num_classes (int): Number of emotion classes (default: 8)
        seq_length (int): Sequence length for video (default: 15)
        pretr_ef (str): Path to pretrained EfficientFace weights
        num_segments (int): Number of temporal segments (default: 8)
        num_latents (int): Number of perceiver latent tokens (default: 8)
        num_heads (int): Number of attention heads (default: 8)
        num_fusion_blocks (int): Number of fusion blocks (default: 2)
        shared_dim (int): Shared embedding dimension (default: 512)
        dropout (float): Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        num_classes=8,
        seq_length=15,
        pretr_ef='None',
        num_segments=8,
        num_latents=8,
        num_heads=8,
        num_fusion_blocks=2,
        shared_dim=512,
        dropout=0.1
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_segments = num_segments
        
        # ===================================================================
        # Audio encoder (UNCHANGED)
        # ===================================================================
        self.audio_model = AudioCNNPool(num_classes=num_classes)
        
        # ===================================================================
        # Visual encoder (UNCHANGED)
        # ===================================================================
        self.visual_model = EfficientFaceTemporal(
            [4, 8, 4],
            [29, 116, 232, 464, 1024],
            num_classes,
            seq_length
        )
        
        # Initialize visual encoder with pretrained weights
        init_feature_extractor(self.visual_model, pretr_ef)
        
        # ===================================================================
        # Segment pooling layers
        # ===================================================================
        self.audio_segment_pool = SegmentPooling(num_segments=num_segments)
        self.video_segment_pool = SegmentPooling(num_segments=num_segments)
        
        # ===================================================================
        # NEW: Entropy-Gated Perceiver Bottleneck Fusion
        # ===================================================================
        # Audio encoder output: [B, 8, 128]
        # Video encoder output: [B, 8, 128]
        audio_dim = 128
        video_dim = 128
        
        self.fusion = EntropyGatedPerceiverFusion(
            audio_dim=audio_dim,
            video_dim=video_dim,
            shared_dim=shared_dim,
            num_segments=num_segments,
            num_classes=num_classes,
            num_latents=num_latents,
            num_heads=num_heads,
            num_fusion_blocks=num_fusion_blocks,
            dropout=dropout
        )
        
        # ===================================================================
        # Classifier head
        # ===================================================================
        self.classifier = FusionClassifier(
            input_dim=shared_dim,
            hidden_dim=256,
            num_classes=num_classes,
            dropout=0.3
        )
    
    def forward(self, x_audio, x_visual, return_aux=False):
        """
        Forward pass.
        
        Args:
            x_audio: Audio input [B, C, T] where C=10 (mel bands)
            x_visual: Visual input [B*seq_length, 3, H, W]
            return_aux: If True, return auxiliary logits for auxiliary loss
        
        Returns:
            If return_aux=False:
                logits: Emotion class logits [B, num_classes]
            If return_aux=True:
                logits: Main emotion class logits [B, num_classes]
                logits_a: Auxiliary audio logits [B, num_classes]
                logits_v: Auxiliary video logits [B, num_classes]
        """
        # ===================================================================
        # Extract audio features (UNCHANGED)
        # ===================================================================
        # Stage 1: [B, 10, T] -> [B, 128, T']
        audio_features = self.audio_model.forward_stage1(x_audio)
        # Stage 2: [B, 128, T'] -> [B, 128, T'']
        audio_features = self.audio_model.forward_stage2(audio_features)
        
        # ===================================================================
        # Extract visual features (UNCHANGED)
        # ===================================================================
        # Features: [B*seq_length, 1024] -> [B, 1024, seq_length]
        visual_features = self.visual_model.forward_features(x_visual)
        # Stage 1: [B, 1024, seq_length] -> [B, 64, seq_length]
        visual_features = self.visual_model.forward_stage1(visual_features)
        # Stage 2: [B, 64, seq_length] -> [B, 128, seq_length]
        visual_features = self.visual_model.forward_stage2(visual_features)
        
        # ===================================================================
        # Pool into segments
        # ===================================================================
        # audio_segments: [B, num_segments, 128]
        # video_segments: [B, num_segments, 128]
        audio_segments = self.audio_segment_pool(audio_features)
        video_segments = self.video_segment_pool(visual_features)
        
        # ===================================================================
        # NEW: Entropy-gated perceiver fusion
        # ===================================================================
        # fused_embedding: [B, 512]
        # logits_a: [B, num_classes] - auxiliary audio logits
        # logits_v: [B, num_classes] - auxiliary video logits
        fused_embedding, logits_a, logits_v = self.fusion(audio_segments, video_segments)
        
        # ===================================================================
        # Classify
        # ===================================================================
        # logits: [B, num_classes]
        logits = self.classifier(fused_embedding)
        
        if return_aux:
            return logits, logits_a, logits_v
        else:
            return logits


# ============================================================================
# Factory function for easy model creation
# ============================================================================

def create_multimodal_entropy_perceiver(
    num_classes=8,
    seq_length=15,
    pretr_ef='None',
    num_segments=8,
    num_latents=8,
    num_heads=8,
    num_fusion_blocks=2,
    shared_dim=512,
    dropout=0.1
):
    """
    Factory function to create MultiModalCNNEntropyPerceiver model.
    
    Args:
        num_classes (int): Number of emotion classes
        seq_length (int): Video sequence length
        pretr_ef (str): Path to pretrained EfficientFace weights
        num_segments (int): Number of temporal segments
        num_latents (int): Number of perceiver latent tokens
        num_heads (int): Number of attention heads
        num_fusion_blocks (int): Number of fusion blocks
        shared_dim (int): Shared embedding dimension
        dropout (float): Dropout rate
    
    Returns:
        model: MultiModalCNNEntropyPerceiver instance
    """
    model = MultiModalCNNEntropyPerceiver(
        num_classes=num_classes,
        seq_length=seq_length,
        pretr_ef=pretr_ef,
        num_segments=num_segments,
        num_latents=num_latents,
        num_heads=num_heads,
        num_fusion_blocks=num_fusion_blocks,
        shared_dim=shared_dim,
        dropout=dropout
    )
    return model


if __name__ == '__main__':
    # Test the model
    print("Testing MultiModalCNN with Entropy-Gated Perceiver Fusion")
    print("=" * 70)
    
    # Create dummy inputs
    batch_size = 4
    seq_length = 15
    audio_channels = 10
    audio_time = 100
    
    x_audio = torch.randn(batch_size, audio_channels, audio_time)
    x_visual = torch.randn(batch_size * seq_length, 3, 224, 224)
    
    print(f"\nInput shapes:")
    print(f"  Audio: {x_audio.shape}")
    print(f"  Visual: {x_visual.shape}")
    
    # Create model
    model = create_multimodal_entropy_perceiver(
        num_classes=8,
        seq_length=seq_length,
        pretr_ef='None',
        num_segments=8,
        num_latents=8,
        num_heads=8,
        num_fusion_blocks=2,
        shared_dim=512,
        dropout=0.1
    )
    
    # Forward pass without auxiliary logits
    print("\n" + "-" * 70)
    print("Testing forward pass (return_aux=False):")
    logits = model(x_audio, x_visual, return_aux=False)
    print(f"  Main logits: {logits.shape}")
    
    # Forward pass with auxiliary logits
    print("\n" + "-" * 70)
    print("Testing forward pass (return_aux=True):")
    logits, logits_a, logits_v = model(x_audio, x_visual, return_aux=True)
    print(f"  Main logits: {logits.shape}")
    print(f"  Auxiliary audio logits: {logits_a.shape}")
    print(f"  Auxiliary video logits: {logits_v.shape}")
    
    # Count parameters
    print("\n" + "-" * 70)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fusion_params = sum(p.numel() for p in model.fusion.parameters())
    classifier_params = sum(p.numel() for p in model.classifier.parameters())
    
    print(f"Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Fusion module: {fusion_params:,}")
    print(f"  Classifier: {classifier_params:,}")
    
    # Test auxiliary loss computation
    print("\n" + "-" * 70)
    print("Testing auxiliary loss computation:")
    target = torch.randint(0, 8, (batch_size,))
    
    import torch.nn.functional as F
    loss_main = F.cross_entropy(logits, target)
    loss_aux_a = F.cross_entropy(logits_a, target)
    loss_aux_v = F.cross_entropy(logits_v, target)
    
    # Combined loss: L_total = CE(main) + 0.3*CE(aux_a) + 0.3*CE(aux_v)
    loss_total = loss_main + 0.3 * loss_aux_a + 0.3 * loss_aux_v
    
    print(f"  Main loss: {loss_main.item():.4f}")
    print(f"  Aux audio loss: {loss_aux_a.item():.4f}")
    print(f"  Aux video loss: {loss_aux_v.item():.4f}")
    print(f"  Total loss (with 0.3 weight): {loss_total.item():.4f}")
    
    print("\n" + "=" * 70)
    print("All tests passed!")
