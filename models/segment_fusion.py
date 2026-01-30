"""
Entropy-Gated Perceiver-lite Fusion Module
===========================================
Lightweight fusion module with entropy-based modality gating.

This module implements:
1. Shared projection to common embedding space
2. Entropy-based auxiliary heads for modality confidence gating
3. Perceiver-lite bottleneck with learnable latent tokens
4. Cross-attention fusion with mean pooling

Designed for:
- Audio: FastConformer → Segment Attention Pooling → [B, 8, 512]
- Visual: SigLIP2 + ROI + Temporal Encoder → [B, 8, 768]
- Output: Fused embedding [B, 512]

Author: Multimodal FER Research
Date: 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SegmentCrossModalFusion(nn.Module):
    """
    Entropy-Gated Perceiver-lite Fusion Module.
    
    Accepts:
        audio_tokens: [B, 8, 512] from FastConformer + Segment Attention Pooling
        video_tokens: [B, 8, 768] from SigLIP2 + ROI + Temporal Encoder
    
    Returns:
        fused_embedding: [B, 512]
        aux_logits_a: [B, 8] - auxiliary logits for audio (for entropy computation)
        aux_logits_v: [B, 8] - auxiliary logits for video (for entropy computation)
    
    Args:
        audio_dim (int): Audio token dimension (default: 512)
        video_dim (int): Video token dimension (default: 768)
        shared_dim (int): Shared embedding dimension (default: 512)
        num_segments (int): Number of temporal segments (default: 8)
        num_latents (int): Number of learnable latent tokens (default: 8)
        num_heads (int): Number of attention heads (default: 8)
        dropout (float): Dropout rate (default: 0.1)
        num_classes (int): Number of classes for auxiliary heads (default: 8)
        use_entropy_gating (bool): Enable entropy-based gating (default: True)
    """
    
    def __init__(
        self,
        audio_dim=512,
        video_dim=768,
        shared_dim=512,
        num_segments=8,
        num_latents=8,
        num_heads=8,
        dropout=0.1,
        num_classes=8,
        use_entropy_gating=True
    ):
        super().__init__()
        
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.shared_dim = shared_dim
        self.num_segments = num_segments
        self.num_latents = num_latents
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.use_entropy_gating = use_entropy_gating
        
        # Step 1: Shared projection
        # A: [B, 8, 512] → A_proj: [B, 8, 512]
        # V: [B, 8, 768] → V_proj: [B, 8, 512]
        self.audio_proj = nn.Linear(audio_dim, shared_dim)
        self.video_proj = nn.Linear(video_dim, shared_dim)
        
        # Step 2: Optional entropy-based modality gating
        if use_entropy_gating:
            # Auxiliary classification heads for entropy computation
            self.aux_head_audio = nn.Sequential(
                nn.LayerNorm(shared_dim),
                nn.Linear(shared_dim, num_classes)
            )
            self.aux_head_video = nn.Sequential(
                nn.LayerNorm(shared_dim),
                nn.Linear(shared_dim, num_classes)
            )
        
        # Step 3: Bottleneck latent fusion tokens (Perceiver-lite)
        # Z: [B, K, 512] where K = num_latents
        self.latent_tokens = nn.Parameter(torch.randn(1, num_latents, shared_dim) * 0.02)
        
        # Cross-attention: latents attend to concatenated modality tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=shared_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(shared_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform for better convergence."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, audio_tokens, video_tokens):
        """
        Forward pass of the entropy-gated perceiver-lite fusion.
        
        Args:
            audio_tokens: [B, 8, 512] - Audio segment tokens
            video_tokens: [B, 8, 768] - Video segment tokens
        
        Returns:
            fused_embedding: [B, 512] - Fused representation
            aux_logits_a: [B, 8] - Auxiliary logits for audio (None if gating disabled)
            aux_logits_v: [B, 8] - Auxiliary logits for video (None if gating disabled)
        """
        B = audio_tokens.shape[0]
        
        # Step 1: Shared projection
        # A_proj: [B, 8, 512]
        # V_proj: [B, 8, 512]
        A_proj = self.audio_proj(audio_tokens)
        V_proj = self.video_proj(video_tokens)
        
        aux_logits_a = None
        aux_logits_v = None
        
        # Step 2: Optional entropy-based modality gating
        if self.use_entropy_gating:
            # Compute auxiliary logits from mean-pooled features
            # mean(A_proj): [B, 512] → logits_a: [B, 8]
            # mean(V_proj): [B, 512] → logits_v: [B, 8]
            A_mean = A_proj.mean(dim=1)  # [B, 512]
            V_mean = V_proj.mean(dim=1)  # [B, 512]
            
            aux_logits_a = self.aux_head_audio(A_mean)  # [B, 8]
            aux_logits_v = self.aux_head_video(V_mean)  # [B, 8]
            
            # Compute entropy: H = -sum(p * log(p))
            # p: [B, 8] - softmax probabilities
            p_a = F.softmax(aux_logits_a, dim=-1)  # [B, 8]
            p_v = F.softmax(aux_logits_v, dim=-1)  # [B, 8]
            
            # Entropy: [B]
            H_a = -(p_a * torch.log(p_a + 1e-8)).sum(dim=-1)  # [B]
            H_v = -(p_v * torch.log(p_v + 1e-8)).sum(dim=-1)  # [B]
            
            # Confidence: c = exp(-H)
            c_a = torch.exp(-H_a)  # [B]
            c_v = torch.exp(-H_v)  # [B]
            
            # Normalize gates: g_a = c_a / (c_a + c_v)
            total_conf = c_a + c_v + 1e-8  # [B]
            g_a = c_a / total_conf  # [B]
            g_v = c_v / total_conf  # [B]
            
            # Apply gates: [B] → [B, 1, 1]
            g_a = g_a.view(B, 1, 1)  # [B, 1, 1]
            g_v = g_v.view(B, 1, 1)  # [B, 1, 1]
            
            # Apply gating
            A_proj = A_proj * g_a  # [B, 8, 512]
            V_proj = V_proj * g_v  # [B, 8, 512]
        
        # Step 3: Bottleneck latent fusion tokens
        # Concatenate modality tokens: X = concat(A_proj, V_proj)
        # X: [B, 16, 512]
        X = torch.cat([A_proj, V_proj], dim=1)  # [B, 16, 512]
        
        # Create learnable latent tokens
        # Z: [B, K, 512] where K = num_latents
        Z = self.latent_tokens.expand(B, -1, -1)  # [B, 8, 512]
        
        # Cross-attention: Z attends to X
        # Z_out: [B, 8, 512]
        Z_out, _ = self.cross_attn(
            query=Z,      # [B, 8, 512]
            key=X,        # [B, 16, 512]
            value=X       # [B, 16, 512]
        )  # [B, 8, 512]
        
        # Step 4: Pool to get final embedding
        # F = mean(Z_out, dim=1): [B, 512]
        fused_embedding = Z_out.mean(dim=1)  # [B, 512]
        
        # Final normalization
        fused_embedding = self.norm(fused_embedding)  # [B, 512]
        
        return fused_embedding, aux_logits_a, aux_logits_v


class FusionClassifier(nn.Module):
    """
    MLP classifier head for emotion classification.
    
    Args:
        input_dim (int): Input dimension (default: 512)
        hidden_dim (int): Hidden dimension (default: 256)
        num_classes (int): Number of emotion classes (default: 8)
        dropout (float): Dropout rate (default: 0.3)
    """
    
    def __init__(self, input_dim=512, hidden_dim=256, num_classes=8, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, input_dim]
        
        Returns:
            logits: [B, num_classes]
        """
        return self.classifier(x)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    # Test the entropy-gated perceiver-lite fusion module
    print("Testing Entropy-Gated Perceiver-lite Fusion Module")
    print("=" * 70)
    
    # Create dummy inputs matching actual encoder outputs
    batch_size = 4
    num_segments = 8
    audio_dim = 512  # FastConformer output
    video_dim = 768  # SigLIP2 output
    
    audio_tokens = torch.randn(batch_size, num_segments, audio_dim)
    video_tokens = torch.randn(batch_size, num_segments, video_dim)
    
    print(f"\nInput shapes:")
    print(f"  Audio tokens: {audio_tokens.shape}  (FastConformer + Segment Attention)")
    print(f"  Video tokens: {video_tokens.shape}  (SigLIP2 + ROI + Temporal)")
    
    # Test with entropy gating enabled
    print(f"\n{'='*70}")
    print("Configuration: Entropy-Gated Perceiver-lite (RECOMMENDED)")
    print("-" * 70)
    
    fusion = SegmentCrossModalFusion(
        audio_dim=512,
        video_dim=768,
        shared_dim=512,
        num_segments=8,
        num_latents=8,
        num_heads=8,
        dropout=0.1,
        num_classes=8,
        use_entropy_gating=True
    )
    
    classifier = FusionClassifier(
        input_dim=512,
        hidden_dim=256,
        num_classes=8,
        dropout=0.3
    )
    
    # Forward pass
    fused_embedding, aux_logits_a, aux_logits_v = fusion(audio_tokens, video_tokens)
    logits = classifier(fused_embedding)
    
    print(f"Output shapes:")
    print(f"  Fused embedding: {fused_embedding.shape}")
    print(f"  Auxiliary logits (audio): {aux_logits_a.shape}")
    print(f"  Auxiliary logits (video): {aux_logits_v.shape}")
    print(f"  Final logits: {logits.shape}")
    
    # Count parameters
    fusion_params = sum(p.numel() for p in fusion.parameters())
    classifier_params = sum(p.numel() for p in classifier.parameters())
    print(f"\nParameters:")
    print(f"  Fusion module: {fusion_params:,}")
    print(f"  Classifier: {classifier_params:,}")
    print(f"  Total: {fusion_params + classifier_params:,}")
    
    # Test without entropy gating
    print(f"\n{'='*70}")
    print("Configuration: Perceiver-lite (No Entropy Gating)")
    print("-" * 70)
    
    fusion_no_gate = SegmentCrossModalFusion(
        audio_dim=512,
        video_dim=768,
        shared_dim=512,
        num_segments=8,
        num_latents=8,
        num_heads=8,
        dropout=0.1,
        num_classes=8,
        use_entropy_gating=False
    )
    
    fused_embedding_ng, aux_a_ng, aux_v_ng = fusion_no_gate(audio_tokens, video_tokens)
    logits_ng = classifier(fused_embedding_ng)
    
    print(f"Output shapes:")
    print(f"  Fused embedding: {fused_embedding_ng.shape}")
    print(f"  Auxiliary logits (audio): {aux_a_ng}")
    print(f"  Auxiliary logits (video): {aux_v_ng}")
    print(f"  Final logits: {logits_ng.shape}")
    
    fusion_ng_params = sum(p.numel() for p in fusion_no_gate.parameters())
    print(f"\nParameters:")
    print(f"  Fusion module: {fusion_ng_params:,}")
    
    print("\n" + "=" * 70)
    print("✓ All tests passed!")
    print("=" * 70)
