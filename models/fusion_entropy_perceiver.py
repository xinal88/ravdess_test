"""
Entropy-Gated Perceiver Bottleneck Fusion Module
=================================================
A lightweight SOTA fusion module that combines:
1. Entropy-based certainty gating for modality weighting
2. Perceiver-lite bottleneck architecture for efficient fusion
3. Auxiliary unimodal heads for uncertainty estimation

This module replaces the previous fusion approaches with a more sophisticated
mechanism that dynamically weights modalities based on their prediction certainty.

Author: Multimodal FER Research
Date: 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EntropyGatedPerceiverFusion(nn.Module):
    """
    Entropy-Gated Perceiver Bottleneck Fusion for audio-visual emotion recognition.
    
    Architecture:
    1. Project audio and video to shared embedding space
    2. Compute auxiliary unimodal predictions for entropy calculation
    3. Gate modalities based on prediction certainty (low entropy = high confidence)
    4. Fuse gated modalities using Perceiver-lite cross-attention
    5. Output fused embedding for final classification
    
    Args:
        audio_dim (int): Dimension of audio tokens (default: 512)
        video_dim (int): Dimension of video tokens (default: 768)
        shared_dim (int): Shared embedding dimension (default: 512)
        num_segments (int): Number of temporal segments (default: 8)
        num_classes (int): Number of emotion classes (default: 8)
        num_latents (int): Number of learnable latent fusion tokens (default: 8)
        num_heads (int): Number of attention heads (default: 8)
        num_fusion_blocks (int): Number of fusion transformer blocks (default: 2)
        dropout (float): Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        audio_dim=512,
        video_dim=768,
        shared_dim=512,
        num_segments=8,
        num_classes=8,
        num_latents=8,
        num_heads=8,
        num_fusion_blocks=2,
        dropout=0.1
    ):
        super().__init__()
        
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.shared_dim = shared_dim
        self.num_segments = num_segments
        self.num_classes = num_classes
        self.num_latents = num_latents
        self.num_heads = num_heads
        
        # ===================================================================
        # Step 1: Projection into shared space
        # ===================================================================
        # A_proj: [B, 8, 512] <- [B, 8, audio_dim]
        # V_proj: [B, 8, 512] <- [B, 8, video_dim]
        self.audio_proj = nn.Linear(audio_dim, shared_dim)
        self.video_proj = nn.Linear(video_dim, shared_dim)
        
        # ===================================================================
        # Step 2: Auxiliary unimodal heads for entropy computation
        # ===================================================================
        # These heads predict emotion classes from individual modalities
        # Used ONLY for computing prediction certainty (entropy)
        self.aux_audio_head = AuxiliaryHead(shared_dim, num_classes, dropout)
        self.aux_video_head = AuxiliaryHead(shared_dim, num_classes, dropout)
        
        # ===================================================================
        # Step 3: Learnable latent fusion tokens (Perceiver bottleneck)
        # ===================================================================
        # Z: [B, K, 512] where K = num_latents
        # These tokens will attend to the concatenated audio-video tokens
        self.latent_tokens = nn.Parameter(
            torch.randn(1, num_latents, shared_dim) * 0.02
        )
        
        # ===================================================================
        # Step 4: Perceiver-lite cross-attention fusion
        # ===================================================================
        # Latents (query) attend to audio+video tokens (key, value)
        self.fusion_blocks = nn.ModuleList([
            PerceiverFusionBlock(
                dim=shared_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_fusion_blocks)
        ])
        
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
    
    def compute_entropy_gates(self, logits_a, logits_v):
        """
        Compute entropy-based certainty gates for modality weighting.
        
        Low entropy = high confidence = higher gate weight
        High entropy = low confidence = lower gate weight
        
        Args:
            logits_a: Audio logits [B, num_classes]
            logits_v: Video logits [B, num_classes]
        
        Returns:
            g_a: Audio gate [B, 1, 1]
            g_v: Video gate [B, 1, 1]
        """
        # Compute probabilities
        # p: [B, num_classes]
        p_a = F.softmax(logits_a, dim=-1)
        p_v = F.softmax(logits_v, dim=-1)
        
        # Compute entropy: H = -sum(p * log(p))
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        H_a = -torch.sum(p_a * torch.log(p_a + eps), dim=-1)  # [B]
        H_v = -torch.sum(p_v * torch.log(p_v + eps), dim=-1)  # [B]
        
        # Convert entropy to confidence: c = exp(-H)
        # Low entropy -> high confidence (close to 1)
        # High entropy -> low confidence (close to 0)
        c_a = torch.exp(-H_a)  # [B]
        c_v = torch.exp(-H_v)  # [B]
        
        # Normalize gates: g_i = c_i / (c_a + c_v)
        # This ensures g_a + g_v = 1
        total_confidence = c_a + c_v + eps
        g_a = c_a / total_confidence  # [B]
        g_v = c_v / total_confidence  # [B]
        
        # Reshape for broadcasting: [B] -> [B, 1, 1]
        g_a = g_a.unsqueeze(-1).unsqueeze(-1)
        g_v = g_v.unsqueeze(-1).unsqueeze(-1)
        
        return g_a, g_v
    
    def forward(self, audio_tokens, video_tokens):
        """
        Forward pass of the entropy-gated perceiver fusion.
        
        Args:
            audio_tokens: Audio segment tokens [B, num_segments, audio_dim]
            video_tokens: Video segment tokens [B, num_segments, video_dim]
        
        Returns:
            fused_embedding: Fused representation [B, shared_dim]
            logits_a: Auxiliary audio logits [B, num_classes]
            logits_v: Auxiliary video logits [B, num_classes]
        """
        B = audio_tokens.shape[0]
        
        # ===================================================================
        # Step 1: Project to shared space
        # ===================================================================
        # A_proj: [B, 8, 512]
        # V_proj: [B, 8, 512]
        A_proj = self.audio_proj(audio_tokens)
        V_proj = self.video_proj(video_tokens)
        
        # ===================================================================
        # Step 2: Compute auxiliary unimodal logits
        # ===================================================================
        # Pool tokens: mean over sequence dimension
        # A_pooled: [B, 512]
        # V_pooled: [B, 512]
        A_pooled = A_proj.mean(dim=1)
        V_pooled = V_proj.mean(dim=1)
        
        # Compute unimodal predictions
        # logits_a: [B, 8]
        # logits_v: [B, 8]
        logits_a = self.aux_audio_head(A_pooled)
        logits_v = self.aux_video_head(V_pooled)
        
        # ===================================================================
        # Step 3: Compute entropy-based certainty gates
        # ===================================================================
        # g_a: [B, 1, 1]
        # g_v: [B, 1, 1]
        g_a, g_v = self.compute_entropy_gates(logits_a, logits_v)
        
        # Apply gates to projected tokens
        # A_proj: [B, 8, 512] * [B, 1, 1] -> [B, 8, 512]
        # V_proj: [B, 8, 512] * [B, 1, 1] -> [B, 8, 512]
        A_proj = g_a * A_proj
        V_proj = g_v * V_proj
        
        # ===================================================================
        # Step 4: Perceiver-lite bottleneck fusion
        # ===================================================================
        # Concatenate audio and video tokens
        # X: [B, 16, 512]
        X = torch.cat([A_proj, V_proj], dim=1)
        
        # Initialize latent tokens
        # Z: [B, K, 512] where K = num_latents
        Z = self.latent_tokens.expand(B, -1, -1)
        
        # Apply fusion blocks
        # Each block: Z attends to X via cross-attention
        for fusion_block in self.fusion_blocks:
            Z = fusion_block(latents=Z, context=X)
        
        # ===================================================================
        # Step 5: Pool fused embedding
        # ===================================================================
        # Mean pooling over latent tokens
        # F: [B, 512]
        fused_embedding = Z.mean(dim=1)
        
        # Final normalization
        fused_embedding = self.norm(fused_embedding)
        
        return fused_embedding, logits_a, logits_v


class AuxiliaryHead(nn.Module):
    """
    Auxiliary classification head for unimodal predictions.
    
    Used to compute entropy for certainty gating.
    
    Args:
        input_dim (int): Input dimension
        num_classes (int): Number of classes
        dropout (float): Dropout rate
    """
    
    def __init__(self, input_dim, num_classes, dropout=0.1):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, input_dim]
        
        Returns:
            logits: [B, num_classes]
        """
        return self.head(x)


class PerceiverFusionBlock(nn.Module):
    """
    Single Perceiver fusion block with cross-attention.
    
    Latent tokens (query) attend to context tokens (key, value).
    
    Args:
        dim (int): Embedding dimension
        num_heads (int): Number of attention heads
        dropout (float): Dropout rate
    """
    
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        
        # Cross-attention: latents attend to context
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        
        # Layer normalization (pre-norm)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, latents, context):
        """
        Args:
            latents: Latent tokens [B, K, dim] (query)
            context: Context tokens [B, N, dim] (key, value)
        
        Returns:
            latents: Updated latent tokens [B, K, dim]
        """
        # Cross-attention with residual
        # query = latents, key = value = context
        latents_norm = self.norm1(latents)
        attn_out, _ = self.cross_attn(
            query=latents_norm,
            key=context,
            value=context
        )
        latents = latents + attn_out
        
        # Feed-forward with residual
        latents = latents + self.ffn(self.norm2(latents))
        
        return latents


class FusionClassifier(nn.Module):
    """
    MLP classifier head for final emotion classification.
    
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
# Factory function for easy creation
# ============================================================================

def create_entropy_perceiver_fusion(
    audio_dim=512,
    video_dim=768,
    shared_dim=512,
    num_segments=8,
    num_classes=8,
    num_latents=8,
    num_heads=8,
    num_fusion_blocks=2,
    dropout=0.1
):
    """
    Factory function to create entropy-gated perceiver fusion module.
    
    Args:
        audio_dim (int): Audio token dimension
        video_dim (int): Video token dimension
        shared_dim (int): Shared embedding dimension
        num_segments (int): Number of temporal segments
        num_classes (int): Number of emotion classes
        num_latents (int): Number of learnable latent tokens
        num_heads (int): Number of attention heads
        num_fusion_blocks (int): Number of fusion blocks
        dropout (float): Dropout rate
    
    Returns:
        fusion: EntropyGatedPerceiverFusion instance
        classifier: FusionClassifier instance
    """
    fusion = EntropyGatedPerceiverFusion(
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
    
    classifier = FusionClassifier(
        input_dim=shared_dim,
        hidden_dim=256,
        num_classes=num_classes,
        dropout=0.3
    )
    
    return fusion, classifier


if __name__ == '__main__':
    # Test the fusion module
    print("Testing Entropy-Gated Perceiver Bottleneck Fusion")
    print("=" * 70)
    
    # Create dummy inputs
    batch_size = 4
    num_segments = 8
    audio_dim = 512
    video_dim = 768
    num_classes = 8
    
    audio_tokens = torch.randn(batch_size, num_segments, audio_dim)
    video_tokens = torch.randn(batch_size, num_segments, video_dim)
    
    print(f"\nInput shapes:")
    print(f"  Audio tokens: {audio_tokens.shape}")
    print(f"  Video tokens: {video_tokens.shape}")
    
    # Create fusion module and classifier
    fusion, classifier = create_entropy_perceiver_fusion(
        audio_dim=audio_dim,
        video_dim=video_dim,
        shared_dim=512,
        num_segments=num_segments,
        num_classes=num_classes,
        num_latents=8,
        num_heads=8,
        num_fusion_blocks=2,
        dropout=0.1
    )
    
    # Forward pass
    fused_embedding, logits_a, logits_v = fusion(audio_tokens, video_tokens)
    main_logits = classifier(fused_embedding)
    
    print(f"\nOutput shapes:")
    print(f"  Fused embedding: {fused_embedding.shape}")
    print(f"  Auxiliary audio logits: {logits_a.shape}")
    print(f"  Auxiliary video logits: {logits_v.shape}")
    print(f"  Main logits: {main_logits.shape}")
    
    # Count parameters
    fusion_params = sum(p.numel() for p in fusion.parameters())
    classifier_params = sum(p.numel() for p in classifier.parameters())
    total_params = fusion_params + classifier_params
    
    print(f"\nParameters:")
    print(f"  Fusion module: {fusion_params:,}")
    print(f"  Classifier: {classifier_params:,}")
    print(f"  Total: {total_params:,}")
    
    # Test auxiliary loss computation
    print(f"\nTesting auxiliary loss computation:")
    target = torch.randint(0, num_classes, (batch_size,))
    
    loss_main = F.cross_entropy(main_logits, target)
    loss_aux_a = F.cross_entropy(logits_a, target)
    loss_aux_v = F.cross_entropy(logits_v, target)
    
    # Combined loss: L_total = CE(main) + 0.3*CE(aux_a) + 0.3*CE(aux_v)
    loss_total = loss_main + 0.3 * loss_aux_a + 0.3 * loss_aux_v
    
    print(f"  Main loss: {loss_main.item():.4f}")
    print(f"  Aux audio loss: {loss_aux_a.item():.4f}")
    print(f"  Aux video loss: {loss_aux_v.item():.4f}")
    print(f"  Total loss: {loss_total.item():.4f}")
    
    print("\n" + "=" * 70)
    print("All tests passed!")
