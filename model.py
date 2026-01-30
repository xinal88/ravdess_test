'''
This code is based on https://github.com/okankop/Efficient-3DCNNs
Updated to support segment-aware cross-modal fusion and entropy-gated perceiver fusion
'''

from torch import nn

from models import multimodalcnn, multimodalcnn_segment_fusion, multimodalcnn_entropy_perceiver

def generate_model(opt):
    assert opt.model in ['multimodalcnn', 'multimodalcnn_segment', 'multimodalcnn_entropy']

    if opt.model == 'multimodalcnn':   
        model = multimodalcnn.MultiModalCNN(
            opt.n_classes, 
            fusion=opt.fusion, 
            seq_length=opt.sample_duration, 
            pretr_ef=opt.pretrain_path, 
            num_heads=opt.num_heads
        )
    
    elif opt.model == 'multimodalcnn_segment':
        # Segment-aware cross-modal fusion model
        fusion_config = getattr(opt, 'fusion_config', 'baseline')
        num_segments = getattr(opt, 'num_segments', 8)
        
        model = multimodalcnn_segment_fusion.create_multimodal_segment_fusion(
            num_classes=opt.n_classes,
            seq_length=opt.sample_duration,
            pretr_ef=opt.pretrain_path,
            num_segments=num_segments,
            fusion_config=fusion_config
        )
        
        print(f"Created MultiModalCNN with Segment Fusion:")
        print(f"  - Fusion config: {fusion_config}")
        print(f"  - Num segments: {num_segments}")
    
    elif opt.model == 'multimodalcnn_entropy':
        # NEW: Entropy-Gated Perceiver Bottleneck Fusion model
        num_segments = getattr(opt, 'num_segments', 8)
        num_latents = getattr(opt, 'num_latents', 8)
        num_heads = getattr(opt, 'num_heads', 8)
        num_fusion_blocks = getattr(opt, 'num_fusion_blocks', 2)
        shared_dim = getattr(opt, 'shared_dim', 512)
        dropout = getattr(opt, 'dropout', 0.1)
        
        model = multimodalcnn_entropy_perceiver.create_multimodal_entropy_perceiver(
            num_classes=opt.n_classes,
            seq_length=opt.sample_duration,
            pretr_ef=opt.pretrain_path,
            num_segments=num_segments,
            num_latents=num_latents,
            num_heads=num_heads,
            num_fusion_blocks=num_fusion_blocks,
            shared_dim=shared_dim,
            dropout=dropout
        )
        
        print(f"Created MultiModalCNN with Entropy-Gated Perceiver Fusion:")
        print(f"  - Num segments: {num_segments}")
        print(f"  - Num latents: {num_latents}")
        print(f"  - Num heads: {num_heads}")
        print(f"  - Num fusion blocks: {num_fusion_blocks}")
        print(f"  - Shared dim: {shared_dim}")

    if opt.device != 'cpu':
        model = model.to(opt.device)
        model = nn.DataParallel(model, device_ids=None)
        pytorch_total_params = sum(p.numel() for p in model.parameters() if
                               p.requires_grad)
        print("Total number of trainable parameters: ", pytorch_total_params)
        
    
    return model, model.parameters()
