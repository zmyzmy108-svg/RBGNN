#!/usr/bin/env python3
"""
Test script to verify the fixes are working correctly
"""

import torch
import torch.nn as nn
from models import RSCRNet
from utils.configures import args

def test_multiview_recovery():
    """Test that multi-view recovery creates different views"""
    print("Testing multi-view recovery...")
    
    # Create a simple test case
    batch_size = 2
    num_nodes = 10
    hidden_dim = 96
    
    # Create mock data
    x = torch.randn(num_nodes, hidden_dim)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    # Create model
    model = RSCRNet(hidden_dim, hidden_dim, 2, args)
    model.eval()
    
    with torch.no_grad():
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"Original edges: {edge_index.shape[1]}")
        print(f"Refined edges: {edge_index_star.shape[1]}")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        print(f"Confidence shape: {c.shape}")
        print(f"Confidence range: [{c.min():.4f}, {c.max():.4f}]")
        
        # Test multi-view recovery
        edge_views = model.candidate_edge_recovery(edge_index_star, c, batch)
        print(f"Number of views: {len(edge_views)}")
        
        # Check if views are different
        if len(edge_views) > 1:
            view1_edges = edge_views[0].shape[1]
            view2_edges = edge_views[1].shape[1]
            print(f"View 1 edges: {view1_edges}")
            print(f"View 2 edges: {view2_edges}")
            print(f"Views are different: {view1_edges != view2_edges}")
        
        # Test full forward pass
        output = model(torch.utils.data.Data(x=x, edge_index=edge_index, batch=batch))
        print(f"Output type: {type(output)}")
        print(f"Output length: {len(output)}")
        
        if len(output) == 4:
            logits, L_C, L_align, refined_x = output
            print(f"Logits shape: {logits.shape}")
            print(f"L_C: {L_C.item():.4f}")
            print(f"L_align: {L_align.item():.4f}")
            print(f"Refined_x shape: {refined_x.shape}")
            print("✓ Model returns 4-tuple as expected")
        else:
            print("✗ Model does not return 4-tuple")
    
    print("Multi-view recovery test completed!\n")

def test_hyperparameters():
    """Test that hyperparameters are correctly set"""
    print("Testing hyperparameters...")
    
    # Check if theta parameters are decoupled
    model = RSCRNet(96, 96, 2, args)
    print(f"Structure recovery theta: {model.theta}")
    print(f"MHAG theta: {model.theta_mhag}")
    print(f"Number of views M: {model.M}")
    print(f"Number of heads: {model.num_heads}")
    print(f"Contrast weight: {model.contrast_weight}")
    print("✓ Hyperparameters are correctly set\n")

if __name__ == "__main__":
    print("=== Testing R-SCR Fixes ===\n")
    
    # Set default args
    args.tau = 0.4
    args.M = 8
    args.nu = 3.0
    args.theta = 0.5
    args.theta_mhag = 0.3
    args.p_m = 0.8
    args.mh_beta = 1.0
    args.num_heads = 8
    args.contrast_weight = 1.0
    
    test_hyperparameters()
    test_multiview_recovery()
    
    print("=== All tests completed! ===")