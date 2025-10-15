#!/usr/bin/env python3
"""
Test to verify multi-view recovery creates truly different views
"""

import sys
import os
import torch
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import RSCRNet
from utils.configures import args

def test_multiview_differences():
    """Test that multi-view recovery creates different views with larger graphs"""
    print("Testing multi-view differences with larger graphs...")
    
    # Set parameters
    args.tau = 0.4
    args.M = 8
    args.theta = 0.5
    args.theta_mhag = 0.3
    args.num_heads = 8
    args.contrast_weight = 1.0
    args.p_m = 0.8
    
    model = RSCRNet(96, 96, 2, args)
    model.eval()
    
    # Create larger test data
    num_nodes = 50
    x = torch.randn(num_nodes, 96)
    
    # Create a more complex graph structure
    edge_list = []
    for i in range(num_nodes):
        # Connect to next few nodes (ring structure)
        for j in range(1, 4):
            if i + j < num_nodes:
                edge_list.append([i, i + j])
                edge_list.append([i + j, i])  # bidirectional
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    print(f"Original graph: {num_nodes} nodes, {edge_index.shape[1]} edges")
    
    with torch.no_grad():
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"Refined graph: {edge_index_star.shape[1]} edges")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        print(f"Confidence range: [{c.min():.4f}, {c.max():.4f}]")
        
        # Test multi-view recovery
        edge_views = model.candidate_edge_recovery(edge_index_star, c, batch)
        print(f"Created {len(edge_views)} views")
        
        # Analyze view differences
        edges_per_view = [view.shape[1] for view in edge_views]
        print(f"Edges per view: {edges_per_view}")
        
        # Check if views have different numbers of edges
        unique_edge_counts = len(set(edges_per_view))
        print(f"Unique edge counts: {unique_edge_counts}")
        
        # Check edge content differences
        edge_sets = [set(zip(view[0].tolist(), view[1].tolist())) for view in edge_views]
        print(f"Edge sets created: {len(edge_sets)}")
        
        # Calculate pairwise Jaccard similarity
        similarities = []
        for i in range(len(edge_sets)):
            for j in range(i + 1, len(edge_sets)):
                set1, set2 = edge_sets[i], edge_sets[j]
                intersection = len(set1 & set2)
                union = len(set1 | set2)
                jaccard = intersection / union if union > 0 else 0
                similarities.append(jaccard)
        
        if similarities:
            avg_similarity = np.mean(similarities)
            max_similarity = np.max(similarities)
            min_similarity = np.min(similarities)
            print(f"Jaccard similarity - Avg: {avg_similarity:.4f}, Min: {min_similarity:.4f}, Max: {max_similarity:.4f}")
            
            # Views are considered different if average similarity < 0.9
            views_are_different = avg_similarity < 0.9
            print(f"Views are significantly different: {views_are_different}")
            
            if views_are_different:
                print("✓ Multi-view recovery successfully creates different views!")
            else:
                print("⚠ Views are still quite similar - may need more complex graph structure")
        else:
            print("⚠ Could not compute similarities")
        
        # Test full forward pass
        from torch_geometric.data import Data
        data = Data(x=x, edge_index=edge_index, batch=batch)
        output = model(data)
        
        if len(output) == 4:
            logits, L_C, L_align, refined_x = output
            print(f"✓ Model returns 4-tuple: logits{L_C.shape}, L_C={L_C.item():.4f}, L_align={L_align.item():.4f}")
        else:
            print(f"✗ Model returns {len(output)}-tuple instead of 4-tuple")

def test_parameter_decoupling():
    """Test that theta parameters are properly decoupled"""
    print("\nTesting parameter decoupling...")
    
    # Test with different theta values
    args.theta = 0.7  # Structure recovery
    args.theta_mhag = 0.2  # MHAG gating
    
    model = RSCRNet(96, 96, 2, args)
    
    print(f"Structure recovery theta: {model.theta}")
    print(f"MHAG theta: {model.theta_mhag}")
    print(f"Parameters are decoupled: {model.theta != model.theta_mhag}")
    
    # Check MHAG uses the correct theta
    print(f"MHAG theta value: {model.mhag.theta}")

if __name__ == "__main__":
    print("=== Multi-view Recovery Test ===\n")
    
    test_multiview_differences()
    test_parameter_decoupling()
    
    print("\n=== Test completed! ===")