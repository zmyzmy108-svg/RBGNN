#!/usr/bin/env python3
"""
Test multi-view recovery with sparse graphs to ensure different views are created
"""

import sys
import os
import torch
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import RSCRNet
from utils.configures import args
from torch_geometric.data import Data

def test_sparse_multiview():
    """Test multi-view recovery with sparse graphs"""
    print("Testing multi-view recovery with sparse graphs...")
    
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
    
    # Create a sparse graph (tree-like structure)
    num_nodes = 30
    x = torch.randn(num_nodes, 96)
    
    # Create a tree structure (very sparse)
    edge_list = []
    for i in range(1, num_nodes):
        parent = (i - 1) // 2  # Binary tree structure
        edge_list.append([parent, i])
        edge_list.append([i, parent])  # bidirectional
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    print(f"Original graph: {num_nodes} nodes, {edge_index.shape[1]} edges")
    print(f"Graph density: {edge_index.shape[1] / (num_nodes * (num_nodes - 1)):.4f}")
    
    with torch.no_grad():
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"Refined graph: {edge_index_star.shape[1]} edges")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        print(f"Confidence range: [{c.min():.4f}, {c.max():.4f}]")
        
        # Debug: Check candidate mask
        adj_dense = torch.zeros((1, num_nodes, num_nodes))
        adj_dense[0, edge_index[0], edge_index[1]] = 1
        candidate_mask = (adj_dense[0] == 0).float()
        candidate_mask.fill_diagonal_(0.0)
        num_candidates = candidate_mask.sum().item()
        print(f"Number of candidate positions: {num_candidates}")
        print(f"Candidate ratio: {num_candidates / (num_nodes * (num_nodes - 1)):.4f}")
        
        # Test multi-view recovery
        edge_views = model.candidate_edge_recovery(edge_index_star, c, batch)
        print(f"Created {len(edge_views)} views")
        
        # Analyze view differences
        edges_per_view = [view.shape[1] for view in edge_views]
        print(f"Edges per view: {edges_per_view}")
        
        # Check if views have different numbers of edges
        unique_edge_counts = len(set(edges_per_view))
        print(f"Unique edge counts: {unique_edge_counts}")
        
        if unique_edge_counts > 1:
            print("✓ Views have different numbers of edges!")
        else:
            print("⚠ All views have the same number of edges")
        
        # Check edge content differences
        edge_sets = [set(zip(view[0].tolist(), view[1].tolist())) for view in edge_views]
        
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
            
            # Views are considered different if average similarity < 0.95
            views_are_different = avg_similarity < 0.95
            print(f"Views are significantly different: {views_are_different}")
            
            if views_are_different:
                print("✓ Multi-view recovery successfully creates different views!")
            else:
                print("⚠ Views are still quite similar")
        else:
            print("⚠ Could not compute similarities")
        
        # Test full forward pass
        data = Data(x=x, edge_index=edge_index, batch=batch)
        output = model(data)
        
        if len(output) == 4:
            logits, L_C, L_align, refined_x = output
            print(f"✓ Model returns 4-tuple: logits{logits.shape}, L_C={L_C.item():.4f}, L_align={L_align.item():.4f}")
        else:
            print(f"✗ Model returns {len(output)}-tuple instead of 4-tuple")

def test_very_sparse_multiview():
    """Test with very sparse graph (chain structure)"""
    print("\nTesting with very sparse chain graph...")
    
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
    
    # Create a chain structure (very sparse)
    num_nodes = 20
    x = torch.randn(num_nodes, 96)
    
    # Create a chain
    edge_list = []
    for i in range(num_nodes - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])  # bidirectional
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    print(f"Chain graph: {num_nodes} nodes, {edge_index.shape[1]} edges")
    print(f"Graph density: {edge_index.shape[1] / (num_nodes * (num_nodes - 1)):.4f}")
    
    with torch.no_grad():
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"Refined graph: {edge_index_star.shape[1]} edges")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        
        # Test multi-view recovery
        edge_views = model.candidate_edge_recovery(edge_index_star, c, batch)
        print(f"Created {len(edge_views)} views")
        
        # Analyze view differences
        edges_per_view = [view.shape[1] for view in edge_views]
        print(f"Edges per view: {edges_per_view}")
        
        # Check if views have different numbers of edges
        unique_edge_counts = len(set(edges_per_view))
        print(f"Unique edge counts: {unique_edge_counts}")
        
        if unique_edge_counts > 1:
            print("✓ Chain graph: Views have different numbers of edges!")
        else:
            print("⚠ Chain graph: All views have the same number of edges")

if __name__ == "__main__":
    print("=== Sparse Multi-view Recovery Test ===\n")
    
    test_sparse_multiview()
    test_very_sparse_multiview()
    
    print("\n=== Test completed! ===")