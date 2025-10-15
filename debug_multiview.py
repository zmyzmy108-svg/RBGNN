#!/usr/bin/env python3
"""
Debug multi-view recovery to understand why views are identical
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

def debug_candidate_recovery():
    """Debug the candidate edge recovery process"""
    print("Debugging candidate edge recovery...")
    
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
    
    # Create a simple test case
    num_nodes = 10
    x = torch.randn(num_nodes, 96)
    
    # Create a simple graph
    edge_list = [[0, 1], [1, 2], [2, 3], [3, 0], [1, 3]]
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    batch = torch.zeros(num_nodes, dtype=torch.long)
    
    print(f"Original graph: {num_nodes} nodes, {edge_index.shape[1]} edges")
    
    with torch.no_grad():
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"Refined graph: {edge_index_star.shape[1]} edges")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        print(f"Confidence: {c.squeeze().tolist()}")
        
        # Debug the recovery process step by step
        from torch_geometric.utils import to_dense_adj, dense_to_sparse
        
        adj_dense = to_dense_adj(edge_index_star, batch)  # [G, Nmax, Nmax]
        offsets, sizes = model._get_offsets(batch)
        
        print(f"Adjacency shape: {adj_dense.shape}")
        print(f"Graph sizes: {sizes}")
        
        node_offset = 0
        for g in range(sizes.size(0)):
            g_N = int(sizes[g].item())
            if g_N <= 0:
                continue
                
            print(f"\nProcessing graph {g} with {g_N} nodes")
            g_adj = adj_dense[g, :g_N, :g_N].float()
            g_c = c[node_offset: node_offset + g_N].view(-1)
            
            print(f"Original adjacency:\n{g_adj}")
            print(f"Confidence values: {g_c.tolist()}")
            
            # Check candidate mask
            candidate_mask = (g_adj == 0).float()
            candidate_mask.fill_diagonal_(0.0)
            print(f"Candidate mask:\n{candidate_mask}")
            print(f"Number of candidates: {candidate_mask.sum().item()}")
            
            # Check probability calculation (simplified version)
            c_max = g_c.max()
            c_mean = g_c.mean()
            c_std = g_c.std()
            
            # Create base probability using confidence
            c_ij = g_c.unsqueeze(0) + g_c.unsqueeze(1)
            # Normalize confidence to [0, 1] range
            c_norm = (c_ij - c_mean) / (c_std + 1e-8)
            base_prob = torch.sigmoid(c_norm * model.theta)
            
            # Use a fixed base probability to ensure sampling
            base_prob = torch.full_like(base_prob, 0.3)  # 30% base probability
            
            print(f"c_max: {c_max:.4f}, c_mean: {c_mean:.4f}")
            print(f"Probability matrix:\n{base_prob}")
            print(f"Probability range: [{base_prob.min():.4f}, {base_prob.max():.4f}]")
            
            # Check sampling probabilities
            sample_probs = base_prob * candidate_mask
            print(f"Sample probabilities:\n{sample_probs}")
            print(f"Sample prob range: [{sample_probs.min():.4f}, {sample_probs.max():.4f}]")
            print(f"Non-zero sample probs: {(sample_probs > 0).sum().item()}")
            
            # Test sampling for different views
            print(f"\nTesting sampling for {model.M} views:")
            for m in range(model.M):
                torch.manual_seed(m * 42 + g)  # Different seed for each view and graph
                bern = torch.bernoulli(sample_probs)
                print(f"View {m} bernoulli samples:\n{bern}")
                print(f"View {m} new edges: {bern.sum().item()}")
                
                A_P_m = g_adj + bern * candidate_mask
                print(f"View {m} final adjacency:\n{A_P_m}")
                
                # Check if views are different
                if m > 0:
                    prev_bern = torch.bernoulli(sample_probs)
                    is_different = not torch.equal(bern, prev_bern)
                    print(f"View {m} different from previous: {is_different}")
            
            node_offset += g_N

if __name__ == "__main__":
    print("=== Debug Multi-view Recovery ===\n")
    
    debug_candidate_recovery()
    
    print("\n=== Debug completed! ===")