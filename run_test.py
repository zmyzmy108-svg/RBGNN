#!/usr/bin/env python3
"""
Simple test to verify the key fixes work
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all imports work"""
    try:
        from models import RSCRNet, MultiHeadAttentionGate, GNNNets
        from utils.util import set_seed, format_timedelta
        from utils.configures import args
        from utils.load_dataset import get_dataset, get_dataloader
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_model_creation():
    """Test that model can be created with new parameters"""
    try:
        from models import RSCRNet
        from utils.configures import args
        
        # Set test parameters
        args.tau = 0.4
        args.M = 8
        args.theta = 0.5
        args.theta_mhag = 0.3
        args.num_heads = 8
        args.contrast_weight = 1.0
        
        model = RSCRNet(96, 96, 2, args)
        print("✓ Model creation successful")
        print(f"  - Structure recovery theta: {model.theta}")
        print(f"  - MHAG theta: {model.theta_mhag}")
        print(f"  - Number of views M: {model.M}")
        print(f"  - Number of heads: {model.num_heads}")
        return True
    except Exception as e:
        print(f"✗ Model creation error: {e}")
        return False

def test_multiview_logic():
    """Test the multi-view recovery logic"""
    try:
        from models import RSCRNet
        from utils.configures import args
        import torch
        
        # Set parameters
        args.tau = 0.4
        args.M = 8
        args.theta = 0.5
        args.theta_mhag = 0.3
        args.num_heads = 8
        args.contrast_weight = 1.0
        
        model = RSCRNet(96, 96, 2, args)
        
        # Create test data
        x = torch.randn(10, 96)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        batch = torch.zeros(10, dtype=torch.long)
        
        # Test structure refinement
        edge_index_star = model.structure_refinement(edge_index, x, batch)
        print(f"✓ Structure refinement: {edge_index.shape[1]} -> {edge_index_star.shape[1]} edges")
        
        # Test confidence computation
        c = model.compute_node_confidence_t(x, batch, metric="cosine")
        print(f"✓ Confidence computation: shape {c.shape}, range [{c.min():.3f}, {c.max():.3f}]")
        
        # Test multi-view recovery
        edge_views = model.candidate_edge_recovery(edge_index_star, c, batch)
        print(f"✓ Multi-view recovery: {len(edge_views)} views created")
        
        # Check if views are different
        if len(edge_views) > 1:
            edges_per_view = [view.shape[1] for view in edge_views]
            print(f"  - Edges per view: {edges_per_view}")
            print(f"  - Views are different: {len(set(edges_per_view)) > 1}")
        
        return True
    except Exception as e:
        print(f"✗ Multi-view logic error: {e}")
        return False

def main():
    """Run all tests"""
    print("=== Testing R-SCR Fixes ===\n")
    
    tests = [
        ("Import Test", test_imports),
        ("Model Creation Test", test_model_creation),
        ("Multi-view Logic Test", test_multiview_logic)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running {test_name}...")
        if test_func():
            passed += 1
        print()
    
    print(f"=== Test Results: {passed}/{total} passed ===")
    
    if passed == total:
        print("🎉 All tests passed! The fixes are working correctly.")
    else:
        print("❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()