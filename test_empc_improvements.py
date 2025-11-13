#!/usr/bin/env python3
"""
Test script to verify eMPC improvements without full dependencies
"""
import numpy as np
from funcs import empc_nd
from empc_rejection_sampling import rejection_sampling_empc

def test_empc_function():
    """Test that eMPC function works correctly"""
    print("Testing eMPC function...")
    
    # Test valid points
    test_points = [
        np.array([[0.0, 0.0]]),
        np.array([[1.0, 0.5]]),
        np.array([[-1.0, -0.5]]),
        np.array([[2.0, 1.0]]),
    ]
    
    valid_count = 0
    for i, point in enumerate(test_points):
        result = empc_nd(point)
        if not np.isnan(result[0]):
            print(f"  Point {i+1}: {point[0]} -> Control: {result[0]:.4f}")
            valid_count += 1
        else:
            print(f"  Point {i+1}: {point[0]} -> Invalid (NaN)")
    
    print(f"\nValid points: {valid_count}/{len(test_points)}")
    return valid_count > 0

def test_rejection_sampling():
    """Test rejection sampling"""
    print("\nTesting rejection sampling...")
    
    # Small sample for testing
    x, y, stats = rejection_sampling_empc(
        n_samples=50,
        domain_min=-3.0,
        domain_max=3.0,
        max_attempts=1000,
        seed=42
    )
    
    print(f"\nSampling results:")
    print(f"  Requested: {stats['requested_samples']}")
    print(f"  Valid: {stats['valid_samples']}")
    print(f"  Acceptance rate: {stats['acceptance_rate']:.1f}%")
    print(f"  Control range: [{y.min():.4f}, {y.max():.4f}]")
    
    return len(x) > 0

def analyze_empc_properties():
    """Analyze eMPC properties for GPR modeling"""
    print("\nAnalyzing eMPC properties...")
    
    # Sample many points to understand the function
    n_test = 1000
    test_x = np.random.uniform(-3, 3, (n_test, 2))
    
    valid_y = []
    valid_x = []
    
    for i in range(n_test):
        y = empc_nd(test_x[i:i+1])
        if not np.isnan(y[0]):
            valid_y.append(y[0])
            valid_x.append(test_x[i])
    
    valid_y = np.array(valid_y)
    valid_x = np.array(valid_x)
    
    if len(valid_y) > 0:
        print(f"\nFunction properties:")
        print(f"  Valid region: {len(valid_y)}/{n_test} points ({100*len(valid_y)/n_test:.1f}%)")
        print(f"  Control range: [{valid_y.min():.4f}, {valid_y.max():.4f}]")
        print(f"  Control mean: {valid_y.mean():.4f}")
        print(f"  Control std: {valid_y.std():.4f}")
        
        # Check for discontinuities
        if len(valid_x) > 10:
            # Sort by first dimension
            idx = np.argsort(valid_x[:, 0])
            sorted_x = valid_x[idx]
            sorted_y = valid_y[idx]
            
            # Calculate differences
            dy = np.diff(sorted_y)
            dx = np.diff(sorted_x[:, 0])
            
            # Avoid division by zero
            mask = dx != 0
            slopes = dy[mask] / dx[mask]
            
            if len(slopes) > 0:
                print(f"  Slope variation: max={np.abs(slopes).max():.2f}, std={slopes.std():.2f}")
                print(f"  Large jumps (|dy| > 1): {np.sum(np.abs(dy) > 1)}")
        
        # Suggest modeling approach
        print("\nModeling suggestions:")
        print("  1. Use Linear+RBF or Linear+Matern kernels (piecewise linear)")
        print("  2. Set very low noise (1e-6 to 1e-4)")
        print("  3. Use dense sampling in valid regions")
        print("  4. Consider multiple restarts in optimization")
        
        return True
    else:
        print("  No valid points found!")
        return False

def estimate_sample_requirements():
    """Estimate sample requirements for target accuracy"""
    print("\nEstimating sample requirements...")
    
    # Quick test with different sample sizes
    sample_sizes = [100, 200, 400]
    
    for n in sample_sizes:
        x, y, stats = rejection_sampling_empc(
            n_samples=n,
            domain_min=-3.0,
            domain_max=3.0,
            max_attempts=n*20,
            seed=42
        )
        
        if len(x) > 10:
            # Simple analysis of sample density
            # Calculate average nearest neighbor distance
            from scipy.spatial import distance_matrix
            D = distance_matrix(x, x)
            np.fill_diagonal(D, np.inf)
            nn_dist = D.min(axis=1).mean()
            
            print(f"\n  n={n}: avg nearest neighbor dist = {nn_dist:.3f}")
            print(f"         coverage estimate = {1/nn_dist:.1f} points per unit")
    
    print("\nRecommendation: Use 800-1000 training samples for max_ae ≤ 0.05")

def main():
    """Run all tests"""
    print("=" * 60)
    print("eMPC GPR Improvement Test Suite")
    print("=" * 60)
    
    # Run tests
    test1 = test_empc_function()
    test2 = test_rejection_sampling()
    test3 = analyze_empc_properties()
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary:")
    print(f"  eMPC function test: {'PASS' if test1 else 'FAIL'}")
    print(f"  Rejection sampling test: {'PASS' if test2 else 'FAIL'}")
    print(f"  Property analysis: {'PASS' if test3 else 'FAIL'}")
    
    if test1 and test2 and test3:
        print("\n✅ All tests passed! Ready to run full experiment.")
        print("\nNext steps:")
        print("1. Install full dependencies: pip install torch gpytorch optuna matplotlib")
        print("2. Run experiment: python3 run_empc_final.py")
    else:
        print("\n❌ Some tests failed. Check the implementation.")
    
    # Try to estimate requirements if scipy is available
    try:
        estimate_sample_requirements()
    except ImportError:
        print("\n(Install scipy for sample requirement estimation)")

if __name__ == "__main__":
    main()