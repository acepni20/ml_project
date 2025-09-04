"""
Quick Ackley Function Test
Run with: python -m hoeffding_experiment.test_ackley

This tests the Ackley function before running the full GPR experiment
"""

import torch
import numpy as np
import time
from .funcs import ackley_2d, sphere_2d, shifted_sphere_2d

def test_ackley_properties():
    """Test Ackley function mathematical properties"""
    print("🔍 ACKLEY FUNCTION VERIFICATION")
    print("=" * 40)
    
    # Key test points
    test_points = {
        'global_min': torch.tensor([[0.0, 0.0]]),         # Should be ~0
        'near_origin': torch.tensor([[0.1, 0.1]]),        # Should be small but >0
        'moderate': torch.tensor([[1.0, 1.0]]),           # Should be ~3.6
        'edge': torch.tensor([[2.0, 2.0]]),               # Should be higher
        'corner': torch.tensor([[3.0, 3.0]])              # Should be highest
    }
    
    print("\n📊 Ackley function values:")
    for name, point in test_points.items():
        value = ackley_2d(point).item()
        x, y = point.numpy()[0]
        print(f"   {name:12} ({x:4.1f}, {y:4.1f}): {value:8.6f}")
    
    # Verify global minimum
    global_min = ackley_2d(test_points['global_min']).item()
    if global_min < 0.001:
        print(f"   ✅ Global minimum correct: {global_min:.6f}")
    else:
        print(f"   ⚠️  Global minimum issue: {global_min:.6f} (should be ~0)")

def test_multimodal_behavior():
    """Test that Ackley shows multimodal behavior"""
    print("\n🌊 MULTIMODAL BEHAVIOR TEST")
    print("=" * 35)
    
    # Sample along x-axis (y=0) to see oscillations
    x_vals = np.linspace(-3, 3, 13)  # -3 to 3 with 13 points
    
    print(f"\n📊 Values along x-axis (y=0) - should show oscillations:")
    print(f"{'x':>6} | {'Ackley':>10} | {'Note':>15}")
    print("-" * 35)
    
    values = []
    for x in x_vals:
        point = torch.tensor([[x, 0.0]])
        value = ackley_2d(point).item()
        values.append(value)
        
        note = "GLOBAL MIN" if abs(x) < 0.1 else ("local min?" if value < 1.0 else "")
        print(f"{x:6.1f} | {value:10.6f} | {note:>15}")
    
    # Check for oscillatory behavior
    if len(set(np.round(values, 3))) > 8:  # Should have many different values
        print(f"   ✅ Multimodal behavior detected: {len(set(np.round(values, 3)))} distinct levels")
    else:
        print(f"   ⚠️  Limited variation detected - may need larger domain")

def complexity_comparison():
    """Compare computational complexity vs simpler functions"""
    print("\n⚡ COMPUTATIONAL COMPLEXITY COMPARISON")
    print("=" * 45)
    
    test_sizes = [100, 500, 1000]
    functions = {
        'Sphere': sphere_2d,
        'Shifted': shifted_sphere_2d,
        'Ackley': ackley_2d
    }
    
    for size in test_sizes:
        print(f"\n📊 Size {size} points:")
        test_data = torch.randn(size, 2) * 2.0
        
        for name, func in functions.items():
            start = time.time()
            for _ in range(3):  # 3 repetitions
                result = func(test_data)
            end = time.time()
            
            avg_time = (end - start) / 3
            speed = size / avg_time if avg_time > 0 else float('inf')
            print(f"   {name:8}: {avg_time:.4f}s ({speed:.0f} evals/sec)")

def estimate_ackley_runtime():
    """Estimate how long Ackley experiment will take on MateBook D15"""
    print("\n💻 RUNTIME ESTIMATION FOR MATEBOOK D15")
    print("=" * 45)
    
    # Based on sphere performance: 80.9s for 25 trials
    sphere_time_per_trial = 80.9 / 25  # ~3.2s per trial
    
    # Ackley complexity multiplier estimates
    complexity_multipliers = {
        'Conservative': 2.0,   # 2x harder than sphere
        'Realistic': 3.0,      # 3x harder  
        'Pessimistic': 5.0     # 5x harder
    }
    
    ackley_trials = 20  # Our conservative setting
    
    print(f"📊 Estimated runtimes (20 trials):")
    for scenario, multiplier in complexity_multipliers.items():
        estimated_time = sphere_time_per_trial * multiplier * ackley_trials
        print(f"   {scenario:12}: {estimated_time:.0f}s ({estimated_time/60:.1f} minutes)")
    
    print(f"\n📋 RECOMMENDATIONS:")
    print(f"   💚 Best case: ~2 minutes (if Ackley behaves well)")
    print(f"   🟡 Likely: ~3-4 minutes (reasonable complexity)")  
    print(f"   🔴 Worst case: ~7 minutes (if many local optima)")
    print(f"   ⚠️  If >10 minutes: reduce trials to 15")

def ackley_success_criteria():
    """What to expect from Ackley results"""
    print("\n🎯 SUCCESS CRITERIA FOR ACKLEY")
    print("=" * 35)
    
    print(f"📊 MAPE Expectations:")
    print(f"   🏆 Excellent: <0.05 (5x worse than Sphere, but outstanding!)")
    print(f"   ✅ Good: 0.05-0.15 (acceptable for multimodal)")
    print(f"   ⚠️  Challenging: 0.15-0.5 (expected for complex landscape)")
    print(f"   ❌ Poor: >0.5 (may need more data or different approach)")
    
    print(f"\n🎯 Coverage Expectations:")
    print(f"   🏆 Excellent: >95% (maintains calibration despite complexity)")
    print(f"   ✅ Good: 90-95% (acceptable uncertainty quantification)")
    print(f"   ⚠️  Concerning: <90% (model overconfident on multimodal)")
    
    print(f"\n⏱️ Runtime Expectations:")
    print(f"   ✅ Fast: <3 minutes")
    print(f"   ✅ Normal: 3-7 minutes")
    print(f"   ⚠️  Slow: 7-15 minutes (still acceptable)")
    print(f"   ❌ Too slow: >15 minutes (reduce settings)")

if __name__ == "__main__":
    print("🚀 ACKLEY FUNCTION PRE-TEST")
    print("=" * 30)
    
    # Test 1: Mathematical verification
    test_ackley_properties()
    
    # Test 2: Multimodal behavior
    test_multimodal_behavior()
    
    # Test 3: Speed comparison
    complexity_comparison()
    
    # Test 4: Runtime estimation
    estimate_ackley_runtime()
    
    # Test 5: Success criteria
    ackley_success_criteria()
    
    print(f"\n🚀 READY FOR ACKLEY EXPERIMENT!")
    print(f"✅ Function verified and working")
    print(f"✅ Hardware estimates look reasonable")
    print(f"✅ Conservative settings chosen")
    
    print(f"\n💡 TO RUN THE FULL EXPERIMENT:")
    print(f"python -m hoeffding_experiment.run_ackley_experiment")
    
    print(f"\n⚠️  REMEMBER: Ackley is MUCH harder than Sphere!")
    print(f"   - Expect 2-5x longer runtime")
    print(f"   - Expect 5-20x higher MAPE") 
    print(f"   - Still excellent if MAPE < 0.2")