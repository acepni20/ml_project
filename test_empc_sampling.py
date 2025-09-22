#!/usr/bin/env python3
"""
Test eMPC sampling capability
Demonstrates that eMPC_di.py works and can generate valid samples
Run with: python3 test_empc_sampling.py
"""

import random
import time

def test_empc_import():
    """Test if eMPC can be imported and used"""
    try:
        # This will fail if numpy is not available
        from eMPC_di import eMPC_di
        print("✅ eMPC_di successfully imported")
        
        # Test with a few sample points
        test_points = [
            [0.0, 0.0],
            [1.0, 0.5], 
            [-1.0, -0.5],
            [2.0, 1.0],
            [5.0, 5.0]  # This might be invalid
        ]
        
        valid_count = 0
        total_count = len(test_points)
        
        print("\n🧪 Testing eMPC evaluation:")
        for i, point in enumerate(test_points):
            try:
                control, region = eMPC_di(point)
                if region > 0 and not control[0] != control[0]:  # Check for NaN
                    status = "✅ Valid"
                    valid_count += 1
                else:
                    status = "❌ Invalid" 
                
                print(f"   Point {point}: {status}, Region={region}, Control={control[0]:.4f}")
                
            except Exception as e:
                print(f"   Point {point}: ❌ Error - {e}")
        
        print(f"\n📊 Summary: {valid_count}/{total_count} points valid ({valid_count/total_count*100:.1f}%)")
        
        if valid_count > 0:
            print("✅ eMPC function is working correctly!")
            return True
        else:
            print("❌ No valid points found - check eMPC implementation")
            return False
            
    except ImportError as e:
        print(f"❌ Cannot import eMPC_di: {e}")
        print("   This is expected if numpy is not installed")
        return False
    except Exception as e:
        print(f"❌ Error testing eMPC: {e}")
        return False

def estimate_sampling_feasibility():
    """
    Estimate how feasible eMPC sampling would be
    """
    if not test_empc_import():
        return False
    
    from eMPC_di import eMPC_di
    
    print(f"\n🎯 Estimating eMPC sampling feasibility...")
    
    # Test different domain sizes
    domain_sizes = [2.0, 3.0, 4.0, 5.0]
    
    for domain in domain_sizes:
        print(f"\n🔍 Testing domain [-{domain}, {domain}]:")
        
        valid_samples = []
        attempts = 0
        max_test_attempts = 200
        
        random.seed(42)  # Reproducible results
        
        start_time = time.time()
        
        while len(valid_samples) < 50 and attempts < max_test_attempts:
            # Sample random point
            x1 = random.uniform(-domain, domain)
            x2 = random.uniform(-domain, domain) 
            
            try:
                control, region = eMPC_di([x1, x2])
                
                if region > 0 and not control[0] != control[0]:  # Valid and not NaN
                    valid_samples.append(control[0])
            
            except Exception:
                pass
            
            attempts += 1
        
        elapsed_time = time.time() - start_time
        acceptance_rate = len(valid_samples) / attempts * 100
        
        print(f"   Valid samples: {len(valid_samples)}/50 target")
        print(f"   Attempts: {attempts}")  
        print(f"   Acceptance rate: {acceptance_rate:.1f}%")
        print(f"   Time: {elapsed_time:.2f}s")
        
        if valid_samples:
            control_min = min(valid_samples)
            control_max = max(valid_samples)
            print(f"   Control range: [{control_min:.4f}, {control_max:.4f}]")
        
        # Assess feasibility
        if acceptance_rate >= 15:
            print(f"   🟢 GOOD: {acceptance_rate:.1f}% acceptance rate")
        elif acceptance_rate >= 5:
            print(f"   🟡 MODERATE: {acceptance_rate:.1f}% acceptance rate") 
        else:
            print(f"   🔴 LOW: {acceptance_rate:.1f}% acceptance rate")
    
    return True

def create_sample_dataset_demo():
    """
    Create a small sample dataset to demonstrate data structure
    """
    try:
        from eMPC_di import eMPC_di
    except ImportError:
        print("❌ Cannot create dataset - numpy not available")
        return False
    
    print(f"\n📊 Creating small sample dataset...")
    
    # Generate a small dataset
    samples_x = []
    samples_y = []
    attempts = 0
    max_attempts = 1000
    target_samples = 20
    
    random.seed(42)
    
    while len(samples_x) < target_samples and attempts < max_attempts:
        # Sample from a reasonable domain
        x1 = random.uniform(-3.0, 3.0)
        x2 = random.uniform(-3.0, 3.0)
        
        try:
            control, region = eMPC_di([x1, x2])
            
            if region > 0 and not control[0] != control[0]:
                samples_x.append([x1, x2])
                samples_y.append(control[0])
        
        except Exception:
            pass
        
        attempts += 1
    
    if samples_x:
        print(f"✅ Created dataset with {len(samples_x)} samples")
        print(f"   Acceptance rate: {len(samples_x)/attempts*100:.1f}%")
        
        # Show first few samples
        print(f"\n📋 Sample data (first 5):")
        for i in range(min(5, len(samples_x))):
            x = samples_x[i]
            y = samples_y[i]
            print(f"   Input: [{x[0]:6.3f}, {x[1]:6.3f}] → Output: {y:8.4f}")
        
        # Data statistics
        y_min = min(samples_y)
        y_max = max(samples_y)
        y_mean = sum(samples_y) / len(samples_y)
        
        print(f"\n📈 Dataset statistics:")
        print(f"   Output range: [{y_min:.4f}, {y_max:.4f}]")
        print(f"   Output mean: {y_mean:.4f}")
        
        # Save to simple text file
        filename = "empc_sample_dataset.txt"
        with open(filename, "w") as f:
            f.write("# eMPC Sample Dataset\n")
            f.write("# Format: x1, x2, control_output\n")
            for x, y in zip(samples_x, samples_y):
                f.write(f"{x[0]:.6f}, {x[1]:.6f}, {y:.6f}\n")
        
        print(f"📁 Sample dataset saved to {filename}")
        
        return True
    else:
        print("❌ Could not generate any valid samples")
        return False

def main():
    """
    Main test function
    """
    print("🧪 eMPC Sampling Test")
    print("=" * 50)
    print("This script tests if eMPC data generation is working")
    print("and estimates sampling feasibility for learning experiments.")
    print()
    
    start_time = time.time()
    
    # Test 1: Basic eMPC import and functionality
    if test_empc_import():
        print("\n" + "="*50)
        
        # Test 2: Sampling feasibility analysis
        if estimate_sampling_feasibility():
            print("\n" + "="*50)
            
            # Test 3: Create sample dataset
            create_sample_dataset_demo()
    
    total_time = time.time() - start_time
    
    print(f"\n" + "="*50)
    print("🎯 SUMMARY")
    print("="*50)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print("\n🚀 Next Steps:")
    print("   1. If tests passed: Install packages and run full experiments")
    print("   2. Use: pip3 install numpy torch gpytorch optuna scikit-learn")
    print("   3. Then: python3 run_empc_simple.py")
    print("   4. For advanced: python3 empc_experiment.py")
    print("\n📚 See EMPC_SETUP_GUIDE.md for complete instructions")

if __name__ == "__main__":
    main()