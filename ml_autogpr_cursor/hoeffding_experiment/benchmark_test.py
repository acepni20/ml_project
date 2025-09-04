"""
Quick benchmark function testing and visualization
Run with: python -m hoeffding_experiment.benchmark_test
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from .funcs import rosenbrock_2d, ackley_2d, sphere_2d, shifted_sphere_2d

def test_function_speeds():
    """Test computational speed of each function"""
    print("🔍 Testing Function Computational Speeds...")
    
    functions = {
        'sphere_2d': sphere_2d,
        'shifted_sphere_2d': shifted_sphere_2d,
        'rosenbrock_2d': rosenbrock_2d,
        'ackley_2d': ackley_2d
    }
    
    test_sizes = [100, 500, 1000]
    
    for name, func in functions.items():
        print(f"\n📊 {name}:")
        for size in test_sizes:
            # Generate test data
            test_data = torch.randn(size, 2) * 2.0  # Scale to reasonable range
            
            # Time the function
            start_time = time.time()
            for _ in range(10):  # 10 repetitions for averaging
                result = func(test_data)
            end_time = time.time()
            
            avg_time = (end_time - start_time) / 10
            print(f"  Size {size}: {avg_time:.4f}s per evaluation")

def test_function_properties():
    """Test mathematical properties of functions"""
    print("\n🔬 Testing Function Properties...")
    
    functions = {
        'sphere_2d': (sphere_2d, [0.0, 0.0], 0.0),
        'shifted_sphere_2d': (shifted_sphere_2d, [1.5, -1.0], 0.0),
        'rosenbrock_2d': (rosenbrock_2d, [1.0, 1.0], 0.0),
        'ackley_2d': (ackley_2d, [0.0, 0.0], 0.0)
    }
    
    for name, (func, expected_min_point, expected_min_val) in functions.items():
        # Test at expected minimum
        min_point = torch.tensor([[expected_min_point[0], expected_min_point[1]]])
        min_value = func(min_point).item()
        
        print(f"\n📈 {name}:")
        print(f"  Expected minimum: {expected_min_point} → {expected_min_val}")
        print(f"  Actual minimum: {expected_min_point} → {min_value:.6f}")
        print(f"  ✅ Correct!" if abs(min_value - expected_min_val) < 1e-4 else f"  ❌ Error: {abs(min_value - expected_min_val)}")

def visualize_functions():
    """Create 2D visualizations of all functions"""
    print("\n🎨 Creating Function Visualizations...")
    
    # Create grid
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    XY = np.stack([X.flatten(), Y.flatten()], axis=1)
    XY_torch = torch.tensor(XY, dtype=torch.float32)
    
    functions = {
        'Sphere': sphere_2d,
        'Shifted Sphere': shifted_sphere_2d,
        'Rosenbrock': rosenbrock_2d,
        'Ackley': ackley_2d
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (name, func) in enumerate(functions.items()):
        Z = func(XY_torch).detach().numpy().reshape(100, 100)
        
        im = axes[idx].contourf(X, Y, Z, levels=20, cmap='viridis')
        axes[idx].set_title(f'{name} Function')
        axes[idx].set_xlabel('x')
        axes[idx].set_ylabel('y')
        plt.colorbar(im, ax=axes[idx])
    
    plt.tight_layout()
    plt.savefig('/workspace/ml_autogpr_cursor/hoeffding_experiment/figures/benchmark_functions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("💾 Saved visualization to figures/benchmark_functions.png")

def quick_gpr_test():
    """Quick GPR test with Sphere function"""
    print("\n🤖 Quick GPR Test with Sphere Function...")
    
    from .config import Config
    from .data import prepare_training_data, prepare_testing_data
    from .model import ExactGPModel
    from .train import train_one
    from .predict import predict_latent_mean_std
    from .metrics import mape_manual
    import gpytorch
    
    # Use small config for fast testing
    cfg = Config()
    cfg.N_TRAIN = 50
    cfg.N_VAL = 25
    cfg.N_TEST = 100
    
    print(f"📊 Using small dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    
    # Generate data with sphere function
    train_x, train_y_obs, train_y_lat = prepare_training_data(cfg, sphere_2d)
    val_x, val_y_lat = prepare_testing_data(cfg, sphere_2d, split="val")
    test_x, test_y_lat = prepare_testing_data(cfg, sphere_2d, split="test")
    
    # Simple GPR model
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean_module = gpytorch.means.ConstantMean()
    covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=2))
    
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module)
    
    # Train
    start_time = time.time()
    train_loss = train_one(model, likelihood, train_x, train_y_obs, lr=0.01)
    train_time = time.time() - start_time
    
    # Predict
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat = test_y_lat.detach().cpu().numpy()
    
    # Evaluate
    test_mape = mape_manual(test_lat, mu_test)
    coverage = np.mean((test_lat >= mu_test - 1.96*std_test) & (test_lat <= mu_test + 1.96*std_test))
    
    print(f"⏱️  Training time: {train_time:.2f}s")
    print(f"📈 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage (95% CI): {coverage:.3f}")
    print(f"✅ Sphere function test completed successfully!")
    
    return {
        'training_time': train_time,
        'test_mape': test_mape,
        'coverage': coverage
    }

if __name__ == "__main__":
    print("🚀 Starting Benchmark Function Tests...")
    
    # Test 1: Speed comparison
    test_function_speeds()
    
    # Test 2: Mathematical properties
    test_function_properties()
    
    # Test 3: Visualization
    visualize_functions()
    
    # Test 4: GPR integration
    results = quick_gpr_test()
    
    print("\n🎉 All tests completed! Ready to integrate into your workflow.")