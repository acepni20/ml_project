"""
Simple Sphere Function Test (No ML dependencies)
This script tests the mathematical functions without requiring PyTorch/GPyTorch
Run locally with: python -m hoeffding_experiment.simple_sphere_test
"""

import numpy as np
import matplotlib.pyplot as plt
import time

def sphere_2d(xy):
    """Sphere function: f(x,y) = x^2 + y^2"""
    if len(xy.shape) == 1:
        xy = xy.reshape(1, -1)
    x = xy[..., 0] if xy.shape[-1] >= 2 else xy[..., 0]
    y = xy[..., 1] if xy.shape[-1] >= 2 else 0
    return x**2 + y**2

def shifted_sphere_2d(xy, shift_x=1.5, shift_y=-1.0):
    """Shifted Sphere: f(x,y) = (x-shift_x)^2 + (y-shift_y)^2"""
    if len(xy.shape) == 1:
        xy = xy.reshape(1, -1)
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - shift_x)**2 + (y - shift_y)**2

def ackley_2d(xy):
    """Ackley function - multimodal benchmark"""
    if len(xy.shape) == 1:
        xy = xy.reshape(1, -1)
    x = xy[..., 0]
    y = xy[..., 1]
    a, b, c = 20, 0.2, 2*np.pi
    
    term1 = -a * np.exp(-b * np.sqrt(0.5 * (x**2 + y**2)))
    term2 = -np.exp(0.5 * (np.cos(c*x) + np.cos(c*y)))
    
    return term1 + term2 + a + np.e

def rosenbrock_2d(xy):
    """Rosenbrock function for comparison"""
    if len(xy.shape) == 1:
        xy = xy.reshape(1, -1)
    x = xy[..., 0]
    y = xy[..., 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def test_computation_speed():
    """Test how fast each function evaluates"""
    print("⚡ COMPUTATIONAL SPEED TEST")
    print("=" * 40)
    
    functions = {
        'Sphere': sphere_2d,
        'Shifted Sphere': shifted_sphere_2d,
        'Rosenbrock': rosenbrock_2d,
        'Ackley': ackley_2d
    }
    
    test_sizes = [100, 500, 1000, 2000]
    
    for name, func in functions.items():
        print(f"\n📊 {name}:")
        times = []
        for size in test_sizes:
            # Generate random test points
            test_data = np.random.uniform(-3, 3, (size, 2))
            
            # Time the function evaluation
            start = time.time()
            for _ in range(10):  # 10 repetitions
                result = func(test_data)
            end = time.time()
            
            avg_time = (end - start) / 10
            times.append(avg_time)
            print(f"  {size:4d} points: {avg_time:.4f}s ({size/avg_time:.0f} evals/sec)")
        
        # Estimate for your typical dataset size (600 test points)
        # Linear interpolation for 600 points
        time_600 = np.interp(600, test_sizes, times)
        print(f"  📈 Estimated 600 points: {time_600:.4f}s")

def test_function_properties():
    """Test mathematical correctness"""
    print("\n🔬 MATHEMATICAL PROPERTIES TEST")
    print("=" * 40)
    
    test_points = {
        'origin': np.array([[0.0, 0.0]]),
        'positive': np.array([[1.0, 1.0]]),
        'negative': np.array([[-1.0, -1.0]]),
        'mixed': np.array([[1.0, -1.0]])
    }
    
    functions = [
        ('Sphere', sphere_2d, [0.0, 0.0], 0.0),
        ('Shifted Sphere', shifted_sphere_2d, [1.5, -1.0], 0.0),
        ('Rosenbrock', rosenbrock_2d, [1.0, 1.0], 0.0),
        ('Ackley', ackley_2d, [0.0, 0.0], 0.0)
    ]
    
    for func_name, func, expected_min, expected_val in functions:
        print(f"\n📈 {func_name}:")
        
        # Test at expected minimum
        min_point = np.array([[expected_min[0], expected_min[1]]])
        min_value = func(min_point)[0]
        print(f"  At minimum {expected_min}: {min_value:.6f} (expected: {expected_val:.6f})")
        
        # Test at other points
        for point_name, point in test_points.items():
            value = func(point)[0]
            print(f"  At {point_name} {point[0]}: {value:.3f}")

def visualize_all_functions():
    """Create comparison visualization"""
    print("\n🎨 CREATING FUNCTION VISUALIZATIONS")
    print("=" * 40)
    
    # Grid for plotting
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    XY = np.stack([X.flatten(), Y.flatten()], axis=1)
    
    functions = {
        'Sphere': sphere_2d,
        'Shifted Sphere': shifted_sphere_2d,
        'Rosenbrock': rosenbrock_2d,
        'Ackley': ackley_2d
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, (name, func) in enumerate(functions.items()):
        print(f"  📊 Plotting {name}...")
        Z = func(XY).reshape(100, 100)
        
        # Use log scale for better visualization of highly varying functions
        if name == 'Ackley':
            Z_plot = np.log10(Z + 1)  # log scale for Ackley
            title_suffix = " (log10 scale)"
        else:
            Z_plot = Z
            title_suffix = ""
            
        im = axes[idx].contourf(X, Y, Z_plot, levels=20, cmap='viridis')
        axes[idx].set_title(f'{name} Function{title_suffix}')
        axes[idx].set_xlabel('x')
        axes[idx].set_ylabel('y')
        
        # Mark global minimum
        if name == 'Sphere' or name == 'Rosenbrock' or name == 'Ackley':
            axes[idx].plot(0, 0, 'r*', markersize=15, label='Global min')
        elif name == 'Shifted Sphere':
            axes[idx].plot(1.5, -1.0, 'r*', markersize=15, label='Global min')
            
        axes[idx].legend()
        plt.colorbar(im, ax=axes[idx])
    
    plt.tight_layout()
    plt.savefig('/workspace/ml_autogpr_cursor/hoeffding_experiment/figures/all_benchmark_functions.png', 
                dpi=150, bbox_inches='tight')
    print(f"💾 Visualization saved to figures/all_benchmark_functions.png")
    plt.show()

def hardware_estimate():
    """Estimate computational requirements for MateBook D15"""
    print("\n💻 HARDWARE REQUIREMENTS ANALYSIS")
    print("=" * 40)
    
    # Your laptop specs (typical MateBook D15)
    cpu_cores = 8  # AMD Ryzen
    ram_gb = 16    # Typical configuration
    
    print(f"🖥️  Assumed Hardware: {cpu_cores} cores, {ram_gb}GB RAM")
    
    # Dataset size recommendations
    datasets = {
        'Phase 1 (Learning)': {'train': 100, 'val': 50, 'test': 200, 'trials': 20},
        'Phase 2 (Standard)': {'train': 200, 'val': 100, 'test': 400, 'trials': 30}, 
        'Phase 3 (Full)': {'train': 300, 'val': 150, 'test': 600, 'trials': 50},
        'Phase 4 (Research)': {'train': 500, 'val': 250, 'test': 1000, 'trials': 100}
    }
    
    print("\n📊 Recommended Dataset Sizes:")
    for phase, sizes in datasets.items():
        total_points = sizes['train'] + sizes['val'] + sizes['test']
        est_time = total_points * sizes['trials'] * 0.001  # Very rough estimate
        memory_mb = total_points * 8 * 2 / 1024 / 1024  # Rough memory estimate
        
        print(f"  {phase}:")
        print(f"    Train/Val/Test: {sizes['train']}/{sizes['val']}/{sizes['test']}")
        print(f"    Optuna trials: {sizes['trials']}")
        print(f"    Est. time: ~{est_time:.0f}s ({est_time/60:.1f} min)")
        print(f"    Memory: ~{memory_mb:.1f}MB")
        print(f"    Recommendation: {'✅ Perfect' if est_time < 300 else '⚠️ Consider reducing' if est_time < 1800 else '❌ Too heavy'}")

if __name__ == "__main__":
    print("🚀 BENCHMARK FUNCTION ANALYSIS")
    print("=" * 50)
    
    # Test 1: Speed
    test_computation_speed()
    
    # Test 2: Mathematical properties  
    test_function_properties()
    
    # Test 3: Hardware analysis
    hardware_estimate()
    
    # Test 4: Visualization
    try:
        visualize_all_functions()
    except Exception as e:
        print(f"⚠️ Visualization requires matplotlib: {e}")
        print("💡 Run 'pip install matplotlib' to see visualizations")
    
    print(f"\n🎉 ANALYSIS COMPLETE!")
    print(f"\n📋 NEXT STEPS FOR YOUR MATEBOOK D15:")
    print(f"1. Start with Sphere function (fastest, most reliable)")
    print(f"2. Use Phase 1 dataset sizes first (100/50/200 points)")
    print(f"3. Expected runtime: 2-5 minutes for initial test")
    print(f"4. If successful, gradually increase to Phase 2")
    print(f"5. Add Shifted Sphere next (minimal complexity increase)")
    print(f"6. Save Ackley for last (most demanding)")
    
    print(f"\n✅ Ready to implement on your local machine!")