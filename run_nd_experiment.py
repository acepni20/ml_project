#!/usr/bin/env python3
"""
N-Dimensional Benchmark Function GPR Experiment
Run with: python3 -m hoeffding_experiment.run_nd_experiment --function sphere --dimensions 5
python -m hoeffding_experiment.run_nd_experiment -f sphere -d 3
python -m hoeffding_experiment.run_nd_experiment -f ackley -d 3
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
import argparse
from .config import Config
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

# N-Dimensional Benchmark function mapping
BENCHMARK_FUNCTIONS_ND = {
    'sphere': {
        'function': 'sphere_nd',
        'name': 'N-D Sphere Function',
        'properties': 'Unimodal, Separable, Non-shifted, Convex',
        'expected_mape': '0.5-3%',
        'min_point': 'zeros',
        'domain_scale': 1.0
    },
    'shifted_sphere': {
        'function': 'shifted_sphere_nd', 
        'name': 'N-D Shifted Sphere Function',
        'properties': 'Unimodal, Separable, Shifted, Convex',
        'expected_mape': '0.5-3%',
        'min_point': 'custom',
        'domain_scale': 1.0
    },
    'ackley': {
        'function': 'ackley_nd',
        'name': 'N-D Ackley Function', 
        'properties': 'Multimodal, Non-separable, Non-shifted, Non-convex',
        'expected_mape': '5-15%',
        'min_point': 'zeros',
        'domain_scale': 0.6  # [-3,3] instead of [-5,5] for better learning
    },
    'rosenbrock': {
        'function': 'rosenbrock_nd',
        'name': 'N-D Rosenbrock Function',
        'properties': 'Unimodal, Non-separable, Non-shifted, Non-convex',
        'expected_mape': '10-20%',
        'min_point': 'ones',
        'domain_scale': 1.0
    },
    'empc': {
        'function': 'empc_nd',
        'name': 'eMPC Controller Function',
        'properties': 'Piecewise-linear, 157 regions, Real control system',
        'expected_mape': '3-8%',
        'min_point': 'unknown',
        'domain_scale': 1.0,  # Uses rejection sampling
        'requires_rejection_sampling': True
    }
}

def generate_shift_vector(dimensions, seed=42):
    """Generate a consistent shift vector for shifted functions"""
    np.random.seed(seed)
    # Generate values between -2 and 2 for shift
    shift = np.random.uniform(-2, 2, dimensions)
    return shift

def prepare_nd_data(cfg, benchmark_func, function_name, dimensions):
    """Prepare N-dimensional data for any benchmark function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Get function info
    func_info = BENCHMARK_FUNCTIONS_ND[function_name]
    domain_scale = func_info['domain_scale']

    # Handle eMPC with rejection sampling
    if function_name == 'empc':
        from .empc_rejection_sampling import adaptive_rejection_sampling
        
        print("🎯 Using rejection sampling for eMPC data generation...")
        
        # Generate training + validation data using rejection sampling
        train_val_x, train_val_y, train_val_stats = adaptive_rejection_sampling(
            n_samples=cfg.N_TRAIN + cfg.N_VAL,
            initial_domain=5.0,
            seed=cfg.seed
        )
        
        # Generate test data using rejection sampling with different seed
        test_x_np, test_y_np, test_stats = adaptive_rejection_sampling(
            n_samples=cfg.N_TEST,
            initial_domain=5.0,
            seed=cfg.seed + 999  # Different seed for test
        )
        
        # Convert to tensors
        all_train_x = torch.tensor(train_val_x, dtype=torch.float32)
        all_train_y_latent = torch.tensor(train_val_y, dtype=torch.float32)
        test_x = torch.tensor(test_x_np, dtype=torch.float32)
        test_lat = torch.tensor(test_y_np, dtype=torch.float32)
        
        print(f"✅ eMPC data generation complete:")
        print(f"   Train+Val acceptance: {train_val_stats['acceptance_rate']:.1f}%")
        print(f"   Test acceptance: {test_stats['acceptance_rate']:.1f}%")
        
        shift = None  # eMPC doesn't use shift
        
    else:
        # Standard data generation for other benchmark functions
        all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, dimensions) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
        
        # Apply domain scaling if needed
        if domain_scale != 1.0:
            all_train_x = all_train_x * domain_scale
        
        # Generate shift vector for shifted functions
        shift = generate_shift_vector(dimensions) if function_name == 'shifted_sphere' else None
        
        # Compute function values
        if function_name == 'shifted_sphere':
            all_train_y_latent = torch.tensor(benchmark_func(all_train_x.numpy(), shift=shift)).float()
        else:
            all_train_y_latent = torch.tensor(benchmark_func(all_train_x.numpy())).float()

        # Test data for non-eMPC functions
        test_x = torch.rand(cfg.N_TEST, dimensions) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN
        if domain_scale != 1.0:
            test_x = test_x * domain_scale
        
        if function_name == 'shifted_sphere':
            test_lat = torch.tensor(benchmark_func(test_x.detach().cpu().numpy(), shift=shift)).float()
        else:
            test_lat = torch.tensor(benchmark_func(test_x.detach().cpu().numpy())).float()

    # Add noise if specified
    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    # Split data
    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)
    test_x = test_x.to(device)

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device, shift

def adjust_config_for_dimensions(cfg, dimensions):
    """Automatically adjust configuration based on dimensionality"""
    # Set the dimension
    cfg.DIMENSIONS = dimensions
    
    # Scale sample sizes with dimension
    base_train = 100
    base_val = 50
    base_test = 200
    base_trials = 20
    
    # Use square root scaling for sample size (compromise between linear and constant)
    scale_factor = max(1.0, np.sqrt(dimensions / 2.0))
    
    cfg.N_TRAIN = int(base_train * scale_factor)
    cfg.N_VAL = int(base_val * scale_factor)
    cfg.N_TEST = int(base_test * scale_factor)
    cfg.n_trials = int(base_trials * scale_factor)
    
    # Cap the values to avoid excessive computation
    cfg.N_TRAIN = min(cfg.N_TRAIN, 1000)
    cfg.N_VAL = min(cfg.N_VAL, 500)
    cfg.N_TEST = min(cfg.N_TEST, 2000)
    cfg.n_trials = min(cfg.n_trials, 100)
    
    return cfg

def verify_function(benchmark_func, function_name, dimensions, shift=None):
    """Verify function implementation at known points"""
    func_info = BENCHMARK_FUNCTIONS_ND[function_name]
    
    if function_name == 'empc':
        # For eMPC, test a few known valid points
        test_points = np.array([[0.0, 0.0], [1.0, 0.5], [-1.0, -0.5]])[:1]  # Just test one point
        point_name = "test points"
        print(f"🔍 eMPC function verification at {point_name}:")
        for i, test_point in enumerate(test_points):
            try:
                actual = benchmark_func(test_point.reshape(1, -1))[0]
                if not np.isnan(actual):
                    print(f"   Point {test_point}: {actual:.6f} (valid)")
                else:
                    print(f"   Point {test_point}: NaN (invalid region)")
            except:
                print(f"   Point {test_point}: Error (invalid)")
        return 0.0  # Return dummy value
    elif func_info['min_point'] == 'zeros':
        test_point = np.zeros((1, dimensions))
        expected = 0.0
        point_name = "zeros"
    elif func_info['min_point'] == 'ones':
        test_point = np.ones((1, dimensions))
        expected = 0.0
        point_name = "ones"
    elif func_info['min_point'] == 'custom' and shift is not None:
        test_point = shift.reshape(1, -1)
        expected = 0.0
        point_name = f"shift {shift[:3]}"  # Show first 3 components
    else:
        test_point = np.zeros((1, dimensions))
        expected = "unknown"
        point_name = "zeros"
    
    if function_name == 'shifted_sphere' and shift is not None:
        actual = benchmark_func(test_point, shift=shift)[0]
    else:
        actual = benchmark_func(test_point)[0]
    
    print(f"🔍 Function verification at {point_name}: {actual:.6f} (expected: {expected})")
    return actual

def save_nd_results(cfg, best, function_name, dimensions, test_mape, coverage, total_time, shift=None):
    """Save results to file"""
    func_info = BENCHMARK_FUNCTIONS_ND[function_name]
    filename = f"{function_name}_{dimensions}d_results.txt"
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"N-DIMENSIONAL {func_info['name'].upper()} EXPERIMENT RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Function: {function_name}\n")
        f.write(f"Dimensions: {dimensions}D\n")
        f.write(f"Properties: {func_info['properties']}\n")
        f.write(f"Expected MAPE: {func_info['expected_mape']}\n")
        f.write(f"Domain scale: {func_info['domain_scale']}\n")
        if shift is not None:
            f.write(f"Shift vector: {shift}\n")
        f.write(f"\nDataset Configuration:\n")
        f.write(f"Training data: {cfg.N_TRAIN}\n")
        f.write(f"Validation data: {cfg.N_VAL}\n")
        f.write(f"Test data: {cfg.N_TEST}\n")
        f.write(f"Optuna trials: {cfg.n_trials}\n")
        f.write(f"\nResults:\n")
        f.write(f"Total time: {total_time:.1f}s\n")
        f.write(f"Test MAPE: {test_mape:.6f} ({test_mape*100:.2f}% error)\n")
        f.write(f"Coverage: {coverage:.3f}\n")
        f.write(f"Best kernel: {best['kernel']}\n")
        f.write(f"\nBest hyperparameters:\n")
        for key, value in best.items():
            f.write(f"{key}: {value}\n")
    
    return filename

def main(function_name="sphere", dimensions=3):
    """
    N-Dimensional GPR Experiment for any benchmark function
    
    Args:
        function_name: 'sphere', 'shifted_sphere', 'ackley', or 'rosenbrock'
        dimensions: Number of dimensions (int >= 1)
    """
    
    # Validate inputs
    if function_name not in BENCHMARK_FUNCTIONS_ND:
        print(f"❌ Unknown function: {function_name}")
        print(f"Available functions: {list(BENCHMARK_FUNCTIONS_ND.keys())}")
        return
    
    if dimensions < 1:
        print(f"❌ Invalid dimensions: {dimensions}. Must be >= 1")
        return
        
    if dimensions > 20:
        print(f"⚠️  Warning: {dimensions}D is very high-dimensional. This may take a long time.")
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            return

    # Get benchmark info
    benchmark_info = BENCHMARK_FUNCTIONS_ND[function_name]
    
    print(f"🚀 Starting {dimensions}D {benchmark_info['name']}")
    print(f"📊 Properties: {benchmark_info['properties']}")  
    print(f"📈 Expected MAPE: {benchmark_info['expected_mape']}")
    print("=" * 60)
    
    # Import the selected function
    if function_name == 'sphere':
        from .funcs import sphere_nd as benchmark_func
    elif function_name == 'shifted_sphere':
        from .funcs import shifted_sphere_nd as benchmark_func  
    elif function_name == 'ackley':
        from .funcs import ackley_nd as benchmark_func
    elif function_name == 'empc':
        from .funcs import empc_nd as benchmark_func
    else:  # rosenbrock
        from .funcs import rosenbrock_nd as benchmark_func
    
    # Setup configuration
    cfg = Config()
    cfg = adjust_config_for_dimensions(cfg, dimensions)
    
    print(f"📊 Auto-configured dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"📐 Input dimension: {dimensions}D")
    
    # Domain adjustment info
    if benchmark_info['domain_scale'] != 1.0:
        original_range = cfg.TRAIN_MAX - cfg.TRAIN_MIN
        scaled_range = original_range * benchmark_info['domain_scale']
        print(f"⚠️  Domain scaled by {benchmark_info['domain_scale']}: [{cfg.TRAIN_MIN * benchmark_info['domain_scale']:.1f}, {cfg.TRAIN_MAX * benchmark_info['domain_scale']:.1f}]")
    
    # Prepare data
    start_time = time.time()
    print(f"\n🔄 Preparing {dimensions}D {benchmark_info['name']} data...")
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device, shift = prepare_nd_data(
        cfg, benchmark_func, function_name, dimensions
    )
    
    # Function verification
    verify_function(benchmark_func, function_name, dimensions, shift)
    
    # Run optimization
    print(f"\n🔍 Running {dimensions}D GPR optimization...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # Build final model
    covar_module = rebuild_from_params(best, dimensions)
    mean_module = rebuild_mean_from_params(best, dimensions)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Train model
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # Evaluate
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*60)
    print(f"🎯 {dimensions}D {benchmark_info['name'].upper()} RESULTS")  
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f} ({test_mape*100:.2f}% avg error)")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    print(f"📐 Input dimension: {dimensions}D")
    
    # Performance assessment
    if test_mape < 0.02:
        print("   ✅ EXCELLENT - GPR performs very well!")
    elif test_mape < 0.05:
        print("   ✅ GOOD - Reasonable performance")
    elif test_mape < 0.15:
        print("   ⚠️  MODERATE - Acceptable but challenging")
    else:
        print("   ⚠️  CHALLENGING - High-dimensional complexity")
    
    # Save results
    filename = save_nd_results(cfg, best, function_name, dimensions, test_mape, coverage, total_time, shift)
    print(f"📁 Results saved to {filename}")

    return best

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='N-Dimensional GPR Experiment for Benchmark Functions')
    parser.add_argument('--function', '-f', type=str, default='sphere',
                        choices=list(BENCHMARK_FUNCTIONS_ND.keys()),
                        help='Benchmark function to analyze')
    parser.add_argument('--dimensions', '-d', type=int, default=3,
                        help='Number of dimensions (default: 3)')
    
    args = parser.parse_args()
    main(args.function, args.dimensions)
