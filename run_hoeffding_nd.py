#!/usr/bin/env python3
"""
N-Dimensional Hoeffding Analysis for Benchmark Functions
python -m hoeffding_experiment.run_hoeffding_nd --function sphere --dimensions 5
python -m hoeffding_experiment.run_hoeffding_nd -f sphere -d 3
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import gpytorch
import argparse
import torch

from .hoeffding import (
    hoeffding_calculate_n, hoeffding_calculate_epsilon,
    regression_to_classification, repeat_rates, breach_rate, plot_hoeffding_panel
)

# N-Dimensional Benchmark function mapping (same as run_nd_experiment.py)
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
    }
}

class HoeffdingCfg:
    eta: float   = 0.5     # regression error tolerance
    delta: float = 0.05    # confidence level
    n_trials: int = 100    # number of repeated samples
    n_small: int = 1000
    n_large: int = 2050
    seed: int = 42

def generate_shift_vector(dimensions, seed=42):
    """Generate a consistent shift vector for shifted functions"""
    np.random.seed(seed)
    shift = np.random.uniform(-2, 2, dimensions)
    return shift

def adjust_config_for_dimensions(cfg, dimensions):
    """Automatically adjust configuration based on dimensionality"""
    cfg.DIMENSIONS = dimensions
    
    # Scale sample sizes with dimension (same logic as run_nd_experiment.py)
    base_train = 100
    base_val = 50
    base_test = 200
    base_trials = 20
    
    scale_factor = max(1.0, np.sqrt(dimensions / 2.0))
    
    cfg.N_TRAIN = int(base_train * scale_factor)
    cfg.N_VAL = int(base_val * scale_factor)
    cfg.N_TEST = int(base_test * scale_factor)
    cfg.n_trials = int(base_trials * scale_factor)
    
    # Cap the values
    cfg.N_TRAIN = min(cfg.N_TRAIN, 1000)
    cfg.N_VAL = min(cfg.N_VAL, 500)
    cfg.N_TEST = min(cfg.N_TEST, 2000)
    cfg.n_trials = min(cfg.n_trials, 100)
    
    return cfg

def prepare_benchmark_data_nd(cfg, benchmark_func, function_name, dimensions):
    """Prepare N-dimensional data for any benchmark function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Get function info
    func_info = BENCHMARK_FUNCTIONS_ND[function_name]
    domain_scale = func_info['domain_scale']

    # Generate N-dimensional data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, dimensions) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    
    # Apply domain scaling
    if domain_scale != 1.0:
        all_train_x = all_train_x * domain_scale
    
    # Generate shift vector for shifted functions
    shift = generate_shift_vector(dimensions) if function_name == 'shifted_sphere' else None
    
    # Compute function values
    if function_name == 'shifted_sphere':
        all_train_y_latent = torch.tensor(benchmark_func(all_train_x.numpy(), shift=shift)).float()
    else:
        all_train_y_latent = torch.tensor(benchmark_func(all_train_x.numpy())).float()

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)

    # Test data
    test_x = torch.rand(cfg.N_TEST, dimensions) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN
    if domain_scale != 1.0:
        test_x = test_x * domain_scale
    test_x = test_x.to(device)
    
    if function_name == 'shifted_sphere':
        test_lat = torch.tensor(benchmark_func(test_x.detach().cpu().numpy(), shift=shift)).float()
    else:
        test_lat = torch.tensor(benchmark_func(test_x.detach().cpu().numpy())).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device, shift

def verify_function(benchmark_func, function_name, dimensions, shift=None):
    """Verify function implementation at known points"""
    func_info = BENCHMARK_FUNCTIONS_ND[function_name]
    
    if func_info['min_point'] == 'zeros':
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
        point_name = f"shift {shift[:min(3, len(shift))]}"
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

def main(function_name="sphere", dimensions=3):
    """
    N-Dimensional Hoeffding Analysis for any benchmark function
    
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
    
    print(f"🚀 Starting {dimensions}D Hoeffding Analysis: {benchmark_info['name']}")
    print(f"📐 Dimensions: {dimensions}D") 
    print(f"📊 Properties: {benchmark_info['properties']}")  
    print(f"📈 Expected MAPE: {benchmark_info['expected_mape']}")
    print("=" * 60)
    
    # Import required modules
    from .config import Config
    from .tuning import run_optuna
    from .kernels import rebuild_from_params, rebuild_mean_from_params
    from .model import ExactGPModel
    from .train import train_one
    from .predict import predict_latent_mean_std
    from .metrics import mape_manual
    
    # Import the selected n-dimensional function
    if function_name == 'sphere':
        from .funcs import sphere_nd as benchmark_func
    elif function_name == 'shifted_sphere':
        from .funcs import shifted_sphere_nd as benchmark_func  
    elif function_name == 'ackley':
        from .funcs import ackley_nd as benchmark_func
    else:  # rosenbrock
        from .funcs import rosenbrock_nd as benchmark_func
    
    # Setup configuration
    cfg = Config()
    cfg = adjust_config_for_dimensions(cfg, dimensions)
    
    print(f"📊 Auto-configured dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    
    # Domain adjustment info
    if benchmark_info['domain_scale'] != 1.0:
        print(f"⚠️  Domain scaled by {benchmark_info['domain_scale']}")
    
    print(f"\n🔄 Preparing {dimensions}D {benchmark_info['name']} data...")
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device, shift = prepare_benchmark_data_nd(
        cfg, benchmark_func, function_name, dimensions
    )
    
    print(f"📊 Dataset: Train={len(train_x)}, Val={len(val_x)}, Test={len(test_x)}")
    print(f"📐 Input dimension: {train_x.shape[-1]}D")
    
    # Show function-specific info
    if function_name == 'ackley':
        print(f"⚠️ Domain adjusted for better {dimensions}D Ackley learning")
    elif function_name == 'shifted_sphere':
        print(f"📍 Shift applied: {shift[:min(5, len(shift))]} ...")
    
    # Function verification
    verify_function(benchmark_func, function_name, dimensions, shift)
    
    print(f"\n🔍 Running {dimensions}D GPR optimization for {benchmark_info['name']}...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # Build model with N-D support
    covar_module = rebuild_from_params(best, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # Evaluation (no post-hoc calibration)
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_mape = mape_manual(test_lat.detach().cpu().numpy(), mu_test)
    coverage = np.mean((test_lat.detach().cpu().numpy() >= mu_test - 1.96*std_test) & 
                      (test_lat.detach().cpu().numpy() <= mu_test + 1.96*std_test))
    
    print(f"✅ {dimensions}D GPR training completed!")
    print(f"📊 {dimensions}D {benchmark_info['name']} MAPE: {test_mape:.6f} ({test_mape*100:.2f}% avg error)")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    # Prepare data for Hoeffding analysis
    y_true = test_lat.detach().cpu().numpy().reshape(-1)
    y_pred = mu_test.reshape(-1)

    # Hoeffding analysis
    H = HoeffdingCfg()
    rng = np.random.default_rng(H.seed)

    # Classification and empirical rate
    valid_flags = regression_to_classification(y_true, y_pred, eta=H.eta)
    empirical_valid_rate = float(valid_flags.mean())
    n_test = len(y_true)

    print(f"\n=== {dimensions}D HOEFFDING BOUND ANALYSIS ===")
    print(f"Eta (error tolerance) = {H.eta}")
    print(f"Test sample size = {n_test}")
    print(f"Empirical valid rate (μ̂) = {empirical_valid_rate:.6f}")

    # Sample size requirement example
    epsilon_demo = 0.03
    n_needed = hoeffding_calculate_n(H.delta, epsilon_demo, K=1, M=1)
    print(f"Example: for ε={epsilon_demo} and δ={H.delta}, minimum n: {n_needed}")

    # Repeated sampling for p̂ distribution
    rates_small = repeat_rates(y_true, y_pred, H.n_small, H.eta, H.n_trials, rng)
    rates_large = repeat_rates(y_true, y_pred, H.n_large, H.eta, H.n_trials, rng)

    mu_hat = empirical_valid_rate
    eps_small = hoeffding_calculate_epsilon(H.n_small, H.delta)
    eps_large = hoeffding_calculate_epsilon(H.n_large, H.delta)

    br_small = breach_rate(rates_small, mu_hat, eps_small)
    br_large = breach_rate(rates_large, mu_hat, eps_large)

    theory_small = 2 * np.exp(-2 * H.n_small * (eps_small ** 2))
    theory_large = 2 * np.exp(-2 * H.n_large * (eps_large ** 2))

    print("\n=== Hoeffding Bound Analysis ===")
    print(f"δ = {H.delta}")
    print(f"n={H.n_small}: ε={eps_small:.6f}, empirical violation={br_small:.3f}, theoretical upper bound={theory_small:.3f}")
    print(f"n={H.n_large}: ε={eps_large:.6f}, empirical violation={br_large:.3f}, theoretical upper bound={theory_large:.3f}")

    outside_small = int(np.sum(np.abs(rates_small - mu_hat) > eps_small))
    outside_large = int(np.sum(np.abs(rates_large - mu_hat) > eps_large))
    print(f"\nPoints outside bounds:")
    print(f"n={H.n_small}: {outside_small}/{H.n_trials} ({outside_small/H.n_trials*100:.1f}%)")
    print(f"n={H.n_large}: {outside_large}/{H.n_trials} ({outside_large/H.n_trials*100:.1f}%)")

    # Plot
    xs = np.arange(1, H.n_trials + 1)
    title_prefix = f"{dimensions}D {benchmark_info['name']} | Kernel: {best['kernel']} | MAPE: {test_mape*100:.2f}%"
    plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, eps_small, eps_large,
                         H.n_small, H.n_large, H.n_trials, H.eta, H.delta, title_prefix=title_prefix)
    
    # Save results
    results_filename = f"hoeffding_{dimensions}d_{function_name}_results.txt"
    with open(results_filename, 'w') as f:
        f.write(f"=== {dimensions}D HOEFFDING ANALYSIS: {benchmark_info['name']} ===\n\n")
        f.write(f"Function: {function_name} ({dimensions}D)\n")
        f.write(f"Properties: {benchmark_info['properties']}\n")
        f.write(f"Input dimension: {dimensions}D\n")
        f.write(f"Training data: {len(train_x)}\n")
        f.write(f"Test data: {len(test_x)}\n")
        f.write(f"Best kernel: {best['kernel']}\n")
        f.write(f"GPR MAPE: {test_mape:.6f} ({test_mape*100:.2f}% error)\n")
        f.write(f"Coverage: {coverage:.3f}\n")
        f.write(f"Empirical valid rate: {empirical_valid_rate:.6f}\n")
        f.write(f"Delta: {H.delta}\n")
        f.write(f"Eta: {H.eta}\n")
        f.write(f"n_small: {H.n_small}, epsilon: {eps_small:.6f}, violations: {outside_small}\n")
        f.write(f"n_large: {H.n_large}, epsilon: {eps_large:.6f}, violations: {outside_large}\n")
        if shift is not None:
            f.write(f"Shift vector: {shift}\n")
        f.write(f"\nBest hyperparameters:\n{best}\n")
    
    print(f"\n💾 Results saved to {results_filename}")
    print(f"✅ {dimensions}D Hoeffding analysis for {benchmark_info['name']} completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='N-Dimensional Hoeffding Analysis for Benchmark Functions')
    parser.add_argument('--function', '-f', type=str, default='sphere',
                        choices=list(BENCHMARK_FUNCTIONS_ND.keys()),
                        help='Benchmark function to analyze')
    parser.add_argument('--dimensions', '-d', type=int, default=3,
                        help='Number of dimensions (default: 3)')
    
    args = parser.parse_args()
    main(args.function, args.dimensions)
