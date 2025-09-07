"""
Shifted Sphere Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_shifted_sphere_experiment

This tests robustness to displaced optima - global minimum at (1.5, -1.0) instead of (0,0)
Properties: Unimodal, Separable, SHIFTED, Convex
Expected: Similar performance to regular sphere, tests shift robustness
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import shifted_sphere_2d
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

def prepare_shifted_sphere_data(cfg: Config):
    """Prepare data using Shifted Sphere function (minimum at 1.5, -1.0)"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = shifted_sphere_2d(all_train_x).float()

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
    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = shifted_sphere_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def evaluate_shifted_sphere_model(model, train_x, val_x, test_x, val_y_lat, test_lat, coverage_target=0.95):
    """Evaluate model on shifted sphere function"""
    # Predictions
    mu_train, std_train = predict_latent_mean_std(model, train_x)
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    
    # True values
    train_lat = shifted_sphere_2d(train_x).detach().cpu().numpy()
    val_lat = val_y_lat.detach().cpu().numpy()
    test_lat_np = test_lat.detach().cpu().numpy()
    
    # MAPE calculations
    mape_train = mape_manual(train_lat, mu_train)
    mape_val = mape_manual(val_lat, mu_val)
    mape_test = mape_manual(test_lat_np, mu_test)
    
    # Coverage calculations
    cov_train = np.mean((train_lat >= mu_train - 1.96*std_train) & (train_lat <= mu_train + 1.96*std_train))
    cov_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    cov_test = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    # Mean variances
    mean_var_train = (std_train**2).mean()
    mean_var_val = (std_val**2).mean()
    mean_var_test = (std_test**2).mean()
    
    return {
        'mape_train_lat': mape_train,
        'mape_val_lat': mape_val,
        'mape_test_lat': mape_test,
        'cov_train': cov_train,
        'cov_val': cov_val,
        'cov_test': cov_test,
        'mean_var_train': mean_var_train,
        'mean_var_val': mean_var_val,
        'mean_var_test': mean_var_test,
        'mu_test': mu_test,
        'std_test': std_test
    }

def main():
    print("🚀 Starting SHIFTED Sphere Function GPR Experiment")
    print("=" * 55)
    
    # Configuration
    cfg = Config()
    
    # Use same settings that worked well for regular sphere
    cfg.N_TRAIN = 150    
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 25    
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Global minimum: (1.5, -1.0) instead of (0,0)")
    print(f"🌱 Random seed: {cfg.seed}")
    
    # Prepare data
    print("\n🔄 Preparing Shifted Sphere function data...")
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_shifted_sphere_data(cfg)
    data_time = time.time() - start_time
    print(f"✅ Data prepared in {data_time:.2f}s")
    
    # Quick verification of shift
    test_minimum = torch.tensor([[1.5, -1.0]])
    min_value = shifted_sphere_2d(test_minimum).item()
    test_origin = torch.tensor([[0.0, 0.0]])  
    origin_value = shifted_sphere_2d(test_origin).item()
    print(f"🔍 Function verification:")
    print(f"   At (1.5, -1.0): {min_value:.6f} (should be ~0)")
    print(f"   At (0.0, 0.0): {origin_value:.6f} (should be ~3.25)")
    
    # Optuna optimization
    print("\n🔍 Running Optuna hyperparameter optimization...")
    optuna_start = time.time()
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    optuna_time = time.time() - optuna_start
    print(f"✅ Optuna completed in {optuna_time:.1f}s")
    print(f"🏆 Best params: {best}")
    
    # Final model training
    print("\n🎯 Training final model with best parameters...")
    covar_module = rebuild_from_params(best)
    mean_module = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    final_train_start = time.time()
    train_loss = train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
    final_train_time = time.time() - final_train_start
    print(f"✅ Final training completed in {final_train_time:.2f}s")
    
    # Evaluation
    print("\n📈 Evaluating model performance...")
    evals = evaluate_shifted_sphere_model(model, train_x, val_x, test_x, val_y_lat, test_lat, cfg.coverage_target)
    
    # Results
    total_time = time.time() - start_time
    print("\n" + "="*55)
    print("🎯 SHIFTED SPHERE FUNCTION GPR RESULTS")
    print("="*55)
    print(f"⏱️  Total execution time: {total_time:.1f}s")
    print(f"📊 Training time: {final_train_time:.2f}s")
    print(f"🔧 Optuna time: {optuna_time:.1f}s")
    
    print(f"\n📈 LATENT FUNCTION METRICS:")
    print(f"   Train MAPE: {evals['mape_train_lat']:.6f}")
    print(f"   Val   MAPE: {evals['mape_val_lat']:.6f}")
    print(f"   Test  MAPE: {evals['mape_test_lat']:.6f}")
    
    print(f"\n🎯 COVERAGE (95% Confidence Intervals):")
    print(f"   Train: {evals['cov_train']:.3f}")
    print(f"   Val:   {evals['cov_val']:.3f}")
    print(f"   Test:  {evals['cov_test']:.3f}")
    
    print(f"\n📊 MEAN VARIANCE:")
    print(f"   Train: {evals['mean_var_train']:.6f}")
    print(f"   Val:   {evals['mean_var_val']:.6f}")
    print(f"   Test:  {evals['mean_var_test']:.6f}")
    
    print(f"\n🏆 BEST HYPERPARAMETERS:")
    for key, value in best.items():
        print(f"   {key}: {value}")
    
    # Save results
    results_filename = "shifted_sphere_results.txt"
    with open(results_filename, 'w') as f:
        f.write("=== SHIFTED SPHERE FUNCTION GPR EXPERIMENT RESULTS ===\n\n")
        f.write(f"Global minimum: (1.5, -1.0)\n")
        f.write(f"Execution time: {total_time:.1f}s\n")
        f.write(f"Best kernel: {best['kernel']}\n")
        f.write(f"Best mean: {best['mean_function']}\n")
        f.write(f"Test MAPE: {evals['mape_test_lat']:.6f}\n")
        f.write(f"Test Coverage: {evals['cov_test']:.3f}\n")
        f.write(f"Best params: {best}\n")
    print(f"\n💾 Results saved to {results_filename}")
    
    # Performance comparison with regular sphere
    print(f"\n🔄 SHIFT ROBUSTNESS ANALYSIS:")
    print(f"   Function: f(x,y) = (x-1.5)² + (y+1.0)²")
    print(f"   Displacement: Global min moved from (0,0) → (1.5,-1.0)")
    print(f"   Expected: Similar performance to regular sphere")
    
    print(f"\n💻 HARDWARE PERFORMANCE:")
    print(f"   Training efficiency: {len(train_x)/final_train_time:.0f} samples/second")
    print(f"   Memory usage: ~{(cfg.N_TRAIN + cfg.N_VAL + cfg.N_TEST) * 16 / 1024:.0f}KB")
    
    if total_time < 90:
        print("   ✅ Excellent! Ready for Ackley next.")
    elif total_time < 150:
        print("   ✅ Good performance! Can proceed confidently.")
    else:
        print("   ⚠️  Consider reducing trials for Ackley.")
    
    print(f"\n🎯 NEXT STEP: Compare with regular Sphere results!")
    print(f"   Regular Sphere MAPE: ~0.007368")
    print(f"   Shifted Sphere MAPE: {evals['mape_test_lat']:.6f}")
    print(f"   Shift impact: {abs(evals['mape_test_lat'] - 0.007368) / 0.007368 * 100:.1f}% difference")
    
    return best, evals

if __name__ == "__main__":
    best_params, evaluation_results = main()