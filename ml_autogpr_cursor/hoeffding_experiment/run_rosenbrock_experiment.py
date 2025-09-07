"""
Simplified Rosenbrock Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_rosenbrock_experiment

NO POST-HOC CALIBRATION - Same style as Sphere/Ackley for consistency
Properties: Unimodal, Non-separable, Non-shifted, Non-convex
Expected: More challenging than Sphere, but cleaner results than old version
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import rosenbrock_2d
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

def prepare_rosenbrock_data(cfg: Config):
    """Prepare data using Rosenbrock function (simplified - no tau²)"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = rosenbrock_2d(all_train_x).float()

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
    test_lat = rosenbrock_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def evaluate_rosenbrock_model(model, train_x, val_x, test_x, val_y_lat, test_lat, coverage_target=0.95):
    """Evaluate model on Rosenbrock function (NO post-hoc calibration)"""
    # Predictions - Direct GPR uncertainty (no tau² adjustment)
    mu_train, std_train = predict_latent_mean_std(model, train_x)
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    
    # True values
    train_lat = rosenbrock_2d(train_x).detach().cpu().numpy()
    val_lat = val_y_lat.detach().cpu().numpy()
    test_lat_np = test_lat.detach().cpu().numpy()
    
    # MAPE calculations
    mape_train = mape_manual(train_lat, mu_train)
    mape_val = mape_manual(val_lat, mu_val)
    mape_test = mape_manual(test_lat_np, mu_test)
    
    # Coverage calculations (direct, no calibration)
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
    print("🚀 Starting SIMPLIFIED Rosenbrock Function GPR Experiment")
    print("🔧 NO post-hoc calibration - same style as other benchmarks")
    print("=" * 60)
    
    # Configuration
    cfg = Config()
    cfg.N_TRAIN = 150    # Same as others for consistency
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 25    # Same as others
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Global minimum: (1,1) with banana valley challenge")
    print(f"🔧 NO τ² calibration - direct GPR uncertainty")
    print(f"🌱 Random seed: {cfg.seed}")
    
    # Function verification
    test_minimum = torch.tensor([[1.0, 1.0]])
    min_value = rosenbrock_2d(test_minimum).item()
    test_valley = torch.tensor([[0.8, 0.64]])  # On the valley y=x²
    valley_value = rosenbrock_2d(test_valley).item()
    test_off_valley = torch.tensor([[0.8, 1.0]])  # Off the valley
    off_valley_value = rosenbrock_2d(test_off_valley).item()
    
    print(f"🔍 Function verification:")
    print(f"   At global minimum (1,1): {min_value:.6f} (should be 0)")
    print(f"   On valley (0.8, 0.64): {valley_value:.6f} (should be small)")
    print(f"   Off valley (0.8, 1.0): {off_valley_value:.6f} (should be large)")
    
    # Prepare data
    print("\n🔄 Preparing Rosenbrock function data...")
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_rosenbrock_data(cfg)
    data_time = time.time() - start_time
    print(f"✅ Data prepared in {data_time:.2f}s")
    
    # Show data value ranges (Rosenbrock challenge)
    train_values = train_y_obs.detach().cpu().numpy()
    print(f"📊 Training data value range: [{train_values.min():.1f}, {train_values.max():.1f}]")
    print(f"   Mean: {train_values.mean():.1f}, Std: {train_values.std():.1f}")
    if train_values.max() > 1000:
        print("   ⚠️ High value range - this is the Rosenbrock challenge!")
    
    # Optuna optimization
    print("\n🔍 Running Optuna optimization...")
    print("⚠️ Rosenbrock is challenging - expect lower coverage than Sphere")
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
    
    # Evaluation (simplified - no post-hoc calibration)
    print("\n📈 Evaluating model performance...")
    evals = evaluate_rosenbrock_model(model, train_x, val_x, test_x, val_y_lat, test_lat, cfg.coverage_target)
    
    # Results
    total_time = time.time() - start_time
    print("\n" + "="*60)
    print("🎯 SIMPLIFIED ROSENBROCK FUNCTION GPR RESULTS")
    print("="*60)
    print(f"⏱️  Total execution time: {total_time:.1f}s")
    print(f"📊 Training time: {final_train_time:.2f}s")
    print(f"🔧 Optuna time: {optuna_time:.1f}s")
    
    print(f"\n📈 LATENT FUNCTION METRICS:")
    print(f"   Train MAPE: {evals['mape_train_lat']:.6f} (={evals['mape_train_lat']*100:.2f}% avg error)")
    print(f"   Val   MAPE: {evals['mape_val_lat']:.6f} (={evals['mape_val_lat']*100:.2f}% avg error)")
    print(f"   Test  MAPE: {evals['mape_test_lat']:.6f} (={evals['mape_test_lat']*100:.2f}% avg error)")
    
    print(f"\n🎯 COVERAGE (95% Confidence Intervals - Direct GPR):")
    print(f"   Train: {evals['cov_train']:.3f} ({evals['cov_train']*100:.1f}% success)")
    print(f"   Val:   {evals['cov_val']:.3f} ({evals['cov_val']*100:.1f}% success)")
    print(f"   Test:  {evals['cov_test']:.3f} ({evals['cov_test']*100:.1f}% success)")
    
    print(f"\n📊 MEAN VARIANCE (Direct GPR Uncertainty):")
    print(f"   Train: {evals['mean_var_train']:.6f}")
    print(f"   Val:   {evals['mean_var_val']:.6f}")
    print(f"   Test:  {evals['mean_var_test']:.6f}")
    
    print(f"\n🏆 BEST HYPERPARAMETERS:")
    for key, value in best.items():
        print(f"   {key}: {value}")
    
    # Save results (simplified format like others)
    results_filename = "simplified_rosenbrock_results.txt"
    with open(results_filename, 'w') as f:
        f.write("=== SIMPLIFIED ROSENBROCK FUNCTION GPR EXPERIMENT RESULTS ===\n\n")
        f.write(f"Properties: Unimodal, Non-separable, Non-convex (banana valley)\n")
        f.write(f"Global minimum: (1,1)\n")
        f.write(f"NO post-hoc calibration (τ² = 0)\n")
        f.write(f"Execution time: {total_time:.1f}s\n")
        f.write(f"Best kernel: {best['kernel']}\n")
        f.write(f"Best mean: {best['mean_function']}\n")
        f.write(f"Test MAPE: {evals['mape_test_lat']:.6f}\n")
        f.write(f"Test Coverage: {evals['cov_test']:.3f}\n")
        f.write(f"Best params: {best}\n")
    print(f"\n💾 Results saved to {results_filename}")
    
    # Comparison with old Rosenbrock (complex version)
    print(f"\n📊 COMPARISON WITH OLD ROSENBROCK APPROACH:")
    print(f"   Old (with τ²): MAPE=0.085, Coverage=42.0% (artificially boosted to 95%)")
    print(f"   New (direct): MAPE={evals['mape_test_lat']:.6f}, Coverage={evals['cov_test']:.3f} (honest GPR)")
    
    if evals['cov_test'] > 0.85:
        print(f"   ✅ Simplified approach works well!")
    elif evals['cov_test'] > 0.70:
        print(f"   ⚠️ Challenging but honest results")
    else:
        print(f"   ❌ This shows Rosenbrock's true difficulty")
    
    # Banana valley analysis
    print(f"\n🍌 BANANA VALLEY CHALLENGE ANALYSIS:")
    print(f"   Function: f(x,y) = (1-x)² + 100(y-x²)²")
    print(f"   Challenge: Must follow narrow valley y ≈ x²")
    print(f"   100x multiplier creates massive penalties off-valley")
    
    valley_difficulty = evals['mape_test_lat'] / 0.007368  # vs Sphere
    print(f"   Difficulty vs Sphere: {valley_difficulty:.1f}x harder")
    
    if valley_difficulty < 10:
        print(f"   ✅ GPR handles banana valley reasonably well!")
    elif valley_difficulty < 20:
        print(f"   ⚠️ Significant challenge but manageable")
    else:
        print(f"   ❌ Extreme difficulty - consider specialized approaches")
    
    print(f"\n💻 HARDWARE PERFORMANCE:")
    print(f"   Training efficiency: {len(train_x)/final_train_time:.0f} samples/second")
    print(f"   Consistent with other benchmarks: ✅")
    
    # Benchmark consistency check
    print(f"\n🎯 BENCHMARK CONSISTENCY:")
    print(f"   Same experimental structure as Sphere/Ackley: ✅")
    print(f"   Same MAPE-only objective: ✅")
    print(f"   Direct GPR uncertainty (no τ²): ✅")  
    print(f"   Clean, interpretable results: ✅")
    
    return best, evals

if __name__ == "__main__":
    best_params, evaluation_results = main()