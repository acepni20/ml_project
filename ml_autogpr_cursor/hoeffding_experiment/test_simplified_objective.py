"""
Test Simplified MAPE-Only Objective
Compare old vs new objective approach

Run with: python -m hoeffding_experiment.test_simplified_objective
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import sphere_2d
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

def prepare_test_data(cfg: Config):
    """Small test dataset for quick comparison"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Smaller dataset for quick testing
    all_train_x = torch.rand(100 + 50, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = sphere_2d(all_train_x).float()
    all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:100].to(device)
    val_x = all_train_x[100:].to(device)
    train_y_obs = all_train_y_obs[:100].to(device)
    val_y_lat = all_train_y_latent[100:].to(device)

    test_x = (torch.rand(200, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = sphere_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🧪 Testing Simplified MAPE-Only Objective")
    print("=" * 50)
    
    # Configuration for quick test
    cfg = Config()
    cfg.n_trials = 15  # Quick test
    
    print(f"📊 Quick test: 15 trials on Sphere function")
    print(f"🎯 OLD objective: MAPE + Coverage² + Variance")
    print(f"🎯 NEW objective: MAPE only")
    
    # Prepare data
    print("\n🔄 Preparing test data...")
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_test_data(cfg)
    
    # Test simplified objective
    print("\n🚀 Testing MAPE-only objective...")
    start_time = time.time()
    best_params = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    optuna_time = time.time() - start_time
    
    # Build and evaluate final model
    print("\n🎯 Building final model with simplified objective...")
    covar_module = rebuild_from_params(best_params)
    mean_module = rebuild_mean_from_params(best_params)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_params["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    train_one(model, likelihood, train_x, train_y_obs, lr=best_params["lr"])
    
    # Evaluate all metrics
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    
    test_mape = mape_manual(test_lat_np, mu_test)
    test_coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    test_variance = (std_test**2).mean()
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*50)
    print("🎯 SIMPLIFIED OBJECTIVE TEST RESULTS")
    print("="*50)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"🔧 Optuna time: {optuna_time:.1f}s ({optuna_time/15:.1f}s per trial)")
    print(f"🏆 Best kernel: {best_params['kernel']}")
    
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"   🎯 MAPE (optimized): {test_mape:.6f}")
    print(f"   📈 Coverage (monitored): {test_coverage:.3f}")
    print(f"   📊 Variance (monitored): {test_variance:.6f}")
    
    # Analysis
    print(f"\n🧪 OBJECTIVE SIMPLIFICATION ANALYSIS:")
    print(f"   Optimization target: MAPE only")
    print(f"   Coverage achieved: {test_coverage:.3f} ({'✅ Excellent' if test_coverage > 0.95 else '⚠️ Below target' if test_coverage > 0.90 else '❌ Poor'})")
    print(f"   Variance level: {test_variance:.6f} ({'✅ Efficient' if test_variance < 2.0 else '⚠️ High uncertainty'})")
    
    # Verdict
    if test_coverage > 0.95 and test_variance < 2.0:
        print(f"   🎉 SUCCESS: MAPE-only objective achieves all goals!")
        print(f"   💡 Insight confirmed: GPyTorch naturally provides good coverage")
    elif test_coverage > 0.90:
        print(f"   ✅ GOOD: MAPE-only works well, minor coverage gap")
        print(f"   💭 Consider: coverage monitoring is still valuable")
    else:
        print(f"   ⚠️  CAUTION: MAPE-only may need coverage constraint")
        print(f"   💭 Consider: hybrid approach for safety")
    
    # Compare with previous results
    print(f"\n📊 COMPARISON WITH PREVIOUS SPHERE RESULTS:")
    print(f"   Previous (multi-objective): MAPE=0.007368, Coverage=96.7%")
    print(f"   Current (MAPE-only): MAPE={test_mape:.6f}, Coverage={test_coverage:.3f}")
    
    improvement = (0.007368 - test_mape) / 0.007368 * 100
    coverage_change = (test_coverage - 0.967) / 0.967 * 100
    
    print(f"   MAPE change: {improvement:+.1f}%")
    print(f"   Coverage change: {coverage_change:+.1f}%")
    
    return best_params, test_mape, test_coverage, test_variance

if __name__ == "__main__":
    results = main()