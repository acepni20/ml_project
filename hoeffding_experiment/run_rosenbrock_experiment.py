
#python -m hoeffding_experiment.run_rosenbrock_experiment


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

    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = rosenbrock_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting SIMPLIFIED Rosenbrock Function GPR Experiment")
    print("🔧 NO post-hoc calibration - same style as other benchmarks")
    print("=" * 60)
    
    cfg = Config()
    cfg.N_TRAIN = 150    
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 25    
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Global minimum: (1,1) with banana valley challenge")
    
    # Function verification
    test_minimum = torch.tensor([[1.0, 1.0]])
    min_value = rosenbrock_2d(test_minimum).item()
    print(f"🔍 Function verification:")
    print(f"   At global minimum (1,1): {min_value:.6f} (should be 0)")
    
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_rosenbrock_data(cfg)
    
    # Show data challenge
    train_values = train_y_obs.detach().cpu().numpy()
    print(f"📊 Training data range: [{train_values.min():.1f}, {train_values.max():.1f}]")
    if train_values.max() > 1000:
        print("   ⚠️ High value range - this is the Rosenbrock challenge!")
    
    print("\n🔍 Running Optuna optimization...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    covar_module = rebuild_from_params(best)
    mean_module = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
    
    # Evaluation (NO post-hoc calibration)
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("🎯 SIMPLIFIED ROSENBROCK RESULTS")
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f} ({test_mape*100:.2f}% avg error)")
    print(f"🎯 Coverage: {coverage:.3f} ({coverage*100:.1f}% success)")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    # Save results
    with open("simplified_rosenbrock_results.txt", "w") as f:
        f.write("=== SIMPLIFIED ROSENBROCK RESULTS ===\n")
        f.write(f"NO post-hoc calibration\n")
        f.write(f"Runtime: {total_time:.1f}s\n")
        f.write(f"MAPE: {test_mape:.6f}\n")
        f.write(f"Coverage: {coverage:.3f}\n")
        f.write(f"Best kernel: {best['kernel']}\n")
    
    # Comparison
    print(f"\n📊 BENCHMARK COMPARISON:")
    print(f"   Sphere MAPE: 0.7% (perfect)")
    print(f"   Ackley MAPE: 6.1% (multimodal)")  
    print(f"   Rosenbrock MAPE: {test_mape*100:.1f}% (extreme challenge)")
    
    difficulty = test_mape / 0.007368
    print(f"   Rosenbrock difficulty: {difficulty:.0f}x harder than Sphere")
    
    return best

if __name__ == "__main__":
    main()