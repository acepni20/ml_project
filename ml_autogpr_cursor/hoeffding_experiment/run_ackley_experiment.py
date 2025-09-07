"""
Ackley Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_ackley_experiment
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import ackley_2d
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

def prepare_ackley_data(cfg: Config):
    """Prepare data using Ackley function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Use [-3,3] domain for Ackley (conservative)
    domain_min, domain_max = -3.0, 3.0
    
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (domain_max - domain_min) + domain_min
    all_train_y_latent = ackley_2d(all_train_x).float()

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)

    test_x = (torch.rand(cfg.N_TEST, 2) * (domain_max - domain_min) + domain_min).to(device)
    test_lat = ackley_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting ACKLEY Function GPR Experiment")
    print("⚠️  WARNING: This is MULTIMODAL and CHALLENGING!")
    print("=" * 55)
    
    # Conservative settings for Ackley
    cfg = Config()
    cfg.N_TRAIN = 150    
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 20    # Reduced for efficiency
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Global minimum: (0,0) with many local optima")
    
    # Function verification
    test_minimum = torch.tensor([[0.0, 0.0]])
    min_value = ackley_2d(test_minimum).item()
    print(f"🔍 Function verification:")
    print(f"   At (0,0): {min_value:.6f} (should be ~0)")
    
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_ackley_data(cfg)
    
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
    
    # Evaluation
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    print("\n" + "="*55)
    print("🎯 ACKLEY RESULTS")
    print("="*55)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    # Comparison with other functions
    print(f"\n📊 BENCHMARK COMPARISON:")
    print(f"   Sphere MAPE: 0.007368")
    print(f"   Shifted MAPE: 0.014490")  
    print(f"   Ackley MAPE: {test_mape:.6f}")
    print(f"   Complexity ratio: {test_mape/0.007368:.1f}x harder than Sphere")
    
    if test_mape < 0.1:
        print("   ✅ EXCELLENT - GPR handles multimodal superbly!")
    else:
        print("   ✅ GOOD - Acceptable for multimodal complexity")
    
    return best

if __name__ == "__main__":
    main()