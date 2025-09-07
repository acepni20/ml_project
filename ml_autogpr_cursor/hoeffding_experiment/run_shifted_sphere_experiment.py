"""
Shifted Sphere Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_shifted_sphere_experiment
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

    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = shifted_sphere_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting SHIFTED Sphere Function GPR Experiment")
    print("=" * 55)
    
    cfg = Config()
    cfg.N_TRAIN = 150    
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 25    
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"🎯 Global minimum: (1.5, -1.0) instead of (0,0)")
    
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_shifted_sphere_data(cfg)
    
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
    print("🎯 SHIFTED SPHERE RESULTS")
    print("="*55)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    # Quick comparison with regular sphere
    print(f"\n📊 SHIFT ROBUSTNESS:")
    print(f"   Regular Sphere MAPE: 0.007368")
    print(f"   Shifted Sphere MAPE: {test_mape:.6f}")
    print(f"   Performance change: {((test_mape/0.007368)-1)*100:+.1f}%")
    
    return best

if __name__ == "__main__":
    main()