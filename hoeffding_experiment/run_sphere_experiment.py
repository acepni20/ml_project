"""
Sphere Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_sphere_experiment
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
from .io_utils import save_results_txt

def prepare_sphere_data(cfg: Config):
    """Prepare data using Sphere function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = sphere_2d(all_train_x).float()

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
    test_lat = sphere_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting Sphere Function GPR Experiment")
    print("=" * 50)
    
    # Use smaller config for testing
    cfg = Config()
    cfg.N_TRAIN = 150    # Reduced for faster testing
    cfg.N_VAL = 75       
    cfg.N_TEST = 300     
    cfg.n_trials = 25    # Reduced from 50
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    
    # Prepare data
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_sphere_data(cfg)
    
    # Run optimization
    print("\n🔍 Running Optuna optimization...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    # Final model
    covar_module = rebuild_from_params(best)
    mean_module = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
    
    # Evaluate
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*50)
    print("🎯 SPHERE RESULTS")  
    print("="*50)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")

    return best
#results:
#==================================================
#🎯 SPHERE RESULTS
#==================================================
#⏱️  Total time: 105.8s
#📊 Test MAPE: 0.007368
#🎯 Coverage: 0.967
#🏆 Best kernel: RQ


if __name__ == "__main__":
    main()