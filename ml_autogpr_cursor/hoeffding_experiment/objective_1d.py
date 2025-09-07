import torch
import gpytorch
from .kernels_1d import build_kernel_1d, build_mean_function_1d
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual
import numpy as np

def objective_1d(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """1D MAPE-only objective function - consistent with 2D benchmarks"""
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 0.60, log=True)

    kname, covar_module, outputscale = build_kernel_1d(trial)
    mean_module, mean_type = build_mean_function_1d(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Use simplified training (same as 2D)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrics - MAPE only
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Pure MAPE optimization (consistent with 2D)
    val_mape_lat = mape_manual(val_lat, mu_val)
    
    if not np.isfinite(val_mape_lat):
        return 1e9
        
    return val_mape_lat
