"""
Simplified Objective Functions for Testing
Compare different objective combinations to see which works best
"""

import gpytorch
from .kernels import build_kernel, build_mean_function
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual
import numpy as np

def objective_mape_only(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """Option 1: Just minimize MAPE (traditional ML approach)"""
    lr = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()
    val_mape_lat = mape_manual(val_lat, mu_val)

    return val_mape_lat  # Just MAPE!

def objective_mape_coverage(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """Option 2: MAPE + Coverage (your insight - percentage-based only)"""
    lr = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()
    
    val_mape_lat = mape_manual(val_lat, mu_val)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    
    # Both are percentage-based (0-1 scale)
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Simplified combination - equal importance to accuracy and calibration
    combined = val_mape_lat + (cov_deficit ** 2)
    
    return combined

def objective_current(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """Option 3: Your current multi-objective (for comparison)"""
    lr = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    val_mape_lat = mape_manual(val_lat, mu_val)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    mean_var_val = (std_val**2).mean()

    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    var_excess = max(0.0, mean_var_val - cfg.var_cap)

    combined = (
        cfg.w_mape * val_mape_lat +
        cfg.w_cov * (cov_deficit ** 2) +
        cfg.w_var * var_excess
    )
    
    return combined

def objective_balanced_percentage(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """Option 4: Balanced percentage-based (your suggestion refined)"""
    lr = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()
    
    val_mape_lat = mape_manual(val_lat, mu_val)  # 0-1 scale
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))  # 0-1 scale
    
    # Convert to "error" terms (both 0-1 scale)
    accuracy_error = val_mape_lat  # Already an error measure
    calibration_error = abs(coverage_val - cfg.coverage_target)  # Distance from 95%
    
    # Equal weight to both percentage-based metrics
    combined = accuracy_error + calibration_error
    
    return combined