import gpytorch
import torch
import numpy as np
from kernels import build_kernel, build_mean_function
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from config import Config
from metrics import mae

def objective_max_ae(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    Objective function focused on minimizing max absolute error
    with secondary emphasis on mean absolute error and coverage
    """
    lr    = trial.suggest_float("lr", 0.001, 0.1, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 0.5, log=True)

    kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Training with more iterations for eMPC
    train_one(model, likelihood, train_x, train_y_obs, lr=lr, num_epochs=800)

    # VAL latent metrics
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Calculate metrics
    val_mae = mae(val_lat, mu_val)
    val_max_ae = np.max(np.abs(val_lat - mu_val))
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))

    # Primary objective: minimize max absolute error
    # Secondary: minimize mean absolute error and maintain good coverage
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Heavy weight on max_ae to achieve the goal of max_ae <= 0.05
    combined = (
        10.0 * val_max_ae +           # Primary focus on max absolute error
        1.0 * val_mae +               # Secondary focus on mean absolute error
        5.0 * (cov_deficit ** 2)      # Maintain good coverage
    )
    
    # Store metrics for analysis
    trial.set_user_attr("val_max_ae", val_max_ae)
    trial.set_user_attr("val_mae", val_mae)
    trial.set_user_attr("coverage_val", coverage_val)
    
    if not np.isfinite(combined):
        return 1e9
    return combined

def objective_mae_focused(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    Alternative objective that focuses primarily on MAE with max AE constraint
    """
    lr    = trial.suggest_float("lr", 0.001, 0.1, log=True)
    noise = trial.suggest_float("noise", 0.001, 0.1, log=True)  # Lower noise for eMPC

    kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)

    # Consider linear mean for piecewise linear eMPC
    if trial.suggest_categorical("use_linear_mean", [True, False]):
        mean_module = gpytorch.means.LinearMean(cfg.DIMENSIONS)
        mean_type = "linear"

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(0.001)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Training
    train_one(model, likelihood, train_x, train_y_obs, lr=lr, num_epochs=1000)

    # VAL latent metrics
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Calculate metrics
    val_mae = mae(val_lat, mu_val)
    val_max_ae = np.max(np.abs(val_lat - mu_val))
    
    # Penalty if max_ae exceeds threshold
    max_ae_penalty = 0.0
    if val_max_ae > 0.05:
        max_ae_penalty = 100.0 * (val_max_ae - 0.05) ** 2
    
    combined = val_mae + max_ae_penalty
    
    # Store metrics
    trial.set_user_attr("val_max_ae", val_max_ae)
    trial.set_user_attr("val_mae", val_mae)
    
    return combined