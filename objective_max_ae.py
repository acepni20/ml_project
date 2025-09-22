import gpytorch
from .kernels import build_kernel, build_mean_function
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual, mae
import numpy as np

def objective_with_max_ae(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat, max_ae_target=0.05):
    """
    Enhanced objective that specifically penalizes maximum absolute error
    Combines MAE, coverage, and heavily penalizes max AE violations
    """
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Training
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrics
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Calculate all metrics
    val_mae = mae(val_lat, mu_val)
    val_max_ae = np.max(np.abs(val_lat - mu_val))
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    
    # Coverage penalty
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Max AE penalty - heavily penalize violations
    max_ae_violation = max(0.0, val_max_ae - max_ae_target)
    max_ae_penalty = max_ae_violation ** 2  # Quadratic penalty for violations
    
    # ENHANCED OBJECTIVE: MAE + Coverage + Heavy Max AE Penalty
    combined = (
        cfg.w_mae * val_mae +                    # Reward good average performance
        cfg.w_cov * (cov_deficit ** 2) +         # Penalize poor coverage
        100.0 * max_ae_penalty                   # HEAVILY penalize max AE violations
    )
    
    if not np.isfinite(combined):
        return 1e9
    
    return combined

def objective_with_adaptive_max_ae(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat, max_ae_target=0.05):
    """
    Adaptive objective that increases max AE penalty as training progresses
    Uses trial number to determine penalty strength
    """
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Training
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrics
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Calculate metrics
    val_mae = mae(val_lat, mu_val)
    val_max_ae = np.max(np.abs(val_lat - mu_val))
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    
    # Coverage penalty
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Adaptive Max AE penalty - gets stronger with more trials
    max_ae_violation = max(0.0, val_max_ae - max_ae_target)
    # Start with moderate penalty, increase as search progresses
    adaptive_weight = min(200.0, 50.0 + trial.number * 3.0)  
    max_ae_penalty = adaptive_weight * (max_ae_violation ** 2)
    
    # ADAPTIVE OBJECTIVE
    combined = (
        cfg.w_mae * val_mae +
        cfg.w_cov * (cov_deficit ** 2) +
        max_ae_penalty
    )
    
    if not np.isfinite(combined):
        return 1e9
    
    return combined

def objective_robust(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat, max_ae_target=0.05, percentile=95):
    """
    Robust objective that penalizes high percentile errors (default 95th percentile)
    This is less sensitive to outliers than max AE but still catches bad worst-case performance
    """
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Training
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrics
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # Calculate metrics
    val_mae = mae(val_lat, mu_val)
    abs_errors = np.abs(val_lat - mu_val)
    val_percentile_ae = np.percentile(abs_errors, percentile)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    
    # Coverage penalty
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Percentile AE penalty - robust to outliers
    percentile_violation = max(0.0, val_percentile_ae - max_ae_target)
    percentile_penalty = 80.0 * (percentile_violation ** 2)
    
    # ROBUST OBJECTIVE
    combined = (
        cfg.w_mae * val_mae +
        cfg.w_cov * (cov_deficit ** 2) +
        percentile_penalty
    )
    
    if not np.isfinite(combined):
        return 1e9
    
    return combined