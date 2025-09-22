import gpytorch
import numpy as np
from kernels import build_kernel, build_mean_function
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from config import Config
from metrics import mae

def objective_mae(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    MAE + Coverage objective optimized for max absolute error <= 0.05
    Focuses on maximum absolute error control rather than percentage errors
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

    # Calculate MAE and MAX AE
    val_mae = mae(val_lat, mu_val)
    val_max_ae = np.max(np.abs(val_lat - mu_val))  # Maximum absolute error
    
    # Coverage calculation
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))

    # OBJECTIVE: Prioritize MAX AE control + Coverage
    # Heavy penalty if max AE exceeds target
    max_ae_penalty = 0.0
    target_max_ae = 0.05  # Target: max AE <= 0.05
    
    if val_max_ae > target_max_ae:
        # Exponential penalty for exceeding max AE threshold
        excess = val_max_ae - target_max_ae
        max_ae_penalty = 100.0 * (excess ** 2)
    
    # Coverage deficit penalty
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    combined = (
        cfg.w_mae * val_mae +                    # Mean absolute error 
        max_ae_penalty +                         # Heavy penalty for max AE > 0.05
        cfg.w_cov * (cov_deficit ** 2)          # Coverage penalty
    )
    
    # Store additional metrics for monitoring
    trial.set_user_attr("max_ae", val_max_ae)
    trial.set_user_attr("mae", val_mae)
    trial.set_user_attr("coverage", coverage_val)
    
    if not np.isfinite(combined):
        return 1e9
    return combined