import gpytorch
from .kernels import build_kernel, build_mean_function
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual
import numpy as np

def objective(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    Simplified MAPE-only objective function
    Based on empirical observation that GPyTorch naturally provides good coverage
    """
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Eğitim
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrikler
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    # SIMPLIFIED: Only optimize MAPE
    val_mape_lat = mape_manual(val_lat, mu_val)
    
    # Still calculate coverage and variance for monitoring (but don't optimize them)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    mean_var_val = (std_val**2).mean()
    
    # Store metrics for analysis (but don't penalize)
    trial.set_user_attr("coverage", coverage_val)
    trial.set_user_attr("variance", mean_var_val)
    
    # Return ONLY MAPE for optimization
    if not np.isfinite(val_mape_lat):
        return 1e9
    return val_mape_lat  # Simple and clean!
