import gpytorch
from .kernels import build_kernel, build_mean_function
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual, max_absolute_error
import numpy as np

def objective(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    MAPE + Coverage + Max AE objective - Anti-overfitting version
    Balances accuracy, uncertainty calibration, and maximum error constraint
    Key addition: Max AE penalty to prevent overfitting and ensure generalization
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

    val_mape_lat = mape_manual(val_lat, mu_val)
    val_max_ae = max_absolute_error(val_lat, mu_val)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))

    # ANTI-OVERFITTING OBJECTIVE: MAPE + Coverage + Max AE constraint
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    
    # Max AE penalty: heavily penalize if above target, reward if below
    max_ae_penalty = max(0.0, val_max_ae - cfg.max_ae_target) ** 2
    
    combined = (
        cfg.w_mape * val_mape_lat +
        cfg.w_cov  * (cov_deficit ** 2) +
        cfg.w_max_ae * max_ae_penalty  # Key anti-overfitting term
    )
    
    if not np.isfinite(combined):
        return 1e9
    return combined
