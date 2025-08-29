import gpytorch
from .kernels import build_kernel, build_mean_function
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .config import Config
from .metrics import mape_manual, rmse, mae
import numpy as np

def objective(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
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

    # Çoklu metrik: MAPE problemli olabilir, RMSE daha robust
    val_mape_lat = mape_manual(val_lat, mu_val)
    val_rmse_lat = rmse(val_lat, mu_val)
    val_mae_lat = mae(val_lat, mu_val)
    
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    mean_var_val = (std_val**2).mean()

    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    var_excess  = max(0.0, mean_var_val - cfg.var_cap)

    # RMSE'yi ana metrik olarak kullan (daha robust)
    # MAPE'yi de dahil et ama ağırlığını azalt
    combined = (
        cfg.w_mape * 0.5 * val_mape_lat +      # MAPE ağırlığını yarıya indir
        cfg.w_mape * 0.5 * (val_rmse_lat / 100) +  # RMSE ekle (normalize et)
        cfg.w_cov  * (cov_deficit ** 2) +
        cfg.w_var  * var_excess
    )
    if not np.isfinite(combined):
        return 1e9
    return combined
