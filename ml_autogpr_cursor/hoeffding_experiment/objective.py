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
    Pure MAPE-only objective function
    MAPE = Mean Absolute Percentage Error (0-1 scale, yüzdesel)
    0.01 = %1 ortalama hata, 0.10 = %10 ortalama hata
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

    # PURE MAPE: Sadece yüzdesel tahmin doğruluğu
    val_mape_lat = mape_manual(val_lat, mu_val)
    
    # Güvenlik kontrolü
    if not np.isfinite(val_mape_lat):
        return 1e9
        
    # En temiz yaklaşım: Sadece MAPE döndür
    return val_mape_lat  # 0.01 = %1 hata, 0.05 = %5 hata
