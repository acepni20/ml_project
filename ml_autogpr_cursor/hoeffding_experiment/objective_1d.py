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
    """1D objective function - simple MAPE minimization like your original."""
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 0.60, log=True)

    try:
        kname, covar_module, outputscale = build_kernel_1d(trial)
        mean_module, mean_type = build_mean_function_1d(trial)

        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
        )
        likelihood.noise = noise

        model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

        # Training with validation-based early stopping 
        model.train(); likelihood.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

        best_val_mape = float("inf")
        patience = 60
        noimp = 0

        with gpytorch.settings.cholesky_jitter(1e-3):
            for _ in range(200):
                opt.zero_grad()
                out = model(train_x)
                loss = -mll(out, train_y_obs)
                if torch.isnan(loss):
                    return 1e9
                loss.backward()
                opt.step()

                # Validation MAPE check 
                model.eval(); likelihood.eval()
                with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
                    pred_val = likelihood(model(val_x))
                    mu_val = pred_val.mean.detach().cpu().numpy()
                    val_mape = mape_manual(val_y_lat.detach().cpu().numpy(), mu_val)
                model.train(); likelihood.train()

                if val_mape < best_val_mape - 1e-6:
                    best_val_mape, noimp = val_mape, 0
                else:
                    noimp += 1
                    if noimp >= patience:
                        break

        return best_val_mape

    except Exception as e:
        return 1e9
