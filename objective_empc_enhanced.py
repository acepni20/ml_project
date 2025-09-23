import gpytorch
import torch
import numpy as np
from kernels_enhanced import build_kernel_enhanced
from kernels import build_mean_function, build_kernel, rebuild_from_params
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from config import Config
from metrics import mae

def objective_empc_max_ae(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    Enhanced objective for eMPC focused on achieving max AE <= 0.05
    Uses enhanced kernels suitable for piecewise linear functions
    """
    # Hyperparameters
    lr = trial.suggest_float("lr", 0.001, 0.05, log=True)
    noise = trial.suggest_float("noise", 0.0001, 0.01, log=True)  # Very low noise for deterministic eMPC
    
    # Use enhanced kernel selection
    use_enhanced = trial.suggest_categorical("use_enhanced_kernel", [True, False])
    if use_enhanced:
        from kernels_enhanced import build_kernel_enhanced
        kname, covar_module, outputscale = build_kernel_enhanced(trial, cfg.DIMENSIONS)
    else:
        kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
    
    # Mean function - linear often works well for piecewise linear
    mean_type = trial.suggest_categorical("mean_function", ["linear", "constant", "zero"])
    if mean_type == "linear":
        mean_module = gpytorch.means.LinearMean(cfg.DIMENSIONS)
    elif mean_type == "constant":
        mean_module = gpytorch.means.ConstantMean()
    else:
        mean_module = gpytorch.means.ZeroMean()
    
    # Very tight noise constraint for deterministic function
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-6)
    )
    likelihood.noise = noise
    
    # Create and train model
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    
    # Train with more iterations and potentially multiple restarts
    best_loss = float('inf')
    n_restarts = trial.suggest_int("n_restarts", 1, 3)
    
    for restart in range(n_restarts):
        # Reinitialize if not first restart
        if restart > 0:
            model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
            # Add small random noise to initialization
            for param in model.parameters():
                if param.requires_grad:
                    param.data.add_(torch.randn_like(param.data) * 0.01)
        
        # Train
        loss = train_one(model, likelihood, train_x, train_y_obs, lr=lr, num_epochs=1000, es_patience=150)
        if loss < best_loss:
            best_loss = loss
            best_model = model
    
    model = best_model
    
    # Evaluate on validation set
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat_np = val_y_lat.detach().cpu().numpy()
    
    # Metrics
    val_mae = mae(val_lat_np, mu_val)
    val_max_ae = np.max(np.abs(val_lat_np - mu_val))
    val_rmse = np.sqrt(np.mean((val_lat_np - mu_val)**2))
    
    # Percentile errors for more detailed analysis
    errors = np.abs(val_lat_np - mu_val)
    p90 = np.percentile(errors, 90)
    p95 = np.percentile(errors, 95)
    
    # Objective with heavy penalty for max_ae > 0.05
    if val_max_ae <= 0.05:
        # If we meet the target, optimize for other metrics too
        objective = val_mae + 0.1 * val_rmse
    else:
        # Heavy penalty that grows quadratically with distance from target
        excess = val_max_ae - 0.05
        penalty = 10.0 + 100.0 * (excess ** 2)
        objective = penalty + val_mae
    
    # Store detailed metrics
    trial.set_user_attr("val_max_ae", val_max_ae)
    trial.set_user_attr("val_mae", val_mae)
    trial.set_user_attr("val_rmse", val_rmse)
    trial.set_user_attr("val_p90", p90)
    trial.set_user_attr("val_p95", p95)
    trial.set_user_attr("kernel", kname)
    trial.set_user_attr("mean_function", mean_type)
    
    return objective

def objective_empc_robust(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """
    Robust objective that tries different strategies for eMPC
    """
    # Strategy selection
    strategy = trial.suggest_categorical("strategy", ["low_noise", "adaptive_noise", "multi_scale"])
    
    if strategy == "low_noise":
        # Very low noise for deterministic function
        noise = trial.suggest_float("noise", 1e-6, 1e-3, log=True)
        noise_constraint = 1e-7
    elif strategy == "adaptive_noise":
        # Adaptive noise based on local variance
        noise = trial.suggest_float("noise", 1e-4, 1e-2, log=True)
        noise_constraint = 1e-5
    else:  # multi_scale
        # Standard noise with multi-scale kernel
        noise = trial.suggest_float("noise", 1e-3, 1e-1, log=True)
        noise_constraint = 1e-4
    
    lr = trial.suggest_float("lr", 0.001, 0.05, log=True)
    
    # Kernel selection based on strategy
    if strategy == "multi_scale":
        # Force composite kernels for multi-scale
        kernel_choices = ["Linear+RBF", "Linear+Matern", "RBF+Matern"]
        kernel_name = trial.suggest_categorical("kernel", kernel_choices)
    else:
        # Allow all kernels
        kname, covar_module, outputscale = build_kernel(trial, cfg.DIMENSIONS)
        kernel_name = kname
    
    # Build kernel
    if strategy == "multi_scale" or kernel_name in ["Linear+RBF", "Linear+Matern", "RBF+Matern"]:
        # Rebuild with specific parameters
        params = {"kernel": kernel_name}
        for key in ["lengthscale", "rbf_lengthscale", "matern_lengthscale", "nu", "alpha", "outputscale"]:
            if key in trial.params:
                params[key] = trial.params[key]
        covar_module = rebuild_from_params(params, cfg.DIMENSIONS)
    
    # Mean function
    mean_module, mean_type = build_mean_function(trial, cfg.DIMENSIONS)
    
    # Likelihood
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(noise_constraint)
    )
    likelihood.noise = noise
    
    # Model
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)
    
    # Training with strategy-specific settings
    if strategy == "low_noise":
        num_epochs = 1500  # More epochs for low noise
        es_patience = 200
    else:
        num_epochs = 1000
        es_patience = 150
    
    train_one(model, likelihood, train_x, train_y_obs, lr=lr, num_epochs=num_epochs, es_patience=es_patience)
    
    # Evaluate
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat_np = val_y_lat.detach().cpu().numpy()
    
    # Metrics
    val_mae = mae(val_lat_np, mu_val)
    val_max_ae = np.max(np.abs(val_lat_np - mu_val))
    
    # Objective
    if val_max_ae <= 0.05:
        objective = val_mae
    else:
        objective = 10.0 * val_max_ae + val_mae
    
    # Store metrics
    trial.set_user_attr("val_max_ae", val_max_ae)
    trial.set_user_attr("val_mae", val_mae)
    trial.set_user_attr("strategy", strategy)
    
    return objective