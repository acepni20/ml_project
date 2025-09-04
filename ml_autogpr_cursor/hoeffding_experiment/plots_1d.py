import matplotlib.pyplot as plt
import numpy as np
from .funcs import rosenbrock_1d

def plot_1d_gp_results(evals, best_params, train_x, train_y_obs, val_x, val_y_lat, cfg, title_suffix=""):
    """Create beautiful 1D GP visualization matching your original style."""
    # Extract data
    test_x = evals["test_x"]
    test_y_true = evals["test_y_true"]
    mu_test = evals["mu_test"]
    std_test = evals["std_test"]
    
    train_x_np = train_x.detach().cpu().numpy().squeeze()
    train_y_obs_np = train_y_obs.detach().cpu().numpy().squeeze()
    val_x_np = val_x.detach().cpu().numpy().squeeze()
    val_y_obs_np = val_y_lat.detach().cpu().numpy().squeeze()
    
    # Create figure with your original style
    plt.figure(figsize=(12, 7))
    
    # Uncertainty band first (±2σ )
    plt.fill_between(test_x, mu_test - 2*std_test, mu_test + 2*std_test, 
                     alpha=0.35, label='±2σ Belirsizlik', color='lightblue')
    
    # True function (black dashed )
    plt.plot(test_x, rosenbrock_1d(test_x), 'k--', lw=2, label='Gerçek Fonksiyon')
    
    # GP prediction (green)
    plt.plot(test_x, mu_test, 'g-', lw=2, label='Tahmin (Mean)')
    
    # Training data (crimson)
    plt.scatter(train_x_np, train_y_obs_np, s=36, c='crimson', 
                label='Train_sub Veri', zorder=5, alpha=0.85)
    
    # Validation data (royal blue squares)
    plt.scatter(val_x_np, val_y_obs_np, s=36, c='royalblue', 
                label='Validation Veri', zorder=5, alpha=0.85, marker='s')
    
    # Prediction points (orange stars)
    plt.scatter(test_x, mu_test, s=18, c='orange', marker='*', alpha=0.9, 
                label=f'Pred (ŷ on {len(test_x)} pts)', zorder=6)
    
    # Create title like your original
    kname = best_params["kernel"]
    extra_parts = []
    for k in ["nu", "alpha", "lengthscale", "lengthscale_rbf", "lengthscale_rq"]:
        if k in best_params:
            v = best_params[k]
            if isinstance(v, float):
                extra_parts.append(f"{k}={v:.3f}")
            else:
                extra_parts.append(f"{k}={v}")
    extra_str = ", ".join(extra_parts)
    
    plt.title(
        f"GPyTorch — Optuna (Val MAPE minimize) | Kernel={kname} | Mean={best_params['mean_function']}\n"
        f"noise≥{cfg.noise_lower_bound:.3f}, noise={best_params['noise']:.4f}, "
        f"outputscale={best_params['outputscale']:.3f}, lr={best_params['lr']:.4f}"
        + (f"\n{extra_str}" if extra_str else "")
        + f"\nTrain MAPE={evals['mape_train_lat']:.4f}, "
        f"Val MAPE={evals['mape_val_lat']:.4f}, "
        f"Test MAPE={evals['mape_test_lat']:.4f}, "
        f"Mean Var={evals['mean_var_test']:.4f}"
    )
    
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

