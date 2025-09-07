import numpy as np
from .funcs import rosenbrock_1d
from .predict import predict_latent_mean_std
from .metrics import mape_manual

def evaluate_latent_with_additive_calibration_1d(model, train_x, val_x, test_x, coverage_target=0.95, max_tau2=10.0):
    """1D evaluation - SIMPLIFIED (no post-hoc calibration)"""
    mu_tr, std_tr = predict_latent_mean_std(model, train_x)
    mu_va, std_va = predict_latent_mean_std(model, val_x)
    mu_te, std_te = predict_latent_mean_std(model, test_x)

    lat_tr = rosenbrock_1d(train_x.squeeze()).detach().cpu().numpy()
    lat_va = rosenbrock_1d(val_x.squeeze()).detach().cpu().numpy()
    lat_te = rosenbrock_1d(test_x.squeeze()).detach().cpu().numpy()

    # NO post-hoc calibration - direct GPR uncertainty
    tau2 = 0.0  # No calibration adjustment
    
    # Direct GPR std (no tau² addition)
    std_tr_c = std_tr
    std_va_c = std_va
    std_te_c = std_te

    # MAPE calculations
    mape_tr = mape_manual(lat_tr, mu_tr)
    mape_va = mape_manual(lat_va, mu_va)
    mape_te = mape_manual(lat_te, mu_te)

    # Coverage calculations (direct GPR)
    cov_tr = ((lat_tr >= mu_tr - 1.96*std_tr_c) & (lat_tr <= mu_tr + 1.96*std_tr_c)).mean()
    cov_va = ((lat_va >= mu_va - 1.96*std_va_c) & (lat_va <= mu_va + 1.96*std_va_c)).mean()
    cov_te = ((lat_te >= mu_te - 1.96*std_te_c) & (lat_te <= mu_te + 1.96*std_te_c)).mean()

    mean_var_tr = (std_tr_c**2).mean()
    mean_var_va = (std_va_c**2).mean()
    mean_var_te = (std_te_c**2).mean()

    return {
        "mape_train_lat": mape_tr, "mape_val_lat": mape_va, "mape_test_lat": mape_te,
        "cov_train": cov_tr, "cov_val": cov_va, "cov_test": cov_te,
        "mean_var_train": mean_var_tr, "mean_var_val": mean_var_va, "mean_var_test": mean_var_te,
        "mu_test": mu_te, "std_test": std_te_c, "tau2": tau2,  # tau2=0 for consistency
        # Add 1D-specific data for plotting
        "test_x": test_x.detach().cpu().numpy().squeeze(),
        "test_y_true": lat_te,
        "train_x": train_x.detach().cpu().numpy().squeeze(),
        "train_y_obs": None  # Will be filled by caller if needed
    }


