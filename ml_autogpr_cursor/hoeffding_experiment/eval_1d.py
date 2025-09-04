import numpy as np
from .funcs import rosenbrock_1d
from .predict import predict_latent_mean_std
from .calibration import calibrate_tau2
from .metrics import mape_manual

def evaluate_latent_with_additive_calibration_1d(model, train_x, val_x, test_x, coverage_target=0.95, max_tau2=10.0):
    """1D version of evaluation with additive calibration."""
    mu_tr, std_tr = predict_latent_mean_std(model, train_x)
    mu_va, std_va = predict_latent_mean_std(model, val_x)
    mu_te, std_te = predict_latent_mean_std(model, test_x)

    lat_tr = rosenbrock_1d(train_x.squeeze()).detach().cpu().numpy()
    lat_va = rosenbrock_1d(val_x.squeeze()).detach().cpu().numpy()
    lat_te = rosenbrock_1d(test_x.squeeze()).detach().cpu().numpy()

    # VAL coverage hedefini sağlayan en küçük τ^2 - improved calibration
    tau2 = calibrate_tau2(mu_va, std_va, lat_va, target=coverage_target, max_tau2=max_tau2)
    
    # Verify and adjust if needed
    test_cov = ((lat_va >= mu_va - 1.96*np.sqrt(std_va**2 + tau2)) & 
                (lat_va <= mu_va + 1.96*np.sqrt(std_va**2 + tau2))).mean()
    
    # If still not achieving target, use a more aggressive approach
    if test_cov < coverage_target * 0.98:  # Allow 2% tolerance
        # Calculate empirical quantiles for better calibration
        residuals = np.abs(lat_va - mu_va) / std_va
        target_quantile = (coverage_target + 1) / 2  # For 95%, use 97.5%
        empirical_z = np.quantile(residuals, target_quantile)
        if empirical_z > 1.96:
            # Adjust tau2 based on empirical data
            required_std = np.abs(lat_va - mu_va) / 1.96
            mean_required_var = np.mean(required_std**2)
            mean_current_var = np.mean(std_va**2)
            tau2 = max(tau2, mean_required_var - mean_current_var)
            tau2 = min(tau2, max_tau2)  # Respect the limit

    # Kalibre edilmiş std
    std_tr_c = (std_tr**2 + tau2) ** 0.5
    std_va_c = (std_va**2 + tau2) ** 0.5
    std_te_c = (std_te**2 + tau2) ** 0.5

    # MAPE metric only
    mape_tr = mape_manual(lat_tr, mu_tr)
    mape_va = mape_manual(lat_va, mu_va)
    mape_te = mape_manual(lat_te, mu_te)


    # Coverage (95%)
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
        "mu_test": mu_te, "std_test": std_te_c, "tau2": tau2,
        # Add 1D-specific data for plotting
        "test_x": test_x.detach().cpu().numpy().squeeze(),
        "test_y_true": lat_te,
        "train_x": train_x.detach().cpu().numpy().squeeze(),
        "train_y_obs": None  # Will be filled by caller if needed
    }


