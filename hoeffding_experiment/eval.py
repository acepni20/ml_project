import numpy as np
from .funcs import rosenbrock_2d
from .predict import predict_latent_mean_std
from .calibration import calibrate_tau2
from .metrics import mape_manual, rmse, mae, smape

def evaluate_latent_with_additive_calibration(model, train_x, val_x, test_x, coverage_target=0.95, max_tau2=4.0):
    mu_tr, std_tr = predict_latent_mean_std(model, train_x)
    mu_va, std_va = predict_latent_mean_std(model, val_x)
    mu_te, std_te = predict_latent_mean_std(model, test_x)

    lat_tr = rosenbrock_2d(train_x).detach().cpu().numpy()
    lat_va = rosenbrock_2d(val_x).detach().cpu().numpy()
    lat_te = rosenbrock_2d(test_x).detach().cpu().numpy()

    # VAL coverage hedefini sağlayan en küçük τ^2
    tau2 = calibrate_tau2(mu_va, std_va, lat_va, target=coverage_target, max_tau2=max_tau2)

    # Kalibre edilmiş std
    std_tr_c = (std_tr**2 + tau2) ** 0.5
    std_va_c = (std_va**2 + tau2) ** 0.5
    std_te_c = (std_te**2 + tau2) ** 0.5

    # Çoklu metrik
    mape_tr = mape_manual(lat_tr, mu_tr)
    mape_va = mape_manual(lat_va, mu_va)
    mape_te = mape_manual(lat_te, mu_te)
    
    rmse_tr = rmse(lat_tr, mu_tr)
    rmse_va = rmse(lat_va, mu_va)
    rmse_te = rmse(lat_te, mu_te)
    
    mae_tr = mae(lat_tr, mu_tr)
    mae_va = mae(lat_va, mu_va)
    mae_te = mae(lat_te, mu_te)

    # Coverage (95%)
    cov_tr = ((lat_tr >= mu_tr - 1.96*std_tr_c) & (lat_tr <= mu_tr + 1.96*std_tr_c)).mean()
    cov_va = ((lat_va >= mu_va - 1.96*std_va_c) & (lat_va <= mu_va + 1.96*std_va_c)).mean()
    cov_te = ((lat_te >= mu_te - 1.96*std_te_c) & (lat_te <= mu_te + 1.96*std_te_c)).mean()

    mean_var_tr = (std_tr_c**2).mean()
    mean_var_va = (std_va_c**2).mean()
    mean_var_te = (std_te_c**2).mean()

    return {
        "mape_train_lat": mape_tr, "mape_val_lat": mape_va, "mape_test_lat": mape_te,
        "rmse_train_lat": rmse_tr, "rmse_val_lat": rmse_va, "rmse_test_lat": rmse_te,
        "mae_train_lat": mae_tr, "mae_val_lat": mae_va, "mae_test_lat": mae_te,
        "cov_train": cov_tr, "cov_val": cov_va, "cov_test": cov_te,
        "mean_var_train": mean_var_tr, "mean_var_val": mean_var_va, "mean_var_test": mean_var_te,
        "mu_test": mu_te, "std_test": std_te_c, "tau2": tau2
    }
