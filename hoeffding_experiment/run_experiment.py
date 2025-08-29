#python -m hoeffding_experiment.run_experiment
import warnings
warnings.filterwarnings("ignore")

import gpytorch
from .config import Config
from .data import prepare_data
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .eval import evaluate_latent_with_additive_calibration
from .plots import plot_mean_with_true_contours
from .io_utils import save_results_txt

def main():
    cfg = Config()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_data(cfg)

    # Optuna
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # En iyi paramlarla final model
    covar_module = rebuild_from_params(best)
    mean_module  = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # Değerlendirme (latent) — VAL coverage hedefini eklemeli kalibrasyonla tamamla
    evals = evaluate_latent_with_additive_calibration(
        model, train_x, val_x, test_x,
        coverage_target=cfg.coverage_target, max_tau2=4.0
    )

    # Kaydet
    save_results_txt(cfg, best, evals, filepath="results.txt")

    print("\n=== LATENT (TRUE FUNCTION) METRİKLER ===")
    print(f"MAPE  (Train/Val/Test): {evals['mape_train_lat']:.6f} / {evals['mape_val_lat']:.6f} / {evals['mape_test_lat']:.6f}")
    print(f"RMSE  (Train/Val/Test): {evals['rmse_train_lat']:.6f} / {evals['rmse_val_lat']:.6f} / {evals['rmse_test_lat']:.6f}")
    print(f"MAE   (Train/Val/Test): {evals['mae_train_lat']:.6f} / {evals['mae_val_lat']:.6f} / {evals['mae_test_lat']:.6f}")
    print(f"Coverage@95% (Train/Val/Test): {evals['cov_train']:.3f} / {evals['cov_val']:.3f} / {evals['cov_test']:.3f}")
    print(f"Mean Variance (Train/Val/Test): {evals['mean_var_train']:.6f} / {evals['mean_var_val']:.6f} / {evals['mean_var_test']:.6f}")
    print(f"tau^2 (post-hoc): {evals['tau2']:.4f}")

    # Grafik
    plot_mean_with_true_contours(
        test_x, evals["mu_test"], train_x, val_x,
        title_suffix=f"\n(best kernel={best['kernel']}, mean={best['mean_function']}, tau^2={evals['tau2']:.3f})"
    )

if __name__ == "__main__":
    main()
