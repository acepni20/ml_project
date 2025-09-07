#python -m hoeffding_experiment.run_experiment_1d
import warnings
warnings.filterwarnings("ignore")

import gpytorch
from .config import Config
from .data_1d import prepare_data_1d
from .tuning_1d import run_optuna_1d
from .kernels_1d import rebuild_from_params_1d, rebuild_mean_from_params_1d
from .model import ExactGPModel
from .train import train_one
from .eval_1d import evaluate_latent_with_additive_calibration_1d
from .plots_1d import plot_1d_gp_results
from .io_utils import save_results_txt

def main():
    print("🚀 Starting 1D Rosenbrock GPR Experiment")
    print("="*50)
    
    cfg = Config()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_data_1d(cfg)

    print(f"📊 Data prepared: Train={train_x.shape[0]}, Val={val_x.shape[0]}, Test={test_x.shape[0]}")

    # Optuna
    best = run_optuna_1d(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # En iyi paramlarla final model
    covar_module = rebuild_from_params_1d(best)
    mean_module  = rebuild_mean_from_params_1d(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # Değerlendirme (latent) — VAL coverage hedefini eklemeli kalibrasyonla tamamla
    evals = evaluate_latent_with_additive_calibration_1d(
        model, train_x, val_x, test_x,
        coverage_target=cfg.coverage_target, max_tau2=10.0
    )

    # Kaydet
    save_results_txt(cfg, best, evals, filepath="results_1d.txt")

    print("\n" + "="*60)
    print("🎯 1D ROSENBROCK GPR RESULTS")
    print("="*60)
    print(f"✅ Best Kernel: {best['kernel']} | Mean: {best['mean_function']} | LS: {best.get('lengthscale', 0):.3f}")
    print(f"📊 MAPE  (Train/Val/Test): {evals['mape_train_lat']:.4f} / {evals['mape_val_lat']:.4f} / {evals['mape_test_lat']:.4f}")

    print(f"🎯 Coverage@95% (Train/Val/Test): {evals['cov_train']:.3f} / {evals['cov_val']:.3f} / {evals['cov_test']:.3f}")
    print(f"🔧 Calibration: τ²={evals['tau2']:.4f} (simplified - no post-hoc)")
    print(f"🎵 Training Data Noise: {cfg.train_data_noise} (1D scenario)")
    print("="*60)

    # Enhanced visualizations
    print("\n📈 Creating 1D visualizations...")
    
    # Main 1D GP plot
    plot_1d_gp_results(evals, best, train_x, train_y_obs, val_x, val_y_lat, cfg,
                      title_suffix=f" | Kernel: {best['kernel']} | Simplified (no τ²)")
    
    
    
    print("✅ 1D Experiment completed successfully!")

if __name__ == "__main__":
    main()
