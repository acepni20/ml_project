#python -m hoeffding_experiment.run_hoeffding --dim 2d
#python -m hoeffding_experiment.run_hoeffding --dim 1d
#integrated with GPR
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import gpytorch


from .hoeffding import (
    hoeffding_calculate_n, hoeffding_calculate_epsilon,
    regression_to_classification, repeat_rates, breach_rate, plot_hoeffding_panel
)


class HoeffdingCfg:
    eta: float   = 0.5     # regresyon hatası toleransı
    delta: float = 0.05    # güven seviyesi
    n_trials: int = 100    # tekrarlı örnekle sayısı
    n_small: int = 1000
    n_large: int = 2050
    seed: int = 42

def main(dimension="2d"):
    # --- 1) GPR'ı eğit ---
    if dimension == "1d":
        # --- 1D imports ---
        from .config import Config
        from .data_1d import prepare_data_1d
        from .tuning_1d import run_optuna_1d
        from .kernels_1d import rebuild_from_params_1d, rebuild_mean_from_params_1d
        from .eval_1d import evaluate_latent_with_additive_calibration_1d
        from .funcs import rosenbrock_1d
        from .model import ExactGPModel
        from .train import train_one
        
        # --- 1D GPR training ---
        cfg = Config()
        train_x, train_y_obs, val_x, val_y_lat, test_x, device = prepare_data_1d(cfg)
        
        best = run_optuna_1d(cfg, train_x, train_y_obs, val_x, val_y_lat)
        
        covar_module = rebuild_from_params_1d(best)
        mean_module = rebuild_mean_from_params_1d(best)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
        )
        likelihood.noise = best["noise"]
        model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
        train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
        
        # --- 1D evaluation ---
        evals = evaluate_latent_with_additive_calibration_1d(
            model, train_x, val_x, test_x, coverage_target=cfg.coverage_target, max_tau2=4.0
        )
        # y_true (latent) ve y_pred (latent mean)
        y_true = rosenbrock_1d(test_x).detach().cpu().numpy().reshape(-1)
        y_pred = evals["mu_test"].reshape(-1)
        
    else:  # 2d
        # --- 2D imports ---
        from .config import Config
        from .data import prepare_data
        from .tuning import run_optuna
        from .kernels import rebuild_from_params, rebuild_mean_from_params
        from .eval import evaluate_latent_with_additive_calibration
        from .funcs import rosenbrock_2d
        from .model import ExactGPModel
        from .train import train_one
        
        # --- 2D GPR training ---
        cfg = Config()
        train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_data(cfg)

        best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

        covar_module = rebuild_from_params(best)
        mean_module = rebuild_mean_from_params(best)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
        )
        likelihood.noise = best["noise"]
        model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
        train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

        # --- 2D evaluation ---
        evals = evaluate_latent_with_additive_calibration(
            model, train_x, val_x, test_x, coverage_target=cfg.coverage_target, max_tau2=4.0
        )
        # y_true (latent) ve y_pred (latent mean)
        y_true = rosenbrock_2d(test_x).detach().cpu().numpy().reshape(-1)
        y_pred = evals["mu_test"].reshape(-1)

    # --- 3) Hoeffding analizi ---
    H = HoeffdingCfg()
    rng = np.random.default_rng(H.seed)

    # valid/invalid etiketleme ve empirik oran
    valid_flags = regression_to_classification(y_true, y_pred, eta=H.eta)
    empirical_valid_rate = float(valid_flags.mean())
    n_test = len(y_true)

    print(f"Eta (hata toleransı) = {H.eta}")
    print(f"Test örnek sayısı = {n_test}")
    print(f"Empirik valid oranı (μ̂) = {empirical_valid_rate:.6f}")

    # örnek n ihtiyacı (bilgilendirme)
    epsilon_demo = 0.03
    n_needed = hoeffding_calculate_n(H.delta, epsilon_demo, K=1, M=1)
    print(f"Örnek: ε={epsilon_demo} ve δ={H.delta} için minimum n: {n_needed}")

    # tekrar örnekleme ile p̂ dağılımı
    rates_small = repeat_rates(y_true, y_pred, H.n_small, H.eta, H.n_trials, rng)
    rates_large = repeat_rates(y_true, y_pred, H.n_large, H.eta, H.n_trials, rng)

    mu_hat = empirical_valid_rate
    eps_small = hoeffding_calculate_epsilon(H.n_small, H.delta)
    eps_large = hoeffding_calculate_epsilon(H.n_large, H.delta)

    br_small = breach_rate(rates_small, mu_hat, eps_small)
    br_large = breach_rate(rates_large, mu_hat, eps_large)

    theory_small = 2 * np.exp(-2 * H.n_small * (eps_small ** 2))
    theory_large = 2 * np.exp(-2 * H.n_large * (eps_large ** 2))

    print("\n=== Hoeffding Bound Analizi ===")
    print(f"δ = {H.delta}")
    print(f"n={H.n_small}: ε={eps_small:.6f}, empirik ihlal={br_small:.3f}, teorik üst sınır={theory_small:.3f}")
    print(f"n={H.n_large}: ε={eps_large:.6f}, empirik ihlal={br_large:.3f}, teorik üst sınır={theory_large:.3f}")

    outside_small = int(np.sum(np.abs(rates_small - mu_hat) > eps_small))
    outside_large = int(np.sum(np.abs(rates_large - mu_hat) > eps_large))
    print(f"\nBound dışına çıkan nokta sayısı:")
    print(f"n={H.n_small}: {outside_small}/{H.n_trials} ({outside_small/H.n_trials*100:.1f}%)")
    print(f"n={H.n_large}: {outside_large}/{H.n_trials} ({outside_large/H.n_trials*100:.1f}%)")

    # --- 4) Plot  ---
    xs = np.arange(1, H.n_trials + 1)
    title_prefix = f"best kernel={best['kernel']}, mean={best['mean_function']}, tau^2={evals['tau2']:.3f}"
    plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, eps_small, eps_large,
                         H.n_small, H.n_large, H.n_trials, H.eta, H.delta, title_prefix=title_prefix)

if __name__ == "__main__":
    main()
#Best trial: 131. Best value: 21.1724: 100%|█████████████████████████████████████████████████████████████████████| 140/140 [13:46<00:00,  5.91s/it] 
#Best params: {'lr': 0.009869293020877795, 'noise': 0.15170810625895034, 'kernel': 'Matern', 'outputscale': 90.86335909218707, 'nu': 1.5, 'lengthscale': 0.35421659079309786, 'mean_function': 'constant'}
#Eta (hata toleransı) = 0.5
#Test örnek sayısı = 600
#Empirik valid oranı (μ̂) = 0.046667
#Örnek: ε=0.03 ve δ=0.05 için minimum n: 2050

#=== Hoeffding Bound Analizi ===
#δ = 0.05
#n=1000: ε=0.042947, empirik ihlal=0.000, teorik üst sınır=0.050
#n=2050: ε=0.029995, empirik ihlal=0.000, teorik üst sınır=0.050

#Bound dışına çıkan nokta sayısı:
#n=1000: 0/100 (0.0%)
#n=2050: 0/100 (0.0%)