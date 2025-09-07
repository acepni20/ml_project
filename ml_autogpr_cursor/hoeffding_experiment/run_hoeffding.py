#python -m hoeffding_experiment.run_hoeffding --function sphere
#python -m hoeffding_experiment.run_hoeffding --function ackley  
#python -m hoeffding_experiment.run_hoeffding --function rosenbrock
#python -m hoeffding_experiment.run_hoeffding --function shifted_sphere
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import gpytorch
import argparse
import torch

from .hoeffding import (
    hoeffding_calculate_n, hoeffding_calculate_epsilon,
    regression_to_classification, repeat_rates, breach_rate, plot_hoeffding_panel
)

# Benchmark function mapping
BENCHMARK_FUNCTIONS = {
    'sphere': {
        'function': 'sphere_2d',
        'name': 'Sphere Function',
        'properties': 'Unimodal, Separable, Non-shifted, Convex',
        'expected_mape': '0.5-2%'
    },
    'shifted_sphere': {
        'function': 'shifted_sphere_2d', 
        'name': 'Shifted Sphere Function',
        'properties': 'Unimodal, Separable, Shifted, Convex',
        'expected_mape': '0.5-2%'
    },
    'ackley': {
        'function': 'ackley_2d',
        'name': 'Ackley Function', 
        'properties': 'Multimodal, Non-separable, Non-shifted, Non-convex',
        'expected_mape': '5-10%'
    },
    'rosenbrock': {
        'function': 'rosenbrock_2d',
        'name': 'Rosenbrock Function',
        'properties': 'Unimodal, Non-separable, Non-shifted, Non-convex',
        'expected_mape': '8-15%'
    }
}

class HoeffdingCfg:
    eta: float   = 0.5     # regresyon hatası toleransı
    delta: float = 0.05    # güven seviyesi
    n_trials: int = 100    # tekrarlı örnekle sayısı
    n_small: int = 1000
    n_large: int = 2050
    seed: int = 42

def prepare_benchmark_data(cfg, benchmark_func, function_name):
    """Prepare data for any benchmark function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    
    # Apply domain adjustment for specific functions
    if function_name == 'ackley':
        # Ackley works better in smaller domain
        domain_scale = 3.0 / 5.0  # [-3,3] instead of [-5,5]
        all_train_x = all_train_x * domain_scale
    
    all_train_y_latent = benchmark_func(all_train_x).float()

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)

    # Test data
    test_x = torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN
    if function_name == 'ackley':
        test_x = test_x * domain_scale
    test_x = test_x.to(device)
    test_lat = benchmark_func(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main(function_name="rosenbrock"):
    """
    Flexible Hoeffding Analysis for any benchmark function
    
    Args:
        function_name: 'sphere', 'shifted_sphere', 'ackley', or 'rosenbrock'
    """
    
    # Validate function choice
    if function_name not in BENCHMARK_FUNCTIONS:
        print(f"❌ Unknown function: {function_name}")
        print(f"Available functions: {list(BENCHMARK_FUNCTIONS.keys())}")
        return
    
    # Get benchmark info
    benchmark_info = BENCHMARK_FUNCTIONS[function_name]
    
    print(f"🚀 Starting Hoeffding Analysis: {benchmark_info['name']}")
    print(f"📊 Properties: {benchmark_info['properties']}")  
    print(f"📈 Expected MAPE: {benchmark_info['expected_mape']}")
    print("=" * 60)
    
    # --- 1) Import selected benchmark function ---
    from .config import Config
    from .tuning import run_optuna
    from .kernels import rebuild_from_params, rebuild_mean_from_params
    from .model import ExactGPModel
    from .train import train_one
    from .predict import predict_latent_mean_std
    from .metrics import mape_manual
    
    # Import the selected function
    if function_name == 'sphere':
        from .funcs import sphere_2d as benchmark_func
    elif function_name == 'shifted_sphere':
        from .funcs import shifted_sphere_2d as benchmark_func  
    elif function_name == 'ackley':
        from .funcs import ackley_2d as benchmark_func
    else:  # rosenbrock
        from .funcs import rosenbrock_2d as benchmark_func
    
    # --- 2) GPR training ---
    cfg = Config()
    
    print(f"🔄 Preparing {benchmark_info['name']} data...")
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_benchmark_data(
        cfg, benchmark_func, function_name
    )
    
    print(f"📊 Dataset: Train={len(train_x)}, Val={len(val_x)}, Test={len(test_x)}")
    
    # Show function-specific info
    if function_name == 'ackley':
        print("⚠️ Domain adjusted to [-3,3]² for better Ackley learning")
    
    print(f"\n🔍 Running GPR optimization for {benchmark_info['name']}...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

    covar_module = rebuild_from_params(best)
    mean_module = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # --- 3) Simplified evaluation (no post-hoc calibration) ---
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_mape = mape_manual(test_lat.detach().cpu().numpy(), mu_test)
    
    print(f"✅ GPR training completed!")
    print(f"📊 {benchmark_info['name']} MAPE: {test_mape:.6f} ({test_mape*100:.2f}% avg error)")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    # Prepare data for Hoeffding analysis
    y_true = test_lat.detach().cpu().numpy().reshape(-1)
    y_pred = mu_test.reshape(-1)

    # --- 4) Hoeffding analizi ---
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

    # --- 5) Plot ---
    xs = np.arange(1, H.n_trials + 1)
    title_prefix = f"{benchmark_info['name']} | Kernel: {best['kernel']} | MAPE: {test_mape*100:.2f}%"
    plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, eps_small, eps_large,
                         H.n_small, H.n_large, H.n_trials, H.eta, H.delta, title_prefix=title_prefix)
    
    # Save results
    results_filename = f"hoeffding_{function_name}_results.txt"
    with open(results_filename, 'w') as f:
        f.write(f"=== HOEFFDING ANALYSIS: {benchmark_info['name']} ===\n\n")
        f.write(f"Function: {function_name}\n")
        f.write(f"Properties: {benchmark_info['properties']}\n")
        f.write(f"Best kernel: {best['kernel']}\n")
        f.write(f"GPR MAPE: {test_mape:.6f} ({test_mape*100:.2f}% error)\n")
        f.write(f"Empirical valid rate: {empirical_valid_rate:.6f}\n")
        f.write(f"Delta: {H.delta}\n")
        f.write(f"Eta: {H.eta}\n")
        f.write(f"n_small: {H.n_small}, epsilon: {eps_small:.6f}, violations: {outside_small}\n")
        f.write(f"n_large: {H.n_large}, epsilon: {eps_large:.6f}, violations: {outside_large}\n")
    
    print(f"\n💾 Results saved to {results_filename}")
    print(f"✅ Hoeffding analysis for {benchmark_info['name']} completed!")

if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Hoeffding Analysis for Benchmark Functions')
    parser.add_argument('--function', type=str, default='rosenbrock',
                        choices=['sphere', 'shifted_sphere', 'ackley', 'rosenbrock'],
                        help='Benchmark function to analyze')
    
    # Handle both command line and module imports  
    if len(sys.argv) > 1:
        args = parser.parse_args()
        main(args.function)
    else:
        # Default behavior
        main("rosenbrock")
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