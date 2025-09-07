"""
3D Sphere Function GPR Experiment  
Run with: python3 -m hoeffding_experiment.run_sphere_3d_experiment
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import sphere_nd
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual

# Simple save function for results
def save_simple_results(filename, content):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)

def prepare_sphere_3d_data(cfg: Config):
    """Prepare 3D data using N-dimensional Sphere function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training data - now 3D
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 3) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = torch.tensor(sphere_nd(all_train_x.numpy())).float()

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)

    # Test data - now 3D
    test_x = (torch.rand(cfg.N_TEST, 3) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = torch.tensor(sphere_nd(test_x.detach().cpu().numpy())).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting 3D Sphere Function GPR Experiment")
    print("=" * 50)
    
    # Use smaller config for testing
    cfg = Config()
    cfg.N_TRAIN = 200    # Slightly more data for 3D
    cfg.N_VAL = 100       
    cfg.N_TEST = 400     
    cfg.n_trials = 30    # More trials for 3D optimization
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"📐 Dimensions: 3D (x, y, z)")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Global minimum: (0,0,0) with f(0,0,0) = 0")
    
    # Function verification with 3D
    test_minimum = torch.tensor([[0.0, 0.0, 0.0]])
    min_value = sphere_nd(test_minimum.numpy())[0]
    print(f"🔍 Function verification:")
    print(f"   At (0,0,0): {min_value:.6f} (should be 0)")
    
    # Test a few other points
    test_point = torch.tensor([[1.0, 1.0, 1.0]])
    test_value = sphere_nd(test_point.numpy())[0]
    print(f"   At (1,1,1): {test_value:.6f} (should be 3)")
    
    # Prepare data
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_sphere_3d_data(cfg)
    
    # Run optimization
    print("\n🔍 Running Optuna optimization for 3D...")
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    # Final model - need to pass input_dim=3
    covar_module = rebuild_from_params(best, input_dim=3)
    mean_module = rebuild_mean_from_params(best, input_dim=3)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
    
    # Evaluate
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*50)
    print("🎯 3D SPHERE RESULTS")  
    print("="*50)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    print(f"📐 Input dimension: 3D")
    
    # Comparison with 2D results
    print(f"\n📊 DIMENSION COMPARISON:")
    print(f"   2D Sphere MAPE: 0.007368")
    print(f"   3D Sphere MAPE: {test_mape:.6f}")
    print(f"   Complexity ratio: {test_mape/0.007368:.1f}x")
    
    if test_mape < 0.02:
        print("   ✅ EXCELLENT - GPR scales well to 3D!")
    elif test_mape < 0.05:
        print("   ✅ GOOD - Reasonable 3D performance")
    else:
        print("   ⚠️  CHALLENGING - 3D adds complexity")
    
    # Save results
    results_text = f"""
3D SPHERE EXPERIMENT RESULTS
============================
Time: {total_time:.1f}s
Test MAPE: {test_mape:.6f}
Coverage: {coverage:.3f}
Best kernel: {best['kernel']}
Input dimension: 3D
Training data: {cfg.N_TRAIN}
Test data: {cfg.N_TEST}

Best hyperparameters:
{best}
"""
    save_simple_results("sphere_3d_results.txt", results_text)
    print(f"📁 Results saved to sphere_3d_results.txt")

    return best

if __name__ == "__main__":
    main()