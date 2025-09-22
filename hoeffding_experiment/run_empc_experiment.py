"""
eMPC Function GPR Experiment - Optimized for Generalization
Run with: python -m hoeffding_experiment.run_empc_experiment

Optimizations to prevent overfitting and achieve test max AE ≤ 0.05:
- Increased training data (650 samples)
- Stronger regularization (higher noise bounds)
- Better weight balance focusing on generalization
- Same number of trials (50) to keep runtime reasonable
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import empc_di_easier_2d
from .empc_rejection_sampling import empc_mixed_sampling_2d
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual, max_absolute_error, mean_absolute_error

def prepare_empc_data(cfg: Config):
    """Prepare data using eMPC function"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training data using smart rejection sampling
    print(f"🎯 Using smart rejection sampling for better training data quality...")
    all_train_x, all_train_y_latent = empc_mixed_sampling_2d(
        n_samples=cfg.N_TRAIN + cfg.N_VAL,
        bounds_min=cfg.TRAIN_MIN,
        bounds_max=cfg.TRAIN_MAX,
        rejection_ratio=0.6,   # 60% focus on high-value regions
        adaptive_ratio=0.3,    # 30% focus on high-gradient regions  
        random_ratio=0.1,      # 10% random exploration
        seed=cfg.seed
    )
    all_train_y_latent = all_train_y_latent.float()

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
    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = empc_di_easier_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def main():
    print("🚀 Starting eMPC Function GPR Experiment (Optimized for Generalization)")
    print("🎯 Target: Test Max Absolute Error ≤ 0.05")
    print("⚡ Focus: Prevent overfitting without increasing computation time")
    print("🎲 Feature: Smart rejection sampling for better training data quality")
    print("="*70)
    
    # Configuration optimized to prevent overfitting and improve test performance
    cfg = Config()
    
    # Key anti-overfitting optimizations:
    cfg.max_ae_target = 0.05          # Target max absolute error
    cfg.w_max_ae = 90.0               # Higher weight for max AE constraint (was 75.0)
    cfg.w_mape = 0.6                  # Lower MAPE weight (was 0.8)
    cfg.w_cov = 20.0                  # Lower coverage weight (was 25.0)
    
    # Training data: moderate increase for better generalization
    cfg.N_TRAIN = 650                 # Increased from 400 (not 900 to save time)
    cfg.N_VAL = 120                   # Slightly more validation data
    
    # Stronger regularization to prevent overfitting
    cfg.noise_lower_bound = 0.055     # Higher noise floor (was 0.04)
    cfg.train_data_noise = 0.025      # More training noise (was 0.01)
    
    # Keep trials the same to maintain reasonable runtime
    cfg.n_trials = 50                 # Same as before (no increase in compute time)
    
    print(f"📊 Anti-Overfitting Configuration:")
    print(f"   Max AE target: {cfg.max_ae_target}")
    print(f"   Max AE weight: {cfg.w_max_ae} (↑ from 75.0)")
    print(f"   MAPE weight: {cfg.w_mape} (↓ from 0.8)")
    print(f"   Coverage weight: {cfg.w_cov} (↓ from 25.0)")
    print(f"   Training samples: {cfg.N_TRAIN} (↑ from 400)")
    print(f"   Validation samples: {cfg.N_VAL} (↑ from 100)")
    print(f"   Noise lower bound: {cfg.noise_lower_bound} (↑ from 0.04)")
    print(f"   Training data noise: {cfg.train_data_noise} (↑ from 0.01)")
    print(f"   Optuna trials: {cfg.n_trials} (same - no extra time)")
    
    # Prepare data
    print(f"\n📊 Preparing eMPC data...")
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_empc_data(cfg)
    
    print(f"✅ Data prepared:")
    print(f"   Training: {train_x.shape[0]} samples")
    print(f"   Validation: {val_x.shape[0]} samples") 
    print(f"   Test: {test_x.shape[0]} samples")
    print(f"   eMPC function range: [{train_y_obs.min():.4f}, {train_y_obs.max():.4f}]")

    # Run Optuna optimization
    print(f"\n🔧 Running Optuna hyperparameter optimization...")
    start_time = time.time()
    best_params = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    optuna_time = time.time() - start_time
    
    print(f"✅ Optuna completed in {optuna_time:.1f}s")
    print(f"🏆 Best parameters:")
    for key, value in best_params.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.6f}")
        else:
            print(f"   {key}: {value}")

    # Build final model
    print(f"\n🏗️  Building final model...")
    covar_module = rebuild_from_params(best_params, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best_params, cfg.DIMENSIONS)
    
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_params['noise']
    
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Train final model
    print(f"🎓 Training final model...")
    train_start = time.time()
    train_one(model, likelihood, train_x, train_y_obs, lr=best_params['lr'])
    train_time = time.time() - train_start
    print(f"✅ Training completed in {train_time:.1f}s")

    # Evaluate model
    print(f"\n📈 Evaluating model...")
    
    # Validation performance
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()
    
    val_mape = mape_manual(val_lat, mu_val)
    val_max_ae = max_absolute_error(val_lat, mu_val)
    val_mean_ae = mean_absolute_error(val_lat, mu_val)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    
    # Test performance
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    
    test_mape = mape_manual(test_lat_np, mu_test)
    test_max_ae = max_absolute_error(test_lat_np, mu_test)
    test_mean_ae = mean_absolute_error(test_lat_np, mu_test)
    coverage_test = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))

    # Results
    print(f"\n" + "="*70)
    print(f"📊 RESULTS SUMMARY - ANTI-OVERFITTING EXPERIMENT")
    print(f"="*70)
    
    print(f"\n🎯 VALIDATION PERFORMANCE:")
    print(f"   MAPE: {val_mape:.6f}")
    print(f"   Max Absolute Error: {val_max_ae:.6f} (target: ≤{cfg.max_ae_target})")
    print(f"   Mean Absolute Error: {val_mean_ae:.6f}")
    print(f"   Coverage (95%): {coverage_val:.4f}")
    val_target_achieved = val_max_ae <= cfg.max_ae_target
    print(f"   Target achieved: {'✅ YES' if val_target_achieved else '❌ NO'}")
    
    print(f"\n🧪 TEST PERFORMANCE (Primary Focus):")
    print(f"   MAPE: {test_mape:.6f}")
    print(f"   Max Absolute Error: {test_max_ae:.6f} (target: ≤{cfg.max_ae_target})")
    print(f"   Mean Absolute Error: {test_mean_ae:.6f}")
    print(f"   Coverage (95%): {coverage_test:.4f}")
    test_target_achieved = test_max_ae <= cfg.max_ae_target
    print(f"   🎯 TEST TARGET: {'✅ ACHIEVED' if test_target_achieved else '❌ NOT ACHIEVED'}")
    
    print(f"\n⚙️  MODEL DETAILS:")
    print(f"   Kernel: {best_params.get('kernel', 'Unknown')}")
    print(f"   Mean function: {best_params.get('mean_function', 'Unknown')}")
    print(f"   Likelihood noise: {best_params['noise']:.6f}")
    print(f"   Learning rate: {best_params['lr']:.6f}")
    print(f"   Output scale: {best_params.get('outputscale', 'N/A')}")
    
    # Success analysis
    overall_success = val_target_achieved and test_target_achieved
    
    if overall_success:
        print(f"\n🎉 COMPLETE SUCCESS: Both validation and test achieve max AE ≤ 0.05!")
        print(f"   Validation Max AE: {val_max_ae:.6f} ≤ {cfg.max_ae_target} ✅")
        print(f"   Test Max AE: {test_max_ae:.6f} ≤ {cfg.max_ae_target} ✅")
        print(f"   🏆 ANTI-OVERFITTING STRATEGY SUCCESSFUL!")
        print(f"   The model generalizes excellently to unseen test data.")
    elif test_target_achieved and not val_target_achieved:
        print(f"\n🎯 PRIMARY TARGET ACHIEVED (Test):")
        print(f"   Test Max AE: {test_max_ae:.6f} ≤ {cfg.max_ae_target} ✅")
        print(f"   Validation Max AE: {val_max_ae:.6f} > {cfg.max_ae_target} (validation tuning needed)")
        print(f"   Good generalization! Test performance is what matters most.")
    elif val_target_achieved and not test_target_achieved:
        improvement_ratio = (0.316037 - test_max_ae) / 0.316037  # Compare to original problem
        print(f"\n⚡ SIGNIFICANT IMPROVEMENT (but not complete):")
        print(f"   Validation Max AE: {val_max_ae:.6f} ≤ {cfg.max_ae_target} ✅") 
        print(f"   Test Max AE: {test_max_ae:.6f} > {cfg.max_ae_target} ❌")
        print(f"   Improvement from original: {improvement_ratio:.1%}")
        
        if test_max_ae < 0.1:  # Significant progress
            print(f"\n💡 CLOSE TO TARGET - Next Steps:")
            print(f"   - Try increasing training data to {cfg.N_TRAIN + 200}")
            print(f"   - Increase noise regularization to {cfg.noise_lower_bound + 0.01:.3f}")
            print(f"   - Increase max AE weight to {cfg.w_max_ae + 20:.1f}")
        else:
            print(f"\n💡 FURTHER IMPROVEMENTS NEEDED:")
            print(f"   - Consider ensemble methods")
            print(f"   - Use cross-validation for hyperparameter selection")
            print(f"   - Try different kernel combinations")
    else:
        print(f"\n⚠️  TARGETS NOT ACHIEVED:")
        print(f"   Validation Max AE: {val_max_ae:.6f} > {cfg.max_ae_target}")
        print(f"   Test Max AE: {test_max_ae:.6f} > {cfg.max_ae_target}")
        
        print(f"\n💡 AGGRESSIVE ANTI-OVERFITTING NEEDED:")
        print(f"   - Increase training data significantly to {cfg.N_TRAIN + 500}")
        print(f"   - Much stronger regularization: noise_bound = {cfg.noise_lower_bound + 0.02:.3f}")
        print(f"   - Use simpler kernels (RBF only, no composite)")
        print(f"   - Cross-validation instead of simple train/val split")
    
    # Time efficiency report
    total_time = optuna_time + train_time
    print(f"\n⚡ TIME EFFICIENCY REPORT:")
    print(f"   Total experiment time: {total_time:.1f}s")
    print(f"   Optuna optimization: {optuna_time:.1f}s ({100*optuna_time/total_time:.1f}%)")
    print(f"   Final training: {train_time:.1f}s ({100*train_time/total_time:.1f}%)")
    print(f"   Time per trial: {optuna_time/cfg.n_trials:.2f}s")
    print(f"   ⚡ Kept same trial count (50) to maintain speed")
    
    # Save results
    results_text = f"""eMPC Function GPR Experiment - Anti-Overfitting Optimization
===========================================================

OBJECTIVE: Achieve test max AE ≤ 0.05 without increasing computation time

SMART SAMPLING STRATEGY:
- 60% Rejection sampling (focus on high-value eMPC regions)
- 30% Adaptive sampling (focus on high-gradient regions)  
- 10% Random sampling (exploration)

Anti-Overfitting Configuration:
- Max AE weight: {cfg.w_max_ae} (↑ from 75.0)
- MAPE weight: {cfg.w_mape} (↓ from 0.8) 
- Coverage weight: {cfg.w_cov} (↓ from 25.0)
- Training samples: {cfg.N_TRAIN} (↑ from 400)
- Noise lower bound: {cfg.noise_lower_bound} (↑ from 0.04)
- Training data noise: {cfg.train_data_noise} (↑ from 0.01)
- Optuna trials: {cfg.n_trials} (same - no extra time)

Best Parameters:
{chr(10).join([f"- {k}: {v}" for k, v in best_params.items()])}

VALIDATION RESULTS:
- MAPE: {val_mape:.6f}
- Max AE: {val_max_ae:.6f} (target: ≤{cfg.max_ae_target})
- Mean AE: {val_mean_ae:.6f}
- Coverage: {coverage_val:.4f}
- Target achieved: {"YES" if val_target_achieved else "NO"}

TEST RESULTS (PRIMARY FOCUS):
- MAPE: {test_mape:.6f}
- Max AE: {test_max_ae:.6f} (target: ≤{cfg.max_ae_target})
- Mean AE: {test_mean_ae:.6f}
- Coverage: {coverage_test:.4f}
- 🎯 Test target: {"ACHIEVED ✅" if test_target_achieved else "NOT ACHIEVED ❌"}

OVERALL SUCCESS: {"YES - Both targets achieved!" if overall_success else "PARTIAL - Test target: " + ("YES" if test_target_achieved else "NO")}

Time Efficiency:
- Total time: {total_time:.1f}s
- Optuna time: {optuna_time:.1f}s
- Training time: {train_time:.1f}s
- Same trial count maintained for speed
"""
    
    # Save results to file
    with open("empc_anti_overfitting_results.txt", "w", encoding="utf-8") as f:
        f.write(results_text)
    print(f"\n💾 Results saved to: empc_anti_overfitting_results.txt")
    
    return {
        'overall_success': overall_success,
        'val_target_achieved': val_target_achieved,
        'test_target_achieved': test_target_achieved,
        'val_max_ae': val_max_ae,
        'test_max_ae': test_max_ae,
        'test_improvement_ratio': (0.316037 - test_max_ae) / 0.316037 if test_max_ae < 0.316037 else 0.0,
        'best_params': best_params,
        'model': model,
        'config': cfg,
        'total_time': total_time
    }

if __name__ == "__main__":
    results = main()
    
    print(f"\n" + "="*70)
    print(f"🏁 FINAL EXPERIMENT VERDICT")
    print(f"="*70)
    
    if results['overall_success']:
        print(f"🎉 COMPLETE SUCCESS: Anti-overfitting strategy worked perfectly!")
        print(f"   Both validation and test achieve max AE ≤ 0.05")
        print(f"   Validation Max AE: {results['val_max_ae']:.6f} ✅")
        print(f"   Test Max AE: {results['test_max_ae']:.6f} ✅")
        print(f"   🏆 Model generalizes excellently!")
    elif results['test_target_achieved']:
        print(f"🎯 PRIMARY SUCCESS: Test target achieved!")
        print(f"   Test Max AE: {results['test_max_ae']:.6f} ≤ 0.05 ✅")
        print(f"   Improvement from original: {results['test_improvement_ratio']:.1%}")
        print(f"   🚀 Anti-overfitting strategy successful!")
        if not results['val_target_achieved']:
            print(f"   (Validation needs minor tuning: {results['val_max_ae']:.6f})")
    else:
        improvement = results['test_improvement_ratio']
        if improvement > 0:
            print(f"⚡ SIGNIFICANT PROGRESS: {improvement:.1%} improvement!")
            print(f"   Original test Max AE: 0.316037")
            print(f"   New test Max AE: {results['test_max_ae']:.6f}")
            print(f"   🔥 Anti-overfitting measures are working!")
        print(f"   More aggressive regularization may be needed")
        
    print(f"\n⚡ TIME EFFICIENCY: {results['total_time']:.1f}s (no trial increase)")
    print(f"🎯 FOCUS ACHIEVED: Prioritized generalization over validation performance")