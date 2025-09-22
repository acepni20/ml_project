"""
eMPC Function GPR Experiment  
Run with: python -m hoeffding_experiment.run_empc_experiment
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .funcs import empc_di_easier_2d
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

    # Generate training data
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = empc_di_easier_2d(all_train_x).float()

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
    print("🚀 Starting eMPC Function GPR Experiment")
    print("🎯 Target: Max Absolute Error ≤ 0.05")
    print("="*60)
    
    # Configuration optimized for test generalization and max AE ≤ 0.05
    cfg = Config()
    cfg.max_ae_target = 0.05      # Target max absolute error
    cfg.w_max_ae = 75.0           # Even higher weight for max AE constraint
    cfg.w_mape = 0.8              # Lower MAPE weight to focus on max AE
    cfg.w_cov = 25.0              # Lower coverage weight to focus on max AE
    cfg.n_trials = 50           # More trials for better optimization
    cfg.N_TRAIN = 400           # Much more training data for generalization
    cfg.N_VAL = 100              # More validation data
    cfg.noise_lower_bound = 0.04  # Higher noise floor for regularization
    cfg.train_data_noise = 0.01   # Small amount of training noise for regularization
    
    print(f"📊 Configuration:")
    print(f"   Max AE target: {cfg.max_ae_target}")
    print(f"   Max AE weight: {cfg.w_max_ae}")
    print(f"   MAPE weight: {cfg.w_mape}")
    print(f"   Coverage weight: {cfg.w_cov}")
    print(f"   Training samples: {cfg.N_TRAIN}")
    print(f"   Validation samples: {cfg.N_VAL}")
    print(f"   Optuna trials: {cfg.n_trials}")
    print(f"   Noise lower bound: {cfg.noise_lower_bound}")
    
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
    print(f"\n" + "="*60)
    print(f"📊 RESULTS SUMMARY")
    print(f"="*60)
    
    print(f"\n🎯 VALIDATION PERFORMANCE:")
    print(f"   MAPE: {val_mape:.6f}")
    print(f"   Max Absolute Error: {val_max_ae:.6f} (target: ≤{cfg.max_ae_target})")
    print(f"   Mean Absolute Error: {val_mean_ae:.6f}")
    print(f"   Coverage (95%): {coverage_val:.4f}")
    print(f"   Target achieved: {'✅ YES' if val_max_ae <= cfg.max_ae_target else '❌ NO'}")
    
    print(f"\n🧪 TEST PERFORMANCE:")
    print(f"   MAPE: {test_mape:.6f}")
    print(f"   Max Absolute Error: {test_max_ae:.6f}")
    print(f"   Mean Absolute Error: {test_mean_ae:.6f}")
    print(f"   Coverage (95%): {coverage_test:.4f}")
    
    print(f"\n⚙️  MODEL DETAILS:")
    print(f"   Kernel: {best_params.get('kernel', 'Unknown')}")
    print(f"   Mean function: {best_params.get('mean_function', 'Unknown')}")
    print(f"   Likelihood noise: {best_params['noise']:.6f}")
    print(f"   Learning rate: {best_params['lr']:.6f}")
    print(f"   Output scale: {best_params.get('outputscale', 'N/A')}")
    
    # Success analysis - focus on TEST performance
    val_target_achieved = val_max_ae <= cfg.max_ae_target
    test_target_achieved = test_max_ae <= cfg.max_ae_target
    overall_success = val_target_achieved and test_target_achieved
    
    if overall_success:
        print(f"\n🎉 SUCCESS: Max AE target achieved on both validation and test!")
        print(f"   Validation Max AE: {val_max_ae:.6f} ≤ {cfg.max_ae_target}")
        print(f"   Test Max AE: {test_max_ae:.6f} ≤ {cfg.max_ae_target}")
        print(f"   The GPR model successfully learns the eMPC function")
        print(f"   with excellent generalization.")
    elif val_target_achieved and not test_target_achieved:
        print(f"\n⚠️  OVERFITTING DETECTED:")
        print(f"   Validation Max AE: {val_max_ae:.6f} ≤ {cfg.max_ae_target} ✅")
        print(f"   Test Max AE: {test_max_ae:.6f} > {cfg.max_ae_target} ❌")
        print(f"   Test gap: {test_max_ae - cfg.max_ae_target:.6f}")
        
        print(f"\n💡 RECOMMENDATIONS FOR GENERALIZATION:")
        print(f"   - Increase training data to {cfg.N_TRAIN + 500}")
        print(f"   - Increase noise regularization: {cfg.noise_lower_bound * 1.2:.3f}")
        print(f"   - Add training data noise: {cfg.train_data_noise * 2:.3f}")
        print(f"   - Reduce model complexity (simpler kernels)")
        print(f"   - Increase max AE weight to {cfg.w_max_ae * 1.3:.1f}")
    elif not val_target_achieved:
        print(f"\n⚠️  TARGET NOT ACHIEVED:")
        print(f"   Validation Max AE: {val_max_ae:.6f} > {cfg.max_ae_target}")
        print(f"   Test Max AE: {test_max_ae:.6f} > {cfg.max_ae_target}")
        print(f"   Val gap: {val_max_ae - cfg.max_ae_target:.6f}")
        print(f"   Test gap: {test_max_ae - cfg.max_ae_target:.6f}")
        
        print(f"\n💡 RECOMMENDATIONS:")
        print(f"   - Increase max AE weight to {cfg.w_max_ae * 1.5:.1f}")
        print(f"   - Increase training data to {cfg.N_TRAIN + 300}")
        print(f"   - Increase Optuna trials to {cfg.n_trials + 50}")
        print(f"   - Consider composite kernels for better flexibility")
    else:
        print(f"\n✅ VALIDATION TARGET ACHIEVED, TEST CLOSE:")
        print(f"   Validation Max AE: {val_max_ae:.6f} > {cfg.max_ae_target}")
        print(f"   Test Max AE: {test_max_ae:.6f} ≤ {cfg.max_ae_target}")
        print(f"   Model generalizes well but needs validation tuning.")
    
    # Save results
    results_text = f"""eMPC Function GPR Experiment Results
=====================================

Configuration:
- Max AE target: {cfg.max_ae_target}
- Max AE weight: {cfg.w_max_ae}
- Training samples: {cfg.N_TRAIN}
- Optuna trials: {cfg.n_trials}

Best Parameters:
{chr(10).join([f"- {k}: {v}" for k, v in best_params.items()])}

Validation Results:
- MAPE: {val_mape:.6f}
- Max AE: {val_max_ae:.6f} (target: ≤{cfg.max_ae_target})
- Mean AE: {val_mean_ae:.6f}
- Coverage: {coverage_val:.4f}
- Target achieved: {"YES" if target_achieved else "NO"}

Test Results:
- MAPE: {test_mape:.6f}
- Max AE: {test_max_ae:.6f}
- Mean AE: {test_mean_ae:.6f}
- Coverage: {coverage_test:.4f}

Timing:
- Optuna time: {optuna_time:.1f}s
- Training time: {train_time:.1f}s
"""
    
    # Save results to file
    with open("empc_experiment_results.txt", "w", encoding="utf-8") as f:
        f.write(results_text)
    print(f"\n💾 Results saved to: empc_experiment_results.txt")
    
    return {
        'overall_success': overall_success,
        'val_target_achieved': val_target_achieved,
        'test_target_achieved': test_target_achieved,
        'val_max_ae': val_max_ae,
        'test_max_ae': test_max_ae,
        'best_params': best_params,
        'model': model,
        'config': cfg
    }

if __name__ == "__main__":
    results = main()
    
    if results['overall_success']:
        print(f"\n✅ EXPERIMENT SUCCESS: eMPC GPR model achieves max AE ≤ 0.05 on both validation and test!")
        print(f"   Validation Max AE: {results['val_max_ae']:.6f}")
        print(f"   Test Max AE: {results['test_max_ae']:.6f}")
    elif results['test_target_achieved']:
        print(f"\n⚠️  PARTIAL SUCCESS: Test target achieved, but validation needs work")
        print(f"   Test Max AE: {results['test_max_ae']:.6f} ≤ 0.05 ✅")
        print(f"   Validation Max AE: {results['val_max_ae']:.6f}")
    elif results['val_target_achieved']:
        print(f"\n⚠️  OVERFITTING: Validation target achieved, but test performance poor")
        print(f"   Validation Max AE: {results['val_max_ae']:.6f} ≤ 0.05 ✅")
        print(f"   Test Max AE: {results['test_max_ae']:.6f} > 0.05 ❌")
    else:
        print(f"\n❌ EXPERIMENT NEEDS IMPROVEMENT: Neither validation nor test achieve target")
        print(f"   Validation Max AE: {results['val_max_ae']:.6f}")
        print(f"   Test Max AE: {results['test_max_ae']:.6f}")
        print(f"   Target: ≤ 0.05")
