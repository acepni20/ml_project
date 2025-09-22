#!/usr/bin/env python3
"""
Run eMPC experiment with Max AE objectives
Quick test on your existing eMPC data with the enhanced objectives
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .tuning import run_optuna
from .tuning_max_ae import run_optuna_max_ae
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mae
import os

def load_empc_data():
    """Load eMPC data from CSV"""
    try:
        data = np.loadtxt('/workspace/RMPC_P_2I.csv', delimiter=',', skiprows=1)
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        
        X = data[:, :-1]  
        y = data[:, -1]   
        
        print(f"📊 Loaded eMPC data: {X.shape[0]} samples, {X.shape[1]}D input")
        print(f"📈 Output range: [{y.min():.3f}, {y.max():.3f}]")
        
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        
    except Exception as e:
        print(f"❌ Error loading eMPC data: {e}")
        return None, None

def split_empc_data(X, y, cfg):
    """Split eMPC data into train/val/test"""
    n_total = len(X)
    
    # Adjust config if data is smaller
    n_train = min(cfg.N_TRAIN, n_total // 3)
    n_val = min(cfg.N_VAL, n_total // 6)
    n_test = min(cfg.N_TEST, n_total - n_train - n_val)
    
    print(f"📊 Using: {n_train} train, {n_val} val, {n_test} test")
    
    # Random shuffle
    indices = torch.randperm(n_total)
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    # Split
    train_x = X_shuffled[:n_train]
    train_y = y_shuffled[:n_train]
    val_x = X_shuffled[n_train:n_train+n_val]
    val_y = y_shuffled[n_train:n_train+n_val] 
    test_x = X_shuffled[n_train+n_val:n_train+n_val+n_test]
    test_y = y_shuffled[n_train+n_val:n_train+n_val+n_test]
    
    # Add observation noise if configured
    if cfg.train_data_noise > 0:
        train_y_obs = train_y + cfg.train_data_noise * torch.randn_like(train_y)
    else:
        train_y_obs = train_y
    
    return train_x, train_y_obs, val_x, val_y, test_x, test_y

def evaluate_and_compare(cfg, train_x, train_y_obs, val_x, val_y, test_x, test_y, max_ae_target=0.05):
    """Compare original vs max AE objectives"""
    results = {}
    
    print("\n" + "="*60)
    print("🔄 COMPARISON: Original vs Max AE Objectives")
    print("="*60)
    
    # Original objective
    print("\n1️⃣ ORIGINAL OBJECTIVE (MAPE + Coverage)")
    print("-" * 50)
    start_time = time.time()
    
    best_orig = run_optuna(cfg, train_x, train_y_obs, val_x, val_y)
    
    # Build and train model
    covar_module = rebuild_from_params(best_orig, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best_orig, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_orig["noise"]
    model_orig = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module)
    train_one(model_orig, likelihood, train_x, train_y_obs, lr=best_orig["lr"])
    
    # Evaluate original
    mu_test, std_test = predict_latent_mean_std(model_orig, test_x)
    test_y_np = test_y.detach().cpu().numpy()
    
    results['original'] = {
        'mae': mae(test_y_np, mu_test),
        'max_ae': np.max(np.abs(test_y_np - mu_test)),
        'coverage': np.mean((test_y_np >= mu_test - 1.96*std_test) & (test_y_np <= mu_test + 1.96*std_test)),
        'time': time.time() - start_time,
        'kernel': best_orig['kernel']
    }
    
    print(f"📊 MAE: {results['original']['mae']:.6f}")
    print(f"🎯 Max AE: {results['original']['max_ae']:.6f}")
    print(f"📈 Coverage: {results['original']['coverage']:.3f}")
    print(f"⏱️ Time: {results['original']['time']:.1f}s")
    
    # Enhanced Max AE objective
    print("\n2️⃣ ENHANCED MAX AE OBJECTIVE")
    print("-" * 50)
    start_time = time.time()
    
    best_max_ae = run_optuna_max_ae(cfg, train_x, train_y_obs, val_x, val_y, 
                                   "adaptive", max_ae_target)
    
    # Build and train model
    covar_module = rebuild_from_params(best_max_ae, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best_max_ae, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_max_ae["noise"]
    model_max_ae = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module)
    train_one(model_max_ae, likelihood, train_x, train_y_obs, lr=best_max_ae["lr"])
    
    # Evaluate enhanced
    mu_test, std_test = predict_latent_mean_std(model_max_ae, test_x)
    
    results['max_ae'] = {
        'mae': mae(test_y_np, mu_test),
        'max_ae': np.max(np.abs(test_y_np - mu_test)),
        'coverage': np.mean((test_y_np >= mu_test - 1.96*std_test) & (test_y_np <= mu_test + 1.96*std_test)),
        'time': time.time() - start_time,
        'kernel': best_max_ae['kernel']
    }
    
    print(f"📊 MAE: {results['max_ae']['mae']:.6f}")
    print(f"🎯 Max AE: {results['max_ae']['max_ae']:.6f}")
    print(f"📈 Coverage: {results['max_ae']['coverage']:.3f}")
    print(f"⏱️ Time: {results['max_ae']['time']:.1f}s")
    
    return results

def main():
    """Main function"""
    print("🚀 eMPC Max AE Objective Test")
    print("="*60)
    
    # Setup
    cfg = Config()
    max_ae_target = 0.05
    
    print(f"🎯 Target: Max AE ≤ {max_ae_target}")
    print(f"🔧 Trials: {cfg.n_trials}")
    
    # Load data
    X, y = load_empc_data()
    if X is None:
        print("❌ Cannot proceed without data")
        return
    
    # Split data
    train_x, train_y_obs, val_x, val_y, test_x, test_y = split_empc_data(X, y, cfg)
    
    # Update config dimensions
    cfg.DIMENSIONS = X.shape[1]
    print(f"📐 Problem dimension: {cfg.DIMENSIONS}D")
    
    # Run comparison
    results = evaluate_and_compare(cfg, train_x, train_y_obs, val_x, val_y, 
                                  test_x, test_y, max_ae_target)
    
    # Final comparison
    print("\n" + "="*60)
    print("📊 FINAL COMPARISON")
    print("="*60)
    
    print(f"{'Objective':<15} {'MAE':<10} {'Max AE':<10} {'Coverage':<10} {'Status'}")
    print("-" * 60)
    
    for obj_type, res in results.items():
        status = "✅ MET" if res['max_ae'] <= max_ae_target else "❌ FAILED"
        print(f"{obj_type.capitalize():<15} {res['mae']:<10.6f} {res['max_ae']:<10.6f} {res['coverage']:<10.3f} {status}")
    
    # Improvement analysis
    mae_improvement = (results['original']['mae'] - results['max_ae']['mae']) / results['original']['mae'] * 100
    max_ae_improvement = (results['original']['max_ae'] - results['max_ae']['max_ae']) / results['original']['max_ae'] * 100
    
    print(f"\n🔄 IMPROVEMENTS:")
    print(f"   MAE: {mae_improvement:+.1f}% ({'better' if mae_improvement > 0 else 'worse'})")
    print(f"   Max AE: {max_ae_improvement:+.1f}% ({'better' if max_ae_improvement > 0 else 'worse'})")
    
    if results['max_ae']['max_ae'] <= max_ae_target:
        print(f"\n🎉 SUCCESS: Max AE objective achieved target!")
        print(f"   🏆 Final Max AE: {results['max_ae']['max_ae']:.6f} ≤ {max_ae_target}")
    else:
        print(f"\n⚠️  Still not meeting target, but improved by {max_ae_improvement:.1f}%")
        print(f"   💡 Try: Increase penalty weight or more trials")
    
    # Save results
    with open('/workspace/max_ae_comparison.txt', 'w') as f:
        f.write(f"eMPC Max AE Objective Comparison\n")
        f.write(f"Target Max AE: {max_ae_target}\n\n")
        
        f.write("Original Objective:\n")
        f.write(f"  MAE: {results['original']['mae']:.6f}\n")
        f.write(f"  Max AE: {results['original']['max_ae']:.6f}\n")
        f.write(f"  Coverage: {results['original']['coverage']:.3f}\n")
        f.write(f"  Kernel: {results['original']['kernel']}\n\n")
        
        f.write("Max AE Objective:\n")
        f.write(f"  MAE: {results['max_ae']['mae']:.6f}\n")
        f.write(f"  Max AE: {results['max_ae']['max_ae']:.6f}\n")
        f.write(f"  Coverage: {results['max_ae']['coverage']:.3f}\n")
        f.write(f"  Kernel: {results['max_ae']['kernel']}\n\n")
        
        f.write(f"Max AE Improvement: {max_ae_improvement:.1f}%\n")
        f.write(f"Constraint Met: {'Yes' if results['max_ae']['max_ae'] <= max_ae_target else 'No'}\n")
    
    print(f"📁 Detailed results saved to max_ae_comparison.txt")

if __name__ == "__main__":
    main()