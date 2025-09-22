#!/usr/bin/env python3
"""
Quick test script for the new max AE objectives
This script uses your existing eMPC data to test the enhanced objectives
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from .config import Config
from .tuning_max_ae import run_optuna_max_ae, compare_objectives
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mae
import sys
import os

def load_empc_data():
    """Load your existing eMPC training data"""
    try:
        # Assuming you have your eMPC data saved somewhere
        # You'll need to adjust this path to wherever your data is
        data = np.loadtxt('/workspace/RMPC_P_2I.csv', delimiter=',', skiprows=1)
        
        # Assuming format: [input_features..., output]
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
            
        X = data[:, :-1]  # All but last column as inputs
        y = data[:, -1]   # Last column as output
        
        print(f"📊 Loaded eMPC data: {X.shape[0]} samples, {X.shape[1]}D input")
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        
    except Exception as e:
        print(f"❌ Could not load eMPC data: {e}")
        print("🔄 Generating synthetic data for testing...")
        return generate_synthetic_data()

def generate_synthetic_data():
    """Generate synthetic data similar to your eMPC problem"""
    np.random.seed(42)
    
    # Generate 2D input data in [-5, 5] range like your config
    n_total = 1050  # 300 train + 150 val + 600 test
    X = np.random.uniform(-5, 5, (n_total, 2))
    
    # Create a challenging function with some high-error regions
    # This mimics the difficulty you're seeing with max AE
    def challenging_func(x):
        # Main smooth function
        base = 0.1 * (x[:, 0]**2 + x[:, 1]**2) 
        # Add some sharp peaks that cause high errors
        peaks = 0.3 * np.exp(-((x[:, 0] - 2)**2 + (x[:, 1] - 3)**2) / 0.5)
        peaks += 0.25 * np.exp(-((x[:, 0] + 3)**2 + (x[:, 1] - 1)**2) / 0.3)
        return base + peaks
    
    y = challenging_func(X)
    
    print(f"📊 Generated synthetic challenging data: {X.shape[0]} samples, {X.shape[1]}D")
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def split_data(X, y, cfg):
    """Split data into train/val/test sets"""
    n_train = cfg.N_TRAIN
    n_val = cfg.N_VAL  
    n_test = cfg.N_TEST
    
    # Randomly shuffle
    indices = torch.randperm(len(X))
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    # Split
    train_x = X_shuffled[:n_train]
    train_y = y_shuffled[:n_train]
    val_x = X_shuffled[n_train:n_train+n_val]
    val_y = y_shuffled[n_train:n_train+n_val]
    test_x = X_shuffled[n_train+n_val:n_train+n_val+n_test]
    test_y = y_shuffled[n_train+n_val:n_train+n_val+n_test]
    
    # Add observation noise to training targets
    if cfg.train_data_noise > 0:
        train_y_obs = train_y + cfg.train_data_noise * torch.randn_like(train_y)
    else:
        train_y_obs = train_y
    
    return train_x, train_y_obs, train_y, val_x, val_y, test_x, test_y

def evaluate_model(model, likelihood, test_x, test_y, max_ae_target=0.05):
    """Evaluate model and check if max AE constraint is met"""
    model.eval()
    likelihood.eval()
    
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        mu_test, std_test = predict_latent_mean_std(model, test_x)
        test_y_np = test_y.detach().cpu().numpy()
        
        test_mae = mae(test_y_np, mu_test)
        test_max_ae = np.max(np.abs(test_y_np - mu_test))
        coverage = np.mean((test_y_np >= mu_test - 1.96*std_test) & (test_y_np <= mu_test + 1.96*std_test))
        
        # Check if constraint is met
        constraint_met = test_max_ae <= max_ae_target
        
        return {
            'mae': test_mae,
            'max_ae': test_max_ae, 
            'coverage': coverage,
            'constraint_met': constraint_met
        }

def test_single_objective(cfg, train_x, train_y_obs, val_x, val_y, test_x, test_y, 
                         objective_type="fixed", max_ae_target=0.05):
    """Test a single objective function"""
    
    print(f"\n🧪 Testing {objective_type.upper()} Max AE Objective")
    print("="*50)
    
    start_time = time.time()
    
    # Run optimization
    best = run_optuna_max_ae(cfg, train_x, train_y_obs, val_x, val_y, 
                           objective_type, max_ae_target)
    
    # Build and train final model
    covar_module = rebuild_from_params(best, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best, cfg.DIMENSIONS)
    
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module)
    
    # Train final model
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])
    
    # Evaluate
    results = evaluate_model(model, likelihood, test_x, test_y, max_ae_target)
    
    total_time = time.time() - start_time
    
    # Print results
    print(f"\n⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAE: {results['mae']:.6f}")
    print(f"🎯 Test Max AE: {results['max_ae']:.6f} (target: ≤ {max_ae_target})")
    print(f"📈 Coverage: {results['coverage']:.3f}")
    print(f"🏆 Best kernel: {best['kernel']}")
    
    if results['constraint_met']:
        print("   ✅ MAX AE CONSTRAINT MET!")
    else:
        print("   ❌ Max AE constraint not met")
        print(f"   🔧 Consider: Higher penalty, more trials, or data augmentation")
    
    return best, results

def main():
    """Main test function"""
    print("🚀 Testing Enhanced Max AE Objectives")
    print("="*60)
    
    # Setup
    cfg = Config()
    cfg.n_trials = 30  # Fewer trials for quick testing
    
    # Load data
    X, y = load_empc_data()
    train_x, train_y_obs, train_y, val_x, val_y, test_x, test_y = split_data(X, y, cfg)
    
    # Test each objective type
    max_ae_target = 0.05
    results = {}
    
    print(f"\n🎯 Target: Max AE ≤ {max_ae_target}")
    print(f"📊 Data: {cfg.N_TRAIN} train, {cfg.N_VAL} val, {cfg.N_TEST} test")
    
    # Test fixed penalty
    best_fixed, res_fixed = test_single_objective(
        cfg, train_x, train_y_obs, val_x, val_y, test_x, test_y,
        "fixed", max_ae_target
    )
    results['fixed'] = res_fixed
    
    # Test adaptive penalty
    best_adaptive, res_adaptive = test_single_objective(
        cfg, train_x, train_y_obs, val_x, val_y, test_x, test_y,
        "adaptive", max_ae_target
    )
    results['adaptive'] = res_adaptive
    
    # Test robust penalty
    best_robust, res_robust = test_single_objective(
        cfg, train_x, train_y_obs, val_x, val_y, test_x, test_y,
        "robust", max_ae_target
    )
    results['robust'] = res_robust
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY: Max AE Objective Comparison")
    print("="*60)
    
    for obj_type, res in results.items():
        status = "✅ MET" if res['constraint_met'] else "❌ FAILED"
        print(f"{obj_type.upper():10} | MAE: {res['mae']:.6f} | Max AE: {res['max_ae']:.6f} | {status}")
    
    # Best performer
    best_type = min(results.keys(), key=lambda k: results[k]['max_ae'] if results[k]['constraint_met'] else float('inf'))
    
    if results[best_type]['constraint_met']:
        print(f"\n🏆 WINNER: {best_type.upper()} objective meets constraint!")
        print(f"   📊 Achieved Max AE: {results[best_type]['max_ae']:.6f}")
        print(f"   🎯 MAE: {results[best_type]['mae']:.6f}")
    else:
        closest = min(results.keys(), key=lambda k: results[k]['max_ae'])
        print(f"\n⚠️  No objective fully met the constraint")
        print(f"🎯 CLOSEST: {closest.upper()} with Max AE: {results[closest]['max_ae']:.6f}")
        print(f"💡 Suggestions:")
        print(f"   - Increase penalty weights in objective functions")
        print(f"   - Run more trials (current: {cfg.n_trials})")
        print(f"   - Add more training data in high-error regions")
        print(f"   - Try ensemble methods")

if __name__ == "__main__":
    main()