#!/usr/bin/env python3
"""
eMPC GPR Experiment Integration
Works with existing framework or standalone
Run with: python3 run_empc_experiment.py
"""

import numpy as np
import time
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    # Try to import full GPyTorch-based framework
    import torch
    import gpytorch
    from config import Config
    from objective_mae import objective_mae
    from kernels import rebuild_from_params, rebuild_mean_from_params
    from model import ExactGPModel
    from train import train_one
    from predict import predict_latent_mean_std
    from metrics import mae, max_ae
    import optuna
    
    FULL_FRAMEWORK = True
    print("✅ Full GPyTorch framework available")
    
except ImportError as e:
    print(f"⚠️  GPyTorch framework not available: {e}")
    print("🔄 Using simplified implementation...")
    FULL_FRAMEWORK = False

# Always import these basic components
from eMPC_di import eMPC_di

def generate_empc_data(n_samples, domain_range=5.0, max_attempts=None, seed=42):
    """
    Generate eMPC training data using rejection sampling
    """
    np.random.seed(seed)
    valid_x = []
    valid_y = []
    attempts = 0
    max_attempts = max_attempts or (n_samples * 20)
    
    print(f"🎯 Generating {n_samples} eMPC samples from domain [-{domain_range}, {domain_range}]")
    
    while len(valid_x) < n_samples and attempts < max_attempts:
        # Sample random point from domain
        candidate_x = np.random.uniform(-domain_range, domain_range, 2)
        
        try:
            # Evaluate eMPC function
            control_output, region = eMPC_di(candidate_x)
            
            # Accept if valid (region > 0 and not NaN)
            if region > 0 and not np.isnan(control_output[0]):
                valid_x.append(candidate_x.copy())
                valid_y.append(control_output[0])
                
                # Progress update
                if len(valid_x) % 100 == 0:
                    acceptance_rate = len(valid_x) / attempts * 100
                    print(f"   Progress: {len(valid_x)}/{n_samples} ({acceptance_rate:.1f}% acceptance)")
            
        except Exception:
            # Invalid point - reject
            pass
        
        attempts += 1
    
    # Calculate statistics
    final_acceptance_rate = len(valid_x) / attempts * 100 if attempts > 0 else 0
    
    print(f"✅ Generated {len(valid_x)}/{n_samples} samples ({final_acceptance_rate:.1f}% acceptance)")
    
    return np.array(valid_x), np.array(valid_y), final_acceptance_rate

def adaptive_domain_sampling(n_samples, initial_domain=5.0, seed=42):
    """
    Try different domain sizes to get adequate samples
    """
    domains_to_try = [
        (initial_domain, f"Full domain [-{initial_domain}, {initial_domain}]"),
        (4.0, "Reduced domain [-4, 4]"),
        (3.0, "Smaller domain [-3, 3]"),
        (2.5, "Compact domain [-2.5, 2.5]")
    ]
    
    for domain_size, description in domains_to_try:
        print(f"\n🔄 Trying {description}...")
        
        # Quick test to estimate acceptance rate
        test_x, test_y, test_rate = generate_empc_data(
            n_samples=min(50, n_samples//5),
            domain_range=domain_size,
            max_attempts=500,
            seed=seed
        )
        
        if test_rate >= 10.0:  # Reasonable acceptance rate
            print(f"✅ Acceptable rate ({test_rate:.1f}%), using for full sampling")
            
            # Generate full dataset
            final_x, final_y, final_rate = generate_empc_data(
                n_samples=n_samples,
                domain_range=domain_size,
                max_attempts=n_samples * 15,
                seed=seed
            )
            
            return final_x, final_y, final_rate
        else:
            print(f"❌ Low rate ({test_rate:.1f}%), trying smaller domain...")
    
    # Use smallest domain if all fail
    print("⚠️  Using minimal domain [-2.5, 2.5]")
    return generate_empc_data(n_samples, 2.5, max_attempts=n_samples*25, seed=seed)

def simple_gpr_fallback(X_train, y_train, X_test):
    """
    Simple GPR using sklearn if available, otherwise polynomial regression
    """
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
        
        # Sophisticated GPR with sklearn
        kernel = C(1.0, (1e-3, 1e3)) * RBF([1.0, 1.0], (1e-2, 1e2)) + WhiteKernel(1e-3)
        gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
        gpr.fit(X_train, y_train)
        y_pred, y_std = gpr.predict(X_test, return_std=True)
        return y_pred, y_std, "sklearn GPR"
        
    except ImportError:
        print("   📦 sklearn not available, using polynomial regression...")
        
        # Polynomial features: [1, x1, x2, x1^2, x2^2, x1*x2]
        def create_poly_features(X):
            return np.column_stack([
                np.ones(X.shape[0]),  # bias
                X[:, 0], X[:, 1],     # linear terms
                X[:, 0]**2, X[:, 1]**2,  # quadratic terms
                X[:, 0] * X[:, 1]     # interaction
            ])
        
        X_train_poly = create_poly_features(X_train)
        X_test_poly = create_poly_features(X_test)
        
        # Solve normal equations with regularization
        lambda_reg = 1e-6
        XTX = X_train_poly.T @ X_train_poly + lambda_reg * np.eye(X_train_poly.shape[1])
        XTy = X_train_poly.T @ y_train
        
        try:
            w = np.linalg.solve(XTX, XTy)
        except np.linalg.LinAlgError:
            w = np.linalg.pinv(XTX) @ XTy
        
        y_pred = X_test_poly @ w
        
        # Estimate uncertainty from residuals
        train_pred = X_train_poly @ w
        residuals = y_train - train_pred
        y_std = np.full(len(y_pred), np.std(residuals))
        
        return y_pred, y_std, "Polynomial regression"

def full_framework_experiment():
    """Run experiment using full GPyTorch framework"""
    print("🚀 Running eMPC experiment with full GPyTorch framework")
    
    # Configuration
    cfg = Config()
    cfg.DIMENSIONS = 2
    cfg.N_TRAIN = 400
    cfg.N_VAL = 200  
    cfg.N_TEST = 600
    cfg.n_trials = 60
    cfg.w_mae = 5.0
    cfg.w_cov = 25.0
    
    device = torch.device(cfg.device_str)
    
    # Generate data
    print("\n📊 Generating training and validation data...")
    train_val_x, train_val_y, train_rate = adaptive_domain_sampling(
        cfg.N_TRAIN + cfg.N_VAL, seed=cfg.seed
    )
    
    print("\n📊 Generating test data...")  
    test_x_np, test_y_np, test_rate = adaptive_domain_sampling(
        cfg.N_TEST, seed=cfg.seed + 1000
    )
    
    # Convert to tensors
    all_train_x = torch.tensor(train_val_x, dtype=torch.float32)
    all_train_y = torch.tensor(train_val_y, dtype=torch.float32)
    test_x = torch.tensor(test_x_np, dtype=torch.float32).to(device)
    test_y = torch.tensor(test_y_np, dtype=torch.float32)
    
    # Split training data
    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y = all_train_y[:cfg.N_TRAIN].to(device)
    val_y = all_train_y[cfg.N_TRAIN:].to(device)
    
    print(f"\n📋 Data summary:")
    print(f"   Training: {len(train_x)} samples")
    print(f"   Validation: {len(val_x)} samples")
    print(f"   Test: {len(test_x)} samples")
    print(f"   Control range: [{all_train_y.min():.4f}, {all_train_y.max():.4f}]")
    
    # Optuna optimization
    print(f"\n🔍 Running Optuna optimization ({cfg.n_trials} trials)...")
    
    def objective_wrapper(trial):
        return objective_mae(trial, cfg, train_x, train_y, val_x, val_y)
    
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective_wrapper, n_trials=cfg.n_trials, show_progress_bar=True)
    
    best_params = study.best_params
    print("🏆 Best parameters found:", best_params)
    
    # Build final model
    covar_module = rebuild_from_params(best_params, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best_params, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_params["noise"]
    model = ExactGPModel(train_x, train_y, likelihood, mean_module, covar_module).to(device)
    
    # Final training
    print("\n🏋️  Training final model...")
    train_one(model, likelihood, train_x, train_y, lr=best_params["lr"])
    
    # Evaluation
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_y_np = test_y.detach().cpu().numpy()
    
    test_mae = mae(test_y_np, mu_test)
    test_max_ae = max_ae(test_y_np, mu_test)
    coverage = np.mean((test_y_np >= mu_test - 1.96*std_test) & (test_y_np <= mu_test + 1.96*std_test))
    
    return test_mae, test_max_ae, coverage, best_params["kernel"]

def simplified_experiment():
    """Run simplified experiment without GPyTorch"""
    print("🚀 Running simplified eMPC experiment")
    
    # Configuration
    n_train = 300
    n_test = 200
    seed = 42
    
    # Generate data
    print("\n📊 Generating training data...")
    train_x, train_y, train_rate = adaptive_domain_sampling(n_train, seed=seed)
    
    print("\n📊 Generating test data...")
    test_x, test_y, test_rate = adaptive_domain_sampling(n_test, seed=seed+1000)
    
    print(f"\n📋 Data summary:")
    print(f"   Training: {len(train_x)} samples ({train_rate:.1f}% acceptance)")
    print(f"   Test: {len(test_x)} samples ({test_rate:.1f}% acceptance)")
    
    all_y = np.concatenate([train_y, test_y])
    print(f"   Control range: [{all_y.min():.4f}, {all_y.max():.4f}]")
    
    # Train model
    print(f"\n🧠 Training regression model...")
    y_pred, y_std, model_type = simple_gpr_fallback(train_x, train_y, test_x)
    
    # Evaluate
    test_mae_val = np.mean(np.abs(test_y - y_pred))
    test_max_ae_val = np.max(np.abs(test_y - y_pred))
    
    # Simple coverage estimate
    coverage = np.mean(np.abs(test_y - y_pred) <= 1.96 * y_std)
    
    return test_mae_val, test_max_ae_val, coverage, model_type

def save_results(test_mae, test_max_ae, coverage, model_info, total_time):
    """Save experiment results"""
    goal_met = test_max_ae <= 0.05
    
    filename = "empc_experiment_results.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("eMPC GPR EXPERIMENT RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write("🎯 Goal: Maximum Absolute Error <= 0.05\n")
        f.write(f"🏆 Goal achieved: {'✅ YES' if goal_met else '❌ NO'}\n\n")
        
        f.write("Results:\n")
        f.write(f"⏱️  Total time: {total_time:.1f}s\n")
        f.write(f"🤖 Model: {model_info}\n")
        f.write(f"📊 Test MAE: {test_mae:.6f}\n")
        f.write(f"🎯 Test Max AE: {test_max_ae:.6f} (target: <= 0.05)\n")
        f.write(f"📈 Coverage: {coverage:.3f}\n\n")
        
        if goal_met:
            f.write("🎉 SUCCESS! The model meets the Max AE requirement.\n")
        else:
            f.write("❌ Goal not achieved. Consider:\n")
            f.write("- Increasing training data size\n")
            f.write("- Better hyperparameter optimization\n")
            f.write("- Different kernel choices\n")
    
    return filename

def main():
    """Main experiment runner"""
    print("🚀 eMPC GPR Learning Experiment")
    print("🎯 Goal: Maximum Absolute Error <= 0.05")
    print("📊 Properties: Piecewise-linear, 157 regions, Real control system")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        if FULL_FRAMEWORK:
            test_mae, test_max_ae, coverage, model_info = full_framework_experiment()
        else:
            test_mae, test_max_ae, coverage, model_info = simplified_experiment()
        
        total_time = time.time() - start_time
        
        # Results
        print("\n" + "="*70)
        print("🎯 eMPC EXPERIMENT RESULTS")
        print("="*70)
        print(f"⏱️  Total time: {total_time:.1f}s")
        print(f"🤖 Model: {model_info}")
        print(f"📊 Test MAE: {test_mae:.6f}")
        print(f"🎯 Test Max AE: {test_max_ae:.6f} (target: ≤ 0.05)")
        print(f"📈 Coverage: {coverage:.3f}")
        
        # Goal assessment
        goal_met = test_max_ae <= 0.05
        if goal_met:
            print(f"✅ SUCCESS: Max AE = {test_max_ae:.6f} ≤ 0.05 🎉")
            print("   The model meets the requirement!")
        else:
            print(f"❌ GOAL NOT MET: Max AE = {test_max_ae:.6f} > 0.05")
            print("   Consider more training data or better hyperparameters")
        
        # Performance assessment
        if test_mae < 0.02:
            print("   🏆 EXCELLENT MAE performance!")
        elif test_mae < 0.05:
            print("   ✅ GOOD MAE performance")
        else:
            print("   ⚠️  MODERATE MAE performance")
        
        # Save results
        filename = save_results(test_mae, test_max_ae, coverage, model_info, total_time)
        print(f"📁 Results saved to {filename}")
        
        return goal_met, test_max_ae
        
    except Exception as e:
        print(f"\n❌ Error in experiment: {e}")
        print("   Try running the simplified version or check dependencies")
        return False, float('inf')

if __name__ == "__main__":
    main()