#!/usr/bin/env python3
"""
eMPC GPR Experiment with Max AE <= 0.05 Goal
Run with: python3 -m hoeffding_experiment.empc_experiment
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
import optuna
from config import Config
from objective_mae import objective_mae
from kernels import rebuild_from_params, rebuild_mean_from_params
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from metrics import mae
from empc_rejection_sampling import adaptive_rejection_sampling

def custom_empc_tuning(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """Custom Optuna optimization for eMPC with Max AE focus"""
    print("🎯 eMPC Optuna: MAE + Max AE <= 0.05 objective")
    print("🎯 Goals: Minimize MAE while keeping Max AE <= 0.05")
    
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    
    def objective_wrapper(trial):
        return objective_mae(trial, cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    study.optimize(objective_wrapper, n_trials=cfg.n_trials, show_progress_bar=True)
    
    print("Best params:", study.best_params)
    print(f"Best combined score: {study.best_value:.6f}")
    
    # Extract performance metrics from best trial
    best_trial = study.best_trial
    best_max_ae = best_trial.user_attrs.get("max_ae", "N/A")
    best_mae = best_trial.user_attrs.get("mae", "N/A")  
    best_coverage = best_trial.user_attrs.get("coverage", "N/A")
    
    print(f"Best Max AE: {best_max_ae:.6f}")
    print(f"Best MAE: {best_mae:.6f}")
    print(f"Best Coverage: {best_coverage:.3f}")
    
    return study.best_params, study

def prepare_empc_data(cfg):
    """Prepare eMPC data using rejection sampling"""
    print("🎯 Preparing eMPC data with rejection sampling...")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Generate training + validation data using rejection sampling
    train_val_x, train_val_y, train_val_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TRAIN + cfg.N_VAL,
        initial_domain=5.0,
        seed=cfg.seed
    )
    
    # Generate test data using rejection sampling with different seed
    test_x_np, test_y_np, test_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TEST,
        initial_domain=5.0,
        seed=cfg.seed + 999  # Different seed for test
    )
    
    # Convert to tensors
    all_train_x = torch.tensor(train_val_x, dtype=torch.float32)
    all_train_y_latent = torch.tensor(train_val_y, dtype=torch.float32)
    test_x = torch.tensor(test_x_np, dtype=torch.float32).to(device)
    test_lat = torch.tensor(test_y_np, dtype=torch.float32)
    
    print(f"✅ eMPC data generation complete:")
    print(f"   Train+Val: {len(train_val_x)} points ({train_val_stats['acceptance_rate']:.1f}% acceptance)")
    print(f"   Test: {len(test_x_np)} points ({test_stats['acceptance_rate']:.1f}% acceptance)")
    print(f"   Control range: [{min(train_val_y.min(), test_y_np.min()):.4f}, {max(train_val_y.max(), test_y_np.max()):.4f}]")

    # Add noise if specified (usually 0 for eMPC)
    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    # Split data
    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def evaluate_empc_model(model, test_x, test_lat, target_max_ae=0.05):
    """Evaluate eMPC model with focus on Max AE"""
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    
    # Calculate metrics
    test_mae = mae(test_lat_np, mu_test)
    test_max_ae = np.max(np.abs(test_lat_np - mu_test))
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    # Check if goal is met
    goal_met = test_max_ae <= target_max_ae
    
    return test_mae, test_max_ae, coverage, goal_met

def save_empc_results(cfg, best, test_mae, test_max_ae, coverage, goal_met, total_time, study):
    """Save eMPC experiment results"""
    filename = "empc_gpr_results.txt"
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write("eMPC GPR EXPERIMENT RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write("Goal: Maximum Absolute Error <= 0.05\n")
        f.write(f"Goal achieved: {'✅ YES' if goal_met else '❌ NO'}\n\n")
        
        f.write("Dataset Configuration:\n")
        f.write(f"Training data: {cfg.N_TRAIN}\n")
        f.write(f"Validation data: {cfg.N_VAL}\n")
        f.write(f"Test data: {cfg.N_TEST}\n")
        f.write(f"Optuna trials: {cfg.n_trials}\n\n")
        
        f.write("Results:\n")
        f.write(f"Total time: {total_time:.1f}s\n")
        f.write(f"Test MAE: {test_mae:.6f}\n")
        f.write(f"Test Max AE: {test_max_ae:.6f} (target: <= 0.05)\n")
        f.write(f"Coverage: {coverage:.3f}\n")
        f.write(f"Best kernel: {best['kernel']}\n\n")
        
        f.write("Best hyperparameters:\n")
        for key, value in best.items():
            f.write(f"{key}: {value}\n")
        
        f.write(f"\nOptuna study summary:\n")
        f.write(f"Number of trials: {len(study.trials)}\n")
        f.write(f"Best objective value: {study.best_value:.6f}\n")
        
        # Count how many trials achieved the goal
        goal_achieving_trials = 0
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                max_ae = trial.user_attrs.get("max_ae", float('inf'))
                if max_ae <= 0.05:
                    goal_achieving_trials += 1
        
        f.write(f"Trials achieving Max AE <= 0.05: {goal_achieving_trials}/{len(study.trials)}\n")
    
    return filename

def main():
    """
    Main eMPC GPR experiment with Max AE <= 0.05 goal
    """
    print("🚀 eMPC GPR Experiment")
    print("🎯 Goal: Maximum Absolute Error <= 0.05")
    print("📊 Properties: Piecewise-linear, 157 regions, Real control system")
    print("=" * 60)
    
    # Setup configuration - optimized for eMPC
    cfg = Config()
    cfg.DIMENSIONS = 2  # eMPC is 2D (position, velocity)
    cfg.N_TRAIN = 400   # More training data for complex eMPC
    cfg.N_VAL = 200     # More validation data
    cfg.N_TEST = 800    # More test data for robust evaluation
    cfg.n_trials = 80   # More trials for better optimization
    
    # Adjust weights for MAE optimization
    cfg.w_mae = 5.0     # Higher weight on MAE
    cfg.w_cov = 30.0    # Coverage still important
    
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"📐 Input dimension: 2D (position, velocity)")
    
    start_time = time.time()
    
    # Prepare eMPC data
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_empc_data(cfg)
    
    # Run optimization
    print(f"\n🔍 Running eMPC GPR optimization with Max AE focus...")
    best_params, study = custom_empc_tuning(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # Build final model with best parameters
    print(f"\n🏗️  Building final model with best parameters...")
    covar_module = rebuild_from_params(best_params, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best_params, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best_params["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Train final model
    train_one(model, likelihood, train_x, train_y_obs, lr=best_params["lr"])

    # Final evaluation
    print(f"\n🧪 Evaluating final model on test set...")
    test_mae, test_max_ae, coverage, goal_met = evaluate_empc_model(model, test_x, test_lat)
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*60)
    print("🎯 eMPC GPR EXPERIMENT RESULTS")
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAE: {test_mae:.6f}")
    print(f"🎯 Test Max AE: {test_max_ae:.6f} (target: ≤ 0.05)")
    print(f"📈 Coverage: {coverage:.3f}")
    print(f"🏆 Best kernel: {best_params['kernel']}")
    
    # Goal assessment
    if goal_met:
        print(f"✅ SUCCESS: Max AE = {test_max_ae:.6f} ≤ 0.05 🎉")
        print("   The GPR model meets the requirement!")
    else:
        print(f"❌ GOAL NOT MET: Max AE = {test_max_ae:.6f} > 0.05")
        print("   Consider: More data, different kernels, or hyperparameter tuning")
    
    # Performance assessment
    if test_mae < 0.02:
        print("   🏆 EXCELLENT MAE performance!")
    elif test_mae < 0.05:
        print("   ✅ GOOD MAE performance")
    else:
        print("   ⚠️  MODERATE MAE performance")
    
    # Save results
    filename = save_empc_results(cfg, best_params, test_mae, test_max_ae, coverage, goal_met, total_time, study)
    print(f"📁 Results saved to {filename}")

    return best_params, goal_met, test_max_ae

if __name__ == "__main__":
    main()