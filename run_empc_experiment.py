#!/usr/bin/env python3
"""
eMPC GPR Experiment - Focused on achieving max absolute error <= 0.05
Run with: python run_empc_experiment.py
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
import argparse
import optuna
from config import Config
from empc_rejection_sampling import adaptive_rejection_sampling
from objective_mae import objective_max_ae, objective_mae_focused
from kernels import rebuild_from_params, rebuild_mean_from_params
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from metrics import mae
from funcs import empc_nd
import matplotlib.pyplot as plt

def prepare_empc_data(cfg, sampling_domain=5.0):
    """Prepare eMPC data using rejection sampling"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)
    
    print("📊 Generating training data...")
    train_x_np, train_y_np, train_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TRAIN,
        initial_domain=sampling_domain,
        seed=cfg.seed
    )
    
    print("\n📊 Generating validation data...")
    val_x_np, val_y_np, val_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_VAL,
        initial_domain=sampling_domain,
        seed=cfg.seed + 1
    )
    
    print("\n📊 Generating test data...")
    test_x_np, test_y_np, test_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TEST,
        initial_domain=sampling_domain,
        seed=cfg.seed + 2
    )
    
    # Convert to tensors
    train_x = torch.tensor(train_x_np, dtype=torch.float32).to(device)
    train_y_obs = torch.tensor(train_y_np, dtype=torch.float32).to(device)
    val_x = torch.tensor(val_x_np, dtype=torch.float32).to(device)
    val_y_lat = torch.tensor(val_y_np, dtype=torch.float32).to(device)
    test_x = torch.tensor(test_x_np, dtype=torch.float32).to(device)
    test_lat = torch.tensor(test_y_np, dtype=torch.float32).to(device)
    
    print(f"\n📋 Dataset summary:")
    print(f"   Training: {len(train_x)} points (acceptance: {train_stats['acceptance_rate']:.1f}%)")
    print(f"   Validation: {len(val_x)} points (acceptance: {val_stats['acceptance_rate']:.1f}%)")
    print(f"   Test: {len(test_x)} points (acceptance: {test_stats['acceptance_rate']:.1f}%)")
    print(f"   Control range: [{train_y_np.min():.4f}, {train_y_np.max():.4f}]")
    
    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def run_optuna_empc(cfg, train_x, train_y_obs, val_x, val_y_lat, objective_func):
    """Run Optuna optimization with specified objective"""
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed)
    )
    
    def wrapped_objective(trial):
        return objective_func(trial, cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    study.optimize(wrapped_objective, n_trials=cfg.n_trials, show_progress_bar=True)
    
    best = study.best_trial.params
    # Add user attributes to best params
    for key, value in study.best_trial.user_attrs.items():
        best[key] = value
    
    return best, study

def evaluate_empc_model(model, test_x, test_lat):
    """Evaluate model performance with focus on max absolute error"""
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    
    # Calculate metrics
    test_mae = mae(test_lat_np, mu_test)
    test_max_ae = np.max(np.abs(test_lat_np - mu_test))
    test_rmse = np.sqrt(np.mean((test_lat_np - mu_test)**2))
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    # Percentile errors
    errors = np.abs(test_lat_np - mu_test)
    p50 = np.percentile(errors, 50)
    p90 = np.percentile(errors, 90)
    p95 = np.percentile(errors, 95)
    p99 = np.percentile(errors, 99)
    
    return {
        'mae': test_mae,
        'max_ae': test_max_ae,
        'rmse': test_rmse,
        'coverage': coverage,
        'p50': p50,
        'p90': p90,
        'p95': p95,
        'p99': p99,
        'mu_test': mu_test,
        'std_test': std_test
    }

def plot_empc_results(test_x, test_lat, mu_test, std_test, metrics, filename="empc_results.png"):
    """Create visualization of eMPC results"""
    test_x_np = test_x.detach().cpu().numpy()
    test_lat_np = test_lat.detach().cpu().numpy()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Position vs Control
    ax = axes[0, 0]
    idx_sort = np.argsort(test_x_np[:, 0])
    ax.scatter(test_x_np[idx_sort, 0], test_lat_np[idx_sort], alpha=0.5, label='True', s=20)
    ax.plot(test_x_np[idx_sort, 0], mu_test[idx_sort], 'r-', label='Predicted', linewidth=2)
    ax.fill_between(test_x_np[idx_sort, 0], 
                    mu_test[idx_sort] - 1.96*std_test[idx_sort],
                    mu_test[idx_sort] + 1.96*std_test[idx_sort],
                    alpha=0.3, color='red', label='95% CI')
    ax.set_xlabel('Position')
    ax.set_ylabel('Control')
    ax.set_title('Position vs Control')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Velocity vs Control
    ax = axes[0, 1]
    idx_sort = np.argsort(test_x_np[:, 1])
    ax.scatter(test_x_np[idx_sort, 1], test_lat_np[idx_sort], alpha=0.5, label='True', s=20)
    ax.plot(test_x_np[idx_sort, 1], mu_test[idx_sort], 'r-', label='Predicted', linewidth=2)
    ax.set_xlabel('Velocity')
    ax.set_ylabel('Control')
    ax.set_title('Velocity vs Control')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Error Distribution
    ax = axes[1, 0]
    errors = np.abs(test_lat_np - mu_test)
    ax.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(0.05, color='red', linestyle='--', linewidth=2, label='Target (0.05)')
    ax.axvline(metrics['max_ae'], color='green', linestyle='--', linewidth=2, label=f'Max AE ({metrics["max_ae"]:.3f})')
    ax.set_xlabel('Absolute Error')
    ax.set_ylabel('Count')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Metrics Summary
    ax = axes[1, 1]
    ax.axis('off')
    metrics_text = f"""Performance Metrics:
    
Max Absolute Error: {metrics['max_ae']:.4f}
Mean Absolute Error: {metrics['mae']:.4f}
RMSE: {metrics['rmse']:.4f}
Coverage (95% CI): {metrics['coverage']:.3f}

Error Percentiles:
50th: {metrics['p50']:.4f}
90th: {metrics['p90']:.4f}
95th: {metrics['p95']:.4f}
99th: {metrics['p99']:.4f}

Target: Max AE ≤ 0.05
Status: {'✅ ACHIEVED' if metrics['max_ae'] <= 0.05 else '❌ NOT ACHIEVED'}"""
    
    ax.text(0.1, 0.5, metrics_text, transform=ax.transAxes, 
            fontsize=12, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def save_empc_results(cfg, best, metrics, total_time, filename="empc_results.txt"):
    """Save detailed results to file"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("eMPC GPR EXPERIMENT RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write("Target: Max Absolute Error ≤ 0.05\n")
        f.write(f"Status: {'✅ ACHIEVED' if metrics['max_ae'] <= 0.05 else '❌ NOT ACHIEVED'}\n\n")
        
        f.write("Dataset Configuration:\n")
        f.write(f"Training samples: {cfg.N_TRAIN}\n")
        f.write(f"Validation samples: {cfg.N_VAL}\n")
        f.write(f"Test samples: {cfg.N_TEST}\n")
        f.write(f"Optuna trials: {cfg.n_trials}\n\n")
        
        f.write("Performance Metrics:\n")
        f.write(f"Max Absolute Error: {metrics['max_ae']:.6f}\n")
        f.write(f"Mean Absolute Error: {metrics['mae']:.6f}\n")
        f.write(f"RMSE: {metrics['rmse']:.6f}\n")
        f.write(f"Coverage (95% CI): {metrics['coverage']:.3f}\n\n")
        
        f.write("Error Percentiles:\n")
        f.write(f"50th percentile: {metrics['p50']:.6f}\n")
        f.write(f"90th percentile: {metrics['p90']:.6f}\n")
        f.write(f"95th percentile: {metrics['p95']:.6f}\n")
        f.write(f"99th percentile: {metrics['p99']:.6f}\n\n")
        
        f.write(f"Total time: {total_time:.1f}s\n\n")
        
        f.write("Best Hyperparameters:\n")
        f.write(f"Kernel: {best.get('kernel', 'N/A')}\n")
        for key, value in best.items():
            if key not in ['val_max_ae', 'val_mae', 'coverage_val']:
                f.write(f"{key}: {value}\n")
    
    return filename

def main(objective_type="max_ae", n_train=500, n_trials=100):
    """
    Run eMPC GPR Experiment
    
    Args:
        objective_type: "max_ae" or "mae_focused"
        n_train: Number of training samples
        n_trials: Number of Optuna trials
    """
    print("🚀 Starting eMPC GPR Experiment")
    print(f"🎯 Target: Max Absolute Error ≤ 0.05")
    print("=" * 60)
    
    # Configure
    cfg = Config()
    cfg.N_TRAIN = n_train
    cfg.N_VAL = int(n_train * 0.3)
    cfg.N_TEST = 1000
    cfg.n_trials = n_trials
    cfg.DIMENSIONS = 2
    
    # Adjust for eMPC
    cfg.noise_lower_bound = 0.001  # Lower noise floor for deterministic eMPC
    cfg.coverage_target = 0.90     # Slightly lower coverage target
    
    print(f"📊 Configuration: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"⚙️  Optuna trials: {cfg.n_trials}")
    print(f"🎯 Objective: {objective_type}")
    
    # Prepare data
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_empc_data(cfg)
    
    # Choose objective
    if objective_type == "max_ae":
        objective_func = objective_max_ae
    else:
        objective_func = objective_mae_focused
    
    # Run optimization
    print(f"\n🔍 Running GPR optimization with {objective_type} objective...")
    best, study = run_optuna_empc(cfg, train_x, train_y_obs, val_x, val_y_lat, objective_func)
    
    print(f"\n✅ Optimization complete!")
    print(f"Best validation max AE: {best.get('val_max_ae', 'N/A'):.4f}")
    print(f"Best validation MAE: {best.get('val_mae', 'N/A'):.4f}")
    
    # Build final model
    covar_module = rebuild_from_params(best, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best, cfg.DIMENSIONS)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Train final model with more epochs
    print("\n🔧 Training final model...")
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"], num_epochs=1000)
    
    # Evaluate
    print("\n📊 Evaluating on test set...")
    metrics = evaluate_empc_model(model, test_x, test_lat)
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*60)
    print("🎯 eMPC GPR RESULTS")
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test Max AE: {metrics['max_ae']:.4f} (target: ≤ 0.05)")
    print(f"📊 Test MAE: {metrics['mae']:.4f}")
    print(f"📊 Test RMSE: {metrics['rmse']:.4f}")
    print(f"🎯 Coverage: {metrics['coverage']:.3f}")
    print(f"🏆 Best kernel: {best.get('kernel', 'N/A')}")
    
    if metrics['max_ae'] <= 0.05:
        print("\n✅ SUCCESS! Max absolute error ≤ 0.05 achieved!")
    else:
        print(f"\n❌ Target not achieved. Max AE = {metrics['max_ae']:.4f} > 0.05")
        print("   Consider: more training data, more trials, or different kernels")
    
    # Save results
    filename = save_empc_results(cfg, best, metrics, total_time)
    print(f"\n📁 Results saved to {filename}")
    
    # Plot results
    plot_filename = "empc_results.png"
    plot_empc_results(test_x, test_lat, metrics['mu_test'], metrics['std_test'], metrics, plot_filename)
    print(f"📊 Plot saved to {plot_filename}")
    
    return best, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='eMPC GPR Experiment')
    parser.add_argument('--objective', type=str, default='max_ae',
                        choices=['max_ae', 'mae_focused'],
                        help='Objective function type')
    parser.add_argument('--n_train', type=int, default=500,
                        help='Number of training samples')
    parser.add_argument('--n_trials', type=int, default=100,
                        help='Number of Optuna trials')
    
    args = parser.parse_args()
    main(args.objective, args.n_train, args.n_trials)